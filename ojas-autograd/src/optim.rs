//! Stateful, backend-resident [`AdamW`] optimizer with all-or-nothing
//! non-finite gradient checks.
//!
//! Tracks `moment1`, `moment2`, and `step` per parameter tensor on any
//! [`Backend`], delegating parameter updates to
//! [`ojas_core::BackendModule::adamw_step_batch`].
//!
//! [`AdamW::step`] runs in two passes, matching the safety model of
//! `ojas-model/src/qwen35/optim.rs`:
//!
//! 1. **Pass 1 (validate, mutate nothing)**: checks slice lengths,
//!    `AdamWConfig`, `step`, `F32` dtypes, matching shapes, unique writability
//!    of every parameter and existing moment buffer, and verifies gradient
//!    finiteness on device via [`ojas_core::BackendFloat::clip_grad_norm`] with
//!    `max_norm = f32::INFINITY`. When the returned global L2 norm is at or
//!    below `GRAD_ABS_LIMIT`, every gradient element is finite and its square
//!    is finite in `f32` without any host readback; only when the norm exceeds
//!    `GRAD_ABS_LIMIT` are individual tensors inspected on the host. Any
//!    missing moment buffers are allocated and placed on the backend before
//!    Pass 2; if any check or budget reservation fails, nothing is mutated and
//!    no new state is committed.
//! 2. **Pass 2 (apply)**: commits any newly created moment buffers, calls
//!    `backend.adamw_step_batch` for the active parameters, advances each
//!    active parameter's `step` counter, and synchronizes the backend.

use std::collections::BTreeMap;

use ojas_core::{
    adamw_step_dims, check_adamw, next_step, AdamWBatchEntry, AdamWConfig, Backend, BackendId,
    DType, OjasError, Tensor,
};
use ojas_cpu::CpuBackend;

/// Largest f32 whose square is finite (`2^64 - 2^40`).
const GRAD_ABS_LIMIT: f32 = 1.844_674_3e19;

/// A gradient entry accepted by [`AdamW::step`].
///
/// Implemented for `Option<Tensor>` (the return element of
/// [`crate::Tape::backward_and_take_grads`]), `Option<&Tensor>`, `Tensor`, and
/// `&Tensor`.
pub trait GradInput {
    /// Executes or returns as grad.
    fn as_grad(&self) -> Option<&Tensor>;
}

impl GradInput for Tensor {
    fn as_grad(&self) -> Option<&Tensor> {
        Some(self)
    }
}

impl GradInput for &Tensor {
    fn as_grad(&self) -> Option<&Tensor> {
        Some(*self)
    }
}

impl GradInput for Option<Tensor> {
    fn as_grad(&self) -> Option<&Tensor> {
        self.as_ref()
    }
}

impl GradInput for Option<&Tensor> {
    fn as_grad(&self) -> Option<&Tensor> {
        *self
    }
}

struct ParamState {
    moment1: Tensor,
    moment2: Tensor,
    step: u64,
}

/// Stateful AdamW optimizer whose moment buffers live on `B`.
pub struct AdamW<B: Backend = CpuBackend> {
    backend: B,
    config: AdamWConfig,
    states: Vec<Option<ParamState>>,
}

impl<B: Backend> AdamW<B> {
    /// Create a stateful AdamW optimizer on `backend` with `config`.
    ///
    /// Moment tensors are lazily allocated on the first [`AdamW::step`] call
    /// that supplies a gradient for a parameter, charged to `backend.budget()`
    /// and placed on `backend`.
    pub fn new(backend: B, config: AdamWConfig) -> Self {
        Self {
            backend,
            config,
            states: Vec::new(),
        }
    }

    /// Executes or returns backend.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Executes or returns config.
    pub fn config(&self) -> AdamWConfig {
        self.config
    }

    /// Executes or returns set config.
    pub fn set_config(&mut self, config: AdamWConfig) {
        self.config = config;
    }

    /// Executes or returns set lr.
    pub fn set_lr(&mut self, lr: f64) {
        self.config.lr = lr;
    }

    /// Number of completed steps for parameter `index`, or `None` if no state
    /// has been initialized for it yet.
    pub fn step_count(&self, index: usize) -> Option<u64> {
        self.states.get(index)?.as_ref().map(|s| s.step)
    }

    /// First-moment buffer for parameter `index`, if initialized.
    pub fn moment1(&self, index: usize) -> Option<&Tensor> {
        self.states.get(index)?.as_ref().map(|s| &s.moment1)
    }

    /// Second-moment buffer for parameter `index`, if initialized.
    pub fn moment2(&self, index: usize) -> Option<&Tensor> {
        self.states.get(index)?.as_ref().map(|s| &s.moment2)
    }

    fn alloc_zeros_on_backend(&self, shape: &[usize]) -> Result<Tensor, OjasError> {
        let host = Tensor::zeros(shape, DType::F32, self.backend.budget())?;
        if self.backend.id() == BackendId::Cpu {
            Ok(host)
        } else {
            let dev = self.backend.upload(&host)?;
            drop(host);
            Ok(dev)
        }
    }

    /// Update `params` in place using `grads`, all-or-nothing.
    ///
    /// Parameters whose gradient is `None` are skipped (their moments and step
    /// count do not advance). If any provided gradient contains a NaN,
    /// infinity, or value whose square overflows `f32`, or if any shape,
    /// dtype, ownership, config, or budget check fails, returns `Err` and
    /// leaves every parameter, moment tensor, and step counter unchanged.
    pub fn step<G: GradInput>(
        &mut self,
        params: &mut [&mut Tensor],
        grads: &[G],
    ) -> Result<(), OjasError> {
        const OP: &str = "AdamW::step";
        if params.len() != grads.len() {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("params len {} != grads len {}", params.len(), grads.len()),
            });
        }
        if !self.states.is_empty() && self.states.len() != params.len() {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "params len {} != tracked optimizer state len {}",
                    params.len(),
                    self.states.len()
                ),
            });
        }

        // Pass 1: validate every entry before mutating any parameter or state.
        let mut needed_states: Vec<usize> = Vec::new();
        let mut present_grads: Vec<Tensor> = Vec::new();
        for (i, (param, grad_in)) in params.iter_mut().zip(grads.iter()).enumerate() {
            let Some(grad) = grad_in.as_grad() else {
                continue;
            };
            let existing = self.states.get_mut(i).and_then(Option::as_mut);
            let step = existing.as_ref().map_or(0, |s| s.step);
            check_adamw(self.config, step)?;
            if param.dtype() != DType::F32 {
                return Err(OjasError::Dtype {
                    op: OP,
                    expected: DType::F32,
                    got: param.dtype(),
                });
            }
            if grad.dtype() != DType::F32 {
                return Err(OjasError::Dtype {
                    op: OP,
                    expected: DType::F32,
                    got: grad.dtype(),
                });
            }
            if param.shape() != grad.shape() {
                return Err(OjasError::Shape {
                    op: OP,
                    detail: format!(
                        "param {i} shape {:?} != grad shape {:?}",
                        param.shape(),
                        grad.shape()
                    ),
                });
            }
            if let Some(state) = existing {
                adamw_step_dims(param, grad, &state.moment1, &state.moment2)?;
                updatable(OP, param)?;
                updatable(OP, &mut state.moment1)?;
                updatable(OP, &mut state.moment2)?;
            } else {
                // Validate param/grad shape rules (e.g. non-empty) and unique ownership.
                adamw_step_dims(param, grad, param, param)?;
                updatable(OP, param)?;
                needed_states.push(i);
            }
            present_grads.push(grad.clone());
        }

        if !present_grads.is_empty() {
            let norm = self
                .backend
                .clip_grad_norm(&mut present_grads, f32::INFINITY)?;
            if !norm.is_finite() {
                return Err(OjasError::NonFinite { op: OP });
            }
            if norm > GRAD_ABS_LIMIT {
                for grad in &present_grads {
                    let host = self.backend.download(grad)?;
                    let values = host.f32_slice()?;
                    if values.iter().any(|&g| !(g * g).is_finite()) {
                        return Err(OjasError::NonFinite { op: OP });
                    }
                }
            }
        }
        drop(present_grads);

        // Pre-allocate any missing moment buffers so a CapacityExceeded error
        // leaves existing states and all parameters completely untouched.
        let mut fresh_states: Vec<(usize, ParamState)> = Vec::with_capacity(needed_states.len());
        for i in needed_states {
            let shape = params[i].shape();
            let moment1 = self.alloc_zeros_on_backend(shape)?;
            let moment2 = self.alloc_zeros_on_backend(shape)?;
            fresh_states.push((
                i,
                ParamState {
                    moment1,
                    moment2,
                    step: 0,
                },
            ));
        }

        // Pass 2: commit new states and apply updates via adamw_step_batch.
        if self.states.is_empty() && !params.is_empty() {
            self.states.resize_with(params.len(), || None);
        }
        for (i, state) in fresh_states {
            self.states[i] = Some(state);
        }
        let mut active_indices: Vec<usize> = Vec::new();
        {
            let mut batches: BTreeMap<u64, Vec<AdamWBatchEntry<'_>>> = BTreeMap::new();
            for (i, ((param, grad_in), state_slot)) in params
                .iter_mut()
                .zip(grads.iter())
                .zip(self.states.iter_mut())
                .enumerate()
            {
                let Some(grad) = grad_in.as_grad() else {
                    continue;
                };
                let state = state_slot.as_mut().ok_or_else(|| OjasError::Backend {
                    id: self.backend.id(),
                    detail: format!("{OP}: missing optimizer state for parameter {i}"),
                })?;
                active_indices.push(i);
                batches
                    .entry(state.step)
                    .or_default()
                    .push(AdamWBatchEntry {
                        param,
                        grad,
                        moment1: &mut state.moment1,
                        moment2: &mut state.moment2,
                        config: self.config,
                    });
            }
            for (step, mut entries) in batches {
                self.backend.adamw_step_batch(&mut entries, step, 1.0)?;
            }
        }
        for i in active_indices {
            if let Some(state) = self.states[i].as_mut() {
                state.step = next_step(state.step)?;
            }
        }
        self.backend.sync()
    }
}

/// Check that `t` can be updated in place without mutating it: uniquely owned,
/// contiguous and finite on host, or uniquely owned on device.
fn updatable(op: &'static str, t: &mut Tensor) -> Result<(), OjasError> {
    if t.device().is_some() {
        return t.device_buffer_mut().map(|_| ());
    }
    let n = t.num_elements()?;
    t.ensure_writable_f32(n)?;
    if t.all_finite_cached(|s| Ok(s.iter().all(|x| x.is_finite())))? {
        Ok(())
    } else {
        Err(OjasError::NonFinite { op })
    }
}
