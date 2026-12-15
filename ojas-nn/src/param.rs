//! Parameters and named parameter storage with safetensors checkpointing.
//!
//! [`Parameter`] is a cheap-to-clone thread-safe handle (`Arc<Mutex<...>>`)
//! over a uniquely owned [`Tensor`]. Cloning a `Parameter` shares the handle
//! without cloning the underlying `Tensor` storage, so after
//! [`ojas_autograd::Tape::clear`] drops the tape's forward clones, every
//! parameter's `Tensor` has storage refcount 1 and can be updated in place by
//! an optimizer without hitting shared-ownership refusal.
//!
//! # Example
//!
//! ```
//! use ojas_core::{Budget, DType, Tensor};
//! use ojas_nn::ParamStore;
//!
//! let budget = Budget::new(1024 * 1024);
//! let mut store = ParamStore::new();
//! let w = store.register("proj.weight", Tensor::zeros(&[4, 3], DType::F32, &budget)?)?;
//! let buf = store.register_buffer("proj.scale", Tensor::zeros(&[4], DType::F32, &budget)?)?;
//!
//! assert_eq!(store.trainable().len(), 1);
//! assert!(w.requires_grad());
//! assert!(!buf.requires_grad());
//! # Ok::<(), ojas_core::OjasError>(())
//! ```

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};

use ojas_autograd::Var;
use ojas_core::{Backend, BackendId, Budget, DType, OjasError, Tensor};
use ojas_io::{open_nofollow, write_safetensors, SafeTensors, StDtype, TensorOut, TensorSource};

/// Report returned by [`ParamStore::load_safetensors_non_strict`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LoadReport {
    /// Registered parameter names in the [`ParamStore`] that were absent from the file.
    pub missing_keys: Vec<String>,
    /// Tensor names present in the file that are not registered in the [`ParamStore`].
    pub unexpected_keys: Vec<String>,
}

#[derive(Debug)]
pub(crate) struct ParamInner {
    name: String,
    pub(crate) tensor: Tensor,
    /// Staged replacement tensor (e.g. BatchNorm running stats) awaiting commit
    /// at the end of a transactional [`crate::Trainer::step`].
    staged: Option<Tensor>,
    requires_grad: bool,
    /// Tape `Var`s bound to this parameter during the active forward pass.
    /// Stale handles from previous tape generations are pruned on record and
    /// skipped during gradient extraction.
    bound_vars: Vec<Var>,
}

impl ParamInner {
    pub(crate) fn tensor_mut(&mut self) -> &mut Tensor {
        &mut self.tensor
    }
}

/// A named model parameter or buffer (e.g. BatchNorm running stats).
#[derive(Clone, Debug)]
pub struct Parameter {
    inner: Arc<Mutex<ParamInner>>,
}

impl Parameter {
    /// Create a trainable parameter (`requires_grad = true`).
    pub fn new(name: impl Into<String>, tensor: Tensor) -> Self {
        Self {
            inner: Arc::new(Mutex::new(ParamInner {
                name: name.into(),
                tensor,
                staged: None,
                requires_grad: true,
                bound_vars: Vec::new(),
            })),
        }
    }

    /// Create a non-trainable buffer (`requires_grad = false`), such as
    /// BatchNorm running statistics or a frozen weight.
    pub fn buffer(name: impl Into<String>, tensor: Tensor) -> Self {
        Self {
            inner: Arc::new(Mutex::new(ParamInner {
                name: name.into(),
                tensor,
                staged: None,
                requires_grad: false,
                bound_vars: Vec::new(),
            })),
        }
    }

    /// The parameter's unique name within its [`ParamStore`].
    pub fn name(&self) -> String {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .name
            .clone()
    }

    /// Whether this parameter participates in gradient computation and updates.
    pub fn requires_grad(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .requires_grad
    }

    /// Enable or disable gradient tracking for this parameter.
    pub fn set_requires_grad(&self, requires_grad: bool) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .requires_grad = requires_grad;
    }

    /// Tensor shape.
    pub fn shape(&self) -> Vec<usize> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .tensor
            .shape()
            .to_vec()
    }

    /// Tensor dtype.
    pub fn dtype(&self) -> DType {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .tensor
            .dtype()
    }

    /// Borrow the underlying tensor without cloning its storage handle.
    pub fn with_tensor<R>(&self, f: impl FnOnce(&Tensor) -> R) -> R {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        f(&guard.tensor)
    }

    /// Mutably borrow the underlying tensor.
    pub fn with_tensor_mut<R>(&self, f: impl FnOnce(&mut Tensor) -> R) -> R {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut guard.tensor)
    }

    /// Clone the underlying [`Tensor`] handle. Drop the returned handle before
    /// calling an optimizer step so the parameter remains uniquely owned.
    pub fn tensor(&self) -> Tensor {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .tensor
            .clone()
    }

    /// Replace the underlying tensor (e.g. when uploading to a device or
    /// updating BatchNorm running statistics).
    pub fn set_tensor(&self, tensor: Tensor) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.tensor = tensor;
    }

    /// Ensure this parameter's tensor is resident on `backend`, avoiding
    /// cloning or replacing tensors already on the target backend.
    pub(crate) fn to_device<B: Backend>(&self, backend: &B) -> Result<(), OjasError> {
        self.with_tensor_mut(|t| {
            let already_resident = match (backend.id(), t.device()) {
                (BackendId::Cpu, None) => true,
                (id, Some(dev)) => id == dev,
                _ => false,
            };
            if !already_resident {
                *t = backend.upload(t)?;
            }
            Ok(())
        })
    }

    /// Stable pointer identity for guarding against duplicate handles in a batch.
    pub(crate) fn identity_ptr(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }

    /// Lock the inner parameter state for batched in-place updates.
    pub(crate) fn lock_inner(&self) -> MutexGuard<'_, ParamInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Record a tape `Var` bound during forward execution.
    ///
    /// Any previously recorded `Var` handles from a different tape or an older
    /// tape generation are pruned before pushing, bounding memory usage to the
    /// active generation even when no optimizer drains this parameter.
    pub(crate) fn record_var(&self, var: Var) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let key = (var.tape_id(), var.generation());
        guard
            .bound_vars
            .retain(|v| (v.tape_id(), v.generation()) == key);
        guard.bound_vars.push(var);
    }

    /// Drain all tape `Var`s bound during the current forward pass.
    pub(crate) fn drain_vars(&self) -> Vec<Var> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut guard.bound_vars)
    }

    /// Clear all recorded tape `Var` bindings on this parameter.
    pub fn clear_bound_vars(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.bound_vars.clear();
    }

    /// Number of tape `Var` handles currently recorded on this parameter.
    pub fn bound_var_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .bound_vars
            .len()
    }

    /// Return the staged tensor if one is pending, otherwise the committed tensor.
    pub(crate) fn effective_tensor(&self) -> Tensor {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.staged.as_ref().unwrap_or(&guard.tensor).clone()
    }

    /// Stage a replacement tensor without mutating the committed tensor yet.
    pub(crate) fn stage_tensor(&self, tensor: Tensor) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.staged = Some(tensor);
    }

    /// Commit any staged replacement tensor into the parameter and clear the staging slot.
    pub(crate) fn commit_staged(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(tensor) = guard.staged.take() {
            guard.tensor = tensor;
        }
    }

    /// Discard any staged replacement tensor, leaving the committed tensor untouched.
    pub(crate) fn discard_staged(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.staged = None;
    }

    /// Whether `self` and `other` point to the same underlying parameter handle.
    pub(crate) fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

thread_local! {
    static ACTIVE_STAGING: RefCell<Option<Vec<Parameter>>> = const { RefCell::new(None) };
}

/// Stage `tensor` on `param` if a [`StagingTransaction`] is active on the current
/// thread, otherwise apply it immediately via [`Parameter::set_tensor`].
pub(crate) fn stage_or_apply(param: &Parameter, tensor: Tensor) {
    let staged = ACTIVE_STAGING.with(|cell| {
        let mut slot = cell.borrow_mut();
        if let Some(list) = slot.as_mut() {
            param.stage_tensor(tensor.clone());
            if !list.iter().any(|p| p.ptr_eq(param)) {
                list.push(param.clone());
            }
            true
        } else {
            false
        }
    });
    if !staged {
        param.set_tensor(tensor);
    }
}

/// RAII transaction guard for staging `BatchNorm2d` running-statistic updates
/// across micro-batches in [`crate::Trainer::step`].
///
/// Updates staged while this guard is alive are committed only when
/// [`StagingTransaction::commit`] is called; dropping the guard without
/// committing discards every staged update.
pub(crate) struct StagingTransaction {
    prev: Option<Vec<Parameter>>,
    committed: bool,
}

impl StagingTransaction {
    pub(crate) fn begin() -> Self {
        let prev = ACTIVE_STAGING.with(|cell| cell.borrow_mut().replace(Vec::new()));
        Self {
            prev,
            committed: false,
        }
    }

    pub(crate) fn commit(mut self) {
        let staged = ACTIVE_STAGING
            .with(|cell| std::mem::replace(&mut *cell.borrow_mut(), self.prev.take()));
        if let Some(params) = staged {
            for p in params {
                p.commit_staged();
            }
        }
        self.committed = true;
    }
}

impl Drop for StagingTransaction {
    fn drop(&mut self) {
        if !self.committed {
            let staged = ACTIVE_STAGING
                .with(|cell| std::mem::replace(&mut *cell.borrow_mut(), self.prev.take()));
            if let Some(params) = staged {
                for p in params {
                    p.discard_staged();
                }
            }
        }
    }
}

/// Ordered registry of named [`Parameter`]s with safetensors export/import.
#[derive(Clone, Debug, Default)]
pub struct ParamStore {
    params: Vec<Parameter>,
    index: BTreeMap<String, usize>,
}

impl ParamStore {
    /// Creates a new instance.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a trainable parameter, refusing duplicate names.
    pub fn register(
        &mut self,
        name: impl Into<String>,
        tensor: Tensor,
    ) -> Result<Parameter, OjasError> {
        let name = name.into();
        if self.index.contains_key(&name) {
            return Err(OjasError::OutOfRange {
                op: "ParamStore::register",
                detail: format!("duplicate parameter name '{name}'"),
            });
        }
        let param = Parameter::new(name.clone(), tensor);
        let idx = self.params.len();
        self.params.push(param.clone());
        self.index.insert(name, idx);
        Ok(param)
    }

    /// Register a non-trainable buffer (`requires_grad = false`), refusing duplicate names.
    pub fn register_buffer(
        &mut self,
        name: impl Into<String>,
        tensor: Tensor,
    ) -> Result<Parameter, OjasError> {
        let name = name.into();
        if self.index.contains_key(&name) {
            return Err(OjasError::OutOfRange {
                op: "ParamStore::register_buffer",
                detail: format!("duplicate parameter name '{name}'"),
            });
        }
        let param = Parameter::buffer(name.clone(), tensor);
        let idx = self.params.len();
        self.params.push(param.clone());
        self.index.insert(name, idx);
        Ok(param)
    }

    /// Look up a parameter or buffer by name.
    pub fn get(&self, name: &str) -> Option<&Parameter> {
        self.index.get(name).map(|&i| &self.params[i])
    }

    /// All registered parameters and buffers in registration order.
    pub fn all(&self) -> &[Parameter] {
        &self.params
    }

    /// All trainable (`requires_grad == true`) parameters in registration order.
    pub fn trainable(&self) -> Vec<Parameter> {
        self.params
            .iter()
            .filter(|p| p.requires_grad())
            .cloned()
            .collect()
    }

    /// Number of registered parameters and buffers.
    pub fn len(&self) -> usize {
        self.params.len()
    }

    /// Whether the store has no parameters.
    pub fn is_empty(&self) -> bool {
        self.params.is_empty()
    }

    /// Clear recorded tape `Var` bindings on every registered parameter and buffer.
    pub fn clear_bound_vars(&self) {
        for p in &self.params {
            p.clear_bound_vars();
        }
    }

    /// Upload every parameter and buffer in this store onto `backend`.
    /// Tensors already resident on `backend` are kept without cloning or replacing.
    pub fn to_device<B: Backend>(&self, backend: &B) -> Result<(), OjasError> {
        for p in &self.params {
            p.to_device(backend)?;
        }
        Ok(())
    }

    /// Export all parameters and buffers to a safetensors file via `ojas-io`.
    ///
    /// Device tensors are downloaded through `backend` into `budget`-charged
    /// staging buffers before encoding as little-endian `F32`.
    pub fn save_safetensors<B: Backend>(
        &self,
        backend: &B,
        path: &Path,
        metadata: &BTreeMap<String, String>,
    ) -> Result<(), OjasError> {
        let mut owned: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::with_capacity(self.params.len());
        let mut reservations = Vec::with_capacity(self.params.len());
        for p in &self.params {
            let name = p.name();
            let host = p.with_tensor(|t| backend.download(t))?;
            let shape: Vec<u64> = host.shape().iter().map(|&d| d as u64).collect();
            let values = host.f32_slice()?;
            let byte_len = values
                .len()
                .checked_mul(4)
                .ok_or_else(|| OjasError::OutOfRange {
                    op: "ParamStore::save_safetensors",
                    detail: format!("tensor '{name}' byte size overflows usize"),
                })?;
            let res = backend.budget().try_reserve(byte_len as u64)?;
            let mut bytes = Vec::with_capacity(byte_len);
            for &v in values {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            reservations.push(res);
            owned.push((name, shape, bytes));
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
        let meta_refs: Vec<(&str, &str)> = metadata
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let result =
            write_safetensors(path, &entries, &meta_refs).map_err(|e| OjasError::Backend {
                id: backend.id(),
                detail: format!("save_safetensors {}: {e}", path.display()),
            });
        drop(owned);
        drop(reservations);
        result
    }

    /// Load all registered parameters and buffers from a safetensors file,
    /// widening `BF16` and `F16` tensors to `F32` and validating shapes and
    /// finiteness all-or-nothing before mutating any parameter.
    pub fn load_safetensors<B: Backend>(
        &self,
        backend: &B,
        path: &Path,
        budget: &Budget,
    ) -> Result<(), OjasError> {
        let file = open_nofollow(path).map_err(|e| OjasError::Backend {
            id: backend.id(),
            detail: format!("load_safetensors {}: {e}", path.display()),
        })?;
        let st = SafeTensors::from_file(file).map_err(|e| OjasError::Backend {
            id: backend.id(),
            detail: format!("load_safetensors {}: {e}", path.display()),
        })?;
        let loaded = self.prepare_load_safetensors_from(
            backend,
            &st,
            path,
            budget,
            "ParamStore::load_safetensors",
        )?;
        self.apply_loaded(loaded);
        Ok(())
    }

    /// Load matching registered parameters and buffers from a safetensors file,
    /// widening `BF16` and `F16` tensors to `F32` and validating shapes and
    /// finiteness all-or-nothing before mutating any parameter.
    ///
    /// Unlike [`Self::load_safetensors`], missing keys and unexpected keys are
    /// reported in the returned [`LoadReport`] instead of returning an error.
    pub fn load_safetensors_non_strict<B: Backend>(
        &self,
        backend: &B,
        path: &Path,
        budget: &Budget,
    ) -> Result<LoadReport, OjasError> {
        const OP: &str = "ParamStore::load_safetensors_non_strict";
        let file = open_nofollow(path).map_err(|e| OjasError::Backend {
            id: backend.id(),
            detail: format!("{OP} {}: {e}", path.display()),
        })?;
        let st = SafeTensors::from_file(file).map_err(|e| OjasError::Backend {
            id: backend.id(),
            detail: format!("{OP} {}: {e}", path.display()),
        })?;
        let mut missing_keys = Vec::new();
        let mut loaded: Vec<(usize, Tensor)> = Vec::new();
        for (i, p) in self.params.iter().enumerate() {
            let name = p.name();
            if st.tensor_info(&name).is_err() {
                missing_keys.push(name);
                continue;
            }
            let expected_shape = p.shape();
            let placed = read_widened_tensor(backend, &st, &name, &expected_shape, budget, OP)?;
            loaded.push((i, placed));
        }
        let mut unexpected_keys: Vec<String> = st
            .names()
            .filter(|name| !self.index.contains_key(*name))
            .map(str::to_string)
            .collect();
        unexpected_keys.sort();
        self.apply_loaded(loaded);
        Ok(LoadReport {
            missing_keys,
            unexpected_keys,
        })
    }

    /// Validate and stage all registered parameters from an already-opened
    /// safetensors archive without mutating any parameter in place.
    pub(crate) fn prepare_load_safetensors_from<B: Backend>(
        &self,
        backend: &B,
        st: &SafeTensors<'_>,
        path: &Path,
        budget: &Budget,
        op: &'static str,
    ) -> Result<Vec<(usize, Tensor)>, OjasError> {
        let mut loaded: Vec<(usize, Tensor)> = Vec::with_capacity(self.params.len());
        for (i, p) in self.params.iter().enumerate() {
            let name = p.name();
            let expected_shape = p.shape();
            if st.tensor_info(&name).is_err() {
                return Err(OjasError::Shape {
                    op,
                    detail: format!("missing tensor '{name}' in {}", path.display()),
                });
            }
            let placed = read_widened_tensor(backend, st, &name, &expected_shape, budget, op)?;
            loaded.push((i, placed));
        }
        Ok(loaded)
    }

    /// Commit staged tensors produced by [`Self::prepare_load_safetensors_from`].
    pub(crate) fn apply_loaded(&self, loaded: Vec<(usize, Tensor)>) {
        for (i, tensor) in loaded {
            self.params[i].set_tensor(tensor);
        }
    }
}

/// Read one tensor from `st`, widening `BF16`/`F16` to `F32`, validating shape
/// and finiteness, charging all host staging memory to `budget`, and uploading
/// to `backend`.
fn read_widened_tensor<B: Backend>(
    backend: &B,
    st: &SafeTensors<'_>,
    name: &str,
    expected_shape: &[usize],
    budget: &Budget,
    op: &'static str,
) -> Result<Tensor, OjasError> {
    let expected_u64: Vec<u64> = expected_shape.iter().map(|&d| d as u64).collect();
    let info = st.tensor_info(name).map_err(|e| OjasError::Shape {
        op,
        detail: format!("missing tensor '{name}': {e}"),
    })?;
    if info.shape != expected_u64 {
        return Err(OjasError::Shape {
            op,
            detail: format!(
                "tensor '{name}': expected shape {expected_shape:?}, got {:?}",
                info.shape
            ),
        });
    }
    let host = match info.dtype {
        StDtype::F32 => {
            let tensor =
                Tensor::from_le_reader(expected_shape, DType::F32, budget, |offset, chunk| {
                    st.read_into(name, offset, chunk)
                        .map_err(|e| OjasError::Backend {
                            id: backend.id(),
                            detail: format!("{op} '{name}': {e}"),
                        })
                })?;
            if !tensor.f32_slice()?.iter().all(|v| v.is_finite()) {
                return Err(OjasError::NonFinite { op });
            }
            tensor
        }
        StDtype::BF16 | StDtype::F16 => {
            let num_elems: u64 = expected_shape
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
                .ok_or_else(|| OjasError::OutOfRange {
                    op,
                    detail: format!("tensor '{name}' element count overflows u64"),
                })?;
            // Charge temporary host staging memory (raw half-width buffer + decoded Vec<f32>).
            let staging_bytes = num_elems
                .checked_mul(6)
                .ok_or_else(|| OjasError::OutOfRange {
                    op,
                    detail: format!("tensor '{name}' staging size overflows u64"),
                })?;
            let _staging = budget.try_reserve(staging_bytes)?;
            let (_shape, values) = st.read_f32_widened(name).map_err(|e| OjasError::Backend {
                id: backend.id(),
                detail: format!("{op} '{name}': {e}"),
            })?;
            if !values.iter().all(|v| v.is_finite()) {
                return Err(OjasError::NonFinite { op });
            }
            let tensor = Tensor::from_f32(&values, expected_shape, budget)?;
            drop(values);
            drop(_staging);
            tensor
        }
        other => {
            return Err(OjasError::Backend {
                id: backend.id(),
                detail: format!(
                    "{op} '{name}': unsupported dtype {other:?} (expected F32, BF16, or F16)"
                ),
            });
        }
    };
    backend.upload(&host)
}
