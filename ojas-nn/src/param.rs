//! Parameters and named parameter storage with safetensors checkpointing.
//!
//! [`Parameter`] is a cheap-to-clone thread-safe handle (`Arc<Mutex<...>>`)
//! over a uniquely owned [`Tensor`]. Cloning a `Parameter` shares the handle
//! without cloning the underlying `Tensor` storage, so after
//! [`ojas_autograd::Tape::clear`] drops the tape's forward clones, every
//! parameter's `Tensor` has storage refcount 1 and can be updated in place by
//! an optimizer without hitting shared-ownership refusal.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};

use ojas_autograd::Var;
use ojas_core::{Backend, BackendId, Budget, DType, OjasError, Tensor};
use ojas_io::{encode_f32_as, write_safetensors, SafeTensors, StDtype, TensorOut, TensorSource};

#[derive(Debug)]
pub(crate) struct ParamInner {
    name: String,
    pub(crate) tensor: Tensor,
    requires_grad: bool,
    /// Tape `Var`s bound to this parameter during the current forward pass.
    /// Drained by `extract_grads_and_clear` before `Tape::clear()`.
    bound_vars: Vec<Var>,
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

    /// Backend device holding this parameter's tensor, or `None` if on the host.
    pub fn device(&self) -> Option<BackendId> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .tensor
            .device()
    }

    /// Lock the inner parameter state for batched in-place optimizer updates.
    pub(crate) fn lock_inner(&self) -> MutexGuard<'_, ParamInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Stable identity of the underlying `Arc` for duplicate-handle detection.
    pub(crate) fn ptr_id(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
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

    /// Record a tape `Var` bound during forward execution.
    pub(crate) fn record_var(&self, var: Var) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.bound_vars.push(var);
    }

    /// Drain all tape `Var`s bound during the current forward pass.
    pub(crate) fn drain_vars(&self) -> Vec<Var> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut guard.bound_vars)
    }
}

/// Ordered registry of named [`Parameter`]s with safetensors export/import.
#[derive(Clone, Debug, Default)]
pub struct ParamStore {
    params: Vec<Parameter>,
    index: BTreeMap<String, usize>,
}

impl ParamStore {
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

    /// Register a trainable parameter, placing `tensor` onto `backend` before
    /// storing it (no-op on `CpuBackend` or if already resident on `backend`).
    pub fn register_on<B: Backend>(
        &mut self,
        backend: &B,
        name: impl Into<String>,
        tensor: Tensor,
    ) -> Result<Parameter, OjasError> {
        let name = name.into();
        if self.index.contains_key(&name) {
            return Err(OjasError::OutOfRange {
                op: "ParamStore::register_on",
                detail: format!("duplicate parameter name '{name}'"),
            });
        }
        let placed = place_for_backend("ParamStore::register_on", backend, tensor)?;
        self.register(name, placed)
    }

    /// Register a non-trainable buffer (`requires_grad = false`), placing
    /// `tensor` onto `backend` before storing it (no-op on `CpuBackend` or if
    /// already resident on `backend`).
    pub fn register_buffer_on<B: Backend>(
        &mut self,
        backend: &B,
        name: impl Into<String>,
        tensor: Tensor,
    ) -> Result<Parameter, OjasError> {
        let name = name.into();
        if self.index.contains_key(&name) {
            return Err(OjasError::OutOfRange {
                op: "ParamStore::register_buffer_on",
                detail: format!("duplicate parameter name '{name}'"),
            });
        }
        let placed = place_for_backend("ParamStore::register_buffer_on", backend, tensor)?;
        self.register_buffer(name, placed)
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

    /// Upload every parameter and non-trainable buffer (such as `BatchNorm2d`
    /// running statistics) in this store onto `backend` all-or-nothing.
    ///
    /// On `CpuBackend`, tensors already on the host are kept without copying.
    /// On device backends, tensors already resident on `backend` are skipped
    /// without redundant uploads.
    pub fn to_device<B: Backend>(&self, backend: &B) -> Result<(), OjasError> {
        let expected = (backend.id() != BackendId::Cpu).then_some(backend.id());
        let mut staged: Vec<(usize, Tensor)> = Vec::new();
        for (i, p) in self.params.iter().enumerate() {
            let uploaded = p.with_tensor(|t| -> Result<Option<Tensor>, OjasError> {
                if t.device() == expected {
                    return Ok(None);
                }
                if expected.is_none() {
                    return Err(OjasError::Placement {
                        op: "ParamStore::to_device",
                        expected: None,
                        found: t.device(),
                    });
                }
                Ok(Some(backend.upload(t)?))
            })?;
            if let Some(tensor) = uploaded {
                staged.push((i, tensor));
            }
        }
        for (i, tensor) in staged {
            self.params[i].set_tensor(tensor);
        }
        Ok(())
    }

    /// Verify that every registered parameter and buffer in this store is
    /// resident on `backend` (host for `CpuBackend`, `Some(backend.id())` for
    /// device backends).
    pub fn verify_on_device<B: Backend>(&self, backend: &B) -> Result<(), OjasError> {
        let expected = (backend.id() != BackendId::Cpu).then_some(backend.id());
        for p in &self.params {
            let found = p.device();
            if found != expected {
                return Err(OjasError::Placement {
                    op: "ParamStore::verify_on_device",
                    expected,
                    found,
                });
            }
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
        for p in &self.params {
            let name = p.name();
            let host = p.with_tensor(|t| backend.download(t))?;
            let shape: Vec<u64> = host.shape().iter().map(|&d| d as u64).collect();
            let values = host.to_f32_vec()?;
            let bytes = encode_f32_as(StDtype::F32, &values).map_err(|e| OjasError::Backend {
                id: backend.id(),
                detail: format!("save_safetensors encode '{name}': {e}"),
            })?;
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
        write_safetensors(path, &entries, &meta_refs).map_err(|e| OjasError::Backend {
            id: backend.id(),
            detail: format!("save_safetensors {}: {e}", path.display()),
        })
    }

    /// Load all registered parameters and buffers from a safetensors file,
    /// validating shapes and finiteness before mutating any parameter.
    pub fn load_safetensors<B: Backend>(
        &self,
        backend: &B,
        path: &Path,
        budget: &Budget,
    ) -> Result<(), OjasError> {
        let st = SafeTensors::open(path).map_err(|e| OjasError::Backend {
            id: backend.id(),
            detail: format!("load_safetensors {}: {e}", path.display()),
        })?;
        let mut loaded: Vec<(usize, Tensor)> = Vec::with_capacity(self.params.len());
        for (i, p) in self.params.iter().enumerate() {
            let name = p.name();
            let expected_shape = p.shape();
            let expected_u64: Vec<u64> = expected_shape.iter().map(|&d| d as u64).collect();
            let info = st.tensor_info(&name).map_err(|e| OjasError::Shape {
                op: "ParamStore::load_safetensors",
                detail: format!("missing tensor '{name}' in {}: {e}", path.display()),
            })?;
            if info.shape != expected_u64 {
                return Err(OjasError::Shape {
                    op: "ParamStore::load_safetensors",
                    detail: format!(
                        "tensor '{name}': expected shape {expected_shape:?}, got {:?}",
                        info.shape
                    ),
                });
            }
            let (_shape, values) = st.read_f32(&name).map_err(|e| OjasError::Backend {
                id: backend.id(),
                detail: format!("load_safetensors '{name}': {e}"),
            })?;
            if !values.iter().all(|v| v.is_finite()) {
                return Err(OjasError::NonFinite {
                    op: "ParamStore::load_safetensors",
                });
            }
            let host = Tensor::from_f32(&values, &expected_shape, budget)?;
            let placed = backend.upload(&host)?;
            loaded.push((i, placed));
        }
        for (i, tensor) in loaded {
            self.params[i].set_tensor(tensor);
        }
        Ok(())
    }
}

fn place_for_backend<B: Backend>(
    op: &'static str,
    backend: &B,
    tensor: Tensor,
) -> Result<Tensor, OjasError> {
    let expected = (backend.id() != BackendId::Cpu).then_some(backend.id());
    if tensor.device() == expected {
        return Ok(tensor);
    }
    if expected.is_none() {
        return Err(OjasError::Placement {
            op,
            expected: None,
            found: tensor.device(),
        });
    }
    backend.upload(&tensor)
}
