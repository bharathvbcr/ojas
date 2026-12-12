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
use std::sync::{Arc, Mutex};

use ojas_autograd::Var;
use ojas_core::{bf16_to_f32, f32_to_bf16, Backend, Budget, DType, OjasError, Tensor};
use ojas_io::{encode_f32_as, write_safetensors, SafeTensors, StDtype, TensorOut, TensorSource};

/// Summary returned by [`ParamStore::load_safetensors_partial`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LoadReport {
    /// Parameter names present in the file and loaded into the store.
    pub loaded: Vec<String>,
    /// Parameter names registered in the store that were absent from the file.
    pub missing: Vec<String>,
    /// Tensor names present in the file that are not registered in the store.
    pub unexpected: Vec<String>,
}

fn host_tensor_to_f32(host: &Tensor) -> Result<Vec<f32>, OjasError> {
    match host.dtype() {
        DType::F32 => host.to_f32_vec(),
        DType::Bf16 => Ok(host
            .bf16_slice()?
            .iter()
            .map(|&bits| bf16_to_f32(bits))
            .collect()),
        other => Err(OjasError::Dtype {
            op: "ParamStore::save_safetensors",
            expected: DType::F32,
            got: other,
        }),
    }
}

fn f32_to_host_tensor(
    values: &[f32],
    shape: &[usize],
    dtype: DType,
    budget: &Budget,
) -> Result<Tensor, OjasError> {
    match dtype {
        DType::F32 => Tensor::from_f32(values, shape, budget),
        DType::Bf16 => {
            let bits: Vec<u16> = values.iter().map(|&v| f32_to_bf16(v)).collect();
            Tensor::from_bf16_bits(&bits, shape, budget)
        }
        other => Err(OjasError::Dtype {
            op: "ParamStore::load_safetensors",
            expected: DType::F32,
            got: other,
        }),
    }
}

#[derive(Debug)]
struct ParamInner {
    name: String,
    tensor: Tensor,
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

    /// Upload every parameter and buffer in this store onto `backend`.
    /// On `CpuBackend`, tensors already on the host are kept without copying.
    pub fn to_device<B: Backend>(&self, backend: &B) -> Result<(), OjasError> {
        for p in &self.params {
            let uploaded = p.with_tensor(|t| backend.upload(t))?;
            p.set_tensor(uploaded);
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
        self.save_safetensors_with_dtype(backend, path, metadata, StDtype::F32)
    }

    /// Export all parameters and buffers to a safetensors file encoded in
    /// `dtype` (`StDtype::F32` or `StDtype::BF16`).
    pub fn save_safetensors_with_dtype<B: Backend>(
        &self,
        backend: &B,
        path: &Path,
        metadata: &BTreeMap<String, String>,
        dtype: StDtype,
    ) -> Result<(), OjasError> {
        if !matches!(dtype, StDtype::F32 | StDtype::BF16) {
            return Err(OjasError::OutOfRange {
                op: "ParamStore::save_safetensors_with_dtype",
                detail: format!("unsupported export dtype {dtype:?}; expected F32 or BF16"),
            });
        }
        let mut owned: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::with_capacity(self.params.len());
        for p in &self.params {
            let name = p.name();
            let host = p.with_tensor(|t| backend.download(t))?;
            let shape: Vec<u64> = host.shape().iter().map(|&d| d as u64).collect();
            let values = host_tensor_to_f32(&host)?;
            let bytes = encode_f32_as(dtype, &values).map_err(|e| OjasError::Backend {
                id: backend.id(),
                detail: format!("save_safetensors encode '{name}': {e}"),
            })?;
            owned.push((name, shape, bytes));
        }
        let entries: Vec<TensorOut<'_>> = owned
            .iter()
            .map(|(name, shape, bytes)| TensorOut {
                name: name.as_str(),
                dtype,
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

    /// Load all registered parameters and buffers from a safetensors file
    /// (supporting `F32`, `BF16`, and `F16` tensors widened to each parameter's
    /// target dtype), validating shapes and finiteness before mutating any
    /// parameter.
    pub fn load_safetensors<B: Backend>(
        &self,
        backend: &B,
        path: &Path,
        budget: &Budget,
    ) -> Result<(), OjasError> {
        self.load_safetensors_partial(backend, path, budget, true)
            .map(|_| ())
    }

    /// Load parameters and buffers from a safetensors file with configurable
    /// `strict` key matching.
    ///
    /// Reads `F32`, `BF16`, and `F16` tensors via
    /// [`SafeTensors::read_f32_widened`], converts into each parameter's target
    /// dtype charged to `budget`, and validates shapes and finiteness
    /// all-or-nothing before mutating any parameter. When `strict` is `false`,
    /// missing keys are skipped and recorded in [`LoadReport::missing`].
    pub fn load_safetensors_partial<B: Backend>(
        &self,
        backend: &B,
        path: &Path,
        budget: &Budget,
        strict: bool,
    ) -> Result<LoadReport, OjasError> {
        let st = SafeTensors::open(path).map_err(|e| OjasError::Backend {
            id: backend.id(),
            detail: format!("load_safetensors {}: {e}", path.display()),
        })?;
        let mut loaded: Vec<(usize, Tensor)> = Vec::with_capacity(self.params.len());
        let mut report = LoadReport::default();
        for (i, p) in self.params.iter().enumerate() {
            let name = p.name();
            let expected_shape = p.shape();
            let target_dtype = p.dtype();
            let expected_u64: Vec<u64> = expected_shape.iter().map(|&d| d as u64).collect();
            let info = match st.tensor_info(&name) {
                Ok(info) => info,
                Err(e) => {
                    if strict {
                        return Err(OjasError::Shape {
                            op: "ParamStore::load_safetensors",
                            detail: format!("missing tensor '{name}' in {}: {e}", path.display()),
                        });
                    }
                    report.missing.push(name);
                    continue;
                }
            };
            if info.shape != expected_u64 {
                return Err(OjasError::Shape {
                    op: "ParamStore::load_safetensors",
                    detail: format!(
                        "tensor '{name}': expected shape {expected_shape:?}, got {:?}",
                        info.shape
                    ),
                });
            }
            let (_shape, values) = st.read_f32_widened(&name).map_err(|e| OjasError::Backend {
                id: backend.id(),
                detail: format!("load_safetensors '{name}': {e}"),
            })?;
            if !values.iter().all(|v| v.is_finite()) {
                return Err(OjasError::NonFinite {
                    op: "ParamStore::load_safetensors",
                });
            }
            let host = f32_to_host_tensor(&values, &expected_shape, target_dtype, budget)?;
            let placed = backend.upload(&host)?;
            loaded.push((i, placed));
            report.loaded.push(name);
        }
        for name in st.names() {
            if !self.index.contains_key(name) {
                report.unexpected.push(name.to_string());
            }
        }
        for (i, tensor) in loaded {
            self.params[i].set_tensor(tensor);
        }
        Ok(report)
    }
}
