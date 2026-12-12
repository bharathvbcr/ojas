//! Pluggable fail-closed accelerator registry keyed by [`Device`] and
//! [`BackendId`].
//!
//! Every session backend — built-in (`Cpu`, `Metal`, `Vulkan`/wgpu, `Hip`) or
//! out-of-tree (`Cuda`, `Hip`, `Tpu`, `Trainium`, or any other accelerator) —
//! is opened through a [`BackendFactory`] registered here.
//!
//! Policy:
//! - **Fail-closed**: an unregistered [`Device`] or [`BackendId`] is refused
//!   without ever falling back to [`Device::Cpu`].
//! - **Native `BackendInt`**: every opened non-CPU backend must report
//!   `"argmax_rows"` and `"topk_rows"` in [`Backend::capabilities`] so it does
//!   not inherit `ojas-core`'s host-download fallback.
//! - **Budget / CancelSlot / ErrorKind**: every factory opens charging the
//!   caller's [`Budget`] (cutting to the device's [`MemoryProbe`] room via
//!   `rebudget`), polls cancel checks on a short-lived open thread, and
//!   preserves typed `OjasError` / `DeviceError` mappings.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, RwLock};

use ojas_core::{Backend, BackendId, Budget, Numerics};
use ojas_cpu::CpuBackend;
use ojas_device::{Device, DeviceError, MemoryProbe};

/// Options passed to [`BackendFactory::open_with_opts`] when opening a session
/// backend.
#[derive(Clone, Debug)]
pub struct BackendOpenOpts {
    pub budget: Budget,
    /// Worker thread count (used by `Device::Cpu`; ignored by accelerators).
    pub threads: usize,
    /// Optional numerics override (used by `Device::Cpu`; refused for others).
    pub numerics: Option<Numerics>,
}

impl BackendOpenOpts {
    pub fn with_budget(budget: Budget) -> Self {
        Self {
            budget,
            threads: 1,
            numerics: None,
        }
    }
}

type RebudgetFn = Box<dyn FnOnce(Budget) -> Arc<dyn Backend + Send + Sync> + Send>;

/// A backend opened through the registry, together with its optional memory
/// probe and budget-rebind hook.
pub struct OpenedBackend {
    pub device: Device,
    pub backend_id: BackendId,
    pub backend: Arc<dyn Backend + Send + Sync>,
    pub probe: Option<Arc<dyn MemoryProbe + Send + Sync>>,
    pub defers_faults: bool,
    rebudget_fn: Option<RebudgetFn>,
}

impl OpenedBackend {
    /// Construct an [`OpenedBackend`] from its parts.
    pub fn new(
        device: Device,
        backend_id: BackendId,
        backend: Arc<dyn Backend + Send + Sync>,
        probe: Option<Box<dyn MemoryProbe + Send + Sync>>,
        defers_faults: bool,
        rebudget_fn: Option<RebudgetFn>,
    ) -> Self {
        Self {
            device,
            backend_id,
            backend,
            probe: probe.map(Arc::from),
            defers_faults,
            rebudget_fn,
        }
    }

    /// Rebind the opened backend to a smaller planned `budget`, keeping the
    /// same device context and memory probe.
    pub fn rebudget(mut self, budget: Budget) -> Self {
        if let Some(f) = self.rebudget_fn.take() {
            self.backend = f(budget);
        }
        self
    }
}

/// Pluggable factory for registering a [`Backend`] and optional [`MemoryProbe`]
/// for any [`Device`] kind.
///
/// Out-of-tree plugins (such as CUDA, TPU/XLA, or Trainium/Neuron) implement
/// this trait and register it at process startup with
/// [`register_backend_factory`].
pub trait BackendFactory: Send + Sync + 'static {
    /// The device kind this factory serves.
    fn device(&self) -> Device;

    /// The [`BackendId`] corresponding to [`Self::device`]. Defaults to
    /// `self.device().backend_id()`.
    fn backend_id(&self) -> BackendId {
        self.device().backend_id()
    }

    /// Open a backend instance charging `budget`.
    fn open(&self, budget: Budget) -> Result<Arc<dyn Backend + Send + Sync>, DeviceError>;

    /// Open a backend instance with full [`BackendOpenOpts`]. Defaults to
    /// calling [`Self::open`] with `opts.budget`.
    fn open_with_opts(
        &self,
        opts: BackendOpenOpts,
    ) -> Result<Arc<dyn Backend + Send + Sync>, DeviceError> {
        self.open(opts.budget)
    }

    /// Optional [`MemoryProbe`] for session budget planning
    /// (`ResourcePlan::derive`). Returning `Ok(None)` keeps the caller's
    /// budget (already validated against the process ceiling).
    fn memory_probe(
        &self,
        _backend: &(dyn Backend + Send + Sync),
    ) -> Result<Option<Box<dyn MemoryProbe + Send + Sync>>, String> {
        Ok(None)
    }

    /// Rebind an opened backend to a smaller planned `budget`. Backends that
    /// share device state across budgets override this; the default keeps
    /// `backend` as-is.
    fn rebudget(
        &self,
        backend: Arc<dyn Backend + Send + Sync>,
        _budget: Budget,
    ) -> Arc<dyn Backend + Send + Sync> {
        backend
    }

    /// Whether this backend defers non-finite or device-lost faults until
    /// `sync()` (true for accelerators, false for CPU).
    fn defers_faults(&self) -> bool {
        self.device() != Device::Cpu
    }

    /// Error context prefix used when formatting `DeviceError`s from open.
    fn error_context(&self) -> &'static str {
        "load"
    }

    /// Open the backend together with its memory probe and rebudget hook.
    /// Built-in factories override this to capture concrete handles without
    /// downcasting; external factories inherit the default implementation.
    fn open_session(self: Arc<Self>, opts: BackendOpenOpts) -> Result<OpenedBackend, String> {
        let device = self.device();
        let backend_id = self.backend_id();
        let defers_faults = self.defers_faults();
        let ctx = self.error_context();
        let backend = self
            .open_with_opts(opts)
            .map_err(|err| crate::device_error(ctx, &err))?;
        let probe = self.memory_probe(backend.as_ref())?;
        let factory = Arc::clone(&self);
        let for_rebudget = Arc::clone(&backend);
        let rebudget_fn: RebudgetFn = Box::new(move |b| factory.rebudget(for_rebudget, b));
        Ok(OpenedBackend::new(
            device,
            backend_id,
            backend,
            probe,
            defers_faults,
            Some(rebudget_fn),
        ))
    }
}

/// Built-in CPU factory.
struct CpuFactory;

impl BackendFactory for CpuFactory {
    fn device(&self) -> Device {
        Device::Cpu
    }

    fn open(&self, budget: Budget) -> Result<Arc<dyn Backend + Send + Sync>, DeviceError> {
        Ok(Arc::new(CpuBackend::new(budget)))
    }

    fn defers_faults(&self) -> bool {
        false
    }

    fn open_session(self: Arc<Self>, opts: BackendOpenOpts) -> Result<OpenedBackend, String> {
        let cpu = if opts.threads <= 1 {
            CpuBackend::new(opts.budget)
        } else {
            let cpu = CpuBackend::with_threads(opts.budget, opts.threads)
                .map_err(|e| crate::ojas_error("load", &e))?;
            // Every worker exists before the session does: a spawn failure
            // refuses the load, not a later step.
            cpu.start_workers()
                .map_err(|e| crate::ojas_error("load", &e))?;
            cpu
        };
        let cpu = match opts.numerics {
            Some(n) => cpu.with_numerics(n),
            None => cpu,
        };
        Ok(OpenedBackend::new(
            Device::Cpu,
            BackendId::Cpu,
            Arc::new(cpu),
            None,
            false,
            None,
        ))
    }
}

/// Built-in Metal factory (macOS only).
#[cfg(target_os = "macos")]
struct MetalFactory;

#[cfg(target_os = "macos")]
impl BackendFactory for MetalFactory {
    fn device(&self) -> Device {
        Device::Metal
    }

    fn error_context(&self) -> &'static str {
        "metal"
    }

    fn open(&self, budget: Budget) -> Result<Arc<dyn Backend + Send + Sync>, DeviceError> {
        let backend = ojas_metal::MetalBackend::new(budget).map_err(|e| DeviceError::Init {
            kind: Device::Metal,
            detail: e.to_string(),
        })?;
        Ok(Arc::new(backend))
    }

    fn open_session(self: Arc<Self>, opts: BackendOpenOpts) -> Result<OpenedBackend, String> {
        let backend = ojas_metal::MetalBackend::new(opts.budget)
            .map_err(|err| crate::ojas_error("metal", &err))?;
        let mem = backend
            .memory()
            .map_err(|err| crate::ojas_error("metal", &err))?;
        let for_rebudget = backend.clone();
        let rebudget_fn: RebudgetFn = Box::new(move |b| Arc::new(for_rebudget.with_budget(b)));
        Ok(OpenedBackend::new(
            Device::Metal,
            BackendId::Metal,
            Arc::new(backend),
            Some(Box::new(mem)),
            true,
            Some(rebudget_fn),
        ))
    }
}

/// Built-in wgpu (Vulkan/Metal/DX12) factory.
struct WgpuFactory;

impl BackendFactory for WgpuFactory {
    fn device(&self) -> Device {
        Device::Vulkan
    }

    fn error_context(&self) -> &'static str {
        "wgpu"
    }

    fn open(&self, budget: Budget) -> Result<Arc<dyn Backend + Send + Sync>, DeviceError> {
        let backend = ojas_wgpu::WgpuBackend::open(budget)?;
        Ok(Arc::new(backend))
    }

    fn open_session(self: Arc<Self>, opts: BackendOpenOpts) -> Result<OpenedBackend, String> {
        let backend = ojas_wgpu::WgpuBackend::open(opts.budget)
            .map_err(|err| crate::device_error("wgpu", &err))?;
        let mem = backend.context().memory();
        let ctx = backend.context().clone();
        let rebudget_fn: RebudgetFn =
            Box::new(move |b| Arc::new(ojas_wgpu::WgpuBackend::with_context(ctx, b)));
        Ok(OpenedBackend::new(
            Device::Vulkan,
            BackendId::Wgpu,
            Arc::new(backend),
            Some(Box::new(mem)),
            true,
            Some(rebudget_fn),
        ))
    }
}

/// Built-in ROCm HIP factory (when compiled with `--features hip`).
#[cfg(feature = "hip")]
struct HipFactory;

#[cfg(feature = "hip")]
impl BackendFactory for HipFactory {
    fn device(&self) -> Device {
        Device::Hip
    }

    fn error_context(&self) -> &'static str {
        "hip"
    }

    fn open(&self, budget: Budget) -> Result<Arc<dyn Backend + Send + Sync>, DeviceError> {
        let backend = ojas_hip::HipBackend::open(budget)?;
        Ok(Arc::new(backend))
    }

    fn open_session(self: Arc<Self>, opts: BackendOpenOpts) -> Result<OpenedBackend, String> {
        let backend = ojas_hip::HipBackend::open(opts.budget)
            .map_err(|err| crate::device_error("hip", &err))?;
        let mem = backend
            .memory()
            .map_err(|err| crate::device_error("hip", &err))?;
        let for_rebudget = backend.clone();
        let rebudget_fn: RebudgetFn = Box::new(move |b| Arc::new(for_rebudget.with_budget(b)));
        Ok(OpenedBackend::new(
            Device::Hip,
            BackendId::Hip,
            Arc::new(backend),
            Some(Box::new(mem)),
            true,
            Some(rebudget_fn),
        ))
    }
}

struct Registry {
    by_device: HashMap<Device, Arc<dyn BackendFactory>>,
    by_backend_id: HashMap<BackendId, Arc<dyn BackendFactory>>,
}

impl Registry {
    fn new_builtin() -> Self {
        let mut reg = Self {
            by_device: HashMap::new(),
            by_backend_id: HashMap::new(),
        };
        reg.insert_builtin(Arc::new(CpuFactory));
        #[cfg(target_os = "macos")]
        reg.insert_builtin(Arc::new(MetalFactory));
        reg.insert_builtin(Arc::new(WgpuFactory));
        #[cfg(feature = "hip")]
        reg.insert_builtin(Arc::new(HipFactory));
        reg
    }

    fn insert_builtin(&mut self, factory: Arc<dyn BackendFactory>) {
        let device = factory.device();
        let id = factory.backend_id();
        self.by_device.insert(device, Arc::clone(&factory));
        self.by_backend_id.insert(id, factory);
    }
}

static REGISTRY: LazyLock<RwLock<Registry>> =
    LazyLock::new(|| RwLock::new(Registry::new_builtin()));

fn is_protected_builtin(device: Device) -> bool {
    match device {
        Device::Cpu | Device::Metal | Device::Vulkan => true,
        #[cfg(feature = "hip")]
        Device::Hip => true,
        _ => false,
    }
}

/// Register a [`BackendFactory`] for its [`Device`] and [`BackendId`].
///
/// Refuses overwriting built-in devices and refuses overwriting an already
/// registered device (call [`unregister_backend_factory`] first to replace it).
pub fn register_backend_factory(factory: Arc<dyn BackendFactory>) -> Result<(), String> {
    let device = factory.device();
    let backend_id = factory.backend_id();
    if is_protected_builtin(device) {
        return Err(format!(
            "backend registry: built-in device {device:?} cannot be replaced"
        ));
    }
    if backend_id != device.backend_id() {
        return Err(format!(
            "backend registry: factory device {device:?} maps to {:?}, not {backend_id:?}",
            device.backend_id()
        ));
    }
    let mut reg = REGISTRY.write().unwrap_or_else(|e| e.into_inner());
    if reg.by_device.contains_key(&device) || reg.by_backend_id.contains_key(&backend_id) {
        return Err(format!(
            "backend registry: device {device:?} ({backend_id:?}) already has a registered factory"
        ));
    }
    reg.by_device.insert(device, Arc::clone(&factory));
    reg.by_backend_id.insert(backend_id, factory);
    Ok(())
}

/// Remove and return any registered external [`BackendFactory`] for `device`.
/// Built-in factories cannot be unregistered and return `None`.
pub fn unregister_backend_factory(device: Device) -> Option<Arc<dyn BackendFactory>> {
    if is_protected_builtin(device) {
        return None;
    }
    let mut reg = REGISTRY.write().unwrap_or_else(|e| e.into_inner());
    let removed = reg.by_device.remove(&device)?;
    reg.by_backend_id.remove(&removed.backend_id());
    Some(removed)
}

/// Whether a factory is currently registered for `device`.
pub fn has_backend_factory(device: Device) -> bool {
    let reg = REGISTRY.read().unwrap_or_else(|e| e.into_inner());
    reg.by_device.contains_key(&device)
}

/// Whether a factory is currently registered for `backend_id`.
pub fn has_backend_id(backend_id: BackendId) -> bool {
    let reg = REGISTRY.read().unwrap_or_else(|e| e.into_inner());
    reg.by_backend_id.contains_key(&backend_id)
}

/// Look up the factory registered for `device`, if any.
pub(crate) fn lookup_device(device: Device) -> Option<Arc<dyn BackendFactory>> {
    let reg = REGISTRY.read().unwrap_or_else(|e| e.into_inner());
    reg.by_device.get(&device).cloned()
}

/// Verify that a non-CPU backend natively implements `BackendInt`
/// (`argmax_rows` and `topk_rows`) rather than inheriting `ojas-core`'s
/// host-download fallback.
pub(crate) fn verify_native_backend_int(
    device: Device,
    backend: &(dyn Backend + Send + Sync),
) -> Result<(), DeviceError> {
    if device == Device::Cpu {
        return Ok(());
    }
    let caps = backend.capabilities();
    if !caps.supports("argmax_rows") || !caps.supports("topk_rows") {
        return Err(DeviceError::Unsupported {
            kind: device,
            detail: "registered non-CPU backend must natively implement BackendInt \
                     (argmax_rows and topk_rows)"
                .to_string(),
        });
    }
    Ok(())
}

/// Open `device` through the registry, failing closed if no factory is
/// registered. Non-CPU opens run on a short-lived thread polling `check` so
/// cancellation returns immediately.
pub(crate) fn open_device(
    device: Device,
    opts: BackendOpenOpts,
    mut check: impl FnMut() -> Result<(), String>,
) -> Result<OpenedBackend, String> {
    let Some(factory) = lookup_device(device) else {
        check()?;
        return Err(unregistered_device_error(device));
    };
    if device == Device::Cpu {
        return factory.open_session(opts);
    }
    let ctx = factory.error_context();
    let label = match device {
        Device::Metal => "metal",
        Device::Vulkan => "wgpu",
        Device::Hip => "hip",
        Device::Cuda => "cuda",
        Device::Tpu => "tpu",
        Device::Trainium => "trainium",
        Device::Cpu => "cpu",
    };
    let opened = crate::owner::open_on_thread(
        label,
        move || {
            let opened = factory.open_session(opts)?;
            verify_native_backend_int(device, opened.backend.as_ref())
                .map_err(|err| crate::device_error(ctx, &err))?;
            Ok(opened)
        },
        check,
    )?;
    Ok(opened)
}

/// Fail-closed error message when `device` has no registered factory.
pub(crate) fn unregistered_device_error(device: Device) -> String {
    match device {
        Device::Metal => "metal: Metal requires macOS".to_string(),
        Device::Cuda => crate::load::CUDA_REFUSED.to_string(),
        Device::Hip => crate::load::HIP_REFUSED.to_string(),
        Device::Tpu => crate::load::TPU_REFUSED.to_string(),
        Device::Trainium => crate::load::TRAINIUM_REFUSED.to_string(),
        other => format!("load: device {other:?} is not registered"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_core::{
        AdamWConfig, BackendCapabilities, BackendCore, BackendFloat, BackendInt, BackendModule,
        CeChunk, CeGrads, LinearCe, MuonNs5Config, OjasError, PerHeadGateGrad, Tensor,
        ValueResidualGrad,
    };

    struct MockFactory {
        device: Device,
        backend_id: BackendId,
    }

    impl BackendFactory for MockFactory {
        fn device(&self) -> Device {
            self.device
        }

        fn backend_id(&self) -> BackendId {
            self.backend_id
        }

        fn open(&self, budget: Budget) -> Result<Arc<dyn Backend + Send + Sync>, DeviceError> {
            Ok(Arc::new(CpuBackend::new(budget)))
        }
    }

    /// A backend that deliberately omits `argmax_rows` and `topk_rows` from
    /// its reported capabilities, to verify fail-closed `BackendInt` checking.
    #[derive(Clone)]
    struct NoIntOpsBackend(CpuBackend);

    impl BackendCore for NoIntOpsBackend {
        fn id(&self) -> BackendId {
            BackendId::Tpu
        }
        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities {
                supported_ops: &["linear_forward"],
                exact_ops: &[],
            }
        }
        fn budget(&self) -> &Budget {
            self.0.budget()
        }
        fn upload(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
            self.0.upload(tensor)
        }
        fn download(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
            self.0.download(tensor)
        }
        fn sync(&self) -> Result<(), OjasError> {
            self.0.sync()
        }
    }

    impl BackendFloat for NoIntOpsBackend {
        fn silu_forward(&self, x: &Tensor) -> Result<Tensor, OjasError> {
            self.0.silu_forward(x)
        }
        fn silu_backward(&self, x: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
            self.0.silu_backward(x, grad_output)
        }
        fn mul_forward(&self, x: &Tensor, y: &Tensor) -> Result<Tensor, OjasError> {
            self.0.mul_forward(x, y)
        }
        fn mul_backward(
            &self,
            x: &Tensor,
            y: &Tensor,
            grad_output: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            self.0.mul_backward(x, y, grad_output)
        }
        fn residual_add_forward(&self, x: &Tensor, y: &Tensor) -> Result<Tensor, OjasError> {
            self.0.residual_add_forward(x, y)
        }
        fn residual_add_backward(
            &self,
            x: &Tensor,
            y: &Tensor,
            grad_output: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            self.0.residual_add_backward(x, y, grad_output)
        }
        fn accumulate_grad(&self, acc: &mut Tensor, grad: &Tensor) -> Result<(), OjasError> {
            self.0.accumulate_grad(acc, grad)
        }
        fn scale_grad(&self, grad: &mut Tensor, scale: f32) -> Result<(), OjasError> {
            self.0.scale_grad(grad, scale)
        }
        fn clip_grad_norm(&self, grads: &mut [Tensor], max_norm: f32) -> Result<f32, OjasError> {
            self.0.clip_grad_norm(grads, max_norm)
        }
    }

    impl BackendInt for NoIntOpsBackend {}

    impl BackendModule for NoIntOpsBackend {
        fn embedding_forward(&self, table: &Tensor, ids: &Tensor) -> Result<Tensor, OjasError> {
            self.0.embedding_forward(table, ids)
        }
        fn embedding_backward(
            &self,
            table: &Tensor,
            ids: &Tensor,
            grad_output: &Tensor,
        ) -> Result<Tensor, OjasError> {
            self.0.embedding_backward(table, ids, grad_output)
        }
        fn linear_forward(&self, input: &Tensor, weight: &Tensor) -> Result<Tensor, OjasError> {
            self.0.linear_forward(input, weight)
        }
        fn linear_backward(
            &self,
            input: &Tensor,
            weight: &Tensor,
            grad_output: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            self.0.linear_backward(input, weight, grad_output)
        }
        fn rms_norm_forward(
            &self,
            input: &Tensor,
            weight: &Tensor,
            eps: f32,
        ) -> Result<Tensor, OjasError> {
            self.0.rms_norm_forward(input, weight, eps)
        }
        fn rms_norm_backward(
            &self,
            input: &Tensor,
            weight: &Tensor,
            grad_output: &Tensor,
            eps: f32,
        ) -> Result<(Tensor, Tensor), OjasError> {
            self.0.rms_norm_backward(input, weight, grad_output, eps)
        }
        fn rope_half_split_forward(
            &self,
            x: &Tensor,
            cos: &Tensor,
            sin: &Tensor,
        ) -> Result<Tensor, OjasError> {
            self.0.rope_half_split_forward(x, cos, sin)
        }
        fn rope_half_split_backward(
            &self,
            grad_output: &Tensor,
            cos: &Tensor,
            sin: &Tensor,
        ) -> Result<Tensor, OjasError> {
            self.0.rope_half_split_backward(grad_output, cos, sin)
        }
        fn rms_qk_norm_forward(
            &self,
            q: &Tensor,
            k: &Tensor,
            q_weight: &Tensor,
            k_weight: &Tensor,
            eps: f32,
        ) -> Result<(Tensor, Tensor), OjasError> {
            self.0.rms_qk_norm_forward(q, k, q_weight, k_weight, eps)
        }
        fn rms_qk_norm_backward(
            &self,
            q: &Tensor,
            k: &Tensor,
            q_weight: &Tensor,
            k_weight: &Tensor,
            grad_q: &Tensor,
            grad_k: &Tensor,
            eps: f32,
        ) -> Result<(Tensor, Tensor, Tensor, Tensor), OjasError> {
            self.0
                .rms_qk_norm_backward(q, k, q_weight, k_weight, grad_q, grad_k, eps)
        }
        fn causal_sdpa_forward(
            &self,
            q: &Tensor,
            k: &Tensor,
            v: &Tensor,
            window: Option<usize>,
        ) -> Result<(Tensor, Tensor), OjasError> {
            self.0.causal_sdpa_forward(q, k, v, window)
        }
        fn causal_sdpa_backward(
            &self,
            q: &Tensor,
            k: &Tensor,
            v: &Tensor,
            output: &Tensor,
            lse: &Tensor,
            grad_output: &Tensor,
            window: Option<usize>,
        ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
            self.0
                .causal_sdpa_backward(q, k, v, output, lse, grad_output, window)
        }
        fn per_head_sigmoid_gate_forward(
            &self,
            input: &Tensor,
            weight: &Tensor,
            bias: &Tensor,
            attn_out: &Tensor,
        ) -> Result<Tensor, OjasError> {
            self.0
                .per_head_sigmoid_gate_forward(input, weight, bias, attn_out)
        }
        fn per_head_sigmoid_gate_backward(
            &self,
            input: &Tensor,
            weight: &Tensor,
            bias: &Tensor,
            attn_out: &Tensor,
            grad_output: &Tensor,
        ) -> Result<PerHeadGateGrad, OjasError> {
            self.0
                .per_head_sigmoid_gate_backward(input, weight, bias, attn_out, grad_output)
        }
        fn value_residual_blend_forward(
            &self,
            value: &Tensor,
            value0: &Tensor,
            lambda: &Tensor,
        ) -> Result<Tensor, OjasError> {
            self.0.value_residual_blend_forward(value, value0, lambda)
        }
        fn value_residual_blend_backward(
            &self,
            value: &Tensor,
            value0: &Tensor,
            lambda: &Tensor,
            grad_output: &Tensor,
        ) -> Result<ValueResidualGrad, OjasError> {
            self.0
                .value_residual_blend_backward(value, value0, lambda, grad_output)
        }
        fn cross_entropy_mean_forward(
            &self,
            logits: &Tensor,
            targets: &Tensor,
            ignore_index: Option<u32>,
        ) -> Result<Tensor, OjasError> {
            self.0
                .cross_entropy_mean_forward(logits, targets, ignore_index)
        }
        fn cross_entropy_mean_backward(
            &self,
            logits: &Tensor,
            targets: &Tensor,
            ignore_index: Option<u32>,
        ) -> Result<Tensor, OjasError> {
            self.0
                .cross_entropy_mean_backward(logits, targets, ignore_index)
        }
        fn linear_cross_entropy_mean(
            &self,
            input: &Tensor,
            weight: &Tensor,
            targets: &Tensor,
            ignore_index: Option<u32>,
            chunk: CeChunk,
            grads: CeGrads,
        ) -> Result<LinearCe, OjasError> {
            self.0
                .linear_cross_entropy_mean(input, weight, targets, ignore_index, chunk, grads)
        }
        fn cached_attention_forward(
            &self,
            q: &Tensor,
            k_cache: &Tensor,
            v_cache: &Tensor,
            kv_len: usize,
            window: Option<usize>,
        ) -> Result<Tensor, OjasError> {
            self.0
                .cached_attention_forward(q, k_cache, v_cache, kv_len, window)
        }
        fn kv_cache_write(
            &self,
            cache: &mut Tensor,
            src: &Tensor,
            at: usize,
        ) -> Result<(), OjasError> {
            self.0.kv_cache_write(cache, src, at)
        }
        fn adamw_step(
            &self,
            param: &mut Tensor,
            grad: &Tensor,
            moment1: &mut Tensor,
            moment2: &mut Tensor,
            step: u64,
            config: AdamWConfig,
        ) -> Result<(), OjasError> {
            self.0
                .adamw_step(param, grad, moment1, moment2, step, config)
        }
        fn muon_ns5_step(
            &self,
            param: &mut Tensor,
            grad: &Tensor,
            momentum: &mut Tensor,
            config: MuonNs5Config,
        ) -> Result<(), OjasError> {
            self.0.muon_ns5_step(param, grad, momentum, config)
        }
    }

    #[test]
    fn registry_protects_builtins_and_rejects_mismatched_backend_id() {
        assert!(has_backend_factory(Device::Cpu));
        assert!(has_backend_id(BackendId::Cpu));
        assert!(has_backend_factory(Device::Vulkan));
        assert!(has_backend_id(BackendId::Wgpu));

        for d in [Device::Cpu, Device::Metal, Device::Vulkan] {
            let err = register_backend_factory(Arc::new(MockFactory {
                device: d,
                backend_id: d.backend_id(),
            }))
            .unwrap_err();
            assert!(err.contains("cannot be replaced"), "{err}");
            assert!(unregister_backend_factory(d).is_none());
        }

        // Mismatched BackendId is refused.
        let err = register_backend_factory(Arc::new(MockFactory {
            device: Device::Tpu,
            backend_id: BackendId::Trainium,
        }))
        .unwrap_err();
        assert!(err.contains("maps to Tpu"), "{err}");
    }

    #[test]
    fn registry_refuses_non_cpu_backend_without_native_backend_int() {
        let _ = unregister_backend_factory(Device::Tpu);

        struct MissingIntFactory;
        impl BackendFactory for MissingIntFactory {
            fn device(&self) -> Device {
                Device::Tpu
            }
            fn open(&self, budget: Budget) -> Result<Arc<dyn Backend + Send + Sync>, DeviceError> {
                Ok(Arc::new(NoIntOpsBackend(CpuBackend::new(budget))))
            }
        }

        register_backend_factory(Arc::new(MissingIntFactory)).unwrap();
        let res = open_device(
            Device::Tpu,
            BackendOpenOpts::with_budget(Budget::new(1 << 20)),
            || Ok(()),
        );
        let _ = unregister_backend_factory(Device::Tpu);

        let err = res
            .err()
            .expect("non-CPU backend without argmax_rows/topk_rows must be refused");
        assert!(
            err.contains("argmax_rows") && err.contains("topk_rows"),
            "{err}"
        );
    }

    #[test]
    fn registry_fails_closed_for_unregistered_accelerators() {
        for (device, expected) in [
            (Device::Tpu, crate::load::TPU_REFUSED),
            (Device::Trainium, crate::load::TRAINIUM_REFUSED),
        ] {
            let _ = unregister_backend_factory(device);
            assert!(!has_backend_factory(device));
            let err = open_device(
                device,
                BackendOpenOpts::with_budget(Budget::new(1 << 20)),
                || Ok(()),
            )
            .err()
            .expect("unregistered accelerator must fail closed");
            assert_eq!(err, expected);
        }
    }
}
