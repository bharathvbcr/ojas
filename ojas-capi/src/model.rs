//! What a session holds: the model on its device, its trainer once one is
//! open, and its tokenizer (`docs/framework-design.md` §7).
//!
//! [`ModelState`] sits behind the session's `Arc<Mutex<_>>`. A call takes it
//! with `try_lock`; a held lock is `ojas:E_BUSY:`, never a wait.

use std::sync::Arc;

use ojas_core::{Autocast, Backend, Budget, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_data::Bpe;
use ojas_device::{
    Device, MemoryArchitecture, MemoryProbe, MemoryReport, ResourcePlan, ResourcePolicy,
    SystemProfile,
};
use ojas_infer::{DeviceDecoder, SamplingConfig, SplitMix64};
use ojas_model::{ModelSpec, TrainState, Trainer};

use crate::external::{ExternalDeviceProvider, ExternalMemory};
use crate::gate::{Armed, BackendCancelHooks, CancelSlot, Check, Gated};
use crate::session::{self, DeviceKind, Lease};

/// The model's parameters: resident on the device, or owned by the trainer
/// (`Trainer::new` copies them; the resident copy is dropped once it exists).
pub enum Weights<B: Backend> {
    Resident(Vec<Tensor>),
    /// The trainer's backend is an autocast wrapper. The session engine stays
    /// the unwrapped backend, so inference does not enter a region.
    Training(Box<Trainer<Autocast<B>>>),
}

pub struct Model<B: Backend> {
    pub backend: B,
    pub spec: ModelSpec,
    pub weights: Weights<B>,
    /// Persistent pooled `BatchScheduler` handle (reused across `SAMPLE` calls
    /// so the `KvBlockPool` is reserved once upfront instead of reallocated per
    /// request).
    pub sample_pool: Option<ojas_infer::BatchScheduler<B>>,
    /// Trainer `step_count()` when `sample_pool` was created (`None` for
    /// resident inference-only weights). If a training step advances weights,
    /// the pool is refreshed on the next `SAMPLE`.
    pub sample_pool_step: Option<u64>,
}

impl<B: Backend + Clone> Model<B> {
    /// `host` parameters in `param_table` order, uploaded to `backend`.
    pub fn resident(backend: B, spec: ModelSpec, host: Vec<Tensor>) -> Result<Self, OjasError> {
        let mut resident = Vec::with_capacity(host.len());
        for tensor in host {
            resident.push(backend.upload(&tensor)?);
        }
        Ok(Self {
            backend,
            spec,
            weights: Weights::Resident(resident),
            sample_pool: None,
            sample_pool_step: None,
        })
    }

    /// The end of every C-ABI call on this model, in one place.
    ///
    /// First the closing sync ([`crate::settled`]), skipped while the trainer
    /// holds a timed-out step ([`Trainer::pending_settle`]): its own next-call
    /// settle must see what the device still owes, and a raw sync here could
    /// consume a one-shot deferred fault the marker is waiting to poison on, or
    /// add a second wait toward the three-in-a-row device loss.
    ///
    /// Then the kind follows the trainer's state, not the site of the error: an
    /// `Err` from a call that leaves the trainer [`TrainState::Poisoned`] is
    /// `E_DEVICE_LOST` when the cause is a lost device and `E_POISONED`
    /// otherwise, the cause kept in the message ([`crate::poisoned_message`]).
    /// A call that leaves it Ready keeps the kind of its own error, so
    /// `E_TIMEOUT` and `E_NONFINITE` never come from a poisoning call. A cancel
    /// cannot poison (it lands only before the optimizer), so its report is
    /// never rewritten.
    /// Settle a held step timeout from a previous call uninterruptibly before
    /// starting a new call on this model, so a cancel on the new call never
    /// aborts the previous step's closing sync and poisons the trainer.
    pub(crate) fn settle_pending(&self, armed: &Armed) -> Result<(), OjasError> {
        if let Some(t) = self.trainer() {
            if t.pending_settle() {
                armed.with_commit_phase(|| t.settle())?;
            }
        }
        Ok(())
    }

    pub(crate) fn finished<T>(
        &self,
        context: &str,
        armed: &Armed,
        result: Result<T, String>,
    ) -> Result<T, String> {
        let closed = if self.trainer().is_some_and(Trainer::pending_settle) {
            result
        } else if result.is_err() && armed.tripped().is_some() {
            // Cancelled before commit: attempt a bounded drain to surface any
            // already-recorded deferred fault (e.g. NonFinite) without hanging
            // on slow GPU work, then discard uncommitted commands.
            let sync_res = armed.with_bounded_drain(|| self.backend.sync());
            armed.discard_pending();
            match sync_res {
                Ok(()) => result,
                Err(fault) if crate::kind_of(&fault).is_some() => {
                    Err(crate::ojas_error(context, &fault))
                }
                Err(_) => result,
            }
        } else if result.is_ok() {
            // The operation already completed (e.g., checkpoint written on
            // disk or step committed); drain deferred faults without letting a
            // late cancel turn a committed result into an error.
            armed.with_commit_phase(|| crate::settled(context, &self.backend, result))
        } else {
            match self.backend.sync() {
                Ok(()) => result,
                Err(fault) => Err(armed.report(context, &fault)),
            }
        };
        match closed {
            Err(msg)
                if self
                    .trainer()
                    .is_some_and(|t| t.state() == TrainState::Poisoned) =>
            {
                Err(crate::poisoned_message(msg))
            }
            other => other,
        }
    }

    pub fn trainer(&self) -> Option<&Trainer<Autocast<B>>> {
        match &self.weights {
            Weights::Training(t) => Some(t),
            Weights::Resident(_) => None,
        }
    }

    /// The current parameters, shared, in `param_table` order. A poisoned
    /// trainer's are partly updated and are refused.
    pub fn params(&self) -> Result<Vec<Tensor>, OjasError> {
        match &self.weights {
            Weights::Resident(w) => Ok(w.clone()),
            Weights::Training(t) => {
                // A held step timeout is settled before the parameters are read.
                t.settle()?;
                if t.state() == TrainState::Poisoned {
                    return Err(OjasError::Poisoned);
                }
                Ok(t.params().map(|(_, value)| value.clone()).collect())
            }
        }
    }

    /// Mutable slice of resident weights for in-place objective optimizer steps.
    pub fn resident_mut(&mut self) -> Result<&mut [Tensor], OjasError> {
        match &mut self.weights {
            Weights::Resident(w) => Ok(w.as_mut_slice()),
            Weights::Training(_) => Err(OjasError::Unsupported {
                op: "train",
                detail: "cannot mutate resident weights while a next-token trainer is open"
                    .to_string(),
            }),
        }
    }

    /// Replace the resident weights in place (used by objective trainers when
    /// no LoRA adapter is attached).
    pub fn replace_resident(&mut self, weights: Vec<Tensor>) -> Result<(), OjasError> {
        match &mut self.weights {
            Weights::Resident(w) => {
                *w = weights;
                Ok(())
            }
            Weights::Training(_) => Err(OjasError::Unsupported {
                op: "train",
                detail: "cannot replace resident weights while a next-token trainer is open"
                    .to_string(),
            }),
        }
    }
}

pub enum Engine {
    Cpu(Model<Gated<CpuBackend>>),
    #[cfg(target_os = "macos")]
    Metal(Model<Gated<ojas_metal::MetalBackend>>),
    Wgpu(Model<Gated<Arc<ojas_wgpu::WgpuBackend>>>),
    External(Model<Gated<Arc<dyn Backend + Send + Sync>>>),
}

/// Run `$body` with `$m` bound to the engine's `Model<_>`, whatever its
/// backend type.
macro_rules! on_model {
    ($engine:expr, $m:ident => $body:expr) => {
        match $engine {
            $crate::model::Engine::Cpu($m) => $body,
            #[cfg(target_os = "macos")]
            $crate::model::Engine::Metal($m) => $body,
            $crate::model::Engine::Wgpu($m) => $body,
            $crate::model::Engine::External($m) => $body,
        }
    };
}
pub(crate) use on_model;

impl Engine {
    pub fn spec(&self) -> ModelSpec {
        on_model!(self, m => m.spec)
    }

    pub fn tensors(&self) -> Result<u32, String> {
        let n = ojas_model::param_count(&self.spec()).map_err(|e| crate::ojas_error("load", &e))?;
        u32::try_from(n).map_err(|_| "load: parameter count exceeds u32".to_string())
    }
}

pub enum DecoderEngine {
    Cpu(DeviceDecoder<Gated<CpuBackend>>),
    #[cfg(target_os = "macos")]
    Metal(DeviceDecoder<Gated<ojas_metal::MetalBackend>>),
    Wgpu(DeviceDecoder<Gated<Arc<ojas_wgpu::WgpuBackend>>>),
    External(DeviceDecoder<Gated<Arc<dyn Backend + Send + Sync>>>),
}

/// Run `$body` with `$d` bound to the decoder's `DeviceDecoder<_>`, whatever
/// its backend type.
macro_rules! on_decoder {
    ($decoder:expr, $d:ident => $body:expr) => {
        match $decoder {
            $crate::model::DecoderEngine::Cpu($d) => $body,
            #[cfg(target_os = "macos")]
            $crate::model::DecoderEngine::Metal($d) => $body,
            $crate::model::DecoderEngine::Wgpu($d) => $body,
            $crate::model::DecoderEngine::External($d) => $body,
        }
    };
}
pub(crate) use on_decoder;

/// Persistent decoder state retained on [`ModelState`] across step-based
/// streaming calls.
pub struct DecoderState {
    pub decoder: DecoderEngine,
    pub sampling: SamplingConfig,
    pub rng: SplitMix64,
    pub stop_tokens: Vec<u32>,
    /// The token emitted by the last step, not yet forwarded into the KV
    /// cache. Forwarded automatically when the next step omits explicit tokens.
    pub last_token: Option<u32>,
}

pub struct ModelState {
    pub engine: Engine,
    /// Persistent decoder handle, declared before `lease` so its KV-cache and
    /// RoPE charges are released back to the session budget before the lease
    /// drops.
    pub decoder: Option<DecoderState>,
    /// Set when a training step invalidates an open decoder so subsequent
    /// decoder operations report the cause clearly.
    pub decoder_invalidated: bool,
    /// Session-bound LoRA adapter, declared before `lease` so its charges
    /// release back to the session budget before the lease drops.
    pub lora: Option<crate::lora::LoraState>,
    /// Session-bound BCE / DPO objective trainer, declared before `lease` so
    /// optimizer moment buffers release before the lease drops.
    pub objective: Option<crate::train::ObjectiveTrainer>,
    pub tokenizer: Option<Bpe>,
    pub slot: Arc<CancelSlot>,
    /// Declared last so it drops after the engine has released its charge:
    /// the process ceiling stays fixed until then.
    pub lease: Lease,
}

/// Where a new session computes and what it may hold.
#[derive(Clone, Copy, Debug)]
pub struct Placement {
    pub device: DeviceKind,
    pub budget_bytes: u64,
    /// `None` keeps the backend's default. Only the CPU takes one.
    pub numerics: Option<Numerics>,
}

/// A backend opened for a new session, before it is wrapped.
pub enum Opened {
    Cpu(CpuBackend),
    #[cfg(target_os = "macos")]
    Metal(ojas_metal::MetalBackend),
    Wgpu(Arc<ojas_wgpu::WgpuBackend>),
    External {
        backend: Arc<dyn Backend + Send + Sync>,
        provider: Arc<dyn ExternalDeviceProvider>,
    },
    CudaPlugin(crate::plugin::PluginBackend),
}

/// The memory probe of a GPU session's device, for [`ResourcePlan::derive`].
/// A CPU session plans with none: its memory is the host's, which the
/// system profile already reads.
#[derive(Clone, Copy, Debug)]
pub enum DeviceProbe {
    #[cfg(target_os = "macos")]
    Metal(ojas_metal::MetalMemory),
    Wgpu(ojas_wgpu::WgpuMemory),
    External(ExternalMemory),
}

/// Forwards every reading to the backend's own probe.
macro_rules! on_probe {
    ($probe:expr, $p:ident => $body:expr) => {
        match $probe {
            #[cfg(target_os = "macos")]
            DeviceProbe::Metal($p) => $body,
            DeviceProbe::Wgpu($p) => $body,
            DeviceProbe::External($p) => $body,
        }
    };
}

impl MemoryProbe for DeviceProbe {
    fn kind(&self) -> Device {
        on_probe!(self, p => p.kind())
    }
    fn memory_bytes(&self) -> MemoryReport {
        on_probe!(self, p => p.memory_bytes())
    }
    fn resident_bytes(&self) -> MemoryReport {
        on_probe!(self, p => p.resident_bytes())
    }
    fn pool_cache_bytes(&self) -> MemoryReport {
        on_probe!(self, p => p.pool_cache_bytes())
    }
    fn architecture(&self) -> MemoryArchitecture {
        on_probe!(self, p => p.architecture())
    }
}

/// What `opened`'s device reports about its memory; `None` for the CPU.
pub fn device_probe(opened: &Opened) -> Result<Option<DeviceProbe>, String> {
    match opened {
        Opened::Cpu(_) => Ok(None),
        #[cfg(target_os = "macos")]
        Opened::Metal(b) => b
            .memory()
            .map(|m| Some(DeviceProbe::Metal(m)))
            .map_err(|e| crate::ojas_error("metal", &e)),
        Opened::Wgpu(b) => Ok(Some(DeviceProbe::Wgpu(b.context().memory()))),
        Opened::External { backend, provider } => Ok(provider
            .memory_probe(backend.as_ref())
            .map(DeviceProbe::External)),
        Opened::CudaPlugin(b) => {
            Ok(crate::plugin::probe_cuda_plugin_memory(b).map(DeviceProbe::External))
        }
    }
}

/// The plan for a session of `caller` bytes on `probe`'s device: the device
/// first, then the CPU, against `profile`.
pub fn device_plan(caller: u64, probe: &DeviceProbe, profile: &SystemProfile) -> ResourcePlan {
    let mut policy = ResourcePolicy::new(caller);
    policy.devices = vec![probe.kind(), Device::Cpu];
    ResourcePlan::derive(&policy, profile, std::slice::from_ref(probe))
}

/// Open `placement`'s backend charging its own budget, a child of the
/// process ceiling ([`session::session_budget`]), and return the lease that
/// pins that ceiling and the budget's size. `check` is polled while a device
/// opens.
///
/// A GPU session's budget is then planned against what its device reports
/// ([`device_plan`], [`ResourcePlan::device_budget`]): a caller budget past
/// the device's room, or on shared memory past the host's limits, is cut to
/// that, and the session charges the smaller budget. A device with no room
/// at all is refused with `E_CAPACITY`. The budget is never raised.
pub fn open(
    placement: &Placement,
    check: impl FnMut() -> Result<(), String>,
) -> Result<(Opened, Lease, u64), String> {
    let caller = placement.budget_bytes;
    let (budget, lease) = session::session_budget(caller)?;
    let opened = open_on(placement, budget, check)?;
    let Some(probe) = device_probe(&opened)? else {
        return Ok((opened, lease, caller));
    };
    let plan = device_plan(caller, &probe, &ojas_device::probe_system());
    let planned = plan.device_budget(probe.kind()).unwrap_or(caller);
    if planned >= caller {
        return Ok((opened, lease, caller));
    }
    if planned == 0 {
        return Err(crate::kinded(
            crate::ErrorKind::Capacity,
            format!(
                "capacity exceeded: load: the {} device has no room for a session (device \
                 memory {:?}, held {:?}, pool cache {:?}, host budget {} bytes)",
                device_label(probe.kind()),
                plan.device_memory[0],
                probe.resident_bytes(),
                plan.device_pool_cache[0],
                plan.budget_bytes
            ),
        ));
    }
    // Nothing has been charged yet; the session takes a smaller child
    // instead, and the unused one and its lease go.
    let (budget, planned_lease) = session::session_budget(planned)?;
    drop(lease);
    Ok((rebudget(opened, budget), planned_lease, planned))
}

/// How messages name a device: wgpu is `Device::Vulkan` in the plan.
pub fn device_label(device: Device) -> &'static str {
    match device {
        Device::Metal => "Metal",
        Device::Vulkan => "wgpu",
        Device::Cpu => "CPU",
        Device::Cuda => "CUDA",
        Device::Hip => "HIP",
    }
}

/// `opened` charging `budget` instead, on the same device.
fn rebudget(opened: Opened, budget: Budget) -> Opened {
    match opened {
        Opened::Cpu(b) => Opened::Cpu(b),
        #[cfg(target_os = "macos")]
        Opened::Metal(b) => Opened::Metal(b.with_budget(budget)),
        Opened::Wgpu(b) => Opened::Wgpu(Arc::new(ojas_wgpu::WgpuBackend::with_context(
            b.context().clone(),
            budget,
        ))),
        Opened::External { backend, provider } => {
            let backend = provider.rebudget(backend, budget);
            Opened::External { backend, provider }
        }
        Opened::CudaPlugin(b) => {
            Opened::CudaPlugin(crate::plugin::rebudget_cuda_plugin(&b, budget))
        }
    }
}

fn open_on(
    placement: &Placement,
    budget: Budget,
    mut check: impl FnMut() -> Result<(), String>,
) -> Result<Opened, String> {
    match placement.device {
        DeviceKind::Cpu { threads } => {
            let cpu = if threads <= 1 {
                CpuBackend::new(budget)
            } else {
                let cpu = CpuBackend::with_threads(budget, threads)
                    .map_err(|e| crate::ojas_error("load", &e))?;
                // Every worker exists before the session does: a spawn
                // failure refuses the load, not a later step.
                cpu.start_workers()
                    .map_err(|e| crate::ojas_error("load", &e))?;
                cpu
            };
            Ok(Opened::Cpu(match placement.numerics {
                Some(n) => cpu.with_numerics(n),
                None => cpu,
            }))
        }
        #[cfg(target_os = "macos")]
        DeviceKind::Metal => crate::owner::open_metal(budget, check).map(Opened::Metal),
        #[cfg(not(target_os = "macos"))]
        DeviceKind::Metal => {
            crate::owner::open_metal(check).and_then(|()| Err(crate::metal_requires_macos()))
        }
        DeviceKind::Wgpu => {
            crate::owner::open_wgpu(budget, check).map(|w| Opened::Wgpu(Arc::new(w)))
        }
        DeviceKind::External(code) => {
            check()?;
            if let Some(provider) = crate::external::external_provider(code) {
                let backend = crate::owner::open_external(Arc::clone(&provider), budget, check)?;
                Ok(Opened::External { backend, provider })
            } else if code == crate::load::DEVICE_CUDA && crate::plugin::has_cuda_plugin() {
                let backend = crate::owner::open_cuda_plugin(budget, check)?;
                Ok(Opened::CudaPlugin(backend))
            } else {
                Err(crate::cuda_refused())
            }
        }
    }
}

/// Builds a session's model on whatever backend it was given.
pub trait Build {
    /// The parameters' bytes, when known before the build, so a session
    /// budget planned below them is refused before anything uploads.
    fn param_bytes(&self) -> Option<u64> {
        None
    }

    fn build<B: Backend + Clone>(self, backend: B) -> Result<Model<B>, OjasError>;
}

/// The session state for `opened`, built by `build` with a fresh cancel
/// slot armed with `check` while it runs (uploads poll it). The state keeps
/// `lease` until it is dropped.
pub fn state_on(
    opened: Opened,
    lease: Lease,
    check: Check,
    build: impl Build,
) -> Result<ModelState, String> {
    let slot = Arc::new(CancelSlot::default());
    match &opened {
        #[cfg(target_os = "macos")]
        Opened::Metal(b) => {
            let m_poll = b.clone();
            let m_commit = b.clone();
            slot.attach_backend_hooks(BackendCancelHooks {
                set_cancel_poll: Box::new(move |poll| m_poll.set_cancel_poll(poll)),
                set_commit_phase: Box::new(move |in_commit| m_commit.set_commit_phase(in_commit)),
                discard_pending: Box::new(|| {}),
            });
        }
        Opened::Wgpu(b) => {
            let ctx_poll = b.context().clone();
            let ctx_commit = b.context().clone();
            let ctx_discard = b.context().clone();
            slot.attach_backend_hooks(BackendCancelHooks {
                set_cancel_poll: Box::new(move |poll| ctx_poll.set_cancel_poll(poll)),
                set_commit_phase: Box::new(move |in_commit| ctx_commit.set_commit_phase(in_commit)),
                discard_pending: Box::new(move || ctx_discard.discard_pending()),
            });
        }
        Opened::Cpu(_) | Opened::External { .. } | Opened::CudaPlugin(_) => {}
    }
    let armed = slot.arm(check);
    let engine = match opened {
        // The CPU reports every fault from the op that caused it.
        Opened::Cpu(b) => build
            .build(Gated::new(b, Arc::clone(&slot)))
            .map(Engine::Cpu),
        #[cfg(target_os = "macos")]
        Opened::Metal(b) => {
            let backend = Gated::new(b, Arc::clone(&slot));
            let sync = backend.clone();
            let built = build.build(backend).map(Engine::Metal);
            settle_build(&sync, &armed, built)
        }
        Opened::Wgpu(b) => {
            let backend = Gated::new(b, Arc::clone(&slot));
            let sync = backend.clone();
            let built = build.build(backend).map(Engine::Wgpu);
            settle_build(&sync, &armed, built)
        }
        Opened::External { backend, .. } => {
            let backend = Gated::new(backend, Arc::clone(&slot));
            let sync = backend.clone();
            let built = build.build(backend).map(Engine::External);
            settle_build(&sync, &armed, built)
        }
        Opened::CudaPlugin(b) => {
            let backend: Arc<dyn Backend + Send + Sync> = Arc::new(b);
            let backend = Gated::new(backend, Arc::clone(&slot));
            let sync = backend.clone();
            let built = build.build(backend).map(Engine::External);
            settle_build(&sync, &armed, built)
        }
    };
    let engine = engine.map_err(|e| armed.report("load", &e))?;
    drop(armed);
    Ok(ModelState {
        engine,
        decoder: None,
        decoder_invalidated: false,
        lora: None,
        objective: None,
        tokenizer: None,
        slot,
        lease,
    })
}

/// A device build ends with the backend's deferred faults drained, so a
/// fault from an upload is this call's error, not the session's next.
/// When cancelled, pending GPU work is discarded without blocking in `sync`.
fn settle_build<B: Backend>(
    backend: &B,
    armed: &Armed,
    built: Result<Engine, OjasError>,
) -> Result<Engine, OjasError> {
    if built.is_err() && armed.tripped().is_some() {
        armed.discard_pending();
        return built;
    }
    match backend.sync() {
        Ok(()) => built,
        Err(fault) => Err(fault),
    }
}
