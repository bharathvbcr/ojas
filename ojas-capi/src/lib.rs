//! In-process load, train, save, resume, tokenize, sample and free for the
//! Go API (`docs/framework-design.md` §7; the opcode table is in
//! `engine`).
//!
//! Each session holds a nanolab model on its device: a CPU session on
//! [`ojas_cpu::CpuBackend`], a Metal session on its own
//! `ojas_metal::MetalBackend`, a wgpu session on its own
//! [`ojas_wgpu::WgpuBackend`] (with no adapter the load fails and no session
//! is created). The parameters stay on that device; a step reads back its
//! loss, a sample one logit row per forward. GENERATE with caller logits
//! calls [`ojas_infer::argmax_token`] on the host for every device.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod calibrate;
mod control;
mod decision;
mod dpo;
pub mod engine;
mod external;
mod gate;
#[cfg(test)]
mod gate_adversarial;
#[cfg(test)]
mod gate_w11_adversarial;
mod generate;
mod load;
mod model;
mod owner;
pub mod plugin;
mod profile;
mod session;
mod tokenize;
mod train;
mod wire;

pub use engine::{
    dispatch, install_engine, OP_CALIBRATE_APPLY, OP_CALIBRATE_FIT, OP_CALIBRATE_REPORT,
    OP_CONTROL, OP_DECISION_BCE_STEP, OP_DECISION_NEW, OP_DECISION_SCORE, OP_DECODER_CLOSE,
    OP_DECODER_LEN, OP_DECODER_OPEN, OP_DECODER_RESET, OP_DECODER_STEP, OP_DECODER_TRUNCATE,
    OP_DPO_OPEN, OP_DPO_STEP, OP_FREE, OP_GENERATE, OP_INSPECT, OP_LOAD, OP_NEW, OP_RESUME,
    OP_SAMPLE, OP_SAVE, OP_SET_MEMORY_CEILING, OP_STEP_RETIRED, OP_SYSTEM_PROFILE,
    OP_THRESHOLD_EVAL, OP_THRESHOLD_SOLVE, OP_TOKENIZE, OP_TOKENIZER, OP_TRAIN_OPEN, OP_TRAIN_STEP,
};
pub use external::{
    register_external_device_provider, unregister_external_device_provider, ExternalDeviceProvider,
    ExternalMemory,
};
pub use generate::{
    argmax, check_batch_abi_version, generate_argmax, PooledBatchSession,
    BATCH_SESSION_ABI_VERSION, DECODER_STEP_PREFILL, DECODER_STEP_SAMPLE, DEFAULT_KV_BLOCK_SIZE,
    DEFAULT_MAX_CONCURRENT_REQUESTS, GEN_LOGITS,
};
pub use load::{
    inspect, resolve_dir_under_root, resolve_under_root, CUDA_REFUSED, DEVICE_CUDA, INLINE_PATH_MAX,
};
pub use plugin::{
    active_cuda_plugin_info, clear_cuda_plugin, make_plugin_info, plugin_abi_field_layout,
    plugin_root, register_plugin_loader, set_cuda_plugin, set_expected_ojas_pin, set_plugin_root,
    validate_plugin_abi_fields, validate_plugin_info, PluginAbiFields, PluginCallError, PluginInfo,
    PluginLibrary, PluginLoader, PluginMemory, ValidatedPluginInfo, PLUGIN_ABI_FIELD_COUNT,
    PLUGIN_ABI_FIELD_NAMES, PLUGIN_ABI_VERSION, PLUGIN_CONTRACT_HASH, SYM_PLUGIN_ABI_FIELDS,
};
pub use session::{
    clear_last_error, clear_sessions, last_error, memory_ceiling, reset_sessions, session_count,
    set_last_error, set_memory_ceiling, set_model_root, take_last_error, try_free, DeviceKind,
    Session, DEFAULT_MEMORY_CEILING_BYTES,
};

/// Crate-wide C-ABI version for the `ojas-capi` / `ojas-gusset-engine` surface.
///
/// Exported to C and Go callers through `ojas_abi_version()` in
/// `ojas-gusset-engine`. Embedders compare it against their compiled constant
/// during initialization and refuse to dispatch opcodes on a mismatch.
///
/// Increment this constant whenever a change breaks binary or wire-level
/// compatibility with existing C or Go callers:
/// - Adding, removing, renumbering, or retiring an opcode in `engine` or
///   changing its request/response payload layout.
/// - Changing any option-record field tag or encoding in `wire`.
/// - Changing any `ErrorKind` in-band prefix string (`ojas:E_*`).
/// - Changing the `StepOut` or `SYSTEM_PROFILE` (`profile::PROFILE_VERSION`)
///   response layout in a backwards-incompatible way.
/// - Changing the signature or calling convention of any `extern "C"` symbol
///   exported by `ojas-gusset-engine`.
///
/// Version history:
/// - `1`: Initial versioned C-ABI baseline (opcodes 1, 3..=16; opcode 2
///   retired as [`OP_STEP_RETIRED`]; `PROFILE_VERSION = 1`).
/// - `2`: Added pooled control-plane execution (`OP_CONTROL`), binary decision
///   scoring & BCE training (`OP_DECISION_NEW`, `OP_DECISION_SCORE`,
///   `OP_DECISION_BCE_STEP`), post-hoc calibration & dual-threshold policies
///   (`OP_CALIBRATE_FIT`, `OP_CALIBRATE_APPLY`, `OP_CALIBRATE_REPORT`,
///   `OP_THRESHOLD_SOLVE`, `OP_THRESHOLD_EVAL`), LoRA-toggled DPO alignment
///   (`OP_DPO_OPEN`, `OP_DPO_STEP`), `FLAG_DEVICE_CUDA` in `OP_SYSTEM_PROFILE`,
///   and CUDA plugin VRAM aggregation in `device_memory_stats`.
pub const OJAS_ABI_VERSION: u32 = 2;

/// The in-band kinds the Go side maps to sentinel errors (`go/ffi.go`).
///
/// A kind is chosen where a typed [`ojas_core::OjasError`] (or a check with
/// a known meaning) produces the error, never by reading message text: the
/// text carries user paths and tensor names.
///
/// On Metal and wgpu a non-finite or device-lost fault is reported at the
/// device's next sync point. Every call ends with [`settled`], so the kind
/// may come from an earlier op of the same call, never from an earlier call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ErrorKind {
    Capacity,
    DeviceLost,
    /// A wait for the device to finish recorded work ran out of its budget
    /// ([`ojas_core::OjasError::WaitTimeout`]). Retryable: the work is
    /// queued, not faulted, and the backend is usable; the same call or the
    /// next sync point waits again. Unlike `DeviceLost`, nothing is gone.
    Timeout,
    NonFinite,
    /// Another call holds the session's model (its `try_lock` failed).
    Busy,
    /// The model's trainer was left partly updated by a failed optimizer
    /// step ([`ojas_core::OjasError::Poisoned`]), or a call panicked while
    /// holding the model. Resume from a checkpoint.
    Poisoned,
    /// The kernel reports critical memory pressure, so a call that would
    /// allocate was refused before it started (`engine::admit`). Transient
    /// and machine-wide: nothing changed, Save and Free still run, and the
    /// same call can succeed once pressure eases. Unlike `Capacity`, it says
    /// nothing about whether the work fits.
    Pressure,
    /// SAVE named an existing directory that is neither empty nor an earlier
    /// checkpoint (`ojas_model::check_save_target`). It was left as it was.
    Target,
}

impl ErrorKind {
    pub(crate) fn prefix(self) -> &'static str {
        match self {
            ErrorKind::Capacity => "ojas:E_CAPACITY: ",
            ErrorKind::DeviceLost => "ojas:E_DEVICE_LOST: ",
            ErrorKind::Timeout => "ojas:E_TIMEOUT: ",
            ErrorKind::NonFinite => "ojas:E_NONFINITE: ",
            ErrorKind::Busy => "ojas:E_BUSY: ",
            ErrorKind::Poisoned => "ojas:E_POISONED: ",
            ErrorKind::Pressure => "ojas:E_PRESSURE: ",
            ErrorKind::Target => "ojas:E_TARGET: ",
        }
    }
}

/// `msg` with the kind's prefix.
pub(crate) fn kinded(kind: ErrorKind, msg: impl std::fmt::Display) -> String {
    format!("{}{msg}", kind.prefix())
}

/// The kind an error carries, by variant alone: [`OjasError::CapacityExceeded`],
/// [`OjasError::NonFinite`], [`OjasError::Poisoned`],
/// [`OjasError::DeviceLost`] (which the GPU backends set where they detect
/// the loss) and [`OjasError::WaitTimeout`] (a device wait that ran out of
/// budget, retryable) map directly. Every other variant has no kind, whatever its
/// text says.
///
/// [`OjasError::CapacityExceeded`]: ojas_core::OjasError::CapacityExceeded
/// [`OjasError::NonFinite`]: ojas_core::OjasError::NonFinite
/// [`OjasError::Poisoned`]: ojas_core::OjasError::Poisoned
/// [`OjasError::DeviceLost`]: ojas_core::OjasError::DeviceLost
/// [`OjasError::WaitTimeout`]: ojas_core::OjasError::WaitTimeout
pub(crate) fn kind_of(err: &ojas_core::OjasError) -> Option<ErrorKind> {
    use ojas_core::OjasError;
    match err {
        OjasError::CapacityExceeded { .. } => Some(ErrorKind::Capacity),
        OjasError::NonFinite { .. } => Some(ErrorKind::NonFinite),
        OjasError::Poisoned => Some(ErrorKind::Poisoned),
        OjasError::DeviceLost { .. } => Some(ErrorKind::DeviceLost),
        OjasError::WaitTimeout { .. } => Some(ErrorKind::Timeout),
        // Every other current variant has no kind, named so that a new
        // variant is a decision here rather than a silent `None`.
        OjasError::Shape { .. }
        | OjasError::Dtype { .. }
        | OjasError::OutOfRange { .. }
        | OjasError::UnsupportedHeadDim { .. }
        | OjasError::Backend { .. }
        | OjasError::Unsupported { .. }
        | OjasError::Placement { .. } => None,
        // `OjasError` is `#[non_exhaustive]`: a variant this build does not
        // know has no kind, so it reaches the caller as a plain error string,
        // never as success.
        _ => None,
    }
}

/// Finish one C-ABI call on a session's device `backend`: drain the faults it
/// deferred before the call returns, so a fault recorded by this call is never
/// reported by the session's next one.
///
/// A deferring backend (Metal and wgpu; see their contracts) records a
/// non-finite fault and reports it at its next sync point. A call that
/// returns early, on a cancel or a later error, would otherwise leave it
/// pending. The deferred fault was recorded before whatever ended the call,
/// so it is the first error in recording order and it wins over `result`'s
/// error.
pub(crate) fn settled<B: ojas_core::Backend + ?Sized, T>(
    context: &str,
    backend: &B,
    result: Result<T, String>,
) -> Result<T, String> {
    match backend.sync() {
        Ok(()) => result,
        Err(fault) => Err(ojas_error(context, &fault)),
    }
}

/// The in-band refusal class the Go side maps onto [`RefusalError`] and
/// `ErrDeviceUnavailable` / `ErrUnsupported` (`go/ffi.go`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RefusalClass {
    DeviceUnavailable,
    Unsupported,
}

impl RefusalClass {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            RefusalClass::DeviceUnavailable => "device_unavailable",
            RefusalClass::Unsupported => "unsupported",
        }
    }
}

/// The target device tag carried by a structured refusal header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RefusalDevice {
    Metal,
    Wgpu,
    Cuda,
    Cpu,
}

impl RefusalDevice {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            RefusalDevice::Metal => "metal",
            RefusalDevice::Wgpu => "wgpu",
            RefusalDevice::Cuda => "cuda",
            RefusalDevice::Cpu => "cpu",
        }
    }

    pub(crate) const fn from_device(device: ojas_device::Device) -> Option<Self> {
        match device {
            ojas_device::Device::Metal => Some(RefusalDevice::Metal),
            ojas_device::Device::Vulkan => Some(RefusalDevice::Wgpu),
            ojas_device::Device::Cuda => Some(RefusalDevice::Cuda),
            ojas_device::Device::Cpu => Some(RefusalDevice::Cpu),
            ojas_device::Device::Hip => None,
        }
    }
}

/// The machine-readable reason code carried by a structured refusal header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RefusalReason {
    NotCompiled,
    NoDevice,
    UnsupportedDevice,
    UnsupportedOp,
    UnsupportedHeadDim,
    UnsupportedNumerics,
}

impl RefusalReason {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            RefusalReason::NotCompiled => "not_compiled",
            RefusalReason::NoDevice => "no_device",
            RefusalReason::UnsupportedDevice => "unsupported_device",
            RefusalReason::UnsupportedOp => "unsupported_op",
            RefusalReason::UnsupportedHeadDim => "unsupported_head_dim",
            RefusalReason::UnsupportedNumerics => "unsupported_numerics",
        }
    }
}

/// Structured refusal metadata serialized ahead of human-readable detail text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Refusal {
    pub(crate) class: RefusalClass,
    pub(crate) device: Option<RefusalDevice>,
    pub(crate) reason: RefusalReason,
}

impl Refusal {
    pub(crate) const fn device_unavailable(device: RefusalDevice, reason: RefusalReason) -> Self {
        Self {
            class: RefusalClass::DeviceUnavailable,
            device: Some(device),
            reason,
        }
    }

    pub(crate) const fn unsupported(device: Option<RefusalDevice>, reason: RefusalReason) -> Self {
        Self {
            class: RefusalClass::Unsupported,
            device,
            reason,
        }
    }

    pub(crate) fn header(self) -> String {
        match self.device {
            Some(device) => format!(
                "ojas:REFUSAL[class={},device={},reason={}]: ",
                self.class.as_str(),
                device.as_str(),
                self.reason.as_str()
            ),
            None => format!(
                "ojas:REFUSAL[class={},reason={}]: ",
                self.class.as_str(),
                self.reason.as_str()
            ),
        }
    }
}

/// `msg` prefixed with a structured refusal header.
pub(crate) fn refusal(desc: Refusal, msg: impl std::fmt::Display) -> String {
    format!("{}{msg}", desc.header())
}

/// Structured refusal for opening Metal when `ojas-metal` is not compiled in
/// (Metal is provided by the external `tessl`/`ojas-metal` extension crate).
pub(crate) fn metal_requires_macos() -> String {
    refusal(
        Refusal::device_unavailable(RefusalDevice::Metal, RefusalReason::NotCompiled),
        "metal: Metal backend is provided by the tessl/ojas-metal extension crate",
    )
}

/// Structured refusal for CUDA when no external CUDA provider is registered.
pub(crate) fn cuda_refused() -> String {
    refusal(
        Refusal::device_unavailable(RefusalDevice::Cuda, RefusalReason::NotCompiled),
        load::CUDA_REFUSED,
    )
}

/// Structured refusal descriptor for typed [`ojas_core::OjasError`] refusal
/// variants (`Unsupported` and `UnsupportedHeadDim`).
pub(crate) fn refusal_of_ojas(
    err: &ojas_core::OjasError,
    device: Option<RefusalDevice>,
) -> Option<Refusal> {
    use ojas_core::OjasError;
    match err {
        OjasError::Unsupported { .. } => {
            Some(Refusal::unsupported(device, RefusalReason::UnsupportedOp))
        }
        OjasError::UnsupportedHeadDim { .. } => Some(Refusal::unsupported(
            device,
            RefusalReason::UnsupportedHeadDim,
        )),
        _ => None,
    }
}

/// Structured refusal descriptor for typed [`ojas_device::DeviceError`]
/// availability/support variants (`NotCompiled`, `NoDevice`, `Unsupported`).
pub(crate) fn refusal_of_device(
    err: &ojas_device::DeviceError,
    device_override: Option<RefusalDevice>,
) -> Option<Refusal> {
    use ojas_device::DeviceError;
    match err {
        DeviceError::NotCompiled { kind } => Some(Refusal {
            class: RefusalClass::DeviceUnavailable,
            device: device_override.or_else(|| RefusalDevice::from_device(*kind)),
            reason: RefusalReason::NotCompiled,
        }),
        DeviceError::NoDevice { kind, .. } => Some(Refusal {
            class: RefusalClass::DeviceUnavailable,
            device: device_override.or_else(|| RefusalDevice::from_device(*kind)),
            reason: RefusalReason::NoDevice,
        }),
        DeviceError::Unsupported { kind, .. } => Some(Refusal {
            class: RefusalClass::DeviceUnavailable,
            device: device_override.or_else(|| RefusalDevice::from_device(*kind)),
            reason: RefusalReason::UnsupportedDevice,
        }),
        _ => None,
    }
}

/// The message of a call that left the trainer poisoned: unchanged when its
/// cause is a lost device (`E_DEVICE_LOST` stays, and is pinned), otherwise
/// `ojas:E_POISONED: ` plus the message with its own kind or refusal prefix,
/// if any, dropped. A message that is already `E_POISONED` is returned as it is.
pub(crate) fn poisoned_message(msg: String) -> String {
    let poisoned = ErrorKind::Poisoned.prefix();
    if msg.starts_with(poisoned) || msg.starts_with(ErrorKind::DeviceLost.prefix()) {
        return msg;
    }
    let cause = if let Some(rest) = msg.strip_prefix("ojas:E_") {
        rest.split_once(": ").map_or(msg.as_str(), |(_, tail)| tail)
    } else if let Some(rest) = msg.strip_prefix("ojas:REFUSAL[") {
        rest.split_once("]: ")
            .map_or(msg.as_str(), |(_, tail)| tail)
    } else {
        msg.as_str()
    };
    format!("{poisoned}{cause}")
}

/// `context: err`, prefixed with the kind or structured refusal of `err` when
/// it has one.
pub(crate) fn ojas_error(context: &str, err: &ojas_core::OjasError) -> String {
    ojas_error_on(context, err, None)
}

/// As [`ojas_error`], attaching an optional target device tag when `err` maps
/// to a structured refusal.
pub(crate) fn ojas_error_on(
    context: &str,
    err: &ojas_core::OjasError,
    device: Option<RefusalDevice>,
) -> String {
    if let Some(kind) = kind_of(err) {
        return kinded(kind, format!("{context}: {err}"));
    }
    if let Some(desc) = refusal_of_ojas(err, device) {
        return refusal(desc, format!("{context}: {err}"));
    }
    format!("{context}: {err}")
}

/// As [`ojas_error`] for a device open: [`ojas_device::DeviceError::Capacity`]
/// carries `E_CAPACITY`, while `NotCompiled`, `NoDevice` and `Unsupported`
/// carry structured refusal headers.
pub(crate) fn device_error(context: &str, err: &ojas_device::DeviceError) -> String {
    device_error_on(context, None, err)
}

/// As [`device_error`], overriding the refusal device tag when the requested
/// logical backend differs from the underlying HAL device (e.g. wgpu on macOS
/// Metal HAL).
pub(crate) fn device_error_on(
    context: &str,
    device_override: Option<RefusalDevice>,
    err: &ojas_device::DeviceError,
) -> String {
    match err {
        ojas_device::DeviceError::Capacity { .. } => {
            kinded(ErrorKind::Capacity, format!("{context}: {err}"))
        }
        _ => match refusal_of_device(err, device_override) {
            Some(desc) => refusal(desc, format!("{context}: {err}")),
            None => format!("{context}: {err}"),
        },
    }
}

/// Constant `SESSION_CAP`.
pub const SESSION_CAP: usize = session::SESSION_CAP;

/// Process-wide GPU device memory telemetry aggregated across active GPU
/// backends (Metal on macOS and wgpu) for external memory reporting in
/// `ojas-gusset-engine`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceMemoryStats {
    /// Total live device memory in bytes (including pool caches, excluding host
    /// staging allocations).
    pub device_live_bytes: u64,
    /// Unified-memory portion of `device_live_bytes` sharing system RAM with
    /// the host process (`0` for discrete VRAM).
    pub unified_device_bytes: u64,
    /// Currently parked wgpu teardown drops awaiting device idle.
    pub parked_drops: usize,
}

/// Returns the process-wide GPU device memory telemetry without blocking or
/// double-counting host staging or overlapping Metal allocations.
pub fn device_memory_stats() -> DeviceMemoryStats {
    let wgpu = ojas_wgpu::process_memory_stats();
    let (cuda_live, cuda_unified) = plugin::cuda_plugin_memory_stats();
    #[cfg(target_os = "macos")]
    {
        let metal = ojas_metal::process_memory_stats();
        // On macOS, `MTLDevice.currentAllocatedSize` is process-wide across all
        // Metal allocations (including wgpu's Metal HAL if active), so prefer
        // Metal's process-wide reading when active to avoid double-counting.
        if metal.device_live_bytes > 0 {
            return DeviceMemoryStats {
                device_live_bytes: metal.device_live_bytes.saturating_add(cuda_live),
                unified_device_bytes: metal.unified_device_bytes.saturating_add(cuda_unified),
                parked_drops: wgpu.parked_drops,
            };
        }
    }
    DeviceMemoryStats {
        device_live_bytes: wgpu.device_live_bytes.saturating_add(cuda_live),
        unified_device_bytes: wgpu.unified_device_bytes.saturating_add(cuda_unified),
        parked_drops: wgpu.parked_drops,
    }
}

#[cfg(test)]
mod abi_v2_tests;
#[cfg(test)]
mod adversarial_tests;
#[cfg(test)]
mod ops_tests;
#[cfg(test)]
mod tests;
