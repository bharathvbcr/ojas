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

mod engine;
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
mod profile;
mod session;
mod tokenize;
mod train;
mod wire;

pub use engine::{
    dispatch, install_engine, OP_FREE, OP_GENERATE, OP_INSPECT, OP_LOAD, OP_NEW, OP_PANIC,
    OP_RESUME, OP_SAMPLE, OP_SAVE, OP_SET_MEMORY_CEILING, OP_STEP_RETIRED, OP_SYSTEM_PROFILE,
    OP_TOKENIZE, OP_TOKENIZER, OP_TRAIN_OPEN, OP_TRAIN_STEP,
};
pub use external::{
    register_external_device_provider, unregister_external_device_provider, ExternalDeviceProvider,
    ExternalMemory,
};
pub use generate::{argmax, generate_argmax, GEN_LOGITS};
pub use load::{
    inspect, resolve_dir_under_root, resolve_under_root, CUDA_REFUSED, DEVICE_CUDA, INLINE_PATH_MAX,
};
pub use session::{
    clear_last_error, clear_sessions, last_error, memory_ceiling, reset_sessions, session_count,
    set_last_error, set_memory_ceiling, set_model_root, take_last_error, try_free, DeviceKind,
    Session, DEFAULT_MEMORY_CEILING_BYTES,
};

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
    /// The requested GPU device or runtime is unavailable on this host or build
    /// (missing adapter, no Metal 4 runtime, off-macOS Metal, or unprovided CUDA).
    DeviceUnavailable,
    /// The requested operation, configuration, or trainer state is unsupported
    /// (unsupported GPU numerics, unsupported Metal head dimension, or invalid
    /// trainer state).
    Unsupported,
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
            ErrorKind::DeviceUnavailable => "ojas:E_DEVICE_UNAVAILABLE: ",
            ErrorKind::Unsupported => "ojas:E_UNSUPPORTED: ",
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
        OjasError::Unsupported { .. } | OjasError::UnsupportedHeadDim { .. } => {
            Some(ErrorKind::Unsupported)
        }
        // Every other current variant has no kind, named so that a new
        // variant is a decision here rather than a silent `None`.
        OjasError::Shape { .. }
        | OjasError::Dtype { .. }
        | OjasError::OutOfRange { .. }
        | OjasError::Backend { .. }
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

/// The message of a call that left the trainer poisoned: unchanged when its
/// cause is a lost device (`E_DEVICE_LOST` stays, and is pinned), otherwise
/// `ojas:E_POISONED: ` plus the message with its own kind prefix, if any,
/// dropped. A message that is already `E_POISONED` is returned as it is.
pub(crate) fn poisoned_message(msg: String) -> String {
    let poisoned = ErrorKind::Poisoned.prefix();
    if msg.starts_with(poisoned) || msg.starts_with(ErrorKind::DeviceLost.prefix()) {
        return msg;
    }
    let cause = match msg.strip_prefix("ojas:E_") {
        Some(rest) => rest.split_once(": ").map_or(msg.as_str(), |(_, tail)| tail),
        None => msg.as_str(),
    };
    format!("{poisoned}{cause}")
}

/// `context: err`, prefixed with the kind of `err` when it has one.
pub(crate) fn ojas_error(context: &str, err: &ojas_core::OjasError) -> String {
    match kind_of(err) {
        Some(kind) => kinded(kind, format!("{context}: {err}")),
        None => format!("{context}: {err}"),
    }
}

/// As [`ojas_error`] for a device open: `Capacity`, `NoDevice`, `NotCompiled`,
/// and `Unsupported` carry typed kinds; runtime faults (`Init`, `Compile`,
/// `Launch`) and `DeviceMismatch` stay unprefixed.
pub(crate) fn device_error(context: &str, err: &ojas_device::DeviceError) -> String {
    use ojas_device::DeviceError;
    match err {
        DeviceError::Capacity { .. } => kinded(ErrorKind::Capacity, format!("{context}: {err}")),
        DeviceError::NoDevice { .. } | DeviceError::NotCompiled { .. } => {
            kinded(ErrorKind::DeviceUnavailable, format!("{context}: {err}"))
        }
        DeviceError::Unsupported { .. } => {
            kinded(ErrorKind::Unsupported, format!("{context}: {err}"))
        }
        DeviceError::Init { .. }
        | DeviceError::Compile { .. }
        | DeviceError::Launch { .. }
        | DeviceError::DeviceMismatch { .. } => format!("{context}: {err}"),
    }
}

/// Format a Metal device open error on macOS: typed [`OjasError`] kinds pass
/// through [`kind_of`], and a Metal backend open failure (missing Metal device
/// or missing Metal 4 runtime) carries [`ErrorKind::DeviceUnavailable`].
#[cfg(any(target_os = "macos", test))]
pub(crate) fn metal_open_error(err: &ojas_core::OjasError) -> String {
    match kind_of(err) {
        Some(kind) => kinded(kind, format!("metal: {err}")),
        None if matches!(
            err,
            ojas_core::OjasError::Backend {
                id: ojas_core::BackendId::Metal,
                ..
            }
        ) =>
        {
            kinded(ErrorKind::DeviceUnavailable, format!("metal: {err}"))
        }
        None => format!("metal: {err}"),
    }
}

pub const SESSION_CAP: usize = session::SESSION_CAP;

#[cfg(test)]
mod adversarial_tests;
#[cfg(test)]
mod ops_tests;
#[cfg(test)]
mod tests;
