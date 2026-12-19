use crate::backend::BackendId;
use crate::dtype::DType;
use std::fmt;

/// Structured classification of why an allocation or capacity check failed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CapacityCause {
    /// A configured software memory budget cap was exceeded.
    #[default]
    BudgetCap,
    /// Physical device memory (VRAM) was exhausted.
    DeviceMemory,
    /// Free bytes exist in device arena slabs, but fragmentation prevented placing the request.
    ArenaFragmentation,
    /// A compiled kernel or PTX cache byte limit (such as `RuntimeConfig::cache_bytes`) was exceeded.
    KernelCache,
    /// The allocation request exceeds what the allocator or device can ever hold, or overflows size arithmetic.
    TooLarge,
    /// The device driver returned an out-of-memory error without a known cap.
    DriverOom,
}

impl CapacityCause {
    /// Human-readable label for the limit/capacity figure in error messages.
    pub fn limit_label(self) -> &'static str {
        match self {
            CapacityCause::BudgetCap => "cap",
            CapacityCause::DeviceMemory | CapacityCause::ArenaFragmentation => "free VRAM",
            CapacityCause::KernelCache => "cache limit",
            CapacityCause::TooLarge | CapacityCause::DriverOom => "limit",
        }
    }

    /// Actionable recovery hint matching this failure cause.
    pub fn recovery_hint(self) -> &'static str {
        match self {
            CapacityCause::BudgetCap => "lower batch size or raise the budget cap",
            CapacityCause::DeviceMemory => {
                "lower batch size, enable activation checkpointing, or free GPU memory held by other processes"
            }
            CapacityCause::ArenaFragmentation => {
                "lower batch size, enable activation checkpointing, or reduce arena fragmentation"
            }
            CapacityCause::KernelCache => "raise RuntimeConfig::cache_bytes",
            CapacityCause::TooLarge => "check tensor dimensions or reduce the allocation size",
            CapacityCause::DriverOom => {
                "check concurrent GPU processes, lower batch size, or verify tensor dimensions"
            }
        }
    }
}

/// Optional boxed diagnostic payload for [`OjasError::CapacityExceeded`].
///
/// Boxed inside the enum variant so `size_of::<OjasError>()` stays bounded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapacityDetail {
    /// Structured classification of why capacity was exceeded.
    pub cause: CapacityCause,
    /// Operation label, e.g. `"alloc cuBLAS workspace"` or `"NvrtcCache k1_matmul"`.
    pub op: Option<String>,
    /// Backend-specific diagnostic text (e.g. arena idle bytes, cache limit, driver message).
    pub detail: Option<String>,
    /// Device ordinal, when known.
    pub device_ordinal: Option<usize>,
    /// Device model name, when known.
    pub device_name: Option<String>,
    /// Total device memory (VRAM) in bytes, when known.
    pub total_vram: Option<u64>,
    /// Whether `requested` on [`OjasError::CapacityExceeded`] is a known count.
    pub requested_known: bool,
    /// Whether `cap` on [`OjasError::CapacityExceeded`] is a known limit.
    pub cap_known: bool,
    /// Whether `live` on [`OjasError::CapacityExceeded`] is a known count.
    pub live_known: bool,
}

impl Default for CapacityDetail {
    fn default() -> Self {
        Self::new(CapacityCause::BudgetCap)
    }
}

impl CapacityDetail {
    /// Create a diagnostic detail payload with the given cause and all counts marked known.
    pub fn new(cause: CapacityCause) -> Self {
        CapacityDetail {
            cause,
            op: None,
            detail: None,
            device_ordinal: None,
            device_name: None,
            total_vram: None,
            requested_known: true,
            cap_known: true,
            live_known: true,
        }
    }

    /// Attach the failing operation label.
    pub fn with_op(mut self, op: impl Into<String>) -> Self {
        self.op = Some(op.into());
        self
    }

    /// Attach backend-specific detail text.
    pub fn with_detail(mut self, detail: impl Into<String>) -> Self {
        self.detail = Some(detail.into());
        self
    }

    /// Attach device context (ordinal, model name, and optional total VRAM in bytes).
    pub fn with_device(
        mut self,
        ordinal: usize,
        name: impl Into<String>,
        total_vram: Option<u64>,
    ) -> Self {
        self.device_ordinal = Some(ordinal);
        self.device_name = Some(name.into());
        self.total_vram = total_vram;
        self
    }

    /// Record which of the three numeric fields (`requested`, `cap`, `live`) were known.
    pub fn with_known_counts(
        mut self,
        requested_known: bool,
        cap_known: bool,
        live_known: bool,
    ) -> Self {
        self.requested_known = requested_known;
        self.cap_known = cap_known;
        self.live_known = live_known;
        self
    }
}

/// Recoverable failure on a library path.
///
/// Library code returns this instead of panicking. [`OjasError::Poisoned`]
/// stays in the enum so existing matches keep compiling. [`crate::Budget`]
/// charges an atomic counter, and its trim-handler list recovers a poisoned
/// lock instead of failing, so no budget call returns `Poisoned`.
///
/// `#[non_exhaustive]`: new variants may be added (the typed
/// [`OjasError::WaitTimeout`] was), so a `match` outside `ojas-core` needs a
/// wildcard arm. Make it fail closed: an error this build does not know is
/// never success, and never a weaker kind than the nearest known one.
#[derive(Debug)]
#[non_exhaustive]
pub enum OjasError {
    /// `Shape` variant (shape).
    Shape {
        /// Op (`op`).
        op: &'static str,
        /// Detail (`detail`).
        detail: String,
    },
    /// `Dtype` variant (dtype).
    Dtype {
        /// Op (`op`).
        op: &'static str,
        /// Expected (`expected`).
        expected: DType,
        /// Got (`got`).
        got: DType,
    },
    /// `OutOfRange` variant (out of range).
    OutOfRange {
        /// Op (`op`).
        op: &'static str,
        /// Detail (`detail`).
        detail: String,
    },
    /// `NonFinite` variant (non finite).
    NonFinite {
        /// Op (`op`).
        op: &'static str,
    },
    /// Head dimension the selected backend's kernel cannot run.
    /// Metal refuses values above [`crate::backend_contract::METAL_MAX_HEAD_DIM`] (the causal
    /// forward) and [`crate::backend_contract::METAL_MAX_GENERAL_HEAD_DIM`] (the backward, the
    /// general attention kernels, cached attention).
    UnsupportedHeadDim {
        /// Head dim (`head_dim`).
        head_dim: u32,
        /// Limit (`limit`).
        limit: u32,
    },
    /// The request would pass a configured byte cap, or the allocator refused it.
    /// The cap is not lowered to fit the request.
    ///
    /// When `detail` is `None`, the failure defaults to [`CapacityCause::BudgetCap`]
    /// with all three counts known. Backends with richer failure context attach a
    /// boxed [`CapacityDetail`] via [`OjasError::capacity_exceeded_with`].
    CapacityExceeded {
        /// Requested (`requested`).
        requested: u64,
        /// Cap (`cap`).
        cap: u64,
        /// Live (`live`).
        live: u64,
        /// Optional structured capacity diagnostics (cause, op, device context, known-count flags).
        detail: Option<Box<CapacityDetail>>,
    },
    /// `Poisoned` variant (poisoned).
    Poisoned,
    /// The backend's device can no longer run work: wgpu's device-lost
    /// callback fired, Metal's runtime was poisoned (a command buffer faulted
    /// on the GPU, or tessl's third consecutive event-wait timeout,
    /// `CONSECUTIVE_EVENT_WAIT_TIMEOUTS` in `tessl/src/runtime.rs`), or another
    /// backend reported an unrecoverable device error. A single wait that merely ran out of
    /// budget is not a loss: it is [`OjasError::WaitTimeout`]. Set by the
    /// backend where it detects the loss; loss is permanent, so every later
    /// call on that backend fails too. Open a new backend to continue.
    DeviceLost {
        /// Backend (`backend`).
        backend: BackendId,
        /// Detail (`detail`).
        detail: String,
    },
    /// A wait for the device to finish recorded work ran out of its budget
    /// before the work did. The work is slow, not faulted: it is still
    /// queued, nothing was reset or recycled early, and the backend stays
    /// usable. **Retryable**: the next sync point waits again, and a wait
    /// that completes means everything recorded finished. A call that failed
    /// before it committed anything (an upload, a read) can be repeated. A
    /// call whose work was already committed must not be: for a provider run
    /// (`MetalBackend::with_runtime`) the closure ran and its work is
    /// committed, not complete, so call `sync` until it returns `Ok` and never
    /// run the closure again, which would apply it twice.
    ///
    /// An op that had already committed its work before the wait (an in-place
    /// optimizer step, a cache write, a gradient accumulation) returns `Ok`,
    /// and its effect lands exactly once when the device finishes. The
    /// timeout is held and reported at the next sync point (`sync`, a
    /// download, an upload, a clip-norm) unless a later wait completes first;
    /// a completed wait clears it and nothing else does. A sync point that
    /// times out again keeps the work pending. A backend that gives up after
    /// repeated timeouts reports [`OjasError::DeviceLost`] instead (Metal:
    /// the third consecutive one). The streak counts every wait on the
    /// device, including the backend's own waits while it encodes an op
    /// (command-buffer backpressure), not only the waits a caller asked for:
    /// the op that takes the third one gets `DeviceLost`.
    ///
    /// A host lease on a mapped buffer (`Tensor::host_view`,
    /// `Tensor::host_view_window`, `Tensor::to_host`) whose wait for the
    /// device's last use ran out of budget is one too
    /// ([`crate::FenceError::TimedOut`] through
    /// [`crate::FenceError::into_ojas`]): the lease took nothing, so the read
    /// can be repeated.
    ///
    /// `waited_ms` is the budget that ran out and `detail` is the backend's
    /// own description. Shared by every backend that bounds a device wait
    /// (Metal today).
    WaitTimeout {
        /// Backend (`backend`).
        backend: BackendId,
        /// Waited ms (`waited_ms`).
        waited_ms: u64,
        /// Detail (`detail`).
        detail: String,
    },
    /// `Backend` variant (backend).
    Backend {
        /// Id (`id`).
        id: BackendId,
        /// Detail (`detail`).
        detail: String,
    },
    /// Filesystem or checkpoint I/O failure (for example, a missing or
    /// unreadable safetensors file). Distinct from [`OjasError::Backend`],
    /// which reports compute-backend execution errors.
    Io {
        /// Op (`op`).
        op: &'static str,
        /// Detail (`detail`).
        detail: String,
    },
    /// The named backend cannot run this op. There is no CPU fallback.
    Unsupported {
        /// Op (`op`).
        op: &'static str,
        /// Detail (`detail`).
        detail: String,
    },
    /// The tensor lives on a different device than the call needs.
    /// `found` is `None` for host memory. Nothing is copied implicitly;
    /// call [`crate::Tensor::to_host`] or [`crate::BackendCore::upload`].
    Placement {
        /// Op (`op`).
        op: &'static str,
        /// Expected (`expected`).
        expected: Option<BackendId>,
        /// Found (`found`).
        found: Option<BackendId>,
    },
}

impl OjasError {
    /// The one way to build [`OjasError::WaitTimeout`]: a wait on `backend`
    /// ran out of its `waited_ms` budget, and `detail` is the backend's own
    /// description. Every backend that classifies a timed-out wait goes
    /// through here, so the variant is built in one place.
    pub fn wait_timeout(backend: BackendId, waited_ms: u64, detail: impl Into<String>) -> Self {
        OjasError::WaitTimeout {
            backend,
            waited_ms,
            detail: detail.into(),
        }
    }

    /// Build a budget-cap [`OjasError::CapacityExceeded`] with known byte counts.
    pub fn capacity_exceeded(requested: u64, cap: u64, live: u64) -> Self {
        OjasError::CapacityExceeded {
            requested,
            cap,
            live,
            detail: None,
        }
    }

    /// Build a [`OjasError::CapacityExceeded`] with structured diagnostic context
    /// and optional byte counts (rendering unknown counts cleanly instead of `0 bytes`).
    pub fn capacity_exceeded_with(
        requested: Option<u64>,
        cap: Option<u64>,
        live: Option<u64>,
        mut detail: CapacityDetail,
    ) -> Self {
        detail.requested_known = requested.is_some();
        detail.cap_known = cap.is_some();
        detail.live_known = live.is_some();
        OjasError::CapacityExceeded {
            requested: requested.unwrap_or(0),
            cap: cap.unwrap_or(0),
            live: live.unwrap_or(0),
            detail: Some(Box::new(detail)),
        }
    }

    /// The structured capacity cause, if this error is [`OjasError::CapacityExceeded`].
    /// Defaults to [`CapacityCause::BudgetCap`] when `detail` is `None`.
    pub fn capacity_cause(&self) -> Option<CapacityCause> {
        match self {
            OjasError::CapacityExceeded { detail, .. } => Some(
                detail
                    .as_deref()
                    .map_or(CapacityCause::BudgetCap, |d| d.cause),
            ),
            _ => None,
        }
    }

    /// The optional structured capacity diagnostic payload, if present.
    pub fn capacity_detail(&self) -> Option<&CapacityDetail> {
        match self {
            OjasError::CapacityExceeded { detail, .. } => detail.as_deref(),
            _ => None,
        }
    }
}

/// Format a byte count with human-readable MiB or GiB units alongside raw bytes.
pub fn fmt_bytes(bytes: u64) -> String {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * 1024 * 1024;
    if bytes >= GIB {
        format!("{:.2} GiB ({bytes} bytes)", bytes as f64 / GIB as f64)
    } else if bytes >= MIB {
        format!("{:.2} MiB ({bytes} bytes)", bytes as f64 / MIB as f64)
    } else {
        format!("{bytes} bytes")
    }
}

fn fmt_opt_bytes(bytes: u64, known: bool) -> String {
    if known {
        fmt_bytes(bytes)
    } else {
        "unknown".to_string()
    }
}

fn fmt_device_context(detail: &CapacityDetail) -> Option<String> {
    let mut parts = Vec::new();
    match (detail.device_ordinal, detail.device_name.as_deref()) {
        (Some(ord), Some(name)) => parts.push(format!("device {ord}: {name}")),
        (Some(ord), None) => parts.push(format!("device {ord}")),
        (None, Some(name)) => parts.push(name.to_string()),
        (None, None) => {}
    }
    if let Some(total) = detail.total_vram {
        parts.push(format!("total VRAM {}", fmt_bytes(total)));
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(", "))
    }
}

impl fmt::Display for OjasError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OjasError::Shape { op, detail } => write!(f, "{op}: shape: {detail}"),
            OjasError::Dtype { op, expected, got } => {
                write!(f, "{op}: dtype: expected {expected:?}, got {got:?}")
            }
            OjasError::OutOfRange { op, detail } => write!(f, "{op}: out of range: {detail}"),
            OjasError::NonFinite { op } => write!(f, "{op}: non-finite value"),
            OjasError::UnsupportedHeadDim { head_dim, limit } => {
                write!(f, "unsupported head dim {head_dim} (limit {limit})")
            }
            OjasError::CapacityExceeded {
                requested,
                cap,
                live,
                detail,
            } => {
                let Some(d) = detail.as_deref() else {
                    return write!(
                        f,
                        "capacity exceeded: requested {}, cap {}, live {} (hint: {})",
                        fmt_bytes(*requested),
                        fmt_bytes(*cap),
                        fmt_bytes(*live),
                        CapacityCause::BudgetCap.recovery_hint(),
                    );
                };
                if let Some(op) = d.op.as_deref() {
                    write!(f, "{op}: ")?;
                }
                write!(f, "capacity exceeded")?;
                if let Some(dev) = fmt_device_context(d) {
                    write!(f, " [{dev}]")?;
                }
                write!(
                    f,
                    ": requested {}, {} {}, live {}",
                    fmt_opt_bytes(*requested, d.requested_known),
                    d.cause.limit_label(),
                    fmt_opt_bytes(*cap, d.cap_known),
                    fmt_opt_bytes(*live, d.live_known),
                )?;
                if let Some(text) = d.detail.as_deref().filter(|s| !s.is_empty()) {
                    write!(f, ": {text}")?;
                }
                write!(f, " (hint: {})", d.cause.recovery_hint())
            }
            OjasError::Poisoned => write!(
                f,
                "poisoned (call Trainer::poison_cause() to inspect the triggering error and recreate Trainer from the last checkpoint)"
            ),
            OjasError::DeviceLost { backend, detail } => {
                write!(f, "backend {backend:?}: device lost: {detail}")
            }
            OjasError::WaitTimeout {
                backend,
                waited_ms,
                detail,
            } => write!(
                f,
                "backend {backend:?}: device wait timed out after {waited_ms} ms (retryable): {detail}"
            ),
            OjasError::Backend { id, detail } => write!(f, "backend {id:?}: {detail}"),
            OjasError::Io { op, detail } => write!(f, "{op}: io: {detail}"),
            OjasError::Unsupported { op, detail } => write!(f, "{op}: unsupported: {detail}"),
            OjasError::Placement {
                op,
                expected,
                found,
            } => {
                let place = |id: &Option<BackendId>| match id {
                    Some(id) => format!("{id:?} device"),
                    None => "host".to_string(),
                };
                let hint = match (expected, found) {
                    (None, Some(_)) => "call Tensor::to_host to copy to host",
                    (Some(_), None) => "call BackendCore::upload to copy to device",
                    (Some(_), Some(_)) => {
                        "call Tensor::to_host then BackendCore::upload to transfer between devices"
                    }
                    (None, None) => "check tensor placement",
                };
                write!(
                    f,
                    "{op}: tensor is on {}, expected {} (hint: {hint})",
                    place(found),
                    place(expected),
                )
            }
        }
    }
}

impl std::error::Error for OjasError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capacity_exceeded_displays_mib_gib_raw_bytes_and_hint() {
        let mib = OjasError::capacity_exceeded(16 * 1024 * 1024, 8 * 1024 * 1024, 4 * 1024 * 1024)
            .to_string();
        assert!(mib.contains("16.00 MiB (16777216 bytes)"), "{mib}");
        assert!(mib.contains("8.00 MiB (8388608 bytes)"), "{mib}");
        assert!(mib.contains("4.00 MiB (4194304 bytes)"), "{mib}");
        assert!(mib.contains("lower batch size"), "{mib}");
        assert!(mib.contains("raise the budget cap"), "{mib}");

        let gib = OjasError::capacity_exceeded(2 * 1024 * 1024 * 1024, 1024 * 1024 * 1024, 512)
            .to_string();
        assert!(gib.contains("2.00 GiB (2147483648 bytes)"), "{gib}");
        assert!(gib.contains("1.00 GiB (1073741824 bytes)"), "{gib}");
        assert!(gib.contains("512 bytes"), "{gib}");
    }

    #[test]
    fn ojas_error_size_remains_bounded() {
        assert!(
            std::mem::size_of::<OjasError>() <= 48,
            "OjasError grew to {} bytes",
            std::mem::size_of::<OjasError>()
        );
    }

    #[test]
    fn io_error_displays_op_and_detail() {
        let err = OjasError::Io {
            op: "DenseCausalLm::load_hf_weights",
            detail: "/tmp/missing.safetensors: No such file or directory".to_string(),
        };
        let rendered = err.to_string();
        assert!(
            rendered.contains("DenseCausalLm::load_hf_weights"),
            "{rendered}"
        );
        assert!(rendered.contains("io:"), "{rendered}");
        assert!(rendered.contains("/tmp/missing.safetensors"), "{rendered}");
    }

    #[test]
    fn capacity_exceeded_formats_cause_specific_labels_hints_and_unknowns() {
        let frag = OjasError::capacity_exceeded_with(
            Some(64 << 20),
            Some(32 << 20),
            Some(4 << 30),
            CapacityDetail::new(CapacityCause::ArenaFragmentation)
                .with_op("alloc act")
                .with_device(0, "NVIDIA H100 80GB HBM3", Some(80 << 30))
                .with_detail("device arena has 128.00 MiB idle in its slabs"),
        );
        let s = frag.to_string();
        assert!(s.contains("alloc act"), "{s}");
        assert!(s.contains("device 0: NVIDIA H100 80GB HBM3"), "{s}");
        assert!(s.contains("total VRAM 80.00 GiB"), "{s}");
        assert!(s.contains("free VRAM 32.00 MiB"), "{s}");
        assert!(s.contains("arena fragmentation"), "{s}");
        assert!(s.contains("activation checkpointing"), "{s}");
        assert!(!s.contains("raise the budget cap"), "{s}");

        let cache = OjasError::capacity_exceeded_with(
            Some(128 << 20),
            Some(64 << 20),
            Some(16 << 20),
            CapacityDetail::new(CapacityCause::KernelCache)
                .with_op("NvrtcCache k1_matmul")
                .with_detail("compiled image exceeds RuntimeConfig::cache_bytes"),
        );
        let s = cache.to_string();
        assert!(s.contains("NvrtcCache k1_matmul"), "{s}");
        assert!(s.contains("cache limit 64.00 MiB"), "{s}");
        assert!(s.contains("raise RuntimeConfig::cache_bytes"), "{s}");
        assert!(!s.contains("lower batch size"), "{s}");

        let driver = OjasError::capacity_exceeded_with(
            Some(16 << 20),
            None,
            Some(2 << 30),
            CapacityDetail::new(CapacityCause::DriverOom)
                .with_op("upload weights")
                .with_detail("CUDA_ERROR_OUT_OF_MEMORY"),
        );
        let s = driver.to_string();
        assert!(s.contains("upload weights"), "{s}");
        assert!(s.contains("requested 16.00 MiB"), "{s}");
        assert!(s.contains("limit unknown"), "{s}");
        assert!(!s.contains("limit 0 bytes"), "{s}");
        assert!(!s.contains("cap 0 bytes"), "{s}");
        assert!(s.contains("concurrent GPU processes"), "{s}");

        let too_large = OjasError::capacity_exceeded_with(
            Some(u64::MAX),
            None,
            None,
            CapacityDetail::new(CapacityCause::TooLarge).with_op("alloc huge"),
        );
        let s = too_large.to_string();
        assert!(s.contains("limit unknown"), "{s}");
        assert!(s.contains("live unknown"), "{s}");
        assert!(s.contains("check tensor dimensions"), "{s}");
    }

    #[test]
    fn placement_displays_transfer_hints() {
        let to_host = OjasError::Placement {
            op: "host_op",
            expected: None,
            found: Some(BackendId::Cuda),
        }
        .to_string();
        assert!(to_host.contains("Tensor::to_host"), "{to_host}");

        let upload = OjasError::Placement {
            op: "device_op",
            expected: Some(BackendId::Cuda),
            found: None,
        }
        .to_string();
        assert!(upload.contains("BackendCore::upload"), "{upload}");

        let cross = OjasError::Placement {
            op: "cross_op",
            expected: Some(BackendId::Cuda),
            found: Some(BackendId::Metal),
        }
        .to_string();
        assert!(cross.contains("Tensor::to_host"), "{cross}");
        assert!(cross.contains("BackendCore::upload"), "{cross}");
    }

    #[test]
    fn poisoned_displays_recovery_guidance() {
        let msg = OjasError::Poisoned.to_string();
        assert!(msg.starts_with("poisoned"), "{msg}");
        assert!(msg.contains("Trainer::poison_cause"), "{msg}");
        assert!(msg.contains("checkpoint"), "{msg}");
    }
}
