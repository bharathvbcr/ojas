use crate::backend::BackendId;
use crate::dtype::DType;
use std::fmt;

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
    CapacityExceeded {
        /// Requested (`requested`).
        requested: u64,
        /// Cap (`cap`).
        cap: u64,
        /// Live (`live`).
        live: u64,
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
}

fn fmt_bytes(bytes: u64) -> String {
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
            } => write!(
                f,
                "capacity exceeded: requested {}, cap {}, live {} (hint: lower batch size or raise the budget cap)",
                fmt_bytes(*requested),
                fmt_bytes(*cap),
                fmt_bytes(*live),
            ),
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
        let mib = OjasError::CapacityExceeded {
            requested: 16 * 1024 * 1024,
            cap: 8 * 1024 * 1024,
            live: 4 * 1024 * 1024,
        }
        .to_string();
        assert!(mib.contains("16.00 MiB (16777216 bytes)"), "{mib}");
        assert!(mib.contains("8.00 MiB (8388608 bytes)"), "{mib}");
        assert!(mib.contains("4.00 MiB (4194304 bytes)"), "{mib}");
        assert!(mib.contains("lower batch size"), "{mib}");
        assert!(mib.contains("raise the budget cap"), "{mib}");

        let gib = OjasError::CapacityExceeded {
            requested: 2 * 1024 * 1024 * 1024,
            cap: 1024 * 1024 * 1024,
            live: 512,
        }
        .to_string();
        assert!(gib.contains("2.00 GiB (2147483648 bytes)"), "{gib}");
        assert!(gib.contains("1.00 GiB (1073741824 bytes)"), "{gib}");
        assert!(gib.contains("512 bytes"), "{gib}");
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
