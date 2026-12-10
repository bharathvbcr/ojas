use crate::backend::BackendId;
use crate::dtype::DType;
use std::fmt;

/// What limit a [`OjasError::CapacityExceeded`] refusal compared the request against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapacityKind {
    /// The process or backend [`crate::Budget`] cap.
    Budget,
    /// Free memory reported by the device or driver (e.g. VRAM).
    DeviceFree,
}

impl CapacityKind {
    fn label(self) -> &'static str {
        match self {
            CapacityKind::Budget => "budget cap",
            CapacityKind::DeviceFree => "device free memory",
        }
    }
}

fn format_bytes(bytes: u64) -> String {
    const KIB: u64 = 1 << 10;
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    if bytes >= GIB {
        format!("{:.2} GiB ({bytes} bytes)", bytes as f64 / GIB as f64)
    } else if bytes >= MIB {
        format!("{:.2} MiB ({bytes} bytes)", bytes as f64 / MIB as f64)
    } else if bytes >= KIB {
        format!("{:.2} KiB ({bytes} bytes)", bytes as f64 / KIB as f64)
    } else {
        format!("{bytes} bytes")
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
    Shape {
        op: &'static str,
        detail: String,
    },
    Dtype {
        op: &'static str,
        expected: DType,
        got: DType,
    },
    OutOfRange {
        op: &'static str,
        detail: String,
    },
    NonFinite {
        op: &'static str,
        detail: Option<String>,
    },
    /// Every target in the batch matched `ignore_index`, leaving no valid
    /// tokens to compute a loss over.
    EmptyTargetBatch {
        op: &'static str,
    },
    /// Head dimension the selected backend's kernel cannot run.
    /// Metal refuses values above [`crate::METAL_MAX_HEAD_DIM`] (the causal
    /// forward) and [`crate::METAL_MAX_GENERAL_HEAD_DIM`] (the backward, the
    /// general attention kernels, cached attention).
    UnsupportedHeadDim {
        head_dim: u32,
        limit: u32,
    },
    /// The request would pass a configured byte cap, or the allocator refused it.
    /// The cap is not lowered to fit the request.
    CapacityExceeded {
        op: String,
        detail: String,
        requested: Option<u64>,
        cap: Option<u64>,
        live: Option<u64>,
        cap_kind: CapacityKind,
    },
    Poisoned {
        cause: String,
    },
    /// The backend's device can no longer run work: wgpu's device-lost
    /// callback fired, Metal's runtime was poisoned (a command buffer faulted
    /// on the GPU, or tessl's third consecutive event-wait timeout,
    /// `CONSECUTIVE_EVENT_WAIT_TIMEOUTS` in `tessl/src/runtime.rs`), or another
    /// backend reported an unrecoverable device error. A single wait that merely ran out of
    /// budget is not a loss: it is [`OjasError::WaitTimeout`]. Set by the
    /// backend where it detects the loss; loss is permanent, so every later
    /// call on that backend fails too. Open a new backend to continue.
    DeviceLost {
        backend: BackendId,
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
        backend: BackendId,
        waited_ms: u64,
        detail: String,
    },
    Backend {
        id: BackendId,
        detail: String,
    },
    /// The named backend cannot run this op. There is no CPU fallback.
    Unsupported {
        op: &'static str,
        detail: String,
    },
    /// The tensor lives on a different device than the call needs.
    /// `found` is `None` for host memory. Nothing is copied implicitly;
    /// call [`crate::Tensor::to_host`] or [`crate::BackendCore::upload`].
    Placement {
        op: &'static str,
        operand: &'static str,
        expected: Option<BackendId>,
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

    /// Build [`OjasError::CapacityExceeded`] for a [`crate::Budget`] cap refusal.
    pub fn budget_exceeded(op: impl Into<String>, requested: u64, cap: u64, live: u64) -> Self {
        OjasError::CapacityExceeded {
            op: op.into(),
            detail: String::new(),
            requested: Some(requested),
            cap: Some(cap),
            live: Some(live),
            cap_kind: CapacityKind::Budget,
        }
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
            OjasError::NonFinite { op, detail } => match detail {
                Some(detail) if !detail.is_empty() => {
                    write!(f, "{op}: non-finite value: {detail}")
                }
                _ => write!(f, "{op}: non-finite value"),
            },
            OjasError::EmptyTargetBatch { op } => write!(
                f,
                "{op}: empty target batch: all targets are masked (match ignore_index); \
                 provide at least one unmasked target or use NonFinitePolicy::SkipBatch"
            ),
            OjasError::UnsupportedHeadDim { head_dim, limit } => {
                write!(f, "unsupported head dim {head_dim} (limit {limit})")
            }
            OjasError::CapacityExceeded {
                op,
                detail,
                requested,
                cap,
                live,
                cap_kind,
            } => {
                if !op.is_empty() {
                    write!(f, "{op}: ")?;
                }
                write!(f, "capacity exceeded ({})", cap_kind.label())?;
                let mut parts: Vec<String> = Vec::with_capacity(3);
                if let Some(r) = requested {
                    parts.push(format!("requested {}", format_bytes(*r)));
                }
                if let Some(c) = cap {
                    parts.push(format!("{} {}", cap_kind.label(), format_bytes(*c)));
                }
                if let Some(l) = live {
                    parts.push(format!("live {}", format_bytes(*l)));
                }
                if !parts.is_empty() {
                    write!(f, ": {}", parts.join(", "))?;
                }
                if !detail.is_empty() {
                    write!(f, ": {detail}")?;
                }
                Ok(())
            }
            OjasError::Poisoned { cause } => {
                if cause.is_empty() {
                    write!(f, "poisoned; resume from a checkpoint to recover")
                } else {
                    write!(
                        f,
                        "poisoned ({cause}); resume from a checkpoint to recover"
                    )
                }
            }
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
                operand,
                expected,
                found,
            } => {
                let place = |id: &Option<BackendId>| match id {
                    Some(id) => format!("{id:?} device"),
                    None => "host".to_string(),
                };
                let hint = match (found, expected) {
                    (Some(_), None) => "call Tensor::to_host to copy it to the host",
                    (None, Some(_)) => "call BackendCore::upload to copy it to the device",
                    (Some(_), Some(_)) => {
                        "call Tensor::to_host then BackendCore::upload to move it between devices"
                    }
                    (None, None) => "ensure the tensor is on the expected device",
                };
                if operand.is_empty() {
                    write!(
                        f,
                        "{op}: tensor is on {}, expected {} ({hint})",
                        place(found),
                        place(expected)
                    )
                } else {
                    write!(
                        f,
                        "{op}: operand `{operand}` is on {}, expected {} ({hint})",
                        place(found),
                        place(expected)
                    )
                }
            }
        }
    }
}

impl std::error::Error for OjasError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capacity_exceeded_formats_mib_gib_and_omits_unknown_counters() {
        let budget = OjasError::budget_exceeded(
            "Budget::try_reserve",
            4 * (1 << 20),
            2 * (1 << 30),
            1 << 20,
        );
        let text = budget.to_string();
        assert!(text.contains("Budget::try_reserve"), "{text}");
        assert!(text.contains("budget cap"), "{text}");
        assert!(text.contains("4.00 MiB"), "{text}");
        assert!(text.contains("2.00 GiB"), "{text}");
        assert!(text.contains("1.00 MiB"), "{text}");

        let driver_oom = OjasError::CapacityExceeded {
            op: "cuMemAlloc".to_string(),
            detail: "CUDA_ERROR_OUT_OF_MEMORY".to_string(),
            requested: None,
            cap: None,
            live: None,
            cap_kind: CapacityKind::DeviceFree,
        };
        let oom_text = driver_oom.to_string();
        assert!(oom_text.contains("cuMemAlloc"), "{oom_text}");
        assert!(oom_text.contains("device free memory"), "{oom_text}");
        assert!(oom_text.contains("CUDA_ERROR_OUT_OF_MEMORY"), "{oom_text}");
        assert!(!oom_text.contains("0 bytes"), "{oom_text}");
        assert!(!oom_text.contains("requested"), "{oom_text}");
        assert!(!oom_text.contains("live"), "{oom_text}");
    }

    #[test]
    fn poisoned_includes_cause_and_recovery_hint() {
        let err = OjasError::Poisoned {
            cause: "optimizer failed".to_string(),
        };
        let text = err.to_string();
        assert!(text.contains("optimizer failed"), "{text}");
        assert!(text.contains("checkpoint"), "{text}");
    }

    #[test]
    fn placement_includes_operand_and_transfer_hint() {
        let to_host = OjasError::Placement {
            op: "Tensor::f32_slice",
            operand: "self",
            expected: None,
            found: Some(BackendId::Cuda),
        };
        let text = to_host.to_string();
        assert!(text.contains("`self`"), "{text}");
        assert!(text.contains("Tensor::to_host"), "{text}");

        let upload = OjasError::Placement {
            op: "linear_forward",
            operand: "weight",
            expected: Some(BackendId::Wgpu),
            found: None,
        };
        let text = upload.to_string();
        assert!(text.contains("`weight`"), "{text}");
        assert!(text.contains("BackendCore::upload"), "{text}");
    }

    #[test]
    fn non_finite_and_empty_target_batch_display() {
        let nf = OjasError::NonFinite {
            op: "silu_forward",
            detail: Some("deferred GPU fault".to_string()),
        };
        let text = nf.to_string();
        assert!(text.contains("silu_forward"), "{text}");
        assert!(text.contains("deferred GPU fault"), "{text}");

        let empty = OjasError::EmptyTargetBatch {
            op: "Trainer::step",
        };
        let text = empty.to_string();
        assert!(text.contains("Trainer::step"), "{text}");
        assert!(text.contains("SkipBatch"), "{text}");
    }
}
