use crate::backend::BackendId;
use crate::dtype::DType;
use crate::limits::{GIBIBYTE, KIBIBYTE, MEBIBYTE};
use std::fmt;

/// Whether an allocation failure ran into a configured byte budget cap or
/// into the device's available memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocationLimitKind {
    /// A configured software budget cap was exceeded.
    BudgetCap,
    /// The device's free memory (e.g. VRAM) was insufficient or the driver
    /// returned out-of-memory.
    DeviceMemory,
}

/// Diagnostic payload for [`OjasError::AllocationFailed`], boxed inside the
/// enum variant to keep `size_of::<OjasError>()` compact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllocationFailedDetail {
    pub op: String,
    pub detail: String,
    pub requested: Option<u64>,
    pub available: Option<u64>,
    pub live: Option<u64>,
    pub limit_kind: AllocationLimitKind,
}

/// Format a byte count with human-readable KiB / MiB / GiB units alongside
/// the exact raw byte count.
fn format_bytes(bytes: u64) -> String {
    if bytes >= GIBIBYTE {
        format!("{:.2} GiB ({bytes} bytes)", bytes as f64 / GIBIBYTE as f64)
    } else if bytes >= MEBIBYTE {
        format!("{:.2} MiB ({bytes} bytes)", bytes as f64 / MEBIBYTE as f64)
    } else if bytes >= KIBIBYTE {
        format!("{:.2} KiB ({bytes} bytes)", bytes as f64 / KIBIBYTE as f64)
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
    },
    /// Non-finite value (NaN, Inf, or deferred GPU fault) with diagnostic
    /// detail naming the cause.
    NonFiniteDetail {
        op: &'static str,
        detail: String,
    },
    /// A training batch had no valid targets because every target equaled
    /// `ignore_index` (or no targets were present). Distinct from
    /// [`OjasError::NonFinite`] so masked batches are never conflated with
    /// NaN or Inf faults.
    EmptyTargetBatch {
        op: &'static str,
        ignore_index: Option<u32>,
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
        requested: u64,
        cap: u64,
        live: u64,
    },
    /// Detailed allocation refusal preserving the operation name, backend
    /// diagnostic detail, optional byte counters (without substituting zero
    /// placeholders), and whether the limit was a software budget cap or
    /// device free memory.
    AllocationFailed(Box<AllocationFailedDetail>),
    Poisoned,
    /// A trainer or stateful component was poisoned by an earlier fault;
    /// carries the first triggering error message and recovery guidance.
    PoisonedWithCause {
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

    /// Build [`OjasError::AllocationFailed`] with boxed diagnostic detail.
    pub fn allocation_failed(
        op: impl Into<String>,
        detail: impl Into<String>,
        requested: Option<u64>,
        available: Option<u64>,
        live: Option<u64>,
        limit_kind: AllocationLimitKind,
    ) -> Self {
        OjasError::AllocationFailed(Box::new(AllocationFailedDetail {
            op: op.into(),
            detail: detail.into(),
            requested,
            available,
            live,
            limit_kind,
        }))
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
            OjasError::NonFiniteDetail { op, detail } => {
                write!(f, "{op}: non-finite value: {detail}")
            }
            OjasError::EmptyTargetBatch { op, ignore_index } => match ignore_index {
                Some(idx) => write!(
                    f,
                    "{op}: empty target batch (all targets equal ignore_index {idx}); check data pipeline or enable NonFinitePolicy::SkipBatch"
                ),
                None => write!(
                    f,
                    "{op}: empty target batch (no valid targets); check data pipeline or enable NonFinitePolicy::SkipBatch"
                ),
            },
            OjasError::UnsupportedHeadDim { head_dim, limit } => {
                write!(f, "unsupported head dim {head_dim} (limit {limit})")
            }
            OjasError::CapacityExceeded {
                requested,
                cap,
                live,
            } => write!(
                f,
                "capacity exceeded: requested {}, cap {}, live {}; reduce batch size, sequence length, or raise the memory budget cap",
                format_bytes(*requested),
                format_bytes(*cap),
                format_bytes(*live),
            ),
            OjasError::AllocationFailed(info) => {
                let AllocationFailedDetail {
                    op,
                    detail,
                    requested,
                    available,
                    live,
                    limit_kind,
                } = info.as_ref();
                write!(f, "{op}: allocation failed ({detail})")?;
                if let Some(req) = requested {
                    write!(f, "; requested {}", format_bytes(*req))?;
                }
                if let Some(avail) = available {
                    let label = match limit_kind {
                        AllocationLimitKind::BudgetCap => "budget cap",
                        AllocationLimitKind::DeviceMemory => "free device memory",
                    };
                    write!(f, ", {label} {}", format_bytes(*avail))?;
                }
                if let Some(live_bytes) = live {
                    write!(f, ", live {}", format_bytes(*live_bytes))?;
                }
                match limit_kind {
                    AllocationLimitKind::BudgetCap => write!(
                        f,
                        "; reduce batch size, sequence length, or raise the memory budget cap"
                    ),
                    AllocationLimitKind::DeviceMemory => write!(
                        f,
                        "; reduce batch size or free device memory on the GPU"
                    ),
                }
            }
            OjasError::Poisoned => write!(
                f,
                "poisoned: parameters may be partially updated; recreate Trainer from the last checkpoint to recover"
            ),
            OjasError::PoisonedWithCause { cause } => write!(
                f,
                "trainer poisoned (cause: {cause}); parameters may be partially updated; recreate Trainer from the last checkpoint to recover"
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
                let hint = match expected {
                    None => "call Tensor::to_host to copy to host memory",
                    Some(_) => "call BackendCore::upload to transfer to the target device",
                };
                write!(
                    f,
                    "{op}: tensor is on {}, expected {} ({hint})",
                    place(found),
                    place(expected)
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
    fn capacity_exceeded_formats_mib_gib_and_remediation() {
        let mib = OjasError::CapacityExceeded {
            requested: 64 * MEBIBYTE,
            cap: 256 * MEBIBYTE,
            live: 224 * MEBIBYTE,
        };
        let text = mib.to_string();
        assert!(text.contains("64.00 MiB"), "{text}");
        assert!(text.contains("256.00 MiB"), "{text}");
        assert!(text.contains("224.00 MiB"), "{text}");
        assert!(text.contains(&(64 * MEBIBYTE).to_string()), "{text}");
        assert!(text.contains("budget cap"), "{text}");

        let gib = OjasError::CapacityExceeded {
            requested: 2 * GIBIBYTE,
            cap: 8 * GIBIBYTE,
            live: 7 * GIBIBYTE,
        };
        let text = gib.to_string();
        assert!(text.contains("2.00 GiB"), "{text}");
        assert!(text.contains("8.00 GiB"), "{text}");
        assert!(text.contains("7.00 GiB"), "{text}");
    }

    #[test]
    fn allocation_failed_distinguishes_limit_kind_and_omits_none_counters() {
        let driver_oom = OjasError::allocation_failed(
            "cuMemAlloc",
            "CUDA_ERROR_OUT_OF_MEMORY",
            Some(512 * MEBIBYTE),
            None,
            None,
            AllocationLimitKind::DeviceMemory,
        );
        let text = driver_oom.to_string();
        assert!(text.contains("cuMemAlloc"), "{text}");
        assert!(text.contains("512.00 MiB"), "{text}");
        assert!(!text.contains("budget cap"), "{text}");
        assert!(!text.contains("live 0"), "{text}");
        assert!(!text.contains(", free device memory"), "{text}");
        assert!(text.contains("free device memory on the GPU"), "{text}");

        let free_vram = OjasError::allocation_failed(
            "upload w",
            "device free shortfall",
            Some(2 * GIBIBYTE),
            Some(GIBIBYTE),
            Some(512 * MEBIBYTE),
            AllocationLimitKind::DeviceMemory,
        );
        let text = free_vram.to_string();
        assert!(text.contains("2.00 GiB"), "{text}");
        assert!(text.contains("free device memory 1.00 GiB"), "{text}");
        assert!(text.contains("live 512.00 MiB"), "{text}");

        let budget = OjasError::allocation_failed(
            "reserve",
            "over cap",
            Some(128 * MEBIBYTE),
            Some(256 * MEBIBYTE),
            Some(200 * MEBIBYTE),
            AllocationLimitKind::BudgetCap,
        );
        let text = budget.to_string();
        assert!(text.contains("budget cap 256.00 MiB"), "{text}");
        assert!(text.contains("live 200.00 MiB"), "{text}");
    }

    #[test]
    fn placement_includes_transfer_hints() {
        let to_host = OjasError::Placement {
            op: "read",
            expected: None,
            found: Some(BackendId::Cuda),
        };
        let text = to_host.to_string();
        assert!(text.contains("Tensor::to_host"), "{text}");
        assert!(!text.contains("BackendCore::upload"), "{text}");

        let to_dev = OjasError::Placement {
            op: "linear_forward",
            expected: Some(BackendId::Cuda),
            found: None,
        };
        let text = to_dev.to_string();
        assert!(text.contains("BackendCore::upload"), "{text}");
        assert!(!text.contains("Tensor::to_host"), "{text}");
    }

    #[test]
    fn poisoned_and_poisoned_with_cause_include_recovery_guidance() {
        let plain = OjasError::Poisoned.to_string();
        assert!(plain.contains("recreate Trainer"), "{plain}");
        assert!(plain.contains("checkpoint"), "{plain}");

        let with_cause = OjasError::PoisonedWithCause {
            cause: "backend Cuda: launch failed".to_string(),
        }
        .to_string();
        assert!(
            with_cause.contains("backend Cuda: launch failed"),
            "{with_cause}"
        );
        assert!(with_cause.contains("recreate Trainer"), "{with_cause}");
        assert!(with_cause.contains("checkpoint"), "{with_cause}");
    }

    #[test]
    fn empty_target_batch_and_non_finite_detail_display_diagnostics() {
        let empty = OjasError::EmptyTargetBatch {
            op: "Trainer::step",
            ignore_index: Some(7),
        }
        .to_string();
        assert!(empty.contains("Trainer::step"), "{empty}");
        assert!(empty.contains("ignore_index 7"), "{empty}");
        assert!(empty.contains("SkipBatch"), "{empty}");

        let nf = OjasError::NonFiniteDetail {
            op: "clip_grad_norm",
            detail: "grad norm is NaN".to_string(),
        }
        .to_string();
        assert!(nf.contains("clip_grad_norm"), "{nf}");
        assert!(nf.contains("grad norm is NaN"), "{nf}");
    }
}
