//! The Metal backend on tessl.
//!
//! [`MetalBackend`] runs every `ojas_core::Backend` method but the defaults named
//! below on device-resident tensors at any shape the kernels index, with head dimension
//! at most `METAL_MAX_GENERAL_HEAD_DIM` (256) for backward and non-TensorOps fallback,
//! and up to `METAL_MAX_HEAD_DIM` (512) for TensorOps forward (`causal_sdpa_forward` and
//! `attention_forward`). The trait defaults apply only to
//! `autocast_region` (a default on every backend);
//! `causal_sdpa_backward_recompute` is an override that checks the gradient shape, the
//! forward's validation, the bf16 refusal and the backward's head-dim limit before its forward
//! (`docs/op-coverage.md`, per-method table). By default every op accumulates in `f32`; callers can
//! opt into step-by-step IEEE-754 RNE `bf16` accumulation across all GPU
//! reductions and dot products via [`MetalBackend::with_bf16_accumulation`],
//! except attention backward, which
//! refuses under that mode with `OjasError::Unsupported`. Its kernels live in
//! `kernels/ojas_backend.metal`, `kernels/encoder_bwd.metal`,
//! `kernels/gemma_ops.metal`, `kernels/max_pool.metal`,
//! `kernels/ojas_vision.metal` (tanh, the sum and mean over one axis),
//! `kernels/per_head_gate.metal`, and `kernels/generated_math.metal` (generated
//! from `ojas-kernelgen`). Training goes through `MetalBackend` and the
//! autograd `Tape`; there is no separate Metal training step.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
// Without a device thread nothing reads the command protocol.
#![cfg_attr(not(all(target_os = "macos", feature = "metal")), allow(dead_code))]

#[doc(hidden)]
pub use ojas_core::BackendId;

#[cfg(all(target_os = "macos", feature = "metal"))]
mod affine;
mod backend;
mod encoder_bwd;
#[cfg(all(test, target_os = "macos", feature = "metal"))]
mod gauge;
mod gemma_ops;
mod layout;
mod link;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod mapped;
mod memory;
#[cfg(feature = "mpsgraph")]
mod mpsgraph_bridge;
mod permute;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod pool_ledger;

pub use backend::{
    ExecutionPolicy, MetalBackend, MetalBuffer, MetalNumerics, MetalNumericsMetadata,
    METAL_EXACT_OPS, METAL_STRICT_EXACT_SUPPORTED_OPS, METAL_SUPPORTED_OPS, METAL_TOPK_MAX_K,
};
pub use link::{
    process_memory_stats, AttentionPrecision, CancelPoll, Conv2dTensorOps, MetalProcessMemory,
    UploadCounts, WaitCounts, DEFAULT_CHUNK_DISPATCHES, DEFAULT_CHUNK_WAIT,
};
#[cfg(all(target_os = "macos", feature = "metal"))]
pub use mapped::{MetalReadLease, MetalSharedBuf, MetalTimeline, MetalWriteLease};
pub use memory::MetalMemory;
#[cfg(feature = "mpsgraph")]
pub use mpsgraph_bridge::MpsGraphBridge;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub use pool_ledger::OjasBudgetLedger;

#[cfg(all(target_os = "macos", feature = "metal"))]
mod device;

#[cfg(not(all(target_os = "macos", feature = "metal")))]
mod device {
    use std::sync::{mpsc, Arc};

    use ojas_core::OjasError;

    use crate::link::{CancelState, DeviceInfo, Msg, Res, Waits};

    const NO_METAL: &str =
        "ojas-metal was built without Metal (needs macOS and the `metal` feature)";

    pub(crate) fn spawn(
        _waits: Arc<Waits>,
        _budget: ojas_core::Budget,
        _cancel: Arc<CancelState>,
    ) -> Res<(mpsc::Sender<Msg>, DeviceInfo)> {
        Err(OjasError::Unsupported {
            op: "MetalBackend::new",
            detail: NO_METAL.to_string(),
        })
    }

    /// tessl owns the GDN workspace sizes; without it there is no device to
    /// run the op on, so the backend never gets this far.
    pub(crate) fn gdn_backward_workspace_elems(_: u32, _: u32, _: u32, _: u32) -> Res<usize> {
        Err(OjasError::Unsupported {
            op: "chunked_gdn_backward",
            detail: NO_METAL.to_string(),
        })
    }

    pub(crate) fn gdn_forward_transient_elems(_: u32, _: u32, _: u32, _: u32) -> Res<usize> {
        Err(OjasError::Unsupported {
            op: "chunked_gdn_forward",
            detail: NO_METAL.to_string(),
        })
    }

    /// Without tessl no convolution takes its matrix-unit op.
    pub(crate) fn conv2d_tops_scratch_elems(
        _: crate::link::Conv2dTensorOps,
        _: &crate::link::ConvGeom,
    ) -> Res<Option<usize>> {
        Ok(None)
    }
}
