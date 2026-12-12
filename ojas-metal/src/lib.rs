//! The Metal backend on tessl.
//!
//! [`MetalBackend`] runs every `ojas_core::Backend` method but the defaults named
//! below on device-resident tensors at any shape the kernels index, with head dimension
//! at most `METAL_MAX_GENERAL_HEAD_DIM` (256); the causal attention forward
//! runs to `METAL_MAX_HEAD_DIM` (512), as does a non-causal `attention_forward`
//! that routes to tessl's `encoder_attn`. The trait defaults apply to
//! `group_norm_backward` (refuses) and `autocast_region` (a default on every backend);
//! `causal_sdpa_backward_recompute` is an override that checks the gradient shape, the
//! forward's validation, the bf16 refusal and the backward's head-dim limit before its forward
//! (`docs/op-coverage.md`, per-method table). By default every op accumulates in `f32`; callers can
//! opt into step-by-step IEEE-754 RNE `bf16` accumulation across all GPU
//! reductions and dot products via [`MetalBackend::with_bf16_accumulation`] or
//! [`MetalBackend::set_bf16_accumulation`], except attention backward, which
//! refuses under that mode with `OjasError::Unsupported`. Its kernels live in
//! `kernels/ojas_backend.metal`, `kernels/encoder_bwd.metal`,
//! `kernels/gemma_ops.metal`, `kernels/max_pool.metal`,
//! `kernels/ojas_vision.metal` (tanh, the sum and mean over one axis), and
//! `kernels/per_head_gate.metal`. Training goes through `MetalBackend` and the
//! autograd `Tape`; there is no separate Metal training step.

#![forbid(unsafe_code)]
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
mod memory;
mod permute;

pub use backend::{
    MetalBackend, MetalBuffer, METAL_EXACT_OPS, METAL_SUPPORTED_OPS, METAL_TOPK_MAX_K,
};
pub use link::{Conv2dTensorOps, UploadCounts, WaitCounts};
pub use memory::MetalMemory;

#[cfg(all(target_os = "macos", feature = "metal"))]
mod device;

#[cfg(not(all(target_os = "macos", feature = "metal")))]
mod device {
    use std::sync::{mpsc, Arc};

    use ojas_core::OjasError;

    use crate::link::{DeviceInfo, Msg, Res, Waits};

    const NO_METAL: &str =
        "ojas-metal was built without Metal (needs macOS and the `metal` feature)";

    pub(crate) fn spawn(
        _waits: Arc<Waits>,
        _budget: ojas_core::Budget,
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
#[cfg(all(target_os = "macos", feature = "metal"))]
mod pool_ledger;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub use pool_ledger::BudgetLedger;

#[cfg(test)]
mod tests {
    #[test]
    fn adamw_metal_kernel_uses_local_elem_with_cpu_rounding_neg_zero_and_denom_delta_checks() {
        let src = include_str!("../kernels/ojas_backend.metal");
        let start = src
            .find("static inline float ojas_adamw_elem(")
            .expect("ojas_backend.metal must define local ojas_adamw_elem");
        let end = src[start..]
            .find("// ---------------------------------------------------- accumulate_grad ---")
            .expect("accumulate_grad section follows AdamW")
            + start;
        let section = &src[start..end];
        assert!(
            !section.contains("qwen35_adamw_update("),
            "ojas_adamw_check and ojas_adamw_apply must not call qwen35_adamw_update"
        );
        assert!(
            section.contains("metal::precise::divide((-a.step_size) * m, denom)"),
            "delta must multiply (-a.step_size) * m before dividing by denom"
        );
        assert!(
            section.contains("if (a.decay_mul == 1.0f && delta == 0.0f)"),
            "zero-delta step without decay must preserve -0.0"
        );
        assert!(
            section.contains("isfinite(denom) && isfinite(delta)"),
            "ojas_adamw_check must validate isfinite(denom) and isfinite(delta)"
        );
        assert_eq!(
            section.matches("ojas_adamw_elem(").count(),
            3,
            "expected definition plus calls in ojas_adamw_check and ojas_adamw_apply"
        );
    }
}
