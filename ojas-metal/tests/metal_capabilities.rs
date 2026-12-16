//! Metal backend capability and numerics conformance gate (moved from
//! `ojas-test-support/tests/backend_capabilities.rs` so the standalone core
//! workspace stays decoupled from `ojas-metal`).

use std::collections::BTreeSet;

use ojas_core::{BackendCapabilities, Numerics, BACKEND_OP_METHODS};
use ojas_metal::{
    Conv2dTensorOps, MetalBackend, MetalNumerics, METAL_EXACT_OPS,
    METAL_STRICT_EXACT_SUPPORTED_OPS, METAL_SUPPORTED_OPS,
};

fn assert_capabilities_valid(label: &str, numerics: Numerics, caps: BackendCapabilities) {
    let all_ops: BTreeSet<&str> = BACKEND_OP_METHODS.iter().copied().collect();
    let mut supported = BTreeSet::new();
    for &op in caps.supported_ops {
        assert!(
            all_ops.contains(op),
            "{label}: supported_ops contains unknown op `{op}`"
        );
        assert!(
            supported.insert(op),
            "{label}: duplicate op `{op}` in supported_ops"
        );
    }
    let mut exact = BTreeSet::new();
    for &op in caps.exact_ops {
        assert!(
            all_ops.contains(op),
            "{label}: exact_ops contains unknown op `{op}`"
        );
        assert!(
            supported.contains(op),
            "{label}: exact op `{op}` is not in supported_ops"
        );
        assert!(
            exact.insert(op),
            "{label}: duplicate op `{op}` in exact_ops"
        );
    }
    if numerics == Numerics::Fast {
        assert!(
            caps.exact_ops.is_empty(),
            "{label}: Numerics::Fast must report empty exact_ops"
        );
    }
}

/// Every trait `op` method [`MetalBackend`] leaves at a refusing trait
/// default, in trait order.
const METAL_REFUSED_OPS: &[&str] = &[
    "execute_ir",
    "adam_step_batch",
    "rmsprop_step_batch",
    "adagrad_step",
    "adagrad_step_batch",
    "grad_scaler_unscale_check",
    "sgd_step",
    "adam_step",
    "rmsprop_step",
    "broadcast_sub_forward",
    "broadcast_sub_backward",
    "broadcast_div_forward",
    "broadcast_div_backward",
    "abs_forward",
    "abs_backward",
    "neg_forward",
    "neg_backward",
    "clamp_forward",
    "clamp_backward",
    "reduce_max",
    "reduce_max_backward",
    "reduce_min",
    "reduce_min_backward",
    "log_softmax_forward",
    "log_softmax_backward",
    "matmul_forward",
    "matmul_backward",
    "bce_loss_forward",
    "bce_loss_backward",
    "bce_with_logits_forward",
    "bce_with_logits_backward",
    "kl_div_forward",
    "kl_div_backward",
    "nll_loss_forward",
    "nll_loss_backward",
    "cast_f16",
    "to_f16",
    "cast_fp8_e4m3",
    "cast_fp8_e5m2",
    "to_fp8_e4m3",
    "to_fp8_e5m2",
];

#[test]
fn metal_capabilities_reflect_partial_exact_contract() {
    let fast = MetalBackend::capabilities_for(Numerics::Fast, Conv2dTensorOps::Off);
    assert_capabilities_valid("MetalBackend(Fast)", Numerics::Fast, fast);
    assert!(fast.exact_ops.is_empty());
    // Metal refuses exactly the trait defaults that refuse: `group_norm_backward`
    // and the elementwise math and regression loss ops it has no kernel for.
    let refused: Vec<&str> = BACKEND_OP_METHODS
        .iter()
        .copied()
        .filter(|op| !fast.supports(op))
        .collect();
    assert_eq!(refused, METAL_REFUSED_OPS);
    assert_eq!(
        fast.supported_ops.len(),
        BACKEND_OP_METHODS.len() - METAL_REFUSED_OPS.len()
    );
    assert_eq!(fast.supported_ops, METAL_SUPPORTED_OPS);

    let exact_im2col = MetalBackend::capabilities_for(Numerics::Exact, Conv2dTensorOps::Off);
    assert_capabilities_valid(
        "MetalBackend(Exact, Conv2dTensorOps::Off)",
        Numerics::Exact,
        exact_im2col,
    );
    assert_eq!(exact_im2col.supported_ops, METAL_STRICT_EXACT_SUPPORTED_OPS);
    assert_eq!(exact_im2col.exact_ops, METAL_EXACT_OPS);
    assert!(exact_im2col.supports_exact("linear_forward"));
    assert!(exact_im2col.supports_exact("linear_backward"));
    assert!(exact_im2col.supports_exact("linear_backward_input"));
    assert!(exact_im2col.supports_exact("linear_backward_weight"));
    assert!(exact_im2col.supports_exact("linear_bias_forward"));
    assert!(exact_im2col.supports_exact("conv2d_forward"));
    assert!(!exact_im2col.supports("rms_norm_forward"));
    assert!(!exact_im2col.supports_exact("rms_norm_forward"));
    assert!(!exact_im2col.supports_exact("causal_sdpa_forward"));
    assert!(!exact_im2col.supports_exact("adamw_step"));

    let exact_tops = MetalBackend::capabilities_for(Numerics::Exact, Conv2dTensorOps::F32);
    assert_capabilities_valid(
        "MetalBackend(Exact, Conv2dTensorOps::F32)",
        Numerics::Exact,
        exact_tops,
    );
    assert_eq!(exact_tops.supported_ops, METAL_STRICT_EXACT_SUPPORTED_OPS);
    assert!(exact_tops.supports_exact("linear_forward"));
    assert!(!exact_tops.supports_exact("conv2d_forward"));

    // Explicit partial fixed-order GEMM mode reports Numerics::Fast and empty exact_ops.
    let partial =
        MetalBackend::capabilities_for_mode(MetalNumerics::FixedOrderGemm, Conv2dTensorOps::Off);
    assert_capabilities_valid("MetalBackend(FixedOrderGemm)", Numerics::Fast, partial);
    assert_eq!(partial.supported_ops, METAL_SUPPORTED_OPS);
    assert!(partial.exact_ops.is_empty());

    // Preflight helper check: in strict Exact mode, non-exact compute ops are unsupported.
    let required = ["linear_forward", "rms_norm_forward", "group_norm_backward"];
    assert_eq!(
        exact_im2col.unsupported_ops(&required),
        vec!["rms_norm_forward", "group_norm_backward"]
    );
    assert_eq!(
        exact_im2col.unsupported_ops(&["linear_forward", "hypothetical_op"]),
        vec!["hypothetical_op"]
    );
    assert_eq!(
        exact_im2col.non_exact_ops(&required),
        vec!["rms_norm_forward", "group_norm_backward"]
    );
}
