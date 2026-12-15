//! Regression tests for per-handle `Numerics::Exact` isolation on Metal:
//! 1. Sibling handles enabling `with_bf16_accumulation(true)` or
//!    `with_conv2d_tensorops(Conv2dTensorOps::F16)` do not alter the output bits
//!    of a `Numerics::Exact` handle.
//! 2. `conv2d_forward` on a `Numerics::Exact` handle always dispatches the
//!    fixed-order im2col GEMM route even when `with_conv2d_tensorops(F16|F32)`
//!    is requested on the handle or on a sibling handle.
//! 3. `attention_forward` on a `Numerics::Exact` handle fails closed with
//!    `OjasError::Unsupported` rather than silently running a fast kernel; on a
//!    `Numerics::Fast` handle it refuses with `OjasError::CapacityExceeded`
//!    instead of falling back from `encoder_attn_forward` or split-K tiled
//!    attention to the scalar kernel.

#![cfg(target_os = "macos")]

mod common;

use common::*;
use ojas_core::{
    AttentionOpts, BackendCore, BackendModule, Budget, Conv2dParams, Numerics, OjasError,
};
use ojas_metal::Conv2dTensorOps;

const IM2COL: &str = "ojas_im2col";
const FIXED_ORDER_NT: &str = "matmul_fixed_order_nt_f32";

fn conv_params(pad: usize) -> Conv2dParams {
    Conv2dParams {
        stride: [1, 1],
        padding: [pad, pad],
        ..Conv2dParams::new()
    }
}

#[test]
fn exact_handle_is_isolated_from_sibling_bf16_and_conv2d_tensorops() {
    let base = metal();
    let handle_a = base.clone().with_numerics(Numerics::Exact);
    let handle_b = base.clone();

    // Linear operands and a TensorOps-covered 3x3 conv2d (out_channels % 16 == 0).
    let x_lin = up(&handle_a, &rand(&[4, 32], 101, 1.0));
    let w_lin = up(&handle_a, &rand(&[16, 32], 102, 0.25));
    let x_conv = up(&handle_a, &rand(&[1, 32, 16, 16], 103, 1.0));
    let w_conv = up(&handle_a, &rand(&[16, 32, 3, 3], 104, 0.05));
    let b_conv = up(&handle_a, &rand(&[16], 105, 0.5));

    let lin_before = bits(&down(&ok(
        "exact linear before",
        handle_a.linear_forward(&x_lin, &w_lin),
    )));
    let conv_before = bits(&down(&ok(
        "exact conv before",
        handle_a.conv2d_forward(&x_conv, &w_conv, Some(&b_conv), conv_params(1)),
    )));

    // Derive sibling handles with bf16 accumulation and TensorOps conv2d enabled.
    let handle_b_bf16 = handle_b
        .with_bf16_accumulation(true)
        .with_conv2d_tensorops(Conv2dTensorOps::F16);
    assert!(handle_b_bf16.bf16_accumulation());
    assert_eq!(handle_b_bf16.conv2d_tensorops(), Conv2dTensorOps::F16);
    assert!(!handle_a.bf16_accumulation());
    assert_eq!(handle_a.conv2d_tensorops(), Conv2dTensorOps::Off);
    assert!(!handle_b.bf16_accumulation());

    let lin_after = bits(&down(&ok(
        "exact linear after",
        handle_a.linear_forward(&x_lin, &w_lin),
    )));
    let conv_after = bits(&down(&ok(
        "exact conv after",
        handle_a.conv2d_forward(&x_conv, &w_conv, Some(&b_conv), conv_params(1)),
    )));

    assert_eq!(
        lin_after, lin_before,
        "Exact handle linear_forward bits drifted after sibling handle changes"
    );
    assert_eq!(
        conv_after, conv_before,
        "Exact handle conv2d_forward bits drifted after sibling handle changes"
    );
}

#[test]
fn exact_conv2d_takes_fixed_order_im2col_even_when_tensorops_is_active() {
    let m = metal();
    let exact = m.clone().with_numerics(Numerics::Exact);

    // Covered by Conv2dTensorOps (3x3, stride 1, equal padding, out_channels % 16 == 0).
    let x = up(&exact, &rand(&[1, 32, 16, 16], 201, 1.0));
    let w = up(&exact, &rand(&[16, 32, 3, 3], 202, 0.05));
    let b = up(&exact, &rand(&[16], 203, 0.5));

    let baseline = bits(&down(&ok(
        "exact conv Off",
        exact
            .with_conv2d_tensorops(Conv2dTensorOps::Off)
            .conv2d_forward(&x, &w, Some(&b), conv_params(1)),
    )));

    for mode in [Conv2dTensorOps::F16, Conv2dTensorOps::F32] {
        let _sibling = m.with_conv2d_tensorops(mode);
        let exact_req = exact.with_conv2d_tensorops(mode);
        assert_eq!(exact_req.conv2d_tensorops(), Conv2dTensorOps::Off);
        ok("sync before", exact_req.sync());
        let im2col_before = exact_req.kernel_dispatches(IM2COL);
        let fixed_before = exact_req.kernel_dispatches(FIXED_ORDER_NT);

        let y = ok(
            "exact conv under tensorops",
            exact_req.conv2d_forward(&x, &w, Some(&b), conv_params(1)),
        );
        ok("sync after", exact_req.sync());

        assert!(
            exact_req.kernel_dispatches(IM2COL) > im2col_before,
            "{mode:?}: Exact conv2d_forward did not take the im2col route"
        );
        assert!(
            exact_req.kernel_dispatches(FIXED_ORDER_NT) > fixed_before,
            "{mode:?}: Exact conv2d_forward did not dispatch fixed-order GEMM"
        );
        assert_eq!(
            bits(&down(&y)),
            baseline,
            "{mode:?}: Exact conv2d_forward bits differed from Off"
        );
    }
}

#[test]
fn exact_attention_forward_refuses_instead_of_falling_back_under_budget_pressure() {
    let m = metal();
    let f32s = |n: usize| (n * 4) as u64;

    // Case 1: encoder_attn_forward route (non-causal self-attention, D=64, Tq==Tk).
    // Budget fits output + lse (general kernel) but not encoder_attn's 4 permuted planes.
    {
        let (b, h, t, d) = (1usize, 4usize, 64usize, 64usize);
        let q = up(&m, &rand(&[b, h, t, d], 301, 1.0));
        let k = up(&m, &rand(&[b, h, t, d], 302, 1.0));
        let v = up(&m, &rand(&[b, h, t, d], 303, 1.0));
        let out_elems = b * h * t * d;
        let lse_elems = b * h * t;
        let tight = Budget::new(f32s(out_elems + lse_elems));

        let fast_tight = m.with_budget(tight.clone());
        let partial_tight = m.with_budget(tight.clone()).with_fixed_order_gemm();
        let strict_tight = m.with_budget(tight).with_numerics(Numerics::Exact);

        let fast_err = fast_tight.attention_forward(&q, &k, &v, AttentionOpts::default());
        assert!(
            matches!(fast_err, Err(OjasError::CapacityExceeded { .. })),
            "Fast attention_forward must return CapacityExceeded instead of falling back from encoder_attn: {fast_err:?}"
        );
        let strict_err = strict_tight.attention_forward(&q, &k, &v, AttentionOpts::default());
        assert!(
            matches!(
                strict_err,
                Err(OjasError::Unsupported {
                    op: "attention_forward",
                    ..
                })
            ),
            "Strict Exact attention_forward must return Unsupported: {strict_err:?}"
        );
        let err = partial_tight.attention_forward(&q, &k, &v, AttentionOpts::default());
        assert!(
            matches!(err, Err(OjasError::CapacityExceeded { .. })),
            "FixedOrderGemm attention_forward must return CapacityExceeded instead of falling back from encoder_attn: {err:?}"
        );
    }

    // Case 2: split-K tiled route (non-causal, D=16, Tk=256 so xattn_splits > 0).
    // Budget fits output + lse (scalar kernel) but not the split-K partials buffer.
    {
        let (b, h, tq, tk, d) = (1usize, 2usize, 8usize, 256usize, 16usize);
        let q = up(&m, &rand(&[b, h, tq, d], 311, 1.0));
        let k = up(&m, &rand(&[b, h, tk, d], 312, 1.0));
        let v = up(&m, &rand(&[b, h, tk, d], 313, 1.0));
        let out_elems = b * h * tq * d;
        let lse_elems = b * h * tq;
        let tight = Budget::new(f32s(out_elems + lse_elems));

        let fast_tight = m.with_budget(tight.clone());
        let partial_tight = m.with_budget(tight.clone()).with_fixed_order_gemm();
        let strict_tight = m.with_budget(tight).with_numerics(Numerics::Exact);

        let fast_err = fast_tight.attention_forward(&q, &k, &v, AttentionOpts::default());
        assert!(
            matches!(fast_err, Err(OjasError::CapacityExceeded { .. })),
            "Fast attention_forward must return CapacityExceeded instead of falling back from split-K: {fast_err:?}"
        );
        let strict_err = strict_tight.attention_forward(&q, &k, &v, AttentionOpts::default());
        assert!(
            matches!(
                strict_err,
                Err(OjasError::Unsupported {
                    op: "attention_forward",
                    ..
                })
            ),
            "Strict Exact attention_forward must return Unsupported: {strict_err:?}"
        );
        let err = partial_tight.attention_forward(&q, &k, &v, AttentionOpts::default());
        assert!(
            matches!(err, Err(OjasError::CapacityExceeded { .. })),
            "FixedOrderGemm attention_forward must return CapacityExceeded instead of falling back from split-K: {err:?}"
        );
    }
}
