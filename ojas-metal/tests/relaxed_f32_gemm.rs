//! Explicit opt-in relaxed-f32 GEMM mode (`F32GemmMode::Relaxed`):
//! - Off by default (`F32GemmMode::Exact`).
//! - Routes untagged `Numerics::Fast` f32 linears (`linear_forward`,
//!   `linear_bias_forward`, `linear_backward`, `linear_backward_input`,
//!   `linear_backward_weight`) through tessl's `GemmOperands::RelaxedF32`
//!   without toggling global `GpuRuntime::set_relaxed_precision`.
//! - Refuses with `OjasError::Unsupported` under `Numerics::Exact` or on
//!   devices without TensorOps (zero silent fallback).
//! - Charges alignment scratch copies to `Budget` before encoding.

#![cfg(target_os = "macos")]

mod common;

use common::*;
use ojas_core::{BackendCore, BackendModule, Budget, Numerics, OjasError};
use ojas_metal::{F32GemmMode, MetalBackend};

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    let (mut e, mut n) = (0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) {
        assert!(g.is_finite(), "non-finite output {g}");
        let d = f64::from(g) - f64::from(w);
        e += d * d;
        n += f64::from(w) * f64::from(w);
    }
    (e / n.max(1e-30)).sqrt()
}

#[test]
fn f32_gemm_mode_defaults_to_exact_and_routes_relaxed_without_global_toggle() {
    let m = metal();
    assert_eq!(m.f32_gemm_mode(), F32GemmMode::Exact);

    let x = up(&m, &rand(&[37, 64], 1, 1.0));
    let w = up(&m, &rand(&[48, 64], 2, 0.2));
    let b = up(&m, &rand(&[48], 3, 0.5));
    let gy = up(&m, &rand(&[37, 48], 4, 0.5));

    let exact_y = down(&ok("exact linear", m.linear_forward(&x, &w)));
    let exact_yb = down(&ok("exact linear_bias", m.linear_bias_forward(&x, &w, &b)));
    let (exact_gx, exact_gw) = ok("exact bwd", m.linear_backward(&x, &w, &gy));
    let (exact_gx, exact_gw) = (down(&exact_gx), down(&exact_gw));

    m.set_f32_gemm_mode(F32GemmMode::Relaxed);
    assert_eq!(m.f32_gemm_mode(), F32GemmMode::Relaxed);

    if !m.has_tensorops() {
        for (what, res) in [
            ("linear_forward", m.linear_forward(&x, &w).map(drop)),
            (
                "linear_bias_forward",
                m.linear_bias_forward(&x, &w, &b).map(drop),
            ),
            ("linear_backward", m.linear_backward(&x, &w, &gy).map(drop)),
            (
                "linear_backward_input",
                m.linear_backward_input(&x, &w, &gy).map(drop),
            ),
            (
                "linear_backward_weight",
                m.linear_backward_weight(&x, &w, &gy).map(drop),
            ),
        ] {
            assert!(
                matches!(res, Err(OjasError::Unsupported { op, .. }) if op == what),
                "{what}: expected Unsupported without TensorOps, got {res:?}"
            );
        }
        return;
    }

    let bias_rows0 = m.kernel_dispatches("ojas_bias_rows");
    let y = ok("relaxed linear", m.linear_forward(&x, &w));
    let yb = ok("relaxed linear_bias", m.linear_bias_forward(&x, &w, &b));
    let (gx, gw) = ok("relaxed bwd", m.linear_backward(&x, &w, &gy));
    let gxi = ok("relaxed bwd_in", m.linear_backward_input(&x, &w, &gy));
    let gwi = ok("relaxed bwd_w", m.linear_backward_weight(&x, &w, &gy));
    ok("sync", m.sync());

    assert_eq!(
        m.kernel_dispatches("ojas_bias_rows") - bias_rows0,
        0,
        "relaxed linear_bias_forward must use fused NT bias kernel"
    );

    assert!(rel_l2(&down(&y), &exact_y) < 1e-2);
    assert!(rel_l2(&down(&yb), &exact_yb) < 1e-2);
    assert!(rel_l2(&down(&gx), &exact_gx) < 1e-2);
    assert!(rel_l2(&down(&gw), &exact_gw) < 1e-2);
    assert!(rel_l2(&down(&gxi), &exact_gx) < 1e-2);
    assert!(rel_l2(&down(&gwi), &exact_gw) < 1e-2);

    // Global GpuRuntime::set_relaxed_precision must never be toggled.
    let global_relaxed = ok(
        "with_runtime",
        m.with_runtime(|rt| Ok(rt.f32_gemm_runs_relaxed())),
    );
    assert!(
        !global_relaxed,
        "global relaxed_precision must remain false"
    );
}

#[test]
fn relaxed_f32_refuses_under_numerics_exact() {
    let m = metal().with_f32_gemm_mode(F32GemmMode::Relaxed);
    let exact = m.clone().with_numerics(Numerics::Exact);
    let x = up(&m, &rand(&[8, 16], 10, 1.0));
    let w = up(&m, &rand(&[12, 16], 11, 0.2));
    let b = up(&m, &rand(&[12], 12, 0.5));
    let gy = up(&m, &rand(&[8, 12], 13, 0.5));

    for (what, res) in [
        ("linear_forward", exact.linear_forward(&x, &w).map(drop)),
        (
            "linear_bias_forward",
            exact.linear_bias_forward(&x, &w, &b).map(drop),
        ),
        (
            "linear_backward",
            exact.linear_backward(&x, &w, &gy).map(drop),
        ),
        (
            "linear_backward_input",
            exact.linear_backward_input(&x, &w, &gy).map(drop),
        ),
        (
            "linear_backward_weight",
            exact.linear_backward_weight(&x, &w, &gy).map(drop),
        ),
    ] {
        match res {
            Err(OjasError::Unsupported { op, detail }) => {
                assert_eq!(op, what);
                assert!(detail.contains("Numerics::Exact"), "{detail}");
            }
            other => panic!("{what}: expected Unsupported under Numerics::Exact, got {other:?}"),
        }
    }
}

#[test]
fn relaxed_f32_and_fused_bias_respect_budget() {
    let m = metal();
    if !m.has_tensorops() {
        return;
    }
    let x = up(&m, &rand(&[64, 64], 20, 1.0));
    let w = up(&m, &rand(&[64, 64], 21, 0.1));
    let b = up(&m, &rand(&[64], 22, 0.5));

    // Tiny budget that cannot fit the [64, 64] f32 output (16 KiB).
    let tight = m.with_budget(Budget::new(1024));
    assert!(matches!(
        tight.linear_bias_forward(&x, &w, &b),
        Err(OjasError::CapacityExceeded { .. })
    ));

    tight.set_f32_gemm_mode(F32GemmMode::Relaxed);
    assert!(matches!(
        tight.linear_forward(&x, &w),
        Err(OjasError::CapacityExceeded { .. })
    ));
    assert!(matches!(
        tight.linear_bias_forward(&x, &w, &b),
        Err(OjasError::CapacityExceeded { .. })
    ));
}
