//! Metal shape-first contract sweep and sibling-handle verification for
//! `MetalBackend::with_budget`.
//!
//! Includes `ojas-test-support/tests/shape_first_suite/mod.rs` by `#[path]`
//! so Metal runs the exact same contract sweep as CPU and WGPU while keeping
//! the standalone core workspace decoupled from `ojas-metal`.

#![cfg(target_os = "macos")]

mod common;
#[path = "../../ojas-test-support/tests/shape_first_suite/mod.rs"]
mod suite;

use std::sync::OnceLock;

use ojas_core::{BackendCore, BackendFloat, Budget, OjasError, Tensor};
use ojas_metal::MetalBackend;
use ojas_test_support::skip::{open_or_skip, Gpu};

fn host_budget() -> &'static Budget {
    static B: OnceLock<Budget> = OnceLock::new();
    B.get_or_init(|| Budget::new(1 << 26))
}

fn f(shape: &[usize]) -> Tensor {
    let n: usize = shape.iter().product();
    let data: Vec<f32> = (0..n).map(|i| 0.25 + (i % 7) as f32 * 0.125).collect();
    Tensor::from_f32(&data, shape, host_budget()).unwrap()
}

fn pool() -> MetalBackend {
    MetalBackend::new(Budget::new(1 << 28)).expect("Metal device")
}

#[test]
fn metal_shape_first() {
    let Some(pool) = open_or_skip(
        Gpu::Metal,
        "metal_shape_first",
        MetalBackend::new(Budget::new(1 << 28)),
    ) else {
        return;
    };
    let (runs, failures) = suite::sweep_gpu(&pool, |cap| pool.with_budget(Budget::new(cap)));
    assert!(
        failures.is_empty(),
        "Metal: {} of {runs} malformed calls disagree with their validator \
         (case | mode | got | validator | live | sync):\n{}",
        failures.len(),
        failures.join("\n")
    );

    let dev = pool.with_budget(Budget::new(1 << 24));
    suite::assert_non_contiguous_view_reports_validator_error(&dev);
    suite::assert_permute_refuses_empty_device_view(&dev);
    suite::assert_clip_checks_max_norm_after_norm(&dev);
}

/// The sweep's sibling handles are real backends on the pool's device: a
/// well-formed call on one, with the pool's tensors, runs and charges the
/// sibling's budget, so an agreement in the sweep is not the
/// other-backend refusal in disguise.
#[test]
fn a_sibling_handle_runs_well_formed_calls_on_the_pools_tensors() {
    let pool = pool();
    let x = pool.upload(&f(&[2, 3])).unwrap();
    let pool_live = pool.budget().live_bytes().unwrap();
    let g = pool.with_budget(Budget::new(1 << 20));
    let y = g.silu_forward(&x).unwrap();
    assert_eq!(g.budget().live_bytes().unwrap(), 2 * 3 * 4);
    assert_eq!(pool.budget().live_bytes().unwrap(), pool_live);
    let want: Vec<f32> = f(&[2, 3])
        .to_f32_vec()
        .unwrap()
        .iter()
        .map(|&v| v / (1.0 + (-v).exp()))
        .collect();
    let got = g.download(&y).unwrap().to_f32_vec().unwrap();
    common::close("silu on a sibling", &got, &want, 1e-6, 1e-6);
    drop(y);
    assert_eq!(g.budget().live_bytes().unwrap(), 0);
    // A different device's tensor is still refused.
    let other = MetalBackend::new(Budget::new(1 << 20)).expect("Metal device");
    let r = other.silu_forward(&x);
    assert!(matches!(r, Err(OjasError::Backend { .. })), "{r:?}");
}
