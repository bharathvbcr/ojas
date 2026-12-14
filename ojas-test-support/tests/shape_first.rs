//! Unified shape-first contract suite across standalone core backends
//! (`docs/shape-contract.md`).
//!
//! Every backend op must run its `ojas_core::shapes` validator before it
//! checks placement or contiguity, range-checks ids or targets, validates
//! optimizer scalars or device limits (such as the head-dim cap), scans for
//! NaN, or charges the budget.
//!
//! Each malformed call is tagged with its `BACKEND_OP_METHODS` name,
//! filtered through `backend.capabilities().supports(case.op)`, and checked
//! against the validator's exact `Debug` error with 0 live bytes left charged:
//!
//! - CPU sweeps modes (a) `Budget::new(0)`, (b) a cap holding only the inputs,
//!   and (c) a NaN in a well-formed f32/bf16 operand. The 7 heavy ops are also
//!   verified at both 1 and 7 threads (`CpuBackend::with_threads`).
//! - WGPU sweeps modes (a), (b), (c) on device operands (skipping upload for
//!   zero-axis operands), plus (d) host operands, and verifies that `sync()`
//!   stays clean after every refusal.
//! - Shared GPU device checks verify non-contiguous views (D4), empty device
//!   views in `permute` (D17), and `clip_grad_norm` `max_norm` ordering (D13).
//!
//! Metal's run of the same suite lives in `ojas-metal/tests/shape_first.rs`
//! (which includes `shape_first_suite/mod.rs` by `#[path]`).

mod shape_first_suite;

use ojas_core::{
    cross_entropy_mean_backward_dims, cross_entropy_mean_forward_dims, embedding_forward_dims,
    Budget,
};
use ojas_cpu::CpuBackend;
use ojas_test_support::skip::{open_or_skip, Gpu};
use ojas_wgpu::WgpuBackend;

use shape_first_suite::{
    assert_clip_checks_max_norm_after_norm, assert_non_contiguous_view_reports_validator_error,
    assert_permute_refuses_empty_device_view, f, sweep_cpu, sweep_gpu, u, HEAVY_OPS,
};

#[test]
fn cpu_shape_first() {
    // D5 / D6 argument-order pins: first operand's dtype is named first.
    let emb_err = format!(
        "{:?}",
        embedding_forward_dims(&u(&[4, 2]), &f(&[3])).unwrap_err()
    );
    assert!(emb_err.contains("expected: F32"), "{emb_err}");
    let ce_fwd_err = format!(
        "{:?}",
        cross_entropy_mean_forward_dims(&u(&[2, 5]), &f(&[2])).unwrap_err()
    );
    assert!(ce_fwd_err.contains("expected: F32"), "{ce_fwd_err}");
    let ce_bwd_err = format!(
        "{:?}",
        cross_entropy_mean_backward_dims(&u(&[2, 5]), &f(&[2])).unwrap_err()
    );
    assert!(ce_bwd_err.contains("expected: F32"), "{ce_bwd_err}");

    let (runs, failures) = sweep_cpu(|cap| CpuBackend::new(Budget::new(cap)), |_| true);
    assert!(
        failures.is_empty(),
        "CPU: {} of {runs} malformed calls disagree with their validator \
         (case | mode | got | validator | live):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// The seven heavy ops return their validator's error and leave the budget
/// idle at both one thread and seven threads (`CpuBackend::with_threads`).
#[test]
fn cpu_heavy_ops_shape_first_at_one_and_seven_threads() {
    for threads in [1usize, 7] {
        let (runs, failures) = sweep_cpu(
            |cap| CpuBackend::with_threads(Budget::new(cap), threads).unwrap(),
            |c| HEAVY_OPS.contains(&c.op),
        );
        assert!(
            failures.is_empty(),
            "CPU ({threads} threads): {} of {runs} heavy malformed calls disagree \
             with their validator (case | mode | got | validator | live):\n{}",
            failures.len(),
            failures.join("\n")
        );
    }
}

#[test]
fn wgpu_shape_first() {
    let Some(pool) = open_or_skip(
        Gpu::Wgpu,
        "wgpu_shape_first",
        WgpuBackend::open(Budget::new(1 << 28)),
    ) else {
        return;
    };
    let (runs, failures) = sweep_gpu(&pool, |cap| {
        WgpuBackend::with_context(pool.context().clone(), Budget::new(cap))
    });
    assert!(
        failures.is_empty(),
        "WGPU: {} of {runs} malformed calls disagree with their validator \
         (case | mode | got | validator | live | sync):\n{}",
        failures.len(),
        failures.join("\n")
    );

    let dev = WgpuBackend::with_context(pool.context().clone(), Budget::new(1 << 24));
    assert_non_contiguous_view_reports_validator_error(&dev);
    assert_permute_refuses_empty_device_view(&dev);
    assert_clip_checks_max_norm_after_norm(&dev);
}
