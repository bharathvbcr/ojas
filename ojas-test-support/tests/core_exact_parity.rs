//! Cross-backend `CORE_EXACT_OPS` parity harness.
//!
//! Verifies that every in-tree backend supporting `Numerics::Exact` (CPU, wgpu):
//! 1. Declares `BackendCapabilities.exact_ops` covering every op in
//!    `ojas_core::CORE_EXACT_OPS` and accurately declares `SubnormalMode`.
//! 2. Matches `CpuBackend::with_numerics(Numerics::Exact)` bit-for-bit on every
//!    single op in `CORE_EXACT_OPS`:
//!    - On normal inputs for `SubnormalMode::FlushToZero` backends (wgpu).
//!    - On both normal and subnormal inputs for `SubnormalMode::Preserve` backends (CPU).
//! 3. Fails closed with `OjasError::Unsupported` on ops outside `exact_ops`.
//!
//! The suite itself is `ojas_oracle::exact_parity::run_core_exact_parity_suite`,
//! shared with out-of-tree backends (tessl's Metal backend runs it too).

use ojas_core::{
    BackendCore, BackendFloat, Budget, Numerics, OjasError, SubnormalMode, Tensor, CORE_EXACT_OPS,
};
use ojas_cpu::CpuBackend;
use ojas_oracle::exact_parity::run_core_exact_parity_suite;
use ojas_test_support::skip::{open_or_skip, Gpu};
use ojas_wgpu::WgpuBackend;

/// The CPU and wgpu backends expose no per-kernel dispatch counter, so their
/// callers cannot report one: every op counts as dispatched. Only a backend
/// with a counter (tessl's Metal backend) makes the dispatch check bite.
fn no_dispatch_counter(_op: &str) -> u64 {
    1
}

#[test]
fn all_in_tree_backends_declare_core_exact_ops_and_subnormal_mode() {
    let cpu_caps = CpuBackend::capabilities_for(Numerics::Exact);
    assert_eq!(cpu_caps.subnormals, SubnormalMode::Preserve);
    assert!(cpu_caps.non_exact_ops(CORE_EXACT_OPS).is_empty());

    let wgpu_caps = WgpuBackend::capabilities_for(Numerics::Exact);
    assert_eq!(wgpu_caps.subnormals, SubnormalMode::FlushToZero);
    assert!(wgpu_caps.non_exact_ops(CORE_EXACT_OPS).is_empty());
}

#[test]
fn cpu_exact_core_parity_preserves_subnormals() {
    let budget = Budget::new(32 * 1024 * 1024);
    let cpu_a = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let cpu_b = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    run_core_exact_parity_suite("cpu", &cpu_a, &cpu_b, &budget, &no_dispatch_counter);
}

#[test]
fn wgpu_exact_core_parity_matches_cpu_bit_for_bit() {
    let budget = Budget::new(64 * 1024 * 1024);
    let Some(gpu) = open_or_skip(
        Gpu::Wgpu,
        "wgpu_exact_core_parity_matches_cpu_bit_for_bit",
        WgpuBackend::open(budget.clone()),
    ) else {
        return;
    };
    let gpu = gpu.with_numerics(Numerics::Exact);
    let cpu = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    run_core_exact_parity_suite("wgpu", &gpu, &cpu, &budget, &no_dispatch_counter);

    // Fail-closed check on uncovered op
    let x = gpu
        .upload(&Tensor::from_f32(&[1.0, 2.0], &[2], &budget).unwrap())
        .unwrap();
    assert!(matches!(
        gpu.tanh_forward(&x),
        Err(OjasError::Unsupported {
            op: "tanh_forward",
            ..
        })
    ));
}
