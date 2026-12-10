//! Capability-table conformance and core training parity tests for `WgpuBackend`.

mod common;

use common::gpu;
use ojas_core::{BackendCore, Budget, Numerics, BACKEND_METHODS};
use ojas_cpu::CpuBackend;
use ojas_kernels::{
    verify_capability_table_against_dispatch, verify_core_portable_training_profile,
    verify_core_training_parity,
};
use ojas_wgpu::WgpuBackend;

#[test]
fn wgpu_capability_table_matches_live_dispatch_and_core_profile() {
    let g = gpu();
    let meta = g.capability_metadata();
    assert_eq!(meta.backend, ojas_core::BackendId::Wgpu);
    assert!(!meta.requires_f64_for_exact);

    // Static capability table matches live trait query for every Backend op.
    for &op in BACKEND_METHODS {
        assert_eq!(
            g.op_capability(op),
            WgpuBackend::static_op_capability(op),
            "op {op}"
        );
    }

    let report = verify_capability_table_against_dispatch(g)
        .unwrap_or_else(|e| panic!("WgpuBackend capability conformance failed: {e}"));
    assert_eq!(report.checked_ops, BACKEND_METHODS.len());
    assert!(report.supported_ops >= ojas_core::CORE_PORTABLE_TRAINING_OPS.len());
    assert!(report.fast_only_ops > 0);

    verify_core_portable_training_profile(g)
        .unwrap_or_else(|e| panic!("WgpuBackend core portable training profile failed: {e}"));
}

#[test]
fn wgpu_core_training_ops_match_cpu_reference() {
    let g = gpu();
    let cpu = CpuBackend::new(Budget::new(1 << 24)).with_numerics(Numerics::Exact);
    verify_core_training_parity(&cpu, g, 1e-4)
        .unwrap_or_else(|e| panic!("WgpuBackend core training parity failed: {e}"));
}
