//! Capability-table conformance and `f64` reference accumulation contract tests
//! for `CpuBackend`.

use ojas_core::{
    exact_accumulation, BackendCore, Budget, ExactAccumulation, Numerics, OpCapability,
    BACKEND_METHODS, CPU_F64_REFERENCE_OPS,
};
use ojas_cpu::CpuBackend;
use ojas_kernels::{
    verify_capability_table_against_dispatch, verify_core_portable_training_profile,
};

#[test]
fn cpu_capability_table_matches_live_dispatch_in_exact_and_fast_modes() {
    for numerics in [Numerics::Exact, Numerics::Fast] {
        let b = CpuBackend::new(Budget::new(1 << 24)).with_numerics(numerics);
        let report = verify_capability_table_against_dispatch(&b)
            .unwrap_or_else(|e| panic!("CpuBackend ({numerics:?}) conformance failed: {e}"));
        assert_eq!(report.checked_ops, BACKEND_METHODS.len());
        assert_eq!(report.unsupported_ops, 0);
        assert_eq!(report.exact_ops, BACKEND_METHODS.len());
        verify_core_portable_training_profile(&b)
            .unwrap_or_else(|e| panic!("CpuBackend ({numerics:?}) core profile failed: {e}"));
    }
}

#[test]
fn cpu_metadata_and_f64_reference_accumulation_contract_are_explicit() {
    let b = CpuBackend::new(Budget::new(1 << 20));
    let meta = b.capability_metadata();
    assert_eq!(meta.backend, ojas_core::BackendId::Cpu);
    assert!(!meta.flushes_subnormals_to_zero);
    assert!(!meta.requires_f64_for_exact);

    // Every op in CPU_F64_REFERENCE_OPS is a real Backend op and reports
    // ExactAccumulation::F64Reference; every other Backend op reports F32.
    assert!(
        CPU_F64_REFERENCE_OPS.len() >= 13,
        "expected at least 13 f64-accumulating ops documented"
    );
    for &op in CPU_F64_REFERENCE_OPS {
        assert!(
            BACKEND_METHODS.contains(&op),
            "CPU_F64_REFERENCE_OPS contains unknown method {op:?}"
        );
        assert_eq!(exact_accumulation(op), ExactAccumulation::F64Reference);
        assert_eq!(b.op_capability(op), OpCapability::ExactF32);
    }
    for &op in BACKEND_METHODS {
        let want = if CPU_F64_REFERENCE_OPS.contains(&op) {
            ExactAccumulation::F64Reference
        } else {
            ExactAccumulation::F32
        };
        assert_eq!(exact_accumulation(op), want, "op {op}");
    }
}
