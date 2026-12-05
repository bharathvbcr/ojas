//! Helpers shared by the CPU integration tests. Each test binary uses a subset.
#![allow(dead_code)]

use ojas_core::{Budget, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_test_support::refusal::{expect_refusal, refuses_and_leaves_live_unchanged};

/// Deterministic splitmix64 so randomized tests need no dependency.
// Shared by `mod common;`; binaries that never name it must not warn.
#[allow(unused_imports)]
pub use ojas_test_support::SplitMix64;

pub fn f32t(cpu: &CpuBackend, data: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_f32(data, shape, cpu.budget()).unwrap()
}

pub fn u32t(cpu: &CpuBackend, data: &[u32], shape: &[usize]) -> Tensor {
    Tensor::from_u32(data, shape, cpu.budget()).unwrap()
}

pub fn assert_shape<T: std::fmt::Debug>(result: Result<T, OjasError>) {
    expect_refusal("expected Shape", result, |e| {
        matches!(e, OjasError::Shape { .. })
    });
}

/// `Shape` refused by the op named `op`: the right variant from the wrong op
/// is a different failure.
pub fn assert_shape_op<T: std::fmt::Debug>(result: Result<T, OjasError>, op: &str) {
    expect_refusal(
        "expected Shape",
        result,
        |e| matches!(e, OjasError::Shape { op: got, .. } if *got == op),
    );
}

pub fn assert_nonfinite<T: std::fmt::Debug>(result: Result<T, OjasError>) {
    expect_refusal("expected NonFinite", result, |e| {
        matches!(e, OjasError::NonFinite { .. })
    });
}

pub fn assert_capacity<T: std::fmt::Debug>(result: Result<T, OjasError>) {
    expect_refusal("expected CapacityExceeded", result, |e| {
        matches!(e, OjasError::CapacityExceeded { .. })
    });
}

/// `call` must refuse with `CapacityExceeded` and leave `budget`'s live bytes
/// where they were. `budget` is the one `call` charges, not a fresh one.
pub fn refuses_capacity_and_leaves_live_unchanged<T: std::fmt::Debug>(
    what: &str,
    budget: &Budget,
    call: impl FnOnce() -> Result<T, OjasError>,
) -> OjasError {
    refuses_and_leaves_live_unchanged(
        what,
        || budget.live_bytes().expect("live bytes"),
        call,
        |e| matches!(e, OjasError::CapacityExceeded { .. }),
    )
}

pub fn assert_range<T: std::fmt::Debug>(result: Result<T, OjasError>) {
    expect_refusal("expected OutOfRange", result, |e| {
        matches!(e, OjasError::OutOfRange { .. })
    });
}

pub fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().copied().map(f32::to_bits).collect()
}
