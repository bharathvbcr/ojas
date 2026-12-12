//! Fail-closed tests and nanolab GPT parity tests for [`ojas_hip::HipBackend`].

use std::collections::BTreeSet;

use ojas_core::{
    BackendCore, BackendFloat, BackendInt, BackendModule, Budget, Tensor, BACKEND_OP_METHODS,
};
use ojas_cpu::CpuBackend;
use ojas_device::{Device, DeviceError};
use ojas_hip::{HipBackend, HIP_SUPPORTED_OPS};

#[test]
fn supported_ops_are_valid_and_unique() {
    let valid: BTreeSet<&str> = BACKEND_OP_METHODS.iter().copied().collect();
    let mut seen = BTreeSet::new();
    for &op in HIP_SUPPORTED_OPS {
        assert!(valid.contains(op), "unknown op in HIP_SUPPORTED_OPS: {op}");
        assert!(seen.insert(op), "duplicate op in HIP_SUPPORTED_OPS: {op}");
    }
    for required in [
        "argmax_rows",
        "topk_rows",
        "linear_forward",
        "linear_backward",
        "causal_sdpa_forward",
        "causal_sdpa_backward",
        "adamw_step",
        "muon_ns5_step",
    ] {
        assert!(seen.contains(required), "missing required op {required}");
    }
}

#[cfg(not(feature = "hip"))]
#[test]
fn hip_backend_open_fails_closed_without_feature() {
    let err = HipBackend::open(Budget::new(1 << 20)).unwrap_err();
    assert_eq!(err, DeviceError::NotCompiled { kind: Device::Hip });
}

#[cfg(feature = "hip")]
#[test]
fn hip_backend_open_fails_closed_when_rocm_absent() {
    // On a host without libamdhip64.so / ROCm hardware, open must return NoDevice (never CPU fallback).
    if let Err(err) = HipBackend::open(Budget::new(1 << 20)) {
        assert!(
            matches!(
                err,
                DeviceError::NoDevice {
                    kind: Device::Hip,
                    ..
                }
            ),
            "expected DeviceError::NoDevice, got {err}"
        );
    }
}

#[test]
#[ignore = "requires ROCm HIP hardware"]
fn hip_nanolab_ops_match_cpu_reference() {
    let budget = Budget::new(64 << 20);
    let hip = HipBackend::open(budget.clone()).expect("ROCm HIP device required");
    let cpu = CpuBackend::new(budget.clone());

    let x_host = Tensor::from_f32(&[0.5, -1.0, 2.0, 0.25, -0.75, 1.5], &[2, 3], &budget).unwrap();
    let w_host = Tensor::from_f32(&[1.0, 0.5, -0.5, 0.25, 1.0, 0.75], &[2, 3], &budget).unwrap();

    let x_dev = hip.upload(&x_host).unwrap();
    let w_dev = hip.upload(&w_host).unwrap();

    // SiLU parity
    let y_hip = hip.download(&hip.silu_forward(&x_dev).unwrap()).unwrap();
    let y_cpu = cpu.silu_forward(&x_host).unwrap();
    for (a, b) in y_hip
        .f32_slice()
        .unwrap()
        .iter()
        .zip(y_cpu.f32_slice().unwrap())
    {
        assert!((a - b).abs() < 1e-5, "silu mismatch: {a} vs {b}");
    }

    // Linear (rocBLAS sgemm) parity
    let lin_hip = hip
        .download(&hip.linear_forward(&x_dev, &w_dev).unwrap())
        .unwrap();
    let lin_cpu = cpu.linear_forward(&x_host, &w_host).unwrap();
    for (a, b) in lin_hip
        .f32_slice()
        .unwrap()
        .iter()
        .zip(lin_cpu.f32_slice().unwrap())
    {
        assert!((a - b).abs() < 1e-4, "linear mismatch: {a} vs {b}");
    }

    // BackendInt argmax_rows parity
    let arg_hip = hip.download(&hip.argmax_rows(&x_dev).unwrap()).unwrap();
    let arg_cpu = cpu.argmax_rows(&x_host).unwrap();
    assert_eq!(arg_hip.u32_slice().unwrap(), arg_cpu.u32_slice().unwrap());
}
