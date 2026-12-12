//! Parity and fail-closed contract tests for `ojas-trainium`.

use std::collections::HashSet;

use ojas_core::{BackendCore, BackendFloat, BackendInt, BackendModule, Budget, Tensor};
use ojas_cpu::CpuBackend;
use ojas_device::{Device, DeviceError};
use ojas_trainium::{TrainiumBackend, TRAINIUM_SUPPORTED_OPS};

#[test]
fn supported_ops_are_valid_and_unique() {
    assert!(!TRAINIUM_SUPPORTED_OPS.is_empty());
    let mut seen = HashSet::new();
    for &op in TRAINIUM_SUPPORTED_OPS {
        assert!(
            seen.insert(op),
            "duplicate op in TRAINIUM_SUPPORTED_OPS: {op}"
        );
    }
    for required in [
        "embedding_forward",
        "linear_forward",
        "rms_norm_forward",
        "causal_sdpa_forward",
        "cross_entropy_mean_forward",
        "adamw_step",
        "muon_ns5_step",
        "argmax_rows",
        "topk_rows",
    ] {
        assert!(seen.contains(required), "missing op: {required}");
    }
}

#[cfg(not(feature = "trainium"))]
#[test]
fn trainium_backend_open_fails_closed_without_feature() {
    let budget = Budget::new(64 * 1024 * 1024);
    let err = TrainiumBackend::open(budget).unwrap_err();
    assert!(
        matches!(
            err,
            DeviceError::NotCompiled {
                kind: Device::Trainium
            }
        ),
        "expected NotCompiled, got {err}"
    );
}

#[cfg(feature = "trainium")]
#[test]
fn trainium_backend_open_fails_closed_when_libnrt_absent() {
    let budget = Budget::new(64 * 1024 * 1024);
    match TrainiumBackend::open(budget) {
        Ok(backend) => {
            assert_eq!(backend.id(), ojas_core::BackendId::Trainium);
        }
        Err(DeviceError::NoDevice {
            kind: Device::Trainium,
            ..
        }) => {}
        Err(other) => panic!("expected NoDevice when libnrt is absent, got {other}"),
    }
}

#[test]
#[ignore = "requires AWS Trainium hardware with libnrt.so"]
fn trainium_nanolab_ops_match_cpu_reference() {
    let cpu = CpuBackend::new(Budget::new(64 * 1024 * 1024));
    let trn = TrainiumBackend::open(Budget::new(64 * 1024 * 1024)).expect("open Trainium backend");

    let x_cpu = Tensor::from_f32(&[0.5, -1.0, 2.0, -0.25, 1.5, -0.75], &[2, 3], cpu.budget())
        .expect("x tensor");
    let w_cpu = Tensor::from_f32(&[1.0, 0.5, -0.5, -1.0, 0.25, 0.75], &[2, 3], cpu.budget())
        .expect("w tensor");

    let x_trn = trn.upload(&x_cpu).expect("upload x");
    let w_trn = trn.upload(&w_cpu).expect("upload w");

    let y_cpu = cpu.linear_forward(&x_cpu, &w_cpu).expect("cpu linear");
    let y_trn = trn
        .download(&trn.linear_forward(&x_trn, &w_trn).expect("trn linear"))
        .expect("download linear");
    for (a, b) in y_cpu
        .f32_slice()
        .expect("cpu slice")
        .iter()
        .zip(y_trn.f32_slice().expect("trn slice").iter())
    {
        assert!((a - b).abs() < 1e-2, "linear mismatch: cpu={a} trn={b}");
    }

    let s_cpu = cpu.silu_forward(&x_cpu).expect("cpu silu");
    let s_trn = trn
        .download(&trn.silu_forward(&x_trn).expect("trn silu"))
        .expect("download silu");
    for (a, b) in s_cpu
        .f32_slice()
        .expect("cpu slice")
        .iter()
        .zip(s_trn.f32_slice().expect("trn slice").iter())
    {
        assert!((a - b).abs() < 1e-2, "silu mismatch: cpu={a} trn={b}");
    }

    let arg_cpu = cpu.argmax_rows(&x_cpu).expect("cpu argmax");
    let arg_trn = trn
        .download(&trn.argmax_rows(&x_trn).expect("trn argmax"))
        .expect("download argmax");
    assert_eq!(
        arg_cpu.u32_slice().expect("cpu argmax slice"),
        arg_trn.u32_slice().expect("trn argmax slice")
    );

    let (tv_cpu, ti_cpu) = cpu.topk_rows(&x_cpu, 2).expect("cpu topk");
    let (tv_trn, ti_trn) = trn.topk_rows(&x_trn, 2).expect("trn topk");
    assert_eq!(
        ti_cpu.u32_slice().expect("cpu topk idx"),
        trn.download(&ti_trn)
            .expect("dl")
            .u32_slice()
            .expect("trn topk idx")
    );
    let _ = tv_cpu;
    let _ = tv_trn;
}
