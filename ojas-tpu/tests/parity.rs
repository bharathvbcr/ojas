//! Parity and fail-closed contract tests for `ojas-tpu`.

use std::collections::HashSet;

use ojas_core::{BackendCore, BackendFloat, BackendInt, BackendModule, Budget, Tensor};
use ojas_cpu::CpuBackend;
use ojas_device::{Device, DeviceError};
use ojas_tpu::{TpuBackend, TPU_SUPPORTED_OPS};

#[test]
fn supported_ops_are_valid_and_unique() {
    assert!(!TPU_SUPPORTED_OPS.is_empty());
    let mut seen = HashSet::new();
    for &op in TPU_SUPPORTED_OPS {
        assert!(seen.insert(op), "duplicate op in TPU_SUPPORTED_OPS: {op}");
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

#[cfg(not(feature = "tpu"))]
#[test]
fn tpu_backend_open_fails_closed_without_feature() {
    let budget = Budget::new(64 * 1024 * 1024);
    let err = TpuBackend::open(budget).unwrap_err();
    assert!(
        matches!(err, DeviceError::NotCompiled { kind: Device::Tpu }),
        "expected NotCompiled, got {err}"
    );
}

#[cfg(feature = "tpu")]
#[test]
fn tpu_backend_open_fails_closed_when_libtpu_absent() {
    let budget = Budget::new(64 * 1024 * 1024);
    match TpuBackend::open(budget) {
        Ok(backend) => {
            assert_eq!(backend.id(), ojas_core::BackendId::Tpu);
        }
        Err(DeviceError::NoDevice {
            kind: Device::Tpu, ..
        }) => {}
        Err(other) => panic!("expected NoDevice when libtpu is absent, got {other}"),
    }
}

#[test]
#[ignore = "requires Google TPU hardware with libtpu.so"]
fn tpu_nanolab_ops_match_cpu_reference() {
    let cpu = CpuBackend::new(Budget::new(64 * 1024 * 1024));
    let tpu = TpuBackend::open(Budget::new(64 * 1024 * 1024)).expect("open TPU backend");

    let x_cpu = Tensor::from_f32(&[0.5, -1.0, 2.0, -0.25, 1.5, -0.75], &[2, 3], cpu.budget())
        .expect("x tensor");
    let w_cpu = Tensor::from_f32(&[1.0, 0.5, -0.5, -1.0, 0.25, 0.75], &[2, 3], cpu.budget())
        .expect("w tensor");

    let x_tpu = tpu.upload(&x_cpu).expect("upload x");
    let w_tpu = tpu.upload(&w_cpu).expect("upload w");

    let y_cpu = cpu.linear_forward(&x_cpu, &w_cpu).expect("cpu linear");
    let y_tpu = tpu
        .download(&tpu.linear_forward(&x_tpu, &w_tpu).expect("tpu linear"))
        .expect("download linear");
    for (a, b) in y_cpu
        .f32_slice()
        .expect("cpu slice")
        .iter()
        .zip(y_tpu.f32_slice().expect("tpu slice").iter())
    {
        assert!((a - b).abs() < 1e-2, "linear mismatch: cpu={a} tpu={b}");
    }

    let s_cpu = cpu.silu_forward(&x_cpu).expect("cpu silu");
    let s_tpu = tpu
        .download(&tpu.silu_forward(&x_tpu).expect("tpu silu"))
        .expect("download silu");
    for (a, b) in s_cpu
        .f32_slice()
        .expect("cpu slice")
        .iter()
        .zip(s_tpu.f32_slice().expect("tpu slice").iter())
    {
        assert!((a - b).abs() < 1e-2, "silu mismatch: cpu={a} tpu={b}");
    }

    let arg_cpu = cpu.argmax_rows(&x_cpu).expect("cpu argmax");
    let arg_tpu = tpu
        .download(&tpu.argmax_rows(&x_tpu).expect("tpu argmax"))
        .expect("download argmax");
    assert_eq!(
        arg_cpu.u32_slice().expect("cpu argmax slice"),
        arg_tpu.u32_slice().expect("tpu argmax slice")
    );

    let (tv_cpu, ti_cpu) = cpu.topk_rows(&x_cpu, 2).expect("cpu topk");
    let (tv_tpu, ti_tpu) = tpu.topk_rows(&x_tpu, 2).expect("tpu topk");
    assert_eq!(
        ti_cpu.u32_slice().expect("cpu topk idx"),
        tpu.download(&ti_tpu)
            .expect("dl")
            .u32_slice()
            .expect("tpu topk idx")
    );
    let _ = tv_cpu;
    let _ = tv_tpu;
}
