#![cfg(feature = "onednn")]

use std::sync::Arc;

use ojas_core::{
    f16_to_f32, f32_to_f16, f32_to_fp8_e4m3, f32_to_fp8_e5m2, fp8_e4m3_to_f32, fp8_e5m2_to_f32,
    BackendFloat, BackendId, BackendModule, Budget, Conv3dParams, DType, LossReduction, Numerics,
    OjasError, OpKind, OpRegistry, OpSpec, RnnNonlinearity, Tensor,
};
use ojas_cpu::{CpuBackend, OneDnnBridge};

fn registry_with_onednn() -> OpRegistry {
    let reg = OpRegistry::new();
    reg.register(Arc::new(OneDnnBridge::new())).unwrap();
    reg
}

#[test]
fn matmul_supports_f32_f64_f16_fp8_and_strided_views() {
    let budget = Budget::new(1 << 20);
    let reg = registry_with_onednn();

    // Strided view: transpose a [3, 2] tensor into a non-contiguous [2, 3] view.
    let base = Tensor::from_f32(&[1.0, 4.0, 2.0, 5.0, 3.0, 6.0], &[3, 2], &budget).unwrap();
    let a_strided = base.view(&[2, 3], &[1, 2], 0).unwrap();
    assert!(!a_strided.is_contiguous().unwrap());
    let b = Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], &[3, 2], &budget).unwrap();

    let out = reg
        .dispatch(
            BackendId::Cpu,
            &budget,
            &OpSpec::Matmul {
                transpose_a: false,
                transpose_b: false,
            },
            &[a_strided, b],
        )
        .unwrap();
    assert_eq!(out.provider_name, "onednn");
    assert!(out.workspace_bytes > 0);
    assert_eq!(out.outputs[0].shape(), &[2, 2]);
    // [1, 2, 3; 4, 5, 6] @ [1, 0; 0, 1; 1, 1] = [4, 5; 10, 11]
    assert_eq!(
        out.outputs[0].to_f32_vec().unwrap(),
        vec![4.0, 5.0, 10.0, 11.0]
    );

    // F16 matmul
    let a_f16 = Tensor::from_f16_bits(
        &[
            f32_to_f16(1.0),
            f32_to_f16(2.0),
            f32_to_f16(3.0),
            f32_to_f16(4.0),
        ],
        &[2, 2],
        &budget,
    )
    .unwrap();
    let b_f16 = Tensor::from_f16_bits(
        &[
            f32_to_f16(2.0),
            f32_to_f16(0.0),
            f32_to_f16(0.0),
            f32_to_f16(3.0),
        ],
        &[2, 2],
        &budget,
    )
    .unwrap();
    let out_f16 = reg
        .dispatch(
            BackendId::Cpu,
            &budget,
            &OpSpec::Matmul {
                transpose_a: false,
                transpose_b: false,
            },
            &[a_f16, b_f16],
        )
        .unwrap();
    let vals: Vec<f32> = out_f16.outputs[0]
        .to_f16_bits_vec()
        .unwrap()
        .into_iter()
        .map(f16_to_f32)
        .collect();
    assert_eq!(vals, vec![2.0, 6.0, 6.0, 12.0]);

    // FP8 E4M3 matmul
    let a_fp8 = Tensor::from_fp8_e4m3_bits(
        &[
            f32_to_fp8_e4m3(1.0),
            f32_to_fp8_e4m3(2.0),
            f32_to_fp8_e4m3(3.0),
            f32_to_fp8_e4m3(4.0),
        ],
        &[2, 2],
        &budget,
    )
    .unwrap();
    let b_fp8 = Tensor::from_fp8_e4m3_bits(
        &[
            f32_to_fp8_e4m3(1.0),
            f32_to_fp8_e4m3(0.0),
            f32_to_fp8_e4m3(0.0),
            f32_to_fp8_e4m3(2.0),
        ],
        &[2, 2],
        &budget,
    )
    .unwrap();
    let out_fp8 = reg
        .dispatch(
            BackendId::Cpu,
            &budget,
            &OpSpec::Matmul {
                transpose_a: false,
                transpose_b: false,
            },
            &[a_fp8, b_fp8],
        )
        .unwrap();
    let vals_fp8: Vec<f32> = out_fp8.outputs[0]
        .to_fp8_bits_vec()
        .unwrap()
        .into_iter()
        .map(fp8_e4m3_to_f32)
        .collect();
    assert_eq!(vals_fp8, vec![1.0, 4.0, 3.0, 8.0]);

    // FP8 E5M2 matmul
    let a_e5 = Tensor::from_fp8_e5m2_bits(
        &[f32_to_fp8_e5m2(2.0), f32_to_fp8_e5m2(1.0)],
        &[1, 2],
        &budget,
    )
    .unwrap();
    let b_e5 = Tensor::from_fp8_e5m2_bits(
        &[f32_to_fp8_e5m2(3.0), f32_to_fp8_e5m2(4.0)],
        &[2, 1],
        &budget,
    )
    .unwrap();
    let out_e5 = reg
        .dispatch(
            BackendId::Cpu,
            &budget,
            &OpSpec::Matmul {
                transpose_a: false,
                transpose_b: false,
            },
            &[a_e5, b_e5],
        )
        .unwrap();
    assert_eq!(
        fp8_e5m2_to_f32(out_e5.outputs[0].to_fp8_bits_vec().unwrap()[0]),
        10.0
    );

    // F64 matmul
    let a_f64 = Tensor::from_f64(&[1.5, 2.5], &[1, 2], &budget).unwrap();
    let b_f64 = Tensor::from_f64(&[2.0, 4.0], &[2, 1], &budget).unwrap();
    let out_f64 = reg
        .dispatch(
            BackendId::Cpu,
            &budget,
            &OpSpec::Matmul {
                transpose_a: false,
                transpose_b: false,
            },
            &[a_f64, b_f64],
        )
        .unwrap();
    assert_eq!(out_f64.outputs[0].to_f64_vec().unwrap(), vec![13.0]);
}

#[test]
fn strided_broadcast_binary_ops_and_reductions_succeed() {
    let budget = Budget::new(1 << 20);
    let reg = registry_with_onednn();

    let raw = Tensor::from_f32(&[1.0, 4.0, 2.0, 5.0, 3.0, 6.0], &[3, 2], &budget).unwrap();
    let strided = raw.view(&[2, 3], &[1, 2], 0).unwrap(); // [2, 3], non-contiguous
    let bias = Tensor::from_f32(&[10.0, 20.0, 30.0], &[1, 3], &budget).unwrap();

    let added = reg
        .dispatch(
            BackendId::Cpu,
            &budget,
            &OpSpec::BroadcastAdd,
            &[strided.clone(), bias.clone()],
        )
        .unwrap();
    assert_eq!(added.outputs[0].shape(), &[2, 3]);
    assert_eq!(
        added.outputs[0].to_f32_vec().unwrap(),
        vec![11.0, 22.0, 33.0, 14.0, 25.0, 36.0]
    );

    let muled = reg
        .dispatch(
            BackendId::Cpu,
            &budget,
            &OpSpec::BroadcastMul,
            &[strided.clone(), bias],
        )
        .unwrap();
    assert_eq!(
        muled.outputs[0].to_f32_vec().unwrap(),
        vec![10.0, 40.0, 90.0, 40.0, 100.0, 180.0]
    );

    let sum = reg
        .dispatch(
            BackendId::Cpu,
            &budget,
            &OpSpec::ReduceSum {
                axis: 1,
                keep_dim: false,
            },
            std::slice::from_ref(&strided),
        )
        .unwrap();
    assert_eq!(sum.outputs[0].shape(), &[2]);
    assert_eq!(sum.outputs[0].to_f32_vec().unwrap(), vec![6.0, 15.0]);

    let mean = reg
        .dispatch(
            BackendId::Cpu,
            &budget,
            &OpSpec::ReduceMean {
                axis: 1,
                keep_dim: true,
            },
            std::slice::from_ref(&strided),
        )
        .unwrap();
    assert_eq!(mean.outputs[0].shape(), &[2, 1]);
    assert_eq!(mean.outputs[0].to_f32_vec().unwrap(), vec![2.0, 5.0]);

    let max = reg
        .dispatch(
            BackendId::Cpu,
            &budget,
            &OpSpec::ReduceMax {
                axis: 0,
                keep_dim: false,
            },
            &[strided],
        )
        .unwrap();
    assert_eq!(max.outputs[0].shape(), &[3]);
    assert_eq!(max.outputs[0].to_f32_vec().unwrap(), vec![4.0, 5.0, 6.0]);
}

#[test]
fn conv3d_recurrent_dropout_and_losses_execute_through_bridge() {
    let budget = Budget::new(1 << 20);
    let reg = registry_with_onednn();

    // Conv3d: [1, 1, 2, 2, 2] * [1, 1, 2, 2, 2] -> [1, 1, 1, 1, 1]
    let x = Tensor::from_f32(
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        &[1, 1, 2, 2, 2],
        &budget,
    )
    .unwrap();
    let w = Tensor::ones(&[1, 1, 2, 2, 2], DType::F32, &budget).unwrap();
    let b = Tensor::from_f32(&[0.5], &[1], &budget).unwrap();
    let conv = reg
        .dispatch(
            BackendId::Cpu,
            &budget,
            &OpSpec::Conv3d(Conv3dParams::default()),
            &[x, w, b],
        )
        .unwrap();
    assert_eq!(conv.outputs[0].shape(), &[1, 1, 1, 1, 1]);
    assert_eq!(conv.outputs[0].to_f32_vec().unwrap(), vec![36.5]);

    // RNN: T=2, N=1, I=2, H=2
    let seq = Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0], &[2, 1, 2], &budget).unwrap();
    let w_ih = Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0], &[2, 2], &budget).unwrap();
    let w_hh = Tensor::zeros(&[2, 2], DType::F32, &budget).unwrap();
    let rnn = reg
        .dispatch(
            BackendId::Cpu,
            &budget,
            &OpSpec::Rnn {
                hidden_size: 2,
                nonlinearity: RnnNonlinearity::Relu,
            },
            &[seq.clone(), w_ih, w_hh],
        )
        .unwrap();
    assert_eq!(rnn.outputs[0].shape(), &[2, 1, 2]);
    assert_eq!(
        rnn.outputs[0].to_f32_vec().unwrap(),
        vec![1.0, 0.0, 0.0, 1.0]
    );

    // LSTM: T=1, N=1, I=2, H=2
    let seq1 = Tensor::from_f32(&[0.5, -0.5], &[1, 1, 2], &budget).unwrap();
    let lstm_wih = Tensor::zeros(&[8, 2], DType::F32, &budget).unwrap();
    let lstm_whh = Tensor::zeros(&[8, 2], DType::F32, &budget).unwrap();
    let lstm = reg
        .dispatch(
            BackendId::Cpu,
            &budget,
            &OpSpec::Lstm { hidden_size: 2 },
            &[seq1.clone(), lstm_wih, lstm_whh],
        )
        .unwrap();
    assert_eq!(lstm.outputs.len(), 3);
    assert_eq!(lstm.outputs[0].shape(), &[1, 1, 2]);
    assert_eq!(lstm.outputs[0].to_f32_vec().unwrap(), vec![0.0, 0.0]);

    // GRU: T=1, N=1, I=2, H=2
    let gru_wih = Tensor::zeros(&[6, 2], DType::F32, &budget).unwrap();
    let gru_whh = Tensor::zeros(&[6, 2], DType::F32, &budget).unwrap();
    let gru = reg
        .dispatch(
            BackendId::Cpu,
            &budget,
            &OpSpec::Gru { hidden_size: 2 },
            &[seq1, gru_wih, gru_whh],
        )
        .unwrap();
    assert_eq!(gru.outputs.len(), 2);
    assert_eq!(gru.outputs[0].shape(), &[1, 1, 2]);

    // Dropout
    let d_in = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], &budget).unwrap();
    let drop_eval = reg
        .dispatch(
            BackendId::Cpu,
            &budget,
            &OpSpec::Dropout {
                p: 0.5,
                seed: 42,
                training: false,
            },
            std::slice::from_ref(&d_in),
        )
        .unwrap();
    assert_eq!(
        drop_eval.outputs[0].to_f32_vec().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );

    // MSE, BCE, KLDiv
    let pred = Tensor::from_f32(&[0.2, 0.8], &[2], &budget).unwrap();
    let target = Tensor::from_f32(&[0.0, 1.0], &[2], &budget).unwrap();
    let mse = reg
        .dispatch(
            BackendId::Cpu,
            &budget,
            &OpSpec::MseLoss {
                reduction: LossReduction::Mean,
            },
            &[pred.clone(), target.clone()],
        )
        .unwrap();
    assert!((mse.outputs[0].to_f32_vec().unwrap()[0] - 0.04).abs() < 1e-6);

    let bce = reg
        .dispatch_with_numerics(
            BackendId::Cpu,
            &budget,
            Numerics::Fast,
            &OpSpec::BceLoss {
                reduction: LossReduction::Mean,
            },
            &[pred, target],
        )
        .unwrap();
    let expected_bce = -(0.8f32.ln());
    assert!((bce.outputs[0].to_f32_vec().unwrap()[0] - expected_bce).abs() < 1e-5);

    let log_p = Tensor::from_f32(&[0.5f32.ln(), 0.5f32.ln()], &[2], &budget).unwrap();
    let q = Tensor::from_f32(&[0.5, 0.5], &[2], &budget).unwrap();
    let kl = reg
        .dispatch_with_numerics(
            BackendId::Cpu,
            &budget,
            Numerics::Fast,
            &OpSpec::KlDivLoss {
                reduction: LossReduction::Sum,
                log_target: false,
            },
            &[log_p, q],
        )
        .unwrap();
    assert!(kl.outputs[0].to_f32_vec().unwrap()[0].abs() < 1e-6);
}

#[test]
fn onednn_kldiv_loss_fails_closed_under_exact_and_allows_fast() {
    let budget = Budget::new(1 << 20);
    let reg = registry_with_onednn();
    let lp0 = -0.75f32;
    let lp1 = -1.203_972_8f32;
    let log_p = Tensor::from_f32(&[lp0, lp1], &[2], &budget).unwrap();
    let target = Tensor::from_f32(&[0.4, 0.6], &[2], &budget).unwrap();
    let spec = OpSpec::KlDivLoss {
        reduction: LossReduction::Sum,
        log_target: false,
    };

    // Default dispatch uses Numerics::Exact and must fail closed with Unsupported.
    let err_default = reg
        .dispatch(
            BackendId::Cpu,
            &budget,
            &spec,
            &[log_p.clone(), target.clone()],
        )
        .unwrap_err();
    assert!(matches!(
        err_default,
        OjasError::Unsupported {
            op: "op_registry::kl_div_loss",
            ..
        }
    ));

    // Explicit Numerics::Exact must also fail closed with Unsupported.
    let err_exact = reg
        .dispatch_with_numerics(
            BackendId::Cpu,
            &budget,
            Numerics::Exact,
            &spec,
            &[log_p.clone(), target.clone()],
        )
        .unwrap_err();
    assert!(matches!(
        err_exact,
        OjasError::Unsupported {
            op: "op_registry::kl_div_loss",
            ..
        }
    ));

    // Numerics::Fast succeeds and uses deterministic ojas_core::ln_f64 / exp_f64.
    let fast_linear = reg
        .dispatch_with_numerics(
            BackendId::Cpu,
            &budget,
            Numerics::Fast,
            &spec,
            &[log_p.clone(), target],
        )
        .unwrap();
    let t0_lin = f64::from(0.4f32);
    let t1_lin = f64::from(0.6f32);
    let want_linear = (t0_lin * (ojas_core::ln_f64(t0_lin) - f64::from(lp0))
        + t1_lin * (ojas_core::ln_f64(t1_lin) - f64::from(lp1))) as f32;
    assert_eq!(
        fast_linear.outputs[0].to_f32_vec().unwrap()[0].to_bits(),
        want_linear.to_bits()
    );

    let log_target = Tensor::from_f32(&[-0.916_290_7, -0.510_825_6], &[2], &budget).unwrap();
    let fast_log = reg
        .dispatch_with_numerics(
            BackendId::Cpu,
            &budget,
            Numerics::Fast,
            &OpSpec::KlDivLoss {
                reduction: LossReduction::Mean,
                log_target: true,
            },
            &[log_p, log_target],
        )
        .unwrap();
    let t0 = f64::from(-0.916_290_7f32);
    let t1 = f64::from(-0.510_825_6f32);
    let want_log = ((ojas_core::exp_f64(t0) * (t0 - f64::from(lp0))
        + ojas_core::exp_f64(t1) * (t1 - f64::from(lp1)))
        / 2.0) as f32;
    assert_eq!(
        fast_log.outputs[0].to_f32_vec().unwrap()[0].to_bits(),
        want_log.to_bits()
    );
}

#[test]
fn onednn_bce_loss_fails_closed_under_exact_and_allows_fast() {
    let budget = Budget::new(1 << 20);
    let reg = registry_with_onednn();
    let pred = Tensor::from_f32(&[0.2, 0.8], &[2], &budget).unwrap();
    let target = Tensor::from_f32(&[0.0, 1.0], &[2], &budget).unwrap();
    let spec = OpSpec::BceLoss {
        reduction: LossReduction::Mean,
    };

    // Default dispatch uses Numerics::Exact and must fail closed with Unsupported.
    let err_default = reg
        .dispatch(
            BackendId::Cpu,
            &budget,
            &spec,
            &[pred.clone(), target.clone()],
        )
        .unwrap_err();
    assert!(matches!(
        err_default,
        OjasError::Unsupported {
            op: "op_registry::bce_loss",
            ..
        }
    ));

    // Explicit Numerics::Exact must also fail closed with Unsupported.
    let err_exact = reg
        .dispatch_with_numerics(
            BackendId::Cpu,
            &budget,
            Numerics::Exact,
            &spec,
            &[pred.clone(), target.clone()],
        )
        .unwrap_err();
    assert!(matches!(
        err_exact,
        OjasError::Unsupported {
            op: "op_registry::bce_loss",
            ..
        }
    ));

    // Non-exact Numerics::Fast retains legacy clamping behavior.
    let boundary_pred = Tensor::from_f32(&[0.0, 1.0], &[2], &budget).unwrap();
    let fast_out = reg
        .dispatch_with_numerics(
            BackendId::Cpu,
            &budget,
            Numerics::Fast,
            &spec,
            &[boundary_pred, target],
        )
        .unwrap();
    assert!(fast_out.outputs[0].to_f32_vec().unwrap()[0].is_finite());
}

#[test]
fn onednn_kldiv_loss_elementwise_exact_guard_and_fast_parity() {
    let budget = Budget::new(1 << 20);
    let reg = registry_with_onednn();
    let log_p_vals = [-0.7f32, -1.25, -0.35, -2.1];
    let target_vals = [0.2f32, 0.3, 0.0, 0.5];
    let log_target_vals = [-1.6f32, -1.2, -0.9, -0.69];

    let log_p = Tensor::from_f32(&log_p_vals, &[4], &budget).unwrap();
    let target = Tensor::from_f32(&target_vals, &[4], &budget).unwrap();
    let log_target = Tensor::from_f32(&log_target_vals, &[4], &budget).unwrap();

    for use_log_target in [false, true] {
        let spec = OpSpec::KlDivLoss {
            reduction: LossReduction::None,
            log_target: use_log_target,
        };
        let t = if use_log_target {
            log_target.clone()
        } else {
            target.clone()
        };

        // Default dispatch uses Numerics::Exact and must fail closed with Unsupported.
        let err_default = reg
            .dispatch(BackendId::Cpu, &budget, &spec, &[log_p.clone(), t.clone()])
            .unwrap_err();
        assert!(matches!(
            err_default,
            OjasError::Unsupported {
                op: "op_registry::kl_div_loss",
                ..
            }
        ));

        // Explicit Numerics::Exact must also fail closed with Unsupported.
        let err_exact = reg
            .dispatch_with_numerics(
                BackendId::Cpu,
                &budget,
                Numerics::Exact,
                &spec,
                &[log_p.clone(), t.clone()],
            )
            .unwrap_err();
        assert!(matches!(
            err_exact,
            OjasError::Unsupported {
                op: "op_registry::kl_div_loss",
                ..
            }
        ));

        // Numerics::Fast succeeds and matches ojas_core::{exp_f64, ln_f64} bit-for-bit.
        let fast_out = reg
            .dispatch_with_numerics(
                BackendId::Cpu,
                &budget,
                Numerics::Fast,
                &spec,
                &[log_p.clone(), t],
            )
            .unwrap();
        let got = fast_out.outputs[0].to_f32_vec().unwrap();
        let ref_t = if use_log_target {
            &log_target_vals
        } else {
            &target_vals
        };
        for i in 0..4 {
            let lp = f64::from(log_p_vals[i]);
            let tv = f64::from(ref_t[i]);
            let expected = if use_log_target {
                (ojas_core::exp_f64(tv) * (tv - lp)) as f32
            } else if tv > 0.0 {
                (tv * (ojas_core::ln_f64(tv) - lp)) as f32
            } else {
                0.0f32
            };
            assert_eq!(
                got[i].to_bits(),
                expected.to_bits(),
                "kldiv fast mismatch at i={i} (log_target={use_log_target})"
            );
        }
    }
}

#[test]
fn bridge_enforces_non_finite_budget_and_unsupported_backends() {
    let budget = Budget::new(1 << 20);
    let reg = registry_with_onednn();

    // NaN output triggers OjasError::NonFinite
    let a = Tensor::from_f32(&[f32::NAN, 1.0], &[1, 2], &budget).unwrap();
    let b = Tensor::from_f32(&[1.0, 1.0], &[2, 1], &budget).unwrap();
    let err = reg
        .dispatch(
            BackendId::Cpu,
            &budget,
            &OpSpec::Matmul {
                transpose_a: false,
                transpose_b: false,
            },
            &[a, b],
        )
        .unwrap_err();
    assert!(matches!(
        err,
        OjasError::NonFinite {
            op: "op_registry::matmul"
        }
    ));

    // Wgpu without a vendor bridge fails explicitly with Unsupported (no silent host fallback)
    let x = Tensor::from_f32(&[1.0, 2.0], &[1, 2], &budget).unwrap();
    assert!(!reg.supports(BackendId::Wgpu, OpKind::Matmul, &[DType::F32, DType::F32]));
    let wgpu_err = reg
        .dispatch(
            BackendId::Wgpu,
            &budget,
            &OpSpec::ReduceSum {
                axis: 0,
                keep_dim: false,
            },
            &[x],
        )
        .unwrap_err();
    assert!(matches!(wgpu_err, OjasError::Unsupported { .. }));

    // CPU fill works for F16 and all newly added dtypes
    let cpu = CpuBackend::new(budget);
    for (dtype, val) in [
        (DType::F16, 1.5),
        (DType::F64, 2.5),
        (DType::I8, -5.0),
        (DType::I16, 100.0),
        (DType::I32, -42.0),
        (DType::I64, 1000.0),
        (DType::U8, 7.0),
        (DType::Bool, 1.0),
        (DType::Fp8E4M3, 1.5),
        (DType::Fp8E5M2, 2.0),
    ] {
        let t = cpu.fill(&[2, 2], dtype, val).unwrap();
        assert_eq!(t.dtype(), dtype);
        assert_eq!(t.shape(), &[2, 2]);
        assert!(t.all_finite_any_dtype().unwrap());
    }
}

fn sigmoid_ref(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
fn recurrent_ops_support_optional_biases_and_initial_states() {
    let budget = Budget::new(1 << 20);
    let reg = registry_with_onednn();

    // RNN (Tanh) with b_ih, b_hh, and initial h0: T=2, N=1, I=2, H=2
    let x = Tensor::from_f32(&[1.0, 2.0, 0.5, -1.0], &[2, 1, 2], &budget).unwrap();
    let w_ih = Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0], &[2, 2], &budget).unwrap();
    let w_hh = Tensor::from_f32(&[0.5, 0.0, 0.0, -0.5], &[2, 2], &budget).unwrap();
    let b_ih = Tensor::from_f32(&[0.1, -0.2], &[2], &budget).unwrap();
    let b_hh = Tensor::from_f32(&[0.3, 0.4], &[2], &budget).unwrap();
    let h0 = Tensor::from_f32(&[0.5, -0.25], &[1, 2], &budget).unwrap();

    let rnn = reg
        .dispatch(
            BackendId::Cpu,
            &budget,
            &OpSpec::Rnn {
                hidden_size: 2,
                nonlinearity: RnnNonlinearity::Tanh,
            },
            &[x, w_ih, w_hh, b_ih, b_hh, h0],
        )
        .unwrap();
    assert_eq!(rnn.outputs.len(), 2);
    assert_eq!(rnn.outputs[0].shape(), &[2, 1, 2]);
    assert_eq!(rnn.outputs[1].shape(), &[1, 2]);

    let h1_0 = (1.0f64 + 0.1 + 0.5 * 0.5 + 0.3).tanh();
    let h1_1 = (2.0f64 - 0.2 + (-0.5) * (-0.25) + 0.4).tanh();
    let h2_0 = (0.5f64 + 0.1 + 0.5 * h1_0 + 0.3).tanh();
    let h2_1 = (-1.0f64 - 0.2 + (-0.5) * h1_1 + 0.4).tanh();
    let rnn_out = rnn.outputs[0].to_f32_vec().unwrap();
    let rnn_h = rnn.outputs[1].to_f32_vec().unwrap();
    for (got, expected) in rnn_out
        .iter()
        .zip([h1_0 as f32, h1_1 as f32, h2_0 as f32, h2_1 as f32])
    {
        assert!(
            (got - expected).abs() < 1e-5,
            "got {got}, expected {expected}"
        );
    }
    for (got, expected) in rnn_h.iter().zip([h2_0 as f32, h2_1 as f32]) {
        assert!(
            (got - expected).abs() < 1e-5,
            "got {got}, expected {expected}"
        );
    }

    // LSTM with b_ih, b_hh, initial h0, and initial c0: T=1, N=1, I=1, H=1
    let lstm_x = Tensor::from_f32(&[1.0], &[1, 1, 1], &budget).unwrap();
    let lstm_w_ih = Tensor::from_f32(&[0.5, -0.5, 1.0, 0.25], &[4, 1], &budget).unwrap();
    let lstm_w_hh = Tensor::from_f32(&[0.2, 0.3, -0.4, 0.1], &[4, 1], &budget).unwrap();
    let lstm_b_ih = Tensor::from_f32(&[0.1, 0.2, 0.3, 0.4], &[4], &budget).unwrap();
    let lstm_b_hh = Tensor::from_f32(&[-0.1, 0.05, -0.2, 0.15], &[4], &budget).unwrap();
    let lstm_h0 = Tensor::from_f32(&[0.5], &[1, 1], &budget).unwrap();
    let lstm_c0 = Tensor::from_f32(&[0.75], &[1, 1], &budget).unwrap();

    let lstm = reg
        .dispatch(
            BackendId::Cpu,
            &budget,
            &OpSpec::Lstm { hidden_size: 1 },
            &[
                lstm_x, lstm_w_ih, lstm_w_hh, lstm_b_ih, lstm_b_hh, lstm_h0, lstm_c0,
            ],
        )
        .unwrap();
    assert_eq!(lstm.outputs.len(), 3);
    assert_eq!(lstm.outputs[0].shape(), &[1, 1, 1]);
    assert_eq!(lstm.outputs[1].shape(), &[1, 1]);
    assert_eq!(lstm.outputs[2].shape(), &[1, 1]);

    let g0 = 0.5f64 * 1.0 + 0.1 + 0.2 * 0.5 - 0.1;
    let g1 = -0.5f64 * 1.0 + 0.2 + 0.3 * 0.5 + 0.05;
    let g2 = 1.0f64 * 1.0 + 0.3 + (-0.4) * 0.5 - 0.2;
    let g3 = 0.25f64 * 1.0 + 0.4 + 0.1 * 0.5 + 0.15;
    let c1 = sigmoid_ref(g1) * 0.75 + sigmoid_ref(g0) * g2.tanh();
    let h1 = sigmoid_ref(g3) * c1.tanh();
    assert!((lstm.outputs[0].to_f32_vec().unwrap()[0] - h1 as f32).abs() < 1e-5);
    assert!((lstm.outputs[1].to_f32_vec().unwrap()[0] - h1 as f32).abs() < 1e-5);
    assert!((lstm.outputs[2].to_f32_vec().unwrap()[0] - c1 as f32).abs() < 1e-5);

    // GRU with b_ih, b_hh, and initial h0: T=1, N=1, I=1, H=1
    let gru_x = Tensor::from_f32(&[1.0], &[1, 1, 1], &budget).unwrap();
    let gru_w_ih = Tensor::from_f32(&[0.4, -0.3, 0.6], &[3, 1], &budget).unwrap();
    let gru_w_hh = Tensor::from_f32(&[0.2, 0.5, -0.7], &[3, 1], &budget).unwrap();
    let gru_b_ih = Tensor::from_f32(&[0.1, -0.2, 0.3], &[3], &budget).unwrap();
    let gru_b_hh = Tensor::from_f32(&[-0.15, 0.25, -0.05], &[3], &budget).unwrap();
    let gru_h0 = Tensor::from_f32(&[0.8], &[1, 1], &budget).unwrap();

    let gru = reg
        .dispatch(
            BackendId::Cpu,
            &budget,
            &OpSpec::Gru { hidden_size: 1 },
            &[gru_x, gru_w_ih, gru_w_hh, gru_b_ih, gru_b_hh, gru_h0],
        )
        .unwrap();
    assert_eq!(gru.outputs.len(), 2);
    assert_eq!(gru.outputs[0].shape(), &[1, 1, 1]);
    assert_eq!(gru.outputs[1].shape(), &[1, 1]);

    let g_ih = [0.4f64 + 0.1, -0.3 - 0.2, 0.6 + 0.3];
    let g_hh = [0.2f64 * 0.8 - 0.15, 0.5 * 0.8 + 0.25, -0.7 * 0.8 - 0.05];
    let r = sigmoid_ref(g_ih[0] + g_hh[0]);
    let z = sigmoid_ref(g_ih[1] + g_hh[1]);
    let n_gate = (g_ih[2] + r * g_hh[2]).tanh();
    let gru_h1 = (1.0 - z) * n_gate + z * 0.8;
    assert!((gru.outputs[0].to_f32_vec().unwrap()[0] - gru_h1 as f32).abs() < 1e-5);
    assert!((gru.outputs[1].to_f32_vec().unwrap()[0] - gru_h1 as f32).abs() < 1e-5);
}

fn assert_shape_error(err: OjasError, expected_op: &str, expected_detail: &str) {
    match err {
        OjasError::Shape { op, detail } => {
            assert_eq!(op, expected_op);
            assert_eq!(detail, expected_detail);
        }
        other => panic!("expected OjasError::Shape, got {other:?}"),
    }
}

#[test]
fn recurrent_ops_preserve_validation_and_shape_error_messages() {
    let budget = Budget::new(1 << 20);
    let reg = registry_with_onednn();

    let seq3d = Tensor::zeros(&[1, 1, 2], DType::F32, &budget).unwrap();
    let seq2d = Tensor::zeros(&[1, 2], DType::F32, &budget).unwrap();
    let bad_w = Tensor::zeros(&[1, 1], DType::F32, &budget).unwrap();

    let cases: &[(OpSpec, &str, &str, &str)] = &[
        (
            OpSpec::Rnn {
                hidden_size: 2,
                nonlinearity: RnnNonlinearity::Tanh,
            },
            "op_registry::rnn",
            "RNN input must have shape [T, N, I]",
            "RNN weight shapes do not match hidden/input size",
        ),
        (
            OpSpec::Lstm { hidden_size: 2 },
            "op_registry::lstm",
            "LSTM input must have shape [T, N, I]",
            "LSTM weight shapes do not match 4*hidden_size",
        ),
        (
            OpSpec::Gru { hidden_size: 2 },
            "op_registry::gru",
            "GRU input must have shape [T, N, I]",
            "GRU weight shapes do not match 3*hidden_size",
        ),
    ];

    for (spec, expected_op, input_msg, weight_msg) in cases {
        let too_few = reg
            .dispatch(
                BackendId::Cpu,
                &budget,
                spec,
                &[seq3d.clone(), bad_w.clone()],
            )
            .unwrap_err();
        assert_shape_error(too_few, expected_op, "expected at least 3 inputs, got 2");

        let bad_rank = reg
            .dispatch(
                BackendId::Cpu,
                &budget,
                spec,
                &[seq2d.clone(), bad_w.clone(), bad_w.clone()],
            )
            .unwrap_err();
        assert_shape_error(bad_rank, expected_op, input_msg);

        let bad_weights = reg
            .dispatch(
                BackendId::Cpu,
                &budget,
                spec,
                &[seq3d.clone(), bad_w.clone(), bad_w.clone()],
            )
            .unwrap_err();
        assert_shape_error(bad_weights, expected_op, weight_msg);
    }
}

#[test]
fn bridge_bce_matches_exact_golden_bits_and_refuses_invalid_probabilities() {
    let budget = Budget::new(1 << 20);
    let reg = registry_with_onednn();

    // Valid inputs including non-singular boundaries (0.0 with 0.0, 1.0 with 1.0).
    let pred = Tensor::from_f32(&[0.2, 0.8, 0.5, 0.125, 0.0, 1.0], &[6], &budget).unwrap();
    let target = Tensor::from_f32(&[0.0, 1.0, 0.5, 0.75, 0.0, 1.0], &[6], &budget).unwrap();

    // Mean reduction must match CpuBackend::bce_loss_forward bit-for-bit across thread counts.
    let bridge_mean = reg
        .dispatch_with_numerics(
            BackendId::Cpu,
            &budget,
            Numerics::Fast,
            &OpSpec::BceLoss {
                reduction: LossReduction::Mean,
            },
            &[pred.clone(), target.clone()],
        )
        .unwrap();
    let bridge_mean_bits: Vec<u32> = bridge_mean.outputs[0]
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect();

    for threads in [1usize, 2, 4] {
        let cpu = CpuBackend::with_threads(budget.clone(), threads)
            .unwrap()
            .with_numerics(Numerics::Exact);
        let cpu_mean_bits: Vec<u32> = cpu
            .bce_loss_forward(&pred, &target)
            .unwrap()
            .to_f32_vec()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(
            bridge_mean_bits, cpu_mean_bits,
            "OneDnnBridge BceLoss(Mean) must match CpuBackend bit-for-bit ({threads} threads)"
        );
    }

    // Sum and None reductions preserve exact pure-f64 ln_f64 bits and output dtypes/shapes.
    let bridge_sum = reg
        .dispatch_with_numerics(
            BackendId::Cpu,
            &budget,
            Numerics::Fast,
            &OpSpec::BceLoss {
                reduction: LossReduction::Sum,
            },
            &[pred.clone(), target.clone()],
        )
        .unwrap();
    assert_eq!(bridge_sum.outputs[0].shape(), &[1]);
    assert_eq!(bridge_sum.outputs[0].dtype(), DType::F32);

    let bridge_none = reg
        .dispatch_with_numerics(
            BackendId::Cpu,
            &budget,
            Numerics::Fast,
            &OpSpec::BceLoss {
                reduction: LossReduction::None,
            },
            &[pred.clone(), target.clone()],
        )
        .unwrap();
    assert_eq!(bridge_none.outputs[0].shape(), &[6]);
    assert_eq!(bridge_none.outputs[0].dtype(), DType::F32);

    let bridge_sum_bits: Vec<u32> = bridge_sum.outputs[0]
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect();
    let bridge_none_bits: Vec<u32> = bridge_none.outputs[0]
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect();

    const GOLDEN_MEAN: [u32; 1] = [0x3ee9_2a27];
    const GOLDEN_SUM: [u32; 1] = [0x402e_df9d];
    const GOLDEN_NONE: [u32; 6] = [
        0x3e64_7fbe,
        0x3e64_7fbd,
        0x3f31_7218,
        0x3fcb_e63f,
        0x8000_0000,
        0x8000_0000,
    ];
    assert_eq!(bridge_mean_bits, GOLDEN_MEAN);
    assert_eq!(bridge_sum_bits, GOLDEN_SUM);
    assert_eq!(bridge_none_bits, GOLDEN_NONE);

    // Out-of-range pred or target must fail closed with OjasError::OutOfRange (never silently clamp).
    let valid = Tensor::from_f32(&[0.5, 0.5], &[2], &budget).unwrap();
    for (label, p, t) in [
        (
            "pred < 0",
            Tensor::from_f32(&[-0.01, 0.5], &[2], &budget).unwrap(),
            valid.clone(),
        ),
        (
            "pred > 1",
            Tensor::from_f32(&[0.5, 1.01], &[2], &budget).unwrap(),
            valid.clone(),
        ),
        (
            "target < 0",
            valid.clone(),
            Tensor::from_f32(&[-0.1, 0.5], &[2], &budget).unwrap(),
        ),
        (
            "target > 1",
            valid.clone(),
            Tensor::from_f32(&[0.5, 1.2], &[2], &budget).unwrap(),
        ),
    ] {
        let err = reg
            .dispatch_with_numerics(
                BackendId::Cpu,
                &budget,
                Numerics::Fast,
                &OpSpec::BceLoss {
                    reduction: LossReduction::Mean,
                },
                &[p, t],
            )
            .unwrap_err();
        assert!(
            matches!(err, OjasError::OutOfRange { .. }),
            "{label}: expected OjasError::OutOfRange, got {err:?}"
        );
    }

    // Singular boundaries (pred == 0 with target > 0, pred == 1 with target < 1) and
    // non-finite inputs must fail closed with OjasError::NonFinite.
    for (label, p, t) in [
        (
            "pred == 0, target > 0",
            Tensor::from_f32(&[0.0, 0.5], &[2], &budget).unwrap(),
            valid.clone(),
        ),
        (
            "pred == 1, target < 1",
            Tensor::from_f32(&[1.0, 0.5], &[2], &budget).unwrap(),
            valid.clone(),
        ),
        (
            "pred == NaN",
            Tensor::from_f32(&[f32::NAN, 0.5], &[2], &budget).unwrap(),
            valid.clone(),
        ),
        (
            "target == Inf",
            valid.clone(),
            Tensor::from_f32(&[f32::INFINITY, 0.5], &[2], &budget).unwrap(),
        ),
    ] {
        let err = reg
            .dispatch_with_numerics(
                BackendId::Cpu,
                &budget,
                Numerics::Fast,
                &OpSpec::BceLoss {
                    reduction: LossReduction::Mean,
                },
                &[p, t],
            )
            .unwrap_err();
        assert!(
            matches!(err, OjasError::NonFinite { .. }),
            "{label}: expected OjasError::NonFinite, got {err:?}"
        );
    }
}
