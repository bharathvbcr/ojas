//! The deferred non-finite contract (module docs of `ojas_wgpu::backend`):
//! an op that produces a non-finite value returns `Ok`, and the very next
//! `sync`, `download` or `clip_grad_norm` returns `NonFinite` naming the
//! first op, in recording order, that faulted. Each test opens its own
//! backend because the fault word belongs to the context.

mod common;

use common::*;
use ojas_core::{
    AdamWConfig, BackendCore, BackendFloat, BackendModule, BackendOptim, DType, MuonNs5Config,
    OjasError, Tensor,
};
use ojas_wgpu::WgpuBackend;

fn nonfinite_op(r: Result<impl std::fmt::Debug, OjasError>) -> &'static str {
    match r {
        Err(OjasError::NonFinite { op }) => op,
        other => panic!("expected NonFinite, got {other:?}"),
    }
}

fn with_nan(g: &WgpuBackend, seed: u64, shape: &[usize]) -> Tensor {
    let n = shape.iter().product();
    let mut v = data(seed, n);
    v[n / 2] = f32::NAN;
    g.upload(&Tensor::from_f32(&v, shape, host_budget()).unwrap())
        .unwrap()
}

#[test]
fn the_first_faulting_op_is_named_not_the_lowest_bit() {
    // Pre-fix the report named the lowest set bit: linear_forward (bit 2)
    // even though mul_forward (bit 18) faulted first and fed it.
    let g = &fresh();
    g.sync().unwrap();
    let a = with_nan(g, 4000, &[4, 8]);
    let b = g.upload(&host(4001, &[4, 8])).unwrap();
    let w = g.upload(&host(4002, &[3, 8])).unwrap();
    let y = g.mul_forward(&a, &b).unwrap();
    let _z = g.linear_forward(&y, &w).unwrap();
    assert_eq!(nonfinite_op(g.sync()), "mul_forward");
    g.sync().expect("reported once");

    // A later fault is named after itself, not after the cleared one.
    let inf = g
        .upload(&Tensor::from_f32(&[f32::INFINITY, 1.0], &[2], host_budget()).unwrap())
        .unwrap();
    let _ = g.silu_forward(&inf).unwrap();
    let _ = g.mul_forward(&a, &b).unwrap();
    assert_eq!(nonfinite_op(g.sync()), "silu_forward");
    g.sync().unwrap();
}

#[test]
fn adamw_fault_is_named_at_every_kind_of_sync_point() {
    let g = &fresh();
    let cfg = AdamWConfig::nanolab(1e-2, 0.1);
    let state = |seed| {
        (
            g.upload(&host(seed, &[64])).unwrap(),
            g.upload(&Tensor::zeros(&[64], DType::F32, host_budget()).unwrap())
                .unwrap(),
            g.upload(&Tensor::zeros(&[64], DType::F32, host_budget()).unwrap())
                .unwrap(),
        )
    };
    let bad = with_nan(g, 4100, &[64]);

    // sync
    let (mut p, mut m, mut v) = state(4101);
    g.adamw_step(&mut p, &bad, &mut m, &mut v, 0, cfg)
        .expect("deferred: the step itself returns Ok");
    assert_eq!(nonfinite_op(g.sync()), "adamw_step");

    // download of an unrelated tensor
    let other = g.upload(&host(4102, &[3])).unwrap();
    g.adamw_step(&mut p, &bad, &mut m, &mut v, 0, cfg).unwrap();
    assert_eq!(nonfinite_op(g.download(&other)), "adamw_step");
    g.download(&other).expect("reported once");

    // clip_grad_norm refuses before scaling anything
    g.adamw_step(&mut p, &bad, &mut m, &mut v, 0, cfg).unwrap();
    let clean = host(4103, &[16]);
    let mut grads = vec![g.upload(&clean).unwrap()];
    assert_eq!(
        nonfinite_op(g.clip_grad_norm(&mut grads, 1e-3)),
        "adamw_step"
    );
    close_vec(
        "clip left the gradient alone",
        &g.download(&grads[0]).unwrap().to_f32_vec().unwrap(),
        &clean.to_f32_vec().unwrap(),
    );

    // The parameter never moved: every step was rolled back on the device.
    let p0 = host(4101, &[64]).to_f32_vec().unwrap();
    let p_now = g.download(&p).unwrap().to_f32_vec().unwrap();
    assert_eq!(
        p_now.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        p0.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    g.sync().unwrap();
}

#[test]
fn cross_entropy_non_target_neg_inf_faults_with_and_without_ignored_rows() {
    let g = &fresh();
    g.sync().unwrap();

    // Case 1: no ignored rows, -inf at a non-target logit.
    let logits_no_ignore = g
        .upload(
            &Tensor::from_f32(
                &[1.0, f32::NEG_INFINITY, 0.5, -0.5, 0.2, 0.4, 0.6, 0.8],
                &[2, 4],
                host_budget(),
            )
            .unwrap(),
        )
        .unwrap();
    let targets_no_ignore = g.upload(&host_u32(&[0, 3], &[2])).unwrap();

    let _ = g
        .cross_entropy_mean_forward(&logits_no_ignore, &targets_no_ignore, None)
        .unwrap();
    assert_eq!(nonfinite_op(g.sync()), "cross_entropy_mean_forward");

    let _ = g
        .cross_entropy_mean_backward(&logits_no_ignore, &targets_no_ignore, None)
        .unwrap();
    assert_eq!(nonfinite_op(g.sync()), "cross_entropy_mean_backward");

    // Case 2: with an ignored row, -inf at a non-target logit in an active row
    // and -inf inside the ignored row itself.
    let targets_with_ignore = g.upload(&host_u32(&[0, 99], &[2])).unwrap();
    let logits_in_ignored_row = g
        .upload(
            &Tensor::from_f32(
                &[1.0, 0.2, 0.5, -0.5, 0.2, 0.4, f32::NEG_INFINITY, 0.8],
                &[2, 4],
                host_budget(),
            )
            .unwrap(),
        )
        .unwrap();

    for logits in [&logits_no_ignore, &logits_in_ignored_row] {
        let _ = g
            .cross_entropy_mean_forward(logits, &targets_with_ignore, Some(99))
            .unwrap();
        assert_eq!(nonfinite_op(g.sync()), "cross_entropy_mean_forward");

        let _ = g
            .cross_entropy_mean_backward(logits, &targets_with_ignore, Some(99))
            .unwrap();
        assert_eq!(nonfinite_op(g.sync()), "cross_entropy_mean_backward");
    }
    g.sync().unwrap();
}

#[test]
fn value_residual_infinite_lambda_faults_in_forward_and_backward() {
    let g = &fresh();
    g.sync().unwrap();

    let v = g.upload(&host(4200, &[4, 8])).unwrap();
    let v0 = g.upload(&host(4201, &[4, 8])).unwrap();
    let gy = g.upload(&host(4202, &[4, 8])).unwrap();

    for lam_val in [f32::INFINITY, f32::NEG_INFINITY] {
        let lam = g
            .upload(&Tensor::from_f32(&[lam_val], &[1], host_budget()).unwrap())
            .unwrap();

        let _ = g.value_residual_blend_forward(&v, &v0, &lam).unwrap();
        assert_eq!(nonfinite_op(g.sync()), "value_residual_blend_forward");

        let _ = g.value_residual_blend_backward(&v, &v0, &lam, &gy).unwrap();
        assert_eq!(nonfinite_op(g.sync()), "value_residual_blend_backward");
    }
    g.sync().unwrap();
}

#[test]
fn adamw_zero_step_without_decay_flags_nonfinite_param() {
    let g = &fresh();
    let cfg = AdamWConfig::nanolab(1e-3, 0.0);
    let zeros = g
        .upload(&Tensor::zeros(&[8], DType::F32, host_budget()).unwrap())
        .unwrap();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut p_data = vec![1.0f32; 8];
        p_data[3] = bad;
        let mut p = g
            .upload(&Tensor::from_f32(&p_data, &[8], host_budget()).unwrap())
            .unwrap();
        let mut m = g
            .upload(&Tensor::zeros(&[8], DType::F32, host_budget()).unwrap())
            .unwrap();
        let mut v = g
            .upload(&Tensor::zeros(&[8], DType::F32, host_budget()).unwrap())
            .unwrap();
        g.adamw_step(&mut p, &zeros, &mut m, &mut v, 1, cfg)
            .expect("deferred: the step itself returns Ok");
        assert_eq!(
            nonfinite_op(g.sync()),
            "adamw_step",
            "zero-delta step without decay must flag non-finite param {bad:?}"
        );
        g.sync().expect("fault reported once");
    }
}

#[test]
fn muon_ns5_step_refuses_when_fault_is_pending() {
    let g = &fresh();
    g.sync().unwrap();
    let bad = with_nan(g, 4200, &[4, 8]);
    let clean = g.upload(&host(4201, &[4, 8])).unwrap();
    // Queue a deferred fault, then hit a boundary (`to_host`) so the device
    // fault is deferred into the context's pending fault pair.
    let _ = g.mul_forward(&bad, &clean).unwrap();
    let _ = clean.to_host(host_budget()).unwrap();

    let p0 = host(4202, &[8, 8]);
    let m0 = host(4203, &[8, 8]);
    let grad = g.upload(&host(4204, &[8, 8])).unwrap();
    let mut p = g.upload(&p0).unwrap();
    let mut m = g.upload(&m0).unwrap();
    let cfg = MuonNs5Config::nanolab_default();

    assert_eq!(
        nonfinite_op(g.muon_ns5_step(&mut p, &grad, &mut m, cfg)),
        "mul_forward",
        "muon_ns5_step must refuse immediately when a fault is pending"
    );
    // Neither param nor momentum was modified.
    let p_now = g.download(&p).unwrap().to_f32_vec().unwrap();
    let m_now = g.download(&m).unwrap().to_f32_vec().unwrap();
    assert_eq!(
        p_now.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        p0.to_f32_vec()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        m_now.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        m0.to_f32_vec()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    );
    g.sync().unwrap();
}
