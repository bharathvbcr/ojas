//! The deferred non-finite contract (module docs of `ojas_wgpu::backend`):
//! an op that produces a non-finite value returns `Ok`, and the very next
//! `sync`, `download` or `clip_grad_norm` returns `NonFinite` naming the
//! first op, in recording order, that faulted. Each test opens its own
//! backend because the fault word belongs to the context.

mod common;

use common::*;
use ojas_core::{AdamWConfig, BackendCore, BackendFloat, BackendModule, DType, OjasError, Tensor};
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
fn adamw_nonfinite_param_on_zero_delta_step_without_decay_faults_and_leaves_tensors_unchanged() {
    let g = &fresh();
    let cfg = AdamWConfig {
        lr: 1e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.0,
    };
    let up = |v: &[f32]| {
        g.upload(&Tensor::from_f32(v, &[v.len()], host_budget()).unwrap())
            .unwrap()
    };
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for bad_p in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let p_init = [1.0f32, bad_p, -0.0f32, 2.5f32];
        let g_init = [0.25f32, 0.0f32, 0.0f32, -0.5f32];
        let m_init = [0.0f32; 4];
        let v_init = [0.0f32; 4];
        let mut p = up(&p_init);
        let grad = up(&g_init);
        let mut m = up(&m_init);
        let mut v = up(&v_init);

        g.adamw_step(&mut p, &grad, &mut m, &mut v, 0, cfg).unwrap();
        assert_eq!(nonfinite_op(g.sync()), "adamw_step");
        assert_eq!(
            bits(&g.download(&p).unwrap().to_f32_vec().unwrap()),
            bits(&p_init),
            "p must be untouched when p0 is non-finite ({bad_p})"
        );
        assert_eq!(
            bits(&g.download(&m).unwrap().to_f32_vec().unwrap()),
            bits(&m_init),
            "m must be untouched when p0 is non-finite ({bad_p})"
        );
        assert_eq!(
            bits(&g.download(&v).unwrap().to_f32_vec().unwrap()),
            bits(&v_init),
            "v must be untouched when p0 is non-finite ({bad_p})"
        );
        g.sync().unwrap();
    }
}

#[test]
fn adamw_matches_cpu_fast_on_rounding_boundary_and_negative_zero() {
    use ojas_core::Numerics;
    use ojas_cpu::CpuBackend;

    let g = &fresh();
    let cpu = CpuBackend::new(host_budget().clone()).with_numerics(Numerics::Fast);
    let cfg = AdamWConfig {
        lr: 0.03,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.0,
    };
    let s = ojas_core::AdamWScalars::new(cfg, 0).unwrap();
    let [_, lerp_w, _, one_minus_b2, step_size, bc2_sqrt, eps] = s.f32_words("adamw_step").unwrap();

    // Find a gradient where ((-step_size) * m) / denom != (-step_size) * (m / denom).
    let bg = (1u32..5000)
        .map(|k| (k as f32) * 0.00137 + 0.123_456_7)
        .find(|&grad| {
            let mi = lerp_w * grad;
            let vi = (one_minus_b2 * grad) * grad;
            let denom = vi.sqrt() / bc2_sqrt + eps;
            ((-step_size) * mi / denom).to_bits() != ((-step_size) * (mi / denom)).to_bits()
        })
        .expect("must find a rounding-boundary gradient");

    let p_init = [-0.0f32, 1.0f32, -0.0f32, 0.25f32];
    let g_init = [0.0f32, bg, 0.0f32, -bg];
    let m_init = [0.0f32; 4];
    let v_init = [0.0f32; 4];

    let mut hp = Tensor::from_f32(&p_init, &[4], host_budget()).unwrap();
    let hg = Tensor::from_f32(&g_init, &[4], host_budget()).unwrap();
    let mut hm = Tensor::from_f32(&m_init, &[4], host_budget()).unwrap();
    let mut hv = Tensor::from_f32(&v_init, &[4], host_budget()).unwrap();

    let mut dp = g.upload(&hp).unwrap();
    let dg = g.upload(&hg).unwrap();
    let mut dm = g.upload(&hm).unwrap();
    let mut dv = g.upload(&hv).unwrap();

    cpu.adamw_step(&mut hp, &hg, &mut hm, &mut hv, 0, cfg)
        .unwrap();
    g.adamw_step(&mut dp, &dg, &mut dm, &mut dv, 0, cfg)
        .unwrap();
    g.sync().unwrap();

    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let got_p = g.download(&dp).unwrap().to_f32_vec().unwrap();
    let got_m = g.download(&dm).unwrap().to_f32_vec().unwrap();
    let got_v = g.download(&dv).unwrap().to_f32_vec().unwrap();

    assert_eq!(
        got_p[0].to_bits(),
        (-0.0f32).to_bits(),
        "-0.0 must be preserved on zero-delta step without weight decay"
    );
    assert_eq!(bits(&got_p), bits(&hp.to_f32_vec().unwrap()));
    assert_eq!(bits(&got_m), bits(&hm.to_f32_vec().unwrap()));
    assert_eq!(bits(&got_v), bits(&hv.to_f32_vec().unwrap()));
}
