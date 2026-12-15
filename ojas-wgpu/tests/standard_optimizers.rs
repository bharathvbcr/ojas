//! Parity tests for `sgd_step`, `adam_step`, and `rmsprop_step` on `WgpuBackend`
//! against `CpuBackend` (`Numerics::Fast`).

use ojas_core::{
    AdamConfig, BackendCore, BackendModule, Budget, Numerics, OjasError, RmspropConfig, SgdConfig,
    Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_test_support::skip::{open_or_skip, Gpu};
use ojas_wgpu::WgpuBackend;

fn assert_close(got: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(got.len(), expected.len(), "{label}: len mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        let diff = (g - e).abs();
        assert!(
            diff <= tol,
            "{label}[{i}]: got={g}, expected={e}, diff={diff} > tol={tol}"
        );
    }
}

#[test]
fn wgpu_sgd_step_matches_cpu_fast() {
    let Some(gpu) = open_or_skip(
        Gpu::Wgpu,
        "wgpu_sgd_step_matches_cpu_fast",
        WgpuBackend::open(Budget::new(64 << 20)),
    ) else {
        return;
    };
    let cpu = CpuBackend::with_threads(Budget::new(64 << 20), 1)
        .unwrap()
        .with_numerics(Numerics::Fast);

    let init_p = [1.0f32, -2.0, 0.5, 3.25, -0.75, 0.0];
    let g_vals = [0.1f32, -0.2, 0.3, -0.4, 0.5, -0.6];

    for (name, cfg, use_buf) in [
        (
            "vanilla",
            SgdConfig {
                weight_decay: 0.05,
                ..SgdConfig::new(0.1)
            },
            false,
        ),
        (
            "nesterov",
            SgdConfig {
                momentum: 0.9,
                nesterov: true,
                weight_decay: 0.01,
                ..SgdConfig::new(0.05)
            },
            true,
        ),
    ] {
        let mut cp = Tensor::from_f32(&init_p, &[2, 3], cpu.budget()).unwrap();
        let cg = Tensor::from_f32(&g_vals, &[2, 3], cpu.budget()).unwrap();
        let mut cbuf = use_buf.then(|| Tensor::from_f32(&[0.2; 6], &[2, 3], cpu.budget()).unwrap());
        cpu.sgd_step(&mut cp, &cg, cbuf.as_mut(), 2, cfg).unwrap();

        let mut gp = gpu
            .upload(&Tensor::from_f32(&init_p, &[2, 3], gpu.budget()).unwrap())
            .unwrap();
        let gg = gpu
            .upload(&Tensor::from_f32(&g_vals, &[2, 3], gpu.budget()).unwrap())
            .unwrap();
        let mut gbuf = use_buf.then(|| {
            gpu.upload(&Tensor::from_f32(&[0.2; 6], &[2, 3], gpu.budget()).unwrap())
                .unwrap()
        });
        gpu.sgd_step(&mut gp, &gg, gbuf.as_mut(), 2, cfg).unwrap();

        let got = gpu.download(&gp).unwrap().to_f32_vec().unwrap();
        assert_close(&got, &cp.to_f32_vec().unwrap(), 1e-5, name);
    }
}

#[test]
fn wgpu_adam_and_rmsprop_match_cpu_fast() {
    let Some(gpu) = open_or_skip(
        Gpu::Wgpu,
        "wgpu_adam_and_rmsprop_match_cpu_fast",
        WgpuBackend::open(Budget::new(64 << 20)),
    ) else {
        return;
    };
    let cpu = CpuBackend::with_threads(Budget::new(64 << 20), 1)
        .unwrap()
        .with_numerics(Numerics::Fast);

    let init_p = [1.5f32, -0.75, 0.25, 2.0];
    let g_vals = [0.2f32, -0.4, 0.1, 0.3];

    // Adam
    let acfg = AdamConfig {
        weight_decay: 0.05,
        ..AdamConfig::new(1e-2)
    };
    let mut cp = Tensor::from_f32(&init_p, &[4], cpu.budget()).unwrap();
    let cg = Tensor::from_f32(&g_vals, &[4], cpu.budget()).unwrap();
    let mut cm1 = Tensor::from_f32(&[0.0; 4], &[4], cpu.budget()).unwrap();
    let mut cm2 = Tensor::from_f32(&[0.0; 4], &[4], cpu.budget()).unwrap();
    cpu.adam_step(&mut cp, &cg, &mut cm1, &mut cm2, 1, acfg)
        .unwrap();

    let mut gp = gpu
        .upload(&Tensor::from_f32(&init_p, &[4], gpu.budget()).unwrap())
        .unwrap();
    let gg = gpu
        .upload(&Tensor::from_f32(&g_vals, &[4], gpu.budget()).unwrap())
        .unwrap();
    let mut gm1 = gpu
        .upload(&Tensor::from_f32(&[0.0; 4], &[4], gpu.budget()).unwrap())
        .unwrap();
    let mut gm2 = gpu
        .upload(&Tensor::from_f32(&[0.0; 4], &[4], gpu.budget()).unwrap())
        .unwrap();
    gpu.adam_step(&mut gp, &gg, &mut gm1, &mut gm2, 1, acfg)
        .unwrap();

    assert_close(
        &gpu.download(&gp).unwrap().to_f32_vec().unwrap(),
        &cp.to_f32_vec().unwrap(),
        1e-5,
        "adam",
    );

    // RMSprop (centered + momentum + weight decay)
    let rcfg = RmspropConfig {
        centered: true,
        momentum: 0.8,
        weight_decay: 0.02,
        ..RmspropConfig::new(1e-2)
    };
    let mut cp = Tensor::from_f32(&init_p, &[4], cpu.budget()).unwrap();
    let mut csq = Tensor::from_f32(&[0.1; 4], &[4], cpu.budget()).unwrap();
    let mut cmom = Tensor::from_f32(&[0.02; 4], &[4], cpu.budget()).unwrap();
    let mut cgavg = Tensor::from_f32(&[0.05; 4], &[4], cpu.budget()).unwrap();
    cpu.rmsprop_step(
        &mut cp,
        &cg,
        &mut csq,
        Some(&mut cmom),
        Some(&mut cgavg),
        rcfg,
    )
    .unwrap();

    let mut gp = gpu
        .upload(&Tensor::from_f32(&init_p, &[4], gpu.budget()).unwrap())
        .unwrap();
    let mut gsq = gpu
        .upload(&Tensor::from_f32(&[0.1; 4], &[4], gpu.budget()).unwrap())
        .unwrap();
    let mut gmom = gpu
        .upload(&Tensor::from_f32(&[0.02; 4], &[4], gpu.budget()).unwrap())
        .unwrap();
    let mut ggavg = gpu
        .upload(&Tensor::from_f32(&[0.05; 4], &[4], gpu.budget()).unwrap())
        .unwrap();
    gpu.rmsprop_step(
        &mut gp,
        &gg,
        &mut gsq,
        Some(&mut gmom),
        Some(&mut ggavg),
        rcfg,
    )
    .unwrap();

    assert_close(
        &gpu.download(&gp).unwrap().to_f32_vec().unwrap(),
        &cp.to_f32_vec().unwrap(),
        1e-5,
        "rmsprop",
    );

    // Non-finite refusal is transactional and reported on sync (wgpu deferred fault contract)
    let bad_g = gpu
        .upload(&Tensor::from_f32(&[0.1, f32::NAN, 0.2, 0.3], &[4], gpu.budget()).unwrap())
        .unwrap();
    let before = gpu.download(&gp).unwrap().to_f32_vec().unwrap();
    gpu.sgd_step(&mut gp, &bad_g, None, 1, SgdConfig::new(0.1))
        .expect("wgpu reports non-finite faults on sync");
    let err = gpu.sync().unwrap_err();
    assert!(
        matches!(err, OjasError::NonFinite { op: "sgd_step" }),
        "got {err:?}"
    );
    assert_eq!(gpu.download(&gp).unwrap().to_f32_vec().unwrap(), before);

    gpu.adam_step(&mut gp, &bad_g, &mut gm1, &mut gm2, 1, acfg)
        .expect("wgpu reports non-finite faults on sync");
    let err = gpu.sync().unwrap_err();
    assert!(
        matches!(err, OjasError::NonFinite { op: "adam_step" }),
        "got {err:?}"
    );
    assert_eq!(gpu.download(&gp).unwrap().to_f32_vec().unwrap(), before);

    gpu.rmsprop_step(
        &mut gp,
        &bad_g,
        &mut gsq,
        Some(&mut gmom),
        Some(&mut ggavg),
        rcfg,
    )
    .expect("wgpu reports non-finite faults on sync");
    let err = gpu.sync().unwrap_err();
    assert!(
        matches!(err, OjasError::NonFinite { op: "rmsprop_step" }),
        "got {err:?}"
    );
    assert_eq!(gpu.download(&gp).unwrap().to_f32_vec().unwrap(), before);
}
