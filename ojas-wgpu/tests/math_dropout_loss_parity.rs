//! Parity, bit-exactness, and NonFinite domain error tests for the 20
//! elementwise math, deterministic dropout, and regression loss ops on
//! `WgpuBackend`.

mod common;

use common::*;
use ojas_core::{BackendCore, BackendFloat, BackendModule, Budget, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_wgpu::WgpuBackend;

fn fresh_wgpu() -> WgpuBackend {
    WgpuBackend::open(Budget::new(1 << 28)).expect("wgpu adapter required")
}

#[test]
fn dropout_masks_match_cpu_bit_for_bit() {
    let g = fresh_wgpu();
    let c = CpuBackend::new(Budget::new(1 << 28));
    let b = Budget::new(1 << 28);

    let cases: &[(usize, f32, u64, u64)] = &[
        (1, 0.5, 0, 0),
        (16, 0.0, 42, 7),
        (257, 0.25, 1, 2),
        (1024, 0.5, 0xdead_beef_cafe_babe, 0x1234_5678_9abc_def0),
        (5000, 0.75, u64::MAX, u64::MAX - 1),
    ];

    for &(len, p, seed, stream) in cases {
        let data: Vec<f32> = (0..len).map(|i| ((i % 37) as f32 - 18.0) * 0.125).collect();
        let hx = Tensor::from_f32(&data, &[len], &b).unwrap();
        let dx = g.upload(&hx).unwrap();

        let (cy, cm) = c.dropout_forward(&hx, p, seed, stream).unwrap();
        let (gy, gm) = g.dropout_forward(&dx, p, seed, stream).unwrap();

        let gm_host = g.download(&gm).unwrap();
        let gy_host = g.download(&gy).unwrap();

        let cm_bits: Vec<u32> = cm
            .to_f32_vec()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let gm_bits: Vec<u32> = gm_host
            .to_f32_vec()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(
            gm_bits, cm_bits,
            "mask mismatch for len={len} p={p} seed={seed} stream={stream}"
        );

        let cy_vals = cy.to_f32_vec().unwrap();
        let gy_vals = gy_host.to_f32_vec().unwrap();
        for (idx, (&gv, cv)) in gy_vals.iter().zip(cy_vals).enumerate() {
            assert!(
                (gv - cv).abs() <= 1e-5,
                "output mismatch at {idx} for len={len} p={p}: gpu={gv} cpu={cv}"
            );
        }
    }
}

#[test]
fn multi_chunk_regression_losses_match_cpu() {
    let g = fresh_wgpu();
    let c = CpuBackend::new(Budget::new(1 << 28));
    let b = Budget::new(1 << 28);

    // 9000 elements crosses multiple 4096-element reduction chunks.
    let n = 9000;
    let pred_data: Vec<f32> = (0..n).map(|i| ((i % 101) as f32 - 50.0) * 0.05).collect();
    let tgt_data: Vec<f32> = (0..n).map(|i| ((i % 83) as f32 - 41.0) * 0.04).collect();
    let hp = Tensor::from_f32(&pred_data, &[n], &b).unwrap();
    let ht = Tensor::from_f32(&tgt_data, &[n], &b).unwrap();
    let dp = g.upload(&hp).unwrap();
    let dt = g.upload(&ht).unwrap();

    close(
        "mse_loss_forward_9000",
        &g.mse_loss_forward(&dp, &dt).unwrap(),
        &c.mse_loss_forward(&hp, &ht).unwrap(),
    );
    close(
        "mse_loss_backward_9000",
        &g.mse_loss_backward(&dp, &dt).unwrap(),
        &c.mse_loss_backward(&hp, &ht).unwrap(),
    );
    close(
        "l1_loss_forward_9000",
        &g.l1_loss_forward(&dp, &dt).unwrap(),
        &c.l1_loss_forward(&hp, &ht).unwrap(),
    );
    close(
        "l1_loss_backward_9000",
        &g.l1_loss_backward(&dp, &dt).unwrap(),
        &c.l1_loss_backward(&hp, &ht).unwrap(),
    );
    close(
        "huber_loss_forward_9000",
        &g.huber_loss_forward(&dp, &dt, 0.5).unwrap(),
        &c.huber_loss_forward(&hp, &ht, 0.5).unwrap(),
    );
    close(
        "huber_loss_backward_9000",
        &g.huber_loss_backward(&dp, &dt, 0.5).unwrap(),
        &c.huber_loss_backward(&hp, &ht, 0.5).unwrap(),
    );
}

#[test]
fn domain_errors_surface_non_finite_on_wgpu() {
    let b = Budget::new(1 << 24);
    let check_nf = |expected_op: &'static str, f: &dyn Fn(&WgpuBackend) -> Tensor| {
        let g = fresh_wgpu();
        let _out = f(&g);
        match g.sync() {
            Err(OjasError::NonFinite { op }) => {
                assert_eq!(op, expected_op, "expected NonFinite naming {expected_op}");
            }
            other => panic!("{expected_op}: expected Err(NonFinite), got {other:?}"),
        }
    };

    check_nf("div_forward", &|g| {
        let a = g
            .upload(&Tensor::from_f32(&[1.0, 2.0], &[2], &b).unwrap())
            .unwrap();
        let z = g
            .upload(&Tensor::from_f32(&[1.0, 0.0], &[2], &b).unwrap())
            .unwrap();
        g.div_forward(&a, &z).unwrap()
    });

    check_nf("div_backward", &|g| {
        let a = g
            .upload(&Tensor::from_f32(&[1.0, 2.0], &[2], &b).unwrap())
            .unwrap();
        let z = g
            .upload(&Tensor::from_f32(&[1.0, 0.0], &[2], &b).unwrap())
            .unwrap();
        g.div_backward(&a, &z, &a).unwrap().0
    });

    check_nf("sqrt_forward", &|g| {
        let neg = g
            .upload(&Tensor::from_f32(&[4.0, -1.0], &[2], &b).unwrap())
            .unwrap();
        g.sqrt_forward(&neg).unwrap()
    });

    check_nf("sqrt_backward", &|g| {
        let y = g
            .upload(&Tensor::from_f32(&[2.0, 0.0], &[2], &b).unwrap())
            .unwrap();
        let gr = g
            .upload(&Tensor::from_f32(&[1.0, 1.0], &[2], &b).unwrap())
            .unwrap();
        g.sqrt_backward(&y, &gr).unwrap()
    });

    check_nf("log_forward", &|g| {
        let np = g
            .upload(&Tensor::from_f32(&[1.0, 0.0], &[2], &b).unwrap())
            .unwrap();
        g.log_forward(&np).unwrap()
    });

    check_nf("log_backward", &|g| {
        let np = g
            .upload(&Tensor::from_f32(&[1.0, -0.5], &[2], &b).unwrap())
            .unwrap();
        let gr = g
            .upload(&Tensor::from_f32(&[1.0, 1.0], &[2], &b).unwrap())
            .unwrap();
        g.log_backward(&np, &gr).unwrap()
    });

    check_nf("exp_forward", &|g| {
        let big = g
            .upload(&Tensor::from_f32(&[1.0, 100.0], &[2], &b).unwrap())
            .unwrap();
        g.exp_forward(&big).unwrap()
    });

    check_nf("pow_forward", &|g| {
        let neg = g
            .upload(&Tensor::from_f32(&[2.0, -2.0], &[2], &b).unwrap())
            .unwrap();
        g.pow_forward(&neg, 0.5).unwrap()
    });
}

#[test]
fn regression_losses_extreme_range_and_underflow_match_cpu_on_wgpu() {
    let g = fresh_wgpu();
    let c = CpuBackend::new(Budget::new(1 << 28));
    let b = Budget::new(1 << 28);

    let assert_rel_close = |name: &str, gpu: &Tensor, cpu: &Tensor, rel_tol: f32| {
        let gv = g.download(gpu).unwrap().to_f32_vec().unwrap();
        let cv = cpu.to_f32_vec().unwrap();
        assert_eq!(gv.len(), cv.len(), "{name}: len mismatch");
        for (i, (&x, &y)) in gv.iter().zip(&cv).enumerate() {
            assert!(
                x.is_finite() && y.is_finite(),
                "{name}[{i}]: expected finite, gpu={x:e}, cpu={y:e}"
            );
            let denom = y.abs().max(f32::MIN_POSITIVE);
            let rel = (x - y).abs() / denom;
            assert!(
                rel <= rel_tol,
                "{name}[{i}]: gpu={x:e}, cpu={y:e} (rel_err {rel:e} > {rel_tol:e})"
            );
        }
    };

    // 1. Forward MSE overflow avoidance: single 1e20 outlier in n=1000 (1e40 / 1000 = 1e37).
    let mut p_mse_big = vec![0.0f32; 1000];
    p_mse_big[0] = 1e20;
    let t_zeros_1000 = vec![0.0f32; 1000];
    let hp = Tensor::from_f32(&p_mse_big, &[1000], &b).unwrap();
    let ht = Tensor::from_f32(&t_zeros_1000, &[1000], &b).unwrap();
    let (dp, dt) = (g.upload(&hp).unwrap(), g.upload(&ht).unwrap());
    assert_rel_close(
        "mse_fwd_big_outlier",
        &g.mse_loss_forward(&dp, &dt).unwrap(),
        &c.mse_loss_forward(&hp, &ht).unwrap(),
        1e-5,
    );

    // 2. Forward MSE sum overflow avoidance: 4 * (1.5e19)^2 overflows sum, mean = 2.25e38.
    let hp = Tensor::from_f32(&[1.5e19; 4], &[4], &b).unwrap();
    let ht = Tensor::from_f32(&[0.0; 4], &[4], &b).unwrap();
    let (dp, dt) = (g.upload(&hp).unwrap(), g.upload(&ht).unwrap());
    assert_rel_close(
        "mse_fwd_sum_overflow",
        &g.mse_loss_forward(&dp, &dt).unwrap(),
        &c.mse_loss_forward(&hp, &ht).unwrap(),
        1e-5,
    );

    // 3. Forward L1 & Huber near-FLT_MAX opposite-sign inputs (p - t overflows, mean = FLT_MAX).
    let hp = Tensor::from_f32(&[f32::MAX, 0.0], &[2], &b).unwrap();
    let ht = Tensor::from_f32(&[-f32::MAX, 0.0], &[2], &b).unwrap();
    let (dp, dt) = (g.upload(&hp).unwrap(), g.upload(&ht).unwrap());
    assert_rel_close(
        "l1_fwd_opposite_flt_max",
        &g.l1_loss_forward(&dp, &dt).unwrap(),
        &c.l1_loss_forward(&hp, &ht).unwrap(),
        1e-5,
    );
    assert_rel_close(
        "huber_fwd_opposite_flt_max",
        &g.huber_loss_forward(&dp, &dt, 1.0).unwrap(),
        &c.huber_loss_forward(&hp, &ht, 1.0).unwrap(),
        1e-5,
    );

    // 4. Forward Huber quadratic-branch overflow avoidance: 0.5 * (3e19)^2 overflows f32, mean finite.
    let mut p_hub_quad = vec![0.0f32; 1000];
    p_hub_quad[0] = 3e19;
    let hp = Tensor::from_f32(&p_hub_quad, &[1000], &b).unwrap();
    let ht = Tensor::from_f32(&t_zeros_1000, &[1000], &b).unwrap();
    let (dp, dt) = (g.upload(&hp).unwrap(), g.upload(&ht).unwrap());
    assert_rel_close(
        "huber_fwd_quad_outlier",
        &g.huber_loss_forward(&dp, &dt, 1e20).unwrap(),
        &c.huber_loss_forward(&hp, &ht, 1e20).unwrap(),
        1e-5,
    );

    // 5. Tiny-magnitude (1e-20f) MSE with large n=5000: must remain non-zero and match CPU.
    let hp = Tensor::from_f32(&vec![1e-20f32; 5000], &[5000], &b).unwrap();
    let ht = Tensor::from_f32(&vec![0.0f32; 5000], &[5000], &b).unwrap();
    let (dp, dt) = (g.upload(&hp).unwrap(), g.upload(&ht).unwrap());
    let gpu_tiny = g.mse_loss_forward(&dp, &dt).unwrap();
    let cpu_tiny = c.mse_loss_forward(&hp, &ht).unwrap();
    let gpu_val = g.download(&gpu_tiny).unwrap().to_f32_vec().unwrap()[0];
    assert!(
        gpu_val > 0.0,
        "mse_fwd tiny 1e-20f with n=5000 must not underflow to 0"
    );
    assert_rel_close("mse_fwd_tiny_1e-20", &gpu_tiny, &cpu_tiny, 1e-3);

    // 6. Backward MSE on large opposite-sign inputs with n >= 2.
    let hp = Tensor::from_f32(&[2e38, -2e38, 0.0], &[3], &b).unwrap();
    let ht = Tensor::from_f32(&[-2e38, 2e38, 0.0], &[3], &b).unwrap();
    let (dp, dt) = (g.upload(&hp).unwrap(), g.upload(&ht).unwrap());
    assert_rel_close(
        "mse_bwd_opposite_large",
        &g.mse_loss_backward(&dp, &dt).unwrap(),
        &c.mse_loss_backward(&hp, &ht).unwrap(),
        1e-5,
    );

    // 7. Zero-difference inputs return exact 0.0 with no faults.
    let same = Tensor::from_f32(&vec![17.5f32; 5000], &[5000], &b).unwrap();
    let dsame = g.upload(&same).unwrap();
    for (name, res) in [
        ("mse_zero", g.mse_loss_forward(&dsame, &dsame).unwrap()),
        ("l1_zero", g.l1_loss_forward(&dsame, &dsame).unwrap()),
        (
            "huber_zero",
            g.huber_loss_forward(&dsame, &dsame, 1.0).unwrap(),
        ),
    ] {
        let v = g.download(&res).unwrap().to_f32_vec().unwrap()[0];
        assert_eq!(v, 0.0, "{name}: expected 0.0, got {v}");
    }
    g.sync()
        .expect("zero-difference losses must not raise faults");
}

#[test]
fn regression_losses_true_overflow_and_nan_raise_non_finite_on_wgpu() {
    let b = Budget::new(1 << 24);
    let check_nf = |expected_op: &'static str, f: &dyn Fn(&WgpuBackend) -> Tensor| {
        let g = fresh_wgpu();
        let _out = f(&g);
        match g.sync() {
            Err(OjasError::NonFinite { op }) => {
                assert_eq!(op, expected_op, "expected NonFinite naming {expected_op}");
            }
            other => panic!("{expected_op}: expected Err(NonFinite), got {other:?}"),
        }
    };

    check_nf("mse_loss_forward", &|g| {
        let p = g
            .upload(&Tensor::from_f32(&[1e20; 4], &[4], &b).unwrap())
            .unwrap();
        let t = g
            .upload(&Tensor::from_f32(&[0.0; 4], &[4], &b).unwrap())
            .unwrap();
        g.mse_loss_forward(&p, &t).unwrap()
    });

    check_nf("l1_loss_forward", &|g| {
        let p = g
            .upload(&Tensor::from_f32(&[f32::MAX], &[1], &b).unwrap())
            .unwrap();
        let t = g
            .upload(&Tensor::from_f32(&[-f32::MAX], &[1], &b).unwrap())
            .unwrap();
        g.l1_loss_forward(&p, &t).unwrap()
    });

    check_nf("huber_loss_forward", &|g| {
        let p = g
            .upload(&Tensor::from_f32(&[f32::MAX], &[1], &b).unwrap())
            .unwrap();
        let t = g
            .upload(&Tensor::from_f32(&[-f32::MAX], &[1], &b).unwrap())
            .unwrap();
        g.huber_loss_forward(&p, &t, 2.0).unwrap()
    });

    check_nf("mse_loss_backward", &|g| {
        let p = g
            .upload(&Tensor::from_f32(&[f32::MAX, 0.0], &[2], &b).unwrap())
            .unwrap();
        let t = g
            .upload(&Tensor::from_f32(&[-f32::MAX, 0.0], &[2], &b).unwrap())
            .unwrap();
        g.mse_loss_backward(&p, &t).unwrap()
    });
}
