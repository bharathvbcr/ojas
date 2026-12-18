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

fn ulp_distance(a: f32, b: f32) -> u32 {
    if a == 0.0 && b == 0.0 {
        return 0;
    }
    let to_ordered = |x: f32| -> i64 {
        let bits = x.to_bits() as i32;
        if bits < 0 {
            0x8000_0000_u32 as i64 - (bits as u32 as i64)
        } else {
            bits as i64
        }
    };
    (to_ordered(a) - to_ordered(b)).unsigned_abs() as u32
}

#[test]
fn extended_range_backward_ops_match_cpu_within_two_ulp() {
    let g = fresh_wgpu();
    let c = CpuBackend::new(Budget::new(1 << 24));
    let b = Budget::new(1 << 24);

    // div_backward: |b| > sqrt(f32::MAX), |b| < sqrt(f32::MIN_POSITIVE), numerator overflow.
    let a_v = [
        1e20f32,
        1e30,
        f32::MAX,
        1e-25,
        1e-30,
        f32::MIN_POSITIVE,
        1e25,
    ];
    let b_v = [
        1e20f32,
        1e30,
        f32::MAX,
        1e-25,
        1e-30,
        f32::MIN_POSITIVE,
        1e18,
    ];
    let g_v = [
        1e20f32,
        1e30,
        f32::MAX,
        1e-25,
        1e-30,
        f32::MIN_POSITIVE,
        1e25,
    ];
    let ha = Tensor::from_f32(&a_v, &[a_v.len()], &b).unwrap();
    let hb = Tensor::from_f32(&b_v, &[b_v.len()], &b).unwrap();
    let hg = Tensor::from_f32(&g_v, &[g_v.len()], &b).unwrap();
    let (cga, cgb) = c.div_backward(&ha, &hb, &hg).unwrap();
    let (gga, ggb) = g
        .div_backward(
            &g.upload(&ha).unwrap(),
            &g.upload(&hb).unwrap(),
            &g.upload(&hg).unwrap(),
        )
        .unwrap();
    for (i, (&got, &want)) in g
        .download(&gga)
        .unwrap()
        .to_f32_vec()
        .unwrap()
        .iter()
        .zip(cga.to_f32_vec().unwrap().iter())
        .enumerate()
    {
        assert!(
            ulp_distance(got, want) <= 2,
            "wgpu div_bwd ga[{i}]: got {got:e}, want {want:e}"
        );
    }
    for (i, (&got, &want)) in g
        .download(&ggb)
        .unwrap()
        .to_f32_vec()
        .unwrap()
        .iter()
        .zip(cgb.to_f32_vec().unwrap().iter())
        .enumerate()
    {
        assert!(
            ulp_distance(got, want) <= 2,
            "wgpu div_bwd gb[{i}]: got {got:e}, want {want:e}"
        );
    }

    // sqrt_backward: y > f32::MAX / 2 and y < 1.0 with large g.
    let y_v = [2.5e38f32, f32::MAX, 0.75, 0.5];
    let sg_v = [1e38f32, f32::MAX, f32::MAX, f32::MAX];
    let hy = Tensor::from_f32(&y_v, &[y_v.len()], &b).unwrap();
    let hsg = Tensor::from_f32(&sg_v, &[sg_v.len()], &b).unwrap();
    let c_sqrt = c.sqrt_backward(&hy, &hsg).unwrap().to_f32_vec().unwrap();
    let g_sqrt = g
        .download(
            &g.sqrt_backward(&g.upload(&hy).unwrap(), &g.upload(&hsg).unwrap())
                .unwrap(),
        )
        .unwrap()
        .to_f32_vec()
        .unwrap();
    for (i, (&got, &want)) in g_sqrt.iter().zip(&c_sqrt).enumerate() {
        assert!(
            ulp_distance(got, want) <= 2,
            "wgpu sqrt_bwd[{i}]: got {got:e}, want {want:e}"
        );
    }

    // pow_backward: e == 2.0 (2*x overflow) and general e (g*e overflow).
    for &(x, grad, exp) in &[
        (2.5e38f32, 0.25f32, 2.0f32),
        (f32::MAX, 0.25, 2.0),
        (0.5, 1e38, 5.0),
        (1e-10, 1e38, 4.0),
    ] {
        let hx = Tensor::from_f32(&[x], &[1], &b).unwrap();
        let hgr = Tensor::from_f32(&[grad], &[1], &b).unwrap();
        let want = c
            .pow_backward(&hx, &hgr, exp)
            .unwrap()
            .to_f32_vec()
            .unwrap()[0];
        let got = g
            .download(
                &g.pow_backward(&g.upload(&hx).unwrap(), &g.upload(&hgr).unwrap(), exp)
                    .unwrap(),
            )
            .unwrap()
            .to_f32_vec()
            .unwrap()[0];
        assert!(
            ulp_distance(got, want) <= 2,
            "wgpu pow_bwd({x:e}, {grad:e}, {exp}): got {got:e}, want {want:e}"
        );
    }
}
