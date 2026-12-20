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

    // 5. Tiny-magnitude (1e-20f) MSE with large n=5000: the mean (1e-20)^2 = 1e-40
    // is subnormal. It used to be required to stay non-zero and match the CPU;
    // that expectation is retired. Since 3b08bd44 the WGSL emitter flushes
    // subnormal f32 results explicitly, as WgpuBackend's declared
    // SubnormalMode::FlushToZero requires, so the device mean is 0. The CPU
    // check keeps it non-vacuous: the CPU mean really is a non-zero subnormal,
    // so the test fails if a subnormal ever survives on the device again.
    let hp = Tensor::from_f32(&vec![1e-20f32; 5000], &[5000], &b).unwrap();
    let ht = Tensor::from_f32(&vec![0.0f32; 5000], &[5000], &b).unwrap();
    let (dp, dt) = (g.upload(&hp).unwrap(), g.upload(&ht).unwrap());
    let gpu_tiny = g.mse_loss_forward(&dp, &dt).unwrap();
    let cpu_tiny = c.mse_loss_forward(&hp, &ht).unwrap();
    let gpu_val = g.download(&gpu_tiny).unwrap().to_f32_vec().unwrap()[0];
    let cpu_val = cpu_tiny.to_f32_vec().unwrap()[0];
    assert!(
        cpu_val > 0.0 && cpu_val.is_subnormal(),
        "mse_fwd tiny 1e-20f witness: the CPU mean {cpu_val:e} must be a non-zero subnormal"
    );
    assert_eq!(
        gpu_val.to_bits(),
        0.0f32.to_bits(),
        "mse_fwd tiny 1e-20f with n=5000: got {gpu_val:e}, want the flushed mean +0"
    );
    assert_ne!(
        gpu_val.to_bits(),
        cpu_val.to_bits(),
        "mse_fwd tiny 1e-20f: the subnormal mean {cpu_val:e} survived the FTZ flush"
    );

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

    // 7. Forward L1 & Huber with the max-rescale scale m = max|p/2 - t/2| above
    // 2^126: a compiler that divides by m through its reciprocal flushes 1/m to
    // zero there, which zeroed every scaled term (mean 2.25e38 came back 0).
    let hp = Tensor::from_f32(&[3e38, 1.5e38], &[2], &b).unwrap();
    let ht = Tensor::from_f32(&[0.0, 0.0], &[2], &b).unwrap();
    let (dp, dt) = (g.upload(&hp).unwrap(), g.upload(&ht).unwrap());
    assert_rel_close(
        "l1_fwd_scale_above_2pow126",
        &g.l1_loss_forward(&dp, &dt).unwrap(),
        &c.l1_loss_forward(&hp, &ht).unwrap(),
        1e-5,
    );
    assert_rel_close(
        "huber_fwd_scale_above_2pow126",
        &g.huber_loss_forward(&dp, &dt, 1.0).unwrap(),
        &c.huber_loss_forward(&hp, &ht, 1.0).unwrap(),
        1e-5,
    );

    // 8. Zero-difference inputs return exact 0.0 with no faults.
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

    // The wide-float rescale keeps finite means finite; it must not hide a mean
    // that really overflows f32. n = 1, p = 1e20: the mean is 1e40.
    check_nf("mse_loss_forward", &|g| {
        let p = g
            .upload(&Tensor::from_f32(&[1e20], &[1], &b).unwrap())
            .unwrap();
        let t = g
            .upload(&Tensor::from_f32(&[0.0], &[1], &b).unwrap())
            .unwrap();
        g.mse_loss_forward(&p, &t).unwrap()
    });

    // Scale above 2^126 with a true MSE overflow: mean of (9e76, 2.25e76).
    check_nf("mse_loss_forward", &|g| {
        let p = g
            .upload(&Tensor::from_f32(&[3e38, 1.5e38], &[2], &b).unwrap())
            .unwrap();
        let t = g
            .upload(&Tensor::from_f32(&[0.0, 0.0], &[2], &b).unwrap())
            .unwrap();
        g.mse_loss_forward(&p, &t).unwrap()
    });

    // Non-finite inputs still raise from every max-rescaled loss.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let host_p = Tensor::from_f32(&[1.0, bad, 2.0], &[3], &b).unwrap();
        let host_t = Tensor::from_f32(&[0.0, 0.0, 0.0], &[3], &b).unwrap();
        check_nf("mse_loss_forward", &|g| {
            let (p, t) = (g.upload(&host_p).unwrap(), g.upload(&host_t).unwrap());
            g.mse_loss_forward(&p, &t).unwrap()
        });
        check_nf("l1_loss_forward", &|g| {
            let (p, t) = (g.upload(&host_p).unwrap(), g.upload(&host_t).unwrap());
            g.l1_loss_forward(&p, &t).unwrap()
        });
        check_nf("huber_loss_forward", &|g| {
            let (p, t) = (g.upload(&host_p).unwrap(), g.upload(&host_t).unwrap());
            g.huber_loss_forward(&p, &t, 1.0).unwrap()
        });
        check_nf("mse_loss_forward", &|g| {
            let (p, t) = (g.upload(&host_t).unwrap(), g.upload(&host_p).unwrap());
            g.mse_loss_forward(&p, &t).unwrap()
        });
    }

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

#[test]
fn bce_with_logits_sterbenz_tail_matches_cpu_on_wgpu() {
    use ojas_core::{BceOpts, LossReduction};

    let g = fresh_wgpu();
    let c = CpuBackend::new(Budget::new(1 << 24));
    let b = Budget::new(1 << 24);

    for &x in &[-17.0f32, -25.0, -40.0, -80.0] {
        let hx = Tensor::from_f32(&[x], &[1], &b).unwrap();
        let ht = Tensor::from_f32(&[0.0], &[1], &b).unwrap();
        let (dx, dt) = (g.upload(&hx).unwrap(), g.upload(&ht).unwrap());

        let cpu_val = c
            .bce_with_logits_forward(&hx, &ht)
            .unwrap()
            .to_f32_vec()
            .unwrap()[0];
        let gpu_val = g
            .download(&g.bce_with_logits_forward(&dx, &dt).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap()[0];
        assert!(
            gpu_val > 0.0 && gpu_val.is_finite(),
            "wgpu bce_with_logits({x}) must stay positive and finite, got {gpu_val:e} (cpu={cpu_val:e})"
        );
        let rel = (gpu_val - cpu_val).abs() / cpu_val.abs();
        assert!(
            rel <= 1e-5,
            "wgpu bce_with_logits({x}): gpu={gpu_val:e} vs cpu={cpu_val:e} (rel={rel:e})"
        );

        for reduction in [LossReduction::Mean, LossReduction::Sum, LossReduction::None] {
            let opts = BceOpts {
                reduction,
                ..BceOpts::default()
            };
            let cpu_o = c
                .bce_with_logits_with_opts_forward(&hx, &ht, opts)
                .unwrap()
                .to_f32_vec()
                .unwrap()[0];
            let gpu_o = g
                .download(&g.bce_with_logits_with_opts_forward(&dx, &dt, opts).unwrap())
                .unwrap()
                .to_f32_vec()
                .unwrap()[0];
            assert!(
                gpu_o > 0.0 && gpu_o.is_finite(),
                "wgpu bce_with_logits_with_opts({x}, {reduction:?}) must stay positive, got {gpu_o:e}"
            );
            let rel_o = (gpu_o - cpu_o).abs() / cpu_o.abs();
            assert!(
                rel_o <= 1e-5,
                "wgpu bce_with_logits_with_opts({x}, {reduction:?}): gpu={gpu_o:e} vs cpu={cpu_o:e} (rel={rel_o:e})"
            );
        }
    }
}

#[test]
fn large_finite_mean_reductions_do_not_overflow_stage1_on_wgpu() {
    use ojas_core::{BceOpts, LossReduction};

    let g = fresh_wgpu();
    let c = CpuBackend::new(Budget::new(1 << 26));
    let b = Budget::new(1 << 26);

    // 1. BCE-with-logits Mean: 16 elements each ~2e38 => chunk sum = 3.2e39 > f32::MAX,
    //    but the mean is ~2e38 (strictly finite in f32).
    let n = 16usize;
    let hx = Tensor::from_f32(&vec![2.0e38f32; n], &[n], &b).unwrap();
    let ht = Tensor::from_f32(&vec![0.0f32; n], &[n], &b).unwrap();
    let (dx, dt) = (g.upload(&hx).unwrap(), g.upload(&ht).unwrap());

    let cpu_bwl = c
        .bce_with_logits_forward(&hx, &ht)
        .unwrap()
        .to_f32_vec()
        .unwrap()[0];
    let gpu_bwl = g
        .download(&g.bce_with_logits_forward(&dx, &dt).unwrap())
        .unwrap()
        .to_f32_vec()
        .unwrap()[0];
    let rel = (gpu_bwl - cpu_bwl).abs() / cpu_bwl.abs();
    assert!(
        gpu_bwl.is_finite() && rel <= 1e-5,
        "bce_with_logits stage1 overflow avoidance: gpu={gpu_bwl:e}, cpu={cpu_bwl:e} (rel={rel:e})"
    );

    // Same test through bce_with_logits_with_opts_forward (Mean with mask).
    let hm = Tensor::from_f32(&vec![1.0f32; n], &[n], &b).unwrap();
    let dm = g.upload(&hm).unwrap();
    let cpu_opts = c
        .bce_with_logits_with_opts_forward(
            &hx,
            &ht,
            BceOpts {
                mask: Some(&hm),
                reduction: LossReduction::Mean,
                ..BceOpts::default()
            },
        )
        .unwrap()
        .to_f32_vec()
        .unwrap()[0];
    let gpu_opts = g
        .download(
            &g.bce_with_logits_with_opts_forward(
                &dx,
                &dt,
                BceOpts {
                    mask: Some(&dm),
                    reduction: LossReduction::Mean,
                    ..BceOpts::default()
                },
            )
            .unwrap(),
        )
        .unwrap()
        .to_f32_vec()
        .unwrap()[0];
    let rel_opts = (gpu_opts - cpu_opts).abs() / cpu_opts.abs();
    assert!(
        gpu_opts.is_finite() && rel_opts <= 1e-5,
        "bce_with_logits_opts stage1 overflow avoidance: gpu={gpu_opts:e}, cpu={cpu_opts:e} (rel={rel_opts:e})"
    );

    // 2. NLL loss Mean: 16 rows with log_probs = -2e38 => chunk sum = 3.2e39 > f32::MAX,
    //    but mean is 2e38 (strictly finite in f32).
    let rows = 16usize;
    let vocab = 2usize;
    let hlp = Tensor::from_f32(&vec![-2.0e38f32; rows * vocab], &[rows, vocab], &b).unwrap();
    let htargets = Tensor::from_u32(&vec![0u32; rows], &[rows], &b).unwrap();
    let (dlp, dtargets) = (g.upload(&hlp).unwrap(), g.upload(&htargets).unwrap());
    let cpu_nll = c
        .nll_loss_forward(&hlp, &htargets, None)
        .unwrap()
        .to_f32_vec()
        .unwrap()[0];
    let gpu_nll = g
        .download(&g.nll_loss_forward(&dlp, &dtargets, None).unwrap())
        .unwrap()
        .to_f32_vec()
        .unwrap()[0];
    let rel_nll = (gpu_nll - cpu_nll).abs() / cpu_nll.abs();
    assert!(
        gpu_nll.is_finite() && rel_nll <= 1e-5,
        "nll_loss stage1 overflow avoidance: gpu={gpu_nll:e}, cpu={cpu_nll:e} (rel={rel_nll:e})"
    );
}

#[test]
fn typed_gpu_fault_channels_match_cpu_error_variants_on_wgpu() {
    use ojas_core::{BceOpts, LossReduction};

    let b = Budget::new(1 << 24);
    let cpu = CpuBackend::new(b.clone());

    let assert_oor = |expected_op: &'static str, f: &dyn Fn(&WgpuBackend) -> Tensor| {
        let g = fresh_wgpu();
        let _out = f(&g);
        match g.sync() {
            Err(OjasError::OutOfRange { op, .. }) => {
                assert_eq!(op, expected_op, "expected OutOfRange naming {expected_op}");
            }
            other => panic!("{expected_op}: expected Err(OutOfRange), got {other:?}"),
        }
    };

    let assert_nf = |expected_op: &'static str, f: &dyn Fn(&WgpuBackend) -> Tensor| {
        let g = fresh_wgpu();
        let _out = f(&g);
        match g.sync() {
            Err(OjasError::NonFinite { op }) => {
                assert_eq!(op, expected_op, "expected NonFinite naming {expected_op}");
            }
            other => panic!("{expected_op}: expected Err(NonFinite), got {other:?}"),
        }
    };

    // --- OutOfRange cases (must match CpuBackend returning OutOfRange) ---
    let p_oor = Tensor::from_f32(&[0.5, 1.5], &[2], &b).unwrap();
    let t_ok = Tensor::from_f32(&[0.5, 0.5], &[2], &b).unwrap();
    let p_ok = Tensor::from_f32(&[0.5, 0.5], &[2], &b).unwrap();
    let t_oor = Tensor::from_f32(&[0.5, -0.25], &[2], &b).unwrap();
    let mask_zero_second = Tensor::from_f32(&[1.0, 0.0], &[2], &b).unwrap();
    let mask_neg = Tensor::from_f32(&[-1.0, 1.0], &[2], &b).unwrap();
    let weight_neg = Tensor::from_f32(&[1.0, -0.5], &[2], &b).unwrap();
    let pw_neg = Tensor::from_f32(&[-2.0], &[1], &b).unwrap();

    assert!(matches!(
        cpu.bce_loss_forward(&p_oor, &t_ok),
        Err(OjasError::OutOfRange { .. })
    ));
    assert_oor("bce_loss_forward", &|g| {
        let dp = g.upload(&p_oor).unwrap();
        let dt = g.upload(&t_ok).unwrap();
        g.bce_loss_forward(&dp, &dt).unwrap()
    });
    assert_oor("bce_loss_backward", &|g| {
        let dp = g.upload(&p_oor).unwrap();
        let dt = g.upload(&t_ok).unwrap();
        g.bce_loss_backward(&dp, &dt).unwrap()
    });

    // Masked-out out-of-range pred & target in BCE-opts forward and backward.
    for reduction in [LossReduction::Mean, LossReduction::Sum, LossReduction::None] {
        let cpu_opts = BceOpts {
            mask: Some(&mask_zero_second),
            reduction,
            ..BceOpts::default()
        };
        assert!(matches!(
            cpu.bce_loss_with_opts_forward(&p_oor, &t_ok, cpu_opts),
            Err(OjasError::OutOfRange { .. })
        ));
        assert_oor("bce_loss_with_opts_forward", &|g| {
            let dp = g.upload(&p_oor).unwrap();
            let dt = g.upload(&t_ok).unwrap();
            let dm = g.upload(&mask_zero_second).unwrap();
            g.bce_loss_with_opts_forward(
                &dp,
                &dt,
                BceOpts {
                    mask: Some(&dm),
                    reduction,
                    ..BceOpts::default()
                },
            )
            .unwrap()
        });
        assert_oor("bce_loss_with_opts_backward", &|g| {
            let dp = g.upload(&p_ok).unwrap();
            let dt = g.upload(&t_oor).unwrap();
            let dm = g.upload(&mask_zero_second).unwrap();
            g.bce_loss_with_opts_backward(
                &dp,
                &dt,
                None,
                BceOpts {
                    mask: Some(&dm),
                    reduction,
                    ..BceOpts::default()
                },
            )
            .unwrap()
        });
    }

    // Negative mask / weight / pos_weight in bce_with_logits_with_opts_forward & backward.
    assert_oor("bce_with_logits_with_opts_forward", &|g| {
        let dx = g.upload(&p_ok).unwrap();
        let dt = g.upload(&t_ok).unwrap();
        let dm = g.upload(&mask_neg).unwrap();
        g.bce_with_logits_with_opts_forward(
            &dx,
            &dt,
            BceOpts {
                mask: Some(&dm),
                reduction: LossReduction::Mean,
                ..BceOpts::default()
            },
        )
        .unwrap()
    });
    assert_oor("bce_with_logits_with_opts_backward", &|g| {
        let dx = g.upload(&p_ok).unwrap();
        let dt = g.upload(&t_ok).unwrap();
        let dm = g.upload(&mask_neg).unwrap();
        g.bce_with_logits_with_opts_backward(
            &dx,
            &dt,
            None,
            BceOpts {
                mask: Some(&dm),
                reduction: LossReduction::Mean,
                ..BceOpts::default()
            },
        )
        .unwrap()
    });
    assert_oor("bce_with_logits_with_opts_forward", &|g| {
        let dx = g.upload(&p_ok).unwrap();
        let dt = g.upload(&t_ok).unwrap();
        let dw = g.upload(&weight_neg).unwrap();
        g.bce_with_logits_with_opts_forward(
            &dx,
            &dt,
            BceOpts {
                weight: Some(&dw),
                reduction: LossReduction::Mean,
                ..BceOpts::default()
            },
        )
        .unwrap()
    });
    assert_oor("bce_with_logits_with_opts_forward", &|g| {
        let dx = g.upload(&p_ok).unwrap();
        let dt = g.upload(&t_ok).unwrap();
        let dpw = g.upload(&pw_neg).unwrap();
        g.bce_with_logits_with_opts_forward(
            &dx,
            &dt,
            BceOpts {
                pos_weight: Some(&dpw),
                reduction: LossReduction::Mean,
                ..BceOpts::default()
            },
        )
        .unwrap()
    });

    // KL divergence negative target -> OutOfRange.
    let lp_ok = Tensor::from_f32(&[-0.693, -0.693], &[2], &b).unwrap();
    let kl_neg = Tensor::from_f32(&[0.5, -0.1], &[2], &b).unwrap();
    assert!(matches!(
        cpu.kl_div_forward(&lp_ok, &kl_neg),
        Err(OjasError::OutOfRange { .. })
    ));
    assert_oor("kl_div_forward", &|g| {
        let dlp = g.upload(&lp_ok).unwrap();
        let dt = g.upload(&kl_neg).unwrap();
        g.kl_div_forward(&dlp, &dt).unwrap()
    });
    assert_oor("kl_div_backward", &|g| {
        let dlp = g.upload(&lp_ok).unwrap();
        let dt = g.upload(&kl_neg).unwrap();
        g.kl_div_backward(&dlp, &dt).unwrap()
    });

    // --- NonFinite preserved on singularities, NaN/Inf, and all-masked Mean ---
    let p_zero = Tensor::from_f32(&[0.0, 0.5], &[2], &b).unwrap();
    let p_nan = Tensor::from_f32(&[f32::NAN, 0.5], &[2], &b).unwrap();
    let p_neg_inf = Tensor::from_f32(&[f32::NEG_INFINITY, 0.5], &[2], &b).unwrap();
    let mask_all_zero = Tensor::from_f32(&[0.0, 0.0], &[2], &b).unwrap();

    assert_nf("bce_loss_forward", &|g| {
        let dp = g.upload(&p_zero).unwrap();
        let dt = g.upload(&t_ok).unwrap();
        g.bce_loss_forward(&dp, &dt).unwrap()
    });
    assert_nf("bce_loss_backward", &|g| {
        let dp = g.upload(&p_zero).unwrap();
        let dt = g.upload(&t_ok).unwrap();
        g.bce_loss_backward(&dp, &dt).unwrap()
    });
    assert_nf("bce_loss_forward", &|g| {
        let dp = g.upload(&p_nan).unwrap();
        let dt = g.upload(&t_ok).unwrap();
        g.bce_loss_forward(&dp, &dt).unwrap()
    });
    assert_nf("kl_div_forward", &|g| {
        let dlp = g.upload(&lp_ok).unwrap();
        let dt = g.upload(&p_neg_inf).unwrap();
        g.kl_div_forward(&dlp, &dt).unwrap()
    });
    assert_nf("bce_with_logits_with_opts_forward", &|g| {
        let dx = g.upload(&p_ok).unwrap();
        let dt = g.upload(&t_ok).unwrap();
        let dm = g.upload(&mask_all_zero).unwrap();
        g.bce_with_logits_with_opts_forward(
            &dx,
            &dt,
            BceOpts {
                mask: Some(&dm),
                reduction: LossReduction::Mean,
                ..BceOpts::default()
            },
        )
        .unwrap()
    });

    // --- Precedence: within same op NonFinite beats OutOfRange ---
    let p_both = Tensor::from_f32(&[1.5, f32::NAN], &[2], &b).unwrap();
    assert_nf("bce_loss_forward", &|g| {
        let dp = g.upload(&p_both).unwrap();
        let dt = g.upload(&t_ok).unwrap();
        g.bce_loss_forward(&dp, &dt).unwrap()
    });

    // --- Precedence: across ops, earlier OutOfRange beats later NonFinite ---
    {
        let g = fresh_wgpu();
        let dp = g.upload(&p_oor).unwrap();
        let dt = g.upload(&t_ok).unwrap();
        let dlp = g.upload(&lp_ok).unwrap();
        let dnan = g.upload(&p_nan).unwrap();
        let _first = g.bce_loss_forward(&dp, &dt).unwrap();
        let _second = g.kl_div_forward(&dlp, &dnan).unwrap();
        match g.sync() {
            Err(OjasError::OutOfRange { op, .. }) => {
                assert_eq!(op, "bce_loss_forward");
            }
            other => panic!("expected first op OutOfRange, got {other:?}"),
        }
    }
}
