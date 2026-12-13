//! Parity, transactional safety, and budget tests for the fused wgpu hot-path
//! overrides: `scan_f32_grads`, `adamw_step_scaled`, `adamw_step_batch`,
//! `dequant_affine_bf16`, `linear_q_forward`, and `linear_q_backward_input`.

use ojas_core::{
    quantize_affine, scan_f32_grads_by_lend, AdamWBatchEntry, AdamWConfig, AffineSpec, BackendCore,
    BackendFloat, BackendModule, Budget, DType, OjasError, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_wgpu::WgpuBackend;

fn gpu() -> WgpuBackend {
    WgpuBackend::open(Budget::new(256 * 1024 * 1024)).expect("open wgpu backend")
}

#[test]
fn scan_f32_grads_matches_by_lend_on_wgpu() {
    let g = gpu();
    let b = Budget::new(32 * 1024 * 1024);

    // Multiple tensors including multi-chunk (> 4096 elems), negative values, zeros, and non-finite.
    let v0: Vec<f32> = (0..5000)
        .map(|i| ((i as f32) * 0.013).sin() * 3.5)
        .collect();
    let v1: Vec<f32> = vec![-0.0, 0.0, 1.5e-5, -42.25, 19.75];
    let v2: Vec<f32> = vec![1.0e25, -2.0e25]; // Squares overflow f32, must stay finite in f64.

    let t0 = g
        .upload(&Tensor::from_f32(&v0, &[5000], &b).unwrap())
        .unwrap();
    let t1 = g.upload(&Tensor::from_f32(&v1, &[5], &b).unwrap()).unwrap();
    let t2 = g.upload(&Tensor::from_f32(&v2, &[2], &b).unwrap()).unwrap();

    for want_norm in [false, true] {
        let gpu_sum = g.scan_f32_grads(&[&t0, &t1, &t2], want_norm).unwrap();
        let ref_sum = scan_f32_grads_by_lend(&g, &[&t0, &t1, &t2], want_norm).unwrap();
        assert_eq!(gpu_sum.len(), ref_sum.len());
        for (idx, (gs, rs)) in gpu_sum.iter().zip(&ref_sum).enumerate() {
            assert_eq!(gs.non_finite, rs.non_finite, "tensor {idx} non_finite");
            assert_eq!(
                gs.max_abs.to_bits(),
                rs.max_abs.to_bits(),
                "tensor {idx} max_abs bits"
            );
            if want_norm {
                let gsq = gs.sq_norm.unwrap();
                let rsq = rs.sq_norm.unwrap();
                let rel = (gsq - rsq).abs() / rsq.abs().max(1e-30);
                assert!(
                    rel < 1e-5,
                    "tensor {idx} sq_norm rel err {rel}: gpu={gsq} ref={rsq}"
                );
                let grun = gs.running_sq.unwrap();
                let rrun = rs.running_sq.unwrap();
                let rel_r = (grun - rrun).abs() / rrun.abs().max(1e-30);
                assert!(rel_r < 1e-5, "tensor {idx} running_sq rel err {rel_r}");
            } else {
                assert_eq!(gs.sq_norm, None);
                assert_eq!(gs.running_sq, None);
            }
        }
    }

    // Non-finite (Inf and NaN) detection matches bit-for-bit.
    let t_inf = g
        .upload(&Tensor::from_f32(&[1.0, f32::NEG_INFINITY, 2.0], &[3], &b).unwrap())
        .unwrap();
    let t_nan = g
        .upload(&Tensor::from_f32(&[1.0, f32::NAN, 2.0], &[3], &b).unwrap())
        .unwrap();
    let nf = g.scan_f32_grads(&[&t_inf, &t_nan], true).unwrap();
    assert!(nf[0].non_finite);
    assert!(nf[0].sq_norm.unwrap().is_infinite());
    assert!(nf[1].non_finite);
    assert!(nf[1].sq_norm.unwrap().is_nan());
}

#[test]
fn adamw_step_scaled_and_batch_parity_and_transactional_on_wgpu() {
    let g = gpu();
    let cpu = CpuBackend::new(Budget::new(32 * 1024 * 1024));
    let b = Budget::new(32 * 1024 * 1024);

    let cfg0 = AdamWConfig::nanolab(1e-2, 0.05);
    let cfg1 = AdamWConfig::nanolab(5e-3, 0.0);
    let grad_scale = 0.375f32;

    let p0_init: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.1).collect();
    let g0_init: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.3).cos()).collect();
    let p1_init: Vec<f32> = (0..32).map(|i| (i as f32) * 0.05 - 0.5).collect();
    let g1_init: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.7).sin()).collect();

    // 1. adamw_step_scaled parity + grad unmodified.
    let mut cp = Tensor::from_f32(&p0_init, &[8, 8], &b).unwrap();
    let cg = Tensor::from_f32(&g0_init, &[8, 8], &b).unwrap();
    let mut cm1 = Tensor::zeros(&[8, 8], DType::F32, &b).unwrap();
    let mut cm2 = Tensor::zeros(&[8, 8], DType::F32, &b).unwrap();
    cpu.adamw_step_scaled(&mut cp, &cg, &mut cm1, &mut cm2, 1, cfg0, grad_scale)
        .unwrap();

    let mut gp = g
        .upload(&Tensor::from_f32(&p0_init, &[8, 8], &b).unwrap())
        .unwrap();
    let gg = g
        .upload(&Tensor::from_f32(&g0_init, &[8, 8], &b).unwrap())
        .unwrap();
    let mut gm1 = g
        .upload(&Tensor::zeros(&[8, 8], DType::F32, &b).unwrap())
        .unwrap();
    let mut gm2 = g
        .upload(&Tensor::zeros(&[8, 8], DType::F32, &b).unwrap())
        .unwrap();
    g.adamw_step_scaled(&mut gp, &gg, &mut gm1, &mut gm2, 1, cfg0, grad_scale)
        .unwrap();
    g.sync().unwrap();

    // grad must be bit-for-bit unmodified
    assert_eq!(g.download(&gg).unwrap().to_f32_vec().unwrap(), g0_init);
    for (a, c) in g
        .download(&gp)
        .unwrap()
        .to_f32_vec()
        .unwrap()
        .iter()
        .zip(cp.to_f32_vec().unwrap())
    {
        assert!(
            (a - c).abs() < 1e-5,
            "scaled param mismatch: gpu={a} cpu={c}"
        );
    }

    // 2. adamw_step_batch parity with mixed configs & fused grad_scale.
    let mut cp0 = Tensor::from_f32(&p0_init, &[8, 8], &b).unwrap();
    let mut cm1_0 = Tensor::zeros(&[8, 8], DType::F32, &b).unwrap();
    let mut cm2_0 = Tensor::zeros(&[8, 8], DType::F32, &b).unwrap();
    let mut cp1 = Tensor::from_f32(&p1_init, &[4, 8], &b).unwrap();
    let cg1 = Tensor::from_f32(&g1_init, &[4, 8], &b).unwrap();
    let mut cm1_1 = Tensor::zeros(&[4, 8], DType::F32, &b).unwrap();
    let mut cm2_1 = Tensor::zeros(&[4, 8], DType::F32, &b).unwrap();
    cpu.adamw_step_scaled(&mut cp0, &cg, &mut cm1_0, &mut cm2_0, 2, cfg0, grad_scale)
        .unwrap();
    cpu.adamw_step_scaled(&mut cp1, &cg1, &mut cm1_1, &mut cm2_1, 2, cfg1, grad_scale)
        .unwrap();

    let mut gp0 = g
        .upload(&Tensor::from_f32(&p0_init, &[8, 8], &b).unwrap())
        .unwrap();
    let gg0 = g
        .upload(&Tensor::from_f32(&g0_init, &[8, 8], &b).unwrap())
        .unwrap();
    let mut gm1_0 = g
        .upload(&Tensor::zeros(&[8, 8], DType::F32, &b).unwrap())
        .unwrap();
    let mut gm2_0 = g
        .upload(&Tensor::zeros(&[8, 8], DType::F32, &b).unwrap())
        .unwrap();
    let mut gp1 = g
        .upload(&Tensor::from_f32(&p1_init, &[4, 8], &b).unwrap())
        .unwrap();
    let gg1 = g
        .upload(&Tensor::from_f32(&g1_init, &[4, 8], &b).unwrap())
        .unwrap();
    let mut gm1_1 = g
        .upload(&Tensor::zeros(&[4, 8], DType::F32, &b).unwrap())
        .unwrap();
    let mut gm2_1 = g
        .upload(&Tensor::zeros(&[4, 8], DType::F32, &b).unwrap())
        .unwrap();
    {
        let mut entries = [
            AdamWBatchEntry {
                param: &mut gp0,
                grad: &gg0,
                moment1: &mut gm1_0,
                moment2: &mut gm2_0,
                config: cfg0,
            },
            AdamWBatchEntry {
                param: &mut gp1,
                grad: &gg1,
                moment1: &mut gm1_1,
                moment2: &mut gm2_1,
                config: cfg1,
            },
        ];
        g.adamw_step_batch(&mut entries, 2, grad_scale).unwrap();
    }
    g.sync().unwrap();

    for (a, c) in g
        .download(&gp0)
        .unwrap()
        .to_f32_vec()
        .unwrap()
        .iter()
        .zip(cp0.to_f32_vec().unwrap())
    {
        assert!((a - c).abs() < 1e-5, "batch p0 mismatch: gpu={a} cpu={c}");
    }
    for (a, c) in g
        .download(&gp1)
        .unwrap()
        .to_f32_vec()
        .unwrap()
        .iter()
        .zip(cp1.to_f32_vec().unwrap())
    {
        assert!((a - c).abs() < 1e-5, "batch p1 mismatch: gpu={a} cpu={c}");
    }

    // 3. Transactional fault: NaN in second batch entry leaves BOTH entries untouched!
    let mut bad_g1 = g1_init.clone();
    bad_g1[7] = f32::NAN;
    let gg1_bad = g
        .upload(&Tensor::from_f32(&bad_g1, &[4, 8], &b).unwrap())
        .unwrap();
    let p0_before = g.download(&gp0).unwrap().to_f32_vec().unwrap();
    let p1_before = g.download(&gp1).unwrap().to_f32_vec().unwrap();
    {
        let mut entries = [
            AdamWBatchEntry {
                param: &mut gp0,
                grad: &gg0,
                moment1: &mut gm1_0,
                moment2: &mut gm2_0,
                config: cfg0,
            },
            AdamWBatchEntry {
                param: &mut gp1,
                grad: &gg1_bad,
                moment1: &mut gm1_1,
                moment2: &mut gm2_1,
                config: cfg1,
            },
        ];
        g.adamw_step_batch(&mut entries, 3, grad_scale).unwrap();
    }
    assert!(matches!(g.sync(), Err(OjasError::NonFinite { .. })));
    assert_eq!(g.download(&gp0).unwrap().to_f32_vec().unwrap(), p0_before);
    assert_eq!(g.download(&gp1).unwrap().to_f32_vec().unwrap(), p1_before);
}

#[test]
fn dequant_and_linear_q_parity_and_bounded_scratch_on_wgpu() {
    let cpu = CpuBackend::new(Budget::new(64 * 1024 * 1024));
    let b = Budget::new(64 * 1024 * 1024);

    // Use a larger weight matrix [128, 128] so full bf16 weight = 32768 bytes,
    // while fused linear_q_forward allocates only the output [8, 128] f32 = 4096 bytes.
    let (m, n, k) = (8usize, 128usize, 128usize);
    let w_data: Vec<u16> = (0..n * k)
        .map(|i| ojas_core::f32_to_bf16((((i * 17 + 3) % 97) as f32 - 48.0) * 0.02))
        .collect();
    let x_data: Vec<f32> = (0..m * k)
        .map(|i| (((i * 13 + 7) % 53) as f32 - 26.0) * 0.05)
        .collect();
    let dy_data: Vec<f32> = (0..m * n)
        .map(|i| (((i * 11 + 5) % 41) as f32 - 20.0) * 0.04)
        .collect();

    let w_tensor = Tensor::from_bf16_bits(&w_data, &[n, k], &b).unwrap();
    for spec in [AffineSpec::q4(), AffineSpec::q8()] {
        let q = quantize_affine(&w_tensor, spec, &b).unwrap();
        let x_cpu = Tensor::from_f32(&x_data, &[m, k], &b).unwrap();
        let dy_cpu = Tensor::from_f32(&dy_data, &[m, n], &b).unwrap();

        let w_cpu = cpu
            .dequant_affine_bf16(q.packed(), q.scales(), q.biases(), spec)
            .unwrap();
        let y_cpu = cpu
            .linear_q_forward(&x_cpu, q.packed(), q.scales(), q.biases(), spec)
            .unwrap();
        let dx_cpu = cpu
            .linear_q_backward_input(&x_cpu, q.packed(), q.scales(), q.biases(), spec, &dy_cpu)
            .unwrap();

        let g = gpu();
        assert!(!g.native_bf16_compute());
        let packed_g = g.upload(q.packed()).unwrap();
        let scales_g = g.upload(q.scales()).unwrap();
        let biases_g = g.upload(q.biases()).unwrap();
        let x_g = g.upload(&x_cpu).unwrap();
        let dy_g = g.upload(&dy_cpu).unwrap();

        // 1. Standalone dequant_affine_bf16 bit-exact parity.
        let w_g = g
            .dequant_affine_bf16(&packed_g, &scales_g, &biases_g, spec)
            .unwrap();
        g.sync().unwrap();
        assert_eq!(
            g.download(&w_g).unwrap().bf16_slice().unwrap(),
            w_cpu.bf16_slice().unwrap(),
            "dequant_affine_bf16 bit mismatch for {spec:?}"
        );
        drop(w_g);

        // 2. Fused linear_q_forward parity + peak budget check (no full [n, k] bf16 allocation).
        let live_before_fwd = g.budget().live_bytes().unwrap();
        g.budget().reset_peak();
        let y_g = g
            .linear_q_forward(&x_g, &packed_g, &scales_g, &biases_g, spec)
            .unwrap();
        g.sync().unwrap();
        let peak_fwd = g.budget().peak_bytes() - live_before_fwd;
        let full_weight_bytes = (n * k * 2) as u64;
        assert!(
            peak_fwd < full_weight_bytes,
            "linear_q_forward peak delta {peak_fwd} bytes >= full weight {full_weight_bytes}"
        );
        for (a, c) in g
            .download(&y_g)
            .unwrap()
            .to_f32_vec()
            .unwrap()
            .iter()
            .zip(y_cpu.to_f32_vec().unwrap())
        {
            assert!(
                (a - c).abs() < 1e-3,
                "linear_q_forward mismatch ({spec:?}): gpu={a} cpu={c}"
            );
        }

        // 3. Fused linear_q_backward_input parity + peak budget check.
        let live_before_bwd = g.budget().live_bytes().unwrap();
        g.budget().reset_peak();
        let dx_g = g
            .linear_q_backward_input(&x_g, &packed_g, &scales_g, &biases_g, spec, &dy_g)
            .unwrap();
        g.sync().unwrap();
        let peak_bwd = g.budget().peak_bytes() - live_before_bwd;
        assert!(
            peak_bwd < full_weight_bytes,
            "linear_q_backward_input peak delta {peak_bwd} bytes >= full weight {full_weight_bytes}"
        );
        for (a, c) in g
            .download(&dx_g)
            .unwrap()
            .to_f32_vec()
            .unwrap()
            .iter()
            .zip(dx_cpu.to_f32_vec().unwrap())
        {
            assert!(
                (a - c).abs() < 1e-3,
                "linear_q_backward_input mismatch ({spec:?}): gpu={a} cpu={c}"
            );
        }

        // 4. Non-finite scale triggers deferred OjasError::NonFinite.
        let bad_scales = g
            .upload(
                &Tensor::from_bf16_bits(&vec![0x7FC0u16; n * (k / 64)], &[n, k / 64], &b).unwrap(),
            )
            .unwrap();
        let _ = g
            .linear_q_forward(&x_g, &packed_g, &bad_scales, &biases_g, spec)
            .unwrap();
        assert!(matches!(
            g.sync(),
            Err(OjasError::NonFinite {
                op: "linear_q_forward"
            })
        ));
    }
}
