//! End-to-end numerical parity and model training tests for the 20 codegen ops on `WgpuBackend`.

use ojas_core::{
    mix_seed_stream, AdamWConfig, BackendCore, BackendFloat, BackendModule, Budget, Conv2dParams,
    OjasError, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_kernelgen::generated_host;
use ojas_nn::{
    AdamW, BatchNorm2d, Conv2d, Flatten, Gelu, GroupNorm, LayerNorm, Linear, LrSchedule,
    ParamStore, Relu, RmsNorm, Sequential, Silu, Trainer, TrainerConfig,
};
use ojas_wgpu::WgpuBackend;

fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "{label}[{i}]: got {a}, want {b} (diff {}, tol {tol})",
            (a - b).abs()
        );
    }
}

#[test]
fn wgpu_generated_math_ops_match_host_mirrors_and_multi_chunk_losses() {
    let b = Budget::new(64 * 1024 * 1024);
    let gpu = WgpuBackend::open(b.clone()).expect("wgpu adapter");
    let cpu = CpuBackend::new(b.clone());

    // Use > 4096 elements to exercise multi-chunk reduction in regression losses and dropout RNG.
    let n = 5000usize;
    let pred_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.013).sin() * 2.0).collect();
    let target_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.017).cos() * 1.5).collect();
    let pred_h = Tensor::from_f32(&pred_data, &[50, 100], &b).unwrap();
    let target_h = Tensor::from_f32(&target_data, &[50, 100], &b).unwrap();
    let pred_d = gpu.upload(&pred_h).unwrap();
    let target_d = gpu.upload(&target_h).unwrap();

    // Bit-exact dropout mask across 5000 elements (tests dual-u32 SplitMix64 emulation in WGSL!).
    let (p, seed, stream) = (0.35f32, 0x1234_5678_9abc_def0u64, 99u64);
    let (g_out, g_mask) = gpu.dropout_forward(&pred_d, p, seed, stream).unwrap();
    let (c_out, c_mask) = cpu.dropout_forward(&pred_h, p, seed, stream).unwrap();
    let g_mask_v = gpu.download(&g_mask).unwrap().to_f32_vec().unwrap();
    let c_mask_v = c_mask.to_f32_vec().unwrap();
    assert_eq!(
        g_mask_v, c_mask_v,
        "WGSL SplitMix64 dropout mask must be bit-exact with CPU"
    );
    assert_close(
        "dropout_fwd_5000",
        &gpu.download(&g_out).unwrap().to_f32_vec().unwrap(),
        &c_out.to_f32_vec().unwrap(),
        1e-5,
    );

    // Multi-chunk MSE, L1, Huber forward + backward vs CPU and generated_host.
    let (h_mse, fault) = generated_host::host_mse_loss_fwd(&pred_data, &target_data);
    assert!(!fault);
    let g_mse = gpu
        .download(&gpu.mse_loss_forward(&pred_d, &target_d).unwrap())
        .unwrap()
        .to_f32_vec()
        .unwrap();
    let c_mse = cpu
        .mse_loss_forward(&pred_h, &target_h)
        .unwrap()
        .to_f32_vec()
        .unwrap();
    assert_close("mse_5000_cpu", &g_mse, &c_mse, 1e-4);
    assert_close("mse_5000_host", &g_mse, &[h_mse], 1e-4);

    let g_l1 = gpu
        .download(&gpu.l1_loss_forward(&pred_d, &target_d).unwrap())
        .unwrap()
        .to_f32_vec()
        .unwrap();
    let c_l1 = cpu
        .l1_loss_forward(&pred_h, &target_h)
        .unwrap()
        .to_f32_vec()
        .unwrap();
    assert_close("l1_5000_cpu", &g_l1, &c_l1, 1e-4);

    let g_hub = gpu
        .download(&gpu.huber_loss_forward(&pred_d, &target_d, 0.75).unwrap())
        .unwrap()
        .to_f32_vec()
        .unwrap();
    let c_hub = cpu
        .huber_loss_forward(&pred_h, &target_h, 0.75)
        .unwrap()
        .to_f32_vec()
        .unwrap();
    assert_close("huber_5000_cpu", &g_hub, &c_hub, 1e-4);

    // Non-finite fault on division by zero.
    let zero_h = Tensor::from_f32(&[1.0, 0.0, 2.0, 3.0], &[4], &b).unwrap();
    let num_h = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], &b).unwrap();
    let zero_d = gpu.upload(&zero_h).unwrap();
    let num_d = gpu.upload(&num_h).unwrap();
    let bad = gpu.div_forward(&num_d, &zero_d).unwrap();
    let err = gpu
        .download(&bad)
        .expect_err("div by zero must raise NonFinite");
    assert!(
        matches!(err, OjasError::NonFinite { op: "div_forward" }),
        "unexpected error: {err:?}"
    );

    // Silence unused import if only used for verification.
    let _ = mix_seed_stream(seed, stream);
}

#[test]
fn regression_mlp_converges_on_wgpu_backend() {
    const BATCH: usize = 32;
    const IN_DIM: usize = 6;
    const OUT_DIM: usize = 2;
    let budget = Budget::new(64 * 1024 * 1024);
    let backend = WgpuBackend::open(budget.clone()).expect("wgpu adapter");
    let mut store = ParamStore::new();

    let model = Sequential::<WgpuBackend>::new()
        .push(Linear::new("fc1", IN_DIM, 32, true, 10, &budget, &mut store).unwrap())
        .push(LayerNorm::new("ln1", 32, 1e-5, &budget, &mut store).unwrap())
        .push(Gelu)
        .push(Linear::new("fc2", 32, 16, true, 11, &budget, &mut store).unwrap())
        .push(RmsNorm::new("rms2", 16, 1e-5, &budget, &mut store).unwrap())
        .push(Silu)
        .push(Linear::new("out", 16, OUT_DIM, true, 12, &budget, &mut store).unwrap());

    // Upload model parameters to WgpuBackend.
    store.to_device(&backend).unwrap();

    let x_host = Tensor::randn_seeded(&[BATCH, IN_DIM], 123, 0, &budget).unwrap();
    let x_vals = x_host.to_f32_vec().unwrap();
    let mut y_vals = Vec::with_capacity(BATCH * OUT_DIM);
    for row in x_vals.as_chunks::<IN_DIM>().0 {
        y_vals.push(0.5 * row[0] - 0.3 * row[1] + 0.2 * row[2] * row[2]);
        y_vals.push(-0.4 * row[3] + 0.6 * row[4] - 0.1 * row[5]);
    }
    let y_host = Tensor::from_f32(&y_vals, &[BATCH, OUT_DIM], &budget).unwrap();
    let x = backend.upload(&x_host).unwrap();
    let y = backend.upload(&y_host).unwrap();

    let opt = AdamW::new(
        &backend,
        store.trainable(),
        AdamWConfig::nanolab(5e-2, 1e-4),
        &budget,
    )
    .unwrap();
    let cfg = TrainerConfig {
        grad_accum_steps: 1,
        max_grad_norm: Some(5.0),
        lr_schedule: LrSchedule::LinearWarmupCosine {
            base_lr: 5e-2,
            min_lr: 5e-3,
            warmup_steps: 5,
            total_steps: 40,
        },
    };
    let mut trainer = Trainer::new(backend, opt, cfg).unwrap();

    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;
    for step in 0..40 {
        let report = trainer
            .step(&[(&x, &y)], |tape, (bx, by)| {
                let x_var = tape.frozen_leaf((*bx).clone())?;
                let y_var = tape.frozen_leaf((*by).clone())?;
                let pred = model.forward_tape(tape, x_var)?;
                tape.mse_loss(pred, y_var)
            })
            .unwrap();
        if step == 0 {
            first_loss = report.loss;
        }
        last_loss = report.loss;
    }

    assert!(
        last_loss < first_loss * 0.3,
        "expected WgpuBackend regression_mlp MSE to drop: start={first_loss:.4}, end={last_loss:.4}"
    );
}

#[test]
fn image_classifier_converges_on_wgpu_backend() {
    const NUM_CLASSES: usize = 300;
    const BATCH: usize = 8;
    let b = Budget::new(128 * 1024 * 1024);
    let backend = WgpuBackend::open(b.clone()).expect("wgpu adapter");
    let mut s = ParamStore::new();

    let cp = Conv2dParams {
        stride: [2, 2],
        padding: [1, 1],
        dilation: [1, 1],
        groups: 1,
    };
    let c1 = Conv2d::new("conv1", 3, 8, [3, 3], cp, true, 1, &b, &mut s).unwrap();
    let bn1 = BatchNorm2d::new("bn1", 8, 0.1, 1e-5, &b, &mut s).unwrap();
    let c2 = Conv2d::new("conv2", 8, 16, [3, 3], cp, true, 2, &b, &mut s).unwrap();
    let gn2 = GroupNorm::new("gn2", 4, 16, 1e-5, &b, &mut s).unwrap();
    let fc1 = Linear::new("fc1", 16 * 2 * 2, 64, true, 3, &b, &mut s).unwrap();
    let head = Linear::new("head", 64, NUM_CLASSES, true, 4, &b, &mut s).unwrap();

    s.to_device(&backend).unwrap();

    let model = Sequential::<WgpuBackend>::new()
        .push(c1)
        .push(bn1)
        .push(Relu)
        .push(c2)
        .push(gn2)
        .push(Relu)
        .push(Flatten { start_dim: 1 })
        .push(fc1)
        .push(Relu)
        .push(head);

    let images = backend
        .upload(&Tensor::randn_seeded(&[BATCH, 3, 8, 8], 42, 0, &b).unwrap())
        .unwrap();
    let targets = backend
        .upload(&Tensor::from_u32(&[0, 37, 99, 145, 201, 256, 277, 299], &[BATCH], &b).unwrap())
        .unwrap();

    let opt = AdamW::new(&backend, s.trainable(), AdamWConfig::nanolab(5e-2, 0.0), &b).unwrap();
    let cfg = TrainerConfig {
        grad_accum_steps: 1,
        max_grad_norm: Some(5.0),
        lr_schedule: LrSchedule::Constant(5e-2),
    };
    let mut trainer = Trainer::new(backend, opt, cfg).unwrap();

    let (mut first_loss, mut last_loss) = (0.0f32, 0.0f32);
    for step in 0..20 {
        let report = trainer
            .step(&[(&images, &targets)], |tape, (x, y)| {
                let x_var = tape.frozen_leaf((*x).clone())?;
                let logits = model.forward_tape(tape, x_var)?;
                tape.cross_entropy(logits, (*y).clone(), None)
            })
            .unwrap();
        if step == 0 {
            first_loss = report.loss;
        }
        last_loss = report.loss;
    }

    assert!(
        last_loss < first_loss * 0.5,
        "expected WgpuBackend image_classifier loss to drop: start={first_loss:.4}, end={last_loss:.4}"
    );
}

fn ulp_distance(a: f32, b: f32) -> u32 {
    if a == 0.0 && b == 0.0 {
        return 0;
    }
    let to_ordered = |x: f32| -> i64 {
        let bits = x.to_bits() as i32;
        if bits < 0 {
            i64::from(i32::MIN) - i64::from(bits)
        } else {
            i64::from(bits)
        }
    };
    (to_ordered(a) - to_ordered(b)).unsigned_abs() as u32
}

#[test]
fn wgpu_wide_float_backward_witnesses_match_cpu_within_two_ulp() {
    let b = Budget::new(16 * 1024 * 1024);
    let gpu = WgpuBackend::open(b.clone()).expect("wgpu adapter");
    let cpu = CpuBackend::new(b.clone());

    // div_backward witnesses (b^2 overflow, b^2 underflow, -g*a overflow, double overflow).
    let div_a = [1.0e38f32, 1.0e-30, 1.0e25, 1.0e38];
    let div_b = [1.0e20f32, 1.0e-20, 1.0e15, 1.0e20];
    let div_g = [1.0f32, 1.0e-10, 1.0e20, 1.0e10];
    let ta = Tensor::from_f32(&div_a, &[4], &b).unwrap();
    let tb = Tensor::from_f32(&div_b, &[4], &b).unwrap();
    let tg = Tensor::from_f32(&div_g, &[4], &b).unwrap();
    let (cga, cgb) = cpu.div_backward(&ta, &tb, &tg).unwrap();
    let (da, db, dg) = (
        gpu.upload(&ta).unwrap(),
        gpu.upload(&tb).unwrap(),
        gpu.upload(&tg).unwrap(),
    );
    let (gga, ggb) = gpu.div_backward(&da, &db, &dg).unwrap();
    let gga_v = gpu.download(&gga).unwrap().to_f32_vec().unwrap();
    let ggb_v = gpu.download(&ggb).unwrap().to_f32_vec().unwrap();
    for (i, (&got, &want)) in gga_v.iter().zip(&cga.to_f32_vec().unwrap()).enumerate() {
        assert!(got.is_finite() && want.is_finite());
        assert!(
            ulp_distance(got, want) <= 2,
            "wgpu div_bwd ga[{i}]: got {got:e}, want {want:e} (ulp={})",
            ulp_distance(got, want)
        );
    }
    for (i, (&got, &want)) in ggb_v.iter().zip(&cgb.to_f32_vec().unwrap()).enumerate() {
        assert!(got.is_finite() && want.is_finite());
        assert!(
            ulp_distance(got, want) <= 2,
            "wgpu div_bwd gb[{i}]: got {got:e}, want {want:e} (ulp={})",
            ulp_distance(got, want)
        );
    }

    // sqrt_backward witness (2*y overflow -> silent 0 in f32).
    let sy = Tensor::from_f32(&[2.0e38, 2.0e38, f32::MAX], &[3], &b).unwrap();
    let sg = Tensor::from_f32(&[1.0e38, 1.0, f32::MAX], &[3], &b).unwrap();
    let cs = cpu.sqrt_backward(&sy, &sg).unwrap().to_f32_vec().unwrap();
    let gs = gpu
        .download(
            &gpu.sqrt_backward(&gpu.upload(&sy).unwrap(), &gpu.upload(&sg).unwrap())
                .unwrap(),
        )
        .unwrap()
        .to_f32_vec()
        .unwrap();
    // sqrt_bwd[1] = 1 / (2 * 2e38) = 2.5e-39 is subnormal. It used to be held
    // to the CPU's subnormal within 2 ulp; that expectation is retired. Since
    // 3b08bd44 the WGSL emitter flushes subnormal f32 results explicitly, as
    // WgpuBackend's declared SubnormalMode::FlushToZero requires, so the
    // device returns the zero of the same sign. The second assertion keeps
    // the check non-vacuous: the CPU value really is subnormal, so the test
    // fails if a subnormal ever survives on the device again.
    let (got, want) = (gs[1], cs[1]);
    assert!(
        want != 0.0 && want.is_subnormal(),
        "sqrt_bwd[1] witness: the CPU value {want:e} must be subnormal"
    );
    assert!(
        got == 0.0 && got.is_sign_negative() == want.is_sign_negative(),
        "wgpu sqrt_bwd[1]: got {got:e} (0x{:08x}), want the flushed zero of {want:e}",
        got.to_bits()
    );
    assert_ne!(
        got.to_bits(),
        want.to_bits(),
        "wgpu sqrt_bwd[1]: the subnormal {want:e} survived the FTZ flush"
    );
    for (i, (&got, &want)) in gs.iter().zip(&cs).enumerate() {
        if i == 1 {
            continue;
        }
        assert!(got.is_finite() && want.is_finite());
        assert!(
            ulp_distance(got, want) <= 2,
            "wgpu sqrt_bwd[{i}]: got {got:e}, want {want:e} (ulp={})",
            ulp_distance(got, want)
        );
    }

    // pow_backward witnesses (e=2 with 2*x overflow; general e=4 with g*e overflow).
    for &(x, g, e) in &[
        (2.0e38f32, 0.25f32, 2.0f32),
        (f32::MAX, 0.0f32, 2.0f32),
        (0.5f32, 1.0e38f32, 4.0f32),
    ] {
        let tx = Tensor::from_f32(&[x], &[1], &b).unwrap();
        let tg = Tensor::from_f32(&[g], &[1], &b).unwrap();
        let want = cpu.pow_backward(&tx, &tg, e).unwrap().to_f32_vec().unwrap()[0];
        let got = gpu
            .download(
                &gpu.pow_backward(&gpu.upload(&tx).unwrap(), &gpu.upload(&tg).unwrap(), e)
                    .unwrap(),
            )
            .unwrap()
            .to_f32_vec()
            .unwrap()[0];
        assert!(got.is_finite() && want.is_finite());
        assert!(
            ulp_distance(got, want) <= 2,
            "wgpu pow_bwd({x:e}, {g:e}, {e}): got {got:e}, want {want:e} (ulp={})",
            ulp_distance(got, want)
        );
    }

    // True overflow must still raise NonFinite on WgpuBackend.
    let ox = gpu
        .upload(&Tensor::from_f32(&[1.0e30], &[1], &b).unwrap())
        .unwrap();
    let og = gpu
        .upload(&Tensor::from_f32(&[1.0e20], &[1], &b).unwrap())
        .unwrap();
    let bad = gpu.pow_backward(&ox, &og, 2.0).unwrap();
    let err = gpu
        .download(&bad)
        .expect_err("true overflow in pow_backward must raise NonFinite");
    assert!(
        matches!(err, OjasError::NonFinite { op: "pow_backward" }),
        "unexpected error: {err:?}"
    );
}
