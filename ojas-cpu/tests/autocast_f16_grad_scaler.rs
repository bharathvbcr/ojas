//! Integration tests for `AutocastMode::F16`, IEEE 754 binary16 rounding helpers,
//! and `GradScaler` dynamic loss scaling.

use ojas_core::{
    f16_to_f32, f32_to_f16, round_f32_to_f16, Autocast, AutocastMode, BackendCore, BackendModule,
    BackendOptim, Budget, GradScaler, GradScalerConfig, Numerics, SgdConfig, Tensor,
};
use ojas_cpu::CpuBackend;

fn cpu() -> CpuBackend {
    CpuBackend::with_threads(Budget::new(32 << 20), 1)
        .unwrap()
        .with_numerics(Numerics::Exact)
}

#[test]
fn f16_rounding_helpers_handle_normals_subnormals_and_overflow() {
    // Exact powers of two survive untouched
    for v in [0.0f32, -0.0, 1.0, -2.0, 0.5, 65504.0, -65504.0] {
        assert_eq!(round_f32_to_f16(v).to_bits(), v.to_bits(), "v={v}");
    }
    // 1.0 + 2^-12 rounds to nearest-even 1.0 in f16 (f16 has 10 mantissa bits)
    assert_eq!(round_f32_to_f16(1.0 + 1.0 / 4096.0), 1.0);
    // Overflow past 65504 -> +inf
    assert!(round_f32_to_f16(100_000.0).is_infinite());
    assert!(round_f32_to_f16(-100_000.0).is_infinite());
    // NaN stays NaN
    assert!(round_f32_to_f16(f32::NAN).is_nan());
    // Roundtrip f32 -> f16 bits -> f32
    let bits = f32_to_f16(1.5);
    assert_eq!(f16_to_f32(bits), 1.5);
}

#[test]
fn autocast_f16_region_rounds_linear_outputs_to_f16_precision() {
    let ac = Autocast::new(cpu());
    assert_eq!(ac.autocast_mode().unwrap(), AutocastMode::Off);

    let x = Tensor::from_f32(
        &[0.1234567, -0.9876543, 0.3333333, 0.7777777],
        &[1, 4],
        ac.budget(),
    )
    .unwrap();
    let w = Tensor::from_f32(
        &[0.3141592, 0.2718281, -0.1414213, 0.173205],
        &[1, 4],
        ac.budget(),
    )
    .unwrap();

    let y_fp32 = ac.linear_forward(&x, &w).unwrap();
    let y_f16 = {
        let _guard = ac.autocast_region(AutocastMode::F16).unwrap();
        assert_eq!(ac.autocast_mode().unwrap(), AutocastMode::F16);
        ac.linear_forward(&x, &w).unwrap()
    };
    assert_eq!(ac.autocast_mode().unwrap(), AutocastMode::Off);

    let v32 = y_fp32.to_f32_vec().unwrap()[0];
    let v16 = y_f16.to_f32_vec().unwrap()[0];
    // Output must be exactly representable in IEEE 754 binary16.
    assert_eq!(round_f32_to_f16(v16).to_bits(), v16.to_bits());
    // And close to the f32 result.
    assert!((v32 - v16).abs() < 1e-3, "v32={v32}, v16={v16}");
}

#[test]
fn grad_scaler_overflow_skips_step_backs_off_and_grows_after_interval() {
    let b = cpu();
    let mut scaler = GradScaler::new(GradScalerConfig {
        init_scale: 1024.0,
        growth_factor: 2.0,
        backoff_factor: 0.5,
        growth_interval: 2,
        enabled: true,
    })
    .unwrap();

    assert_eq!(scaler.scale(), 1024.0);
    assert_eq!(scaler.scale_loss(0.5), 512.0);

    // 1. Overflow case: scaled gradient contains +Inf
    let mut grads_inf = [Tensor::from_f32(&[1024.0, f32::INFINITY], &[2], b.budget()).unwrap()];
    let finite = scaler.unscale_grads(&b, &mut grads_inf).unwrap();
    assert!(!finite);
    assert!(scaler.found_inf());

    let mut step_ran = false;
    let stepped = scaler
        .step(&b, &mut grads_inf, |_| {
            step_ran = true;
            Ok(())
        })
        .unwrap();
    assert!(!stepped);
    assert!(!step_ran);
    scaler.update();
    assert_eq!(scaler.scale(), 512.0);
    assert_eq!(scaler.growth_tracker(), 0);

    // 2. Two consecutive clean steps -> scale doubles back to 1024.0
    for expected_after in [512.0f64, 1024.0f64] {
        let mut grads = [Tensor::from_f32(&[512.0, -256.0], &[2], b.budget()).unwrap()];
        let finite = scaler.unscale_grads(&b, &mut grads).unwrap();
        assert!(finite);
        assert_eq!(grads[0].to_f32_vec().unwrap(), vec![1.0, -0.5]);

        let mut ran = false;
        let stepped = scaler
            .step(&b, &mut grads, |_| {
                ran = true;
                Ok(())
            })
            .unwrap();
        assert!(stepped);
        assert!(ran);
        scaler.update();
        assert_eq!(scaler.scale(), expected_after);
    }
}

#[test]
fn f16_autocast_with_grad_scaler_trains_without_divergence() {
    let ac = Autocast::new(cpu());
    let mut scaler = GradScaler::new(GradScalerConfig {
        init_scale: 256.0,
        growth_factor: 2.0,
        backoff_factor: 0.5,
        growth_interval: 5,
        enabled: true,
    })
    .unwrap();

    let x = Tensor::from_f32(
        &[1.0, 0.5, -0.5, 0.25, 0.5, -1.0, 0.25, 0.75],
        &[2, 4],
        ac.budget(),
    )
    .unwrap();
    let y = Tensor::from_f32(&[0.5, -0.25, 0.1, 0.3], &[2, 2], ac.budget()).unwrap();
    let mut w = Tensor::from_f32(
        &[0.4, -0.3, 0.2, 0.1, -0.2, 0.5, -0.1, 0.3],
        &[2, 4],
        ac.budget(),
    )
    .unwrap();

    let mut first_loss = None;
    let mut last_loss = 0.0f32;

    for step in 1..=10u64 {
        let (loss_val, dw_scaled) = {
            let _guard = ac.autocast_region(AutocastMode::F16).unwrap();
            let pred = ac.linear_forward(&x, &w).unwrap();
            let loss = ac.mse_loss_forward(&pred, &y).unwrap();
            let dpred = ac.mse_loss_backward(&pred, &y).unwrap();
            let dpred_scaled = scaler.scale_tensor(&ac, &dpred).unwrap();
            let dw_scaled = ac.linear_backward_weight(&x, &w, &dpred_scaled).unwrap();
            (loss.to_f32_vec().unwrap()[0], dw_scaled)
        };

        assert!(loss_val.is_finite());
        if first_loss.is_none() {
            first_loss = Some(loss_val);
        }
        last_loss = loss_val;

        let mut grads = [dw_scaled];
        let stepped = scaler
            .step(&ac, &mut grads, |unscaled| {
                ac.sgd_step(&mut w, &unscaled[0], None, step, SgdConfig::new(0.1))
            })
            .unwrap();
        assert!(stepped);
        scaler.update();
    }

    assert!(
        last_loss < first_loss.unwrap(),
        "expected loss to decrease: first={:?}, last={last_loss}",
        first_loss
    );
}
