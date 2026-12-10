//! Native `AutocastMode::Bf16` and `AutocastMode::F16` parity and peak `Budget`
//! reduction on bare `WgpuBackend` (without `Autocast<B>`).

use ojas_core::{AutocastMode, BackendCore, BackendModule, Budget, DType, Tensor};
use ojas_cpu::CpuBackend;
use ojas_wgpu::WgpuBackend;

fn seeded(n: usize, salt: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = ((i as u32).wrapping_mul(1664525).wrapping_add(salt)) & 0xFFFF;
            (x as f32 / 65536.0) - 0.5
        })
        .collect()
}

#[test]
fn wgpu_native_autocast_bf16_and_f16_match_cpu_and_reduce_peak_budget() {
    let gpu = WgpuBackend::open(Budget::new(64 << 20)).expect("wgpu adapter");
    let cpu = CpuBackend::new(Budget::new(64 << 20));
    let host_budget = Budget::new(64 << 20);

    let (m, k, n) = (32, 64, 64);
    let x_host = Tensor::from_f32(&seeded(m * k, 11), &[m, k], &host_budget).unwrap();
    let w1_host = Tensor::from_f32(&seeded(n * k, 23), &[n, k], &host_budget).unwrap();
    let w2_host = Tensor::from_f32(&seeded(n * n, 37), &[n, n], &host_budget).unwrap();

    let x_gpu = gpu.upload(&x_host).unwrap();
    let w1_gpu = gpu.upload(&w1_host).unwrap();
    let w2_gpu = gpu.upload(&w2_host).unwrap();

    // Measure peak activation Budget in F32 (holding 3 saved linear outputs).
    let f32_peak = {
        gpu.budget().reset_peak();
        let a = gpu.linear_forward(&x_gpu, &w1_gpu).unwrap();
        let b = gpu.linear_forward(&a, &w2_gpu).unwrap();
        let c = gpu.linear_forward(&b, &w2_gpu).unwrap();
        assert_eq!(a.dtype(), DType::F32);
        assert_eq!(b.dtype(), DType::F32);
        assert_eq!(c.dtype(), DType::F32);
        gpu.sync().unwrap();
        let live_after_f32 = gpu.budget().live_bytes().unwrap();
        drop((a, b, c));
        live_after_f32
    };

    for (mode, expected_dtype) in [
        (AutocastMode::Bf16, DType::Bf16),
        (AutocastMode::F16, DType::F16),
    ] {
        // Bare WgpuBackend autocast region (no Autocast<B> wrapper).
        let gpu_guard = gpu.autocast_region(mode).unwrap();
        let a_gpu = gpu.linear_forward(&x_gpu, &w1_gpu).unwrap();
        let b_gpu = gpu.linear_forward(&a_gpu, &w2_gpu).unwrap();
        let c_gpu = gpu.linear_forward(&b_gpu, &w2_gpu).unwrap();
        assert_eq!(a_gpu.dtype(), expected_dtype);
        assert_eq!(b_gpu.dtype(), expected_dtype);
        assert_eq!(c_gpu.dtype(), expected_dtype);
        gpu.sync().unwrap();
        let live_after_half = gpu.budget().live_bytes().unwrap();
        assert!(
            live_after_half < f32_peak,
            "{mode:?} saved activation budget ({live_after_half}) must be smaller than F32 ({f32_peak})"
        );
        let c_gpu_f32 = gpu.download(&gpu.to_f32(&c_gpu).unwrap()).unwrap();
        drop((a_gpu, b_gpu, c_gpu));
        drop(gpu_guard);

        // Cross-backend parity with bare CpuBackend in the same native mode.
        let cpu_guard = cpu.autocast_region(mode).unwrap();
        let a_cpu = cpu.linear_forward(&x_host, &w1_host).unwrap();
        let b_cpu = cpu.linear_forward(&a_cpu, &w2_host).unwrap();
        let c_cpu = cpu.linear_forward(&b_cpu, &w2_host).unwrap();
        assert_eq!(c_cpu.dtype(), expected_dtype);
        let c_cpu_f32 = cpu.to_f32(&c_cpu).unwrap();
        drop(cpu_guard);

        let gpu_vals = c_gpu_f32.to_f32_vec().unwrap();
        let cpu_vals = c_cpu_f32.to_f32_vec().unwrap();
        assert_eq!(gpu_vals.len(), cpu_vals.len());
        let max_diff = gpu_vals
            .iter()
            .zip(&cpu_vals)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-2,
            "{mode:?} CPU vs WGPU parity diff too large: {max_diff}"
        );
    }
}
