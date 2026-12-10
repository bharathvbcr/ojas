//! Tests for `WgpuBackend::scale_grad_tensor`: CPU parity, in-place unique
//! ownership, shared-ownership isolation, and deferred non-finite faults.

mod common;

use ojas_core::{BackendCore, BackendFloat, Budget, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

#[test]
fn wgpu_scale_grad_tensor_parity_ownership_and_nonfinite() {
    let wgpu = common::own();
    let cpu = CpuBackend::with_threads(Budget::new(1 << 26), 1)
        .unwrap()
        .with_numerics(Numerics::Exact);

    let data: Vec<f32> = (0..137).map(|i| (i as f32) * 0.137 - 4.2).collect();
    let s_val = 0.371_234_57_f32;

    // Parity + in-place unique ownership (zero extra live bytes).
    let mut cpu_g = Tensor::from_f32(&data, &[137], cpu.budget()).unwrap();
    let cpu_s = Tensor::from_f32(&[s_val], &[1], cpu.budget()).unwrap();
    cpu.scale_grad_tensor(&mut cpu_g, &cpu_s).unwrap();

    let mut gpu_g = wgpu
        .upload(&Tensor::from_f32(&data, &[137], wgpu.budget()).unwrap())
        .unwrap();
    let gpu_s = wgpu
        .upload(&Tensor::from_f32(&[s_val], &[1], wgpu.budget()).unwrap())
        .unwrap();
    let live_before = wgpu.budget().live_bytes().unwrap();
    wgpu.scale_grad_tensor(&mut gpu_g, &gpu_s).unwrap();
    assert_eq!(
        wgpu.budget().live_bytes().unwrap(),
        live_before,
        "uniquely owned grad must scale in place without extra allocation"
    );
    let got = wgpu.download(&gpu_g).unwrap();
    wgpu.sync().unwrap();
    assert_eq!(bits(&got), bits(&cpu_g));

    // Shared ownership replaces `grad` and preserves the other handle.
    let orig = wgpu
        .upload(&Tensor::from_f32(&[1.5, -2.25, 3.0, 4.5], &[2, 2], wgpu.budget()).unwrap())
        .unwrap();
    let mut shared = orig.clone();
    let s2 = wgpu
        .upload(&Tensor::from_f32(&[2.0], &[1], wgpu.budget()).unwrap())
        .unwrap();
    wgpu.scale_grad_tensor(&mut shared, &s2).unwrap();
    let orig_host = wgpu.download(&orig).unwrap();
    let shared_host = wgpu.download(&shared).unwrap();
    wgpu.sync().unwrap();
    assert_eq!(orig_host.to_f32_vec().unwrap(), vec![1.5, -2.25, 3.0, 4.5]);
    assert_eq!(shared_host.to_f32_vec().unwrap(), vec![3.0, -4.5, 6.0, 9.0]);

    // Host scale tensor is refused with Placement.
    let host_s = Tensor::from_f32(&[2.0], &[1], wgpu.budget()).unwrap();
    assert!(matches!(
        wgpu.scale_grad_tensor(&mut shared, &host_s),
        Err(OjasError::Placement {
            op: "scale_grad_tensor",
            ..
        })
    ));

    // Non-finite scale surfaces as deferred NonFinite naming scale_grad_tensor.
    let wgpu_nf = common::fresh();
    let mut g_nf = wgpu_nf
        .upload(&Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], wgpu_nf.budget()).unwrap())
        .unwrap();
    let nan_s = wgpu_nf
        .upload(&Tensor::from_f32(&[f32::NAN], &[1], wgpu_nf.budget()).unwrap())
        .unwrap();
    wgpu_nf.scale_grad_tensor(&mut g_nf, &nan_s).unwrap();
    assert!(matches!(
        wgpu_nf.sync(),
        Err(OjasError::NonFinite {
            op: "scale_grad_tensor"
        })
    ));
}
