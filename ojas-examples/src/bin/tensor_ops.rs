//! Starter example: tensor creation, `CpuBackend` linear forward, `Numerics::Exact`,
//! and bf16 autocast regions.

#![forbid(unsafe_code)]

fn hello_tensor() {
    // snippet:start getting_started_hello_tensor
    use ojas_core::{BackendModule, Budget, Tensor};
    use ojas_cpu::CpuBackend;

    let cpu = CpuBackend::new(Budget::new(1 << 20));
    // y = x @ W^T, where W has shape [out, in].
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], cpu.budget()).unwrap();
    let w = Tensor::from_f32(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], &[2, 3], cpu.budget()).unwrap();
    let y = cpu.linear_forward(&x, &w).unwrap();
    assert_eq!(y.shape(), &[2, 2]);
    assert_eq!(y.to_f32_vec().unwrap(), vec![1.0, 2.0, 4.0, 5.0]);
    // snippet:end getting_started_hello_tensor
    println!("hello_tensor ok: shape={:?}", y.shape());
}

fn exact_linear() {
    // snippet:start using_ojas_tensor_exact
    use ojas_core::{BackendModule, Budget, Numerics, Tensor};
    use ojas_cpu::CpuBackend;

    let exact = CpuBackend::new(Budget::new(1 << 20)).with_numerics(Numerics::Exact);
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], exact.budget()).unwrap();
    let w = Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0], &[2, 2], exact.budget()).unwrap();
    let raw = exact.linear_forward(&x, &w).unwrap();
    assert_eq!(raw.to_f32_vec().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    // snippet:end using_ojas_tensor_exact
    println!("exact_linear ok: shape={:?}", raw.shape());
}

fn autocast_bf16() {
    // snippet:start using_ojas_autocast_bf16
    use ojas_core::{Autocast, AutocastMode, BackendCore, BackendModule, Budget, Numerics, Tensor};
    use ojas_cpu::CpuBackend;

    let wrapped =
        Autocast::new(CpuBackend::new(Budget::new(1 << 20)).with_numerics(Numerics::Exact));
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], wrapped.budget()).unwrap();
    let w = Tensor::from_f32(&[0.5, 0.25, -0.5, 1.0], &[2, 2], wrapped.budget()).unwrap();
    let region = wrapped.autocast_region(AutocastMode::Bf16).unwrap();
    let y = wrapped.linear_forward(&x, &w).unwrap();
    drop(region);
    assert_eq!(y.shape(), &[2, 2]);
    // snippet:end using_ojas_autocast_bf16
    println!("autocast_bf16 ok: {:?}", y.to_f32_vec().unwrap());
}

fn main() {
    hello_tensor();
    exact_linear();
    autocast_bf16();
}
