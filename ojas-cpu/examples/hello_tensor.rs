//! Minimal tensor operation on the CPU backend.
//!
//! Run with:
//! `cargo run --release -p ojas-cpu --example hello_tensor`

use ojas_core::{BackendModule, Budget, Numerics, Tensor};
use ojas_cpu::CpuBackend;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cpu = CpuBackend::new(Budget::new(1 << 20)).with_numerics(Numerics::Exact);

    // y = x @ W^T where x is [batch, in] and W is [out, in].
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], cpu.budget())?;
    let w = Tensor::from_f32(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], &[2, 3], cpu.budget())?;

    let y = cpu.linear_forward(&x, &w)?;
    assert_eq!(y.shape(), &[2, 2]);
    let values = y.to_f32_vec()?;
    assert_eq!(values, vec![1.0, 2.0, 4.0, 5.0]);

    println!("shape={:?} values={:?}", y.shape(), values);
    Ok(())
}
