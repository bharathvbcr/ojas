//! Quickstart example demonstrating the `ojas` facade crate and unified prelude.
//!
//! ```text
//! cargo run -p ojas-ml --example quickstart
//! ```

#![deny(unused_imports)]

use ojas::prelude::*;

fn main() {
    let cpu = CpuBackend::new(Budget::new(1 << 20));
    // y = x @ W^T, W is [out, in].
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], cpu.budget()).unwrap();
    let w = Tensor::from_f32(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], &[2, 3], cpu.budget()).unwrap();
    let y = cpu.linear_forward(&x, &w).unwrap();
    assert_eq!(y.shape(), &[2, 2]);
    assert_eq!(y.to_f32_vec().unwrap(), vec![1.0, 2.0, 4.0, 5.0]);
    println!("linear_forward output: {:?}", y.to_f32_vec().unwrap());
}
