use ojas_autograd::{Grad, Tape};
use ojas_core::{Budget, OjasError, Tensor};
use ojas_cpu::CpuBackend;

fn main() -> Result<(), OjasError> {
    // Every tensor below is charged to this 64 MiB budget.
    let budget = Budget::new(64 * 1024 * 1024);
    let cpu = CpuBackend::new(budget.clone());

    let input = vec![0.5f32; 2 * 32 * 64];
    let weight = vec![0.01f32; 64 * 64];
    let x = Tensor::from_f32(&input, &[2, 32, 64], &budget)?;
    let w = Tensor::from_f32(&weight, &[64, 64], &budget)?;

    let mut tape = Tape::new(cpu);
    let x = tape.leaf(x)?;
    let w = tape.leaf(w)?;
    let y = tape.linear(x, w)?;
    let y = tape.silu(y)?;
    let flat = tape.reshape(y, &[2 * 32 * 64])?;
    let loss = tape.reduce_mean(flat, 0)?;
    tape.backward(loss)?;

    let Grad::Present(dw) = tape.grad(w)? else {
        panic!("w has a gradient");
    };
    println!("dW shape {:?}", dw.shape());

    // 16 KiB of input against a 1 KiB budget is refused, not clamped.
    let small = Budget::new(1024);
    let err = Tensor::from_f32(&input, &[2, 32, 64], &small).unwrap_err();
    println!("{err}");
    Ok(())
}
