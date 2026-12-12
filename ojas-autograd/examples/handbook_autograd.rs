use ojas_autograd::{Grad, Tape};
use ojas_core::{Budget, OjasError, Tensor};
use ojas_cpu::CpuBackend;

fn main() -> Result<(), OjasError> {
    let budget = Budget::new(1 << 20);
    let mut tape = Tape::new(CpuBackend::new(budget.clone()));
    let x = tape.leaf(Tensor::from_f32(&[1.0, 2.0, 3.0], &[1, 3], &budget)?)?;
    let w1 = tape.leaf(Tensor::from_f32(
        &[0.5, -1.0, 2.0, 1.0, 0.5, -0.5],
        &[2, 3],
        &budget,
    )?)?;
    // Use tape.frozen_leaf(...) instead of tape.leaf(...) to skip computing a weight's gradient.
    let w2 = tape.frozen_leaf(Tensor::from_f32(&[1.0, -1.0], &[1, 2], &budget)?)?;
    let h = tape.linear(x, w1)?;
    let y = tape.linear(h, w2)?; // shape [1, 1] (scalar root)
    tape.backward(y)?;

    let grads: Vec<Option<Vec<u32>>> = [x, w1, w2]
        .iter()
        .map(|&v| -> Result<Option<Vec<u32>>, OjasError> {
            match tape.grad(v)? {
                Grad::Present(g) => Ok(Some(
                    g.to_f32_vec()?.into_iter().map(f32::to_bits).collect(),
                )),
                Grad::Frozen | Grad::Taken | Grad::NotComputed => Ok(None),
            }
        })
        .collect::<Result<_, _>>()?;
    assert!(grads[0].is_some());
    assert!(grads[1].is_some());
    assert!(grads[2].is_none());
    Ok(())
}
