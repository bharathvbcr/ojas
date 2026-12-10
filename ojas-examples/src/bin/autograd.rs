//! Starter example: dynamic reverse-mode autograd with `Tape`, trainable leaves,
//! and frozen leaves.

#![forbid(unsafe_code)]

fn main() {
    // snippet:start using_ojas_autograd_tape
    use ojas_autograd::Tape;
    use ojas_core::{Budget, Tensor};
    use ojas_cpu::CpuBackend;

    let budget = Budget::new(1 << 20);
    let mut tape = Tape::new(CpuBackend::new(budget.clone()));
    let x = tape
        .leaf(Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], &budget).unwrap())
        .unwrap();
    let w1 = tape
        .frozen_leaf(Tensor::from_f32(&[0.5, -0.25, 0.25, 0.75], &[2, 2], &budget).unwrap())
        .unwrap();
    let w2 = tape
        .leaf(Tensor::from_f32(&[1.0, -1.0, 0.5, 0.5], &[2, 2], &budget).unwrap())
        .unwrap();

    let h = tape.linear(x, w1).unwrap();
    let y = tape.linear(h, w2).unwrap();
    tape.backward(y).unwrap();

    assert!(tape.grad(x).is_some());
    assert!(tape.grad(w1).is_none()); // frozen leaves allocate no weight gradient
    assert!(tape.grad(w2).is_some());
    // snippet:end using_ojas_autograd_tape
    println!(
        "autograd ok: dx={:?}, dw2={:?}",
        tape.grad(x).unwrap().shape(),
        tape.grad(w2).unwrap().shape()
    );
}
