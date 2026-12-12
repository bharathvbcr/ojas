#![forbid(unsafe_code)]

use ojas_autograd::Tape;
use ojas_core::{Budget, DType, Numerics, Tensor};
use ojas_cpu::CpuBackend;

fn backend() -> CpuBackend {
    CpuBackend::new(Budget::new(64 * 1024 * 1024)).with_numerics(Numerics::Exact)
}

fn central_diff_check<F>(name: &str, inputs: &[(&[f32], &[usize])], eval_and_grad: F, tol: f64)
where
    F: Fn(&[Vec<f32>]) -> (f64, Vec<Vec<f32>>),
{
    let base: Vec<Vec<f32>> = inputs.iter().map(|(v, _)| v.to_vec()).collect();
    let (_, analytic) = eval_and_grad(&base);
    let eps = 1e-3_f32;

    for (arg_idx, grad_vec) in analytic.iter().enumerate() {
        for (i, &g) in grad_vec.iter().enumerate() {
            let mut plus = base.clone();
            let mut minus = base.clone();
            plus[arg_idx][i] += eps;
            minus[arg_idx][i] -= eps;
            let (fp, _) = eval_and_grad(&plus);
            let (fm, _) = eval_and_grad(&minus);
            let num = (fp - fm) / (2.0 * f64::from(eps));
            let err = (f64::from(g) - num).abs();
            assert!(
                err <= tol,
                "{name} arg {arg_idx}[{i}]: analytic={g} numeric={num} err={err} > tol={tol}"
            );
        }
    }
}

fn weighted_sum(t: &Tensor, weights: &[f32]) -> f64 {
    t.f32_slice()
        .expect("f32")
        .iter()
        .zip(weights)
        .map(|(&v, &w)| f64::from(v) * f64::from(w))
        .sum()
}

#[test]
fn gradcheck_all_new_math_and_loss_ops() {
    let b = backend();
    let shape = [2, 3];
    let a = [0.7_f32, 1.3, 2.1, 0.9, 1.6, 2.4];
    let c = [1.2_f32, -0.8, 1.5, -1.1, 0.9, 1.7];
    let w = [0.4_f32, -0.7, 1.1, 0.3, -0.5, 0.8];

    // 1. sub
    central_diff_check(
        "sub",
        &[(&a, &shape), (&c, &shape)],
        |xs| {
            let mut tape = Tape::new(&b);
            let va = tape
                .leaf(Tensor::from_f32(&xs[0], &shape, b.budget()).unwrap())
                .unwrap();
            let vb = tape
                .leaf(Tensor::from_f32(&xs[1], &shape, b.budget()).unwrap())
                .unwrap();
            let vw = tape
                .frozen_leaf(Tensor::from_f32(&w, &shape, b.budget()).unwrap())
                .unwrap();
            let out = tape.sub(va, vb).unwrap();
            let prod = tape.mul(out, vw).unwrap();
            let loss = weighted_sum(tape.value(out).unwrap(), &w);
            tape.backward_with_grad(prod, Tensor::ones(&shape, DType::F32, b.budget()).unwrap())
                .unwrap();
            (
                loss,
                vec![
                    tape.grad(va)
                        .unwrap()
                        .present()
                        .unwrap()
                        .f32_slice()
                        .unwrap()
                        .to_vec(),
                    tape.grad(vb)
                        .unwrap()
                        .present()
                        .unwrap()
                        .f32_slice()
                        .unwrap()
                        .to_vec(),
                ],
            )
        },
        1e-2,
    );

    // 2. div
    central_diff_check(
        "div",
        &[(&a, &shape), (&c, &shape)],
        |xs| {
            let mut tape = Tape::new(&b);
            let va = tape
                .leaf(Tensor::from_f32(&xs[0], &shape, b.budget()).unwrap())
                .unwrap();
            let vb = tape
                .leaf(Tensor::from_f32(&xs[1], &shape, b.budget()).unwrap())
                .unwrap();
            let vw = tape
                .frozen_leaf(Tensor::from_f32(&w, &shape, b.budget()).unwrap())
                .unwrap();
            let out = tape.div(va, vb).unwrap();
            let prod = tape.mul(out, vw).unwrap();
            let loss = weighted_sum(tape.value(out).unwrap(), &w);
            tape.backward_with_grad(prod, Tensor::ones(&shape, DType::F32, b.budget()).unwrap())
                .unwrap();
            (
                loss,
                vec![
                    tape.grad(va)
                        .unwrap()
                        .present()
                        .unwrap()
                        .f32_slice()
                        .unwrap()
                        .to_vec(),
                    tape.grad(vb)
                        .unwrap()
                        .present()
                        .unwrap()
                        .f32_slice()
                        .unwrap()
                        .to_vec(),
                ],
            )
        },
        1e-2,
    );

    // 3. pow
    central_diff_check(
        "pow",
        &[(&a, &shape)],
        |xs| {
            let mut tape = Tape::new(&b);
            let va = tape
                .leaf(Tensor::from_f32(&xs[0], &shape, b.budget()).unwrap())
                .unwrap();
            let vw = tape
                .frozen_leaf(Tensor::from_f32(&w, &shape, b.budget()).unwrap())
                .unwrap();
            let out = tape.pow(va, 1.75).unwrap();
            let prod = tape.mul(out, vw).unwrap();
            let loss = weighted_sum(tape.value(out).unwrap(), &w);
            tape.backward_with_grad(prod, Tensor::ones(&shape, DType::F32, b.budget()).unwrap())
                .unwrap();
            (
                loss,
                vec![tape
                    .grad(va)
                    .unwrap()
                    .present()
                    .unwrap()
                    .f32_slice()
                    .unwrap()
                    .to_vec()],
            )
        },
        1e-2,
    );

    // 4. sqrt
    central_diff_check(
        "sqrt",
        &[(&a, &shape)],
        |xs| {
            let mut tape = Tape::new(&b);
            let va = tape
                .leaf(Tensor::from_f32(&xs[0], &shape, b.budget()).unwrap())
                .unwrap();
            let vw = tape
                .frozen_leaf(Tensor::from_f32(&w, &shape, b.budget()).unwrap())
                .unwrap();
            let out = tape.sqrt(va).unwrap();
            let prod = tape.mul(out, vw).unwrap();
            let loss = weighted_sum(tape.value(out).unwrap(), &w);
            tape.backward_with_grad(prod, Tensor::ones(&shape, DType::F32, b.budget()).unwrap())
                .unwrap();
            (
                loss,
                vec![tape
                    .grad(va)
                    .unwrap()
                    .present()
                    .unwrap()
                    .f32_slice()
                    .unwrap()
                    .to_vec()],
            )
        },
        1e-2,
    );

    // 5. exp
    central_diff_check(
        "exp",
        &[(&a, &shape)],
        |xs| {
            let mut tape = Tape::new(&b);
            let va = tape
                .leaf(Tensor::from_f32(&xs[0], &shape, b.budget()).unwrap())
                .unwrap();
            let vw = tape
                .frozen_leaf(Tensor::from_f32(&w, &shape, b.budget()).unwrap())
                .unwrap();
            let out = tape.exp(va).unwrap();
            let prod = tape.mul(out, vw).unwrap();
            let loss = weighted_sum(tape.value(out).unwrap(), &w);
            tape.backward_with_grad(prod, Tensor::ones(&shape, DType::F32, b.budget()).unwrap())
                .unwrap();
            (
                loss,
                vec![tape
                    .grad(va)
                    .unwrap()
                    .present()
                    .unwrap()
                    .f32_slice()
                    .unwrap()
                    .to_vec()],
            )
        },
        2e-2,
    );

    // 6. log
    central_diff_check(
        "log",
        &[(&a, &shape)],
        |xs| {
            let mut tape = Tape::new(&b);
            let va = tape
                .leaf(Tensor::from_f32(&xs[0], &shape, b.budget()).unwrap())
                .unwrap();
            let vw = tape
                .frozen_leaf(Tensor::from_f32(&w, &shape, b.budget()).unwrap())
                .unwrap();
            let out = tape.log(va).unwrap();
            let prod = tape.mul(out, vw).unwrap();
            let loss = weighted_sum(tape.value(out).unwrap(), &w);
            tape.backward_with_grad(prod, Tensor::ones(&shape, DType::F32, b.budget()).unwrap())
                .unwrap();
            (
                loss,
                vec![tape
                    .grad(va)
                    .unwrap()
                    .present()
                    .unwrap()
                    .f32_slice()
                    .unwrap()
                    .to_vec()],
            )
        },
        1e-2,
    );

    // 7. dropout
    central_diff_check(
        "dropout",
        &[(&a, &shape)],
        |xs| {
            let mut tape = Tape::new(&b);
            let va = tape
                .leaf(Tensor::from_f32(&xs[0], &shape, b.budget()).unwrap())
                .unwrap();
            let vw = tape
                .frozen_leaf(Tensor::from_f32(&w, &shape, b.budget()).unwrap())
                .unwrap();
            let out = tape.dropout(va, 0.4, 777, 0).unwrap();
            let prod = tape.mul(out, vw).unwrap();
            let loss = weighted_sum(tape.value(out).unwrap(), &w);
            tape.backward_with_grad(prod, Tensor::ones(&shape, DType::F32, b.budget()).unwrap())
                .unwrap();
            (
                loss,
                vec![tape
                    .grad(va)
                    .unwrap()
                    .present()
                    .unwrap()
                    .f32_slice()
                    .unwrap()
                    .to_vec()],
            )
        },
        1e-2,
    );

    // 8. mse_loss (both pred and target trainable)
    central_diff_check(
        "mse_loss",
        &[(&a, &shape), (&c, &shape)],
        |xs| {
            let mut tape = Tape::new(&b);
            let vp = tape
                .leaf(Tensor::from_f32(&xs[0], &shape, b.budget()).unwrap())
                .unwrap();
            let vt = tape
                .leaf(Tensor::from_f32(&xs[1], &shape, b.budget()).unwrap())
                .unwrap();
            let loss_var = tape.mse_loss(vp, vt).unwrap();
            let loss = f64::from(tape.value(loss_var).unwrap().f32_slice().unwrap()[0]);
            tape.backward(loss_var).unwrap();
            (
                loss,
                vec![
                    tape.grad(vp)
                        .unwrap()
                        .present()
                        .unwrap()
                        .f32_slice()
                        .unwrap()
                        .to_vec(),
                    tape.grad(vt)
                        .unwrap()
                        .present()
                        .unwrap()
                        .f32_slice()
                        .unwrap()
                        .to_vec(),
                ],
            )
        },
        1e-2,
    );

    // 9. huber_loss (mix of |diff| <= delta and |diff| > delta)
    central_diff_check(
        "huber_loss",
        &[(&a, &shape), (&c, &shape)],
        |xs| {
            let mut tape = Tape::new(&b);
            let vp = tape
                .leaf(Tensor::from_f32(&xs[0], &shape, b.budget()).unwrap())
                .unwrap();
            let vt = tape
                .leaf(Tensor::from_f32(&xs[1], &shape, b.budget()).unwrap())
                .unwrap();
            let loss_var = tape.huber_loss(vp, vt, 1.0).unwrap();
            let loss = f64::from(tape.value(loss_var).unwrap().f32_slice().unwrap()[0]);
            tape.backward(loss_var).unwrap();
            (
                loss,
                vec![
                    tape.grad(vp)
                        .unwrap()
                        .present()
                        .unwrap()
                        .f32_slice()
                        .unwrap()
                        .to_vec(),
                    tape.grad(vt)
                        .unwrap()
                        .present()
                        .unwrap()
                        .f32_slice()
                        .unwrap()
                        .to_vec(),
                ],
            )
        },
        1e-2,
    );
}

#[test]
fn loss_ops_respect_frozen_target_and_backward_seeded() {
    let b = backend();
    let pred = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], b.budget()).unwrap();
    let target = Tensor::from_f32(&[0.5, 2.5, 1.0, 4.0], &[2, 2], b.budget()).unwrap();

    let mut tape = Tape::new(&b);
    let vp = tape.leaf(pred.clone()).unwrap();
    let vt = tape.frozen_leaf(target.clone()).unwrap();
    let loss = tape.mse_loss(vp, vt).unwrap();
    tape.backward_seeded(loss, 0.25).unwrap();
    assert!(tape.grad(vt).unwrap().present().is_none());
    let gp = tape
        .grad(vp)
        .unwrap()
        .present()
        .unwrap()
        .f32_slice()
        .unwrap();
    // raw grad = 2/4 * (pred - target) = 0.5 * [0.5, -0.5, 2.0, 0.0], times 0.25
    let expected = [0.0625_f32, -0.0625, 0.25, 0.0];
    assert_eq!(gp, &expected);

    let mut tape2 = Tape::new(&b);
    let vp2 = tape2.leaf(pred).unwrap();
    let vt2 = tape2.frozen_leaf(target).unwrap();
    let loss2 = tape2.huber_loss(vp2, vt2, 1.0).unwrap();
    tape2.backward_seeded(loss2, 0.5).unwrap();
    assert!(tape2.grad(vt2).unwrap().present().is_none());
    let gp2 = tape2
        .grad(vp2)
        .unwrap()
        .present()
        .unwrap()
        .f32_slice()
        .unwrap();
    // diffs = [0.5, -0.5, 2.0, 0.0]; huber grad = [0.5, -0.5, 1.0, 0.0]/4 * 0.5
    let expected2 = [0.0625_f32, -0.0625, 0.125, 0.0];
    assert_eq!(gp2, &expected2);
}
