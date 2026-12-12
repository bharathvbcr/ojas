//! Tests for extensible autograd: CustomOp, primitive IR ops, broadcasting,
//! retain_graph, backward_with_grad, strided views, and higher-order grad_vars.

use std::sync::Arc;

use ojas_autograd::{central_diff, gradients_match, CustomOp, Tape};
use ojas_core::{Backend, BinaryOp, Budget, DType, OjasError, ReduceOp, Tensor, UnaryOp};
use ojas_cpu::CpuBackend;

fn budget() -> Budget {
    Budget::new(1 << 24)
}

/// Custom op: `y = a * b + 2 * a^2` with analytic VJP.
struct QuadBlend;

impl<B: Backend> CustomOp<B> for QuadBlend {
    fn name(&self) -> &'static str {
        "quad_blend"
    }

    fn forward(&self, backend: &B, inputs: &[&Tensor]) -> Result<Tensor, OjasError> {
        let a = inputs[0];
        let b = inputs[1];
        let ab = backend.binary_op(a, b, BinaryOp::Mul)?;
        let a2 = backend.unary_op(a, UnaryOp::Square)?;
        let two = backend.fill(&[1], a.dtype(), 2.0)?;
        let two_a2 = backend.binary_op(&a2, &two, BinaryOp::Mul)?;
        backend.binary_op(&ab, &two_a2, BinaryOp::Add)
    }

    fn backward(
        &self,
        backend: &B,
        inputs: &[&Tensor],
        _output: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Vec<Option<Tensor>>, OjasError> {
        let a = inputs[0];
        let b = inputs[1];
        // dy/da = b + 4 * a, dy/db = a
        let four = backend.fill(&[1], a.dtype(), 4.0)?;
        let four_a = backend.binary_op(a, &four, BinaryOp::Mul)?;
        let da_local = backend.binary_op(b, &four_a, BinaryOp::Add)?;
        let ga = backend.binary_op(grad_output, &da_local, BinaryOp::Mul)?;
        let gb = backend.binary_op(grad_output, a, BinaryOp::Mul)?;
        Ok(vec![Some(ga), Some(gb)])
    }
}

#[test]
fn custom_op_vjp_matches_central_diff() {
    let b = budget();
    let a_vals = [0.7f32, -1.2, 0.4, 1.5];
    let b_vals = [-0.5f32, 0.9, -0.3, 0.8];

    let mut tape = Tape::new(CpuBackend::new(b.clone()));
    let a = tape
        .leaf(Tensor::from_f32(&a_vals, &[2, 2], &b).unwrap())
        .unwrap();
    let bv = tape
        .leaf(Tensor::from_f32(&b_vals, &[2, 2], &b).unwrap())
        .unwrap();
    let y = tape.custom_op(&[a, bv], Arc::new(QuadBlend)).unwrap();
    let loss = tape.reduce_op(y, &[0, 1], ReduceOp::Sum, false).unwrap();
    tape.backward(loss).unwrap();

    let ga = tape
        .grad(a)
        .unwrap()
        .present()
        .unwrap()
        .to_f32_vec()
        .unwrap();
    let gb = tape
        .grad(bv)
        .unwrap()
        .present()
        .unwrap()
        .to_f32_vec()
        .unwrap();

    let num_a = central_diff(&a_vals.map(f64::from), 1e-5, |x| {
        let s: f64 = x
            .iter()
            .zip(b_vals.iter())
            .map(|(&ai, &bi)| ai * f64::from(bi) + 2.0 * ai * ai)
            .sum();
        Ok(s)
    })
    .unwrap();
    let num_b = central_diff(&b_vals.map(f64::from), 1e-5, |x| {
        let s: f64 = a_vals
            .iter()
            .zip(x.iter())
            .map(|(&ai, &bi)| f64::from(ai) * bi + 2.0 * f64::from(ai) * f64::from(ai))
            .sum();
        Ok(s)
    })
    .unwrap();

    gradients_match(&ga, &num_a, 1e-4, 1e-4).unwrap();
    gradients_match(&gb, &num_b, 1e-4, 1e-4).unwrap();
}

#[test]
fn retain_graph_and_backward_with_grad_allow_multiple_passes() {
    let b = budget();
    let mut tape = Tape::new(CpuBackend::new(b.clone()));
    tape.set_retain_graph(true);

    let x = tape
        .leaf(Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], &b).unwrap())
        .unwrap();
    let y = tape.unary_op(x, UnaryOp::Square).unwrap();

    // First pass with non-scalar seed [1, 0, 0] -> grad = [2, 0, 0]
    let s1 = Tensor::from_f32(&[1.0, 0.0, 0.0], &[3], &b).unwrap();
    tape.backward_with_grad(y, s1).unwrap();
    let g1 = tape
        .grad(x)
        .unwrap()
        .present()
        .unwrap()
        .to_f32_vec()
        .unwrap();
    assert_eq!(g1, vec![2.0, 0.0, 0.0]);

    // Second pass on the SAME retained graph with seed [0, 1, -2] -> grad = [0, 4, -12]
    let s2 = Tensor::from_f32(&[0.0, 1.0, -2.0], &[3], &b).unwrap();
    tape.backward_with_grad(y, s2).unwrap();
    let g2 = tape
        .grad(x)
        .unwrap()
        .present()
        .unwrap()
        .to_f32_vec()
        .unwrap();
    assert_eq!(g2, vec![0.0, 4.0, -12.0]);
}

#[test]
fn broadcast_mul_add_and_matmul_with_strided_views_gradcheck() {
    let b = budget();
    // a: [2, 3], b: [3] (broadcast along dim 0), w: [4, 3] transposed to [3, 4] (strided!)
    let a_vals = [0.5f32, -0.3, 0.8, -0.4, 0.6, 0.2];
    let b_vals = [1.2f32, -0.7, 0.4];
    let w_vals = [
        0.3f32, -0.2, 0.5, 0.1, 0.4, -0.6, -0.5, 0.7, 0.2, 0.8, -0.1, 0.3,
    ];

    let mut tape = Tape::new(CpuBackend::new(b.clone()));
    let a = tape
        .leaf(Tensor::from_f32(&a_vals, &[2, 3], &b).unwrap())
        .unwrap();
    let bv = tape
        .leaf(Tensor::from_f32(&b_vals, &[3], &b).unwrap())
        .unwrap();
    let w = tape
        .leaf(Tensor::from_f32(&w_vals, &[4, 3], &b).unwrap())
        .unwrap();

    // Standard mul and add with broadcasting!
    let prod = tape.mul(a, bv).unwrap();
    let shifted = tape.add(prod, bv).unwrap();
    // Transpose w to [3, 4] (strided view) and matmul!
    let w_t = tape.transpose(w, 0, 1).unwrap();
    let out = tape.matmul(shifted, w_t).unwrap();
    let loss = tape.reduce_op(out, &[0, 1], ReduceOp::Mean, false).unwrap();
    tape.backward(loss).unwrap();

    let ga = tape
        .grad(a)
        .unwrap()
        .present()
        .unwrap()
        .to_f32_vec()
        .unwrap();
    let gb = tape
        .grad(bv)
        .unwrap()
        .present()
        .unwrap()
        .to_f32_vec()
        .unwrap();
    let gw = tape
        .grad(w)
        .unwrap()
        .present()
        .unwrap()
        .to_f32_vec()
        .unwrap();

    let eval = |av: &[f64], bv: &[f64], wv: &[f64]| -> f64 {
        let mut total = 0.0;
        for r in 0..2 {
            for c in 0..4 {
                let mut acc = 0.0;
                for k in 0..3 {
                    let s = av[r * 3 + k] * bv[k] + bv[k];
                    acc += s * wv[c * 3 + k];
                }
                total += acc;
            }
        }
        total / 8.0
    };

    let a64: Vec<f64> = a_vals.iter().map(|&x| f64::from(x)).collect();
    let b64: Vec<f64> = b_vals.iter().map(|&x| f64::from(x)).collect();
    let w64: Vec<f64> = w_vals.iter().map(|&x| f64::from(x)).collect();

    let num_a = central_diff(&a64, 1e-5, |x| Ok(eval(x, &b64, &w64))).unwrap();
    let num_b = central_diff(&b64, 1e-5, |x| Ok(eval(&a64, x, &w64))).unwrap();
    let num_w = central_diff(&w64, 1e-5, |x| Ok(eval(&a64, &b64, x))).unwrap();

    gradients_match(&ga, &num_a, 1e-4, 1e-4).unwrap();
    gradients_match(&gb, &num_b, 1e-4, 1e-4).unwrap();
    gradients_match(&gw, &num_w, 1e-4, 1e-4).unwrap();
}

#[test]
fn higher_order_second_and_third_derivatives_via_grad_vars() {
    let b = budget();
    let x_vals = [1.5f32, -2.0, 0.5];

    // f(x) = sum(x^4) -> f'(x) = 4x^3, f''(x) = 12x^2, f'''(x) = 24x
    let mut tape = Tape::new(CpuBackend::new(b.clone()));
    let x = tape
        .leaf(Tensor::from_f32(&x_vals, &[3], &b).unwrap())
        .unwrap();
    let x2 = tape.binary_op(x, x, BinaryOp::Mul).unwrap();
    let x4 = tape.binary_op(x2, x2, BinaryOp::Mul).unwrap();
    let f = tape.reduce_op(x4, &[0], ReduceOp::Sum, false).unwrap();

    // 1st derivative: df/dx = 4x^3
    let d1 = tape.grad_vars(f, &[x], None).unwrap()[0].unwrap();
    let d1_vals = tape.value(d1).unwrap().to_f32_vec().unwrap();
    for (&got, &xv) in d1_vals.iter().zip(x_vals.iter()) {
        assert!((got - 4.0 * xv.powi(3)).abs() < 1e-4);
    }

    // 2nd derivative: d(sum(df/dx))/dx = 12x^2
    let sum_d1 = tape.reduce_op(d1, &[0], ReduceOp::Sum, false).unwrap();
    let d2 = tape.grad_vars(sum_d1, &[x], None).unwrap()[0].unwrap();
    let d2_vals = tape.value(d2).unwrap().to_f32_vec().unwrap();
    for (&got, &xv) in d2_vals.iter().zip(x_vals.iter()) {
        assert!((got - 12.0 * xv.powi(2)).abs() < 1e-3);
    }

    // 3rd derivative via backward on sum(d2): 24x
    let sum_d2 = tape.reduce_op(d2, &[0], ReduceOp::Sum, false).unwrap();
    tape.backward(sum_d2).unwrap();
    let d3_vals = tape
        .grad(x)
        .unwrap()
        .present()
        .unwrap()
        .to_f32_vec()
        .unwrap();
    for (&got, &xv) in d3_vals.iter().zip(x_vals.iter()) {
        assert!((got - 24.0 * xv).abs() < 1e-3);
    }
}

#[test]
fn f16_cast_and_compute_on_tape() {
    let b = budget();
    let mut tape = Tape::new(CpuBackend::new(b.clone()));
    let x = tape
        .leaf(Tensor::from_f32(&[1.0, -2.0, 3.0, 0.5], &[2, 2], &b).unwrap())
        .unwrap();
    let x_f16 = tape.cast(x, DType::F16).unwrap();
    assert_eq!(tape.value(x_f16).unwrap().dtype(), DType::F16);
    let y_f16 = tape.unary_op(x_f16, UnaryOp::Square).unwrap();
    let y_f32 = tape.cast(y_f16, DType::F32).unwrap();
    let loss = tape
        .reduce_op(y_f32, &[0, 1], ReduceOp::Sum, false)
        .unwrap();
    tape.backward(loss).unwrap();
    let gx = tape
        .grad(x)
        .unwrap()
        .present()
        .unwrap()
        .to_f32_vec()
        .unwrap();
    assert_eq!(gx, vec![2.0, -4.0, 6.0, 1.0]);
}
