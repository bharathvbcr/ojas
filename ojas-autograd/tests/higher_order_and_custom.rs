//! Integration tests for open [`AutogradFunction`] nodes and higher-order
//! differentiation (`create_graph: true`) on both CPU and WGPU backends,
//! verified against central-difference `f64` oracles.

use std::sync::Arc;

use ojas_autograd::{AutogradFunction, BackwardOptions, Grad, Tape, Var};
use ojas_core::{Backend, Budget, DType, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_wgpu::WgpuBackend;

/// User-defined `AutogradFunction`: `f(x) = x^3 + 2x`.
///
/// First derivative: `f'(x) = 3x^2 + 2`.
/// Second derivative: `f''(x) = 6x`.
struct CubicPlusTwoX;

impl<B: Backend> AutogradFunction<B> for CubicPlusTwoX {
    fn name(&self) -> &'static str {
        "CubicPlusTwoX"
    }

    fn forward(&self, backend: &B, inputs: &[&Tensor]) -> Result<Tensor, OjasError> {
        let x = inputs[0];
        let x3 = backend.pow_forward(x, 3.0)?;
        let two_x = backend.scale_forward(x, 2.0)?;
        backend.residual_add_forward(&x3, &two_x)
    }

    fn backward(
        &self,
        backend: &B,
        inputs: &[&Tensor],
        _output: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Vec<Option<Tensor>>, OjasError> {
        let x = inputs[0];
        let x2 = backend.pow_forward(x, 2.0)?;
        let three_x2 = backend.scale_forward(&x2, 3.0)?;
        let two = backend.fill(x.shape(), DType::F32, 2.0)?;
        let deriv = backend.residual_add_forward(&three_x2, &two)?;
        let gx = backend.mul_forward(grad_output, &deriv)?;
        Ok(vec![Some(gx)])
    }

    fn backward_graph(
        &self,
        tape: &mut Tape<B>,
        inputs: &[Var],
        _output: Var,
        grad_output: Var,
    ) -> Result<Vec<Option<Var>>, OjasError> {
        let x = inputs[0];
        let x2 = tape.pow(x, 2.0)?;
        let three_x2 = tape.scale(x2, 3.0)?;
        let shape = tape.value(x)?.shape().to_vec();
        let two_t = Tensor::from_f32(
            &vec![2.0f32; shape.iter().product()],
            &shape,
            tape.backend().budget(),
        )?;
        let two = tape.frozen_leaf(two_t)?;
        let deriv = tape.add(three_x2, two)?;
        let gx = tape.mul(grad_output, deriv)?;
        Ok(vec![Some(gx)])
    }
}

fn download_f32<B: Backend>(backend: &B, t: &Tensor) -> Vec<f32> {
    backend.download(t).unwrap().to_f32_vec().unwrap()
}

fn assert_close(got: &[f32], expected: &[f64], atol: f64, rtol: f64, label: &str) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        let diff = (g as f64 - e).abs();
        let tol = atol + rtol * e.abs();
        assert!(
            diff <= tol,
            "{label}[{i}]: got={g}, expected={e}, diff={diff} > tol={tol}"
        );
    }
}

/// Central-difference `f64` oracle for Hessian-vector product `H(x) * v`,
/// using the exact `f64` scalar function `f(x)` via second-order central
/// differences:
/// `(H v)_i ≈ (f(x + h e_i + h v) - f(x + h e_i - h v) - f(x - h e_i + h v) + f(x - h e_i - h v)) / (4 h^2)`.
fn central_diff_hvp<F: Fn(&[f64]) -> f64>(x: &[f64], v: &[f64], f: F) -> Vec<f64> {
    let h = 1e-4_f64;
    let n = x.len();
    let mut out = vec![0.0_f64; n];
    for i in 0..n {
        let mut pp = x.to_vec();
        let mut pm = x.to_vec();
        let mut mp = x.to_vec();
        let mut mm = x.to_vec();
        for j in 0..n {
            pp[j] += h * v[j];
            pm[j] -= h * v[j];
            mp[j] += h * v[j];
            mm[j] -= h * v[j];
        }
        pp[i] += h;
        pm[i] += h;
        mp[i] -= h;
        mm[i] -= h;
        out[i] = (f(&pp) - f(&pm) - f(&mp) + f(&mm)) / (4.0 * h * h);
    }
    out
}

/// Central-difference `f64` oracle for the gradient of a scalar function `g(x)`.
fn central_diff_grad<F: Fn(&[f64]) -> f64>(x: &[f64], f: F) -> Vec<f64> {
    let h = 1e-5_f64;
    let n = x.len();
    let mut out = vec![0.0_f64; n];
    for i in 0..n {
        let mut xp = x.to_vec();
        let mut xm = x.to_vec();
        xp[i] += h;
        xm[i] -= h;
        out[i] = (f(&xp) - f(&xm)) / (2.0 * h);
    }
    out
}

fn run_custom_fn_first_and_second_order<B: Backend>(backend: B, label: &str) {
    let budget = backend.budget().clone();
    let x_vals = [-1.5f32, -0.4, 0.25, 1.3];
    let x_f64: Vec<f64> = x_vals.iter().map(|&v| v as f64).collect();
    let v_vals = [0.7f32, -1.1, 0.5, 1.2];
    let v_f64: Vec<f64> = v_vals.iter().map(|&v| v as f64).collect();

    // f(x) = sum(x^3 + 2x)
    let oracle_f = |xs: &[f64]| -> f64 { xs.iter().map(|&x| x.powi(3) + 2.0 * x).sum() };

    let mut tape = Tape::new(backend);
    let x = tape
        .leaf(Tensor::from_f32(&x_vals, &[4], &budget).unwrap())
        .unwrap();
    let y = tape.apply_function(Arc::new(CubicPlusTwoX), &[x]).unwrap();
    let loss = tape.reduce_sum(y, 0).unwrap();

    // First-order with create_graph = true
    let seed = Tensor::from_f32(&[1.0], &[], &budget).unwrap();
    tape.backward_with_grad_opts(loss, seed.clone(), BackwardOptions { create_graph: true })
        .unwrap();

    let gx_first = match tape.grad(x).unwrap() {
        Grad::Present(t) => download_f32(tape.backend(), t),
        other => panic!("{label}: expected Present grad, got {other:?}"),
    };
    let expected_first = central_diff_grad(&x_f64, oracle_f);
    assert_close(
        &gx_first,
        &expected_first,
        1e-4,
        1e-4,
        &format!("{label} custom 1st"),
    );

    // Second-order: differentiate sum(gx * v) w.r.t. x -> H(x) * v = 6x * v
    let gv = match tape.grad_var(x).unwrap() {
        Grad::Present(v) => v,
        other => panic!("{label}: expected Present grad_var, got {other:?}"),
    };
    let v_leaf = tape
        .frozen_leaf(Tensor::from_f32(&v_vals, &[4], &budget).unwrap())
        .unwrap();
    let prod = tape.mul(gv, v_leaf).unwrap();
    let hvp_scalar = tape.reduce_sum(prod, 0).unwrap();

    tape.clear_grads();
    tape.backward_with_grad(hvp_scalar, seed).unwrap();
    let hvp_got = match tape.grad(x).unwrap() {
        Grad::Present(t) => download_f32(tape.backend(), t),
        other => panic!("{label}: expected Present 2nd grad, got {other:?}"),
    };
    let expected_hvp = central_diff_hvp(&x_f64, &v_f64, oracle_f);
    assert_close(
        &hvp_got,
        &expected_hvp,
        2e-3,
        2e-3,
        &format!("{label} custom HVP"),
    );
}

fn run_hvp_composite_math<B: Backend>(backend: B, label: &str) {
    let budget = backend.budget().clone();
    // Positive values so sqrt and log are well-defined and smooth.
    let x_vals = [0.6f32, 1.1, 1.7, 2.2, 0.9, 1.4];
    let v_vals = [0.4f32, -0.8, 0.3, 1.0, -0.5, 0.7];
    let x_f64: Vec<f64> = x_vals.iter().map(|&a| a as f64).collect();
    let v_f64: Vec<f64> = v_vals.iter().map(|&a| a as f64).collect();

    // L(x) = sum( tanh(x) * x^2 + exp(0.3 * x) - log(x + 1.0) + sqrt(x + 0.5) / (x + 2.0) )
    let oracle_f = |xs: &[f64]| -> f64 {
        xs.iter()
            .map(|&x| {
                x.tanh() * x * x + (0.3 * x).exp() - (x + 1.0).ln() + (x + 0.5).sqrt() / (x + 2.0)
            })
            .sum()
    };

    let mut tape = Tape::new(backend);
    let x = tape
        .leaf(Tensor::from_f32(&x_vals, &[2, 3], &budget).unwrap())
        .unwrap();
    let one = tape
        .frozen_leaf(Tensor::from_f32(&[1.0; 6], &[2, 3], &budget).unwrap())
        .unwrap();
    let half = tape
        .frozen_leaf(Tensor::from_f32(&[0.5; 6], &[2, 3], &budget).unwrap())
        .unwrap();
    let two = tape
        .frozen_leaf(Tensor::from_f32(&[2.0; 6], &[2, 3], &budget).unwrap())
        .unwrap();

    let tx = tape.tanh(x).unwrap();
    let x2 = tape.pow(x, 2.0).unwrap();
    let term1 = tape.mul(tx, x2).unwrap();

    let s03 = tape.scale(x, 0.3).unwrap();
    let term2 = tape.exp(s03).unwrap();

    let xp1 = tape.add(x, one).unwrap();
    let term3 = tape.log(xp1).unwrap();

    let xph = tape.add(x, half).unwrap();
    let sq = tape.sqrt(xph).unwrap();
    let xp2 = tape.add(x, two).unwrap();
    let term4 = tape.div(sq, xp2).unwrap();

    let t12 = tape.add(term1, term2).unwrap();
    let t123 = tape.sub(t12, term3).unwrap();
    let all = tape.add(t123, term4).unwrap();
    let flat = tape.reshape(all, &[6]).unwrap();
    let loss = tape.reduce_sum(flat, 0).unwrap();

    let seed = Tensor::from_f32(&[1.0], &[], &budget).unwrap();
    tape.backward_with_grad_opts(loss, seed.clone(), BackwardOptions { create_graph: true })
        .unwrap();

    let gv = match tape.grad_var(x).unwrap() {
        Grad::Present(g) => g,
        other => panic!("{label}: expected Present grad_var, got {other:?}"),
    };
    let v_leaf = tape
        .frozen_leaf(Tensor::from_f32(&v_vals, &[2, 3], &budget).unwrap())
        .unwrap();
    let dot_elem = tape.mul(gv, v_leaf).unwrap();
    let dot_flat = tape.reshape(dot_elem, &[6]).unwrap();
    let hvp_scalar = tape.reduce_sum(dot_flat, 0).unwrap();

    tape.clear_grads();
    tape.backward_with_grad(hvp_scalar, seed).unwrap();
    let hvp_got = match tape.grad(x).unwrap() {
        Grad::Present(t) => download_f32(tape.backend(), t),
        other => panic!("{label}: expected Present HVP grad, got {other:?}"),
    };
    let expected_hvp = central_diff_hvp(&x_f64, &v_f64, oracle_f);
    assert_close(
        &hvp_got,
        &expected_hvp,
        3e-3,
        3e-3,
        &format!("{label} composite HVP"),
    );
}

fn run_gradient_penalty_linear_silu<B: Backend>(backend: B, label: &str) {
    let budget = backend.budget().clone();
    // Gradient penalty: P(x) = sum_i (dL/dx_i)^2 where L(x) = mse_loss(silu(x @ W^T), target)
    let x_vals = [0.5f32, -0.3, 0.8, -0.6, 0.2, 0.9]; // [2, 3]
    let w_vals = [0.4f32, -0.5, 0.3, -0.2, 0.7, 0.1]; // [2, 3]
    let y_vals = [0.1f32, -0.2, 0.3, 0.05]; // [2, 2]

    let x_f64: Vec<f64> = x_vals.iter().map(|&v| v as f64).collect();
    let w_f64: Vec<f64> = w_vals.iter().map(|&v| v as f64).collect();
    let y_f64: Vec<f64> = y_vals.iter().map(|&v| v as f64).collect();

    let silu = |z: f64| z / (1.0 + (-z).exp());
    let loss_f64 = |xs: &[f64]| -> f64 {
        let mut sum_sq = 0.0;
        for row in 0..2 {
            for out_c in 0..2 {
                let mut acc = 0.0;
                for k in 0..3 {
                    acc += xs[row * 3 + k] * w_f64[out_c * 3 + k];
                }
                let pred = silu(acc);
                let diff = pred - y_f64[row * 2 + out_c];
                sum_sq += diff * diff;
            }
        }
        sum_sq / 4.0
    };
    let grad_penalty_f64 = |xs: &[f64]| -> f64 {
        let g = central_diff_grad(xs, loss_f64);
        g.iter().map(|&gi| gi * gi).sum()
    };

    let mut tape = Tape::new(backend);
    let x = tape
        .leaf(Tensor::from_f32(&x_vals, &[2, 3], &budget).unwrap())
        .unwrap();
    let w = tape
        .frozen_leaf(Tensor::from_f32(&w_vals, &[2, 3], &budget).unwrap())
        .unwrap();
    let target = tape
        .frozen_leaf(Tensor::from_f32(&y_vals, &[2, 2], &budget).unwrap())
        .unwrap();

    let lin = tape.linear(x, w).unwrap();
    let act = tape.silu(lin).unwrap();
    let loss = tape.mse_loss(act, target).unwrap();

    let loss_seed = Tensor::from_f32(&[1.0], &[1], &budget).unwrap();
    tape.backward_with_grad_opts(loss, loss_seed, BackwardOptions { create_graph: true })
        .unwrap();

    let gx_var = match tape.grad_var(x).unwrap() {
        Grad::Present(v) => v,
        other => panic!("{label}: expected Present grad_var, got {other:?}"),
    };
    let gx_sq = tape.pow(gx_var, 2.0).unwrap();
    let gx_flat = tape.reshape(gx_sq, &[6]).unwrap();
    let penalty = tape.reduce_sum(gx_flat, 0).unwrap();

    tape.clear_grads();
    let penalty_seed = Tensor::from_f32(&[1.0], &[], &budget).unwrap();
    tape.backward_with_grad(penalty, penalty_seed).unwrap();
    let dpenalty_dx = match tape.grad(x).unwrap() {
        Grad::Present(t) => download_f32(tape.backend(), t),
        other => panic!("{label}: expected Present penalty grad, got {other:?}"),
    };
    let expected = central_diff_grad(&x_f64, grad_penalty_f64);
    assert_close(
        &dpenalty_dx,
        &expected,
        2e-3,
        2e-3,
        &format!("{label} grad penalty"),
    );
}

fn run_scoring_losses_second_order<B: Backend>(make_backend: impl Fn() -> B, label: &str) {
    let budget = make_backend().budget().clone();
    // 1. bce_with_logits + gradient penalty: d/dx sum((dL/dx)^2)
    {
        let x_vals = [-1.2f32, -0.3, 0.4, 1.1, -0.7, 0.8];
        let t_vals = [0.0f32, 1.0, 0.5, 1.0, 0.2, 0.8];
        let x_f64: Vec<f64> = x_vals.iter().map(|&v| f64::from(v)).collect();
        let t_f64: Vec<f64> = t_vals.iter().map(|&v| f64::from(v)).collect();
        let loss_f64 = |xs: &[f64]| -> f64 {
            xs.iter()
                .zip(&t_f64)
                .map(|(&x, &t)| (-x).max(0.0) + (-x.abs()).exp().ln_1p() + (1.0 - t) * x)
                .sum::<f64>()
                / xs.len() as f64
        };
        let gp_f64 =
            |xs: &[f64]| -> f64 { central_diff_grad(xs, loss_f64).iter().map(|g| g * g).sum() };
        let mut tape = Tape::new(make_backend());
        let x = tape
            .leaf(Tensor::from_f32(&x_vals, &[2, 3], &budget).unwrap())
            .unwrap();
        let t = tape
            .frozen_leaf(Tensor::from_f32(&t_vals, &[2, 3], &budget).unwrap())
            .unwrap();
        let loss = tape.bce_with_logits(x, t).unwrap();
        let seed = Tensor::from_f32(&[1.0], &[1], &budget).unwrap();
        tape.backward_with_grad_opts(loss, seed, BackwardOptions { create_graph: true })
            .unwrap();
        let gx = match tape.grad_var(x).unwrap() {
            Grad::Present(v) => v,
            other => panic!("{label} bwl: got {other:?}"),
        };
        let sq = tape.pow(gx, 2.0).unwrap();
        let flat = tape.reshape(sq, &[6]).unwrap();
        let pen = tape.reduce_sum(flat, 0).unwrap();
        tape.clear_grads();
        tape.backward_with_grad(pen, Tensor::from_f32(&[1.0], &[], &budget).unwrap())
            .unwrap();
        let got = match tape.grad(x).unwrap() {
            Grad::Present(t) => download_f32(tape.backend(), t),
            other => panic!("{label} bwl pen: got {other:?}"),
        };
        assert_close(
            &got,
            &central_diff_grad(&x_f64, gp_f64),
            2e-3,
            2e-3,
            &format!("{label} bce_with_logits 2nd"),
        );
    }

    // 2. bce_loss + gradient penalty
    {
        let p_vals = [0.2f32, 0.35, 0.5, 0.65, 0.8, 0.45];
        let t_vals = [0.0f32, 1.0, 0.5, 1.0, 0.0, 0.25];
        let p_f64: Vec<f64> = p_vals.iter().map(|&v| f64::from(v)).collect();
        let t_f64: Vec<f64> = t_vals.iter().map(|&v| f64::from(v)).collect();
        let loss_f64 = |ps: &[f64]| -> f64 {
            ps.iter()
                .zip(&t_f64)
                .map(|(&p, &t)| -(t * p.ln() + (1.0 - t) * (1.0 - p).ln()))
                .sum::<f64>()
                / ps.len() as f64
        };
        let gp_f64 =
            |ps: &[f64]| -> f64 { central_diff_grad(ps, loss_f64).iter().map(|g| g * g).sum() };
        let mut tape = Tape::new(make_backend());
        let p = tape
            .leaf(Tensor::from_f32(&p_vals, &[2, 3], &budget).unwrap())
            .unwrap();
        let t = tape
            .frozen_leaf(Tensor::from_f32(&t_vals, &[2, 3], &budget).unwrap())
            .unwrap();
        let loss = tape.bce_loss(p, t).unwrap();
        let seed = Tensor::from_f32(&[1.0], &[1], &budget).unwrap();
        tape.backward_with_grad_opts(loss, seed, BackwardOptions { create_graph: true })
            .unwrap();
        let gx = match tape.grad_var(p).unwrap() {
            Grad::Present(v) => v,
            other => panic!("{label} bce: got {other:?}"),
        };
        let sq = tape.pow(gx, 2.0).unwrap();
        let flat = tape.reshape(sq, &[6]).unwrap();
        let pen = tape.reduce_sum(flat, 0).unwrap();
        tape.clear_grads();
        tape.backward_with_grad(pen, Tensor::from_f32(&[1.0], &[], &budget).unwrap())
            .unwrap();
        let got = match tape.grad(p).unwrap() {
            Grad::Present(t) => download_f32(tape.backend(), t),
            other => panic!("{label} bce pen: got {other:?}"),
        };
        assert_close(
            &got,
            &central_diff_grad(&p_f64, gp_f64),
            3e-3,
            3e-3,
            &format!("{label} bce_loss 2nd"),
        );
    }

    // 3. bce_with_logits_with_opts (pos_weight + weight + mask + Mean)
    {
        let x_vals = [-0.9f32, 0.2, 0.7, -0.4, 1.0, -0.2];
        let t_vals = [1.0f32, 0.0, 1.0, 0.5, 0.0, 1.0];
        let pw_vals = [2.0f32, 0.5, 1.5];
        let w_vals = [1.0f32, 2.0, 0.5, 1.5, 0.75, 1.25];
        let m_vals = [1.0f32, 0.0, 1.0, 1.0, 0.0, 1.0];
        let x_f64: Vec<f64> = x_vals.iter().map(|&v| f64::from(v)).collect();
        let loss_f64 = |xs: &[f64]| -> f64 {
            let mut sum = 0.0;
            let mut valid = 0.0;
            for i in 0..xs.len() {
                if m_vals[i] == 0.0 {
                    continue;
                }
                let x = xs[i];
                let t = f64::from(t_vals[i]);
                let pw = f64::from(pw_vals[i % 3]);
                let w = f64::from(w_vals[i]);
                let lt = (-x).max(0.0) + (-x.abs()).exp().ln_1p();
                sum += w * ((1.0 - t) * x + (1.0 + (pw - 1.0) * t) * lt);
                valid += 1.0;
            }
            sum / valid
        };
        let gp_f64 =
            |xs: &[f64]| -> f64 { central_diff_grad(xs, loss_f64).iter().map(|g| g * g).sum() };
        let mut tape = Tape::new(make_backend());
        let x = tape
            .leaf(Tensor::from_f32(&x_vals, &[2, 3], &budget).unwrap())
            .unwrap();
        let t = tape
            .frozen_leaf(Tensor::from_f32(&t_vals, &[2, 3], &budget).unwrap())
            .unwrap();
        let loss = tape
            .bce_with_logits_with_opts(
                x,
                t,
                ojas_core::LossReduction::Mean,
                Some(Tensor::from_f32(&pw_vals, &[3], &budget).unwrap()),
                Some(Tensor::from_f32(&w_vals, &[2, 3], &budget).unwrap()),
                Some(Tensor::from_f32(&m_vals, &[2, 3], &budget).unwrap()),
            )
            .unwrap();
        let seed = Tensor::from_f32(&[1.0], &[1], &budget).unwrap();
        tape.backward_with_grad_opts(loss, seed, BackwardOptions { create_graph: true })
            .unwrap();
        let gx = match tape.grad_var(x).unwrap() {
            Grad::Present(v) => v,
            other => panic!("{label} bwl_opts: got {other:?}"),
        };
        let sq = tape.pow(gx, 2.0).unwrap();
        let flat = tape.reshape(sq, &[6]).unwrap();
        let pen = tape.reduce_sum(flat, 0).unwrap();
        tape.clear_grads();
        tape.backward_with_grad(pen, Tensor::from_f32(&[1.0], &[], &budget).unwrap())
            .unwrap();
        let got = match tape.grad(x).unwrap() {
            Grad::Present(t) => download_f32(tape.backend(), t),
            other => panic!("{label} bwl_opts pen: got {other:?}"),
        };
        assert_close(
            &got,
            &central_diff_grad(&x_f64, gp_f64),
            2e-3,
            2e-3,
            &format!("{label} bwl_opts 2nd"),
        );
    }

    // 4. log_softmax + nll_loss + kl_div second-order
    {
        let x_vals = [-0.8f32, 0.5, 1.2, 0.3, -1.1, 0.7];
        let q_vals = [0.2f32, 0.5, 0.3, 0.1, 0.3, 0.6];
        let x_f64: Vec<f64> = x_vals.iter().map(|&v| f64::from(v)).collect();
        let q_f64: Vec<f64> = q_vals.iter().map(|&v| f64::from(v)).collect();
        let loss_f64 = |xs: &[f64]| -> f64 {
            let mut lsm = [0.0; 6];
            for r in 0..2 {
                let row = &xs[r * 3..(r + 1) * 3];
                let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let lse = m + row.iter().map(|&v| (v - m).exp()).sum::<f64>().ln();
                for c in 0..3 {
                    lsm[r * 3 + c] = row[c] - lse;
                }
            }
            let nll = (-lsm[1] - lsm[3 + 2]) / 2.0;
            let kl: f64 = lsm
                .iter()
                .zip(&q_f64)
                .map(|(&lp, &q)| q * (q.ln() - lp))
                .sum::<f64>()
                / 6.0;
            nll + kl
        };
        let gp_f64 =
            |xs: &[f64]| -> f64 { central_diff_grad(xs, loss_f64).iter().map(|g| g * g).sum() };
        let mut tape = Tape::new(make_backend());
        let x = tape
            .leaf(Tensor::from_f32(&x_vals, &[2, 3], &budget).unwrap())
            .unwrap();
        let q = tape
            .frozen_leaf(Tensor::from_f32(&q_vals, &[2, 3], &budget).unwrap())
            .unwrap();
        let lsm = tape.log_softmax(x).unwrap();
        let nll = tape
            .nll_loss(lsm, Tensor::from_u32(&[1, 2], &[2], &budget).unwrap(), None)
            .unwrap();
        let kl = tape.kl_div(lsm, q).unwrap();
        let loss = tape.add(nll, kl).unwrap();
        let seed = Tensor::from_f32(&[1.0], &[1], &budget).unwrap();
        tape.backward_with_grad_opts(loss, seed, BackwardOptions { create_graph: true })
            .unwrap();
        let gx = match tape.grad_var(x).unwrap() {
            Grad::Present(v) => v,
            other => panic!("{label} lsm+nll+kl: got {other:?}"),
        };
        let sq = tape.pow(gx, 2.0).unwrap();
        let flat = tape.reshape(sq, &[6]).unwrap();
        let pen = tape.reduce_sum(flat, 0).unwrap();
        tape.clear_grads();
        tape.backward_with_grad(pen, Tensor::from_f32(&[1.0], &[], &budget).unwrap())
            .unwrap();
        let got = match tape.grad(x).unwrap() {
            Grad::Present(t) => download_f32(tape.backend(), t),
            other => panic!("{label} lsm+nll+kl pen: got {other:?}"),
        };
        assert_close(
            &got,
            &central_diff_grad(&x_f64, gp_f64),
            2e-3,
            2e-3,
            &format!("{label} lsm+nll+kl 2nd"),
        );
    }

    // 5. log_sigmoid: first-order + second-order gradient penalty d/dx sum((d/dx sum(log_sigmoid(x)))^2)
    {
        let x_vals = [-2.5f32, -0.7, 0.0, 0.8, 2.2, 4.0];
        let x_f64: Vec<f64> = x_vals.iter().map(|&v| f64::from(v)).collect();
        let f_f64 = |xs: &[f64]| -> f64 {
            xs.iter()
                .map(|&v| {
                    if v >= 0.0 {
                        -(-v).exp().ln_1p()
                    } else {
                        v - v.exp().ln_1p()
                    }
                })
                .sum()
        };
        let gp_f64 = |xs: &[f64]| -> f64 {
            xs.iter()
                .map(|&v| {
                    let s_neg = 1.0 / (1.0 + v.exp());
                    s_neg * s_neg
                })
                .sum()
        };

        let mut tape = Tape::new(make_backend());
        let x = tape
            .leaf(Tensor::from_f32(&x_vals, &[6], &budget).unwrap())
            .unwrap();
        let ls = tape.log_sigmoid(x).unwrap();
        let loss = tape.reduce_sum(ls, 0).unwrap();
        let seed = Tensor::from_f32(&[1.0], &[], &budget).unwrap();
        tape.backward_with_grad_opts(loss, seed, BackwardOptions { create_graph: true })
            .unwrap();
        let gx = match tape.grad_var(x).unwrap() {
            Grad::Present(v) => v,
            other => panic!("{label} log_sigmoid 1st: got {other:?}"),
        };
        let got_1st = download_f32(tape.backend(), tape.value(gx).unwrap());
        assert_close(
            &got_1st,
            &central_diff_grad(&x_f64, f_f64),
            1e-4,
            1e-4,
            &format!("{label} log_sigmoid 1st"),
        );

        let sq = tape.pow(gx, 2.0).unwrap();
        let pen = tape.reduce_sum(sq, 0).unwrap();
        tape.clear_grads();
        tape.backward_with_grad(pen, Tensor::from_f32(&[1.0], &[], &budget).unwrap())
            .unwrap();
        let got_2nd = match tape.grad(x).unwrap() {
            Grad::Present(t) => download_f32(tape.backend(), t),
            other => panic!("{label} log_sigmoid 2nd: got {other:?}"),
        };
        assert_close(
            &got_2nd,
            &central_diff_grad(&x_f64, gp_f64),
            1e-3,
            1e-3,
            &format!("{label} log_sigmoid 2nd"),
        );
    }
}

#[test]
fn cpu_custom_function_and_higher_order_match_f64_oracle() {
    let budget = Budget::new(1 << 28);
    run_custom_fn_first_and_second_order(CpuBackend::new(budget.clone()), "cpu");
    run_hvp_composite_math(CpuBackend::new(budget.clone()), "cpu");
    run_gradient_penalty_linear_silu(CpuBackend::new(budget.clone()), "cpu");
    run_scoring_losses_second_order(|| CpuBackend::new(budget.clone()), "cpu");
}

#[test]
fn wgpu_custom_function_and_higher_order_match_f64_oracle() {
    let budget = Budget::new(1 << 28);
    let Ok(backend) = WgpuBackend::open(budget.clone()) else {
        eprintln!("skipping wgpu higher-order test: no wgpu adapter available");
        return;
    };
    run_custom_fn_first_and_second_order(backend, "wgpu");

    let backend = WgpuBackend::open(budget.clone()).unwrap();
    run_hvp_composite_math(backend, "wgpu");

    let backend = WgpuBackend::open(budget).unwrap();
    run_gradient_penalty_linear_silu(backend, "wgpu");
}
