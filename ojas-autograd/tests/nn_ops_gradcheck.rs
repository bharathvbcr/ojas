//! Central-difference f64 gradcheck and tape-vs-manual backward tests for all
//! new elementwise ops (`sub`, `div`, `pow`, `sqrt`, `exp`, `log`, `dropout`)
//! and regression losses (`mse_loss`, `l1_loss`, `huber_loss`).

use ojas_autograd::{central_diff, gradients_match, Tape};
use ojas_core::{BackendFloat, Budget, Numerics, Tensor};
use ojas_cpu::CpuBackend;

fn tape() -> Tape<CpuBackend> {
    Tape::new(CpuBackend::new(Budget::new(32 << 20)).with_numerics(Numerics::Exact))
}

/// Seed every element of `y` with 1 (the gradient of the sum of its elements): `Tape::backward`
/// takes a scalar root only.
fn backward_ones(t: &mut Tape<CpuBackend>, y: ojas_autograd::Var) {
    let shape = t.value(y).unwrap().shape().to_vec();
    let n = shape.iter().product();
    let ones = Tensor::from_f32(&vec![1.0; n], &shape, &Budget::new(1 << 20)).unwrap();
    t.backward_with_grad(y, ones).unwrap();
}

fn check_unary_op(
    name: &str,
    xs: &[f32],
    weights: &[f32],
    tape_op: impl Fn(&mut Tape<CpuBackend>, ojas_autograd::Var) -> ojas_autograd::Var,
    f64_op: impl Fn(f64) -> f64,
) {
    let b = Budget::new(1 << 20);
    let mut t = tape();
    let xv = t
        .leaf(Tensor::from_f32(xs, &[xs.len()], &b).unwrap())
        .unwrap();
    let wv = t
        .frozen_leaf(Tensor::from_f32(weights, &[weights.len()], &b).unwrap())
        .unwrap();
    let y = tape_op(&mut t, xv);
    let weighted = t.mul(y, wv).unwrap();
    backward_ones(&mut t, weighted);
    let analytical = t.grad(xv).unwrap().present().unwrap().to_f32_vec().unwrap();

    let x64: Vec<f64> = xs.iter().map(|&v| f64::from(v)).collect();
    let numeric = central_diff(&x64, 1e-6, |pt| {
        let s: f64 = pt
            .iter()
            .zip(weights)
            .map(|(&x, &w)| f64_op(x) * f64::from(w))
            .sum();
        Ok(s)
    })
    .unwrap();
    gradients_match(&analytical, &numeric, 1e-4, 1e-4).unwrap_or_else(|e| panic!("{name}: {e}"));
}

fn check_binary_op(
    name: &str,
    as_: &[f32],
    bs: &[f32],
    weights: &[f32],
    tape_op: impl Fn(
        &mut Tape<CpuBackend>,
        ojas_autograd::Var,
        ojas_autograd::Var,
    ) -> ojas_autograd::Var,
    f64_op: impl Fn(f64, f64) -> f64,
) {
    let b = Budget::new(1 << 20);
    let mut t = tape();
    let av = t
        .leaf(Tensor::from_f32(as_, &[as_.len()], &b).unwrap())
        .unwrap();
    let bv = t
        .leaf(Tensor::from_f32(bs, &[bs.len()], &b).unwrap())
        .unwrap();
    let wv = t
        .frozen_leaf(Tensor::from_f32(weights, &[weights.len()], &b).unwrap())
        .unwrap();
    let y = tape_op(&mut t, av, bv);
    let weighted = t.mul(y, wv).unwrap();
    backward_ones(&mut t, weighted);
    let ga = t.grad(av).unwrap().present().unwrap().to_f32_vec().unwrap();
    let gb = t.grad(bv).unwrap().present().unwrap().to_f32_vec().unwrap();

    let mut both: Vec<f64> = as_.iter().map(|&v| f64::from(v)).collect();
    both.extend(bs.iter().map(|&v| f64::from(v)));
    let n = as_.len();
    let numeric = central_diff(&both, 1e-6, |pt| {
        let s: f64 = pt[..n]
            .iter()
            .zip(&pt[n..])
            .zip(weights)
            .map(|((&x, &y), &w)| f64_op(x, y) * f64::from(w))
            .sum();
        Ok(s)
    })
    .unwrap();
    gradients_match(&ga, &numeric[..n], 1e-4, 1e-4).unwrap_or_else(|e| panic!("{name} da: {e}"));
    gradients_match(&gb, &numeric[n..], 1e-4, 1e-4).unwrap_or_else(|e| panic!("{name} db: {e}"));
}

#[test]
fn elementwise_ops_pass_f64_central_diff_gradcheck() {
    let w = [0.7, -1.3, 0.4, 2.1, -0.5, 1.2];
    let a = [1.2, -0.7, 2.3, 0.5, -1.5, 0.9];
    let b = [0.8, 1.4, -1.1, 2.2, 0.6, -0.9];
    let pos = [0.4, 1.2, 2.5, 0.75, 3.1, 1.8];

    check_binary_op(
        "sub",
        &a,
        &b,
        &w,
        |t, x, y| t.sub(x, y).unwrap(),
        |x, y| x - y,
    );
    check_binary_op(
        "div",
        &a,
        &b,
        &w,
        |t, x, y| t.div(x, y).unwrap(),
        |x, y| x / y,
    );
    check_unary_op(
        "pow_2.5",
        &pos,
        &w,
        |t, x| t.pow(x, 2.5).unwrap(),
        |x| x.powf(2.5),
    );
    check_unary_op("pow_2.0", &a, &w, |t, x| t.pow(x, 2.0).unwrap(), |x| x * x);
    check_unary_op("sqrt", &pos, &w, |t, x| t.sqrt(x).unwrap(), f64::sqrt);
    check_unary_op("exp", &a, &w, |t, x| t.exp(x).unwrap(), f64::exp);
    check_unary_op("log", &pos, &w, |t, x| t.log(x).unwrap(), f64::ln);

    // Seeded dropout gradcheck against the fixed mask.
    let budget = Budget::new(1 << 20);
    let be = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let x_t = Tensor::from_f32(&a, &[a.len()], &budget).unwrap();
    let (_, mask_t) = be.dropout_forward(&x_t, 0.35, 13, 29).unwrap();
    let mask = mask_t.to_f32_vec().unwrap();
    let mut t = tape();
    let xv = t.leaf(x_t).unwrap();
    let wv = t
        .frozen_leaf(Tensor::from_f32(&w, &[w.len()], &budget).unwrap())
        .unwrap();
    let d = t.dropout(xv, 0.35, 13, 29).unwrap();
    let out = t.mul(d, wv).unwrap();
    backward_ones(&mut t, out);
    let analytical = t.grad(xv).unwrap().present().unwrap().to_f32_vec().unwrap();
    let x64: Vec<f64> = a.iter().map(|&v| f64::from(v)).collect();
    let numeric = central_diff(&x64, 1e-6, |pt| {
        Ok(pt
            .iter()
            .zip(&mask)
            .zip(&w)
            .map(|((&x, &m), &wt)| x * f64::from(m) * f64::from(wt))
            .sum())
    })
    .unwrap();
    gradients_match(&analytical, &numeric, 1e-4, 1e-4).unwrap();
}

#[test]
fn regression_losses_pass_f64_central_diff_gradcheck() {
    // Keep |pred - target| strictly away from 0 for L1 and away from delta for Huber
    // so central-difference probes stay on smooth segments.
    let pred = [1.5f32, -0.8, 0.25, 2.7, -1.9, 0.6];
    let target = [0.2f32, 0.5, -0.4, 0.9, -0.1, 1.4];
    let b = Budget::new(1 << 20);

    // MSE loss (both pred and target trainable)
    {
        let mut t = tape();
        let pv = t
            .leaf(Tensor::from_f32(&pred, &[2, 3], &b).unwrap())
            .unwrap();
        let tv = t
            .leaf(Tensor::from_f32(&target, &[2, 3], &b).unwrap())
            .unwrap();
        let loss = t.mse_loss(pv, tv).unwrap();
        t.backward(loss).unwrap();
        let gp = t.grad(pv).unwrap().present().unwrap().to_f32_vec().unwrap();
        let gt = t.grad(tv).unwrap().present().unwrap().to_f32_vec().unwrap();

        let mut both: Vec<f64> = pred.iter().map(|&v| f64::from(v)).collect();
        both.extend(target.iter().map(|&v| f64::from(v)));
        let n = pred.len();
        let numeric = central_diff(&both, 1e-6, |pt| {
            let s: f64 = pt[..n]
                .iter()
                .zip(&pt[n..])
                .map(|(&p, &t)| (p - t) * (p - t))
                .sum();
            Ok(s / n as f64)
        })
        .unwrap();
        gradients_match(&gp, &numeric[..n], 1e-4, 1e-4).unwrap();
        gradients_match(&gt, &numeric[n..], 1e-4, 1e-4).unwrap();
    }

    // L1 loss
    {
        let mut t = tape();
        let pv = t
            .leaf(Tensor::from_f32(&pred, &[2, 3], &b).unwrap())
            .unwrap();
        let tv = t
            .frozen_leaf(Tensor::from_f32(&target, &[2, 3], &b).unwrap())
            .unwrap();
        let loss = t.l1_loss(pv, tv).unwrap();
        t.backward(loss).unwrap();
        let gp = t.grad(pv).unwrap().present().unwrap().to_f32_vec().unwrap();

        let p64: Vec<f64> = pred.iter().map(|&v| f64::from(v)).collect();
        let n = pred.len();
        let numeric = central_diff(&p64, 1e-6, |pt| {
            let s: f64 = pt
                .iter()
                .zip(&target)
                .map(|(&p, &t)| (p - f64::from(t)).abs())
                .sum();
            Ok(s / n as f64)
        })
        .unwrap();
        gradients_match(&gp, &numeric, 1e-4, 1e-4).unwrap();
    }

    // Huber loss (delta = 1.0, covering both quadratic and linear regimes)
    {
        let delta = 1.0f32;
        let mut t = tape();
        let pv = t
            .leaf(Tensor::from_f32(&pred, &[2, 3], &b).unwrap())
            .unwrap();
        let tv = t
            .frozen_leaf(Tensor::from_f32(&target, &[2, 3], &b).unwrap())
            .unwrap();
        let loss = t.huber_loss(pv, tv, delta).unwrap();
        t.backward(loss).unwrap();
        let gp = t.grad(pv).unwrap().present().unwrap().to_f32_vec().unwrap();

        let p64: Vec<f64> = pred.iter().map(|&v| f64::from(v)).collect();
        let dd = f64::from(delta);
        let n = pred.len();
        let numeric = central_diff(&p64, 1e-6, |pt| {
            let s: f64 = pt
                .iter()
                .zip(&target)
                .map(|(&p, &t)| {
                    let a = (p - f64::from(t)).abs();
                    if a <= dd {
                        0.5 * a * a
                    } else {
                        dd * (a - 0.5 * dd)
                    }
                })
                .sum();
            Ok(s / n as f64)
        })
        .unwrap();
        gradients_match(&gp, &numeric, 1e-4, 1e-4).unwrap();
    }
}

#[test]
fn weighted_bce_and_log_sigmoid_pass_gradcheck_and_match_manual_backward() {
    use ojas_core::{BackendModule, BceWithLogitsOptions, Reduction};

    let b = Budget::new(4 << 20);
    let logits_data = [-2.1f32, -0.4, 0.3, 1.5, -0.8, 2.2];
    let target_data = [0.0f32, 1.0, 0.25, 1.0, 0.75, 0.0];
    let pw_data = [2.5f32, 0.75, 3.0];
    let weight_data = [1.0f32, 0.0, 1.5, 2.0, 0.5, 1.25];
    let upstream_data = [0.6f32, -0.8, 1.1, 0.4, -0.5, 0.9];

    // 1. Tape::bce_with_logits_opts across Mean, Sum, and None reductions.
    for reduction in [Reduction::Mean, Reduction::Sum, Reduction::None] {
        let mut t = tape();
        let xv = t
            .leaf(Tensor::from_f32(&logits_data, &[2, 3], &b).unwrap())
            .unwrap();
        let tv = t
            .frozen_leaf(Tensor::from_f32(&target_data, &[2, 3], &b).unwrap())
            .unwrap();
        let pw = Tensor::from_f32(&pw_data, &[3], &b).unwrap();
        let w = Tensor::from_f32(&weight_data, &[2, 3], &b).unwrap();

        let loss = t
            .bce_with_logits_opts(xv, tv, Some(pw.clone()), Some(w.clone()), reduction, true)
            .unwrap();
        let final_loss = match reduction {
            Reduction::None => {
                let u = t
                    .frozen_leaf(Tensor::from_f32(&upstream_data, &[2, 3], &b).unwrap())
                    .unwrap();
                let weighted = t.mul(loss, u).unwrap();
                let s0 = t.reduce_sum(weighted, 1).unwrap();
                t.reduce_sum(s0, 0).unwrap()
            }
            Reduction::Mean | Reduction::Sum => loss,
        };
        t.backward(final_loss).unwrap();
        let analytical = t.grad(xv).unwrap().present().unwrap().to_f32_vec().unwrap();

        // Manual backward chaining check.
        let cpu = CpuBackend::new(Budget::new(4 << 20));
        let xt = Tensor::from_f32(&logits_data, &[2, 3], &b).unwrap();
        let tt = Tensor::from_f32(&target_data, &[2, 3], &b).unwrap();
        let go = match reduction {
            Reduction::None => Tensor::from_f32(&upstream_data, &[2, 3], &b).unwrap(),
            Reduction::Mean | Reduction::Sum => Tensor::from_f32(&[1.0], &[1], &b).unwrap(),
        };
        let manual = cpu
            .bce_with_logits_backward_opts(
                &xt,
                &tt,
                &go,
                BceWithLogitsOptions {
                    pos_weight: Some(&pw),
                    weight: Some(&w),
                    reduction,
                    validate_target: true,
                },
            )
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert_eq!(analytical, manual, "tape != manual for {reduction:?}");

        // Finite-difference central_diff check.
        let x64: Vec<f64> = logits_data.iter().map(|&v| f64::from(v)).collect();
        let numeric = central_diff(&x64, 1e-6, |pt| {
            let mut sum = 0.0f64;
            for i in 0..pt.len() {
                let x = pt[i];
                let tgt = f64::from(target_data[i]);
                let p = f64::from(pw_data[i % 3]);
                let wt = f64::from(weight_data[i]);
                let log_sig = x.min(0.0) - (-x.abs()).exp().ln_1p();
                let log_1m_sig = (-x).min(0.0) - (-x.abs()).exp().ln_1p();
                let elem = -(p * tgt * log_sig + (1.0 - tgt) * log_1m_sig) * wt;
                sum += match reduction {
                    Reduction::None => elem * f64::from(upstream_data[i]),
                    Reduction::Sum | Reduction::Mean => elem,
                };
            }
            Ok(match reduction {
                Reduction::Mean => sum / pt.len() as f64,
                Reduction::Sum | Reduction::None => sum,
            })
        })
        .unwrap();
        gradients_match(&analytical, &numeric, 1e-4, 1e-4).unwrap();
    }

    // 2. Tape::log_sigmoid gradcheck + manual backward chaining.
    {
        let mut t = tape();
        let xv = t
            .leaf(Tensor::from_f32(&logits_data, &[2, 3], &b).unwrap())
            .unwrap();
        let u = t
            .frozen_leaf(Tensor::from_f32(&upstream_data, &[2, 3], &b).unwrap())
            .unwrap();
        let y = t.log_sigmoid(xv).unwrap();
        let weighted = t.mul(y, u).unwrap();
        let s0 = t.reduce_sum(weighted, 1).unwrap();
        let loss = t.reduce_sum(s0, 0).unwrap();
        t.backward(loss).unwrap();
        let analytical = t.grad(xv).unwrap().present().unwrap().to_f32_vec().unwrap();

        let cpu = CpuBackend::new(Budget::new(4 << 20));
        let xt = Tensor::from_f32(&logits_data, &[2, 3], &b).unwrap();
        let ut = Tensor::from_f32(&upstream_data, &[2, 3], &b).unwrap();
        let manual = cpu
            .log_sigmoid_backward(&xt, &ut)
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert_eq!(analytical, manual, "log_sigmoid tape != manual");

        let x64: Vec<f64> = logits_data.iter().map(|&v| f64::from(v)).collect();
        let numeric = central_diff(&x64, 1e-6, |pt| {
            Ok(pt
                .iter()
                .zip(&upstream_data)
                .map(|(&x, &u)| (x.min(0.0) - (-x.abs()).exp().ln_1p()) * f64::from(u))
                .sum())
        })
        .unwrap();
        gradients_match(&analytical, &numeric, 1e-4, 1e-4).unwrap();
    }
}
