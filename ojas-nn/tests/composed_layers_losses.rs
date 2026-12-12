//! Forward oracle parity and finite-difference gradchecks for composed layers
//! (`Rnn`, `Lstm`, `Gru`, `Conv3d`) and losses (`mse_loss`, `bce_loss`,
//! `bce_with_logits_loss`, `kl_div_loss`, `kl_div_loss_log_target`).

use ojas_autograd::{central_diff, gradients_match, Tape};
use ojas_core::{Budget, ReduceOp, Tensor};
use ojas_cpu::CpuBackend;
use ojas_nn::{
    bce_loss, bce_with_logits_loss, kl_div_loss, kl_div_loss_log_target, mse_loss, Conv3d,
    Conv3dParams, Eval, Gru, Lstm, Module, ParamStore, Rnn,
};

fn budget() -> Budget {
    Budget::new(1 << 25)
}

#[test]
fn composed_losses_match_f64_oracle_and_gradcheck() {
    let b = budget();
    let pred_vals = [0.2f32, 0.7, 0.4, 0.85];
    let target_vals = [0.0f32, 1.0, 0.3, 0.9];
    let logits_vals = [-1.3f32, 0.8, 0.2, 1.7];
    let log_in_vals = [-1.4f32, -0.5, -2.1, -0.3];
    let kl_target_vals = [0.25f32, 0.35, 0.15, 0.25];
    let log_target_vals: Vec<f32> = kl_target_vals.iter().map(|&p| p.ln()).collect();

    // 1. MSE
    {
        let mut tape = Tape::new(CpuBackend::new(b.clone()));
        let p = tape
            .leaf(Tensor::from_f32(&pred_vals, &[2, 2], &b).unwrap())
            .unwrap();
        let t = tape
            .frozen_leaf(Tensor::from_f32(&target_vals, &[2, 2], &b).unwrap())
            .unwrap();
        let loss = mse_loss(&mut tape, &p, &t).unwrap();
        let val = tape.value(loss).unwrap().to_f32_vec().unwrap()[0];
        tape.backward(loss).unwrap();
        let grad = tape
            .grad(p)
            .unwrap()
            .present()
            .unwrap()
            .to_f32_vec()
            .unwrap();

        let mut eval = Eval::new(CpuBackend::new(b.clone()));
        let eval_loss = mse_loss(
            &mut eval,
            &Tensor::from_f32(&pred_vals, &[2, 2], &b).unwrap(),
            &Tensor::from_f32(&target_vals, &[2, 2], &b).unwrap(),
        )
        .unwrap()
        .to_f32_vec()
        .unwrap()[0];
        assert!((val - eval_loss).abs() < 1e-6);

        let f = |x: &[f64]| -> Result<f64, _> {
            Ok(x.iter()
                .zip(target_vals.iter())
                .map(|(&pi, &ti)| (pi - f64::from(ti)).powi(2))
                .sum::<f64>()
                / x.len() as f64)
        };
        let p64: Vec<f64> = pred_vals.iter().map(|&v| f64::from(v)).collect();
        assert!((f64::from(val) - f(&p64).unwrap()).abs() < 1e-6);
        let num = central_diff(&p64, 1e-5, f).unwrap();
        gradients_match(&grad, &num, 1e-4, 1e-4).unwrap();
    }

    // 2. BCE
    {
        let eps = 1e-6f32;
        let mut tape = Tape::new(CpuBackend::new(b.clone()));
        let p = tape
            .leaf(Tensor::from_f32(&pred_vals, &[2, 2], &b).unwrap())
            .unwrap();
        let t = tape
            .frozen_leaf(Tensor::from_f32(&target_vals, &[2, 2], &b).unwrap())
            .unwrap();
        let loss = bce_loss(&mut tape, &p, &t, eps).unwrap();
        let val = tape.value(loss).unwrap().to_f32_vec().unwrap()[0];
        tape.backward(loss).unwrap();
        let grad = tape
            .grad(p)
            .unwrap()
            .present()
            .unwrap()
            .to_f32_vec()
            .unwrap();

        let f = |x: &[f64]| -> Result<f64, _> {
            Ok(-x
                .iter()
                .zip(target_vals.iter())
                .map(|(&pi, &ti)| {
                    let t64 = f64::from(ti);
                    t64 * pi.ln() + (1.0 - t64) * (1.0 - pi).ln()
                })
                .sum::<f64>()
                / x.len() as f64)
        };
        let p64: Vec<f64> = pred_vals.iter().map(|&v| f64::from(v)).collect();
        assert!((f64::from(val) - f(&p64).unwrap()).abs() < 1e-5);
        let num = central_diff(&p64, 1e-5, f).unwrap();
        gradients_match(&grad, &num, 1e-4, 1e-4).unwrap();
    }

    // 3. BCE with logits
    {
        let mut tape = Tape::new(CpuBackend::new(b.clone()));
        let x = tape
            .leaf(Tensor::from_f32(&logits_vals, &[2, 2], &b).unwrap())
            .unwrap();
        let t = tape
            .frozen_leaf(Tensor::from_f32(&target_vals, &[2, 2], &b).unwrap())
            .unwrap();
        let loss = bce_with_logits_loss(&mut tape, &x, &t).unwrap();
        let val = tape.value(loss).unwrap().to_f32_vec().unwrap()[0];
        tape.backward(loss).unwrap();
        let grad = tape
            .grad(x)
            .unwrap()
            .present()
            .unwrap()
            .to_f32_vec()
            .unwrap();

        let f = |xs: &[f64]| -> Result<f64, _> {
            Ok(xs
                .iter()
                .zip(target_vals.iter())
                .map(|(&xi, &ti)| xi.max(0.0) - xi * f64::from(ti) + (1.0 + (-xi.abs()).exp()).ln())
                .sum::<f64>()
                / xs.len() as f64)
        };
        let x64: Vec<f64> = logits_vals.iter().map(|&v| f64::from(v)).collect();
        assert!((f64::from(val) - f(&x64).unwrap()).abs() < 1e-5);
        let num = central_diff(&x64, 1e-5, f).unwrap();
        gradients_match(&grad, &num, 1e-4, 1e-4).unwrap();
    }

    // 4. KLDiv (prob target & log target)
    {
        let mut tape = Tape::new(CpuBackend::new(b.clone()));
        let li = tape
            .leaf(Tensor::from_f32(&log_in_vals, &[4], &b).unwrap())
            .unwrap();
        let tp = tape
            .frozen_leaf(Tensor::from_f32(&kl_target_vals, &[4], &b).unwrap())
            .unwrap();
        let loss = kl_div_loss(&mut tape, &li, &tp).unwrap();
        let val = tape.value(loss).unwrap().to_f32_vec().unwrap()[0];
        tape.backward(loss).unwrap();
        let grad = tape
            .grad(li)
            .unwrap()
            .present()
            .unwrap()
            .to_f32_vec()
            .unwrap();

        let mut eval = Eval::new(CpuBackend::new(b.clone()));
        let lt_val = kl_div_loss_log_target(
            &mut eval,
            &Tensor::from_f32(&log_in_vals, &[4], &b).unwrap(),
            &Tensor::from_f32(&log_target_vals, &[4], &b).unwrap(),
        )
        .unwrap()
        .to_f32_vec()
        .unwrap()[0];
        assert!((val - lt_val).abs() < 1e-5);

        let f = |xs: &[f64]| -> Result<f64, _> {
            Ok(xs
                .iter()
                .zip(kl_target_vals.iter())
                .map(|(&li_v, &ti)| {
                    let t64 = f64::from(ti);
                    t64 * (t64.ln() - li_v)
                })
                .sum::<f64>()
                / xs.len() as f64)
        };
        let x64: Vec<f64> = log_in_vals.iter().map(|&v| f64::from(v)).collect();
        assert!((f64::from(val) - f(&x64).unwrap()).abs() < 1e-5);
        let num = central_diff(&x64, 1e-5, f).unwrap();
        gradients_match(&grad, &num, 1e-4, 1e-4).unwrap();
    }
}

#[test]
fn rnn_eval_tape_parity_and_gradcheck() {
    let b = budget();
    let mut store = ParamStore::new();
    let rnn = Rnn::new(&mut store, "rnn", 3, 2, true, 42, &b).unwrap();
    let x_vals = [
        0.2f32, -0.4, 0.7, -0.1, 0.5, 0.3, 0.6, -0.2, 0.1, -0.5, 0.4, -0.3,
    ];
    let x_t = Tensor::from_f32(&x_vals, &[2, 2, 3], &b).unwrap();

    let mut eval = Eval::new(CpuBackend::new(b.clone()));
    let eval_out = rnn.forward(&mut eval, x_t.clone()).unwrap();
    assert_eq!(eval_out.shape(), &[2, 2, 2]);

    let mut tape = Tape::new(CpuBackend::new(b.clone()));
    let xv = tape.leaf(x_t).unwrap();
    let out = rnn.forward(&mut tape, xv).unwrap();
    assert_eq!(
        tape.value(out).unwrap().to_f32_vec().unwrap(),
        eval_out.to_f32_vec().unwrap()
    );
    let loss = tape
        .reduce_op(out, &[0, 1, 2], ReduceOp::Sum, false)
        .unwrap();
    tape.backward(loss).unwrap();
    let gx = tape
        .grad(xv)
        .unwrap()
        .present()
        .unwrap()
        .to_f32_vec()
        .unwrap();

    let x64: Vec<f64> = x_vals.iter().map(|&v| f64::from(v)).collect();
    let num = central_diff(&x64, 1e-4, |xs| {
        let xf32: Vec<f32> = xs.iter().map(|&v| v as f32).collect();
        let mut e = Eval::new(CpuBackend::new(b.clone()));
        let y = rnn.forward(&mut e, Tensor::from_f32(&xf32, &[2, 2, 3], &b)?)?;
        Ok(y.to_f32_vec()?.iter().map(|&v| f64::from(v)).sum())
    })
    .unwrap();
    gradients_match(&gx, &num, 1e-3, 1e-3).unwrap();
}

#[test]
fn lstm_eval_tape_parity_and_gradcheck() {
    let b = budget();
    let mut store = ParamStore::new();
    let lstm = Lstm::new(&mut store, "lstm", 3, 2, true, 99, &b).unwrap();
    let x_vals = [
        0.3f32, -0.2, 0.5, 0.1, -0.6, 0.4, -0.4, 0.7, -0.1, 0.2, 0.3, -0.5,
    ];
    let x_t = Tensor::from_f32(&x_vals, &[2, 2, 3], &b).unwrap();

    let mut eval = Eval::new(CpuBackend::new(b.clone()));
    let eval_out = lstm.forward(&mut eval, x_t.clone()).unwrap();
    assert_eq!(eval_out.shape(), &[2, 2, 2]);

    let mut tape = Tape::new(CpuBackend::new(b.clone()));
    let xv = tape.leaf(x_t).unwrap();
    let out = lstm.forward(&mut tape, xv).unwrap();
    assert_eq!(
        tape.value(out).unwrap().to_f32_vec().unwrap(),
        eval_out.to_f32_vec().unwrap()
    );
    let loss = tape
        .reduce_op(out, &[0, 1, 2], ReduceOp::Sum, false)
        .unwrap();
    tape.backward(loss).unwrap();
    let gx = tape
        .grad(xv)
        .unwrap()
        .present()
        .unwrap()
        .to_f32_vec()
        .unwrap();

    let x64: Vec<f64> = x_vals.iter().map(|&v| f64::from(v)).collect();
    let num = central_diff(&x64, 1e-4, |xs| {
        let xf32: Vec<f32> = xs.iter().map(|&v| v as f32).collect();
        let mut e = Eval::new(CpuBackend::new(b.clone()));
        let y = lstm.forward(&mut e, Tensor::from_f32(&xf32, &[2, 2, 3], &b)?)?;
        Ok(y.to_f32_vec()?.iter().map(|&v| f64::from(v)).sum())
    })
    .unwrap();
    gradients_match(&gx, &num, 1e-3, 1e-3).unwrap();
}

#[test]
fn gru_eval_tape_parity_and_gradcheck() {
    let b = budget();
    let mut store = ParamStore::new();
    let gru = Gru::new(&mut store, "gru", 3, 2, true, 123, &b).unwrap();
    let x_vals = [
        -0.3f32, 0.5, 0.2, 0.4, -0.1, -0.6, 0.1, 0.3, -0.4, 0.6, -0.2, 0.5,
    ];
    let x_t = Tensor::from_f32(&x_vals, &[2, 2, 3], &b).unwrap();

    let mut eval = Eval::new(CpuBackend::new(b.clone()));
    let eval_out = gru.forward(&mut eval, x_t.clone()).unwrap();
    assert_eq!(eval_out.shape(), &[2, 2, 2]);

    let mut tape = Tape::new(CpuBackend::new(b.clone()));
    let xv = tape.leaf(x_t).unwrap();
    let out = gru.forward(&mut tape, xv).unwrap();
    assert_eq!(
        tape.value(out).unwrap().to_f32_vec().unwrap(),
        eval_out.to_f32_vec().unwrap()
    );
    let loss = tape
        .reduce_op(out, &[0, 1, 2], ReduceOp::Sum, false)
        .unwrap();
    tape.backward(loss).unwrap();
    let gx = tape
        .grad(xv)
        .unwrap()
        .present()
        .unwrap()
        .to_f32_vec()
        .unwrap();

    let x64: Vec<f64> = x_vals.iter().map(|&v| f64::from(v)).collect();
    let num = central_diff(&x64, 1e-4, |xs| {
        let xf32: Vec<f32> = xs.iter().map(|&v| v as f32).collect();
        let mut e = Eval::new(CpuBackend::new(b.clone()));
        let y = gru.forward(&mut e, Tensor::from_f32(&xf32, &[2, 2, 3], &b)?)?;
        Ok(y.to_f32_vec()?.iter().map(|&v| f64::from(v)).sum())
    })
    .unwrap();
    gradients_match(&gx, &num, 1e-3, 1e-3).unwrap();
}

#[test]
fn conv3d_eval_tape_parity_and_gradcheck() {
    let b = budget();
    let mut store = ParamStore::new();
    let params = Conv3dParams {
        stride: [1, 1, 1],
        padding: [1, 0, 1],
        dilation: [1, 1, 1],
        groups: 1,
    };
    let conv = Conv3d::new(&mut store, "conv3d", 2, 3, [2, 2, 2], params, true, 77, &b).unwrap();
    let x_vals: Vec<f32> = (0..(2 * 3 * 3 * 3))
        .map(|i| ((i as f32) * 0.13 - 1.5).sin())
        .collect();
    let x_t = Tensor::from_f32(&x_vals, &[1, 2, 3, 3, 3], &b).unwrap();

    let mut eval = Eval::new(CpuBackend::new(b.clone()));
    let eval_out = conv.forward(&mut eval, x_t.clone()).unwrap();
    // D_out = (3 + 2 - 2)/1 + 1 = 4, H_out = (3 + 0 - 2)/1 + 1 = 2, W_out = (3 + 2 - 2)/1 + 1 = 4
    assert_eq!(eval_out.shape(), &[1, 3, 4, 2, 4]);

    let mut tape = Tape::new(CpuBackend::new(b.clone()));
    let xv = tape.leaf(x_t).unwrap();
    let out = conv.forward(&mut tape, xv).unwrap();
    assert_eq!(
        tape.value(out).unwrap().to_f32_vec().unwrap(),
        eval_out.to_f32_vec().unwrap()
    );
    let loss = tape
        .reduce_op(out, &[0, 1, 2, 3, 4], ReduceOp::Sum, false)
        .unwrap();
    tape.backward(loss).unwrap();
    let gx = tape
        .grad(xv)
        .unwrap()
        .present()
        .unwrap()
        .to_f32_vec()
        .unwrap();

    let x64: Vec<f64> = x_vals.iter().map(|&v| f64::from(v)).collect();
    let num = central_diff(&x64, 1e-3, |xs| {
        let xf32: Vec<f32> = xs.iter().map(|&v| v as f32).collect();
        let mut e = Eval::new(CpuBackend::new(b.clone()));
        let y = conv.forward(&mut e, Tensor::from_f32(&xf32, &[1, 2, 3, 3, 3], &b)?)?;
        Ok(y.to_f32_vec()?.iter().map(|&v| f64::from(v)).sum())
    })
    .unwrap();
    gradients_match(&gx, &num, 1e-2, 1e-2).unwrap();
}
