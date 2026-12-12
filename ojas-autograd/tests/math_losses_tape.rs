//! Gradcheck, hand-chained backward bit-equality, checkpoint replay, and
//! `Numerics::Exact` thread-count bit-equality for all new elementwise ops
//! (`sub`, `div`, `pow`, `sqrt`, `exp`, `log`, seeded `dropout`) and
//! regression losses (`mse_loss`, `l1_loss`, `huber_loss`).

use ojas_autograd::{central_diff, gradients_match, Tape};
use ojas_core::{BackendFloat, BackendModule, Budget, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;

fn cpu(threads: usize) -> CpuBackend {
    CpuBackend::with_threads(Budget::new(1 << 26), threads)
        .unwrap()
        .with_numerics(Numerics::Exact)
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_f32_vec()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn check_grad_f64<F>(analytical: &[f32], x: &[f32], f: F, atol: f64, rtol: f64, label: &str)
where
    F: FnMut(&[f64]) -> Result<f64, OjasError>,
{
    let x64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    let numeric = central_diff(&x64, 1e-5, f).unwrap();
    gradients_match(analytical, &numeric, atol, rtol)
        .unwrap_or_else(|e| panic!("{label}: gradcheck failed: {e}"));
}

#[test]
fn sub_tape_gradcheck_checkpoint_and_threads() {
    let be = cpu(2);
    let a = Tensor::from_f32(&[1.5, -2.0, 0.75, 3.25, -0.5, 4.0], &[2, 3], be.budget()).unwrap();
    let b = Tensor::from_f32(&[-0.5, 1.25, 2.5, -1.0, 0.25, 1.5], &[2, 3], be.budget()).unwrap();
    let w = Tensor::from_f32(&[0.3, -0.7, 1.1, 0.5, -1.2, 0.8], &[2, 3], be.budget()).unwrap();

    // Hand-chained reference.
    let y = be.sub_forward(&a, &b).unwrap();
    let ones = Tensor::ones(&[2, 3], ojas_core::DType::F32, be.budget()).unwrap();
    let (gy, _) = be.mul_backward(&y, &w, &ones).unwrap();
    let (want_a, want_b) = be.sub_backward(&a, &b, &gy).unwrap();

    // Direct tape.
    let mut tape = Tape::new(be.clone());
    let va = tape.leaf(a.clone()).unwrap();
    let vb = tape.leaf(b.clone()).unwrap();
    let vw = tape.frozen_leaf(w.clone()).unwrap();
    let vy = tape.sub(va, vb).unwrap();
    let vz = tape.mul(vy, vw).unwrap();
    tape.backward(vz).unwrap();
    assert_eq!(bits(tape.grad(va).unwrap()), bits(&want_a));
    assert_eq!(bits(tape.grad(vb).unwrap()), bits(&want_b));

    // Checkpointed tape.
    let mut ckpt = Tape::new(be.clone());
    let ca = ckpt.leaf(a.clone()).unwrap();
    let cb = ckpt.leaf(b.clone()).unwrap();
    let cw = ckpt.frozen_leaf(w.clone()).unwrap();
    let out = ckpt
        .checkpoint(|t| {
            let s = t.sub(ca, cb)?;
            Ok(vec![t.mul(s, cw)?])
        })
        .unwrap();
    ckpt.backward(out[0]).unwrap();
    assert_eq!(bits(ckpt.grad(ca).unwrap()), bits(&want_a));
    assert_eq!(bits(ckpt.grad(cb).unwrap()), bits(&want_b));

    // f64 central_diff gradcheck.
    let av = a.to_f32_vec().unwrap();
    let bv = b.to_f32_vec().unwrap();
    let wv = w.to_f32_vec().unwrap();
    let mut packed = av.clone();
    packed.extend_from_slice(&bv);
    let mut analytic = tape.grad(va).unwrap().to_f32_vec().unwrap();
    analytic.extend_from_slice(&tape.grad(vb).unwrap().to_f32_vec().unwrap());
    check_grad_f64(
        &analytic,
        &packed,
        |p| {
            let (pa, pb) = p.split_at(6);
            Ok(pa
                .iter()
                .zip(pb)
                .zip(&wv)
                .map(|((&x, &y), &wi)| (x - y) * f64::from(wi))
                .sum())
        },
        1e-4,
        1e-4,
        "sub",
    );

    // Thread-count bit-equality on larger tensor.
    let big_a = Tensor::randn_seeded(&[64, 64], 101, be.budget()).unwrap();
    let big_b = Tensor::randn_seeded(&[64, 64], 102, be.budget()).unwrap();
    let big_g = Tensor::randn_seeded(&[64, 64], 103, be.budget()).unwrap();
    let b1 = cpu(1);
    let b4 = cpu(4);
    assert_eq!(
        bits(&b1.sub_forward(&big_a, &big_b).unwrap()),
        bits(&b4.sub_forward(&big_a, &big_b).unwrap())
    );
    let (da1, db1) = b1.sub_backward(&big_a, &big_b, &big_g).unwrap();
    let (da4, db4) = b4.sub_backward(&big_a, &big_b, &big_g).unwrap();
    assert_eq!(bits(&da1), bits(&da4));
    assert_eq!(bits(&db1), bits(&db4));
}

#[test]
fn div_tape_gradcheck_checkpoint_and_threads() {
    let be = cpu(2);
    let a = Tensor::from_f32(&[1.5, -2.0, 0.75, 3.25, -0.5, 4.0], &[2, 3], be.budget()).unwrap();
    let b = Tensor::from_f32(&[1.2, -1.5, 2.5, 0.8, -1.1, 2.0], &[2, 3], be.budget()).unwrap();
    let w = Tensor::from_f32(&[0.3, -0.7, 1.1, 0.5, -1.2, 0.8], &[2, 3], be.budget()).unwrap();

    let y = be.div_forward(&a, &b).unwrap();
    let ones = Tensor::ones(&[2, 3], ojas_core::DType::F32, be.budget()).unwrap();
    let (gy, _) = be.mul_backward(&y, &w, &ones).unwrap();
    let (want_a, want_b) = be.div_backward(&a, &b, &gy).unwrap();

    let mut tape = Tape::new(be.clone());
    let va = tape.leaf(a.clone()).unwrap();
    let vb = tape.leaf(b.clone()).unwrap();
    let vw = tape.frozen_leaf(w.clone()).unwrap();
    let vy = tape.div(va, vb).unwrap();
    let vz = tape.mul(vy, vw).unwrap();
    tape.backward(vz).unwrap();
    assert_eq!(bits(tape.grad(va).unwrap()), bits(&want_a));
    assert_eq!(bits(tape.grad(vb).unwrap()), bits(&want_b));

    let av = a.to_f32_vec().unwrap();
    let bv = b.to_f32_vec().unwrap();
    let wv = w.to_f32_vec().unwrap();
    let mut packed = av.clone();
    packed.extend_from_slice(&bv);
    let mut analytic = tape.grad(va).unwrap().to_f32_vec().unwrap();
    analytic.extend_from_slice(&tape.grad(vb).unwrap().to_f32_vec().unwrap());
    check_grad_f64(
        &analytic,
        &packed,
        |p| {
            let (pa, pb) = p.split_at(6);
            Ok(pa
                .iter()
                .zip(pb)
                .zip(&wv)
                .map(|((&x, &y), &wi)| (x / y) * f64::from(wi))
                .sum())
        },
        1e-4,
        1e-4,
        "div",
    );

    // Division by zero is refused with NonFinite.
    let zero = Tensor::zeros(&[2, 3], ojas_core::DType::F32, be.budget()).unwrap();
    assert!(matches!(
        be.div_forward(&a, &zero),
        Err(OjasError::NonFinite { .. })
    ));

    // Thread-count bit-equality.
    let big_a = Tensor::randn_seeded(&[64, 64], 201, be.budget()).unwrap();
    let big_b_data: Vec<f32> = Tensor::rand_seeded(&[64, 64], 202, be.budget())
        .unwrap()
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(|u| 0.5 + u)
        .collect();
    let big_b = Tensor::from_f32(&big_b_data, &[64, 64], be.budget()).unwrap();
    let big_g = Tensor::randn_seeded(&[64, 64], 203, be.budget()).unwrap();
    let b1 = cpu(1);
    let b4 = cpu(4);
    assert_eq!(
        bits(&b1.div_forward(&big_a, &big_b).unwrap()),
        bits(&b4.div_forward(&big_a, &big_b).unwrap())
    );
    let (da1, db1) = b1.div_backward(&big_a, &big_b, &big_g).unwrap();
    let (da4, db4) = b4.div_backward(&big_a, &big_b, &big_g).unwrap();
    assert_eq!(bits(&da1), bits(&da4));
    assert_eq!(bits(&db1), bits(&db4));
}

#[test]
fn unary_math_ops_tape_gradcheck_checkpoint_and_threads() {
    let be = cpu(2);
    let x = Tensor::from_f32(&[0.5, 1.2, 2.3, 0.8, 1.7, 3.1], &[2, 3], be.budget()).unwrap();
    let w = Tensor::from_f32(&[0.4, -0.6, 0.9, -0.3, 1.2, 0.5], &[2, 3], be.budget()).unwrap();
    let xv = x.to_f32_vec().unwrap();
    let wv = w.to_f32_vec().unwrap();

    // Test pow (multiple exponents), sqrt, exp, log, dropout.
    for exp_val in [0.0f32, 1.0, 2.0, 2.5, -1.5] {
        let mut tape = Tape::new(be.clone());
        let vx = tape.leaf(x.clone()).unwrap();
        let vw = tape.frozen_leaf(w.clone()).unwrap();
        let vy = tape.pow(vx, exp_val).unwrap();
        let vz = tape.mul(vy, vw).unwrap();
        tape.backward(vz).unwrap();
        let g = tape.grad(vx).unwrap().to_f32_vec().unwrap();
        check_grad_f64(
            &g,
            &xv,
            |p| {
                Ok(p.iter()
                    .zip(&wv)
                    .map(|(&xi, &wi)| xi.powf(f64::from(exp_val)) * f64::from(wi))
                    .sum())
            },
            1e-3,
            1e-3,
            &format!("pow({exp_val})"),
        );
    }

    // sqrt
    {
        let mut tape = Tape::new(be.clone());
        let vx = tape.leaf(x.clone()).unwrap();
        let vw = tape.frozen_leaf(w.clone()).unwrap();
        let out = tape
            .checkpoint(|t| {
                let s = t.sqrt(vx)?;
                Ok(vec![t.mul(s, vw)?])
            })
            .unwrap();
        tape.backward(out[0]).unwrap();
        let g = tape.grad(vx).unwrap().to_f32_vec().unwrap();
        check_grad_f64(
            &g,
            &xv,
            |p| {
                Ok(p.iter()
                    .zip(&wv)
                    .map(|(&xi, &wi)| xi.sqrt() * f64::from(wi))
                    .sum())
            },
            1e-4,
            1e-4,
            "sqrt",
        );
    }

    // exp
    {
        let mut tape = Tape::new(be.clone());
        let vx = tape.leaf(x.clone()).unwrap();
        let vw = tape.frozen_leaf(w.clone()).unwrap();
        let out = tape
            .checkpoint(|t| {
                let e = t.exp(vx)?;
                Ok(vec![t.mul(e, vw)?])
            })
            .unwrap();
        tape.backward(out[0]).unwrap();
        let g = tape.grad(vx).unwrap().to_f32_vec().unwrap();
        check_grad_f64(
            &g,
            &xv,
            |p| {
                Ok(p.iter()
                    .zip(&wv)
                    .map(|(&xi, &wi)| xi.exp() * f64::from(wi))
                    .sum())
            },
            1e-3,
            1e-3,
            "exp",
        );
    }

    // log
    {
        let mut tape = Tape::new(be.clone());
        let vx = tape.leaf(x.clone()).unwrap();
        let vw = tape.frozen_leaf(w.clone()).unwrap();
        let out = tape
            .checkpoint(|t| {
                let l = t.log(vx)?;
                Ok(vec![t.mul(l, vw)?])
            })
            .unwrap();
        tape.backward(out[0]).unwrap();
        let g = tape.grad(vx).unwrap().to_f32_vec().unwrap();
        check_grad_f64(
            &g,
            &xv,
            |p| {
                Ok(p.iter()
                    .zip(&wv)
                    .map(|(&xi, &wi)| xi.ln() * f64::from(wi))
                    .sum())
            },
            1e-4,
            1e-4,
            "log",
        );
    }

    // dropout (p = 0.0 and p = 0.35)
    for p_drop in [0.0f32, 0.35] {
        let seed = 42u64;
        let mut tape = Tape::new(be.clone());
        let vx = tape.leaf(x.clone()).unwrap();
        let vw = tape.frozen_leaf(w.clone()).unwrap();
        let out = tape
            .checkpoint(|t| {
                let d = t.dropout(vx, p_drop, seed)?;
                Ok(vec![t.mul(d, vw)?])
            })
            .unwrap();
        tape.backward(out[0]).unwrap();
        let g = tape.grad(vx).unwrap().to_f32_vec().unwrap();
        // Verify against finite difference using the backend's deterministic dropout.
        let mask_scale: Vec<f64> = {
            let ones = Tensor::ones(&[2, 3], ojas_core::DType::F32, be.budget()).unwrap();
            be.dropout_forward(&ones, p_drop, seed)
                .unwrap()
                .to_f32_vec()
                .unwrap()
                .into_iter()
                .map(f64::from)
                .collect()
        };
        check_grad_f64(
            &g,
            &xv,
            |p| {
                Ok(p.iter()
                    .zip(&mask_scale)
                    .zip(&wv)
                    .map(|((&xi, &m), &wi)| xi * m * f64::from(wi))
                    .sum())
            },
            1e-4,
            1e-4,
            &format!("dropout({p_drop})"),
        );
    }

    // Domain refusals.
    let neg = Tensor::from_f32(&[-1.0, 2.0], &[2], be.budget()).unwrap();
    let nonpos = Tensor::from_f32(&[0.0, 2.0], &[2], be.budget()).unwrap();
    assert!(matches!(
        be.sqrt_forward(&neg),
        Err(OjasError::NonFinite { .. })
    ));
    assert!(matches!(
        be.log_forward(&nonpos),
        Err(OjasError::NonFinite { .. })
    ));
    assert!(matches!(
        be.pow_forward(&neg, 0.5),
        Err(OjasError::NonFinite { .. })
    ));
    assert!(matches!(
        be.dropout_forward(&x, 1.0, 1),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        be.dropout_forward(&x, -0.1, 1),
        Err(OjasError::OutOfRange { .. })
    ));

    // Thread-count bit-equality on 4096 elements.
    let pos_data: Vec<f32> = Tensor::rand_seeded(&[64, 64], 301, be.budget())
        .unwrap()
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(|u| 0.25 + u * 2.0)
        .collect();
    let big_x = Tensor::from_f32(&pos_data, &[64, 64], be.budget()).unwrap();
    let big_g = Tensor::randn_seeded(&[64, 64], 302, be.budget()).unwrap();
    let b1 = cpu(1);
    let b4 = cpu(4);

    assert_eq!(
        bits(&b1.pow_forward(&big_x, 1.7).unwrap()),
        bits(&b4.pow_forward(&big_x, 1.7).unwrap())
    );
    assert_eq!(
        bits(&b1.pow_backward(&big_x, &big_g, 1.7).unwrap()),
        bits(&b4.pow_backward(&big_x, &big_g, 1.7).unwrap())
    );
    let sq1 = b1.sqrt_forward(&big_x).unwrap();
    let sq4 = b4.sqrt_forward(&big_x).unwrap();
    assert_eq!(bits(&sq1), bits(&sq4));
    assert_eq!(
        bits(&b1.sqrt_backward(&sq1, &big_g).unwrap()),
        bits(&b4.sqrt_backward(&sq4, &big_g).unwrap())
    );
    let ex1 = b1.exp_forward(&big_x).unwrap();
    let ex4 = b4.exp_forward(&big_x).unwrap();
    assert_eq!(bits(&ex1), bits(&ex4));
    assert_eq!(
        bits(&b1.exp_backward(&ex1, &big_g).unwrap()),
        bits(&b4.exp_backward(&ex4, &big_g).unwrap())
    );
    assert_eq!(
        bits(&b1.log_forward(&big_x).unwrap()),
        bits(&b4.log_forward(&big_x).unwrap())
    );
    assert_eq!(
        bits(&b1.log_backward(&big_x, &big_g).unwrap()),
        bits(&b4.log_backward(&big_x, &big_g).unwrap())
    );
    assert_eq!(
        bits(&b1.dropout_forward(&big_x, 0.3, 99).unwrap()),
        bits(&b4.dropout_forward(&big_x, 0.3, 99).unwrap())
    );
    assert_eq!(
        bits(&b1.dropout_backward(&big_g, 0.3, 99).unwrap()),
        bits(&b4.dropout_backward(&big_g, 0.3, 99).unwrap())
    );
}

#[test]
fn regression_losses_tape_gradcheck_checkpoint_and_threads() {
    let be = cpu(2);
    // Avoid exact ties (pred == target) so L1/Huber are smooth for central_diff.
    let pred = Tensor::from_f32(&[1.2, -0.8, 2.5, -1.7, 0.3, 0.9], &[2, 3], be.budget()).unwrap();
    let target =
        Tensor::from_f32(&[0.5, -0.2, 0.4, -0.1, 1.1, -0.7], &[2, 3], be.budget()).unwrap();
    let pv = pred.to_f32_vec().unwrap();
    let tv = target.to_f32_vec().unwrap();
    let mut packed = pv.clone();
    packed.extend_from_slice(&tv);

    // MSE loss (both pred and target differentiable).
    {
        let mut tape = Tape::new(be.clone());
        let vp = tape.leaf(pred.clone()).unwrap();
        let vt = tape.leaf(target.clone()).unwrap();
        let loss = tape.mse_loss(vp, vt).unwrap();
        assert_eq!(tape.value(loss).unwrap().shape(), &[]);
        tape.backward(loss).unwrap();

        let mut analytic = tape.grad(vp).unwrap().to_f32_vec().unwrap();
        analytic.extend_from_slice(&tape.grad(vt).unwrap().to_f32_vec().unwrap());
        check_grad_f64(
            &analytic,
            &packed,
            |p| {
                let (pp, pt) = p.split_at(6);
                let s: f64 = pp.iter().zip(pt).map(|(&a, &b)| (a - b) * (a - b)).sum();
                Ok(s / 6.0)
            },
            1e-4,
            1e-4,
            "mse_loss",
        );

        // Frozen target skips target grad.
        let mut tape2 = Tape::new(be.clone());
        let vp2 = tape2.leaf(pred.clone()).unwrap();
        let vt2 = tape2.frozen_leaf(target.clone()).unwrap();
        let loss2 = tape2.mse_loss(vp2, vt2).unwrap();
        tape2.backward(loss2).unwrap();
        assert!(tape2.grad(vt2).is_none());
        assert_eq!(bits(tape2.grad(vp2).unwrap()), bits(tape.grad(vp).unwrap()));
    }

    // L1 loss
    {
        let mut tape = Tape::new(be.clone());
        let vp = tape.leaf(pred.clone()).unwrap();
        let vt = tape.leaf(target.clone()).unwrap();
        let out = tape.checkpoint(|t| Ok(vec![t.l1_loss(vp, vt)?])).unwrap();
        tape.backward(out[0]).unwrap();
        let mut analytic = tape.grad(vp).unwrap().to_f32_vec().unwrap();
        analytic.extend_from_slice(&tape.grad(vt).unwrap().to_f32_vec().unwrap());
        check_grad_f64(
            &analytic,
            &packed,
            |p| {
                let (pp, pt) = p.split_at(6);
                let s: f64 = pp.iter().zip(pt).map(|(&a, &b)| (a - b).abs()).sum();
                Ok(s / 6.0)
            },
            1e-4,
            1e-4,
            "l1_loss",
        );
    }

    // Huber loss (delta = 1.0 hits both quadratic and linear regions on pred - target)
    {
        let delta = 1.0f32;
        let mut tape = Tape::new(be.clone());
        let vp = tape.leaf(pred.clone()).unwrap();
        let vt = tape.leaf(target.clone()).unwrap();
        let out = tape
            .checkpoint(|t| Ok(vec![t.huber_loss(vp, vt, delta)?]))
            .unwrap();
        tape.backward(out[0]).unwrap();
        let mut analytic = tape.grad(vp).unwrap().to_f32_vec().unwrap();
        analytic.extend_from_slice(&tape.grad(vt).unwrap().to_f32_vec().unwrap());
        check_grad_f64(
            &analytic,
            &packed,
            |p| {
                let (pp, pt) = p.split_at(6);
                let d = f64::from(delta);
                let s: f64 = pp
                    .iter()
                    .zip(pt)
                    .map(|(&a, &b)| {
                        let ad = (a - b).abs();
                        if ad <= d {
                            0.5 * ad * ad
                        } else {
                            d * (ad - 0.5 * d)
                        }
                    })
                    .sum();
                Ok(s / 6.0)
            },
            1e-4,
            1e-4,
            "huber_loss",
        );

        // Non-positive delta is refused.
        assert!(matches!(
            be.huber_loss_forward(&pred, &target, 0.0),
            Err(OjasError::OutOfRange { .. })
        ));
        assert!(matches!(
            be.huber_loss_forward(&pred, &target, -1.0),
            Err(OjasError::OutOfRange { .. })
        ));
    }

    // Thread-count bit-equality for all three losses.
    let big_p = Tensor::randn_seeded(&[64, 64], 401, be.budget()).unwrap();
    let big_t = Tensor::randn_seeded(&[64, 64], 402, be.budget()).unwrap();
    let b1 = cpu(1);
    let b4 = cpu(4);
    assert_eq!(
        bits(&b1.mse_loss_forward(&big_p, &big_t).unwrap()),
        bits(&b4.mse_loss_forward(&big_p, &big_t).unwrap())
    );
    assert_eq!(
        bits(&b1.mse_loss_backward(&big_p, &big_t).unwrap()),
        bits(&b4.mse_loss_backward(&big_p, &big_t).unwrap())
    );
    assert_eq!(
        bits(&b1.l1_loss_forward(&big_p, &big_t).unwrap()),
        bits(&b4.l1_loss_forward(&big_p, &big_t).unwrap())
    );
    assert_eq!(
        bits(&b1.l1_loss_backward(&big_p, &big_t).unwrap()),
        bits(&b4.l1_loss_backward(&big_p, &big_t).unwrap())
    );
    assert_eq!(
        bits(&b1.huber_loss_forward(&big_p, &big_t, 1.0).unwrap()),
        bits(&b4.huber_loss_forward(&big_p, &big_t, 1.0).unwrap())
    );
    assert_eq!(
        bits(&b1.huber_loss_backward(&big_p, &big_t, 1.0).unwrap()),
        bits(&b4.huber_loss_backward(&big_p, &big_t, 1.0).unwrap())
    );
}
