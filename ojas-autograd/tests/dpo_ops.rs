//! Gradcheck, hand-chained backward bit-equality, checkpoint replay, extreme-magnitude
//! stability, and `Numerics::Exact` thread-count bit-equality for the native DPO ops:
//! `Tape::log_sigmoid`, `Tape::softplus`, and `Tape::sequence_log_probs`.

use ojas_autograd::{central_diff, gradients_match, Tape, Var};
use ojas_core::{Backend, BackendFloat, BackendModule, Budget, DType, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;

fn cpu_exact(threads: usize) -> CpuBackend {
    CpuBackend::with_threads(Budget::new(1 << 26), threads)
        .unwrap()
        .with_numerics(Numerics::Exact)
}

fn cpu_fast(threads: usize) -> CpuBackend {
    CpuBackend::with_threads(Budget::new(1 << 26), threads)
        .unwrap()
        .with_numerics(Numerics::Fast)
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_f32_vec()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn grad<B: Backend>(tape: &Tape<B>, var: Var) -> &Tensor {
    tape.grad(var)
        .unwrap()
        .present()
        .expect("the backward walk computed this gradient")
}

fn backward_ones<B: Backend>(tape: &mut Tape<B>, root: Var) {
    let shape = tape.value(root).unwrap().shape().to_vec();
    let ones = Tensor::ones(&shape, DType::F32, tape.backend().budget()).unwrap();
    tape.backward_with_grad(root, ones).unwrap();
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

fn log_sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        -(-x).exp().ln_1p()
    } else {
        x - x.exp().ln_1p()
    }
}

fn softplus_f64(x: f64) -> f64 {
    if x >= 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

fn seq_log_probs_f64(logits: &[f64], vocab: usize, targets: &[u32], ignore: Option<u32>) -> f64 {
    let mut total = 0.0f64;
    for (r, &t) in targets.iter().enumerate() {
        if ignore == Some(t) {
            continue;
        }
        let row = &logits[r * vocab..(r + 1) * vocab];
        let mx = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum_exp: f64 = row.iter().map(|&v| (v - mx).exp()).sum();
        total += row[t as usize] - (mx + sum_exp.ln());
    }
    total
}

#[test]
fn log_sigmoid_gradcheck_checkpoint_and_extremes() {
    let be = cpu_exact(2);
    let x = Tensor::from_f32(&[-5.0, -1.5, -0.25, 0.0, 0.5, 4.0], &[2, 3], be.budget()).unwrap();
    let w = Tensor::from_f32(&[0.3, -0.7, 1.1, 0.5, -1.2, 0.8], &[2, 3], be.budget()).unwrap();

    // Hand-chained reference.
    let y = be.log_sigmoid_forward(&x).unwrap();
    let ones = Tensor::ones(&[2, 3], DType::F32, be.budget()).unwrap();
    let (gy, _) = be.mul_backward(&y, &w, &ones).unwrap();
    let want_x = be.log_sigmoid_backward(&x, &gy).unwrap();

    // Direct tape.
    let mut tape = Tape::new(be.clone());
    let vx = tape.leaf(x.clone()).unwrap();
    let vw = tape.frozen_leaf(w.clone()).unwrap();
    let vy = tape.log_sigmoid(vx).unwrap();
    let vz = tape.mul(vy, vw).unwrap();
    backward_ones(&mut tape, vz);
    assert_eq!(bits(grad(&tape, vx)), bits(&want_x));

    // Checkpointed tape.
    let mut ckpt = Tape::new(be.clone());
    let cx = ckpt.leaf(x.clone()).unwrap();
    let cw = ckpt.frozen_leaf(w.clone()).unwrap();
    let out = ckpt
        .checkpoint(|t| {
            let ls = t.log_sigmoid(cx)?;
            Ok(vec![t.mul(ls, cw)?])
        })
        .unwrap();
    backward_ones(&mut ckpt, out[0]);
    assert_eq!(bits(grad(&ckpt, cx)), bits(&want_x));

    // f64 central_diff gradcheck.
    let xv = x.to_f32_vec().unwrap();
    let wv = w.to_f32_vec().unwrap();
    let analytic = grad(&tape, vx).to_f32_vec().unwrap();
    check_grad_f64(
        &analytic,
        &xv,
        |p| {
            Ok(p.iter()
                .zip(&wv)
                .map(|(&xi, &wi)| log_sigmoid_f64(xi) * f64::from(wi))
                .sum())
        },
        1e-4,
        1e-4,
        "log_sigmoid",
    );

    // Extreme magnitudes stay finite and accurate (no overflow/NaN).
    let ext = Tensor::from_f32(&[-1000.0, -80.0, 80.0, 1000.0], &[4], be.budget()).unwrap();
    for backend in [cpu_exact(1), cpu_fast(2)] {
        let mut t = Tape::new(backend);
        let vx = t.leaf(ext.clone()).unwrap();
        let vy = t.log_sigmoid(vx).unwrap();
        let vals = t.value(vy).unwrap().to_f32_vec().unwrap();
        assert!((vals[0] - (-1000.0)).abs() < 1e-4);
        assert!((vals[1] - (-80.0)).abs() < 1e-4);
        assert!(vals[2].abs() < 1e-6);
        assert_eq!(vals[3], 0.0);
        backward_ones(&mut t, vy);
        let gx = grad(&t, vx).to_f32_vec().unwrap();
        assert!((gx[0] - 1.0).abs() < 1e-6);
        assert!((gx[1] - 1.0).abs() < 1e-6);
        assert!(gx[2].abs() < 1e-6);
        assert_eq!(gx[3], 0.0);
    }

    // Exact mode bit-equality across thread counts.
    let big_x = Tensor::randn_seeded(&[64, 64], 201, 0, be.budget()).unwrap();
    let big_g = Tensor::randn_seeded(&[64, 64], 202, 0, be.budget()).unwrap();
    let b1 = cpu_exact(1);
    let b4 = cpu_exact(4);
    assert_eq!(
        bits(&b1.log_sigmoid_forward(&big_x).unwrap()),
        bits(&b4.log_sigmoid_forward(&big_x).unwrap())
    );
    assert_eq!(
        bits(&b1.log_sigmoid_backward(&big_x, &big_g).unwrap()),
        bits(&b4.log_sigmoid_backward(&big_x, &big_g).unwrap())
    );
}

#[test]
fn softplus_gradcheck_checkpoint_and_extremes() {
    let be = cpu_exact(2);
    let x = Tensor::from_f32(&[-4.0, -1.0, -0.25, 0.0, 0.75, 5.0], &[2, 3], be.budget()).unwrap();
    let w = Tensor::from_f32(&[0.4, -0.6, 1.2, -0.3, 0.9, -0.5], &[2, 3], be.budget()).unwrap();

    // Hand-chained reference.
    let y = be.softplus_forward(&x).unwrap();
    let ones = Tensor::ones(&[2, 3], DType::F32, be.budget()).unwrap();
    let (gy, _) = be.mul_backward(&y, &w, &ones).unwrap();
    let want_x = be.softplus_backward(&x, &gy).unwrap();

    // Direct tape.
    let mut tape = Tape::new(be.clone());
    let vx = tape.leaf(x.clone()).unwrap();
    let vw = tape.frozen_leaf(w.clone()).unwrap();
    let vy = tape.softplus(vx).unwrap();
    let vz = tape.mul(vy, vw).unwrap();
    backward_ones(&mut tape, vz);
    assert_eq!(bits(grad(&tape, vx)), bits(&want_x));

    // Checkpointed tape.
    let mut ckpt = Tape::new(be.clone());
    let cx = ckpt.leaf(x.clone()).unwrap();
    let cw = ckpt.frozen_leaf(w.clone()).unwrap();
    let out = ckpt
        .checkpoint(|t| {
            let sp = t.softplus(cx)?;
            Ok(vec![t.mul(sp, cw)?])
        })
        .unwrap();
    backward_ones(&mut ckpt, out[0]);
    assert_eq!(bits(grad(&ckpt, cx)), bits(&want_x));

    // f64 central_diff gradcheck.
    let xv = x.to_f32_vec().unwrap();
    let wv = w.to_f32_vec().unwrap();
    let analytic = grad(&tape, vx).to_f32_vec().unwrap();
    check_grad_f64(
        &analytic,
        &xv,
        |p| {
            Ok(p.iter()
                .zip(&wv)
                .map(|(&xi, &wi)| softplus_f64(xi) * f64::from(wi))
                .sum())
        },
        1e-4,
        1e-4,
        "softplus",
    );

    // Extreme magnitudes stay finite and accurate (no overflow/NaN).
    let ext = Tensor::from_f32(&[-1000.0, -80.0, 80.0, 1000.0], &[4], be.budget()).unwrap();
    for backend in [cpu_exact(1), cpu_fast(2)] {
        let mut t = Tape::new(backend);
        let vx = t.leaf(ext.clone()).unwrap();
        let vy = t.softplus(vx).unwrap();
        let vals = t.value(vy).unwrap().to_f32_vec().unwrap();
        assert_eq!(vals[0], 0.0);
        assert!(vals[1].abs() < 1e-6);
        assert!((vals[2] - 80.0).abs() < 1e-4);
        assert!((vals[3] - 1000.0).abs() < 1e-4);
        backward_ones(&mut t, vy);
        let gx = grad(&t, vx).to_f32_vec().unwrap();
        assert_eq!(gx[0], 0.0);
        assert!(gx[1].abs() < 1e-6);
        assert!((gx[2] - 1.0).abs() < 1e-6);
        assert!((gx[3] - 1.0).abs() < 1e-6);
    }

    // Exact mode bit-equality across thread counts.
    let big_x = Tensor::randn_seeded(&[64, 64], 203, 0, be.budget()).unwrap();
    let big_g = Tensor::randn_seeded(&[64, 64], 204, 0, be.budget()).unwrap();
    let b1 = cpu_exact(1);
    let b4 = cpu_exact(4);
    assert_eq!(
        bits(&b1.softplus_forward(&big_x).unwrap()),
        bits(&b4.softplus_forward(&big_x).unwrap())
    );
    assert_eq!(
        bits(&b1.softplus_backward(&big_x, &big_g).unwrap()),
        bits(&b4.softplus_backward(&big_x, &big_g).unwrap())
    );
}

#[test]
fn sequence_log_probs_gradcheck_ignore_index_and_checkpoint() {
    let be = cpu_exact(2);
    let vocab = 5;
    let logits_data = vec![
        0.5, -0.2, 1.1, -0.8, 0.3, // row 0 (ignored)
        -0.4, 1.3, 0.2, 0.9, -1.1, // row 1 (target 1)
        0.7, -0.5, -0.1, 1.5, 0.4, // row 2 (target 3)
        -1.2, 0.8, 0.6, -0.3, 1.0, // row 3 (ignored)
    ];
    let targets_data = vec![99u32, 1, 3, 99];
    let logits = Tensor::from_f32(&logits_data, &[4, vocab], be.budget()).unwrap();
    let targets = Tensor::from_u32(&targets_data, &[4], be.budget()).unwrap();
    let ignore = Some(99u32);

    // Direct tape with non-unit upstream scale (-0.75) to test grad_output propagation.
    let mut tape = Tape::new(be.clone());
    let vl = tape.leaf(logits.clone()).unwrap();
    let vlp = tape
        .sequence_log_probs(vl, targets.clone(), ignore)
        .unwrap();
    assert_eq!(tape.value(vlp).unwrap().shape(), &[4]);
    let vlp_sum = tape.reduce_sum(vlp, 0).unwrap();
    let scaled = tape.scale(vlp_sum, -0.75).unwrap();
    tape.backward(scaled).unwrap();

    // Checkpointed tape matches bit-for-bit.
    let mut ckpt = Tape::new(be.clone());
    let cl = ckpt.leaf(logits.clone()).unwrap();
    let out = ckpt
        .checkpoint(|t| {
            let lp = t.sequence_log_probs(cl, targets.clone(), ignore)?;
            let lp_sum = t.reduce_sum(lp, 0)?;
            Ok(vec![t.scale(lp_sum, -0.75)?])
        })
        .unwrap();
    ckpt.backward(out[0]).unwrap();
    assert_eq!(bits(grad(&tape, vl)), bits(grad(&ckpt, cl)));

    // Ignored rows have exact zero gradients.
    let analytic = grad(&tape, vl).to_f32_vec().unwrap();
    for c in 0..vocab {
        assert_eq!(analytic[c], 0.0, "ignored row 0 col {c} must have 0 grad");
        assert_eq!(
            analytic[3 * vocab + c],
            0.0,
            "ignored row 3 col {c} must have 0 grad"
        );
    }

    // f64 central_diff gradcheck.
    check_grad_f64(
        &analytic,
        &logits_data,
        |p| Ok(-0.75 * seq_log_probs_f64(p, vocab, &targets_data, ignore)),
        1e-4,
        1e-4,
        "sequence_log_probs",
    );

    // All-ignored sequence returns exact 0.0 per row with zero gradients (does not error).
    let all_ignored = Tensor::from_u32(&[99, 99, 99, 99], &[4], be.budget()).unwrap();
    let mut t0 = Tape::new(be.clone());
    let vl0 = t0.leaf(logits.clone()).unwrap();
    let lp0 = t0.sequence_log_probs(vl0, all_ignored, ignore).unwrap();
    assert_eq!(
        t0.value(lp0).unwrap().to_f32_vec().unwrap(),
        vec![0.0, 0.0, 0.0, 0.0]
    );
    let lp0_sum = t0.reduce_sum(lp0, 0).unwrap();
    t0.backward(lp0_sum).unwrap();
    assert!(grad(&t0, vl0)
        .to_f32_vec()
        .unwrap()
        .iter()
        .all(|&g| g == 0.0));
}

#[test]
fn composed_dpo_loss_gradcheck_on_single_tape() {
    let be = cpu_exact(2);
    let vocab = 4;
    let chosen_logits = vec![
        0.2, 0.8, -0.3, 0.1, //
        -0.5, 0.4, 1.0, -0.2,
    ];
    let rejected_logits = vec![
        0.6, -0.4, 0.3, 0.5, //
        0.1, 0.2, -0.6, 0.7, //
        -0.2, 0.9, 0.4, -0.8,
    ];
    let chosen_targets = vec![1u32, 2];
    let rejected_targets = vec![0u32, 3, 1];
    let beta = 0.25f32;
    let ref_margin = -0.35f32;

    let lc_t = Tensor::from_f32(&chosen_logits, &[2, vocab], be.budget()).unwrap();
    let lr_t = Tensor::from_f32(&rejected_logits, &[3, vocab], be.budget()).unwrap();
    let tc_t = Tensor::from_u32(&chosen_targets, &[2], be.budget()).unwrap();
    let tr_t = Tensor::from_u32(&rejected_targets, &[3], be.budget()).unwrap();
    let ref_t = Tensor::from_f32(&[ref_margin], &[], be.budget()).unwrap();

    let mut tape = Tape::new(be.clone());
    let vlc = tape.leaf(lc_t).unwrap();
    let vlr = tape.leaf(lr_t).unwrap();
    let vref = tape.frozen_leaf(ref_t).unwrap();
    let lpc_tok = tape.sequence_log_probs(vlc, tc_t, None).unwrap();
    let lpr_tok = tape.sequence_log_probs(vlr, tr_t, None).unwrap();
    let lpc = tape.reduce_sum(lpc_tok, 0).unwrap();
    let lpr = tape.reduce_sum(lpr_tok, 0).unwrap();
    let policy_margin = tape.sub(lpc, lpr).unwrap();
    let delta = tape.sub(policy_margin, vref).unwrap();
    let scaled_delta = tape.scale(delta, beta).unwrap();
    let log_sig = tape.log_sigmoid(scaled_delta).unwrap();
    let loss = tape.scale(log_sig, -1.0).unwrap();
    tape.backward(loss).unwrap();

    let mut packed = chosen_logits.clone();
    packed.extend_from_slice(&rejected_logits);
    let mut analytic = grad(&tape, vlc).to_f32_vec().unwrap();
    analytic.extend_from_slice(&grad(&tape, vlr).to_f32_vec().unwrap());

    check_grad_f64(
        &analytic,
        &packed,
        |p| {
            let (pc, pr) = p.split_at(chosen_logits.len());
            let c_lp = seq_log_probs_f64(pc, vocab, &chosen_targets, None);
            let r_lp = seq_log_probs_f64(pr, vocab, &rejected_targets, None);
            let margin = f64::from(beta) * ((c_lp - r_lp) - f64::from(ref_margin));
            Ok(-log_sigmoid_f64(margin))
        },
        1e-4,
        1e-4,
        "composed_dpo_loss",
    );
}
