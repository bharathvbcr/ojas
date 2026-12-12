//! A tiny CNN trained on the Tape, shared by the attack tests that run it on
//! the CPU and on Metal: conv (frozen input) -> BatchNorm2d (training) -> ReLU
//! -> global average pool -> reshape -> linear, five SGD steps on a tape that
//! is cleared and reused each step.
#![allow(dead_code)]

use ojas_autograd::Tape;
use ojas_core::{Backend, Budget, Conv2dParams, Tensor};

pub const MOMENTUM: f32 = 0.1;
pub const EPS: f32 = 1e-5;
const BATCH: usize = 4;
const CHANNELS: usize = 2;
const SIDE: usize = 6;

pub fn t(data: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_f32(data, shape, &Budget::new(1 << 30)).unwrap()
}

pub fn host(tensor: &Tensor) -> Vec<f32> {
    tensor
        .to_host(&Budget::new(1 << 30))
        .unwrap()
        .to_f32_vec()
        .unwrap()
}

pub fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().copied().map(f32::to_bits).collect()
}

/// Deterministic values in [-scale, scale).
pub fn pattern(n: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 37 + seed * 101 + 11) % 97) as f32 / 48.0 - 1.0) * scale)
        .collect()
}

/// What a run leaves behind: the bits of the running statistics after each
/// step and of every parameter after the last.
#[derive(Debug, PartialEq, Eq)]
pub struct Trace {
    pub running_mean: Vec<Vec<u32>>,
    pub running_var: Vec<Vec<u32>>,
    pub params: Vec<u32>,
}

fn blended(old: f32, fresh: f64, momentum: f32) -> f32 {
    ((1.0 - f64::from(momentum)) * f64::from(old) + f64::from(momentum) * fresh) as f32
}

fn within(what: &str, got: f32, want: f32, tol: f32) {
    assert!(
        (got - want).abs() <= tol * (1.0 + want.abs()),
        "{what}: {got} vs {want}"
    );
}

/// Train for `steps` steps. The running statistics are carried by the
/// caller, as the Tape contract says: each step passes the last step's in and
/// takes the new ones out. With `checkpointed` the BatchNorm, ReLU and pooling
/// run in one checkpointed segment, whose replay in the backward must not
/// update anything again. Every step checks, against the convolution's own
/// output, that the statistics moved by exactly one momentum step.
pub fn train<B: Backend>(mut tape: Tape<B>, steps: usize, checkpointed: bool, tol: f32) -> Trace {
    let x_data = pattern(BATCH * SIDE * SIDE, 1, 2.0);
    let mut conv_w = pattern(CHANNELS * 9, 2, 0.5);
    let mut conv_b = pattern(CHANNELS, 3, 0.1);
    let mut bn_w = vec![1.0f32, 1.5];
    let mut bn_b = vec![0.0f32, 0.1];
    let mut lin_w = pattern(3 * CHANNELS, 4, 0.5);
    let mut rm = vec![0.0f32; CHANNELS];
    let mut rv = vec![1.0f32; CHANNELS];
    let mut trace = Trace {
        running_mean: Vec::new(),
        running_var: Vec::new(),
        params: Vec::new(),
    };
    for step in 0..steps {
        tape.clear();
        let x = tape
            .frozen_leaf(t(&x_data, &[BATCH, 1, SIDE, SIDE]))
            .unwrap();
        let cw = tape.leaf(t(&conv_w, &[CHANNELS, 1, 3, 3])).unwrap();
        let cb = tape.leaf(t(&conv_b, &[CHANNELS])).unwrap();
        let bw = tape.leaf(t(&bn_w, &[CHANNELS])).unwrap();
        let bb = tape.leaf(t(&bn_b, &[CHANNELS])).unwrap();
        let lw = tape.leaf(t(&lin_w, &[3, CHANNELS])).unwrap();
        let conv = tape.conv2d(x, cw, Some(cb), Conv2dParams::new()).unwrap();
        tape.backend().sync().unwrap();
        let conv_out = host(tape.value(conv).unwrap());
        let (rm_in, rv_in) = (t(&rm, &[CHANNELS]), t(&rv, &[CHANNELS]));
        let (pooled, updated) = if checkpointed {
            let mut updated = None;
            let outs = tape
                .checkpoint(|tp| {
                    let (y, u) =
                        tp.batch_norm2d(conv, bw, bb, &rm_in, &rv_in, true, MOMENTUM, EPS)?;
                    updated = u;
                    let a = tp.relu(y)?;
                    let p = tp.avg_pool2d(a, [4, 4], [4, 4])?;
                    Ok(vec![p])
                })
                .unwrap();
            (outs[0], updated)
        } else {
            let (y, u) = tape
                .batch_norm2d(conv, bw, bb, &rm_in, &rv_in, true, MOMENTUM, EPS)
                .unwrap();
            let a = tape.relu(y).unwrap();
            (tape.avg_pool2d(a, [4, 4], [4, 4]).unwrap(), u)
        };
        let flat = tape.reshape(pooled, &[BATCH, CHANNELS]).unwrap();
        let out = tape.linear(flat, lw).unwrap();
        let out_shape = tape.value(out).unwrap().shape().to_vec();
        let out_n = tape.value(out).unwrap().num_elements().unwrap();
        let ones =
            Tensor::from_f32(&vec![1.0; out_n], &out_shape, tape.backend().budget()).unwrap();
        tape.backward_with_grad(out, ones).unwrap();
        tape.backend().sync().unwrap();

        // The statistics moved by one momentum step of this batch.
        let stats = updated.expect("a training forward returns its running statistics");
        let (new_rm, new_rv) = (host(&stats.mean), host(&stats.var));
        let per_channel = BATCH * 16;
        for (c, (&got_mean, &got_var)) in new_rm.iter().zip(&new_rv).enumerate() {
            let values: Vec<f64> = (0..BATCH)
                .flat_map(|n| (0..16).map(move |k| (n * CHANNELS + c) * 16 + k))
                .map(|i| f64::from(conv_out[i]))
                .collect();
            let mean = values.iter().sum::<f64>() / per_channel as f64;
            let var =
                values.iter().map(|e| (e - mean) * (e - mean)).sum::<f64>() / per_channel as f64;
            let unbiased = var * per_channel as f64 / (per_channel as f64 - 1.0);
            within(
                &format!("step {step} channel {c} mean"),
                got_mean,
                blended(rm[c], mean, MOMENTUM),
                tol,
            );
            within(
                &format!("step {step} channel {c} var"),
                got_var,
                blended(rv[c], unbiased, MOMENTUM),
                tol,
            );
        }
        assert_ne!(
            bits(&new_rm),
            bits(&rm),
            "step {step}: the mean did not advance"
        );
        assert_ne!(
            bits(&new_rv),
            bits(&rv),
            "step {step}: the variance did not advance"
        );
        // The tensors passed in are the caller's: the tape never wrote them.
        assert_eq!(
            bits(&host(&rm_in)),
            bits(&rm),
            "step {step}: rm was mutated"
        );
        assert_eq!(
            bits(&host(&rv_in)),
            bits(&rv),
            "step {step}: rv was mutated"
        );
        rm = new_rm;
        rv = new_rv;
        trace.running_mean.push(bits(&rm));
        trace.running_var.push(bits(&rv));

        assert!(
            matches!(tape.grad(x).unwrap(), ojas_autograd::Grad::Frozen),
            "the frozen input has no gradient"
        );
        for (var, param) in [
            (cw, &mut conv_w),
            (cb, &mut conv_b),
            (bw, &mut bn_w),
            (bb, &mut bn_b),
            (lw, &mut lin_w),
        ] {
            let grad = host(
                tape.grad(var)
                    .unwrap()
                    .present()
                    .expect("a trainable leaf has a gradient"),
            );
            assert!(grad.iter().all(|e| e.is_finite()), "step {step}: gradient");
            for (p, g) in param.iter_mut().zip(&grad) {
                *p -= 0.05 * g;
            }
        }
    }
    for param in [&conv_w, &conv_b, &bn_w, &bn_b, &lin_w] {
        trace.params.extend(bits(param));
    }
    trace
}
