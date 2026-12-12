//! f64 central differences against the f32 CPU backward for average pooling
//! and BatchNorm2d (card ft-96023b34), directly on the backend and through the
//! Tape.
//!
//! The loss is `sum_i c[i] * y[i]` with distinct weights `c`, never the plain
//! sum of the outputs: through a training-mode BatchNorm2d the mean of `y` over
//! a channel is fixed by the normalisation, so the plain sum has a zero input
//! gradient and would let a wrong `dx` pass.

use ojas_autograd::{central_diff, gradients_match, Tape};
use ojas_core::{BackendModule, Budget, Tensor};
use ojas_cpu::CpuBackend;

const H: f64 = 1e-3;
const ATOL: f64 = 2e-3;
const RTOL: f64 = 2e-2;
const EPS: f32 = 1e-5;
const MOMENTUM: f32 = 0.1;

fn cpu() -> CpuBackend {
    CpuBackend::new(Budget::new(1 << 22))
}

fn tensor(cpu: &CpuBackend, data: &[f64], shape: &[usize]) -> Tensor {
    let f: Vec<f32> = data.iter().copied().map(|v| v as f32).collect();
    Tensor::from_f32(&f, shape, cpu.budget()).unwrap()
}

fn check(what: &str, analytic: &[f32], numeric: &[f64]) {
    gradients_match(analytic, numeric, ATOL, RTOL).unwrap_or_else(|e| panic!("{what}: {e}"));
}

/// Deterministic values with a per-channel offset, so channels differ.
fn image(shape: [usize; 4]) -> Vec<f64> {
    let [_, c, h, w] = shape;
    (0..shape.iter().product::<usize>())
        .map(|i| {
            let channel = (i / (h * w)) % c;
            ((i * 37 + 11) % 101) as f64 / 25.0 - 2.0 + 0.3 * channel as f64
        })
        .collect()
}

fn weights(n: usize) -> Vec<f64> {
    (0..n).map(|i| 0.5 + 0.25 * ((i * 5) % 7) as f64).collect()
}

// ---------------------------------------------------------------- pooling --

/// `sum_o c[o] * avg_pool(x)[o]` in f64.
fn pool_loss(x: &[f64], [n, ch, h, w]: [usize; 4], k: [usize; 2], s: [usize; 2], c: &[f64]) -> f64 {
    let (oh, ow) = ((h - k[0]) / s[0] + 1, (w - k[1]) / s[1] + 1);
    let mut total = 0.0;
    for plane in 0..n * ch {
        for y in 0..oh {
            for xx in 0..ow {
                let mut sum = 0.0;
                for i in 0..k[0] {
                    for j in 0..k[1] {
                        sum += x[plane * h * w + (y * s[0] + i) * w + xx * s[1] + j];
                    }
                }
                total += c[(plane * oh + y) * ow + xx] * sum / (k[0] * k[1]) as f64;
            }
        }
    }
    total
}

#[test]
fn gradcheck_avg_pool2d_two_by_two_three_by_three_and_global() {
    let cpu = cpu();
    let shape = [2, 3, 8, 8];
    let x0 = image(shape);
    let x = tensor(&cpu, &x0, &shape);
    for (k, s) in [
        ([2, 2], [2, 2]),
        ([3, 3], [2, 2]),
        ([8, 8], [8, 8]),
        ([3, 2], [1, 3]),
    ] {
        let (oh, ow) = ((8 - k[0]) / s[0] + 1, (8 - k[1]) / s[1] + 1);
        let out = [2, 3, oh, ow];
        let c = weights(out.iter().product());
        let dx = cpu
            .avg_pool2d_backward(&x, &tensor(&cpu, &c, &out), k, s)
            .unwrap();
        let numeric = central_diff(&x0, H, |p| Ok(pool_loss(p, shape, k, s, &c))).unwrap();
        check(
            &format!("avg_pool2d {k:?}/{s:?}"),
            &dx.to_f32_vec().unwrap(),
            &numeric,
        );
    }
}

#[test]
fn gradcheck_avg_pool2d_through_the_tape() {
    let cpu = cpu();
    let shape = [2, 3, 8, 8];
    let x0 = image(shape);
    for (k, s) in [([2, 2], [2, 2]), ([3, 3], [2, 2]), ([8, 8], [8, 8])] {
        let (oh, ow) = ((8 - k[0]) / s[0] + 1, (8 - k[1]) / s[1] + 1);
        let out = [2, 3, oh, ow];
        let c = weights(out.iter().product());
        let mut tape = Tape::new(cpu.clone());
        let x = tape.leaf(tensor(&cpu, &x0, &shape)).unwrap();
        let y = tape.avg_pool2d(x, k, s).unwrap();
        assert_eq!(tape.value(y).unwrap().shape(), out.as_slice());
        let weight = tape.frozen_leaf(tensor(&cpu, &c, &out)).unwrap();
        let loss = tape.mul(y, weight).unwrap();
        let ones = tensor(&cpu, &vec![1.0; out.iter().product()], &out);
        tape.backward_with_grad(loss, ones).unwrap();
        let numeric = central_diff(&x0, H, |p| Ok(pool_loss(p, shape, k, s, &c))).unwrap();
        check(
            &format!("tape avg_pool2d {k:?}/{s:?}"),
            &tape
                .grad(x)
                .unwrap()
                .present()
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            &numeric,
        );
    }
}

// -------------------------------------------------------------- BatchNorm --

struct BnData {
    shape: [usize; 4],
    x: Vec<f64>,
    w: Vec<f64>,
    b: Vec<f64>,
    rm: Vec<f64>,
    rv: Vec<f64>,
    c: Vec<f64>,
}

impl BnData {
    fn new(shape: [usize; 4]) -> Self {
        let ch = shape[1];
        Self {
            shape,
            x: image(shape),
            w: weights(ch),
            b: (0..ch).map(|i| 0.2 * i as f64 - 0.3).collect(),
            rm: (0..ch).map(|i| 0.1 * i as f64 - 0.1).collect(),
            rv: (0..ch).map(|i| 0.8 + 0.3 * i as f64).collect(),
            c: weights(shape.iter().product()),
        }
    }
}

/// `sum_i c[i] * y[i]` of BatchNorm2d in f64: the batch statistics through
/// which `x` is differentiated in training mode, the running statistics as
/// constants in eval mode.
#[allow(clippy::too_many_arguments)]
fn bn_loss(
    x: &[f64],
    w: &[f64],
    b: &[f64],
    rm: &[f64],
    rv: &[f64],
    c: &[f64],
    [n, ch, h, wd]: [usize; 4],
    training: bool,
) -> f64 {
    let spatial = h * wd;
    let count = (n * spatial) as f64;
    let eps = f64::from(EPS);
    let mut total = 0.0;
    for k in 0..ch {
        let at = |img: usize, s: usize| (img * ch + k) * spatial + s;
        let (mean, var) = if training {
            let mean = (0..n)
                .flat_map(|img| (0..spatial).map(move |s| (img, s)))
                .map(|(img, s)| x[at(img, s)])
                .sum::<f64>()
                / count;
            let var = (0..n)
                .flat_map(|img| (0..spatial).map(move |s| (img, s)))
                .map(|(img, s)| (x[at(img, s)] - mean).powi(2))
                .sum::<f64>()
                / count;
            (mean, var)
        } else {
            (rm[k], rv[k])
        };
        let inv = 1.0 / (var + eps).sqrt();
        for img in 0..n {
            for s in 0..spatial {
                let i = at(img, s);
                total += c[i] * ((x[i] - mean) * inv * w[k] + b[k]);
            }
        }
    }
    total
}

#[test]
fn gradcheck_batch_norm_in_training_and_in_eval() {
    let cpu = cpu();
    for shape in [[2, 3, 4, 4], [3, 2, 1, 5], [4, 4, 2, 2]] {
        let d = BnData::new(shape);
        let ch = shape[1];
        let t = |data: &[f64], s: &[usize]| tensor(&cpu, data, s);
        let (x, w, b, rm, rv) = (
            t(&d.x, &shape),
            t(&d.w, &[ch]),
            t(&d.b, &[ch]),
            t(&d.rm, &[ch]),
            t(&d.rv, &[ch]),
        );
        let dy = t(&d.c, &shape);
        for training in [true, false] {
            let what = format!("{shape:?} training {training}");
            let fwd = cpu
                .batch_norm_forward(&x, &w, &b, &rm, &rv, training, MOMENTUM, EPS)
                .unwrap();
            let g = cpu
                .batch_norm_backward(&x, &w, &fwd.saved_mean, &fwd.saved_invstd, &dy, training)
                .unwrap();
            let loss = |x: &[f64], w: &[f64], b: &[f64]| {
                Ok(bn_loss(x, w, b, &d.rm, &d.rv, &d.c, d.shape, training))
            };
            let nx = central_diff(&d.x, H, |p| loss(p, &d.w, &d.b)).unwrap();
            let nw = central_diff(&d.w, H, |p| loss(&d.x, p, &d.b)).unwrap();
            let nb = central_diff(&d.b, H, |p| loss(&d.x, &d.w, p)).unwrap();
            check(&format!("{what} dx"), &g.input.to_f32_vec().unwrap(), &nx);
            check(
                &format!("{what} dweight"),
                &g.weight.to_f32_vec().unwrap(),
                &nw,
            );
            check(&format!("{what} dbias"), &g.bias.to_f32_vec().unwrap(), &nb);
        }
    }
}

#[test]
fn the_plain_sum_loss_has_a_zero_input_gradient_in_training_only() {
    // Why the checks above weight the loss: the guard that they could fail.
    let cpu = cpu();
    let d = BnData::new([2, 3, 4, 4]);
    let t = |data: &[f64], s: &[usize]| tensor(&cpu, data, s);
    let shape = d.shape;
    let (x, w, b, rm, rv) = (
        t(&d.x, &shape),
        t(&d.w, &[3]),
        t(&d.b, &[3]),
        t(&d.rm, &[3]),
        t(&d.rv, &[3]),
    );
    let ones = t(&vec![1.0; 96], &shape);
    for (training, zero) in [(true, true), (false, false)] {
        let fwd = cpu
            .batch_norm_forward(&x, &w, &b, &rm, &rv, training, MOMENTUM, EPS)
            .unwrap();
        let g = cpu
            .batch_norm_backward(&x, &w, &fwd.saved_mean, &fwd.saved_invstd, &ones, training)
            .unwrap();
        let biggest = g
            .input
            .to_f32_vec()
            .unwrap()
            .iter()
            .fold(0.0f32, |a, v| a.max(v.abs()));
        assert_eq!(
            biggest < 1e-4,
            zero,
            "training {training}: |dx| max {biggest}"
        );
    }
}

#[test]
fn gradcheck_batch_norm_through_the_tape_and_its_running_statistics_are_buffers() {
    let cpu = cpu();
    let shape = [2, 3, 4, 4];
    let d = BnData::new(shape);
    let t = |data: &[f64], s: &[usize]| tensor(&cpu, data, s);
    let (rm, rv) = (t(&d.rm, &[3]), t(&d.rv, &[3]));
    for training in [true, false] {
        let mut tape = Tape::new(cpu.clone());
        let x = tape.leaf(t(&d.x, &shape)).unwrap();
        let w = tape.leaf(t(&d.w, &[3])).unwrap();
        let b = tape.leaf(t(&d.b, &[3])).unwrap();
        let before = tape_len_probe(&tape);
        let (y, running) = tape
            .batch_norm2d(x, w, b, &rm, &rv, training, MOMENTUM, EPS)
            .unwrap();
        assert_eq!(
            running.is_some(),
            training,
            "running statistics only in training"
        );
        // The updated statistics are the backend's, returned beside the Var.
        let direct = cpu
            .batch_norm_forward(
                &t(&d.x, &shape),
                &t(&d.w, &[3]),
                &t(&d.b, &[3]),
                &rm,
                &rv,
                training,
                MOMENTUM,
                EPS,
            )
            .unwrap();
        assert_eq!(
            tape.value(y).unwrap().to_f32_vec().unwrap(),
            direct.output.to_f32_vec().unwrap()
        );
        if let (Some(got), Some(want)) = (running, direct.running) {
            assert_eq!(
                got.mean.to_f32_vec().unwrap(),
                want.mean.to_f32_vec().unwrap()
            );
            assert_eq!(
                got.var.to_f32_vec().unwrap(),
                want.var.to_f32_vec().unwrap()
            );
        }
        // One node for the op: the running statistics are not on the tape.
        assert_eq!(tape_len_probe(&tape), before + 1);
        let weight = tape.frozen_leaf(t(&d.c, &shape)).unwrap();
        let loss = tape.mul(y, weight).unwrap();
        let ones = t(&vec![1.0; shape.iter().product()], &shape);
        tape.backward_with_grad(loss, ones).unwrap();
        let f = |x: &[f64], w: &[f64], b: &[f64]| {
            Ok(bn_loss(x, w, b, &d.rm, &d.rv, &d.c, shape, training))
        };
        let nx = central_diff(&d.x, H, |p| f(p, &d.w, &d.b)).unwrap();
        let nw = central_diff(&d.w, H, |p| f(&d.x, p, &d.b)).unwrap();
        let nb = central_diff(&d.b, H, |p| f(&d.x, &d.w, p)).unwrap();
        check(
            "tape dx",
            &tape
                .grad(x)
                .unwrap()
                .present()
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            &nx,
        );
        check(
            "tape dweight",
            &tape
                .grad(w)
                .unwrap()
                .present()
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            &nw,
        );
        check(
            "tape dbias",
            &tape
                .grad(b)
                .unwrap()
                .present()
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            &nb,
        );
    }
}

/// The number of values on the tape.
fn tape_len_probe(tape: &Tape<CpuBackend>) -> usize {
    tape.len()
}

#[test]
fn a_checkpointed_batch_norm_replays_to_the_same_gradients() {
    // The record drops what a replay computes again (the saved statistics);
    // the replay must rebuild them, so the gradients equal the plain tape's.
    let cpu = cpu();
    let shape = [2, 3, 4, 4];
    let d = BnData::new(shape);
    let t = |data: &[f64], s: &[usize]| tensor(&cpu, data, s);
    let (rm, rv) = (t(&d.rm, &[3]), t(&d.rv, &[3]));
    let run = |checkpointed: bool| {
        let mut tape = Tape::new(cpu.clone());
        let x = tape.leaf(t(&d.x, &shape)).unwrap();
        let w = tape.leaf(t(&d.w, &[3])).unwrap();
        let b = tape.leaf(t(&d.b, &[3])).unwrap();
        let weight = tape.frozen_leaf(t(&d.c, &shape)).unwrap();
        let loss = if checkpointed {
            let outs = tape
                .checkpoint(|tape| {
                    let (y, _) = tape.batch_norm2d(x, w, b, &rm, &rv, true, MOMENTUM, EPS)?;
                    let z = tape.mul(y, weight)?;
                    Ok(vec![z])
                })
                .unwrap();
            outs[0]
        } else {
            let (y, _) = tape
                .batch_norm2d(x, w, b, &rm, &rv, true, MOMENTUM, EPS)
                .unwrap();
            tape.mul(y, weight).unwrap()
        };
        let ones = t(&vec![1.0; shape.iter().product()], &shape);
        tape.backward_with_grad(loss, ones).unwrap();
        [x, w, b].map(|v| {
            tape.grad(v)
                .unwrap()
                .present()
                .unwrap()
                .to_f32_vec()
                .unwrap()
        })
    };
    assert_eq!(run(true), run(false));
}
