//! Metal `avg_pool2d_forward`, `avg_pool2d_backward`, `batch_norm_forward` and
//! `batch_norm_backward` (card ft-96023b34) against the CPU Exact reference.
//!
//! - Parity, forward and every gradient: pooling at [128, 3, 32, 32] (2x2/2,
//!   3x3/2 and global) and the global pool at [128, 512, 4, 4]; BatchNorm2d at
//!   [128, 64, 32, 32] and [128, 512, 4, 4], in training and in eval, within
//!   the Metal Fast tolerance the other parity tests use (1e-4 absolute and
//!   relative). The non-overlapping pooling backward (each input in one
//!   window: a copy and one division) is held bit for bit.
//! - Running statistics after ten training steps: NOT bit-identical (the card
//!   asks for it). The kernel sums on an `f32` tree where the CPU's Exact tier
//!   sums in `f64`, and the CPU is not made to copy the tree (that would make
//!   the reference less accurate and tie it to the threadgroup size). The
//!   test holds a tolerance derived from the tree's rounding bound and prints
//!   the measured gap (`MAXERR`, run with `--nocapture`).
//! - A deferred fault per op: a non-finite operand makes the op return `Ok`
//!   and the next `sync` report `NonFinite` naming it.
//! - No op reads back to the host.
//! - The backwards are deterministic: a repeat run gives the same bits.
//!
//! Needs a Metal device; run under the mac_heavy lock.
#![cfg(target_os = "macos")]

mod common;

use common::{
    bits, close, cpu, deferred, down, host, metal, ok, same_bits, same_tensor, up, values,
};
use ojas_core::{BackendCore, BackendModule, BatchNormOut, OjasError, Tensor};
use ojas_metal::MetalBackend;

const ATOL: f32 = 1e-4;
const RTOL: f32 = 1e-4;
const EPS: f32 = 1e-5;
const MOMENTUM: f32 = 0.1;
/// The threadgroup size of the channel reductions (`VISION_REDUCE_THREADS`).
const LANES: usize = 256;

fn is_shape_refusal<T: std::fmt::Debug>(r: Result<T, OjasError>, op: &str) {
    match r {
        Err(OjasError::Shape { op: got, .. }) => assert_eq!(got, op),
        other => panic!("{op}: expected a Shape refusal, got {other:?}"),
    }
}

fn rand_t(shape: &[usize], seed: u64, scale: f32) -> Tensor {
    host(&values(shape.iter().product(), seed, scale), shape)
}

fn max_gap(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0, f32::max)
}

// ---------------------------------------------------------------- pooling --

fn out_extent(size: usize, k: usize, s: usize) -> usize {
    (size - k) / s + 1
}

/// The most windows that cover one input on an axis.
fn cover(k: usize, s: usize) -> usize {
    k.div_ceil(s)
}

#[test]
fn avg_pool_matches_the_cpu_forward_and_backward() {
    let (m, c) = (metal(), cpu());
    // (shape, kernel, stride); the global pools are kernel = stride = [H, W].
    let cases: [([usize; 4], [usize; 2], [usize; 2]); 5] = [
        ([128, 3, 32, 32], [2, 2], [2, 2]),
        ([128, 3, 32, 32], [3, 3], [2, 2]),
        ([128, 3, 32, 32], [32, 32], [32, 32]),
        ([128, 512, 4, 4], [4, 4], [4, 4]),
        ([4, 5, 9, 7], [3, 2], [1, 2]),
    ];
    for (k, (shape, kernel, stride)) in cases.into_iter().enumerate() {
        let x = rand_t(&shape, 100 + k as u64, 1.0);
        let area = (kernel[0] * kernel[1]) as f32;
        let (oh, ow) = (
            out_extent(shape[2], kernel[0], stride[0]),
            out_extent(shape[3], kernel[1], stride[1]),
        );
        let out_shape = [shape[0], shape[1], oh, ow];
        let dy = rand_t(&out_shape, 200 + k as u64, 2.0);
        let (x_dev, dy_dev) = (up(&m, &x), up(&m, &dy));
        let what = format!("{shape:?} {kernel:?}/{stride:?}");

        // Forward: a window's f32 sum is within (area - 1) * u * sum|x| of the
        // f64 one, with u = 2^-24 = EPSILON / 2; |x| <= 1 here.
        let want = ok("cpu fwd", c.avg_pool2d_forward(&x, kernel, stride));
        let got = ok("metal fwd", m.avg_pool2d_forward(&x_dev, kernel, stride));
        assert_eq!(got.shape(), out_shape.as_slice(), "{what}");
        let bound = area * f32::EPSILON;
        same_tensor(
            &format!("avg_pool2d_forward {what}"),
            &got,
            &want,
            bound.max(1e-6),
            0.0,
        );

        // Backward: an input sums at most cover_h * cover_w gradients of
        // magnitude <= 2 in f32, then divides by the area.
        let want_dx = ok("cpu bwd", c.avg_pool2d_backward(&x, &dy, kernel, stride));
        let got_dx = ok(
            "metal bwd",
            m.avg_pool2d_backward(&x_dev, &dy_dev, kernel, stride),
        );
        assert_eq!(got_dx.shape(), shape.as_slice(), "{what}");
        let covering = (cover(kernel[0], stride[0]) * cover(kernel[1], stride[1])) as f32;
        if covering == 1.0 {
            // One window per input: a copy and one correctly rounded division.
            same_bits(&format!("avg_pool2d_backward {what}"), &got_dx, &want_dx);
        } else {
            let bound = covering * covering * f32::EPSILON * 2.0 / area;
            same_tensor(
                &format!("avg_pool2d_backward {what}"),
                &got_dx,
                &want_dx,
                bound,
                0.0,
            );
        }
    }
    ok("sync", m.sync());
}

#[test]
fn avg_pool_backward_repeats_to_the_same_bits() {
    // A gather with no atomics: the order of every sum is fixed.
    let m = metal();
    let shape = [16, 8, 17, 15];
    let x = up(&m, &rand_t(&shape, 1, 1.0));
    let (kernel, stride) = ([3, 3], [1, 1]);
    let out = [16, 8, 15, 13];
    let dy = up(&m, &rand_t(&out, 2, 1.0));
    let first = bits(&down(&ok(
        "a",
        m.avg_pool2d_backward(&x, &dy, kernel, stride),
    )));
    for _ in 0..4 {
        let again = bits(&down(&ok(
            "b",
            m.avg_pool2d_backward(&x, &dy, kernel, stride),
        )));
        assert_eq!(again, first);
    }
}

#[test]
fn avg_pool_refuses_what_the_validators_refuse_and_what_the_kernel_cannot_count() {
    let m = metal();
    let x = up(&m, &rand_t(&[1, 1, 4, 4], 1, 1.0));
    let dy = up(&m, &rand_t(&[1, 1, 2, 2], 2, 1.0));
    let (fwd, bwd) = ("avg_pool2d_forward", "avg_pool2d_backward");
    for (k, s) in [
        ([0, 2], [2, 2]),
        ([2, 2], [0, 2]),
        ([5, 2], [2, 2]),
        ([2, 5], [1, 1]),
    ] {
        is_shape_refusal(m.avg_pool2d_forward(&x, k, s), fwd);
        is_shape_refusal(m.avg_pool2d_backward(&x, &dy, k, s), bwd);
    }
    is_shape_refusal(
        m.avg_pool2d_forward(&up(&m, &rand_t(&[4, 4], 3, 1.0)), [2, 2], [2, 2]),
        fwd,
    );
    is_shape_refusal(
        m.avg_pool2d_forward(&host(&[], &[1, 0, 4, 4]), [2, 2], [2, 2]),
        fwd,
    );
    is_shape_refusal(
        m.avg_pool2d_backward(&x, &up(&m, &rand_t(&[1, 2, 2, 2], 4, 1.0)), [2, 2], [2, 2]),
        bwd,
    );
    // A host tensor is a placement error, not a silent upload.
    match m.avg_pool2d_forward(&rand_t(&[1, 1, 4, 4], 5, 1.0), [2, 2], [2, 2]) {
        Err(OjasError::Placement {
            op: "avg_pool2d_forward",
            ..
        }) => {}
        other => panic!("expected Placement, got {other:?}"),
    }
    // A window area above 2^24 does not convert to f32 exactly: refused by
    // name as Unsupported, not divided by a rounded count.
    let big = up(&m, &host(&vec![0.5; 4097 * 4096], &[1, 1, 4097, 4096]));
    match m.avg_pool2d_forward(&big, [4097, 4096], [4097, 4096]) {
        Err(OjasError::Unsupported {
            op: "avg_pool2d_forward",
            ..
        }) => {}
        other => panic!("expected Unsupported, got {other:?}"),
    }
    ok("sync", m.sync());
}

#[test]
fn avg_pool_reports_a_non_finite_operand_at_the_next_sync() {
    let m = metal();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        // Pixel 15 (row 3, column 3) is in no 3 x 3 / 2 window: still reported,
        // as the CPU refuses it.
        for at in [0usize, 5, 15] {
            let mut data = vec![1.0f32; 16];
            data[at] = bad;
            let x = up(&m, &host(&data, &[1, 1, 4, 4]));
            deferred(
                &m,
                "avg fwd",
                m.avg_pool2d_forward(&x, [3, 3], [2, 2]),
                "avg_pool2d_forward",
            );
        }
        let x = up(&m, &host(&[1.0; 16], &[1, 1, 4, 4]));
        let dy = up(&m, &host(&[1.0, bad, 1.0, 1.0], &[1, 1, 2, 2]));
        deferred(
            &m,
            "avg bwd",
            m.avg_pool2d_backward(&x, &dy, [2, 2], [2, 2]),
            "avg_pool2d_backward",
        );
        // The forward's input is read for its shape only by the backward.
        let mut poisoned = vec![1.0f32; 16];
        poisoned[3] = bad;
        let shape_only = up(&m, &host(&poisoned, &[1, 1, 4, 4]));
        let clean_dy = up(&m, &host(&[1.0; 4], &[1, 1, 2, 2]));
        ok(
            "bwd",
            m.avg_pool2d_backward(&shape_only, &clean_dy, [2, 2], [2, 2]),
        );
        ok("sync", m.sync());
    }
}

// -------------------------------------------------------------- BatchNorm --

/// The operands of one BatchNorm2d call, on the host.
struct Bn {
    shape: [usize; 4],
    x: Tensor,
    w: Tensor,
    b: Tensor,
    rm: Tensor,
    rv: Tensor,
}

impl Bn {
    fn new(seed: u64, shape: [usize; 4]) -> Self {
        let c = shape[1];
        let spatial = shape[2] * shape[3];
        // Channels with distinct means and spreads, and a mean well away from
        // zero, so the two-pass variance is exercised.
        let mut data = values(shape.iter().product(), seed, 2.0);
        for (i, v) in data.iter_mut().enumerate() {
            let ch = (i / spatial) % c;
            *v = *v * (1.0 + 0.05 * (ch % 7) as f32) + 3.0 + 0.2 * (ch % 5) as f32;
        }
        let positive = |n: usize, s: u64| -> Vec<f32> {
            values(n, s, 0.5).into_iter().map(|u| 1.0 + u).collect()
        };
        Self {
            shape,
            x: host(&data, &shape),
            w: host(&positive(c, seed + 1), &[c]),
            b: host(&values(c, seed + 2, 0.5), &[c]),
            rm: host(&values(c, seed + 3, 0.5), &[c]),
            rv: host(&positive(c, seed + 4), &[c]),
        }
    }

    fn up(&self, m: &MetalBackend) -> Self {
        Self {
            shape: self.shape,
            x: up(m, &self.x),
            w: up(m, &self.w),
            b: up(m, &self.b),
            rm: up(m, &self.rm),
            rv: up(m, &self.rv),
        }
    }

    fn forward<B: BackendModule>(&self, b: &B, training: bool) -> Result<BatchNormOut, OjasError> {
        b.batch_norm_forward(
            &self.x, &self.w, &self.b, &self.rm, &self.rv, training, MOMENTUM, EPS,
        )
    }
}

fn v(t: &Tensor) -> Vec<f32> {
    if t.device().is_some() {
        down(t)
    } else {
        t.to_f32_vec().unwrap()
    }
}

#[test]
fn batch_norm_matches_the_cpu_forward_and_every_gradient() {
    let (m, c) = (metal(), cpu());
    for (k, shape) in [[128, 64, 32, 32], [128, 512, 4, 4], [3, 5, 7, 6]]
        .into_iter()
        .enumerate()
    {
        let host_bn = Bn::new(10 + k as u64, shape);
        let dev = host_bn.up(&m);
        let dy_host = rand_t(&shape, 500 + k as u64, 1.0);
        let dy = up(&m, &dy_host);
        for training in [true, false] {
            let what = format!("{shape:?} training {training}");
            // Derived bounds (see the running-statistics test): a channel sum
            // of n values is within k * u * sum|.| of the exact one, k =
            // ceil(n / LANES) + log2(LANES), u = 2^-24. Fast tolerance is the
            // floor, never the ceiling.
            let n = shape[0] * shape[2] * shape[3];
            let ku = (n.div_ceil(LANES) + LANES.ilog2() as usize) as f32 * (f32::EPSILON / 2.0);
            let maxabs = |t: &Tensor| v(t).iter().fold(0.0f32, |a, b| a.max(b.abs()));
            let (x_max, w_max, dy_max) = (maxabs(&host_bn.x), maxabs(&host_bn.w), maxabs(&dy_host));
            let want = host_bn.forward(&c, training).unwrap();
            let inv_max = maxabs(&want.saved_invstd);
            let xhat_max = (x_max + maxabs(&want.saved_mean)) * inv_max;
            let mean_tol = ATOL.max((ku + f32::EPSILON) * x_max);
            let inv_tol = ATOL.max(inv_max * (ku + 4.0 * f32::EPSILON));
            let y_tol = ATOL.max(
                mean_tol * inv_max * w_max
                    + (ku + 4.0 * f32::EPSILON) * xhat_max * w_max
                    + 8.0 * f32::EPSILON * maxabs(&want.output),
            );
            let sum_tol = |amp: f32| ATOL.max(ku * n as f32 * amp);
            let got = ok("metal fwd", dev.forward(&m, training));
            same_tensor(
                &format!("bn y {what}"),
                &got.output,
                &want.output,
                y_tol,
                RTOL,
            );
            same_tensor(
                &format!("bn mean {what}"),
                &got.saved_mean,
                &want.saved_mean,
                mean_tol,
                RTOL,
            );
            same_tensor(
                &format!("bn invstd {what}"),
                &got.saved_invstd,
                &want.saved_invstd,
                inv_tol,
                RTOL,
            );
            match (&got.running, &want.running) {
                (Some(g), Some(w)) => {
                    assert!(training);
                    same_tensor(
                        &format!("bn running mean {what}"),
                        &g.mean,
                        &w.mean,
                        mean_tol,
                        RTOL,
                    );
                    same_tensor(
                        &format!("bn running var {what}"),
                        &g.var,
                        &w.var,
                        ATOL.max(
                            2.0 * (ku + 4.0 * f32::EPSILON)
                                * want.running.as_ref().map_or(0.0, |r| maxabs(&r.var)),
                        ),
                        RTOL,
                    );
                }
                (None, None) => assert!(!training),
                _ => panic!("{what}: only one backend returned running statistics"),
            }
            // The backward reads the CPU's own saved statistics on both sides,
            // so it is compared on its own.
            let (mean_dev, invstd_dev) = (up(&m, &want.saved_mean), up(&m, &want.saved_invstd));
            let w_grad = ok(
                "cpu bwd",
                c.batch_norm_backward(
                    &host_bn.x,
                    &host_bn.w,
                    &want.saved_mean,
                    &want.saved_invstd,
                    &dy_host,
                    training,
                ),
            );
            let g_grad = ok(
                "metal bwd",
                m.batch_norm_backward(&dev.x, &dev.w, &mean_dev, &invstd_dev, &dy, training),
            );
            same_tensor(
                &format!("bn dx {what}"),
                &g_grad.input,
                &w_grad.input,
                y_tol.max(
                    w_max * inv_max * (sum_tol(dy_max) + xhat_max * sum_tol(dy_max * xhat_max))
                        / n as f32,
                ),
                RTOL,
            );
            same_tensor(
                &format!("bn dweight {what}"),
                &g_grad.weight,
                &w_grad.weight,
                sum_tol(dy_max * xhat_max),
                RTOL,
            );
            same_tensor(
                &format!("bn dbias {what}"),
                &g_grad.bias,
                &w_grad.bias,
                sum_tol(dy_max),
                RTOL,
            );
        }
    }
    ok("sync", m.sync());
}

#[test]
fn running_statistics_after_ten_training_steps_agree_to_a_derived_tolerance_not_bit_for_bit() {
    // The card's "bit-identical CPU vs Metal after 10 training steps" is NOT
    // MET: the Metal channel sums are f32 on a fixed tree, the CPU Exact
    // tier's are f64. This test holds what is true instead, and prints the
    // measured gap (`MAXERR`).
    //
    // The bound. A channel's n values are summed by LANES lanes, each adding
    // a strided share of ceil(n / LANES) values in order, then a halving tree
    // of log2(LANES) levels: every value passes through at most k = ceil(n /
    // LANES) + log2(LANES) f32 additions, so the sum is within k * u * sum|x|
    // of the exact one, u = 2^-24 (Higham, Accuracy and Stability, 4.2).
    // The mean (a division, one more rounding) is then within (k + 1) * u *
    // max|x| of the exact mean, and the CPU's differs from the exact one by
    // at most half an ulp. The running mean averages 0.1 of the batch mean
    // into 0.9 of itself, so after any number of steps its error is at most
    // the batch mean's bound plus 3 roundings a step on its own magnitude
    // (summed over 10 steps). The running variance is the same in relative
    // terms with the variance's bound: the squared deviations of an f32 mean
    // off by d add n * d^2 to the sum, a relative d^2 / var, and the sum's own
    // tree error is the same k * u factor.
    let (m, c) = (metal(), cpu());
    let u = f32::EPSILON / 2.0;
    for shape in [[128, 64, 32, 32], [128, 512, 4, 4]] {
        let bn = Bn::new(77, shape);
        let n = shape[0] * shape[2] * shape[3];
        let k = (n.div_ceil(LANES) + LANES.ilog2() as usize) as f32;
        let (mut rm_c, mut rv_c) = (bn.rm.clone(), bn.rv.clone());
        let (mut rm_m, mut rv_m) = (up(&m, &bn.rm), up(&m, &bn.rv));
        let w_dev = up(&m, &bn.w);
        let b_dev = up(&m, &bn.b);
        let mut worst_mean = 0.0f32;
        let mut worst_var = 0.0f32;
        let mut max_x = 0.0f32;
        for step in 0..10u64 {
            let x_host = {
                let mut d = values(shape.iter().product(), 900 + step, 2.0);
                for e in d.iter_mut() {
                    *e += 3.0;
                }
                host(&d, &shape)
            };
            max_x = max_x.max(v(&x_host).iter().fold(0.0, |a: f32, b| a.max(b.abs())));
            let want = ok(
                "cpu",
                c.batch_norm_forward(&x_host, &bn.w, &bn.b, &rm_c, &rv_c, true, MOMENTUM, EPS),
            );
            let got = ok(
                "metal",
                m.batch_norm_forward(
                    &up(&m, &x_host),
                    &w_dev,
                    &b_dev,
                    &rm_m,
                    &rv_m,
                    true,
                    MOMENTUM,
                    EPS,
                ),
            );
            let (wr, gr) = (want.running.unwrap(), got.running.unwrap());
            worst_mean = worst_mean.max(max_gap(&v(&gr.mean), &v(&wr.mean)));
            let var_scale = v(&wr.var).iter().fold(0.0, |a: f32, b| a.max(b.abs()));
            worst_var = worst_var.max(max_gap(&v(&gr.var), &v(&wr.var)) / var_scale);
            (rm_c, rv_c) = (wr.mean, wr.var);
            (rm_m, rv_m) = (gr.mean, gr.var);
        }
        // The derived bounds.
        let mean_bound = (k + 1.0) * u * max_x + 3.0 * 10.0 * f32::EPSILON * (max_x + 1.0);
        let var_bound = 2.0 * (k + 1.0) * u + 3.0 * 10.0 * f32::EPSILON;
        eprintln!(
            "MAXERR running stats after 10 steps {shape:?}: mean {worst_mean:e} (bound {mean_bound:e}), \
             var rel {worst_var:e} (bound {var_bound:e}), bit-identical: {}",
            bits(&v(&rm_m)) == bits(&v(&rm_c)) && bits(&v(&rv_m)) == bits(&v(&rv_c))
        );
        assert!(
            worst_mean <= mean_bound,
            "{shape:?}: running mean gap {worst_mean:e} > {mean_bound:e}"
        );
        assert!(
            worst_var <= var_bound,
            "{shape:?}: running var gap {worst_var:e} > {var_bound:e}"
        );
        close("final running mean", &v(&rm_m), &v(&rm_c), mean_bound, 0.0);
    }
}

#[test]
fn batch_norm_backward_repeats_to_the_same_bits() {
    let m = metal();
    let shape = [16, 24, 9, 7];
    let bn = Bn::new(31, shape).up(&m);
    let dy = up(&m, &rand_t(&shape, 32, 1.0));
    let fwd = ok("fwd", bn.forward(&m, true));
    let run = || {
        let g = ok(
            "bwd",
            m.batch_norm_backward(&bn.x, &bn.w, &fwd.saved_mean, &fwd.saved_invstd, &dy, true),
        );
        (
            bits(&down(&g.input)),
            bits(&down(&g.weight)),
            bits(&down(&g.bias)),
        )
    };
    let first = run();
    for _ in 0..4 {
        assert_eq!(run(), first);
    }
    // And so is the forward.
    let again = ok("fwd", bn.forward(&m, true));
    assert_eq!(bits(&down(&again.output)), bits(&down(&fwd.output)));
    assert_eq!(bits(&down(&again.saved_mean)), bits(&down(&fwd.saved_mean)));
}

#[test]
fn batch_norm_refuses_what_the_validators_refuse_and_what_the_kernel_cannot_count() {
    let m = metal();
    let (fwd, bwd) = ("batch_norm_forward", "batch_norm_backward");
    let bn = Bn::new(41, [2, 4, 3, 3]).up(&m);
    let call =
        |x: &Tensor, w: &Tensor, b: &Tensor, rm: &Tensor, rv: &Tensor, training, momentum, eps| {
            m.batch_norm_forward(x, w, b, rm, rv, training, momentum, eps)
        };
    // N * H * W == 1 in training; eval takes it.
    let single = Bn::new(42, [1, 4, 1, 1]).up(&m);
    is_shape_refusal(single.forward(&m, true), fwd);
    ok("eval", single.forward(&m, false));
    is_shape_refusal(
        m.batch_norm_backward(
            &single.x, &single.w, &single.rm, &single.rv, &single.x, true,
        ),
        bwd,
    );
    // A rank other than 4, and a zero-size dimension on each axis.
    is_shape_refusal(
        call(
            &up(&m, &rand_t(&[2, 4], 1, 1.0)),
            &bn.w,
            &bn.b,
            &bn.rm,
            &bn.rv,
            true,
            MOMENTUM,
            EPS,
        ),
        fwd,
    );
    for shape in [[0, 4, 3, 3], [2, 0, 3, 3], [2, 4, 0, 3], [2, 4, 3, 0]] {
        is_shape_refusal(
            call(
                &host(&[], &shape),
                &bn.w,
                &bn.b,
                &bn.rm,
                &bn.rv,
                true,
                MOMENTUM,
                EPS,
            ),
            fwd,
        );
    }
    // Mismatched channels.
    let c3 = up(&m, &rand_t(&[3], 2, 1.0));
    is_shape_refusal(
        call(&bn.x, &c3, &bn.b, &bn.rm, &bn.rv, true, MOMENTUM, EPS),
        fwd,
    );
    is_shape_refusal(
        call(&bn.x, &bn.w, &c3, &bn.rm, &bn.rv, true, MOMENTUM, EPS),
        fwd,
    );
    is_shape_refusal(
        call(&bn.x, &bn.w, &bn.b, &c3, &bn.rv, true, MOMENTUM, EPS),
        fwd,
    );
    is_shape_refusal(
        call(&bn.x, &bn.w, &bn.b, &bn.rm, &c3, true, MOMENTUM, EPS),
        fwd,
    );
    let fine = ok("fwd", bn.forward(&m, true));
    let dy = up(&m, &rand_t(&[2, 4, 3, 3], 3, 1.0));
    is_shape_refusal(
        m.batch_norm_backward(&bn.x, &c3, &fine.saved_mean, &fine.saved_invstd, &dy, true),
        bwd,
    );
    is_shape_refusal(
        m.batch_norm_backward(
            &bn.x,
            &bn.w,
            &fine.saved_mean,
            &fine.saved_invstd,
            &up(&m, &rand_t(&[1, 4, 3, 3], 4, 1.0)),
            true,
        ),
        bwd,
    );
    // eps at or below 0 or not finite; momentum outside [0, 1] or not finite.
    for eps in [0.0, -1e-5] {
        match call(&bn.x, &bn.w, &bn.b, &bn.rm, &bn.rv, true, MOMENTUM, eps) {
            Err(OjasError::OutOfRange {
                op: "batch_norm_forward",
                ..
            }) => {}
            other => panic!("eps {eps}: expected OutOfRange, got {other:?}"),
        }
    }
    for bad in [f32::NAN, f32::INFINITY] {
        for (momentum, eps) in [(MOMENTUM, bad), (bad, EPS)] {
            match call(&bn.x, &bn.w, &bn.b, &bn.rm, &bn.rv, true, momentum, eps) {
                Err(OjasError::NonFinite {
                    op: "batch_norm_forward",
                    ..
                }) => {}
                other => panic!("momentum {momentum} eps {eps}: expected NonFinite, got {other:?}"),
            }
        }
    }
    for momentum in [-0.01, 1.01] {
        match call(&bn.x, &bn.w, &bn.b, &bn.rm, &bn.rv, false, momentum, EPS) {
            Err(OjasError::OutOfRange {
                op: "batch_norm_forward",
                ..
            }) => {}
            other => panic!("momentum {momentum}: expected OutOfRange, got {other:?}"),
        }
    }
    // A host tensor is a placement error, not a silent upload.
    match m.batch_norm_forward(
        &bn_host_x(),
        &bn.w,
        &bn.b,
        &bn.rm,
        &bn.rv,
        true,
        MOMENTUM,
        EPS,
    ) {
        Err(OjasError::Placement {
            op: "batch_norm_forward",
            ..
        }) => {}
        other => panic!("expected Placement, got {other:?}"),
    }
    // N * H * W above 2^24 does not convert to f32 exactly: training is
    // refused by name as Unsupported (eval does not divide by it).
    let n = 4097 * 4096;
    let big = up(&m, &host(&vec![0.5; n], &[1, 1, 4097, 4096]));
    let one = up(&m, &host(&[1.0], &[1]));
    let zero = up(&m, &host(&[0.0], &[1]));
    match call(&big, &one, &zero, &zero, &one, true, MOMENTUM, EPS) {
        Err(OjasError::Unsupported {
            op: "batch_norm_forward",
            ..
        }) => {}
        other => panic!("expected Unsupported, got {other:?}"),
    }
    ok(
        "eval at that size",
        call(&big, &one, &zero, &zero, &one, false, MOMENTUM, EPS),
    );
    ok("sync", m.sync());
}

fn bn_host_x() -> Tensor {
    rand_t(&[2, 4, 3, 3], 9, 1.0)
}

#[test]
fn batch_norm_reports_a_non_finite_operand_at_the_next_sync() {
    let m = metal();
    let bn = Bn::new(51, [2, 4, 3, 3]);
    let dev = bn.up(&m);
    let fine = ok("fwd", dev.forward(&m, true));
    let dy = up(&m, &rand_t(&[2, 4, 3, 3], 52, 1.0));
    let poison = |t: &Tensor, at: usize, bad: f32| {
        let mut data = v(t);
        data[at] = bad;
        up(&m, &host(&data, t.shape()))
    };
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for training in [true, false] {
            let call = |x: &Tensor, w: &Tensor, b: &Tensor, rm: &Tensor, rv: &Tensor| {
                m.batch_norm_forward(x, w, b, rm, rv, training, MOMENTUM, EPS)
            };
            let p = |t: &Tensor, at| poison(t, at, bad);
            deferred(
                &m,
                "bn x",
                call(&p(&dev.x, 40), &dev.w, &dev.b, &dev.rm, &dev.rv),
                fwd_name(),
            );
            deferred(
                &m,
                "bn w",
                call(&dev.x, &p(&dev.w, 1), &dev.b, &dev.rm, &dev.rv),
                fwd_name(),
            );
            deferred(
                &m,
                "bn b",
                call(&dev.x, &dev.w, &p(&dev.b, 2), &dev.rm, &dev.rv),
                fwd_name(),
            );
            deferred(
                &m,
                "bn rm",
                call(&dev.x, &dev.w, &dev.b, &p(&dev.rm, 3), &dev.rv),
                fwd_name(),
            );
            deferred(
                &m,
                "bn rv",
                call(&dev.x, &dev.w, &dev.b, &dev.rm, &p(&dev.rv, 0)),
                fwd_name(),
            );
            let back = |x: &Tensor, w: &Tensor, mean: &Tensor, inv: &Tensor, g: &Tensor| {
                m.batch_norm_backward(x, w, mean, inv, g, training)
            };
            let (mean, inv) = (&fine.saved_mean, &fine.saved_invstd);
            deferred(
                &m,
                "bwd x",
                back(&p(&dev.x, 7), &dev.w, mean, inv, &dy),
                bwd_name(),
            );
            deferred(
                &m,
                "bwd w",
                back(&dev.x, &p(&dev.w, 1), mean, inv, &dy),
                bwd_name(),
            );
            deferred(
                &m,
                "bwd mean",
                back(&dev.x, &dev.w, &p(mean, 2), inv, &dy),
                bwd_name(),
            );
            deferred(
                &m,
                "bwd invstd",
                back(&dev.x, &dev.w, mean, &p(inv, 3), &dy),
                bwd_name(),
            );
            deferred(
                &m,
                "bwd dy",
                back(&dev.x, &dev.w, mean, inv, &p(&dy, 70)),
                bwd_name(),
            );
        }
    }
    // An eval running variance below -eps makes the invstd a NaN, which the
    // stats kernel flags on the output word.
    let negative = up(&m, &host(&[-1.0, 1.0, 1.0, 1.0], &[4]));
    deferred(
        &m,
        "negative running var",
        m.batch_norm_forward(
            &dev.x, &dev.w, &dev.b, &dev.rm, &negative, false, MOMENTUM, EPS,
        ),
        fwd_name(),
    );
    // A training statistic that overflows f32: the running variance of values
    // near the limit.
    let huge = up(&m, &host(&[f32::MAX, -f32::MAX], &[2, 1, 1, 1]));
    let one = up(&m, &host(&[1.0], &[1]));
    let zero = up(&m, &host(&[0.0], &[1]));
    deferred(
        &m,
        "overflowing variance",
        m.batch_norm_forward(&huge, &one, &zero, &zero, &one, true, 1.0, EPS),
        fwd_name(),
    );
}

fn fwd_name() -> &'static str {
    "batch_norm_forward"
}

fn bwd_name() -> &'static str {
    "batch_norm_backward"
}

#[test]
fn f32_overflow_in_a_sum_is_a_deferred_fault_where_the_cpu_f64_path_survives() {
    // Documented difference (backend/cnn_host.rs): the kernels sum and square
    // in f32, the CPU in f64.
    let (m, c) = (metal(), cpu());
    // avg_pool2d of [f32::MAX; 4]: the CPU's f64 mean is f32::MAX.
    let big = host(&[f32::MAX; 4], &[1, 1, 2, 2]);
    assert_eq!(
        v(&ok("cpu", c.avg_pool2d_forward(&big, [2, 2], [2, 2]))),
        [f32::MAX]
    );
    deferred(
        &m,
        "avg overflow",
        m.avg_pool2d_forward(&up(&m, &big), [2, 2], [2, 2]),
        "avg_pool2d_forward",
    );
    // BatchNorm training, one channel of four values at +-1.2e19: each squared
    // deviation is 1.44e38 (finite in f32), their f32 sum 5.76e38 overflows
    // f32::MAX, while the CPU's f64 variance 1.44e38 and unbiased variance
    // 1.92e38 both fit in f32, so every CPU output is finite.
    let x = host(&[1.2e19, -1.2e19, 1.2e19, -1.2e19], &[4, 1, 1, 1]);
    let (one, zero) = (host(&[1.0], &[1]), host(&[0.0], &[1]));
    let out = ok(
        "cpu",
        c.batch_norm_forward(&x, &one, &zero, &zero, &one, true, MOMENTUM, EPS),
    );
    let running = out.running.as_ref().expect("training");
    for (what, tensor) in [
        ("y", &out.output),
        ("saved mean", &out.saved_mean),
        ("saved invstd", &out.saved_invstd),
        ("running mean", &running.mean),
        ("running var", &running.var),
    ] {
        assert!(
            v(tensor).iter().all(|e| e.is_finite()),
            "cpu {what} not finite"
        );
    }
    let (xd, od, zd) = (up(&m, &x), up(&m, &one), up(&m, &zero));
    deferred(
        &m,
        "bn overflow",
        m.batch_norm_forward(&xd, &od, &zd, &zd, &od, true, MOMENTUM, EPS),
        "batch_norm_forward",
    );
}

#[test]
fn none_of_the_cnn_ops_reads_back_to_the_host() {
    let m = metal();
    let shape = [16, 8, 12, 12];
    let bn = Bn::new(61, shape).up(&m);
    let dy = up(&m, &rand_t(&shape, 62, 1.0));
    let pooled = up(&m, &rand_t(&[16, 8, 6, 6], 63, 1.0));
    ok("sync", m.sync());
    let before = m.budget().device_readbacks();
    ok("avg", m.avg_pool2d_forward(&bn.x, [2, 2], [2, 2]));
    ok(
        "avg bwd",
        m.avg_pool2d_backward(&bn.x, &pooled, [2, 2], [2, 2]),
    );
    ok("global", m.avg_pool2d_forward(&bn.x, [12, 12], [12, 12]));
    for training in [true, false] {
        let out = ok("bn", bn.forward(&m, training));
        ok(
            "bn bwd",
            m.batch_norm_backward(
                &bn.x,
                &bn.w,
                &out.saved_mean,
                &out.saved_invstd,
                &dy,
                training,
            ),
        );
    }
    ok("sync", m.sync());
    assert_eq!(
        m.budget().device_readbacks(),
        before,
        "an op or its sync read a device buffer back to the host"
    );
}
