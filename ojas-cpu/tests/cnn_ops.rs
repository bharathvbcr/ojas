//! Average pooling and BatchNorm2d on the CPU (card ft-96023b34):
//! `avg_pool2d_forward`, `avg_pool2d_backward`, `batch_norm_forward` and
//! `batch_norm_backward`.
//!
//! Values against references that spell out the contract (an ascending `f64`
//! sum rounded once), the global pool at the ResNet-18 shape
//! `[128, 512, 4, 4]`, ten training steps of running statistics, the
//! Exact-tier digest at 1, 2, 3, 7 and 16 threads and under both numerics
//! tiers, and the refusals: a bad rank, a zero kernel or stride, a kernel
//! larger than the input, a zero-size dimension, mismatched channels,
//! `N * H * W == 1` in training, `eps` at or below 0 or NaN, a momentum
//! outside `[0, 1]`, NaN and infinity in every operand, and a budget too small.

use ojas_core::{BackendModule, BatchNormOut, Budget, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_test_support::refusal::expect_refusal;

mod common;
use common::{assert_capacity, assert_nonfinite, assert_range, assert_shape_op, bits, SplitMix64};

const THREADS: [usize; 5] = [1, 2, 3, 7, 16];
const NUMERICS: [Numerics; 2] = [Numerics::Exact, Numerics::Fast];
const EPS: f32 = 1e-5;
const MOMENTUM: f32 = 0.1;

fn backend(threads: usize, numerics: Numerics) -> CpuBackend {
    CpuBackend::with_threads(Budget::new(1 << 32), threads)
        .unwrap()
        .with_numerics(numerics)
}

fn t(data: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_f32(data, shape, &Budget::new(u64::MAX)).unwrap()
}

fn v(t: &Tensor) -> Vec<f32> {
    t.to_f32_vec().unwrap()
}

fn rand_t(rng: &mut SplitMix64, shape: &[usize], scale: f32) -> Tensor {
    t(&rng.vec(shape.iter().product(), scale), shape)
}

/// Values in `[lo, hi)`.
fn rand_range(rng: &mut SplitMix64, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    let mid = 0.5 * (lo + hi);
    rng.vec(n, 0.5 * (hi - lo))
        .into_iter()
        .map(|u| mid + u)
        .collect()
}

/// FNV-1a over the bits of every value of every part.
fn digest(parts: &[&[f32]]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for part in parts {
        for value in *part {
            for byte in value.to_bits().to_le_bytes() {
                h ^= u64::from(byte);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
    h
}

// ---------------------------------------------------------------- pooling --

fn out_extent(size: usize, k: usize, s: usize) -> usize {
    (size - k) / s + 1
}

/// The window means, each an ascending `f64` sum divided by the area.
fn ref_avg_forward(x: &[f32], [n, c, h, w]: [usize; 4], k: [usize; 2], s: [usize; 2]) -> Vec<f32> {
    let (oh, ow) = (out_extent(h, k[0], s[0]), out_extent(w, k[1], s[1]));
    let area = (k[0] * k[1]) as f64;
    let mut out = Vec::with_capacity(n * c * oh * ow);
    for plane in 0..n * c {
        for y in 0..oh {
            for xx in 0..ow {
                let mut sum = 0.0f64;
                for i in 0..k[0] {
                    for j in 0..k[1] {
                        sum += f64::from(x[plane * h * w + (y * s[0] + i) * w + xx * s[1] + j]);
                    }
                }
                out.push((sum / area) as f32);
            }
        }
    }
    out
}

/// The gradient scattered window by window in ascending output order, then
/// divided by the area: the order the CPU's gather sums in.
fn ref_avg_backward(
    dy: &[f32],
    [n, c, h, w]: [usize; 4],
    k: [usize; 2],
    s: [usize; 2],
) -> Vec<f32> {
    let (oh, ow) = (out_extent(h, k[0], s[0]), out_extent(w, k[1], s[1]));
    let area = (k[0] * k[1]) as f64;
    let mut acc = vec![0.0f64; n * c * h * w];
    for plane in 0..n * c {
        for y in 0..oh {
            for xx in 0..ow {
                let g = f64::from(dy[(plane * oh + y) * ow + xx]);
                for i in 0..k[0] {
                    for j in 0..k[1] {
                        acc[plane * h * w + (y * s[0] + i) * w + xx * s[1] + j] += g;
                    }
                }
            }
        }
    }
    acc.into_iter().map(|a| (a / area) as f32).collect()
}

#[test]
fn avg_pool_of_a_known_image_is_the_window_means() {
    let cpu = backend(1, Numerics::Exact);
    let x: Vec<f32> = (1..=16).map(|i| i as f32).collect();
    let img = t(&x, &[1, 1, 4, 4]);
    let y = cpu.avg_pool2d_forward(&img, [2, 2], [2, 2]).unwrap();
    assert_eq!(y.shape(), [1, 1, 2, 2].as_slice());
    assert_eq!(v(&y), [3.5, 5.5, 11.5, 13.5]);
    // Overlapping 2 x 2 windows at stride 1.
    let y = cpu.avg_pool2d_forward(&img, [2, 2], [1, 1]).unwrap();
    assert_eq!(y.shape(), [1, 1, 3, 3].as_slice());
    assert_eq!(v(&y), [3.5, 4.5, 5.5, 7.5, 8.5, 9.5, 11.5, 12.5, 13.5]);
    // Floor mode: 3 x 3 at stride 2 on 4 x 4 is one window; row 3 and column 3
    // are in no window.
    let y = cpu.avg_pool2d_forward(&img, [3, 3], [2, 2]).unwrap();
    assert_eq!(y.shape(), [1, 1, 1, 1].as_slice());
    assert_eq!(v(&y), [6.0]);
    // Global average pooling is kernel = stride = [H, W].
    let y = cpu.avg_pool2d_forward(&img, [4, 4], [4, 4]).unwrap();
    assert_eq!(y.shape(), [1, 1, 1, 1].as_slice());
    assert_eq!(v(&y), [8.5]);
    // The gradient of the 2 x 2 / 2 pool: each input gets its window's grad / 4.
    let dy = t(&[4.0, 8.0, 12.0, 16.0], &[1, 1, 2, 2]);
    let dx = cpu.avg_pool2d_backward(&img, &dy, [2, 2], [2, 2]).unwrap();
    assert_eq!(
        v(&dx),
        [1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.0, 4.0, 4.0]
    );
    // An input no window covers has a zero gradient.
    let dx = cpu
        .avg_pool2d_backward(&img, &t(&[9.0], &[1, 1, 1, 1]), [3, 3], [2, 2])
        .unwrap();
    let covered = [0, 1, 2, 4, 5, 6, 8, 9, 10];
    for (i, &g) in v(&dx).iter().enumerate() {
        assert_eq!(g, if covered.contains(&i) { 1.0 } else { 0.0 }, "input {i}");
    }
}

#[test]
fn avg_pool_equals_the_reference_for_every_geometry() {
    let mut rng = SplitMix64(7);
    let shape = [2, 3, 8, 8];
    let x = rand_t(&mut rng, &shape, 2.0);
    for (k, s) in [
        ([2, 2], [2, 2]),
        ([3, 3], [2, 2]),
        ([3, 3], [1, 1]),
        ([2, 3], [3, 1]),
        ([8, 8], [8, 8]),
    ] {
        for numerics in NUMERICS {
            let cpu = backend(1, numerics);
            let y = cpu.avg_pool2d_forward(&x, k, s).unwrap();
            let want = ref_avg_forward(&v(&x), shape, k, s);
            assert_eq!(
                bits(&v(&y)),
                bits(&want),
                "forward {k:?}/{s:?} {numerics:?}"
            );
            let (oh, ow) = (out_extent(8, k[0], s[0]), out_extent(8, k[1], s[1]));
            let dy = rand_t(&mut rng, &[2, 3, oh, ow], 1.0);
            let dx = cpu.avg_pool2d_backward(&x, &dy, k, s).unwrap();
            let want = ref_avg_backward(&v(&dy), shape, k, s);
            assert_eq!(dx.shape(), shape.as_slice());
            assert_eq!(
                bits(&v(&dx)),
                bits(&want),
                "backward {k:?}/{s:?} {numerics:?}"
            );
        }
    }
}

#[test]
fn global_average_pool_at_the_resnet18_shape() {
    let mut rng = SplitMix64(11);
    let shape = [128, 512, 4, 4];
    let x = rand_t(&mut rng, &shape, 1.0);
    let cpu = backend(4, Numerics::Exact);
    let y = cpu.avg_pool2d_forward(&x, [4, 4], [4, 4]).unwrap();
    assert_eq!(y.shape(), [128, 512, 1, 1].as_slice());
    assert_eq!(
        bits(&v(&y)),
        bits(&ref_avg_forward(&v(&x), shape, [4, 4], [4, 4]))
    );
    let dy = rand_t(&mut rng, &[128, 512, 1, 1], 1.0);
    let dx = cpu.avg_pool2d_backward(&x, &dy, [4, 4], [4, 4]).unwrap();
    let want = ref_avg_backward(&v(&dy), shape, [4, 4], [4, 4]);
    assert_eq!(bits(&v(&dx)), bits(&want));
    // Every input of a plane gets the same value: dy / 16, exactly.
    for (plane, &g) in v(&dy).iter().enumerate() {
        let want = (f64::from(g) / 16.0) as f32;
        assert!(v(&dx)[plane * 16..(plane + 1) * 16]
            .iter()
            .all(|&d| d == want));
    }
}

#[test]
fn avg_pool_refuses_what_max_pool_refuses_under_its_own_name() {
    let cpu = backend(1, Numerics::Exact);
    let x = t(&[1.0; 16], &[1, 1, 4, 4]);
    let dy = t(&[1.0; 4], &[1, 1, 2, 2]);
    let fwd = "avg_pool2d_forward";
    let bwd = "avg_pool2d_backward";
    // Kernel or stride 0, a kernel larger than the input.
    for (k, s) in [
        ([0, 2], [2, 2]),
        ([2, 0], [2, 2]),
        ([2, 2], [0, 2]),
        ([2, 2], [2, 0]),
        ([5, 2], [2, 2]),
        ([2, 5], [1, 1]),
    ] {
        assert_shape_op(cpu.avg_pool2d_forward(&x, k, s), fwd);
        assert_shape_op(cpu.avg_pool2d_backward(&x, &dy, k, s), bwd);
    }
    // A rank other than 4.
    assert_shape_op(
        cpu.avg_pool2d_forward(&t(&[1.0; 16], &[4, 4]), [2, 2], [2, 2]),
        fwd,
    );
    assert_shape_op(
        cpu.avg_pool2d_forward(&t(&[1.0; 16], &[1, 4, 4]), [2, 2], [2, 2]),
        fwd,
    );
    // A zero-size dimension, in the input and in the gradient.
    assert_shape_op(
        cpu.avg_pool2d_forward(&t(&[], &[0, 1, 4, 4]), [2, 2], [2, 2]),
        fwd,
    );
    assert_shape_op(
        cpu.avg_pool2d_forward(&t(&[], &[1, 0, 4, 4]), [2, 2], [2, 2]),
        fwd,
    );
    assert_shape_op(
        cpu.avg_pool2d_backward(&x, &t(&[], &[1, 0, 2, 2]), [2, 2], [2, 2]),
        bwd,
    );
    // A gradient of the wrong shape: channels, spatial extent, batch.
    for bad in [[1, 2, 2, 2], [1, 1, 3, 2], [2, 1, 2, 2]] {
        let n: usize = bad.iter().product();
        assert_shape_op(
            cpu.avg_pool2d_backward(&x, &t(&vec![1.0; n], &bad), [2, 2], [2, 2]),
            bwd,
        );
    }
    // Not F32.
    let ids = Tensor::from_u32(&[1; 16], &[1, 1, 4, 4], &Budget::new(1 << 10)).unwrap();
    expect_refusal(
        "expected Dtype",
        cpu.avg_pool2d_forward(&ids, [2, 2], [2, 2]),
        |e| matches!(e, OjasError::Dtype { .. }),
    );
    // A budget too small for the output.
    let tight = CpuBackend::with_threads(Budget::new(8), 1).unwrap();
    assert_capacity(tight.avg_pool2d_forward(&x, [2, 2], [1, 1]));
    assert_capacity(tight.avg_pool2d_backward(&x, &dy, [2, 2], [2, 2]));
}

#[test]
fn avg_pool_scans_the_whole_forward_input_and_only_the_gradient_of_the_backward() {
    let cpu = backend(1, Numerics::Exact);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        // Row 3 and column 3 are in no 3 x 3 / 2 window: still refused.
        for at in [0, 5, 15] {
            let mut data = vec![1.0f32; 16];
            data[at] = bad;
            assert_nonfinite(cpu.avg_pool2d_forward(&t(&data, &[1, 1, 4, 4]), [3, 3], [2, 2]));
        }
        let dy = t(&[1.0, bad, 1.0, 1.0], &[1, 1, 2, 2]);
        let x = t(&[1.0; 16], &[1, 1, 4, 4]);
        assert_nonfinite(cpu.avg_pool2d_backward(&x, &dy, [2, 2], [2, 2]));
        // The forward's input is read for its shape only by the backward.
        let mut poisoned = vec![1.0f32; 16];
        poisoned[3] = bad;
        let ok_dy = t(&[1.0; 4], &[1, 1, 2, 2]);
        cpu.avg_pool2d_backward(&t(&poisoned, &[1, 1, 4, 4]), &ok_dy, [2, 2], [2, 2])
            .unwrap();
    }
    // A window sum that overflows f32 in f64's range is fine: the mean is finite.
    let big = t(&[f32::MAX; 4], &[1, 1, 2, 2]);
    assert_eq!(
        v(&cpu.avg_pool2d_forward(&big, [2, 2], [2, 2]).unwrap()),
        [f32::MAX]
    );
}

#[test]
fn avg_pool_digest_is_identical_at_every_thread_count_and_tier() {
    let mut rng = SplitMix64(31);
    let shape = [4, 8, 16, 16];
    let x = rand_t(&mut rng, &shape, 2.0);
    for (k, s) in [([2, 2], [2, 2]), ([3, 3], [2, 2]), ([16, 16], [16, 16])] {
        let (oh, ow) = (out_extent(16, k[0], s[0]), out_extent(16, k[1], s[1]));
        let dy = rand_t(&mut rng, &[4, 8, oh, ow], 1.0);
        let run = |threads: usize, numerics: Numerics| {
            let cpu = backend(threads, numerics);
            let y = v(&cpu.avg_pool2d_forward(&x, k, s).unwrap());
            let dx = v(&cpu.avg_pool2d_backward(&x, &dy, k, s).unwrap());
            digest(&[&y, &dx])
        };
        let want = run(1, Numerics::Exact);
        for threads in THREADS {
            for numerics in NUMERICS {
                assert_eq!(
                    run(threads, numerics),
                    want,
                    "{k:?}/{s:?} {threads} threads {numerics:?}"
                );
            }
        }
    }
}

// -------------------------------------------------------------- BatchNorm --

/// The operands of one BatchNorm2d call.
struct Bn {
    x: Tensor,
    w: Tensor,
    b: Tensor,
    rm: Tensor,
    rv: Tensor,
}

impl Bn {
    fn new(seed: u64, shape: [usize; 4]) -> Self {
        let mut rng = SplitMix64(seed);
        let c = shape[1];
        // Channels with distinct means and spreads, so a channel mixed up with
        // another cannot pass.
        let n: usize = shape.iter().product();
        let mut x = rng.vec(n, 1.0);
        for (i, value) in x.iter_mut().enumerate() {
            let channel = (i / (shape[2] * shape[3])) % c;
            *value = *value * (1.0 + 0.5 * channel as f32) + 0.3 * channel as f32 - 0.2;
        }
        Self {
            x: t(&x, &shape),
            w: t(&rand_range(&mut rng, c, 0.5, 1.5), &[c]),
            b: t(&rng.vec(c, 0.5), &[c]),
            rm: t(&rng.vec(c, 0.5), &[c]),
            rv: t(&rand_range(&mut rng, c, 0.5, 1.5), &[c]),
        }
    }

    fn forward(&self, cpu: &CpuBackend, training: bool) -> Result<BatchNormOut, OjasError> {
        cpu.batch_norm_forward(
            &self.x, &self.w, &self.b, &self.rm, &self.rv, training, MOMENTUM, EPS,
        )
    }
}

struct RefBn {
    y: Vec<f32>,
    mean: Vec<f32>,
    invstd: Vec<f32>,
    rm: Vec<f32>,
    rv: Vec<f32>,
}

/// The forward spelled out: per channel, an ascending `f64` two-pass biased
/// variance, the statistics rounded once to `f32`, the output formed in `f64`
/// from those rounded values, and the running update in `f64`.
#[allow(clippy::too_many_arguments)]
fn ref_forward(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    rm: &[f32],
    rv: &[f32],
    [n, c, h, wd]: [usize; 4],
    training: bool,
    momentum: f32,
    eps: f32,
) -> RefBn {
    let spatial = h * wd;
    let count = (n * spatial) as f64;
    let (mut mean, mut invstd, mut new_rm, mut new_rv) = (vec![], vec![], vec![], vec![]);
    for ch in 0..c {
        let at = |img: usize, s: usize| f64::from(x[(img * c + ch) * spatial + s]);
        if training {
            let mut sum = 0.0f64;
            for img in 0..n {
                for s in 0..spatial {
                    sum += at(img, s);
                }
            }
            let m = sum / count;
            let mut sq = 0.0f64;
            for img in 0..n {
                for s in 0..spatial {
                    sq += (at(img, s) - m) * (at(img, s) - m);
                }
            }
            let var = sq / count;
            mean.push(m as f32);
            invstd.push((1.0 / (var + f64::from(eps)).sqrt()) as f32);
            let mom = f64::from(momentum);
            new_rm.push(((1.0 - mom) * f64::from(rm[ch]) + mom * m) as f32);
            new_rv.push(
                ((1.0 - mom) * f64::from(rv[ch]) + mom * (var * count / (count - 1.0))) as f32,
            );
        } else {
            mean.push(rm[ch]);
            invstd.push((1.0 / (f64::from(rv[ch]) + f64::from(eps)).sqrt()) as f32);
            new_rm.push(rm[ch]);
            new_rv.push(rv[ch]);
        }
    }
    let mut y = Vec::with_capacity(x.len());
    for (i, &value) in x.iter().enumerate() {
        let ch = (i / spatial) % c;
        let xhat = (f64::from(value) - f64::from(mean[ch])) * f64::from(invstd[ch]);
        y.push((xhat * f64::from(w[ch]) + f64::from(b[ch])) as f32);
    }
    RefBn {
        y,
        mean,
        invstd,
        rm: new_rm,
        rv: new_rv,
    }
}

/// `(dx, dweight, dbias)` from the saved statistics, in `f64`.
fn ref_backward(
    x: &[f32],
    w: &[f32],
    mean: &[f32],
    invstd: &[f32],
    dy: &[f32],
    [n, c, h, wd]: [usize; 4],
    training: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let spatial = h * wd;
    let count = (n * spatial) as f64;
    let (mut db, mut dw) = (vec![0.0f64; c], vec![0.0f64; c]);
    for (i, (&xv, &g)) in x.iter().zip(dy).enumerate() {
        let ch = (i / spatial) % c;
        let xhat = (f64::from(xv) - f64::from(mean[ch])) * f64::from(invstd[ch]);
        db[ch] += f64::from(g);
        dw[ch] += f64::from(g) * xhat;
    }
    let dx = x
        .iter()
        .zip(dy)
        .enumerate()
        .map(|(i, (&xv, &g))| {
            let ch = (i / spatial) % c;
            let (iv, wc) = (f64::from(invstd[ch]), f64::from(w[ch]));
            let g = f64::from(g);
            if training {
                let xhat = (f64::from(xv) - f64::from(mean[ch])) * iv;
                (wc * iv * (g - db[ch] / count - xhat * dw[ch] / count)) as f32
            } else {
                (g * (wc * iv)) as f32
            }
        })
        .collect();
    (
        dx,
        dw.into_iter().map(|s| s as f32).collect(),
        db.into_iter().map(|s| s as f32).collect(),
    )
}

#[test]
fn training_forward_equals_the_reference_and_normalises_each_channel() {
    for shape in [[4, 3, 5, 5], [2, 4, 3, 3], [1, 2, 4, 4], [5, 1, 1, 7]] {
        let bn = Bn::new(3, shape);
        let want = ref_forward(
            &v(&bn.x),
            &v(&bn.w),
            &v(&bn.b),
            &v(&bn.rm),
            &v(&bn.rv),
            shape,
            true,
            MOMENTUM,
            EPS,
        );
        for numerics in NUMERICS {
            let out = bn.forward(&backend(1, numerics), true).unwrap();
            assert_eq!(out.output.shape(), shape.as_slice());
            assert_eq!(bits(&v(&out.output)), bits(&want.y), "{shape:?} y");
            assert_eq!(
                bits(&v(&out.saved_mean)),
                bits(&want.mean),
                "{shape:?} mean"
            );
            assert_eq!(
                bits(&v(&out.saved_invstd)),
                bits(&want.invstd),
                "{shape:?} invstd"
            );
            let running = out
                .running
                .expect("training returns the running statistics");
            assert_eq!(
                bits(&v(&running.mean)),
                bits(&want.rm),
                "{shape:?} running mean"
            );
            assert_eq!(
                bits(&v(&running.var)),
                bits(&want.rv),
                "{shape:?} running var"
            );
        }
    }
    // With weight 1 and bias 0 every channel has mean 0 and variance 1 (less
    // the eps shrinkage), whatever its input mean and spread.
    let shape = [4, 3, 5, 5];
    let mut bn = Bn::new(5, shape);
    bn.w = t(&[1.0; 3], &[3]);
    bn.b = t(&[0.0; 3], &[3]);
    let y = v(&bn
        .forward(&backend(1, Numerics::Exact), true)
        .unwrap()
        .output);
    for ch in 0..3 {
        let vals: Vec<f64> = (0..4)
            .flat_map(|img| (0..25).map(move |s| (img * 3 + ch) * 25 + s))
            .map(|i| f64::from(y[i]))
            .collect();
        let m = vals.iter().sum::<f64>() / vals.len() as f64;
        let var = vals.iter().map(|a| (a - m) * (a - m)).sum::<f64>() / vals.len() as f64;
        assert!(m.abs() < 1e-6, "channel {ch} mean {m}");
        assert!((var - 1.0).abs() < 1e-3, "channel {ch} variance {var}");
    }
}

#[test]
fn running_statistics_after_ten_training_steps_equal_the_reference() {
    let shape = [4, 3, 6, 6];
    let mut rng = SplitMix64(17);
    let cpu = backend(3, Numerics::Exact);
    let bn = Bn::new(9, shape);
    let (mut rm, mut rv) = (bn.rm.clone(), bn.rv.clone());
    let (mut want_rm, mut want_rv) = (v(&bn.rm), v(&bn.rv));
    for step in 0..10 {
        let x = rand_t(&mut rng, &shape, 1.0 + step as f32 * 0.1);
        let out = cpu
            .batch_norm_forward(&x, &bn.w, &bn.b, &rm, &rv, true, MOMENTUM, EPS)
            .unwrap();
        let r = ref_forward(
            &v(&x),
            &v(&bn.w),
            &v(&bn.b),
            &want_rm,
            &want_rv,
            shape,
            true,
            MOMENTUM,
            EPS,
        );
        want_rm = r.rm;
        want_rv = r.rv;
        let running = out.running.unwrap();
        rm = running.mean;
        rv = running.var;
        assert_eq!(bits(&v(&rm)), bits(&want_rm), "step {step} running mean");
        assert_eq!(bits(&v(&rv)), bits(&want_rv), "step {step} running var");
    }
    // The running variance uses the unbiased batch variance: with momentum 1
    // it is exactly var * n / (n - 1).
    let x = t(&[1.0, 3.0], &[2, 1, 1, 1]);
    let one = t(&[1.0], &[1]);
    let zero = t(&[0.0], &[1]);
    let out = cpu
        .batch_norm_forward(&x, &one, &zero, &zero, &one, true, 1.0, EPS)
        .unwrap();
    let running = out.running.unwrap();
    assert_eq!(v(&running.mean), [2.0]);
    // Biased variance 1, unbiased 2.
    assert_eq!(v(&running.var), [2.0]);
}

#[test]
fn eval_forward_uses_the_running_statistics_and_updates_nothing() {
    for shape in [[3, 4, 2, 2], [1, 4, 1, 1]] {
        let bn = Bn::new(21, shape);
        let want = ref_forward(
            &v(&bn.x),
            &v(&bn.w),
            &v(&bn.b),
            &v(&bn.rm),
            &v(&bn.rv),
            shape,
            false,
            MOMENTUM,
            EPS,
        );
        let out = bn.forward(&backend(2, Numerics::Exact), false).unwrap();
        assert!(out.running.is_none(), "eval returns no running statistics");
        assert_eq!(bits(&v(&out.output)), bits(&want.y));
        assert_eq!(bits(&v(&out.saved_mean)), bits(&v(&bn.rm)));
        assert_eq!(bits(&v(&out.saved_invstd)), bits(&want.invstd));
    }
}

#[test]
fn backward_equals_the_reference_in_training_and_in_eval() {
    for shape in [[4, 3, 5, 5], [2, 4, 3, 3], [1, 2, 4, 4]] {
        let mut rng = SplitMix64(41);
        let bn = Bn::new(13, shape);
        let dy = rand_t(&mut rng, &shape, 1.0);
        for training in [true, false] {
            for numerics in NUMERICS {
                let cpu = backend(1, numerics);
                let fwd = bn.forward(&cpu, training).unwrap();
                let g = cpu
                    .batch_norm_backward(
                        &bn.x,
                        &bn.w,
                        &fwd.saved_mean,
                        &fwd.saved_invstd,
                        &dy,
                        training,
                    )
                    .unwrap();
                let (dx, dw, db) = ref_backward(
                    &v(&bn.x),
                    &v(&bn.w),
                    &v(&fwd.saved_mean),
                    &v(&fwd.saved_invstd),
                    &v(&dy),
                    shape,
                    training,
                );
                assert_eq!(g.input.shape(), shape.as_slice());
                assert_eq!(g.weight.shape(), [shape[1]].as_slice());
                assert_eq!(g.bias.shape(), [shape[1]].as_slice());
                assert_eq!(
                    bits(&v(&g.input)),
                    bits(&dx),
                    "{shape:?} training {training} dx"
                );
                assert_eq!(
                    bits(&v(&g.weight)),
                    bits(&dw),
                    "{shape:?} training {training} dweight"
                );
                assert_eq!(
                    bits(&v(&g.bias)),
                    bits(&db),
                    "{shape:?} training {training} dbias"
                );
            }
        }
    }
}

#[test]
fn a_constant_gradient_through_training_batch_norm_has_zero_input_gradient() {
    // The classic degenerate case: y's mean over a channel is fixed by the
    // normalisation, so a loss that is the plain sum of y cannot move x.
    let shape = [3, 2, 4, 4];
    let bn = Bn::new(25, shape);
    let cpu = backend(1, Numerics::Exact);
    let fwd = bn.forward(&cpu, true).unwrap();
    let ones = t(&vec![1.0; shape.iter().product()], &shape);
    let g = cpu
        .batch_norm_backward(
            &bn.x,
            &bn.w,
            &fwd.saved_mean,
            &fwd.saved_invstd,
            &ones,
            true,
        )
        .unwrap();
    for value in v(&g.input) {
        assert!(value.abs() < 1e-5, "dx {value}");
    }
    // dbias is the count, and eval mode (constants) does pass the gradient on.
    assert_eq!(v(&g.bias), [48.0, 48.0]);
    let g = cpu
        .batch_norm_backward(
            &bn.x,
            &bn.w,
            &fwd.saved_mean,
            &fwd.saved_invstd,
            &ones,
            false,
        )
        .unwrap();
    assert!(v(&g.input).iter().any(|d| d.abs() > 0.1));
}

#[test]
fn batch_norm_digest_is_identical_at_every_thread_count_and_tier() {
    let shape = [8, 6, 12, 12];
    let bn = Bn::new(51, shape);
    let mut rng = SplitMix64(52);
    let dy = rand_t(&mut rng, &shape, 1.0);
    for training in [true, false] {
        let run = |threads: usize, numerics: Numerics| {
            let cpu = backend(threads, numerics);
            let out = bn.forward(&cpu, training).unwrap();
            let g = cpu
                .batch_norm_backward(
                    &bn.x,
                    &bn.w,
                    &out.saved_mean,
                    &out.saved_invstd,
                    &dy,
                    training,
                )
                .unwrap();
            let y = v(&out.output);
            let (mean, invstd) = (v(&out.saved_mean), v(&out.saved_invstd));
            let (rm, rv) = out
                .running
                .map(|r| (v(&r.mean), v(&r.var)))
                .unwrap_or_default();
            let (dx, dw, db) = (v(&g.input), v(&g.weight), v(&g.bias));
            digest(&[&y, &mean, &invstd, &rm, &rv, &dx, &dw, &db])
        };
        let want = run(1, Numerics::Exact);
        for threads in THREADS {
            for numerics in NUMERICS {
                assert_eq!(
                    run(threads, numerics),
                    want,
                    "training {training} {threads} threads {numerics:?}"
                );
            }
        }
    }
}

#[test]
fn batch_norm_refuses_each_malformed_call_under_its_own_name() {
    let cpu = backend(1, Numerics::Exact);
    let fwd = "batch_norm_forward";
    let bwd = "batch_norm_backward";
    let bn = Bn::new(61, [2, 4, 3, 3]);
    let call =
        |x: &Tensor, w: &Tensor, b: &Tensor, rm: &Tensor, rv: &Tensor, training, momentum, eps| {
            cpu.batch_norm_forward(x, w, b, rm, rv, training, momentum, eps)
        };
    // N * H * W == 1 in training: a typed Shape error. Eval takes it.
    let single = Bn::new(62, [1, 4, 1, 1]);
    assert_shape_op(single.forward(&cpu, true), fwd);
    single.forward(&cpu, false).unwrap();
    assert_shape_op(
        cpu.batch_norm_backward(
            &single.x, &single.w, &single.rm, &single.rv, &single.x, true,
        ),
        bwd,
    );
    // A rank other than 4.
    for shape in [vec![4], vec![2, 4], vec![2, 4, 3]] {
        let n: usize = shape.iter().product();
        assert_shape_op(
            call(
                &t(&vec![1.0; n], &shape),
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
    // A zero-size dimension, each axis.
    for shape in [[0, 4, 3, 3], [2, 0, 3, 3], [2, 4, 0, 3], [2, 4, 3, 0]] {
        let x = t(&[], &shape);
        assert_shape_op(
            call(&x, &bn.w, &bn.b, &bn.rm, &bn.rv, true, MOMENTUM, EPS),
            fwd,
        );
        assert_shape_op(
            call(&x, &bn.w, &bn.b, &bn.rm, &bn.rv, false, MOMENTUM, EPS),
            fwd,
        );
    }
    // Mismatched channels, each vector in turn.
    let c3 = t(&[1.0; 3], &[3]);
    assert_shape_op(
        call(&bn.x, &c3, &bn.b, &bn.rm, &bn.rv, true, MOMENTUM, EPS),
        fwd,
    );
    assert_shape_op(
        call(&bn.x, &bn.w, &c3, &bn.rm, &bn.rv, true, MOMENTUM, EPS),
        fwd,
    );
    assert_shape_op(
        call(&bn.x, &bn.w, &bn.b, &c3, &bn.rv, true, MOMENTUM, EPS),
        fwd,
    );
    assert_shape_op(
        call(&bn.x, &bn.w, &bn.b, &bn.rm, &c3, true, MOMENTUM, EPS),
        fwd,
    );
    let fine = bn.forward(&cpu, true).unwrap();
    let dy = t(&[1.0; 72], &[2, 4, 3, 3]);
    assert_shape_op(
        cpu.batch_norm_backward(&bn.x, &c3, &fine.saved_mean, &fine.saved_invstd, &dy, true),
        bwd,
    );
    assert_shape_op(
        cpu.batch_norm_backward(&bn.x, &bn.w, &c3, &fine.saved_invstd, &dy, true),
        bwd,
    );
    assert_shape_op(
        cpu.batch_norm_backward(&bn.x, &bn.w, &fine.saved_mean, &c3, &dy, true),
        bwd,
    );
    // A gradient shaped unlike the input.
    assert_shape_op(
        cpu.batch_norm_backward(
            &bn.x,
            &bn.w,
            &fine.saved_mean,
            &fine.saved_invstd,
            &t(&[1.0; 36], &[1, 4, 3, 3]),
            true,
        ),
        bwd,
    );
    // eps at or below 0, or not finite; momentum outside [0, 1] or not finite.
    for eps in [0.0, -1e-5] {
        assert_range(call(
            &bn.x, &bn.w, &bn.b, &bn.rm, &bn.rv, true, MOMENTUM, eps,
        ));
    }
    for eps in [f32::NAN, f32::INFINITY] {
        assert_nonfinite(call(
            &bn.x, &bn.w, &bn.b, &bn.rm, &bn.rv, true, MOMENTUM, eps,
        ));
    }
    for momentum in [-0.01, 1.01, 2.0] {
        assert_range(call(
            &bn.x, &bn.w, &bn.b, &bn.rm, &bn.rv, true, momentum, EPS,
        ));
        assert_range(call(
            &bn.x, &bn.w, &bn.b, &bn.rm, &bn.rv, false, momentum, EPS,
        ));
    }
    for momentum in [f32::NAN, f32::INFINITY] {
        assert_nonfinite(call(
            &bn.x, &bn.w, &bn.b, &bn.rm, &bn.rv, true, momentum, EPS,
        ));
    }
    // Not F32.
    let ids = Tensor::from_u32(&[1; 4], &[4], &Budget::new(1 << 10)).unwrap();
    expect_refusal(
        "expected Dtype",
        call(&bn.x, &ids, &bn.b, &bn.rm, &bn.rv, true, MOMENTUM, EPS),
        |e| matches!(e, OjasError::Dtype { .. }),
    );
    // A budget too small for the outputs.
    let tight = CpuBackend::with_threads(Budget::new(64), 1).unwrap();
    assert_capacity(
        tight.batch_norm_forward(&bn.x, &bn.w, &bn.b, &bn.rm, &bn.rv, true, MOMENTUM, EPS),
    );
    assert_capacity(tight.batch_norm_backward(
        &bn.x,
        &bn.w,
        &fine.saved_mean,
        &fine.saved_invstd,
        &dy,
        true,
    ));
}

#[test]
fn batch_norm_refuses_nan_and_infinity_in_every_operand_and_an_overflowing_statistic() {
    let cpu = backend(1, Numerics::Exact);
    let bn = Bn::new(71, [2, 4, 3, 3]);
    let fine = bn.forward(&cpu, true).unwrap();
    let dy = t(&[1.0; 72], &[2, 4, 3, 3]);
    let poison = |tensor: &Tensor, at: usize, bad: f32| {
        let mut data = v(tensor);
        data[at] = bad;
        t(&data, tensor.shape())
    };
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for training in [true, false] {
            let call = |x: &Tensor, w: &Tensor, b: &Tensor, rm: &Tensor, rv: &Tensor| {
                cpu.batch_norm_forward(x, w, b, rm, rv, training, MOMENTUM, EPS)
            };
            assert_nonfinite(call(&poison(&bn.x, 40, bad), &bn.w, &bn.b, &bn.rm, &bn.rv));
            assert_nonfinite(call(&bn.x, &poison(&bn.w, 1, bad), &bn.b, &bn.rm, &bn.rv));
            assert_nonfinite(call(&bn.x, &bn.w, &poison(&bn.b, 2, bad), &bn.rm, &bn.rv));
            assert_nonfinite(call(&bn.x, &bn.w, &bn.b, &poison(&bn.rm, 3, bad), &bn.rv));
            assert_nonfinite(call(&bn.x, &bn.w, &bn.b, &bn.rm, &poison(&bn.rv, 0, bad)));
            let back = |x: &Tensor, w: &Tensor, m: &Tensor, i: &Tensor, g: &Tensor| {
                cpu.batch_norm_backward(x, w, m, i, g, training)
            };
            let (m, i) = (&fine.saved_mean, &fine.saved_invstd);
            assert_nonfinite(back(&poison(&bn.x, 7, bad), &bn.w, m, i, &dy));
            assert_nonfinite(back(&bn.x, &poison(&bn.w, 1, bad), m, i, &dy));
            assert_nonfinite(back(&bn.x, &bn.w, &poison(m, 2, bad), i, &dy));
            assert_nonfinite(back(&bn.x, &bn.w, m, &poison(i, 3, bad), &dy));
            assert_nonfinite(back(&bn.x, &bn.w, m, i, &poison(&dy, 70, bad)));
        }
    }
    // An eval running variance below -eps makes the invstd a NaN: refused, not returned.
    let negative = t(&[-1.0, 1.0, 1.0, 1.0], &[4]);
    assert_nonfinite(
        cpu.batch_norm_forward(&bn.x, &bn.w, &bn.b, &bn.rm, &negative, false, MOMENTUM, EPS),
    );
    // A training statistic that overflows f32 (the batch variance of values near
    // the f32 limit is above it) is refused, not returned as an infinity.
    let huge = t(&[f32::MAX, -f32::MAX], &[2, 1, 1, 1]);
    let one = t(&[1.0], &[1]);
    let zero = t(&[0.0], &[1]);
    assert_nonfinite(cpu.batch_norm_forward(&huge, &one, &zero, &zero, &one, true, 1.0, EPS));
}
