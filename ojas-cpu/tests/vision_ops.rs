//! The vision-op remainder on the CPU (card ft-4f11ce5a): `tanh_forward`,
//! `tanh_backward`, `reduce_sum`, `reduce_mean`, their two backwards and
//! `linear_backward_weight`.
//!
//! Values against `f64` references, the Exact-tier digest at 1, 2, 3, 7 and 16
//! threads, the refusals (an axis out of range, an empty extent, a rank-1 and
//! a rank-0 input, NaN and infinity, a transposed view, a gradient of the
//! wrong shape, a budget too small), and the weight-gradient-only backward
//! against the full path bit for bit and byte for byte.

use ojas_core::{
    BackendCore, BackendFloat, BackendModule, Budget, DType, Numerics, OjasError, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_test_support::refusal::expect_refusal;

mod common;
use common::{assert_capacity, assert_nonfinite, assert_shape, assert_shape_op, bits, SplitMix64};

const THREADS: [usize; 5] = [1, 2, 3, 7, 16];
const NUMERICS: [Numerics; 2] = [Numerics::Exact, Numerics::Fast];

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

/// `(outer, axis_len, inner)` of reducing `shape` over `axis`.
fn lanes(shape: &[usize], axis: usize) -> (usize, usize, usize) {
    (
        shape[..axis].iter().product(),
        shape[axis],
        shape[axis + 1..].iter().product(),
    )
}

/// The sum (or mean) over `axis`: ascending `f64`, rounded once.
fn ref_reduce(x: &[f32], shape: &[usize], axis: usize, mean: bool) -> Vec<f32> {
    let (outer, len, inner) = lanes(shape, axis);
    let mut out = Vec::with_capacity(outer * inner);
    for o in 0..outer {
        for i in 0..inner {
            let mut sum = 0.0f64;
            for a in 0..len {
                sum += f64::from(x[(o * len + a) * inner + i]);
            }
            out.push((if mean { sum / len as f64 } else { sum }) as f32);
        }
    }
    out
}

/// The gradient of the reduction spread back over `axis`.
fn ref_spread(g: &[f32], shape: &[usize], axis: usize, mean: bool) -> Vec<f32> {
    let (outer, len, inner) = lanes(shape, axis);
    let mut out = Vec::with_capacity(outer * len * inner);
    for o in 0..outer {
        for _ in 0..len {
            for i in 0..inner {
                let value = g[o * inner + i];
                out.push(if mean {
                    (f64::from(value) / len as f64) as f32
                } else {
                    value
                });
            }
        }
    }
    out
}

fn without(shape: &[usize], axis: usize) -> Vec<usize> {
    let mut out = shape.to_vec();
    out.remove(axis);
    out
}

#[test]
fn tanh_is_within_one_f32_ulp_of_the_libm_value() {
    let mut rng = SplitMix64(21);
    let mut data = rng.vec(2000, 6.0);
    data.extend([
        0.0,
        -0.0,
        1e-30,
        -1e-30,
        f32::from_bits(1),
        0.0999999,
        0.1,
        0.1000001,
        -0.09999,
        9.0,
        -9.0,
        20.0,
        -20.0,
        f32::MAX,
        f32::MIN,
    ]);
    let n = data.len();
    let x = t(&data, &[n]);
    for numerics in NUMERICS {
        let y = v(&backend(1, numerics).tanh_forward(&x).unwrap());
        for (&got, &inp) in y.iter().zip(&data) {
            let want = f64::from(inp).tanh();
            let err = (f64::from(got) - want).abs();
            assert!(
                err <= 6.1e-8 * want.abs(),
                "tanh({inp:e}) = {got:e}, want {want:e} ({numerics:?})"
            );
            assert_eq!(
                got.is_sign_negative(),
                inp.is_sign_negative(),
                "sign of tanh({inp:e})"
            );
        }
    }
}

#[test]
fn tanh_backward_is_dy_times_one_minus_y_squared_from_the_output() {
    let mut rng = SplitMix64(22);
    let xs = rng.vec(1500, 5.0);
    let n = xs.len();
    let be = backend(1, Numerics::Exact);
    let y = be.tanh_forward(&t(&xs, &[n])).unwrap();
    let ys = v(&y);
    let gs = rng.vec(n, 3.0);
    let dx = v(&be.tanh_backward(&y, &t(&gs, &[n])).unwrap());
    for i in 0..n {
        let want = (f64::from(gs[i]) * (1.0 - f64::from(ys[i]) * f64::from(ys[i]))) as f32;
        assert_eq!(dx[i].to_bits(), want.to_bits(), "i = {i}, y = {:e}", ys[i]);
    }
    // At the saturated end the slope is exactly zero, not a rounding of one.
    let sat = be
        .tanh_backward(&t(&[1.0, -1.0], &[2]), &t(&[5.0, 5.0], &[2]))
        .unwrap();
    assert_eq!(v(&sat), [0.0, 0.0]);
}

#[test]
fn tanh_digest_is_identical_at_every_thread_count_and_tier() {
    let mut rng = SplitMix64(23);
    let shape = [6, 64, 40, 40];
    let n: usize = shape.iter().product();
    let x = t(&rng.vec(n, 3.0), &shape);
    let g = t(&rng.vec(n, 2.0), &shape);
    let run = |threads, numerics| {
        let be = backend(threads, numerics);
        let y = be.tanh_forward(&x).unwrap();
        let dx = be.tanh_backward(&y, &g).unwrap();
        digest(&[&v(&y), &v(&dx)])
    };
    let base = run(1, Numerics::Exact);
    for threads in THREADS {
        for numerics in NUMERICS {
            assert_eq!(run(threads, numerics), base, "x{threads} {numerics:?}");
        }
    }
}

#[test]
fn tanh_refuses_what_every_pointwise_op_refuses() {
    let cpu = backend(1, Numerics::Exact);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_nonfinite(cpu.tanh_forward(&t(&[1.0, bad], &[2])));
        let good = t(&[0.5, 0.5], &[2]);
        assert_nonfinite(cpu.tanh_backward(&t(&[0.5, bad], &[2]), &good));
        assert_nonfinite(cpu.tanh_backward(&good, &t(&[0.5, bad], &[2])));
    }
    // 1 - y^2 times a huge gradient overflows only for a y no tanh returns.
    assert_nonfinite(cpu.tanh_backward(&t(&[2.0], &[1]), &t(&[-f32::MAX], &[1])));
    assert_shape(cpu.tanh_forward(&t(&[], &[0, 3])));
    assert_shape(cpu.tanh_backward(&t(&[0.5; 6], &[2, 3]), &t(&[0.5; 6], &[3, 2])));
    let ids = Tensor::from_u32(&[1, 2], &[2], &Budget::new(1 << 10)).unwrap();
    match cpu.tanh_forward(&ids) {
        Err(OjasError::Dtype { .. }) => {}
        other => panic!("expected Dtype, got {other:?}"),
    }
    let base = t(
        &(0..12).map(|i| i as f32 / 12.0).collect::<Vec<_>>(),
        &[3, 4],
    );
    let tr = base.view(&[4, 3], &[1, 4], 0).unwrap();
    let mut tr_logical = Vec::with_capacity(12);
    for r in 0..4 {
        for c in 0..3 {
            tr_logical.push((c * 4 + r) as f32 / 12.0);
        }
    }
    assert_eq!(
        v(&cpu.tanh_forward(&tr).unwrap()),
        v(&cpu.tanh_forward(&t(&tr_logical, &[4, 3])).unwrap())
    );
    let tight = CpuBackend::with_threads(Budget::new(64), 1).unwrap();
    assert_capacity(tight.tanh_forward(&t(&[0.5; 32], &[32])));
    // A rank-0 tensor is one element.
    let y = cpu.tanh_forward(&t(&[0.0], &[])).unwrap();
    assert_eq!((y.shape().len(), v(&y)), (0, vec![0.0]));
}

#[test]
fn reduce_sum_and_mean_equal_the_ascending_f64_sum_on_every_axis() {
    let mut rng = SplitMix64(24);
    for shape in [vec![128, 784], vec![128, 512], vec![8, 65, 192]] {
        let n: usize = shape.iter().product();
        let data = rng.vec(n, 4.0);
        let x = t(&data, &shape);
        for axis in 0..shape.len() {
            let out_shape = without(&shape, axis);
            let m: usize = out_shape.iter().product();
            let g = rng.vec(m, 2.0);
            for numerics in NUMERICS {
                let be = backend(2, numerics);
                for mean in [false, true] {
                    let name = if mean { "reduce_mean" } else { "reduce_sum" };
                    let got = if mean {
                        be.reduce_mean(&x, axis).unwrap()
                    } else {
                        be.reduce_sum(&x, axis).unwrap()
                    };
                    assert_eq!(
                        got.shape(),
                        out_shape.as_slice(),
                        "{name} {shape:?} axis {axis}"
                    );
                    assert_eq!(got.dtype(), DType::F32);
                    assert_eq!(
                        bits(&v(&got)),
                        bits(&ref_reduce(&data, &shape, axis, mean)),
                        "{name} {shape:?} axis {axis} {numerics:?}"
                    );
                    let gt = t(&g, &out_shape);
                    let back = if mean {
                        be.reduce_mean_backward(&gt, &shape, axis).unwrap()
                    } else {
                        be.reduce_sum_backward(&gt, &shape, axis).unwrap()
                    };
                    assert_eq!(back.shape(), shape.as_slice());
                    assert_eq!(
                        bits(&v(&back)),
                        bits(&ref_spread(&g, &shape, axis, mean)),
                        "{name}_backward {shape:?} axis {axis} {numerics:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_rank_one_input_reduces_to_a_rank_zero_output_and_back() {
    let be = backend(1, Numerics::Exact);
    let x = t(&[1.0, 2.0, 3.0, 4.5], &[4]);
    let sum = be.reduce_sum(&x, 0).unwrap();
    assert_eq!((sum.shape().len(), v(&sum)), (0, vec![10.5]));
    let mean = be.reduce_mean(&x, 0).unwrap();
    assert_eq!((mean.shape().len(), v(&mean)), (0, vec![2.625]));
    let g = t(&[2.0], &[]);
    let back = be.reduce_sum_backward(&g, &[4], 0).unwrap();
    assert_eq!((back.shape(), v(&back)), (&[4usize][..], vec![2.0; 4]));
    let back = be.reduce_mean_backward(&g, &[4], 0).unwrap();
    assert_eq!(v(&back), [0.5; 4]);
    // A single-element axis is the identity (a sum of one value).
    let one = be.reduce_sum(&t(&[3.0, 4.0], &[2, 1]), 1).unwrap();
    assert_eq!((one.shape(), v(&one)), (&[2usize][..], vec![3.0, 4.0]));
}

#[test]
fn reduce_digest_is_identical_at_every_thread_count_and_tier() {
    let mut rng = SplitMix64(25);
    let shape = [8, 65, 192];
    let n: usize = shape.iter().product();
    let x = t(&rng.vec(n, 4.0), &shape);
    let run = |threads, numerics| {
        let be = backend(threads, numerics);
        let mut parts: Vec<Vec<f32>> = Vec::new();
        for axis in 0..3 {
            let out_shape = without(&shape, axis);
            let m: usize = out_shape.iter().product();
            let g = t(
                &(0..m).map(|i| (i % 17) as f32 - 8.0).collect::<Vec<_>>(),
                &out_shape,
            );
            parts.push(v(&be.reduce_sum(&x, axis).unwrap()));
            parts.push(v(&be.reduce_mean(&x, axis).unwrap()));
            parts.push(v(&be.reduce_sum_backward(&g, &shape, axis).unwrap()));
            parts.push(v(&be.reduce_mean_backward(&g, &shape, axis).unwrap()));
        }
        let refs: Vec<&[f32]> = parts.iter().map(Vec::as_slice).collect();
        digest(&refs)
    };
    let base = run(1, Numerics::Exact);
    for threads in THREADS {
        for numerics in NUMERICS {
            assert_eq!(run(threads, numerics), base, "x{threads} {numerics:?}");
        }
    }
}

#[test]
fn reduce_refuses_a_bad_axis_an_empty_extent_a_bad_gradient_and_non_finite_values() {
    let cpu = backend(1, Numerics::Exact);
    let x = t(&[1.0; 6], &[2, 3]);
    for axis in [2, 3, usize::MAX] {
        assert_shape_op(cpu.reduce_sum(&x, axis), "reduce_sum");
        assert_shape_op(cpu.reduce_mean(&x, axis), "reduce_mean");
        assert_shape_op(
            cpu.reduce_sum_backward(&t(&[1.0; 2], &[2]), &[2, 3], axis),
            "reduce_sum_backward",
        );
        assert_shape_op(
            cpu.reduce_mean_backward(&t(&[1.0; 2], &[2]), &[2, 3], axis),
            "reduce_mean_backward",
        );
    }
    // A rank-0 input has no axis to reduce.
    assert_shape_op(cpu.reduce_sum(&t(&[1.0], &[]), 0), "reduce_sum");
    // An empty extent: the input, the reduced axis, and the backward's shape.
    for (shape, axis) in [
        (vec![0, 3], 0),
        (vec![0, 3], 1),
        (vec![2, 0], 0),
        (vec![2, 0], 1),
    ] {
        let empty = t(&[], &shape);
        assert_shape_op(cpu.reduce_sum(&empty, axis), "reduce_sum");
        assert_shape_op(cpu.reduce_mean(&empty, axis), "reduce_mean");
        let out = without(&shape, axis);
        let g = t(&vec![1.0; out.iter().product()], &out);
        assert_shape_op(
            cpu.reduce_sum_backward(&g, &shape, axis),
            "reduce_sum_backward",
        );
        assert_shape_op(
            cpu.reduce_mean_backward(&g, &shape, axis),
            "reduce_mean_backward",
        );
    }
    // A gradient that is not the input's shape without the axis.
    assert_shape_op(
        cpu.reduce_sum_backward(&t(&[1.0; 3], &[3]), &[2, 3], 1),
        "reduce_sum_backward",
    );
    assert_shape_op(
        cpu.reduce_mean_backward(&t(&[1.0; 6], &[2, 3]), &[2, 3], 1),
        "reduce_mean_backward",
    );
    // NaN and infinity, in the operand and in the gradient.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let poisoned = t(&[1.0, bad, 1.0, 1.0, 1.0, 1.0], &[2, 3]);
        assert_nonfinite(cpu.reduce_sum(&poisoned, 1));
        assert_nonfinite(cpu.reduce_mean(&poisoned, 0));
        let g = t(&[1.0, bad], &[2]);
        assert_nonfinite(cpu.reduce_sum_backward(&g, &[2, 3], 1));
        assert_nonfinite(cpu.reduce_mean_backward(&g, &[2, 3], 1));
    }
    // A sum that overflows f32 is refused, where the mean of the same
    // values (an f64 sum divided before it is rounded) is finite.
    let big = t(&[f32::MAX, f32::MAX], &[2]);
    assert_nonfinite(cpu.reduce_sum(&big, 0));
    assert_eq!(v(&cpu.reduce_mean(&big, 0).unwrap()), [f32::MAX]);
    // Not F32, a transposed view, and a budget too small for the output.
    let ids = Tensor::from_u32(&[1, 2], &[2], &Budget::new(1 << 10)).unwrap();
    match cpu.reduce_sum(&ids, 0) {
        Err(OjasError::Dtype { .. }) => {}
        other => panic!("expected Dtype, got {other:?}"),
    }
    let base = t(&(0..12).map(|i| i as f32).collect::<Vec<_>>(), &[3, 4]);
    assert_shape(cpu.reduce_sum(&base.view(&[4, 3], &[1, 4], 0).unwrap(), 0));
    let tight = CpuBackend::with_threads(Budget::new(64), 1).unwrap();
    assert_capacity(tight.reduce_sum_backward(&t(&[1.0; 2], &[2]), &[2, 32], 1));
}

#[test]
fn linear_backward_weight_equals_the_full_paths_grad_weight_bit_for_bit() {
    let mut rng = SplitMix64(26);
    fn case(x_shape: &[usize], nout: usize) -> (Vec<usize>, usize) {
        (x_shape.to_vec(), nout)
    }
    let cases = [
        case(&[1, 64], 256),
        case(&[1, 3], 5),
        case(&[3, 40], 17),
        case(&[96, 128], 512),
        case(&[130, 70], 90),
        case(&[2, 3, 8], 5),
        case(&[6], 7),
        case(&[2, 1], 1),
    ];
    for numerics in NUMERICS {
        for threads in [1, 4] {
            let be = backend(threads, numerics);
            for (x_shape, nout) in &cases {
                let nout = *nout;
                let kin = *x_shape.last().unwrap();
                let rows: usize = x_shape[..x_shape.len() - 1].iter().product();
                let mut g_shape = x_shape[..x_shape.len() - 1].to_vec();
                g_shape.push(nout);
                let x = t(&rng.vec(rows * kin, 1.0), x_shape);
                let w = t(&rng.vec(nout * kin, 1.0), &[nout, kin]);
                let g = t(&rng.vec(rows * nout, 1.0), &g_shape);
                let (_, full) = be.linear_backward(&x, &w, &g).unwrap();
                let only = be.linear_backward_weight(&x, &w, &g).unwrap();
                assert_eq!(only.shape(), [nout, kin].as_slice());
                assert_eq!(
                    bits(&v(&only)),
                    bits(&v(&full)),
                    "{numerics:?} x{threads} x {x_shape:?} out {nout}"
                );
            }
        }
    }
}

#[test]
fn linear_backward_weight_takes_a_bf16_input_as_the_full_path_does() {
    let be = backend(1, Numerics::Fast);
    let mut rng = SplitMix64(27);
    let x = t(&rng.vec(4 * 32, 1.0), &[4, 32]);
    let w = t(&rng.vec(48 * 32, 1.0), &[48, 32]);
    let g = t(&rng.vec(4 * 48, 1.0), &[4, 48]);
    let xb = be.to_bf16(&x).unwrap();
    let (_, full) = be.linear_backward(&xb, &w, &g).unwrap();
    let only = be.linear_backward_weight(&xb, &w, &g).unwrap();
    assert_eq!(bits(&v(&only)), bits(&v(&full)));
    let gb = be.to_bf16(&g).unwrap();
    let (_, full) = be.linear_backward(&xb, &w, &gb).unwrap();
    let only = be.linear_backward_weight(&xb, &w, &gb).unwrap();
    assert_eq!(bits(&v(&only)), bits(&v(&full)));
}

#[test]
fn linear_backward_weight_never_allocates_the_input_gradient() {
    /// Highest live bytes above the starting level while `f` runs, and the
    /// live bytes `f`'s result keeps.
    fn measure<R>(budget: &Budget, f: impl FnOnce() -> R) -> (R, u64, u64) {
        let before = budget.live_bytes().unwrap();
        budget.reset_peak();
        let out = f();
        let peak = budget.peak_bytes() - before;
        let kept = budget.live_bytes().unwrap() - before;
        (out, peak, kept)
    }
    for numerics in NUMERICS {
        for (rows, kin, nout) in [(1, 64, 256), (3, 40, 17), (96, 128, 512)] {
            let budget = Budget::new(1 << 28);
            let be = CpuBackend::new(budget.clone()).with_numerics(numerics);
            let make = |seed: u64, shape: &[usize]| {
                let n: usize = shape.iter().product();
                Tensor::from_f32(&SplitMix64(seed).vec(n, 1.0), shape, &budget).unwrap()
            };
            let x = make(1, &[rows, kin]);
            let w = make(2, &[nout, kin]);
            let g = make(3, &[rows, nout]);
            let dx_bytes = (rows * kin * 4) as u64;
            let dw_bytes = (nout * kin * 4) as u64;
            // The whole result is kept alive across the read of `kept`.
            let ((_dx, full), full_peak, full_kept) =
                measure(&budget, || be.linear_backward(&x, &w, &g).unwrap());
            let (only, peak, kept) =
                measure(&budget, || be.linear_backward_weight(&x, &w, &g).unwrap());
            assert_eq!(
                bits(&v(&only)),
                bits(&v(&full)),
                "{numerics:?} {rows}x{kin}x{nout}"
            );
            assert_eq!(kept, dw_bytes, "only dW stays live");
            assert_eq!(full_kept, dx_bytes + dw_bytes, "the full path keeps dX too");
            assert!(peak >= dw_bytes);
            assert!(
                peak <= full_peak - dx_bytes,
                "dW-only peak {peak} must be the full peak {full_peak} less dX {dx_bytes}"
            );
        }
    }
}

#[test]
fn linear_backward_weight_digest_is_identical_at_every_thread_count() {
    let mut rng = SplitMix64(28);
    let (rows, kin, nout) = (96, 128, 192);
    let x = t(&rng.vec(rows * kin, 1.0), &[rows, kin]);
    let w = t(&rng.vec(nout * kin, 1.0), &[nout, kin]);
    let g = t(&rng.vec(rows * nout, 1.0), &[rows, nout]);
    let run = |threads| {
        let only = backend(threads, Numerics::Exact)
            .linear_backward_weight(&x, &w, &g)
            .unwrap();
        digest(&[&v(&only)])
    };
    let base = run(1);
    for threads in THREADS {
        assert_eq!(run(threads), base, "x{threads}");
    }
}

#[test]
fn linear_backward_weight_refuses_what_the_full_path_refuses() {
    let be = backend(1, Numerics::Exact);
    let op = "linear_backward_weight";
    let mut rng = SplitMix64(29);
    let x = t(&rng.vec(4 * 32, 1.0), &[4, 32]);
    let w = t(&rng.vec(48 * 32, 1.0), &[48, 32]);
    let g = t(&rng.vec(4 * 48, 1.0), &[4, 48]);
    assert_eq!(
        be.linear_backward_weight(&x, &w, &g).unwrap().shape(),
        [48, 32].as_slice()
    );
    // The gradient's leading axes are not the input's.
    assert_shape_op(
        be.linear_backward_weight(&x, &w, &t(&[1.0; 5 * 48], &[5, 48])),
        op,
    );
    assert_shape_op(be.linear_backward_weight(&x, &w, &t(&[1.0; 48], &[48])), op);
    // A rank-0 operand, an empty one, and one that is not F32 or Bf16.
    assert_shape_op(be.linear_backward_weight(&t(&[1.0], &[]), &w, &g), op);
    assert_shape_op(be.linear_backward_weight(&x, &w, &t(&[1.0], &[])), op);
    assert_shape_op(
        be.linear_backward_weight(&t(&[], &[0, 32]), &w, &t(&[], &[0, 48])),
        op,
    );
    let ids = Tensor::from_u32(&[1; 128], &[4, 32], &Budget::new(1 << 12)).unwrap();
    match be.linear_backward_weight(&ids, &w, &g) {
        Err(OjasError::Dtype { .. }) => {}
        other => panic!("expected Dtype, got {other:?}"),
    }
    // NaN and infinity in either operand name this op.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut gx = rng.vec(4 * 48, 1.0);
        gx[5] = bad;
        expect_refusal(
            "non-finite grad_output",
            be.linear_backward_weight(&x, &w, &t(&gx, &[4, 48])),
            |e| {
                matches!(
                    e,
                    OjasError::NonFinite {
                        op: "linear_backward_weight"
                    }
                )
            },
        );
        let mut xs = rng.vec(4 * 32, 1.0);
        xs[7] = bad;
        expect_refusal(
            "non-finite input",
            be.linear_backward_weight(&t(&xs, &[4, 32]), &w, &g),
            |e| {
                matches!(
                    e,
                    OjasError::NonFinite {
                        op: "linear_backward_weight"
                    }
                )
            },
        );
    }
    // A poisoned or misshapen weight is refused, though the product never reads it.
    let mut ws = rng.vec(48 * 32, 1.0);
    ws[3] = f32::NAN;
    expect_refusal(
        "non-finite weight",
        be.linear_backward_weight(&x, &t(&ws, &[48, 32]), &g),
        |e| {
            matches!(
                e,
                OjasError::NonFinite {
                    op: "linear_backward_weight"
                }
            )
        },
    );
    assert_shape_op(
        be.linear_backward_weight(&x, &t(&[1.0; 48 * 31], &[48, 31]), &g),
        op,
    );
    // A transposed view is not read in storage order.
    let base = t(&rng.vec(4 * 32, 1.0), &[32, 4]);
    assert_shape(be.linear_backward_weight(&base.view(&[4, 32], &[1, 4], 0).unwrap(), &w, &g));
    // A weight gradient over the budget.
    let tight = CpuBackend::with_threads(Budget::new(1 << 10), 1).unwrap();
    assert_capacity(tight.linear_backward_weight(&x, &w, &g));
}
