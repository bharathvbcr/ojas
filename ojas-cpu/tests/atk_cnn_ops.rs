//! Attack tests for the lane M op families on the CPU (cards ft-4f11ce5a and
//! ft-96023b34), written against the committed implementation without
//! running it. Each test is one hostile case with an exact expectation; the
//! cases the first workers' files do not hold:
//!
//! - tanh on the bit edges (-0.0, subnormals, saturation) and on non-finite
//!   operands (the backend refuses them, `tanh_exact` alone maps an
//!   infinity to +-1), rank 0, every non-F32 dtype, and a gradient off by one
//!   element;
//! - the reductions at the threadgroup-tree edges (1, 255, 256, 257, 511,
//!   512, 513, 65535, 65536, 65537), a dropped tail, an axis of length 1, an
//!   axis equal to the rank or `usize::MAX`, a rank-0 input, and Bf16;
//! - average pooling with a stride past the input, `usize::MAX` kernel and
//!   stride, non-square windows, 1x1, a global pool of a non-square input, and
//!   Bf16 operands;
//! - BatchNorm2d at N * H * W == 2 with closed-form values (momentum 0, 0.5
//!   and 1), constant channels with the smallest eps, a negative running
//!   variance in eval and in training, and Bf16 in every operand;
//! - a budget sweep: every op refused at every cap below its need with
//!   CapacityExceeded and no live bytes left behind, and answered at every
//!   cap from its need up.

use std::fmt::Debug;

use ojas_core::{
    tanh_exact, BackendCore, BackendFloat, BackendModule, Budget, DType, Numerics, OjasError,
    Tensor,
};
use ojas_cpu::CpuBackend;

const THREADS: [usize; 5] = [1, 2, 3, 7, 16];
const EPS: f32 = 1e-5;

fn be(threads: usize) -> CpuBackend {
    CpuBackend::with_threads(Budget::new(1 << 32), threads)
        .unwrap()
        .with_numerics(Numerics::Exact)
}

fn t(data: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_f32(data, shape, &Budget::new(u64::MAX)).unwrap()
}

fn v(tensor: &Tensor) -> Vec<f32> {
    tensor.to_f32_vec().unwrap()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().copied().map(f32::to_bits).collect()
}

fn ids(shape: &[usize]) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::from_u32(&vec![1; n], shape, &Budget::new(u64::MAX)).unwrap()
}

fn bf(backend: &CpuBackend, data: &[f32], shape: &[usize]) -> Tensor {
    backend.to_bf16(&t(data, shape)).unwrap()
}

fn shape_op<R: Debug>(got: Result<R, OjasError>, op: &str) {
    match got {
        Err(OjasError::Shape { op: named, .. }) => {
            assert_eq!(named, op, "refused under another name")
        }
        other => panic!("{op}: expected Shape, got {other:?}"),
    }
}

fn dtype_op<R: Debug>(got: Result<R, OjasError>, op: &str, found: DType) {
    match got {
        Err(OjasError::Dtype {
            op: named,
            expected,
            got: actual,
        }) => {
            assert_eq!(named, op, "refused under another name");
            assert_eq!(expected, DType::F32, "{op}: expected dtype");
            assert_eq!(actual, found, "{op}: found dtype");
        }
        other => panic!("{op}: expected Dtype, got {other:?}"),
    }
}

fn nonfinite_op<R: Debug>(got: Result<R, OjasError>, op: &str) {
    match got {
        Err(OjasError::NonFinite { op: named, .. }) => assert_eq!(named, op),
        other => panic!("{op}: expected NonFinite, got {other:?}"),
    }
}

fn close(what: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tol, "{what}[{i}]: {g} vs {w}");
    }
}

// ------------------------------------------------------------------ tanh --

#[test]
fn tanh_keeps_the_sign_of_zero_the_subnormals_and_saturates_exactly() {
    let b = be(1);
    let x = t(
        &[
            -0.0,
            0.0,
            1e-45,
            -1e-45,
            1e-38,
            20.0,
            -20.0,
            f32::MAX,
            f32::MIN,
        ],
        &[9],
    );
    let want = [-0.0, 0.0, 1e-45, -1e-45, 1e-38, 1.0, -1.0, 1.0, -1.0];
    assert_eq!(bits(&v(&b.tanh_forward(&x).unwrap())), bits(&want));
}

#[test]
fn tanh_of_a_rank_zero_tensor_is_a_rank_zero_tensor() {
    let b = be(1);
    let y = b.tanh_forward(&t(&[0.5], &[])).unwrap();
    assert!(y.shape().is_empty());
    assert_eq!(bits(&v(&y)), bits(&[tanh_exact(0.5)]));
}

#[test]
fn the_backend_refuses_a_non_finite_tanh_operand_where_the_bare_function_saturates() {
    // `tanh_exact` alone: +-1 for an infinity, NaN for NaN.
    assert_eq!(tanh_exact(f32::INFINITY), 1.0);
    assert_eq!(tanh_exact(f32::NEG_INFINITY), -1.0);
    assert!(tanh_exact(f32::NAN).is_nan());
    // The trait doc: a NaN or infinite input is NonFinite, at any position.
    let b = be(1);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for at in 0..5 {
            let data: Vec<f32> = (0..5).map(|i| if i == at { bad } else { 0.25 }).collect();
            nonfinite_op(b.tanh_forward(&t(&data, &[5])), "tanh_forward");
        }
    }
}

#[test]
fn tanh_backward_refuses_a_non_finite_output_or_gradient() {
    let b = be(1);
    let fine = t(&[0.5; 4], &[4]);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let poisoned = t(&[0.5, bad, 0.5, 0.5], &[4]);
        nonfinite_op(b.tanh_backward(&poisoned, &fine), "tanh_backward");
        nonfinite_op(b.tanh_backward(&fine, &poisoned), "tanh_backward");
    }
}

#[test]
fn tanh_refuses_every_other_dtype_an_empty_extent_and_a_gradient_off_by_one() {
    let b = be(1);
    dtype_op(b.tanh_forward(&ids(&[2, 5])), "tanh_forward", DType::U32);
    dtype_op(
        b.tanh_forward(&bf(&b, &[0.5; 6], &[2, 3])),
        "tanh_forward",
        DType::Bf16,
    );
    shape_op(b.tanh_forward(&t(&[], &[0])), "tanh_forward");
    shape_op(b.tanh_forward(&t(&[], &[3, 0])), "tanh_forward");
    // Five against four elements, and the same count in another shape.
    shape_op(
        b.tanh_backward(&t(&[0.5; 4], &[4]), &t(&[0.5; 5], &[5])),
        "tanh_backward",
    );
    shape_op(
        b.tanh_backward(&t(&[0.5; 6], &[2, 3]), &t(&[0.5; 6], &[3, 2])),
        "tanh_backward",
    );
    dtype_op(
        b.tanh_backward(&t(&[0.5; 4], &[4]), &ids(&[4])),
        "tanh_backward",
        DType::U32,
    );
    dtype_op(
        b.tanh_backward(&bf(&b, &[0.5; 4], &[4]), &t(&[0.5; 4], &[4])),
        "tanh_backward",
        DType::Bf16,
    );
}

#[test]
fn tanh_over_65537_values_is_the_same_bits_at_every_thread_count() {
    let n = 65537usize;
    let data: Vec<f32> = (0..n)
        .map(|i| ((i * 37 % 2001) as f32 - 1000.0) / 100.0)
        .collect();
    let want: Vec<f32> = data.iter().copied().map(tanh_exact).collect();
    for threads in THREADS {
        let b = be(threads);
        let got = v(&b.tanh_forward(&t(&data, &[n])).unwrap());
        assert_eq!(bits(&got), bits(&want), "{threads} threads");
    }
}

// ---------------------------------------------------------------- reduce --

#[test]
fn a_sum_and_a_mean_are_exact_at_every_tree_edge_and_never_drop_the_tail() {
    let edges = [1usize, 2, 255, 256, 257, 511, 512, 513, 65535, 65536, 65537];
    for threads in [1usize, 7] {
        let b = be(threads);
        for &n in &edges {
            let what = format!("n {n}, {threads} threads");
            // All ones: the sum is n, the mean is 1.
            let ones = t(&vec![1.0; n], &[n]);
            assert_eq!(v(&b.reduce_sum(&ones, 0).unwrap()), [n as f32], "{what}");
            assert_eq!(v(&b.reduce_mean(&ones, 0).unwrap()), [1.0], "{what}");
            // Small integers, summed exactly in i64.
            let ints: Vec<f32> = (0..n).map(|i| (i % 5) as f32 - 2.0).collect();
            let exact: i64 = (0..n).map(|i| (i % 5) as i64 - 2).sum();
            let x = t(&ints, &[n]);
            assert_eq!(v(&b.reduce_sum(&x, 0).unwrap()), [exact as f32], "{what}");
            assert_eq!(
                v(&b.reduce_mean(&x, 0).unwrap()),
                [(exact as f64 / n as f64) as f32],
                "{what}"
            );
            // One nonzero value in the last place only.
            let mut tail = vec![0.0f32; n];
            tail[n - 1] = 1.5;
            let x = t(&tail, &[n]);
            assert_eq!(v(&b.reduce_sum(&x, 0).unwrap()), [1.5], "{what}: tail");
            assert_eq!(
                v(&b.reduce_mean(&x, 0).unwrap()),
                [(1.5f64 / n as f64) as f32],
                "{what}: tail mean"
            );
            // The leading axis of [n, 3]: three independent lanes.
            let grid: Vec<f32> = (0..n * 3).map(|i| ((i / 3 + i % 3) % 4) as f32).collect();
            let want: Vec<f32> = (0..3)
                .map(|j| (0..n).map(|i| ((i + j) % 4) as u64).sum::<u64>() as f32)
                .collect();
            let got = b.reduce_sum(&t(&grid, &[n, 3]), 0).unwrap();
            assert_eq!(got.shape(), [3].as_slice(), "{what}");
            assert_eq!(v(&got), want, "{what}: lanes");
        }
    }
}

#[test]
fn an_axis_of_length_one_reduces_to_the_input_values() {
    let b = be(1);
    let data: Vec<f32> = (0..20).map(|i| i as f32 * 0.25 - 2.0).collect();
    let x = t(&data, &[4, 1, 5]);
    let sum = b.reduce_sum(&x, 1).unwrap();
    let mean = b.reduce_mean(&x, 1).unwrap();
    assert_eq!(sum.shape(), [4, 5].as_slice());
    assert_eq!(v(&sum), data);
    assert_eq!(v(&mean), data);
    let g = t(&data, &[4, 5]);
    let back = b.reduce_sum_backward(&g, &[4, 1, 5], 1).unwrap();
    assert_eq!(back.shape(), [4, 1, 5].as_slice());
    assert_eq!(v(&back), data);
    assert_eq!(v(&b.reduce_mean_backward(&g, &[4, 1, 5], 1).unwrap()), data);
}

#[test]
fn a_reduction_refuses_an_axis_at_the_rank_usize_max_and_a_rank_zero_input() {
    let b = be(1);
    let x = t(&[1.0; 6], &[2, 3]);
    let g = t(&[1.0; 3], &[3]);
    for axis in [2usize, 3, usize::MAX] {
        shape_op(b.reduce_sum(&x, axis), "reduce_sum");
        shape_op(b.reduce_mean(&x, axis), "reduce_mean");
        shape_op(
            b.reduce_sum_backward(&g, &[2, 3], axis),
            "reduce_sum_backward",
        );
        shape_op(
            b.reduce_mean_backward(&g, &[2, 3], axis),
            "reduce_mean_backward",
        );
    }
    let scalar = t(&[1.0], &[]);
    shape_op(b.reduce_sum(&scalar, 0), "reduce_sum");
    shape_op(b.reduce_mean(&scalar, 0), "reduce_mean");
    shape_op(
        b.reduce_sum_backward(&scalar, &[], 0),
        "reduce_sum_backward",
    );
}

#[test]
fn a_reduction_refuses_an_empty_extent_on_every_axis_and_every_other_dtype() {
    let b = be(1);
    for (shape, axis) in [([0usize, 3, 2], 1usize), ([2, 0, 2], 0), ([2, 3, 0], 2)] {
        let x = t(&[], &shape);
        shape_op(b.reduce_sum(&x, axis), "reduce_sum");
        shape_op(b.reduce_mean(&x, axis), "reduce_mean");
    }
    dtype_op(b.reduce_sum(&ids(&[2, 3]), 0), "reduce_sum", DType::U32);
    dtype_op(
        b.reduce_mean(&bf(&b, &[1.0; 6], &[2, 3]), 1),
        "reduce_mean",
        DType::Bf16,
    );
    dtype_op(
        b.reduce_sum_backward(&ids(&[3]), &[2, 3], 0),
        "reduce_sum_backward",
        DType::U32,
    );
    dtype_op(
        b.reduce_mean_backward(&bf(&b, &[1.0; 3], &[3]), &[2, 3], 0),
        "reduce_mean_backward",
        DType::Bf16,
    );
}

#[test]
fn a_reduction_backward_refuses_a_gradient_off_by_one_element() {
    let b = be(1);
    // [2, 3] over axis 0 needs [3]: four elements, two elements, and the
    // other axis' shape are all wrong.
    for bad in [vec![4usize], vec![2], vec![2, 3], vec![1, 3]] {
        let n: usize = bad.iter().product();
        let g = t(&vec![1.0; n], &bad);
        shape_op(b.reduce_sum_backward(&g, &[2, 3], 0), "reduce_sum_backward");
        shape_op(
            b.reduce_mean_backward(&g, &[2, 3], 0),
            "reduce_mean_backward",
        );
    }
    // An empty extent in the forward's shape.
    shape_op(
        b.reduce_sum_backward(&t(&[1.0; 2], &[2]), &[2, 0], 1),
        "reduce_sum_backward",
    );
}

#[test]
fn a_reduction_over_an_infinity_or_an_overflowing_sum_is_non_finite() {
    let b = be(1);
    for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let mut data = vec![1.0f32; 5];
        data[2] = bad;
        let x = t(&data, &[5]);
        nonfinite_op(b.reduce_sum(&x, 0), "reduce_sum");
        nonfinite_op(b.reduce_mean(&x, 0), "reduce_mean");
        // One bad lane of a [4, 3] over axis 0 refuses the whole call.
        let mut grid = vec![1.0f32; 12];
        grid[7] = bad;
        nonfinite_op(b.reduce_sum(&t(&grid, &[4, 3]), 0), "reduce_sum");
    }
    let both = t(&[f32::INFINITY, f32::NEG_INFINITY], &[2]);
    nonfinite_op(b.reduce_sum(&both, 0), "reduce_sum");
    // MAX + MAX overflows f32 as a sum; the mean of the same values is MAX.
    let big = t(&[f32::MAX, f32::MAX], &[2]);
    nonfinite_op(b.reduce_sum(&big, 0), "reduce_sum");
    assert_eq!(v(&b.reduce_mean(&big, 0).unwrap()), [f32::MAX]);
}

#[test]
fn a_mean_backward_divides_in_f64_and_rounds_once() {
    let b = be(1);
    for extent in [1usize, 3, 7, 10, 255, 257] {
        let g = t(&[1.0, -2.5], &[2]);
        let dx = b.reduce_mean_backward(&g, &[2, extent], 1).unwrap();
        assert_eq!(dx.shape(), [2, extent].as_slice());
        let got = v(&dx);
        for (row, grad) in [1.0f32, -2.5].into_iter().enumerate() {
            let want = (f64::from(grad) / extent as f64) as f32;
            for k in 0..extent {
                assert_eq!(
                    got[row * extent + k].to_bits(),
                    want.to_bits(),
                    "extent {extent}"
                );
            }
        }
    }
}

// ----------------------------------------------------------- linear weight --

#[test]
fn linear_backward_weight_refuses_every_non_float_operand_under_its_own_name() {
    let b = be(1);
    let x = t(&[0.5; 12], &[3, 4]);
    let w = t(&[0.5; 20], &[5, 4]);
    let g = t(&[0.5; 15], &[3, 5]);
    for (a, c, d) in [
        (ids(&[3, 4]), w.clone(), g.clone()),
        (x.clone(), ids(&[5, 4]), g.clone()),
        (x.clone(), w.clone(), ids(&[3, 5])),
    ] {
        match b.linear_backward_weight(&a, &c, &d) {
            Err(OjasError::Dtype {
                op: "linear_backward_weight",
                ..
            }) => {}
            other => panic!("expected Dtype under the op's name, got {other:?}"),
        }
    }
    // An in-feature mismatch and a gradient off by one element.
    shape_op(
        b.linear_backward_weight(&x, &t(&[0.5; 15], &[5, 3]), &g),
        "linear_backward_weight",
    );
    shape_op(
        b.linear_backward_weight(&x, &w, &t(&[0.5; 16], &[4, 4])),
        "linear_backward_weight",
    );
}

// ------------------------------------------------------------ avg pooling --

#[test]
fn a_stride_past_the_input_gives_one_window_at_the_origin() {
    let b = be(1);
    let data: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let x = t(&data, &[1, 1, 4, 4]);
    for stride in [[3, 3], [5, 5], [usize::MAX, usize::MAX]] {
        let y = b.avg_pool2d_forward(&x, [2, 2], stride).unwrap();
        assert_eq!(y.shape(), [1, 1, 1, 1].as_slice(), "{stride:?}");
        assert_eq!(v(&y), [2.5], "{stride:?}: (0 + 1 + 4 + 5) / 4");
        let dx = b
            .avg_pool2d_backward(&x, &t(&[4.0], &[1, 1, 1, 1]), [2, 2], stride)
            .unwrap();
        let mut want = vec![0.0f32; 16];
        for at in [0, 1, 4, 5] {
            want[at] = 1.0;
        }
        assert_eq!(v(&dx), want, "{stride:?}: uncovered pixels get 0");
    }
}

#[test]
fn a_kernel_or_stride_of_usize_max_is_a_shape_refusal_not_an_overflow() {
    let b = be(1);
    let x = t(&[1.0; 16], &[1, 1, 4, 4]);
    let dy = t(&[1.0; 4], &[1, 1, 2, 2]);
    for (k, s) in [
        ([usize::MAX, 1], [1, 1]),
        ([1, usize::MAX], [1, 1]),
        ([usize::MAX, usize::MAX], [usize::MAX, usize::MAX]),
        ([usize::MAX, 2], [2, 2]),
    ] {
        shape_op(b.avg_pool2d_forward(&x, k, s), "avg_pool2d_forward");
        shape_op(b.avg_pool2d_backward(&x, &dy, k, s), "avg_pool2d_backward");
    }
}

#[test]
fn a_non_square_window_means_its_own_cells_and_the_backward_counts_the_cover() {
    let b = be(1);
    let data: Vec<f32> = (0..8).map(|i| i as f32).collect();
    let x = t(&data, &[1, 1, 2, 4]);
    let y = b.avg_pool2d_forward(&x, [1, 3], [1, 1]).unwrap();
    assert_eq!(y.shape(), [1, 1, 2, 2].as_slice());
    assert_eq!(v(&y), [1.0, 2.0, 5.0, 6.0]);
    let dx = b
        .avg_pool2d_backward(&x, &t(&[1.0; 4], &[1, 1, 2, 2]), [1, 3], [1, 1])
        .unwrap();
    let third = 1.0f32 / 3.0;
    let two_thirds = 2.0f32 / 3.0;
    close(
        "non-square backward",
        &v(&dx),
        &[
            third, two_thirds, two_thirds, third, third, two_thirds, two_thirds, third,
        ],
        1e-7,
    );
    // The other orientation.
    let tall = t(&data, &[1, 1, 4, 2]);
    let y = b.avg_pool2d_forward(&tall, [3, 1], [1, 1]).unwrap();
    assert_eq!(y.shape(), [1, 1, 2, 2].as_slice());
    assert_eq!(v(&y), [2.0, 3.0, 4.0, 5.0]);
}

#[test]
fn a_one_by_one_input_with_a_one_by_one_kernel_is_the_identity() {
    let b = be(1);
    let x = t(&[7.5, -0.0], &[1, 2, 1, 1]);
    let y = b.avg_pool2d_forward(&x, [1, 1], [1, 1]).unwrap();
    assert_eq!(y.shape(), [1, 2, 1, 1].as_slice());
    assert_eq!(v(&y)[0], 7.5);
    let dy = t(&[-2.5, 4.0], &[1, 2, 1, 1]);
    let dx = b.avg_pool2d_backward(&x, &dy, [1, 1], [1, 1]).unwrap();
    assert_eq!(v(&dx), [-2.5, 4.0]);
}

#[test]
fn a_global_pool_of_a_non_square_input_spreads_the_gradient_over_the_whole_plane() {
    let b = be(1);
    let data: Vec<f32> = (0..60).map(|i| (i % 11) as f32 - 3.0).collect();
    let x = t(&data, &[2, 3, 2, 5]);
    let y = b.avg_pool2d_forward(&x, [2, 5], [2, 5]).unwrap();
    assert_eq!(y.shape(), [2, 3, 1, 1].as_slice());
    let want: Vec<f32> = (0..6)
        .map(|p| {
            (data[p * 10..p * 10 + 10]
                .iter()
                .map(|&e| f64::from(e))
                .sum::<f64>()
                / 10.0) as f32
        })
        .collect();
    assert_eq!(bits(&v(&y)), bits(&want));
    let g = [0.3f32, -1.7, 2.0, 0.0, 5.5, -0.1];
    let dx = b
        .avg_pool2d_backward(&x, &t(&g, &[2, 3, 1, 1]), [2, 5], [2, 5])
        .unwrap();
    let got = v(&dx);
    for (p, &grad) in g.iter().enumerate() {
        let each = (f64::from(grad) / 10.0) as f32;
        for k in 0..10 {
            assert_eq!(got[p * 10 + k].to_bits(), each.to_bits(), "plane {p}");
        }
    }
}

#[test]
fn pooling_refuses_bf16_and_a_gradient_off_by_one_element() {
    let b = be(1);
    let x = t(&[1.0; 16], &[1, 1, 4, 4]);
    let dy = t(&[1.0; 4], &[1, 1, 2, 2]);
    let xb = bf(&b, &[1.0; 16], &[1, 1, 4, 4]);
    let dyb = bf(&b, &[1.0; 4], &[1, 1, 2, 2]);
    dtype_op(
        b.avg_pool2d_forward(&xb, [2, 2], [2, 2]),
        "avg_pool2d_forward",
        DType::Bf16,
    );
    dtype_op(
        b.avg_pool2d_backward(&xb, &dy, [2, 2], [2, 2]),
        "avg_pool2d_backward",
        DType::Bf16,
    );
    dtype_op(
        b.avg_pool2d_backward(&x, &dyb, [2, 2], [2, 2]),
        "avg_pool2d_backward",
        DType::Bf16,
    );
    dtype_op(
        b.avg_pool2d_backward(&x, &ids(&[1, 1, 2, 2]), [2, 2], [2, 2]),
        "avg_pool2d_backward",
        DType::U32,
    );
    // Four elements in the wrong shape, and six against four.
    shape_op(
        b.avg_pool2d_backward(&x, &t(&[1.0; 4], &[1, 1, 1, 4]), [2, 2], [2, 2]),
        "avg_pool2d_backward",
    );
    shape_op(
        b.avg_pool2d_backward(&x, &t(&[1.0; 6], &[1, 1, 2, 3]), [2, 2], [2, 2]),
        "avg_pool2d_backward",
    );
}

// ------------------------------------------------------------- BatchNorm --

struct Bn {
    x: Tensor,
    w: Tensor,
    b: Tensor,
    rm: Tensor,
    rv: Tensor,
}

impl Bn {
    fn forward(
        &self,
        backend: &CpuBackend,
        training: bool,
        momentum: f32,
        eps: f32,
    ) -> Result<ojas_core::BatchNormOut, OjasError> {
        backend.batch_norm_forward(
            &self.x, &self.w, &self.b, &self.rm, &self.rv, training, momentum, eps,
        )
    }
}

/// Two values per channel, x = {1, 3}: mean 2, biased variance 1; with eps 3
/// the inverse deviation is exactly 0.5, so every value below is dyadic.
fn two_values() -> Bn {
    Bn {
        x: t(&[1.0, 3.0], &[2, 1, 1, 1]),
        w: t(&[2.0], &[1]),
        b: t(&[0.5], &[1]),
        rm: t(&[0.5], &[1]),
        rv: t(&[3.0], &[1]),
    }
}

#[test]
fn two_values_per_channel_have_closed_form_output_statistics_and_gradients() {
    for threads in THREADS {
        let backend = be(threads);
        let bn = two_values();
        let out = bn.forward(&backend, true, 0.5, 3.0).unwrap();
        assert_eq!(v(&out.output), [-0.5, 1.5], "{threads} threads");
        assert_eq!(v(&out.saved_mean), [2.0]);
        assert_eq!(v(&out.saved_invstd), [0.5]);
        let running = out
            .running
            .as_ref()
            .expect("training returns running stats");
        assert_eq!(v(&running.mean), [1.25], "0.5 * 0.5 + 0.5 * 2");
        assert_eq!(v(&running.var), [2.5], "0.5 * 3 + 0.5 * (1 * 2 / 1)");
        // dbias = 1, dweight = -0.5, dx = w * invstd * (g - dbias / n - xhat * dweight / n).
        let g = t(&[1.0, 0.0], &[2, 1, 1, 1]);
        let grads = backend
            .batch_norm_backward(&bn.x, &bn.w, &out.saved_mean, &out.saved_invstd, &g, true)
            .unwrap();
        assert_eq!(v(&grads.input), [0.375, -0.375]);
        assert_eq!(v(&grads.weight), [-0.5]);
        assert_eq!(v(&grads.bias), [1.0]);
        // Eval with the statistics that give the same normalisation.
        let eval = Bn {
            rm: t(&[2.0], &[1]),
            rv: t(&[1.0], &[1]),
            ..two_values()
        };
        let out = eval.forward(&backend, false, 0.5, 3.0).unwrap();
        assert_eq!(v(&out.output), [-0.5, 1.5]);
        assert!(out.running.is_none(), "eval returns no running stats");
        let grads = backend
            .batch_norm_backward(
                &eval.x,
                &eval.w,
                &out.saved_mean,
                &out.saved_invstd,
                &g,
                false,
            )
            .unwrap();
        assert_eq!(v(&grads.input), [1.0, 0.0], "g * w * invstd");
    }
}

#[test]
fn momentum_zero_keeps_the_running_statistics_and_one_replaces_them() {
    let backend = be(1);
    let bn = two_values();
    let kept = bn
        .forward(&backend, true, 0.0, 3.0)
        .unwrap()
        .running
        .unwrap();
    assert_eq!(v(&kept.mean), [0.5]);
    assert_eq!(v(&kept.var), [3.0]);
    let replaced = bn
        .forward(&backend, true, 1.0, 3.0)
        .unwrap()
        .running
        .unwrap();
    assert_eq!(v(&replaced.mean), [2.0], "the batch mean");
    assert_eq!(
        v(&replaced.var),
        [2.0],
        "the unbiased batch variance, 1 * 2 / 1"
    );
    // Zero running statistics are held at momentum 0 (compared as values:
    // 0.0 * -0.0 + 0 * mean need not keep the sign bit).
    let zero = Bn {
        rm: t(&[-0.0], &[1]),
        rv: t(&[0.0], &[1]),
        ..two_values()
    };
    let kept = zero
        .forward(&backend, true, 0.0, 3.0)
        .unwrap()
        .running
        .unwrap();
    assert_eq!(v(&kept.mean), [0.0]);
    assert_eq!(v(&kept.var), [0.0]);
}

#[test]
fn every_two_value_layout_trains_and_a_single_value_does_not() {
    let backend = be(1);
    for shape in [[2usize, 3, 1, 1], [1, 3, 1, 2], [1, 3, 2, 1]] {
        let x = t(&[1.0, 3.0, 2.0, 2.0, -1.0, 5.0], &shape);
        let c = |value: f32| t(&[value; 3], &[3]);
        let out = backend
            .batch_norm_forward(&x, &c(1.0), &c(0.0), &c(0.0), &c(1.0), true, 1.0, 3.0)
            .unwrap();
        assert!(out.running.is_some(), "{shape:?}");
        assert_eq!(out.saved_mean.shape(), [3].as_slice());
    }
    let one = t(&[1.0; 3], &[1, 3, 1, 1]);
    let c = t(&[1.0; 3], &[3]);
    shape_op(
        backend.batch_norm_forward(&one, &c, &c, &c, &c, true, 0.1, EPS),
        "batch_norm_forward",
    );
    backend
        .batch_norm_forward(&one, &c, &c, &c, &c, false, 0.1, EPS)
        .unwrap();
}

#[test]
fn a_constant_channel_with_the_smallest_eps_outputs_exactly_its_bias() {
    let backend = be(1);
    // Channel 0 is 3.0 everywhere (variance 0); channel 1 varies.
    let mut data = vec![3.0f32; 16];
    for (i, value) in data.iter_mut().enumerate() {
        if (i / 4) % 2 == 1 {
            *value = i as f32;
        }
    }
    let bn = Bn {
        x: t(&data, &[2, 2, 2, 2]),
        w: t(&[2.0, 1.0], &[2]),
        b: t(&[0.5, -1.0], &[2]),
        rm: t(&[1.0, 0.0], &[2]),
        rv: t(&[4.0, 1.0], &[2]),
    };
    let eps = f32::MIN_POSITIVE;
    let out = bn.forward(&backend, true, 0.25, eps).unwrap();
    let y = v(&out.output);
    for n in 0..2 {
        for k in 0..4 {
            assert_eq!(
                y[n * 8 + k].to_bits(),
                0.5f32.to_bits(),
                "channel 0 is its bias"
            );
        }
    }
    assert!(y.iter().all(|e| e.is_finite()));
    assert_eq!(v(&out.saved_mean)[0], 3.0);
    let invstd = v(&out.saved_invstd)[0];
    assert_eq!(
        invstd.to_bits(),
        ((1.0f64 / f64::from(eps).sqrt()) as f32).to_bits()
    );
    let running = out.running.unwrap();
    assert_eq!(v(&running.mean)[0], 1.5, "0.75 * 1 + 0.25 * 3");
    assert_eq!(v(&running.var)[0], 3.0, "0.75 * 4 + 0.25 * 0");
    // A constant gradient through a constant channel has no input gradient.
    let g = t(&[1.0; 16], &[2, 2, 2, 2]);
    let grads = backend
        .batch_norm_backward(&bn.x, &bn.w, &out.saved_mean, &out.saved_invstd, &g, true)
        .unwrap();
    let dx = v(&grads.input);
    for n in 0..2 {
        for k in 0..4 {
            assert_eq!(dx[n * 8 + k], 0.0, "channel 0");
        }
    }
    assert_eq!(v(&grads.bias)[0], 8.0);
    assert_eq!(v(&grads.weight)[0], 0.0);
}

#[test]
fn a_negative_running_variance_is_refused_in_eval_only_where_it_cannot_normalise() {
    let backend = be(1);
    let make = |rv: f32| Bn {
        rv: t(&[rv], &[1]),
        rm: t(&[0.0], &[1]),
        ..two_values()
    };
    // var + eps below 0 is a NaN invstd, and exactly 0 an infinite one.
    for rv in [-0.5f32, -EPS] {
        nonfinite_op(
            make(rv).forward(&backend, false, 0.1, EPS),
            "batch_norm_forward",
        );
    }
    // var + eps just above 0 normalises, with a large but finite invstd.
    let out = make(-5e-6).forward(&backend, false, 0.1, EPS).unwrap();
    assert!(v(&out.saved_invstd)[0].is_finite() && v(&out.saved_invstd)[0] > 0.0);
    assert!(v(&out.output).iter().all(|e| e.is_finite()));
    // Training never reads the running variance to normalise, and a negative
    // one blends in: 0.5 * -3 + 0.5 * (var 1 * 2 / 1) = -0.5.
    let blended = make(-3.0)
        .forward(&backend, true, 0.5, 3.0)
        .unwrap()
        .running
        .unwrap();
    assert_eq!(v(&blended.var), [-0.5]);
}

#[test]
fn batch_norm_refuses_bf16_and_u32_in_every_operand_under_its_own_name() {
    let backend = be(1);
    let base = |data: &[f32]| t(data, &[2, 2, 2, 2]);
    let x = base(&[1.0; 16]);
    let c = t(&[1.0; 2], &[2]);
    let xb = bf(&backend, &[1.0; 16], &[2, 2, 2, 2]);
    let cb = bf(&backend, &[1.0; 2], &[2]);
    let call = |x: &Tensor, w: &Tensor, b: &Tensor, rm: &Tensor, rv: &Tensor| {
        backend.batch_norm_forward(x, w, b, rm, rv, true, 0.1, EPS)
    };
    let name = "batch_norm_forward";
    dtype_op(call(&xb, &c, &c, &c, &c), name, DType::Bf16);
    dtype_op(call(&x, &cb, &c, &c, &c), name, DType::Bf16);
    dtype_op(call(&x, &c, &cb, &c, &c), name, DType::Bf16);
    dtype_op(call(&x, &c, &c, &cb, &c), name, DType::Bf16);
    dtype_op(call(&x, &c, &c, &c, &cb), name, DType::Bf16);
    dtype_op(call(&ids(&[2, 2, 2, 2]), &c, &c, &c, &c), name, DType::U32);
    let out = call(&x, &c, &c, &c, &c).unwrap();
    let back = |x: &Tensor, w: &Tensor, m: &Tensor, s: &Tensor, g: &Tensor| {
        backend.batch_norm_backward(x, w, m, s, g, true)
    };
    let name = "batch_norm_backward";
    let (m, s) = (&out.saved_mean, &out.saved_invstd);
    dtype_op(back(&xb, &c, m, s, &x), name, DType::Bf16);
    dtype_op(back(&x, &cb, m, s, &x), name, DType::Bf16);
    dtype_op(back(&x, &c, &cb, s, &x), name, DType::Bf16);
    dtype_op(back(&x, &c, m, &cb, &x), name, DType::Bf16);
    dtype_op(back(&x, &c, m, s, &xb), name, DType::Bf16);
    // The same element count in the wrong shape, and one element more.
    shape_op(back(&x, &c, m, s, &t(&[1.0; 16], &[2, 2, 4, 1])), name);
    shape_op(back(&x, &c, m, s, &t(&[1.0; 24], &[2, 2, 2, 3])), name);
}

// ----------------------------------------------------------- budget sweep --

/// Run `run` against a backend whose budget is every multiple of 4 bytes from
/// 0 to `limit`: below the need it is refused with CapacityExceeded, at and
/// above it it answers, the first answer comes after the last refusal, and
/// no byte stays live in either case.
fn sweep<R: Debug>(what: &str, limit: u64, run: impl Fn(&CpuBackend) -> Result<R, OjasError>) {
    let (mut refused, mut answered) = (0u32, 0u32);
    let mut cap = 0u64;
    while cap <= limit {
        let budget = Budget::new(cap);
        let backend = CpuBackend::with_threads(budget.clone(), 1).unwrap();
        match run(&backend) {
            Ok(value) => {
                answered += 1;
                drop(value);
            }
            Err(OjasError::CapacityExceeded { .. }) => {
                assert_eq!(
                    answered, 0,
                    "{what}: refused at cap {cap} after an answer at a smaller one"
                );
                refused += 1;
            }
            Err(other) => {
                panic!("{what}: cap {cap}: expected CapacityExceeded or Ok, got {other:?}")
            }
        }
        assert_eq!(budget.live_bytes().unwrap(), 0, "{what}: cap {cap} leaked");
        cap += 4;
    }
    assert!(refused > 0, "{what}: never refused up to {limit} bytes");
    assert!(answered > 0, "{what}: never answered up to {limit} bytes");
}

#[test]
fn every_new_op_is_refused_below_its_need_with_nothing_left_live() {
    let x4 = t(&[0.5; 24], &[2, 3, 2, 2]);
    let g4 = t(&[0.25; 24], &[2, 3, 2, 2]);
    let c3 = |value: f32| t(&[value; 3], &[3]);
    let m2 = t(&[0.5; 6], &[2, 3]);
    let pooled = t(&[0.5; 6], &[2, 3, 1, 1]);
    let w = t(&[0.5; 12], &[4, 3]);
    let gl = t(&[0.5; 8], &[2, 4]);
    let setup = |b: &CpuBackend| {
        b.batch_norm_forward(&x4, &c3(1.0), &c3(0.0), &c3(0.0), &c3(1.0), true, 0.1, EPS)
    };
    let stats = setup(&be(1)).unwrap();
    sweep("tanh_forward", 512, |b| b.tanh_forward(&m2));
    sweep("tanh_backward", 512, |b| b.tanh_backward(&m2, &m2));
    sweep("reduce_sum", 512, |b| b.reduce_sum(&m2, 1));
    sweep("reduce_mean", 512, |b| b.reduce_mean(&m2, 0));
    sweep("reduce_sum_backward", 512, |b| {
        b.reduce_sum_backward(&c3(1.0), &[2, 3], 0)
    });
    sweep("reduce_mean_backward", 512, |b| {
        b.reduce_mean_backward(&t(&[1.0, 2.0], &[2]), &[2, 3], 1)
    });
    sweep("linear_backward_weight", 512, |b| {
        b.linear_backward_weight(&m2, &w, &gl)
    });
    sweep("avg_pool2d_forward", 512, |b| {
        b.avg_pool2d_forward(&x4, [2, 2], [2, 2])
    });
    sweep("avg_pool2d_backward", 512, |b| {
        b.avg_pool2d_backward(&x4, &pooled, [2, 2], [2, 2])
    });
    sweep("batch_norm_forward", 1024, setup);
    sweep("batch_norm_backward", 1024, |b| {
        b.batch_norm_backward(
            &x4,
            &c3(1.0),
            &stats.saved_mean,
            &stats.saved_invstd,
            &g4,
            true,
        )
    });
}
