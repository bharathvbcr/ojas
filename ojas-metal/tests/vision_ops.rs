//! Metal `tanh`, `reduce_sum`, `reduce_mean`, their backwards and
//! `linear_backward_weight` (card ft-4f11ce5a), against the CPU Exact
//! reference.
//!
//! - Parity, forward and every gradient, at [128, 784], [128, 512] and
//!   [8, 65, 192], reducing over each axis of each shape, within the Metal
//!   Fast tolerance the other parity tests use (1e-4 absolute and relative);
//!   the two reduction backwards are copies and divisions that round once, so
//!   they are held bit for bit.
//! - A deferred fault per op: a non-finite operand (or an overflowing sum)
//!   makes the op return `Ok` and the next `sync` report `NonFinite` naming
//!   it.
//! - `linear_backward_weight` is bit-identical to the full path's weight
//!   gradient and dispatches exactly one GEMM (the Exact tier's fixed-order
//!   counters), where the full path dispatches two.
//! - None of the ops reads back to the host.
//!
//! Needs a Metal device; run under the mac_heavy lock.
#![cfg(target_os = "macos")]

mod common;

use common::{bits, cpu, deferred, down, host, metal, ok, rand, same_bits, same_tensor, up};
use ojas_core::{
    f32_to_bf16, BackendCore, BackendFloat, BackendModule, Budget, Numerics, OjasError, Tensor,
};
use ojas_metal::MetalBackend;

const ATOL: f32 = 1e-4;
const RTOL: f32 = 1e-4;
const SHAPES: [&[usize]; 3] = [&[128, 784], &[128, 512], &[8, 65, 192]];

fn without(shape: &[usize], axis: usize) -> Vec<usize> {
    let mut out = shape.to_vec();
    out.remove(axis);
    out
}

fn is_shape_refusal<T: std::fmt::Debug>(r: Result<T, OjasError>, op: &str) {
    match r {
        Err(OjasError::Shape { op: got, .. }) => assert_eq!(got, op),
        other => panic!("{op}: expected a Shape refusal, got {other:?}"),
    }
}

#[test]
fn tanh_forward_and_backward_match_the_cpu_at_the_vision_shapes() {
    let (m, c) = (metal(), cpu());
    for (k, shape) in SHAPES.iter().enumerate() {
        let x = rand(shape, 100 + k as u64, 3.0);
        let gy = rand(shape, 200 + k as u64, 2.0);
        let want_y = ok("cpu fwd", c.tanh_forward(&x));
        let got_y = ok("metal fwd", m.tanh_forward(&up(&m, &x)));
        same_tensor(
            &format!("tanh_forward {shape:?}"),
            &got_y,
            &want_y,
            ATOL,
            RTOL,
        );
        // The same output feeds both backwards, so the backward is compared
        // on its own.
        let want_dx = ok("cpu bwd", c.tanh_backward(&want_y, &gy));
        let got_dx = ok("metal bwd", m.tanh_backward(&up(&m, &want_y), &up(&m, &gy)));
        same_tensor(
            &format!("tanh_backward {shape:?}"),
            &got_dx,
            &want_dx,
            ATOL,
            RTOL,
        );
    }
    ok("sync", m.sync());
}

#[test]
fn tanh_backward_keeps_its_slope_where_the_output_saturates() {
    let (m, c) = (metal(), cpu());
    // y one ulp, a few ulps and a thousand ulps below 1, and the zero slope
    // at exactly 1: 1 - y^2 must not cancel to zero early.
    let ys = [
        f32::from_bits(0x3f7f_ffff),
        f32::from_bits(0x3f7f_fffc),
        f32::from_bits(0x3f7f_fc00),
        1.0,
        -f32::from_bits(0x3f7f_ffff),
        0.0,
        0.5,
    ];
    let y = host(&ys, &[ys.len()]);
    let gy = host(&[1.5f32; 7], &[7]);
    let want = ok("cpu", c.tanh_backward(&y, &gy));
    let got = ok("metal", m.tanh_backward(&up(&m, &y), &up(&m, &gy)));
    same_tensor("saturated slope", &got, &want, 1e-9, 1e-5);
}

#[test]
fn reduce_sum_and_mean_match_the_cpu_over_every_axis() {
    let (m, c) = (metal(), cpu());
    for (k, shape) in SHAPES.iter().enumerate() {
        let x = rand(shape, 300 + k as u64, 1.0);
        let dev = up(&m, &x);
        for axis in 0..shape.len() {
            let out_shape = without(shape, axis);
            let g = rand(&out_shape, 400 + axis as u64, 2.0);
            let g_dev = up(&m, &g);
            for mean in [false, true] {
                let name = if mean { "reduce_mean" } else { "reduce_sum" };
                let (want, got) = if mean {
                    (
                        ok("cpu", c.reduce_mean(&x, axis)),
                        ok("metal", m.reduce_mean(&dev, axis)),
                    )
                } else {
                    (
                        ok("cpu", c.reduce_sum(&x, axis)),
                        ok("metal", m.reduce_sum(&dev, axis)),
                    )
                };
                assert_eq!(
                    got.shape(),
                    out_shape.as_slice(),
                    "{name} {shape:?} axis {axis}"
                );
                same_tensor(
                    &format!("{name} {shape:?} axis {axis}"),
                    &got,
                    &want,
                    ATOL,
                    RTOL,
                );
                let (want_dx, got_dx) = if mean {
                    (
                        ok("cpu bwd", c.reduce_mean_backward(&g, shape, axis)),
                        ok("metal bwd", m.reduce_mean_backward(&g_dev, shape, axis)),
                    )
                } else {
                    (
                        ok("cpu bwd", c.reduce_sum_backward(&g, shape, axis)),
                        ok("metal bwd", m.reduce_sum_backward(&g_dev, shape, axis)),
                    )
                };
                assert_eq!(got_dx.shape(), shape.to_vec().as_slice());
                same_bits(
                    &format!("{name}_backward {shape:?} axis {axis}"),
                    &got_dx,
                    &want_dx,
                );
            }
        }
    }
    ok("sync", m.sync());
}

#[test]
fn a_reduction_repeats_to_the_same_bits_and_a_rank_one_input_gives_a_scalar() {
    let (m, c) = (metal(), cpu());
    let x = rand(&[1000], 7, 1.0);
    let dev = up(&m, &x);
    let first = bits(&down(&ok("a", m.reduce_sum(&dev, 0))));
    for _ in 0..3 {
        assert_eq!(bits(&down(&ok("b", m.reduce_sum(&dev, 0)))), first);
    }
    let got = ok("metal", m.reduce_mean(&dev, 0));
    assert_eq!(got.shape().len(), 0, "a rank-1 input reduces to rank 0");
    let want = ok("cpu", c.reduce_mean(&x, 0));
    same_tensor("rank-1 mean", &got, &want, ATOL, RTOL);
    let g = up(&m, &host(&[3.0], &[]));
    let back = ok("bwd", m.reduce_mean_backward(&g, &[1000], 0));
    assert_eq!(back.shape(), [1000].as_slice());
    let want = ok(
        "cpu bwd",
        c.reduce_mean_backward(&host(&[3.0], &[]), &[1000], 0),
    );
    same_bits("rank-1 mean backward", &back, &want);
}

#[test]
fn each_op_reports_a_non_finite_operand_at_the_next_sync() {
    let m = metal();
    let bad_values = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    for bad in bad_values {
        let poisoned = up(&m, &host(&[0.5, bad, 0.25, 1.0, 2.0, 3.0], &[2, 3]));
        let clean = up(&m, &host(&[0.5, 0.25, 0.75, 1.0, 2.0, 3.0], &[2, 3]));
        deferred(
            &m,
            "tanh_forward",
            m.tanh_forward(&poisoned),
            "tanh_forward",
        );
        deferred(
            &m,
            "tanh_backward y",
            m.tanh_backward(&poisoned, &clean),
            "tanh_backward",
        );
        deferred(
            &m,
            "tanh_backward g",
            m.tanh_backward(&clean, &poisoned),
            "tanh_backward",
        );
        deferred(&m, "reduce_sum", m.reduce_sum(&poisoned, 1), "reduce_sum");
        deferred(
            &m,
            "reduce_mean",
            m.reduce_mean(&poisoned, 0),
            "reduce_mean",
        );
        let g = up(&m, &host(&[1.0, bad], &[2]));
        deferred(
            &m,
            "reduce_sum_backward",
            m.reduce_sum_backward(&g, &[2, 3], 1),
            "reduce_sum_backward",
        );
        deferred(
            &m,
            "reduce_mean_backward",
            m.reduce_mean_backward(&g, &[2, 3], 1),
            "reduce_mean_backward",
        );
        let w_in = up(&m, &host(&[1.0, 2.0, 3.0, bad, 5.0, 6.0], &[2, 3]));
        let w_g = up(&m, &host(&[1.0, 2.0, 3.0, 4.0], &[2, 2]));
        let w_wt = up(&m, &host(&[1.0, 0.5, 0.25, 2.0, 1.5, 0.75], &[2, 3]));
        deferred(
            &m,
            "linear_backward_weight x",
            m.linear_backward_weight(&w_in, &w_wt, &w_g),
            "linear_backward_weight",
        );
        let x_ok = up(&m, &host(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]));
        let g_bad = up(&m, &host(&[1.0, bad, 3.0, 4.0], &[2, 2]));
        deferred(
            &m,
            "linear_backward_weight g",
            m.linear_backward_weight(&x_ok, &w_wt, &g_bad),
            "linear_backward_weight",
        );
        let c = cpu();
        let x_ok_h = host(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let g_ok_h = host(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let w_bad_h = host(&[1.0, 0.5, bad, 2.0, 1.5, 0.75], &[2, 3]);
        assert!(matches!(
            c.linear_backward_weight(&x_ok_h, &w_bad_h, &g_ok_h),
            Err(OjasError::NonFinite {
                op: "linear_backward_weight"
            })
        ));
        let w_bad = up(&m, &w_bad_h);
        deferred(
            &m,
            "linear_backward_weight w f32",
            m.linear_backward_weight(&x_ok, &w_bad, &w_g),
            "linear_backward_weight",
        );
        let w_bad_bf16_bits: Vec<u16> = [1.0, 0.5, bad, 2.0, 1.5, 0.75]
            .into_iter()
            .map(f32_to_bf16)
            .collect();
        let w_bad_bf16_h =
            Tensor::from_bf16_bits(&w_bad_bf16_bits, &[2, 3], &Budget::new(1 << 20)).unwrap();
        assert!(matches!(
            c.linear_backward_weight(&x_ok_h, &w_bad_bf16_h, &g_ok_h),
            Err(OjasError::NonFinite {
                op: "linear_backward_weight"
            })
        ));
        let w_bad_bf16 = up(&m, &w_bad_bf16_h);
        deferred(
            &m,
            "linear_backward_weight w bf16",
            m.linear_backward_weight(&x_ok, &w_bad_bf16, &w_g),
            "linear_backward_weight",
        );
    }
    // A sum that overflows f32 flags the output word. The kernel sums in f32,
    // so the mean of the same values overflows too, where the CPU's f64 sum
    // makes it f32::MAX: the Metal tier's documented difference.
    let big = up(&m, &host(&[f32::MAX, f32::MAX], &[2]));
    deferred(&m, "overflowing sum", m.reduce_sum(&big, 0), "reduce_sum");
    deferred(
        &m,
        "overflowing f32 mean",
        m.reduce_mean(&big, 0),
        "reduce_mean",
    );
}

#[test]
fn the_ops_refuse_what_the_validators_refuse_before_any_device_work() {
    let m = metal();
    let x = up(&m, &rand(&[2, 3], 1, 1.0));
    for axis in [2, 3, usize::MAX] {
        is_shape_refusal(m.reduce_sum(&x, axis), "reduce_sum");
        is_shape_refusal(m.reduce_mean(&x, axis), "reduce_mean");
        let g = up(&m, &rand(&[2], 2, 1.0));
        is_shape_refusal(
            m.reduce_sum_backward(&g, &[2, 3], axis),
            "reduce_sum_backward",
        );
        is_shape_refusal(
            m.reduce_mean_backward(&g, &[2, 3], axis),
            "reduce_mean_backward",
        );
    }
    // An empty extent is refused by the validator, ahead of placement.
    let empty = host(&[], &[0, 3]);
    is_shape_refusal(m.reduce_sum(&empty, 0), "reduce_sum");
    is_shape_refusal(m.reduce_mean(&empty, 1), "reduce_mean");
    is_shape_refusal(m.tanh_forward(&empty), "tanh_forward");
    is_shape_refusal(
        m.reduce_sum_backward(&up(&m, &rand(&[3], 3, 1.0)), &[0, 3], 0),
        "reduce_sum_backward",
    );
    // Gradients of the wrong shape.
    let y = up(&m, &rand(&[2, 3], 4, 1.0));
    let wrong = up(&m, &rand(&[3, 2], 5, 1.0));
    is_shape_refusal(m.tanh_backward(&y, &wrong), "tanh_backward");
    is_shape_refusal(
        m.reduce_sum_backward(&up(&m, &rand(&[3], 6, 1.0)), &[2, 3], 1),
        "reduce_sum_backward",
    );
    is_shape_refusal(
        m.linear_backward_weight(
            &up(&m, &rand(&[4, 32], 7, 1.0)),
            &up(&m, &rand(&[48, 32], 9, 1.0)),
            &up(&m, &rand(&[5, 48], 8, 1.0)),
        ),
        "linear_backward_weight",
    );
    // A transposed view is not read in storage order.
    let base = up(&m, &rand(&[3, 4], 9, 1.0));
    let view = base.view(&[4, 3], &[1, 4], 0).expect("view");
    is_shape_refusal(m.tanh_forward(&view), "tanh_forward");
    is_shape_refusal(m.reduce_sum(&view, 0), "reduce_sum");
    // A host tensor is a placement error, not a silent upload.
    match m.tanh_forward(&rand(&[2, 3], 10, 1.0)) {
        Err(OjasError::Placement {
            op: "tanh_forward", ..
        }) => {}
        other => panic!("expected Placement, got {other:?}"),
    }
    ok("sync", m.sync());
}

/// Fixed-order GEMM dispatches (any of the three kernels) of an Exact backend.
fn fixed_order(m: &MetalBackend) -> (u64, u64, u64) {
    (
        m.kernel_dispatches("matmul_fixed_order_nn_f32"),
        m.kernel_dispatches("matmul_fixed_order_nt_f32"),
        m.kernel_dispatches("matmul_fixed_order_tn_f32"),
    )
}

#[test]
fn linear_backward_weight_is_one_gemm_and_the_full_paths_grad_weight_bit_for_bit() {
    for (rows, kin, nout) in [(17usize, 129usize, 63usize), (1, 64, 256), (128, 784, 512)] {
        // The default tier: bits against the full path.
        let m = metal();
        let x = up(&m, &rand(&[rows, kin], 11, 1.0));
        let w = up(&m, &rand(&[nout, kin], 12, 1.0));
        let g = up(&m, &rand(&[rows, nout], 13, 1.0));
        let (_, full_w) = ok("full", m.linear_backward(&x, &w, &g));
        let only = ok("only", m.linear_backward_weight(&x, &w, &g));
        ok("sync", m.sync());
        assert_eq!(only.shape(), [nout, kin].as_slice());
        assert_eq!(
            bits(&down(&only)),
            bits(&down(&full_w)),
            "{rows}x{kin}x{nout}: dW bits"
        );

        // The Exact tier: the GEMM counters read the fixed-order kernels, so
        // "exactly one GEMM" is counted rather than assumed.
        let e = MetalBackend::new(Budget::new(1 << 33))
            .expect("Metal device")
            .with_numerics(Numerics::Exact);
        let (xe, we, ge) = (
            up(&e, &down_host(&x)),
            up(&e, &down_host(&w)),
            up(&e, &down_host(&g)),
        );
        ok("sync", e.sync());
        let counted = |op: &dyn Fn() -> Result<Tensor, OjasError>| {
            let (d0, g0) = (e.dispatches(), fixed_order(&e));
            let out = ok("counted", op());
            ok("sync", e.sync());
            let g1 = fixed_order(&e);
            (
                out,
                e.dispatches() - d0,
                (g1.0 - g0.0, g1.1 - g0.1, g1.2 - g0.2),
            )
        };
        let (full, d_full, gemms_full) =
            counted(&|| e.linear_backward(&xe, &we, &ge).map(|(_, gw)| gw));
        let (only_e, d_only, gemms_only) = counted(&|| e.linear_backward_weight(&xe, &we, &ge));
        assert_eq!(
            gemms_only,
            (0, 0, 1),
            "{rows}x{kin}x{nout}: one tn GEMM, no nn"
        );
        assert_eq!(gemms_full, (1, 0, 1), "the full path runs nn and tn");
        assert!(
            d_only < d_full,
            "{rows}x{kin}x{nout}: {d_only} dispatches against the full path's {d_full}"
        );
        assert_eq!(
            bits(&down(&only_e)),
            bits(&down(&full)),
            "{rows}x{kin}x{nout}: Exact dW bits"
        );
    }
}

/// The host copy of a device tensor, to place it on another backend.
fn down_host(t: &Tensor) -> Tensor {
    let values = down(t);
    host(&values, t.shape())
}

#[test]
fn none_of_the_new_ops_reads_back_to_the_host() {
    let m = metal();
    let x = up(&m, &rand(&[8, 65, 192], 21, 1.0));
    let g2 = up(&m, &rand(&[65, 192], 22, 1.0));
    let lin_x = up(&m, &rand(&[16, 64], 23, 1.0));
    let lin_g = up(&m, &rand(&[16, 32], 24, 1.0));
    let lin_w = up(&m, &rand(&[32, 64], 25, 1.0));
    ok("sync", m.sync());
    let before = m.budget().device_readbacks();
    let y = ok("tanh", m.tanh_forward(&x));
    ok("tanh bwd", m.tanh_backward(&y, &x));
    for axis in 0..3 {
        ok("sum", m.reduce_sum(&x, axis));
        ok("mean", m.reduce_mean(&x, axis));
    }
    ok("sum bwd", m.reduce_sum_backward(&g2, &[8, 65, 192], 0));
    ok("mean bwd", m.reduce_mean_backward(&g2, &[8, 65, 192], 0));
    ok("dW", m.linear_backward_weight(&lin_x, &lin_w, &lin_g));
    ok("sync", m.sync());
    assert_eq!(
        m.budget().device_readbacks(),
        before,
        "an op or its sync read a device buffer back to the host"
    );
}
