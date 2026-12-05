//! Metal `relu_backward`, `slice_backward` and `interpolate_bilinear_backward`
//! (cards ft-4f11ce5a and ft-96023b34) against the CPU Exact reference.
//!
//! - relu and slice are selects and copies: held bit for bit, at [128, 512] and
//!   [8, 65, 192] (slice along each axis of a rank-3 tensor).
//! - The bilinear backward is a gather per input pixel with no atomics: an `f32`
//!   sum where the CPU's is `f64`, held to a derived bound (an input is read by
//!   at most T = taps_y * taps_x outputs, each product at most |dy| in
//!   magnitude, so the sums differ by at most (T + 2) * T * EPSILON * max|dy|).
//!   Both `align_corners` settings, down- and up-sampling, including SAM's 2x
//!   upsample [1, 256, 72, 72] -> [144, 144].
//! - A deferred fault per op, no readback, and the kernel counter shows the
//!   Metal kernel ran (and no host fallback did).
//!
//! Needs a Metal device; run under the mac_heavy lock.
#![cfg(target_os = "macos")]

mod common;

use common::{bits, cpu, deferred, down, host, metal, ok, rand, same_bits, same_tensor, up};
use ojas_core::{BackendCore, BackendFloat, BackendModule, Budget, OjasError, Tensor};
use ojas_metal::MetalBackend;

fn is_shape_refusal<T: std::fmt::Debug>(r: Result<T, OjasError>, op: &str) {
    match r {
        Err(OjasError::Shape { op: got, .. }) => assert_eq!(got, op),
        other => panic!("{op}: expected a Shape refusal, got {other:?}"),
    }
}

fn max_abs(t: &Tensor) -> f32 {
    t.to_f32_vec()
        .unwrap()
        .iter()
        .fold(0.0, |a, b| a.max(b.abs()))
}

/// The most outputs that read one input on an axis.
fn axis_taps(size: usize, out: usize) -> usize {
    if out >= size {
        2 * out.div_ceil(size) + 1
    } else {
        2
    }
}

#[test]
fn relu_backward_is_bit_identical_and_runs_its_kernel() {
    let (m, c) = (metal(), cpu());
    for (k, shape) in [vec![128, 512], vec![8, 65, 192]].into_iter().enumerate() {
        let x = rand(&shape, 10 + k as u64, 2.0);
        let g = rand(&shape, 20 + k as u64, 1.0);
        let want = ok("cpu", c.relu_backward(&x, &g));
        let before = m.kernel_dispatches("ojas_relu_bwd");
        let got = ok("metal", m.relu_backward(&up(&m, &x), &up(&m, &g)));
        ok("sync", m.sync());
        assert_eq!(
            m.kernel_dispatches("ojas_relu_bwd"),
            before + 1,
            "kernel ran once"
        );
        same_bits(&format!("relu_backward {shape:?}"), &got, &want);
    }
    // Zeros, negative zero and tiny values sit on the select's boundary.
    let sub = f32::from_bits(1);
    let xs = [
        0.0f32,
        -0.0,
        1e-30,
        -1e-30,
        3.0,
        -3.0,
        f32::MIN_POSITIVE,
        0.5,
        sub,
        -sub,
        f32::from_bits(0x007f_ffff),
        -f32::from_bits(0x007f_ffff),
        sub,
        1.0,
        sub,
        -sub,
    ];
    // Gradients: negative, ±0 and subnormal values among them.
    let gs = [
        -1.0f32,
        -2.0,
        -3.0,
        4.0,
        -5.0,
        6.0,
        -7.0,
        f32::MAX,
        3.0,
        3.0,
        -4.0,
        4.0,
        -0.0,
        0.0,
        sub,
        -sub,
    ];
    let (x, g) = (host(&xs, &[16]), host(&gs, &[16]));
    let want = ok("cpu", c.relu_backward(&x, &g));
    let got = ok("metal", m.relu_backward(&up(&m, &x), &up(&m, &g)));
    same_bits("relu_backward boundary", &got, &want);
    ok("sync", m.sync());
}

#[test]
fn slice_backward_is_bit_identical_along_every_axis() {
    let (m, c) = (metal(), cpu());
    let in_shape = [8usize, 65, 192];
    for axis in 0..3 {
        for (start, len) in [
            (0, 1),
            (1, in_shape[axis] - 1),
            (in_shape[axis] / 2, in_shape[axis] - in_shape[axis] / 2),
            (0, in_shape[axis]),
        ] {
            let mut g_shape = in_shape.to_vec();
            g_shape[axis] = len;
            let g = rand(&g_shape, 30 + axis as u64, 1.0);
            let want = ok("cpu", c.slice_backward(&g, &in_shape, axis, start));
            let before = m.kernel_dispatches("ojas_slice_bwd");
            let got = ok(
                "metal",
                m.slice_backward(&up(&m, &g), &in_shape, axis, start),
            );
            ok("sync", m.sync());
            assert_eq!(m.kernel_dispatches("ojas_slice_bwd"), before + 1);
            assert_eq!(got.shape(), in_shape.as_slice());
            same_bits(
                &format!("slice_backward axis {axis} {start}+{len}"),
                &got,
                &want,
            );
        }
    }
    // The forward and the backward agree: slicing the scattered gradient back
    // gives the gradient.
    let g = up(&m, &rand(&[8, 20, 192], 41, 1.0));
    let scattered = ok("bwd", m.slice_backward(&g, &in_shape, 1, 7));
    let back = ok("fwd", m.slice(&scattered, 1, 7, 20));
    assert_eq!(bits(&down(&back)), bits(&down(&g)));
}

#[test]
fn bilinear_backward_matches_the_cpu_within_the_derived_bound() {
    let (m, c) = (metal(), cpu());
    // (input shape, output size): up- and down-sampling, a skinny axis, SAM's 2x.
    let cases: [([usize; 4], [usize; 2]); 6] = [
        ([2, 3, 9, 7], [18, 14]),
        ([2, 3, 18, 14], [9, 7]),
        ([1, 4, 5, 5], [13, 1]),
        ([1, 2, 1, 6], [4, 3]),
        ([2, 3, 8, 8], [8, 8]),
        ([1, 256, 72, 72], [144, 144]),
    ];
    for (k, (shape, out_size)) in cases.into_iter().enumerate() {
        for align in [false, true] {
            let what = format!("{shape:?} -> {out_size:?} align_corners {align}");
            let x = rand(&shape, 50 + k as u64, 1.0);
            let out = [shape[0], shape[1], out_size[0], out_size[1]];
            let dy = rand(&out, 60 + k as u64, 2.0);
            let want = ok("cpu", c.interpolate_bilinear_backward(&x, &dy, align));
            let before = m.kernel_dispatches("ojas_bilinear_bwd");
            let got = ok(
                "metal",
                m.interpolate_bilinear_backward(&up(&m, &x), &up(&m, &dy), align),
            );
            ok("sync", m.sync());
            assert_eq!(
                m.kernel_dispatches("ojas_bilinear_bwd"),
                before + 1,
                "{what}"
            );
            assert_eq!(got.shape(), shape.as_slice(), "{what}");
            let t = (axis_taps(shape[2], out_size[0]) * axis_taps(shape[3], out_size[1])) as f32;
            let bound = (t + 2.0) * t * f32::EPSILON * max_abs(&dy);
            same_tensor(
                &format!("bilinear_backward {what}"),
                &got,
                &want,
                bound,
                0.0,
            );
        }
    }
}

#[test]
fn bilinear_backward_repeats_to_the_same_bits_and_matches_the_cpu() {
    // A gather with no atomics: the order of every sum is fixed, so a repeat
    // run gives the same bits, and the result is the CPU's within the bound.
    let (m, c) = (metal(), cpu());
    for align in [false, true] {
        let (xh, dyh) = (rand(&[2, 8, 20, 17], 1, 1.0), rand(&[2, 8, 41, 33], 2, 1.0));
        let (x, dy) = (up(&m, &xh), up(&m, &dyh));
        let first = ok("a", m.interpolate_bilinear_backward(&x, &dy, align));
        let first_bits = bits(&down(&first));
        for _ in 0..4 {
            let again = ok("b", m.interpolate_bilinear_backward(&x, &dy, align));
            assert_eq!(bits(&down(&again)), first_bits);
        }
        let want = ok("cpu", c.interpolate_bilinear_backward(&xh, &dyh, align));
        let t = (axis_taps(20, 41) * axis_taps(17, 33)) as f32;
        let bound = (t + 2.0) * t * f32::EPSILON * max_abs(&dyh);
        same_tensor("bilinear repeat vs cpu", &first, &want, bound, 0.0);
    }
}

#[test]
fn bilinear_backward_overflows_to_a_deferred_fault_where_the_cpu_f64_sum_is_finite() {
    // One input pixel read by three outputs: 3e38 + 3e38 - 3e38. The f64 sum
    // is 3e38 (finite in f32); the f32 accumulator passes through 6e38 = inf.
    let (m, c) = (metal(), cpu());
    let x = host(&[1.0], &[1, 1, 1, 1]);
    let dy = host(&[3e38, 3e38, -3e38], &[1, 1, 1, 3]);
    let want = ok("cpu", c.interpolate_bilinear_backward(&x, &dy, false));
    assert!(want.to_f32_vec().unwrap().iter().all(|v| v.is_finite()));
    deferred(
        &m,
        "bilinear overflow",
        m.interpolate_bilinear_backward(&up(&m, &x), &up(&m, &dy), false),
        "interpolate_bilinear_backward",
    );
}

#[test]
fn a_tiny_budget_refuses_the_bilinear_tables_with_a_capacity_error_and_leaks_nothing() {
    let m = MetalBackend::new(Budget::new(60_000)).expect("Metal device");
    let x = up(&m, &rand(&[1, 1, 4, 4], 1, 1.0));
    let dy = up(&m, &rand(&[1, 1, 3000, 2], 2, 1.0));
    ok("sync", m.sync());
    let live = m.budget().live_bytes().unwrap();
    // The tables (about 12000 words an axis pair, 48 KB) do not fit what is left.
    match m.interpolate_bilinear_backward(&x, &dy, false) {
        Err(OjasError::CapacityExceeded { .. }) => {}
        other => panic!("expected CapacityExceeded, got {other:?}"),
    }
    ok("sync", m.sync());
    assert_eq!(
        m.budget().live_bytes().unwrap(),
        live,
        "a refused call leaked"
    );
}

#[test]
fn each_backward_reports_a_non_finite_operand_at_the_next_sync() {
    let m = metal();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let clean = up(&m, &host(&[0.5, 0.25, 0.75, 1.0, 2.0, 3.0], &[2, 3]));
        let poisoned = up(&m, &host(&[0.5, bad, 0.25, 1.0, 2.0, 3.0], &[2, 3]));
        deferred(
            &m,
            "relu x",
            m.relu_backward(&poisoned, &clean),
            "relu_backward",
        );
        deferred(
            &m,
            "relu g",
            m.relu_backward(&clean, &poisoned),
            "relu_backward",
        );
        // A poisoned input under a negative value is still refused, as on the CPU.
        let neg = up(&m, &host(&[-1.0, bad, -2.0, -3.0, -4.0, -5.0], &[2, 3]));
        deferred(
            &m,
            "relu x negative",
            m.relu_backward(&neg, &clean),
            "relu_backward",
        );
        let g = up(&m, &host(&[1.0, bad, 1.0, 1.0], &[2, 2]));
        deferred(
            &m,
            "slice_backward",
            m.slice_backward(&g, &[2, 3], 1, 1),
            "slice_backward",
        );
        let x = up(&m, &host(&[1.0; 16], &[1, 1, 4, 4]));
        let dy = up(&m, &host(&[1.0, bad, 1.0, 1.0], &[1, 1, 2, 2]));
        deferred(
            &m,
            "bilinear dy",
            m.interpolate_bilinear_backward(&x, &dy, false),
            "interpolate_bilinear_backward",
        );
        let mut data = vec![1.0f32; 16];
        data[5] = bad;
        let x_bad = up(&m, &host(&data, &[1, 1, 4, 4]));
        let dy_ok = up(&m, &host(&[1.0; 4], &[1, 1, 2, 2]));
        deferred(
            &m,
            "bilinear x",
            m.interpolate_bilinear_backward(&x_bad, &dy_ok, true),
            "interpolate_bilinear_backward",
        );
    }
}

#[test]
fn the_backwards_refuse_what_the_validators_refuse() {
    let m = metal();
    let x = up(&m, &rand(&[2, 3], 1, 1.0));
    is_shape_refusal(
        m.relu_backward(&x, &up(&m, &rand(&[3, 2], 2, 1.0))),
        "relu_backward",
    );
    let g = up(&m, &rand(&[2, 2], 3, 1.0));
    is_shape_refusal(m.slice_backward(&g, &[2, 3], 2, 0), "slice_backward");
    is_shape_refusal(m.slice_backward(&g, &[3, 3], 1, 0), "slice_backward");
    let img = up(&m, &rand(&[1, 2, 4, 4], 4, 1.0));
    is_shape_refusal(
        m.interpolate_bilinear_backward(&img, &up(&m, &rand(&[1, 3, 8, 8], 5, 1.0)), false),
        "interpolate_bilinear_backward",
    );
    is_shape_refusal(
        m.interpolate_bilinear_backward(&up(&m, &rand(&[4, 4], 6, 1.0)), &img, false),
        "interpolate_bilinear_backward",
    );
    // A host tensor is a placement error, not a silent upload.
    match m.relu_backward(&rand(&[2, 3], 7, 1.0), &x) {
        Err(OjasError::Placement {
            op: "relu_backward",
            ..
        }) => {}
        other => panic!("expected Placement, got {other:?}"),
    }
    ok("sync", m.sync());
}

#[test]
fn none_of_the_backwards_reads_back_to_the_host() {
    let m = metal();
    let x = up(&m, &rand(&[8, 65, 192], 1, 1.0));
    let g = up(&m, &rand(&[8, 65, 192], 2, 1.0));
    let gs = up(&m, &rand(&[8, 20, 192], 3, 1.0));
    let img = up(&m, &rand(&[1, 16, 18, 18], 4, 1.0));
    let dy = up(&m, &rand(&[1, 16, 36, 36], 5, 1.0));
    ok("sync", m.sync());
    let before = m.budget().device_readbacks();
    ok("relu", m.relu_backward(&x, &g));
    ok("slice", m.slice_backward(&gs, &[8, 65, 192], 1, 5));
    for align in [false, true] {
        ok(
            "bilinear",
            m.interpolate_bilinear_backward(&img, &dy, align),
        );
    }
    ok("sync", m.sync());
    assert_eq!(
        m.budget().device_readbacks(),
        before,
        "an op or its sync read a device buffer back to the host"
    );
}
