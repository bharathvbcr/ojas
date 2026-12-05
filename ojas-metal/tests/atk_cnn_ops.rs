//! Attack tests for the lane M ops on Metal (cards ft-4f11ce5a and
//! ft-96023b34). The first workers' files hold parity at the vision shapes,
//! one deferred fault per op and the readback count; these hold what they do
//! not:
//!
//! - determinism: the whole op set repeated 20 times from fresh uploads, and
//!   two threads running it at once on one backend, each equal to a serial
//!   run bit for bit;
//! - the reduction at the threadgroup-tree edges (1, 255, 256, 257, 511, 512,
//!   513, 65535, 65536, 65537), with all-ones, small integers and a single
//!   nonzero in the last place (a dropped tail), and the exact 2^24 / 2^24 + 1
//!   boundary of the mean, of a pooling window and of the BatchNorm count;
//! - tanh on -0.0, subnormals and saturation, and a deferred NonFinite for an
//!   infinity (the CPU refuses it immediately; Metal records it, see
//!   docs/metal-deferred-faults.md);
//! - BatchNorm2d at N * H * W == 2, a constant channel at the smallest eps
//!   (power-of-two and 0.1-valued), and a negative running variance in eval;
//! - pooling with a stride past the input and a kernel of usize::MAX;
//! - a budget sweep: each op refused below its need with CapacityExceeded and
//!   nothing left live on the sibling budget, then the pool backend still
//!   answers the same bits.
//!
//! Needs a Metal device; run under the mac_heavy lock.
#![cfg(target_os = "macos")]

mod common;

use std::sync::Arc;
use std::thread;

use common::{bits, bounded, close, cpu, deferred, down, host, host_u32, metal, ok, rand, up};
use ojas_core::{BackendCore, BackendFloat, BackendModule, Budget, OjasError, Tensor};
use ojas_metal::MetalBackend;

const EPS: f32 = 1e-5;
const MOMENTUM: f32 = 0.1;
const EDGES: [usize; 11] = [1, 2, 255, 256, 257, 511, 512, 513, 65535, 65536, 65537];

fn dev(m: &MetalBackend, data: &[f32], shape: &[usize]) -> Tensor {
    up(m, &host(data, shape))
}

fn refused_dtype<T: std::fmt::Debug>(got: Result<T, OjasError>, op: &str) {
    match got {
        Err(OjasError::Dtype { op: named, .. }) => assert_eq!(named, op),
        other => panic!("{op}: expected Dtype, got {other:?}"),
    }
}

fn refused_shape<T: std::fmt::Debug>(got: Result<T, OjasError>, op: &str) {
    match got {
        Err(OjasError::Shape { op: named, .. }) => assert_eq!(named, op),
        other => panic!("{op}: expected Shape, got {other:?}"),
    }
}

// ----------------------------------------------------------- determinism --

/// Every new op once, from fresh uploads seeded by `seed`: the bits of each
/// result in order.
fn sequence(m: &MetalBackend, seed: u64) -> Vec<Vec<u32>> {
    let r = |shape: &[usize], salt: u64, scale: f32| up(m, &rand(shape, seed * 100 + salt, scale));
    let x = r(&[64, 33], 1, 2.0);
    let g = r(&[64, 33], 2, 1.0);
    let lane_axis0 = r(&[33], 3, 1.0);
    let lane_axis1 = r(&[64], 4, 1.0);
    let img = r(&[4, 3, 8, 8], 5, 2.0);
    let pooled = r(&[4, 3, 4, 4], 6, 1.0);
    let lx = r(&[8, 16], 7, 1.0);
    let lw = r(&[5, 16], 8, 1.0);
    let lg = r(&[8, 5], 9, 1.0);
    let w = dev(m, &[1.0, 1.25, 1.5], &[3]);
    let b = dev(m, &[0.1, -0.2, 0.3], &[3]);
    let rm = dev(m, &[0.0; 3], &[3]);
    let rv = dev(m, &[1.0; 3], &[3]);
    let mut out: Vec<Vec<u32>> = Vec::new();
    let mut keep = |t: &Tensor| out.push(bits(&down(t)));
    let y = ok("tanh", m.tanh_forward(&x));
    keep(&y);
    keep(&ok("tanh bwd", m.tanh_backward(&y, &g)));
    keep(&ok("sum0", m.reduce_sum(&x, 0)));
    keep(&ok("sum1", m.reduce_sum(&x, 1)));
    keep(&ok("mean0", m.reduce_mean(&x, 0)));
    keep(&ok("mean1", m.reduce_mean(&x, 1)));
    keep(&ok(
        "sum bwd",
        m.reduce_sum_backward(&lane_axis0, &[64, 33], 0),
    ));
    keep(&ok(
        "mean bwd",
        m.reduce_mean_backward(&lane_axis1, &[64, 33], 1),
    ));
    keep(&ok("linear dW", m.linear_backward_weight(&lx, &lw, &lg)));
    keep(&ok("avg", m.avg_pool2d_forward(&img, [2, 2], [2, 2])));
    keep(&ok("global", m.avg_pool2d_forward(&img, [8, 8], [8, 8])));
    keep(&ok(
        "avg bwd",
        m.avg_pool2d_backward(&img, &pooled, [2, 2], [2, 2]),
    ));
    let bn = ok(
        "bn",
        m.batch_norm_forward(&img, &w, &b, &rm, &rv, true, MOMENTUM, EPS),
    );
    keep(&bn.output);
    keep(&bn.saved_mean);
    keep(&bn.saved_invstd);
    let running = bn.running.as_ref().expect("training returns running stats");
    keep(&running.mean);
    keep(&running.var);
    let grads = ok(
        "bn bwd",
        m.batch_norm_backward(&img, &w, &bn.saved_mean, &bn.saved_invstd, &img, true),
    );
    keep(&grads.input);
    keep(&grads.weight);
    keep(&grads.bias);
    let eval = ok(
        "bn eval",
        m.batch_norm_forward(&img, &w, &b, &rm, &rv, false, MOMENTUM, EPS),
    );
    keep(&eval.output);
    ok("sync", m.sync());
    out
}

#[test]
fn every_new_op_repeats_to_the_same_bits_twenty_times() {
    let m = metal();
    let first = sequence(&m, 7);
    for run in 1..20 {
        assert_eq!(sequence(&m, 7), first, "run {run} differs from run 0");
    }
}

#[test]
fn two_threads_on_one_backend_get_the_serial_bits() {
    let m = Arc::new(metal());
    let serial: Vec<Vec<Vec<u32>>> = [1u64, 2].iter().map(|&s| sequence(&m, s)).collect();
    let shared = Arc::clone(&m);
    let concurrent = bounded("two threads over the new ops", move || {
        let workers: Vec<_> = [1u64, 2]
            .into_iter()
            .map(|s| {
                let m = Arc::clone(&shared);
                thread::spawn(move || (0..5).map(|_| sequence(&m, s)).collect::<Vec<_>>())
            })
            .collect();
        workers
            .into_iter()
            .map(|w| w.join().expect("a worker panicked"))
            .collect::<Vec<_>>()
    });
    for (thread_index, repeats) in concurrent.iter().enumerate() {
        for (i, got) in repeats.iter().enumerate() {
            assert_eq!(
                got, &serial[thread_index],
                "thread {thread_index} repeat {i}"
            );
        }
    }
}

// ----------------------------------------------------------- tree edges --

#[test]
fn reductions_are_exact_at_every_tree_edge_and_never_drop_the_tail() {
    let m = metal();
    for n in EDGES {
        let what = format!("n {n}");
        let ones = dev(&m, &vec![1.0; n], &[n]);
        assert_eq!(
            down(&ok("sum", m.reduce_sum(&ones, 0))),
            [n as f32],
            "{what}"
        );
        assert_eq!(down(&ok("mean", m.reduce_mean(&ones, 0))), [1.0], "{what}");
        // Small integers: every partial sum is exact in f32.
        let ints: Vec<f32> = (0..n).map(|i| (i % 5) as f32 - 2.0).collect();
        let exact: i64 = (0..n).map(|i| (i % 5) as i64 - 2).sum();
        let x = dev(&m, &ints, &[n]);
        assert_eq!(
            down(&ok("sum", m.reduce_sum(&x, 0))),
            [exact as f32],
            "{what}"
        );
        close(
            &format!("{what} mean"),
            &down(&ok("mean", m.reduce_mean(&x, 0))),
            &[(exact as f64 / n as f64) as f32],
            1e-7,
            1e-6,
        );
        // One nonzero value in the last place only.
        let mut tail = vec![0.0f32; n];
        tail[n - 1] = 1.5;
        let x = dev(&m, &tail, &[n]);
        assert_eq!(down(&ok("sum", m.reduce_sum(&x, 0))), [1.5], "{what}: tail");
        close(
            &format!("{what} tail mean"),
            &down(&ok("mean", m.reduce_mean(&x, 0))),
            &[(1.5f64 / n as f64) as f32],
            1e-9,
            1e-6,
        );
        // The leading axis of [n, 3]: three lanes, each exact.
        let grid: Vec<f32> = (0..n * 3).map(|i| ((i / 3 + i % 3) % 4) as f32).collect();
        let want: Vec<f32> = (0..3)
            .map(|j| (0..n).map(|i| ((i + j) % 4) as u64).sum::<u64>() as f32)
            .collect();
        let lanes = ok("sum", m.reduce_sum(&dev(&m, &grid, &[n, 3]), 0));
        assert_eq!(lanes.shape(), [3].as_slice(), "{what}");
        assert_eq!(down(&lanes), want, "{what}: lanes");
    }
    ok("sync", m.sync());
}

#[test]
fn the_cpu_and_metal_sum_the_same_integers_to_the_same_bits() {
    let (m, c) = (metal(), cpu());
    for n in [256usize, 257, 65537] {
        let data: Vec<f32> = (0..n * 2).map(|i| ((i * 7) % 13) as f32 - 6.0).collect();
        let shape = [n, 2];
        for axis in [0usize, 1] {
            let want = down(&ok("cpu", c.reduce_sum(&host(&data, &shape), axis)));
            let got = down(&ok("metal", m.reduce_sum(&dev(&m, &data, &shape), axis)));
            assert_eq!(bits(&got), bits(&want), "n {n} axis {axis}");
        }
    }
}

// ------------------------------------------------- the 2^24 exactness cap --

#[test]
fn the_mean_extent_cap_is_exactly_two_to_the_24() {
    let m = metal();
    let at = 1usize << 24;
    let x = dev(&m, &vec![1.0; at], &[at]);
    assert_eq!(down(&ok("mean at 2^24", m.reduce_mean(&x, 0))), [1.0]);
    let over = dev(&m, &vec![1.0; at + 1], &[at + 1]);
    match m.reduce_mean(&over, 0) {
        Err(OjasError::Unsupported {
            op: "reduce_mean", ..
        }) => {}
        other => panic!("expected Unsupported at 2^24 + 1, got {other:?}"),
    }
    ok("sync", m.sync());
}

#[test]
fn a_pooling_window_and_a_batch_norm_count_of_exactly_two_to_the_24_are_accepted() {
    let m = metal();
    let side = 4096usize;
    let plane = dev(&m, &vec![0.5; side * side], &[1, 1, side, side]);
    let pooled = ok(
        "global pool at area 2^24",
        m.avg_pool2d_forward(&plane, [side, side], [side, side]),
    );
    assert_eq!(down(&pooled), [0.5]);
    let one = dev(&m, &[1.0], &[1]);
    let zero = dev(&m, &[0.0], &[1]);
    let out = ok(
        "batch norm at count 2^24",
        m.batch_norm_forward(&plane, &one, &zero, &zero, &one, true, MOMENTUM, EPS),
    );
    // A constant channel normalises to its bias, whatever the sum order.
    let y = down(&out.output);
    assert_eq!(y[0], 0.0);
    assert_eq!(y[side * side - 1], 0.0);
    assert_eq!(down(&out.saved_mean), [0.5]);
    let running = out.running.expect("training returns running stats");
    close("running var", &down(&running.var), &[0.9], 1e-6, 1e-6);
    ok("sync", m.sync());
}

// ------------------------------------------------------------------ tanh --

#[test]
fn tanh_keeps_the_sign_of_zero_and_saturates_exactly() {
    let m = metal();
    let x = dev(
        &m,
        &[-0.0, 0.0, 1e-45, -1e-45, 20.0, -20.0, f32::MAX, f32::MIN],
        &[8],
    );
    let y = down(&ok("tanh", m.tanh_forward(&x)));
    assert_eq!(y[0].to_bits(), (-0.0f32).to_bits(), "tanh(-0.0) is -0.0");
    assert_eq!(y[1].to_bits(), 0.0f32.to_bits());
    // A subnormal may flush to zero on the device; it must not grow.
    assert!(y[2].abs() <= 1e-9 && y[3].abs() <= 1e-9, "{y:?}");
    assert_eq!(&y[4..], [1.0, -1.0, 1.0, -1.0]);
}

#[test]
fn an_infinity_in_tanh_is_a_deferred_fault_at_any_position() {
    let m = metal();
    for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        for at in [0usize, 255, 256, 1000] {
            let data: Vec<f32> = (0..1001).map(|i| if i == at { bad } else { 0.5 }).collect();
            let x = dev(&m, &data, &[1001]);
            deferred(
                &m,
                &format!("tanh {bad} at {at}"),
                m.tanh_forward(&x),
                "tanh_forward",
            );
        }
    }
    // An output the backward turns non-finite: y = inf.
    let y = dev(&m, &[0.5, f32::INFINITY], &[2]);
    let g = dev(&m, &[1.0, 1.0], &[2]);
    deferred(
        &m,
        "tanh_backward",
        m.tanh_backward(&y, &g),
        "tanh_backward",
    );
}

// --------------------------------------------------------------- pooling --

#[test]
fn a_stride_past_the_input_gives_one_window_or_a_typed_refusal() {
    let m = metal();
    let data: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let x = dev(&m, &data, &[1, 1, 4, 4]);
    for stride in [[3, 3], [5, 5], [1 << 20, 1 << 20]] {
        let y = ok("avg", m.avg_pool2d_forward(&x, [2, 2], stride));
        assert_eq!(y.shape(), [1, 1, 1, 1].as_slice(), "{stride:?}");
        assert_eq!(down(&y), [2.5], "{stride:?}");
        let dx = ok(
            "avg bwd",
            m.avg_pool2d_backward(&x, &dev(&m, &[4.0], &[1, 1, 1, 1]), [2, 2], stride),
        );
        let mut want = vec![0.0f32; 16];
        for at in [0, 1, 4, 5] {
            want[at] = 1.0;
        }
        assert_eq!(down(&dx), want, "{stride:?}");
    }
    // Past u32 the kernel cannot index it: a typed refusal or the right
    // answer, never a panic or a wrong number.
    match m.avg_pool2d_forward(&x, [2, 2], [usize::MAX, usize::MAX]) {
        Ok(y) => assert_eq!(down(&y), [2.5]),
        Err(
            OjasError::Shape { .. } | OjasError::OutOfRange { .. } | OjasError::Unsupported { .. },
        ) => {}
        Err(other) => panic!("usize::MAX stride: unexpected {other:?}"),
    }
    for (k, s) in [
        ([usize::MAX, 1], [1, 1]),
        ([usize::MAX, usize::MAX], [usize::MAX, usize::MAX]),
    ] {
        refused_shape(m.avg_pool2d_forward(&x, k, s), "avg_pool2d_forward");
    }
    ok("sync", m.sync());
}

#[test]
fn a_pixel_no_window_covers_still_faults_the_forward() {
    let m = metal();
    let mut data = vec![1.0f32; 16];
    data[15] = f32::NAN;
    let x = dev(&m, &data, &[1, 1, 4, 4]);
    deferred(
        &m,
        "uncovered NaN",
        m.avg_pool2d_forward(&x, [3, 3], [2, 2]),
        "avg_pool2d_forward",
    );
    // The backward reads its input for the shape only.
    let dy = dev(&m, &[1.0; 4], &[1, 1, 2, 2]);
    ok(
        "backward over a poisoned input",
        m.avg_pool2d_backward(&x, &dy, [2, 2], [2, 2]),
    );
    ok("sync", m.sync());
}

// ------------------------------------------------------------- BatchNorm --

#[test]
fn two_values_per_channel_match_the_closed_form_for_each_momentum() {
    let m = metal();
    let x = dev(&m, &[1.0, 3.0], &[2, 1, 1, 1]);
    let (w, b) = (dev(&m, &[2.0], &[1]), dev(&m, &[0.5], &[1]));
    let (rm, rv) = (dev(&m, &[0.5], &[1]), dev(&m, &[3.0], &[1]));
    // eps 3: invstd 1 / sqrt(1 + 3) = 0.5 (the device rsqrt is not exact).
    for (momentum, want_mean, want_var) in
        [(0.0f32, 0.5f32, 3.0f32), (0.5, 1.25, 2.5), (1.0, 2.0, 2.0)]
    {
        let out = ok(
            "bn",
            m.batch_norm_forward(&x, &w, &b, &rm, &rv, true, momentum, 3.0),
        );
        let what = format!("momentum {momentum}");
        close(&what, &down(&out.output), &[-0.5, 1.5], 1e-6, 1e-6);
        close(&what, &down(&out.saved_mean), &[2.0], 1e-6, 1e-6);
        close(&what, &down(&out.saved_invstd), &[0.5], 1e-6, 1e-6);
        let running = out.running.expect("training returns running stats");
        close(&what, &down(&running.mean), &[want_mean], 1e-6, 1e-6);
        close(&what, &down(&running.var), &[want_var], 1e-6, 1e-6);
    }
    let out = ok(
        "bn",
        m.batch_norm_forward(&x, &w, &b, &rm, &rv, true, 0.5, 3.0),
    );
    let g = dev(&m, &[1.0, 0.0], &[2, 1, 1, 1]);
    let grads = ok(
        "bn bwd",
        m.batch_norm_backward(&x, &w, &out.saved_mean, &out.saved_invstd, &g, true),
    );
    close("dx", &down(&grads.input), &[0.375, -0.375], 1e-6, 1e-6);
    close("dweight", &down(&grads.weight), &[-0.5], 1e-6, 1e-6);
    close("dbias", &down(&grads.bias), &[1.0], 1e-6, 1e-6);
    ok("sync", m.sync());
}

#[test]
fn a_constant_channel_at_the_smallest_eps_outputs_its_bias_for_power_of_two_values() {
    let m = metal();
    // 0.5 sums exactly in any order: mean 0.5, variance 0, y = bias.
    let x = dev(&m, &vec![0.5; 4 * 2 * 16], &[4, 2, 4, 4]);
    let (w, b) = (dev(&m, &[2.0, 1.0], &[2]), dev(&m, &[0.25, -1.0], &[2]));
    let (rm, rv) = (dev(&m, &[0.0; 2], &[2]), dev(&m, &[1.0; 2], &[2]));
    let out = ok(
        "bn",
        m.batch_norm_forward(&x, &w, &b, &rm, &rv, true, MOMENTUM, f32::MIN_POSITIVE),
    );
    let y = down(&out.output);
    for (i, v) in y.iter().enumerate() {
        let want = if (i / 16) % 2 == 0 { 0.25 } else { -1.0 };
        assert_eq!(*v, want, "element {i}");
    }
    ok("sync", m.sync());
}

#[test]
fn a_constant_channel_of_0_1_at_the_smallest_eps_matches_the_cpu_not_garbage() {
    // 0.1 does not sum exactly in f32: a mean off by one rounding times an
    // invstd of 9e18 would be garbage. The CPU's f64 two-pass is exact here.
    // This case can fail on Metal for a numerical reason; it is evidence
    // about the kernel's variance and mean, not a wrong expectation.
    let (m, c) = (metal(), cpu());
    let host_x = host(&vec![0.1; 4 * 16], &[4, 1, 4, 4]);
    let (hw, hb) = (host(&[2.0], &[1]), host(&[0.5], &[1]));
    let (hrm, hrv) = (host(&[0.0], &[1]), host(&[1.0], &[1]));
    let eps = f32::MIN_POSITIVE;
    let want = ok(
        "cpu",
        c.batch_norm_forward(&host_x, &hw, &hb, &hrm, &hrv, true, MOMENTUM, eps),
    );
    let got = ok(
        "metal",
        m.batch_norm_forward(
            &up(&m, &host_x),
            &up(&m, &hw),
            &up(&m, &hb),
            &up(&m, &hrm),
            &up(&m, &hrv),
            true,
            MOMENTUM,
            eps,
        ),
    );
    close("y", &down(&got.output), &down(&want.output), 1e-3, 1e-3);
    ok("sync", m.sync());
}

#[test]
fn a_negative_running_variance_in_eval_is_a_deferred_fault_where_it_cannot_normalise() {
    let m = metal();
    let x = dev(&m, &[1.0, 3.0], &[2, 1, 1, 1]);
    let (w, b, rm) = (
        dev(&m, &[2.0], &[1]),
        dev(&m, &[0.5], &[1]),
        dev(&m, &[0.0], &[1]),
    );
    for rv in [-0.5f32, -EPS] {
        let var = dev(&m, &[rv], &[1]);
        deferred(
            &m,
            &format!("running var {rv}"),
            m.batch_norm_forward(&x, &w, &b, &rm, &var, false, MOMENTUM, EPS),
            "batch_norm_forward",
        );
    }
    // Just above -eps it normalises with a large finite invstd.
    let var = dev(&m, &[-5e-6], &[1]);
    let out = ok(
        "eval",
        m.batch_norm_forward(&x, &w, &b, &rm, &var, false, MOMENTUM, EPS),
    );
    assert!(down(&out.output).iter().all(|e| e.is_finite()));
    ok("sync", m.sync());
}

// ------------------------------------------------- malformed, on a device --

#[test]
fn malformed_calls_are_typed_refusals_on_a_device() {
    let m = metal();
    let ids = up(&m, &host_u32(&[1; 6], &[2, 3]));
    let x = dev(&m, &[0.5; 6], &[2, 3]);
    refused_dtype(m.tanh_forward(&ids), "tanh_forward");
    refused_dtype(m.tanh_backward(&x, &ids), "tanh_backward");
    refused_dtype(m.reduce_sum(&ids, 0), "reduce_sum");
    refused_dtype(m.reduce_mean(&ids, 1), "reduce_mean");
    for axis in [2usize, usize::MAX] {
        refused_shape(m.reduce_sum(&x, axis), "reduce_sum");
        refused_shape(m.reduce_mean(&x, axis), "reduce_mean");
        let g = dev(&m, &[1.0; 3], &[3]);
        refused_shape(
            m.reduce_sum_backward(&g, &[2, 3], axis),
            "reduce_sum_backward",
        );
        refused_shape(
            m.reduce_mean_backward(&g, &[2, 3], axis),
            "reduce_mean_backward",
        );
    }
    // A gradient one element too long and the same count in another shape.
    for bad in [vec![4usize], vec![1, 3]] {
        let n: usize = bad.iter().product();
        let g = dev(&m, &vec![1.0; n], &bad);
        refused_shape(m.reduce_sum_backward(&g, &[2, 3], 0), "reduce_sum_backward");
    }
    let img = dev(&m, &[1.0; 16], &[1, 1, 4, 4]);
    refused_dtype(
        m.avg_pool2d_forward(&up(&m, &host_u32(&[1; 16], &[1, 1, 4, 4])), [2, 2], [2, 2]),
        "avg_pool2d_forward",
    );
    refused_dtype(
        m.avg_pool2d_backward(
            &img,
            &up(&m, &host_u32(&[1; 4], &[1, 1, 2, 2])),
            [2, 2],
            [2, 2],
        ),
        "avg_pool2d_backward",
    );
    for bad in [vec![1usize, 1, 1, 4], vec![1, 1, 2, 3]] {
        let n: usize = bad.iter().product();
        refused_shape(
            m.avg_pool2d_backward(&img, &dev(&m, &vec![1.0; n], &bad), [2, 2], [2, 2]),
            "avg_pool2d_backward",
        );
    }
    let c = dev(&m, &[1.0; 2], &[2]);
    let c_ids = up(&m, &host_u32(&[1; 2], &[2]));
    let x4 = dev(&m, &[1.0; 16], &[2, 2, 2, 2]);
    refused_dtype(
        m.batch_norm_forward(&x4, &c_ids, &c, &c, &c, true, MOMENTUM, EPS),
        "batch_norm_forward",
    );
    refused_dtype(
        m.batch_norm_forward(&x4, &c, &c, &c, &c_ids, true, MOMENTUM, EPS),
        "batch_norm_forward",
    );
    refused_shape(
        m.batch_norm_backward(&x4, &c, &c, &c, &dev(&m, &[1.0; 24], &[2, 2, 2, 3]), true),
        "batch_norm_backward",
    );
    ok("sync", m.sync());
}

// ---------------------------------------------------------- budget sweep --

const CAPS: [u64; 10] = [
    0,
    4,
    64,
    256,
    1 << 10,
    1 << 12,
    1 << 14,
    1 << 16,
    1 << 20,
    1 << 24,
];

/// `run` against sibling backends of `pool` with each cap: refused with
/// CapacityExceeded below its need, answering from it up, nothing live on the
/// sibling afterwards and its sync clean; then `pool` answers `run` with the
/// same bits as a roomy sibling did.
fn sweep(
    what: &str,
    pool: &MetalBackend,
    run: impl Fn(&MetalBackend) -> Vec<Result<Tensor, OjasError>>,
) {
    let reference: Vec<Vec<u32>> = run(pool)
        .into_iter()
        .map(|r| bits(&down(&ok(what, r))))
        .collect();
    let (mut refused, mut answered) = (0u32, 0u32);
    for cap in CAPS {
        let tight = pool.with_budget(Budget::new(cap));
        let results = run(&tight);
        let all_ok = results.iter().all(Result::is_ok);
        if all_ok {
            answered += 1;
            let got: Vec<Vec<u32>> = results
                .into_iter()
                .map(|r| bits(&down(&ok(what, r))))
                .collect();
            assert_eq!(got, reference, "{what}: cap {cap} answered with other bits");
        } else {
            assert_eq!(answered, 0, "{what}: refused at cap {cap} after an answer");
            refused += 1;
            for r in results {
                if let Err(e) = r {
                    assert!(
                        matches!(e, OjasError::CapacityExceeded { .. }),
                        "{what}: cap {cap}: expected CapacityExceeded, got {e:?}"
                    );
                }
            }
        }
        ok("sibling sync", tight.sync());
        assert_eq!(
            tight.budget().live_bytes().unwrap(),
            0,
            "{what}: cap {cap} left bytes live"
        );
    }
    assert!(
        refused > 0 && answered > 0,
        "{what}: refused {refused}, answered {answered}"
    );
    let again: Vec<Vec<u32>> = run(pool)
        .into_iter()
        .map(|r| bits(&down(&ok(what, r))))
        .collect();
    assert_eq!(
        again, reference,
        "{what}: the pool backend changed after refusals"
    );
}

#[test]
fn each_new_op_is_refused_below_its_need_leaks_nothing_and_leaves_the_backend_usable() {
    let m = metal();
    let x = dev(&m, &[0.5; 24], &[2, 3, 2, 2]);
    let g = dev(&m, &[0.25; 24], &[2, 3, 2, 2]);
    let flat = dev(&m, &[0.5; 6], &[2, 3]);
    let pooled = dev(&m, &[0.5; 6], &[2, 3, 1, 1]);
    let c = |v: f32| dev(&m, &[v; 3], &[3]);
    let (w, zero, one) = (c(1.5), c(0.0), c(1.0));
    let lw = dev(&m, &[0.5; 12], &[4, 3]);
    let lg = dev(&m, &[0.5; 8], &[2, 4]);
    let stats = ok(
        "bn",
        m.batch_norm_forward(&x, &w, &zero, &zero, &one, true, MOMENTUM, EPS),
    );
    sweep("tanh", &m, |b| {
        vec![b.tanh_forward(&flat), b.tanh_backward(&flat, &flat)]
    });
    sweep("reduce", &m, |b| {
        vec![b.reduce_sum(&flat, 1), b.reduce_mean(&flat, 0)]
    });
    sweep("reduce backward", &m, |b| {
        vec![
            b.reduce_sum_backward(&one, &[2, 3], 0),
            b.reduce_mean_backward(&dev(&m, &[1.0, 2.0], &[2]), &[2, 3], 1),
        ]
    });
    sweep("linear dW", &m, |b| {
        vec![b.linear_backward_weight(&flat, &lw, &lg)]
    });
    sweep("avg pool", &m, |b| {
        vec![
            b.avg_pool2d_forward(&x, [2, 2], [2, 2]),
            b.avg_pool2d_backward(&x, &pooled, [2, 2], [2, 2]),
        ]
    });
    sweep("batch norm forward", &m, |b| {
        match b.batch_norm_forward(&x, &w, &zero, &zero, &one, true, MOMENTUM, EPS) {
            Ok(out) => {
                let running = out.running.expect("training");
                vec![
                    Ok(out.output),
                    Ok(out.saved_mean),
                    Ok(out.saved_invstd),
                    Ok(running.mean),
                    Ok(running.var),
                ]
            }
            Err(e) => vec![Err(e)],
        }
    });
    sweep("batch norm backward", &m, |b| {
        match b.batch_norm_backward(&x, &w, &stats.saved_mean, &stats.saved_invstd, &g, true) {
            Ok(grads) => vec![Ok(grads.input), Ok(grads.weight), Ok(grads.bias)],
            Err(e) => vec![Err(e)],
        }
    });
}
