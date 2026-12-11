//! Attack tests for the wgpu arm of the lane M ops (cards ft-4f11ce5a and
//! ft-96023b34). The committed refusal tests hand every op a well-formed
//! operand; these hand them malformed ones, which must still be the trait's
//! refusing default naming the op (never a shape error from a backend that
//! has no implementation, a placement error or a panic), and hold
//! `linear_backward_weight`'s composition (the trait default over
//! `linear_backward`) to the full path's bits and to its own error names.
//!
//! Like the rest of this crate's tests it opens a real adapter and fails,
//! never skips, when there is none.

mod common;

use common::*;
use ojas_core::{BackendFloat, BackendModule, OjasError, Tensor};

fn dev(seed: u64, shape: &[usize]) -> Tensor {
    up(&host(seed, shape))
}

fn unsupported<T>(got: Result<T, OjasError>, op: &str) {
    match got {
        Err(OjasError::Unsupported { op: named, .. }) => assert_eq!(named, op),
        Err(other) => panic!("{op}: expected Unsupported, got {other:?}"),
        Ok(_) => panic!("{op}: WgpuBackend answered a malformed call to a refused op"),
    }
}

#[test]
fn malformed_calls_to_the_refused_ops_are_still_refused_by_name() {
    let g = gpu();
    let x = dev(1, &[2, 8]);
    let img = dev(2, &[2, 4, 4, 4]);
    let c = dev(3, &[4]);
    let ids = up(&host_u32(&[1; 16], &[2, 8]));
    // An axis past the rank, a gradient of the wrong shape, a wrong dtype.
    unsupported(g.tanh_forward(&ids), "tanh_forward");
    unsupported(g.tanh_backward(&x, &dev(4, &[3, 8])), "tanh_backward");
    // `reduce_sum` is now implemented on WgpuBackend (for shared WY GDN) and
    // refuses malformed axes with `OjasError::Shape { op: "reduce_sum", .. }`.
    assert!(matches!(
        g.reduce_sum(&x, usize::MAX),
        Err(OjasError::Shape {
            op: "reduce_sum",
            ..
        })
    ));
    unsupported(g.reduce_mean(&x, 7), "reduce_mean");
    unsupported(
        g.reduce_sum_backward(&dev(5, &[5]), &[2, 8], 1),
        "reduce_sum_backward",
    );
    unsupported(
        g.reduce_mean_backward(&dev(5, &[2]), &[2, 0], 9),
        "reduce_mean_backward",
    );
    // A zero kernel, a kernel past the input, a wrong gradient shape.
    unsupported(
        g.avg_pool2d_forward(&img, [0, 0], [0, 0]),
        "avg_pool2d_forward",
    );
    unsupported(
        g.avg_pool2d_forward(&img, [usize::MAX, 1], [1, usize::MAX]),
        "avg_pool2d_forward",
    );
    unsupported(
        g.avg_pool2d_backward(&img, &dev(6, &[2, 4, 3, 3]), [2, 2], [2, 2]),
        "avg_pool2d_backward",
    );
    // Mismatched channels, an eps of 0, a momentum of 2, a wrong rank.
    let c3 = dev(7, &[3]);
    unsupported(
        g.batch_norm_forward(&img, &c3, &c, &c, &c, true, 0.1, 1e-5),
        "batch_norm_forward",
    );
    unsupported(
        g.batch_norm_forward(&img, &c, &c, &c, &c, true, 2.0, 0.0),
        "batch_norm_forward",
    );
    unsupported(
        g.batch_norm_forward(&x, &c, &c, &c, &c, false, 0.1, 1e-5),
        "batch_norm_forward",
    );
    unsupported(
        g.batch_norm_backward(&img, &c3, &c, &c, &img, true),
        "batch_norm_backward",
    );
}

#[test]
fn host_operands_to_the_refused_ops_are_refused_by_name_not_by_placement() {
    let g = gpu();
    let x = host(1, &[2, 8]);
    let img = host(2, &[2, 4, 4, 4]);
    let c = host(3, &[4]);
    unsupported(g.tanh_forward(&x), "tanh_forward");
    unsupported(g.reduce_mean(&x, 0), "reduce_mean");
    unsupported(
        g.avg_pool2d_forward(&img, [2, 2], [2, 2]),
        "avg_pool2d_forward",
    );
    unsupported(
        g.batch_norm_forward(&img, &c, &c, &c, &c, true, 0.1, 1e-5),
        "batch_norm_forward",
    );
}

fn bits(t: &Tensor) -> Vec<u32> {
    down(t).iter().map(|v| v.to_bits()).collect()
}

#[test]
fn linear_backward_weight_equals_the_full_paths_dw_for_every_input_rank_and_repeats() {
    let g = gpu();
    for (x_shape, w_shape, y_shape) in [
        (vec![1usize, 16], vec![8usize, 16], vec![1usize, 8]),
        (vec![3, 5, 16], vec![8, 16], vec![3, 5, 8]),
        (vec![16], vec![8, 16], vec![8]),
        (vec![33, 7], vec![65, 7], vec![33, 65]),
    ] {
        let x = dev(10, &x_shape);
        let w = dev(11, &w_shape);
        let gy = dev(12, &y_shape);
        let (_, full) = g.linear_backward(&x, &w, &gy).expect("full path");
        let want = bits(&full);
        for run in 0..20 {
            let only = g
                .linear_backward_weight(&x, &w, &gy)
                .expect("the default composes");
            assert_eq!(only.shape(), w_shape.as_slice(), "{x_shape:?}");
            assert_eq!(bits(&only), want, "{x_shape:?} run {run}");
        }
    }
}

#[test]
fn linear_backward_weight_refuses_a_malformed_call_under_its_own_name_on_wgpu() {
    // The dims validator names the op "linear_backward_weight". The trait
    // default composes through `linear_backward`, so on wgpu the refusal may
    // name that op instead: this case is expected to fail if it does, which
    // is a contract gap (a caller matching the op name sees the wrong one),
    // not a wrong expectation.
    let g = gpu();
    let x = dev(1, &[3, 6]);
    let w = dev(2, &[7, 6]);
    let bad = [
        ("grad off by one row", dev(3, &[4, 7])),
        ("grad with the wrong width", dev(3, &[3, 6])),
    ];
    for (what, gy) in bad {
        match g.linear_backward_weight(&x, &w, &gy) {
            Err(OjasError::Shape { op, .. }) => {
                assert_eq!(
                    op, "linear_backward_weight",
                    "{what}: refused under another op's name"
                );
            }
            other => panic!("{what}: expected Shape, got {other:?}"),
        }
    }
    let ids = up(&host_u32(&[1; 18], &[3, 6]));
    match g.linear_backward_weight(&ids, &w, &dev(3, &[3, 7])) {
        Err(OjasError::Dtype { op, .. }) => {
            assert_eq!(
                op, "linear_backward_weight",
                "refused under another op's name"
            );
        }
        other => panic!("expected Dtype, got {other:?}"),
    }
}
