//! Shape-first and placement contract tests for vision/CNN ops and
//! `linear_backward_weight` on `WgpuBackend`.

mod common;

use common::*;
use ojas_core::{BackendFloat, BackendId, BackendModule, OjasError, Tensor};

fn dev(seed: u64, shape: &[usize]) -> Tensor {
    up(&host(seed, shape))
}

fn shape_or_range<T>(got: Result<T, OjasError>, op: &str) {
    match got {
        Err(
            OjasError::Shape { op: named, .. }
            | OjasError::Dtype { op: named, .. }
            | OjasError::OutOfRange { op: named, .. },
        ) => assert_eq!(named, op),
        Err(other) => panic!("{op}: expected Shape/Dtype/OutOfRange, got {other:?}"),
        Ok(_) => panic!("{op}: WgpuBackend accepted a malformed call"),
    }
}

fn placement<T>(got: Result<T, OjasError>, op: &str) {
    match got {
        Err(OjasError::Placement {
            op: named,
            expected: Some(BackendId::Wgpu),
            found: None,
        }) => assert_eq!(named, op),
        Err(other) => panic!("{op}: expected Placement(Wgpu, None), got {other:?}"),
        Ok(_) => panic!("{op}: WgpuBackend accepted a host tensor"),
    }
}

#[test]
fn malformed_calls_to_vision_and_cnn_ops_are_refused_shape_first_by_name() {
    let g = gpu();
    let x = dev(1, &[2, 8]);
    let img = dev(2, &[2, 4, 4, 4]);
    let c = dev(3, &[4]);
    let ids = up(&host_u32(&[1; 16], &[2, 8]));
    shape_or_range(g.tanh_forward(&ids), "tanh_forward");
    shape_or_range(g.tanh_backward(&x, &dev(4, &[3, 8])), "tanh_backward");
    shape_or_range(g.reduce_sum(&x, usize::MAX), "reduce_sum");
    shape_or_range(g.reduce_mean(&x, 7), "reduce_mean");
    shape_or_range(
        g.reduce_sum_backward(&dev(5, &[5]), &[2, 8], 1),
        "reduce_sum_backward",
    );
    shape_or_range(
        g.reduce_mean_backward(&dev(5, &[2]), &[2, 0], 9),
        "reduce_mean_backward",
    );
    shape_or_range(
        g.avg_pool2d_forward(&img, [0, 0], [0, 0]),
        "avg_pool2d_forward",
    );
    shape_or_range(
        g.avg_pool2d_forward(&img, [usize::MAX, 1], [1, usize::MAX]),
        "avg_pool2d_forward",
    );
    shape_or_range(
        g.avg_pool2d_backward(&img, &dev(6, &[2, 4, 3, 3]), [2, 2], [2, 2]),
        "avg_pool2d_backward",
    );
    let c3 = dev(7, &[3]);
    shape_or_range(
        g.batch_norm_forward(&img, &c3, &c, &c, &c, true, 0.1, 1e-5),
        "batch_norm_forward",
    );
    shape_or_range(
        g.batch_norm_forward(&img, &c, &c, &c, &c, true, 2.0, 0.0),
        "batch_norm_forward",
    );
    shape_or_range(
        g.batch_norm_forward(&x, &c, &c, &c, &c, false, 0.1, 1e-5),
        "batch_norm_forward",
    );
    shape_or_range(
        g.batch_norm_backward(&img, &c3, &c, &c, &img, true),
        "batch_norm_backward",
    );
}

#[test]
fn host_operands_to_vision_and_cnn_ops_are_refused_by_placement() {
    let g = gpu();
    let x = host(1, &[2, 8]);
    let img = host(2, &[2, 4, 4, 4]);
    let c = host(3, &[4]);
    placement(g.tanh_forward(&x), "tanh_forward");
    placement(g.reduce_mean(&x, 0), "reduce_mean");
    placement(
        g.avg_pool2d_forward(&img, [2, 2], [2, 2]),
        "avg_pool2d_forward",
    );
    placement(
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
