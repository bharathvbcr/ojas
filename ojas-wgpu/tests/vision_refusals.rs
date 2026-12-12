//! Vision and CNN ops (`tanh_*`, `reduce_sum*`, `reduce_mean*`, `avg_pool2d_*`,
//! `batch_norm_*`) and `linear_backward_weight` on `WgpuBackend`.

mod common;

use common::*;
use ojas_core::{BackendFloat, BackendModule, OjasError, Tensor};

fn dev(seed: u64, shape: &[usize]) -> Tensor {
    up(&host(seed, shape))
}

#[test]
fn every_vision_op_matches_cpu_on_wgpu() {
    let g = gpu();
    let c = cpu();
    let hx = host(1, &[2, 8]);
    let hcol = host(2, &[8]);
    let hrow = host(3, &[2]);
    let (x, col, row) = (up(&hx), up(&hcol), up(&hrow));

    let cy = c.tanh_forward(&hx).unwrap();
    let gy = g.tanh_forward(&x).unwrap();
    close("tanh_forward", &gy, &cy);
    close(
        "tanh_backward",
        &g.tanh_backward(&gy, &x).unwrap(),
        &c.tanh_backward(&cy, &hx).unwrap(),
    );
    close(
        "reduce_sum",
        &g.reduce_sum(&x, 1).unwrap(),
        &c.reduce_sum(&hx, 1).unwrap(),
    );
    close(
        "reduce_sum_backward",
        &g.reduce_sum_backward(&row, &[2, 8], 1).unwrap(),
        &c.reduce_sum_backward(&hrow, &[2, 8], 1).unwrap(),
    );
    close(
        "reduce_mean",
        &g.reduce_mean(&x, 0).unwrap(),
        &c.reduce_mean(&hx, 0).unwrap(),
    );
    close(
        "reduce_mean_backward",
        &g.reduce_mean_backward(&col, &[2, 8], 0).unwrap(),
        &c.reduce_mean_backward(&hcol, &[2, 8], 0).unwrap(),
    );
}

#[test]
fn linear_backward_weight_on_wgpu_is_the_full_paths_grad_weight_by_the_default() {
    let g = gpu();
    let x = dev(4, &[6, 16]);
    let w = dev(5, &[8, 16]);
    let gy = dev(6, &[6, 8]);
    let (_, full) = g
        .linear_backward(&x, &w, &gy)
        .expect("linear_backward on wgpu");
    let only = g
        .linear_backward_weight(&x, &w, &gy)
        .expect("the default composes");
    assert_eq!(only.shape(), [8, 16].as_slice());
    let bits_of = |t: &Tensor| -> Vec<u32> { down(t).iter().map(|v| v.to_bits()).collect() };
    assert_eq!(bits_of(&only), bits_of(&full));
}

#[test]
fn every_cnn_op_matches_cpu_on_wgpu() {
    let g = gpu();
    let c = cpu();
    let himg = host(11, &[2, 4, 4, 4]);
    let hpooled = host(12, &[2, 4, 2, 2]);
    let hw = host(13, &[4]);
    let hb = host(14, &[4]);
    let hrm = host(15, &[4]);
    let hrv = Tensor::from_f32(&[0.5, 1.0, 1.5, 2.0], &[4], host_budget()).unwrap();
    let (img, pooled, w, b, rm, rv) = (
        up(&himg),
        up(&hpooled),
        up(&hw),
        up(&hb),
        up(&hrm),
        up(&hrv),
    );

    close(
        "avg_pool2d_forward",
        &g.avg_pool2d_forward(&img, [2, 2], [2, 2]).unwrap(),
        &c.avg_pool2d_forward(&himg, [2, 2], [2, 2]).unwrap(),
    );
    close(
        "avg_pool2d_backward",
        &g.avg_pool2d_backward(&img, &pooled, [2, 2], [2, 2])
            .unwrap(),
        &c.avg_pool2d_backward(&himg, &hpooled, [2, 2], [2, 2])
            .unwrap(),
    );

    for training in [true, false] {
        let cbn = c
            .batch_norm_forward(&himg, &hw, &hb, &hrm, &hrv, training, 0.1, 1e-5)
            .unwrap();
        let gbn = g
            .batch_norm_forward(&img, &w, &b, &rm, &rv, training, 0.1, 1e-5)
            .unwrap();
        close("batch_norm_forward.out", &gbn.output, &cbn.output);
        close("batch_norm_forward.mean", &gbn.saved_mean, &cbn.saved_mean);
        close(
            "batch_norm_forward.invstd",
            &gbn.saved_invstd,
            &cbn.saved_invstd,
        );
        if training {
            let cr = cbn.running.as_ref().unwrap();
            let gr = gbn.running.as_ref().unwrap();
            close("batch_norm_forward.running_mean", &gr.mean, &cr.mean);
            close("batch_norm_forward.running_var", &gr.var, &cr.var);
        } else {
            assert!(gbn.running.is_none());
        }

        let hdy_bn = host(16, &[2, 4, 4, 4]);
        let dy_bn = up(&hdy_bn);
        let cg = c
            .batch_norm_backward(
                &himg,
                &hw,
                &cbn.saved_mean,
                &cbn.saved_invstd,
                &hdy_bn,
                training,
            )
            .unwrap();
        let gg = g
            .batch_norm_backward(
                &img,
                &w,
                &gbn.saved_mean,
                &gbn.saved_invstd,
                &dy_bn,
                training,
            )
            .unwrap();
        close("batch_norm_backward.input", &gg.input, &cg.input);
        close("batch_norm_backward.weight", &gg.weight, &cg.weight);
        close("batch_norm_backward.bias", &gg.bias, &cg.bias);
    }
}

/// The trait default validates under its own name before composing
/// `linear_backward`, so a malformed call is not reported as that op's.
#[test]
fn a_malformed_linear_backward_weight_is_refused_under_its_own_name_on_wgpu() {
    let g = gpu();
    let x = dev(21, &[6, 16]);
    let w = dev(22, &[8, 16]);
    // The gradient has the wrong number of columns.
    let bad_gy = dev(23, &[6, 9]);
    match g.linear_backward_weight(&x, &w, &bad_gy) {
        Err(OjasError::Shape { op, .. }) => assert_eq!(op, "linear_backward_weight"),
        other => panic!("expected Shape under linear_backward_weight, got {other:?}"),
    }
}
