//! `WgpuBackend` implements none of the vision-op remainder (card
//! ft-4f11ce5a): `tanh_forward`, `tanh_backward`, `reduce_sum`,
//! `reduce_mean` and their backwards are the trait's refusing default, each
//! naming its own op, with no CPU fallback. Every operand is well formed, so a
//! backend that answered one would return `Ok` and fail the assertion.
//!
//! `linear_backward_weight` is the exception the trait makes on purpose: its
//! default is `linear_backward` with the input gradient dropped, as
//! `linear_backward_input`'s is, so wgpu composes it and does not
//! refuse: a frozen leaf can feed a linear on any backend
//! (`ojas-model/src/image_mlp.rs`). The answer is the full path's weight
//! gradient bit for bit, which the second test pins.
//!
//! Like the rest of this crate's tests it opens a real adapter and fails,
//! never skips, when there is none.

mod common;

use common::*;
use ojas_core::{BackendFloat, BackendId, BackendModule, OjasError, Tensor};

fn dev(seed: u64, shape: &[usize]) -> Tensor {
    up(&host(seed, shape))
}

fn refusal<T>(label: &str, got: Result<T, OjasError>) -> (&'static str, String) {
    match got {
        Err(OjasError::Unsupported { op, detail }) => {
            assert_eq!(op, label, "refused under another op's name");
            (op, detail)
        }
        Err(other) => panic!("{label}: expected Unsupported, got {other:?}"),
        Ok(_) => panic!("{label}: WgpuBackend answered a vision op the docs list as Unsupported"),
    }
}

#[test]
fn every_new_vision_op_is_the_refusing_default_on_wgpu() {
    let g = gpu();
    let x = dev(1, &[2, 8]);
    let col = dev(2, &[8]);
    let seen = [
        refusal("tanh_forward", g.tanh_forward(&x).map(drop)),
        refusal("tanh_backward", g.tanh_backward(&x, &x).map(drop)),
        refusal(
            "reduce_sum_backward",
            g.reduce_sum_backward(&dev(3, &[2]), &[2, 8], 1).map(drop),
        ),
        refusal("reduce_mean", g.reduce_mean(&x, 0).map(drop)),
        refusal(
            "reduce_mean_backward",
            g.reduce_mean_backward(&col, &[2, 8], 0).map(drop),
        ),
    ];
    // `reduce_sum` is implemented on WgpuBackend for shared WY GDN.
    assert_eq!(
        g.reduce_sum(&x, 1).expect("reduce_sum on wgpu").shape(),
        &[2]
    );
    for (op, detail) in seen {
        assert!(
            detail.contains(&format!("{:?}", BackendId::Wgpu)) && detail.contains(op),
            "{op}: detail {detail:?} is not the default's refusal"
        );
    }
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

/// The CNN remainder (card ft-96023b34): average pooling and BatchNorm2d are
/// the trait's refusing defaults on wgpu too, each naming its own op, with no
/// CPU fallback (and so no hidden host sync on a device tensor).
#[test]
fn every_cnn_op_is_the_refusing_default_on_wgpu() {
    let g = gpu();
    let img = dev(11, &[2, 4, 4, 4]);
    let pooled = dev(12, &[2, 4, 2, 2]);
    let c = dev(13, &[4]);
    let seen = [
        refusal(
            "avg_pool2d_forward",
            g.avg_pool2d_forward(&img, [2, 2], [2, 2]).map(drop),
        ),
        refusal(
            "avg_pool2d_backward",
            g.avg_pool2d_backward(&img, &pooled, [2, 2], [2, 2])
                .map(drop),
        ),
        refusal(
            "batch_norm_forward",
            g.batch_norm_forward(&img, &c, &c, &c, &c, true, 0.1, 1e-5)
                .map(drop),
        ),
        refusal(
            "batch_norm_backward",
            g.batch_norm_backward(&img, &c, &c, &c, &img, true)
                .map(drop),
        ),
    ];
    for (op, detail) in seen {
        assert!(
            detail.contains(&format!("{:?}", BackendId::Wgpu)) && detail.contains(op),
            "{op}: detail {detail:?} is not the default's refusal"
        );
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
