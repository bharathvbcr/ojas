//! `WgpuBackend` implements none of the SAM and encoder ops in
//! `SAM_AUTOCAST_POLICY`: each is the trait's refusing default, and
//! `docs/op-coverage.md` says "Unsupported" in the wgpu column for every one.
//! This pins that, so a device that starts answering one of them (or a wrong
//! answer taking the place of the refusal) is a test failure and not a doc
//! drift. Every operand is well formed, so a backend that implemented the op
//! would return `Ok` and fail the assertion; a refusal for a malformed
//! argument cannot pass for the default.
//!
//! Like the rest of this crate's tests it opens a real adapter and fails,
//! never skips, when there is none.

mod common;

use common::*;
use ojas_core::{
    AttentionOpts, BackendFloat, BackendId, BackendModule, Conv2dParams, ConvTranspose2dParams,
    DType, OjasError, Tensor, SAM_AUTOCAST_POLICY,
};

/// A device tensor of `shape` filled from `seed`.
fn dev(seed: u64, shape: &[usize]) -> Tensor {
    up(&host(seed, shape))
}

/// The refusal an op gave, as `(op, detail)`; any other outcome is a failure
/// naming `label`.
fn refusal<T>(label: &str, got: Result<T, OjasError>) -> (&'static str, String) {
    match got {
        Err(OjasError::Unsupported { op, detail }) => {
            assert_eq!(op, label, "refused under another op's name");
            (op, detail)
        }
        Err(other) => panic!("{label}: expected Unsupported, got {other:?}"),
        Ok(_) => panic!("{label}: WgpuBackend answered an op the docs list as Unsupported"),
    }
}

#[test]
fn every_sam_op_is_the_refusing_default_on_wgpu() {
    let g = gpu();
    let x = dev(1, &[2, 8]);
    let img = dev(2, &[1, 4, 4, 4]);
    let w4 = dev(3, &[4]);
    let b4 = dev(4, &[4]);
    let w8 = dev(5, &[8]);
    let b8 = dev(6, &[8]);
    let q = dev(7, &[1, 2, 4, 8]);
    let o = dev(8, &[1, 2, 4, 8]);
    let lse = dev(9, &[1, 2, 4]);
    let tab = dev(10, &[4, 4]);
    let rope_x = dev(11, &[1, 4, 2, 8]);
    let pos_vals: Vec<f32> = data(50, 16).into_iter().map(|v| v.abs() + 0.5).collect();
    let x_pos = up(&Tensor::from_f32(&pos_vals, &[2, 8], host_budget()).unwrap());
    let opts = AttentionOpts::default();

    let mut seen: Vec<(&'static str, String)> = vec![
        refusal(
            "attention_forward",
            g.attention_forward(&q, &q, &q, opts).map(drop),
        ),
        refusal(
            "attention_forward_saving",
            g.attention_forward_saving(&q, &q, &q, opts).map(drop),
        ),
        refusal(
            "attention_backward",
            g.attention_backward(&q, &q, &q, &o, &lse, &o, opts, false)
                .map(drop),
        ),
        refusal(
            "linear_bias_forward",
            g.linear_bias_forward(&dev(12, &[3, 4]), &dev(13, &[5, 4]), &dev(14, &[5]))
                .map(drop),
        ),
        refusal(
            "conv2d_forward",
            g.conv2d_forward(
                &dev(15, &[1, 2, 6, 6]),
                &dev(16, &[4, 2, 3, 3]),
                None,
                Conv2dParams::new(),
            )
            .map(drop),
        ),
        refusal(
            "conv_transpose2d_forward",
            g.conv_transpose2d_forward(
                &dev(17, &[1, 2, 3, 3]),
                &dev(18, &[2, 4, 2, 2]),
                None,
                ConvTranspose2dParams::new(),
            )
            .map(drop),
        ),
        refusal(
            "conv2d_backward",
            g.conv2d_backward(
                &dev(21, &[1, 2, 6, 6]),
                &dev(22, &[4, 2, 3, 3]),
                None,
                &dev(23, &[1, 4, 4, 4]),
                Conv2dParams::new(),
            )
            .map(drop),
        ),
        refusal(
            "conv_transpose2d_backward",
            g.conv_transpose2d_backward(
                &dev(24, &[1, 2, 3, 3]),
                &dev(25, &[2, 4, 2, 2]),
                None,
                &dev(26, &[1, 4, 4, 4]),
                ConvTranspose2dParams::new(),
            )
            .map(drop),
        ),
        refusal(
            "max_pool2d_backward",
            g.max_pool2d_backward(&img, &dev(27, &[1, 4, 2, 2]), [2, 2], [2, 2])
                .map(drop),
        ),
        refusal(
            "linear_bias_backward",
            g.linear_bias_backward(
                &dev(28, &[3, 4]),
                &dev(29, &[5, 4]),
                &dev(30, &[5]),
                &dev(31, &[3, 5]),
            )
            .map(drop),
        ),
        refusal(
            "layer_norm_backward",
            g.layer_norm_backward(&x, &w8, &b8, &x, 1e-5).map(drop),
        ),
        refusal(
            "channel_layer_norm_backward",
            g.channel_layer_norm_backward(&img, &w4, &b4, &img, 1e-5)
                .map(drop),
        ),
        refusal("gelu_erf_backward", g.gelu_erf_backward(&x, &x).map(drop)),
        refusal(
            "broadcast_add_backward",
            g.broadcast_add_backward(&x, &w8, &x).map(drop),
        ),
        refusal(
            "broadcast_mul_backward",
            g.broadcast_mul_backward(&x, &w8, &x).map(drop),
        ),
        refusal("softmax_backward", g.softmax_backward(&x, &x).map(drop)),
        refusal("gelu_erf_forward", g.gelu_erf_forward(&x).map(drop)),
        refusal("relu_forward", g.relu_forward(&x).map(drop)),
        refusal("scale_forward", g.scale_forward(&x, 2.0).map(drop)),
        refusal(
            "broadcast_add_forward",
            g.broadcast_add_forward(&x, &w8).map(drop),
        ),
        refusal(
            "broadcast_mul_forward",
            g.broadcast_mul_forward(&x, &w8).map(drop),
        ),
        refusal(
            "max_pool2d_forward",
            g.max_pool2d_forward(&img, [2, 2], [2, 2]).map(drop),
        ),
        refusal(
            "avg_pool2d_forward",
            g.avg_pool2d_forward(&img, [2, 2], [2, 2]).map(drop),
        ),
        refusal(
            "avg_pool2d_backward",
            g.avg_pool2d_backward(&img, &dev(40, &[1, 4, 2, 2]), [2, 2], [2, 2])
                .map(drop),
        ),
        refusal(
            "batch_norm_forward",
            g.batch_norm_forward(&img, &w4, &b4, &w4, &w4, true, 0.1, 1e-5)
                .map(drop),
        ),
        refusal(
            "batch_norm_backward",
            g.batch_norm_backward(&img, &w4, &w4, &w4, &img, true)
                .map(drop),
        ),
        refusal(
            "interpolate_bilinear_forward",
            g.interpolate_bilinear_forward(&img, [8, 8], false)
                .map(drop),
        ),
        refusal(
            "rope_interleaved_forward",
            g.rope_interleaved_forward(&rope_x, &tab, &tab).map(drop),
        ),
        refusal(
            "rope_interleaved_backward",
            g.rope_interleaved_backward(&rope_x, &tab, &tab).map(drop),
        ),
        refusal(
            "layer_norm_forward",
            g.layer_norm_forward(&x, &w8, &b8, 1e-5).map(drop),
        ),
        refusal(
            "channel_layer_norm_forward",
            g.channel_layer_norm_forward(&img, &w4, &b4, 1e-5).map(drop),
        ),
        refusal(
            "group_norm_forward",
            g.group_norm_forward(&img, &w4, &b4, 2, 1e-5).map(drop),
        ),
        refusal("softmax_forward", g.softmax_forward(&x).map(drop)),
        refusal(
            "group_norm_backward",
            g.group_norm_backward(&img, &w4, &b4, &img, 2, 1e-5)
                .map(drop),
        ),
        refusal("gelu_tanh_forward", g.gelu_tanh_forward(&x).map(drop)),
        refusal("gelu_tanh_backward", g.gelu_tanh_backward(&x, &x).map(drop)),
        refusal(
            "interpolate_bilinear_backward",
            g.interpolate_bilinear_backward(&img, &dev(32, &[1, 4, 8, 8]), false)
                .map(drop),
        ),
        refusal(
            "seq_mean_forward",
            g.seq_mean_forward(&dev(33, &[2, 3, 8]), &up(&host_u32(&[3, 2], &[2])))
                .map(drop),
        ),
        refusal(
            "seq_mean_backward",
            g.seq_mean_backward(
                &dev(34, &[2, 3, 8]),
                &up(&host_u32(&[3, 2], &[2])),
                &dev(35, &[2, 8]),
            )
            .map(drop),
        ),
        refusal(
            "l2_normalize_forward",
            g.l2_normalize_forward(&x, 1e-12).map(drop),
        ),
        refusal(
            "l2_normalize_backward",
            g.l2_normalize_backward(&x, &dev(36, &[2, 8]), 1e-12)
                .map(drop),
        ),
        refusal("concat", g.concat(&[&x, &x], 0).map(drop)),
        refusal("slice", g.slice(&x, 0, 0, 1).map(drop)),
        refusal(
            "slice_backward",
            g.slice_backward(&dev(34, &[1, 8]), &[2, 8], 0, 0).map(drop),
        ),
        refusal("relu_backward", g.relu_backward(&x, &x).map(drop)),
        refusal("tanh_forward", g.tanh_forward(&x).map(drop)),
        refusal("tanh_backward", g.tanh_backward(&x, &x).map(drop)),
        refusal("reduce_sum", g.reduce_sum(&x, 1).map(drop)),
        refusal(
            "reduce_sum_backward",
            g.reduce_sum_backward(&dev(37, &[2]), &[2, 8], 1).map(drop),
        ),
        refusal("reduce_mean", g.reduce_mean(&x, 0).map(drop)),
        refusal(
            "reduce_mean_backward",
            g.reduce_mean_backward(&w8, &[2, 8], 0).map(drop),
        ),
        refusal("fill", g.fill(&[2, 2], DType::F32, 1.0).map(drop)),
        refusal("sub_forward", g.sub_forward(&x, &x).map(drop)),
        refusal("sub_backward", g.sub_backward(&x, &x, &x).map(drop)),
        refusal("div_forward", g.div_forward(&x, &x_pos).map(drop)),
        refusal("div_backward", g.div_backward(&x, &x_pos, &x).map(drop)),
        refusal("pow_forward", g.pow_forward(&x_pos, 1.7).map(drop)),
        refusal("pow_backward", g.pow_backward(&x_pos, &x, 1.7).map(drop)),
        refusal("sqrt_forward", g.sqrt_forward(&x_pos).map(drop)),
        refusal("sqrt_backward", g.sqrt_backward(&x_pos, &x).map(drop)),
        refusal("exp_forward", g.exp_forward(&x).map(drop)),
        refusal("exp_backward", g.exp_backward(&x_pos, &x).map(drop)),
        refusal("log_forward", g.log_forward(&x_pos).map(drop)),
        refusal("log_backward", g.log_backward(&x_pos, &x).map(drop)),
        refusal("dropout_forward", g.dropout_forward(&x, 0.25, 7).map(drop)),
        refusal(
            "dropout_backward",
            g.dropout_backward(&x, 0.25, 7).map(drop),
        ),
        refusal("mse_loss_forward", g.mse_loss_forward(&x, &x).map(drop)),
        refusal("mse_loss_backward", g.mse_loss_backward(&x, &x).map(drop)),
        refusal("l1_loss_forward", g.l1_loss_forward(&x, &x).map(drop)),
        refusal("l1_loss_backward", g.l1_loss_backward(&x, &x).map(drop)),
        refusal(
            "huber_loss_forward",
            g.huber_loss_forward(&x, &x, 1.0).map(drop),
        ),
        refusal(
            "huber_loss_backward",
            g.huber_loss_backward(&x, &x, 1.0).map(drop),
        ),
    ];

    // The list above is the policy's list: a SAM op added to the policy
    // without a case here fails this assertion.
    let mut want: Vec<&str> = SAM_AUTOCAST_POLICY.iter().map(|(name, _)| *name).collect();
    let mut got: Vec<&str> = seen.iter().map(|(op, _)| *op).collect();
    want.sort_unstable();
    got.sort_unstable();
    assert_eq!(got, want, "the refusals cover exactly SAM_AUTOCAST_POLICY");

    // Each refusal is the default's, under the op's own name, from this
    // backend.
    for (op, detail) in seen.drain(..) {
        assert!(
            detail.contains(&format!("{:?}", BackendId::Wgpu)) && detail.contains(op),
            "{op}: detail {detail:?} is not the default's refusal"
        );
    }

    // Control: the harness distinguishes an implemented op from a refusal.
    let y = g
        .linear_forward(&dev(19, &[3, 4]), &dev(20, &[5, 4]))
        .expect("linear_forward is implemented on wgpu");
    assert_eq!(y.shape(), &[3, 5]);
}

/// EmbeddingGemma 2's per-head Q/K/V RMSNorm is classified outside
/// `SAM_AUTOCAST_POLICY` (it is `OUTSIDE_THE_SAM_SET` in
/// `ojas-cpu/tests/autocast_sam_policy.rs`), so the exact-match assertion
/// above cannot carry it. It is still the refusing default here, with and
/// without the optional Q/K weights, and this pins that: a wgpu device that
/// starts answering it, or answers it under another op's name, fails here.
/// Its gradient is `Tape::rms_qkv_norm`'s three `rms_norm` records, so there
/// is no `rms_qkv_norm_backward` to pin.
#[test]
fn the_per_head_qkv_rms_norm_is_the_refusing_default_on_wgpu() {
    let g = gpu();
    let q = dev(40, &[1, 2, 3, 8]);
    let kv = dev(41, &[1, 1, 3, 8]);
    let w = dev(42, &[8]);
    for weights in [false, true] {
        let (qw, kw) = if weights {
            (Some(&w), Some(&w))
        } else {
            (None, None)
        };
        refusal(
            "rms_qkv_norm_forward",
            g.rms_qkv_norm_forward(&q, &kv, &kv, qw, kw, 1e-6).map(drop),
        );
    }
}

/// `dequant_affine_bf16` is not a wgpu op: well-formed operands get the trait's refusing default
/// under the method's own name, and `docs/op-coverage.md` says so in the wgpu column.
#[test]
fn dequant_affine_bf16_is_the_refusing_default_on_wgpu() {
    let g = gpu();
    let b = ojas_core::Budget::new(1 << 20);
    let packed = Tensor::from_u32(&[0; 16], &[1, 16], &b).unwrap();
    let params = Tensor::from_bf16_bits(&[0x3F80], &[1, 1], &b).unwrap();
    let (op, detail) = refusal(
        "dequant_affine_bf16",
        g.dequant_affine_bf16(&packed, &params, &params, ojas_core::AffineSpec::q8()),
    );
    assert_eq!(op, "dequant_affine_bf16");
    assert!(detail.contains("Wgpu"), "{detail}");
}
