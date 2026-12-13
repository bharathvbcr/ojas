//! Cross-backend `OjasError::NonFinite` parity for masked, strided, and
//! partial-read SAM ops, plus upload-time `known_finite` tracking and
//! zero-dispatch verification on clean uploaded `F32` tensors.

mod common;

use common::*;
use ojas_core::{
    AttentionOpts, BackendCore, BackendFloat, BackendModule, Conv2dParams, ConvTranspose2dParams,
    OjasError, Tensor,
};
use ojas_wgpu::WgpuBackend;

const BAD: [(&str, f32); 3] = [
    ("NaN", f32::NAN),
    ("+inf", f32::INFINITY),
    ("-inf", f32::NEG_INFINITY),
];

fn host_with_bad(seed: u64, shape: &[usize], idx: usize, val: f32) -> Tensor {
    let n: usize = shape.iter().product();
    let mut v = data(seed, n);
    v[idx] = val;
    Tensor::from_f32(&v, shape, host_budget()).unwrap()
}

fn assert_nonfinite(res: Result<(), OjasError>, want_op: &str, ctx: &str) {
    match res {
        Err(OjasError::NonFinite { op }) => {
            assert_eq!(op, want_op, "{ctx}: wrong op name");
        }
        other => panic!("{ctx}: expected NonFinite({want_op}), got {other:?}"),
    }
}

fn assert_cpu_nonfinite<T: std::fmt::Debug>(res: Result<T, OjasError>, want_op: &str, ctx: &str) {
    match res {
        Err(OjasError::NonFinite { op }) => {
            assert_eq!(op, want_op, "{ctx}: wrong CPU op name");
        }
        other => panic!("{ctx}: expected CPU NonFinite({want_op}), got {other:?}"),
    }
}

fn up_on(g: &WgpuBackend, t: &Tensor) -> Tensor {
    g.upload(t).unwrap()
}

#[test]
fn masked_attention_forward_and_backward_reject_nonfinite() {
    let g = fresh();
    let c = cpu();

    let shape = [1, 2, 4, 8];
    let bias_shape = [1, 2, 4, 4];
    let lse_shape = [1, 2, 4];
    let zero_lens_h = host_u32(&[0], &[1]);
    let zero_lens_d = up_on(&g, &zero_lens_h);

    let q_ok_h = host(10, &shape);
    let k_ok_h = host(11, &shape);
    let v_ok_h = host(12, &shape);
    let b_ok_h = host(13, &bias_shape);
    let o_ok_h = host(14, &shape);
    let lse_ok_h = host(15, &lse_shape);
    let do_ok_h = host(16, &shape);

    let q_ok_d = up_on(&g, &q_ok_h);
    let k_ok_d = up_on(&g, &k_ok_h);
    let v_ok_d = up_on(&g, &v_ok_h);
    let b_ok_d = up_on(&g, &b_ok_h);
    let o_ok_d = up_on(&g, &o_ok_h);
    let lse_ok_d = up_on(&g, &lse_ok_h);
    let do_ok_d = up_on(&g, &do_ok_h);

    for (label, bad) in BAD {
        // Poison the last element of each tensor while key_lens = [0] masks all keys.
        let q_bad_h = host_with_bad(10, &shape, 63, bad);
        let k_bad_h = host_with_bad(11, &shape, 63, bad);
        let v_bad_h = host_with_bad(12, &shape, 63, bad);
        let b_bad_h = host_with_bad(13, &bias_shape, 31, bad);
        let o_bad_h = host_with_bad(14, &shape, 63, bad);
        let lse_bad_h = host_with_bad(15, &lse_shape, 7, bad);
        let do_bad_h = host_with_bad(16, &shape, 63, bad);

        let q_bad_d = up_on(&g, &q_bad_h);
        let k_bad_d = up_on(&g, &k_bad_h);
        let v_bad_d = up_on(&g, &v_bad_h);
        let b_bad_d = up_on(&g, &b_bad_h);
        let o_bad_d = up_on(&g, &o_bad_h);
        let lse_bad_d = up_on(&g, &lse_bad_h);
        let do_bad_d = up_on(&g, &do_bad_h);

        // attention_forward & attention_forward_saving: poison each of q, k, v, bias
        let fwd_cases = [
            (
                "q",
                (&q_bad_h, &k_ok_h, &v_ok_h, &b_ok_h),
                (&q_bad_d, &k_ok_d, &v_ok_d, &b_ok_d),
            ),
            (
                "k",
                (&q_ok_h, &k_bad_h, &v_ok_h, &b_ok_h),
                (&q_ok_d, &k_bad_d, &v_ok_d, &b_ok_d),
            ),
            (
                "v",
                (&q_ok_h, &k_ok_h, &v_bad_h, &b_ok_h),
                (&q_ok_d, &k_ok_d, &v_bad_d, &b_ok_d),
            ),
            (
                "bias",
                (&q_ok_h, &k_ok_h, &v_ok_h, &b_bad_h),
                (&q_ok_d, &k_ok_d, &v_ok_d, &b_bad_d),
            ),
        ];

        for (which, (qh, kh, vh, bh), (qd, kd, vd, bd)) in fwd_cases {
            let opts_h = AttentionOpts {
                bias: Some(bh),
                key_lens: Some(&zero_lens_h),
                ..AttentionOpts::default()
            };
            let opts_d = AttentionOpts {
                bias: Some(bd),
                key_lens: Some(&zero_lens_d),
                ..AttentionOpts::default()
            };
            let tag = format!("attn_fwd {which} {label}");
            assert_cpu_nonfinite(
                c.attention_forward(qh, kh, vh, opts_h),
                "attention_forward",
                &tag,
            );
            let _ = g.attention_forward(qd, kd, vd, opts_d).unwrap();
            assert_nonfinite(g.sync(), "attention_forward", &tag);

            let tag_s = format!("attn_fwd_saving {which} {label}");
            assert_cpu_nonfinite(
                c.attention_forward_saving(qh, kh, vh, opts_h),
                "attention_forward_saving",
                &tag_s,
            );
            let _ = g.attention_forward_saving(qd, kd, vd, opts_d).unwrap();
            assert_nonfinite(g.sync(), "attention_forward_saving", &tag_s);
        }

        // attention_backward: poison each of q, k, v, output, lse, grad_output, bias
        let bwd_cases = [
            (
                "q",
                (
                    &q_bad_h, &k_ok_h, &v_ok_h, &o_ok_h, &lse_ok_h, &do_ok_h, &b_ok_h,
                ),
                (
                    &q_bad_d, &k_ok_d, &v_ok_d, &o_ok_d, &lse_ok_d, &do_ok_d, &b_ok_d,
                ),
            ),
            (
                "k",
                (
                    &q_ok_h, &k_bad_h, &v_ok_h, &o_ok_h, &lse_ok_h, &do_ok_h, &b_ok_h,
                ),
                (
                    &q_ok_d, &k_bad_d, &v_ok_d, &o_ok_d, &lse_ok_d, &do_ok_d, &b_ok_d,
                ),
            ),
            (
                "v",
                (
                    &q_ok_h, &k_ok_h, &v_bad_h, &o_ok_h, &lse_ok_h, &do_ok_h, &b_ok_h,
                ),
                (
                    &q_ok_d, &k_ok_d, &v_bad_d, &o_ok_d, &lse_ok_d, &do_ok_d, &b_ok_d,
                ),
            ),
            (
                "output",
                (
                    &q_ok_h, &k_ok_h, &v_ok_h, &o_bad_h, &lse_ok_h, &do_ok_h, &b_ok_h,
                ),
                (
                    &q_ok_d, &k_ok_d, &v_ok_d, &o_bad_d, &lse_ok_d, &do_ok_d, &b_ok_d,
                ),
            ),
            (
                "lse",
                (
                    &q_ok_h, &k_ok_h, &v_ok_h, &o_ok_h, &lse_bad_h, &do_ok_h, &b_ok_h,
                ),
                (
                    &q_ok_d, &k_ok_d, &v_ok_d, &o_ok_d, &lse_bad_d, &do_ok_d, &b_ok_d,
                ),
            ),
            (
                "grad_output",
                (
                    &q_ok_h, &k_ok_h, &v_ok_h, &o_ok_h, &lse_ok_h, &do_bad_h, &b_ok_h,
                ),
                (
                    &q_ok_d, &k_ok_d, &v_ok_d, &o_ok_d, &lse_ok_d, &do_bad_d, &b_ok_d,
                ),
            ),
            (
                "bias",
                (
                    &q_ok_h, &k_ok_h, &v_ok_h, &o_ok_h, &lse_ok_h, &do_ok_h, &b_bad_h,
                ),
                (
                    &q_ok_d, &k_ok_d, &v_ok_d, &o_ok_d, &lse_ok_d, &do_ok_d, &b_bad_d,
                ),
            ),
        ];

        for (which, (qh, kh, vh, oh, lh, doh, bh), (qd, kd, vd, od, ld, dod, bd)) in bwd_cases {
            let opts_h = AttentionOpts {
                bias: Some(bh),
                key_lens: Some(&zero_lens_h),
                ..AttentionOpts::default()
            };
            let opts_d = AttentionOpts {
                bias: Some(bd),
                key_lens: Some(&zero_lens_d),
                ..AttentionOpts::default()
            };
            let tag = format!("attn_bwd {which} {label}");
            assert_cpu_nonfinite(
                c.attention_backward(qh, kh, vh, oh, lh, doh, opts_h, true),
                "attention_backward",
                &tag,
            );
            let _ = g
                .attention_backward(qd, kd, vd, od, ld, dod, opts_d, true)
                .unwrap();
            assert_nonfinite(g.sync(), "attention_backward", &tag);
        }
    }
}

#[test]
fn seq_mean_and_slice_reject_unvisited_nonfinite_and_preserve_bwd_exception() {
    let g = fresh();
    let c = cpu();

    for (label, bad) in BAD {
        // seq_mean_forward: x shape [2, 4, 3], key_lens = [0, 1].
        // Batch 0 reads nothing; batch 1 reads only t=0 (indices 12..15).
        // Index 23 is at b=1, t=3, d=2 (unvisited).
        let x_bad_h = host_with_bad(20, &[2, 4, 3], 23, bad);
        let lens_h = host_u32(&[0, 1], &[2]);
        let x_bad_d = up_on(&g, &x_bad_h);
        let lens_d = up_on(&g, &lens_h);

        let tag = format!("seq_mean_forward {label}");
        assert_cpu_nonfinite(
            c.seq_mean_forward(&x_bad_h, &lens_h),
            "seq_mean_forward",
            &tag,
        );
        let _ = g.seq_mean_forward(&x_bad_d, &lens_d).unwrap();
        assert_nonfinite(g.sync(), "seq_mean_forward", &tag);

        // seq_mean_backward: CPU exception — x is NOT scanned, only grad_output is.
        let grad_ok_h = host(21, &[2, 3]);
        let grad_ok_d = up_on(&g, &grad_ok_h);
        let want = c.seq_mean_backward(&x_bad_h, &lens_h, &grad_ok_h).unwrap();
        let got = g.seq_mean_backward(&x_bad_d, &lens_d, &grad_ok_d).unwrap();
        g.sync().unwrap();
        close_vec(
            &format!("seq_mean_backward exception {label}"),
            &g.download(&got).unwrap().to_f32_vec().unwrap(),
            &want.to_f32_vec().unwrap(),
        );

        // slice: x shape [2, 6], slice axis 1 start 0 len 2 -> indices 2..6 and 8..12 unread.
        let s_bad_h = host_with_bad(22, &[2, 6], 11, bad);
        let s_bad_d = up_on(&g, &s_bad_h);
        let stag = format!("slice {label}");
        assert_cpu_nonfinite(c.slice(&s_bad_h, 1, 0, 2), "slice", &stag);
        let _ = g.slice(&s_bad_d, 1, 0, 2).unwrap();
        assert_nonfinite(g.sync(), "slice", &stag);
    }
}

#[test]
fn strided_spatial_and_bilinear_ops_reject_unvisited_nonfinite_and_preserve_avg_pool_bwd_exception()
{
    let g = fresh();
    let c = cpu();

    for (label, bad) in BAD {
        // Input [1, 2, 5, 5], stride 2, kernel 1 -> odd rows/cols (e.g. (1, 1) -> idx 6) are unvisited.
        let x_bad_h = host_with_bad(30, &[1, 2, 5, 5], 6, bad);
        let x_bad_d = up_on(&g, &x_bad_h);

        // 1. Standard conv2d_forward / conv2d_backward (groups = 1, 1x1 kernel, stride 2)
        let w_std_h = host(31, &[2, 2, 1, 1]);
        let b_std_h = host(32, &[2]);
        let dy_std_h = host(33, &[1, 2, 3, 3]);
        let w_std_d = up_on(&g, &w_std_h);
        let b_std_d = up_on(&g, &b_std_h);
        let dy_std_d = up_on(&g, &dy_std_h);
        let params_std = Conv2dParams {
            stride: [2, 2],
            padding: [0, 0],
            dilation: [1, 1],
            groups: 1,
        };

        let tag = format!("conv2d_forward std {label}");
        assert_cpu_nonfinite(
            c.conv2d_forward(&x_bad_h, &w_std_h, Some(&b_std_h), params_std),
            "conv2d_forward",
            &tag,
        );
        let _ = g
            .conv2d_forward(&x_bad_d, &w_std_d, Some(&b_std_d), params_std)
            .unwrap();
        assert_nonfinite(g.sync(), "conv2d_forward", &tag);

        let tag = format!("conv2d_backward std {label}");
        assert_cpu_nonfinite(
            c.conv2d_backward(&x_bad_h, &w_std_h, Some(&b_std_h), &dy_std_h, params_std),
            "conv2d_backward",
            &tag,
        );
        let _ = g
            .conv2d_backward(&x_bad_d, &w_std_d, Some(&b_std_d), &dy_std_d, params_std)
            .unwrap();
        assert_nonfinite(g.sync(), "conv2d_backward", &tag);

        // 2. Depthwise conv2d_forward / conv2d_backward (groups = 2, 1x1 kernel, stride 2)
        let w_dw_h = host(34, &[2, 1, 1, 1]);
        let w_dw_d = up_on(&g, &w_dw_h);
        let params_dw = Conv2dParams {
            stride: [2, 2],
            padding: [0, 0],
            dilation: [1, 1],
            groups: 2,
        };

        let tag = format!("conv2d_forward dw {label}");
        assert_cpu_nonfinite(
            c.conv2d_forward(&x_bad_h, &w_dw_h, Some(&b_std_h), params_dw),
            "conv2d_forward",
            &tag,
        );
        let _ = g
            .conv2d_forward(&x_bad_d, &w_dw_d, Some(&b_std_d), params_dw)
            .unwrap();
        assert_nonfinite(g.sync(), "conv2d_forward", &tag);

        let tag = format!("conv2d_backward dw {label}");
        assert_cpu_nonfinite(
            c.conv2d_backward(&x_bad_h, &w_dw_h, Some(&b_std_h), &dy_std_h, params_dw),
            "conv2d_backward",
            &tag,
        );
        let _ = g
            .conv2d_backward(&x_bad_d, &w_dw_d, Some(&b_std_d), &dy_std_d, params_dw)
            .unwrap();
        assert_nonfinite(g.sync(), "conv2d_backward", &tag);

        // 2b. Depthwise conv2d with padding > 0 and H < Kh: weight[0] at ky=0 is never visited.
        let x_tiny_h = host(35, &[1, 2, 1, 1]);
        let w_pad_bad_h = host_with_bad(36, &[2, 1, 3, 3], 0, bad);
        let x_tiny_d = up_on(&g, &x_tiny_h);
        let w_pad_bad_d = up_on(&g, &w_pad_bad_h);
        let params_dw_pad = Conv2dParams {
            stride: [1, 1],
            padding: [1, 1],
            dilation: [1, 1],
            groups: 2,
        };
        let tag = format!("conv2d_forward dw padded weight {label}");
        assert_cpu_nonfinite(
            c.conv2d_forward(&x_tiny_h, &w_pad_bad_h, None, params_dw_pad),
            "conv2d_forward",
            &tag,
        );
        let _ = g
            .conv2d_forward(&x_tiny_d, &w_pad_bad_d, None, params_dw_pad)
            .unwrap();
        assert_nonfinite(g.sync(), "conv2d_forward", &tag);

        // 3. conv_transpose2d_backward: stride 2, kernel 1 -> output is [1, 2, 5, 5] for input [1, 2, 3, 3];
        // odd pixels of grad_output (idx 6) are unvisited by im2col.
        let x_ct_h = host(37, &[1, 2, 3, 3]);
        let w_ct_h = host(38, &[2, 2, 1, 1]);
        let dy_ct_bad_h = host_with_bad(39, &[1, 2, 5, 5], 6, bad);
        let x_ct_d = up_on(&g, &x_ct_h);
        let w_ct_d = up_on(&g, &w_ct_h);
        let dy_ct_bad_d = up_on(&g, &dy_ct_bad_h);
        let params_ct = ConvTranspose2dParams {
            stride: [2, 2],
            padding: [0, 0],
            output_padding: [0, 0],
        };
        let tag = format!("conv_transpose2d_backward {label}");
        assert_cpu_nonfinite(
            c.conv_transpose2d_backward(&x_ct_h, &w_ct_h, Some(&b_std_h), &dy_ct_bad_h, params_ct),
            "conv_transpose2d_backward",
            &tag,
        );
        let _ = g
            .conv_transpose2d_backward(&x_ct_d, &w_ct_d, Some(&b_std_d), &dy_ct_bad_d, params_ct)
            .unwrap();
        assert_nonfinite(g.sync(), "conv_transpose2d_backward", &tag);

        // 4. max_pool2d_forward / max_pool2d_backward: kernel [2, 2], stride [2, 2] on 5x5 -> last row/col (idx 24) unvisited.
        let x_pool_bad_h = host_with_bad(40, &[1, 2, 5, 5], 24, bad);
        let x_pool_bad_d = up_on(&g, &x_pool_bad_h);
        let dy_pool_h = host(41, &[1, 2, 2, 2]);
        let dy_pool_d = up_on(&g, &dy_pool_h);

        let tag = format!("max_pool2d_forward {label}");
        assert_cpu_nonfinite(
            c.max_pool2d_forward(&x_pool_bad_h, [2, 2], [2, 2]),
            "max_pool2d_forward",
            &tag,
        );
        let _ = g.max_pool2d_forward(&x_pool_bad_d, [2, 2], [2, 2]).unwrap();
        assert_nonfinite(g.sync(), "max_pool2d_forward", &tag);

        let tag = format!("max_pool2d_backward {label}");
        assert_cpu_nonfinite(
            c.max_pool2d_backward(&x_pool_bad_h, &dy_pool_h, [2, 2], [2, 2]),
            "max_pool2d_backward",
            &tag,
        );
        let _ = g
            .max_pool2d_backward(&x_pool_bad_d, &dy_pool_d, [2, 2], [2, 2])
            .unwrap();
        assert_nonfinite(g.sync(), "max_pool2d_backward", &tag);

        // 5. avg_pool2d_forward rejects unvisited non-finite; avg_pool2d_backward preserves CPU exception.
        let tag = format!("avg_pool2d_forward {label}");
        assert_cpu_nonfinite(
            c.avg_pool2d_forward(&x_pool_bad_h, [2, 2], [2, 2]),
            "avg_pool2d_forward",
            &tag,
        );
        let _ = g.avg_pool2d_forward(&x_pool_bad_d, [2, 2], [2, 2]).unwrap();
        assert_nonfinite(g.sync(), "avg_pool2d_forward", &tag);

        let want_avg_bwd = c
            .avg_pool2d_backward(&x_pool_bad_h, &dy_pool_h, [2, 2], [2, 2])
            .unwrap();
        let got_avg_bwd = g
            .avg_pool2d_backward(&x_pool_bad_d, &dy_pool_d, [2, 2], [2, 2])
            .unwrap();
        g.sync().unwrap();
        close_vec(
            &format!("avg_pool2d_backward exception {label}"),
            &g.download(&got_avg_bwd).unwrap().to_f32_vec().unwrap(),
            &want_avg_bwd.to_f32_vec().unwrap(),
        );

        // 6. interpolate_bilinear_forward: downsampling 8x8 -> 2x2 with align_corners=true
        // samples only corners (0,0), (0,7), (7,0), (7,7); center pixel (3,3) -> idx 27 is never read.
        let x_bil_bad_h = host_with_bad(42, &[1, 1, 8, 8], 27, bad);
        let x_bil_bad_d = up_on(&g, &x_bil_bad_h);
        let dy_bil_h = host(43, &[1, 1, 2, 2]);
        let dy_bil_d = up_on(&g, &dy_bil_h);

        let tag = format!("interpolate_bilinear_forward {label}");
        assert_cpu_nonfinite(
            c.interpolate_bilinear_forward(&x_bil_bad_h, [2, 2], true),
            "interpolate_bilinear_forward",
            &tag,
        );
        let _ = g
            .interpolate_bilinear_forward(&x_bil_bad_d, [2, 2], true)
            .unwrap();
        assert_nonfinite(g.sync(), "interpolate_bilinear_forward", &tag);

        // 7. interpolate_bilinear_backward: input is not bound by the kernel, must still be scanned.
        let tag = format!("interpolate_bilinear_backward {label}");
        assert_cpu_nonfinite(
            c.interpolate_bilinear_backward(&x_bil_bad_h, &dy_bil_h, true),
            "interpolate_bilinear_backward",
            &tag,
        );
        let _ = g
            .interpolate_bilinear_backward(&x_bil_bad_d, &dy_bil_d, true)
            .unwrap();
        assert_nonfinite(g.sync(), "interpolate_bilinear_backward", &tag);
    }
}

#[test]
fn sub_buffer_view_of_mixed_upload_scans_only_active_slice() {
    let g = fresh();
    let c = cpu();

    // Buffer of 32 floats: first 16 finite, element 20 is NaN.
    // The buffer's known_finite is false, so views must run CHECK_FINITE over only their slice.
    let mixed_h = host_with_bad(50, &[32], 20, f32::NAN);
    let mixed_d = up_on(&g, &mixed_h);

    // Narrow to the finite first half [2, 8] at offset 0.
    let finite_view_h = mixed_h.narrow(0, &[2, 8], &[8, 1]).unwrap();
    let finite_view_d = mixed_d.narrow(0, &[2, 8], &[8, 1]).unwrap();

    // Partial-read op (slice) on the finite view must succeed without raising NonFinite.
    let want = c.slice(&finite_view_h, 1, 0, 4).unwrap();
    let got = g.slice(&finite_view_d, 1, 0, 4).unwrap();
    g.sync().unwrap();
    close_vec(
        "finite sub-buffer view slice",
        &g.download(&got).unwrap().to_f32_vec().unwrap(),
        &want.to_f32_vec().unwrap(),
    );

    // Narrow to the second half [2, 8] at byte offset 16 * 4 (elements 16..32; NaN at local index 4, outside slice len 2).
    let bad_view_d = mixed_d.narrow(16 * 4, &[2, 8], &[8, 1]).unwrap();
    let _ = g.slice(&bad_view_d, 1, 0, 2).unwrap();
    assert_nonfinite(g.sync(), "slice", "bad sub-buffer view slice");
}

#[test]
fn exclusive_in_place_mutation_clears_known_finite() {
    let g = fresh();

    // Upload a clean F32 tensor: known_finite == true -> slice takes 1 dispatch (SLICE_FWD only).
    let x_h = host(60, &[2, 8]);
    let mut x_d = up_on(&g, &x_h);

    let before = g.context().stats().dispatches;
    let _ = g.slice(&x_d, 1, 0, 2).unwrap();
    g.sync().unwrap();
    assert_eq!(
        g.context().stats().dispatches - before,
        1,
        "clean uploaded tensor should skip CHECK_FINITE"
    );

    // Mutate x_d in place through `exclusive` via `scale_grad`: clears known_finite.
    g.scale_grad(&mut x_d, 1.0).unwrap();
    g.sync().unwrap();

    // Now slice must dispatch CHECK_FINITE + SLICE_FWD = 2 dispatches.
    let before = g.context().stats().dispatches;
    let _ = g.slice(&x_d, 1, 0, 2).unwrap();
    g.sync().unwrap();
    assert_eq!(
        g.context().stats().dispatches - before,
        2,
        "in-place mutated tensor must run CHECK_FINITE"
    );

    // Mutate x_d in place via `accumulate_grad` with a tensor that introduces NaN in the unread tail.
    let mut delta_vals = vec![0.0f32; 16];
    delta_vals[15] = f32::NAN;
    let delta_d = up_on(
        &g,
        &Tensor::from_f32(&delta_vals, &[2, 8], host_budget()).unwrap(),
    );
    g.accumulate_grad(&mut x_d, &delta_d).unwrap();
    // Clear the accumulate_grad fault so we test that the subsequent partial-read op catches it.
    assert_nonfinite(g.sync(), "accumulate_grad", "accumulate_grad with NaN");

    // Slice reads only columns 0..2, so index 15 is unread; CHECK_FINITE must catch it.
    let _ = g.slice(&x_d, 1, 0, 2).unwrap();
    assert_nonfinite(g.sync(), "slice", "slice after in-place NaN mutation");
}

#[test]
fn device_produced_faulted_buffer_is_not_known_finite() {
    let g = fresh();

    // Produce a device buffer whose last element overflows to +inf: 1e30 * 1e30 = inf.
    let mut vals = vec![1.0f32; 16];
    vals[15] = 1.0e30;
    let big_d = up_on(
        &g,
        &Tensor::from_f32(&vals, &[2, 8], host_budget()).unwrap(),
    );
    let overflowed = g.mul_forward(&big_d, &big_d).unwrap();
    // Clear the mul_forward fault, then reuse the device-produced buffer.
    assert_nonfinite(g.sync(), "mul_forward", "mul_forward overflow");

    // Slice reads only columns 0..2 (all 1.0); CHECK_FINITE must still detect +inf at index 15.
    let _ = g.slice(&overflowed, 1, 0, 2).unwrap();
    assert_nonfinite(
        g.sync(),
        "slice",
        "slice on device-produced overflowed buffer",
    );
}

#[test]
fn clean_uploaded_f32_tensors_incur_zero_check_finite_dispatches() {
    let g = fresh();

    let count = |f: &dyn Fn()| -> u64 {
        let before = g.context().stats().dispatches;
        f();
        g.sync().unwrap();
        g.context().stats().dispatches - before
    };

    // 1. slice: 1 dispatch (SLICE_FWD)
    let x = up_on(&g, &host(70, &[2, 8]));
    assert_eq!(
        count(&|| {
            drop(g.slice(&x, 1, 0, 4).unwrap());
        }),
        1,
        "slice"
    );

    // 2. seq_mean_forward: 1 dispatch (SEQ_MEAN_FWD)
    let sx = up_on(&g, &host(71, &[2, 4, 3]));
    let lens = up_on(&g, &host_u32(&[0, 2], &[2]));
    assert_eq!(
        count(&|| {
            drop(g.seq_mean_forward(&sx, &lens).unwrap());
        }),
        1,
        "seq_mean_forward"
    );

    // 3. masked attention_forward: 1 dispatch (GEN_ATTN_FWD)
    let q = up_on(&g, &host(72, &[1, 2, 4, 8]));
    let k = up_on(&g, &host(73, &[1, 2, 4, 8]));
    let v = up_on(&g, &host(74, &[1, 2, 4, 8]));
    let bias = up_on(&g, &host(75, &[1, 2, 4, 4]));
    let kl = up_on(&g, &host_u32(&[0], &[1]));
    let opts = AttentionOpts {
        bias: Some(&bias),
        key_lens: Some(&kl),
        ..AttentionOpts::default()
    };
    assert_eq!(
        count(&|| {
            drop(g.attention_forward(&q, &k, &v, opts).unwrap());
        }),
        1,
        "attention_forward"
    );

    // 4. masked attention_backward (uploaded o & lse): 5 dispatches (DELTA, DQ, DV, DK, DBIAS)
    let o = up_on(&g, &host(76, &[1, 2, 4, 8]));
    let lse = up_on(&g, &host(77, &[1, 2, 4]));
    let dy_attn = up_on(&g, &host(78, &[1, 2, 4, 8]));
    assert_eq!(
        count(&|| {
            drop(
                g.attention_backward(&q, &k, &v, &o, &lse, &dy_attn, opts, true)
                    .unwrap(),
            );
        }),
        5,
        "attention_backward"
    );

    // 5. depthwise conv2d_forward: 1 dispatch (DWCONV_FWD)
    let cx = up_on(&g, &host(79, &[1, 2, 5, 5]));
    let cw = up_on(&g, &host(80, &[2, 1, 1, 1]));
    let cb = up_on(&g, &host(81, &[2]));
    let params_dw = Conv2dParams {
        stride: [2, 2],
        padding: [0, 0],
        dilation: [1, 1],
        groups: 2,
    };
    assert_eq!(
        count(&|| {
            drop(g.conv2d_forward(&cx, &cw, Some(&cb), params_dw).unwrap());
        }),
        1,
        "depthwise conv2d_forward"
    );

    // 6. max_pool2d_forward & max_pool2d_backward: 1 dispatch each
    let dy_pool = up_on(&g, &host(82, &[1, 2, 2, 2]));
    assert_eq!(
        count(&|| {
            drop(g.max_pool2d_forward(&cx, [2, 2], [2, 2]).unwrap());
        }),
        1,
        "max_pool2d_forward"
    );
    assert_eq!(
        count(&|| {
            drop(
                g.max_pool2d_backward(&cx, &dy_pool, [2, 2], [2, 2])
                    .unwrap(),
            );
        }),
        1,
        "max_pool2d_backward"
    );

    // 7. avg_pool2d_forward: 1 dispatch
    assert_eq!(
        count(&|| {
            drop(g.avg_pool2d_forward(&cx, [2, 2], [2, 2]).unwrap());
        }),
        1,
        "avg_pool2d_forward"
    );

    // 8. interpolate_bilinear_forward & interpolate_bilinear_backward: 1 dispatch each
    let bx = up_on(&g, &host(83, &[1, 1, 8, 8]));
    let bdy = up_on(&g, &host(84, &[1, 1, 2, 2]));
    assert_eq!(
        count(&|| {
            drop(g.interpolate_bilinear_forward(&bx, [2, 2], true).unwrap());
        }),
        1,
        "interpolate_bilinear_forward"
    );
    assert_eq!(
        count(&|| {
            drop(g.interpolate_bilinear_backward(&bx, &bdy, true).unwrap());
        }),
        1,
        "interpolate_bilinear_backward"
    );

    // 9. Existing check_finite caller (embedding_forward): 1 dispatch (EMBED_FWD only)
    let table = up_on(&g, &host(85, &[8, 4]));
    let ids = up_on(&g, &host_u32(&[0, 3], &[2]));
    assert_eq!(
        count(&|| {
            drop(g.embedding_forward(&table, &ids).unwrap());
        }),
        1,
        "embedding_forward"
    );
}
