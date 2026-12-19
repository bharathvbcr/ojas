//! Cross-backend non-finite parity tests for masked, strided, and partial-read
//! SAM ops on `WgpuBackend` vs `CpuBackend`, plus zero-extra-dispatch checks
//! on full-coverage shapes.

mod common;

use common::*;
use ojas_core::{
    f32_to_bf16, AttentionOpts, BackendCore, BackendFloat, BackendModule, Conv2dParams,
    ConvTranspose2dParams, OjasError, Tensor,
};
use ojas_wgpu::WgpuBackend;

const BAD_VALUES: [(&str, f32); 3] = [
    ("NaN", f32::NAN),
    ("+inf", f32::INFINITY),
    ("-inf", f32::NEG_INFINITY),
];

fn host_bf16(vals: &[f32], shape: &[usize]) -> Tensor {
    let bits: Vec<u16> = vals.iter().map(|&v| f32_to_bf16(v)).collect();
    Tensor::from_bf16_bits(&bits, shape, host_budget()).unwrap()
}

fn flat_idx(shape: &[usize], coords: &[usize]) -> usize {
    assert_eq!(shape.len(), coords.len());
    shape
        .iter()
        .zip(coords)
        .fold(0usize, |acc, (&dim, &c)| acc * dim + c)
}

fn host_poisoned(seed: u64, shape: &[usize], idx: usize, bad: f32) -> Tensor {
    let n: usize = shape.iter().product();
    let mut vals = data(seed, n);
    vals[idx] = bad;
    Tensor::from_f32(&vals, shape, host_budget()).unwrap()
}

fn host_u32(vals: &[u32], shape: &[usize]) -> Tensor {
    Tensor::from_u32(vals, shape, host_budget()).unwrap()
}

fn up_on(g: &WgpuBackend, t: &Tensor) -> Tensor {
    g.upload(t).unwrap()
}

fn assert_nonfinite<T: std::fmt::Debug>(
    label: &str,
    expected_op: &'static str,
    res: Result<T, OjasError>,
) {
    match res {
        Err(OjasError::NonFinite { op }) => {
            assert_eq!(op, expected_op, "{label}: wrong op name");
        }
        other => panic!("{label}: expected NonFinite({expected_op}), got {other:?}"),
    }
}

fn assert_wgpu_nonfinite<T>(
    label: &str,
    expected_op: &'static str,
    g: &WgpuBackend,
    res: Result<T, OjasError>,
) {
    let _ = res.unwrap_or_else(|e| panic!("{label}: enqueue failed unexpectedly: {e:?}"));
    assert_nonfinite(label, expected_op, g.sync());
}

#[test]
fn masked_general_attention_forward_and_backward_reject_nonfinite_inputs() {
    let g = fresh();
    let c = cpu();

    // Shapes: B=2, H=2, Hkv=2, Tq=4, Tk=4, D=4
    let shape_qkv = [2, 2, 4, 4];
    let shape_lse = [2, 2, 4];
    let shape_bias = [2, 2, 4, 4];

    // Finite baseline tensors
    let hq_ok = host(1001, &shape_qkv);
    let hk_ok = host(1002, &shape_qkv);
    let hv_ok = host(1003, &shape_qkv);
    let hbias_ok = host(1004, &shape_bias);
    let hdo_ok = host(1005, &shape_qkv);

    let (ho_ok, hlse_ok) = c
        .attention_forward_saving(
            &hq_ok,
            &hk_ok,
            &hv_ok,
            AttentionOpts {
                scale: None,
                causal: false,
                window: None,
                radius: None,
                bias: Some(&hbias_ok),
                key_lens: None,
                cu_seqlens: None,
                mask: None,
                allow_neg_inf_bias: false,
            },
        )
        .unwrap();

    // Helper: element index in [B, H, T, D]
    let idx_4d = |b: usize, h: usize, t: usize, d: usize| ((b * 2 + h) * 4 + t) * 4 + d;
    // Helper: element index in [B, H, T]
    let idx_3d = |b: usize, h: usize, t: usize| (b * 2 + h) * 4 + t;

    // 1) key_lens == [0, 2]: batch 0 has empty key range (lo >= hi), batch 1 skips keys 2..4.
    // Every operand has a masked/unvisited position in batch 0 (or trailing key in batch 1).
    let hkl = host_u32(&[0, 2], &[2]);
    let gkl = up_on(&g, &hkl);
    let gq_ok = up_on(&g, &hq_ok);
    let gk_ok = up_on(&g, &hk_ok);
    let gv_ok = up_on(&g, &hv_ok);
    let gbias_ok = up_on(&g, &hbias_ok);
    let go_ok = up_on(&g, &ho_ok);
    let glse_ok = up_on(&g, &hlse_ok);
    let gdo_ok = up_on(&g, &hdo_ok);

    fn mk_opts<'a>(bias: Option<&'a Tensor>, key_lens: Option<&'a Tensor>) -> AttentionOpts<'a> {
        AttentionOpts {
            scale: None,
            causal: false,
            window: None,
            radius: None,
            bias,
            key_lens,
            cu_seqlens: None,
            mask: None,
            allow_neg_inf_bias: false,
        }
    }

    for (tag, bad) in BAD_VALUES {
        // Poison Q in batch 0 (empty key range), K/V in trailing key t=3 of batch 1,
        // bias at (b=1, h=0, q=0, k=3), O/LSE/dO in batch 0 (empty key range).
        let hq_bad = host_poisoned(1001, &shape_qkv, idx_4d(0, 0, 1, 2), bad);
        let hk_bad = host_poisoned(1002, &shape_qkv, idx_4d(1, 1, 3, 1), bad);
        let hv_bad = host_poisoned(1003, &shape_qkv, idx_4d(1, 0, 3, 3), bad);
        let hbias_bad = host_poisoned(1004, &shape_bias, idx_4d(1, 0, 0, 3), bad);
        let ho_bad = host_poisoned(1006, &shape_qkv, idx_4d(0, 1, 2, 0), bad);
        let hlse_bad = host_poisoned(1007, &shape_lse, idx_3d(0, 1, 2), bad);
        let hdo_bad = host_poisoned(1005, &shape_qkv, idx_4d(0, 0, 3, 1), bad);

        let gq_bad = up_on(&g, &hq_bad);
        let gk_bad = up_on(&g, &hk_bad);
        let gv_bad = up_on(&g, &hv_bad);
        let gbias_bad = up_on(&g, &hbias_bad);
        let go_bad = up_on(&g, &ho_bad);
        let glse_bad = up_on(&g, &hlse_bad);
        let gdo_bad = up_on(&g, &hdo_bad);

        // Forward & forward_saving: q, k, v, bias
        let fwd_cases = [
            (
                "q",
                (&hq_bad, &hk_ok, &hv_ok, &hbias_ok),
                (&gq_bad, &gk_ok, &gv_ok, &gbias_ok),
            ),
            (
                "k",
                (&hq_ok, &hk_bad, &hv_ok, &hbias_ok),
                (&gq_ok, &gk_bad, &gv_ok, &gbias_ok),
            ),
            (
                "v",
                (&hq_ok, &hk_ok, &hv_bad, &hbias_ok),
                (&gq_ok, &gk_ok, &gv_bad, &gbias_ok),
            ),
            (
                "bias",
                (&hq_ok, &hk_ok, &hv_ok, &hbias_bad),
                (&gq_ok, &gk_ok, &gv_ok, &gbias_bad),
            ),
        ];

        for (name, (cq, ck, cv, cb), (gq, gk, gv, gb)) in fwd_cases {
            let lbl = format!("key_lens/{tag}/{name}");
            assert_nonfinite(
                &format!("cpu/fwd/{lbl}"),
                "attention_forward",
                c.attention_forward(cq, ck, cv, mk_opts(Some(cb), Some(&hkl))),
            );
            assert_wgpu_nonfinite(
                &format!("wgpu/fwd/{lbl}"),
                "attention_forward",
                &g,
                g.attention_forward(gq, gk, gv, mk_opts(Some(gb), Some(&gkl))),
            );

            assert_nonfinite(
                &format!("cpu/fwd_saving/{lbl}"),
                "attention_forward_saving",
                c.attention_forward_saving(cq, ck, cv, mk_opts(Some(cb), Some(&hkl))),
            );
            assert_wgpu_nonfinite(
                &format!("wgpu/fwd_saving/{lbl}"),
                "attention_forward_saving",
                &g,
                g.attention_forward_saving(gq, gk, gv, mk_opts(Some(gb), Some(&gkl))),
            );
        }

        // Backward: q, k, v, bias, output, lse, grad_output
        let bwd_cases = [
            (
                "q",
                (
                    &hq_bad, &hk_ok, &hv_ok, &ho_ok, &hlse_ok, &hdo_ok, &hbias_ok,
                ),
                (
                    &gq_bad, &gk_ok, &gv_ok, &go_ok, &glse_ok, &gdo_ok, &gbias_ok,
                ),
            ),
            (
                "k",
                (
                    &hq_ok, &hk_bad, &hv_ok, &ho_ok, &hlse_ok, &hdo_ok, &hbias_ok,
                ),
                (
                    &gq_ok, &gk_bad, &gv_ok, &go_ok, &glse_ok, &gdo_ok, &gbias_ok,
                ),
            ),
            (
                "v",
                (
                    &hq_ok, &hk_ok, &hv_bad, &ho_ok, &hlse_ok, &hdo_ok, &hbias_ok,
                ),
                (
                    &gq_ok, &gk_ok, &gv_bad, &go_ok, &glse_ok, &gdo_ok, &gbias_ok,
                ),
            ),
            (
                "bias",
                (
                    &hq_ok, &hk_ok, &hv_ok, &ho_ok, &hlse_ok, &hdo_ok, &hbias_bad,
                ),
                (
                    &gq_ok, &gk_ok, &gv_ok, &go_ok, &glse_ok, &gdo_ok, &gbias_bad,
                ),
            ),
            (
                "output",
                (
                    &hq_ok, &hk_ok, &hv_ok, &ho_bad, &hlse_ok, &hdo_ok, &hbias_ok,
                ),
                (
                    &gq_ok, &gk_ok, &gv_ok, &go_bad, &glse_ok, &gdo_ok, &gbias_ok,
                ),
            ),
            (
                "lse",
                (
                    &hq_ok, &hk_ok, &hv_ok, &ho_ok, &hlse_bad, &hdo_ok, &hbias_ok,
                ),
                (
                    &gq_ok, &gk_ok, &gv_ok, &go_ok, &glse_bad, &gdo_ok, &gbias_ok,
                ),
            ),
            (
                "grad_output",
                (
                    &hq_ok, &hk_ok, &hv_ok, &ho_ok, &hlse_ok, &hdo_bad, &hbias_ok,
                ),
                (
                    &gq_ok, &gk_ok, &gv_ok, &go_ok, &glse_ok, &gdo_bad, &gbias_ok,
                ),
            ),
        ];

        for (name, (cq, ck, cv, co, clse, cdo, cb), (gq, gk, gv, go, glse, gdo, gb)) in bwd_cases {
            let lbl = format!("key_lens/{tag}/{name}");
            assert_nonfinite(
                &format!("cpu/bwd/{lbl}"),
                "attention_backward",
                c.attention_backward(
                    cq,
                    ck,
                    cv,
                    co,
                    clse,
                    cdo,
                    mk_opts(Some(cb), Some(&hkl)),
                    true,
                ),
            );
            assert_wgpu_nonfinite(
                &format!("wgpu/bwd/{lbl}"),
                "attention_backward",
                &g,
                g.attention_backward(
                    gq,
                    gk,
                    gv,
                    go,
                    glse,
                    gdo,
                    mk_opts(Some(gb), Some(&gkl)),
                    true,
                ),
            );
        }
    }

    // 2) causal, window, and radius masking with masked bias entry at (b=0, h=0, q=0, k=3).
    let hbias_upper_nan = host_poisoned(1004, &shape_bias, idx_4d(0, 0, 0, 3), f32::NAN);
    let gbias_upper_nan = up_on(&g, &hbias_upper_nan);

    let mask_variants: [(&str, bool, Option<usize>, Option<usize>); 3] = [
        ("causal", true, None, None),
        ("window", true, Some(2), None),
        ("radius", false, None, Some(1)),
    ];
    for (name, causal, window, radius) in mask_variants {
        let opts_c = AttentionOpts {
            scale: None,
            causal,
            window,
            radius,
            bias: Some(&hbias_upper_nan),
            key_lens: None,
            cu_seqlens: None,
            mask: None,
            allow_neg_inf_bias: false,
        };
        let opts_g = AttentionOpts {
            scale: None,
            causal,
            window,
            radius,
            bias: Some(&gbias_upper_nan),
            key_lens: None,
            cu_seqlens: None,
            mask: None,
            allow_neg_inf_bias: false,
        };
        assert_nonfinite(
            &format!("cpu/fwd/{name}"),
            "attention_forward",
            c.attention_forward(&hq_ok, &hk_ok, &hv_ok, opts_c),
        );
        assert_wgpu_nonfinite(
            &format!("wgpu/fwd/{name}"),
            "attention_forward",
            &g,
            g.attention_forward(&gq_ok, &gk_ok, &gv_ok, opts_g),
        );
        assert_nonfinite(
            &format!("cpu/bwd/{name}"),
            "attention_backward",
            c.attention_backward(
                &hq_ok, &hk_ok, &hv_ok, &ho_ok, &hlse_ok, &hdo_ok, opts_c, false,
            ),
        );
        assert_wgpu_nonfinite(
            &format!("wgpu/bwd/{name}"),
            "attention_backward",
            &g,
            g.attention_backward(
                &gq_ok, &gk_ok, &gv_ok, &go_ok, &glse_ok, &gdo_ok, opts_g, false,
            ),
        );
    }

    // 3) Bf16 masked attention: WIDEN_BF16 already validates Bf16 operands without extra CHECK_FINITE.
    let hq_bf16 = host_bf16(&data(1010, 2 * 2 * 4 * 4), &shape_qkv);
    let hk_bf16 = host_bf16(&data(1011, 2 * 2 * 4 * 4), &shape_qkv);
    let mut v_vals = data(1012, 2 * 2 * 4 * 4);
    v_vals[idx_4d(1, 0, 3, 2)] = f32::NAN;
    let hv_bf16_bad = host_bf16(&v_vals, &shape_qkv);
    let gq_bf16 = up_on(&g, &hq_bf16);
    let gk_bf16 = up_on(&g, &hk_bf16);
    let gv_bf16_bad = up_on(&g, &hv_bf16_bad);

    assert_nonfinite(
        "cpu/bf16/key_lens",
        "attention_forward",
        c.attention_forward(&hq_bf16, &hk_bf16, &hv_bf16_bad, mk_opts(None, Some(&hkl))),
    );
    assert_wgpu_nonfinite(
        "wgpu/bf16/key_lens",
        "attention_forward",
        &g,
        g.attention_forward(&gq_bf16, &gk_bf16, &gv_bf16_bad, mk_opts(None, Some(&gkl))),
    );
}

#[test]
fn seq_mean_forward_rejects_masked_nonfinite_and_backward_ignores_input() {
    let g = fresh();
    let c = cpu();

    // Shape [B=2, T=5, D=4], key_lens = [0, 2]
    let shape = [2, 5, 4];
    let hkl = host_u32(&[0, 2], &[2]);
    let gkl = up_on(&g, &hkl);
    let hdy = host(1101, &[2, 4]);
    let gdy = up_on(&g, &hdy);

    for (tag, bad) in BAD_VALUES {
        // Poison batch 0 (key_lens[0] == 0) and batch 1 trailing position (t=4 >= key_lens[1]=2)
        for (pos_name, idx) in [
            ("key_len_zero", flat_idx(&shape, &[0, 0, 1])),
            ("trailing_t", flat_idx(&shape, &[1, 4, 2])),
        ] {
            let hx = host_poisoned(1100, &shape, idx, bad);
            let gx = up_on(&g, &hx);

            assert_nonfinite(
                &format!("cpu/seq_mean_fwd/{tag}/{pos_name}"),
                "seq_mean_forward",
                c.seq_mean_forward(&hx, &hkl),
            );
            assert_wgpu_nonfinite(
                &format!("wgpu/seq_mean_fwd/{tag}/{pos_name}"),
                "seq_mean_forward",
                &g,
                g.seq_mean_forward(&gx, &gkl),
            );

            // Requirement 8: seq_mean_backward intentionally ignores `x` values on CPU & WGPU.
            let c_bwd = c.seq_mean_backward(&hx, &hkl, &hdy).unwrap();
            let g_bwd = g.seq_mean_backward(&gx, &gkl, &gdy).unwrap();
            g.sync().unwrap();
            let got = g.download(&g_bwd).unwrap().to_f32_vec().unwrap();
            close_vec(
                &format!("seq_mean_bwd/{tag}/{pos_name}"),
                &got,
                &c_bwd.to_f32_vec().unwrap(),
            );
        }
    }
}

#[test]
fn slice_rejects_nonfinite_in_excluded_regions() {
    let g = fresh();
    let c = cpu();

    // Shape [2, 6, 3], slice axis 1 start=2 len=2 (excludes 0,1 and 4,5)
    let shape = [2, 6, 3];
    for (tag, bad) in BAD_VALUES {
        for (region, t_idx) in [("before_start", 0usize), ("after_end", 5usize)] {
            let flat = flat_idx(&shape, &[1, t_idx, 1]);
            let hx = host_poisoned(1200, &shape, flat, bad);
            let gx = up_on(&g, &hx);

            assert_nonfinite(
                &format!("cpu/slice/{tag}/{region}"),
                "slice",
                c.slice(&hx, 1, 2, 2),
            );
            assert_wgpu_nonfinite(
                &format!("wgpu/slice/{tag}/{region}"),
                "slice",
                &g,
                g.slice(&gx, 1, 2, 2),
            );
        }
    }
}

#[test]
fn conv2d_and_conv_transpose2d_backward_reject_unvisited_nonfinite_pixels() {
    let g = fresh();
    let c = cpu();

    // 1) conv2d_forward & conv2d_backward (standard and depthwise):
    //    - Case A: stride > kernel ([3, 1] with kernel [2, 2]) -> row 2 unvisited.
    //    - Case B: trailing unvisited row/col (H=5, W=5, kernel=[2, 2], stride=[2, 2], pad=[0, 0]) -> row 4, col 4 unvisited.
    let conv_cases = [
        (
            "stride_gt_kernel",
            [1, 2, 5, 4],
            [2, 2],
            Conv2dParams {
                stride: [3, 1],
                padding: [0, 0],
                dilation: [1, 1],
                groups: 1,
            },
            flat_idx(&[1, 2, 5, 4], &[0, 1, 2, 1]), // row 2 is skipped between o=0 ([0,1]) and o=1 ([3,4])
        ),
        (
            "trailing_pixel",
            [1, 2, 5, 5],
            [2, 2],
            Conv2dParams {
                stride: [2, 2],
                padding: [0, 0],
                dilation: [1, 1],
                groups: 1,
            },
            flat_idx(&[1, 2, 5, 5], &[0, 0, 4, 4]), // (4, 4) is trailing unvisited
        ),
    ];

    for (case_name, x_shape, k_hw, base_params, bad_idx) in conv_cases {
        for depthwise in [false, true] {
            let mut params = base_params;
            let w_shape = if depthwise {
                params.groups = x_shape[1];
                [x_shape[1], 1, k_hw[0], k_hw[1]]
            } else {
                params.groups = 1;
                [3, x_shape[1], k_hw[0], k_hw[1]]
            };
            let hw = host(1301, &w_shape);
            let gw = up_on(&g, &hw);
            let hx_ok = host(1300, &x_shape);
            let cy_ok = c.conv2d_forward(&hx_ok, &hw, None, params).unwrap();
            let hdy = host(1302, cy_ok.shape());
            let gdy = up_on(&g, &hdy);

            let mode = if depthwise { "depthwise" } else { "standard" };
            for (tag, bad) in BAD_VALUES {
                let hx_bad = host_poisoned(1300, &x_shape, bad_idx, bad);
                let gx_bad = up_on(&g, &hx_bad);

                assert_nonfinite(
                    &format!("cpu/conv2d_fwd/{mode}/{case_name}/{tag}"),
                    "conv2d_forward",
                    c.conv2d_forward(&hx_bad, &hw, None, params),
                );
                assert_wgpu_nonfinite(
                    &format!("wgpu/conv2d_fwd/{mode}/{case_name}/{tag}"),
                    "conv2d_forward",
                    &g,
                    g.conv2d_forward(&gx_bad, &gw, None, params),
                );

                assert_nonfinite(
                    &format!("cpu/conv2d_bwd/{mode}/{case_name}/{tag}"),
                    "conv2d_backward",
                    c.conv2d_backward(&hx_bad, &hw, None, &hdy, params),
                );
                assert_wgpu_nonfinite(
                    &format!("wgpu/conv2d_bwd/{mode}/{case_name}/{tag}"),
                    "conv2d_backward",
                    &g,
                    g.conv2d_backward(&gx_bad, &gw, None, &gdy, params),
                );
            }
        }
    }

    // 2) conv_transpose2d_backward: unvisited grad_output pixels when bias is None
    //    - Case A: stride=[3, 2], kernel=[2, 2], pad=[0, 0], out_pad=[0, 0], H=2, W=2 -> Oh=5, Ow=4; dy row 2 unvisited.
    //    - Case B: stride=[2, 2], kernel=[2, 2], pad=[0, 0], out_pad=[1, 0], H=2, W=2 -> Oh=5, Ow=4; dy row 4 unvisited.
    let convt_cases = [
        (
            "stride_gt_kernel",
            ConvTranspose2dParams {
                stride: [3, 2],
                padding: [0, 0],
                output_padding: [0, 0],
            },
            2usize, // unvisited row in Oh=5
        ),
        (
            "output_padding_trailing",
            ConvTranspose2dParams {
                stride: [2, 2],
                padding: [0, 0],
                output_padding: [1, 0],
            },
            4usize, // trailing unvisited row in Oh=5
        ),
    ];

    let hx_t = host(1310, &[1, 2, 2, 2]);
    let hw_t = host(1311, &[2, 3, 2, 2]);
    let hb_t = host(1312, &[3]);
    let gx_t = up_on(&g, &hx_t);
    let gw_t = up_on(&g, &hw_t);
    let gb_t = up_on(&g, &hb_t);

    for (case_name, params, unvisited_row) in convt_cases {
        let cy = c
            .conv_transpose2d_forward(&hx_t, &hw_t, None, params)
            .unwrap();
        let dy_shape = cy.shape().to_vec();
        let bad_idx = flat_idx(&dy_shape, &[0, 1, unvisited_row, 1]);

        for (tag, bad) in BAD_VALUES {
            let hdy_bad = host_poisoned(1313, &dy_shape, bad_idx, bad);
            let gdy_bad = up_on(&g, &hdy_bad);

            // bias = None (hits guarded check_finite_f32)
            assert_nonfinite(
                &format!("cpu/convt2d_bwd/nobias/{case_name}/{tag}"),
                "conv_transpose2d_backward",
                c.conv_transpose2d_backward(&hx_t, &hw_t, None, &hdy_bad, params),
            );
            assert_wgpu_nonfinite(
                &format!("wgpu/convt2d_bwd/nobias/{case_name}/{tag}"),
                "conv_transpose2d_backward",
                &g,
                g.conv_transpose2d_backward(&gx_t, &gw_t, None, &gdy_bad, params),
            );

            // bias = Some (chan_sum_into reads all of dy)
            assert_nonfinite(
                &format!("cpu/convt2d_bwd/bias/{case_name}/{tag}"),
                "conv_transpose2d_backward",
                c.conv_transpose2d_backward(&hx_t, &hw_t, Some(&hb_t), &hdy_bad, params),
            );
            assert_wgpu_nonfinite(
                &format!("wgpu/convt2d_bwd/bias/{case_name}/{tag}"),
                "conv_transpose2d_backward",
                &g,
                g.conv_transpose2d_backward(&gx_t, &gw_t, Some(&gb_t), &gdy_bad, params),
            );
        }
    }
}

#[test]
fn pooling_ops_reject_unvisited_nonfinite_and_avg_pool_backward_ignores_input() {
    let g = fresh();
    let c = cpu();

    let cases = [
        // stride > kernel: H=5, W=4, kernel=[2, 2], stride=[3, 2] -> row 2 unvisited
        (
            "stride_gt_kernel",
            [1, 2, 5, 4],
            [2, 2],
            [3, 2],
            flat_idx(&[1, 2, 5, 4], &[0, 1, 2, 1]),
        ),
        // trailing pixel: H=5, W=5, kernel=[2, 2], stride=[2, 2] -> (4, 4) unvisited
        (
            "trailing_pixel",
            [1, 2, 5, 5],
            [2, 2],
            [2, 2],
            flat_idx(&[1, 2, 5, 5], &[0, 0, 4, 4]),
        ),
    ];

    for (case_name, shape, kernel, stride, bad_idx) in cases {
        let hx_ok = host(1400, &shape);
        let cy_ok = c.max_pool2d_forward(&hx_ok, kernel, stride).unwrap();
        let hdy = host(1401, cy_ok.shape());
        let gdy = up_on(&g, &hdy);

        for (tag, bad) in BAD_VALUES {
            let hx_bad = host_poisoned(1400, &shape, bad_idx, bad);
            let gx_bad = up_on(&g, &hx_bad);

            // max_pool2d_forward
            assert_nonfinite(
                &format!("cpu/max_pool_fwd/{case_name}/{tag}"),
                "max_pool2d_forward",
                c.max_pool2d_forward(&hx_bad, kernel, stride),
            );
            assert_wgpu_nonfinite(
                &format!("wgpu/max_pool_fwd/{case_name}/{tag}"),
                "max_pool2d_forward",
                &g,
                g.max_pool2d_forward(&gx_bad, kernel, stride),
            );

            // max_pool2d_backward
            assert_nonfinite(
                &format!("cpu/max_pool_bwd/{case_name}/{tag}"),
                "max_pool2d_backward",
                c.max_pool2d_backward(&hx_bad, &hdy, kernel, stride),
            );
            assert_wgpu_nonfinite(
                &format!("wgpu/max_pool_bwd/{case_name}/{tag}"),
                "max_pool2d_backward",
                &g,
                g.max_pool2d_backward(&gx_bad, &gdy, kernel, stride),
            );

            // avg_pool2d_forward
            assert_nonfinite(
                &format!("cpu/avg_pool_fwd/{case_name}/{tag}"),
                "avg_pool2d_forward",
                c.avg_pool2d_forward(&hx_bad, kernel, stride),
            );
            assert_wgpu_nonfinite(
                &format!("wgpu/avg_pool_fwd/{case_name}/{tag}"),
                "avg_pool2d_forward",
                &g,
                g.avg_pool2d_forward(&gx_bad, kernel, stride),
            );

            // Requirement 8: avg_pool2d_backward intentionally ignores `input` values on CPU & WGPU.
            let c_bwd = c
                .avg_pool2d_backward(&hx_bad, &hdy, kernel, stride)
                .unwrap();
            let g_bwd = g
                .avg_pool2d_backward(&gx_bad, &gdy, kernel, stride)
                .unwrap();
            g.sync().unwrap();
            let got = g.download(&g_bwd).unwrap().to_f32_vec().unwrap();
            close_vec(
                &format!("avg_pool_bwd/{case_name}/{tag}"),
                &got,
                &c_bwd.to_f32_vec().unwrap(),
            );
        }
    }
}

#[test]
fn interpolate_bilinear_rejects_skipped_and_unread_nonfinite_inputs() {
    let g = fresh();
    let c = cpu();

    // Downsample [1, 2, 5, 5] -> [1, 2, 2, 2]:
    // Both align_corners=false (scale=2.5, o=0 -> {0,1}, o=1 -> {3,4}) and
    // align_corners=true (scale=4.0, o=0 -> {0,1}, o=1 -> {4,4}) skip row 2 / col 2.
    let shape = [1, 2, 5, 5];
    let bad_idx = flat_idx(&shape, &[0, 1, 2, 2]);
    let hdy_down = host(1501, &[1, 2, 2, 2]);
    let gdy_down = up_on(&g, &hdy_down);
    let hdy_up = host(1502, &[1, 2, 8, 8]);
    let gdy_up = up_on(&g, &hdy_up);

    for (tag, bad) in BAD_VALUES {
        let hx_bad = host_poisoned(1500, &shape, bad_idx, bad);
        let gx_bad = up_on(&g, &hx_bad);

        for align in [false, true] {
            // Forward downsampling skips (2, 2)
            assert_nonfinite(
                &format!("cpu/bilinear_fwd/{tag}/align={align}"),
                "interpolate_bilinear_forward",
                c.interpolate_bilinear_forward(&hx_bad, [2, 2], align),
            );
            assert_wgpu_nonfinite(
                &format!("wgpu/bilinear_fwd/{tag}/align={align}"),
                "interpolate_bilinear_forward",
                &g,
                g.interpolate_bilinear_forward(&gx_bad, [2, 2], align),
            );

            // Backward never binds input in BILINEAR_BWD (test both downsampling & upsampling)
            for (dir, hdy, gdy) in [("down", &hdy_down, &gdy_down), ("up", &hdy_up, &gdy_up)] {
                assert_nonfinite(
                    &format!("cpu/bilinear_bwd/{dir}/{tag}/align={align}"),
                    "interpolate_bilinear_backward",
                    c.interpolate_bilinear_backward(&hx_bad, hdy, align),
                );
                assert_wgpu_nonfinite(
                    &format!("wgpu/bilinear_bwd/{dir}/{tag}/align={align}"),
                    "interpolate_bilinear_backward",
                    &g,
                    g.interpolate_bilinear_backward(&gx_bad, gdy, align),
                );
            }
        }
    }
}

#[test]
fn full_coverage_shapes_and_bf16_operands_add_zero_extra_check_finite_dispatches() {
    let g = fresh();

    let count_dispatches = |f: &dyn Fn()| -> u64 {
        let before = g.context().stats().dispatches;
        f();
        g.sync().unwrap();
        g.context().stats().dispatches - before
    };

    // 1) Unmasked attention_forward = 1 dispatch (GEN_ATTN_FWD only).
    let q = up_on(&g, &host(1600, &[1, 2, 4, 4]));
    let k = up_on(&g, &host(1601, &[1, 2, 4, 4]));
    let v = up_on(&g, &host(1602, &[1, 2, 4, 4]));
    let unmasked = AttentionOpts {
        scale: None,
        causal: false,
        window: None,
        radius: None,
        bias: None,
        key_lens: None,
        cu_seqlens: None,
        mask: None,
        allow_neg_inf_bias: false,
    };
    assert_eq!(
        count_dispatches(&|| {
            let _ = g.attention_forward(&q, &k, &v, unmasked).unwrap();
        }),
        1,
        "unmasked attention_forward should emit 0 CHECK_FINITE dispatches"
    );

    // Unmasked attention_backward (bias_grad=false) = 4 dispatches (DELTA, DQ, DV, DK).
    let (out, lse) = g.attention_forward_saving(&q, &k, &v, unmasked).unwrap();
    let dy = up_on(&g, &host(1603, &[1, 2, 4, 4]));
    g.sync().unwrap();
    assert_eq!(
        count_dispatches(&|| {
            let _ = g
                .attention_backward(&q, &k, &v, &out, &lse, &dy, unmasked, false)
                .unwrap();
        }),
        4,
        "unmasked attention_backward should emit 0 CHECK_FINITE dispatches"
    );

    // Masked Bf16 attention_forward = 3 WIDEN_BF16 + 1 GEN_ATTN_FWD = 4 dispatches (0 CHECK_FINITE).
    let q_bf = up_on(&g, &host_bf16(&data(1604, 16 * 2), &[1, 2, 4, 4]));
    let k_bf = up_on(&g, &host_bf16(&data(1605, 16 * 2), &[1, 2, 4, 4]));
    let v_bf = up_on(&g, &host_bf16(&data(1606, 16 * 2), &[1, 2, 4, 4]));
    let causal_opts = AttentionOpts {
        scale: None,
        causal: true,
        window: None,
        radius: None,
        bias: None,
        key_lens: None,
        cu_seqlens: None,
        mask: None,
        allow_neg_inf_bias: false,
    };
    assert_eq!(
        count_dispatches(&|| {
            let _ = g
                .attention_forward(&q_bf, &k_bf, &v_bf, causal_opts)
                .unwrap();
        }),
        4,
        "masked Bf16 attention_forward should emit 0 CHECK_FINITE dispatches"
    );

    // 2) Full-axis slice = 1 dispatch (SLICE_FWD only).
    let xs = up_on(&g, &host(1610, &[2, 4, 3]));
    assert_eq!(
        count_dispatches(&|| {
            let _ = g.slice(&xs, 1, 0, 4).unwrap();
        }),
        1,
        "full-axis slice should emit 0 CHECK_FINITE dispatches"
    );

    // 3) Aligned stride-1 depthwise conv2d_forward = 1 dispatch (DWCONV_FWD only).
    let xc = up_on(&g, &host(1620, &[1, 2, 4, 4]));
    let w_dw = up_on(&g, &host(1621, &[2, 1, 3, 3]));
    let p_dw = Conv2dParams {
        stride: [1, 1],
        padding: [1, 1],
        dilation: [1, 1],
        groups: 2,
    };
    assert_eq!(
        count_dispatches(&|| {
            let _ = g.conv2d_forward(&xc, &w_dw, None, p_dw).unwrap();
        }),
        1,
        "aligned stride-1 depthwise conv2d_forward should emit 0 CHECK_FINITE dispatches"
    );

    // Aligned stride-1 standard conv2d_forward = 3 dispatches (IM2COL, GEMM, NCHW_FROM_NPC).
    let w_std = up_on(&g, &host(1622, &[3, 2, 3, 3]));
    let p_std = Conv2dParams {
        stride: [1, 1],
        padding: [1, 1],
        dilation: [1, 1],
        groups: 1,
    };
    assert_eq!(
        count_dispatches(&|| {
            let _ = g.conv2d_forward(&xc, &w_std, None, p_std).unwrap();
        }),
        3,
        "aligned stride-1 standard conv2d_forward should emit 0 CHECK_FINITE dispatches"
    );

    // 4) Aligned pooling = 1 dispatch each.
    assert_eq!(
        count_dispatches(&|| {
            let _ = g.max_pool2d_forward(&xc, [2, 2], [2, 2]).unwrap();
        }),
        1,
        "aligned max_pool2d_forward should emit 0 CHECK_FINITE dispatches"
    );
    assert_eq!(
        count_dispatches(&|| {
            let _ = g.avg_pool2d_forward(&xc, [2, 2], [2, 2]).unwrap();
        }),
        1,
        "aligned avg_pool2d_forward should emit 0 CHECK_FINITE dispatches"
    );

    // 5) Upsampling / identity bilinear forward = 1 dispatch.
    assert_eq!(
        count_dispatches(&|| {
            let _ = g.interpolate_bilinear_forward(&xc, [8, 8], false).unwrap();
        }),
        1,
        "upsampling interpolate_bilinear_forward should emit 0 CHECK_FINITE dispatches"
    );
}
