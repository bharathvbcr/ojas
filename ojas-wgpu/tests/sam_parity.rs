//! Comprehensive parity, edge-case, 128-bit fault, budget, determinism, and
//! end-to-end training tests for the 52 SAM_AUTOCAST_POLICY ops on WgpuBackend.

mod common;

use common::*;
use ojas_core::{
    AttentionOpts, BackendCore, BackendFloat, BackendModule, Budget, Conv2dParams,
    ConvTranspose2dParams, DType, OjasError, Tensor,
};
use ojas_wgpu::WgpuBackend;

fn bits_equal(label: &str, a: &Tensor, b: &Tensor) {
    let va: Vec<u32> = down(a).into_iter().map(f32::to_bits).collect();
    let vb: Vec<u32> = down(b).into_iter().map(f32::to_bits).collect();
    assert_eq!(va, vb, "{label}: backward pass is not bit-deterministic");
}

fn nonfinite_op(r: Result<impl std::fmt::Debug, OjasError>) -> &'static str {
    match r {
        Err(OjasError::NonFinite { op }) => op,
        other => panic!("expected NonFinite, got {other:?}"),
    }
}

fn with_nan(g: &WgpuBackend, seed: u64, shape: &[usize]) -> Tensor {
    let n = shape.iter().product();
    let mut v = data(seed, n);
    v[n / 2] = f32::NAN;
    g.upload(&Tensor::from_f32(&v, shape, host_budget()).unwrap())
        .unwrap()
}

fn sub<B: BackendFloat>(b: &B, x: &Tensor, y: &Tensor) -> Tensor {
    let neg_y = b.scale_forward(y, -1.0).unwrap();
    b.residual_add_forward(x, &neg_y).unwrap()
}

fn sgd_step<B: BackendFloat>(b: &B, param: &mut Tensor, grad: &Tensor, lr: f32) {
    let scaled = b.scale_forward(grad, -lr).unwrap();
    *param = b.residual_add_forward(param, &scaled).unwrap();
}

#[test]
fn conv2d_edge_cases_match_cpu() {
    let g = gpu();
    let c = cpu();

    // Stride [2, 1], padding [1, 2], groups = 1, with bias
    {
        let hx = host(101, &[2, 4, 5, 6]);
        let hw = host(102, &[6, 4, 3, 3]);
        let hb = host(103, &[6]);
        let p = Conv2dParams {
            stride: [2, 1],
            padding: [1, 2],
            dilation: [1, 1],
            groups: 1,
        };
        let (x, w, b) = (up(&hx), up(&hw), up(&hb));
        let cy = c.conv2d_forward(&hx, &hw, Some(&hb), p).unwrap();
        let gy = g.conv2d_forward(&x, &w, Some(&b), p).unwrap();
        close("conv2d.strided.fwd", &gy, &cy);

        let hdy = host(104, cy.shape());
        let dy = up(&hdy);
        let cg = c.conv2d_backward(&hx, &hw, Some(&hb), &hdy, p).unwrap();
        let gg = g.conv2d_backward(&x, &w, Some(&b), &dy, p).unwrap();
        close("conv2d.strided.dx", &gg.input, &cg.input);
        close("conv2d.strided.dw", &gg.weight, &cg.weight);
        close(
            "conv2d.strided.db",
            gg.bias.as_ref().unwrap(),
            cg.bias.as_ref().unwrap(),
        );
    }

    // Unsupported non-depthwise groups=2 is refused explicitly naming groups
    {
        let x = up(&host(110, &[1, 4, 5, 5]));
        let w = up(&host(111, &[6, 2, 3, 3]));
        let p = Conv2dParams {
            stride: [1, 1],
            padding: [0, 0],
            dilation: [1, 1],
            groups: 2,
        };
        match g.conv2d_forward(&x, &w, None, p) {
            Err(OjasError::Unsupported { op, detail }) => {
                assert_eq!(op, "conv2d_forward");
                assert!(
                    detail.contains("groups"),
                    "detail should name groups: {detail}"
                );
            }
            other => panic!("expected Unsupported for groups=2, got {other:?}"),
        }
    }

    // Depthwise (groups == c_in == c_out), no bias
    {
        let hx = host(105, &[2, 4, 6, 5]);
        let hw = host(106, &[4, 1, 3, 3]);
        let p = Conv2dParams {
            stride: [1, 2],
            padding: [1, 1],
            dilation: [1, 1],
            groups: 4,
        };
        let (x, w) = (up(&hx), up(&hw));
        let cy = c.conv2d_forward(&hx, &hw, None, p).unwrap();
        let gy = g.conv2d_forward(&x, &w, None, p).unwrap();
        close("conv2d.depthwise.fwd", &gy, &cy);

        let hdy = host(107, cy.shape());
        let dy = up(&hdy);
        let cg = c.conv2d_backward(&hx, &hw, None, &hdy, p).unwrap();
        let gg = g.conv2d_backward(&x, &w, None, &dy, p).unwrap();
        close("conv2d.depthwise.dx", &gg.input, &cg.input);
        close("conv2d.depthwise.dw", &gg.weight, &cg.weight);
        assert!(gg.bias.is_none());
    }

    // Unsupported dilation != [1, 1] is refused explicitly naming dilation
    {
        let x = up(&host(108, &[1, 2, 5, 5]));
        let w = up(&host(109, &[2, 2, 3, 3]));
        let p = Conv2dParams {
            stride: [1, 1],
            padding: [0, 0],
            dilation: [2, 1],
            groups: 1,
        };
        match g.conv2d_forward(&x, &w, None, p) {
            Err(OjasError::Unsupported { op, detail }) => {
                assert_eq!(op, "conv2d_forward");
                assert!(
                    detail.contains("dilation"),
                    "detail should name dilation: {detail}"
                );
            }
            other => panic!("expected Unsupported for dilation=[2,1], got {other:?}"),
        }
    }
}

#[test]
fn conv_transpose2d_edge_cases_match_cpu() {
    let g = gpu();
    let c = cpu();

    let hx = host(120, &[2, 3, 4, 3]);
    let hw = host(121, &[3, 5, 3, 2]);
    let hb = host(122, &[5]);
    let p = ConvTranspose2dParams {
        stride: [2, 2],
        padding: [1, 0],
        output_padding: [1, 0],
    };
    let (x, w, b) = (up(&hx), up(&hw), up(&hb));
    let cy = c.conv_transpose2d_forward(&hx, &hw, Some(&hb), p).unwrap();
    let gy = g.conv_transpose2d_forward(&x, &w, Some(&b), p).unwrap();
    close("conv_t2d.fwd", &gy, &cy);

    let hdy = host(123, cy.shape());
    let dy = up(&hdy);
    let cg = c
        .conv_transpose2d_backward(&hx, &hw, Some(&hb), &hdy, p)
        .unwrap();
    let gg = g
        .conv_transpose2d_backward(&x, &w, Some(&b), &dy, p)
        .unwrap();
    close("conv_t2d.dx", &gg.input, &cg.input);
    close("conv_t2d.dw", &gg.weight, &cg.weight);
    close(
        "conv_t2d.db",
        gg.bias.as_ref().unwrap(),
        cg.bias.as_ref().unwrap(),
    );

    // No bias
    let cy0 = c.conv_transpose2d_forward(&hx, &hw, None, p).unwrap();
    let gy0 = g.conv_transpose2d_forward(&x, &w, None, p).unwrap();
    close("conv_t2d.nobias.fwd", &gy0, &cy0);
    let cg0 = c
        .conv_transpose2d_backward(&hx, &hw, None, &hdy, p)
        .unwrap();
    let gg0 = g.conv_transpose2d_backward(&x, &w, None, &dy, p).unwrap();
    close("conv_t2d.nobias.dx", &gg0.input, &cg0.input);
    close("conv_t2d.nobias.dw", &gg0.weight, &cg0.weight);
    assert!(gg0.bias.is_none());
}

#[test]
fn pooling_and_interpolate_edge_cases_match_cpu() {
    let g = gpu();
    let c = cpu();

    // Overlapping pooling kernel [3, 2], stride [2, 1]
    let hx = host(130, &[2, 3, 5, 5]);
    let x = up(&hx);
    let cm = c.max_pool2d_forward(&hx, [3, 2], [2, 1]).unwrap();
    let gm = g.max_pool2d_forward(&x, [3, 2], [2, 1]).unwrap();
    close("max_pool2d.overlap.fwd", &gm, &cm);
    let hdy_m = host(131, cm.shape());
    let dy_m = up(&hdy_m);
    close(
        "max_pool2d.overlap.bwd",
        &g.max_pool2d_backward(&x, &dy_m, [3, 2], [2, 1]).unwrap(),
        &c.max_pool2d_backward(&hx, &hdy_m, [3, 2], [2, 1]).unwrap(),
    );

    let ca = c.avg_pool2d_forward(&hx, [3, 2], [2, 1]).unwrap();
    let ga = g.avg_pool2d_forward(&x, [3, 2], [2, 1]).unwrap();
    close("avg_pool2d.overlap.fwd", &ga, &ca);
    close(
        "avg_pool2d.overlap.bwd",
        &g.avg_pool2d_backward(&x, &dy_m, [3, 2], [2, 1]).unwrap(),
        &c.avg_pool2d_backward(&hx, &hdy_m, [3, 2], [2, 1]).unwrap(),
    );

    // Bilinear interpolate: align_corners=true/false, upsample, downsample, 1x1
    for &align in &[false, true] {
        for &target in &[[7, 9], [2, 3], [1, 1]] {
            let cy = c.interpolate_bilinear_forward(&hx, target, align).unwrap();
            let gy = g.interpolate_bilinear_forward(&x, target, align).unwrap();
            close(&format!("interp.fwd.{align}.{target:?}"), &gy, &cy);
            let hdy = host(132, cy.shape());
            let dy = up(&hdy);
            close(
                &format!("interp.bwd.{align}.{target:?}"),
                &g.interpolate_bilinear_backward(&x, &dy, align).unwrap(),
                &c.interpolate_bilinear_backward(&hx, &hdy, align).unwrap(),
            );
        }
    }
}

#[test]
fn batch_norm_train_and_eval_match_cpu() {
    let g = gpu();
    let c = cpu();

    let hx = host(140, &[2, 4, 3, 3]);
    let hw = host(141, &[4]);
    let hb = host(142, &[4]);
    let hrm = host(143, &[4]);
    let hrv = Tensor::from_f32(&[0.5, 1.0, 1.5, 2.0], &[4], host_budget()).unwrap();
    let hdy = host(144, &[2, 4, 3, 3]);

    for &training in &[true, false] {
        let (x, w, b, rm, rv, dy) = (up(&hx), up(&hw), up(&hb), up(&hrm), up(&hrv), up(&hdy));
        let hrm_c = hrm.clone();
        let hrv_c = hrv.clone();
        let cf = c
            .batch_norm_forward(&hx, &hw, &hb, &hrm_c, &hrv_c, training, 0.1, 1e-5)
            .unwrap();
        let gf = g
            .batch_norm_forward(&x, &w, &b, &rm, &rv, training, 0.1, 1e-5)
            .unwrap();
        close(&format!("bn.fwd.out.{training}"), &gf.output, &cf.output);
        close(
            &format!("bn.fwd.mean.{training}"),
            &gf.saved_mean,
            &cf.saved_mean,
        );
        close(
            &format!("bn.fwd.invstd.{training}"),
            &gf.saved_invstd,
            &cf.saved_invstd,
        );
        close(&format!("bn.fwd.rm.{training}"), &rm, &hrm_c);
        close(&format!("bn.fwd.rv.{training}"), &rv, &hrv_c);

        let cb = c
            .batch_norm_backward(&hx, &hw, &cf.saved_mean, &cf.saved_invstd, &hdy, training)
            .unwrap();
        let gb = g
            .batch_norm_backward(&x, &w, &gf.saved_mean, &gf.saved_invstd, &dy, training)
            .unwrap();
        close(&format!("bn.bwd.dx.{training}"), &gb.input, &cb.input);
        close(&format!("bn.bwd.dw.{training}"), &gb.weight, &cb.weight);
        close(&format!("bn.bwd.db.{training}"), &gb.bias, &cb.bias);
    }
}

#[test]
fn general_attention_variants_match_cpu() {
    let g = gpu();
    let c = cpu();

    // Cross-attention (Tq=5 != Tk=7), GQA (Hq=4, Hkv=2), broadcast bias [1, 1, 5, 7], key_lens with empty row 0
    {
        let hq = host(150, &[2, 4, 5, 8]);
        let hk = host(151, &[2, 2, 7, 8]);
        let hv = host(152, &[2, 2, 7, 8]);
        let hbias = host(153, &[1, 1, 5, 7]);
        let hlens = host_u32(&[5, 0], &[2]);
        let hdy = host(154, &[2, 4, 5, 8]);
        let (q, k, v, bias, lens, dy) =
            (up(&hq), up(&hk), up(&hv), up(&hbias), up(&hlens), up(&hdy));
        let opts = AttentionOpts {
            scale: Some(1.0 / (8.0f32).sqrt()),
            causal: false,
            window: None,
            radius: None,
            bias: Some(&bias),
            key_lens: Some(&lens),
            cu_seqlens: None,
            mask: None,
            allow_neg_inf_bias: false,
        };
        let copts = AttentionOpts {
            bias: Some(&hbias),
            key_lens: Some(&hlens),
            ..opts
        };
        let (cy, clse) = c.attention_forward_saving(&hq, &hk, &hv, copts).unwrap();
        let (gy, glse) = g.attention_forward_saving(&q, &k, &v, opts).unwrap();
        close("attn.gqa_cross_empty.fwd", &gy, &cy);
        close("attn.gqa_cross_empty.lse", &glse, &clse);
        let cg = c
            .attention_backward(&hq, &hk, &hv, &cy, &clse, &hdy, copts, true)
            .unwrap();
        let gg = g
            .attention_backward(&q, &k, &v, &gy, &glse, &dy, opts, true)
            .unwrap();
        close("attn.gqa_cross_empty.dq", &gg.q, &cg.q);
        close("attn.gqa_cross_empty.dk", &gg.k, &cg.k);
        close("attn.gqa_cross_empty.dv", &gg.v, &cg.v);
        close(
            "attn.gqa_cross_empty.dbias",
            gg.bias.as_ref().unwrap(),
            cg.bias.as_ref().unwrap(),
        );
    }

    // Causal + sliding window = 3
    {
        let hq = host(155, &[2, 2, 6, 8]);
        let hk = host(156, &[2, 2, 6, 8]);
        let hv = host(157, &[2, 2, 6, 8]);
        let hdy = host(158, &[2, 2, 6, 8]);
        let (q, k, v, dy) = (up(&hq), up(&hk), up(&hv), up(&hdy));
        let opts = AttentionOpts {
            scale: Some(0.25),
            causal: true,
            window: Some(3),
            radius: None,
            bias: None,
            key_lens: None,
            cu_seqlens: None,
            mask: None,
            allow_neg_inf_bias: false,
        };
        let (cy, clse) = c.attention_forward_saving(&hq, &hk, &hv, opts).unwrap();
        let (gy, glse) = g.attention_forward_saving(&q, &k, &v, opts).unwrap();
        close("attn.causal_win.fwd", &gy, &cy);
        let cg = c
            .attention_backward(&hq, &hk, &hv, &cy, &clse, &hdy, opts, false)
            .unwrap();
        let gg = g
            .attention_backward(&q, &k, &v, &gy, &glse, &dy, opts, false)
            .unwrap();
        close("attn.causal_win.dq", &gg.q, &cg.q);
        close("attn.causal_win.dk", &gg.k, &cg.k);
        close("attn.causal_win.dv", &gg.v, &cg.v);
    }

    // Non-causal symmetric radius = 2 + 4D bias [B, H, Tq, Tk]
    {
        let hq = host(159, &[2, 2, 6, 8]);
        let hk = host(160, &[2, 2, 6, 8]);
        let hv = host(161, &[2, 2, 6, 8]);
        let hbias = host(162, &[2, 2, 6, 6]);
        let hdy = host(163, &[2, 2, 6, 8]);
        let (q, k, v, bias, dy) = (up(&hq), up(&hk), up(&hv), up(&hbias), up(&hdy));
        let opts = AttentionOpts {
            scale: Some(0.25),
            causal: false,
            window: None,
            radius: Some(2),
            bias: Some(&bias),
            key_lens: None,
            cu_seqlens: None,
            mask: None,
            allow_neg_inf_bias: false,
        };
        let copts = AttentionOpts {
            bias: Some(&hbias),
            ..opts
        };
        let (cy, clse) = c.attention_forward_saving(&hq, &hk, &hv, copts).unwrap();
        let (gy, glse) = g.attention_forward_saving(&q, &k, &v, opts).unwrap();
        close("attn.radius_bias.fwd", &gy, &cy);
        let cg = c
            .attention_backward(&hq, &hk, &hv, &cy, &clse, &hdy, copts, true)
            .unwrap();
        let gg = g
            .attention_backward(&q, &k, &v, &gy, &glse, &dy, opts, true)
            .unwrap();
        close("attn.radius_bias.dq", &gg.q, &cg.q);
        close("attn.radius_bias.dk", &gg.k, &cg.k);
        close("attn.radius_bias.dv", &gg.v, &cg.v);
        close(
            "attn.radius_bias.dbias",
            gg.bias.as_ref().unwrap(),
            cg.bias.as_ref().unwrap(),
        );
    }

    // Bf16 Q/K/V operands
    {
        let hq = c.to_bf16(&host(164, &[1, 2, 4, 8])).unwrap();
        let hk = c.to_bf16(&host(165, &[1, 2, 4, 8])).unwrap();
        let hv = c.to_bf16(&host(166, &[1, 2, 4, 8])).unwrap();
        let hdy = host(167, &[1, 2, 4, 8]);
        let (q, k, v, dy) = (up(&hq), up(&hk), up(&hv), up(&hdy));
        let opts = AttentionOpts::default();
        let (cy, clse) = c.attention_forward_saving(&hq, &hk, &hv, opts).unwrap();
        let (gy, glse) = g.attention_forward_saving(&q, &k, &v, opts).unwrap();
        close("attn.bf16.fwd", &gy, &cy);
        let cg = c
            .attention_backward(&hq, &hk, &hv, &cy, &clse, &hdy, opts, false)
            .unwrap();
        let gg = g
            .attention_backward(&q, &k, &v, &gy, &glse, &dy, opts, false)
            .unwrap();
        close("attn.bf16.dq", &gg.q, &cg.q);
        close("attn.bf16.dk", &gg.k, &cg.k);
        close("attn.bf16.dv", &gg.v, &cg.v);
    }
}

#[test]
fn linear_bias_bf16_and_f32_match_cpu() {
    let g = gpu();
    let c = cpu();

    let hx = c.to_bf16(&host(170, &[2, 3, 8])).unwrap();
    let hw = c.to_bf16(&host(171, &[6, 8])).unwrap();
    let hb = host(172, &[6]);
    let hdy = host(173, &[2, 3, 6]);
    let (x, w, b, dy) = (up(&hx), up(&hw), up(&hb), up(&hdy));

    let cy = c.linear_bias_forward(&hx, &hw, &hb).unwrap();
    let gy = g.linear_bias_forward(&x, &w, &b).unwrap();
    close("linear_bias.bf16.fwd", &gy, &cy);

    let cg = c.linear_bias_backward(&hx, &hw, &hb, &hdy).unwrap();
    let gg = g.linear_bias_backward(&x, &w, &b, &dy).unwrap();
    close("linear_bias.bf16.dx", &gg.input, &cg.input);
    close("linear_bias.bf16.dw", &gg.weight, &cg.weight);
    close("linear_bias.bf16.db", &gg.bias, &cg.bias);
}

#[test]
fn fill_dtypes_and_u32_embedding_bound() {
    let g = gpu();
    let c = cpu();

    // F32
    close(
        "fill.f32",
        &g.fill(&[3, 5], DType::F32, -2.25).unwrap(),
        &c.fill(&[3, 5], DType::F32, -2.25).unwrap(),
    );

    // Bf16 even & odd element counts
    for shape in [&[2, 4][..], &[3, 5][..]] {
        let gf = g.fill(shape, DType::Bf16, 1.5).unwrap();
        let cf = c.fill(shape, DType::Bf16, 1.5).unwrap();
        let gf32 = g.to_f32(&gf).unwrap();
        let cf32 = c.to_f32(&cf).unwrap();
        close(&format!("fill.bf16.{shape:?}"), &gf32, &cf32);
    }

    // U32 bound directly into embedding_forward (verifies bounded() metadata)
    let g_idx = g.fill(&[2, 3], DType::U32, 2.0).unwrap();
    let c_idx = c.fill(&[2, 3], DType::U32, 2.0).unwrap();
    let htab = host(180, &[5, 8]);
    let tab = up(&htab);
    close(
        "fill.u32.embedding",
        &g.embedding_forward(&tab, &g_idx).unwrap(),
        &c.embedding_forward(&htab, &c_idx).unwrap(),
    );
}

#[test]
fn layout_reduce_broadcast_l2_edge_cases_match_cpu() {
    let g = gpu();
    let c = cpu();

    // Concat & slice across axes 0, 1, 2
    let ha = host(190, &[2, 3, 4]);
    let hb = host(191, &[2, 3, 4]);
    let (a, b) = (up(&ha), up(&hb));
    for axis in 0..3 {
        let cc = c.concat(&[&ha, &hb], axis).unwrap();
        let gc = g.concat(&[&a, &b], axis).unwrap();
        close(&format!("concat.axis{axis}"), &gc, &cc);

        let cs = c.slice(&cc, axis, 1, 2).unwrap();
        let gs = g.slice(&gc, axis, 1, 2).unwrap();
        close(&format!("slice.axis{axis}"), &gs, &cs);

        let hdy = host(192, cs.shape());
        let dy = up(&hdy);
        close(
            &format!("slice_bwd.axis{axis}"),
            &g.slice_backward(&dy, cc.shape(), axis, 1).unwrap(),
            &c.slice_backward(&hdy, cc.shape(), axis, 1).unwrap(),
        );

        close(
            &format!("reduce_sum.axis{axis}"),
            &g.reduce_sum(&a, axis).unwrap(),
            &c.reduce_sum(&ha, axis).unwrap(),
        );
        close(
            &format!("reduce_mean.axis{axis}"),
            &g.reduce_mean(&a, axis).unwrap(),
            &c.reduce_mean(&ha, axis).unwrap(),
        );
        let hr = c.reduce_sum(&ha, axis).unwrap();
        let hdy_r = host(193, hr.shape());
        let dy_r = up(&hdy_r);
        close(
            &format!("reduce_sum_bwd.axis{axis}"),
            &g.reduce_sum_backward(&dy_r, ha.shape(), axis).unwrap(),
            &c.reduce_sum_backward(&hdy_r, ha.shape(), axis).unwrap(),
        );
        close(
            &format!("reduce_mean_bwd.axis{axis}"),
            &g.reduce_mean_backward(&dy_r, ha.shape(), axis).unwrap(),
            &c.reduce_mean_backward(&hdy_r, ha.shape(), axis).unwrap(),
        );
    }

    // Broadcast add/mul with multiple reduced axes on both sides: [2, 1, 4, 1] x [1, 3, 1, 5]
    let hba = host(194, &[2, 1, 4, 1]);
    let hbb = host(195, &[1, 3, 1, 5]);
    let hdy = host(196, &[2, 3, 4, 5]);
    let (ba, bb, dy) = (up(&hba), up(&hbb), up(&hdy));
    close(
        "bcast_add.fwd",
        &g.broadcast_add_forward(&ba, &bb).unwrap(),
        &c.broadcast_add_forward(&hba, &hbb).unwrap(),
    );
    let (cga, cgb) = c.broadcast_add_backward(&hba, &hbb, &hdy).unwrap();
    let (gga, ggb) = g.broadcast_add_backward(&ba, &bb, &dy).unwrap();
    close("bcast_add.bwd.a", &gga, &cga);
    close("bcast_add.bwd.b", &ggb, &cgb);

    close(
        "bcast_mul.fwd",
        &g.broadcast_mul_forward(&ba, &bb).unwrap(),
        &c.broadcast_mul_forward(&hba, &hbb).unwrap(),
    );
    let (cga, cgb) = c.broadcast_mul_backward(&hba, &hbb, &hdy).unwrap();
    let (gga, ggb) = g.broadcast_mul_backward(&ba, &bb, &dy).unwrap();
    close("bcast_mul.bwd.a", &gga, &cga);
    close("bcast_mul.bwd.b", &ggb, &cgb);

    // L2 normalize with a near-zero row (below eps) and normal row
    let hl2 = Tensor::from_f32(
        &[0.0, 0.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0],
        &[2, 4],
        host_budget(),
    )
    .unwrap();
    let hdy_l2 = host(197, &[2, 4]);
    let (l2, dy_l2) = (up(&hl2), up(&hdy_l2));
    close(
        "l2_norm.zero.fwd",
        &g.l2_normalize_forward(&l2, 1e-6).unwrap(),
        &c.l2_normalize_forward(&hl2, 1e-6).unwrap(),
    );
    close(
        "l2_norm.zero.bwd",
        &g.l2_normalize_backward(&l2, &dy_l2, 1e-6).unwrap(),
        &c.l2_normalize_backward(&hl2, &hdy_l2, 1e-6).unwrap(),
    );
}

#[test]
fn deferred_nonfinite_faults_across_128_bit_mask() {
    let g = &fresh();
    g.sync().unwrap();

    // Word 2 (Op(75)): layer_norm_forward
    let x_nan = with_nan(g, 200, &[2, 8]);
    let w8 = g.upload(&host(201, &[8])).unwrap();
    let b8 = g.upload(&host(202, &[8])).unwrap();
    let _ = g.layer_norm_forward(&x_nan, &w8, &b8, 1e-5).unwrap();
    assert_eq!(nonfinite_op(g.sync()), "layer_norm_forward");
    g.sync().unwrap();

    // Word 2 (Op(90)): conv2d_forward
    let img_nan = with_nan(g, 203, &[1, 2, 4, 4]);
    let cw = g.upload(&host(204, &[2, 2, 3, 3])).unwrap();
    let _ = g
        .conv2d_forward(&img_nan, &cw, None, Conv2dParams::new())
        .unwrap();
    assert_eq!(nonfinite_op(g.sync()), "conv2d_forward");
    g.sync().unwrap();

    // Word 3 (Op(98)): interpolate_bilinear_forward
    let _ = g
        .interpolate_bilinear_forward(&img_nan, [6, 6], false)
        .unwrap();
    assert_eq!(nonfinite_op(g.sync()), "interpolate_bilinear_forward");
    g.sync().unwrap();

    // Word 3 (Op(100)): rope_interleaved_forward ([B, T, H, D] with tables [T, D/2])
    let rx_nan = with_nan(g, 205, &[1, 2, 4, 8]);
    let tc = g.upload(&host(206, &[2, 4])).unwrap();
    let ts = g.upload(&host(207, &[2, 4])).unwrap();
    let _ = g.rope_interleaved_forward(&rx_nan, &tc, &ts).unwrap();
    assert_eq!(nonfinite_op(g.sync()), "rope_interleaved_forward");
    g.sync().unwrap();
}

#[test]
fn budget_enforcement_refuses_oversized_sam_ops() {
    // Tight budget: enough for tiny inputs, too small for a large output/scratch.
    let g = WgpuBackend::with_context(gpu().context().clone(), Budget::new(4096));
    assert!(matches!(
        g.fill(&[2048], DType::F32, 1.0),
        Err(OjasError::CapacityExceeded { .. })
    ));

    let x = g.upload(&host(210, &[1, 2, 8, 8])).unwrap(); // 512 B
    let w = g.upload(&host(211, &[32, 2, 3, 3])).unwrap(); // 2304 B
                                                           // Output [1, 32, 6, 6] = 4608 B > remaining budget
    assert!(matches!(
        g.conv2d_forward(&x, &w, None, Conv2dParams::new()),
        Err(OjasError::CapacityExceeded { .. })
    ));
}

#[test]
fn sam_backward_ops_are_bit_deterministic() {
    let g = gpu();

    // conv2d_backward
    let x = up(&host(220, &[2, 3, 5, 5]));
    let w = up(&host(221, &[4, 3, 3, 3]));
    let b = up(&host(222, &[4]));
    let dy = up(&host(223, &[2, 4, 3, 3]));
    let g1 = g
        .conv2d_backward(&x, &w, Some(&b), &dy, Conv2dParams::new())
        .unwrap();
    let g2 = g
        .conv2d_backward(&x, &w, Some(&b), &dy, Conv2dParams::new())
        .unwrap();
    bits_equal("conv2d.dx", &g1.input, &g2.input);
    bits_equal("conv2d.dw", &g1.weight, &g2.weight);
    bits_equal(
        "conv2d.db",
        g1.bias.as_ref().unwrap(),
        g2.bias.as_ref().unwrap(),
    );

    // conv_transpose2d_backward
    let tx = up(&host(224, &[2, 3, 3, 3]));
    let tw = up(&host(225, &[3, 4, 2, 2]));
    let tdy = up(&host(226, &[2, 4, 4, 4]));
    let g1 = g
        .conv_transpose2d_backward(&tx, &tw, Some(&b), &tdy, ConvTranspose2dParams::new())
        .unwrap();
    let g2 = g
        .conv_transpose2d_backward(&tx, &tw, Some(&b), &tdy, ConvTranspose2dParams::new())
        .unwrap();
    bits_equal("conv_t2d.dx", &g1.input, &g2.input);
    bits_equal("conv_t2d.dw", &g1.weight, &g2.weight);

    // max_pool2d_backward & avg_pool2d_backward
    let pdy = up(&host(227, &[2, 3, 2, 2]));
    bits_equal(
        "max_pool2d.bwd",
        &g.max_pool2d_backward(&x, &pdy, [3, 3], [2, 2]).unwrap(),
        &g.max_pool2d_backward(&x, &pdy, [3, 3], [2, 2]).unwrap(),
    );
    bits_equal(
        "avg_pool2d.bwd",
        &g.avg_pool2d_backward(&x, &pdy, [3, 3], [2, 2]).unwrap(),
        &g.avg_pool2d_backward(&x, &pdy, [3, 3], [2, 2]).unwrap(),
    );

    // interpolate_bilinear_backward
    let idy = up(&host(228, &[2, 3, 8, 8]));
    bits_equal(
        "interp.bwd",
        &g.interpolate_bilinear_backward(&x, &idy, false).unwrap(),
        &g.interpolate_bilinear_backward(&x, &idy, false).unwrap(),
    );

    // batch_norm_backward & group_norm_backward
    let bw = up(&host(229, &[3]));
    let bb = up(&host(230, &[3]));
    let rm = up(&host(231, &[3]));
    let rv = up(&Tensor::from_f32(&[1.0, 1.5, 2.0], &[3], host_budget()).unwrap());
    let bnf = g
        .batch_norm_forward(&x, &bw, &bb, &rm, &rv, true, 0.1, 1e-5)
        .unwrap();
    let bdy = up(&host(232, &[2, 3, 5, 5]));
    let bn1 = g
        .batch_norm_backward(&x, &bw, &bnf.saved_mean, &bnf.saved_invstd, &bdy, true)
        .unwrap();
    let bn2 = g
        .batch_norm_backward(&x, &bw, &bnf.saved_mean, &bnf.saved_invstd, &bdy, true)
        .unwrap();
    bits_equal("bn.dx", &bn1.input, &bn2.input);
    bits_equal("bn.dw", &bn1.weight, &bn2.weight);
    bits_equal("bn.db", &bn1.bias, &bn2.bias);

    let x4 = up(&host(233, &[2, 4, 4, 4]));
    let w4 = up(&host(234, &[4]));
    let b4 = up(&host(235, &[4]));
    let dy4 = up(&host(236, &[2, 4, 4, 4]));
    let gn1 = g.group_norm_backward(&x4, &w4, &b4, &dy4, 2, 1e-5).unwrap();
    let gn2 = g.group_norm_backward(&x4, &w4, &b4, &dy4, 2, 1e-5).unwrap();
    bits_equal("gn.dx", &gn1.input, &gn2.input);
    bits_equal("gn.dw", &gn1.weight, &gn2.weight);
    bits_equal("gn.db", &gn1.bias, &gn2.bias);

    // attention_backward
    let q = up(&host(237, &[2, 2, 5, 8]));
    let k = up(&host(238, &[2, 2, 5, 8]));
    let v = up(&host(239, &[2, 2, 5, 8]));
    let ady = up(&host(240, &[2, 2, 5, 8]));
    let opts = AttentionOpts {
        scale: Some(0.25),
        causal: true,
        window: None,
        radius: None,
        bias: None,
        key_lens: None,
        cu_seqlens: None,
        mask: None,
        allow_neg_inf_bias: false,
    };
    let (ay, alse) = g.attention_forward_saving(&q, &k, &v, opts).unwrap();
    let a1 = g
        .attention_backward(&q, &k, &v, &ay, &alse, &ady, opts, false)
        .unwrap();
    let a2 = g
        .attention_backward(&q, &k, &v, &ay, &alse, &ady, opts, false)
        .unwrap();
    bits_equal("attn.dq", &a1.q, &a2.q);
    bits_equal("attn.dk", &a1.k, &a2.k);
    bits_equal("attn.dv", &a1.v, &a2.v);
}

#[test]
fn e2e_mlp_training_matches_cpu() {
    let g = gpu();
    let c = cpu();

    let hx = host(300, &[4, 8]);
    let htarget = host(301, &[4, 4]);
    let mut cw1 = host(302, &[12, 8]);
    let mut cb1 = host(303, &[12]);
    let mut cw2 = host(304, &[4, 12]);
    let mut cb2 = host(305, &[4]);

    let gx = up(&hx);
    let gtarget = up(&htarget);
    let mut gw1 = up(&cw1);
    let mut gb1 = up(&cb1);
    let mut gw2 = up(&cw2);
    let mut gb2 = up(&cb2);

    let lr = 0.05;
    for _ in 0..3 {
        // CPU step
        let ch1 = c.linear_bias_forward(&hx, &cw1, &cb1).unwrap();
        let ca1 = c.relu_forward(&ch1).unwrap();
        let cy = c.linear_bias_forward(&ca1, &cw2, &cb2).unwrap();
        let cdiff = sub(&c, &cy, &htarget);
        let cg2 = c.linear_bias_backward(&ca1, &cw2, &cb2, &cdiff).unwrap();
        let cda1 = c.relu_backward(&ch1, &cg2.input).unwrap();
        let cg1 = c.linear_bias_backward(&hx, &cw1, &cb1, &cda1).unwrap();
        sgd_step(&c, &mut cw1, &cg1.weight, lr);
        sgd_step(&c, &mut cb1, &cg1.bias, lr);
        sgd_step(&c, &mut cw2, &cg2.weight, lr);
        sgd_step(&c, &mut cb2, &cg2.bias, lr);

        // WGPU step
        let gh1 = g.linear_bias_forward(&gx, &gw1, &gb1).unwrap();
        let ga1 = g.relu_forward(&gh1).unwrap();
        let gy = g.linear_bias_forward(&ga1, &gw2, &gb2).unwrap();
        let gdiff = sub(g, &gy, &gtarget);
        let gg2 = g.linear_bias_backward(&ga1, &gw2, &gb2, &gdiff).unwrap();
        let gda1 = g.relu_backward(&gh1, &gg2.input).unwrap();
        let gg1 = g.linear_bias_backward(&gx, &gw1, &gb1, &gda1).unwrap();
        sgd_step(g, &mut gw1, &gg1.weight, lr);
        sgd_step(g, &mut gb1, &gg1.bias, lr);
        sgd_step(g, &mut gw2, &gg2.weight, lr);
        sgd_step(g, &mut gb2, &gg2.bias, lr);
    }

    close("e2e.mlp.w1", &gw1, &cw1);
    close("e2e.mlp.b1", &gb1, &cb1);
    close("e2e.mlp.w2", &gw2, &cw2);
    close("e2e.mlp.b2", &gb2, &cb2);
}

#[test]
fn e2e_cnn_training_matches_cpu() {
    let g = gpu();
    let c = cpu();

    let hx = host(310, &[2, 3, 6, 6]);
    let htarget = host(311, &[2, 4, 2, 2]);
    let mut cw = host(312, &[4, 3, 3, 3]);
    let mut cb = host(313, &[4]);
    let mut cbnw = host(314, &[4]);
    let mut cbnb = host(315, &[4]);
    let crm = host(316, &[4]);
    let crv = Tensor::from_f32(&[1.0, 1.0, 1.0, 1.0], &[4], host_budget()).unwrap();

    let gx = up(&hx);
    let gtarget = up(&htarget);
    let mut gw = up(&cw);
    let mut gb = up(&cb);
    let mut gbnw = up(&cbnw);
    let mut gbnb = up(&cbnb);
    let grm = up(&crm);
    let grv = up(&crv);

    let p = Conv2dParams {
        stride: [1, 1],
        padding: [1, 1],
        dilation: [1, 1],
        groups: 1,
    };
    let lr = 0.02;
    for _ in 0..3 {
        // CPU
        let cc = c.conv2d_forward(&hx, &cw, Some(&cb), p).unwrap();
        let cbn = c
            .batch_norm_forward(&cc, &cbnw, &cbnb, &crm, &crv, true, 0.1, 1e-5)
            .unwrap();
        let cr = c.relu_forward(&cbn.output).unwrap();
        let cp = c.max_pool2d_forward(&cr, [3, 3], [3, 3]).unwrap();
        let cdiff = sub(&c, &cp, &htarget);
        let cdp = c.max_pool2d_backward(&cr, &cdiff, [3, 3], [3, 3]).unwrap();
        let cdr = c.relu_backward(&cbn.output, &cdp).unwrap();
        let cdbn = c
            .batch_norm_backward(&cc, &cbnw, &cbn.saved_mean, &cbn.saved_invstd, &cdr, true)
            .unwrap();
        let cdc = c
            .conv2d_backward(&hx, &cw, Some(&cb), &cdbn.input, p)
            .unwrap();
        sgd_step(&c, &mut cw, &cdc.weight, lr);
        sgd_step(&c, &mut cb, cdc.bias.as_ref().unwrap(), lr);
        sgd_step(&c, &mut cbnw, &cdbn.weight, lr);
        sgd_step(&c, &mut cbnb, &cdbn.bias, lr);

        // WGPU
        let gc = g.conv2d_forward(&gx, &gw, Some(&gb), p).unwrap();
        let gbn = g
            .batch_norm_forward(&gc, &gbnw, &gbnb, &grm, &grv, true, 0.1, 1e-5)
            .unwrap();
        let gr = g.relu_forward(&gbn.output).unwrap();
        let gp = g.max_pool2d_forward(&gr, [3, 3], [3, 3]).unwrap();
        let gdiff = sub(g, &gp, &gtarget);
        let gdp = g.max_pool2d_backward(&gr, &gdiff, [3, 3], [3, 3]).unwrap();
        let gdr = g.relu_backward(&gbn.output, &gdp).unwrap();
        let gdbn = g
            .batch_norm_backward(&gc, &gbnw, &gbn.saved_mean, &gbn.saved_invstd, &gdr, true)
            .unwrap();
        let gdc = g
            .conv2d_backward(&gx, &gw, Some(&gb), &gdbn.input, p)
            .unwrap();
        sgd_step(g, &mut gw, &gdc.weight, lr);
        sgd_step(g, &mut gb, gdc.bias.as_ref().unwrap(), lr);
        sgd_step(g, &mut gbnw, &gdbn.weight, lr);
        sgd_step(g, &mut gbnb, &gdbn.bias, lr);
    }

    close("e2e.cnn.w", &gw, &cw);
    close("e2e.cnn.b", &gb, &cb);
    close("e2e.cnn.bnw", &gbnw, &cbnw);
    close("e2e.cnn.bnb", &gbnb, &cbnb);
    close("e2e.cnn.rm", &grm, &crm);
    close("e2e.cnn.rv", &grv, &crv);
}

#[test]
fn e2e_transformer_block_training_matches_cpu() {
    let g = gpu();
    let c = cpu();

    // [B=2, T=4, D=8], H=2, Dh=4
    let hx = host(320, &[2, 4, 8]);
    let htarget = host(321, &[2, 4, 8]);
    let mut clnw = host(322, &[8]);
    let mut clnb = host(323, &[8]);
    let mut cwo = host(324, &[8, 8]);
    let mut cbo = host(325, &[8]);
    let mut cwf = host(326, &[8, 8]);
    let mut cbf = host(327, &[8]);

    let gx = up(&hx);
    let gtarget = up(&htarget);
    let mut glnw = up(&clnw);
    let mut glnb = up(&clnb);
    let mut gwo = up(&cwo);
    let mut gbo = up(&cbo);
    let mut gwf = up(&cwf);
    let mut gbf = up(&cbf);

    let opts = AttentionOpts {
        scale: Some(0.5),
        causal: false,
        window: None,
        radius: None,
        bias: None,
        key_lens: None,
        cu_seqlens: None,
        mask: None,
        allow_neg_inf_bias: false,
    };
    let lr = 0.03;
    for _ in 0..3 {
        // CPU
        let cln = c.layer_norm_forward(&hx, &clnw, &clnb, 1e-5).unwrap();
        let cqkv = c
            .permute(&cln.reshape(&[2, 4, 2, 4]).unwrap(), &[0, 2, 1, 3])
            .unwrap();
        let (ca, clse) = c
            .attention_forward_saving(&cqkv, &cqkv, &cqkv, opts)
            .unwrap();
        let cat = c
            .permute(&ca, &[0, 2, 1, 3])
            .unwrap()
            .reshape(&[2, 4, 8])
            .unwrap();
        let cproj = c.linear_bias_forward(&cat, &cwo, &cbo).unwrap();
        let cres = c.residual_add_forward(&hx, &cproj).unwrap();
        let cgelu = c.gelu_erf_forward(&cres).unwrap();
        let cy = c.linear_bias_forward(&cgelu, &cwf, &cbf).unwrap();

        let cdiff = sub(&c, &cy, &htarget);
        let cg_f = c.linear_bias_backward(&cgelu, &cwf, &cbf, &cdiff).unwrap();
        let cd_res = c.gelu_erf_backward(&cres, &cg_f.input).unwrap();
        let cg_o = c.linear_bias_backward(&cat, &cwo, &cbo, &cd_res).unwrap();
        let cda = c
            .permute(&cg_o.input.reshape(&[2, 4, 2, 4]).unwrap(), &[0, 2, 1, 3])
            .unwrap();
        let cg_a = c
            .attention_backward(&cqkv, &cqkv, &cqkv, &ca, &clse, &cda, opts, false)
            .unwrap();
        let cdqkv = c
            .residual_add_forward(&c.residual_add_forward(&cg_a.q, &cg_a.k).unwrap(), &cg_a.v)
            .unwrap();
        let cdln = c
            .permute(&cdqkv, &[0, 2, 1, 3])
            .unwrap()
            .reshape(&[2, 4, 8])
            .unwrap();
        let cg_ln = c
            .layer_norm_backward(&hx, &clnw, &clnb, &cdln, 1e-5)
            .unwrap();

        sgd_step(&c, &mut clnw, &cg_ln.weight, lr);
        sgd_step(&c, &mut clnb, &cg_ln.bias, lr);
        sgd_step(&c, &mut cwo, &cg_o.weight, lr);
        sgd_step(&c, &mut cbo, &cg_o.bias, lr);
        sgd_step(&c, &mut cwf, &cg_f.weight, lr);
        sgd_step(&c, &mut cbf, &cg_f.bias, lr);

        // WGPU
        let gln = g.layer_norm_forward(&gx, &glnw, &glnb, 1e-5).unwrap();
        let gqkv = g
            .permute(&gln.reshape(&[2, 4, 2, 4]).unwrap(), &[0, 2, 1, 3])
            .unwrap();
        let (ga, glse) = g
            .attention_forward_saving(&gqkv, &gqkv, &gqkv, opts)
            .unwrap();
        let gat = g
            .permute(&ga, &[0, 2, 1, 3])
            .unwrap()
            .reshape(&[2, 4, 8])
            .unwrap();
        let gproj = g.linear_bias_forward(&gat, &gwo, &gbo).unwrap();
        let gres = g.residual_add_forward(&gx, &gproj).unwrap();
        let ggelu = g.gelu_erf_forward(&gres).unwrap();
        let gy = g.linear_bias_forward(&ggelu, &gwf, &gbf).unwrap();

        let gdiff = sub(g, &gy, &gtarget);
        let gg_f = g.linear_bias_backward(&ggelu, &gwf, &gbf, &gdiff).unwrap();
        let gd_res = g.gelu_erf_backward(&gres, &gg_f.input).unwrap();
        let gg_o = g.linear_bias_backward(&gat, &gwo, &gbo, &gd_res).unwrap();
        let gda = g
            .permute(&gg_o.input.reshape(&[2, 4, 2, 4]).unwrap(), &[0, 2, 1, 3])
            .unwrap();
        let gg_a = g
            .attention_backward(&gqkv, &gqkv, &gqkv, &ga, &glse, &gda, opts, false)
            .unwrap();
        let gdqkv = g
            .residual_add_forward(&g.residual_add_forward(&gg_a.q, &gg_a.k).unwrap(), &gg_a.v)
            .unwrap();
        let gdln = g
            .permute(&gdqkv, &[0, 2, 1, 3])
            .unwrap()
            .reshape(&[2, 4, 8])
            .unwrap();
        let gg_ln = g
            .layer_norm_backward(&gx, &glnw, &glnb, &gdln, 1e-5)
            .unwrap();

        sgd_step(g, &mut glnw, &gg_ln.weight, lr);
        sgd_step(g, &mut glnb, &gg_ln.bias, lr);
        sgd_step(g, &mut gwo, &gg_o.weight, lr);
        sgd_step(g, &mut gbo, &gg_o.bias, lr);
        sgd_step(g, &mut gwf, &gg_f.weight, lr);
        sgd_step(g, &mut gbf, &gg_f.bias, lr);
    }

    close("e2e.tx.lnw", &glnw, &clnw);
    close("e2e.tx.lnb", &glnb, &clnb);
    close("e2e.tx.wo", &gwo, &cwo);
    close("e2e.tx.bo", &gbo, &cbo);
    close("e2e.tx.wf", &gwf, &cwf);
    close("e2e.tx.bf", &gbf, &cbf);
}

#[test]
fn large_finite_norm_and_gelu_tanh_parity_matches_cpu() {
    let g = &fresh();
    let c = cpu();
    let t = |vals: &[f32], shape: &[usize]| Tensor::from_f32(vals, shape, host_budget()).unwrap();
    let up_f = |x: &Tensor| g.upload(x).unwrap();
    let down_f = |x: &Tensor| g.download(x).unwrap().to_f32_vec().unwrap();

    // 1. L2 normalize forward & backward on [2e19, 2e19] (and mixed shared workgroup).
    {
        let hx = t(&[2.0e19, 2.0e19], &[1, 2]);
        let hdy = t(&[1.0, 0.0], &[1, 2]);
        let cy = c.l2_normalize_forward(&hx, 1e-6).unwrap();
        let cdx = c.l2_normalize_backward(&hx, &hdy, 1e-6).unwrap();
        let gy = g.l2_normalize_forward(&up_f(&hx), 1e-6).unwrap();
        let gdx = g
            .l2_normalize_backward(&up_f(&hx), &up_f(&hdy), 1e-6)
            .unwrap();
        g.sync().expect("l2_normalize large finite must not fault");
        close_vec("l2.large.fwd", &down_f(&gy), &cy.to_f32_vec().unwrap());
        let got_dx = down_f(&gdx);
        let want_dx = cdx.to_f32_vec().unwrap();
        close_vec("l2.large.bwd", &got_dx, &want_dx);
        assert!(
            got_dx.iter().all(|v| v.is_finite() && *v != 0.0),
            "l2_normalize_backward must return non-zero finite gradients: {got_dx:?}"
        );

        // Mixed normal + overflowing rows sharing a workgroup.
        let hx_mix = t(
            &[1.0, 2.0, -3.0, 4.0, 2.0e19, -2.0e19, 3.0e19, -1.0e19],
            &[2, 4],
        );
        let hdy_mix = t(&[0.5, -0.25, 1.0, 0.75, 1.0, 0.0, -0.5, 0.25], &[2, 4]);
        let cy_mix = c.l2_normalize_forward(&hx_mix, 1e-6).unwrap();
        let cdx_mix = c.l2_normalize_backward(&hx_mix, &hdy_mix, 1e-6).unwrap();
        let gy_mix = g.l2_normalize_forward(&up_f(&hx_mix), 1e-6).unwrap();
        let gdx_mix = g
            .l2_normalize_backward(&up_f(&hx_mix), &up_f(&hdy_mix), 1e-6)
            .unwrap();
        g.sync().expect("l2_normalize mixed rows must not fault");
        close_vec(
            "l2.mixed.fwd",
            &down_f(&gy_mix),
            &cy_mix.to_f32_vec().unwrap(),
        );
        close_vec(
            "l2.mixed.bwd",
            &down_f(&gdx_mix),
            &cdx_mix.to_f32_vec().unwrap(),
        );
    }

    // 2. LayerNorm forward & backward on large finite inputs (including shared workgroup).
    {
        let hx = t(
            &[-2.0e19, 2.0e19, -1.0e19, 3.0e19, 0.5, -0.25, 1.5, -0.75],
            &[2, 4],
        );
        let hw = t(&[1.2, 0.8, 1.5, 0.5], &[4]);
        let hb = t(&[0.1, -0.2, 0.3, -0.1], &[4]);
        let hdy = t(&[0.5, -0.5, 1.0, -0.25, 0.3, 0.7, -0.4, 0.2], &[2, 4]);
        let cy = c.layer_norm_forward(&hx, &hw, &hb, 1e-5).unwrap();
        let cg = c.layer_norm_backward(&hx, &hw, &hb, &hdy, 1e-5).unwrap();
        let gy = g
            .layer_norm_forward(&up_f(&hx), &up_f(&hw), &up_f(&hb), 1e-5)
            .unwrap();
        let gg = g
            .layer_norm_backward(&up_f(&hx), &up_f(&hw), &up_f(&hb), &up_f(&hdy), 1e-5)
            .unwrap();
        g.sync().expect("layer_norm large finite must not fault");
        close_vec("ln.large.fwd", &down_f(&gy), &cy.to_f32_vec().unwrap());
        close_vec(
            "ln.large.dx",
            &down_f(&gg.input),
            &cg.input.to_f32_vec().unwrap(),
        );
        close_vec(
            "ln.large.dw",
            &down_f(&gg.weight),
            &cg.weight.to_f32_vec().unwrap(),
        );
        close_vec(
            "ln.large.db",
            &down_f(&gg.bias),
            &cg.bias.to_f32_vec().unwrap(),
        );
    }

    // 3. BatchNorm2d moderate-element overflow (±1e19 across 4 elements: 4 * 1e38 > f32::MAX)
    //    and multi-chunk reduction (count > 4096).
    {
        let hx = t(&[1.0e19, -1.0e19, 1.0e19, -1.0e19], &[2, 1, 1, 2]);
        let hw = t(&[1.0], &[1]);
        let hb = t(&[0.0], &[1]);
        let hrm = t(&[0.0], &[1]);
        let hrv = t(&[1.0], &[1]);
        let co = c
            .batch_norm_forward(&hx, &hw, &hb, &hrm, &hrv, true, 0.1, 1e-5)
            .unwrap();
        let go = g
            .batch_norm_forward(
                &up_f(&hx),
                &up_f(&hw),
                &up_f(&hb),
                &up_f(&hrm),
                &up_f(&hrv),
                true,
                0.1,
                1e-5,
            )
            .unwrap();
        g.sync().expect("batch_norm ±1e19 x 4 must not fault");
        close_vec(
            "bn.mod_ovf.y",
            &down_f(&go.output),
            &co.output.to_f32_vec().unwrap(),
        );
        close_vec(
            "bn.mod_ovf.invstd",
            &down_f(&go.saved_invstd),
            &co.saved_invstd.to_f32_vec().unwrap(),
        );
        close_vec(
            "bn.mod_ovf.rv",
            &down_f(&go.running.as_ref().unwrap().var),
            &co.running.as_ref().unwrap().var.to_f32_vec().unwrap(),
        );

        // Multi-chunk BatchNorm (1 x 1 x 64 x 65 = 4160 > 4096 => chunks = 2) with ±2e19.
        let count = 64 * 65;
        let big_bn: Vec<f32> = (0..count)
            .map(|i| {
                if i < 4096 {
                    if i % 2 == 0 {
                        1.0e19
                    } else {
                        -1.0e19
                    }
                } else if i % 2 == 0 {
                    2.0e19
                } else {
                    -2.0e19
                }
            })
            .collect();
        let hx_mc = t(&big_bn, &[1, 1, 64, 65]);
        let co_mc = c
            .batch_norm_forward(&hx_mc, &hw, &hb, &hrm, &hrv, true, 0.1, 1e-5)
            .unwrap();
        let go_mc = g
            .batch_norm_forward(
                &up_f(&hx_mc),
                &up_f(&hw),
                &up_f(&hb),
                &up_f(&hrm),
                &up_f(&hrv),
                true,
                0.1,
                1e-5,
            )
            .unwrap();
        g.sync()
            .expect("batch_norm multi-chunk ±2e19 must not fault");
        close_vec(
            "bn.mc.y",
            &down_f(&go_mc.output),
            &co_mc.output.to_f32_vec().unwrap(),
        );
        close_vec(
            "bn.mc.invstd",
            &down_f(&go_mc.saved_invstd),
            &co_mc.saved_invstd.to_f32_vec().unwrap(),
        );
        close_vec(
            "bn.mc.rv",
            &down_f(&go_mc.running.as_ref().unwrap().var),
            &co_mc.running.as_ref().unwrap().var.to_f32_vec().unwrap(),
        );
    }

    // 4. GroupNorm forward & backward on large finite inputs (single-chunk and multi-chunk).
    {
        let hx = t(
            &[-2.0e19, 2.0e19, -1.0e19, 3.0e19, 0.5, -0.5, 1.5, -1.5],
            &[1, 2, 2, 2],
        );
        let hw = t(&[1.2, 0.8], &[2]);
        let hb = t(&[0.1, -0.2], &[2]);
        let hdy = t(
            &[0.5, -0.5, 1.0, -0.25, 0.25, 0.5, -0.75, 0.1],
            &[1, 2, 2, 2],
        );
        let cy = c.group_norm_forward(&hx, &hw, &hb, 2, 1e-5).unwrap();
        let cg = c.group_norm_backward(&hx, &hw, &hb, &hdy, 2, 1e-5).unwrap();
        let gy = g
            .group_norm_forward(&up_f(&hx), &up_f(&hw), &up_f(&hb), 2, 1e-5)
            .unwrap();
        let gg = g
            .group_norm_backward(&up_f(&hx), &up_f(&hw), &up_f(&hb), &up_f(&hdy), 2, 1e-5)
            .unwrap();
        g.sync().expect("group_norm large finite must not fault");
        close_vec("gn.large.fwd", &down_f(&gy), &cy.to_f32_vec().unwrap());
        close_vec(
            "gn.large.dx",
            &down_f(&gg.input),
            &cg.input.to_f32_vec().unwrap(),
        );
        close_vec(
            "gn.large.dw",
            &down_f(&gg.weight),
            &cg.weight.to_f32_vec().unwrap(),
        );
        close_vec(
            "gn.large.db",
            &down_f(&gg.bias),
            &cg.bias.to_f32_vec().unwrap(),
        );

        // Multi-chunk GroupNorm (group_size = 4160 > 4096 => chunks = 2).
        let gs = 64 * 65;
        let big_gn: Vec<f32> = (0..gs)
            .map(|i| {
                let mag = if i < 4096 { 1.0e19 } else { 2.0e19 };
                if i % 2 == 0 {
                    mag
                } else {
                    -mag
                }
            })
            .collect();
        let hx_mc = t(&big_gn, &[1, 1, 64, 65]);
        let hw1 = t(&[1.0], &[1]);
        let hb1 = t(&[0.0], &[1]);
        let cy_mc = c.group_norm_forward(&hx_mc, &hw1, &hb1, 1, 1e-5).unwrap();
        let gy_mc = g
            .group_norm_forward(&up_f(&hx_mc), &up_f(&hw1), &up_f(&hb1), 1, 1e-5)
            .unwrap();
        g.sync().expect("group_norm multi-chunk must not fault");
        close_vec("gn.mc.fwd", &down_f(&gy_mc), &cy_mc.to_f32_vec().unwrap());
    }

    // 5. ChannelLayerNorm forward & backward on large finite inputs.
    {
        // Shape [1, 4, 1, 2]: position 0 has large finite values, position 1 has normal values.
        let hx = t(
            &[
                -2.0e19, 0.5, // c=0
                2.0e19, -0.25, // c=1
                -1.0e19, 1.5, // c=2
                3.0e19, -0.75, // c=3
            ],
            &[1, 4, 1, 2],
        );
        let hw = t(&[1.2, 0.8, 1.5, 0.5], &[4]);
        let hb = t(&[0.1, -0.2, 0.3, -0.1], &[4]);
        let hdy = t(&[0.5, 0.3, -0.5, 0.7, 1.0, -0.4, -0.25, 0.2], &[1, 4, 1, 2]);
        let cy = c.channel_layer_norm_forward(&hx, &hw, &hb, 1e-5).unwrap();
        let cg = c
            .channel_layer_norm_backward(&hx, &hw, &hb, &hdy, 1e-5)
            .unwrap();
        let gy = g
            .channel_layer_norm_forward(&up_f(&hx), &up_f(&hw), &up_f(&hb), 1e-5)
            .unwrap();
        let gg = g
            .channel_layer_norm_backward(&up_f(&hx), &up_f(&hw), &up_f(&hb), &up_f(&hdy), 1e-5)
            .unwrap();
        g.sync()
            .expect("channel_layer_norm large finite must not fault");
        close_vec("cln.large.fwd", &down_f(&gy), &cy.to_f32_vec().unwrap());
        close_vec(
            "cln.large.dx",
            &down_f(&gg.input),
            &cg.input.to_f32_vec().unwrap(),
        );
        close_vec(
            "cln.large.dw",
            &down_f(&gg.weight),
            &cg.weight.to_f32_vec().unwrap(),
        );
        close_vec(
            "cln.large.db",
            &down_f(&gg.bias),
            &cg.bias.to_f32_vec().unwrap(),
        );
    }

    // 6. GELU-tanh backward on saturated large finite inputs.
    {
        let hx = t(
            &[2.0e19, -2.0e19, 1.0e30, -1.0e30, 12.0, -12.0, 0.5, -0.5],
            &[8],
        );
        let hdy = t(&[1.5, -2.0, 0.75, 3.0, -1.25, 2.5, 0.8, -0.4], &[8]);
        let cdx = c.gelu_tanh_backward(&hx, &hdy).unwrap();
        let gdx = g.gelu_tanh_backward(&up_f(&hx), &up_f(&hdy)).unwrap();
        g.sync()
            .expect("gelu_tanh_backward large finite must not fault");
        close_vec(
            "gelu_tanh.large.bwd",
            &down_f(&gdx),
            &cdx.to_f32_vec().unwrap(),
        );
    }
}

#[test]
fn l2_norm_bwd_and_bn_running_var_report_real_nonfinite_faults() {
    let g = &fresh();
    let c = cpu();
    let t = |vals: &[f32], shape: &[usize]| Tensor::from_f32(vals, shape, host_budget()).unwrap();

    // Real +inf and NaN in l2_normalize_backward must always set the fault bit.
    for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        for dy_vals in [[1.0f32, 0.0], [0.0, 0.0]] {
            let x = g.upload(&t(&[bad, 1.0], &[1, 2])).unwrap();
            let dy = g.upload(&t(&dy_vals, &[1, 2])).unwrap();
            let _ = g.l2_normalize_backward(&x, &dy, 1e-6).unwrap();
            assert_eq!(
                nonfinite_op(g.sync()),
                "l2_normalize_backward",
                "l2_normalize_backward must fault on x=[{bad:?}, 1.0], dy={dy_vals:?}"
            );
            g.sync().expect("fault reported once");
        }
    }

    // Real running_var overflow in batch_norm_forward must still raise NonFinite, matching CPU.
    let hx = t(&[1.0e20, -1.0e20, 1.0e20, -1.0e20], &[2, 1, 1, 2]);
    let hw = t(&[1.0], &[1]);
    let hb = t(&[0.0], &[1]);
    let hrm = t(&[0.0], &[1]);
    let hrv = t(&[1.0], &[1]);
    assert!(matches!(
        c.batch_norm_forward(&hx, &hw, &hb, &hrm, &hrv, true, 0.1, 1e-5),
        Err(OjasError::NonFinite {
            op: "batch_norm_forward"
        })
    ));
    let _ = g
        .batch_norm_forward(
            &g.upload(&hx).unwrap(),
            &g.upload(&hw).unwrap(),
            &g.upload(&hb).unwrap(),
            &g.upload(&hrm).unwrap(),
            &g.upload(&hrv).unwrap(),
            true,
            0.1,
            1e-5,
        )
        .unwrap();
    assert_eq!(nonfinite_op(g.sync()), "batch_norm_forward");
    g.sync().expect("fault reported once");

    // gelu_tanh_backward must still raise NonFinite on actual Inf/NaN even with |v| >= 12.0 guard.
    for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let x = g.upload(&t(&[bad, 1.0], &[2])).unwrap();
        let dy = g.upload(&t(&[1.0, 1.0], &[2])).unwrap();
        let _ = g.gelu_tanh_backward(&x, &dy).unwrap();
        assert_eq!(nonfinite_op(g.sync()), "gelu_tanh_backward");
        g.sync().expect("fault reported once");
    }
}

#[test]
fn wgpu_attention_neg_inf_bias_masking_parity_and_faults() {
    let g = gpu();
    let c = cpu();
    let (b, h, hkv, tq, tk, d) = (1, 4, 2, 5, 5, 8);
    let hq = host(901, &[b, h, tq, d]);
    let hk = host(902, &[b, hkv, tk, d]);
    let hv = host(903, &[b, hkv, tk, d]);
    let hdy = host(904, &[b, h, tq, d]);
    // Branched mask with row 4 completely masked (-inf).
    let mut mask = vec![f32::NEG_INFINITY; tq * tk];
    mask[0] = 0.0;
    mask[tk] = 0.0;
    mask[tk + 1] = 0.1;
    mask[2 * tk] = 0.0;
    mask[2 * tk + 2] = -0.2;
    mask[3 * tk] = 0.0;
    mask[3 * tk + 1] = 0.05;
    mask[3 * tk + 3] = 0.2;
    let budget = Budget::new(16 * 1024 * 1024);
    let hbias = Tensor::from_f32(&mask, &[1, 1, tq, tk], &budget).unwrap();

    let q = g.upload(&hq).unwrap();
    let k = g.upload(&hk).unwrap();
    let v = g.upload(&hv).unwrap();
    let dy = g.upload(&hdy).unwrap();
    let bias = g.upload(&hbias).unwrap();

    // 1. Default allow_neg_inf_bias = false faults on -inf.
    let def_opts = AttentionOpts {
        bias: Some(&bias),
        ..AttentionOpts::default()
    };
    let _ = g.attention_forward(&q, &k, &v, def_opts).unwrap();
    assert!(matches!(g.sync(), Err(OjasError::NonFinite { .. })));
    g.sync().expect("fault reported once");

    // 2. Opt-in allow_neg_inf_bias = true matches CPU for forward, lse, and backward (including dbias).
    let copts = AttentionOpts {
        bias: Some(&hbias),
        allow_neg_inf_bias: true,
        ..AttentionOpts::default()
    };
    let gopts = AttentionOpts {
        bias: Some(&bias),
        allow_neg_inf_bias: true,
        ..AttentionOpts::default()
    };
    let (cy, clse) = c.attention_forward_saving(&hq, &hk, &hv, copts).unwrap();
    let (gy, glse) = g.attention_forward_saving(&q, &k, &v, gopts).unwrap();
    close("neg_inf_bias.fwd", &gy, &cy);
    close("neg_inf_bias.lse", &glse, &clse);

    let cg = c
        .attention_backward(&hq, &hk, &hv, &cy, &clse, &hdy, copts, true)
        .unwrap();
    let gg = g
        .attention_backward(&q, &k, &v, &gy, &glse, &dy, gopts, true)
        .unwrap();
    close("neg_inf_bias.dq", &gg.q, &cg.q);
    close("neg_inf_bias.dk", &gg.k, &cg.k);
    close("neg_inf_bias.dv", &gg.v, &cg.v);
    close(
        "neg_inf_bias.dbias",
        gg.bias.as_ref().unwrap(),
        cg.bias.as_ref().unwrap(),
    );

    // 3. NaN and +inf still fault even when allow_neg_inf_bias = true (including masked-out causal positions).
    for bad in [f32::NAN, f32::INFINITY] {
        let mut bad_mask = mask.clone();
        bad_mask[1] = bad;
        let gbad = g
            .upload(&Tensor::from_f32(&bad_mask, &[1, 1, tq, tk], &budget).unwrap())
            .unwrap();
        let bad_opts = AttentionOpts {
            causal: true,
            bias: Some(&gbad),
            allow_neg_inf_bias: true,
            ..AttentionOpts::default()
        };
        let _ = g.attention_forward(&q, &k, &v, bad_opts).unwrap();
        assert!(matches!(g.sync(), Err(OjasError::NonFinite { .. })));
        g.sync().expect("fault reported once");
    }
}
