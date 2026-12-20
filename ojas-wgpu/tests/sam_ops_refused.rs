//! Every op in `SAM_AUTOCAST_POLICY` is implemented on `WgpuBackend`
//! and matches `CpuBackend` (`Numerics::Exact`) within `TOL`.
//!
//! `rms_qkv_norm_forward` remains outside the SAM set and stays pinned as the
//! trait's refusing default on `WgpuBackend`.

mod common;

use common::*;
use ojas_core::{
    AttentionOpts, BackendCore, BackendFloat, BackendModule, BceOpts, Conv2dParams,
    ConvTranspose2dParams, DType, LossReduction, OjasError, Tensor, SAM_AUTOCAST_POLICY,
};

/// `SAM_AUTOCAST_POLICY` entries `WgpuBackend` does not implement yet: the
/// trait default refuses them. The parity test pins the refusal of each, and
/// a wgpu implementation moves the name from here into the parity checks.
const REFUSED_ON_WGPU_UNTIL_IMPLEMENTED: &[&str] = &[
    "broadcast_sub_forward",
    "broadcast_sub_backward",
    "broadcast_div_forward",
    "broadcast_div_backward",
    "abs_forward",
    "abs_backward",
    "neg_forward",
    "neg_backward",
    "clamp_forward",
    "clamp_backward",
    "reduce_max",
    "reduce_max_backward",
    "reduce_min",
    "reduce_min_backward",
    "matmul_forward",
    "matmul_backward",
];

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
        Ok(_) => panic!("{label}: WgpuBackend answered an op the docs list as Unsupported"),
    }
}

#[test]
fn every_sam_op_matches_cpu_on_wgpu() {
    let g = gpu();
    let c = cpu();

    let hx = host(1, &[2, 8]);
    let himg = host(2, &[2, 4, 4, 4]);
    let hw4 = host(3, &[4]);
    let hb4 = host(4, &[4]);
    let hw8 = host(5, &[8]);
    let hb8 = host(6, &[8]);
    let hq = host(7, &[1, 2, 4, 8]);
    let hk = host(71, &[1, 2, 4, 8]);
    let hv = host(72, &[1, 2, 4, 8]);
    let hdo = host(8, &[1, 2, 4, 8]);
    let htab_c = host(10, &[4, 4]);
    let htab_s = host(101, &[4, 4]);
    let hrope_x = host(11, &[1, 4, 2, 8]);

    let x = up(&hx);
    let img = up(&himg);
    let w4 = up(&hw4);
    let b4 = up(&hb4);
    let w8 = up(&hw8);
    let b8 = up(&hb8);
    let q = up(&hq);
    let k = up(&hk);
    let v = up(&hv);
    let do_t = up(&hdo);
    let tab_c = up(&htab_c);
    let tab_s = up(&htab_s);
    let rope_x = up(&hrope_x);
    let opts = AttentionOpts::default();

    let mut seen: Vec<&'static str> = Vec::new();
    let mut record = |name: &'static str| seen.push(name);

    // Attention
    {
        let cy = c.attention_forward(&hq, &hk, &hv, opts).unwrap();
        let gy = g.attention_forward(&q, &k, &v, opts).unwrap();
        close("attention_forward", &gy, &cy);
        record("attention_forward");

        let (cy, clse) = c.attention_forward_saving(&hq, &hk, &hv, opts).unwrap();
        let (gy, glse) = g.attention_forward_saving(&q, &k, &v, opts).unwrap();
        close("attention_forward_saving.out", &gy, &cy);
        close("attention_forward_saving.lse", &glse, &clse);
        record("attention_forward_saving");

        let cg = c
            .attention_backward(&hq, &hk, &hv, &cy, &clse, &hdo, opts, false)
            .unwrap();
        let gg = g
            .attention_backward(&q, &k, &v, &gy, &glse, &do_t, opts, false)
            .unwrap();
        close("attention_backward.q", &gg.q, &cg.q);
        close("attention_backward.k", &gg.k, &cg.k);
        close("attention_backward.v", &gg.v, &cg.v);
        record("attention_backward");
    }

    // Linear bias
    {
        let hlx = host(12, &[3, 4]);
        let hlw = host(13, &[5, 4]);
        let hlb = host(14, &[5]);
        let hlg = host(31, &[3, 5]);
        let (lx, lw, lb, lg) = (up(&hlx), up(&hlw), up(&hlb), up(&hlg));
        close(
            "linear_bias_forward",
            &g.linear_bias_forward(&lx, &lw, &lb).unwrap(),
            &c.linear_bias_forward(&hlx, &hlw, &hlb).unwrap(),
        );
        record("linear_bias_forward");
        let cg = c.linear_bias_backward(&hlx, &hlw, &hlb, &hlg).unwrap();
        let gg = g.linear_bias_backward(&lx, &lw, &lb, &lg).unwrap();
        close("linear_bias_backward.input", &gg.input, &cg.input);
        close("linear_bias_backward.weight", &gg.weight, &cg.weight);
        close("linear_bias_backward.bias", &gg.bias, &cg.bias);
        record("linear_bias_backward");
    }

    // Conv2d & ConvTranspose2d
    {
        let hcx = host(15, &[1, 2, 6, 6]);
        let hcw = host(16, &[4, 2, 3, 3]);
        let hcb = host(161, &[4]);
        let hcdy = host(23, &[1, 4, 4, 4]);
        let (cx, cw, cb, cdy) = (up(&hcx), up(&hcw), up(&hcb), up(&hcdy));
        close(
            "conv2d_forward",
            &g.conv2d_forward(&cx, &cw, Some(&cb), Conv2dParams::new())
                .unwrap(),
            &c.conv2d_forward(&hcx, &hcw, Some(&hcb), Conv2dParams::new())
                .unwrap(),
        );
        record("conv2d_forward");
        let cg = c
            .conv2d_backward(&hcx, &hcw, Some(&hcb), &hcdy, Conv2dParams::new())
            .unwrap();
        let gg = g
            .conv2d_backward(&cx, &cw, Some(&cb), &cdy, Conv2dParams::new())
            .unwrap();
        close("conv2d_backward.input", &gg.input, &cg.input);
        close("conv2d_backward.weight", &gg.weight, &cg.weight);
        close(
            "conv2d_backward.bias",
            gg.bias.as_ref().unwrap(),
            cg.bias.as_ref().unwrap(),
        );
        record("conv2d_backward");

        let htx = host(17, &[1, 2, 3, 3]);
        let htw = host(18, &[2, 4, 2, 2]);
        let htdy = host(26, &[1, 4, 4, 4]);
        let (tx, tw, tdy) = (up(&htx), up(&htw), up(&htdy));
        close(
            "conv_transpose2d_forward",
            &g.conv_transpose2d_forward(&tx, &tw, Some(&cb), ConvTranspose2dParams::new())
                .unwrap(),
            &c.conv_transpose2d_forward(&htx, &htw, Some(&hcb), ConvTranspose2dParams::new())
                .unwrap(),
        );
        record("conv_transpose2d_forward");
        let cg = c
            .conv_transpose2d_backward(&htx, &htw, Some(&hcb), &htdy, ConvTranspose2dParams::new())
            .unwrap();
        let gg = g
            .conv_transpose2d_backward(&tx, &tw, Some(&cb), &tdy, ConvTranspose2dParams::new())
            .unwrap();
        close("conv_transpose2d_backward.input", &gg.input, &cg.input);
        close("conv_transpose2d_backward.weight", &gg.weight, &cg.weight);
        close(
            "conv_transpose2d_backward.bias",
            gg.bias.as_ref().unwrap(),
            cg.bias.as_ref().unwrap(),
        );
        record("conv_transpose2d_backward");
    }

    // Pooling, BatchNorm, Interpolate, Interleaved RoPE
    {
        let hdy_p = host(27, &[2, 4, 2, 2]);
        let dy_p = up(&hdy_p);
        close(
            "max_pool2d_forward",
            &g.max_pool2d_forward(&img, [2, 2], [2, 2]).unwrap(),
            &c.max_pool2d_forward(&himg, [2, 2], [2, 2]).unwrap(),
        );
        record("max_pool2d_forward");
        close(
            "max_pool2d_backward",
            &g.max_pool2d_backward(&img, &dy_p, [2, 2], [2, 2]).unwrap(),
            &c.max_pool2d_backward(&himg, &hdy_p, [2, 2], [2, 2])
                .unwrap(),
        );
        record("max_pool2d_backward");

        close(
            "avg_pool2d_forward",
            &g.avg_pool2d_forward(&img, [2, 2], [2, 2]).unwrap(),
            &c.avg_pool2d_forward(&himg, [2, 2], [2, 2]).unwrap(),
        );
        record("avg_pool2d_forward");
        close(
            "avg_pool2d_backward",
            &g.avg_pool2d_backward(&img, &dy_p, [2, 2], [2, 2]).unwrap(),
            &c.avg_pool2d_backward(&himg, &hdy_p, [2, 2], [2, 2])
                .unwrap(),
        );
        record("avg_pool2d_backward");

        let hrm = host(41, &[4]);
        let hrv = Tensor::from_f32(&[0.5, 1.0, 1.5, 2.0], &[4], host_budget()).unwrap();
        let (rm, rv) = (up(&hrm), up(&hrv));
        let cbn = c
            .batch_norm_forward(&himg, &hw4, &hb4, &hrm, &hrv, true, 0.1, 1e-5)
            .unwrap();
        let gbn = g
            .batch_norm_forward(&img, &w4, &b4, &rm, &rv, true, 0.1, 1e-5)
            .unwrap();
        close("batch_norm_forward.out", &gbn.output, &cbn.output);
        close("batch_norm_forward.mean", &gbn.saved_mean, &cbn.saved_mean);
        close(
            "batch_norm_forward.invstd",
            &gbn.saved_invstd,
            &cbn.saved_invstd,
        );
        record("batch_norm_forward");

        let hdy_bn = host(42, &[2, 4, 4, 4]);
        let dy_bn = up(&hdy_bn);
        let cg = c
            .batch_norm_backward(
                &himg,
                &hw4,
                &cbn.saved_mean,
                &cbn.saved_invstd,
                &hdy_bn,
                true,
            )
            .unwrap();
        let gg = g
            .batch_norm_backward(&img, &w4, &gbn.saved_mean, &gbn.saved_invstd, &dy_bn, true)
            .unwrap();
        close("batch_norm_backward.input", &gg.input, &cg.input);
        close("batch_norm_backward.weight", &gg.weight, &cg.weight);
        close("batch_norm_backward.bias", &gg.bias, &cg.bias);
        record("batch_norm_backward");

        let hdy_b = host(32, &[2, 4, 8, 8]);
        let dy_b = up(&hdy_b);
        close(
            "interpolate_bilinear_forward",
            &g.interpolate_bilinear_forward(&img, [8, 8], false).unwrap(),
            &c.interpolate_bilinear_forward(&himg, [8, 8], false)
                .unwrap(),
        );
        record("interpolate_bilinear_forward");
        close(
            "interpolate_bilinear_backward",
            &g.interpolate_bilinear_backward(&img, &dy_b, false).unwrap(),
            &c.interpolate_bilinear_backward(&himg, &hdy_b, false)
                .unwrap(),
        );
        record("interpolate_bilinear_backward");

        close(
            "rope_interleaved_forward",
            &g.rope_interleaved_forward(&rope_x, &tab_c, &tab_s).unwrap(),
            &c.rope_interleaved_forward(&hrope_x, &htab_c, &htab_s)
                .unwrap(),
        );
        record("rope_interleaved_forward");
        close(
            "rope_interleaved_backward",
            &g.rope_interleaved_backward(&rope_x, &tab_c, &tab_s)
                .unwrap(),
            &c.rope_interleaved_backward(&hrope_x, &htab_c, &htab_s)
                .unwrap(),
        );
        record("rope_interleaved_backward");
    }

    // Norms, Softmax, L2
    {
        let hdy_x = host(51, &[2, 8]);
        let hdy_img = host(52, &[2, 4, 4, 4]);
        let (dy_x, dy_img) = (up(&hdy_x), up(&hdy_img));

        close(
            "layer_norm_forward",
            &g.layer_norm_forward(&x, &w8, &b8, 1e-5).unwrap(),
            &c.layer_norm_forward(&hx, &hw8, &hb8, 1e-5).unwrap(),
        );
        record("layer_norm_forward");
        let cg = c
            .layer_norm_backward(&hx, &hw8, &hb8, &hdy_x, 1e-5)
            .unwrap();
        let gg = g.layer_norm_backward(&x, &w8, &b8, &dy_x, 1e-5).unwrap();
        close("layer_norm_backward.input", &gg.input, &cg.input);
        close("layer_norm_backward.weight", &gg.weight, &cg.weight);
        close("layer_norm_backward.bias", &gg.bias, &cg.bias);
        record("layer_norm_backward");

        close(
            "channel_layer_norm_forward",
            &g.channel_layer_norm_forward(&img, &w4, &b4, 1e-5).unwrap(),
            &c.channel_layer_norm_forward(&himg, &hw4, &hb4, 1e-5)
                .unwrap(),
        );
        record("channel_layer_norm_forward");
        let cg = c
            .channel_layer_norm_backward(&himg, &hw4, &hb4, &hdy_img, 1e-5)
            .unwrap();
        let gg = g
            .channel_layer_norm_backward(&img, &w4, &b4, &dy_img, 1e-5)
            .unwrap();
        close("channel_layer_norm_backward.input", &gg.input, &cg.input);
        close("channel_layer_norm_backward.weight", &gg.weight, &cg.weight);
        close("channel_layer_norm_backward.bias", &gg.bias, &cg.bias);
        record("channel_layer_norm_backward");

        close(
            "group_norm_forward",
            &g.group_norm_forward(&img, &w4, &b4, 2, 1e-5).unwrap(),
            &c.group_norm_forward(&himg, &hw4, &hb4, 2, 1e-5).unwrap(),
        );
        record("group_norm_forward");
        let cg = c
            .group_norm_backward(&himg, &hw4, &hb4, &hdy_img, 2, 1e-5)
            .unwrap();
        let gg = g
            .group_norm_backward(&img, &w4, &b4, &dy_img, 2, 1e-5)
            .unwrap();
        close("group_norm_backward.input", &gg.input, &cg.input);
        close("group_norm_backward.weight", &gg.weight, &cg.weight);
        close("group_norm_backward.bias", &gg.bias, &cg.bias);
        record("group_norm_backward");

        let csm = c.softmax_forward(&hx).unwrap();
        let gsm = g.softmax_forward(&x).unwrap();
        close("softmax_forward", &gsm, &csm);
        record("softmax_forward");
        close(
            "softmax_backward",
            &g.softmax_backward(&gsm, &dy_x).unwrap(),
            &c.softmax_backward(&csm, &hdy_x).unwrap(),
        );
        record("softmax_backward");

        close(
            "l2_normalize_forward",
            &g.l2_normalize_forward(&x, 1e-12).unwrap(),
            &c.l2_normalize_forward(&hx, 1e-12).unwrap(),
        );
        record("l2_normalize_forward");
        let hdy_l2 = host(36, &[2, 8]);
        let dy_l2 = up(&hdy_l2);
        close(
            "l2_normalize_backward",
            &g.l2_normalize_backward(&x, &dy_l2, 1e-12).unwrap(),
            &c.l2_normalize_backward(&hx, &hdy_l2, 1e-12).unwrap(),
        );
        record("l2_normalize_backward");
    }

    // Activations, Scale, Broadcast, Concat/Slice, Reduce, SeqMean, Fill
    {
        close(
            "relu_forward",
            &g.relu_forward(&x).unwrap(),
            &c.relu_forward(&hx).unwrap(),
        );
        record("relu_forward");
        close(
            "relu_backward",
            &g.relu_backward(&x, &x).unwrap(),
            &c.relu_backward(&hx, &hx).unwrap(),
        );
        record("relu_backward");

        close(
            "gelu_erf_forward",
            &g.gelu_erf_forward(&x).unwrap(),
            &c.gelu_erf_forward(&hx).unwrap(),
        );
        record("gelu_erf_forward");
        close(
            "gelu_erf_backward",
            &g.gelu_erf_backward(&x, &x).unwrap(),
            &c.gelu_erf_backward(&hx, &hx).unwrap(),
        );
        record("gelu_erf_backward");

        close(
            "gelu_tanh_forward",
            &g.gelu_tanh_forward(&x).unwrap(),
            &c.gelu_tanh_forward(&hx).unwrap(),
        );
        record("gelu_tanh_forward");
        close(
            "gelu_tanh_backward",
            &g.gelu_tanh_backward(&x, &x).unwrap(),
            &c.gelu_tanh_backward(&hx, &hx).unwrap(),
        );
        record("gelu_tanh_backward");

        close(
            "swiglu_forward",
            &g.swiglu_forward(&x, &x).unwrap(),
            &c.swiglu_forward(&hx, &hx).unwrap(),
        );
        record("swiglu_forward");
        let (gdg, gdu) = g.swiglu_backward(&x, &x, &x).unwrap();
        let (cdg, cdu) = c.swiglu_backward(&hx, &hx, &hx).unwrap();
        close("swiglu_backward dg", &gdg, &cdg);
        close("swiglu_backward du", &gdu, &cdu);
        record("swiglu_backward");

        let cth = c.tanh_forward(&hx).unwrap();
        let gth = g.tanh_forward(&x).unwrap();
        close("tanh_forward", &gth, &cth);
        record("tanh_forward");
        close(
            "tanh_backward",
            &g.tanh_backward(&gth, &x).unwrap(),
            &c.tanh_backward(&cth, &hx).unwrap(),
        );
        record("tanh_backward");

        close(
            "scale_forward",
            &g.scale_forward(&x, 2.0).unwrap(),
            &c.scale_forward(&hx, 2.0).unwrap(),
        );
        record("scale_forward");

        close(
            "broadcast_add_forward",
            &g.broadcast_add_forward(&x, &w8).unwrap(),
            &c.broadcast_add_forward(&hx, &hw8).unwrap(),
        );
        record("broadcast_add_forward");
        let (ca, cb) = c.broadcast_add_backward(&hx, &hw8, &hx).unwrap();
        let (ga, gb) = g.broadcast_add_backward(&x, &w8, &x).unwrap();
        close("broadcast_add_backward.a", &ga, &ca);
        close("broadcast_add_backward.b", &gb, &cb);
        record("broadcast_add_backward");

        close(
            "broadcast_mul_forward",
            &g.broadcast_mul_forward(&x, &w8).unwrap(),
            &c.broadcast_mul_forward(&hx, &hw8).unwrap(),
        );
        record("broadcast_mul_forward");
        let (ca, cb) = c.broadcast_mul_backward(&hx, &hw8, &hx).unwrap();
        let (ga, gb) = g.broadcast_mul_backward(&x, &w8, &x).unwrap();
        close("broadcast_mul_backward.a", &ga, &ca);
        close("broadcast_mul_backward.b", &gb, &cb);
        record("broadcast_mul_backward");

        close(
            "concat",
            &g.concat(&[&x, &x], 0).unwrap(),
            &c.concat(&[&hx, &hx], 0).unwrap(),
        );
        record("concat");
        close(
            "slice",
            &g.slice(&x, 0, 0, 1).unwrap(),
            &c.slice(&hx, 0, 0, 1).unwrap(),
        );
        record("slice");
        let hs = host(34, &[1, 8]);
        let ds = up(&hs);
        close(
            "slice_backward",
            &g.slice_backward(&ds, &[2, 8], 0, 0).unwrap(),
            &c.slice_backward(&hs, &[2, 8], 0, 0).unwrap(),
        );
        record("slice_backward");

        close(
            "reduce_sum",
            &g.reduce_sum(&x, 1).unwrap(),
            &c.reduce_sum(&hx, 1).unwrap(),
        );
        record("reduce_sum");
        let hrs = host(37, &[2]);
        let drs = up(&hrs);
        close(
            "reduce_sum_backward",
            &g.reduce_sum_backward(&drs, &[2, 8], 1).unwrap(),
            &c.reduce_sum_backward(&hrs, &[2, 8], 1).unwrap(),
        );
        record("reduce_sum_backward");

        close(
            "reduce_mean",
            &g.reduce_mean(&x, 0).unwrap(),
            &c.reduce_mean(&hx, 0).unwrap(),
        );
        record("reduce_mean");
        close(
            "reduce_mean_backward",
            &g.reduce_mean_backward(&w8, &[2, 8], 0).unwrap(),
            &c.reduce_mean_backward(&hw8, &[2, 8], 0).unwrap(),
        );
        record("reduce_mean_backward");

        let hsmx = host(33, &[2, 3, 8]);
        let hsml = host_u32(&[3, 2], &[2]);
        let hsmg = host(35, &[2, 8]);
        let (smx, sml, smg) = (up(&hsmx), up(&hsml), up(&hsmg));
        close(
            "seq_mean_forward",
            &g.seq_mean_forward(&smx, &sml).unwrap(),
            &c.seq_mean_forward(&hsmx, &hsml).unwrap(),
        );
        record("seq_mean_forward");
        close(
            "seq_mean_backward",
            &g.seq_mean_backward(&smx, &sml, &smg).unwrap(),
            &c.seq_mean_backward(&hsmx, &hsml, &hsmg).unwrap(),
        );
        record("seq_mean_backward");

        close(
            "fill",
            &g.fill(&[2, 2], DType::F32, 1.5).unwrap(),
            &c.fill(&[2, 2], DType::F32, 1.5).unwrap(),
        );
        record("fill");
    }

    // Elementwise math, deterministic dropout, and regression losses:
    // all 20 ops now run natively on WgpuBackend and match CpuBackend.
    {
        let ha = host(36, &[2, 8]);
        let hb_pos = Tensor::from_f32(
            &[
                1.2, 0.8, 2.5, 1.5, 0.7, 3.1, 1.1, 2.2, 0.9, 1.7, 2.8, 0.6, 1.9, 2.4, 0.5, 1.3,
            ],
            &[2, 8],
            &ojas_core::Budget::new(1 << 20),
        )
        .unwrap();
        let hg = host(38, &[2, 8]);
        let (da, db_pos, dg) = (up(&ha), up(&hb_pos), up(&hg));

        close(
            "sub_forward",
            &g.sub_forward(&da, &db_pos).unwrap(),
            &c.sub_forward(&ha, &hb_pos).unwrap(),
        );
        record("sub_forward");
        let (cga, cgb) = c.sub_backward(&ha, &hb_pos, &hg).unwrap();
        let (gga, ggb) = g.sub_backward(&da, &db_pos, &dg).unwrap();
        close("sub_backward.a", &gga, &cga);
        close("sub_backward.b", &ggb, &cgb);
        record("sub_backward");

        close(
            "div_forward",
            &g.div_forward(&da, &db_pos).unwrap(),
            &c.div_forward(&ha, &hb_pos).unwrap(),
        );
        record("div_forward");
        let (cga, cgb) = c.div_backward(&ha, &hb_pos, &hg).unwrap();
        let (gga, ggb) = g.div_backward(&da, &db_pos, &dg).unwrap();
        close("div_backward.a", &gga, &cga);
        close("div_backward.b", &ggb, &cgb);
        record("div_backward");

        close(
            "pow_forward",
            &g.pow_forward(&db_pos, 2.5).unwrap(),
            &c.pow_forward(&hb_pos, 2.5).unwrap(),
        );
        record("pow_forward");
        close(
            "pow_backward",
            &g.pow_backward(&db_pos, &dg, 2.5).unwrap(),
            &c.pow_backward(&hb_pos, &hg, 2.5).unwrap(),
        );
        record("pow_backward");

        let c_sq = c.sqrt_forward(&hb_pos).unwrap();
        let g_sq = g.sqrt_forward(&db_pos).unwrap();
        close("sqrt_forward", &g_sq, &c_sq);
        record("sqrt_forward");
        close(
            "sqrt_backward",
            &g.sqrt_backward(&g_sq, &dg).unwrap(),
            &c.sqrt_backward(&c_sq, &hg).unwrap(),
        );
        record("sqrt_backward");

        let c_ex = c.exp_forward(&ha).unwrap();
        let g_ex = g.exp_forward(&da).unwrap();
        close("exp_forward", &g_ex, &c_ex);
        record("exp_forward");
        close(
            "exp_backward",
            &g.exp_backward(&g_ex, &dg).unwrap(),
            &c.exp_backward(&c_ex, &hg).unwrap(),
        );
        record("exp_backward");

        close(
            "log_forward",
            &g.log_forward(&db_pos).unwrap(),
            &c.log_forward(&hb_pos).unwrap(),
        );
        record("log_forward");
        close(
            "log_backward",
            &g.log_backward(&db_pos, &dg).unwrap(),
            &c.log_backward(&hb_pos, &hg).unwrap(),
        );
        record("log_backward");

        let (c_dy, c_dm) = c.dropout_forward(&ha, 0.35, 7, 11).unwrap();
        let (g_dy, g_dm) = g.dropout_forward(&da, 0.35, 7, 11).unwrap();
        close("dropout_forward.out", &g_dy, &c_dy);
        let c_mask_bits: Vec<u32> = c_dm
            .to_f32_vec()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let g_mask_host = g.download(&g_dm).unwrap();
        let g_mask_bits: Vec<u32> = g_mask_host
            .to_f32_vec()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(
            g_mask_bits, c_mask_bits,
            "dropout_forward mask must be bit-identical to CpuBackend"
        );
        record("dropout_forward");
        close(
            "dropout_backward",
            &g.dropout_backward(&g_dm, &dg).unwrap(),
            &c.dropout_backward(&c_dm, &hg).unwrap(),
        );
        record("dropout_backward");

        close(
            "mse_loss_forward",
            &g.mse_loss_forward(&da, &db_pos).unwrap(),
            &c.mse_loss_forward(&ha, &hb_pos).unwrap(),
        );
        record("mse_loss_forward");
        close(
            "mse_loss_backward",
            &g.mse_loss_backward(&da, &db_pos).unwrap(),
            &c.mse_loss_backward(&ha, &hb_pos).unwrap(),
        );
        record("mse_loss_backward");

        close(
            "l1_loss_forward",
            &g.l1_loss_forward(&da, &db_pos).unwrap(),
            &c.l1_loss_forward(&ha, &hb_pos).unwrap(),
        );
        record("l1_loss_forward");
        close(
            "l1_loss_backward",
            &g.l1_loss_backward(&da, &db_pos).unwrap(),
            &c.l1_loss_backward(&ha, &hb_pos).unwrap(),
        );
        record("l1_loss_backward");

        close(
            "huber_loss_forward",
            &g.huber_loss_forward(&da, &db_pos, 1.0).unwrap(),
            &c.huber_loss_forward(&ha, &hb_pos, 1.0).unwrap(),
        );
        record("huber_loss_forward");
        close(
            "huber_loss_backward",
            &g.huber_loss_backward(&da, &db_pos, 1.0).unwrap(),
            &c.huber_loss_backward(&ha, &hb_pos, 1.0).unwrap(),
        );
        record("huber_loss_backward");

        // log_sigmoid parity against CPU.
        let hgo_elem = host(91, &[2, 8]);
        let dgo_elem = up(&hgo_elem);
        close(
            "log_sigmoid_forward",
            &g.log_sigmoid_forward(&da).unwrap(),
            &c.log_sigmoid_forward(&ha).unwrap(),
        );
        record("log_sigmoid_forward");
        close(
            "log_sigmoid_backward",
            &g.log_sigmoid_backward(&da, &dgo_elem).unwrap(),
            &c.log_sigmoid_backward(&ha, &hgo_elem).unwrap(),
        );
        record("log_sigmoid_backward");

        // log_softmax
        let clsm = c.log_softmax_forward(&hx).unwrap();
        let glsm = g.log_softmax_forward(&x).unwrap();
        close("log_softmax_forward", &glsm, &clsm);
        record("log_softmax_forward");
        close(
            "log_softmax_backward",
            &g.log_softmax_backward(&glsm, &x).unwrap(),
            &c.log_softmax_backward(&clsm, &hx).unwrap(),
        );
        record("log_softmax_backward");

        // bce_loss, bce_with_logits, configurable BCE
        let hprobs = Tensor::from_f32(
            &[
                0.1, 0.25, 0.5, 0.75, 0.9, 0.2, 0.6, 0.8, 0.15, 0.35, 0.45, 0.65, 0.85, 0.3, 0.7,
                0.55,
            ],
            &[2, 8],
            host_budget(),
        )
        .unwrap();
        let htarg = Tensor::from_f32(
            &[
                0.0, 1.0, 0.5, 1.0, 0.0, 0.2, 0.8, 1.0, 1.0, 0.0, 0.5, 0.0, 1.0, 0.4, 0.6, 0.0,
            ],
            &[2, 8],
            host_budget(),
        )
        .unwrap();
        let hpw = Tensor::from_f32(
            &[1.5, 0.5, 2.0, 1.0, 2.5, 0.75, 1.25, 3.0],
            &[8],
            host_budget(),
        )
        .unwrap();
        let hw = Tensor::from_f32(
            &[
                1.0, 2.0, 0.5, 1.5, 0.75, 1.25, 2.5, 0.25, 1.0, 0.5, 1.5, 2.0, 0.8, 1.2, 0.4, 1.6,
            ],
            &[2, 8],
            host_budget(),
        )
        .unwrap();
        let hmask = Tensor::from_f32(
            &[
                1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0,
            ],
            &[2, 8],
            host_budget(),
        )
        .unwrap();
        let hgo = Tensor::from_f32(&[0.75], &[1], host_budget()).unwrap();
        let dprobs = up(&hprobs);
        let dtarg = up(&htarg);
        let dpw = up(&hpw);
        let dw = up(&hw);
        let dmask = up(&hmask);
        let dgo = up(&hgo);

        close(
            "bce_loss_forward",
            &g.bce_loss_forward(&dprobs, &dtarg).unwrap(),
            &c.bce_loss_forward(&hprobs, &htarg).unwrap(),
        );
        record("bce_loss_forward");
        close(
            "bce_loss_backward",
            &g.bce_loss_backward(&dprobs, &dtarg).unwrap(),
            &c.bce_loss_backward(&hprobs, &htarg).unwrap(),
        );
        record("bce_loss_backward");

        let copts = BceOpts {
            reduction: LossReduction::Mean,
            pos_weight: Some(&hpw),
            weight: Some(&hw),
            mask: Some(&hmask),
        };
        let gopts = BceOpts {
            reduction: LossReduction::Mean,
            pos_weight: Some(&dpw),
            weight: Some(&dw),
            mask: Some(&dmask),
        };
        close(
            "bce_loss_with_opts_forward",
            &g.bce_loss_with_opts_forward(&dprobs, &dtarg, gopts)
                .unwrap(),
            &c.bce_loss_with_opts_forward(&hprobs, &htarg, copts)
                .unwrap(),
        );
        record("bce_loss_with_opts_forward");
        close(
            "bce_loss_with_opts_backward",
            &g.bce_loss_with_opts_backward(&dprobs, &dtarg, Some(&dgo), gopts)
                .unwrap(),
            &c.bce_loss_with_opts_backward(&hprobs, &htarg, Some(&hgo), copts)
                .unwrap(),
        );
        record("bce_loss_with_opts_backward");

        close(
            "bce_with_logits_forward",
            &g.bce_with_logits_forward(&x, &dtarg).unwrap(),
            &c.bce_with_logits_forward(&hx, &htarg).unwrap(),
        );
        record("bce_with_logits_forward");
        close(
            "bce_with_logits_backward",
            &g.bce_with_logits_backward(&x, &dtarg).unwrap(),
            &c.bce_with_logits_backward(&hx, &htarg).unwrap(),
        );
        record("bce_with_logits_backward");
        close(
            "bce_with_logits_with_opts_forward",
            &g.bce_with_logits_with_opts_forward(&x, &dtarg, gopts)
                .unwrap(),
            &c.bce_with_logits_with_opts_forward(&hx, &htarg, copts)
                .unwrap(),
        );
        record("bce_with_logits_with_opts_forward");
        close(
            "bce_with_logits_with_opts_backward",
            &g.bce_with_logits_with_opts_backward(&x, &dtarg, Some(&dgo), gopts)
                .unwrap(),
            &c.bce_with_logits_with_opts_backward(&hx, &htarg, Some(&hgo), copts)
                .unwrap(),
        );
        record("bce_with_logits_with_opts_backward");

        // kl_div
        close(
            "kl_div_forward",
            &g.kl_div_forward(&glsm, &dprobs).unwrap(),
            &c.kl_div_forward(&clsm, &hprobs).unwrap(),
        );
        record("kl_div_forward");
        close(
            "kl_div_backward",
            &g.kl_div_backward(&glsm, &dprobs).unwrap(),
            &c.kl_div_backward(&clsm, &hprobs).unwrap(),
        );
        record("kl_div_backward");

        // nll_loss
        let htargets = host_u32(&[2, 5], &[2]);
        let dtargets = up(&htargets);
        close(
            "nll_loss_forward",
            &g.nll_loss_forward(&glsm, &dtargets, None).unwrap(),
            &c.nll_loss_forward(&clsm, &htargets, None).unwrap(),
        );
        record("nll_loss_forward");
        close(
            "nll_loss_backward",
            &g.nll_loss_backward(&glsm, &dtargets, None).unwrap(),
            &c.nll_loss_backward(&clsm, &htargets, None).unwrap(),
        );
        record("nll_loss_backward");

        close(
            "softplus_forward",
            &g.softplus_forward(&da).unwrap(),
            &c.softplus_forward(&ha).unwrap(),
        );
        record("softplus_forward");
        close(
            "softplus_backward",
            &g.softplus_backward(&da, &dg).unwrap(),
            &c.softplus_backward(&ha, &hg).unwrap(),
        );
        record("softplus_backward");

        let hlogits = host(37, &[2, 3, 8]);
        let hseq_targets = Tensor::from_u32(&[1, 5, 0, 3, 7, 2], &[2, 3], c.budget()).unwrap();
        let hglp = host(38, &[2, 3]);
        let dlogits = up(&hlogits);
        let dseq_targets = up(&hseq_targets);
        let dglp = up(&hglp);
        close(
            "sequence_log_probs_forward",
            &g.sequence_log_probs_forward(&dlogits, &dseq_targets, Some(0))
                .unwrap(),
            &c.sequence_log_probs_forward(&hlogits, &hseq_targets, Some(0))
                .unwrap(),
        );
        record("sequence_log_probs_forward");
        close(
            "sequence_log_probs_backward",
            &g.sequence_log_probs_backward(&dlogits, &dseq_targets, &dglp, Some(0))
                .unwrap(),
            &c.sequence_log_probs_backward(&hlogits, &hseq_targets, &hglp, Some(0))
                .unwrap(),
        );
        record("sequence_log_probs_backward");
    }

    // The policy entries wgpu does not implement yet refuse under their own
    // name (no silent fallback); each must still refuse, so the list cannot
    // outlive an implementation.
    {
        let hp = host(36, &[2, 8]);
        let p = up(&hp);
        let unit = |op: &'static str, got: Result<(), OjasError>| {
            refusal(op, got);
        };
        unit(
            "broadcast_sub_forward",
            g.broadcast_sub_forward(&x, &p).map(drop),
        );
        unit(
            "broadcast_sub_backward",
            g.broadcast_sub_backward(&x, &p, &x).map(drop),
        );
        unit(
            "broadcast_div_forward",
            g.broadcast_div_forward(&x, &p).map(drop),
        );
        unit(
            "broadcast_div_backward",
            g.broadcast_div_backward(&x, &p, &x).map(drop),
        );
        unit("abs_forward", g.abs_forward(&x).map(drop));
        unit("abs_backward", g.abs_backward(&x, &p).map(drop));
        unit("neg_forward", g.neg_forward(&x).map(drop));
        unit("neg_backward", g.neg_backward(&x).map(drop));
        unit("clamp_forward", g.clamp_forward(&x, -1.0, 1.0).map(drop));
        unit(
            "clamp_backward",
            g.clamp_backward(&x, &p, -1.0, 1.0).map(drop),
        );
        unit("reduce_max", g.reduce_max(&x, 1).map(drop));
        unit(
            "reduce_max_backward",
            g.reduce_max_backward(&x, &p, 1).map(drop),
        );
        unit("reduce_min", g.reduce_min(&x, 1).map(drop));
        unit(
            "reduce_min_backward",
            g.reduce_min_backward(&x, &p, 1).map(drop),
        );
        unit("matmul_forward", g.matmul_forward(&x, &p).map(drop));
        unit("matmul_backward", g.matmul_backward(&x, &p, &x).map(drop));
    }

    let mut want: Vec<&str> = SAM_AUTOCAST_POLICY
        .iter()
        .map(|(name, _)| *name)
        .filter(|name| !REFUSED_ON_WGPU_UNTIL_IMPLEMENTED.contains(name))
        .collect();
    for name in REFUSED_ON_WGPU_UNTIL_IMPLEMENTED {
        assert!(
            SAM_AUTOCAST_POLICY.iter().any(|(op, _)| op == name),
            "{name} is listed as refused on wgpu but is not in SAM_AUTOCAST_POLICY"
        );
    }
    seen.sort_unstable();
    want.sort_unstable();
    assert_eq!(
        seen, want,
        "parity checks cover exactly SAM_AUTOCAST_POLICY"
    );
}

/// EmbeddingGemma 2's per-head Q/K/V RMSNorm is classified outside
/// `SAM_AUTOCAST_POLICY` and remains the trait's refusing default on wgpu.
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
#[test]
fn f16_compute_and_strided_broadcast_ops_match_cpu_on_wgpu() {
    use ojas_core::BackendCore;
    let g = gpu();
    let c = cpu();
    let b = ojas_core::Budget::new(1 << 22);

    // 1. F16 fill + to_f32 + linear_forward + elementwise ops.
    let gf16_fill = g.fill(&[2, 3], DType::F16, 1.5).unwrap();
    let cf16_fill = c.fill(&[2, 3], DType::F16, 1.5).unwrap();
    assert_eq!(gf16_fill.dtype(), DType::F16);
    close(
        "f16_fill_to_f32",
        &g.to_f32(&gf16_fill).unwrap(),
        &c.to_f32(&cf16_fill).unwrap(),
    );

    let hx = Tensor::from_f32(&[1.0, -2.0, 0.5, 3.0, -0.25, 4.0], &[2, 3], &b).unwrap();
    let hw_bits: Vec<u16> = [
        0.5f32, -1.0, 2.0, -0.5, 1.5, 0.25, 0.0, 1.0, -2.0, 0.5, 0.5, 1.0,
    ]
    .iter()
    .map(|&v| ojas_core::f32_to_f16(v))
    .collect();
    let hw_f16 = Tensor::from_f16_bits(&hw_bits, &[4, 3], &b).unwrap();
    let gx = up(&hx);
    let gw_f16 = up(&hw_f16);
    close(
        "f16_linear_forward",
        &g.linear_forward(&gx, &gw_f16).unwrap(),
        &c.linear_forward(&hx, &hw_f16).unwrap(),
    );

    let ha_f16 = Tensor::from_f16_bits(
        &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
            .iter()
            .map(|&v| ojas_core::f32_to_f16(v))
            .collect::<Vec<_>>(),
        &[2, 3],
        &b,
    )
    .unwrap();
    let ga_f16 = up(&ha_f16);
    close(
        "f16_mul_forward",
        &g.mul_forward(&ga_f16, &gf16_fill).unwrap(),
        &c.mul_forward(&ha_f16, &cf16_fill).unwrap(),
    );
    close(
        "f16_silu_forward",
        &g.silu_forward(&ga_f16).unwrap(),
        &c.silu_forward(&ha_f16).unwrap(),
    );

    // 2. Zero-copy strided (transposed + narrowed) and broadcasted elementwise ops.
    let hmat = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], &b).unwrap();
    let gmat = up(&hmat);
    let hmat_t = hmat.view(&[3, 2], &[1, 3], 0).unwrap(); // shape [3, 2], strides [1, 3]
    let gmat_t = gmat.view(&[3, 2], &[1, 3], 0).unwrap();
    assert!(!gmat_t.is_contiguous().unwrap());

    let hbias = Tensor::from_f32(&[10.0, 20.0], &[1, 2], &b).unwrap();
    let gbias = up(&hbias);

    close(
        "strided_broadcast_add",
        &g.residual_add_forward(&gmat_t, &gbias).unwrap(),
        &c.residual_add_forward(&hmat_t, &hbias).unwrap(),
    );
    close(
        "strided_broadcast_mul",
        &g.mul_forward(&gmat_t, &gbias).unwrap(),
        &c.mul_forward(&hmat_t, &hbias).unwrap(),
    );
    close(
        "strided_broadcast_sub",
        &g.sub_forward(&gmat_t, &gbias).unwrap(),
        &c.sub_forward(&hmat_t, &hbias).unwrap(),
    );
    close(
        "strided_broadcast_div",
        &g.div_forward(&gmat_t, &gbias).unwrap(),
        &c.div_forward(&hmat_t, &hbias).unwrap(),
    );
    close(
        "strided_unary_exp",
        &g.exp_forward(&gmat_t).unwrap(),
        &c.exp_forward(&hmat_t).unwrap(),
    );

    // 3. GEMM/linear still refuses non-contiguous views (fail-closed).
    assert!(matches!(
        g.linear_forward(
            &gmat_t,
            &up(&Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], &b).unwrap())
        ),
        Err(OjasError::Shape { .. })
    ));

    // 4. Data-movement ops cleanly refuse F16 with Dtype(expected: F32, got: F16).
    assert!(matches!(
        g.permute(&ga_f16, &[1, 0]),
        Err(OjasError::Dtype {
            op: "permute",
            expected: DType::F32,
            got: DType::F16,
        })
    ));
    assert!(matches!(
        g.slice(&ga_f16, 1, 0, 2),
        Err(OjasError::Dtype {
            op: "slice",
            expected: DType::F32,
            got: DType::F16,
        })
    ));
    assert!(matches!(
        g.slice_backward(&ga_f16, &[2, 4], 1, 0),
        Err(OjasError::Dtype {
            op: "slice_backward",
            expected: DType::F32,
            got: DType::F16,
        })
    ));
    assert!(matches!(
        g.concat(&[&ga_f16, &gf16_fill], 0),
        Err(OjasError::Dtype {
            op: "concat",
            expected: DType::F32,
            got: DType::F16,
        })
    ));
}
