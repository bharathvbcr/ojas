//! Phase 1 WGSL op coverage: CPU parity, shape-first validation, deferred
//! `NonFinite` attribution, and end-to-end MLP + bidirectional transformer
//! encoder training on `WgpuBackend`.

mod common;

use common::*;
use ojas_core::{
    AdamWConfig, AttentionOpts, Backend, BackendCore, BackendFloat, BackendModule, DType,
    OjasError, Tensor,
};

fn assert_nonfinite(op_name: &str, g: &ojas_wgpu::WgpuBackend, res: Result<(), OjasError>) {
    let err = match res {
        Ok(()) => g
            .sync()
            .expect_err(&format!("{op_name}: expected NonFinite on sync")),
        Err(e) => e,
    };
    match err {
        OjasError::NonFinite { op } => assert_eq!(op, op_name, "wrong faulting op"),
        other => panic!("{op_name}: expected NonFinite, got {other:?}"),
    }
}

fn nan_host(shape: &[usize]) -> Tensor {
    let n: usize = shape.iter().product();
    let mut v = vec![0.25f32; n];
    v[n / 2] = f32::NAN;
    Tensor::from_f32(&v, shape, host_budget()).unwrap()
}

#[test]
fn pointwise_activations_and_scale_parity() {
    let g = gpu();
    let c = cpu();

    for &(seed, shape) in &[(1u64, &[3usize, 17][..]), (2, &[2, 5, 33]), (5, &[1])] {
        let x_h = host(seed, shape);
        let gy_h = host(seed + 100, shape);
        let x = up(&x_h);
        let gy = up(&gy_h);

        close(
            "relu_fwd",
            &g.relu_forward(&x).unwrap(),
            &c.relu_forward(&x_h).unwrap(),
        );
        close(
            "relu_bwd",
            &g.relu_backward(&x, &gy).unwrap(),
            &c.relu_backward(&x_h, &gy_h).unwrap(),
        );

        close(
            "gelu_erf_fwd",
            &g.gelu_erf_forward(&x).unwrap(),
            &c.gelu_erf_forward(&x_h).unwrap(),
        );
        close(
            "gelu_erf_bwd",
            &g.gelu_erf_backward(&x, &gy).unwrap(),
            &c.gelu_erf_backward(&x_h, &gy_h).unwrap(),
        );

        close(
            "gelu_tanh_fwd",
            &g.gelu_tanh_forward(&x).unwrap(),
            &c.gelu_tanh_forward(&x_h).unwrap(),
        );
        close(
            "gelu_tanh_bwd",
            &g.gelu_tanh_backward(&x, &gy).unwrap(),
            &c.gelu_tanh_backward(&x_h, &gy_h).unwrap(),
        );

        let y_tanh_h = c.tanh_forward(&x_h).unwrap();
        let y_tanh = g.tanh_forward(&x).unwrap();
        close("tanh_fwd", &y_tanh, &y_tanh_h);
        close(
            "tanh_bwd",
            &g.tanh_backward(&y_tanh, &gy).unwrap(),
            &c.tanh_backward(&y_tanh_h, &gy_h).unwrap(),
        );

        close(
            "scale_fwd",
            &g.scale_forward(&x, -0.375).unwrap(),
            &c.scale_forward(&x_h, -0.375).unwrap(),
        );
    }

    // Large magnitude inputs to verify tanh/gelu saturation without NaN.
    let extreme_h = Tensor::from_f32(
        &[-100.0, -25.0, -5.0, -0.0, 0.0, 5.0, 25.0, 100.0],
        &[8],
        host_budget(),
    )
    .unwrap();
    let gy_h = host(77, &[8]);
    let extreme = up(&extreme_h);
    let gy = up(&gy_h);
    close(
        "tanh_extreme",
        &g.tanh_forward(&extreme).unwrap(),
        &c.tanh_forward(&extreme_h).unwrap(),
    );
    close(
        "gelu_erf_extreme",
        &g.gelu_erf_forward(&extreme).unwrap(),
        &c.gelu_erf_forward(&extreme_h).unwrap(),
    );
    close(
        "gelu_tanh_extreme",
        &g.gelu_tanh_forward(&extreme).unwrap(),
        &c.gelu_tanh_forward(&extreme_h).unwrap(),
    );
    close(
        "gelu_tanh_bwd_extreme",
        &g.gelu_tanh_backward(&extreme, &gy).unwrap(),
        &c.gelu_tanh_backward(&extreme_h, &gy_h).unwrap(),
    );
}

#[test]
fn broadcast_and_linear_bias_parity() {
    let g = gpu();
    let c = cpu();

    let cases: &[(&[usize], &[usize])] = &[
        (&[2, 3, 4], &[2, 3, 4]),
        (&[2, 1, 5, 1], &[1, 4, 1, 7]),
        (&[3, 4], &[4]),
        (&[1], &[2, 3]),
        (&[], &[2, 3]),
        (&[], &[]),
    ];
    for (idx, &(sa, sb)) in cases.iter().enumerate() {
        let a_h = host(10 + idx as u64, sa);
        let b_h = host(20 + idx as u64, sb);
        let a = up(&a_h);
        let b = up(&b_h);

        let add_h = c.broadcast_add_forward(&a_h, &b_h).unwrap();
        let add_g = g.broadcast_add_forward(&a, &b).unwrap();
        close(&format!("bcast_add_fwd_{idx}"), &add_g, &add_h);

        let gy_h = host(30 + idx as u64, add_h.shape());
        let gy = up(&gy_h);
        let (ga_h, gb_h) = c.broadcast_add_backward(&a_h, &b_h, &gy_h).unwrap();
        let (ga_g, gb_g) = g.broadcast_add_backward(&a, &b, &gy).unwrap();
        close(&format!("bcast_add_ga_{idx}"), &ga_g, &ga_h);
        close(&format!("bcast_add_gb_{idx}"), &gb_g, &gb_h);

        let mul_h = c.broadcast_mul_forward(&a_h, &b_h).unwrap();
        let mul_g = g.broadcast_mul_forward(&a, &b).unwrap();
        close(&format!("bcast_mul_fwd_{idx}"), &mul_g, &mul_h);

        let (ma_h, mb_h) = c.broadcast_mul_backward(&a_h, &b_h, &gy_h).unwrap();
        let (ma_g, mb_g) = g.broadcast_mul_backward(&a, &b, &gy).unwrap();
        close(&format!("bcast_mul_ga_{idx}"), &ma_g, &ma_h);
        close(&format!("bcast_mul_gb_{idx}"), &mb_g, &mb_h);
    }

    // linear_bias F32 (2D and 3D) and Bf16 operands.
    for &(in_s, out_f, in_f) in &[(&[5usize, 13][..], 11usize, 13usize), (&[2, 4, 16], 9, 16)] {
        let x_h = host(40, in_s);
        let w_h = host(41, &[out_f, in_f]);
        let b_h = host(42, &[out_f]);
        let x = up(&x_h);
        let w = up(&w_h);
        let b = up(&b_h);

        let y_h = c.linear_bias_forward(&x_h, &w_h, &b_h).unwrap();
        let y_g = g.linear_bias_forward(&x, &w, &b).unwrap();
        close("linear_bias_fwd", &y_g, &y_h);

        let gy_h = host(43, y_h.shape());
        let gy = up(&gy_h);
        let grad_h = c.linear_bias_backward(&x_h, &w_h, &b_h, &gy_h).unwrap();
        let grad_g = g.linear_bias_backward(&x, &w, &b, &gy).unwrap();
        close("linear_bias_gx", &grad_g.input, &grad_h.input);
        close("linear_bias_gw", &grad_g.weight, &grad_h.weight);
        close("linear_bias_gb", &grad_g.bias, &grad_h.bias);

        // Bf16 operands for x and w.
        let x_bf_h = c.to_bf16(&x_h).unwrap();
        let w_bf_h = c.to_bf16(&w_h).unwrap();
        let x_bf = up(&x_bf_h);
        let w_bf = up(&w_bf_h);
        close(
            "linear_bias_bf16_fwd",
            &g.linear_bias_forward(&x_bf, &w_bf, &b).unwrap(),
            &c.linear_bias_forward(&x_bf_h, &w_bf_h, &b_h).unwrap(),
        );
        let bg_h = c
            .linear_bias_backward(&x_bf_h, &w_bf_h, &b_h, &gy_h)
            .unwrap();
        let bg_g = g.linear_bias_backward(&x_bf, &w_bf, &b, &gy).unwrap();
        close("linear_bias_bf16_gx", &bg_g.input, &bg_h.input);
        close("linear_bias_bf16_gw", &bg_g.weight, &bg_h.weight);
        close("linear_bias_bf16_gb", &bg_g.bias, &bg_h.bias);
    }
}

#[test]
fn norm_softmax_l2_seq_mean_reduce_parity() {
    let g = gpu();
    let c = cpu();

    // LayerNorm across narrow and wide widths.
    for &(rows, dim) in &[(3usize, 7usize), (4, 64), (2, 300)] {
        let x_h = host(50, &[rows, dim]);
        let w_h = host(51, &[dim]);
        let b_h = host(52, &[dim]);
        let gy_h = host(53, &[rows, dim]);
        let (x, w, b, gy) = (up(&x_h), up(&w_h), up(&b_h), up(&gy_h));

        close(
            "ln_fwd",
            &g.layer_norm_forward(&x, &w, &b, 1e-5).unwrap(),
            &c.layer_norm_forward(&x_h, &w_h, &b_h, 1e-5).unwrap(),
        );
        let gr_h = c
            .layer_norm_backward(&x_h, &w_h, &b_h, &gy_h, 1e-5)
            .unwrap();
        let gr_g = g.layer_norm_backward(&x, &w, &b, &gy, 1e-5).unwrap();
        close("ln_gx", &gr_g.input, &gr_h.input);
        close("ln_gw", &gr_g.weight, &gr_h.weight);
        close("ln_gb", &gr_g.bias, &gr_h.bias);
    }

    // Softmax.
    for &shape in &[&[3usize, 11][..], &[2, 4, 280]] {
        let x_h = host(60, shape);
        let gy_h = host(61, shape);
        let (x, gy) = (up(&x_h), up(&gy_h));
        let y_h = c.softmax_forward(&x_h).unwrap();
        let y_g = g.softmax_forward(&x).unwrap();
        close("softmax_fwd", &y_g, &y_h);
        close(
            "softmax_bwd",
            &g.softmax_backward(&y_g, &gy).unwrap(),
            &c.softmax_backward(&y_h, &gy_h).unwrap(),
        );
    }

    // L2 normalize (including a zero row).
    {
        let mut vals = data(70, 3 * 19);
        for v in &mut vals[19..38] {
            *v = 0.0;
        }
        let x_h = Tensor::from_f32(&vals, &[3, 19], host_budget()).unwrap();
        let gy_h = host(71, &[3, 19]);
        let (x, gy) = (up(&x_h), up(&gy_h));
        close(
            "l2_norm_fwd",
            &g.l2_normalize_forward(&x, 1e-6).unwrap(),
            &c.l2_normalize_forward(&x_h, 1e-6).unwrap(),
        );
        close(
            "l2_norm_bwd",
            &g.l2_normalize_backward(&x, &gy, 1e-6).unwrap(),
            &c.l2_normalize_backward(&x_h, &gy_h, 1e-6).unwrap(),
        );
    }

    // SeqMean (with key_lens = 0, partial, exact, > T).
    {
        let x_h = host(80, &[4, 6, 13]);
        let kl_h = host_u32(&[0, 2, 6, 10], &[4]);
        let gy_h = host(81, &[4, 13]);
        let (x, kl, gy) = (up(&x_h), up(&kl_h), up(&gy_h));
        close(
            "seq_mean_fwd",
            &g.seq_mean_forward(&x, &kl).unwrap(),
            &c.seq_mean_forward(&x_h, &kl_h).unwrap(),
        );
        close(
            "seq_mean_bwd",
            &g.seq_mean_backward(&x, &kl, &gy).unwrap(),
            &c.seq_mean_backward(&x_h, &kl_h, &gy_h).unwrap(),
        );
    }

    // Reduce sum & mean across all axes and rank-1 -> rank-0.
    for &(shape, axis) in &[
        (&[3usize, 4, 5][..], 0usize),
        (&[3, 4, 5], 1),
        (&[3, 4, 5], 2),
        (&[17], 0),
    ] {
        let x_h = host(90 + axis as u64, shape);
        let x = up(&x_h);
        let s_h = c.reduce_sum(&x_h, axis).unwrap();
        let s_g = g.reduce_sum(&x, axis).unwrap();
        close("reduce_sum", &s_g, &s_h);

        let m_h = c.reduce_mean(&x_h, axis).unwrap();
        let m_g = g.reduce_mean(&x, axis).unwrap();
        close("reduce_mean", &m_g, &m_h);

        let gy_h = host(95 + axis as u64, s_h.shape());
        let gy = up(&gy_h);
        close(
            "reduce_sum_bwd",
            &g.reduce_sum_backward(&gy, shape, axis).unwrap(),
            &c.reduce_sum_backward(&gy_h, shape, axis).unwrap(),
        );
        close(
            "reduce_mean_bwd",
            &g.reduce_mean_backward(&gy, shape, axis).unwrap(),
            &c.reduce_mean_backward(&gy_h, shape, axis).unwrap(),
        );
    }
}

#[test]
fn layout_and_fill_parity() {
    let g = gpu();
    let c = cpu();

    // Concat along axes 0, 1, 2.
    {
        let a_h = host(101, &[2, 3, 4]);
        let b_h = host(102, &[2, 5, 4]);
        let c_h = host(103, &[2, 1, 4]);
        let (a, b, ct) = (up(&a_h), up(&b_h), up(&c_h));
        close(
            "concat_axis1",
            &g.concat(&[&a, &b, &ct], 1).unwrap(),
            &c.concat(&[&a_h, &b_h, &c_h], 1).unwrap(),
        );
    }

    // Slice & slice_backward.
    {
        let x_h = host(104, &[3, 7, 5]);
        let x = up(&x_h);
        let s_h = c.slice(&x_h, 1, 2, 4).unwrap();
        let s_g = g.slice(&x, 1, 2, 4).unwrap();
        close("slice", &s_g, &s_h);

        let gy_h = host(105, s_h.shape());
        let gy = up(&gy_h);
        close(
            "slice_bwd",
            &g.slice_backward(&gy, &[3, 7, 5], 1, 2).unwrap(),
            &c.slice_backward(&gy_h, &[3, 7, 5], 1, 2).unwrap(),
        );
    }

    // Fill: F32, Bf16 (odd & even), U32 (with bounded feeding embedding_forward).
    {
        close(
            "fill_f32",
            &g.fill(&[3, 5], DType::F32, -2.5).unwrap(),
            &c.fill(&[3, 5], DType::F32, -2.5).unwrap(),
        );
        let bf_odd_g = g.fill(&[7], DType::Bf16, 1.5).unwrap();
        let bf_odd_h = c.fill(&[7], DType::Bf16, 1.5).unwrap();
        assert_eq!(
            g.download(&bf_odd_g).unwrap().bf16_slice().unwrap(),
            bf_odd_h.bf16_slice().unwrap()
        );
        let bf_even_g = g.fill(&[2, 4], DType::Bf16, -0.5).unwrap();
        let bf_even_h = c.fill(&[2, 4], DType::Bf16, -0.5).unwrap();
        assert_eq!(
            g.download(&bf_even_g).unwrap().bf16_slice().unwrap(),
            bf_even_h.bf16_slice().unwrap()
        );

        let u_g = g.fill(&[2, 3], DType::U32, 2.0).unwrap();
        let u_h = c.fill(&[2, 3], DType::U32, 2.0).unwrap();
        assert_eq!(
            g.download(&u_g).unwrap().to_u32_vec().unwrap(),
            u_h.to_u32_vec().unwrap()
        );
        // Verify U32 fill carries its host bound so embedding_forward works without readback.
        let tbl_h = host(106, &[5, 8]);
        let tbl = up(&tbl_h);
        close(
            "fill_u32_embed",
            &g.embedding_forward(&tbl, &u_g).unwrap(),
            &c.embedding_forward(&tbl_h, &u_h).unwrap(),
        );
    }
}

#[test]
fn general_attention_parity() {
    let g = gpu();
    let c = cpu();

    // 1. Non-causal self-attention + GQA + custom scale.
    {
        let q_h = host(201, &[2, 4, 7, 16]);
        let k_h = host(202, &[2, 2, 7, 16]);
        let v_h = host(203, &[2, 2, 7, 16]);
        let gy_h = host(204, &[2, 4, 7, 16]);
        let (q, k, v, gy) = (up(&q_h), up(&k_h), up(&v_h), up(&gy_h));
        let opts = AttentionOpts {
            scale: Some(0.2),
            ..Default::default()
        };
        let y_h = c.attention_forward(&q_h, &k_h, &v_h, opts).unwrap();
        let y_g = g.attention_forward(&q, &k, &v, opts).unwrap();
        close("attn_noncausal_fwd", &y_g, &y_h);

        let (ys_h, lse_h) = c.attention_forward_saving(&q_h, &k_h, &v_h, opts).unwrap();
        let (ys_g, lse_g) = g.attention_forward_saving(&q, &k, &v, opts).unwrap();
        close("attn_noncausal_ys", &ys_g, &ys_h);
        close("attn_noncausal_lse", &lse_g, &lse_h);

        let gr_h = c
            .attention_backward(&q_h, &k_h, &v_h, &ys_h, &lse_h, &gy_h, opts, false)
            .unwrap();
        let gr_g = g
            .attention_backward(&q, &k, &v, &ys_g, &lse_g, &gy, opts, false)
            .unwrap();
        close("attn_noncausal_dq", &gr_g.q, &gr_h.q);
        close("attn_noncausal_dk", &gr_g.k, &gr_h.k);
        close("attn_noncausal_dv", &gr_g.v, &gr_h.v);
        assert!(gr_g.bias.is_none());
    }

    // 2. Cross-attention (Tq != Tk) + causal + window + broadcast bias + bias_grad + key_lens.
    {
        let q_h = host(210, &[2, 4, 5, 20]);
        let k_h = host(211, &[2, 2, 9, 20]);
        let v_h = host(212, &[2, 2, 9, 20]);
        let bias_h = host(213, &[1, 4, 1, 9]);
        let kl_h = host_u32(&[7, 0], &[2]);
        let gy_h = host(214, &[2, 4, 5, 20]);
        let (q, k, v, bias, kl, gy) = (
            up(&q_h),
            up(&k_h),
            up(&v_h),
            up(&bias_h),
            up(&kl_h),
            up(&gy_h),
        );
        let opts_h = AttentionOpts {
            causal: true,
            window: Some(3),
            bias: Some(&bias_h),
            key_lens: Some(&kl_h),
            ..Default::default()
        };
        let opts_g = AttentionOpts {
            causal: true,
            window: Some(3),
            bias: Some(&bias),
            key_lens: Some(&kl),
            ..Default::default()
        };
        let (ys_h, lse_h) = c
            .attention_forward_saving(&q_h, &k_h, &v_h, opts_h)
            .unwrap();
        let (ys_g, lse_g) = g.attention_forward_saving(&q, &k, &v, opts_g).unwrap();
        close("attn_cross_ys", &ys_g, &ys_h);
        close("attn_cross_lse", &lse_g, &lse_h);

        let gr_h = c
            .attention_backward(&q_h, &k_h, &v_h, &ys_h, &lse_h, &gy_h, opts_h, true)
            .unwrap();
        let gr_g = g
            .attention_backward(&q, &k, &v, &ys_g, &lse_g, &gy, opts_g, true)
            .unwrap();
        close("attn_cross_dq", &gr_g.q, &gr_h.q);
        close("attn_cross_dk", &gr_g.k, &gr_h.k);
        close("attn_cross_dv", &gr_g.v, &gr_h.v);
        close(
            "attn_cross_dbias",
            gr_g.bias.as_ref().unwrap(),
            gr_h.bias.as_ref().unwrap(),
        );
    }

    // 3. Non-causal symmetric radius (radius = 1 and radius = 2) + key_lens padding rows.
    for radius in [1usize, 2] {
        let q_h = host(220 + radius as u64, &[2, 2, 6, 12]);
        let k_h = host(221 + radius as u64, &[2, 2, 6, 12]);
        let v_h = host(222 + radius as u64, &[2, 2, 6, 12]);
        let kl_h = host_u32(&[4, 6], &[2]);
        let gy_h = host(223 + radius as u64, &[2, 2, 6, 12]);
        let (q, k, v, kl, gy) = (up(&q_h), up(&k_h), up(&v_h), up(&kl_h), up(&gy_h));
        let opts_h = AttentionOpts {
            radius: Some(radius),
            key_lens: Some(&kl_h),
            ..Default::default()
        };
        let opts_g = AttentionOpts {
            radius: Some(radius),
            key_lens: Some(&kl),
            ..Default::default()
        };
        let (ys_h, lse_h) = c
            .attention_forward_saving(&q_h, &k_h, &v_h, opts_h)
            .unwrap();
        let (ys_g, lse_g) = g.attention_forward_saving(&q, &k, &v, opts_g).unwrap();
        close(&format!("attn_rad{radius}_ys"), &ys_g, &ys_h);
        close(&format!("attn_rad{radius}_lse"), &lse_g, &lse_h);
        let gr_h = c
            .attention_backward(&q_h, &k_h, &v_h, &ys_h, &lse_h, &gy_h, opts_h, false)
            .unwrap();
        let gr_g = g
            .attention_backward(&q, &k, &v, &ys_g, &lse_g, &gy, opts_g, false)
            .unwrap();
        close(&format!("attn_rad{radius}_dq"), &gr_g.q, &gr_h.q);
        close(&format!("attn_rad{radius}_dk"), &gr_g.k, &gr_h.k);
        close(&format!("attn_rad{radius}_dv"), &gr_g.v, &gr_h.v);
    }

    // 4. Bf16 operands + UnsupportedHeadDim > 256.
    {
        let q_h = c.to_bf16(&host(230, &[1, 2, 4, 16])).unwrap();
        let k_h = c.to_bf16(&host(231, &[1, 2, 4, 16])).unwrap();
        let v_h = c.to_bf16(&host(232, &[1, 2, 4, 16])).unwrap();
        let (q, k, v) = (up(&q_h), up(&k_h), up(&v_h));
        close(
            "attn_bf16_fwd",
            &g.attention_forward(&q, &k, &v, AttentionOpts::default())
                .unwrap(),
            &c.attention_forward(&q_h, &k_h, &v_h, AttentionOpts::default())
                .unwrap(),
        );

        let big = up(&host(233, &[1, 1, 2, 260]));
        assert!(matches!(
            g.attention_forward(&big, &big, &big, AttentionOpts::default()),
            Err(OjasError::UnsupportedHeadDim {
                head_dim: 260,
                limit: 256
            })
        ));
    }
}

#[test]
fn shape_first_validation_before_placement() {
    let g = gpu();
    // Host tensors with malformed shapes/dtypes must return the validator's
    // Shape/Dtype/OutOfRange error, never Placement.
    let ids = host_u32(&[1, 2, 3, 4], &[2, 2]);
    let a = host(1, &[2, 3]);
    let b = host(2, &[4, 5]);
    assert!(matches!(g.relu_forward(&ids), Err(OjasError::Dtype { .. })));
    assert!(matches!(
        g.broadcast_add_forward(&a, &b),
        Err(OjasError::Shape { .. })
    ));
    assert!(matches!(
        g.linear_bias_forward(&a, &b, &host(3, &[4])),
        Err(OjasError::Shape { .. })
    ));
    assert!(matches!(
        g.layer_norm_forward(&a, &host(3, &[4]), &host(4, &[4]), 1e-5),
        Err(OjasError::Shape { .. })
    ));
    assert!(matches!(g.reduce_sum(&a, 5), Err(OjasError::Shape { .. })));
    assert!(matches!(
        g.slice(&a, 0, 1, 5),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        g.fill(&[2, 0], DType::F32, 1.0),
        Err(OjasError::Shape { .. })
    ));
    assert!(matches!(
        g.attention_forward(&a, &a, &a, AttentionOpts::default()),
        Err(OjasError::Shape { .. })
    ));
}

#[test]
fn deferred_nonfinite_names_exact_op() {
    let g = fresh();
    let up_f = |t: &Tensor| g.upload(t).unwrap();

    let x = up_f(&host(1, &[2, 4]));
    let x_nan = up_f(&nan_host(&[2, 4]));
    let w4 = up_f(&host(2, &[4]));
    let b4 = up_f(&host(3, &[4]));
    let b4_nan = up_f(&nan_host(&[4]));

    assert_nonfinite("relu_forward", &g, g.relu_forward(&x_nan).map(drop));
    assert_nonfinite("relu_backward", &g, g.relu_backward(&x, &x_nan).map(drop));
    assert_nonfinite("gelu_erf_forward", &g, g.gelu_erf_forward(&x_nan).map(drop));
    assert_nonfinite(
        "gelu_erf_backward",
        &g,
        g.gelu_erf_backward(&x, &x_nan).map(drop),
    );
    assert_nonfinite(
        "gelu_tanh_forward",
        &g,
        g.gelu_tanh_forward(&x_nan).map(drop),
    );
    assert_nonfinite(
        "gelu_tanh_backward",
        &g,
        g.gelu_tanh_backward(&x, &x_nan).map(drop),
    );
    assert_nonfinite("tanh_forward", &g, g.tanh_forward(&x_nan).map(drop));
    assert_nonfinite("tanh_backward", &g, g.tanh_backward(&x, &x_nan).map(drop));
    assert_nonfinite("scale_forward", &g, g.scale_forward(&x_nan, 2.0).map(drop));

    assert_nonfinite(
        "broadcast_add_forward",
        &g,
        g.broadcast_add_forward(&x_nan, &w4).map(drop),
    );
    assert_nonfinite(
        "broadcast_add_backward",
        &g,
        g.broadcast_add_backward(&x_nan, &w4, &x).map(drop),
    );
    assert_nonfinite(
        "broadcast_mul_forward",
        &g,
        g.broadcast_mul_forward(&x_nan, &w4).map(drop),
    );
    assert_nonfinite(
        "broadcast_mul_backward",
        &g,
        g.broadcast_mul_backward(&x_nan, &w4, &x).map(drop),
    );

    let w_lin = up_f(&host(4, &[4, 4]));
    assert_nonfinite(
        "linear_bias_forward",
        &g,
        g.linear_bias_forward(&x, &w_lin, &b4_nan).map(drop),
    );
    assert_nonfinite(
        "linear_bias_backward",
        &g,
        g.linear_bias_backward(&x, &w_lin, &b4_nan, &x).map(drop),
    );

    assert_nonfinite(
        "layer_norm_forward",
        &g,
        g.layer_norm_forward(&x_nan, &w4, &b4, 1e-5).map(drop),
    );
    assert_nonfinite(
        "layer_norm_backward",
        &g,
        g.layer_norm_backward(&x, &w4, &b4_nan, &x, 1e-5).map(drop),
    );

    assert_nonfinite("softmax_forward", &g, g.softmax_forward(&x_nan).map(drop));
    assert_nonfinite(
        "softmax_backward",
        &g,
        g.softmax_backward(&x, &x_nan).map(drop),
    );

    assert_nonfinite(
        "l2_normalize_forward",
        &g,
        g.l2_normalize_forward(&x_nan, 1e-6).map(drop),
    );
    assert_nonfinite(
        "l2_normalize_backward",
        &g,
        g.l2_normalize_backward(&x, &x_nan, 1e-6).map(drop),
    );

    let sx_nan = up_f(&nan_host(&[2, 3, 4]));
    let kl = up_f(&host_u32(&[2, 3], &[2]));
    assert_nonfinite(
        "seq_mean_forward",
        &g,
        g.seq_mean_forward(&sx_nan, &kl).map(drop),
    );
    assert_nonfinite(
        "seq_mean_backward",
        &g,
        g.seq_mean_backward(&sx_nan, &kl, &x).map(drop),
    );

    assert_nonfinite("reduce_sum", &g, g.reduce_sum(&x_nan, 1).map(drop));
    assert_nonfinite(
        "reduce_sum_backward",
        &g,
        g.reduce_sum_backward(&b4_nan, &[2, 4], 0).map(drop),
    );
    assert_nonfinite("reduce_mean", &g, g.reduce_mean(&x_nan, 1).map(drop));
    assert_nonfinite(
        "reduce_mean_backward",
        &g,
        g.reduce_mean_backward(&b4_nan, &[2, 4], 0).map(drop),
    );

    assert_nonfinite("concat", &g, g.concat(&[&x, &x_nan], 0).map(drop));
    assert_nonfinite("slice", &g, g.slice(&x_nan, 0, 0, 1).map(drop));
    assert_nonfinite(
        "slice_backward",
        &g,
        g.slice_backward(&up_f(&nan_host(&[1, 4])), &[2, 4], 0, 0)
            .map(drop),
    );
    assert_nonfinite("fill", &g, g.fill(&[2, 2], DType::F32, f32::NAN).map(drop));

    let q = up_f(&host(6, &[1, 2, 4, 8]));
    let q_nan = up_f(&nan_host(&[1, 2, 4, 8]));
    let (o, lse) = g
        .attention_forward_saving(&q, &q, &q, AttentionOpts::default())
        .unwrap();
    g.sync().unwrap();
    assert_nonfinite(
        "attention_forward",
        &g,
        g.attention_forward(&q_nan, &q, &q, AttentionOpts::default())
            .map(drop),
    );
    assert_nonfinite(
        "attention_forward_saving",
        &g,
        g.attention_forward_saving(&q_nan, &q, &q, AttentionOpts::default())
            .map(drop),
    );
    assert_nonfinite(
        "attention_backward",
        &g,
        g.attention_backward(
            &q,
            &q,
            &q,
            &o,
            &lse,
            &q_nan,
            AttentionOpts::default(),
            false,
        )
        .map(drop),
    );
}

#[test]
fn end_to_end_mlp_training_on_wgpu() {
    let g = gpu();
    let c = cpu();

    let x_h = host(301, &[8, 12]);
    let tgt_h = host_u32(&[0, 1, 2, 3, 0, 1, 2, 3], &[8]);
    let mut w1_h = host(302, &[16, 12]);
    let mut b1_h = host(303, &[16]);
    let mut w2_h = host(304, &[4, 16]);
    let mut b2_h = host(305, &[4]);

    let x_g = up(&x_h);
    let tgt_g = up(&tgt_h);
    let mut w1_g = up(&w1_h);
    let mut b1_g = up(&b1_h);
    let mut w2_g = up(&w2_h);
    let mut b2_g = up(&b2_h);

    let cfg = AdamWConfig {
        lr: 5e-2,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.0,
    };

    let init_state = |b: &dyn Backend, shape: &[usize]| -> (Tensor, Tensor) {
        (
            b.fill(shape, DType::F32, 0.0).unwrap(),
            b.fill(shape, DType::F32, 0.0).unwrap(),
        )
    };
    let mut s_h = [
        init_state(&c, w1_h.shape()),
        init_state(&c, b1_h.shape()),
        init_state(&c, w2_h.shape()),
        init_state(&c, b2_h.shape()),
    ];
    let mut s_g = [
        init_state(g, w1_g.shape()),
        init_state(g, b1_g.shape()),
        init_state(g, w2_g.shape()),
        init_state(g, b2_g.shape()),
    ];

    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;
    for step in 1..=10u64 {
        let run_step = |b: &dyn Backend,
                        x: &Tensor,
                        tgt: &Tensor,
                        params: [&mut Tensor; 4],
                        states: &mut [(Tensor, Tensor); 4]|
         -> f32 {
            let h_pre = b.linear_bias_forward(x, params[0], params[1]).unwrap();
            let h = b.relu_forward(&h_pre).unwrap();
            let logits = b.linear_bias_forward(&h, params[2], params[3]).unwrap();
            let loss = b.cross_entropy_mean_forward(&logits, tgt, None).unwrap();
            let loss_val = b.download(&loss).unwrap().to_f32_vec().unwrap()[0];
            let g_logits = b.cross_entropy_mean_backward(&logits, tgt, None).unwrap();
            let g2 = b
                .linear_bias_backward(&h, params[2], params[3], &g_logits)
                .unwrap();
            let g_hpre = b.relu_backward(&h_pre, &g2.input).unwrap();
            let g1 = b
                .linear_bias_backward(x, params[0], params[1], &g_hpre)
                .unwrap();
            let grads = [g1.weight, g1.bias, g2.weight, g2.bias];
            for (i, (p, gr)) in params.into_iter().zip(grads).enumerate() {
                b.adamw_step(p, &gr, &mut states[i].0, &mut states[i].1, step, cfg)
                    .unwrap();
            }
            loss_val
        };
        let lh = run_step(
            &c,
            &x_h,
            &tgt_h,
            [&mut w1_h, &mut b1_h, &mut w2_h, &mut b2_h],
            &mut s_h,
        );
        let lg = run_step(
            g,
            &x_g,
            &tgt_g,
            [&mut w1_g, &mut b1_g, &mut w2_g, &mut b2_g],
            &mut s_g,
        );
        assert!(lg.is_finite(), "step {step}: non-finite loss {lg}");
        assert!(
            (lg - lh).abs() < 1e-3,
            "step {step}: gpu loss {lg} vs cpu loss {lh}"
        );
        if step == 1 {
            first_loss = lg;
        }
        last_loss = lg;
    }
    assert!(
        last_loss < first_loss * 0.5,
        "MLP loss did not decrease: {first_loss} -> {last_loss}"
    );
}

#[test]
fn end_to_end_transformer_encoder_training_on_wgpu() {
    let g = gpu();
    let c = cpu();

    // [B=2, T=4, D=16], H=2 heads (head_dim=8), FFN hidden=32, 4 classes.
    let x_h = host(401, &[2, 4, 16]);
    let tgt_h = host_u32(&[0, 3], &[2]);
    let ln1_w_h = Tensor::from_f32(&[1.0; 16], &[16], host_budget()).unwrap();
    let ln1_b_h = Tensor::from_f32(&[0.0; 16], &[16], host_budget()).unwrap();
    let qkv_w_h = host(402, &[48, 16]);
    let qkv_b_h = host(403, &[48]);
    let out_w_h = host(404, &[16, 16]);
    let out_b_h = host(405, &[16]);
    let ln2_w_h = Tensor::from_f32(&[1.0; 16], &[16], host_budget()).unwrap();
    let ln2_b_h = Tensor::from_f32(&[0.0; 16], &[16], host_budget()).unwrap();
    let ff1_w_h = host(406, &[32, 16]);
    let ff1_b_h = host(407, &[32]);
    let ff2_w_h = host(408, &[16, 32]);
    let ff2_b_h = host(409, &[16]);
    let cls_w_h = host(410, &[4, 16]);
    let cls_b_h = host(411, &[4]);

    let x_g = up(&x_h);
    let tgt_g = up(&tgt_h);
    let mut p_h = vec![
        ln1_w_h, ln1_b_h, qkv_w_h, qkv_b_h, out_w_h, out_b_h, ln2_w_h, ln2_b_h, ff1_w_h, ff1_b_h,
        ff2_w_h, ff2_b_h, cls_w_h, cls_b_h,
    ];
    let mut p_g: Vec<Tensor> = p_h.iter().map(up).collect();

    let cfg = AdamWConfig {
        lr: 3e-2,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.0,
    };
    let mut s_h: Vec<(Tensor, Tensor)> = p_h
        .iter()
        .map(|p| {
            (
                c.fill(p.shape(), DType::F32, 0.0).unwrap(),
                c.fill(p.shape(), DType::F32, 0.0).unwrap(),
            )
        })
        .collect();
    let mut s_g: Vec<(Tensor, Tensor)> = p_g
        .iter()
        .map(|p| {
            (
                g.fill(p.shape(), DType::F32, 0.0).unwrap(),
                g.fill(p.shape(), DType::F32, 0.0).unwrap(),
            )
        })
        .collect();

    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;
    for step in 1..=8u64 {
        let run_step = |b: &dyn Backend,
                        x: &Tensor,
                        tgt: &Tensor,
                        params: &mut [Tensor],
                        states: &mut [(Tensor, Tensor)]|
         -> f32 {
            // Forward
            let h1 = b
                .layer_norm_forward(x, &params[0], &params[1], 1e-5)
                .unwrap();
            let qkv = b.linear_bias_forward(&h1, &params[2], &params[3]).unwrap();
            let q0 = b.slice(&qkv, 2, 0, 16).unwrap();
            let k0 = b.slice(&qkv, 2, 16, 16).unwrap();
            let v0 = b.slice(&qkv, 2, 32, 16).unwrap();
            let q = b
                .permute(&q0.reshape(&[2, 4, 2, 8]).unwrap(), &[0, 2, 1, 3])
                .unwrap();
            let k = b
                .permute(&k0.reshape(&[2, 4, 2, 8]).unwrap(), &[0, 2, 1, 3])
                .unwrap();
            let v = b
                .permute(&v0.reshape(&[2, 4, 2, 8]).unwrap(), &[0, 2, 1, 3])
                .unwrap();
            let (attn, lse) = b
                .attention_forward_saving(&q, &k, &v, AttentionOpts::default())
                .unwrap();
            let attn_flat = b
                .permute(&attn, &[0, 2, 1, 3])
                .unwrap()
                .reshape(&[2, 4, 16])
                .unwrap();
            let proj = b
                .linear_bias_forward(&attn_flat, &params[4], &params[5])
                .unwrap();
            let x1 = b.residual_add_forward(x, &proj).unwrap();
            let h2 = b
                .layer_norm_forward(&x1, &params[6], &params[7], 1e-5)
                .unwrap();
            let f1_pre = b.linear_bias_forward(&h2, &params[8], &params[9]).unwrap();
            let f1 = b.gelu_erf_forward(&f1_pre).unwrap();
            let f2 = b
                .linear_bias_forward(&f1, &params[10], &params[11])
                .unwrap();
            let x2 = b.residual_add_forward(&x1, &f2).unwrap();
            let pooled = b.reduce_mean(&x2, 1).unwrap();
            let logits = b
                .linear_bias_forward(&pooled, &params[12], &params[13])
                .unwrap();
            let loss = b.cross_entropy_mean_forward(&logits, tgt, None).unwrap();
            let loss_val = b.download(&loss).unwrap().to_f32_vec().unwrap()[0];

            // Backward
            let g_logits = b.cross_entropy_mean_backward(&logits, tgt, None).unwrap();
            let g_cls = b
                .linear_bias_backward(&pooled, &params[12], &params[13], &g_logits)
                .unwrap();
            let g_x2 = b
                .reduce_mean_backward(&g_cls.input, &[2, 4, 16], 1)
                .unwrap();
            let (g_x1_res, g_f2) = b.residual_add_backward(&x1, &f2, &g_x2).unwrap();
            let g_ff2 = b
                .linear_bias_backward(&f1, &params[10], &params[11], &g_f2)
                .unwrap();
            let g_f1_pre = b.gelu_erf_backward(&f1_pre, &g_ff2.input).unwrap();
            let g_ff1 = b
                .linear_bias_backward(&h2, &params[8], &params[9], &g_f1_pre)
                .unwrap();
            let g_ln2 = b
                .layer_norm_backward(&x1, &params[6], &params[7], &g_ff1.input, 1e-5)
                .unwrap();
            let g_x1 = b.residual_add_forward(&g_x1_res, &g_ln2.input).unwrap();
            let (_, g_proj) = b.residual_add_backward(x, &proj, &g_x1).unwrap();
            let g_out = b
                .linear_bias_backward(&attn_flat, &params[4], &params[5], &g_proj)
                .unwrap();
            let g_attn = b
                .permute(&g_out.input.reshape(&[2, 4, 2, 8]).unwrap(), &[0, 2, 1, 3])
                .unwrap();
            let g_att = b
                .attention_backward(
                    &q,
                    &k,
                    &v,
                    &attn,
                    &lse,
                    &g_attn,
                    AttentionOpts::default(),
                    false,
                )
                .unwrap();
            let gq0 = b
                .permute(&g_att.q, &[0, 2, 1, 3])
                .unwrap()
                .reshape(&[2, 4, 16])
                .unwrap();
            let gk0 = b
                .permute(&g_att.k, &[0, 2, 1, 3])
                .unwrap()
                .reshape(&[2, 4, 16])
                .unwrap();
            let gv0 = b
                .permute(&g_att.v, &[0, 2, 1, 3])
                .unwrap()
                .reshape(&[2, 4, 16])
                .unwrap();
            let g_qkv = b.concat(&[&gq0, &gk0, &gv0], 2).unwrap();
            let g_qkv_lin = b
                .linear_bias_backward(&h1, &params[2], &params[3], &g_qkv)
                .unwrap();
            let g_ln1 = b
                .layer_norm_backward(x, &params[0], &params[1], &g_qkv_lin.input, 1e-5)
                .unwrap();

            let grads = [
                g_ln1.weight,
                g_ln1.bias,
                g_qkv_lin.weight,
                g_qkv_lin.bias,
                g_out.weight,
                g_out.bias,
                g_ln2.weight,
                g_ln2.bias,
                g_ff1.weight,
                g_ff1.bias,
                g_ff2.weight,
                g_ff2.bias,
                g_cls.weight,
                g_cls.bias,
            ];
            for (i, (p, gr)) in params.iter_mut().zip(grads).enumerate() {
                b.adamw_step(p, &gr, &mut states[i].0, &mut states[i].1, step, cfg)
                    .unwrap();
            }
            loss_val
        };
        let lh = run_step(&c, &x_h, &tgt_h, &mut p_h, &mut s_h);
        let lg = run_step(g, &x_g, &tgt_g, &mut p_g, &mut s_g);
        assert!(lg.is_finite(), "step {step}: non-finite loss {lg}");
        assert!(
            (lg - lh).abs() < 2e-3,
            "step {step}: gpu loss {lg} vs cpu loss {lh}"
        );
        if step == 1 {
            first_loss = lg;
        }
        last_loss = lg;
    }
    assert!(
        last_loss < first_loss * 0.5,
        "Encoder loss did not decrease: {first_loss} -> {last_loss}"
    );
}
