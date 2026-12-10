//! Parity, shape-first validation, deferred non-finite faults, Autocast policy
//! compliance, and end-to-end MLP training on `WgpuBackend` for:
//! - the 23 minimal irreducible WGSL primitives (`relu_*`, `tanh_*`,
//!   `gelu_erf_*`, `scale_forward`, `broadcast_add_*`, `broadcast_mul_*`,
//!   `layer_norm_*`, `softmax_*`, `reduce_sum*`, `reduce_mean*`, `concat`,
//!   `slice`, `slice_backward`, `fill`); and
//! - the 8 composed device-only trait defaults (`linear_bias_*`,
//!   `channel_layer_norm_*`, `gelu_tanh_*`, `l2_normalize_*`).

mod common;

use common::*;
use ojas_core::{
    AdamWConfig, Autocast, BackendCore, BackendFloat, BackendModule, DType, OjasError, Tensor,
};

#[test]
fn wgsl_primitives_match_cpu_parity() {
    let g = gpu();
    let c = cpu();

    // relu_forward / relu_backward
    let x = host(1, &[3, 7]);
    let gy = host(2, &[3, 7]);
    close(
        "relu_fwd",
        &g.relu_forward(&up(&x)).unwrap(),
        &c.relu_forward(&x).unwrap(),
    );
    close(
        "relu_bwd",
        &g.relu_backward(&up(&x), &up(&gy)).unwrap(),
        &c.relu_backward(&x, &gy).unwrap(),
    );

    // tanh_forward / tanh_backward (including large saturating values)
    let tx = Tensor::from_f32(
        &[-50.0, -5.0, -0.5, 0.0, 0.5, 5.0, 50.0],
        &[7],
        host_budget(),
    )
    .unwrap();
    let tgy = host(3, &[7]);
    let ty_c = c.tanh_forward(&tx).unwrap();
    let ty_g = g.tanh_forward(&up(&tx)).unwrap();
    close("tanh_fwd", &ty_g, &ty_c);
    close(
        "tanh_bwd",
        &g.tanh_backward(&ty_g, &up(&tgy)).unwrap(),
        &c.tanh_backward(&ty_c, &tgy).unwrap(),
    );

    // gelu_erf_forward / gelu_erf_backward
    let gx = host(4, &[4, 9]);
    let ggy = host(5, &[4, 9]);
    close(
        "gelu_erf_fwd",
        &g.gelu_erf_forward(&up(&gx)).unwrap(),
        &c.gelu_erf_forward(&gx).unwrap(),
    );
    close(
        "gelu_erf_bwd",
        &g.gelu_erf_backward(&up(&gx), &up(&ggy)).unwrap(),
        &c.gelu_erf_backward(&gx, &ggy).unwrap(),
    );

    // scale_forward (including rank 0)
    close(
        "scale_fwd",
        &g.scale_forward(&up(&gx), -2.25).unwrap(),
        &c.scale_forward(&gx, -2.25).unwrap(),
    );
    let s0 = host(6, &[]);
    close(
        "scale_fwd_r0",
        &g.scale_forward(&up(&s0), 3.5).unwrap(),
        &c.scale_forward(&s0, 3.5).unwrap(),
    );

    // broadcast_add / broadcast_mul forward & backward (multi-rank + rank 0)
    let ba = host(7, &[2, 1, 5]);
    let bb = host(8, &[3, 5]);
    let bgy = host(9, &[2, 3, 5]);
    close(
        "bcast_add_fwd",
        &g.broadcast_add_forward(&up(&ba), &up(&bb)).unwrap(),
        &c.broadcast_add_forward(&ba, &bb).unwrap(),
    );
    let (ga_g, gb_g) = g
        .broadcast_add_backward(&up(&ba), &up(&bb), &up(&bgy))
        .unwrap();
    let (ga_c, gb_c) = c.broadcast_add_backward(&ba, &bb, &bgy).unwrap();
    close("bcast_add_bwd_a", &ga_g, &ga_c);
    close("bcast_add_bwd_b", &gb_g, &gb_c);

    close(
        "bcast_mul_fwd",
        &g.broadcast_mul_forward(&up(&ba), &up(&bb)).unwrap(),
        &c.broadcast_mul_forward(&ba, &bb).unwrap(),
    );
    let (ma_g, mb_g) = g
        .broadcast_mul_backward(&up(&ba), &up(&bb), &up(&bgy))
        .unwrap();
    let (ma_c, mb_c) = c.broadcast_mul_backward(&ba, &bb, &bgy).unwrap();
    close("bcast_mul_bwd_a", &ma_g, &ma_c);
    close("bcast_mul_bwd_b", &mb_g, &mb_c);

    // Broadcast with rank-0 scalar
    let (sga_g, sgb_g) = g
        .broadcast_mul_backward(&up(&s0), &up(&ba), &up(&ba))
        .unwrap();
    let (sga_c, sgb_c) = c.broadcast_mul_backward(&s0, &ba, &ba).unwrap();
    close("bcast_mul_r0_a", &sga_g, &sga_c);
    close("bcast_mul_r0_b", &sgb_g, &sgb_c);

    // layer_norm_forward / layer_norm_backward
    let lx = host(10, &[3, 4, 17]);
    let lw = host(11, &[17]);
    let lb = host(12, &[17]);
    let lgy = host(13, &[3, 4, 17]);
    close(
        "ln_fwd",
        &g.layer_norm_forward(&up(&lx), &up(&lw), &up(&lb), 1e-5)
            .unwrap(),
        &c.layer_norm_forward(&lx, &lw, &lb, 1e-5).unwrap(),
    );
    let lg_g = g
        .layer_norm_backward(&up(&lx), &up(&lw), &up(&lb), &up(&lgy), 1e-5)
        .unwrap();
    let lg_c = c.layer_norm_backward(&lx, &lw, &lb, &lgy, 1e-5).unwrap();
    close("ln_bwd_dx", &lg_g.input, &lg_c.input);
    close("ln_bwd_dw", &lg_g.weight, &lg_c.weight);
    close("ln_bwd_db", &lg_g.bias, &lg_c.bias);

    // softmax_forward / softmax_backward
    let sx = host(14, &[4, 19]);
    let sgy = host(15, &[4, 19]);
    let sy_c = c.softmax_forward(&sx).unwrap();
    let sy_g = g.softmax_forward(&up(&sx)).unwrap();
    close("softmax_fwd", &sy_g, &sy_c);
    close(
        "softmax_bwd",
        &g.softmax_backward(&sy_g, &up(&sgy)).unwrap(),
        &c.softmax_backward(&sy_c, &sgy).unwrap(),
    );

    // reduce_sum / reduce_sum_backward / reduce_mean / reduce_mean_backward
    let rx = host(16, &[2, 3, 5]);
    for axis in 0..3 {
        let rs_c = c.reduce_sum(&rx, axis).unwrap();
        let rs_g = g.reduce_sum(&up(&rx), axis).unwrap();
        close("reduce_sum", &rs_g, &rs_c);
        let rgy = host(17 + axis as u64, rs_c.shape());
        close(
            "reduce_sum_bwd",
            &g.reduce_sum_backward(&up(&rgy), rx.shape(), axis).unwrap(),
            &c.reduce_sum_backward(&rgy, rx.shape(), axis).unwrap(),
        );

        let rm_c = c.reduce_mean(&rx, axis).unwrap();
        let rm_g = g.reduce_mean(&up(&rx), axis).unwrap();
        close("reduce_mean", &rm_g, &rm_c);
        close(
            "reduce_mean_bwd",
            &g.reduce_mean_backward(&up(&rgy), rx.shape(), axis).unwrap(),
            &c.reduce_mean_backward(&rgy, rx.shape(), axis).unwrap(),
        );
    }

    // concat / slice / slice_backward
    let c0 = host(20, &[2, 3, 4]);
    let c1 = host(21, &[2, 5, 4]);
    let c2 = host(22, &[2, 1, 4]);
    let cat_c = c.concat(&[&c0, &c1, &c2], 1).unwrap();
    let cat_g = g.concat(&[&up(&c0), &up(&c1), &up(&c2)], 1).unwrap();
    close("concat", &cat_g, &cat_c);

    let sl_c = c.slice(&cat_c, 1, 2, 4).unwrap();
    let sl_g = g.slice(&cat_g, 1, 2, 4).unwrap();
    close("slice", &sl_g, &sl_c);

    let sl_gy = host(23, sl_c.shape());
    close(
        "slice_bwd",
        &g.slice_backward(&up(&sl_gy), cat_c.shape(), 1, 2).unwrap(),
        &c.slice_backward(&sl_gy, cat_c.shape(), 1, 2).unwrap(),
    );

    // fill: F32, U32 (including feeding embedding_forward), Bf16 (even & odd lengths)
    let ff_g = g.fill(&[2, 3], DType::F32, -1.25).unwrap();
    assert_eq!(down(&ff_g), vec![-1.25; 6]);

    let fu_g = g.fill(&[2, 3], DType::U32, 2.0).unwrap();
    assert_eq!(g.download(&fu_g).unwrap().u32_slice().unwrap(), &[2u32; 6]);
    let emb_tbl = up(&host(24, &[4, 8]));
    let emb_y = g.embedding_forward(&emb_tbl, &fu_g).unwrap();
    assert_eq!(emb_y.shape(), &[2, 3, 8]);

    let fb_odd = g.fill(&[5], DType::Bf16, 1.5).unwrap();
    assert_eq!(fb_odd.dtype(), DType::Bf16);
    assert_eq!(down(&g.to_f32(&fb_odd).unwrap()), vec![1.5; 5]);

    let fb_even = g.fill(&[2, 2], DType::Bf16, -0.5).unwrap();
    assert_eq!(fb_even.dtype(), DType::Bf16);
    assert_eq!(down(&g.to_f32(&fb_even).unwrap()), vec![-0.5; 4]);
}

#[test]
fn composed_trait_defaults_match_cpu_parity_on_wgpu() {
    let g = gpu();
    let c = cpu();

    // 1. linear_bias_forward / linear_bias_backward (2D and 3D)
    for x_shape in [&[4usize, 7][..], &[2, 3, 7][..]] {
        let x = host(30, x_shape);
        let w = host(31, &[5, 7]);
        let b = host(32, &[5]);
        let y_c = c.linear_bias_forward(&x, &w, &b).unwrap();
        let y_g = g.linear_bias_forward(&up(&x), &up(&w), &up(&b)).unwrap();
        close("linear_bias_fwd", &y_g, &y_c);

        let gy = host(33, y_c.shape());
        let g_c = c.linear_bias_backward(&x, &w, &b, &gy).unwrap();
        let g_g = g
            .linear_bias_backward(&up(&x), &up(&w), &up(&b), &up(&gy))
            .unwrap();
        close("linear_bias_bwd_dx", &g_g.input, &g_c.input);
        close("linear_bias_bwd_dw", &g_g.weight, &g_c.weight);
        close("linear_bias_bwd_db", &g_g.bias, &g_c.bias);
    }

    // 2. channel_layer_norm_forward / channel_layer_norm_backward
    let img = host(34, &[2, 6, 4, 5]);
    let cw = host(35, &[6]);
    let cb = host(36, &[6]);
    let cgy = host(37, &[2, 6, 4, 5]);
    close(
        "channel_ln_fwd",
        &g.channel_layer_norm_forward(&up(&img), &up(&cw), &up(&cb), 1e-5)
            .unwrap(),
        &c.channel_layer_norm_forward(&img, &cw, &cb, 1e-5).unwrap(),
    );
    let clg_g = g
        .channel_layer_norm_backward(&up(&img), &up(&cw), &up(&cb), &up(&cgy), 1e-5)
        .unwrap();
    let clg_c = c
        .channel_layer_norm_backward(&img, &cw, &cb, &cgy, 1e-5)
        .unwrap();
    close("channel_ln_bwd_dx", &clg_g.input, &clg_c.input);
    close("channel_ln_bwd_dw", &clg_g.weight, &clg_c.weight);
    close("channel_ln_bwd_db", &clg_g.bias, &clg_c.bias);

    // 3. gelu_tanh_forward / gelu_tanh_backward (including rank 0)
    for shape in [&[3usize, 8][..], &[][..]] {
        let gx = host(38, shape);
        let ggy = host(39, shape);
        close(
            "gelu_tanh_fwd",
            &g.gelu_tanh_forward(&up(&gx)).unwrap(),
            &c.gelu_tanh_forward(&gx).unwrap(),
        );
        close(
            "gelu_tanh_bwd",
            &g.gelu_tanh_backward(&up(&gx), &up(&ggy)).unwrap(),
            &c.gelu_tanh_backward(&gx, &ggy).unwrap(),
        );
    }

    // 4. l2_normalize_forward / l2_normalize_backward
    // Mix rows with norm >> eps (normal) and norm << eps (clamped to eps).
    let l2_vals = vec![
        // Row 0: large norm
        1.2, -0.7, 0.5, 2.1, -1.3, 0.8, // Row 1: tiny norm << eps = 0.5
        1e-4, -2e-4, 0.0, 1e-4, -1e-4, 2e-4, // Row 2: zero row
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // Row 3: norm near eps = 0.5 (slightly above)
        0.3, 0.3, 0.3, 0.3, 0.0, 0.0,
    ];
    let l2x = Tensor::from_f32(&l2_vals, &[4, 6], host_budget()).unwrap();
    let l2gy = host(40, &[4, 6]);
    for eps in [1e-6f32, 0.5f32] {
        close(
            "l2_norm_fwd",
            &g.l2_normalize_forward(&up(&l2x), eps).unwrap(),
            &c.l2_normalize_forward(&l2x, eps).unwrap(),
        );
        close(
            "l2_norm_bwd",
            &g.l2_normalize_backward(&up(&l2x), &up(&l2gy), eps).unwrap(),
            &c.l2_normalize_backward(&l2x, &l2gy, eps).unwrap(),
        );
    }
}

#[test]
fn composed_defaults_validate_shapes_under_their_own_names() {
    let g = gpu();
    let x = up(&host(50, &[2, 4]));
    let bad_w = up(&host(51, &[3, 5]));
    let b = up(&host(52, &[3]));
    let gy = up(&host(53, &[2, 3]));

    match g.linear_bias_forward(&x, &bad_w, &b) {
        Err(OjasError::Shape { op, .. }) => assert_eq!(op, "linear_bias_forward"),
        other => panic!("expected Shape under linear_bias_forward, got {other:?}"),
    }
    match g.linear_bias_backward(&x, &bad_w, &b, &gy) {
        Err(OjasError::Shape { op, .. }) => assert_eq!(op, "linear_bias_backward"),
        other => panic!("expected Shape under linear_bias_backward, got {other:?}"),
    }
    match g.channel_layer_norm_forward(&x, &b, &b, 1e-5) {
        Err(OjasError::Shape { op, .. }) => assert_eq!(op, "channel_layer_norm_forward"),
        other => panic!("expected Shape under channel_layer_norm_forward, got {other:?}"),
    }
    match g.channel_layer_norm_backward(&x, &b, &b, &x, 1e-5) {
        Err(OjasError::Shape { op, .. }) => assert_eq!(op, "channel_layer_norm_backward"),
        other => panic!("expected Shape under channel_layer_norm_backward, got {other:?}"),
    }
    match g.gelu_tanh_backward(&x, &gy) {
        Err(OjasError::Shape { op, .. }) => assert_eq!(op, "gelu_tanh_backward"),
        other => panic!("expected Shape under gelu_tanh_backward, got {other:?}"),
    }
    match g.l2_normalize_forward(&x, 0.0) {
        Err(OjasError::OutOfRange { op, .. }) => assert_eq!(op, "l2_normalize_forward"),
        other => panic!("expected OutOfRange under l2_normalize_forward, got {other:?}"),
    }
    match g.l2_normalize_backward(&x, &gy, 1e-6) {
        Err(OjasError::Shape { op, .. }) => assert_eq!(op, "l2_normalize_backward"),
        other => panic!("expected Shape under l2_normalize_backward, got {other:?}"),
    }
}

#[test]
fn deferred_nonfinite_faults_on_primitives_and_composed_defaults() {
    // 1. Primitive fault (beyond 64-bit boundary, e.g. reduce_sum at op 65, slice at op 70)
    {
        let g = fresh();
        let bad = Tensor::from_f32(&[1.0, f32::NAN, 2.0, 3.0], &[2, 2], host_budget()).unwrap();
        let bad_d = g.upload(&bad).unwrap();
        let _ = g.reduce_sum(&bad_d, 1).unwrap();
        match g.sync() {
            Err(OjasError::NonFinite { op }) => assert_eq!(op, "reduce_sum"),
            other => panic!("expected NonFinite(reduce_sum), got {other:?}"),
        }
    }
    {
        let g = fresh();
        // NaN outside the sliced window still faults under "slice".
        let bad =
            Tensor::from_f32(&[1.0, 2.0, f32::INFINITY, 4.0], &[2, 2], host_budget()).unwrap();
        let bad_d = g.upload(&bad).unwrap();
        let _ = g.slice(&bad_d, 0, 0, 1).unwrap();
        match g.sync() {
            Err(OjasError::NonFinite { op }) => assert_eq!(op, "slice"),
            other => panic!("expected NonFinite(slice), got {other:?}"),
        }
    }
    // 2. Composed default fault reports the faulting inner primitive's name on WgpuBackend.
    {
        let g = fresh();
        let bad = Tensor::from_f32(&[1.0, f32::NAN, 2.0, 3.0], &[2, 2], host_budget()).unwrap();
        let bad_d = g.upload(&bad).unwrap();
        let _ = g.gelu_tanh_forward(&bad_d).unwrap();
        match g.sync() {
            Err(OjasError::NonFinite { op }) => assert_eq!(op, "mul_forward"),
            other => {
                panic!("expected NonFinite(mul_forward) from gelu_tanh_forward, got {other:?}")
            }
        }
    }
    {
        let g = fresh();
        let x = g.upload(&host(60, &[2, 4])).unwrap();
        let w = g.upload(&host(61, &[3, 4])).unwrap();
        let bad_b = g
            .upload(&Tensor::from_f32(&[0.0, f32::NAN, 0.0], &[3], host_budget()).unwrap())
            .unwrap();
        let _ = g.linear_bias_forward(&x, &w, &bad_b).unwrap();
        match g.sync() {
            Err(OjasError::NonFinite { op }) => assert_eq!(op, "broadcast_add_forward"),
            other => panic!(
                "expected NonFinite(broadcast_add_forward) from linear_bias_forward, got {other:?}"
            ),
        }
    }
}

#[test]
fn autocast_composed_ops_match_cpu_without_double_rounding() {
    let g = Autocast::new(gpu());
    let c = Autocast::new(cpu());

    // linear_bias (Matmul class): inputs cast to bf16, inner runs in f32 without double rounding.
    let x = host(70, &[4, 8]);
    let w = host(71, &[6, 8]);
    let b = host(72, &[6]);
    let y_c = c.linear_bias_forward(&x, &w, &b).unwrap();
    let y_g = g.linear_bias_forward(&up(&x), &up(&w), &up(&b)).unwrap();
    close("autocast_linear_bias_fwd", &y_g, &y_c);

    let gy = host(73, &[4, 6]);
    let lb_c = c.linear_bias_backward(&x, &w, &b, &gy).unwrap();
    let lb_g = g
        .linear_bias_backward(&up(&x), &up(&w), &up(&b), &up(&gy))
        .unwrap();
    close("autocast_linear_bias_bwd_dx", &lb_g.input, &lb_c.input);
    close("autocast_linear_bias_bwd_dw", &lb_g.weight, &lb_c.weight);
    close("autocast_linear_bias_bwd_db", &lb_g.bias, &lb_c.bias);

    // channel_layer_norm (Norm class): runs in f32.
    let img = host(74, &[2, 4, 3, 3]);
    let cw = host(75, &[4]);
    let cb = host(76, &[4]);
    let cgy = host(77, &[2, 4, 3, 3]);
    close(
        "autocast_channel_ln_fwd",
        &g.channel_layer_norm_forward(&up(&img), &up(&cw), &up(&cb), 1e-5)
            .unwrap(),
        &c.channel_layer_norm_forward(&img, &cw, &cb, 1e-5).unwrap(),
    );
    let cl_g = g
        .channel_layer_norm_backward(&up(&img), &up(&cw), &up(&cb), &up(&cgy), 1e-5)
        .unwrap();
    let cl_c = c
        .channel_layer_norm_backward(&img, &cw, &cb, &cgy, 1e-5)
        .unwrap();
    close("autocast_channel_ln_bwd_dx", &cl_g.input, &cl_c.input);
    close("autocast_channel_ln_bwd_dw", &cl_g.weight, &cl_c.weight);
    close("autocast_channel_ln_bwd_db", &cl_g.bias, &cl_c.bias);

    // gelu_tanh (Elementwise class)
    let gx = host(78, &[3, 7]);
    let ggy = host(79, &[3, 7]);
    close(
        "autocast_gelu_tanh_fwd",
        &g.gelu_tanh_forward(&up(&gx)).unwrap(),
        &c.gelu_tanh_forward(&gx).unwrap(),
    );
    close(
        "autocast_gelu_tanh_bwd",
        &g.gelu_tanh_backward(&up(&gx), &up(&ggy)).unwrap(),
        &c.gelu_tanh_backward(&gx, &ggy).unwrap(),
    );

    // l2_normalize (Reduction class): runs in f32.
    let l2x = host(80, &[3, 8]);
    let l2gy = host(81, &[3, 8]);
    close(
        "autocast_l2_fwd",
        &g.l2_normalize_forward(&up(&l2x), 1e-6).unwrap(),
        &c.l2_normalize_forward(&l2x, 1e-6).unwrap(),
    );
    close(
        "autocast_l2_bwd",
        &g.l2_normalize_backward(&up(&l2x), &up(&l2gy), 1e-6)
            .unwrap(),
        &c.l2_normalize_backward(&l2x, &l2gy, 1e-6).unwrap(),
    );
}

#[test]
fn end_to_end_mlp_training_with_bias_relu_gelu_and_layernorm() {
    // Train a 3-layer MLP:
    //   x -> linear_bias -> layer_norm -> gelu_tanh -> linear_bias -> relu
    //     -> linear_bias -> gelu_erf -> cross_entropy_mean
    // for 8 AdamW steps on both WgpuBackend and CpuBackend, verifying loss
    // drops substantially and matches CPU.
    let g = gpu();
    let c = cpu();

    let x_h = host(90, &[8, 12]);
    let targets_h = host_u32(&[0, 1, 2, 3, 1, 2, 3, 0], &[8]);

    let w1_h = host(91, &[16, 12]);
    let b1_h = host(92, &[16]);
    let ln_w_h = host(93, &[16]);
    let ln_b_h = host(94, &[16]);
    let w2_h = host(95, &[16, 16]);
    let b2_h = host(96, &[16]);
    let w3_h = host(97, &[4, 16]);
    let b3_h = host(98, &[4]);

    let run = |b: &dyn ojas_core::Backend, on_gpu: bool| -> Vec<f32> {
        let prep_f32 = |t: &Tensor| {
            if on_gpu {
                b.upload(t).unwrap()
            } else {
                Tensor::from_f32(&t.to_f32_vec().unwrap(), t.shape(), host_budget()).unwrap()
            }
        };
        let x = prep_f32(&x_h);
        let targets = if on_gpu {
            b.upload(&targets_h).unwrap()
        } else {
            targets_h.clone()
        };
        let mut params = [
            prep_f32(&w1_h),
            prep_f32(&b1_h),
            prep_f32(&ln_w_h),
            prep_f32(&ln_b_h),
            prep_f32(&w2_h),
            prep_f32(&b2_h),
            prep_f32(&w3_h),
            prep_f32(&b3_h),
        ];
        let mut m: Vec<Tensor> = params
            .iter()
            .map(|p| b.fill(p.shape(), DType::F32, 0.0).unwrap())
            .collect();
        let mut v: Vec<Tensor> = params
            .iter()
            .map(|p| b.fill(p.shape(), DType::F32, 0.0).unwrap())
            .collect();
        let cfg = AdamWConfig {
            lr: 0.05,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
        };
        let mut losses = Vec::new();
        for step in 1..=8u64 {
            let h1 = b.linear_bias_forward(&x, &params[0], &params[1]).unwrap();
            let h1_ln = b
                .layer_norm_forward(&h1, &params[2], &params[3], 1e-5)
                .unwrap();
            let a1 = b.gelu_tanh_forward(&h1_ln).unwrap();
            let h2 = b.linear_bias_forward(&a1, &params[4], &params[5]).unwrap();
            let a2 = b.relu_forward(&h2).unwrap();
            let a2_g = b.gelu_erf_forward(&a2).unwrap();
            let logits = b
                .linear_bias_forward(&a2_g, &params[6], &params[7])
                .unwrap();
            let loss = b
                .cross_entropy_mean_forward(&logits, &targets, None)
                .unwrap();
            let loss_val = b.download(&loss).unwrap().to_f32_vec().unwrap()[0];
            losses.push(loss_val);

            let dlogits = b
                .cross_entropy_mean_backward(&logits, &targets, None)
                .unwrap();
            let g3 = b
                .linear_bias_backward(&a2_g, &params[6], &params[7], &dlogits)
                .unwrap();
            let da2 = b.gelu_erf_backward(&a2, &g3.input).unwrap();
            let dh2 = b.relu_backward(&h2, &da2).unwrap();
            let g2 = b
                .linear_bias_backward(&a1, &params[4], &params[5], &dh2)
                .unwrap();
            let dh1_ln = b.gelu_tanh_backward(&h1_ln, &g2.input).unwrap();
            let gln = b
                .layer_norm_backward(&h1, &params[2], &params[3], &dh1_ln, 1e-5)
                .unwrap();
            let g1 = b
                .linear_bias_backward(&x, &params[0], &params[1], &gln.input)
                .unwrap();

            let grads = [
                g1.weight, g1.bias, gln.weight, gln.bias, g2.weight, g2.bias, g3.weight, g3.bias,
            ];
            for i in 0..params.len() {
                b.adamw_step(&mut params[i], &grads[i], &mut m[i], &mut v[i], step, cfg)
                    .unwrap();
            }
        }
        b.sync().unwrap();
        losses
    };

    let cpu_losses = run(&c, false);
    let gpu_losses = run(g, true);
    assert!(
        gpu_losses[7] < gpu_losses[0] * 0.5,
        "expected MLP loss to decrease substantially: {gpu_losses:?}"
    );
    close_vec("mlp_losses", &gpu_losses, &cpu_losses);
}
