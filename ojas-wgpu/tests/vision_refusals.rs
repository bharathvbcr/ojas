//! Vision and CNN ops (`tanh_*`, `reduce_sum*`, `reduce_mean*`, `avg_pool2d_*`,
//! `batch_norm_*`) and `linear_backward_input` / `linear_backward_weight` on
//! `WgpuBackend`.

mod common;

use common::*;
use ojas_core::{f32_to_bf16, BackendCore, BackendFloat, BackendModule, Budget, OjasError, Tensor};
use ojas_wgpu::WgpuBackend;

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

fn dev_bf16(g: &WgpuBackend, seed: u64, shape: &[usize]) -> Tensor {
    let n: usize = shape.iter().product();
    let bits: Vec<u16> = data(seed, n).into_iter().map(f32_to_bf16).collect();
    let h = Tensor::from_bf16_bits(&bits, shape, host_budget()).unwrap();
    g.upload(&h).unwrap()
}

#[test]
fn linear_backward_single_grad_overrides_match_linear_backward_bits_for_f32_and_bf16() {
    let g = gpu();
    let bits_of = |t: &Tensor| -> Vec<u32> { down(t).iter().map(|v| v.to_bits()).collect() };

    // F32 operands
    let x = dev(4, &[6, 16]);
    let w = dev(5, &[8, 16]);
    let gy = dev(6, &[6, 8]);
    let (full_dx, full_dw) = g
        .linear_backward(&x, &w, &gy)
        .expect("linear_backward on wgpu");
    let only_dx = g
        .linear_backward_input(&x, &w, &gy)
        .expect("linear_backward_input override");
    let only_dw = g
        .linear_backward_weight(&x, &w, &gy)
        .expect("linear_backward_weight override");
    assert_eq!(only_dx.shape(), [6, 16].as_slice());
    assert_eq!(only_dw.shape(), [8, 16].as_slice());
    assert_eq!(bits_of(&only_dx), bits_of(&full_dx));
    assert_eq!(bits_of(&only_dw), bits_of(&full_dw));

    // Bf16 operands (and mixed F32/Bf16)
    let x_bf = dev_bf16(g, 14, &[6, 16]);
    let w_bf = dev_bf16(g, 15, &[8, 16]);
    let gy_bf = dev_bf16(g, 16, &[6, 8]);
    for (label, xi, wi, gyi) in [
        ("all bf16", &x_bf, &w_bf, &gy_bf),
        ("mixed bf16 weight", &x, &w_bf, &gy),
        ("mixed bf16 input+grad", &x_bf, &w, &gy_bf),
    ] {
        let (fdx, fdw) = g.linear_backward(xi, wi, gyi).expect(label);
        let odx = g.linear_backward_input(xi, wi, gyi).expect(label);
        let odw = g.linear_backward_weight(xi, wi, gyi).expect(label);
        assert_eq!(bits_of(&odx), bits_of(&fdx), "{label}: dx");
        assert_eq!(bits_of(&odw), bits_of(&fdw), "{label}: dw");
    }
}

#[test]
fn linear_backward_input_and_weight_succeed_under_tight_budget_where_full_fails() {
    // Choose an asymmetric shape where dx and dw are both substantial:
    // x: [64, 128] (32768 B f32), w: [256, 128] (131072 B f32), gy: [64, 256] (65536 B f32).
    // Full backward needs gx (32768) + gw (131072) = 163840 B.
    let (m, k, n) = (64usize, 128usize, 256usize);
    let dx_bytes = (m * k * 4) as u64;
    let dw_bytes = (n * k * 4) as u64;
    let hx = host(31, &[m, k]);
    let hw = host(32, &[n, k]);
    let hgy = host(33, &[m, n]);

    // Upload operands on a separate backend so we know exact live bytes for the tight budget.
    let probe = own();
    let dx = probe.upload(&hx).unwrap();
    let dw = probe.upload(&hw).unwrap();
    let dgy = probe.upload(&hgy).unwrap();
    let operand_bytes = probe.budget().live_bytes().unwrap();
    drop((dx, dw, dgy, probe));

    // Tight budget for linear_backward_input: fits operands + dx, too small for dx + dw.
    let cap_in = operand_bytes + dx_bytes;
    assert!(cap_in < operand_bytes + dx_bytes + dw_bytes);
    let g_in = WgpuBackend::with_context(gpu().context().clone(), Budget::new(cap_in));
    let x = g_in.upload(&hx).unwrap();
    let w = g_in.upload(&hw).unwrap();
    let gy = g_in.upload(&hgy).unwrap();
    g_in.sync().unwrap();
    assert!(
        matches!(
            g_in.linear_backward(&x, &w, &gy),
            Err(OjasError::CapacityExceeded { .. })
        ),
        "full linear_backward must fail under dx-only budget"
    );
    let live = g_in.budget().live_bytes().unwrap();
    g_in.budget().reset_peak();
    let gx = g_in
        .linear_backward_input(&x, &w, &gy)
        .expect("linear_backward_input must fit in dx-only budget");
    assert_eq!(g_in.budget().peak_bytes() - live, dx_bytes);
    assert_eq!(gx.shape(), [m, k].as_slice());
    drop((gx, x, w, gy, g_in));

    // Tight budget for linear_backward_weight: fits operands + dw, too small for dx + dw.
    let cap_w = operand_bytes + dw_bytes;
    assert!(cap_w < operand_bytes + dx_bytes + dw_bytes);
    let g_w = WgpuBackend::with_context(gpu().context().clone(), Budget::new(cap_w));
    let x = g_w.upload(&hx).unwrap();
    let w = g_w.upload(&hw).unwrap();
    let gy = g_w.upload(&hgy).unwrap();
    g_w.sync().unwrap();
    assert!(
        matches!(
            g_w.linear_backward(&x, &w, &gy),
            Err(OjasError::CapacityExceeded { .. })
        ),
        "full linear_backward must fail under dw-only budget"
    );
    let live = g_w.budget().live_bytes().unwrap();
    g_w.budget().reset_peak();
    let gw = g_w
        .linear_backward_weight(&x, &w, &gy)
        .expect("linear_backward_weight must fit in dw-only budget");
    assert_eq!(g_w.budget().peak_bytes() - live, dw_bytes);
    assert_eq!(gw.shape(), [n, k].as_slice());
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

/// `linear_backward_weight` validates under its own name so a malformed call
/// is not reported as `linear_backward`'s.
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
