//! Unconditional max-abs rescaling parity and fault tests across all WGPU
//! normalization kernels and `gelu_tanh_backward`:
//! - large finite inputs (`|v| = 2e19` and `3e30`) without f32 squaring overflow;
//! - tiny finite inputs (`|v| = 1e-20`) without f32 squaring underflow;
//! - zero/constant rows handled via `eps`;
//! - real `NaN` / `+Inf` / `-Inf` fault attribution (including `l2_norm_bwd`).

mod common;

use common::*;
use ojas_core::{BackendCore, BackendFloat, BackendModule, OjasError, Tensor, RMS_NORM_EPS};

fn scaled_host(seed: u64, shape: &[usize], scale: f32) -> Tensor {
    let vals: Vec<f32> = data(seed, shape.iter().product())
        .into_iter()
        .map(|v| v * scale)
        .collect();
    Tensor::from_f32(&vals, shape, host_budget()).unwrap()
}

fn zero_host(shape: &[usize]) -> Tensor {
    Tensor::from_f32(&vec![0.0f32; shape.iter().product()], shape, host_budget()).unwrap()
}

fn assert_fault(op_name: &str, g: &ojas_wgpu::WgpuBackend, res: Result<(), OjasError>) {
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

fn rms_forward_f64(x: &[f32], w: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let sum_sq: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let rstd = 1.0 / (sum_sq / dim as f64 + f64::from(eps)).sqrt();
        for c in 0..dim {
            out[r * dim + c] = (f64::from(row[c]) * rstd * f64::from(w[c])) as f32;
        }
    }
    out
}

fn rms_backward_f64(
    x: &[f32],
    w: &[f32],
    gy: &[f32],
    rows: usize,
    dim: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut dx = vec![0.0f32; rows * dim];
    let mut dw = vec![0.0f64; dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let grow = &gy[r * dim..(r + 1) * dim];
        let sum_sq: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let rstd = 1.0 / (sum_sq / dim as f64 + f64::from(eps)).sqrt();
        let mut dot = 0.0f64;
        for c in 0..dim {
            let xhat = f64::from(row[c]) * rstd;
            let dxhat = f64::from(grow[c]) * f64::from(w[c]);
            dot += dxhat * xhat;
            dw[c] += f64::from(grow[c]) * xhat;
        }
        let mean = dot / dim as f64;
        for c in 0..dim {
            let xhat = f64::from(row[c]) * rstd;
            let dxhat = f64::from(grow[c]) * f64::from(w[c]);
            dx[r * dim + c] = ((dxhat - xhat * mean) * rstd) as f32;
        }
    }
    (dx, dw.into_iter().map(|v| v as f32).collect())
}

#[test]
fn row_norms_match_cpu_at_large_tiny_and_zero_scales() {
    let g = gpu();
    let c = cpu();

    for &(tag, scale, eps) in &[
        ("large_2e19", 2.0e19f32, 1.0e-5f32),
        ("large_3e30", 3.0e30f32, 1.0e-5f32),
        ("tiny_1e-20_std_eps", 1.0e-20f32, 1.0e-5f32),
        ("tiny_1e-20_tiny_eps", 1.0e-20f32, 1.0e-36f32),
    ] {
        for &(rows, dim) in &[(4usize, 17usize), (3, 64), (2, 300)] {
            let x_h = scaled_host(101, &[rows, dim], scale);
            let w_h = host(102, &[dim]);
            let b_h = host(103, &[dim]);
            let gy_h = host(104, &[rows, dim]);
            let (x, w, b, gy) = (up(&x_h), up(&w_h), up(&b_h), up(&gy_h));

            // RMSNorm (checked against f64 reference; ojas-cpu's rms_norm sums in f32).
            let xv = x_h.to_f32_vec().unwrap();
            let wv = w_h.to_f32_vec().unwrap();
            let gyv = gy_h.to_f32_vec().unwrap();
            let ref_y = rms_forward_f64(&xv, &wv, rows, dim, eps);
            let (ref_dx, ref_dw) = rms_backward_f64(&xv, &wv, &gyv, rows, dim, eps);
            close_vec(
                &format!("rms_fwd_{tag}_{rows}x{dim}"),
                &down(&g.rms_norm_forward(&x, &w, eps).unwrap()),
                &ref_y,
            );
            let (gdx, gdw) = g.rms_norm_backward(&x, &w, &gy, eps).unwrap();
            close_vec(
                &format!("rms_bwd_dx_{tag}_{rows}x{dim}"),
                &down(&gdx),
                &ref_dx,
            );
            close_vec(
                &format!("rms_bwd_dw_{tag}_{rows}x{dim}"),
                &down(&gdw),
                &ref_dw,
            );

            // LayerNorm
            close(
                &format!("ln_fwd_{tag}_{rows}x{dim}"),
                &g.layer_norm_forward(&x, &w, &b, eps).unwrap(),
                &c.layer_norm_forward(&x_h, &w_h, &b_h, eps).unwrap(),
            );
            let cln = c.layer_norm_backward(&x_h, &w_h, &b_h, &gy_h, eps).unwrap();
            let gln = g.layer_norm_backward(&x, &w, &b, &gy, eps).unwrap();
            close(
                &format!("ln_bwd_dx_{tag}_{rows}x{dim}"),
                &gln.input,
                &cln.input,
            );
            close(
                &format!("ln_bwd_dw_{tag}_{rows}x{dim}"),
                &gln.weight,
                &cln.weight,
            );
            close(
                &format!("ln_bwd_db_{tag}_{rows}x{dim}"),
                &gln.bias,
                &cln.bias,
            );

            // L2 normalize
            let l2_eps = if scale < 1.0 { 1.0e-30 } else { 1.0e-6 };
            close(
                &format!("l2_fwd_{tag}_{rows}x{dim}"),
                &g.l2_normalize_forward(&x, l2_eps).unwrap(),
                &c.l2_normalize_forward(&x_h, l2_eps).unwrap(),
            );
            close(
                &format!("l2_bwd_{tag}_{rows}x{dim}"),
                &g.l2_normalize_backward(&x, &gy, l2_eps).unwrap(),
                &c.l2_normalize_backward(&x_h, &gy_h, l2_eps).unwrap(),
            );
        }
    }

    // Zero rows (m == 0.0) handled cleanly via eps.
    let z_h = zero_host(&[4, 33]);
    let w_h = host(201, &[33]);
    let b_h = host(202, &[33]);
    let gy_h = host(203, &[4, 33]);
    let (z, w, b, gy) = (up(&z_h), up(&w_h), up(&b_h), up(&gy_h));

    close_zero_reference(
        "rms_fwd_zero",
        &g.rms_norm_forward(&z, &w, RMS_NORM_EPS).unwrap(),
        &c.rms_norm_forward(&z_h, &w_h, RMS_NORM_EPS).unwrap(),
    );
    let (cdx, cdw) = c
        .rms_norm_backward(&z_h, &w_h, &gy_h, RMS_NORM_EPS)
        .unwrap();
    let (gdx, gdw) = g.rms_norm_backward(&z, &w, &gy, RMS_NORM_EPS).unwrap();
    close("rms_bwd_dx_zero", &gdx, &cdx);
    close_zero_reference("rms_bwd_dw_zero", &gdw, &cdw);

    close(
        "ln_fwd_zero",
        &g.layer_norm_forward(&z, &w, &b, 1.0e-5).unwrap(),
        &c.layer_norm_forward(&z_h, &w_h, &b_h, 1.0e-5).unwrap(),
    );
    let cln = c
        .layer_norm_backward(&z_h, &w_h, &b_h, &gy_h, 1.0e-5)
        .unwrap();
    let gln = g.layer_norm_backward(&z, &w, &b, &gy, 1.0e-5).unwrap();
    close("ln_bwd_dx_zero", &gln.input, &cln.input);
    close_zero_reference("ln_bwd_dw_zero", &gln.weight, &cln.weight);
    close("ln_bwd_db_zero", &gln.bias, &cln.bias);

    close_zero_reference(
        "l2_fwd_zero",
        &g.l2_normalize_forward(&z, 1.0e-6).unwrap(),
        &c.l2_normalize_forward(&z_h, 1.0e-6).unwrap(),
    );
    close(
        "l2_bwd_zero",
        &g.l2_normalize_backward(&z, &gy, 1.0e-6).unwrap(),
        &c.l2_normalize_backward(&z_h, &gy_h, 1.0e-6).unwrap(),
    );
}

#[test]
fn spatial_norms_match_cpu_at_large_tiny_and_multi_chunk_scales() {
    let g = gpu();
    let c = cpu();

    // BatchNorm2d: test both single-chunk ([2, 4, 8, 8]) and multi-chunk ([2, 3, 64, 64] -> count 8192, chunks=2).
    for &(tag, scale, eps, shape) in &[
        (
            "large_2e19_small",
            2.0e19f32,
            1.0e-5f32,
            &[2usize, 4, 8, 8][..],
        ),
        (
            "large_2e19_multichunk",
            2.0e19f32,
            1.0e-5f32,
            &[2, 3, 64, 64],
        ),
        ("tiny_1e-20_std_eps", 1.0e-20f32, 1.0e-5f32, &[2, 4, 8, 8]),
        (
            "tiny_1e-20_tiny_eps",
            1.0e-20f32,
            1.0e-36f32,
            &[2, 3, 64, 64],
        ),
    ] {
        let ch = shape[1];
        let x_h = scaled_host(301, shape, scale);
        let w_h = host(302, &[ch]);
        let b_h = host(303, &[ch]);
        let rm_h = zero_host(&[ch]);
        let rv_h = Tensor::from_f32(&vec![1.0f32; ch], &[ch], host_budget()).unwrap();
        let gy_h = host(304, shape);
        let (x, w, b, rm, rv, gy) = (
            up(&x_h),
            up(&w_h),
            up(&b_h),
            up(&rm_h),
            up(&rv_h),
            up(&gy_h),
        );

        let cout = c
            .batch_norm_forward(&x_h, &w_h, &b_h, &rm_h, &rv_h, true, 0.1, eps)
            .unwrap();
        let gout = g
            .batch_norm_forward(&x, &w, &b, &rm, &rv, true, 0.1, eps)
            .unwrap();
        close(&format!("bn_fwd_out_{tag}"), &gout.output, &cout.output);
        close(
            &format!("bn_fwd_mean_{tag}"),
            &gout.saved_mean,
            &cout.saved_mean,
        );
        close(
            &format!("bn_fwd_invstd_{tag}"),
            &gout.saved_invstd,
            &cout.saved_invstd,
        );
        let cr = cout.running.as_ref().unwrap();
        let gr = gout.running.as_ref().unwrap();
        close(&format!("bn_fwd_rm_{tag}"), &gr.mean, &cr.mean);
        close(&format!("bn_fwd_rv_{tag}"), &gr.var, &cr.var);

        let cbwd = c
            .batch_norm_backward(
                &x_h,
                &w_h,
                &cout.saved_mean,
                &cout.saved_invstd,
                &gy_h,
                true,
            )
            .unwrap();
        let gbwd = g
            .batch_norm_backward(&x, &w, &gout.saved_mean, &gout.saved_invstd, &gy, true)
            .unwrap();
        close(&format!("bn_bwd_dx_{tag}"), &gbwd.input, &cbwd.input);
        close(&format!("bn_bwd_dw_{tag}"), &gbwd.weight, &cbwd.weight);
        close(&format!("bn_bwd_db_{tag}"), &gbwd.bias, &cbwd.bias);
    }

    // GroupNorm: single-chunk and multi-chunk ([2, 4, 64, 64] with 2 groups -> group_size 8192, chunks=2).
    for &(tag, scale, eps, shape, groups) in &[
        (
            "large_2e19_small",
            2.0e19f32,
            1.0e-5f32,
            &[2usize, 6, 8, 8][..],
            3usize,
        ),
        (
            "large_3e30_multichunk",
            3.0e30f32,
            1.0e-5f32,
            &[2, 4, 64, 64],
            2,
        ),
        (
            "tiny_1e-20_std_eps",
            1.0e-20f32,
            1.0e-5f32,
            &[2, 6, 8, 8],
            3,
        ),
        (
            "tiny_1e-20_tiny_eps",
            1.0e-20f32,
            1.0e-36f32,
            &[2, 4, 64, 64],
            2,
        ),
    ] {
        let ch = shape[1];
        let x_h = scaled_host(401, shape, scale);
        let w_h = host(402, &[ch]);
        let b_h = host(403, &[ch]);
        let gy_h = host(404, shape);
        let (x, w, b, gy) = (up(&x_h), up(&w_h), up(&b_h), up(&gy_h));

        close(
            &format!("gn_fwd_{tag}"),
            &g.group_norm_forward(&x, &w, &b, groups, eps).unwrap(),
            &c.group_norm_forward(&x_h, &w_h, &b_h, groups, eps).unwrap(),
        );
        let cbwd = c
            .group_norm_backward(&x_h, &w_h, &b_h, &gy_h, groups, eps)
            .unwrap();
        let gbwd = g.group_norm_backward(&x, &w, &b, &gy, groups, eps).unwrap();
        close(&format!("gn_bwd_dx_{tag}"), &gbwd.input, &cbwd.input);
        close(&format!("gn_bwd_dw_{tag}"), &gbwd.weight, &cbwd.weight);
        close(&format!("gn_bwd_db_{tag}"), &gbwd.bias, &cbwd.bias);
    }

    // ChannelLayerNorm: narrow and wide channel counts.
    for &(tag, scale, eps, shape) in &[
        ("large_2e19", 2.0e19f32, 1.0e-5f32, &[2usize, 16, 4, 4][..]),
        ("large_3e30_wide", 3.0e30f32, 1.0e-5f32, &[1, 300, 3, 3]),
        ("tiny_1e-20_std_eps", 1.0e-20f32, 1.0e-5f32, &[2, 16, 4, 4]),
        (
            "tiny_1e-20_tiny_eps",
            1.0e-20f32,
            1.0e-36f32,
            &[2, 16, 4, 4],
        ),
    ] {
        let ch = shape[1];
        let x_h = scaled_host(501, shape, scale);
        let w_h = host(502, &[ch]);
        let b_h = host(503, &[ch]);
        let gy_h = host(504, shape);
        let (x, w, b, gy) = (up(&x_h), up(&w_h), up(&b_h), up(&gy_h));

        close(
            &format!("cln_fwd_{tag}"),
            &g.channel_layer_norm_forward(&x, &w, &b, eps).unwrap(),
            &c.channel_layer_norm_forward(&x_h, &w_h, &b_h, eps).unwrap(),
        );
        let cbwd = c
            .channel_layer_norm_backward(&x_h, &w_h, &b_h, &gy_h, eps)
            .unwrap();
        let gbwd = g.channel_layer_norm_backward(&x, &w, &b, &gy, eps).unwrap();
        close(&format!("cln_bwd_dx_{tag}"), &gbwd.input, &cbwd.input);
        close(&format!("cln_bwd_dw_{tag}"), &gbwd.weight, &cbwd.weight);
        close(&format!("cln_bwd_db_{tag}"), &gbwd.bias, &cbwd.bias);
    }
}

#[test]
fn gelu_tanh_backward_matches_cpu_on_extreme_inputs() {
    let g = gpu();
    let c = cpu();

    let xs = [
        -3.0e30f32, -2.0e19, -1.0e10, -12.0, -11.9, -1.0, -1.0e-20, 0.0, 1.0e-20, 1.0, 11.9, 12.0,
        1.0e10, 2.0e19, 3.0e30,
    ];
    let x_h = Tensor::from_f32(&xs, &[xs.len()], host_budget()).unwrap();
    let gy_h = host(601, &[xs.len()]);
    let (x, gy) = (up(&x_h), up(&gy_h));

    close(
        "gelu_tanh_bwd_extreme_scales",
        &g.gelu_tanh_backward(&x, &gy).unwrap(),
        &c.gelu_tanh_backward(&x_h, &gy_h).unwrap(),
    );
}

#[test]
fn nonfinite_inputs_always_raise_nonfinite_including_l2_norm_bwd() {
    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        // l2_normalize_backward with non-finite x
        {
            let g = fresh();
            let mut vals = data(700, 3 * 19);
            vals[25] = bad_val;
            let x = g
                .upload(&Tensor::from_f32(&vals, &[3, 19], host_budget()).unwrap())
                .unwrap();
            let gy = g.upload(&host(701, &[3, 19])).unwrap();
            let r = g.l2_normalize_backward(&x, &gy, 1.0e-6).map(|_| ());
            assert_fault("l2_normalize_backward", &g, r);
        }
        // l2_normalize_backward with non-finite x and all-zero dy
        {
            let g = fresh();
            let mut vals = vec![0.0f32; 3 * 19];
            vals[25] = bad_val;
            let x = g
                .upload(&Tensor::from_f32(&vals, &[3, 19], host_budget()).unwrap())
                .unwrap();
            let gy = g.upload(&zero_host(&[3, 19])).unwrap();
            let r = g.l2_normalize_backward(&x, &gy, 1.0e-6).map(|_| ());
            assert_fault("l2_normalize_backward", &g, r);
        }
        // l2_normalize_backward with non-finite dy
        {
            let g = fresh();
            let x = g.upload(&host(702, &[3, 19])).unwrap();
            let mut gvals = data(703, 3 * 19);
            gvals[25] = bad_val;
            let gy = g
                .upload(&Tensor::from_f32(&gvals, &[3, 19], host_budget()).unwrap())
                .unwrap();
            let r = g.l2_normalize_backward(&x, &gy, 1.0e-6).map(|_| ());
            assert_fault("l2_normalize_backward", &g, r);
        }
        // l2_normalize_forward with non-finite x
        {
            let g = fresh();
            let mut vals = vec![0.0f32; 3 * 19];
            vals[25] = bad_val;
            let x = g
                .upload(&Tensor::from_f32(&vals, &[3, 19], host_budget()).unwrap())
                .unwrap();
            let r = g.l2_normalize_forward(&x, 1.0e-6).map(|_| ());
            assert_fault("l2_normalize_forward", &g, r);
        }
        // rms_norm_forward with non-finite x (rest zeros so max() could swallow NaN without report)
        {
            let g = fresh();
            let mut vals = vec![0.0f32; 3 * 19];
            vals[25] = bad_val;
            let x = g
                .upload(&Tensor::from_f32(&vals, &[3, 19], host_budget()).unwrap())
                .unwrap();
            let w = g.upload(&host(704, &[19])).unwrap();
            let r = g.rms_norm_forward(&x, &w, RMS_NORM_EPS).map(|_| ());
            assert_fault("rms_norm_forward", &g, r);
        }
        // layer_norm_forward with non-finite x
        {
            let g = fresh();
            let mut vals = vec![0.0f32; 3 * 19];
            vals[25] = bad_val;
            let x = g
                .upload(&Tensor::from_f32(&vals, &[3, 19], host_budget()).unwrap())
                .unwrap();
            let w = g.upload(&host(705, &[19])).unwrap();
            let b = g.upload(&host(706, &[19])).unwrap();
            let r = g.layer_norm_forward(&x, &w, &b, 1.0e-5).map(|_| ());
            assert_fault("layer_norm_forward", &g, r);
        }
        // batch_norm_forward with non-finite x
        {
            let g = fresh();
            let mut vals = vec![0.0f32; 2 * 4 * 4 * 4];
            vals[17] = bad_val;
            let x = g
                .upload(&Tensor::from_f32(&vals, &[2, 4, 4, 4], host_budget()).unwrap())
                .unwrap();
            let w = g.upload(&host(707, &[4])).unwrap();
            let b = g.upload(&host(708, &[4])).unwrap();
            let rm = g.upload(&zero_host(&[4])).unwrap();
            let rv = g
                .upload(&Tensor::from_f32(&[1.0; 4], &[4], host_budget()).unwrap())
                .unwrap();
            let r = g
                .batch_norm_forward(&x, &w, &b, &rm, &rv, true, 0.1, 1.0e-5)
                .map(|_| ());
            assert_fault("batch_norm_forward", &g, r);
        }
        // group_norm_forward with non-finite x
        {
            let g = fresh();
            let mut vals = vec![0.0f32; 2 * 4 * 4 * 4];
            vals[17] = bad_val;
            let x = g
                .upload(&Tensor::from_f32(&vals, &[2, 4, 4, 4], host_budget()).unwrap())
                .unwrap();
            let w = g.upload(&host(709, &[4])).unwrap();
            let b = g.upload(&host(710, &[4])).unwrap();
            let r = g.group_norm_forward(&x, &w, &b, 2, 1.0e-5).map(|_| ());
            assert_fault("group_norm_forward", &g, r);
        }
        // channel_layer_norm_forward with non-finite x
        {
            let g = fresh();
            let mut vals = vec![0.0f32; 2 * 8 * 4 * 4];
            vals[17] = bad_val;
            let x = g
                .upload(&Tensor::from_f32(&vals, &[2, 8, 4, 4], host_budget()).unwrap())
                .unwrap();
            let w = g.upload(&host(711, &[8])).unwrap();
            let b = g.upload(&host(712, &[8])).unwrap();
            let r = g.channel_layer_norm_forward(&x, &w, &b, 1.0e-5).map(|_| ());
            assert_fault("channel_layer_norm_forward", &g, r);
        }
        // gelu_tanh_backward with non-finite x or dy
        {
            let g = fresh();
            let x = g
                .upload(&Tensor::from_f32(&[1.0, bad_val, 20.0], &[3], host_budget()).unwrap())
                .unwrap();
            let gy = g.upload(&host(713, &[3])).unwrap();
            let r = g.gelu_tanh_backward(&x, &gy).map(|_| ());
            assert_fault("gelu_tanh_backward", &g, r);
        }
        {
            let g = fresh();
            let x = g
                .upload(&Tensor::from_f32(&[1.0, 20.0, -20.0], &[3], host_budget()).unwrap())
                .unwrap();
            let gy = g
                .upload(&Tensor::from_f32(&[1.0, bad_val, 1.0], &[3], host_budget()).unwrap())
                .unwrap();
            let r = g.gelu_tanh_backward(&x, &gy).map(|_| ());
            assert_fault("gelu_tanh_backward", &g, r);
        }
    }
}
