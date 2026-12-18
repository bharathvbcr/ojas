//! RMSNorm on wgpu: every row width, including the narrow rows that share a
//! workgroup, against `CpuBackend` (`Numerics::Exact`); and `rms_qk_norm`
//! against the composition it replaces (two `rms_norm` calls): the same
//! bits, the same error for the same bad operand, and the same deferred
//! fault when q is recorded before k is refused.

mod common;

use common::*;
use ojas_core::backend_contract::RMS_NORM_EPS;
use ojas_core::{BackendCore, BackendModule, OjasError, Tensor};
use ojas_wgpu::WgpuBackend;

fn bits(g: &WgpuBackend, t: &Tensor) -> Vec<u32> {
    g.download(t)
        .unwrap()
        .to_f32_vec()
        .unwrap()
        .iter()
        .map(|x| x.to_bits())
        .collect()
}

#[test]
fn every_width_and_partial_workgroup_matches_cpu() {
    let c = cpu();
    let g = fresh();
    let dims = [
        1usize, 2, 3, 16, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 255, 256, 257, 768, 1000,
    ];
    for (i, &dim) in dims.iter().enumerate() {
        for &rows in &[1usize, 3, 4, 5, 17, 300] {
            let s = 1000 + 10 * i as u64 + rows as u64;
            let x = host(s, &[rows, dim]);
            let w = host(s + 1, &[dim]);
            let gy = host(s + 2, &[rows, dim]);
            let tag = format!("rms {rows}x{dim}");
            let y = g
                .rms_norm_forward(&g.upload(&x).unwrap(), &g.upload(&w).unwrap(), RMS_NORM_EPS)
                .unwrap();
            let (dx, dw) = g
                .rms_norm_backward(
                    &g.upload(&x).unwrap(),
                    &g.upload(&w).unwrap(),
                    &g.upload(&gy).unwrap(),
                    RMS_NORM_EPS,
                )
                .unwrap();
            g.sync().unwrap_or_else(|e| panic!("{tag}: {e:?}"));
            let down = |t: &Tensor| g.download(t).unwrap().to_f32_vec().unwrap();
            close_vec(
                &format!("{tag} y"),
                &down(&y),
                &c.rms_norm_forward(&x, &w, RMS_NORM_EPS)
                    .unwrap()
                    .to_f32_vec()
                    .unwrap(),
            );
            let (cx, cw) = c.rms_norm_backward(&x, &w, &gy, RMS_NORM_EPS).unwrap();
            if dim == 1 {
                // Width 1: dx is a small value left by cancelling two terms
                // of size |g * w| * rstd; see close_vec_rms_width_one_dx.
                close_vec_rms_width_one_dx(
                    &format!("{tag} dx"),
                    &down(&dx),
                    &cx.to_f32_vec().unwrap(),
                    (
                        &x.to_f32_vec().unwrap(),
                        &w.to_f32_vec().unwrap(),
                        &gy.to_f32_vec().unwrap(),
                    ),
                    RMS_NORM_EPS,
                );
            } else {
                close_vec(&format!("{tag} dx"), &down(&dx), &cx.to_f32_vec().unwrap());
            }
            close_vec(&format!("{tag} dw"), &down(&dw), &cw.to_f32_vec().unwrap());
        }
    }
}

#[test]
fn a_non_finite_row_in_a_shared_workgroup_is_reported() {
    let g = fresh();
    for (rows, dim, bad) in [(8usize, 64usize, 5usize), (9, 16, 8), (3, 3, 0)] {
        let mut x = data(7, rows * dim);
        x[bad * dim + dim / 2] = f32::NAN;
        let x = g
            .upload(&Tensor::from_f32(&x, &[rows, dim], host_budget()).unwrap())
            .unwrap();
        let w = g.upload(&host(8, &[dim])).unwrap();
        g.rms_norm_forward(&x, &w, RMS_NORM_EPS).unwrap();
        match g.sync() {
            Err(OjasError::NonFinite { op }) => assert_eq!(op, "rms_norm_forward"),
            other => panic!("{rows}x{dim} row {bad}: {other:?}"),
        }
    }
    // A row containing +inf in a shared workgroup: must still report NonFinite
    // even when max-abs rescaling is active.
    for (rows, dim, bad) in [
        (8usize, 64usize, 6usize),
        (9, 16, 3),
        (2, 1, 1),
        (3, 300, 2),
    ] {
        let mut x = data(9, rows * dim);
        for v in &mut x[bad * dim..(bad + 1) * dim] {
            *v = f32::INFINITY;
        }
        let x = g
            .upload(&Tensor::from_f32(&x, &[rows, dim], host_budget()).unwrap())
            .unwrap();
        let w = g.upload(&host(10, &[dim])).unwrap();
        g.rms_norm_forward(&x, &w, RMS_NORM_EPS).unwrap();
        match g.sync() {
            Err(OjasError::NonFinite { op }) => assert_eq!(op, "rms_norm_forward"),
            other => panic!("inf {rows}x{dim} row {bad}: {other:?}"),
        }
    }
}

#[test]
fn large_finite_rows_in_shared_workgroups_match_f64_reference() {
    let g = fresh();
    for (rows, dim, big_row, scale) in [
        (8usize, 64usize, 6usize, 3.0e30f32),
        (9, 16, 3, 2.0e19),
        (2, 4, 1, 2.0e19),
        (3, 300, 2, 2.0e19),
    ] {
        let mut x = data(11, rows * dim);
        for (c, v) in x[big_row * dim..(big_row + 1) * dim].iter_mut().enumerate() {
            let sign = if c % 2 == 0 { 1.0 } else { -1.0 };
            *v = sign * scale * (1.0 + (c % 5) as f32 * 0.25);
        }
        let w = data(12, dim);
        let gy = data(13, rows * dim);

        // Independent f64 reference for RMSNorm forward and backward.
        let mut want_y = vec![0.0f32; rows * dim];
        let mut want_dx = vec![0.0f32; rows * dim];
        let mut want_dw = vec![0.0f64; dim];
        let eps = f64::from(RMS_NORM_EPS);
        for r in 0..rows {
            let row = &x[r * dim..(r + 1) * dim];
            let grow = &gy[r * dim..(r + 1) * dim];
            let sum_sq: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let rstd = 1.0 / (sum_sq / dim as f64 + eps).sqrt();
            let mut dot = 0.0f64;
            for c in 0..dim {
                let xhat = f64::from(row[c]) * rstd;
                let dxhat = f64::from(grow[c]) * f64::from(w[c]);
                want_y[r * dim + c] = (xhat * f64::from(w[c])) as f32;
                dot += dxhat * xhat;
                want_dw[c] += f64::from(grow[c]) * xhat;
            }
            let mean = dot / dim as f64;
            for c in 0..dim {
                let xhat = f64::from(row[c]) * rstd;
                let dxhat = f64::from(grow[c]) * f64::from(w[c]);
                want_dx[r * dim + c] = ((dxhat - xhat * mean) * rstd) as f32;
            }
        }
        let want_dw: Vec<f32> = want_dw.into_iter().map(|v| v as f32).collect();

        let tx = g
            .upload(&Tensor::from_f32(&x, &[rows, dim], host_budget()).unwrap())
            .unwrap();
        let tw = g
            .upload(&Tensor::from_f32(&w, &[dim], host_budget()).unwrap())
            .unwrap();
        let tgy = g
            .upload(&Tensor::from_f32(&gy, &[rows, dim], host_budget()).unwrap())
            .unwrap();

        let y = g.rms_norm_forward(&tx, &tw, RMS_NORM_EPS).unwrap();
        let (dx, dw) = g.rms_norm_backward(&tx, &tw, &tgy, RMS_NORM_EPS).unwrap();
        g.sync()
            .unwrap_or_else(|e| panic!("large finite rms {rows}x{dim}: {e:?}"));

        let down_f = |t: &Tensor| g.download(t).unwrap().to_f32_vec().unwrap();
        close_vec(&format!("large rms fwd {rows}x{dim}"), &down_f(&y), &want_y);
        close_vec(
            &format!("large rms dx {rows}x{dim}"),
            &down_f(&dx),
            &want_dx,
        );
        close_vec(
            &format!("large rms dw {rows}x{dim}"),
            &down_f(&dw),
            &want_dw,
        );
    }
}

/// q `[B, T, H, D]` and k `[B, T, Hkv, D]` with grouped heads.
fn qk(seed: u64, t: usize, h: usize, hkv: usize, d: usize) -> [Tensor; 6] {
    [
        host(seed, &[2, t, h, d]),
        host(seed + 1, &[2, t, hkv, d]),
        host(seed + 2, &[d]),
        host(seed + 3, &[d]),
        host(seed + 4, &[2, t, h, d]),
        host(seed + 5, &[2, t, hkv, d]),
    ]
}

#[test]
fn qk_norm_is_bit_identical_to_two_rms_norm_calls() {
    let g = fresh();
    for (i, &(t, h, hkv, d)) in [
        (1usize, 12usize, 12usize, 64usize),
        (17, 6, 2, 64),
        (33, 4, 1, 128),
        (5, 3, 3, 13),
    ]
    .iter()
    .enumerate()
    {
        let [q, k, qw, kw, gq, gk] =
            qk(2000 + 10 * i as u64, t, h, hkv, d).map(|x| g.upload(&x).unwrap());
        let (yq, yk) = g
            .rms_qk_norm_forward(&q, &k, &qw, &kw, RMS_NORM_EPS)
            .unwrap();
        let wq = g.rms_norm_forward(&q, &qw, RMS_NORM_EPS).unwrap();
        let wk = g.rms_norm_forward(&k, &kw, RMS_NORM_EPS).unwrap();
        assert_eq!(bits(&g, &yq), bits(&g, &wq), "fwd q {t} {h} {hkv} {d}");
        assert_eq!(bits(&g, &yk), bits(&g, &wk), "fwd k {t} {h} {hkv} {d}");
        let got = g
            .rms_qk_norm_backward(&q, &k, &qw, &kw, &gq, &gk, RMS_NORM_EPS)
            .unwrap();
        let (dq, dqw) = g.rms_norm_backward(&q, &qw, &gq, RMS_NORM_EPS).unwrap();
        let (dk, dkw) = g.rms_norm_backward(&k, &kw, &gk, RMS_NORM_EPS).unwrap();
        for (name, a, b) in [
            ("dq", &got.0, &dq),
            ("dk", &got.1, &dk),
            ("dqw", &got.2, &dqw),
            ("dkw", &got.3, &dkw),
        ] {
            assert_eq!(bits(&g, a), bits(&g, b), "bwd {name} {t} {h} {hkv} {d}");
        }
    }
}

fn err_text<T: std::fmt::Debug>(r: Result<T, OjasError>) -> String {
    format!("{:?}", r.map(|_| ()).unwrap_err())
}

/// The shape contract (docs/shape-contract.md): `rms_qk_norm_*_dims` checks
/// both pairs before either norm runs, so a bad q is refused with q's own
/// error, a bad k with k's, and a refused call records nothing, not even a
/// clean q's work. A k refused after the validator (here, on the host) is
/// planned before anything is recorded, so it records nothing either.
#[test]
fn qk_norm_refuses_in_the_composition_order() {
    let g = fresh();
    let [q, k, qw, kw, gq, gk] = qk(3000, 5, 4, 2, 32).map(|x| g.upload(&x).unwrap());
    let bad_w = g.upload(&host(3010, &[31])).unwrap();
    let mut qn = data(3011, 2 * 5 * 4 * 32);
    qn[7] = f32::NAN;
    let q_nan = g
        .upload(&Tensor::from_f32(&qn, &[2, 5, 4, 32], host_budget()).unwrap())
        .unwrap();
    let ids = g
        .upload(&Tensor::from_u32(&[0; 32], &[32], host_budget()).unwrap())
        .unwrap();

    // A bad q: the error q's own call gives; nothing recorded.
    let fused = err_text(g.rms_qk_norm_forward(&q, &k, &bad_w, &bad_w, RMS_NORM_EPS));
    let alone = err_text(g.rms_norm_forward(&q, &bad_w, RMS_NORM_EPS));
    assert_eq!(fused, alone);
    let fused = err_text(g.rms_qk_norm_backward(&q, &k, &ids, &kw, &gq, &gk, RMS_NORM_EPS));
    let alone = err_text(g.rms_norm_backward(&q, &ids, &gq, RMS_NORM_EPS));
    assert_eq!(fused, alone);
    g.sync().unwrap();

    // A bad k after a clean q: k's error, and a clean sync.
    let fused = err_text(g.rms_qk_norm_forward(&q, &k, &qw, &bad_w, RMS_NORM_EPS));
    let alone = err_text(g.rms_norm_forward(&k, &bad_w, RMS_NORM_EPS));
    assert_eq!(fused, alone);
    let fused = err_text(g.rms_qk_norm_backward(&q, &k, &qw, &kw, &gq, &q, RMS_NORM_EPS));
    let alone = err_text(g.rms_norm_backward(&k, &kw, &q, RMS_NORM_EPS));
    assert_eq!(fused, alone);
    g.sync().unwrap();

    // A bad k after a non-finite q: k's error, and nothing recorded, so the
    // sync is clean (round 4 recorded q first; the contract refuses first).
    let fused = err_text(g.rms_qk_norm_forward(&q_nan, &k, &qw, &bad_w, RMS_NORM_EPS));
    assert_eq!(
        fused,
        err_text(g.rms_norm_forward(&k, &bad_w, RMS_NORM_EPS))
    );
    g.sync().unwrap();
    let fused = err_text(g.rms_qk_norm_backward(&q_nan, &k, &qw, &kw, &gq, &q, RMS_NORM_EPS));
    assert_eq!(
        fused,
        err_text(g.rms_norm_backward(&k, &kw, &q, RMS_NORM_EPS))
    );
    g.sync().unwrap();

    // A well-formed k on the host: Placement, and still nothing recorded.
    let k_host = g.download(&k).unwrap();
    let gk_host = g.download(&gk).unwrap();
    assert!(matches!(
        g.rms_qk_norm_forward(&q_nan, &k_host, &qw, &kw, RMS_NORM_EPS),
        Err(OjasError::Placement { .. })
    ));
    g.sync().unwrap();
    assert!(matches!(
        g.rms_qk_norm_backward(&q_nan, &k_host, &qw, &kw, &gq, &gk_host, RMS_NORM_EPS),
        Err(OjasError::Placement { .. })
    ));
    g.sync().unwrap();
}

/// The width-1 dx bound, without a device: the CPU's dx (one ulp off) passes,
/// and an all-zero dx fails, on more than four rows.
fn width_one_operands() -> (Tensor, Tensor, Tensor, Vec<f32>) {
    let rows = 17;
    let (x, w, gy) = (host(7, &[rows, 1]), host(8, &[1]), host(9, &[rows, 1]));
    let (cx, _) = cpu().rms_norm_backward(&x, &w, &gy, RMS_NORM_EPS).unwrap();
    (x, w, gy, cx.to_f32_vec().unwrap())
}

#[test]
fn the_width_one_dx_bound_accepts_the_cpu_dx_a_ulp_off() {
    let (x, w, gy, want) = width_one_operands();
    // Off by f32::EPSILON * term_i, term_i = |g_i * w| * rstd_i: the shape of
    // the real GPU gap. For rows with |x| near 1 that exceeds TOL * |want_i|
    // (want_i is about 1e-6 * term_i), so the k-ulp term, not the relative
    // term, is what accepts it.
    let (xs, ws, gs) = (
        x.to_f32_vec().unwrap(),
        w.to_f32_vec().unwrap(),
        gy.to_f32_vec().unwrap(),
    );
    let got: Vec<f32> = want
        .iter()
        .zip(xs.iter().zip(&gs))
        .map(|(&v, (&x, &g))| {
            let term = (g * ws[0]).abs() / (x * x + RMS_NORM_EPS).sqrt();
            v + f32::EPSILON * term
        })
        .collect();
    assert!(
        got.iter()
            .zip(&want)
            .any(|(g, w)| f64::from((g - w).abs()) > TOL * f64::from(w.abs())),
        "no row exercises the ulp term"
    );
    close_vec_rms_width_one_dx(
        "rms 17x1 dx",
        &got,
        &want,
        (
            &x.to_f32_vec().unwrap(),
            &w.to_f32_vec().unwrap(),
            &gy.to_f32_vec().unwrap(),
        ),
        RMS_NORM_EPS,
    );
}

#[test]
#[should_panic(expected = "rms 17x1 dx: row")]
fn the_width_one_dx_bound_refuses_an_all_zero_dx() {
    let (x, w, gy, want) = width_one_operands();
    let got = vec![0.0f32; want.len()];
    close_vec_rms_width_one_dx(
        "rms 17x1 dx",
        &got,
        &want,
        (
            &x.to_f32_vec().unwrap(),
            &w.to_f32_vec().unwrap(),
            &gy.to_f32_vec().unwrap(),
        ),
        RMS_NORM_EPS,
    );
}
