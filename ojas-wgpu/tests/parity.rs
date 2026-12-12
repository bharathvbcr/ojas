//! `WgpuBackend` against `CpuBackend`, op by op, on the shapes that break
//! tiled kernels: 1x1, primes, tile edges 63/64/65 and 127/128/129, and
//! attention lengths 1, 17 and 257.
//!
//! The backend reports [`Numerics::Fast`]. Every comparison uses
//! `|gpu - cpu| <= TOL * max(1, max |cpu|)` over the whole output tensor.

mod common;

use std::sync::Arc;

use common::*;
use ojas_core::backend_contract::RMS_NORM_EPS;
use ojas_core::{
    AdamWConfig, AdamWScalars, BackendCore, BackendFloat, BackendId, BackendModule, BackendOptim,
    Budget, DType, DeviceBuffer, MuonNs5Config, Numerics, OjasError, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_wgpu::{WgpuBackend, WgpuContext};

#[test]
fn numerics_is_fast() {
    assert_eq!(gpu().numerics(), Numerics::Fast);
}

const GEMM_SHAPES: &[(usize, usize, usize)] = &[
    (1, 1, 1),
    (73, 11, 13),
    (127, 67, 131),
    (63, 64, 65),
    (64, 65, 63),
    (65, 63, 64),
    (127, 128, 129),
    (128, 129, 127),
    (129, 127, 128),
    (64, 64, 64),
    (128, 128, 128),
];

#[test]
fn linear_forward_and_backward_match_cpu() {
    let c = cpu();
    for (i, &(m, n, k)) in GEMM_SHAPES.iter().enumerate() {
        let s = i as u64 * 3;
        let x = host(s, &[m, k]);
        let w = host(s + 1, &[n, k]);
        let gy = host(s + 2, &[m, n]);
        let tag = format!("linear m{m} n{n} k{k}");
        let (gx, gw) = (up(&x), up(&w));
        close(
            &format!("{tag} y"),
            &gpu().linear_forward(&gx, &gw).unwrap(),
            &c.linear_forward(&x, &w).unwrap(),
        );
        let (dx, dw) = gpu().linear_backward(&gx, &gw, &up(&gy)).unwrap();
        let (cx, cw) = c.linear_backward(&x, &w, &gy).unwrap();
        close(&format!("{tag} dx"), &dx, &cx);
        close(&format!("{tag} dw"), &dw, &cw);
    }
    // Rank-3 input flattens its prefix.
    let x = host(90, &[3, 17, 13]);
    let w = host(91, &[11, 13]);
    let gy = host(92, &[3, 17, 11]);
    close(
        "linear rank3 y",
        &gpu().linear_forward(&up(&x), &up(&w)).unwrap(),
        &c.linear_forward(&x, &w).unwrap(),
    );
    let (dx, dw) = gpu().linear_backward(&up(&x), &up(&w), &up(&gy)).unwrap();
    let (cx, cw) = c.linear_backward(&x, &w, &gy).unwrap();
    close("linear rank3 dx", &dx, &cx);
    close("linear rank3 dw", &dw, &cw);
}

/// The shared harness in ojas-kernels drives this backend through its own
/// upload and download, so it compares the device kernel and not a host
/// fallback (before, it passed host tensors and could only be refused).
#[test]
fn shared_parity_harness_runs_the_device_kernel() {
    let c = cpu();
    let g = own();
    for (i, &(rows, kin, nout)) in GEMM_SHAPES.iter().enumerate() {
        let before = readbacks(&g).0;
        // Inputs lie in [-0.5, 0.5), so |y| <= kin / 4.
        let tol = TOL * (kin as f64 / 4.0).max(1.0);
        ojas_kernels::linear_close(&c, &g, rows, kin, nout, 1900 + i as u64, tol)
            .unwrap_or_else(|e| panic!("{rows}x{kin}x{nout}: {e}"));
        assert_eq!(
            readbacks(&g).0,
            before + 1,
            "the harness must read the device result exactly once"
        );
    }
}

#[test]
fn rms_norm_and_qk_norm_match_cpu() {
    let c = cpu();
    for (i, &(rows, dim)) in [
        (1, 1),
        (73, 13),
        (1, 64),
        (65, 63),
        (127, 128),
        (129, 129),
        (2049, 3),
    ]
    .iter()
    .enumerate()
    {
        let s = 100 + i as u64 * 3;
        let x = host(s, &[rows, dim]);
        let w = host(s + 1, &[dim]);
        let gy = host(s + 2, &[rows, dim]);
        let tag = format!("rms {rows}x{dim}");
        close(
            &format!("{tag} y"),
            &gpu()
                .rms_norm_forward(&up(&x), &up(&w), RMS_NORM_EPS)
                .unwrap(),
            &c.rms_norm_forward(&x, &w, RMS_NORM_EPS).unwrap(),
        );
        let (dx, dw) = gpu()
            .rms_norm_backward(&up(&x), &up(&w), &up(&gy), RMS_NORM_EPS)
            .unwrap();
        let (cx, cw) = c.rms_norm_backward(&x, &w, &gy, RMS_NORM_EPS).unwrap();
        if dim == 1 {
            // Width 1: dx is a small value left by cancelling two terms of
            // size |g * w| * rstd; see close_vec_rms_width_one_dx.
            close_rms_width_one_dx(&format!("{tag} dx"), &dx, &cx, (&x, &w, &gy), RMS_NORM_EPS);
        } else {
            close(&format!("{tag} dx"), &dx, &cx);
        }
        close(&format!("{tag} dw"), &dw, &cw);
    }
    for &t in &[1usize, 17, 257] {
        let (q, k) = (host(200, &[2, t, 3, 64]), host(201, &[2, t, 3, 64]));
        let (qw, kw) = (host(202, &[64]), host(203, &[64]));
        let (gq, gk) = (host(204, &[2, t, 3, 64]), host(205, &[2, t, 3, 64]));
        let (yq, yk) = gpu()
            .rms_qk_norm_forward(&up(&q), &up(&k), &up(&qw), &up(&kw), RMS_NORM_EPS)
            .unwrap();
        let (cq, ck) = c
            .rms_qk_norm_forward(&q, &k, &qw, &kw, RMS_NORM_EPS)
            .unwrap();
        close(&format!("qk T{t} q"), &yq, &cq);
        close(&format!("qk T{t} k"), &yk, &ck);
        let got = gpu()
            .rms_qk_norm_backward(
                &up(&q),
                &up(&k),
                &up(&qw),
                &up(&kw),
                &up(&gq),
                &up(&gk),
                RMS_NORM_EPS,
            )
            .unwrap();
        let want = c
            .rms_qk_norm_backward(&q, &k, &qw, &kw, &gq, &gk, RMS_NORM_EPS)
            .unwrap();
        close(&format!("qk T{t} dq"), &got.0, &want.0);
        close(&format!("qk T{t} dk"), &got.1, &want.1);
        close(&format!("qk T{t} dqw"), &got.2, &want.2);
        close(&format!("qk T{t} dkw"), &got.3, &want.3);
    }
}

fn rope_tables(t: usize, d: usize) -> (Tensor, Tensor) {
    let half = d / 2;
    let mut cos = Vec::with_capacity(t * d);
    let mut sin = Vec::with_capacity(t * d);
    for pos in 0..t {
        for j in 0..d {
            let f = 10000f64.powf(-((j % half) as f64) / half as f64);
            let a = pos as f64 * f;
            cos.push(a.cos() as f32);
            sin.push(a.sin() as f32);
        }
    }
    (
        Tensor::from_f32(&cos, &[t, d], host_budget()).unwrap(),
        Tensor::from_f32(&sin, &[t, d], host_budget()).unwrap(),
    )
}

#[test]
fn rope_matches_cpu() {
    let c = cpu();
    for &t in &[1usize, 17, 257] {
        for &d in &[2usize, 64, 128] {
            let x = host(300, &[2, t, 3, d]);
            let gy = host(301, &[2, t, 3, d]);
            let (cos, sin) = rope_tables(t, d);
            let tag = format!("rope T{t} D{d}");
            close(
                &format!("{tag} y"),
                &gpu()
                    .rope_half_split_forward(&up(&x), &up(&cos), &up(&sin))
                    .unwrap(),
                &c.rope_half_split_forward(&x, &cos, &sin).unwrap(),
            );
            close(
                &format!("{tag} dx"),
                &gpu()
                    .rope_half_split_backward(&up(&gy), &up(&cos), &up(&sin))
                    .unwrap(),
                &c.rope_half_split_backward(&gy, &cos, &sin).unwrap(),
            );
        }
    }
    // Tables with the same shape as x.
    let x = host(310, &[5, 8]);
    let (cos, sin) = (host(311, &[5, 8]), host(312, &[5, 8]));
    close(
        "rope same-shape y",
        &gpu()
            .rope_half_split_forward(&up(&x), &up(&cos), &up(&sin))
            .unwrap(),
        &c.rope_half_split_forward(&x, &cos, &sin).unwrap(),
    );
    close(
        "rope same-shape dx",
        &gpu()
            .rope_half_split_backward(&up(&x), &up(&cos), &up(&sin))
            .unwrap(),
        &c.rope_half_split_backward(&x, &cos, &sin).unwrap(),
    );
}

#[test]
fn causal_attention_matches_cpu() {
    let c = cpu();
    let cases: &[(usize, usize, usize, usize)] = &[
        (1, 1, 1, 1),
        (2, 3, 1, 64),
        (2, 3, 17, 64),
        (2, 3, 257, 64),
        (1, 2, 17, 13),
        (1, 2, 65, 128),
        (1, 1, 129, 32),
        (1, 1, 257, 16),
    ];
    for (i, &(b, h, t, d)) in cases.iter().enumerate() {
        let s = 400 + i as u64 * 4;
        let shape = [b, h, t, d];
        let (q, k, v, gy) = (
            host(s, &shape),
            host(s + 1, &shape),
            host(s + 2, &shape),
            host(s + 3, &shape),
        );
        let tag = format!("sdpa B{b} H{h} T{t} D{d}");
        let (gq, gk, gv) = (up(&q), up(&k), up(&v));
        close(
            &format!("{tag} y"),
            &gpu()
                .causal_sdpa_forward(&gq, &gk, &gv, None)
                .map(|(y, _)| y)
                .unwrap(),
            &c.causal_sdpa_forward(&q, &k, &v, None)
                .map(|(y, _)| y)
                .unwrap(),
        );
        let got = gpu()
            .causal_sdpa_backward_recompute(&gq, &gk, &gv, &up(&gy), None)
            .unwrap();
        let want = c
            .causal_sdpa_backward_recompute(&q, &k, &v, &gy, None)
            .unwrap();
        if t == 1 {
            // One key per query: the softmax over it is constant, so dQ and
            // dK are zero by construction.
            close_zero_reference(&format!("{tag} dq"), &got.0, &want.0);
            close_zero_reference(&format!("{tag} dk"), &got.1, &want.1);
        } else {
            close(&format!("{tag} dq"), &got.0, &want.0);
            close(&format!("{tag} dk"), &got.1, &want.1);
        }
        close(&format!("{tag} dv"), &got.2, &want.2);
    }
}

#[test]
fn attention_head_dim_past_the_kernel_limit_is_refused() {
    let q = up(&host(1, &[1, 1, 4, 257]));
    match gpu().causal_sdpa_forward(&q, &q, &q, None).map(|(y, _)| y) {
        Err(OjasError::UnsupportedHeadDim {
            head_dim: 257,
            limit: 256,
        }) => {}
        other => panic!("expected UnsupportedHeadDim, got {other:?}"),
    }
}

/// Metal's causal forward is built at head dim 512 (`ojas_core::backend_contract::METAL_MAX_HEAD_DIM`);
/// WGSL is not. The attention template's merge kernel is one invocation per
/// head dimension (`@workgroup_size(ATTENTION_MAX_HEAD_DIM)`), and WebGPU only
/// guarantees 256 invocations per workgroup, so `ojas_kernels::ATTENTION_MAX_HEAD_DIM`
/// stays 256 and a 512 head, which Metal runs, is refused here by name. The
/// two limits differ on purpose (ft-6964cdbd owns unifying the constants).
#[test]
fn attention_head_dim_512_is_refused_on_wgpu_though_metal_runs_it() {
    assert_eq!(ojas_kernels::ATTENTION_MAX_HEAD_DIM, 256);
    assert_eq!(ojas_core::backend_contract::METAL_MAX_HEAD_DIM, 512);
    let q = up(&host(1, &[1, 1, 4, 512]));
    match gpu().causal_sdpa_forward(&q, &q, &q, None).map(|(y, _)| y) {
        Err(OjasError::UnsupportedHeadDim {
            head_dim: 512,
            limit: 256,
        }) => {}
        other => panic!("expected UnsupportedHeadDim at 512, got {other:?}"),
    }
}

#[test]
fn grouped_query_causal_attention_matches_cpu() {
    let c = cpu();
    let cases: &[(usize, usize, usize, usize, usize)] = &[
        (1, 4, 2, 8, 32),
        (2, 6, 3, 5, 13),
        (1, 2, 1, 17, 192),
        (1, 4, 1, 9, 256),
        (1, 6, 2, 7, 129),
    ];
    for (i, &(b, h, hkv, t, d)) in cases.iter().enumerate() {
        let s = 700 + i as u64 * 4;
        let qs = [b, h, t, d];
        let ks = [b, hkv, t, d];
        let (q, k, v, gy) = (
            host(s, &qs),
            host(s + 1, &ks),
            host(s + 2, &ks),
            host(s + 3, &qs),
        );
        let tag = format!("gqa B{b} H{h}/{hkv} T{t} D{d}");
        let (gq, gk, gv) = (up(&q), up(&k), up(&v));
        close(
            &format!("{tag} y"),
            &gpu()
                .causal_sdpa_forward(&gq, &gk, &gv, None)
                .map(|(y, _)| y)
                .unwrap(),
            &c.causal_sdpa_forward(&q, &k, &v, None)
                .map(|(y, _)| y)
                .unwrap(),
        );
        let got = gpu()
            .causal_sdpa_backward_recompute(&gq, &gk, &gv, &up(&gy), None)
            .unwrap();
        let want = c
            .causal_sdpa_backward_recompute(&q, &k, &v, &gy, None)
            .unwrap();
        close(&format!("{tag} dq"), &got.0, &want.0);
        close(&format!("{tag} dk"), &got.1, &want.1);
        close(&format!("{tag} dv"), &got.2, &want.2);
    }
}

#[test]
fn future_keys_do_not_leak_into_earlier_rows() {
    let (b, h, t, d) = (1, 2, 17, 64);
    let shape = [b, h, t, d];
    let q = host(500, &shape);
    let k = host(501, &shape);
    let v = host(502, &shape);
    let cut = 9;
    let mut k2 = k.to_f32_vec().unwrap();
    let mut v2 = v.to_f32_vec().unwrap();
    for head in 0..h {
        for pos in cut + 1..t {
            for j in 0..d {
                let idx = (head * t + pos) * d + j;
                k2[idx] = 1.0e3 * (j as f32 + 1.0);
                v2[idx] = -7.5e2;
            }
        }
    }
    let k2 = Tensor::from_f32(&k2, &shape, host_budget()).unwrap();
    let v2 = Tensor::from_f32(&v2, &shape, host_budget()).unwrap();
    let a = down(
        &gpu()
            .causal_sdpa_forward(&up(&q), &up(&k), &up(&v), None)
            .map(|(y, _)| y)
            .unwrap(),
    );
    let z = down(
        &gpu()
            .causal_sdpa_forward(&up(&q), &up(&k2), &up(&v2), None)
            .map(|(y, _)| y)
            .unwrap(),
    );
    for head in 0..h {
        for pos in 0..=cut {
            for j in 0..d {
                let idx = (head * t + pos) * d + j;
                assert_eq!(
                    a[idx].to_bits(),
                    z[idx].to_bits(),
                    "head {head} row {pos} saw a future key"
                );
            }
        }
    }
    // dQ of an earlier row must not see future keys either.
    let gy = host(503, &shape);
    let ga = down(
        &gpu()
            .causal_sdpa_backward_recompute(&up(&q), &up(&k), &up(&v), &up(&gy), None)
            .unwrap()
            .0,
    );
    let gz = down(
        &gpu()
            .causal_sdpa_backward_recompute(&up(&q), &up(&k2), &up(&v2), &up(&gy), None)
            .unwrap()
            .0,
    );
    for head in 0..h {
        for pos in 0..=cut {
            for j in 0..d {
                let idx = (head * t + pos) * d + j;
                assert_eq!(
                    ga[idx].to_bits(),
                    gz[idx].to_bits(),
                    "dq head {head} row {pos} saw a future key"
                );
            }
        }
    }
}

#[test]
fn gate_and_value_residual_match_cpu() {
    let c = cpu();
    for &(bt, din, heads, hd) in &[
        (1usize, 1usize, 1usize, 1usize),
        (17, 13, 3, 5),
        (257, 64, 8, 64),
        (65, 129, 2, 7),
    ] {
        let x = host(600, &[bt, din]);
        let w = host(601, &[heads, din]);
        let bias = host(602, &[heads]);
        let attn = host(603, &[bt, heads, hd]);
        let gy = host(604, &[bt, heads, hd]);
        let tag = format!("gate {bt}x{din} h{heads} d{hd}");
        close(
            &format!("{tag} y"),
            &gpu()
                .per_head_sigmoid_gate_forward(&up(&x), &up(&w), &up(&bias), &up(&attn))
                .unwrap(),
            &c.per_head_sigmoid_gate_forward(&x, &w, &bias, &attn)
                .unwrap(),
        );
        let got = gpu()
            .per_head_sigmoid_gate_backward(&up(&x), &up(&w), &up(&bias), &up(&attn), &up(&gy))
            .unwrap();
        let want = c
            .per_head_sigmoid_gate_backward(&x, &w, &bias, &attn, &gy)
            .unwrap();
        close(&format!("{tag} dx"), &got.input, &want.input);
        close(&format!("{tag} dw"), &got.weight, &want.weight);
        close(&format!("{tag} db"), &got.bias, &want.bias);
        close(&format!("{tag} dattn"), &got.attn_out, &want.attn_out);
    }
    for &n in &[1usize, 73 * 11, 65_537] {
        let v = host(610, &[n]);
        let v0 = host(611, &[n]);
        let lam = Tensor::from_f32(&[0.375], &[1], host_budget()).unwrap();
        let gy = host(612, &[n]);
        close(
            &format!("vr {n} y"),
            &gpu()
                .value_residual_blend_forward(&up(&v), &up(&v0), &up(&lam))
                .unwrap(),
            &c.value_residual_blend_forward(&v, &v0, &lam).unwrap(),
        );
        let got = gpu()
            .value_residual_blend_backward(&up(&v), &up(&v0), &up(&lam), &up(&gy))
            .unwrap();
        let want = c.value_residual_blend_backward(&v, &v0, &lam, &gy).unwrap();
        close(&format!("vr {n} dv"), &got.value, &want.value);
        close(&format!("vr {n} dv0"), &got.value0, &want.value0);
        close(&format!("vr {n} dlam"), &got.lambda, &want.lambda);
    }
}

#[test]
fn pointwise_ops_match_cpu() {
    let c = cpu();
    for &n in &[1usize, 63, 64, 65, 73 * 11, 65_537, 1 << 20] {
        let a = host(700, &[n]);
        let b = host(701, &[n]);
        let gy = host(702, &[n]);
        let (ga, gb, ggy) = (up(&a), up(&b), up(&gy));
        close(
            &format!("silu {n}"),
            &gpu().silu_forward(&ga).unwrap(),
            &c.silu_forward(&a).unwrap(),
        );
        close(
            &format!("silu' {n}"),
            &gpu().silu_backward(&ga, &ggy).unwrap(),
            &c.silu_backward(&a, &gy).unwrap(),
        );
        close(
            &format!("mul {n}"),
            &gpu().mul_forward(&ga, &gb).unwrap(),
            &c.mul_forward(&a, &b).unwrap(),
        );
        let (da, db) = gpu().mul_backward(&ga, &gb, &ggy).unwrap();
        let (ca, cb) = c.mul_backward(&a, &b, &gy).unwrap();
        close(&format!("mul' a {n}"), &da, &ca);
        close(&format!("mul' b {n}"), &db, &cb);
        close(
            &format!("add {n}"),
            &gpu().residual_add_forward(&ga, &gb).unwrap(),
            &c.residual_add_forward(&a, &b).unwrap(),
        );
        let (dx, dy) = gpu().residual_add_backward(&ga, &gb, &ggy).unwrap();
        let (cx, cy) = c.residual_add_backward(&a, &b, &gy).unwrap();
        close(&format!("add' x {n}"), &dx, &cx);
        close(&format!("add' y {n}"), &dy, &cy);
    }
}

#[test]
fn embedding_matches_cpu_and_is_deterministic() {
    let c = cpu();
    for &(vocab, dim, n) in &[
        (1usize, 1usize, 1usize),
        (73, 13, 257),
        (131, 64, 17),
        (7, 129, 1000),
    ] {
        let table = host(800, &[vocab, dim]);
        let ids: Vec<u32> = (0..n).map(|i| ((i * 31 + i / 3) % vocab) as u32).collect();
        let ids = host_u32(&ids, &[n]);
        let gy = host(801, &[n, dim]);
        let tag = format!("embed V{vocab} D{dim} N{n}");
        let (gt, gi) = (up(&table), up(&ids));
        close(
            &format!("{tag} y"),
            &gpu().embedding_forward(&gt, &gi).unwrap(),
            &c.embedding_forward(&table, &ids).unwrap(),
        );
        let d1 = gpu().embedding_backward(&gt, &gi, &up(&gy)).unwrap();
        close(
            &format!("{tag} dtable"),
            &d1,
            &c.embedding_backward(&table, &ids, &gy).unwrap(),
        );
        let d2 = gpu().embedding_backward(&gt, &gi, &up(&gy)).unwrap();
        let (a, b) = (down(&d1), down(&d2));
        assert!(
            a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "{tag}: backward is not deterministic"
        );
    }
    let table = up(&host(802, &[5, 3]));
    let bad = up(&host_u32(&[0, 5], &[2]));
    assert!(
        gpu().embedding_forward(&table, &bad).is_err(),
        "out-of-range id accepted"
    );
}

#[test]
fn cross_entropy_matches_cpu() {
    let c = cpu();
    for &(rows, vocab) in &[(1usize, 1usize), (17, 11), (257, 131), (64, 1025)] {
        let logits = host(900, &[rows, vocab]);
        let targets: Vec<u32> = (0..rows).map(|i| ((i * 7) % vocab) as u32).collect();
        let targets = host_u32(&targets, &[rows]);
        for ignore in [None, Some(0u32)] {
            let tag = format!("ce {rows}x{vocab} ignore {ignore:?}");
            let (gl, gt) = (up(&logits), up(&targets));
            let want = c.cross_entropy_mean_forward(&logits, &targets, ignore);
            let got = gpu().cross_entropy_mean_forward(&gl, &gt, ignore);
            match (got, want) {
                (Ok(g), Ok(w)) => {
                    let dlogits_got = gpu().cross_entropy_mean_backward(&gl, &gt, ignore).unwrap();
                    let dlogits_want = c
                        .cross_entropy_mean_backward(&logits, &targets, ignore)
                        .unwrap();
                    if vocab == 1 {
                        // One class: the softmax is 1 at the target, so the
                        // loss is -log 1 = 0 and the gradient p - onehot is 0,
                        // both by construction.
                        close_zero_reference(&format!("{tag} loss"), &g, &w);
                        close_zero_reference(
                            &format!("{tag} dlogits"),
                            &dlogits_got,
                            &dlogits_want,
                        );
                    } else {
                        close(&format!("{tag} loss"), &g, &w);
                        close(&format!("{tag} dlogits"), &dlogits_got, &dlogits_want);
                    }
                }
                (Err(_), Err(_)) => {}
                (g, w) => panic!("{tag}: gpu {g:?} vs cpu {w:?}"),
            }
        }
    }
    // A logit that cannot reach the loss still poisons it, as on the CPU.
    let mut l = data(901, 12);
    l[5] = f32::NAN;
    let logits = Tensor::from_f32(&l, &[3, 4], host_budget()).unwrap();
    let targets = host_u32(&[0, 2, 3], &[3]);
    assert!(c
        .cross_entropy_mean_forward(&logits, &targets, Some(2))
        .is_err());
    let own = fresh();
    let r = own
        .cross_entropy_mean_forward(
            &own.upload(&logits).unwrap(),
            &own.upload(&targets).unwrap(),
            Some(2),
        )
        .and_then(|t| own.download(&t));
    assert!(matches!(r, Err(OjasError::NonFinite { .. })), "got {r:?}");
}

// ---- Softmax Collapse (ft-f40eeed8) -------------------------------------
//
// A row keeps the standard form bit for bit unless its target logit is the
// row maximum and the f32 sum of `e^(z - max)` is exactly 1.0; only those
// rows take the target-excluded form (S = sum over j != t of e^(z_j - z_t),
// loss log1p(S), target gradient -S / (1 + S) / valid, others e^(z_j - z_t) /
// (1 + S) / valid). The oracle is f64, forms no `p - 1`, and sums in another
// order than the kernel's tree, so rows are held to it only where the f32 sum
// is certain to be 1.0 (S below 2^-25).
//
// WGSL's `exp` is only specified to 3 + 2|x| ulps, so a row's gate is that
// bound at the largest exponent argument it uses: every gradient is one `exp`
// divided by `1 + S` (S is a weighted mean of such exps, so it carries at most
// the largest error), and the loss is `log1p(S)`, which has S's relative
// error.

/// `|got - want|` in units of the f32 spacing at `want`.
fn cliff_ulps(got: f32, want: f64) -> f64 {
    let w = want as f32;
    let spacing = if w == 0.0 || !w.is_normal() {
        f64::from(f32::from_bits(1))
    } else {
        let next = f32::from_bits(w.abs().to_bits() + 1);
        f64::from(next) - f64::from(w.abs())
    };
    (f64::from(got) - want).abs() / spacing
}

/// `(loss, gradient, S)` of one row at divisor `denom`, in f64, from the
/// target-excluded expression.
fn cliff_oracle(row: &[f32], target: usize, denom: f64) -> (f64, Vec<f64>, f64) {
    let zt = f64::from(row[target]);
    let e: Vec<f64> = row
        .iter()
        .enumerate()
        .map(|(j, &v)| {
            if j == target {
                0.0
            } else {
                (f64::from(v) - zt).exp()
            }
        })
        .collect();
    let s: f64 = e.iter().sum();
    let grad = e
        .iter()
        .enumerate()
        .map(|(j, &ej)| {
            if j == target {
                -s / (1.0 + s) / denom
            } else {
                ej / (1.0 + s) / denom
            }
        })
        .collect();
    (s.ln_1p(), grad, s)
}

/// The ulp gate of a row: WGSL's `exp` bound at the largest argument, plus
/// the division and rounding.
fn cliff_gate(row: &[f32], target: usize) -> f64 {
    let zt = row[target];
    let worst = row
        .iter()
        .enumerate()
        .filter(|(j, _)| *j != target)
        .fold(0.0f32, |m, (_, &v)| m.max((v - zt).abs()));
    4.0 + 2.0 * f64::from(worst)
}

/// A row of `vocab` classes in `[-3, 3)` on a 2^-12 grid, with the target
/// `margin` above the largest other logit.
fn margin_row(vocab: usize, target: usize, margin: f32) -> Vec<f32> {
    let mut state = 0x2545_f491u32 ^ (vocab as u32) << 8 ^ target as u32;
    let mut row: Vec<f32> = (0..vocab)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let x = (state >> 8) as f32 / (1u32 << 24) as f32 * 6.0 - 3.0;
            (x * 4096.0).round() / 4096.0
        })
        .collect();
    let max_other = row
        .iter()
        .enumerate()
        .filter(|(j, _)| *j != target)
        .fold(f32::NEG_INFINITY, |m, (_, &v)| m.max(v));
    row[target] = max_other + margin;
    row
}

fn fnv(values: impl IntoIterator<Item = u32>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in values {
        for byte in v.to_le_bytes() {
            h ^= u64::from(byte);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// Loss and `[rows, vocab]` gradient on the device.
fn device_ce(
    logits: &[f32],
    vocab: usize,
    targets: &[u32],
    ignore: Option<u32>,
) -> (f32, Vec<f32>) {
    let rows = targets.len();
    let gl = up(&Tensor::from_f32(logits, &[rows, vocab], host_budget()).unwrap());
    let gt = up(&host_u32(targets, &[rows]));
    let loss = down(&gpu().cross_entropy_mean_forward(&gl, &gt, ignore).unwrap())[0];
    let grad = down(&gpu().cross_entropy_mean_backward(&gl, &gt, ignore).unwrap());
    (loss, grad)
}

/// Loss and gradient on the CPU Exact reference.
fn cpu_ce(logits: &[f32], vocab: usize, targets: &[u32], ignore: Option<u32>) -> (f32, Vec<f32>) {
    let c = cpu();
    let rows = targets.len();
    let lt = Tensor::from_f32(logits, &[rows, vocab], host_budget()).unwrap();
    let tt = host_u32(targets, &[rows]);
    let loss = c
        .cross_entropy_mean_forward(&lt, &tt, ignore)
        .unwrap()
        .to_f32_vec()
        .unwrap()[0];
    let grad = c
        .cross_entropy_mean_backward(&lt, &tt, ignore)
        .unwrap()
        .to_f32_vec()
        .unwrap();
    (loss, grad)
}

/// A switched row: nonzero target gradient, the row summing to 0 within a few
/// ulps of its peak, and loss and gradients within the row's gate.
fn assert_switched(what: &str, loss: f32, grad: &[f32], row: &[f32], target: usize, denom: f64) {
    let (want_loss, want_grad, s) = cliff_oracle(row, target, denom);
    let gate = cliff_gate(row, target);
    assert!(
        grad[target] < 0.0,
        "{what}: target gradient collapsed to {} (S {s:e})",
        grad[target]
    );
    let l = cliff_ulps(loss, want_loss);
    assert!(
        l <= gate,
        "{what}: loss {loss:e} vs log1p(S) {want_loss:e} ({l} ulps, gate {gate})"
    );
    assert_row(what, grad, &want_grad, gate);
}

fn assert_row(what: &str, grad: &[f32], want: &[f64], gate: f64) {
    for (j, (&got, &w)) in grad.iter().zip(want).enumerate() {
        let u = cliff_ulps(got, w);
        assert!(
            u <= gate,
            "{what}: grad[{j}] {got:e} vs {w:e} ({u} ulps, gate {gate})"
        );
    }
    let sum: f64 = grad.iter().map(|g| f64::from(*g)).sum();
    let peak = grad.iter().fold(0.0f32, |m, g| m.max(g.abs()));
    let spacing = f64::from(f32::from_bits(peak.to_bits() + 1)) - f64::from(peak);
    let sum_gate = gate + (grad.len() as f64).sqrt();
    assert!(
        sum.abs() <= sum_gate * spacing,
        "{what}: row sums to {sum:e}, more than {sum_gate:.1} ulps of the peak {peak:e}"
    );
}

/// `[9, -9, -9]` at target 0, margin 18, with an ignored row after it so the
/// mean divisor is 1.
#[test]
fn a_row_past_the_fp32_cliff_keeps_a_nonzero_target_gradient() {
    let row = [9.0f32, -9.0, -9.0];
    let (loss, grad) = device_ce(&[9.0, -9.0, -9.0, 1.0, 2.0, 3.0], 3, &[0, 99], Some(99));
    assert_switched("cliff", loss, &grad[..3], &row, 0, 1.0);
    assert!(grad[3..].iter().all(|g| *g == 0.0), "ignored row {grad:?}");
}

const SWEEP_VOCAB: usize = 301;
const SWEEP_TARGETS: [usize; 8] = [0, 7, 8, 63, 150, 296, 299, 300];
const SWEEP_MARGINS: [f32; 7] = [16.0, 17.0, 18.0, 20.0, 25.0, 30.0, 40.0];

/// Margins 16 to 40 at a 301-class vocabulary with the target at lane 0,
/// lane 7, a chunk edge, mid-row, and in the tail: every row keeps a nonzero
/// target gradient, and each row whose sum is certain to be 1.0 meets the f64
/// oracle at its gate.
#[test]
fn the_margin_sweep_across_the_cliff_keeps_the_target_gradient() {
    let mut flat = Vec::new();
    let mut targets = Vec::new();
    let mut rows = Vec::new();
    for &t in &SWEEP_TARGETS {
        for &margin in &SWEEP_MARGINS {
            let row = margin_row(SWEEP_VOCAB, t, margin);
            flat.extend_from_slice(&row);
            targets.push(t as u32);
            rows.push((t, row, margin));
        }
    }
    let denom = rows.len() as f64;
    let (_, grad) = device_ce(&flat, SWEEP_VOCAB, &targets, None);
    let mut certain = Vec::new();
    for (r, (t, row, margin)) in rows.iter().enumerate() {
        let g = &grad[r * SWEEP_VOCAB..(r + 1) * SWEEP_VOCAB];
        let (_, want, s) = cliff_oracle(row, *t, denom);
        assert!(
            g[*t] < 0.0,
            "target {t} margin {margin}: target gradient {}",
            g[*t]
        );
        if s < 2.0f64.powi(-25) {
            certain.push(r);
            assert_row(
                &format!("target {t} margin {margin}"),
                g,
                &want,
                cliff_gate(row, *t),
            );
        }
    }
    assert!(
        certain.len() >= 24,
        "only {} rows were certain to switch",
        certain.len()
    );
    // The mean loss of switched rows alone is the mean of their log1p(S): a
    // mixed batch would carry the standard form's rounding of the rows near
    // the cliff.
    let flat: Vec<f32> = certain.iter().flat_map(|&r| rows[r].1.clone()).collect();
    let targets: Vec<u32> = certain.iter().map(|&r| rows[r].0 as u32).collect();
    let (loss, _) = device_ce(&flat, SWEEP_VOCAB, &targets, None);
    let want = certain
        .iter()
        .map(|&r| cliff_oracle(&rows[r].1, rows[r].0, 1.0).0)
        .sum::<f64>()
        / certain.len() as f64;
    let gate = certain
        .iter()
        .map(|&r| cliff_gate(&rows[r].1, rows[r].0))
        .fold(0.0f64, f64::max);
    let u = cliff_ulps(loss, want);
    assert!(
        u <= gate,
        "mean loss {loss:e} vs {want:e} ({u} ulps, gate {gate})"
    );
}

/// Two-class rows straddling the cliff, target at either lane, margins 14 to
/// 40, against the CPU Exact tier. The one other class makes `S = e^(z_o -
/// z_t)` a single `exp`, so wherever the device's `exp` and the CPU's agree
/// the sums agree, and then every gradient bit must agree, the target's
/// included. Past the cliff the target gradient is the exact negation of the
/// other class's on any backend (`1 + S` is 1.0), so the row sums to 0. The
/// count of rows where the two `exp`s agreed is printed.
#[test]
fn two_class_rows_straddling_the_cliff_agree_with_the_cpu_where_the_sums_agree() {
    let mut flat = Vec::new();
    let mut targets = Vec::new();
    let mut keys = Vec::new();
    for target in [0usize, 1] {
        for margin in 14..=40 {
            let mut row = [0.0f32; 2];
            row[target] = margin as f32;
            flat.extend_from_slice(&row);
            targets.push(target as u32);
            keys.push((target, margin));
        }
    }
    let (_, gpu_grad) = device_ce(&flat, 2, &targets, None);
    let (_, cpu_grad) = cpu_ce(&flat, 2, &targets, None);
    let mut agreed = 0;
    for (r, &(target, margin)) in keys.iter().enumerate() {
        let other = 1 - target;
        let (g, c) = (&gpu_grad[2 * r..2 * r + 2], &cpu_grad[2 * r..2 * r + 2]);
        assert!(g[target] < 0.0, "target {target} margin {margin}: {g:?}");
        if g[other].to_bits() == c[other].to_bits() {
            agreed += 1;
            assert_eq!(
                g[target].to_bits(),
                c[target].to_bits(),
                "target {target} margin {margin}: the sums agree, the target gradient does not ({g:?} vs {c:?})"
            );
        }
        if margin >= 18 {
            assert_eq!(
                g[target].to_bits(),
                (-g[other]).to_bits(),
                "target {target} margin {margin}: the row does not sum to 0 ({g:?})"
            );
            // Both tiers switch here (1 + S is 1.0), so the target gradient is
            // the single `exp` over the divisor; the device's is within its
            // own bound, 3 + 2|x| ulps with `x = -margin`, of the CPU's.
            let u = cliff_ulps(g[target], f64::from(c[target]));
            let gate = 4.0 + 2.0 * f64::from(margin);
            assert!(
                u <= gate,
                "target {target} margin {margin}: {} vs cpu {} ({u} ulps, gate {gate})",
                g[target],
                c[target]
            );
        }
    }
    // WGSL's `exp` is only specified to 3 + 2|x| ulps, so it need not match the
    // CPU's correctly rounded one bit for bit: where it does, the sums agree and
    // the check above holds exactly; where it does not (every row on the
    // adapter that recorded this), the ulp bound and the exact negation stand.
    eprintln!(
        "exps agreed with the CPU on {agreed} of {} rows on {}",
        keys.len(),
        gpu().context().adapter_name()
    );
}

/// A one-class row has no other class: loss and gradient are +0.0, as the
/// standard form's `x - x` gives.
#[test]
fn a_one_class_row_keeps_positive_zero() {
    let (loss, grad) = device_ce(&[5.0, -3.0, 0.0], 1, &[0, 0, 0], None);
    assert_eq!(loss.to_bits(), 0);
    assert!(grad.iter().all(|g| g.to_bits() == 0), "{grad:?}");
}

/// A batch the digests cover: vocabulary, flat logits, targets and the ignored id.
type Batch = (usize, Vec<f32>, Vec<u32>, Option<u32>);

/// Rows the standard form leaves alone (none has its target at the maximum
/// with a sum of 1.0, in any summation order): ties at the maximum, a target
/// far below it, and moderate margins at vocabularies 3 and 40, and margins
/// to 13 at 301 classes. Their loss and gradient bits equal the digests
/// recorded from af8bd9c on `RECORDED_ADAPTER`; on another adapter the bits
/// are not asserted and the test says so.
fn ordinary_batches() -> Vec<Batch> {
    let mut batches = Vec::new();
    for vocab in [3usize, 40] {
        let mut flat = Vec::new();
        let mut targets = Vec::new();
        for &target in &[0usize, 1, vocab - 1] {
            for &margin in &[-6.0f32, -1.0, 0.0, 3.0, 9.0, 13.0] {
                flat.extend(margin_row(vocab, target, margin));
                targets.push(target as u32);
            }
        }
        batches.push((vocab, flat, targets, None));
    }
    let mut flat = Vec::new();
    let mut targets = Vec::new();
    for &target in &SWEEP_TARGETS {
        for &margin in &[-3.0f32, 0.0, 6.0, 10.0, 12.0, 13.0] {
            let row = margin_row(SWEEP_VOCAB, target, margin);
            let (_, _, s) = cliff_oracle(&row, target, 1.0);
            assert!(
                s > SWEEP_VOCAB as f64 * 2.0f64.powi(-23),
                "margin {margin} is near the cliff"
            );
            flat.extend(row);
            targets.push(target as u32);
        }
    }
    batches.push((SWEEP_VOCAB, flat, targets, None));
    let mut flat = vec![9.0f32, 9.0, -30.0, 9.0, -30.0, 9.0, 9.0, 9.0, 9.0];
    let mut targets = vec![0u32, 0, 2];
    flat.extend([30.0f32, -30.0, 5.0, -2.0, -40.0, 40.0]);
    targets.extend([2u32, 0]);
    flat.extend([1.0f32, 2.0, 3.0, 50.0, -50.0, 0.0]);
    targets.extend([2u32, 7]);
    batches.push((3, flat, targets, Some(7)));
    batches
}

/// The adapter the digests below were recorded on, and the digests: `[loss,
/// gradient]` per batch.
const RECORDED_ADAPTER: &str = "Apple M5 Pro";
const ORDINARY: [[u64; 2]; 4] = [
    [0x81bc81cabd88d95f, 0xf2104b756aa59e72],
    [0xb2e5c827cac86aac, 0x7276cc0eadcff5d1],
    [0x60fb318f4316eb19, 0xfccd2717aab78244],
    [0xc1fe72ea5afff431, 0x9690e68da8a1b7c4],
];

#[test]
fn ordinary_rows_are_bit_identical_to_the_commit_before() {
    let name = gpu().context().adapter_name().to_string();
    for (b, (vocab, flat, targets, ignore)) in ordinary_batches().into_iter().enumerate() {
        let (loss, grad) = device_ce(&flat, vocab, &targets, ignore);
        // A device-independent fact, asserted on every adapter before the digests (which only
        // bind the recorded one): the same run against CPU Exact. The loss is at the bound of the
        // Metal twin (`matches_cpu_at_the_bench_vocabulary`), atol 1e-5 rtol 1e-5; the gradient
        // bound is derived (`ce_gradient_atol`). Both refuse NaN.
        let (cpu_loss, cpu_grad) = cpu_ce(&flat, vocab, &targets, ignore);
        let what = format!("ordinary batch {b} on {name:?}");
        ojas_test_support::close::assert_close(
            &format!("{what}: loss vs CPU Exact"),
            &[loss],
            &[cpu_loss],
            1e-5,
            1e-5,
        );
        let kept_rows = targets.iter().filter(|&&t| ignore != Some(t)).count();
        ojas_test_support::close::assert_ce_gradient_close(
            &format!("{what}: gradient vs CPU Exact"),
            &grad,
            &cpu_grad,
            vocab,
            kept_rows,
        );
        let got = [fnv([loss.to_bits()]), fnv(grad.iter().map(|g| g.to_bits()))];
        eprintln!("ORDINARY adapter {name:?} batch {b} {got:#018x?}");
        if name == RECORDED_ADAPTER {
            assert_eq!(got, ORDINARY[b], "batch {b}: loss and gradient digests");
        } else {
            eprintln!("ordinary-rows digests not asserted: recorded on {RECORDED_ADAPTER:?}, running on {name:?}");
        }
    }
}

#[test]
fn clip_and_adam_refuse_shared_or_host_targets_without_writing() {
    let g = gpu();
    let a = up(&host(1100, &[64]));
    let alias = a.clone();
    let mut grads = vec![a];
    let r = g.clip_grad_norm(&mut grads, 1.0e-3);
    assert!(matches!(r, Err(OjasError::Shape { .. })), "{r:?}");
    close_vec(
        "aliased grad untouched",
        &down(&alias),
        &host(1100, &[64]).to_f32_vec().unwrap(),
    );

    let mut hostp = host(1101, &[8]);
    let grad = up(&host(1102, &[8]));
    let mut m = up(&Tensor::zeros(&[8], DType::F32, host_budget()).unwrap());
    let mut v = up(&Tensor::zeros(&[8], DType::F32, host_budget()).unwrap());
    assert!(matches!(
        g.adamw_step(
            &mut hostp,
            &grad,
            &mut m,
            &mut v,
            1,
            AdamWConfig::nanolab(1e-2, 0.1)
        ),
        Err(OjasError::Placement { .. })
    ));
    assert!(down(&m).iter().all(|x| *x == 0.0));
}

#[test]
fn adamw_matches_cpu_over_steps() {
    let c = cpu();
    for &(n, wd) in &[(1usize, 0.0f64), (73 * 11, 0.1), (65_537, 0.01)] {
        let cfg = AdamWConfig::nanolab(3e-3, wd);
        let mut hp = host(1200, &[n]);
        let mut hm = Tensor::zeros(&[n], DType::F32, host_budget()).unwrap();
        let mut hv = Tensor::zeros(&[n], DType::F32, host_budget()).unwrap();
        let (mut dp, mut dm, mut dv) = (up(&hp), up(&hm), up(&hv));
        for step in 1..=6u64 {
            let grad = host(1300 + step, &[n]);
            gpu()
                .adamw_step(&mut dp, &up(&grad), &mut dm, &mut dv, step, cfg)
                .unwrap();
            c.adamw_step(&mut hp, &grad, &mut hm, &mut hv, step, cfg)
                .unwrap();
        }
        close(&format!("adam {n} p"), &dp, &hp);
        close(&format!("adam {n} m"), &dm, &hm);
        close(&format!("adam {n} v"), &dv, &hv);
    }
}

/// Distance in representable f32 values between `a` and `b` (the bits mapped
/// to a monotone integer line).
fn ulp_gap(a: f32, b: f32) -> u32 {
    let key = |x: f32| {
        let bits = x.to_bits();
        if bits >> 31 == 1 {
            !bits
        } else {
            bits | 0x8000_0000
        }
    };
    key(a).abs_diff(key(b))
}

/// ft-9c13f472 D5: wgpu forms torch's `lerp` with the same words as CPU
/// `Numerics::Fast` and Metal (word 4 is `1f - f32(1 - beta1)`, the branch
/// is taken on the f32 weight), but its Metal HAL may contract the
/// multiply-add of the high branch (`ojas-wgpu/src/backend.rs` header). So
/// every element of `m` must be bit-equal to one of exactly two values:
///
/// - CPU Fast's `g - (g - m) * c` (or `m + w * (g - m)` on the low branch),
///   every operation rounded, or
/// - the contracted form `(-(g - m)).mul_add(c, g)` (`w.mul_add(g - m, m)`
///   on the low branch), one rounding.
///
/// That is set membership, not a tolerance: any other bit pattern fails with
/// the element, beta1, step and the three values. Each step starts from the
/// same fresh inputs on both sides, so a difference cannot carry over.
///
/// Discrimination: at beta1 0.3 `f32(beta1)` and `1f - f32(1 - beta1)` are
/// the same bits (0x3e99999a), so that value cannot tell the old word from
/// the new, and the same holds at 0.499 (`f32(0.499)` equals the new high
/// word). Of the grid only beta1 0.001 differs, and there the test also
/// computes what the old upload (word 4 = `f32(beta1)`) would give, in both
/// the rounded and the contracted form, and requires wgpu's `m` to fall
/// outside that set for some element: the test fails if the old word is
/// still uploaded. The largest gap to CPU Fast is printed.
#[test]
fn adamw_first_moment_is_cpu_fast_or_its_contracted_form_for_every_beta1() {
    let tie = 2.0f64.powi(-30);
    let fast = CpuBackend::new(Budget::new(8 << 30)).with_numerics(Numerics::Fast);
    assert_eq!(fast.numerics(), Numerics::Fast);
    let n = 513usize;
    let (mut max_gap, mut contracted, mut exact_fast, mut old_word_misses) = (0u32, 0, 0, 0);
    for beta1 in [
        0.0,
        0.001,
        0.3,
        0.499,
        0.5,
        0.5 + tie,
        0.5 - tie,
        0.9,
        0.999,
    ] {
        for step in 0..3u64 {
            let cfg = AdamWConfig {
                beta1,
                ..AdamWConfig::nanolab(3e-3, 0.1)
            };
            let s = AdamWScalars::new(cfg, step).unwrap();
            let (w, c) = (s.lerp_weight_f32(), s.lerp_high_f32());
            let old_c = beta1 as f32;
            let salt = 10 * step;
            let mut p = host(2000 + salt, &[n]);
            let mut m = host(2001 + salt, &[n]);
            let mut v = Tensor::from_f32(
                &data(2002 + salt, n)
                    .iter()
                    .map(|x| x.abs())
                    .collect::<Vec<_>>(),
                &[n],
                host_budget(),
            )
            .unwrap();
            let grad = host(2003 + salt, &[n]);
            let (g0, m0) = (grad.to_f32_vec().unwrap(), m.to_f32_vec().unwrap());
            let (mut dp, mut dm, mut dv) = (up(&p), up(&m), up(&v));
            gpu()
                .adamw_step(&mut dp, &up(&grad), &mut dm, &mut dv, step, cfg)
                .unwrap();
            fast.adamw_step(&mut p, &grad, &mut m, &mut v, step, cfg)
                .unwrap();
            let (got, want) = (down(&dm), m.to_f32_vec().unwrap());
            for i in 0..n {
                let (g, m_in) = (g0[i], m0[i]);
                let contracted_form = if s.lerp_low_f32() {
                    w.mul_add(g - m_in, m_in)
                } else {
                    (-(g - m_in)).mul_add(c, g)
                };
                let gpu_bits = got[i].to_bits();
                assert!(
                    gpu_bits == want[i].to_bits() || gpu_bits == contracted_form.to_bits(),
                    "wgpu m is neither CPU Fast nor its contracted form: element {i}, beta1 {beta1}, \
                     step {step}: g {g} ({:#010x}), m_in {m_in} ({:#010x}), wgpu {} ({gpu_bits}), \
                     CPU Fast {} ({}), contracted {} ({})",
                    g.to_bits(),
                    m_in.to_bits(),
                    got[i],
                    want[i],
                    want[i].to_bits(),
                    contracted_form,
                    contracted_form.to_bits()
                );
                max_gap = max_gap.max(ulp_gap(got[i], want[i]));
                if gpu_bits == want[i].to_bits() {
                    exact_fast += 1;
                } else {
                    contracted += 1;
                }
                if !s.lerp_low_f32() && old_c.to_bits() != c.to_bits() {
                    let old_rounded = g - (g - m_in) * old_c;
                    let old_contracted = (-(g - m_in)).mul_add(old_c, g);
                    if gpu_bits != old_rounded.to_bits() && gpu_bits != old_contracted.to_bits() {
                        old_word_misses += 1;
                    }
                }
            }
            close(&format!("beta1 {beta1} step {step} p"), &dp, &p);
            close(&format!("beta1 {beta1} step {step} v"), &dv, &v);
        }
    }
    assert!(
        old_word_misses > 0,
        "wgpu m never left the set the old word f32(beta1) gives: the test cannot tell the words apart"
    );
    eprintln!(
        "WGPU-ADAMW-M max gap to CPU Fast: {max_gap} ulp; {exact_fast} elements equal CPU Fast, \
         {contracted} equal only the contracted form; {old_word_misses} elements outside the old-word set"
    );
}

#[test]
fn non_finite_values_fail_closed() {
    let g = &fresh();
    let up = |t: &Tensor| g.upload(t).unwrap();
    let down = |t: &Tensor| g.download(t).unwrap().to_f32_vec().unwrap();
    g.sync().unwrap();
    // Forward op: deferred to the next synchronization, named after the op.
    let mut x = data(1400, 12);
    x[3] = f32::NAN;
    let x = up(&Tensor::from_f32(&x, &[3, 4], host_budget()).unwrap());
    let w = up(&host(1401, &[2, 4]));
    let y = g.linear_forward(&x, &w).unwrap();
    match g.download(&y) {
        Err(OjasError::NonFinite { op }) => assert_eq!(op, "linear_forward"),
        other => panic!("expected NonFinite, got {other:?}"),
    }
    g.sync().unwrap();
    let inf = up(&Tensor::from_f32(&[f32::INFINITY, 1.0], &[2], host_budget()).unwrap());
    let _ = g.silu_forward(&inf).unwrap();
    assert!(matches!(g.sync(), Err(OjasError::NonFinite { .. })));
    g.sync().unwrap();

    // Clip with a NaN gradient refuses and leaves every gradient as it was.
    let clean = host(1402, &[16]);
    let mut grads = vec![up(&clean), inf.clone()];
    drop(inf);
    assert!(matches!(
        g.clip_grad_norm(&mut grads, 1.0e-3),
        Err(OjasError::NonFinite { .. })
    ));
    close_vec(
        "clip untouched",
        &down(&grads[0]),
        &clean.to_f32_vec().unwrap(),
    );

    // AdamW with a NaN gradient refuses on the device: p, m and v unchanged.
    let p0 = host(1403, &[256]);
    let mut p = up(&p0);
    let mut m = up(&Tensor::zeros(&[256], DType::F32, host_budget()).unwrap());
    let mut v = up(&Tensor::zeros(&[256], DType::F32, host_budget()).unwrap());
    let mut bad = data(1404, 256);
    bad[200] = f32::NAN;
    let bad = up(&Tensor::from_f32(&bad, &[256], host_budget()).unwrap());
    let r = g.adamw_step(
        &mut p,
        &bad,
        &mut m,
        &mut v,
        1,
        AdamWConfig::nanolab(1e-2, 0.1),
    );
    let err = r.and_then(|()| g.sync());
    assert!(
        matches!(err, Err(OjasError::NonFinite { .. })),
        "got {err:?}"
    );
    g.sync().unwrap();
    close_vec("adam p untouched", &down(&p), &p0.to_f32_vec().unwrap());
    assert!(down(&m).iter().chain(down(&v).iter()).all(|x| *x == 0.0));
}

#[test]
fn adamw_rounding_order_and_negative_zero_match_cpu_fast() {
    let fast = CpuBackend::new(Budget::new(8 << 30)).with_numerics(Numerics::Fast);
    let cfg = AdamWConfig {
        lr: 1e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.0,
        grad_scale: 1.0,
    };
    let step = 1u64;
    let s = ojas_core::AdamWScalars::new(cfg, step).unwrap();
    let step_size = s.step_size as f32;
    let bc2_sqrt = s.bc2_sqrt as f32;
    let eps = s.eps as f32;
    let lerp_w = s.lerp_weight_f32();
    let beta2 = s.beta2 as f32;
    let one_minus_b2 = s.one_minus_b2 as f32;

    // Select inputs where ((-step_size) * m) / denom differs in f32 from
    // (-step_size) * (m / denom), plus a -0.0 zero-step element.
    let mut p_vec = vec![-0.0f32];
    let mut g_vec = vec![0.0f32];
    let mut m_vec = vec![0.0f32];
    let mut v_vec = vec![0.0f32];
    for k in 1u32..500 {
        let g_val = f32::from_bits(0x3e80_0000 + k * 7919);
        let m_val = f32::from_bits(0x3d80_0000 + k * 3571);
        let v_val = f32::from_bits(0x3c00_0000 + k * 104729);
        let mi = m_val + lerp_w * (g_val - m_val);
        let vi = beta2 * v_val + one_minus_b2 * g_val * g_val;
        let denom = vi.sqrt() / bc2_sqrt + eps;
        let cpu_order = ((-step_size) * mi) / denom;
        let old_order = (-step_size) * (mi / denom);
        if cpu_order.to_bits() != old_order.to_bits() {
            p_vec.push(0.0f32);
            g_vec.push(g_val);
            m_vec.push(m_val);
            v_vec.push(v_val);
        }
    }
    assert!(p_vec.len() > 1, "expected rounding-boundary vectors");

    let n = p_vec.len();
    let mut hp = Tensor::from_f32(&p_vec, &[n], host_budget()).unwrap();
    let hg = Tensor::from_f32(&g_vec, &[n], host_budget()).unwrap();
    let mut hm = Tensor::from_f32(&m_vec, &[n], host_budget()).unwrap();
    let mut hv = Tensor::from_f32(&v_vec, &[n], host_budget()).unwrap();
    let (mut dp, mut dm, mut dv) = (up(&hp), up(&hm), up(&hv));
    gpu()
        .adamw_step(&mut dp, &up(&hg), &mut dm, &mut dv, step, cfg)
        .unwrap();
    fast.adamw_step(&mut hp, &hg, &mut hm, &mut hv, step, cfg)
        .unwrap();

    let got_p = down(&dp);
    let want_p = hp.to_f32_vec().unwrap();
    assert_eq!(got_p[0].to_bits(), (-0.0f32).to_bits(), "-0.0 preserved");
    // Bit parity with CPU Fast holds on a software adapter (lavapipe, Linux
    // CI). A real GPU's f32 divide and sqrt need not round like the host's
    // (the Apple GPU lands 1-3 ulp off on these rounding-boundary inputs), so
    // there the update is held to the Fast-tier wgpu-vs-CPU bound the other
    // AdamW parity checks here use (`close_vec`), and the sign of every
    // element must still match exactly.
    let kind = gpu().context().memory().device_type;
    if kind == wgpu::DeviceType::Cpu {
        assert_eq!(
            got_p.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            want_p.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    } else {
        close_vec("adamw rounding-order p", &got_p, &want_p);
        for (i, (g, w)) in got_p.iter().zip(&want_p).enumerate() {
            assert_eq!(
                g.is_sign_negative(),
                w.is_sign_negative(),
                "element {i}: sign differs from CPU Fast ({g:e} vs {w:e})"
            );
        }
        let max_gap = got_p
            .iter()
            .zip(&want_p)
            .map(|(g, w)| ulp_gap(*g, *w))
            .max()
            .unwrap_or(0);
        eprintln!(
            "WGPU-ADAMW-ORDER {kind:?} {}: max gap to CPU Fast {max_gap} ulp over {n} elements",
            gpu().context().adapter_name()
        );
    }
}

#[derive(Debug)]
struct Foreign;

impl DeviceBuffer for Foreign {
    fn backend(&self) -> BackendId {
        BackendId::Metal
    }
    fn byte_len(&self) -> usize {
        16
    }
    fn read_bytes(&self, _offset: usize, len: usize) -> Result<Vec<u8>, OjasError> {
        Ok(vec![0; len])
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[test]
fn upload_policy_and_placement() {
    let g = &fresh();
    let h = host(1600, &[4]);
    let d = g.upload(&h).unwrap();
    let uploads = g.context().stats().uploads;
    let same = g.upload(&d).unwrap();
    assert_eq!(
        g.context().stats().uploads,
        uploads,
        "same-device upload copied"
    );
    assert_eq!(
        g.download(&same).unwrap().to_f32_vec().unwrap(),
        h.to_f32_vec().unwrap()
    );

    let foreign = Tensor::from_device(Arc::new(Foreign), &[4], DType::F32, host_budget()).unwrap();
    assert!(matches!(
        g.upload(&foreign),
        Err(OjasError::Placement { .. })
    ));
    assert!(matches!(
        g.silu_forward(&foreign),
        Err(OjasError::Placement { .. })
    ));
    assert!(
        matches!(g.silu_forward(&h), Err(OjasError::Placement { .. })),
        "host input accepted"
    );

    let other = WgpuBackend::open(Budget::new(1 << 20)).unwrap();
    let theirs = other.upload(&h).unwrap();
    assert!(
        matches!(g.silu_forward(&theirs), Err(OjasError::Placement { .. })),
        "other context accepted"
    );
    assert!(matches!(
        g.upload(&theirs),
        Err(OjasError::Placement { .. })
    ));
}

#[test]
fn device_tensors_charge_the_budget() {
    let budget = Budget::new(1 << 20);
    let g = WgpuBackend::open(budget.clone()).unwrap();
    let start = budget.live_bytes().unwrap();
    let d = g.upload(&host(1700, &[1000])).unwrap();
    assert_eq!(budget.live_bytes().unwrap(), start + 4000);
    let y = g.silu_forward(&d).unwrap();
    assert_eq!(budget.live_bytes().unwrap(), start + 8000);
    drop((d, y));
    assert_eq!(budget.live_bytes().unwrap(), start);
    // Past the budget: refused before any allocation.
    let big = host(1701, &[300_000]);
    match g.upload(&big) {
        Err(OjasError::CapacityExceeded { .. }) => {}
        other => panic!("expected CapacityExceeded, got {other:?}"),
    }
    assert_eq!(budget.live_bytes().unwrap(), start);
}

#[test]
fn adapter_limits_are_refused_before_allocation() {
    let cap = wgpu::Limits {
        max_storage_buffer_binding_size: 1 << 16,
        max_buffer_size: 1 << 16,
        ..wgpu::Limits::default()
    };
    let ctx = WgpuContext::open_capped(&cap).unwrap();
    let budget = Budget::new(1 << 30);
    let g = WgpuBackend::with_context(ctx, budget.clone());
    let small = g.upload(&host(1800, &[1024])).unwrap();
    let _ = g.download(&g.silu_forward(&small).unwrap()).unwrap();
    let live = budget.live_bytes().unwrap();
    match g.upload(&host(1801, &[1 << 15])) {
        Err(OjasError::CapacityExceeded { .. }) => {}
        other => panic!("upload past the binding limit: {other:?}"),
    }
    // An op whose output would pass the limit, from inputs that fit.
    let x = g.upload(&host(1802, &[128, 64])).unwrap();
    let w = g.upload(&host(1803, &[256, 64])).unwrap();
    let live2 = budget.live_bytes().unwrap();
    match g.linear_forward(&x, &w) {
        Err(OjasError::CapacityExceeded { .. }) => {}
        other => panic!("linear output past the binding limit: {other:?}"),
    }
    assert_eq!(budget.live_bytes().unwrap(), live2);
    assert!(live2 > live);
}

#[test]
fn malformed_inputs_are_errors() {
    let g = gpu();
    let a = up(&host(1900, &[4, 3]));
    let b = up(&host(1901, &[3, 4]));
    let v = up(&host(1902, &[5]));
    let ids = up(&host_u32(&[0, 1], &[2]));
    let q = up(&host(1903, &[1, 1, 4, 8]));
    let q3 = up(&host(1904, &[1, 4, 8]));
    let results: Vec<(&str, Result<(), OjasError>)> = vec![
        ("linear k mismatch", g.linear_forward(&a, &b).map(drop)),
        ("silu' shape", g.silu_backward(&a, &b).map(drop)),
        ("mul shape", g.mul_forward(&a, &b).map(drop)),
        ("add shape", g.residual_add_forward(&a, &v).map(drop)),
        (
            "rms weight",
            g.rms_norm_forward(&a, &v, RMS_NORM_EPS).map(drop),
        ),
        (
            "sdpa rank 3",
            g.causal_sdpa_forward(&q3, &q3, &q3, None)
                .map(|(y, _)| y)
                .map(drop),
        ),
        (
            "sdpa kv shape",
            g.causal_sdpa_forward(&q, &q3, &q3, None)
                .map(|(y, _)| y)
                .map(drop),
        ),
        ("embed f32 ids", g.embedding_forward(&a, &a).map(drop)),
        (
            "embed f32 table dtype",
            g.embedding_forward(&ids, &ids).map(drop),
        ),
        (
            "ce targets",
            g.cross_entropy_mean_forward(&a, &ids, None).map(drop),
        ),
        (
            "vr lambda",
            g.value_residual_blend_forward(&v, &v, &v).map(drop),
        ),
        ("rope odd", g.rope_half_split_forward(&v, &v, &v).map(drop)),
        ("clip empty", g.clip_grad_norm(&mut [], 1.0).map(drop)),
    ];
    for (name, r) in results {
        match r {
            Err(
                OjasError::Shape { .. } | OjasError::Dtype { .. } | OjasError::OutOfRange { .. },
            ) => {}
            other => panic!("{name}: expected a shape/dtype error, got {other:?}"),
        }
    }
    let mut p = up(&host(1905, &[4]));
    let mut m = up(&host(1906, &[4]));
    // Muon is implemented (tests/muon.rs); a rank-1 parameter is refused.
    assert!(matches!(
        g.muon_ns5_step(&mut p, &v, &mut m, MuonNs5Config::nanolab_default()),
        Err(OjasError::Shape { .. })
    ));
}

#[test]
fn concurrent_callers_get_their_own_results() {
    let g = &fresh();
    let c = cpu();
    let inputs: Vec<(Tensor, Tensor)> = (0..6)
        .map(|i| (host(2000 + i, &[65, 33]), host(2100 + i, &[17, 33])))
        .collect();
    let wants: Vec<Tensor> = inputs
        .iter()
        .map(|(x, w)| c.linear_forward(x, w).unwrap())
        .collect();
    std::thread::scope(|s| {
        let handles: Vec<_> = inputs
            .iter()
            .map(|(x, w)| {
                s.spawn(move || {
                    let mut last = Vec::new();
                    for _ in 0..20 {
                        let y = g
                            .linear_forward(&g.upload(x).unwrap(), &g.upload(w).unwrap())
                            .unwrap();
                        last = g.download(&y).unwrap().to_f32_vec().unwrap();
                    }
                    last
                })
            })
            .collect();
        for (h, want) in handles.into_iter().zip(&wants) {
            close_vec(
                "concurrent linear",
                &h.join().unwrap(),
                &want.to_f32_vec().unwrap(),
            );
        }
    });
}
