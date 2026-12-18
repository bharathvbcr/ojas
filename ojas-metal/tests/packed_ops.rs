//! Packed (`cu_seqlens: Some(...)`) forward, backward, and cross-document isolation
//! parity tests on `MetalBackend` against `CpuBackend` (`Numerics::Exact`) across
//! attention, GDN, and causal conv1d ops.
//!
//! Modeled on `ojas-wgpu/tests/packed_ops.rs`.

#![cfg(target_os = "macos")]

mod common;

use common::*;
use ojas_core::backend_contract::METAL_GDN_KEY_DIM;
use ojas_core::{AttentionOpts, BackendCore, BackendModule, GdnInputs, Tensor};
use ojas_test_support::close::assert_normwise;

const ATTN_BOUND: f64 = 1.0e-4;
const GDN_BOUND: f64 = 2.0e-4;
const CONV_BOUND: f64 = 1.0e-5;

fn spread(seed: u64, n: usize, scale: f32, shift: f32) -> Vec<f32> {
    values(n, seed, scale)
        .into_iter()
        .map(|v| v + shift)
        .collect()
}

fn check(what: &str, got: &Tensor, want: &Tensor, bound: f64) {
    assert_eq!(got.shape(), want.shape(), "{what}: shape");
    let got_v = down(got);
    let want_v = down(want);
    if want_v.iter().all(|&v| v == 0.0) {
        assert!(
            got_v.iter().all(|&v| v == 0.0),
            "{what}: expected all zeros, got non-zero"
        );
    } else {
        assert_normwise(what, &got_v, &want_v, bound);
    }
}

#[test]
fn packed_attention_matches_cpu_multi_segment_gqa_and_window() {
    let cpu = cpu();
    let m = metal();
    let cu: [u32; 5] = [0, 3, 4, 11, 16];
    let (b, h, hkv, t, d) = (1, 4, 2, 16, 16);

    let q_h = rand(&[b, h, t, d], 101, 0.5);
    let k_h = rand(&[b, hkv, t, d], 102, 0.5);
    let v_h = rand(&[b, hkv, t, d], 103, 0.5);
    let do_h = rand(&[b, h, t, d], 104, 0.5);

    let q_m = up(&m, &q_h);
    let k_m = up(&m, &k_h);
    let v_m = up(&m, &v_h);
    let do_m = up(&m, &do_h);

    for window in [None, Some(3)] {
        let opts = AttentionOpts {
            causal: true,
            window,
            cu_seqlens: Some(&cu),
            ..AttentionOpts::default()
        };

        let out_c = cpu.attention_forward(&q_h, &k_h, &v_h, opts).unwrap();
        let out_m = m.attention_forward(&q_m, &k_m, &v_m, opts).unwrap();
        check(
            &format!("attn fwd w={window:?}"),
            &out_m,
            &out_c,
            ATTN_BOUND,
        );

        let (out_sc, lse_c) = cpu
            .attention_forward_saving(&q_h, &k_h, &v_h, opts)
            .unwrap();
        let (out_sm, lse_m) = m.attention_forward_saving(&q_m, &k_m, &v_m, opts).unwrap();
        check(
            &format!("attn fwd_saving o w={window:?}"),
            &out_sm,
            &out_sc,
            ATTN_BOUND,
        );
        check(
            &format!("attn fwd_saving lse w={window:?}"),
            &lse_m,
            &lse_c,
            ATTN_BOUND,
        );

        let grad_c = cpu
            .attention_backward(&q_h, &k_h, &v_h, &out_sc, &lse_c, &do_h, opts, false)
            .unwrap();
        let grad_m = m
            .attention_backward(&q_m, &k_m, &v_m, &out_sm, &lse_m, &do_m, opts, false)
            .unwrap();
        check(
            &format!("attn bwd dq w={window:?}"),
            &grad_m.q,
            &grad_c.q,
            ATTN_BOUND,
        );
        check(
            &format!("attn bwd dk w={window:?}"),
            &grad_m.k,
            &grad_c.k,
            ATTN_BOUND,
        );
        check(
            &format!("attn bwd dv w={window:?}"),
            &grad_m.v,
            &grad_c.v,
            ATTN_BOUND,
        );
        assert!(grad_m.bias.is_none());
    }
}

#[test]
fn packed_attention_cross_document_isolation() {
    let m = metal();
    let cu: [u32; 3] = [0, 5, 12];
    let (b, h, hkv, t, d) = (1, 4, 2, 12, 16);
    let doc0_len = cu[1] as usize;

    let q_a = rand(&[b, h, t, d], 111, 0.5);
    let k_a = rand(&[b, hkv, t, d], 112, 0.5);
    let v_a = rand(&[b, hkv, t, d], 113, 0.5);
    let do_a = rand(&[b, h, t, d], 114, 0.5);

    // Mutate only document 1 (tokens [doc0_len..t]) across Q, K, V, and dO.
    let mutate_doc1 = |src: &Tensor, heads: usize, delta: f32| -> Tensor {
        let mut buf = down(src);
        for head in 0..heads {
            for pos in doc0_len..t {
                for col in 0..d {
                    let idx = ((head * t) + pos) * d + col;
                    buf[idx] += delta;
                }
            }
        }
        host(&buf, &[b, heads, t, d])
    };
    let q_b = mutate_doc1(&q_a, h, 0.75);
    let k_b = mutate_doc1(&k_a, hkv, -0.6);
    let v_b = mutate_doc1(&v_a, hkv, 0.9);
    let do_b = mutate_doc1(&do_a, h, -0.4);

    let opts = AttentionOpts {
        causal: true,
        cu_seqlens: Some(&cu),
        ..AttentionOpts::default()
    };

    let run = |q: &Tensor, k: &Tensor, v: &Tensor, d_out: &Tensor| {
        let qm = up(&m, q);
        let km = up(&m, k);
        let vm = up(&m, v);
        let dom = up(&m, d_out);
        let (out, lse) = m.attention_forward_saving(&qm, &km, &vm, opts).unwrap();
        let grad = m
            .attention_backward(&qm, &km, &vm, &out, &lse, &dom, opts, false)
            .unwrap();
        (down(&out), down(&grad.q), down(&grad.k), down(&grad.v))
    };

    let (out_a, dq_a, dk_a, dv_a) = run(&q_a, &k_a, &v_a, &do_a);
    let (out_b, dq_b, dk_b, dv_b) = run(&q_b, &k_b, &v_b, &do_b);

    let assert_doc0_unchanged = |what: &str, a: &[f32], b_vec: &[f32], heads: usize| {
        for head in 0..heads {
            for pos in 0..doc0_len {
                for col in 0..d {
                    let idx = ((head * t) + pos) * d + col;
                    assert_eq!(
                        a[idx].to_bits(),
                        b_vec[idx].to_bits(),
                        "{what}: doc 0 leaked from doc 1 at head={head} pos={pos} col={col}"
                    );
                }
            }
        }
    };
    assert_doc0_unchanged("attn out", &out_a, &out_b, h);
    assert_doc0_unchanged("attn dq", &dq_a, &dq_b, h);
    assert_doc0_unchanged("attn dk", &dk_a, &dk_b, hkv);
    assert_doc0_unchanged("attn dv", &dv_a, &dv_b, hkv);
}

#[test]
fn packed_gdn_matches_cpu_and_isolates_documents() {
    let cpu = cpu();
    let m = metal();
    let cu: [u32; 4] = [0, 3, 7, 11];
    let t = *cu.last().unwrap() as usize;
    let segs = cu.len() - 1;
    let (h, dk, dv) = (2, METAL_GDN_KEY_DIM, 16);

    let q_h = rand(&[1, t, h, dk], 201, 0.4);
    let k_h = rand(&[1, t, h, dk], 202, 0.4);
    let v_h = rand(&[1, t, h, dv], 203, 0.4);
    let g_h = host(&spread(204, t * h, 0.15, -0.3), &[1, t, h]);
    let beta_h = host(&spread(205, t * h, 0.2, 0.5), &[1, t, h]);
    let s0_h = rand(&[segs, h, dk, dv], 206, 0.5);
    let do_h = rand(&[1, t, h, dv], 207, 0.4);
    let dfin_h = rand(&[segs, h, dk, dv], 208, 0.2);

    let q_m = up(&m, &q_h);
    let k_m = up(&m, &k_h);
    let v_m = up(&m, &v_h);
    let g_m = up(&m, &g_h);
    let beta_m = up(&m, &beta_h);
    let s0_m = up(&m, &s0_h);
    let do_m = up(&m, &do_h);
    let dfin_m = up(&m, &dfin_h);

    for (with_s0, with_dfin) in [(false, false), (true, true)] {
        let inp_c = GdnInputs {
            q: &q_h,
            k: &k_h,
            v: &v_h,
            g: &g_h,
            beta: &beta_h,
            initial_state: with_s0.then_some(&s0_h),
            cu_seqlens: Some(&cu),
        };
        let fwd_c = cpu.chunked_gdn_forward(inp_c).unwrap();
        let bwd_c = cpu
            .chunked_gdn_backward(
                inp_c,
                &fwd_c.checkpoints,
                &do_h,
                with_dfin.then_some(&dfin_h),
            )
            .unwrap();

        let inp_m = GdnInputs {
            q: &q_m,
            k: &k_m,
            v: &v_m,
            g: &g_m,
            beta: &beta_m,
            initial_state: with_s0.then_some(&s0_m),
            cu_seqlens: Some(&cu),
        };
        let fwd_m = m.chunked_gdn_forward(inp_m).unwrap();
        check("gdn output", &fwd_m.output, &fwd_c.output, GDN_BOUND);
        check(
            "gdn final_state",
            &fwd_m.final_state,
            &fwd_c.final_state,
            GDN_BOUND,
        );
        let bwd_m = m
            .chunked_gdn_backward(
                inp_m,
                &fwd_m.checkpoints,
                &do_m,
                with_dfin.then_some(&dfin_m),
            )
            .unwrap();
        check("gdn dq", &bwd_m.q, &bwd_c.q, GDN_BOUND);
        check("gdn dk", &bwd_m.k, &bwd_c.k, GDN_BOUND);
        check("gdn dv", &bwd_m.v, &bwd_c.v, GDN_BOUND);
        check("gdn dg", &bwd_m.g, &bwd_c.g, GDN_BOUND);
        check("gdn dbeta", &bwd_m.beta, &bwd_c.beta, GDN_BOUND);
        if with_s0 {
            check(
                "gdn ds0",
                bwd_m.initial_state.as_ref().unwrap(),
                bwd_c.initial_state.as_ref().unwrap(),
                GDN_BOUND,
            );
        }
    }

    // Cross-document isolation: mutate segment 1 (tokens [3..7]) in v and dO.
    let seg0_elems = (cu[1] as usize) * h * dv;
    let mut v_mut = down(&v_h);
    let mut do_mut = down(&do_h);
    for idx in seg0_elems..((cu[2] as usize) * h * dv) {
        v_mut[idx] += 0.8;
        do_mut[idx] -= 0.5;
    }
    let v_m2 = up(&m, &host(&v_mut, &[1, t, h, dv]));
    let do_m2 = up(&m, &host(&do_mut, &[1, t, h, dv]));

    let inp_a = GdnInputs {
        q: &q_m,
        k: &k_m,
        v: &v_m,
        g: &g_m,
        beta: &beta_m,
        initial_state: None,
        cu_seqlens: Some(&cu),
    };
    let fwd_a = m.chunked_gdn_forward(inp_a).unwrap();
    let bwd_a = m
        .chunked_gdn_backward(inp_a, &fwd_a.checkpoints, &do_m, None)
        .unwrap();

    let inp_b = GdnInputs { v: &v_m2, ..inp_a };
    let fwd_b = m.chunked_gdn_forward(inp_b).unwrap();
    let bwd_b = m
        .chunked_gdn_backward(inp_b, &fwd_b.checkpoints, &do_m2, None)
        .unwrap();

    let out_a = down(&fwd_a.output);
    let out_b = down(&fwd_b.output);
    let dv_a = down(&bwd_a.v);
    let dv_b = down(&bwd_b.v);
    for i in 0..seg0_elems {
        assert_eq!(out_a[i].to_bits(), out_b[i].to_bits(), "gdn out seg0[{i}]");
        assert_eq!(dv_a[i].to_bits(), dv_b[i].to_bits(), "gdn dv seg0[{i}]");
    }
}

#[test]
fn packed_conv1d_matches_cpu_and_isolates_documents() {
    let cpu = cpu();
    let m = metal();
    let cu: [u32; 5] = [0, 1, 3, 10, 17];
    let (t, c) = (17, 12);

    let x_h = rand(&[1, t, c], 301, 0.7);
    let gy_h = rand(&[1, t, c], 302, 0.7);
    let x_m = up(&m, &x_h);
    let gy_m = up(&m, &gy_h);

    for kw in [2, 4, 7] {
        let w_h = rand(&[c, kw], 310 + kw as u64, 0.5);
        let w_m = up(&m, &w_h);

        let y_c = cpu
            .causal_conv1d_silu_packed_forward(&x_h, &w_h, &cu)
            .unwrap();
        let y_m = m
            .causal_conv1d_silu_packed_forward(&x_m, &w_m, &cu)
            .unwrap();
        check(&format!("conv1d_packed fwd k={kw}"), &y_m, &y_c, CONV_BOUND);

        let (dx_c, dw_c) = cpu
            .causal_conv1d_silu_packed_backward(&x_h, &w_h, &cu, &gy_h)
            .unwrap();
        let (dx_m, dw_m) = m
            .causal_conv1d_silu_packed_backward(&x_m, &w_m, &cu, &gy_m)
            .unwrap();
        check(
            &format!("conv1d_packed bwd dx k={kw}"),
            &dx_m,
            &dx_c,
            CONV_BOUND,
        );
        check(
            &format!("conv1d_packed bwd dw k={kw}"),
            &dw_m,
            &dw_c,
            CONV_BOUND,
        );
    }

    // Cross-document isolation: mutate segment 2 (tokens [3..10]) and verify segments 0..2 are identical.
    let w_m = up(&m, &rand(&[c, 4], 399, 0.5));
    let mut x_mut = down(&x_h);
    let mut gy_mut = down(&gy_h);
    for idx in (3 * c)..(10 * c) {
        x_mut[idx] += 1.25;
        gy_mut[idx] -= 0.75;
    }
    let x_m2 = up(&m, &host(&x_mut, &[1, t, c]));
    let gy_m2 = up(&m, &host(&gy_mut, &[1, t, c]));

    let y_a = down(
        &m.causal_conv1d_silu_packed_forward(&x_m, &w_m, &cu)
            .unwrap(),
    );
    let y_b = down(
        &m.causal_conv1d_silu_packed_forward(&x_m2, &w_m, &cu)
            .unwrap(),
    );
    let (dx_a, _) = m
        .causal_conv1d_silu_packed_backward(&x_m, &w_m, &cu, &gy_m)
        .unwrap();
    let (dx_b, _) = m
        .causal_conv1d_silu_packed_backward(&x_m2, &w_m, &cu, &gy_m2)
        .unwrap();
    let dx_a = down(&dx_a);
    let dx_b = down(&dx_b);
    for i in 0..(3 * c) {
        assert_eq!(y_a[i].to_bits(), y_b[i].to_bits(), "conv1d y seg0..2[{i}]");
        assert_eq!(
            dx_a[i].to_bits(),
            dx_b[i].to_bits(),
            "conv1d dx seg0..2[{i}]"
        );
    }
}
