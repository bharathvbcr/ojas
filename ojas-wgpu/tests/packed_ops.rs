//! Native packed (`cu_seqlens`) parity tests on `WgpuBackend` against `CpuBackend`
//! across all seven packed ops: `attention_forward`, `attention_forward_saving`,
//! `attention_backward`, `chunked_gdn_forward`, `chunked_gdn_backward`,
//! `causal_conv1d_silu_packed_forward`, and `causal_conv1d_silu_packed_backward`.

mod common;

use common::*;
use ojas_core::{AttentionOpts, BackendCore, BackendModule, GdnInputs, OjasError, Tensor};
use ojas_test_support::close::assert_normwise;
use ojas_wgpu::{GdnWgpuKernel, WgpuBackend};

const ATTN_BOUND: f64 = 1.0e-4;
const GDN_BOUND: f64 = 2.0e-4;
const CONV_BOUND: f64 = 1.0e-5;

struct GdnPackedCase<'a> {
    name: &'a str,
    cu: &'a [u32],
    h: usize,
    dk: usize,
    dv: usize,
    with_dfin: bool,
    g_shift: f32,
}

fn ht(v: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_f32(v, shape, host_budget()).unwrap()
}

fn spread(seed: u64, n: usize, scale: f32, shift: f32) -> Vec<f32> {
    data(seed, n).iter().map(|v| v * scale + shift).collect()
}

fn rnd(shape: &[usize], seed: u64, scale: f32) -> Tensor {
    ht(&spread(seed, shape.iter().product(), scale, 0.0), shape)
}

fn dl(g: &WgpuBackend, t: &Tensor) -> Vec<f32> {
    g.download(t).unwrap().to_f32_vec().unwrap()
}

fn vals(t: &Tensor) -> Vec<f32> {
    t.to_f32_vec().unwrap()
}

fn check(what: &str, got: &[f32], want: &Tensor, bound: f64) {
    let want = vals(want);
    assert_eq!(got.len(), want.len(), "{what}: length");
    if want.iter().all(|&v| v == 0.0) {
        assert!(
            got.iter().all(|&v| v == 0.0),
            "{what}: expected all zeros, got non-zero"
        );
    } else {
        assert_normwise(what, got, &want, bound);
    }
}

#[test]
fn packed_attention_matches_cpu_multi_segment_gqa_and_window() {
    let cpu = cpu();
    let g = gpu();
    let cu: [u32; 5] = [0, 3, 4, 11, 16];
    let (b, h, hkv, t, d) = (1, 4, 2, 16, 16);

    let q_h = rnd(&[b, h, t, d], 101, 0.5);
    let k_h = rnd(&[b, hkv, t, d], 102, 0.5);
    let v_h = rnd(&[b, hkv, t, d], 103, 0.5);
    let do_h = rnd(&[b, h, t, d], 104, 0.5);

    let q_g = g.upload(&q_h).unwrap();
    let k_g = g.upload(&k_h).unwrap();
    let v_g = g.upload(&v_h).unwrap();
    let do_g = g.upload(&do_h).unwrap();

    for window in [None, Some(3)] {
        let opts = AttentionOpts {
            causal: true,
            window,
            cu_seqlens: Some(&cu),
            ..AttentionOpts::default()
        };

        let out_c = cpu.attention_forward(&q_h, &k_h, &v_h, opts).unwrap();
        let out_g = g.attention_forward(&q_g, &k_g, &v_g, opts).unwrap();
        check(
            &format!("attn fwd w={window:?}"),
            &dl(g, &out_g),
            &out_c,
            ATTN_BOUND,
        );

        let (out_sc, lse_c) = cpu
            .attention_forward_saving(&q_h, &k_h, &v_h, opts)
            .unwrap();
        let (out_sg, lse_g) = g.attention_forward_saving(&q_g, &k_g, &v_g, opts).unwrap();
        check(
            &format!("attn fwd_saving o w={window:?}"),
            &dl(g, &out_sg),
            &out_sc,
            ATTN_BOUND,
        );
        check(
            &format!("attn fwd_saving lse w={window:?}"),
            &dl(g, &lse_g),
            &lse_c,
            ATTN_BOUND,
        );

        let grad_c = cpu
            .attention_backward(&q_h, &k_h, &v_h, &out_sc, &lse_c, &do_h, opts, false)
            .unwrap();
        let grad_g = g
            .attention_backward(&q_g, &k_g, &v_g, &out_sg, &lse_g, &do_g, opts, false)
            .unwrap();
        check(
            &format!("attn bwd dq w={window:?}"),
            &dl(g, &grad_g.q),
            &grad_c.q,
            ATTN_BOUND,
        );
        check(
            &format!("attn bwd dk w={window:?}"),
            &dl(g, &grad_g.k),
            &grad_c.k,
            ATTN_BOUND,
        );
        check(
            &format!("attn bwd dv w={window:?}"),
            &dl(g, &grad_g.v),
            &grad_c.v,
            ATTN_BOUND,
        );
        assert!(grad_g.bias.is_none());
    }
}

#[test]
fn packed_gdn_handles_more_checkpoints_than_dense_and_multi_chunk_segments() {
    let cpu = cpu();
    let g = gpu();

    // Case 1: 3 short segments -> checkpoints = 3 > ceil(11 / 64) = 1 (previously underflowed usize).
    // Case 2: multi-chunk segments crossing 64-token boundaries.
    let cases = [
        GdnPackedCase {
            name: "short_many_ckpts_no_dfin",
            cu: &[0, 3, 7, 11],
            h: 2,
            dk: 16,
            dv: 16,
            with_dfin: false,
            g_shift: -0.3,
        },
        GdnPackedCase {
            name: "short_many_ckpts_with_dfin",
            cu: &[0, 3, 7, 11],
            h: 2,
            dk: 16,
            dv: 16,
            with_dfin: true,
            g_shift: -0.3,
        },
        GdnPackedCase {
            name: "multi_chunk_uneven",
            cu: &[0, 70, 75, 145],
            h: 2,
            dk: 16,
            dv: 16,
            with_dfin: true,
            g_shift: -0.25,
        },
        GdnPackedCase {
            name: "pos_g_fallback_packed",
            cu: &[0, 4, 9],
            h: 2,
            dk: 16,
            dv: 16,
            with_dfin: true,
            g_shift: 0.2,
        },
    ];

    for case in &cases {
        let t = *case.cu.last().unwrap() as usize;
        let segs = case.cu.len() - 1;
        let q_h = rnd(&[1, t, case.h, case.dk], 201, 0.4);
        let k_h = rnd(&[1, t, case.h, case.dk], 202, 0.4);
        let v_h = rnd(&[1, t, case.h, case.dv], 203, 0.4);
        let g_h = ht(
            &spread(204, t * case.h, 0.15, case.g_shift),
            &[1, t, case.h],
        );
        let beta_h = ht(&spread(205, t * case.h, 0.2, 0.5), &[1, t, case.h]);
        let do_h = rnd(&[1, t, case.h, case.dv], 206, 0.4);
        let dfin_h = case
            .with_dfin
            .then(|| rnd(&[segs, case.h, case.dk, case.dv], 207, 0.2));

        let q_g = g.upload(&q_h).unwrap();
        let k_g = g.upload(&k_h).unwrap();
        let v_g = g.upload(&v_h).unwrap();
        let g_g = g.upload(&g_h).unwrap();
        let beta_g = g.upload(&beta_h).unwrap();
        let do_g = g.upload(&do_h).unwrap();
        let dfin_g = dfin_h.as_ref().map(|x| g.upload(x).unwrap());

        let inp_c = GdnInputs {
            q: &q_h,
            k: &k_h,
            v: &v_h,
            g: &g_h,
            beta: &beta_h,
            initial_state: None,
            cu_seqlens: Some(case.cu),
        };
        let fwd_c = cpu.chunked_gdn_forward(inp_c).unwrap();
        let bwd_c = cpu
            .chunked_gdn_backward(inp_c, &fwd_c.checkpoints, &do_h, dfin_h.as_ref())
            .unwrap();

        let inp_g = GdnInputs {
            q: &q_g,
            k: &k_g,
            v: &v_g,
            g: &g_g,
            beta: &beta_g,
            initial_state: None,
            cu_seqlens: Some(case.cu),
        };
        for kernel in [GdnWgpuKernel::Sequential, GdnWgpuKernel::Chunked] {
            let tag = format!("{}/{kernel:?}", case.name);
            let fwd_g = g.chunked_gdn_forward_with(kernel, inp_g).unwrap();
            check(
                &format!("{tag} output"),
                &dl(g, &fwd_g.output),
                &fwd_c.output,
                GDN_BOUND,
            );
            check(
                &format!("{tag} final_state"),
                &dl(g, &fwd_g.final_state),
                &fwd_c.final_state,
                GDN_BOUND,
            );
            check(
                &format!("{tag} checkpoints"),
                &dl(g, &fwd_g.checkpoints),
                &fwd_c.checkpoints,
                GDN_BOUND,
            );

            let bwd_g = g
                .chunked_gdn_backward_with(
                    kernel,
                    inp_g,
                    &fwd_g.checkpoints,
                    &do_g,
                    dfin_g.as_ref(),
                )
                .unwrap();
            check(&format!("{tag} dq"), &dl(g, &bwd_g.q), &bwd_c.q, GDN_BOUND);
            check(&format!("{tag} dk"), &dl(g, &bwd_g.k), &bwd_c.k, GDN_BOUND);
            check(&format!("{tag} dv"), &dl(g, &bwd_g.v), &bwd_c.v, GDN_BOUND);
            check(&format!("{tag} dg"), &dl(g, &bwd_g.g), &bwd_c.g, GDN_BOUND);
            check(
                &format!("{tag} dbeta"),
                &dl(g, &bwd_g.beta),
                &bwd_c.beta,
                GDN_BOUND,
            );
            assert!(bwd_g.initial_state.is_none());
        }
    }
}

#[test]
fn packed_gdn_with_initial_state_matches_cpu_across_segments() {
    let cpu = cpu();
    let g = gpu();

    let cases = [
        GdnPackedCase {
            name: "short_many_ckpts_s0_no_dfin",
            cu: &[0, 3, 7, 11],
            h: 2,
            dk: 16,
            dv: 16,
            with_dfin: false,
            g_shift: -0.3,
        },
        GdnPackedCase {
            name: "short_many_ckpts_s0_with_dfin",
            cu: &[0, 3, 7, 11],
            h: 2,
            dk: 16,
            dv: 16,
            with_dfin: true,
            g_shift: -0.3,
        },
        GdnPackedCase {
            name: "multi_chunk_uneven_s0",
            cu: &[0, 70, 75, 145],
            h: 2,
            dk: 16,
            dv: 16,
            with_dfin: true,
            g_shift: -0.25,
        },
        GdnPackedCase {
            name: "pos_g_fallback_packed_s0",
            cu: &[0, 4, 9],
            h: 2,
            dk: 16,
            dv: 16,
            with_dfin: true,
            g_shift: 0.2,
        },
    ];

    for case in &cases {
        let t = *case.cu.last().unwrap() as usize;
        let segs = case.cu.len() - 1;
        let q_h = rnd(&[1, t, case.h, case.dk], 401, 0.4);
        let k_h = rnd(&[1, t, case.h, case.dk], 402, 0.4);
        let v_h = rnd(&[1, t, case.h, case.dv], 403, 0.4);
        let g_h = ht(
            &spread(404, t * case.h, 0.15, case.g_shift),
            &[1, t, case.h],
        );
        let beta_h = ht(&spread(405, t * case.h, 0.2, 0.5), &[1, t, case.h]);
        let s0_h = rnd(&[segs, case.h, case.dk, case.dv], 406, 0.5);
        let do_h = rnd(&[1, t, case.h, case.dv], 407, 0.4);
        let dfin_h = case
            .with_dfin
            .then(|| rnd(&[segs, case.h, case.dk, case.dv], 408, 0.2));

        let q_g = g.upload(&q_h).unwrap();
        let k_g = g.upload(&k_h).unwrap();
        let v_g = g.upload(&v_h).unwrap();
        let g_g = g.upload(&g_h).unwrap();
        let beta_g = g.upload(&beta_h).unwrap();
        let s0_g = g.upload(&s0_h).unwrap();
        let do_g = g.upload(&do_h).unwrap();
        let dfin_g = dfin_h.as_ref().map(|x| g.upload(x).unwrap());

        let inp_c = GdnInputs {
            q: &q_h,
            k: &k_h,
            v: &v_h,
            g: &g_h,
            beta: &beta_h,
            initial_state: Some(&s0_h),
            cu_seqlens: Some(case.cu),
        };
        let fwd_c = cpu.chunked_gdn_forward(inp_c).unwrap();
        let bwd_c = cpu
            .chunked_gdn_backward(inp_c, &fwd_c.checkpoints, &do_h, dfin_h.as_ref())
            .unwrap();

        let inp_g = GdnInputs {
            q: &q_g,
            k: &k_g,
            v: &v_g,
            g: &g_g,
            beta: &beta_g,
            initial_state: Some(&s0_g),
            cu_seqlens: Some(case.cu),
        };
        for kernel in [GdnWgpuKernel::Sequential, GdnWgpuKernel::Chunked] {
            let tag = format!("{}/{kernel:?}", case.name);
            let fwd_g = g.chunked_gdn_forward_with(kernel, inp_g).unwrap();
            check(
                &format!("{tag} output"),
                &dl(g, &fwd_g.output),
                &fwd_c.output,
                GDN_BOUND,
            );
            check(
                &format!("{tag} final_state"),
                &dl(g, &fwd_g.final_state),
                &fwd_c.final_state,
                GDN_BOUND,
            );
            check(
                &format!("{tag} checkpoints"),
                &dl(g, &fwd_g.checkpoints),
                &fwd_c.checkpoints,
                GDN_BOUND,
            );

            let bwd_g = g
                .chunked_gdn_backward_with(
                    kernel,
                    inp_g,
                    &fwd_g.checkpoints,
                    &do_g,
                    dfin_g.as_ref(),
                )
                .unwrap();
            check(&format!("{tag} dq"), &dl(g, &bwd_g.q), &bwd_c.q, GDN_BOUND);
            check(&format!("{tag} dk"), &dl(g, &bwd_g.k), &bwd_c.k, GDN_BOUND);
            check(&format!("{tag} dv"), &dl(g, &bwd_g.v), &bwd_c.v, GDN_BOUND);
            check(&format!("{tag} dg"), &dl(g, &bwd_g.g), &bwd_c.g, GDN_BOUND);
            check(
                &format!("{tag} dbeta"),
                &dl(g, &bwd_g.beta),
                &bwd_c.beta,
                GDN_BOUND,
            );
            let ds0_g = bwd_g
                .initial_state
                .as_ref()
                .expect("grad_initial_state must be Some when initial_state is Some");
            let ds0_c = bwd_c
                .initial_state
                .as_ref()
                .expect("CPU grad_initial_state must be Some");
            check(&format!("{tag} ds0"), &dl(g, ds0_g), ds0_c, GDN_BOUND);
        }
    }
}

#[test]
fn packed_gdn_rejects_non_finite_initial_state_in_later_segment() {
    let cu: [u32; 4] = [0, 3, 7, 11];
    let t = *cu.last().unwrap() as usize;
    let segs = cu.len() - 1;
    let (h, dk, dv) = (2, 16, 16);
    let seg_elems = h * dk * dv;

    let q_h = rnd(&[1, t, h, dk], 501, 0.4);
    let k_h = rnd(&[1, t, h, dk], 502, 0.4);
    let v_h = rnd(&[1, t, h, dv], 503, 0.4);
    let g_h = ht(&spread(504, t * h, 0.15, -0.3), &[1, t, h]);
    let beta_h = ht(&spread(505, t * h, 0.2, 0.5), &[1, t, h]);
    let clean_s0_h = rnd(&[segs, h, dk, dv], 506, 0.5);
    let do_h = rnd(&[1, t, h, dv], 507, 0.4);

    for (bad_label, bad_val) in [("nan", f32::NAN), ("inf", f32::INFINITY)] {
        let mut bad_s0 = vals(&clean_s0_h);
        // Place the non-finite value in segment 1 (beyond segment 0).
        bad_s0[seg_elems + 3] = bad_val;
        let bad_s0_h = ht(&bad_s0, &[segs, h, dk, dv]);

        for kernel in [GdnWgpuKernel::Sequential, GdnWgpuKernel::Chunked] {
            // Forward must fault on non-finite initial_state in segment 1.
            {
                let g = fresh();
                g.sync().unwrap();
                let q_g = g.upload(&q_h).unwrap();
                let k_g = g.upload(&k_h).unwrap();
                let v_g = g.upload(&v_h).unwrap();
                let g_g = g.upload(&g_h).unwrap();
                let beta_g = g.upload(&beta_h).unwrap();
                let s0_g = g.upload(&bad_s0_h).unwrap();
                let inp = GdnInputs {
                    q: &q_g,
                    k: &k_g,
                    v: &v_g,
                    g: &g_g,
                    beta: &beta_g,
                    initial_state: Some(&s0_g),
                    cu_seqlens: Some(&cu),
                };
                let kept = g.chunked_gdn_forward_with(kernel, inp).unwrap();
                match g.sync() {
                    Err(OjasError::NonFinite { op }) => {
                        assert_eq!(op, "chunked_gdn_forward", "fwd {bad_label}/{kernel:?}");
                    }
                    other => panic!(
                        "fwd {bad_label}/{kernel:?}: expected NonFinite(chunked_gdn_forward), got {other:?}"
                    ),
                }
                drop(kept);
            }

            // Backward must fault on non-finite initial_state in segment 1.
            {
                let g = fresh();
                g.sync().unwrap();
                let q_g = g.upload(&q_h).unwrap();
                let k_g = g.upload(&k_h).unwrap();
                let v_g = g.upload(&v_h).unwrap();
                let g_g = g.upload(&g_h).unwrap();
                let beta_g = g.upload(&beta_h).unwrap();
                let clean_s0_g = g.upload(&clean_s0_h).unwrap();
                let bad_s0_g = g.upload(&bad_s0_h).unwrap();
                let do_g = g.upload(&do_h).unwrap();
                let clean_inp = GdnInputs {
                    q: &q_g,
                    k: &k_g,
                    v: &v_g,
                    g: &g_g,
                    beta: &beta_g,
                    initial_state: Some(&clean_s0_g),
                    cu_seqlens: Some(&cu),
                };
                let fwd = g.chunked_gdn_forward_with(kernel, clean_inp).unwrap();
                g.sync().unwrap();
                let bad_inp = GdnInputs {
                    initial_state: Some(&bad_s0_g),
                    ..clean_inp
                };
                let kept = g
                    .chunked_gdn_backward_with(kernel, bad_inp, &fwd.checkpoints, &do_g, None)
                    .unwrap();
                match g.sync() {
                    Err(OjasError::NonFinite { op }) => {
                        assert_eq!(op, "chunked_gdn_backward", "bwd {bad_label}/{kernel:?}");
                    }
                    other => panic!(
                        "bwd {bad_label}/{kernel:?}: expected NonFinite(chunked_gdn_backward), got {other:?}"
                    ),
                }
                drop(kept);
            }
        }
    }
}

#[test]
fn packed_conv1d_matches_cpu_multi_segment() {
    let cpu = cpu();
    let g = gpu();
    let cu: [u32; 5] = [0, 1, 3, 10, 17];
    let (t, c) = (17, 12);

    let x_h = rnd(&[1, t, c], 301, 0.7);
    let gy_h = rnd(&[1, t, c], 302, 0.7);
    let x_g = g.upload(&x_h).unwrap();
    let gy_g = g.upload(&gy_h).unwrap();

    for kw in [2, 4, 7] {
        let w_h = rnd(&[c, kw], 310 + kw as u64, 0.5);
        let w_g = g.upload(&w_h).unwrap();

        let y_c = cpu
            .causal_conv1d_silu_packed_forward(&x_h, &w_h, &cu)
            .unwrap();
        let y_g = g
            .causal_conv1d_silu_packed_forward(&x_g, &w_g, &cu)
            .unwrap();
        check(
            &format!("conv1d_packed fwd k={kw}"),
            &dl(g, &y_g),
            &y_c,
            CONV_BOUND,
        );

        let (dx_c, dw_c) = cpu
            .causal_conv1d_silu_packed_backward(&x_h, &w_h, &cu, &gy_h)
            .unwrap();
        let (dx_g, dw_g) = g
            .causal_conv1d_silu_packed_backward(&x_g, &w_g, &cu, &gy_g)
            .unwrap();
        check(
            &format!("conv1d_packed bwd dx k={kw}"),
            &dl(g, &dx_g),
            &dx_c,
            CONV_BOUND,
        );
        check(
            &format!("conv1d_packed bwd dw k={kw}"),
            &dl(g, &dw_g),
            &dw_c,
            CONV_BOUND,
        );
    }
}
