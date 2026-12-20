//! The causal attention forward at head dim 512 (`ojas_attn_fwd_d512`, eight
//! simdgroups) and at 257 to 511, which pad onto it, against the CPU
//! reference; and the paths that stay at 256, which refuse and name it.
//!
//! The 512 kernel is observed through `MetalBackend::kernel_dispatches` (read
//! after `sync`, bf16 accumulation off): a forward at 512 or 320 dispatches it
//! exactly once, and no other width's. Only `causal_sdpa_forward` reaches it.
//! The backward, cached attention and general attention (`attention_forward`,
//! `attention_forward_saving`, `attention_backward`) stop at
//! `METAL_MAX_GENERAL_HEAD_DIM`; a non-causal 512 `attention_forward` runs on
//! tessl's `encoder_attn` (`attention_general.rs`), not on this kernel.
//!
//! ## The tolerance
//!
//! Metal and the CPU reference (`Numerics::Exact`: ascending-index f32
//! reductions) each compute `s_j = scale * sum_d q_d k_d` over the real head dim
//! `D`, `p = exp(s - m) / l` and `o = sum_j p_j v_j` over at most `T` keys, in f32
//! with unit roundoff `u = 2^-24`. With `gamma_n = n u / (1 - n u)`, one implementation
//! has:
//!
//! - a score error `|ds_j| <= gamma_D * scale * sum_d |q_d k_d|
//!   <= gamma_D * scale * |q_i|_2 |k_j|_2 = gamma_D * S` (Cauchy-Schwarz; `S` is
//!   measured below from the operands, not assumed);
//! - a relative error in each `p_j` of at most `2 max|ds| + 4u + gamma_T` (the
//!   shift by the row max and the normalisation each carry the score error,
//!   the exponential is within 2 ulp = 4u, the sum `l` is `gamma_T`);
//! - an output error of at most `max|v| * (that + gamma_T)`, since `sum_j p_j = 1`
//!   (the second `gamma_T` is the value sum).
//!
//! The two implementations are compared, so the allowed difference is twice one
//! implementation's bound. The log-sum-exp differs by at most
//! `2 (gamma_D S + gamma_T + 4u) + 8u |lse|`. Nothing here was fitted to a
//! passing run: change the shapes and the bound moves with them.

#![cfg(target_os = "macos")]

mod common;

use common::*;
use ojas_core::{AttentionOpts, BackendCore, BackendModule, OjasError};
use ojas_metal::MetalBackend;

const WIDE: &str = "ojas_attn_fwd_d512";
/// f32 unit roundoff, `2^-24`.
const U: f64 = 5.960_464_477_539_063e-8;

fn gamma(n: usize) -> f64 {
    let nu = n as f64 * U;
    nu / (1.0 - nu)
}

/// Largest 2-norm over `rows` rows of length `d`.
fn max_row_norm(x: &[f32], d: usize) -> f64 {
    x.chunks(d)
        .map(|r| r.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt())
        .fold(0.0, f64::max)
}

/// The derived bound on |Metal - CPU| of the output and of the log-sum-exp
/// (module docs), from the operands themselves.
fn bounds(q: &[f32], k: &[f32], v: &[f32], t: usize, d: usize) -> (f64, f64) {
    let scale = 1.0 / (d as f64).sqrt();
    let s = scale * max_row_norm(q, d) * max_row_norm(k, d);
    let v_max = v.iter().map(|&x| f64::from(x).abs()).fold(0.0, f64::max);
    let score = gamma(d) * s;
    let p_rel = 2.0 * score + 4.0 * U + gamma(t);
    let out = 2.0 * v_max * (p_rel + gamma(t));
    let lse = 2.0 * (score + gamma(t) + 4.0 * U);
    (out, lse)
}

struct Case {
    b: usize,
    h: usize,
    hkv: usize,
    t: usize,
    d: usize,
    window: Option<usize>,
}

fn run(m: &MetalBackend, c: &Case, seed: u64) {
    let tag = format!(
        "b{} h{}/{} t{} d{} window {:?}",
        c.b, c.h, c.hkv, c.t, c.d, c.window
    );
    let (qs, ks) = ([c.b, c.h, c.t, c.d], [c.b, c.hkv, c.t, c.d]);
    let (q, k, v) = (
        rand(&qs, seed, 1.0),
        rand(&ks, seed + 1, 1.0),
        rand(&ks, seed + 2, 1.0),
    );
    let (wy, wl) = ok(&tag, cpu().causal_sdpa_forward(&q, &k, &v, c.window));
    let (dq, dk, dv) = (up(m, &q), up(m, &k), up(m, &v));
    let before = m.kernel_dispatches(WIDE);
    let (y, l) = ok(&tag, m.causal_sdpa_forward(&dq, &dk, &dv, c.window));
    ok(&tag, m.sync());
    assert_eq!(
        m.kernel_dispatches(WIDE) - before,
        1,
        "{tag}: the 512 kernel did not run exactly once"
    );
    let (atol_o, atol_l) = bounds(&down(&q), &down(&k), &down(&v), c.t, c.d);
    let got_l = down(&l);
    let want_l = down(&wl);
    let lse_extra = want_l
        .iter()
        .map(|x| f64::from(x.abs()))
        .fold(0.0, f64::max)
        * 8.0
        * U;
    let gap = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| f64::from((x - y).abs()))
            .fold(0.0, f64::max)
    };
    // Run with `-- --nocapture` to read the real margin of every case.
    println!(
        "MAXERR {tag} y {:.3e} of bound {atol_o:.3e}; lse {:.3e} of bound {:.3e}",
        gap(&down(&y), &down(&wy)),
        gap(&got_l, &want_l),
        atol_l + lse_extra,
    );
    same_tensor(&format!("{tag} y"), &y, &wy, atol_o as f32, 0.0);
    close(
        &format!("{tag} lse"),
        &got_l,
        &want_l,
        (atol_l + lse_extra) as f32,
        0.0,
    );
}

#[test]
fn forward_at_512_and_padded_widths_matches_cpu() {
    let m = metal();
    assert!(!m.bf16_accumulation(), "the 512 f32 kernel is under test");
    let mut seed = 100;
    // 512 itself, 320 (pads to 512), 257 (the first width past 256), causal
    // alone and with a sliding window, grouped-query heads (4 over 2) and
    // plain, one token, a partial 32-row tile and four tiles.
    for d in [512usize, 320, 257] {
        for (b, h, hkv) in [(1usize, 4usize, 2usize), (2, 2, 2)] {
            for t in [1usize, 17, 128] {
                for window in [None, Some(5)] {
                    seed += 7;
                    run(
                        &m,
                        &Case {
                            b,
                            h,
                            hkv,
                            t,
                            d,
                            window,
                        },
                        seed,
                    );
                }
            }
        }
    }
}

/// A call at 512 touches no narrower kernel: the 256, 128, bf16 and scalar
/// general entries do not move across a 512 forward (before and after).
#[test]
fn the_512_forward_runs_no_other_width() {
    let m = metal();
    let others = [
        "ojas_attn_fwd_d256",
        "ojas_attn_fwd_d128",
        "ojas_attn_fwd_bf16",
        "ojas_attn_gen_fwd",
    ];
    let before: Vec<u64> = others.iter().map(|k| m.kernel_dispatches(k)).collect();
    let wide_before = m.kernel_dispatches(WIDE);
    let t = 17;
    let q = up(&m, &rand(&[1, 2, t, 512], 5, 1.0));
    ok("fwd", m.causal_sdpa_forward(&q, &q, &q, None));
    ok("sync", m.sync());
    assert_eq!(m.kernel_dispatches(WIDE) - wide_before, 1);
    for (k, b) in others.iter().zip(before) {
        assert_eq!(m.kernel_dispatches(k), b, "{k}");
    }
}

/// The recompute backward refuses a head dim past the backward's limit (512)
/// before it runs the forward: no kernel is dispatched, not the 512 forward either.
#[test]
fn recompute_backward_refuses_before_any_dispatch() {
    let m = metal();
    let x = up(&m, &rand(&[1, 2, 17, 513], 6, 1.0));
    ok("sync", m.sync());
    let (kernels, total) = (m.kernel_dispatches(WIDE), m.dispatches());
    unsupported(
        "recompute backward 513",
        m.causal_sdpa_backward_recompute(&x, &x, &x, &x, None),
        513,
        512,
    );
    ok("sync", m.sync());
    assert_eq!(m.kernel_dispatches(WIDE), kernels, "the 512 forward ran");
    assert_eq!(m.dispatches(), total, "something was dispatched");
}

/// Split-dK/dV 8-simdgroup causal and general attention backward at 512 and
/// padded widths (257, 320, 512) matches the CPU reference and dispatches the
/// split d512 backward kernels (`dq`, `dk`, `dv`) rather than the combined 256
/// kernel.
#[test]
fn backward_at_512_and_padded_widths_matches_cpu() {
    let m = metal();
    assert!(!m.bf16_accumulation());
    let mut seed = 500;
    for d in [512usize, 320, 257] {
        for (b, h, hkv) in [(1usize, 4usize, 2usize), (2, 2, 2)] {
            for t in [1usize, 17, 64] {
                for window in [None, Some(5)] {
                    seed += 11;
                    let tag = format!("bwd b{b} h{h}/{hkv} t{t} d{d} window {window:?}");
                    let (qs, ks) = ([b, h, t, d], [b, hkv, t, d]);
                    let (q, k, v, gy) = (
                        rand(&qs, seed, 0.5),
                        rand(&ks, seed + 1, 0.5),
                        rand(&ks, seed + 2, 0.5),
                        rand(&qs, seed + 3, 0.5),
                    );
                    let (wy, wl) = ok(&tag, cpu().causal_sdpa_forward(&q, &k, &v, window));
                    let (wdq, wdk, wdv) = ok(
                        &tag,
                        cpu().causal_sdpa_backward(&q, &k, &v, &wy, &wl, &gy, window),
                    );
                    let (dq_in, dk_in, dv_in, dgy) =
                        (up(&m, &q), up(&m, &k), up(&m, &v), up(&m, &gy));
                    let (y, l) = ok(&tag, m.causal_sdpa_forward(&dq_in, &dk_in, &dv_in, window));
                    let before_dq = m.kernel_dispatches("ojas_attn_bwd_dq_d512");
                    let before_dk = m.kernel_dispatches("ojas_attn_bwd_dk_d512");
                    let before_dv = m.kernel_dispatches("ojas_attn_bwd_dv_d512");
                    let (gdq, gdk, gdv) = ok(
                        &tag,
                        m.causal_sdpa_backward(&dq_in, &dk_in, &dv_in, &y, &l, &dgy, window),
                    );
                    ok(&tag, m.sync());
                    assert_eq!(
                        m.kernel_dispatches("ojas_attn_bwd_dq_d512") - before_dq,
                        1,
                        "{tag}: dq_d512 did not run once"
                    );
                    assert_eq!(
                        m.kernel_dispatches("ojas_attn_bwd_dk_d512") - before_dk,
                        1,
                        "{tag}: dk_d512 did not run once"
                    );
                    assert_eq!(
                        m.kernel_dispatches("ojas_attn_bwd_dv_d512") - before_dv,
                        1,
                        "{tag}: dv_d512 did not run once"
                    );
                    same_tensor(&format!("{tag} dq"), &gdq, &wdq, 2e-3, 1e-3);
                    same_tensor(&format!("{tag} dk"), &gdk, &wdk, 2e-3, 1e-3);
                    same_tensor(&format!("{tag} dv"), &gdv, &wdv, 2e-3, 1e-3);

                    // Also exercise recompute backward and general attention backward at 512.
                    if d == 512 && t == 17 && b == 1 {
                        let (rdq, rdk, rdv) = ok(
                            &tag,
                            m.causal_sdpa_backward_recompute(&dq_in, &dk_in, &dv_in, &dgy, window),
                        );
                        ok(&tag, m.sync());
                        same_tensor(&format!("{tag} recompute dq"), &rdq, &wdq, 2e-3, 1e-3);
                        same_tensor(&format!("{tag} recompute dk"), &rdk, &wdk, 2e-3, 1e-3);
                        same_tensor(&format!("{tag} recompute dv"), &rdv, &wdv, 2e-3, 1e-3);

                        let opts = AttentionOpts {
                            causal: true,
                            window,
                            ..Default::default()
                        };
                        let gen_before_dk = m.kernel_dispatches("ojas_attn_gen_bwd_dk_d512");
                        let gen_before_dv = m.kernel_dispatches("ojas_attn_gen_bwd_dv_d512");
                        let gen = ok(
                            &tag,
                            m.attention_backward(&dq_in, &dk_in, &dv_in, &y, &l, &dgy, opts, false),
                        );
                        ok(&tag, m.sync());
                        assert_eq!(
                            m.kernel_dispatches("ojas_attn_gen_bwd_dk_d512") - gen_before_dk,
                            1
                        );
                        assert_eq!(
                            m.kernel_dispatches("ojas_attn_gen_bwd_dv_d512") - gen_before_dv,
                            1
                        );
                        same_tensor(&format!("{tag} gen dq"), &gen.q, &wdq, 2e-3, 1e-3);
                        same_tensor(&format!("{tag} gen dk"), &gen.k, &wdk, 2e-3, 1e-3);
                        same_tensor(&format!("{tag} gen dv"), &gen.v, &wdv, 2e-3, 1e-3);
                    }
                }
            }
        }
    }
}

/// BF16 accumulation (`with_bf16_accumulation(true)`) still refuses attention
/// backward with `OjasError::Unsupported` at both <=256 and 512.
#[test]
fn bf16_accumulation_backward_is_still_refused() {
    let m_f32 = metal();
    let m_bf16_acc = metal().with_bf16_accumulation(true);
    for d in [64usize, 512] {
        let x = up(&m_f32, &rand(&[1, 1, 8, d], d as u64, 0.5));
        let (y, l) = ok("fwd", m_f32.causal_sdpa_forward(&x, &x, &x, None));
        let x2 = up(&m_bf16_acc, &rand(&[1, 1, 8, d], d as u64, 0.5));
        let y2 = up(&m_bf16_acc, &host(&down(&y), y.shape()));
        let l2 = up(&m_bf16_acc, &host(&down(&l), l.shape()));
        let err = m_bf16_acc
            .causal_sdpa_backward(&x2, &x2, &x2, &y2, &l2, &x2, None)
            .unwrap_err();
        assert!(
            matches!(err, OjasError::Unsupported { .. }),
            "d={d}: expected Unsupported, got {err:?}"
        );
    }
}

/// bf16 accumulation is built at every width but checked above none of 256:
/// a 257 to 512 forward under it is refused naming 256, and dispatches nothing.
#[test]
fn bf16_accumulation_above_256_is_refused() {
    let m = metal().with_bf16_accumulation(true);
    let before = (
        m.kernel_dispatches(WIDE),
        m.kernel_dispatches("ojas_attn_fwd_bf16"),
    );
    for d in [257usize, 512] {
        let q = up(&m, &rand(&[1, 1, 4, d], d as u64, 1.0));
        unsupported(
            &format!("bf16 forward {d}"),
            m.causal_sdpa_forward(&q, &q, &q, None),
            d as u32,
            256,
        );
    }
    ok("sync", m.sync());
    assert_eq!(
        (
            m.kernel_dispatches(WIDE),
            m.kernel_dispatches("ojas_attn_fwd_bf16")
        ),
        before
    );
}

fn unsupported(what: &str, r: Result<impl std::fmt::Debug, OjasError>, head_dim: u32, limit: u32) {
    match r {
        Err(OjasError::UnsupportedHeadDim {
            head_dim: h,
            limit: l,
        }) if h == head_dim && l == limit => {}
        other => {
            panic!("{what}: expected UnsupportedHeadDim {{ {head_dim}, {limit} }}, got {other:?}")
        }
    }
}

/// 513 is refused by the forward and backward naming 512; cached attention
/// and `attention_forward_saving` name 256 at 512 and at 257, the first width
/// past their kernels.
#[test]
fn what_stays_at_256_refuses_and_names_it() {
    let m = metal();
    let t = 4;
    let wide = |d: usize| up(&m, &rand(&[1, 1, t, d], d as u64, 1.0));
    let x513 = wide(513);
    let l513 = up(&m, &rand(&[1, 1, t], 514, 1.0));
    unsupported(
        "forward 513",
        m.causal_sdpa_forward(&x513, &x513, &x513, None),
        513,
        512,
    );
    unsupported(
        "backward 513",
        m.causal_sdpa_backward(&x513, &x513, &x513, &x513, &l513, &x513, None),
        513,
        512,
    );
    unsupported(
        "recompute backward 513",
        m.causal_sdpa_backward_recompute(&x513, &x513, &x513, &x513, None),
        513,
        512,
    );
    let opts = || AttentionOpts {
        causal: true,
        ..Default::default()
    };
    unsupported(
        "attention_backward 513",
        m.attention_backward(&x513, &x513, &x513, &x513, &l513, &x513, opts(), false),
        513,
        512,
    );
    for d in [512usize, 257] {
        let x = wide(d);
        unsupported(
            &format!("attention_forward_saving {d}"),
            m.attention_forward_saving(&x, &x, &x, opts()),
            d as u32,
            256,
        );
        let cache = up(&m, &rand(&[1, 4, 1, d], 9, 1.0));
        let q1 = up(&m, &rand(&[1, 1, 1, d], 8, 1.0));
        unsupported(
            &format!("cached_attention_forward {d}"),
            m.cached_attention_forward(&q1, &cache, &cache, 2, None),
            d as u32,
            256,
        );
    }
}
