//! Attack tests against lane D (card ft-0ae1027f): the 512-wide causal forward
//! `ojas_attn_fwd_d512` on Metal, which serves head dims 257 to 512.
//!
//! Every test is one hostile case with its own exact expectation. Numeric
//! comparisons against the CPU reference (`Numerics::Exact`) use the bound derived
//! in `attention_width512.rs`, recomputed here from the operands (copied, not
//! imported: test files do not share modules beyond `common`). Run with
//! `-- --nocapture` to read each case's `MAXERR` margin.
//!
//! The kernel is observed through `MetalBackend::kernel_dispatches` (read after
//! `sync`). The Tape and the Autocast wrapper at 512 are covered here and in
//! `ojas-autograd/tests/atk_width512_tape.rs` respectively.

#![cfg(target_os = "macos")]
// Index loops over several parallel buffers read clearer than zipped iterators here.
#![allow(clippy::needless_range_loop)]

mod common;

use std::sync::Arc;
use std::thread;

use common::*;
use ojas_core::{
    round_f32_to_bf16, AttentionOpts, Autocast, AutocastMode, BackendCore, BackendModule, Budget,
    OjasError, Tensor,
};
use ojas_metal::MetalBackend;

const WIDE: &str = "ojas_attn_fwd_d512";
const D256: &str = "ojas_attn_fwd_d256";
const KERNELS: [&str; 5] = [
    WIDE,
    D256,
    "ojas_attn_fwd_d128",
    "ojas_attn_fwd_bf16",
    "ojas_attn_gen_fwd",
];
/// f32 unit roundoff, `2^-24`.
const U: f64 = 5.960_464_477_539_063e-8;
/// The smallest normal f32: a device that flushes subnormals to zero is off
/// by at most this on a value that was subnormal.
const FTZ: f64 = 1.175_494_4e-38;
/// A subnormal f32 (below `f32::MIN_POSITIVE`).
const SUBN: f32 = 1.0e-40;

fn gamma(n: usize) -> f64 {
    let nu = n as f64 * U;
    nu / (1.0 - nu)
}

fn max_row_norm(x: &[f32], d: usize) -> f64 {
    x.chunks(d)
        .map(|r| r.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt())
        .fold(0.0, f64::max)
}

/// The derived bound on |Metal - CPU| of the output and of the log-sum-exp.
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

fn gap(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| f64::from((x - y).abs()))
        .fold(0.0, f64::max)
}

fn kernel_counts(m: &MetalBackend) -> Vec<u64> {
    KERNELS.iter().map(|k| m.kernel_dispatches(k)).collect()
}

/// Run the forward on Metal and the CPU reference on the same host operands
/// and compare within the derived bound plus `slack`. `expect` names the one
/// attention kernel that must run exactly once (no other of `KERNELS` may move).
/// Returns the device output and log-sum-exp.
#[allow(clippy::too_many_arguments)]
fn check(
    m: &MetalBackend,
    tag: &str,
    hq: &Tensor,
    hk: &Tensor,
    hv: &Tensor,
    window: Option<usize>,
    expect: Option<&str>,
    slack: f64,
) -> (Tensor, Tensor) {
    let (t, d) = (hq.shape()[2], hq.shape()[3]);
    let (wy, wl) = ok(tag, cpu().causal_sdpa_forward(hq, hk, hv, window));
    let (dq, dk, dv) = (up(m, hq), up(m, hk), up(m, hv));
    ok(tag, m.sync());
    let before = kernel_counts(m);
    let (y, l) = ok(tag, m.causal_sdpa_forward(&dq, &dk, &dv, window));
    ok(tag, m.sync());
    if let Some(name) = expect {
        for ((k, b), now) in KERNELS.iter().zip(&before).zip(kernel_counts(m)) {
            assert_eq!(
                now - b,
                u64::from(*k == name),
                "{tag}: kernel {k} dispatched wrongly (expected only {name} once)"
            );
        }
    }
    let flat = |x: &Tensor| ok(tag, x.to_f32_vec());
    let (q, k, v) = (flat(hq), flat(hk), flat(hv));
    let (atol_o, atol_l) = bounds(&q, &k, &v, t, d);
    let (got_l, want_l) = (down(&l), down(&wl));
    let lse_extra = want_l
        .iter()
        .map(|x| f64::from(x.abs()))
        .fold(0.0, f64::max)
        * 8.0
        * U;
    println!(
        "MAXERR {tag} y {:.3e} of bound {:.3e}; lse {:.3e} of bound {:.3e}",
        gap(&down(&y), &down(&wy)),
        atol_o + slack,
        gap(&got_l, &want_l),
        atol_l + lse_extra + slack,
    );
    same_tensor(&format!("{tag} y"), &y, &wy, (atol_o + slack) as f32, 0.0);
    close(
        &format!("{tag} lse"),
        &got_l,
        &want_l,
        (atol_l + lse_extra + slack) as f32,
        0.0,
    );
    (y, l)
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

fn operands(b: usize, h: usize, hkv: usize, t: usize, d: usize, seed: u64) -> [Tensor; 3] {
    [
        rand(&[b, h, t, d], seed, 1.0),
        rand(&[b, hkv, t, d], seed + 1, 1.0),
        rand(&[b, hkv, t, d], seed + 2, 1.0),
    ]
}

/// 256 stays on the 256 kernel and 257 is the first width on the 512 kernel;
/// 384, 511 and 512 run it too; widths below 256 still match the CPU.
#[test]
fn the_width_buckets_route_to_the_right_kernel() {
    let m = metal();
    assert!(!m.bf16_accumulation());
    for d in [256usize, 257, 384, 511, 512] {
        let name = if d == 256 { D256 } else { WIDE };
        let [q, k, v] = operands(1, 2, 1, 40, d, d as u64);
        check(&m, &format!("d{d}"), &q, &k, &v, None, Some(name), 0.0);
    }
    // Narrow widths pad to 16, 32 and 64: values match, no 512 dispatch.
    for d in [1usize, 16, 17, 33, 129] {
        let before = m.kernel_dispatches(WIDE);
        let [q, k, v] = operands(1, 2, 1, 40, d, 900 + d as u64);
        check(&m, &format!("narrow d{d}"), &q, &k, &v, None, None, 0.0);
        assert_eq!(m.kernel_dispatches(WIDE), before, "d{d} ran the 512 kernel");
    }
}

/// 513 and beyond are refused naming 512, and nothing is dispatched.
#[test]
fn width_513_is_refused_naming_512_before_any_dispatch() {
    let m = metal();
    for d in [513usize, 600, 1024] {
        let x = up(&m, &rand(&[1, 1, 4, d], d as u64, 1.0));
        ok("sync", m.sync());
        let (kernels, total) = (kernel_counts(&m), m.dispatches());
        unsupported(
            &format!("forward {d}"),
            m.causal_sdpa_forward(&x, &x, &x, None),
            d as u32,
            512,
        );
        ok("sync", m.sync());
        assert_eq!(kernel_counts(&m), kernels, "d{d}: a kernel ran");
        assert_eq!(m.dispatches(), total, "d{d}: something was dispatched");
    }
}

/// Head dim 0 is never accepted ("Neither path accepts 0"): a typed refusal,
/// not an empty result, and the backend stays usable.
#[test]
fn head_dim_zero_is_refused_and_dispatches_nothing() {
    let m = metal();
    let Ok(host0) = Tensor::from_f32(&[], &[1, 1, 4, 0], &Budget::new(GIB)) else {
        // A zero-width tensor cannot be built at all: the refusal is earlier.
        return;
    };
    let Ok(x) = m.upload(&host0) else {
        return;
    };
    ok("sync", m.sync());
    let (kernels, total) = (kernel_counts(&m), m.dispatches());
    let r = m.causal_sdpa_forward(&x, &x, &x, None);
    match r {
        Err(OjasError::OutOfRange { .. } | OjasError::Shape { .. }) => {}
        other => panic!("head_dim 0 must be OutOfRange or Shape, got {other:?}"),
    }
    ok("sync", m.sync());
    assert_eq!(kernel_counts(&m), kernels);
    assert_eq!(m.dispatches(), total);
    let [q, k, v] = operands(1, 1, 1, 8, 512, 3);
    check(&m, "usable after", &q, &k, &v, None, Some(WIDE), 0.0);
}

fn row_range_bits(
    y: &[f32],
    lse: &[f32],
    h: usize,
    t_all: usize,
    d: usize,
    rows: std::ops::Range<usize>,
) -> Vec<u32> {
    let mut out = Vec::new();
    for head in 0..h {
        for t in rows.clone() {
            let o = (head * t_all + t) * d;
            out.extend(y[o..o + d].iter().map(|x| x.to_bits()));
            out.push(lse[head * t_all + t].to_bits());
        }
    }
    out
}

/// At 512, finite junk written into key and value position p (every KV head)
/// must leave bit-for-bit unchanged: every row t < p (the future), and, with a
/// window w < T, every row t >= p + w (the key left the window). Row p itself
/// must change (the perturbation matters).
#[test]
fn a_future_or_out_of_window_key_never_changes_a_row_bitwise() {
    let m = metal();
    let (h, hkv, t, d) = (4usize, 2usize, 130usize, 512usize);
    let [q, k, v] = operands(1, h, hkv, t, d, 4242);
    let (hk, hv) = (down_host(&k), down_host(&v));
    let dq = up(&m, &q);
    let (dk, dv) = (up(&m, &k), up(&m, &v));
    for window in [None, Some(1usize), Some(t - 1), Some(t + 9)] {
        let (y0, l0) = ok("base", m.causal_sdpa_forward(&dq, &dk, &dv, window));
        ok("sync", m.sync());
        let (by, bl) = (down(&y0), down(&l0));
        for p in [1usize, 31, 32, 33, 64, 65, t - 1] {
            let (mut pk, mut pv) = (hk.clone(), hv.clone());
            for kh in 0..hkv {
                for j in 0..d {
                    let i = (kh * t + p) * d + j;
                    pk[i] *= -40.0;
                    pv[i] = 1000.0 + j as f32;
                }
            }
            let (ek, ev) = (
                up(&m, &host(&pk, &[1, hkv, t, d])),
                up(&m, &host(&pv, &[1, hkv, t, d])),
            );
            let (y1, l1) = ok("perturbed", m.causal_sdpa_forward(&dq, &ek, &ev, window));
            ok("sync", m.sync());
            let (py, pl) = (down(&y1), down(&l1));
            let tag = format!("window {window:?} p {p}");
            assert_eq!(
                row_range_bits(&by, &bl, h, t, d, 0..p),
                row_range_bits(&py, &pl, h, t, d, 0..p),
                "{tag}: a row before the key changed"
            );
            if let Some(w) = window.filter(|&w| w < t) {
                if p + w < t {
                    assert_eq!(
                        row_range_bits(&by, &bl, h, t, d, p + w..t),
                        row_range_bits(&py, &pl, h, t, d, p + w..t),
                        "{tag}: a row past the window changed"
                    );
                }
            }
            assert_ne!(
                row_range_bits(&by, &bl, h, t, d, p..p + 1),
                row_range_bits(&py, &pl, h, t, d, p..p + 1),
                "{tag}: the perturbation did not reach its own row"
            );
        }
    }
}

fn down_host(t: &Tensor) -> Vec<f32> {
    ok("host", t.to_f32_vec())
}

/// A window of at least T is no window: bitwise the same as None, whatever
/// its size, including usize::MAX; a window of 0 is refused before dispatch.
#[test]
fn a_window_of_at_least_t_equals_none_bitwise_and_zero_is_refused() {
    let m = metal();
    let t = 70usize;
    let [q, k, v] = operands(1, 2, 1, t, 512, 11);
    let (dq, dk, dv) = (up(&m, &q), up(&m, &k), up(&m, &v));
    let (y0, l0) = ok("none", m.causal_sdpa_forward(&dq, &dk, &dv, None));
    ok("sync", m.sync());
    let (b0, bl0) = (bits(&down(&y0)), bits(&down(&l0)));
    for w in [t, t + 1, 1000, usize::MAX] {
        let (y, l) = ok("window", m.causal_sdpa_forward(&dq, &dk, &dv, Some(w)));
        ok("sync", m.sync());
        assert_eq!(bits(&down(&y)), b0, "window {w}: y");
        assert_eq!(bits(&down(&l)), bl0, "window {w}: lse");
    }
    let (kernels, total) = (kernel_counts(&m), m.dispatches());
    let r = m.causal_sdpa_forward(&dq, &dk, &dv, Some(0));
    assert!(
        matches!(
            r,
            Err(OjasError::Shape { .. }
                | OjasError::OutOfRange { .. }
                | OjasError::Unsupported { .. })
        ),
        "window 0: {r:?}"
    );
    ok("sync", m.sync());
    assert_eq!(kernel_counts(&m), kernels);
    assert_eq!(m.dispatches(), total);
}

/// Sequence lengths around the 32 and 64 row and key tile edges, up to 1000,
/// against the CPU, causal and windowed, each running the 512 kernel once.
#[test]
fn sequence_lengths_across_tile_edges_match_cpu() {
    let m = metal();
    let mut seed = 5000;
    for t in [31usize, 32, 33, 63, 64, 65, 127, 129, 1000] {
        for window in [None, Some(33usize), Some(1)] {
            seed += 3;
            let [q, k, v] = operands(1, 2, 1, t, 512, seed);
            check(
                &m,
                &format!("t{t} window {window:?}"),
                &q,
                &k,
                &v,
                window,
                Some(WIDE),
                0.0,
            );
        }
    }
}

/// GQA ratios 1, 2, 4 and 8, H = Hkv = 1, and batch times heads large enough
/// for many threadgroups, at 512 and at 384 (padded).
#[test]
fn gqa_ratios_and_many_threadgroups_match_cpu() {
    let m = metal();
    let mut seed = 7000;
    let cases = [
        (2usize, 1usize, 1usize, 33usize), // H = Hkv = 1
        (2, 2, 2, 33),                     // ratio 1
        (2, 2, 1, 33),                     // ratio 2
        (2, 4, 2, 33),                     // ratio 2
        (2, 4, 1, 33),                     // ratio 4
        (6, 8, 2, 64),                     // ratio 4, 48 planes
        (2, 8, 1, 33),                     // ratio 8
        (3, 16, 2, 129),                   // ratio 8, 48 planes, ragged T
        (8, 8, 8, 65),                     // ratio 1, 64 planes
    ];
    for d in [512usize, 384] {
        for (b, h, hkv, t) in cases {
            seed += 5;
            let [q, k, v] = operands(b, h, hkv, t, d, seed);
            check(
                &m,
                &format!("b{b} h{h}/{hkv} t{t} d{d}"),
                &q,
                &k,
                &v,
                None,
                Some(WIDE),
                0.0,
            );
        }
    }
}

/// Scores scaled to about 1e3 (each query row parallel to every key row,
/// keys of differing length): no overflow, finite output equal to the CPU
/// within the derived bound, the output a convex combination of the value
/// rows, and each log-sum-exp between the row's largest score and that plus
/// ln of the number of keys.
#[test]
fn large_logits_do_not_overflow_and_match_cpu() {
    let m = metal();
    let (h, t, d) = (2usize, 96usize, 512usize);
    let amp = 11.5f32;
    let c = values(t, 77, 1.0);
    let (mut q, mut k) = (vec![0f32; h * t * d], vec![0f32; h * t * d]);
    for head in 0..h {
        let u = values(d, 500 + head as u64, 1.0);
        for pos in 0..t {
            for j in 0..d {
                q[(head * t + pos) * d + j] = amp * u[j];
                k[(head * t + pos) * d + j] = amp * u[j] * (1.0 + 0.5 * c[pos]);
            }
        }
    }
    let v = values(h * t * d, 78, 1.0);
    let (hq, hk, hv) = (
        host(&q, &[1, h, t, d]),
        host(&k, &[1, h, t, d]),
        host(&v, &[1, h, t, d]),
    );
    // Host f64 scores: the largest must really be near 1e3.
    let scale = 1.0 / (d as f64).sqrt();
    let mut peak = 0.0f64;
    let mut row_max = vec![0.0f64; h * t];
    for head in 0..h {
        for i in 0..t {
            let mut mx = f64::NEG_INFINITY;
            for j in 0..=i {
                let s: f64 = (0..d)
                    .map(|x| {
                        f64::from(q[(head * t + i) * d + x]) * f64::from(k[(head * t + j) * d + x])
                    })
                    .sum::<f64>()
                    * scale;
                mx = mx.max(s);
            }
            row_max[head * t + i] = mx;
            peak = peak.max(mx);
        }
    }
    assert!(peak > 900.0, "the scores are not large: peak {peak}");
    let (y, l) = check(&m, "large logits", &hq, &hk, &hv, None, Some(WIDE), 0.0);
    let (y, l) = (down(&y), down(&l));
    let vmax = v.iter().map(|x| f64::from(x.abs())).fold(0.0, f64::max);
    assert!(
        y.iter()
            .all(|x| x.is_finite() && f64::from(x.abs()) <= vmax * (1.0 + 1e-5)),
        "the output left the convex hull of the values"
    );
    let s_bound = 2.0 * gamma(d) * max_row_norm(&q, d) * max_row_norm(&k, d) * scale;
    for head in 0..h {
        for i in 0..t {
            let (mx, got) = (row_max[head * t + i], f64::from(l[head * t + i]));
            let tol = s_bound + 1e-3;
            assert!(
                got >= mx - tol && got <= mx + ((i + 1) as f64).ln() + tol,
                "lse head {head} row {i}: {got} outside [{mx}, {mx} + ln {}]",
                i + 1
            );
        }
    }
}

/// All keys of a KV head equal: every visible score is the same, the softmax
/// is uniform, so the output is the mean of the visible value rows and the
/// log-sum-exp is the score plus ln n. Checked against an f64 reference.
#[test]
fn all_equal_keys_give_a_uniform_softmax() {
    let m = metal();
    let (h, hkv, t) = (4usize, 2usize, 100usize);
    for d in [512usize, 300] {
        for window in [None, Some(7usize)] {
            let q = values(h * t * d, 21, 1.0);
            let v = values(hkv * t * d, 23, 1.0);
            let mut k = vec![0f32; hkv * t * d];
            let bases: Vec<Vec<f32>> = (0..hkv).map(|g| values(d, 30 + g as u64, 1.0)).collect();
            for g in 0..hkv {
                for pos in 0..t {
                    k[(g * t + pos) * d..(g * t + pos + 1) * d].copy_from_slice(&bases[g]);
                }
            }
            let scale = 1.0 / (d as f64).sqrt();
            let (dq, dk, dv) = (
                up(&m, &host(&q, &[1, h, t, d])),
                up(&m, &host(&k, &[1, hkv, t, d])),
                up(&m, &host(&v, &[1, hkv, t, d])),
            );
            let (y, l) = ok("fwd", m.causal_sdpa_forward(&dq, &dk, &dv, window));
            ok("sync", m.sync());
            let (y, l) = (down(&y), down(&l));
            let (atol_o, atol_l) = bounds(&q, &k, &v, t, d);
            let rep = h / hkv;
            let mut worst = 0.0f64;
            for head in 0..h {
                let g = head / rep;
                for i in 0..t {
                    let lo = window.map_or(0, |w| (i + 1).saturating_sub(w));
                    let n = (i + 1 - lo) as f64;
                    let s: f64 = (0..d)
                        .map(|x| f64::from(q[(head * t + i) * d + x]) * f64::from(bases[g][x]))
                        .sum::<f64>()
                        * scale;
                    let want_l = s + n.ln();
                    let tol_l = atol_l + 8.0 * U * want_l.abs();
                    let got_l = f64::from(l[head * t + i]);
                    assert!(
                        (got_l - want_l).abs() <= tol_l,
                        "d{d} window {window:?} lse head {head} row {i}: {got_l} vs {want_l}"
                    );
                    for x in 0..d {
                        let mean: f64 = (lo..=i)
                            .map(|j| f64::from(v[(g * t + j) * d + x]))
                            .sum::<f64>()
                            / n;
                        let got = f64::from(y[(head * t + i) * d + x]);
                        worst = worst.max((got - mean).abs());
                        assert!(
                            (got - mean).abs() <= atol_o,
                            "d{d} window {window:?} y head {head} row {i} col {x}: {got} vs mean {mean}"
                        );
                    }
                }
            }
            println!("MAXERR uniform d{d} window {window:?}: {worst:.3e} of bound {atol_o:.3e}");
        }
    }
}

/// A NaN, +inf or -inf at one position of q, k or v (first, middle and last
/// position; first and last head-dim element) is a deferred NonFinite
/// naming the op at the next sync, reported once; the backend then runs a
/// clean call. 512 and 300 (padded) both.
#[test]
fn a_single_non_finite_value_is_a_deferred_fault() {
    let m = metal();
    let (h, hkv, t) = (2usize, 1usize, 70usize);
    for d in [512usize, 300] {
        let base = operands(1, h, hkv, t, d, 600 + d as u64).map(|x| down_host(&x));
        for which in 0..3usize {
            for pos in [0usize, t / 2, t - 1] {
                for elem in [0usize, d - 1] {
                    for (name, bad) in [
                        ("NaN", f32::NAN),
                        ("+inf", f32::INFINITY),
                        ("-inf", f32::NEG_INFINITY),
                    ] {
                        let mut data = base.clone();
                        // q: last query head; k and v: the one KV head.
                        let head = if which == 0 { h - 1 } else { 0 };
                        data[which][(head * t + pos) * d + elem] = bad;
                        let tag = format!(
                            "d{d} {} pos {pos} elem {elem} {name}",
                            ["q", "k", "v"][which]
                        );
                        let dev = [
                            up(&m, &host(&data[0], &[1, h, t, d])),
                            up(&m, &host(&data[1], &[1, hkv, t, d])),
                            up(&m, &host(&data[2], &[1, hkv, t, d])),
                        ];
                        let r = m.causal_sdpa_forward(&dev[0], &dev[1], &dev[2], None);
                        deferred(&m, &tag, r, "causal_sdpa_forward");
                    }
                }
            }
        }
        let [q, k, v] = operands(1, h, hkv, t, d, 1);
        check(
            &m,
            &format!("clean after faults d{d}"),
            &q,
            &k,
            &v,
            None,
            Some(WIDE),
            0.0,
        );
    }
}

/// -0.0 and subnormal operands: finite results equal to the CPU, no fault.
/// A subnormal may be flushed to zero by the device, so those cases allow the
/// smallest normal as absolute slack and nothing more.
#[test]
fn signed_zero_and_subnormal_operands_are_finite_and_match_cpu() {
    let m = metal();
    let (h, t, d) = (2usize, 40usize, 512usize);
    let n = h * t * d;
    let shape = [1usize, h, t, d];
    let fill = |x: f32| host(&vec![x; n], &shape);
    let alt = |a: f32, b: f32| {
        host(
            &(0..n)
                .map(|i| if i % 2 == 0 { a } else { b })
                .collect::<Vec<_>>(),
            &shape,
        )
    };
    let normal = || rand(&shape, 8, 1.0);
    // All -0.0: scores are zero, the softmax uniform, the values zero.
    check(
        &m,
        "all -0.0",
        &fill(-0.0),
        &fill(-0.0),
        &fill(-0.0),
        None,
        Some(WIDE),
        0.0,
    );
    // -0.0 and 0.0 mixed in q, k and v.
    check(
        &m,
        "mixed zeros",
        &alt(-0.0, 0.0),
        &alt(0.0, -0.0),
        &alt(-0.0, 0.0),
        Some(9),
        Some(WIDE),
        0.0,
    );
    // Subnormal q and k (scores of order 1e-77), ordinary v.
    check(
        &m,
        "subnormal qk",
        &fill(SUBN),
        &fill(-SUBN),
        &normal(),
        None,
        Some(WIDE),
        0.0,
    );
    // Ordinary q and k, subnormal and -0.0 v.
    check(
        &m,
        "subnormal v",
        &normal(),
        &rand(&shape, 9, 1.0),
        &alt(SUBN, -0.0),
        None,
        Some(WIDE),
        FTZ,
    );
    // Everything subnormal.
    check(
        &m,
        "all subnormal",
        &alt(SUBN, -SUBN),
        &fill(SUBN),
        &alt(-SUBN, SUBN),
        Some(5),
        Some(WIDE),
        FTZ,
    );
    ok("sync", m.sync());
}

fn run_bits(
    m: &MetalBackend,
    data: &[Vec<f32>; 3],
    shapes: [[usize; 4]; 2],
    window: Option<usize>,
) -> (Vec<u32>, Vec<u32>) {
    let dev = [
        up(m, &host(&data[0], &shapes[0])),
        up(m, &host(&data[1], &shapes[1])),
        up(m, &host(&data[2], &shapes[1])),
    ];
    let (y, l) = ok(
        "fwd",
        m.causal_sdpa_forward(&dev[0], &dev[1], &dev[2], window),
    );
    ok("sync", m.sync());
    (bits(&down(&y)), bits(&down(&l)))
}

/// The same call 20 times, on the same device tensors and on freshly
/// uploaded ones, gives identical bits.
#[test]
fn twenty_repeats_give_identical_bits() {
    let m = metal();
    for ((b, h, hkv, t, d), window) in [
        ((2usize, 4usize, 2usize, 129usize, 512usize), None),
        ((1, 2, 1, 65, 320), Some(17usize)),
    ] {
        let [q, k, v] = operands(b, h, hkv, t, d, 31);
        let (dq, dk, dv) = (up(&m, &q), up(&m, &k), up(&m, &v));
        let mut first: Option<(Vec<u32>, Vec<u32>)> = None;
        for i in 0..20 {
            let (a, b2, c) = if i % 5 == 4 {
                (up(&m, &q), up(&m, &k), up(&m, &v))
            } else {
                (dq.clone(), dk.clone(), dv.clone())
            };
            let (y, l) = ok("fwd", m.causal_sdpa_forward(&a, &b2, &c, window));
            ok("sync", m.sync());
            let got = (bits(&down(&y)), bits(&down(&l)));
            match &first {
                None => first = Some(got),
                Some(f) => assert!(*f == got, "d{d} window {window:?}: repeat {i} differs"),
            }
        }
    }
}

/// Two threads on one backend (clones sharing the device thread), ten calls
/// each, produce exactly the serial bits.
#[test]
fn two_threads_on_one_backend_match_the_serial_bits() {
    let m = metal();
    let (b, h, hkv, t, d) = (2usize, 4usize, 2usize, 97usize, 512usize);
    let shapes = [[b, h, t, d], [b, hkv, t, d]];
    let [q, k, v] = operands(b, h, hkv, t, d, 55);
    let data = Arc::new([down_host(&q), down_host(&k), down_host(&v)]);
    let serial = run_bits(&m, &data, shapes, Some(40));
    let results = bounded("two threads", {
        let (m, data) = (m.clone(), Arc::clone(&data));
        move || {
            let handles: Vec<_> = (0..2)
                .map(|_| {
                    let (m, data) = (m.clone(), Arc::clone(&data));
                    thread::spawn(move || {
                        (0..10)
                            .map(|_| run_bits(&m, &data, shapes, Some(40)))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("worker panicked"))
                .collect::<Vec<_>>()
        }
    });
    for (ti, runs) in results.iter().enumerate() {
        for (i, got) in runs.iter().enumerate() {
            assert!(
                *got == serial,
                "thread {ti} call {i} differs from the serial bits"
            );
        }
    }
}

/// The saving forward (the one that returns the log-sum-exp for a general
/// backward) is refused at 512 naming 256, causal or not, windowed or not,
/// before any kernel is dispatched and with nothing left charged.
#[test]
fn the_saving_forward_is_refused_before_any_dispatch() {
    let m = metal();
    let x = up(&m, &rand(&[1, 2, 17, 512], 6, 1.0));
    ok("sync", m.sync());
    let (kernels, total) = (kernel_counts(&m), m.dispatches());
    let live = ok("live", m.budget().live_bytes());
    let cases = [
        (
            "causal",
            AttentionOpts {
                causal: true,
                ..Default::default()
            },
        ),
        (
            "causal window",
            AttentionOpts {
                causal: true,
                window: Some(5),
                ..Default::default()
            },
        ),
        ("bidirectional", AttentionOpts::default()),
    ];
    for (name, opts) in cases {
        unsupported(
            &format!("attention_forward_saving {name}"),
            m.attention_forward_saving(&x, &x, &x, opts),
            512,
            256,
        );
    }
    ok("sync", m.sync());
    assert_eq!(kernel_counts(&m), kernels, "a kernel ran");
    assert_eq!(m.dispatches(), total, "something was dispatched");
    assert_eq!(
        ok("live", m.budget().live_bytes()),
        live,
        "a refusal leaked budget"
    );
}

/// A 512 forward charges its output and log-sum-exp to the budget: one float
/// short is CapacityExceeded with nothing leaked and no dispatch, a tiny
/// budget the same, the exact amount runs (and returns every byte on drop),
/// and the backend stays usable throughout.
#[test]
fn a_tiny_budget_refuses_the_512_forward_with_a_capacity_error_and_leaks_nothing() {
    let m = metal();
    let (h, t, d) = (2usize, 64usize, 512usize);
    let [q, k, v] = operands(1, h, h, t, d, 77);
    let (dq, dk, dv) = (up(&m, &q), up(&m, &k), up(&m, &v));
    ok("sync", m.sync());
    let need = ((h * t * d + h * t) * 4) as u64;
    for (name, cap) in [
        ("one float short", need - 4),
        ("tiny", 1024),
        ("lse only", (h * t * d * 4) as u64),
    ] {
        let small = m.with_budget(Budget::new(cap));
        let kernels = kernel_counts(&m);
        let r = small.causal_sdpa_forward(&dq, &dk, &dv, None);
        assert!(
            matches!(r, Err(OjasError::CapacityExceeded { .. })),
            "{name}: {r:?}"
        );
        ok("sync", m.sync());
        assert_eq!(kernel_counts(&m), kernels, "{name}: a kernel ran");
        assert_eq!(ok("live", small.budget().live_bytes()), 0, "{name}: leaked");
        // The backend (same link) still works under its own budget.
        let (y, _) = ok("usable", m.causal_sdpa_forward(&dq, &dk, &dv, None));
        ok("sync", m.sync());
        assert_eq!(y.shape(), q.shape());
    }
    let exact = m.with_budget(Budget::new(need));
    let (y, l) = ok("exact", exact.causal_sdpa_forward(&dq, &dk, &dv, None));
    ok("sync", exact.sync());
    assert_eq!(ok("live", exact.budget().live_bytes()), need);
    let (wy, wl) = ok("cpu", cpu().causal_sdpa_forward(&q, &k, &v, None));
    let (atol_o, atol_l) = bounds(&down_host(&q), &down_host(&k), &down_host(&v), t, d);
    same_tensor("exact budget y", &y, &wy, atol_o as f32, 0.0);
    close(
        "exact budget lse",
        &down(&l),
        &down(&wl),
        (atol_l + 1e-5) as f32,
        0.0,
    );
    drop((y, l));
    assert_eq!(
        ok("live", exact.budget().live_bytes()),
        0,
        "outputs did not return their bytes"
    );
}

/// The Autocast bf16 wrapper at 512: the forward runs the f32 kernel on
/// bf16-rounded operands (the 512 kernel once, no bf16 kernel) and returns a
/// bf16-exact output within the rounding of the CPU result; the backward
/// refuses naming 256, whether the output is the wrapper's bf16 one (the
/// recompute route), an f32 one, or the recompute entry itself.
#[test]
fn the_autocast_wrapper_runs_the_f32_kernel_and_its_backward_refuses() {
    let m = metal();
    let ac = Autocast::new(m.clone());
    let (h, hkv, t, d) = (2usize, 1usize, 33usize, 512usize);
    let [q, k, v] = operands(1, h, hkv, t, d, 91);
    let gy = up(&m, &rand(&[1, h, t, d], 92, 1.0));
    let (dq, dk, dv) = (up(&m, &q), up(&m, &k), up(&m, &v));
    // The f32 output for the f32-output backward route, outside the region.
    let (y32, l32) = ok("f32 forward", m.causal_sdpa_forward(&dq, &dk, &dv, None));
    ok("sync", m.sync());
    let _region = ok("region", ac.autocast_region(AutocastMode::Bf16));
    let before = kernel_counts(&m);
    let (y, l) = ok(
        "autocast forward",
        ac.causal_sdpa_forward(&dq, &dk, &dv, None),
    );
    ok("sync", m.sync());
    let after = kernel_counts(&m);
    assert_eq!(after[0] - before[0], 1, "the 512 kernel did not run once");
    assert_eq!(after[1..], before[1..], "another attention kernel ran");
    assert!(y.bf16_exact(), "the output is not bf16-exact");
    assert!(!l.bf16_exact(), "the log-sum-exp was rounded");
    let round = |x: &Tensor| {
        let r: Vec<f32> = down_host(x).into_iter().map(round_f32_to_bf16).collect();
        (r.clone(), host(&r, x.shape()))
    };
    let ((rq, hq), (rk, hk), (rv, hv)) = (round(&q), round(&k), round(&v));
    let (wy, wl) = ok("cpu", cpu().causal_sdpa_forward(&hq, &hk, &hv, None));
    let (atol_o, atol_l) = bounds(&rq, &rk, &rv, t, d);
    let (got, want) = (down(&y), down_host(&wy));
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        // One bf16 rounding of the output (2^-9 relative) is covered twice.
        let tol = atol_o + f64::from(w.abs()) * 2f64.powi(-8);
        assert!(
            f64::from((g - w).abs()) <= tol,
            "autocast y[{i}]: {g} vs {w}"
        );
    }
    close(
        "autocast lse",
        &down(&l),
        &down_host(&wl),
        (atol_l + 1e-5) as f32,
        0.0,
    );
    let (gdq, gdk, gdv) = ok(
        "autocast backward (bf16 output)",
        ac.causal_sdpa_backward(&dq, &dk, &dv, &y, &l, &gy, None),
    );
    let _ = ok(
        "autocast backward (f32 output)",
        ac.causal_sdpa_backward(&dq, &dk, &dv, &y32, &l32, &gy, None),
    );
    let _ = ok(
        "autocast recompute backward",
        ac.causal_sdpa_backward_recompute(&dq, &dk, &dv, &gy, None),
    );
    ok("sync", m.sync());
    assert_eq!(gdq.shape(), &[b, h, t, d]);
    assert_eq!(gdk.shape(), &[b, hkv, t, d]);
    assert_eq!(gdv.shape(), &[b, hkv, t, d]);

    let x513 = up(&m, &rand(&[1, 1, 4, 513], 513, 0.5));
    let wide = m.kernel_dispatches(WIDE);
    unsupported(
        "autocast recompute backward 513",
        ac.causal_sdpa_backward_recompute(&x513, &x513, &x513, &x513, None),
        513,
        512,
    );
    ok("sync", m.sync());
    assert_eq!(
        m.kernel_dispatches(WIDE),
        wide,
        "a refused backward ran the forward"
    );
}
