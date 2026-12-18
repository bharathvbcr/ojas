//! KV-cache ops on Metal: `kv_cache_write` (T5) and `cached_attention_forward`
//! (T4), gate G4. The cache is time-major `[B, Tcap, Hkv, D]`.
#![cfg(all(target_os = "macos", feature = "metal"))]

mod common;

use std::sync::Arc;

use common::*;
use ojas_core::backend_contract::sdpa_scale;
use ojas_core::{BackendCore, BackendFloat, BackendModule, Budget, DType, OjasError, Tensor};

fn bits(t: &Tensor) -> Vec<u32> {
    down(t).iter().map(|x| x.to_bits()).collect()
}

fn buffer_ptr(t: &Tensor) -> *const () {
    match t.device_buffer() {
        Some(b) => Arc::as_ptr(b) as *const (),
        None => panic!("not a device tensor"),
    }
}

/// Dimensions of one cached-attention call.
#[derive(Clone, Copy, Debug)]
struct Dims {
    b: usize,
    tq: usize,
    h: usize,
    hkv: usize,
    d: usize,
    cap: usize,
    kv_len: usize,
}

/// Query `i` at position `kv_len - tq + i` attends to keys `0..=pos` of KV
/// head `h / (H / Hkv)`, in f64.
fn naive(q: &[f32], k: &[f32], v: &[f32], s: Dims) -> Vec<f32> {
    let group = s.h / s.hkv;
    let scale = f64::from(ok("scale", sdpa_scale(s.d as u32)));
    let mut out = vec![0.0f32; s.b * s.tq * s.h * s.d];
    for b in 0..s.b {
        for i in 0..s.tq {
            let pos = s.kv_len - s.tq + i;
            for hh in 0..s.h {
                let kh = hh / group;
                let qrow = &q[((b * s.tq + i) * s.h + hh) * s.d..][..s.d];
                let scores: Vec<f64> = (0..=pos)
                    .map(|j| {
                        let krow = &k[((b * s.cap + j) * s.hkv + kh) * s.d..][..s.d];
                        let dot: f64 = qrow
                            .iter()
                            .zip(krow)
                            .map(|(a, c)| f64::from(*a) * f64::from(*c))
                            .sum();
                        dot * scale
                    })
                    .collect();
                let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let w: Vec<f64> = scores.iter().map(|x| (x - mx).exp()).collect();
                let total: f64 = w.iter().sum();
                for dd in 0..s.d {
                    let acc: f64 = (0..=pos)
                        .map(|j| w[j] * f64::from(v[((b * s.cap + j) * s.hkv + kh) * s.d + dd]))
                        .sum();
                    out[((b * s.tq + i) * s.h + hh) * s.d + dd] = (acc / total) as f32;
                }
            }
        }
    }
    out
}

fn attend(s: Dims, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let m = metal();
    let q = rand(&[s.b, s.tq, s.h, s.d], seed, 1.0);
    let k = rand(&[s.b, s.cap, s.hkv, s.d], seed + 1, 1.0);
    let v = rand(&[s.b, s.cap, s.hkv, s.d], seed + 2, 1.0);
    let got = ok(
        &format!("{s:?}"),
        m.cached_attention_forward(&up(&m, &q), &up(&m, &k), &up(&m, &v), s.kv_len, None),
    );
    assert_eq!(got.shape(), &[s.b, s.tq, s.h, s.d]);
    let want = naive(
        &ok("q", q.to_f32_vec()),
        &ok("k", k.to_f32_vec()),
        &ok("v", v.to_f32_vec()),
        s,
    );
    (down(&got), want)
}

#[test]
fn full_cache_without_grouping_equals_causal_sdpa_after_the_permute() {
    let m = metal();
    for (i, &(b, t, h, d, extra)) in [
        (1usize, 1usize, 1usize, 16usize, 0usize),
        (2, 5, 3, 32, 4),
        (1, 33, 2, 64, 0),
        (2, 70, 2, 64, 9),
        (1, 40, 2, 128, 3),
        (1, 17, 3, 24, 0),
    ]
    .iter()
    .enumerate()
    {
        let seed = 100 * i as u64;
        let q = rand(&[b, t, h, d], seed, 1.0);
        // Positions past kv_len hold unrelated values the op must not read.
        let k = rand(&[b, t + extra, h, d], seed + 1, 1.0);
        let v = rand(&[b, t + extra, h, d], seed + 2, 1.0);
        let (qd, kd, vd) = (up(&m, &q), up(&m, &k), up(&m, &v));
        let cached = ok("cached", m.cached_attention_forward(&qd, &kd, &vd, t, None));
        // SDPA wants [B, H, T, D] over exactly T positions.
        let head_major = |x: &Tensor| {
            let full = down(x);
            let rows = &full[..];
            let cap = x.shape()[1];
            let mut out = Vec::with_capacity(b * h * t * d);
            for bb in 0..b {
                for hh in 0..h {
                    for tt in 0..t {
                        let base = ((bb * cap + tt) * h + hh) * d;
                        out.extend_from_slice(&rows[base..base + d]);
                    }
                }
            }
            up(&m, &host(&out, &[b, h, t, d]))
        };
        let o = ok(
            "sdpa",
            m.causal_sdpa_forward(&head_major(&qd), &head_major(&kd), &head_major(&vd), None)
                .map(|(y, _)| y),
        );
        let want = ok("permute", m.permute(&o, &[0, 2, 1, 3]));
        close(
            &format!("b{b} t{t} h{h} d{d}"),
            &down(&cached),
            &down(&want),
            2e-6,
            1e-5,
        );
    }
}

#[test]
fn grouped_query_attention_matches_a_naive_f64_reference() {
    let mut cases = Vec::new();
    for (hkv, h) in [(1usize, 6usize), (2, 6), (3, 6), (6, 6), (1, 1)] {
        for (tq, kv_len, cap) in [
            (1usize, 1usize, 9usize),
            (1, 9, 9),
            (3, 7, 12),
            (5, 5, 5),
            (4, 64, 80),
        ] {
            for d in [8usize, 64, 128] {
                cases.push(Dims {
                    b: 2,
                    tq,
                    h,
                    hkv,
                    d,
                    cap,
                    kv_len,
                });
            }
        }
    }
    for (i, s) in cases.into_iter().enumerate() {
        let (got, want) = attend(s, 7 + i as u64);
        close(&format!("{s:?}"), &got, &want, 1e-5, 1e-5);
    }
    for (i, d) in [129usize, 192, 200, 256].into_iter().enumerate() {
        let s = Dims {
            b: 1,
            tq: 2,
            h: 4,
            hkv: 2,
            d,
            cap: 8,
            kv_len: 6,
        };
        let (got, want) = attend(s, 900 + i as u64);
        close(&format!("wide {s:?}"), &got, &want, 1e-5, 1e-5);
    }
}

#[test]
fn decode_after_each_cache_write_matches_the_reference() {
    let m = metal();
    let (b, cap, h, hkv, d) = (2usize, 24usize, 4usize, 2usize, 32usize);
    let mut cache_k = up(&m, &host(&vec![0.0; b * cap * hkv * d], &[b, cap, hkv, d]));
    let mut cache_v = up(&m, &host(&vec![0.0; b * cap * hkv * d], &[b, cap, hkv, d]));
    let mut host_k = vec![0.0f32; b * cap * hkv * d];
    let mut host_v = vec![0.0f32; b * cap * hkv * d];
    // A 5-token prefill, then single-token decode steps.
    let mut at = 0usize;
    for (step, tn) in [5usize, 1, 1, 1, 3, 1].into_iter().enumerate() {
        let seed = 1000 + 10 * step as u64;
        let kn = values(b * tn * hkv * d, seed, 1.0);
        let vn = values(b * tn * hkv * d, seed + 1, 1.0);
        ok(
            "write k",
            m.kv_cache_write(&mut cache_k, &up(&m, &host(&kn, &[b, tn, hkv, d])), at),
        );
        ok(
            "write v",
            m.kv_cache_write(&mut cache_v, &up(&m, &host(&vn, &[b, tn, hkv, d])), at),
        );
        for bb in 0..b {
            for t in 0..tn {
                let src = (bb * tn + t) * hkv * d;
                let dst = (bb * cap + at + t) * hkv * d;
                host_k[dst..dst + hkv * d].copy_from_slice(&kn[src..src + hkv * d]);
                host_v[dst..dst + hkv * d].copy_from_slice(&vn[src..src + hkv * d]);
            }
        }
        at += tn;
        assert_eq!(down(&cache_k), host_k, "step {step}: k cache");
        assert_eq!(down(&cache_v), host_v, "step {step}: v cache");
        let q = values(b * tn * h * d, seed + 2, 1.0);
        let s = Dims {
            b,
            tq: tn,
            h,
            hkv,
            d,
            cap,
            kv_len: at,
        };
        let got = ok(
            "attend",
            m.cached_attention_forward(
                &up(&m, &host(&q, &[b, tn, h, d])),
                &cache_k,
                &cache_v,
                at,
                None,
            ),
        );
        close(
            &format!("step {step}"),
            &down(&got),
            &naive(&q, &host_k, &host_v, s),
            1e-5,
            1e-5,
        );
    }
}

#[test]
fn cached_attention_is_deterministic() {
    let s = Dims {
        b: 1,
        tq: 1,
        h: 12,
        hkv: 12,
        d: 64,
        cap: 1024,
        kv_len: 1024,
    };
    let m = metal();
    let q = up(&m, &rand(&[s.b, s.tq, s.h, s.d], 1, 1.0));
    let k = up(&m, &rand(&[s.b, s.cap, s.hkv, s.d], 2, 1.0));
    let v = up(&m, &rand(&[s.b, s.cap, s.hkv, s.d], 3, 1.0));
    let first = bits(&ok(
        "a",
        m.cached_attention_forward(&q, &k, &v, s.kv_len, None),
    ));
    for _ in 0..5 {
        assert_eq!(
            bits(&ok(
                "b",
                m.cached_attention_forward(&q, &k, &v, s.kv_len, None)
            )),
            first
        );
    }
}

#[test]
fn cached_attention_refusals() {
    let m = metal();
    let (b, tq, h, hkv, d, cap) = (1usize, 2usize, 4usize, 2usize, 16usize, 8usize);
    let q = up(&m, &rand(&[b, tq, h, d], 1, 1.0));
    let k = up(&m, &rand(&[b, cap, hkv, d], 2, 1.0));
    let v = up(&m, &rand(&[b, cap, hkv, d], 3, 1.0));
    for kv_len in [1usize, cap + 1] {
        let r = m.cached_attention_forward(&q, &k, &v, kv_len, None);
        assert!(
            matches!(r, Err(OjasError::OutOfRange { .. })),
            "kv_len {kv_len}: {r:?}"
        );
    }
    let q3 = up(&m, &rand(&[b, tq, 3, d], 4, 1.0));
    let r = m.cached_attention_forward(&q3, &k, &v, 4, None);
    assert!(matches!(r, Err(OjasError::Shape { .. })), "{r:?}");
    let wide = |s: &[usize], seed| up(&m, &rand(s, seed, 1.0));
    let r = m.cached_attention_forward(
        &wide(&[1, 1, 1, 257], 5),
        &wide(&[1, 4, 1, 257], 6),
        &wide(&[1, 4, 1, 257], 7),
        2,
        None,
    );
    assert!(
        matches!(
            r,
            Err(OjasError::UnsupportedHeadDim {
                head_dim: 257,
                limit: 256
            })
        ),
        "{r:?}"
    );
    let r = m.cached_attention_forward(&rand(&[b, tq, h, d], 1, 1.0), &k, &v, 4, None);
    assert!(matches!(r, Err(OjasError::Placement { .. })), "{r:?}");

    // Non-finite values in q or in the read window of either cache.
    let kv_len = 5usize;
    let poison_at = |shape: &[usize], idx: usize, seed: u64, val: f32| {
        let mut x = values(shape.iter().product(), seed, 1.0);
        x[idx] = val;
        up(&m, &host(&x, shape))
    };
    let qs = [b, tq, h, d];
    let cs = [b, cap, hkv, d];
    // The last element of the window: position kv_len - 1, last head, last dim.
    let last_in_window = ((kv_len - 1) * hkv + hkv - 1) * d + d - 1;
    for val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let cases = [
            (
                "q",
                poison_at(&qs, b * tq * h * d - 1, 8, val),
                k.clone(),
                v.clone(),
            ),
            (
                "k",
                q.clone(),
                poison_at(&cs, last_in_window, 9, val),
                v.clone(),
            ),
            (
                "v",
                q.clone(),
                k.clone(),
                poison_at(&cs, last_in_window, 10, val),
            ),
            ("k first", q.clone(), poison_at(&cs, 0, 11, val), v.clone()),
        ];
        for (what, qq, kk, vv) in cases {
            let r = m.cached_attention_forward(&qq, &kk, &vv, kv_len, None);
            deferred(&m, &format!("{what} {val}"), r, "cached_attention_forward");
        }
    }
    // Positions at or past kv_len are not read, so they are not checked.
    let tail = poison_at(&cs, kv_len * hkv * d, 12, f32::NAN);
    ok(
        "tail",
        m.cached_attention_forward(&q, &tail, &tail, kv_len, None),
    );
    ok("tail leaves nothing pending", m.sync());
    // Scores that overflow f32 are a non-finite intermediate.
    let huge = |shape: &[usize]| up(&m, &host(&vec![1e30; shape.iter().product()], shape));
    let r = m.cached_attention_forward(&huge(&qs), &huge(&cs), &v, kv_len, None);
    deferred(&m, "overflowing scores", r, "cached_attention_forward");
}

/// Gate G4's device-vs-CPU row, against `CpuBackend::cached_attention_forward`.
#[test]
fn cached_attention_matches_the_cpu_reference() {
    let m = metal();
    let c = cpu();
    for (i, (tq, kv_len, h, hkv, d)) in [
        (1usize, 1024usize, 12usize, 12usize, 64usize),
        (4, 37, 6, 2, 128),
    ]
    .into_iter()
    .enumerate()
    {
        let cap = kv_len + 3;
        let q = rand(&[1, tq, h, d], 50 + i as u64, 1.0);
        let k = rand(&[1, cap, hkv, d], 51 + i as u64, 1.0);
        let v = rand(&[1, cap, hkv, d], 52 + i as u64, 1.0);
        let want = ok("cpu", c.cached_attention_forward(&q, &k, &v, kv_len, None));
        let got = ok(
            "metal",
            m.cached_attention_forward(&up(&m, &q), &up(&m, &k), &up(&m, &v), kv_len, None),
        );
        same_tensor("cached attention", &got, &want, 1e-5, 1e-5);
    }
}

/// Decode-sized calls walk the cache in splits and merge them
/// (`cached_attn_splits` in `device.rs`: rows below 96 threadgroups, at
/// least 64 keys a split). Lengths that do not divide evenly, a last split
/// shorter than the rest, grouped-query heads, Tq > 1 rows whose position
/// ends inside an earlier split, and a batch.
#[test]
fn split_cache_walk_matches_a_naive_f64_reference() {
    let cases = [
        (
            1usize, 1usize, 12usize, 12usize, 64usize, 1024usize, 1030usize,
        ),
        (1, 1, 12, 12, 64, 129, 129),
        (1, 1, 12, 12, 64, 1000, 1024),
        (1, 1, 1, 1, 64, 4097, 4100),
        (2, 1, 4, 2, 128, 700, 701),
        (1, 3, 4, 2, 32, 300, 310),
        (1, 1, 2, 1, 16, 200, 200),
        (1, 70, 1, 1, 64, 128, 128),
    ];
    for (n, (b, tq, h, hkv, d, kv_len, cap)) in cases.into_iter().enumerate() {
        let s = Dims {
            b,
            tq,
            h,
            hkv,
            d,
            cap,
            kv_len,
        };
        let (got, want) = attend(s, 300 + 3 * n as u64);
        close(&format!("{s:?}"), &got, &want, 1e-5, 1e-5);
    }
}

/// The split walk keeps the folded finite checks: a NaN or infinity in q,
/// or in any split's part of either cache, is reported at the next sync;
/// positions at or past kv_len stay unread; overflowing scores are reported.
#[test]
fn split_cache_walk_reports_non_finite_values() {
    let m = metal();
    let (h, d, kv_len, cap) = (12usize, 64usize, 1000usize, 1024usize);
    let qs = [1, 1, h, d];
    let cs = [1, cap, h, d];
    let q = up(&m, &rand(&qs, 61, 1.0));
    let k = up(&m, &rand(&cs, 62, 1.0));
    let v = up(&m, &rand(&cs, 63, 1.0));
    let poison_at = |shape: &[usize], idx: usize, seed: u64, val: f32| {
        let mut x = values(shape.iter().product(), seed, 1.0);
        x[idx] = val;
        up(&m, &host(&x, shape))
    };
    let at = |pos: usize, head: usize, dim: usize| (pos * h + head) * d + dim;
    // First key, a split boundary (125 keys a split at 8 splits), the last key.
    for pos in [0usize, 124, 125, 500, kv_len - 1] {
        for val in [f32::NAN, f32::INFINITY] {
            let kk = poison_at(&cs, at(pos, h - 1, d - 1), 64, val);
            let r = m.cached_attention_forward(&q, &kk, &v, kv_len, None);
            deferred(
                &m,
                &format!("k at {pos}: {val}"),
                r,
                "cached_attention_forward",
            );
            let vv = poison_at(&cs, at(pos, 0, 0), 65, val);
            let r = m.cached_attention_forward(&q, &k, &vv, kv_len, None);
            deferred(
                &m,
                &format!("v at {pos}: {val}"),
                r,
                "cached_attention_forward",
            );
        }
    }
    let qq = poison_at(&qs, h * d - 1, 66, f32::NEG_INFINITY);
    let r = m.cached_attention_forward(&qq, &k, &v, kv_len, None);
    deferred(&m, "q", r, "cached_attention_forward");
    let tail = poison_at(&cs, at(kv_len, 0, 0), 67, f32::NAN);
    ok(
        "tail",
        m.cached_attention_forward(&q, &tail, &tail, kv_len, None),
    );
    ok("tail leaves nothing pending", m.sync());
    let huge = |shape: &[usize]| up(&m, &host(&vec![1e30; shape.iter().product()], shape));
    let r = m.cached_attention_forward(&huge(&qs), &huge(&cs), &v, kv_len, None);
    deferred(&m, "overflowing scores", r, "cached_attention_forward");
}

#[test]
fn kv_cache_write_places_src_and_nothing_else() {
    let m = metal();
    let (b, cap, hkv, d) = (2usize, 7usize, 3usize, 5usize);
    for (tn, at) in [(3usize, 2usize), (1, 0), (1, 6), (7, 0), (2, 5)] {
        let base = values(b * cap * hkv * d, 20 + at as u64, 1.0);
        let src = values(b * tn * hkv * d, 30 + tn as u64, 1.0);
        let mut cache = up(&m, &host(&base, &[b, cap, hkv, d]));
        let ptr = buffer_ptr(&cache);
        ok(
            "write",
            m.kv_cache_write(&mut cache, &up(&m, &host(&src, &[b, tn, hkv, d])), at),
        );
        assert_eq!(buffer_ptr(&cache), ptr, "not written in place");
        let mut want = base.clone();
        let row = hkv * d;
        for bb in 0..b {
            for t in 0..tn {
                let s = (bb * tn + t) * row;
                let dst = (bb * cap + at + t) * row;
                want[dst..dst + row].copy_from_slice(&src[s..s + row]);
            }
        }
        let got: Vec<u32> = bits(&cache);
        let want: Vec<u32> = want.iter().map(|x| x.to_bits()).collect();
        assert_eq!(got, want, "tn {tn} at {at}");
    }
}

#[test]
fn kv_cache_write_refusals_leave_the_cache_unchanged() {
    let m = metal();
    let (b, cap, hkv, d) = (2usize, 6usize, 2usize, 4usize);
    let mut cache = up(&m, &rand(&[b, cap, hkv, d], 1, 1.0));
    let before = bits(&cache);
    let src = |tn: usize, seed| up(&m, &rand(&[b, tn, hkv, d], seed, 1.0));
    // Past Tcap positions wrap the ring; more positions than slots, or an
    // `at + tn` that overflows, are refused.
    for (tn, at) in [
        (7usize, 0usize),
        (7, 4),
        (1, usize::MAX),
        (2, usize::MAX - 1),
    ] {
        let r = m.kv_cache_write(&mut cache, &src(tn, 2), at);
        assert!(
            matches!(r, Err(OjasError::OutOfRange { .. })),
            "tn {tn} at {at}: {r:?}"
        );
    }
    let r = m.kv_cache_write(&mut cache, &up(&m, &rand(&[b, 1, hkv, d + 1], 3, 1.0)), 0);
    assert!(matches!(r, Err(OjasError::Shape { .. })), "{r:?}");
    let r = m.kv_cache_write(&mut cache, &rand(&[b, 1, hkv, d], 4, 1.0), 0);
    assert!(matches!(r, Err(OjasError::Placement { .. })), "{r:?}");
    for val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let n = b * 3 * hkv * d;
        for idx in [0, n - 1] {
            let mut x = values(n, 5, 1.0);
            x[idx] = val;
            let r = m.kv_cache_write(&mut cache, &up(&m, &host(&x, &[b, 3, hkv, d])), 1);
            deferred(&m, &format!("{val} at {idx}"), r, "kv_cache_write");
            assert_eq!(
                bits(&cache),
                before,
                "{val} at {idx}: a faulted write changed the cache"
            );
        }
    }
    // A cache another handle shares is not written through.
    let other = cache.clone();
    let r = m.kv_cache_write(&mut cache, &src(1, 6), 0);
    assert!(matches!(r, Err(OjasError::Shape { .. })), "{r:?}");
    drop(other);
    assert_eq!(bits(&cache), before, "a refused write changed the cache");
    ok("clean", m.kv_cache_write(&mut cache, &src(2, 7), 4));
}

/// A sliding-window decode on a ring of `2W - 1` slots, wrapping it more
/// than twice: prefills and single tokens of up to `W`, every call's
/// writes and windowed attention on Metal against the CPU backend's (which
/// `ojas-cpu/tests/framework_kv.rs` checks against windowed SDPA and an f64
/// reference). The windowed span (up to `Tq + W - 1` keys) is long enough
/// for the split walk. Slots start as NaN, so a read of a slot no query
/// should see faults.
#[test]
fn windowed_ring_decode_matches_the_cpu_backend() {
    let m = metal();
    let c = cpu();
    let (h, hkv, d, w) = (4usize, 2usize, 64usize, 200usize);
    let cap = 2 * w - 1;
    let nan = || host(&vec![f32::NAN; cap * hkv * d], &[1, cap, hkv, d]);
    let (mut kc, mut vc) = (nan(), nan());
    let (mut km, mut vm) = (up(&m, &nan()), up(&m, &nan()));
    let mut pos = 0usize;
    let mut seed = 900u64;
    for &step in [150usize, 1, 1, 37, 1, 200, 64, 1, 1, 199, 3, 200, 1, 77, 1]
        .iter()
        .cycle()
        .take(18)
    {
        seed += 3;
        let k = rand(&[1, step, hkv, d], seed, 1.0);
        let v = rand(&[1, step, hkv, d], seed + 1, 1.0);
        let q = rand(&[1, step, h, d], seed + 2, 1.0);
        ok("cpu k", c.kv_cache_write(&mut kc, &k, pos));
        ok("cpu v", c.kv_cache_write(&mut vc, &v, pos));
        ok("metal k", m.kv_cache_write(&mut km, &up(&m, &k), pos));
        ok("metal v", m.kv_cache_write(&mut vm, &up(&m, &v), pos));
        pos += step;
        let want = ok(
            "cpu",
            c.cached_attention_forward(&q, &kc, &vc, pos, Some(w)),
        );
        let got = ok(
            "metal",
            m.cached_attention_forward(&up(&m, &q), &km, &vm, pos, Some(w)),
        );
        ok("sync", m.sync());
        same_tensor(&format!("to {pos} (+{step})"), &got, &want, 1e-5, 1e-5);
    }
    assert!(pos > 2 * cap, "the ring wrapped twice: {pos}");
    // The caches agree slot for slot, so every write landed where the CPU
    // ring put it.
    assert_eq!(bits(&km), bits(&kc));
    assert_eq!(bits(&vm), bits(&vc));
}

#[test]
fn typed_ring_kv_cache_matches_cpu_exact_for_f32_bf16_and_fp8() {
    let m = metal();
    let c = cpu();
    let budget = Budget::new(1 << 28);
    let (b, cap, h, hkv, d) = (2usize, 16usize, 4usize, 2usize, 32usize);
    let prefill = 6usize;
    let decode = 1usize;

    for dtype in [DType::F32, DType::Bf16, DType::Fp8E4M3] {
        let mut ck = ok("ck", Tensor::zeros(&[b, cap, hkv, d], dtype, &budget));
        let mut cv = ok("cv", Tensor::zeros(&[b, cap, hkv, d], dtype, &budget));
        let mut mk = up(&m, &ck);
        let mut mv = up(&m, &cv);

        let k_pre = rand(&[b, prefill, hkv, d], 1100, 1.0);
        let v_pre = rand(&[b, prefill, hkv, d], 1101, 1.0);
        let q_pre = rand(&[b, prefill, h, d], 1102, 1.0);
        let (mk_pre, mv_pre, mq_pre) = (up(&m, &k_pre), up(&m, &v_pre), up(&m, &q_pre));

        ok("cpu k pre", c.kv_cache_write(&mut ck, &k_pre, 0));
        ok("cpu v pre", c.kv_cache_write(&mut cv, &v_pre, 0));
        let want_pre = ok(
            "cpu pre",
            c.cached_attention_forward(&q_pre, &ck, &cv, prefill, None),
        );

        ok("metal k pre", m.kv_cache_write(&mut mk, &mk_pre, 0));
        ok("metal v pre", m.kv_cache_write(&mut mv, &mv_pre, 0));
        let got_pre = ok(
            "metal pre",
            m.cached_attention_forward(&mq_pre, &mk, &mv, prefill, None),
        );
        ok("sync pre", m.sync());
        same_tensor(
            &format!("ring prefill {dtype:?}"),
            &got_pre,
            &want_pre,
            1e-4,
            1e-4,
        );

        let k_dec = rand(&[b, decode, hkv, d], 1200, 1.0);
        let v_dec = rand(&[b, decode, hkv, d], 1201, 1.0);
        let q_dec = rand(&[b, decode, h, d], 1202, 1.0);
        let (mk_dec, mv_dec, mq_dec) = (up(&m, &k_dec), up(&m, &v_dec), up(&m, &q_dec));

        ok("cpu k dec", c.kv_cache_write(&mut ck, &k_dec, prefill));
        ok("cpu v dec", c.kv_cache_write(&mut cv, &v_dec, prefill));
        let want_dec = ok(
            "cpu dec",
            c.cached_attention_forward(&q_dec, &ck, &cv, prefill + decode, Some(4)),
        );

        ok("metal k dec", m.kv_cache_write(&mut mk, &mk_dec, prefill));
        ok("metal v dec", m.kv_cache_write(&mut mv, &mv_dec, prefill));
        let got_dec = ok(
            "metal dec",
            m.cached_attention_forward(&mq_dec, &mk, &mv, prefill + decode, Some(4)),
        );
        ok("sync dec", m.sync());
        same_tensor(
            &format!("ring decode {dtype:?}"),
            &got_dec,
            &want_dec,
            1e-4,
            1e-4,
        );

        let mk_h = ok("down mk", m.download(&mk));
        let mv_h = ok("down mv", m.download(&mv));
        match dtype {
            DType::F32 => {
                assert_eq!(ok("mk f32", mk_h.f32_slice()), ok("ck f32", ck.f32_slice()));
                assert_eq!(ok("mv f32", mv_h.f32_slice()), ok("cv f32", cv.f32_slice()));
            }
            DType::Bf16 => {
                assert_eq!(
                    ok("mk bf16", mk_h.bf16_slice()),
                    ok("ck bf16", ck.bf16_slice())
                );
                assert_eq!(
                    ok("mv bf16", mv_h.bf16_slice()),
                    ok("cv bf16", cv.bf16_slice())
                );
            }
            DType::Fp8E4M3 => {
                assert_eq!(ok("mk fp8", mk_h.fp8_slice()), ok("ck fp8", ck.fp8_slice()));
                assert_eq!(ok("mv fp8", mv_h.fp8_slice()), ok("cv fp8", cv.fp8_slice()));
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn paged_kv_cache_write_duplicate_slots_match_cpu_across_dtypes() {
    use ojas_core::{Budget, DType};

    let m = metal();
    let c = cpu();
    let b = Budget::new(u64::MAX);
    let num_blocks = 4usize;
    let block_size = 4usize;
    let kv_heads = 2usize;
    let head_dim = 16usize;

    let slot_vals = [2u32, 9, 2, 15, 9, 9, 0, 2];
    let slot_map = ok(
        "slots",
        Tensor::from_u32(&slot_vals, &[slot_vals.len()], &b),
    );
    let src = rand(&[slot_vals.len(), kv_heads, head_dim], 777, 2.0);

    for dtype in [DType::F32, DType::Bf16, DType::Fp8E4M3] {
        let mut cpool = ok(
            "cpu pool",
            Tensor::zeros(&[num_blocks, block_size, kv_heads, head_dim], dtype, &b),
        );
        let mut mpool = up(&m, &cpool);

        ok(
            "cpu write",
            c.paged_kv_cache_write(&mut cpool, &src, &slot_map),
        );
        ok(
            "metal write",
            m.paged_kv_cache_write(&mut mpool, &up(&m, &src), &up(&m, &slot_map)),
        );
        ok("sync", m.sync());
        let mhost = ok("download", m.download(&mpool));

        match dtype {
            DType::F32 => assert_eq!(
                ok("m f32", mhost.f32_slice())
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<u32>>(),
                ok("c f32", cpool.f32_slice())
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<u32>>(),
                "F32 duplicate-slot parity mismatch"
            ),
            DType::Bf16 => assert_eq!(
                ok("m bf16", mhost.bf16_slice()),
                ok("c bf16", cpool.bf16_slice()),
                "BF16 duplicate-slot parity mismatch"
            ),
            DType::Fp8E4M3 => assert_eq!(
                ok("m fp8", mhost.fp8_slice()),
                ok("c fp8", cpool.fp8_slice()),
                "FP8 duplicate-slot parity mismatch"
            ),
            _ => unreachable!(),
        }
    }
}
#[test]
fn paged_kv_cache_and_attention_match_cpu_exact_for_f32_bf16_and_fp8() {
    let m = metal();
    let c = cpu();
    let budget = Budget::new(1 << 28);

    let (num_blocks, block_size, hkv, h, d) = (10usize, 4usize, 2usize, 4usize, 32usize);
    // seq 0 (len 6): blocks [5, 1] -> slots 20..24, 4..6
    // seq 1 (len 5): blocks [2, 6] -> slots 8..12, 24..25
    let bt_h = ok("bt", Tensor::from_u32(&[5, 1, 2, 6], &[2, 2], &budget));
    let write_slots = [20u32, 21, 22, 23, 4, 5, 8, 9, 10, 11, 24];
    let sm_h = ok(
        "sm",
        Tensor::from_u32(&write_slots, &[write_slots.len()], &budget),
    );
    let k_src = rand(&[write_slots.len(), hkv, d], 2100, 1.0);
    let v_src = rand(&[write_slots.len(), hkv, d], 2101, 1.0);
    let q_toks = rand(&[4, h, d], 2102, 1.0);
    let cl_h = ok("cl", Tensor::from_u32(&[6, 5], &[2], &budget));
    let qo_h = ok("qo", Tensor::from_u32(&[0, 3, 4], &[3], &budget));

    let (m_bt, m_sm, m_k_src, m_v_src, m_q, m_cl, m_qo) = (
        up(&m, &bt_h),
        up(&m, &sm_h),
        up(&m, &k_src),
        up(&m, &v_src),
        up(&m, &q_toks),
        up(&m, &cl_h),
        up(&m, &qo_h),
    );

    for dtype in [DType::F32, DType::Bf16, DType::Fp8E4M3] {
        let mut ck_pool = ok(
            "ck_pool",
            Tensor::zeros(&[num_blocks, block_size, hkv, d], dtype, &budget),
        );
        let mut cv_pool = ok(
            "cv_pool",
            Tensor::zeros(&[num_blocks, block_size, hkv, d], dtype, &budget),
        );
        let mut mk_pool = up(&m, &ck_pool);
        let mut mv_pool = up(&m, &cv_pool);

        ok(
            "cpu pk",
            c.paged_kv_cache_write(&mut ck_pool, &k_src, &sm_h),
        );
        ok(
            "cpu pv",
            c.paged_kv_cache_write(&mut cv_pool, &v_src, &sm_h),
        );
        ok(
            "metal pk",
            m.paged_kv_cache_write(&mut mk_pool, &m_k_src, &m_sm),
        );
        ok(
            "metal pv",
            m.paged_kv_cache_write(&mut mv_pool, &m_v_src, &m_sm),
        );

        for window in [None, Some(3)] {
            let want = ok(
                "cpu paged",
                c.paged_attention_forward(&q_toks, &ck_pool, &cv_pool, &bt_h, &cl_h, &qo_h, window),
            );
            let got = ok(
                "metal paged",
                m.paged_attention_forward(&m_q, &mk_pool, &mv_pool, &m_bt, &m_cl, &m_qo, window),
            );
            ok("sync paged", m.sync());
            same_tensor(
                &format!("paged {dtype:?} win={window:?}"),
                &got,
                &want,
                1e-4,
                1e-4,
            );
        }
    }
}

#[test]
fn paged_kv_and_attention_refuse_nonfinite_and_out_of_range_without_corruption() {
    let m = metal();
    let budget = Budget::new(1 << 28);
    let (num_blocks, block_size, hkv, h, d) = (4usize, 4usize, 2usize, 4usize, 16usize);
    let mut pool = up(
        &m,
        &ok(
            "pool",
            Tensor::zeros(&[num_blocks, block_size, hkv, d], DType::Bf16, &budget),
        ),
    );
    let before = ok("down before", m.download(&pool))
        .bf16_slice()
        .unwrap()
        .to_vec();

    // Out-of-range slot_mapping must fail without modifying pool.
    let bad_sm = up(&m, &ok("bad_sm", Tensor::from_u32(&[0, 16], &[2], &budget)));
    let good_src = up(&m, &rand(&[2, hkv, d], 3100, 1.0));
    let err = m.paged_kv_cache_write(&mut pool, &good_src, &bad_sm);
    assert!(matches!(err, Err(OjasError::OutOfRange { .. })), "{err:?}");
    assert_eq!(
        ok("down after bad_sm", m.download(&pool))
            .bf16_slice()
            .unwrap(),
        before.as_slice()
    );

    // Non-finite src must fail at sync without modifying pool.
    let good_sm = up(&m, &ok("good_sm", Tensor::from_u32(&[0, 1], &[2], &budget)));
    let mut bad_vals = vec![0.5f32; 2 * hkv * d];
    bad_vals[3] = f32::NAN;
    let bad_src = up(&m, &host(&bad_vals, &[2, hkv, d]));
    let r = m
        .paged_kv_cache_write(&mut pool, &bad_src, &good_sm)
        .and_then(|()| m.sync());
    assert!(matches!(r, Err(OjasError::NonFinite { .. })), "{r:?}");
    assert_eq!(
        ok("down after nan", m.download(&pool))
            .bf16_slice()
            .unwrap(),
        before.as_slice()
    );

    // Out-of-range block_tables entry must fail deterministically.
    let q = up(&m, &rand(&[1, h, d], 3101, 1.0));
    let bad_bt = up(&m, &ok("bad_bt", Tensor::from_u32(&[99], &[1, 1], &budget)));
    let cl = up(&m, &ok("cl", Tensor::from_u32(&[2], &[1], &budget)));
    let qo = up(&m, &ok("qo", Tensor::from_u32(&[0, 1], &[2], &budget)));
    let err = m.paged_attention_forward(&q, &pool, &pool, &bad_bt, &cl, &qo, None);
    assert!(matches!(err, Err(OjasError::OutOfRange { .. })), "{err:?}");
}
