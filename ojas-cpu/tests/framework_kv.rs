//! `cached_attention_forward` (T4) and `kv_cache_write` (T5).
//!
//! Attention: bitwise equal to `permute → causal_sdpa_forward → permute`
//! under Exact when `kv_len == Tq` and `H == Hkv`; GQA against a naive f64
//! reference; unused cache capacity filled with NaN is never read.
//! Cache write: all-or-nothing, proved by snapshotting the cache's bits
//! around every refused call.

mod common;

use common::{assert_capacity, assert_nonfinite, assert_range, assert_shape, bits, SplitMix64};
use ojas_core::{BackendFloat, BackendModule, Budget, DType, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;

fn t(data: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_f32(data, shape, &Budget::new(u64::MAX)).unwrap()
}

fn f(x: &Tensor) -> Vec<f32> {
    x.to_f32_vec().unwrap()
}

/// `[B, Tcap, Hkv, D]` with time slots `0..kv_len` from `rng` and the rest
/// set to `pad`.
fn cache(rng: &mut SplitMix64, dims: [usize; 4], kv_len: usize, pad: f32) -> Vec<f32> {
    let [b, tcap, hkv, d] = dims;
    let mut out = Vec::with_capacity(b * tcap * hkv * d);
    for _ in 0..b {
        for slot in 0..tcap {
            for _ in 0..hkv * d {
                out.push(if slot < kv_len { rng.unit() } else { pad });
            }
        }
    }
    out
}

/// Naive causal GQA attention in f64, `[B, Tq, H, D]`, over a ring cache
/// (position `j` in slot `j % tcap`), each query seeing the last `window`
/// positions (all of them for `None`).
#[allow(clippy::too_many_arguments)]
fn reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    [b, tq, h, d]: [usize; 4],
    tcap: usize,
    hkv: usize,
    kv_len: usize,
    window: Option<usize>,
) -> Vec<f64> {
    let scale = 1.0 / (d as f64).sqrt();
    let group = h / hkv;
    let mut out = vec![0.0f64; b * tq * h * d];
    for bb in 0..b {
        for i in 0..tq {
            let pos = kv_len - tq + i;
            for hh in 0..h {
                let hk = hh / group;
                let qs = ((bb * tq + i) * h + hh) * d;
                let kv = |j: usize| ((bb * tcap + j % tcap) * hkv + hk) * d;
                let first = window.map_or(0, |w| (pos + 1).saturating_sub(w));
                let seen: Vec<usize> = (first..=pos).collect();
                let scores: Vec<f64> = seen
                    .iter()
                    .map(|&j| {
                        (0..d)
                            .map(|x| q[qs + x] as f64 * k[kv(j) + x] as f64)
                            .sum::<f64>()
                            * scale
                    })
                    .collect();
                let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                let sum: f64 = exps.iter().sum();
                for (&j, e) in seen.iter().zip(&exps) {
                    for x in 0..d {
                        out[qs + x] += e / sum * v[kv(j) + x] as f64;
                    }
                }
            }
        }
    }
    out
}

fn assert_close(what: &str, got: &[f32], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let err = (g as f64 - w).abs();
        assert!(
            err <= 1e-5 * (1.0 + w.abs()),
            "{what} [{i}]: {g} vs {w} (err {err:e})"
        );
    }
}

#[test]
fn full_cache_mha_equals_causal_sdpa_bit_for_bit_under_exact() {
    let mut rng = SplitMix64(0x4b01);
    for threads in [1usize, 4] {
        let be = CpuBackend::with_threads(Budget::new(u64::MAX), threads)
            .unwrap()
            .with_numerics(Numerics::Exact);
        for &(b, tq, h, d, extra) in &[
            (1usize, 1usize, 1usize, 1usize, 0usize),
            (2, 5, 3, 4, 0),
            (1, 17, 2, 8, 3),
            (2, 40, 4, 16, 0),
            (1, 300, 2, 8, 5),
        ] {
            let q = t(&rng.vec(b * tq * h * d, 1.0), &[b, tq, h, d]);
            let tcap = tq + extra;
            let kc = t(
                &cache(&mut rng, [b, tcap, h, d], tq, f32::NAN),
                &[b, tcap, h, d],
            );
            let vc = t(
                &cache(&mut rng, [b, tcap, h, d], tq, f32::NAN),
                &[b, tcap, h, d],
            );
            let got = be.cached_attention_forward(&q, &kc, &vc, tq, None).unwrap();
            assert_eq!(got.shape(), &[b, tq, h, d]);
            // The composed reference reads a `[B, T, H, D]` K and V of exactly
            // `tq` slots, permuted to `[B, H, T, D]`.
            let used = |c: &Tensor| {
                let all = f(c);
                let mut out = Vec::new();
                for bb in 0..b {
                    let start = bb * tcap * h * d;
                    out.extend_from_slice(&all[start..start + tq * h * d]);
                }
                t(&out, &[b, tq, h, d])
            };
            let perm = [0, 2, 1, 3];
            let qp = be.permute(&q, &perm).unwrap();
            let kp = be.permute(&used(&kc), &perm).unwrap();
            let vp = be.permute(&used(&vc), &perm).unwrap();
            let y = be
                .causal_sdpa_forward(&qp, &kp, &vp, None)
                .map(|(y, _)| y)
                .unwrap();
            let want = be.permute(&y, &perm).unwrap();
            assert_eq!(
                bits(&f(&got)),
                bits(&f(&want)),
                "threads {threads} b{b} t{tq} h{h} d{d} tcap {tcap}"
            );
        }
    }
}

#[test]
fn gqa_and_partial_caches_match_an_f64_reference() {
    let mut rng = SplitMix64(0x4b02);
    for threads in [1usize, 3] {
        for numerics in [Numerics::Exact, Numerics::Fast] {
            let be = CpuBackend::with_threads(Budget::new(u64::MAX), threads)
                .unwrap()
                .with_numerics(numerics);
            for &(b, tq, h, hkv, d, kv_len, tcap) in &[
                (2usize, 3usize, 6usize, 2usize, 8usize, 11usize, 16usize),
                (1, 1, 4, 1, 16, 1, 4),
                (1, 1, 12, 4, 64, 37, 64),
                (3, 4, 4, 4, 5, 4, 9),
                (1, 9, 8, 2, 32, 300, 301),
            ] {
                let qd = rng.vec(b * tq * h * d, 1.0);
                let kd = cache(&mut rng, [b, tcap, hkv, d], kv_len, f32::NAN);
                let vd = cache(&mut rng, [b, tcap, hkv, d], kv_len, f32::NAN);
                let got = be
                    .cached_attention_forward(
                        &t(&qd, &[b, tq, h, d]),
                        &t(&kd, &[b, tcap, hkv, d]),
                        &t(&vd, &[b, tcap, hkv, d]),
                        kv_len,
                        None,
                    )
                    .unwrap();
                let want = reference(&qd, &kd, &vd, [b, tq, h, d], tcap, hkv, kv_len, None);
                assert_close(
                    &format!(
                        "{numerics:?} t{threads} b{b} tq{tq} h{h}/{hkv} d{d} kv {kv_len}/{tcap}"
                    ),
                    &f(&got),
                    &want,
                );
            }
        }
    }
}

/// Slots past `kv_len` are never read: NaN there gives a finite result with
/// the same bits as zero padding and as a cache with no spare capacity.
#[test]
fn padding_past_kv_len_is_never_read() {
    let be = CpuBackend::new(Budget::new(u64::MAX)).with_numerics(Numerics::Exact);
    let (b, tq, h, hkv, d, kv_len, tcap) =
        (2usize, 2usize, 4usize, 2usize, 8usize, 7usize, 12usize);
    let mut rng = SplitMix64(0x4b03);
    let q = t(&rng.vec(b * tq * h * d, 1.0), &[b, tq, h, d]);
    let mut seeded = SplitMix64(0x4b04);
    let k_nan = cache(&mut seeded, [b, tcap, hkv, d], kv_len, f32::NAN);
    let v_nan = cache(&mut seeded, [b, tcap, hkv, d], kv_len, f32::INFINITY);
    let mut seeded = SplitMix64(0x4b04);
    let k_zero = cache(&mut seeded, [b, tcap, hkv, d], kv_len, 0.0);
    let v_zero = cache(&mut seeded, [b, tcap, hkv, d], kv_len, 0.0);
    let shape = [b, tcap, hkv, d];
    let nan = f(&be
        .cached_attention_forward(&q, &t(&k_nan, &shape), &t(&v_nan, &shape), kv_len, None)
        .unwrap());
    assert!(nan.iter().all(|x| x.is_finite()));
    let zero = f(&be
        .cached_attention_forward(&q, &t(&k_zero, &shape), &t(&v_zero, &shape), kv_len, None)
        .unwrap());
    assert_eq!(bits(&nan), bits(&zero));
    let trim = |c: &[f32]| {
        let mut out = Vec::new();
        for bb in 0..b {
            let start = bb * tcap * hkv * d;
            out.extend_from_slice(&c[start..start + kv_len * hkv * d]);
        }
        t(&out, &[b, kv_len, hkv, d])
    };
    let tight = f(&be
        .cached_attention_forward(&q, &trim(&k_nan), &trim(&v_nan), kv_len, None)
        .unwrap());
    assert_eq!(bits(&nan), bits(&tight));
}

#[test]
fn cached_attention_refusals() {
    let be = CpuBackend::new(Budget::new(u64::MAX));
    let q = t(&[0.5; 2 * 3 * 4 * 2], &[2, 3, 4, 2]);
    let kc = t(&[0.25; 2 * 8 * 2 * 2], &[2, 8, 2, 2]);
    let vc = t(&[0.75; 2 * 8 * 2 * 2], &[2, 8, 2, 2]);
    assert!(be.cached_attention_forward(&q, &kc, &vc, 3, None).is_ok());
    assert!(be.cached_attention_forward(&q, &kc, &vc, 8, None).is_ok());
    assert_range(be.cached_attention_forward(&q, &kc, &vc, 2, None));
    assert_range(be.cached_attention_forward(&q, &kc, &vc, 9, None));
    assert_shape(be.cached_attention_forward(&t(&[0.5; 24], &[2, 3, 4]), &kc, &vc, 3, None));
    assert_shape(be.cached_attention_forward(
        &q,
        &kc,
        &t(&[0.75; 2 * 7 * 2 * 2], &[2, 7, 2, 2]),
        3,
        None,
    ));
    assert_shape(be.cached_attention_forward(
        &q,
        &t(&[0.25; 8 * 2 * 2], &[1, 8, 2, 2]),
        &t(&[0.25; 8 * 2 * 2], &[1, 8, 2, 2]),
        3,
        None,
    ));
    assert_shape(be.cached_attention_forward(
        &q,
        &t(&[0.25; 2 * 8 * 2 * 3], &[2, 8, 2, 3]),
        &t(&[0.25; 2 * 8 * 2 * 3], &[2, 8, 2, 3]),
        3,
        None,
    ));
    // Four query heads over three KV heads.
    assert_shape(be.cached_attention_forward(
        &q,
        &t(&[0.25; 2 * 8 * 3 * 2], &[2, 8, 3, 2]),
        &t(&[0.25; 2 * 8 * 3 * 2], &[2, 8, 3, 2]),
        3,
        None,
    ));
    let qu = Tensor::from_u32(&[0; 24], &[2, 3, 4, 1], &Budget::new(u64::MAX)).unwrap();
    assert!(matches!(
        be.cached_attention_forward(&qu, &kc, &vc, 3, None),
        Err(OjasError::Dtype {
            expected: DType::F32,
            ..
        })
    ));
    // NaN in q or in the used prefix is refused before any charge.
    let none = CpuBackend::new(Budget::new(0));
    let mut qd = vec![0.5f32; 48];
    qd[40] = f32::NAN;
    assert_nonfinite(none.cached_attention_forward(&t(&qd, &[2, 3, 4, 2]), &kc, &vc, 3, None));
    let mut kd = vec![0.25f32; 64];
    // Batch 1, time slot 2: inside kv_len 3, outside nothing else.
    kd[32 + 2 * 4] = f32::INFINITY;
    assert_nonfinite(none.cached_attention_forward(&q, &t(&kd, &[2, 8, 2, 2]), &vc, 3, None));
    // The same infinity is past kv_len 2 for a single query: not read.
    let q1 = t(&[0.5; 2 * 4 * 2], &[2, 1, 4, 2]);
    assert!(be
        .cached_attention_forward(&q1, &t(&kd, &[2, 8, 2, 2]), &vc, 2, None)
        .is_ok());
    assert_capacity(none.cached_attention_forward(&q, &kc, &vc, 3, None));
    assert_eq!(none.budget().live_bytes().unwrap(), 0);
    assert_eq!(be.budget().live_bytes().unwrap(), 0);
}

/// A decode loop: prefill writes 5 positions, then one token at a time is
/// written and attended to. Every step matches the f64 reference over the
/// whole sequence so far.
#[test]
fn write_then_attend_decode_loop_matches_the_reference() {
    let be = CpuBackend::with_threads(Budget::new(u64::MAX), 2).unwrap();
    let (b, h, hkv, d, tcap, total) = (2usize, 4usize, 2usize, 8usize, 16usize, 12usize);
    let mut rng = SplitMix64(0x4b05);
    let kseq = rng.vec(b * total * hkv * d, 1.0);
    let vseq = rng.vec(b * total * hkv * d, 1.0);
    let qseq = rng.vec(b * total * h * d, 1.0);
    let slice = |seq: &[f32], heads: usize, from: usize, to: usize| {
        let mut out = Vec::new();
        for bb in 0..b {
            let row = heads * d;
            out.extend_from_slice(&seq[(bb * total + from) * row..(bb * total + to) * row]);
        }
        t(&out, &[b, to - from, heads, d])
    };
    let budget = Budget::new(u64::MAX);
    let nan = vec![f32::NAN; b * tcap * hkv * d];
    let mut kc = Tensor::from_f32(&nan, &[b, tcap, hkv, d], &budget).unwrap();
    let mut vc = Tensor::from_f32(&nan, &[b, tcap, hkv, d], &budget).unwrap();
    let mut pos = 0;
    for step in [5usize, 1, 1, 1, 1, 1, 1, 1] {
        be.kv_cache_write(&mut kc, &slice(&kseq, hkv, pos, pos + step), pos)
            .unwrap();
        be.kv_cache_write(&mut vc, &slice(&vseq, hkv, pos, pos + step), pos)
            .unwrap();
        let q = slice(&qseq, h, pos, pos + step);
        let got = be
            .cached_attention_forward(&q, &kc, &vc, pos + step, None)
            .unwrap();
        pos += step;
        let want = reference(
            &f(&q),
            &f(&kc),
            &f(&vc),
            [b, step, h, d],
            tcap,
            hkv,
            pos,
            None,
        );
        assert_close(&format!("decode to {pos}"), &f(&got), &want);
    }
    // Slots never written still hold NaN.
    let k = f(&kc);
    for bb in 0..b {
        for slot in pos..tcap {
            let at = ((bb * tcap + slot) * hkv) * d;
            assert!(k[at..at + hkv * d].iter().all(|x| x.is_nan()));
        }
    }
}

#[test]
fn cache_write_places_src_and_keeps_every_other_bit() {
    let be = CpuBackend::new(Budget::new(u64::MAX));
    let (b, tcap, hkv, d) = (2usize, 6usize, 3usize, 2usize);
    let mut rng = SplitMix64(0x4b06);
    let mut before = rng.vec(b * tcap * hkv * d, 1.0);
    before[5] = f32::NAN;
    before[b * tcap * hkv * d - 1] = -0.0;
    let mut c = t(&before, &[b, tcap, hkv, d]);
    let src = rng.vec(b * 2 * hkv * d, 1.0);
    be.kv_cache_write(&mut c, &t(&src, &[b, 2, hkv, d]), 3)
        .unwrap();
    let after = f(&c);
    let row = hkv * d;
    for bb in 0..b {
        for slot in 0..tcap {
            let at = (bb * tcap + slot) * row;
            let want: Vec<f32> = if (3..5).contains(&slot) {
                let s = (bb * 2 + slot - 3) * row;
                src[s..s + row].to_vec()
            } else {
                before[at..at + row].to_vec()
            };
            assert_eq!(bits(&after[at..at + row]), bits(&want), "b{bb} slot {slot}");
        }
    }
}

/// Every refused write leaves the cache's bits exactly as they were.
#[test]
fn cache_write_is_all_or_nothing() {
    let (b, tcap, hkv, d) = (2usize, 6usize, 3usize, 2usize);
    let mut rng = SplitMix64(0x4b07);
    let mut init = rng.vec(b * tcap * hkv * d, 1.0);
    init[7] = f32::NAN;
    let shape = [b, tcap, hkv, d];
    let ok_src = t(&rng.vec(b * 2 * hkv * d, 1.0), &[b, 2, hkv, d]);
    let be = CpuBackend::new(Budget::new(u64::MAX));

    // The refusal, after proving the cache's bits did not move.
    let unchanged = |cache: &Tensor, result: Result<(), OjasError>, what: &str| {
        assert_eq!(bits(&f(cache)), bits(&init), "{what}: cache changed");
        result
    };

    let mut c = t(&init, &shape);
    let too_long = t(&vec![0.5; b * (tcap + 1) * hkv * d], &[b, tcap + 1, hkv, d]);
    let r = be.kv_cache_write(&mut c, &too_long, 0);
    assert_range(unchanged(&c, r, "more positions than the ring"));
    let r = be.kv_cache_write(&mut c, &ok_src, usize::MAX);
    assert_range(unchanged(&c, r, "position overflow"));
    let wrong_heads = t(&[0.5; 2 * 2 * 2 * 2], &[2, 2, 2, 2]);
    let r = be.kv_cache_write(&mut c, &wrong_heads, 0);
    assert_shape(unchanged(&c, r, "head mismatch"));
    let wrong_batch = t(&vec![0.5; 2 * hkv * d], &[1, 2, hkv, d]);
    let r = be.kv_cache_write(&mut c, &wrong_batch, 0);
    assert_shape(unchanged(&c, r, "batch mismatch"));
    let mut bad = f(&ok_src);
    bad[13] = f32::NAN;
    let r = be.kv_cache_write(&mut c, &t(&bad, &[b, 2, hkv, d]), 1);
    assert_nonfinite(unchanged(&c, r, "NaN in src"));
    let src_u32 = Tensor::from_u32(&[0; 24], &[b, 2, hkv, d], &Budget::new(u64::MAX)).unwrap();
    let r = be.kv_cache_write(&mut c, &src_u32, 1);
    assert!(matches!(
        unchanged(&c, r, "u32 src"),
        Err(OjasError::Dtype {
            expected: DType::F32,
            ..
        })
    ));

    // A cache whose storage is shared cannot be written; neither handle
    // changes.
    let other = c.clone();
    let r = be.kv_cache_write(&mut c, &ok_src, 1);
    assert_shape(unchanged(&c, r, "shared cache"));
    assert_eq!(bits(&f(&other)), bits(&init));
    drop(other);

    // The write is in place: it needs no scratch, so a 16-byte budget
    // (the cache is 288) takes it and nothing stays charged.
    let tight = CpuBackend::new(Budget::new(16));
    tight.kv_cache_write(&mut c, &ok_src, 1).unwrap();
    assert_ne!(bits(&f(&c)), bits(&init));
    assert_eq!(tight.budget().live_bytes().unwrap(), 0);
    assert_eq!(tight.budget().peak_bytes(), 0);
}

/// Positions past `Tcap` wrap: 4 positions at 4 in a 6-slot ring go to
/// slots 4, 5, 0, 1, and slots 2 and 3 keep their bits.
#[test]
fn cache_write_wraps_the_ring() {
    let be = CpuBackend::new(Budget::new(u64::MAX));
    let (b, tcap, hkv, d) = (2usize, 6usize, 1usize, 2usize);
    let mut rng = SplitMix64(0x4b08);
    let before = rng.vec(b * tcap * hkv * d, 1.0);
    let src = rng.vec(b * 4 * hkv * d, 1.0);
    let mut c = t(&before, &[b, tcap, hkv, d]);
    be.kv_cache_write(&mut c, &t(&src, &[b, 4, hkv, d]), 4)
        .unwrap();
    let after = f(&c);
    let row = hkv * d;
    for bb in 0..b {
        for (i, slot) in [4usize, 5, 0, 1].into_iter().enumerate() {
            let at = (bb * tcap + slot) * row;
            let s = (bb * 4 + i) * row;
            assert_eq!(
                bits(&after[at..at + row]),
                bits(&src[s..s + row]),
                "b{bb} slot {slot}"
            );
        }
        for slot in [2usize, 3] {
            let at = (bb * tcap + slot) * row;
            assert_eq!(
                bits(&after[at..at + row]),
                bits(&before[at..at + row]),
                "b{bb} slot {slot}"
            );
        }
    }
}

/// A windowed decode on a ring of `2W - 1` slots: a 7-token prefill, then
/// single tokens and a 3-token chunk, wrapping the ring several times. Each
/// call equals windowed `causal_sdpa_forward` over the whole sequence so
/// far (its last rows) bit for bit under Exact, on 1 and 3 threads, and
/// the f64 reference under Fast. Slots are NaN until written, and stale
/// slots hold positions outside every window, so a wrong slot or a key
/// outside the window shows.
#[test]
fn windowed_ring_decode_equals_windowed_causal_sdpa() {
    let (b, h, hkv, d, w) = (2usize, 4usize, 2usize, 8usize, 5usize);
    let tcap = 2 * w - 1;
    let steps = [7usize, 1, 1, 3, 1, 1, 1, 1, 1, 3, 1, 1, 1, 1, 1];
    let total: usize = steps.iter().sum();
    let mut rng = SplitMix64(0x4b09);
    let kseq = rng.vec(b * total * hkv * d, 1.0);
    let vseq = rng.vec(b * total * hkv * d, 1.0);
    let qseq = rng.vec(b * total * h * d, 1.0);
    // `[B, to - from, heads, D]` rows `from..to` of a `[B, total, heads, D]`
    // sequence.
    let slice = |seq: &[f32], heads: usize, from: usize, to: usize| {
        let mut out = Vec::new();
        for bb in 0..b {
            let row = heads * d;
            out.extend_from_slice(&seq[(bb * total + from) * row..(bb * total + to) * row]);
        }
        t(&out, &[b, to - from, heads, d])
    };
    let perm = [0, 2, 1, 3];
    for (threads, numerics) in [
        (1usize, Numerics::Exact),
        (3, Numerics::Exact),
        (2, Numerics::Fast),
    ] {
        let be = CpuBackend::with_threads(Budget::new(u64::MAX), threads)
            .unwrap()
            .with_numerics(numerics);
        let budget = Budget::new(u64::MAX);
        let nan = vec![f32::NAN; b * tcap * hkv * d];
        let mut kc = Tensor::from_f32(&nan, &[b, tcap, hkv, d], &budget).unwrap();
        let mut vc = Tensor::from_f32(&nan, &[b, tcap, hkv, d], &budget).unwrap();
        let mut pos = 0;
        for &step in &steps {
            let what = format!("{numerics:?} t{threads} to {}", pos + step);
            be.kv_cache_write(&mut kc, &slice(&kseq, hkv, pos, pos + step), pos)
                .unwrap();
            be.kv_cache_write(&mut vc, &slice(&vseq, hkv, pos, pos + step), pos)
                .unwrap();
            let q = slice(&qseq, h, pos, pos + step);
            let got = be
                .cached_attention_forward(&q, &kc, &vc, pos + step, Some(w))
                .unwrap();
            pos += step;
            if numerics == Numerics::Exact {
                let full = |seq: &[f32], heads: usize| {
                    be.permute(&slice(seq, heads, 0, pos), &perm).unwrap()
                };
                let (y, _) = be
                    .causal_sdpa_forward(
                        &full(&qseq, h),
                        &full(&kseq, hkv),
                        &full(&vseq, hkv),
                        Some(w),
                    )
                    .unwrap();
                let y = f(&be.permute(&y, &perm).unwrap());
                let mut want = Vec::new();
                for bb in 0..b {
                    let row = h * d;
                    want.extend_from_slice(
                        &y[(bb * pos + pos - step) * row..(bb * pos + pos) * row],
                    );
                }
                assert_eq!(bits(&f(&got)), bits(&want), "{what}");
            } else {
                let want = reference(
                    &f(&q),
                    &f(&kc),
                    &f(&vc),
                    [b, step, h, d],
                    tcap,
                    hkv,
                    pos,
                    Some(w),
                );
                assert_close(&what, &f(&got), &want);
            }
        }
        assert!(pos > 2 * tcap, "the ring wrapped more than twice");
        // A read the ring no longer holds is refused: 6 queries need
        // 6 + 5 - 1 = 10 positions, one more than the 9 slots.
        let q6 = slice(&qseq, h, pos - 6, pos);
        assert_range(
            be.cached_attention_forward(&q6, &kc, &vc, pos, Some(w))
                .map(drop),
        );
    }
}

#[test]
fn paged_kv_cache_write_duplicate_slots_last_writer_wins_and_refuses_oob() {
    let budget = Budget::new(u64::MAX);
    let be = CpuBackend::new(budget.clone());
    let num_blocks = 4usize;
    let block_size = 4usize;
    let kv_heads = 2usize;
    let head_dim = 8usize;
    let row = kv_heads * head_dim;

    // Duplicate slots: slot 3 written at token 0 and 4 (4 wins),
    // slot 7 written at token 1, 2, 5 (5 wins), slot 11 written once at token 3.
    let slots = [3u32, 7, 7, 11, 3, 7];
    let slot_map = Tensor::from_u32(&slots, &[slots.len()], &budget).unwrap();
    let mut src_data = Vec::with_capacity(slots.len() * row);
    for tok in 0..slots.len() {
        for elem in 0..row {
            src_data.push((tok as f32 + 1.0) * 10.0 + (elem as f32) * 0.25);
        }
    }
    let src = Tensor::from_f32(&src_data, &[slots.len(), kv_heads, head_dim], &budget).unwrap();

    // Expected winning token per slot: 3 -> tok 4, 7 -> tok 5, 11 -> tok 3.
    let expected_winners = [(3usize, 4usize), (7usize, 5usize), (11usize, 3usize)];

    for dtype in [DType::F32, DType::Bf16, DType::Fp8E4M3] {
        let mut pool = Tensor::zeros(
            &[num_blocks, block_size, kv_heads, head_dim],
            dtype,
            &budget,
        )
        .unwrap();
        be.paged_kv_cache_write(&mut pool, &src, &slot_map).unwrap();

        let mut expected_pool = Tensor::zeros(
            &[num_blocks, block_size, kv_heads, head_dim],
            dtype,
            &budget,
        )
        .unwrap();
        let win_slots: Vec<u32> = expected_winners.iter().map(|&(s, _)| s as u32).collect();
        let mut win_src_data = Vec::with_capacity(expected_winners.len() * row);
        for &(_, tok) in &expected_winners {
            win_src_data.extend_from_slice(&src_data[tok * row..(tok + 1) * row]);
        }
        let win_src = Tensor::from_f32(
            &win_src_data,
            &[expected_winners.len(), kv_heads, head_dim],
            &budget,
        )
        .unwrap();
        let win_slot_map = Tensor::from_u32(&win_slots, &[win_slots.len()], &budget).unwrap();
        be.paged_kv_cache_write(&mut expected_pool, &win_src, &win_slot_map)
            .unwrap();

        match dtype {
            DType::F32 => assert_eq!(
                bits(pool.f32_slice().unwrap()),
                bits(expected_pool.f32_slice().unwrap()),
                "F32 duplicate-slot mismatch"
            ),
            DType::Bf16 => assert_eq!(
                pool.bf16_slice().unwrap(),
                expected_pool.bf16_slice().unwrap(),
                "BF16 duplicate-slot mismatch"
            ),
            DType::Fp8E4M3 => assert_eq!(
                pool.fp8_slice().unwrap(),
                expected_pool.fp8_slice().unwrap(),
                "FP8 duplicate-slot mismatch"
            ),
            _ => unreachable!(),
        }

        // Out-of-range slot after a duplicate must fail with OutOfRange and leave pool untouched.
        let before_bytes = match dtype {
            DType::F32 => pool
                .f32_slice()
                .unwrap()
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
            DType::Bf16 => pool
                .bf16_slice()
                .unwrap()
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
            DType::Fp8E4M3 => pool.fp8_slice().unwrap().to_vec(),
            _ => unreachable!(),
        };
        let oob_slots = Tensor::from_u32(
            &[1, 1, (num_blocks * block_size) as u32, 2, 3, 4],
            &[6],
            &budget,
        )
        .unwrap();
        assert_range(be.paged_kv_cache_write(&mut pool, &src, &oob_slots));
        let after_bytes = match dtype {
            DType::F32 => pool
                .f32_slice()
                .unwrap()
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
            DType::Bf16 => pool
                .bf16_slice()
                .unwrap()
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
            DType::Fp8E4M3 => pool.fp8_slice().unwrap().to_vec(),
            _ => unreachable!(),
        };
        assert_eq!(
            before_bytes, after_bytes,
            "{dtype:?} pool mutated on OutOfRange"
        );
    }
}

#[test]
fn cached_attention_forward_with_bias_branched_and_all_masked() {
    let budget = Budget::new(64 * 1024 * 1024);
    let be = CpuBackend::with_threads(budget.clone(), 2).unwrap();
    let (b, tcap, h, hkv, d) = (1, 8, 4, 2, 8);
    let prefix_len = 2;
    let tq = 4; // 2 tokens in branch A (pos 2,3), 2 in branch B (pos 4,5)
    let kv_len = prefix_len + tq; // 6
    let make = |n: usize, seed: u64| -> Vec<f32> {
        (0..n)
            .map(|i| (((i as f32 + seed as f32 * 0.17) * 0.41).sin()) * 0.5)
            .collect()
    };

    let k_all = Tensor::from_f32(
        &make(b * kv_len * hkv * d, 8101),
        &[b, kv_len, hkv, d],
        &budget,
    )
    .unwrap();
    let v_all = Tensor::from_f32(
        &make(b * kv_len * hkv * d, 8102),
        &[b, kv_len, hkv, d],
        &budget,
    )
    .unwrap();
    let q_bthd = Tensor::from_f32(&make(b * tq * h * d, 8103), &[b, tq, h, d], &budget).unwrap();

    let mut kc = Tensor::zeros(&[b, tcap, hkv, d], DType::F32, &budget).unwrap();
    let mut vc = Tensor::zeros(&[b, tcap, hkv, d], DType::F32, &budget).unwrap();
    be.kv_cache_write(&mut kc, &k_all, 0).unwrap();
    be.kv_cache_write(&mut vc, &v_all, 0).unwrap();

    // Branched mask [1, 1, tq=4, kv_len=6]:
    // q0 (pos 2): prefix [0,1] + pos 2
    // q1 (pos 3): prefix [0,1] + pos 2,3
    // q2 (pos 4): prefix [0,1] + pos 4 (masks out branch A [2,3]!)
    // q3 (pos 5): all -inf (all-masked row -> 0.0)
    let mut bias_data = vec![f32::NEG_INFINITY; tq * kv_len];
    bias_data[..=2].fill(0.0);
    bias_data[kv_len..=kv_len + 3].fill(0.0);
    bias_data[2 * kv_len] = 0.0;
    bias_data[2 * kv_len + 1] = 0.0;
    bias_data[2 * kv_len + 4] = 0.0;
    let bias = Tensor::from_f32(&bias_data, &[1, 1, tq, kv_len], &budget).unwrap();

    // Default allow_neg_inf_bias = false refuses -inf.
    assert!(matches!(
        be.cached_attention_forward_with_bias(&q_bthd, &kc, &vc, kv_len, None, Some(&bias), false),
        Err(OjasError::NonFinite { .. })
    ));

    // Opt-in allow_neg_inf_bias = true succeeds and matches attention_forward.
    let got = be
        .cached_attention_forward_with_bias(&q_bthd, &kc, &vc, kv_len, None, Some(&bias), true)
        .unwrap();
    let q_bhtd = be.permute(&q_bthd, &[0, 2, 1, 3]).unwrap();
    let k_bhtd = be.permute(&k_all, &[0, 2, 1, 3]).unwrap();
    let v_bhtd = be.permute(&v_all, &[0, 2, 1, 3]).unwrap();
    let ref_bhtd = be
        .attention_forward(
            &q_bhtd,
            &k_bhtd,
            &v_bhtd,
            ojas_core::AttentionOpts {
                causal: true,
                bias: Some(&bias),
                allow_neg_inf_bias: true,
                ..ojas_core::AttentionOpts::default()
            },
        )
        .unwrap();
    let ref_bthd = be.permute(&ref_bhtd, &[0, 2, 1, 3]).unwrap();
    let want_f64: Vec<f64> = f(&ref_bthd).into_iter().map(f64::from).collect();
    assert_close("cached_attention_with_bias", &f(&got), &want_f64);

    // All-masked query q3 must be exact 0.0.
    let got_sl = f(&got);
    for head in 0..h {
        for c in 0..d {
            assert_eq!(got_sl[((3 * h + head) * d) + c], 0.0);
        }
    }

    // NaN and +inf still fail with NonFinite.
    for bad in [f32::NAN, f32::INFINITY] {
        let mut bad_data = bias_data.clone();
        bad_data[5] = bad;
        let bad_bias = Tensor::from_f32(&bad_data, &[1, 1, tq, kv_len], &budget).unwrap();
        assert!(matches!(
            be.cached_attention_forward_with_bias(
                &q_bthd,
                &kc,
                &vc,
                kv_len,
                None,
                Some(&bad_bias),
                true,
            ),
            Err(OjasError::NonFinite { .. })
        ));
    }
}
