//! Phase 0b of the UMA zero-copy wiring plan (kept outside this repository), narrowed: how much of a
//! Metal readback is copying beyond one host memcpy.
//!
//! Arms, each followed by the gradient scan's own consumer (a finiteness check and an f64 sum of
//! squares in host order, as `AdapterBank::scan` runs it):
//!
//! - `a0`: the floor. One host-to-host copy of the same bytes into a new vector, then the consumer.
//! - `a1`: today's read. `MetalBackend::download` of a resident device tensor (settle, `Cmd::Read`'s
//!   `to_vec`, decode into the host tensor, sync), then the consumer.
//! - `a1b`: `a1` again, run as its own arm. `a1` against `a1b` is the A/A floor: a gap between
//!   `a1` and `a0` smaller than the gap between `a1` and `a1b` is noise.
//!
//! `a1 - a0` bounds what a single-hop readback (plan 1d, arm A3) could save, without building it:
//! A3 still copies once from the mapping. If that bound is inside the A/A floor at product sizes,
//! 1d is not worth building. The lease arm (A4), the upload arms and the fence checks (T1, T2)
//! wait for tessl's `gp/w11-fence` merge, because they make and drop `SharedAlloc`s off the device
//! thread, which that merge changes.
//!
//! Nothing writes the device tensor between reads, so no arm waits on GPU work: this measures the
//! transfer, not the step. Ignored by default; run one size set per process under the machine
//! lock:
//!
//! ```text
//! cargo test --release -p ojas-metal --test uma_readback_bench -- --ignored --nocapture --test-threads=1
//! ```
//!
//! `OJAS_UMA_BENCH_REPS` sets the reps per arm (default 15, at least 3). Each sample is one `ROW`
//! line of JSON; a `SUMMARY` line per size and arm gives the minimum, median and maximum.
//!
//! `uma_readback_leaves` is the same comparison over the step's real gradient set: the 342 LoRA
//! leaves of Qwen3.5-2B at rank 16, read one by one as `AdapterBank::scan` reads them, with a
//! fourth arm `s0` that only scans host copies already in memory (the scan's own floor). Each
//! leaf is at most 98,304 f32, under the 1 MiB read piece, so each costs exactly one `Cmd::Read`;
//! the `COUNTS` line reports the read and sync waits and the readbacks one `a1` pass made. The
//! readback's share of a step is `a1 - s0` here, against the step wall of the 2B rows
//! (`bench/results/2026-11-29-uma-open-crossings`), which decides the plan's 1% rule
//! (the lend-host design plan (kept outside this repository), P0).

#![cfg(all(target_os = "macos", feature = "metal"))]

mod common;

use std::hint::black_box;
use std::time::Instant;

use common::*;
use ojas_core::{BackendCore, Tensor};
use ojas_metal::MetalBackend;

/// Sizes in bytes of f32: the plan's 1, 16, 66 and 170 MB, then product sizes.
const SIZES: &[(&str, usize)] = &[
    // One rank-16 LoRA A entry at 2B (16 x 2,048 f32).
    ("lora_entry", 16 * 2_048 * 4),
    // One logits row of the Qwen3.5 vocabulary.
    ("logits_row", 248_320 * 4),
    ("1MB", 1 << 20),
    ("16MB", 16 << 20),
    // The step's whole LoRA gradient set at 2B rank 16, as one tensor.
    ("grad_set", 62_521_344),
    ("66MB", 66 << 20),
    ("170MB", 170 << 20),
];

/// What `AdapterBank::scan` computes from each read: the f64 sum of squares in host order and the
/// largest magnitude's bits (which also says whether anything is non-finite).
fn consume(values: &[f32]) -> (f64, u32) {
    let mut acc = 0f64;
    let mut max_bits = 0u32;
    for &x in values {
        let w = f64::from(x);
        acc += w * w;
        max_bits = max_bits.max(x.to_bits() & 0x7fff_ffff);
    }
    (acc, max_bits)
}

fn a0(src: &[f32]) -> (f64, u32) {
    let mut copy = Vec::new();
    copy.try_reserve_exact(src.len())
        .unwrap_or_else(|e| panic!("a0 copy of {} values: {e}", src.len()));
    copy.extend_from_slice(src);
    consume(black_box(&copy))
}

fn a1(m: &MetalBackend, dev: &Tensor) -> (f64, u32) {
    let host = ok("download", m.download(dev));
    let lease = ok("host_view", host.host_view_window());
    consume(ok("as_f32", lease.as_f32()))
}

fn median(sorted: &[u128]) -> u128 {
    sorted[sorted.len() / 2]
}

#[test]
#[ignore = "bench: Phase 0b readback arms; run by hand under the machine lock"]
fn uma_readback_arms() {
    let reps: usize = std::env::var("OJAS_UMA_BENCH_REPS")
        .ok()
        .map(|v| v.parse().expect("OJAS_UMA_BENCH_REPS is a count"))
        .unwrap_or(15);
    assert!(reps >= 3, "OJAS_UMA_BENCH_REPS={reps}: at least 3");
    let m = metal();
    let arms = ["a0", "a1", "a1b"];
    for &(label, bytes) in SIZES {
        let n = bytes / 4;
        let src = values(n, 7, 1.0);
        let dev = up(&m, &host(&src, &[n]));
        ok("sync after upload", m.sync());
        // Every arm must see the same values, or it is not measuring the same read.
        let want = a0(&src);
        assert_eq!(a1(&m, &dev), want, "{label}: download changed the values");
        let mut samples: [Vec<u128>; 3] = Default::default();
        for rep in 0..reps {
            // Rotate which arm goes first, so no arm always follows the same one.
            for k in 0..arms.len() {
                let arm = (rep + k) % arms.len();
                let t0 = Instant::now();
                let got = match arm {
                    0 => a0(&src),
                    _ => a1(&m, &dev),
                };
                let ns = t0.elapsed().as_nanos();
                assert_eq!(got, want, "{label} {}: values changed", arms[arm]);
                samples[arm].push(ns);
                println!(
                    "ROW {{\"size\":\"{label}\",\"bytes\":{bytes},\"arm\":\"{}\",\"rep\":{rep},\"slot\":{k},\"ns\":{ns}}}",
                    arms[arm]
                );
            }
        }
        for (arm, s) in arms.iter().zip(samples.iter_mut()) {
            s.sort_unstable();
            println!(
                "SUMMARY {{\"size\":\"{label}\",\"bytes\":{bytes},\"arm\":\"{arm}\",\"n\":{},\"min_ns\":{},\"median_ns\":{},\"max_ns\":{}}}",
                s.len(),
                s[0],
                median(s),
                s[s.len() - 1]
            );
        }
        drop(dev);
        ok("sync after free", m.sync());
    }
}

/// Element counts of the 342 LoRA leaves of Qwen3.5-2B-Base at rank 16, layer by layer (the order
/// of kinds within a layer is not the bank's, which a sum does not see): each adapted kind's A
/// `[r, in]`, then one B leaf `[part, r]` per output part (GDN QKV has three,
/// attention Q two). Dimensions from the snapshot's `config.json` (revision `b1485b2`): hidden
/// 2,048, intermediate 6,144, 24 layers with full attention every fourth, 8 query and 2 key-value
/// heads of 256, 16 linear-attention heads of 128 for keys and values.
fn lora_2b_leaves() -> Vec<usize> {
    let (r, d, f) = (16usize, 2_048usize, 6_144usize);
    let (q, kv, hv, gdn) = (8 * 256, 2 * 256, 16 * 128, 16 * 128);
    let mut leaves = Vec::new();
    let mut site = |inn: usize, parts: &[usize]| {
        leaves.push(r * inn);
        leaves.extend(parts.iter().map(|p| p * r));
    };
    for layer in 0..24 {
        if layer % 4 == 3 {
            site(d, &[q, q]);
            site(d, &[kv]);
            site(d, &[kv]);
            site(q, &[d]);
        } else {
            site(d, &[gdn, gdn, hv]);
            site(d, &[hv]);
            site(hv, &[d]);
        }
        site(d, &[f]);
        site(d, &[f]);
        site(f, &[d]);
    }
    leaves
}

#[test]
#[ignore = "bench: Phase 0b readback over the 2B LoRA leaves; run by hand under the machine lock"]
fn uma_readback_leaves() {
    let reps: usize = std::env::var("OJAS_UMA_BENCH_REPS")
        .ok()
        .map(|v| v.parse().expect("OJAS_UMA_BENCH_REPS is a count"))
        .unwrap_or(15);
    assert!(reps >= 3, "OJAS_UMA_BENCH_REPS={reps}: at least 3");
    let sizes = lora_2b_leaves();
    // The measured 2B gradient set (bench/results/2026-11-29-uma-open-crossings): if the
    // dimensions above are wrong, this bench is not measuring the step's readback.
    assert_eq!(sizes.len(), 342, "leaf count");
    assert_eq!(sizes.iter().sum::<usize>(), 15_630_336, "LoRA values");
    assert!(
        sizes.iter().all(|&n| n * 4 <= 1 << 20),
        "a leaf spans read pieces"
    );
    let m = metal();
    let hosts: Vec<Vec<f32>> = sizes
        .iter()
        .enumerate()
        .map(|(i, &n)| values(n, 11 + i as u64, 1e-3))
        .collect();
    let devs: Vec<Tensor> = hosts.iter().map(|v| up(&m, &host(v, &[v.len()]))).collect();
    ok("sync after upload", m.sync());

    // Each arm folds every leaf into one running f64 sum and one largest magnitude, as the scan
    // does across entries.
    let fold = |acc: (f64, u32), leaf: (f64, u32)| (acc.0 + leaf.0, acc.1.max(leaf.1));
    let s0 = || hosts.iter().map(|v| consume(v)).fold((0.0, 0), fold);
    let a0_leaves = || hosts.iter().map(|v| a0(v)).fold((0.0, 0), fold);
    let a1_leaves = || devs.iter().map(|d| a1(&m, d)).fold((0.0, 0), fold);
    let want = s0();
    assert_eq!(a0_leaves(), want, "the memcpy arm changed the values");

    let waits = m.wait_counts();
    let readbacks = m.budget().device_readbacks();
    assert_eq!(a1_leaves(), want, "download changed the values");
    let after = m.wait_counts();
    let after_rb = m.budget().device_readbacks();
    println!(
        "COUNTS {{\"leaves\":{},\"read_waits\":{},\"sync_waits\":{},\"readbacks\":{},\"readback_bytes\":{}}}",
        sizes.len(),
        after.read - waits.read,
        after.sync - waits.sync,
        after_rb.0 - readbacks.0,
        after_rb.1 - readbacks.1
    );

    let arms = ["s0", "a0", "a1", "a1b"];
    let mut samples: [Vec<u128>; 4] = Default::default();
    for rep in 0..reps {
        for k in 0..arms.len() {
            let arm = (rep + k) % arms.len();
            let t0 = Instant::now();
            let got = match arm {
                0 => s0(),
                1 => a0_leaves(),
                _ => a1_leaves(),
            };
            let ns = t0.elapsed().as_nanos();
            assert_eq!(got, want, "leaves {}: values changed", arms[arm]);
            samples[arm].push(ns);
            println!(
                "ROW {{\"size\":\"lora_2b_leaves\",\"bytes\":{},\"arm\":\"{}\",\"rep\":{rep},\"slot\":{k},\"ns\":{ns}}}",
                15_630_336 * 4,
                arms[arm]
            );
        }
    }
    for (arm, s) in arms.iter().zip(samples.iter_mut()) {
        s.sort_unstable();
        println!(
            "SUMMARY {{\"size\":\"lora_2b_leaves\",\"arm\":\"{arm}\",\"n\":{},\"min_ns\":{},\"median_ns\":{},\"max_ns\":{}}}",
            s.len(),
            s[0],
            median(s),
            s[s.len() - 1]
        );
    }
}
