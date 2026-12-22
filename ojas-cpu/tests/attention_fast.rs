//! Causal SDPA under `Numerics::Fast`, where more than 64 positions take the
//! blocked GEMM kernel (`ojas-cpu/src/attn/flash.rs`): parity with `Exact`
//! and with an f64 reference, thread-count invariance, refusal of NaN and
//! infinity before any budget charge, and a budget that is taken before the
//! kernel allocates, refuses cleanly one byte short, and covers the heap.
//!
//! A counting global allocator (this test binary only) measures the heap
//! high-water mark, as in `redteam_linear_heap.rs`, so every test here holds
//! [`SERIAL`]: a parity test allocating on another thread would show up in a
//! heap measurement.

mod common;

use std::sync::{Mutex, MutexGuard};

use common::{bits, SplitMix64};
use ojas_core::{BackendCore, BackendModule, Budget, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_test_support::PeakAlloc;

#[global_allocator]
static ALLOC: PeakAlloc = PeakAlloc::new();

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|p| p.into_inner())
}

const HUGE: u64 = 1 << 40;
/// Pool batch bookkeeping, result slots, `Arc` headers, per-row scale
/// vectors and error strings, which do not grow with the tensors.
const SLACK: usize = 64 << 10;

fn backend(threads: usize, numerics: Numerics) -> CpuBackend {
    CpuBackend::with_threads(Budget::new(HUGE), threads)
        .unwrap()
        .with_numerics(numerics)
}

/// Inputs live on their own unbounded budget, so a backend's budget sees
/// only what the op charges.
fn tensor(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_f32(values, shape, &Budget::new(u64::MAX)).unwrap()
}

/// `[q, k, v, grad_y]` values and their `[B, H, T, D]` shape.
struct Fixture {
    shape: [usize; 4],
    values: [Vec<f32>; 4],
}

impl Fixture {
    fn new(shape: [usize; 4], seed: u64, amplitude: f32) -> Self {
        let n: usize = shape.iter().product();
        let mut rng = SplitMix64(seed);
        let values = [
            rng.vec(n, amplitude),
            rng.vec(n, amplitude),
            rng.vec(n, 1.0),
            rng.vec(n, 1.0),
        ];
        Self { shape, values }
    }

    fn tensors(&self) -> [Tensor; 4] {
        [0, 1, 2, 3].map(|i| tensor(&self.values[i], &self.shape))
    }

    fn tag(&self) -> String {
        format!("{:?}", self.shape)
    }
}

/// `[y, grad_q, grad_k, grad_v]`.
type Outs = [Vec<f32>; 4];

fn run(be: &CpuBackend, t: &[Tensor; 4]) -> Outs {
    let y = be
        .causal_sdpa_forward(&t[0], &t[1], &t[2], None)
        .map(|(y, _)| y)
        .unwrap();
    let (gq, gk, gv) = be
        .causal_sdpa_backward_recompute(&t[0], &t[1], &t[2], &t[3], None)
        .unwrap();
    [y, gq, gk, gv].map(|x| x.to_f32_vec().unwrap())
}

/// f64 causal SDPA forward and backward of one `[time, dim]` head, written
/// from the definition: `S = scale·QKᵀ` masked to `j <= t`, `P = softmax(S)`,
/// `Y = PV`, `dP = dY·Vᵀ`, `dS = P∘(dP - rowsum(P∘dP))`,
/// `dQ = scale·dS·K`, `dK = scale·dSᵀ·Q`, `dV = Pᵀ·dY`. Also returns the
/// largest `|S|` over the causal pairs.
fn reference_head(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    time: usize,
    dim: usize,
) -> ([Vec<f64>; 4], f64) {
    let scale = 1.0 / (dim as f64).sqrt();
    let at = |x: &[f32], r: usize, c: usize| f64::from(x[r * dim + c]);
    let mut y = vec![0.0; time * dim];
    let mut gq = vec![0.0; time * dim];
    let mut gk = vec![0.0; time * dim];
    let mut gv = vec![0.0; time * dim];
    let mut p = vec![0.0f64; time];
    let mut dp = vec![0.0f64; time];
    let mut spread = 0.0f64;
    for t in 0..time {
        let mut max = f64::NEG_INFINITY;
        for (j, pj) in p.iter_mut().enumerate().take(t + 1) {
            let s: f64 = (0..dim).map(|c| at(q, t, c) * at(k, j, c)).sum::<f64>() * scale;
            *pj = s;
            max = max.max(s);
            spread = spread.max(s.abs());
        }
        let mut sum = 0.0;
        for pj in p.iter_mut().take(t + 1) {
            *pj = (*pj - max).exp();
            sum += *pj;
        }
        for pj in p.iter_mut().take(t + 1) {
            *pj /= sum;
        }
        let mut delta = 0.0;
        for (j, (dpj, &pj)) in dp.iter_mut().zip(&p).enumerate().take(t + 1) {
            *dpj = (0..dim).map(|c| at(g, t, c) * at(v, j, c)).sum();
            delta += pj * *dpj;
        }
        for j in 0..=t {
            let ds = p[j] * (dp[j] - delta) * scale;
            for c in 0..dim {
                y[t * dim + c] += p[j] * at(v, j, c);
                gq[t * dim + c] += ds * at(k, j, c);
                gk[j * dim + c] += ds * at(q, t, c);
                gv[j * dim + c] += p[j] * at(g, t, c);
            }
        }
    }
    ([y, gq, gk, gv], spread)
}

/// [`reference_head`] for every head, heads spread over OS threads.
fn reference(f: &Fixture) -> ([Vec<f64>; 4], f64) {
    let [b, h, time, dim] = f.shape;
    let stride = time * dim;
    let heads = b * h;
    let per_head: Vec<([Vec<f64>; 4], f64)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..heads)
            .map(|head| {
                let span = head * stride..(head + 1) * stride;
                let [q, k, v, g] = [0, 1, 2, 3].map(|i| &f.values[i][span.clone()]);
                scope.spawn(move || reference_head(q, k, v, g, time, dim))
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut out: [Vec<f64>; 4] = Default::default();
    let mut spread = 0.0f64;
    for (head, s) in per_head {
        spread = spread.max(s);
        for (o, part) in out.iter_mut().zip(head) {
            o.extend(part);
        }
    }
    (out, spread)
}

/// `max |got - want| / max(MIN_POSITIVE, max |want|)`. A NaN or infinity on
/// either side, a length mismatch or an all-zero reference panics naming `what`,
/// except where `zero_reference` says the test intends the reference to be zero
/// (then an all-zero reference is accepted, and any nonzero got value still
/// divides by MIN_POSITIVE and fails, as before).
fn rel_err(what: &str, got: &[f32], want: &[f64], zero_reference: bool) -> f64 {
    let measured = if zero_reference {
        ojas_test_support::close::compare_zero_reference(got, want)
    } else {
        ojas_test_support::close::compare(got, want)
    };
    match measured {
        Ok(c) => c.max_abs_err / c.ref_peak.max(f64::MIN_POSITIVE),
        Err(refusal) => panic!("{what}: {refusal}"),
    }
}

const NAMES: [&str; 4] = ["y", "grad_q", "grad_k", "grad_v"];

/// Bound for Fast against the f64 reference, relative to the largest
/// reference magnitude of each output, plus [`PER_SCORE`] per unit of the
/// largest `|score|`. Measured on aarch64 with scores within about 2: at
/// most 9.1e-7 (the per-row kernel at T = 256), 6.3e-7 on the blocked one.
const TOL_F64: f64 = 2e-6;
/// Both kernels round each score to f32, an error of `|s|·2^-24` that the
/// exponential turns into a relative weight error of the same size; the
/// f64 reference does not. Measured 4.5e-6 for Fast and Exact alike at
/// `[1, 2, 1024, 64]` with scores up to about 27.
const PER_SCORE: f64 = 2e-7;
/// Exact's own distance from f64 grows with `T` (one f32 sum over up to
/// `T` keys); measured at most 2.1e-6, at `[1, 12, 1024, 128]` grad_k.
const TOL_EXACT_F64: f64 = 4e-6;
/// Where summation rather than score rounding dominates (scores within
/// [`NO_WORSE_MAX_SCORE`]), Fast may be less accurate than Exact by at most
/// this much (relative to the f64 magnitude); chunked Exact accumulation
/// reduces Exact's own drift to ~5.0e-7 while Fast blocked GEMM sits at
/// ~1.0e-6 at `[1, 1, 256, 128]` (still well within `TOL_F64 = 2e-6`). With
/// peaked scores both sit at the rounding floor (Fast 5.7e-6, Exact 4.2e-6 at
/// `[2, 3, 300, 128]`, scores up to 30) and only the bound above holds.
const NO_WORSE: f64 = 7e-7;
const NO_WORSE_MAX_SCORE: f64 = 4.0;
/// Bound for Fast against Exact, relative to the largest Exact magnitude:
/// the bound `numerics.rs` states for attention, over the lengths it covers
/// (`T <= 520`). At `T = 1024` the gap is Exact's own drift (Fast is within
/// [`TOL_F64`] of f64 and closer to it than Exact), measured at most 2.1e-6.
const TOL_EXACT: f64 = 2e-6;
const TOL_EXACT_MAX_T: usize = 520;

#[test]
fn fast_matches_exact_and_f64_across_the_kernel_cutoff() {
    let _serial = serial();
    let fast = backend(18, Numerics::Fast);
    let exact = backend(18, Numerics::Exact);
    let mut cases: Vec<Fixture> = Vec::new();
    let mut seed = 0xa77e_0000u64;
    for &time in &[1usize, 17, 64, 65, 255, 256, 257, 1024] {
        for &dim in &[64usize, 128] {
            for &heads in &[1usize, 12] {
                seed += 1;
                cases.push(Fixture::new([1, heads, time, dim], seed, 1.0));
            }
        }
    }
    // Peaked rows: scores spread over tens of units, so most weights are
    // deep in the exponential's tail and the row maximum dominates.
    cases.push(Fixture::new([1, 2, 1024, 64], 0xbeef, 4.0));
    cases.push(Fixture::new([2, 3, 300, 128], 0xfeed, 4.0));
    let mut worst = [0.0f64; 2];
    for f in &cases {
        let t = f.tensors();
        let (want, spread) = reference(f);
        let got_fast = run(&fast, &t);
        let got_exact = run(&exact, &t);
        let rounding = PER_SCORE * spread;
        for i in 0..4 {
            let what = format!("{} {}", f.tag(), NAMES[i]);
            assert!(
                got_fast[i].iter().all(|v| v.is_finite()),
                "{what}: non-finite Fast output"
            );
            // At T = 1 the causal softmax is the single weight 1, so dS = 0
            // and grad_q and grad_k are exactly zero by construction.
            let zero_by_construction =
                f.shape[2] == 1 && (NAMES[i] == "grad_q" || NAMES[i] == "grad_k");
            if zero_by_construction {
                assert!(
                    want[i].iter().all(|&w| w == 0.0),
                    "{what}: the T = 1 reference is not zero"
                );
            }
            let fast_f64 = rel_err(
                &format!("{what} Fast vs f64"),
                &got_fast[i],
                &want[i],
                zero_by_construction,
            );
            let exact_f64 = rel_err(
                &format!("{what} Exact vs f64"),
                &got_exact[i],
                &want[i],
                zero_by_construction,
            );
            let exact_as_f64: Vec<f64> = got_exact[i].iter().map(|&v| f64::from(v)).collect();
            let fast_exact = rel_err(
                &format!("{what} Fast vs Exact"),
                &got_fast[i],
                &exact_as_f64,
                zero_by_construction,
            );
            worst[0] = worst[0].max(fast_f64);
            worst[1] = worst[1].max(fast_exact);
            println!(
                "{what}: fast-f64 {fast_f64:.2e} exact-f64 {exact_f64:.2e} \
                 fast-exact {fast_exact:.2e} max|s| {spread:.1}"
            );
            let tol = TOL_F64 + rounding;
            assert!(
                fast_f64 <= tol,
                "{what}: Fast vs f64 {fast_f64:e} > {tol:e}"
            );
            let tol = TOL_EXACT_F64 + rounding;
            assert!(
                exact_f64 <= tol,
                "{what}: Exact vs f64 {exact_f64:e} > {tol:e}"
            );
            if spread <= NO_WORSE_MAX_SCORE {
                assert!(
                    fast_f64 <= exact_f64 + NO_WORSE,
                    "{what}: Fast {fast_f64:e} is further from f64 than Exact {exact_f64:e}"
                );
            }
            if f.shape[2] <= TOL_EXACT_MAX_T {
                let tol = TOL_EXACT + rounding;
                assert!(
                    fast_exact <= tol,
                    "{what}: Fast vs Exact {fast_exact:e} > {tol:e}"
                );
            }
        }
    }
    println!(
        "worst fast-f64 {:.2e} fast-exact {:.2e}",
        worst[0], worst[1]
    );
}

/// Under Numerics::Fast the unified blocked GEMM engine runs at every
/// sequence length (including short sequences <= 256), while remaining
/// thread-count deterministic.
#[test]
fn fast_takes_the_blocked_kernel_across_all_sequence_lengths() {
    let _serial = serial();
    let fast1 = backend(1, Numerics::Fast);
    let fast7 = backend(7, Numerics::Fast);
    let exact = backend(7, Numerics::Exact);
    for time in [32usize, 128, 256, 257, 1024] {
        let f = Fixture::new([1, 2, time, 64], 0x5eed + time as u64, 1.0);
        let t = f.tensors();
        let (a1, a7, b) = (run(&fast1, &t), run(&fast7, &t), run(&exact, &t));
        // Thread-count bit-identical under Fast:
        for i in 0..4 {
            assert_eq!(
                bits(&a1[i]),
                bits(&a7[i]),
                "T = {time} {}: 1 vs 7 threads differed",
                NAMES[i]
            );
        }
        // Blocked GEMM uses exp2_sub_scaled + SIMD GEMM, so its bits differ from Exact:
        let same = (0..4).all(|i| bits(&a7[i]) == bits(&b[i]));
        assert!(!same, "T = {time}: expected blocked GEMM to run under Fast");
    }
}

#[test]
fn fast_bits_do_not_depend_on_the_thread_count() {
    let _serial = serial();
    let fixtures = [
        Fixture::new([1, 12, 1024, 64], 0x7001, 1.0),
        Fixture::new([1, 1, 257, 128], 0x7002, 1.0),
        Fixture::new([2, 3, 300, 64], 0x7003, 4.0),
        Fixture::new([1, 2, 640, 128], 0x7004, 1.0),
    ];
    for f in &fixtures {
        let t = f.tensors();
        let want = run(&backend(1, Numerics::Fast), &t);
        for threads in [2usize, 7, 18] {
            let got = run(&backend(threads, Numerics::Fast), &t);
            for i in 0..4 {
                assert!(
                    bits(&got[i]) == bits(&want[i]),
                    "{} {}: {threads} threads differ from 1",
                    f.tag(),
                    NAMES[i]
                );
            }
        }
        // And the same backend twice.
        let be = backend(18, Numerics::Fast);
        assert!(run(&be, &t)
            .iter()
            .zip(&want)
            .all(|(a, b)| bits(a) == bits(b)));
    }
}

fn assert_nonfinite<T: std::fmt::Debug>(what: &str, r: Result<T, OjasError>) {
    assert!(
        matches!(r, Err(OjasError::NonFinite { .. })),
        "{what}: {r:?}"
    );
}

/// A NaN or infinity in any operand is refused as `NonFinite` on a budget
/// with no room at all: validation runs before the first charge.
#[test]
fn nan_and_inf_are_refused_before_any_charge() {
    let _serial = serial();
    let shape = [1usize, 2, 300, 64];
    let f = Fixture::new(shape, 0x0bad, 1.0);
    let rows = [1usize, 2, 300];
    // q, k, v, the forward's output and lse (from a backend with room),
    // and the output gradient.
    let clean: Vec<Vec<f32>> = {
        let t = f.tensors();
        let (y, lse) = backend(1, Numerics::Fast)
            .causal_sdpa_forward(&t[0], &t[1], &t[2], None)
            .unwrap();
        let mut v = f.values[..3].to_vec();
        v.push(y.to_f32_vec().unwrap());
        v.push(lse.to_f32_vec().unwrap());
        v.push(f.values[3].clone());
        v
    };
    let shapes = [&shape[..], &shape, &shape, &shape, &rows, &shape];
    for threads in [1usize, 7] {
        let be = CpuBackend::with_threads(Budget::new(0), threads).unwrap();
        assert_eq!(be.numerics(), Numerics::Fast);
        for which in 0..6 {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut values = clean.clone();
                let at = values[which].len() / 2 + which;
                values[which][at] = bad;
                let t: Vec<Tensor> = values
                    .iter()
                    .zip(shapes)
                    .map(|(v, s)| tensor(v, s))
                    .collect();
                let what = format!("threads {threads} operand {which} = {bad}");
                if which < 3 {
                    assert_nonfinite(&what, be.causal_sdpa_forward(&t[0], &t[1], &t[2], None));
                }
                assert_nonfinite(
                    &what,
                    be.causal_sdpa_backward(&t[0], &t[1], &t[2], &t[3], &t[4], &t[5], None),
                );
                assert_eq!(be.budget().live_bytes().unwrap(), 0, "{what}");
            }
        }
    }
}

/// Finite inputs whose scores overflow are refused by the blocked kernel
/// itself, and the refusal releases every charge.
#[test]
fn overflowing_scores_are_refused_and_release_their_charge() {
    let _serial = serial();
    let shape = [1usize, 3, 300, 64];
    let n: usize = shape.iter().product();
    let huge = tensor(&vec![3.0e19f32; n], &shape);
    let small = tensor(&SplitMix64(9).vec(n, 1.0), &shape);
    // A finite saved output and lse: the backward's own scores overflow.
    let lse = tensor(&vec![0.0f32; 3 * 300], &[1, 3, 300]);
    for threads in [1usize, 7] {
        let be = backend(threads, Numerics::Fast);
        assert_nonfinite("fwd", be.causal_sdpa_forward(&huge, &huge, &small, None));
        assert_nonfinite(
            "bwd",
            be.causal_sdpa_backward(&huge, &huge, &small, &small, &lse, &small, None),
        );
        assert_eq!(be.budget().live_bytes().unwrap(), 0);
    }
}

type Op<'a> = &'a dyn Fn(&CpuBackend) -> Result<Vec<Tensor>, OjasError>;

/// `op` with exactly `room` bytes free on the backend budget. A success
/// leaves exactly its outputs charged; a refusal is `CapacityExceeded` and
/// leaves nothing charged.
fn with_room(be: &CpuBackend, room: u64, op: Op<'_>) -> Option<Vec<Vec<u32>>> {
    let budget = be.budget();
    assert_eq!(budget.live_bytes().unwrap(), 0, "budget not idle");
    let held = HUGE - room;
    let filler = budget.try_reserve(held).unwrap();
    let out = match op(be) {
        Ok(outputs) => {
            let bytes: u64 = outputs
                .iter()
                .map(|t| 4 * t.num_elements().unwrap() as u64)
                .sum();
            assert_eq!(budget.live_bytes().unwrap(), held + bytes, "room {room}");
            Some(
                outputs
                    .iter()
                    .map(|t| {
                        t.to_f32_vec()
                            .unwrap()
                            .iter()
                            .map(|v| v.to_bits())
                            .collect()
                    })
                    .collect(),
            )
        }
        Err(OjasError::CapacityExceeded { .. }) => {
            assert_eq!(
                budget.live_bytes().unwrap(),
                held,
                "room {room}: refusal leaked"
            );
            None
        }
        Err(err) => panic!("room {room}: unexpected {err:?}"),
    };
    drop(filler);
    assert_eq!(budget.live_bytes().unwrap(), 0);
    out
}

/// Smallest room `op` accepts.
fn charged_peak(be: &CpuBackend, op: Op<'_>) -> u64 {
    let mut hi = 1u64 << 20;
    while with_room(be, hi, op).is_none() {
        hi *= 2;
        assert!(hi < HUGE, "refused with {hi} bytes of room");
    }
    let mut lo = 0u64;
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if with_room(be, mid, op).is_some() {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

/// Heap high-water growth while `op` runs once, outputs included.
fn heap_peak(be: &CpuBackend, op: Op<'_>) -> usize {
    ALLOC.measure(|| op(be).unwrap()).1
}

/// For forward and backward, Exact and Fast, 1 and 7 threads: the heap
/// peak stays within the charged peak (plus [`SLACK`]), one byte less room
/// is a clean refusal, and every room from the peak up gives the same bits.
#[test]
fn sdpa_budget_is_sharp_balanced_and_covers_the_heap() {
    let _serial = serial();
    let mut failures = Vec::new();
    for shape in [[1usize, 4, 300, 64], [1, 12, 1024, 64]] {
        let f = Fixture::new(shape, 0x4ea9 + shape[2] as u64, 1.0);
        let t = f.tensors();
        let fwd = |be: &CpuBackend| {
            be.causal_sdpa_forward(&t[0], &t[1], &t[2], None)
                .map(|(y, _)| y)
                .map(|y| vec![y])
        };
        let bwd = |be: &CpuBackend| {
            be.causal_sdpa_backward_recompute(&t[0], &t[1], &t[2], &t[3], None)
                .map(|(a, b, c)| vec![a, b, c])
        };
        for threads in [1usize, 7] {
            for numerics in [Numerics::Exact, Numerics::Fast] {
                let be = backend(threads, numerics);
                for (dir, op) in [("forward", &fwd as Op<'_>), ("backward", &bwd as Op<'_>)] {
                    let what = format!("{dir} {} threads {threads} {numerics:?}", f.tag());
                    // Warm the pool so worker spawns are not counted.
                    let full = with_room(&be, HUGE, op).expect("refused with the whole budget");
                    let peak = charged_peak(&be, op);
                    assert!(
                        with_room(&be, peak - 1, op).is_none(),
                        "{what}: peak - 1 accepted"
                    );
                    for room in [peak, peak + 1, peak + 4096] {
                        let got = with_room(&be, room, op)
                            .unwrap_or_else(|| panic!("{what}: refused at {room} >= {peak}"));
                        assert!(got == full, "{what}: bits depend on the budget");
                    }
                    let heap = heap_peak(&be, op);
                    println!("{what}: heap peak {heap} bytes, charged peak {peak} bytes");
                    if heap > peak as usize + SLACK {
                        failures.push(format!("{what}: heap {heap} > charged {peak}"));
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "uncharged heap growth:\n{}",
        failures.join("\n")
    );
}

#[test]
fn general_attention_fast_gqa_is_deterministic_across_threads_and_adaptive_on_short_seq() {
    let _serial = serial();
    let fast1 = backend(1, Numerics::Fast);
    let fast4 = backend(4, Numerics::Fast);
    let exact = backend(4, Numerics::Exact);

    for (b, h, hkv, tq, tk, d, causal) in [
        (2usize, 6usize, 2usize, 1usize, 1usize, 32usize, false),
        (2, 6, 2, 7, 13, 32, false),
        (2, 6, 2, 16, 16, 64, true),
        (1, 8, 2, 48, 80, 64, false),
    ] {
        let mut s = 0x5150_u64 + (tq * 31 + tk * 17 + d) as u64;
        let mut mk = |shape: &[usize]| -> Tensor {
            let n: usize = shape.iter().product();
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                let x = ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
                v.push(x * 0.5);
            }
            Tensor::from_f32(&v, shape, &Budget::new(HUGE)).unwrap()
        };
        let q = mk(&[b, h, tq, d]);
        let k = mk(&[b, hkv, tk, d]);
        let v = mk(&[b, hkv, tk, d]);
        let gy = mk(&[b, h, tq, d]);
        let opts = ojas_core::AttentionOpts {
            causal,
            ..ojas_core::AttentionOpts::default()
        };

        let (y1, lse1) = fast1.attention_forward_saving(&q, &k, &v, opts).unwrap();
        let g1 = fast1
            .attention_backward(&q, &k, &v, &y1, &lse1, &gy, opts, false)
            .unwrap();
        let (y4, lse4) = fast4.attention_forward_saving(&q, &k, &v, opts).unwrap();
        let g4 = fast4
            .attention_backward(&q, &k, &v, &y4, &lse4, &gy, opts, false)
            .unwrap();

        // Bit-identical across thread counts under Numerics::Fast.
        assert_eq!(y1.f32_slice().unwrap(), y4.f32_slice().unwrap());
        assert_eq!(lse1.f32_slice().unwrap(), lse4.f32_slice().unwrap());
        assert_eq!(g1.q.f32_slice().unwrap(), g4.q.f32_slice().unwrap());
        assert_eq!(g1.k.f32_slice().unwrap(), g4.k.f32_slice().unwrap());
        assert_eq!(g1.v.f32_slice().unwrap(), g4.v.f32_slice().unwrap());

        // Close to Numerics::Exact.
        let (ye, lsee) = exact.attention_forward_saving(&q, &k, &v, opts).unwrap();
        let ge = exact
            .attention_backward(&q, &k, &v, &ye, &lsee, &gy, opts, false)
            .unwrap();
        for (name, got, want) in [
            ("y", y4.f32_slice().unwrap(), ye.f32_slice().unwrap()),
            ("dq", g4.q.f32_slice().unwrap(), ge.q.f32_slice().unwrap()),
            ("dk", g4.k.f32_slice().unwrap(), ge.k.f32_slice().unwrap()),
            ("dv", g4.v.f32_slice().unwrap(), ge.v.f32_slice().unwrap()),
        ] {
            let max_diff = got
                .iter()
                .zip(want.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "[{b},{h}/{hkv},{tq},{tk},{d}] causal={causal} {name}: max_diff={max_diff}"
            );
        }
    }
}

#[test]
fn general_attention_fast_budget_enforces_capacity_exceeded() {
    let _serial = serial();
    let setup = backend(4, Numerics::Fast);
    let be = backend(4, Numerics::Fast);
    let f = Fixture::new([1, 4, 64, 64], 0x9911, 1.0);
    let t = f.tensors();
    let opts = ojas_core::AttentionOpts::default();
    let (y, lse) = setup
        .attention_forward_saving(&t[0], &t[1], &t[2], opts)
        .unwrap();

    // Forward with tiny budget must fail cleanly with CapacityExceeded.
    let fwd_op = |b: &CpuBackend| {
        b.attention_forward(&t[0], &t[1], &t[2], opts)
            .map(|o| vec![o])
    };
    assert!(with_room(&be, 128, &fwd_op).is_none());

    // Backward with tiny budget must fail cleanly with CapacityExceeded.
    let bwd_op = |b: &CpuBackend| {
        b.attention_backward(&t[0], &t[1], &t[2], &y, &lse, &t[3], opts, false)
            .map(|g| vec![g.q, g.k, g.v])
    };
    assert!(with_room(&be, 128, &bwd_op).is_none());
}

/// Numerics parity gate for the unified `Numerics::Fast` blocked GEMM engine
/// against `Numerics::Exact` across all converged kernel paths:
/// - opt-in `-inf` bias masking (partial and all-`-inf` masked rows, forward +
///   backward + `bias_grad`, plus default refusal when `allow_neg_inf_bias = false`),
/// - pre-scaled Q large-magnitude score recovery (`q · k` overflows `f32` while
///   `(q · k) * scale` is finite) and fail-closed overflow refusal,
/// - causal+window, symmetric radius, `key_lens` dead rows, `cu_seqlens` packed
///   segments, cross-attention (`Tq != Tk`), GQA, and broadcast bias layouts,
/// - bit-identical output and gradients across 1 vs 4 threads.
#[test]
fn fast_general_attention_numerics_parity_gate() {
    use ojas_core::{AttentionOpts, OjasError};

    let _serial = serial();
    let fast1 = backend(1, Numerics::Fast);
    let fast4 = backend(4, Numerics::Fast);
    let exact = backend(4, Numerics::Exact);

    let mk = |shape: &[usize], seed: u64, scale: f32| -> Tensor {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let n: usize = shape.iter().product();
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let x = ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
            v.push(x * scale);
        }
        Tensor::from_f32(&v, shape, &Budget::new(HUGE)).unwrap()
    };

    let assert_close = |label: &str, got: &[f32], want: &[f32], tol: f32| {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        let mut worst = 0.0f32;
        for (&a, &b) in got.iter().zip(want.iter()) {
            assert!(
                a.is_finite() && b.is_finite(),
                "{label}: non-finite ({a}, {b})"
            );
            worst = worst.max((a - b).abs());
        }
        assert!(worst <= tol, "{label}: max_diff {worst} > {tol}");
    };

    // 1. Opt-in `-inf` bias masking (partial + all-`-inf` rows) across broadcast
    //    layouts, forward + backward + bias_grad + default refusal.
    {
        let (b, h, hkv, tq, tk, d) = (2usize, 4usize, 2usize, 10usize, 12usize, 16usize);
        let q = mk(&[b, h, tq, d], 0x101, 0.5);
        let k = mk(&[b, hkv, tk, d], 0x102, 0.5);
        let v = mk(&[b, hkv, tk, d], 0x103, 0.5);
        let gy = mk(&[b, h, tq, d], 0x104, 0.5);

        for (tag, bshape) in [
            ("full", [b, h, tq, tk]),
            ("shared", [1, 1, tq, tk]),
            ("head_row", [1, h, 1, tk]),
        ] {
            let [bb, bh, bq, bk] = bshape;
            let mut bdata = vec![0.0f32; bb * bh * bq * bk];
            for (idx, slot) in bdata.iter_mut().enumerate() {
                let row = (idx / bk) % bq;
                let col = idx % bk;
                *slot = if bq > 1 && row == bq - 1 {
                    // Entire last query row masked with `-inf`.
                    f32::NEG_INFINITY
                } else if (row + col) % 3 == 0 && col != 1 {
                    f32::NEG_INFINITY
                } else {
                    ((idx % 7) as f32 - 3.0) * 0.1
                };
            }
            let bias = Tensor::from_f32(&bdata, &bshape, &Budget::new(HUGE)).unwrap();

            // Default (`allow_neg_inf_bias = false`) must refuse `-inf` in bias.
            let default_opts = AttentionOpts {
                bias: Some(&bias),
                ..AttentionOpts::default()
            };
            assert!(
                matches!(
                    fast1.attention_forward(&q, &k, &v, default_opts),
                    Err(OjasError::NonFinite {
                        op: "attention_forward"
                    })
                ),
                "neg_inf default refusal ({tag})"
            );

            // Opt-in (`allow_neg_inf_bias = true`) must match Exact and be thread-deterministic.
            let opts = AttentionOpts {
                bias: Some(&bias),
                allow_neg_inf_bias: true,
                ..AttentionOpts::default()
            };
            let (y1, lse1) = fast1.attention_forward_saving(&q, &k, &v, opts).unwrap();
            let g1 = fast1
                .attention_backward(&q, &k, &v, &y1, &lse1, &gy, opts, true)
                .unwrap();
            let (y4, lse4) = fast4.attention_forward_saving(&q, &k, &v, opts).unwrap();
            let g4 = fast4
                .attention_backward(&q, &k, &v, &y4, &lse4, &gy, opts, true)
                .unwrap();
            let (ye, lsee) = exact.attention_forward_saving(&q, &k, &v, opts).unwrap();
            let ge = exact
                .attention_backward(&q, &k, &v, &ye, &lsee, &gy, opts, true)
                .unwrap();

            assert_eq!(y1.f32_slice().unwrap(), y4.f32_slice().unwrap());
            assert_eq!(lse1.f32_slice().unwrap(), lse4.f32_slice().unwrap());
            assert_eq!(g1.q.f32_slice().unwrap(), g4.q.f32_slice().unwrap());
            assert_eq!(g1.k.f32_slice().unwrap(), g4.k.f32_slice().unwrap());
            assert_eq!(g1.v.f32_slice().unwrap(), g4.v.f32_slice().unwrap());
            assert_eq!(
                g1.bias.as_ref().unwrap().f32_slice().unwrap(),
                g4.bias.as_ref().unwrap().f32_slice().unwrap()
            );

            assert_close(
                &format!("neg_inf/{tag}/y"),
                y4.f32_slice().unwrap(),
                ye.f32_slice().unwrap(),
                2e-5,
            );
            assert_close(
                &format!("neg_inf/{tag}/lse"),
                lse4.f32_slice().unwrap(),
                lsee.f32_slice().unwrap(),
                2e-5,
            );
            assert_close(
                &format!("neg_inf/{tag}/dq"),
                g4.q.f32_slice().unwrap(),
                ge.q.f32_slice().unwrap(),
                1e-4,
            );
            assert_close(
                &format!("neg_inf/{tag}/dk"),
                g4.k.f32_slice().unwrap(),
                ge.k.f32_slice().unwrap(),
                1e-4,
            );
            assert_close(
                &format!("neg_inf/{tag}/dv"),
                g4.v.f32_slice().unwrap(),
                ge.v.f32_slice().unwrap(),
                1e-4,
            );
            assert_close(
                &format!("neg_inf/{tag}/dbias"),
                g4.bias.as_ref().unwrap().f32_slice().unwrap(),
                ge.bias.as_ref().unwrap().f32_slice().unwrap(),
                1e-4,
            );

            // All-`-inf` last query row must produce exact zeros for y, lse, and dQ.
            if bq > 1 {
                let y_s = y4.f32_slice().unwrap();
                let lse_s = lse4.f32_slice().unwrap();
                let dq_s = g4.q.f32_slice().unwrap();
                for plane in 0..b * h {
                    let row_idx = plane * tq + (tq - 1);
                    assert_eq!(lse_s[row_idx].to_bits(), 0.0f32.to_bits());
                    for c in 0..d {
                        assert_eq!(y_s[row_idx * d + c].to_bits(), 0.0f32.to_bits());
                        assert_eq!(dq_s[row_idx * d + c].to_bits(), 0.0f32.to_bits());
                    }
                }
            }
        }
    }

    // 2. Pre-scaled Q large-magnitude score recovery and fail-closed overflow
    //    on general attention (forward + backward + bias_grad) under Fast & Exact.
    {
        let (t, d) = (6usize, 16usize); // scale = 0.25
        let mut q_rec = vec![0.0f32; t * d];
        let mut k_rec = vec![0.0f32; t * d];
        let mut v_rec = vec![0.0f32; t * d];
        for row in 0..t {
            for c in 0..4 {
                q_rec[row * d + c] = 1e20;
                k_rec[row * d + c] = if row == 0 { 1e18 } else { -1e18 };
            }
            for c in 0..d {
                v_rec[row * d + c] = (row as f32) * 0.25 + (c as f32) * 0.05;
            }
        }
        let q_t = Tensor::from_f32(&q_rec, &[1, 1, t, d], &Budget::new(HUGE)).unwrap();
        let k_t = Tensor::from_f32(&k_rec, &[1, 1, t, d], &Budget::new(HUGE)).unwrap();
        let v_t = Tensor::from_f32(&v_rec, &[1, 1, t, d], &Budget::new(HUGE)).unwrap();
        let gy_t =
            Tensor::from_f32(&vec![0.1f32; t * d], &[1, 1, t, d], &Budget::new(HUGE)).unwrap();
        let bias_t =
            Tensor::from_f32(&vec![0.0f32; t * t], &[1, 1, t, t], &Budget::new(HUGE)).unwrap();

        let opts = AttentionOpts {
            causal: true,
            bias: Some(&bias_t),
            ..AttentionOpts::default()
        };
        let (yf, lsef) = fast4
            .attention_forward_saving(&q_t, &k_t, &v_t, opts)
            .unwrap();
        let gf = fast4
            .attention_backward(&q_t, &k_t, &v_t, &yf, &lsef, &gy_t, opts, true)
            .unwrap();
        let (ye, lsee) = exact
            .attention_forward_saving(&q_t, &k_t, &v_t, opts)
            .unwrap();
        let ge = exact
            .attention_backward(&q_t, &k_t, &v_t, &ye, &lsee, &gy_t, opts, true)
            .unwrap();

        assert_close(
            "large_q/y",
            yf.f32_slice().unwrap(),
            ye.f32_slice().unwrap(),
            1e-5,
        );
        assert_close(
            "large_q/dq",
            gf.q.f32_slice().unwrap(),
            ge.q.f32_slice().unwrap(),
            1e-4,
        );
        assert_close(
            "large_q/dk",
            gf.k.f32_slice().unwrap(),
            ge.k.f32_slice().unwrap(),
            1e-4,
        );
        assert_close(
            "large_q/dv",
            gf.v.f32_slice().unwrap(),
            ge.v.f32_slice().unwrap(),
            1e-4,
        );
        assert_close(
            "large_q/dbias",
            gf.bias.as_ref().unwrap().f32_slice().unwrap(),
            ge.bias.as_ref().unwrap().f32_slice().unwrap(),
            1e-4,
        );

        // True scaled-score overflow must fail closed on Fast general attention.
        let mut q_ovf = vec![0.0f32; t * d];
        let mut k_ovf = vec![0.0f32; t * d];
        for row in 0..t {
            q_ovf[row * d] = 1e25;
        }
        k_ovf[0] = -1e25;
        let qo = Tensor::from_f32(&q_ovf, &[1, 1, t, d], &Budget::new(HUGE)).unwrap();
        let ko = Tensor::from_f32(&k_ovf, &[1, 1, t, d], &Budget::new(HUGE)).unwrap();
        assert!(matches!(
            fast4.attention_forward(&qo, &ko, &v_t, AttentionOpts::default()),
            Err(OjasError::NonFinite {
                op: "attention_forward"
            })
        ));
    }

    // 3. Mask & layout matrix: causal+window, symmetric radius, key_lens+dead_rows,
    //    and cu_seqlens packed segments across short and medium sequence lengths.
    {
        let (b, h, hkv, t, d) = (2usize, 4usize, 2usize, 40usize, 24usize);
        let q = mk(&[b, h, t, d], 0x201, 0.4);
        let k = mk(&[b, hkv, t, d], 0x202, 0.4);
        let v = mk(&[b, hkv, t, d], 0x203, 0.4);
        let gy = mk(&[b, h, t, d], 0x204, 0.4);
        let key_lens = Tensor::from_u32(&[25u32, 40u32], &[b], &Budget::new(HUGE)).unwrap();
        let cu_seqlens = [0u32, 13, 29, 40];
        let bias = mk(&[1, h, t, t], 0x205, 0.2);

        let cases: Vec<(&str, AttentionOpts<'_>, bool)> = vec![
            (
                "causal_window_bias",
                AttentionOpts {
                    causal: true,
                    window: Some(12),
                    bias: Some(&bias),
                    ..AttentionOpts::default()
                },
                true,
            ),
            (
                "radius",
                AttentionOpts {
                    radius: Some(6),
                    ..AttentionOpts::default()
                },
                false,
            ),
            (
                "key_lens_dead_rows",
                AttentionOpts {
                    key_lens: Some(&key_lens),
                    ..AttentionOpts::default()
                },
                false,
            ),
        ];

        let run_case = |tag: &str,
                        q: &Tensor,
                        k: &Tensor,
                        v: &Tensor,
                        gy: &Tensor,
                        opts: AttentionOpts<'_>,
                        bias_grad: bool| {
            let (y1, lse1) = fast1.attention_forward_saving(q, k, v, opts).unwrap();
            let g1 = fast1
                .attention_backward(q, k, v, &y1, &lse1, gy, opts, bias_grad)
                .unwrap();
            let (y4, lse4) = fast4.attention_forward_saving(q, k, v, opts).unwrap();
            let g4 = fast4
                .attention_backward(q, k, v, &y4, &lse4, gy, opts, bias_grad)
                .unwrap();
            let (ye, lsee) = exact.attention_forward_saving(q, k, v, opts).unwrap();
            let ge = exact
                .attention_backward(q, k, v, &ye, &lsee, gy, opts, bias_grad)
                .unwrap();

            assert_eq!(
                y1.f32_slice().unwrap(),
                y4.f32_slice().unwrap(),
                "{tag}/y det"
            );
            assert_eq!(
                lse1.f32_slice().unwrap(),
                lse4.f32_slice().unwrap(),
                "{tag}/lse det"
            );
            assert_eq!(
                g1.q.f32_slice().unwrap(),
                g4.q.f32_slice().unwrap(),
                "{tag}/dq det"
            );
            assert_eq!(
                g1.k.f32_slice().unwrap(),
                g4.k.f32_slice().unwrap(),
                "{tag}/dk det"
            );
            assert_eq!(
                g1.v.f32_slice().unwrap(),
                g4.v.f32_slice().unwrap(),
                "{tag}/dv det"
            );

            assert_close(
                &format!("{tag}/y"),
                y4.f32_slice().unwrap(),
                ye.f32_slice().unwrap(),
                2e-5,
            );
            assert_close(
                &format!("{tag}/lse"),
                lse4.f32_slice().unwrap(),
                lsee.f32_slice().unwrap(),
                2e-5,
            );
            assert_close(
                &format!("{tag}/dq"),
                g4.q.f32_slice().unwrap(),
                ge.q.f32_slice().unwrap(),
                1e-4,
            );
            assert_close(
                &format!("{tag}/dk"),
                g4.k.f32_slice().unwrap(),
                ge.k.f32_slice().unwrap(),
                1e-4,
            );
            assert_close(
                &format!("{tag}/dv"),
                g4.v.f32_slice().unwrap(),
                ge.v.f32_slice().unwrap(),
                1e-4,
            );
            if bias_grad {
                assert_eq!(
                    g1.bias.as_ref().unwrap().f32_slice().unwrap(),
                    g4.bias.as_ref().unwrap().f32_slice().unwrap(),
                    "{tag}/dbias det"
                );
                assert_close(
                    &format!("{tag}/dbias"),
                    g4.bias.as_ref().unwrap().f32_slice().unwrap(),
                    ge.bias.as_ref().unwrap().f32_slice().unwrap(),
                    1e-4,
                );
            }
        };

        for (tag, opts, bias_grad) in cases {
            run_case(tag, &q, &k, &v, &gy, opts, bias_grad);
        }

        // Packed segments (`cu_seqlens`) require `batch == 1`.
        let qp = mk(&[1, h, t, d], 0x301, 0.4);
        let kp = mk(&[1, hkv, t, d], 0x302, 0.4);
        let vp = mk(&[1, hkv, t, d], 0x303, 0.4);
        let gyp = mk(&[1, h, t, d], 0x304, 0.4);
        run_case(
            "cu_seqlens_packed",
            &qp,
            &kp,
            &vp,
            &gyp,
            AttentionOpts {
                causal: true,
                cu_seqlens: Some(&cu_seqlens),
                ..AttentionOpts::default()
            },
            false,
        );
    }
}
