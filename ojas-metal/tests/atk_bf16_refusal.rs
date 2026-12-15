//! Attack tests for lane A (ft-4e2e0193): Metal attention backward is refused under
//! bf16 accumulation (`MetalBackend::refuse_bf16_attention_backward`).
//!
//! Every test here drives a public entry point with the flag on and asserts an
//! exact expectation. Tests that check "no kernel dispatch, no budget charge" read
//! `MetalBackend::dispatches` after a `sync` and the budget's live and peak bytes.
//!
//! Known gap, pinned as today's documented behaviour and left as an owner decision
//! (`a_bf16_forward_followed_by_an_f32_backward_runs_the_documented_gap`): a forward run
//! with the flag on, then a backward with the flag off, runs. Nothing here tries to
//! fix it.
//!
//! The Gated wrapper (`ojas_capi::gate::Gated`) is not covered: `mod gate` is private to
//! ojas-capi, so no integration test can name it. The Tape is covered in
//! `ojas-autograd/tests/atk_bf16_refusal_tape.rs`.

#![cfg(target_os = "macos")]

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use common::{bounded_within, down, host_u32, metal, ok, rand, up};
use ojas_core::{
    AttentionOpts, Autocast, AutocastMode, BackendCore, BackendFloat, BackendModule, OjasError,
    Tensor,
};
use ojas_metal::MetalBackend;

const SDPA_OP: &str = "causal_sdpa_backward";
const ATTN_OP: &str = "attention_backward";

/// One attention problem and its saved f32 forward (output and log-sum-exp).
#[derive(Clone)]
struct Case {
    name: &'static str,
    sdpa: bool,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    gy: Tensor,
    out: Tensor,
    lse: Tensor,
    bias: Option<Tensor>,
    lens: Option<Tensor>,
    causal: bool,
    window: Option<usize>,
    bias_grad: bool,
}

#[derive(Clone, Copy)]
struct Spec {
    name: &'static str,
    sdpa: bool,
    tq: usize,
    tk: usize,
    d: usize,
    bias: bool,
    lens: bool,
    causal: bool,
    window: Option<usize>,
    bias_grad: bool,
}

const BASE: Spec = Spec {
    name: "",
    sdpa: false,
    tq: 40,
    tk: 40,
    d: 32,
    bias: false,
    lens: false,
    causal: false,
    window: None,
    bias_grad: false,
};

const SPECS: [Spec; 9] = [
    Spec {
        name: "sdpa causal",
        sdpa: true,
        causal: true,
        ..BASE
    },
    Spec {
        name: "sdpa causal window 8",
        sdpa: true,
        causal: true,
        window: Some(8),
        ..BASE
    },
    Spec {
        name: "attn bidirectional",
        ..BASE
    },
    Spec {
        name: "attn Tq != Tk",
        tq: 5,
        ..BASE
    },
    Spec {
        name: "attn bias, no bias_grad",
        tq: 5,
        bias: true,
        ..BASE
    },
    Spec {
        name: "attn bias + bias_grad",
        tq: 5,
        bias: true,
        bias_grad: true,
        ..BASE
    },
    Spec {
        name: "attn key_lens",
        tq: 5,
        lens: true,
        ..BASE
    },
    Spec {
        name: "attn causal window 8",
        causal: true,
        window: Some(8),
        ..BASE
    },
    Spec {
        name: "attn d24 bias + bias_grad + key_lens, Tq != Tk",
        tq: 3,
        tk: 64,
        d: 24,
        bias: true,
        lens: true,
        bias_grad: true,
        ..BASE
    },
];

fn opts_of<'a>(
    bias: Option<&'a Tensor>,
    lens: Option<&'a Tensor>,
    causal: bool,
    window: Option<usize>,
) -> AttentionOpts<'a> {
    AttentionOpts {
        bias,
        key_lens: lens,
        causal,
        window,
        scale: Some(0.25),
        ..Default::default()
    }
}

impl Case {
    fn opts(&self) -> AttentionOpts<'_> {
        opts_of(
            self.bias.as_ref(),
            self.lens.as_ref(),
            self.causal,
            self.window,
        )
    }

    fn op(&self) -> &'static str {
        if self.sdpa {
            SDPA_OP
        } else {
            ATTN_OP
        }
    }
}

/// Build the case and run its forward with f32 accumulation.
fn build(m: &MetalBackend, s: Spec, seed: u64) -> Case {
    let (b, h) = (1usize, 2usize);
    let t = |shape: &[usize], off: u64, scale: f32| up(m, &rand(shape, seed + off, scale));
    let q = t(&[b, h, s.tq, s.d], 0, 1.0);
    let k = t(&[b, h, s.tk, s.d], 1, 1.0);
    let v = t(&[b, h, s.tk, s.d], 2, 1.0);
    let gy = t(&[b, h, s.tq, s.d], 3, 1.0);
    let bias = s.bias.then(|| t(&[1, h, s.tq, s.tk], 4, 0.25));
    let lens = s.lens.then(|| up(m, &host_u32(&[(s.tk - 3) as u32], &[b])));
    let m_f32 = m.with_bf16_accumulation(false);
    let (out, lse) = if s.sdpa {
        ok(
            "sdpa forward",
            m_f32.causal_sdpa_forward(&q, &k, &v, s.window),
        )
    } else {
        let opts = opts_of(bias.as_ref(), lens.as_ref(), s.causal, s.window);
        ok(
            "attn forward",
            m_f32.attention_forward_saving(&q, &k, &v, opts),
        )
    };
    ok("sync build", m_f32.sync());
    Case {
        name: s.name,
        sdpa: s.sdpa,
        q,
        k,
        v,
        gy,
        out,
        lse,
        bias,
        lens,
        causal: s.causal,
        window: s.window,
        bias_grad: s.bias_grad,
    }
}

fn cases(m: &MetalBackend) -> Vec<Case> {
    SPECS
        .iter()
        .enumerate()
        .map(|(i, s)| build(m, *s, 1000 + 10 * i as u64))
        .collect()
}

/// The backward of `c` on `be`, downloaded: dq, dk, dv and the bias gradient if any.
fn run<B: BackendModule>(be: &B, c: &Case) -> Result<Vec<Vec<f32>>, OjasError> {
    if c.sdpa {
        let (gq, gk, gv) =
            be.causal_sdpa_backward(&c.q, &c.k, &c.v, &c.out, &c.lse, &c.gy, c.window)?;
        Ok(vec![down(&gq), down(&gk), down(&gv)])
    } else {
        let g = be.attention_backward(
            &c.q,
            &c.k,
            &c.v,
            &c.out,
            &c.lse,
            &c.gy,
            c.opts(),
            c.bias_grad,
        )?;
        let mut all = vec![down(&g.q), down(&g.k), down(&g.v)];
        if let Some(b) = &g.bias {
            all.push(down(b));
        }
        Ok(all)
    }
}

/// `r` must be the typed refusal `OjasError::Unsupported` for exactly `op`, naming
/// the bf16-accumulation cause and the fix.
fn refused<T>(what: &str, r: Result<T, OjasError>, op: &str) {
    match r {
        Err(OjasError::Unsupported { op: got, detail }) => {
            assert_eq!(got, op, "{what}: refused under another op name");
            assert!(
                detail.contains("bf16 accumulation")
                    && detail.contains("with_bf16_accumulation(false)"),
                "{what}: detail does not name the cause and the fix: {detail}"
            );
        }
        Err(e) => panic!("{what}: expected Unsupported for {op}, got {e:?}"),
        Ok(_) => panic!("{what}: ran under bf16 accumulation instead of refusing"),
    }
}

/// `f` must refuse as in [`refused`] and must have encoded no dispatch and charged
/// the budget nothing (live bytes unchanged, peak never raised).
fn refused_without_work<T>(
    what: &str,
    m: &MetalBackend,
    op: &str,
    f: impl FnOnce() -> Result<T, OjasError>,
) {
    ok("sync before", m.sync());
    let budget = m.budget().clone();
    budget.reset_peak();
    let dispatches = m.dispatches();
    let live = ok("live before", budget.live_bytes());
    let r = f();
    ok("sync after", m.sync());
    refused(what, r, op);
    assert_eq!(
        m.dispatches(),
        dispatches,
        "{what}: a kernel was dispatched before the refusal"
    );
    assert_eq!(
        ok("live after", budget.live_bytes()),
        live,
        "{what}: live bytes changed across a refusal"
    );
    assert_eq!(
        budget.peak_bytes(),
        live,
        "{what}: the budget was charged before the refusal"
    );
}

fn close_all(got: &[Vec<f32>], want: &[Vec<f32>]) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!("{} outputs, want {}", got.len(), want.len()));
    }
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if g.len() != w.len() {
            return Err(format!(
                "output {i}: {} elements, want {}",
                g.len(),
                w.len()
            ));
        }
        for (j, (a, b)) in g.iter().zip(w).enumerate() {
            if !a.is_finite() || (a - b).abs() > 1e-5 + 2e-4 * b.abs() {
                return Err(format!("output {i} element {j}: got {a}, want {b}"));
            }
        }
    }
    Ok(())
}

// Every way into an attention backward, flag on.

#[test]
fn causal_sdpa_and_attention_backward_refuse_before_dispatch_or_charge() {
    let m = metal();
    let all = cases(&m);
    let m = m.with_bf16_accumulation(true);
    for c in &all {
        refused_without_work(c.name, &m, c.op(), || run(&m, c));
    }
}

/// Metal's override refuses before its forward, under the op it delegates to (causal_sdpa_backward).
#[test]
fn causal_sdpa_backward_recompute_refuses_naming_the_op_it_delegates_to() {
    let m = metal();
    let all = cases(&m);
    let m = m.with_bf16_accumulation(true);
    for c in all.iter().filter(|c| c.sdpa) {
        let r = m.causal_sdpa_backward_recompute(&c.q, &c.k, &c.v, &c.gy, c.window);
        refused(c.name, r, SDPA_OP);
    }
}

/// The override refuses before any kernel dispatch.
#[test]
fn causal_sdpa_backward_recompute_refuses_before_any_dispatch() {
    let m = metal();
    let all = cases(&m);
    let m = m.with_bf16_accumulation(true);
    for c in all.iter().filter(|c| c.sdpa) {
        refused_without_work(c.name, &m, SDPA_OP, || {
            m.causal_sdpa_backward_recompute(&c.q, &c.k, &c.v, &c.gy, c.window)
        });
    }
}

/// The Autocast(Bf16) case `c` as the backward sees it. `tagged` feeds the bf16-tagged
/// output the Autocast forward emitted (the recompute path); untagged feeds the f32
/// output. Returns the case and the dispatches the tagged forward cost (0 untagged).
fn autocast_case(
    m: &MetalBackend,
    ac: &Autocast<MetalBackend>,
    c: &Case,
    tagged: bool,
) -> (Case, u64) {
    if !tagged {
        return (c.clone(), 0);
    }
    ok("sync", m.sync());
    let before = m.dispatches();
    let (out, lse) = if c.sdpa {
        ok(
            "ac sdpa fwd",
            ac.causal_sdpa_forward(&c.q, &c.k, &c.v, c.window),
        )
    } else {
        ok(
            "ac attn fwd",
            ac.attention_forward_saving(&c.q, &c.k, &c.v, c.opts()),
        )
    };
    ok("sync", m.sync());
    (
        Case {
            out,
            lse,
            ..c.clone()
        },
        m.dispatches() - before,
    )
}

/// An Autocast(Bf16) region over a bf16-accumulating Metal refuses naming the op.
fn autocast_refusal(tagged: bool) {
    let m = metal();
    let all = cases(&m);
    let m = m.with_bf16_accumulation(true);
    let ac = Autocast::new(m.clone());
    let _region = ok("region", ac.autocast_region(AutocastMode::Bf16));
    for c in &all {
        let (c, _) = autocast_case(&m, &ac, c, tagged);
        refused(
            &format!("autocast tagged={tagged}: {}", c.name),
            run(&ac, &c),
            c.op(),
        );
    }
}

/// Every Ojas attention kernel pipeline name (`ojas_attn_*`); `kernel_dispatches`
/// counts only these (tessl's own kernels read 0), and the names are the ones the
/// device module registers.
fn attention_kernels() -> Vec<String> {
    let mut names = vec![
        "ojas_attn_bwd_dr".to_string(),
        "ojas_attn_fwd_bf16".to_string(),
        "ojas_attn_gen_fwd".to_string(),
    ];
    for d in [16, 32, 64, 128, 256] {
        for stem in [
            "fwd",
            "bwd_dkv",
            "bwd_dq",
            "gen_bwd_dbias",
            "gen_bwd_dkv",
            "gen_bwd_dq",
        ] {
            names.push(format!("ojas_attn_{stem}_d{d}"));
        }
    }
    names
}

fn attention_dispatches(m: &MetalBackend, backward_only: bool) -> u64 {
    attention_kernels()
        .iter()
        .filter(|n| !backward_only || n.contains("_bwd"))
        .map(|n| m.kernel_dispatches(n))
        .sum()
}

/// What the wrapper itself may do before the inner refusal, with the flag on.
/// Autocast cannot see Metal's flag, so it rounds operands on the device
/// (`prep` -> `round_new` -> `cast_bf16`, ojas-core/src/autocast.rs:521-533) before it
/// delegates. Asserted per case: the refusal names the op; no attention kernel
/// ran in the backward direction (`_bwd` pipelines, including `ojas_attn_bwd_dr`);
/// and the dispatch delta is at most
/// - untagged: one cast per rounded operand (q, k, v, grad_output, and the bias if
///   any), and no `ojas_attn_*` kernel at all;
/// - tagged: the dispatches the Autocast forward that made the tagged output cost
///   (it rounds q, k, v, bias, runs the forward, and emits the output; the
///   documented f32 recompute in `attention_backward` (autocast.rs:1325-1337) and
///   the recompute path of `causal_sdpa_backward` (autocast.rs:1222-1223, 1238-1253)
///   rounds the same operands plus grad_output instead of emitting the output, and
///   runs the same forward), so the forward's own count bounds it.
///
/// Attention kernels tessl dispatches (the encoder route, the GEMMs) are not
/// counted by `kernel_dispatches`; the dispatch-delta bound covers them.
fn autocast_wrapper_work(tagged: bool) {
    let m = metal();
    let all = cases(&m);
    let m = m.with_bf16_accumulation(true);
    let ac = Autocast::new(m.clone());
    let _region = ok("region", ac.autocast_region(AutocastMode::Bf16));
    for c in &all {
        let (c, forward_cost) = autocast_case(&m, &ac, c, tagged);
        let what = format!("autocast tagged={tagged}: {}", c.name);
        let bound = if tagged {
            forward_cost
        } else {
            4 + u64::from(c.bias.is_some())
        };
        ok("sync", m.sync());
        let (d0, fwd0, bwd0) = (
            m.dispatches(),
            attention_dispatches(&m, false),
            attention_dispatches(&m, true),
        );
        let r = run(&ac, &c);
        ok("sync", m.sync());
        refused(&what, r, c.op());
        assert_eq!(
            attention_dispatches(&m, true),
            bwd0,
            "{what}: a backward attention kernel was dispatched"
        );
        if !tagged {
            assert_eq!(
                attention_dispatches(&m, false),
                fwd0,
                "{what}: an attention kernel was dispatched"
            );
        }
        let spent = m.dispatches() - d0;
        assert!(
            spent <= bound,
            "{what}: {spent} dispatches before the refusal, more than the wrapper's bound {bound}"
        );
    }
}

#[test]
fn autocast_over_bf16_metal_refuses_naming_its_op_untagged_output() {
    autocast_refusal(false);
}

#[test]
fn autocast_over_bf16_metal_refuses_naming_its_op_bf16_tagged_output() {
    autocast_refusal(true);
}

#[test]
fn autocast_untagged_refusal_dispatches_no_attention_kernel_and_only_operand_casts() {
    autocast_wrapper_work(false);
}

#[test]
fn autocast_tagged_refusal_dispatches_no_backward_kernel_and_at_most_the_recompute_forward() {
    autocast_wrapper_work(true);
}

// Per-handle policy isolation across derived handles.

#[test]
fn the_refusal_follows_the_flag_across_on_off_on_off() {
    let m = metal();
    if !m.has_tensorops() {
        eprintln!("skipped: this device has no TensorOps, so the f32 backward cannot run");
        return;
    }
    let all = cases(&m);
    let on = m.with_bf16_accumulation(true);
    let off = on.with_bf16_accumulation(false);
    assert!(!m.bf16_accumulation());
    assert!(on.bf16_accumulation());
    assert!(!off.bf16_accumulation());
    for c in &all {
        let want = ok(c.name, run(&m, c));
        for (round, (bf16_h, f32_h)) in [(&on, &off), (&on, &m)].into_iter().enumerate() {
            refused(
                &format!("{} round {round} on", c.name),
                run(bf16_h, c),
                c.op(),
            );
            let got = ok(c.name, run(f32_h, c));
            if let Err(msg) = close_all(&got, &want) {
                panic!("{} round {round} off: {msg}", c.name);
            }
        }
    }
    ok("sync", m.sync());
}

// Two threads: sibling handles with opposite immutable policies on the same device.

/// One thread runs bf16-accumulating handles in a tight loop while another calls
/// both `causal_sdpa_backward` and `attention_backward` on f32 and bf16 sibling
/// handles. Every f32-handle call must equal the f32 reference within tolerance,
/// and every bf16-handle call must refuse cleanly, with no cross-handle leakage,
/// panics, or deferred faults.
#[test]
fn a_toggling_thread_never_turns_a_backward_into_a_panic_a_fault_or_a_bf16_result() {
    const MAX_ITERS: usize = 200;
    const MAX_TIME: Duration = Duration::from_secs(20);
    let m = metal();
    if !m.has_tensorops() {
        eprintln!("skipped: this device has no TensorOps, so the f32 backward cannot run");
        return;
    }
    let cs = [
        Arc::new(build(&m, SPECS[0], 4000)),
        Arc::new(build(&m, SPECS[5], 4100)),
    ];
    let m_f32 = m.with_bf16_accumulation(false);
    let m_bf16 = m.with_bf16_accumulation(true);
    let wants = [
        ok("reference sdpa", run(&m_f32, &cs[0])),
        ok("reference attn", run(&m_f32, &cs[1])),
    ];
    let stop = Arc::new(AtomicBool::new(false));
    let sibling = {
        let (m, cs, stop) = (m.clone(), cs.clone(), Arc::clone(&stop));
        thread::spawn(move || {
            let mut n = 0usize;
            while !stop.load(Ordering::Acquire) {
                let h = m.with_bf16_accumulation(true);
                let c = &cs[n % 2];
                refused("sibling bf16", run(&h, c), c.op());
                n += 1;
                thread::yield_now();
            }
        })
    };
    let worker_f32 = m_f32.clone();
    let worker_bf16 = m_bf16.clone();
    let worker_cs = cs.clone();
    let worker_wants = wants.clone();
    let (refusals, runs, bad, iters) = bounded_within(
        "sibling policy isolation",
        MAX_TIME + Duration::from_secs(40),
        move || {
            let start = Instant::now();
            let (mut refusals, mut runs, mut bad) = ([0usize; 2], [0usize; 2], Vec::new());
            let mut iters = 0usize;
            while iters < MAX_ITERS && start.elapsed() < MAX_TIME {
                let i = iters % 2;
                match run(&worker_bf16, &worker_cs[i]) {
                    Err(OjasError::Unsupported { detail, .. })
                        if detail.contains("bf16 accumulation") =>
                    {
                        refusals[i] += 1;
                    }
                    Err(e) => bad.push(format!(
                        "{} bf16 iteration {iters}: {e:?}",
                        worker_cs[i].name
                    )),
                    Ok(_) => bad.push(format!(
                        "{} bf16 iteration {iters} ran instead of refusing",
                        worker_cs[i].name
                    )),
                }
                match run(&worker_f32, &worker_cs[i]) {
                    Err(e) => bad.push(format!(
                        "{} f32 iteration {iters}: {e:?}",
                        worker_cs[i].name
                    )),
                    Ok(got) => match close_all(&got, &worker_wants[i]) {
                        Ok(()) => runs[i] += 1,
                        Err(msg) => bad.push(format!(
                            "{} f32 iteration {iters} ran but is not the f32 result: {msg}",
                            worker_cs[i].name
                        )),
                    },
                }
                iters += 1;
                if !bad.is_empty() || (0..2).all(|j| refusals[j] > 0 && runs[j] > 0) {
                    break;
                }
            }
            (refusals, runs, bad, iters)
        },
    );
    stop.store(true, Ordering::Release);
    sibling.join().expect("the sibling thread panicked");
    eprintln!(
        "isolation: {iters} calls; sdpa {} refusals {} f32 results; attn {} refusals {} f32 results",
        refusals[0], runs[0], refusals[1], runs[1]
    );
    ok("no deferred fault after concurrent handles", m.sync());
    assert!(
        bad.is_empty(),
        "{} bad results, first: {:?}",
        bad.len(),
        bad.first()
    );
    for (j, name) in ["causal_sdpa_backward", "attention_backward"]
        .iter()
        .enumerate()
    {
        assert!(
            refusals[j] > 0 && runs[j] > 0,
            "{name}: missing refusal or f32 run within {iters} calls: {} refusals, {} f32 results",
            refusals[j],
            runs[j]
        );
    }
    for (c, want) in cs.iter().zip(&wants) {
        let again = ok("backward after concurrent handles", run(&m_f32, c));
        if let Err(msg) = close_all(&again, want) {
            panic!("{}: after concurrent handles: {msg}", c.name);
        }
    }
}

// The known gap.

/// DOCUMENTED GAP, owner decision (card ft-4e2e0193, "the flag-off-after-bf16-forward
/// instance"): a forward run with a bf16-accumulating handle and a backward run on an
/// f32-accumulating handle is not refused. The saved `output` and `lse` came from the
/// bf16 kernels, and the backward runs on them in f32. This test pins today's behaviour
/// (it runs, finite, right shapes) and reports how far it is from the all-f32 result;
/// it asserts nothing about that distance. If the owner closes the gap, this test is
/// the one to change.
#[test]
fn a_bf16_forward_followed_by_an_f32_backward_runs_the_documented_gap() {
    let m = metal();
    if !m.has_tensorops() {
        eprintln!("skipped: this device has no TensorOps, so the f32 backward cannot run");
        return;
    }
    let m_f32 = m.with_bf16_accumulation(false);
    let m_bf16 = m.with_bf16_accumulation(true);
    let all = cases(&m_f32);
    for c in &all {
        let want = ok(c.name, run(&m_f32, c));
        let (out, lse) = if c.sdpa {
            ok(
                "bf16 sdpa fwd",
                m_bf16.causal_sdpa_forward(&c.q, &c.k, &c.v, c.window),
            )
        } else {
            ok(
                "bf16 attn fwd",
                m_bf16.attention_forward_saving(&c.q, &c.k, &c.v, c.opts()),
            )
        };
        let gap = Case {
            out,
            lse,
            ..c.clone()
        };
        let got = ok(c.name, run(&m_f32, &gap));
        assert_eq!(got.len(), want.len(), "{}: output count", c.name);
        let mut worst = 0.0f32;
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.len(), w.len(), "{}: shape", c.name);
            assert!(g.iter().all(|x| x.is_finite()), "{}: non-finite", c.name);
            worst = g
                .iter()
                .zip(w)
                .map(|(a, b)| (a - b).abs())
                .fold(worst, f32::max);
        }
        eprintln!(
            "GAP {}: max |bf16-forward f32-backward - all-f32| = {worst:e}",
            c.name
        );
    }
}

// Validator precedence.

/// A malformed call with the flag on must get the validator's error, identical to
/// the one the flag-off call gets, and never the bf16 refusal.
fn same_error<T>(what: &str, m: &MetalBackend, f: impl Fn(&MetalBackend) -> Result<T, OjasError>) {
    let m_off = m.with_bf16_accumulation(false);
    let m_on = m.with_bf16_accumulation(true);
    let off = f(&m_off)
        .err()
        .unwrap_or_else(|| panic!("{what}: the malformed call succeeded with the flag off"));
    let on = f(&m_on)
        .err()
        .unwrap_or_else(|| panic!("{what}: the malformed call succeeded with the flag on"));
    if let OjasError::Unsupported { detail, .. } = &on {
        assert!(
            !detail.contains("bf16 accumulation"),
            "{what}: got the bf16 refusal instead of the validator's error: {detail}"
        );
    }
    assert_eq!(
        format!("{off:?}"),
        format!("{on:?}"),
        "{what}: the flag changed the error"
    );
}

#[test]
fn a_malformed_causal_sdpa_backward_gets_the_validator_error_not_the_refusal() {
    let m = metal();
    let c = build(&m, SPECS[0], 5000);
    let bad_lse = up(&m, &rand(&[1, 2, 41], 1, 1.0));
    let bad_gy = up(&m, &rand(&[1, 2, 41, 32], 2, 1.0));
    let rank3 = up(&m, &rand(&[2, 40, 32], 3, 1.0));
    let lse_bf16 = ok("to_bf16", m.to_bf16(&c.lse));
    same_error("sdpa lse shape", &m, |b| {
        b.causal_sdpa_backward(&c.q, &c.k, &c.v, &c.out, &bad_lse, &c.gy, None)
    });
    same_error("sdpa grad_output shape", &m, |b| {
        b.causal_sdpa_backward(&c.q, &c.k, &c.v, &c.out, &c.lse, &bad_gy, None)
    });
    same_error("sdpa rank-3 q", &m, |b| {
        b.causal_sdpa_backward(&rank3, &c.k, &c.v, &c.out, &c.lse, &c.gy, None)
    });
    same_error("sdpa bf16 lse", &m, |b| {
        b.causal_sdpa_backward(&c.q, &c.k, &c.v, &c.out, &lse_bf16, &c.gy, None)
    });
}

#[test]
fn a_malformed_attention_backward_gets_the_validator_error_not_the_refusal() {
    let m = metal();
    let c = build(&m, SPECS[3], 6000);
    let bad_lse = up(&m, &rand(&[1, 2, 6], 1, 1.0));
    let rank3 = up(&m, &rand(&[2, 5, 32], 2, 1.0));
    let k3 = up(&m, &rand(&[1, 3, 40, 32], 3, 1.0));
    let v3 = up(&m, &rand(&[1, 3, 40, 32], 4, 1.0));
    let lens_f32 = up(&m, &rand(&[1], 5, 1.0));
    let lens_len3 = up(&m, &host_u32(&[1, 2, 3], &[3]));
    let bias_wide = up(&m, &rand(&[1, 2, 5, 41], 6, 0.25));
    let lse_bf16 = ok("to_bf16", m.to_bf16(&c.lse));
    same_error("attn bias_grad without a bias", &m, |b| {
        b.attention_backward(&c.q, &c.k, &c.v, &c.out, &c.lse, &c.gy, c.opts(), true)
    });
    same_error("attn lse shape", &m, |b| {
        b.attention_backward(&c.q, &c.k, &c.v, &c.out, &bad_lse, &c.gy, c.opts(), false)
    });
    same_error("attn rank-3 q", &m, |b| {
        b.attention_backward(&rank3, &c.k, &c.v, &c.out, &c.lse, &c.gy, c.opts(), false)
    });
    same_error("attn 3 kv heads under 2 query heads", &m, |b| {
        b.attention_backward(&c.q, &k3, &v3, &c.out, &c.lse, &c.gy, c.opts(), false)
    });
    same_error("attn f32 key_lens", &m, |b| {
        let opts = opts_of(None, Some(&lens_f32), false, None);
        b.attention_backward(&c.q, &c.k, &c.v, &c.out, &c.lse, &c.gy, opts, false)
    });
    same_error("attn key_lens of the wrong length", &m, |b| {
        let opts = opts_of(None, Some(&lens_len3), false, None);
        b.attention_backward(&c.q, &c.k, &c.v, &c.out, &c.lse, &c.gy, opts, false)
    });
    same_error("attn bias of the wrong shape", &m, |b| {
        let opts = opts_of(Some(&bias_wide), None, false, None);
        b.attention_backward(&c.q, &c.k, &c.v, &c.out, &c.lse, &c.gy, opts, true)
    });
    same_error("attn bf16 lse", &m, |b| {
        b.attention_backward(&c.q, &c.k, &c.v, &c.out, &lse_bf16, &c.gy, c.opts(), false)
    });
}

#[test]
fn a_malformed_causal_sdpa_backward_recompute_gets_the_validator_error_not_the_refusal() {
    let m = metal();
    let c = build(&m, SPECS[0], 7000);
    let bad_gy = up(&m, &rand(&[1, 2, 41, 32], 1, 1.0));
    let k_wide = up(&m, &rand(&[1, 2, 40, 33], 2, 1.0));
    let rank3 = up(&m, &rand(&[2, 40, 32], 3, 1.0));
    same_error("recompute grad_output shape", &m, |b| {
        b.causal_sdpa_backward_recompute(&c.q, &c.k, &c.v, &bad_gy, None)
    });
    same_error("recompute head-dim mismatch", &m, |b| {
        b.causal_sdpa_backward_recompute(&c.q, &k_wide, &c.v, &c.gy, None)
    });
    same_error("recompute rank-3 q", &m, |b| {
        b.causal_sdpa_backward_recompute(&rank3, &c.k, &c.v, &c.gy, None)
    });
}

// The guard must not over-refuse.

#[test]
fn non_attention_ops_and_the_attention_forward_still_run_under_the_flag() {
    let m = metal();
    let c = build(&m, SPECS[5], 8000);
    let sdpa = build(&m, SPECS[0], 8100);
    let m = m.with_bf16_accumulation(true);
    let finite = |what: &str, t: &Tensor| {
        let v = down(t);
        assert!(!v.is_empty(), "{what}: empty");
        assert!(v.iter().all(|x| x.is_finite()), "{what}: non-finite");
    };
    let x = up(&m, &rand(&[8, 16], 1, 1.0));
    let w = up(&m, &rand(&[4, 16], 2, 0.5));
    let gy = up(&m, &rand(&[8, 4], 3, 1.0));
    finite(
        "linear_forward",
        &ok("linear_forward", m.linear_forward(&x, &w)),
    );
    let (gx, gw) = ok("linear_backward", m.linear_backward(&x, &w, &gy));
    finite("linear_backward dx", &gx);
    finite("linear_backward dw", &gw);

    let y = ok("softmax_forward", m.softmax_forward(&x));
    finite("softmax_forward", &y);
    let g = up(&m, &rand(&[8, 16], 4, 1.0));
    finite(
        "softmax_backward",
        &ok("softmax_backward", m.softmax_backward(&y, &g)),
    );

    let tgt = up(&m, &host_u32(&[0, 3, 5, 7, 9, 11, 13, 15], &[8]));
    finite(
        "cross_entropy_forward",
        &ok("ce fwd", m.cross_entropy_mean_forward(&x, &tgt, None)),
    );
    finite(
        "cross_entropy_backward",
        &ok("ce bwd", m.cross_entropy_mean_backward(&x, &tgt, None)),
    );

    let rw = up(&m, &rand(&[16], 5, 1.0));
    finite(
        "rms_norm_forward",
        &ok("rms fwd", m.rms_norm_forward(&x, &rw, 1e-6)),
    );
    let g_rms = up(&m, &rand(&[8, 16], 6, 1.0));
    let (rx, rwg) = ok("rms bwd", m.rms_norm_backward(&x, &rw, &g_rms, 1e-6));
    finite("rms_norm_backward dx", &rx);
    finite("rms_norm_backward dw", &rwg);

    finite(
        "causal_sdpa_forward",
        &ok(
            "sdpa fwd",
            m.causal_sdpa_forward(&sdpa.q, &sdpa.k, &sdpa.v, None),
        )
        .0,
    );
    finite(
        "attention_forward",
        &ok("attn fwd", m.attention_forward(&c.q, &c.k, &c.v, c.opts())),
    );
    finite(
        "attention_forward_saving",
        &ok(
            "attn fwd saving",
            m.attention_forward_saving(&c.q, &c.k, &c.v, c.opts()),
        )
        .0,
    );
    ok("sync", m.sync());
}
