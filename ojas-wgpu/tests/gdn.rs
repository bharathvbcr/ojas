//! `WgpuBackend::chunked_gdn_forward` / `_backward` (the `gdn.wgsl` stages)
//! against the CPU backend, at the shapes of `ojas-metal/tests/gdn.rs` plus
//! key and value dims Metal refuses, with the refusals, the deferred
//! non-finite faults (an initial state the backward never reads, and an
//! initial-state gradient that overflows with finite terms), the l2norm of rows near the f32 limits,
//! views at byte offsets, spare workgroups under a capped grid, and the
//! up-front size refusals.
//!
//! `BOUND` is Metal's 2e-4 peak-relative: tessl holds its kernels to 1e-4 of
//! an f64 reference, and a 64-token recurrence amplifies f32 order
//! differences (WGSL `exp`, FMA contraction, tree sums for dbeta and dg), so
//! the 1e-5 of the pointwise ops does not apply. Nothing here claims bit
//! identity with the CPU. A device-less machine fails these tests, as it does
//! the rest of this suite (`common::gpu`).
//!
//! The reference is the CPU backend, which `ojas-oracle/tests/gdn.rs` checks
//! against transformers' f64 goldens, and `gdn_matches_an_f64_port_of_the_
//! recurrence` below holds the forward and every gradient to an independent
//! f64 port of the recurrence at one small shape.

mod common;

use common::*;
use ojas_core::{BackendCore, BackendModule, GdnForward, GdnGrad, GdnInputs, OjasError, Tensor};
use ojas_test_support::close::assert_normwise;
use ojas_wgpu::{GdnWgpuKernel, WgpuBackend};

const BOUND: f64 = 2.0e-4;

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

/// Peak-relative against the CPU. A reference that is exactly zero (dg at T = 1
/// with no initial state, a zero checkpoint) has no peak to be relative to:
/// the result must then be exactly zero.
fn tight(what: &str, got: &[f32], want: &Tensor) {
    let want = vals(want);
    assert_eq!(got.len(), want.len(), "{what}: length");
    if want.iter().all(|&v| v == 0.0) {
        assert!(
            got.iter().all(|&v| v == 0.0),
            "{what}: the reference is zero, got a non-zero value"
        );
    } else {
        assert_normwise(what, got, &want, BOUND);
    }
}

/// The operands of one problem (host tensors, or the same on a device).
#[derive(Clone)]
struct Ops {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    s0: Tensor,
}

impl Ops {
    fn inputs(&self, with_s0: bool) -> GdnInputs<'_> {
        GdnInputs {
            q: &self.q,
            k: &self.k,
            v: &self.v,
            g: &self.g,
            beta: &self.beta,
            initial_state: with_s0.then_some(&self.s0),
            cu_seqlens: None,
        }
    }

    fn map(&self, f: impl Fn(&Tensor) -> Tensor) -> Ops {
        Ops {
            q: f(&self.q),
            k: f(&self.k),
            v: f(&self.v),
            g: f(&self.g),
            beta: f(&self.beta),
            s0: f(&self.s0),
        }
    }
}

/// Qwen-like ranges: `g` in [-1, -0.05), `beta` in [0.1, 0.9), `s0` in
/// [-0.5, 0.5).
fn problem(b: usize, t: usize, h: usize, dk: usize, dv: usize, seed: u64) -> Ops {
    let rows = b * t * h;
    Ops {
        q: rnd(&[b, t, h, dk], seed, 1.0),
        k: rnd(&[b, t, h, dk], seed + 1, 1.0),
        v: rnd(&[b, t, h, dv], seed + 2, 1.0),
        g: ht(&spread(seed + 3, rows, 0.475, -0.525), &[b, t, h]),
        beta: ht(&spread(seed + 4, rows, 0.4, 0.5), &[b, t, h]),
        s0: rnd(&[b, h, dk, dv], seed + 5, 0.5),
    }
}

fn run<B: BackendModule>(
    be: &B,
    x: &Ops,
    with_s0: bool,
    d_o: &Tensor,
    d_fin: Option<&Tensor>,
) -> (GdnForward, GdnGrad) {
    let f = be.chunked_gdn_forward(x.inputs(with_s0)).unwrap();
    let g = be
        .chunked_gdn_backward(x.inputs(with_s0), &f.checkpoints, d_o, d_fin)
        .unwrap();
    (f, g)
}

fn compare(
    label: &str,
    g: &WgpuBackend,
    got: (&GdnForward, &GdnGrad),
    want: (&GdnForward, &GdnGrad),
) {
    tight(&format!("{label} o"), &dl(g, &got.0.output), &want.0.output);
    tight(
        &format!("{label} fin"),
        &dl(g, &got.0.final_state),
        &want.0.final_state,
    );
    tight(
        &format!("{label} ckpt"),
        &dl(g, &got.0.checkpoints),
        &want.0.checkpoints,
    );
    for (name, a, b) in [
        ("dq", &got.1.q, &want.1.q),
        ("dk", &got.1.k, &want.1.k),
        ("dv", &got.1.v, &want.1.v),
        ("dg", &got.1.g, &want.1.g),
        ("dbeta", &got.1.beta, &want.1.beta),
    ] {
        tight(&format!("{label} {name}"), &dl(g, a), b);
    }
    assert_eq!(
        got.1.initial_state.is_some(),
        want.1.initial_state.is_some(),
        "{label}"
    );
    if let (Some(a), Some(b)) = (&got.1.initial_state, &want.1.initial_state) {
        tight(&format!("{label} ds0"), &dl(g, a), b);
    }
}

#[test]
fn gdn_matches_cpu_across_checkpoints_slices_and_initial_state() {
    let (g, c) = (gpu(), cpu());
    // T 1, either side of the first checkpoint, three chunks; Metal's Dk 128
    // with one and two value slices, and key and value dims Metal refuses
    // (64 x 24, 96 x 40); with and without an initial state and a final-state
    // gradient, independently.
    for (i, &(b, t, h, dk, dv)) in [
        (1, 1, 2, 128, 16),
        (1, 64, 1, 128, 16),
        (2, 65, 2, 128, 32),
        (1, 130, 3, 128, 16),
        (1, 70, 2, 64, 24),
        (1, 65, 1, 96, 40),
        // Both dims at the cap: the workgroup arrays and strides are full.
        (1, 2, 1, 256, 256),
    ]
    .iter()
    .enumerate()
    {
        let x = problem(b, t, h, dk, dv, 40 + 10 * i as u64);
        let d_o = rnd(&[b, t, h, dv], 90 + i as u64, 1.0);
        let d_fin = rnd(&[b, h, dk, dv], 95 + i as u64, 1.0);
        let dx = x.map(up);
        let (dd_o, dd_fin) = (up(&d_o), up(&d_fin));
        for (with_s0, with_fin) in [(false, false), (true, true), (false, true), (true, false)] {
            let label = format!("B{b} T{t} H{h} Dk{dk} Dv{dv} s0 {with_s0} dfin {with_fin}");
            let want = run(&c, &x, with_s0, &d_o, with_fin.then_some(&d_fin));
            let got = run(g, &dx, with_s0, &dd_o, with_fin.then_some(&dd_fin));
            compare(&label, g, (&got.0, &got.1), (&want.0, &want.1));
        }
    }
}

/// Rows near the f32 limits. An f32 sum of squares overflows above about
/// 1.8e19 and the f64 form the CPU uses does not: the row must normalise to
/// its direction, not to zeros. The kernel scales by an exact power of two
/// from the row's peak exponent. Each scale runs on a backend of its own and
/// every comparison is labelled, so a fault names its row. At 3e38 dq and dk
/// are skipped: r = 1 / (m sq) is about 1e-39 there, so they are f32
/// subnormals that a device flushing subnormals writes as 0 while the CPU
/// keeps them; dv, dg, dbeta and ds0 are well scaled and are checked.
#[test]
fn gdn_l2norm_of_extreme_rows_matches_the_cpu() {
    let c = cpu();
    let (b, t, h, dk, dv) = (1, 5, 2, 16, 16);
    for (scale, small_dq) in [(1.0e30f32, true), (3.0e38, false), (1.0e-30, true)] {
        let label = format!("scale {scale:e}");
        let g = fresh();
        g.sync().unwrap();
        let mut x = problem(b, t, h, dk, dv, 700);
        x.q = rnd(&[b, t, h, dk], 701, scale);
        x.k = rnd(&[b, t, h, dk], 702, scale);
        let d_o = rnd(&[b, t, h, dv], 703, 1.0);
        let dx = x.map(|t| put(&g, t));
        let want_f = c.chunked_gdn_forward(x.inputs(true)).unwrap();
        let got_f = g.chunked_gdn_forward(dx.inputs(true)).unwrap();
        g.sync()
            .unwrap_or_else(|e| panic!("{label}: the forward faulted on finite rows: {e:?}"));
        tight(
            &format!("{label} o"),
            &dl(&g, &got_f.output),
            &want_f.output,
        );
        tight(
            &format!("{label} fin"),
            &dl(&g, &got_f.final_state),
            &want_f.final_state,
        );
        let want = c
            .chunked_gdn_backward(x.inputs(true), &want_f.checkpoints, &d_o, None)
            .unwrap();
        let got = g
            .chunked_gdn_backward(dx.inputs(true), &got_f.checkpoints, &put(&g, &d_o), None)
            .unwrap();
        g.sync()
            .unwrap_or_else(|e| panic!("{label}: the backward faulted on finite rows: {e:?}"));
        if small_dq {
            tight(&format!("{label} dq"), &dl(&g, &got.q), &want.q);
            tight(&format!("{label} dk"), &dl(&g, &got.k), &want.k);
        }
        tight(&format!("{label} dv"), &dl(&g, &got.v), &want.v);
        tight(&format!("{label} dg"), &dl(&g, &got.g), &want.g);
        tight(&format!("{label} dbeta"), &dl(&g, &got.beta), &want.beta);
        tight(
            &format!("{label} ds0"),
            &dl(&g, got.initial_state.as_ref().unwrap()),
            want.initial_state.as_ref().unwrap(),
        );
    }
}

fn faults<R>(what: &str, want: &str, run: impl FnOnce(&WgpuBackend) -> Result<R, OjasError>) {
    let g = fresh();
    g.sync().unwrap();
    let kept = run(&g)
        .unwrap_or_else(|e| panic!("{what}: the op itself returns Ok (deferred), got {e:?}"));
    match g.sync() {
        Err(OjasError::NonFinite { op }) => assert_eq!(op, want, "{what}"),
        other => panic!("{what}: expected NonFinite({want}), got {other:?}"),
    }
    g.sync().expect("a fault is reported once");
    drop(kept);
}

fn put(g: &WgpuBackend, t: &Tensor) -> Tensor {
    g.upload(t).unwrap()
}

fn with_value(t: &Tensor, at: usize, v: f32) -> Tensor {
    let mut d = vals(t);
    d[at] = v;
    ht(&d, t.shape())
}

#[test]
fn a_non_finite_operand_or_state_is_a_deferred_fault_naming_the_op() {
    let (b, t, h, dk, dv) = (1, 70, 2, 8, 8);
    let x = problem(b, t, h, dk, dv, 800);
    let d_o = rnd(&[b, t, h, dv], 801, 1.0);
    let fwd = "chunked_gdn_forward";
    let bwd = "chunked_gdn_backward";
    let bad = |op: &Tensor, at: usize, v: f32| with_value(op, at, v);

    faults("nan g, last token", fwd, |g| {
        let mut o = x.clone();
        o.g = bad(&x.g, b * t * h - 1, f32::NAN);
        g.chunked_gdn_forward(o.map(|t| put(g, t)).inputs(false))
    });
    faults("nan k", fwd, |g| {
        let mut o = x.clone();
        o.k = bad(&x.k, 5, f32::NAN);
        g.chunked_gdn_forward(o.map(|t| put(g, t)).inputs(false))
    });
    faults("inf v", fwd, |g| {
        let mut o = x.clone();
        o.v = bad(&x.v, 9, f32::INFINITY);
        g.chunked_gdn_forward(o.map(|t| put(g, t)).inputs(false))
    });
    faults("nan initial state", fwd, |g| {
        let mut o = x.clone();
        o.s0 = bad(&x.s0, 3, f32::NAN);
        g.chunked_gdn_forward(o.map(|t| put(g, t)).inputs(true))
    });
    // Finite operands whose state overflows in place: dk = dv = 1, v = +-3e38,
    // beta 0.9, no decay; the second token's u = -3e38 - 2.7e38 overflows.
    faults("state overflow", fwd, |g| {
        let o = Ops {
            q: ht(&[1.0, 1.0], &[1, 2, 1, 1]),
            k: ht(&[1.0, 1.0], &[1, 2, 1, 1]),
            v: ht(&[3.0e38, -3.0e38], &[1, 2, 1, 1]),
            g: ht(&[0.0, 0.0], &[1, 2, 1]),
            beta: ht(&[0.9, 0.9], &[1, 2, 1]),
            s0: ht(&[0.0], &[1, 1, 1, 1]),
        };
        g.chunked_gdn_forward(o.map(|t| put(g, t)).inputs(false))
    });
    // The backward, from a clean forward on the same backend.
    let back =
        |name: &str, f: &dyn Fn(&WgpuBackend, &Ops, &GdnForward) -> Result<GdnGrad, OjasError>| {
            faults(name, bwd, |g| {
                let dev = x.map(|t| put(g, t));
                let fwd = g.chunked_gdn_forward(dev.inputs(false)).unwrap();
                g.sync().unwrap();
                f(g, &dev, &fwd)
            });
        };
    back("inf d_o", &|g, dev, f| {
        let d = put(g, &bad(&d_o, 7, f32::INFINITY));
        g.chunked_gdn_backward(dev.inputs(false), &f.checkpoints, &d, None)
    });
    back("nan d_fin", &|g, dev, f| {
        let d = put(g, &d_o);
        let fin = put(g, &bad(&rnd(&[b, h, dk, dv], 802, 1.0), 4, f32::NAN));
        g.chunked_gdn_backward(dev.inputs(false), &f.checkpoints, &d, Some(&fin))
    });
    back("nan checkpoint", &|g, dev, f| {
        let d = put(g, &d_o);
        let nc = rnd(f.checkpoints.shape(), 803, 1.0);
        let ck = put(g, &bad(&nc, 11, f32::NAN));
        g.chunked_gdn_backward(dev.inputs(false), &ck, &d, None)
    });
    back("nan g", &|g, dev, f| {
        let d = put(g, &d_o);
        let mut o = dev.clone();
        o.g = put(g, &bad(&x.g, 17, f32::NAN));
        g.chunked_gdn_backward(o.inputs(false), &f.checkpoints, &d, None)
    });
    // The initial state is not read by the backward; the CPU still refuses a
    // non-finite one with the other operands.
    back("nan unread initial state", &|g, dev, f| {
        let d = put(g, &d_o);
        let mut o = dev.clone();
        o.s0 = put(g, &bad(&x.s0, 2, f32::NAN));
        g.chunked_gdn_backward(o.inputs(true), &f.checkpoints, &d, None)
    });
}

/// `t` as a view `lead` elements into a larger device buffer (a byte
/// offset of 4 * lead), NaN around it.
fn offset_view(g: &WgpuBackend, t: &Tensor, lead: usize) -> Tensor {
    let mut v = vec![f32::NAN; lead];
    v.extend(vals(t));
    v.extend([f32::NAN; 8]);
    let parent = g.upload(&ht(&v, &[v.len()])).unwrap();
    let shape = t.shape().to_vec();
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len() - 1).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    parent.view(&shape, &strides, 4 * lead).unwrap()
}

fn bits(g: &WgpuBackend, t: &Tensor) -> Vec<u32> {
    dl(g, t).iter().map(|v| v.to_bits()).collect()
}

#[test]
fn operands_at_nonzero_byte_offsets_give_the_same_bits() {
    let g = fresh();
    g.sync().unwrap();
    let (b, t, h, dk, dv) = (1, 70, 2, 16, 16);
    let x = problem(b, t, h, dk, dv, 900);
    let (d_o, d_fin) = (
        rnd(&[b, t, h, dv], 901, 1.0),
        rnd(&[b, h, dk, dv], 902, 1.0),
    );
    let dense = x.map(|t| put(&g, t));
    let f0 = g.chunked_gdn_forward(dense.inputs(true)).unwrap();
    let gr0 = g
        .chunked_gdn_backward(
            dense.inputs(true),
            &f0.checkpoints,
            &put(&g, &d_o),
            Some(&put(&g, &d_fin)),
        )
        .unwrap();
    let ck = ht(&dl(&g, &f0.checkpoints), f0.checkpoints.shape());
    for lead in [3usize, 64] {
        let sh = x.map(|t| offset_view(&g, t, lead));
        let f1 = g.chunked_gdn_forward(sh.inputs(true)).unwrap();
        let gr1 = g
            .chunked_gdn_backward(
                sh.inputs(true),
                &offset_view(&g, &ck, lead),
                &offset_view(&g, &d_o, lead + 1),
                Some(&offset_view(&g, &d_fin, lead + 2)),
            )
            .unwrap();
        for (n, a, c) in [
            ("o", &f1.output, &f0.output),
            ("fin", &f1.final_state, &f0.final_state),
            ("ckpt", &f1.checkpoints, &f0.checkpoints),
            ("dq", &gr1.q, &gr0.q),
            ("dk", &gr1.k, &gr0.k),
            ("dv", &gr1.v, &gr0.v),
            ("dg", &gr1.g, &gr0.g),
            ("dbeta", &gr1.beta, &gr0.beta),
        ] {
            assert_eq!(bits(&g, a), bits(&g, c), "lead {lead} {n}");
        }
        let (a, c) = (
            gr1.initial_state.unwrap(),
            gr0.initial_state.as_ref().unwrap(),
        );
        assert_eq!(bits(&g, &a), bits(&g, c), "lead {lead} ds0");
    }
    g.sync().expect("a view's neighbours were read");
}

/// Spare workgroups: `capped(2)` allows two workgroups a dimension, so a
/// grid of at most four groups. Lanes sit past a group edge in every row, and
/// the last row gives gdn_prep, gdn_bwd_chunk and gdn_l2_bwd three groups, a
/// (2, 2) fold with one spare workgroup; the lane kernels' spare whole groups
/// are held by the static tail audit (KERNEL_GRIDS). Operands are padded with
/// NaN, so a lane that skips its guard faults where it reads them.
#[test]
fn spare_workgroups_stay_inert_under_a_capped_grid() {
    let g = capped(2);
    let c = cpu();
    for (i, &(b, t, h, dk, dv)) in [
        (1, 1, 2, 2, 129),
        (1, 2, 2, 2, 100),
        (1, 3, 1, 3, 170),
        // Dk = 2 (a single key element makes the l2 backward a pure cancellation).
        // Three heads and three rows fold into a (2, 2) grid with a spare workgroup.
        (1, 1, 3, 2, 150),
    ]
    .iter()
    .enumerate()
    {
        let x = problem(b, t, h, dk, dv, 1000 + 10 * i as u64);
        let d_o = rnd(&[b, t, h, dv], 1001 + 10 * i as u64, 1.0);
        let d_fin = rnd(&[b, h, dk, dv], 1002 + 10 * i as u64, 1.0);
        let want_f = c.chunked_gdn_forward(x.inputs(true)).unwrap();
        let want = c
            .chunked_gdn_backward(x.inputs(true), &want_f.checkpoints, &d_o, Some(&d_fin))
            .unwrap();
        let dx = x.map(|t| padded(&g, t));
        let got_f = g.chunked_gdn_forward(dx.inputs(true)).unwrap();
        let got = g
            .chunked_gdn_backward(
                dx.inputs(true),
                &padded(&g, &want_f.checkpoints),
                &padded(&g, &d_o),
                Some(&padded(&g, &d_fin)),
            )
            .unwrap();
        let label = format!("[{b}, {t}, {h}, {dk}, {dv}]");
        let dlg = |t: &Tensor| dl(&g, t);
        tight(&format!("{label} o"), &dlg(&got_f.output), &want_f.output);
        tight(
            &format!("{label} fin"),
            &dlg(&got_f.final_state),
            &want_f.final_state,
        );
        tight(&format!("{label} dq"), &dlg(&got.q), &want.q);
        tight(&format!("{label} dk"), &dlg(&got.k), &want.k);
        tight(&format!("{label} dv"), &dlg(&got.v), &want.v);
        tight(&format!("{label} dg"), &dlg(&got.g), &want.g);
        tight(&format!("{label} dbeta"), &dlg(&got.beta), &want.beta);
        tight(
            &format!("{label} ds0"),
            &dlg(got.initial_state.as_ref().unwrap()),
            want.initial_state.as_ref().unwrap(),
        );
    }
}

#[test]
fn key_or_value_dims_past_the_kernels_are_refused_and_record_nothing() {
    let g = fresh();
    g.sync().unwrap();
    for (dk, dv) in [(257, 4), (4, 257)] {
        let x = problem(1, 2, 1, dk, dv, 1100).map(|t| put(&g, t));
        let ck = put(&g, &rnd(&[1, 1, 1, dk, dv], 1101, 1.0));
        let d_o = put(&g, &rnd(&[1, 2, 1, dv], 1102, 1.0));
        let live = g.budget().live_bytes().unwrap();
        let r = g.chunked_gdn_forward(x.inputs(false));
        assert!(
            matches!(&r, Err(OjasError::Unsupported { op: "chunked_gdn_forward", detail }) if detail.contains("up to 256")),
            "dk {dk} dv {dv}: {r:?}"
        );
        let r = g.chunked_gdn_backward(x.inputs(false), &ck, &d_o, None);
        assert!(
            matches!(&r, Err(OjasError::Unsupported { op: "chunked_gdn_backward", detail }) if detail.contains("up to 256")),
            "dk {dk} dv {dv}: {r:?}"
        );
        assert!(g.sync().is_ok(), "a refusal records nothing");
        assert_eq!(
            g.budget().live_bytes().unwrap(),
            live,
            "nothing was allocated"
        );
    }
}

/// The sequential backward's state replay holds B * H * 64 * Dk * Dv f32:
/// 33 heads of 128 x 128 is 138 MB, past the 128 MiB binding of a default-limit
/// device. The refusal is CapacityExceeded, before anything is allocated or
/// recorded. (The default Chunked WY backward eliminates the 138 MB replay
/// buffer and fits comfortably.)
#[test]
fn a_replay_buffer_past_the_binding_size_is_refused_up_front() {
    let g = capped(65535);
    g.sync().unwrap();
    let (b, t, h, dk, dv) = (1, 64, 33, 128, 128);
    let x = problem(b, t, h, dk, dv, 1200).map(|t| put(&g, t));
    let ck = put(&g, &rnd(&[b, h, 1, dk, dv], 1201, 1.0));
    let d_o = put(&g, &rnd(&[b, t, h, dv], 1202, 1.0));
    let live = g.budget().live_bytes().unwrap();
    let r =
        g.chunked_gdn_backward_with(GdnWgpuKernel::Sequential, x.inputs(false), &ck, &d_o, None);
    assert!(
        matches!(r, Err(OjasError::CapacityExceeded { .. })),
        "{r:?}"
    );
    assert_eq!(
        g.budget().live_bytes().unwrap(),
        live,
        "nothing was allocated"
    );
    assert!(g.sync().is_ok(), "a refusal records nothing");
}

#[test]
fn chunked_wy_cross_composes_checkpoints_with_sequential_and_respects_budget() {
    let g = fresh();
    g.sync().unwrap();
    let c = cpu();
    let (b, t, h, dk, dv) = (1, 70, 2, 16, 16);
    let x = problem(b, t, h, dk, dv, 1400);
    let d_o = rnd(&[b, t, h, dv], 1401, 1.0);
    let d_fin = rnd(&[b, h, dk, dv], 1402, 1.0);
    let want = run(&c, &x, true, &d_o, Some(&d_fin));
    let dx = x.map(|t| put(&g, t));
    let (dd_o, dd_fin) = (put(&g, &d_o), put(&g, &d_fin));

    let chk_fwd = g
        .chunked_gdn_forward_with(GdnWgpuKernel::Chunked, dx.inputs(true))
        .unwrap();
    let seq_bwd_from_chk = g
        .chunked_gdn_backward_with(
            GdnWgpuKernel::Sequential,
            dx.inputs(true),
            &chk_fwd.checkpoints,
            &dd_o,
            Some(&dd_fin),
        )
        .unwrap();
    compare(
        "chk_fwd->seq_bwd",
        &g,
        (&chk_fwd, &seq_bwd_from_chk),
        (&want.0, &want.1),
    );

    let seq_fwd = g
        .chunked_gdn_forward_with(GdnWgpuKernel::Sequential, dx.inputs(true))
        .unwrap();
    let chk_bwd_from_seq = g
        .chunked_gdn_backward_with(
            GdnWgpuKernel::Chunked,
            dx.inputs(true),
            &seq_fwd.checkpoints,
            &dd_o,
            Some(&dd_fin),
        )
        .unwrap();
    compare(
        "seq_fwd->chk_bwd",
        &g,
        (&seq_fwd, &chk_bwd_from_seq),
        (&want.0, &want.1),
    );
    g.sync().unwrap();

    // Tight budget refuses Chunked WY scratch allocation cleanly without recording.
    let ctx = ojas_wgpu::WgpuContext::open().expect("wgpu adapter");
    let tight = WgpuBackend::with_context(ctx, ojas_core::Budget::new(128 * 1024));
    let tx = x.map(|t| put(&tight, t));
    let live = tight.budget().live_bytes().unwrap();
    let r = tight.chunked_gdn_forward(tx.inputs(true));
    assert!(
        matches!(r, Err(OjasError::CapacityExceeded { .. })),
        "expected CapacityExceeded under tight budget, got {r:?}"
    );
    assert_eq!(tight.budget().live_bytes().unwrap(), live);
    assert!(tight.sync().is_ok());
}

/// One token, Dk = Dv = 1: s0 = 0, g = 88 (exp = 1.65e38), beta = 0, v = 0,
/// d_o = 0, d_fin = 10. Everything the backward computes is 0 or 10 except
/// ds0 = a * 10 = 1.65e39, which overflows. The CPU scans ds0 and refuses; with
/// no initial state the gradient is scratch the CPU never forms as an output,
/// and the call is Ok.
fn overflow_ops() -> (Ops, Tensor, Tensor) {
    let x = Ops {
        q: ht(&[1.0], &[1, 1, 1, 1]),
        k: ht(&[1.0], &[1, 1, 1, 1]),
        v: ht(&[0.0], &[1, 1, 1, 1]),
        g: ht(&[88.0], &[1, 1, 1]),
        beta: ht(&[0.0], &[1, 1, 1]),
        s0: ht(&[0.0], &[1, 1, 1, 1]),
    };
    (x, ht(&[0.0], &[1, 1, 1, 1]), ht(&[10.0], &[1, 1, 1, 1]))
}

#[test]
fn an_overflowing_initial_state_gradient_is_a_deferred_fault() {
    let (x, d_o, d_fin) = overflow_ops();
    // The CPU refuses it: the premise of the wgpu fault.
    let c = cpu();
    let f = c.chunked_gdn_forward(x.inputs(true)).unwrap();
    assert!(matches!(
        c.chunked_gdn_backward(x.inputs(true), &f.checkpoints, &d_o, Some(&d_fin)),
        Err(OjasError::NonFinite { .. })
    ));
    faults("ds0 overflow", "chunked_gdn_backward", |g| {
        let dev = x.map(|t| put(g, t));
        let fwd = g.chunked_gdn_forward(dev.inputs(true)).unwrap();
        g.sync().unwrap();
        g.chunked_gdn_backward(
            dev.inputs(true),
            &fwd.checkpoints,
            &put(g, &d_o),
            Some(&put(g, &d_fin)),
        )
    });
}

#[test]
fn the_same_overflow_without_an_initial_state_is_not_a_fault() {
    let (x, d_o, d_fin) = overflow_ops();
    let c = cpu();
    let f = c.chunked_gdn_forward(x.inputs(false)).unwrap();
    c.chunked_gdn_backward(x.inputs(false), &f.checkpoints, &d_o, Some(&d_fin))
        .expect("the CPU returns Ok");
    let g = fresh();
    g.sync().unwrap();
    let dev = x.map(|t| put(&g, t));
    let fwd = g.chunked_gdn_forward(dev.inputs(false)).unwrap();
    g.chunked_gdn_backward(
        dev.inputs(false),
        &fwd.checkpoints,
        &put(&g, &d_o),
        Some(&put(&g, &d_fin)),
    )
    .unwrap();
    g.sync().expect("no initial state, no ds0 output to refuse");
}

struct Gdn64 {
    o: Vec<f64>,
    fin: Vec<f64>,
    dq: Vec<f64>,
    dk: Vec<f64>,
    dv: Vec<f64>,
    dg: Vec<f64>,
    dbeta: Vec<f64>,
    ds0: Vec<f64>,
}

/// The gated delta rule's forward and reverse-mode in f64, token by token with
/// every state kept (no checkpoints), written from the recurrence in the doc
/// of `ojas-cpu/src/gdn.rs`: q^ = l2norm(q) / sqrt(Dk), k^ = l2norm(k), S^ =
/// exp(g) S, u = v - S^^T k^, S = S^ + k^ (beta u)^T, o = S^T q^.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn gdn64(dims: [usize; 5], x: &Ops, d_o: &Tensor, d_fin: &Tensor) -> Gdn64 {
    let [bt, t, h, dk, dv] = dims;
    let f = |t: &Tensor| vals(t).into_iter().map(f64::from).collect::<Vec<f64>>();
    let (q, k, v, g, beta, s0) = (f(&x.q), f(&x.k), f(&x.v), f(&x.g), f(&x.beta), f(&x.s0));
    let (d_o, d_fin) = (f(d_o), f(d_fin));
    let scale = 1.0 / (dk as f64).sqrt();
    let rows = bt * t * h;
    let l2 = |x: &[f64]| {
        let r = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() + 1.0e-6).sqrt();
        (x.iter().map(|v| v * r).collect::<Vec<f64>>(), r)
    };
    let mut out = Gdn64 {
        o: vec![0.0; rows * dv],
        fin: vec![0.0; bt * h * dk * dv],
        dq: vec![0.0; rows * dk],
        dk: vec![0.0; rows * dk],
        dv: vec![0.0; rows * dv],
        dg: vec![0.0; rows],
        dbeta: vec![0.0; rows],
        ds0: vec![0.0; bt * h * dk * dv],
    };
    for b in 0..bt {
        for hi in 0..h {
            let head = b * h + hi;
            let per = dk * dv;
            let mut s = s0[head * per..(head + 1) * per].to_vec();
            // (S before the token, S^, u, delta, y_q, r_q, y_k, r_k)
            let mut saved = Vec::new();
            for ti in 0..t {
                let row = (b * t + ti) * h + hi;
                let (yq, rq) = l2(&q[row * dk..(row + 1) * dk]);
                let (yk, rk) = l2(&k[row * dk..(row + 1) * dk]);
                let a = g[row].exp();
                let sh: Vec<f64> = s.iter().map(|p| p * a).collect();
                let u: Vec<f64> = (0..dv)
                    .map(|j| v[row * dv + j] - (0..dk).map(|i| sh[i * dv + j] * yk[i]).sum::<f64>())
                    .collect();
                let delta: Vec<f64> = u.iter().map(|u| beta[row] * u).collect();
                for i in 0..dk {
                    for j in 0..dv {
                        s[i * dv + j] = sh[i * dv + j] + yk[i] * delta[j];
                    }
                }
                for j in 0..dv {
                    out.o[row * dv + j] = (0..dk).map(|i| s[i * dv + j] * yq[i] * scale).sum();
                }
                saved.push((sh, u, delta, yq, rq, yk, rk));
            }
            out.fin[head * per..(head + 1) * per].copy_from_slice(&s);
            let mut ds = d_fin[head * per..(head + 1) * per].to_vec();
            for ti in (0..t).rev() {
                let row = (b * t + ti) * h + hi;
                let (sh, u, delta, yq, rq, yk, rk) = &saved[ti];
                let (a, bta) = (g[row].exp(), beta[row]);
                let dor = &d_o[row * dv..(row + 1) * dv];
                let mut dqh = vec![0.0; dk];
                for i in 0..dk {
                    for j in 0..dv {
                        dqh[i] += (sh[i * dv + j] + yk[i] * delta[j]) * dor[j];
                        ds[i * dv + j] += yq[i] * scale * dor[j];
                    }
                }
                let ddelta: Vec<f64> = (0..dv)
                    .map(|j| (0..dk).map(|i| ds[i * dv + j] * yk[i]).sum())
                    .collect();
                let mut dkh: Vec<f64> = (0..dk)
                    .map(|i| (0..dv).map(|j| ds[i * dv + j] * delta[j]).sum())
                    .collect();
                for j in 0..dv {
                    out.dv[row * dv + j] = bta * ddelta[j];
                    out.dbeta[row] += ddelta[j] * u[j];
                }
                for i in 0..dk {
                    for j in 0..dv {
                        let ix = i * dv + j;
                        let dsh = ds[ix] - bta * yk[i] * ddelta[j];
                        dkh[i] -= bta * sh[ix] * ddelta[j];
                        out.dg[row] += dsh * sh[ix];
                        ds[ix] = a * dsh;
                    }
                }
                let gq: Vec<f64> = dqh.iter().map(|d| d * scale).collect();
                let yqdot: f64 = (0..dk).map(|i| yq[i] * gq[i]).sum();
                let ykdot: f64 = (0..dk).map(|i| yk[i] * dkh[i]).sum();
                for i in 0..dk {
                    out.dq[row * dk + i] = rq * (gq[i] - yq[i] * yqdot);
                    out.dk[row * dk + i] = rk * (dkh[i] - yk[i] * ykdot);
                }
            }
            out.ds0[head * per..(head + 1) * per].copy_from_slice(&ds);
        }
    }
    out
}

/// One small shape with two chunks (T = 70), an initial state and a
/// final-state gradient, against the f64 port: the output, the final state and
/// every gradient including ds0.
#[test]
fn gdn_matches_an_f64_port_of_the_recurrence() {
    let g = gpu();
    let (b, t, h, dk, dv) = (1, 70, 2, 8, 6);
    let x = problem(b, t, h, dk, dv, 1300);
    let d_o = rnd(&[b, t, h, dv], 1301, 1.0);
    let d_fin = rnd(&[b, h, dk, dv], 1302, 1.0);
    let want = gdn64([b, t, h, dk, dv], &x, &d_o, &d_fin);
    let dx = x.map(up);
    let f = g.chunked_gdn_forward(dx.inputs(true)).unwrap();
    let gr = g
        .chunked_gdn_backward(
            dx.inputs(true),
            &f.checkpoints,
            &up(&d_o),
            Some(&up(&d_fin)),
        )
        .unwrap();
    for (name, got, w) in [
        ("o", &f.output, &want.o),
        ("fin", &f.final_state, &want.fin),
        ("dq", &gr.q, &want.dq),
        ("dk", &gr.k, &want.dk),
        ("dv", &gr.v, &want.dv),
        ("dg", &gr.g, &want.dg),
        ("dbeta", &gr.beta, &want.dbeta),
        ("ds0", gr.initial_state.as_ref().unwrap(), &want.ds0),
    ] {
        assert_normwise(&format!("f64 {name}"), &dl(g, got), w, BOUND);
    }
}

#[test]
fn chunked_wy_handles_extreme_negative_resets_positive_gates_and_mixed_chunks() {
    let g = gpu();
    let c = cpu();

    let check = |label: &str, x: Ops, d_o: Tensor, d_fin: Tensor| {
        let want = run(&c, &x, true, &d_o, Some(&d_fin));
        let dx = x.map(up);
        let (dd_o, dd_fin) = (up(&d_o), up(&d_fin));

        let seq_fwd = g
            .chunked_gdn_forward_with(GdnWgpuKernel::Sequential, dx.inputs(true))
            .unwrap();
        let seq_bwd = g
            .chunked_gdn_backward_with(
                GdnWgpuKernel::Sequential,
                dx.inputs(true),
                &seq_fwd.checkpoints,
                &dd_o,
                Some(&dd_fin),
            )
            .unwrap();
        compare(
            &format!("{label} seq"),
            g,
            (&seq_fwd, &seq_bwd),
            (&want.0, &want.1),
        );

        let chk_fwd = g.chunked_gdn_forward(dx.inputs(true)).unwrap();
        let chk_bwd = g
            .chunked_gdn_backward(dx.inputs(true), &chk_fwd.checkpoints, &dd_o, Some(&dd_fin))
            .unwrap();
        compare(
            &format!("{label} chk"),
            g,
            (&chk_fwd, &chk_bwd),
            (&want.0, &want.1),
        );
        g.sync().unwrap();
    };

    // 1. Positive g = +1.5 across 64 tokens with zero state and v = 0 (previously 0.0 * inf = NaN).
    {
        let (b, t, h, dk, dv) = (1, 64, 1, 16, 16);
        let x = Ops {
            q: rnd(&[b, t, h, dk], 1500, 1.0),
            k: rnd(&[b, t, h, dk], 1501, 1.0),
            v: ht(&vec![0.0; b * t * h * dv], &[b, t, h, dv]),
            g: ht(&vec![1.5; b * t * h], &[b, t, h]),
            beta: ht(&vec![0.5; b * t * h], &[b, t, h]),
            s0: ht(&vec![0.0; b * h * dk * dv], &[b, h, dk, dv]),
        };
        let d_o = ht(&vec![0.0; b * t * h * dv], &[b, t, h, dv]);
        let d_fin = ht(&vec![0.0; b * h * dk * dv], &[b, h, dk, dv]);
        check("pos_g_1.5_zero_state", x, d_o, d_fin);
    }

    // 2. Extreme negative resets: g[0] = -1e8, g[0] = -1e17, and g[0] = g[1] = -2e38.
    for (label, g_prefix) in [
        ("neg_reset_1e8", vec![-1e8f32]),
        ("neg_reset_1e17", vec![-1e17f32]),
        ("neg_reset_2e38", vec![-2e38f32, -2e38f32]),
    ] {
        let (b, t, h, dk, dv) = (1, 64, 1, 16, 16);
        let base = problem(b, t, h, dk, dv, 1600);
        let mut g_vals = vec![-0.1f32; b * t * h];
        for (i, &gv) in g_prefix.iter().enumerate() {
            g_vals[i] = gv;
        }
        let x = Ops {
            q: base.q,
            k: base.k,
            v: base.v,
            g: ht(&g_vals, &[b, t, h]),
            beta: base.beta,
            s0: base.s0,
        };
        let d_o = rnd(&[b, t, h, dv], 1601, 1.0);
        let d_fin = rnd(&[b, h, dk, dv], 1602, 0.5);
        check(label, x, d_o, d_fin);
    }

    // 3. Mixed chunks and mixed heads: WY non-positive resets + predicated sequential positive gates.
    {
        let (b, t, h, dk, dv) = (1, 130, 2, 16, 16);
        let base = problem(b, t, h, dk, dv, 1700);
        let mut g_vals = vec![-0.1f32; b * t * h];
        // Chunk 0, head 0: extreme negative reset (WY path).
        g_vals[0] = -1e8;
        // Chunk 0, head 1: positive gate (sequential fallback).
        for ti in 0..64 {
            g_vals[ti * h + 1] = 0.05;
        }
        // Chunk 1, head 0: positive gate (sequential fallback).
        for ti in 64..128 {
            g_vals[ti * h] = 0.05;
        }
        // Chunk 1, head 1: double -2e38 reset (WY path).
        g_vals[64 * h + 1] = -2e38;
        g_vals[65 * h + 1] = -2e38;
        let x = Ops {
            q: base.q,
            k: base.k,
            v: base.v,
            g: ht(&g_vals, &[b, t, h]),
            beta: base.beta,
            s0: base.s0,
        };
        let d_o = rnd(&[b, t, h, dv], 1701, 1.0);
        let d_fin = rnd(&[b, h, dk, dv], 1702, 0.5);
        check("mixed_chunks_and_heads", x, d_o, d_fin);
    }
}
