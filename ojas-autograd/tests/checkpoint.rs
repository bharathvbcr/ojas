//! `Tape::checkpoint`: a segment keeps its outputs and records through the
//! forward and is recomputed from those records by the backward walk.
//! Gradients must equal the direct recording bit for bit, the forward must
//! hold less, and every refusal must leave the tape as it was.

use ojas_autograd::{Tape, Var};
use ojas_core::{
    Autocast, AutocastMode, Backend, BackendCore, BackendFloat, BackendModule, BackendOptim,
    Budget, CeChunk, Numerics, OjasError, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_test_support::vals::vals_range as vals;

const ROWS: usize = 24;
const DIM: usize = 8;
const HIDDEN: usize = 16;
const LAYERS: usize = 4;
const EPS: f32 = 1e-5;

fn cpu(numerics: Numerics) -> CpuBackend {
    CpuBackend::new(Budget::new(1 << 26)).with_numerics(numerics)
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_f32_vec()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn leaf<B: Backend>(t: &mut Tape<B>, seed: u64, shape: &[usize], lo: f32, hi: f32) -> Var {
    let n = shape.iter().product();
    let budget = t.backend().budget().clone();
    t.leaf(Tensor::from_f32(&vals(seed, n, lo, hi), shape, &budget).unwrap())
        .unwrap()
}

/// A pre-norm SwiGLU residual layer over `x` with `p = [norm, gate, up,
/// down]`. Returns the new stream and, as a second output, the gate
/// projection.
fn layer<B: Backend>(t: &mut Tape<B>, x: Var, p: [Var; 4]) -> Result<Vec<Var>, OjasError> {
    let h = t.rms_norm(x, p[0], EPS)?;
    let a = t.linear(h, p[1])?;
    let s = t.silu(a)?;
    let u = t.linear(h, p[2])?;
    let m = t.mul(s, u)?;
    let d = t.linear(m, p[3])?;
    let y = t.add(x, d)?;
    Ok(vec![y, a])
}

struct Model {
    x: Var,
    params: Vec<[Var; 4]>,
}

impl Model {
    fn new<B: Backend>(t: &mut Tape<B>) -> Self {
        let x = leaf(t, 1, &[ROWS, DIM], -1.0, 1.0);
        let params = (0..LAYERS as u64)
            .map(|l| {
                [
                    leaf(t, 10 + 4 * l, &[DIM], 0.5, 1.5),
                    leaf(t, 11 + 4 * l, &[HIDDEN, DIM], -0.4, 0.4),
                    leaf(t, 12 + 4 * l, &[HIDDEN, DIM], -0.4, 0.4),
                    leaf(t, 13 + 4 * l, &[DIM, HIDDEN], -0.3, 0.3),
                ]
            })
            .collect();
        Self { x, params }
    }

    fn leaves(&self) -> Vec<Var> {
        let mut v = vec![self.x];
        for p in &self.params {
            v.extend_from_slice(p);
        }
        v
    }

    /// Every layer, then `stream @ gate0_w^T * gate0`: the loss reads layer
    /// 0's second output too, so a two-output segment gets a gradient on
    /// both, and layer 0's gate weight is used inside and outside its
    /// segment.
    fn forward<B: Backend>(&self, t: &mut Tape<B>, checkpoint: bool) -> Var {
        let mut x = self.x;
        let mut first_gate = None;
        for (l, &p) in self.params.iter().enumerate() {
            let outs = if checkpoint {
                t.checkpoint(|t| layer(t, x, p)).unwrap()
            } else {
                layer(t, x, p).unwrap()
            };
            x = outs[0];
            if l == 0 {
                first_gate = Some(outs[1]);
            }
        }
        let up = t.linear(x, self.params[0][1]).unwrap();
        t.mul(up, first_gate.unwrap()).unwrap()
    }
}

fn fill_for<B: Backend>(t: &Tape<B>, var: Var, value: f32) -> Result<Tensor, OjasError> {
    let v = t.value(var)?;
    let n = v.num_elements()?;
    Tensor::from_f32(&vec![value; n], v.shape(), t.backend().budget())
}

fn grads(backend: CpuBackend, checkpoint: bool, seed: f32) -> Vec<Vec<u32>> {
    let mut t = Tape::new(backend);
    let m = Model::new(&mut t);
    let root = m.forward(&mut t, checkpoint);
    let grad = fill_for(&t, root, seed).unwrap();
    t.backward_with_grad(root, grad).unwrap();
    m.leaves()
        .into_iter()
        .map(|v| {
            bits(
                t.grad(v)
                    .unwrap()
                    .present()
                    .expect("every leaf gets a gradient"),
            )
        })
        .collect()
}

#[test]
fn checkpointed_gradients_equal_the_direct_recording_bit_for_bit() {
    for numerics in [Numerics::Exact, Numerics::Fast] {
        for seed in [1.0, 0.25] {
            let direct = grads(cpu(numerics), false, seed);
            let checkpointed = grads(cpu(numerics), true, seed);
            assert_eq!(direct.len(), 1 + 4 * LAYERS);
            for (i, (d, c)) in direct.iter().zip(&checkpointed).enumerate() {
                assert_eq!(d, c, "{numerics:?}, seed {seed}: leaf {i}");
            }
        }
    }
}

#[test]
fn a_second_backward_gives_the_same_bits() {
    let mut t = Tape::new(cpu(Numerics::Fast));
    let m = Model::new(&mut t);
    let root = m.forward(&mut t, true);
    let read = |t: &Tape| -> Vec<Vec<u32>> {
        m.leaves()
            .iter()
            .map(|&v| bits(t.grad(v).unwrap().present().unwrap()))
            .collect()
    };
    let g1 = fill_for(&t, root, 1.0).unwrap();
    t.backward_with_grad(root, g1).unwrap();
    let first = read(&t);
    t.clear_grads();
    let g2 = fill_for(&t, root, 1.0).unwrap();
    t.backward_with_grad(root, g2).unwrap();
    assert_eq!(first, read(&t));
}

/// The forward keeps each segment's outputs only, so it holds less than the
/// direct recording, and the backward peak is lower too: one segment's
/// values are live at a time.
#[test]
fn the_forward_releases_the_segment_and_the_peak_drops() {
    let measure = |checkpoint: bool| {
        let budget = Budget::new(1 << 26);
        let mut t = Tape::new(CpuBackend::new(budget.clone()));
        let m = Model::new(&mut t);
        let before = budget.live_bytes().unwrap();
        budget.reset_peak();
        let root = m.forward(&mut t, checkpoint);
        let after_forward = budget.live_bytes().unwrap() - before;
        let grad = fill_for(&t, root, 1.0).unwrap();
        t.backward_with_grad(root, grad).unwrap();
        (after_forward, budget.peak_bytes() - before)
    };
    let (direct_live, direct_peak) = measure(false);
    let (ckpt_live, ckpt_peak) = measure(true);
    // A layer recorded directly keeps h, d and y ([ROWS, DIM]) and a, s, u
    // and m ([ROWS, HIDDEN]). Checkpointed it keeps its two outputs, y and a.
    let rows = |n: usize| (ROWS * n * 4) as u64;
    let dropped = (rows(DIM) * 2 + rows(HIDDEN) * 3) * LAYERS as u64;
    assert_eq!(
        direct_live - ckpt_live,
        dropped,
        "forward: direct {direct_live} B, checkpointed {ckpt_live} B"
    );
    assert!(
        ckpt_peak < direct_peak,
        "peak: direct {direct_peak} B, checkpointed {ckpt_peak} B"
    );
}

/// An output with no consumer is fine: only the outputs with a gradient are
/// seeded. A segment none of whose outputs reaches the root is not
/// recomputed, and its inputs get nothing from it.
#[test]
fn unused_outputs_and_unused_segments_match_the_direct_recording() {
    let run = |checkpoint: bool| {
        let mut t = Tape::new(cpu(Numerics::Exact));
        let m = Model::new(&mut t);
        let (p, q) = (m.params[0], m.params[1]);
        let seg = |t: &mut Tape, p| {
            if checkpoint {
                t.checkpoint(|t| layer(t, m.x, p)).unwrap()
            } else {
                layer(t, m.x, p).unwrap()
            }
        };
        let used = seg(&mut t, p);
        seg(&mut t, q);
        // Only the second output (the gate projection) reaches the root.
        let root = t.silu(used[1]).unwrap();
        let grad = fill_for(&t, root, 1.0).unwrap();
        t.backward_with_grad(root, grad).unwrap();
        for v in q {
            assert!(
                matches!(t.grad(v), Ok(ojas_autograd::Grad::NotComputed)),
                "an unused segment's input got a gradient"
            );
        }
        assert!(
            matches!(t.grad(p[3]), Ok(ojas_autograd::Grad::NotComputed)),
            "the down projection does not reach the gate"
        );
        [m.x, p[0], p[1]].map(|v| bits(t.grad(v).unwrap().present().unwrap()))
    };
    assert_eq!(run(true), run(false));
}

/// Every op kind whose forward returns something beside its value (GDN
/// state checkpoints, the fused cross-entropy's gradients) has it dropped
/// with the segment and recomputed by the replay, with the same bits.
#[test]
fn gdn_and_the_fused_loss_inside_a_segment_match_the_direct_recording() {
    const B: usize = 1;
    const T: usize = 70;
    const H: usize = 2;
    const DK: usize = 4;
    const DV: usize = 3;
    let run = |checkpoint: bool| {
        let mut t = Tape::new(cpu(Numerics::Exact));
        let q = leaf(&mut t, 1, &[B, T, H, DK], -1.0, 1.0);
        let k = leaf(&mut t, 2, &[B, T, H, DK], -1.0, 1.0);
        let v = leaf(&mut t, 3, &[B, T, H, DV], -1.0, 1.0);
        let g = leaf(&mut t, 4, &[B, T, H], -1.0, -0.05);
        let beta = leaf(&mut t, 5, &[B, T, H], 0.1, 0.9);
        let w = leaf(&mut t, 6, &[11, H * DV], -0.5, 0.5);
        let budget = t.backend().budget().clone();
        let targets: Vec<u32> = (0..(B * T) as u32).map(|i| (i * 7) % 11).collect();
        let targets = Tensor::from_u32(&targets, &[B * T], &budget).unwrap();
        let chunk = CeChunk { rows: 16, cols: 4 };
        let body = |t: &mut Tape| -> Result<Vec<Var>, OjasError> {
            let o = t.chunked_gdn(q, k, v, g, beta)?;
            let o = t.reshape(o, &[B * T, H * DV])?;
            let loss = t.linear_cross_entropy(o, w, targets.clone(), None, chunk)?;
            Ok(vec![loss])
        };
        let loss = if checkpoint {
            t.checkpoint(body).unwrap()[0]
        } else {
            body(&mut t).unwrap()[0]
        };
        t.backward_seeded(loss, 0.5).unwrap();
        [q, k, v, g, beta, w].map(|x| bits(t.grad(x).unwrap().present().unwrap()))
    };
    assert_eq!(run(true), run(false));
}

/// Attention, the gate, value residual, RoPE and permute inside a segment,
/// the ops of the nanolab block, give the direct recording's bits.
#[test]
fn attention_ops_inside_a_segment_match_the_direct_recording() {
    const B: usize = 2;
    const T: usize = 6;
    const H: usize = 2;
    const D: usize = 4;
    let run = |checkpoint: bool, numerics: Numerics| {
        let mut t = Tape::new(cpu(numerics));
        let q = leaf(&mut t, 1, &[B, T, H, D], -1.0, 1.0);
        let k = leaf(&mut t, 2, &[B, T, H, D], -1.0, 1.0);
        let v = leaf(&mut t, 3, &[B, T, H, D], -1.0, 1.0);
        let v0 = leaf(&mut t, 4, &[B, T, H, D], -1.0, 1.0);
        let lambda = leaf(&mut t, 5, &[1], -1.0, 1.0);
        let x = leaf(&mut t, 6, &[B, T, H * D], -1.0, 1.0);
        let gw = leaf(&mut t, 7, &[H, H * D], -0.5, 0.5);
        let gb = leaf(&mut t, 8, &[H], -0.5, 0.5);
        let budget = t.backend().budget().clone();
        let table = |seed| Tensor::from_f32(&vals(seed, T * D, -1.0, 1.0), &[T, D], &budget);
        let (cos, sin) = (table(9).unwrap(), table(10).unwrap());
        let swap = [0usize, 2, 1, 3];
        let body = |t: &mut Tape| -> Result<Vec<Var>, OjasError> {
            let qr = t.rope(q, cos.clone(), sin.clone())?;
            let kr = t.rope(k, cos.clone(), sin.clone())?;
            let vb = t.value_residual(v, v0, lambda)?;
            let (qh, kh, vh) = (
                t.permute(qr, &swap)?,
                t.permute(kr, &swap)?,
                t.permute(vb, &swap)?,
            );
            let y = t.causal_sdpa(qh, kh, vh, None)?;
            let y = t.permute(y, &swap)?;
            let y = t.per_head_gate(x, gw, gb, y)?;
            Ok(vec![y, vb])
        };
        let outs = if checkpoint {
            t.checkpoint(body).unwrap()
        } else {
            body(&mut t).unwrap()
        };
        let root = t.mul(outs[0], outs[0]).unwrap();
        let other = t.reshape(outs[1], &[B, T, H, D]).unwrap();
        let root = t.mul(root, other).unwrap();
        let grad = fill_for(&t, root, 1.0).unwrap();
        t.backward_with_grad(root, grad).unwrap();
        [q, k, v, v0, lambda, x, gw, gb].map(|x| bits(t.grad(x).unwrap().present().unwrap()))
    };
    for numerics in [Numerics::Exact, Numerics::Fast] {
        assert_eq!(run(true, numerics), run(false, numerics), "{numerics:?}");
    }
}

#[test]
fn refusals_leave_the_tape_as_it_was() {
    let budget = Budget::new(1 << 26);
    let mut t = Tape::new(CpuBackend::new(budget.clone()));
    let m = Model::new(&mut t);
    let (x, p) = (m.x, m.params[0]);
    let live = budget.live_bytes().unwrap();
    let next_index = 1 + 4 * LAYERS;
    let mut other_tape = Tape::new(CpuBackend::new(Budget::new(1 << 20)));
    let foreign = leaf(&mut other_tape, 77, &[1], 0.0, 1.0);

    type Body = Box<dyn FnOnce(&mut Tape) -> Result<Vec<Var>, OjasError>>;
    let cases: Vec<(&str, Body)> = vec![
        (
            "no outputs",
            Box::new(move |t| layer(t, x, p).map(|_| Vec::new())),
        ),
        (
            "an input as output",
            Box::new(move |t| layer(t, x, p).map(|_| vec![x])),
        ),
        (
            "an output twice",
            Box::new(move |t| layer(t, x, p).map(|o| vec![o[0], o[0]])),
        ),
        (
            "a leaf inside",
            Box::new(move |t| {
                let w = leaf(t, 99, &[DIM], 0.5, 1.5);
                Ok(vec![t.rms_norm(x, w, EPS)?])
            }),
        ),
        (
            "an error from the body",
            Box::new(move |t| {
                layer(t, x, p)?;
                // A rank-1 weight is refused by linear_forward.
                Ok(vec![t.linear(x, p[0])?])
            }),
        ),
        (
            "a nested checkpoint",
            Box::new(move |t| {
                let inner = t.checkpoint(|t| layer(t, x, p))?;
                Ok(vec![t.silu(inner[0])?])
            }),
        ),
        ("a var off the tape", Box::new(move |_| Ok(vec![foreign]))),
    ];
    for (name, body) in cases {
        let r = t.checkpoint(body);
        assert!(r.is_err(), "{name}: accepted");
        assert_eq!(budget.live_bytes().unwrap(), live, "{name}: values kept");
        let probe = leaf(&mut t, 0, &[1], 0.0, 1.0);
        assert_eq!(probe.index(), next_index, "{name}: nodes kept");
        t.clear();
        let m2 = Model::new(&mut t);
        assert_eq!(m2.x.index(), x.index());
        assert_ne!(m2.x, x);
    }
}

/// A backward that fails part way, in the middle of a segment's replay or
/// between segments, leaves the tape as the forward left it: no node past
/// the forward's, the forward's live bytes and not one byte more, and no
/// gradient on any node, the same again on a second try. Nothing here injects
/// the failure: the budget is capped between the forward's peak and the
/// backward's peak, so the backward runs out of bytes wherever it happens to
/// be at that cap.
///
/// Derivation. The backward succeeds exactly when its peak fits the cap, so a
/// cap in `fwd_peak..bwd_peak` lets the forward through and refuses the
/// backward, and `bwd_peak` itself lets it through with the roomy run's bits.
/// What must hold after a refusal is the forward's live bytes: the seed
/// gradient, every pending segment gradient, every gradient the walk made and
/// every replayed node are the backward's and are freed with it.
#[test]
fn a_failed_backward_replay_leaves_no_nodes_no_bytes_and_no_gradients() {
    fn next_var<B: Backend>(t: &mut Tape<B>, x: Var) -> usize {
        // A reshape to the same shape shares the value and records one node:
        // its index is the number of nodes the tape held before it.
        t.reshape(x, &[ROWS, DIM]).unwrap().index()
    }

    let roomy = Budget::new(1 << 26);
    let mut t = Tape::new(CpuBackend::new(roomy.clone()));
    roomy.reset_peak();
    let m = Model::new(&mut t);
    let root = m.forward(&mut t, true);
    let fwd_peak = roomy.peak_bytes();
    let fwd_live = roomy.live_bytes().unwrap();
    let nodes = next_var(&mut t, m.x);
    assert_eq!(roomy.live_bytes().unwrap(), fwd_live, "the probe allocated");
    roomy.reset_peak();
    let grad = fill_for(&t, root, 1.0).unwrap();
    t.backward_with_grad(root, grad).unwrap();
    let bwd_peak = roomy.peak_bytes();
    let want: Vec<Vec<u32>> = m
        .leaves()
        .into_iter()
        .map(|v| bits(t.grad(v).unwrap().present().unwrap()))
        .collect();
    assert!(
        bwd_peak > fwd_peak + 1024,
        "the backward's peak {bwd_peak} must exceed the forward's {fwd_peak}: nothing to cap between"
    );

    let step = ((bwd_peak - fwd_peak) / 48).max(1) as usize;
    let mut caps: Vec<u64> = (fwd_peak..bwd_peak).step_by(step).collect();
    caps.push(bwd_peak - 1);
    let mut refused = 0;
    for cap in caps {
        let budget = Budget::new(cap);
        let mut t = Tape::new(CpuBackend::new(budget.clone()));
        let m = Model::new(&mut t);
        let root = m.forward(&mut t, true);
        assert_eq!(
            budget.live_bytes().unwrap(),
            fwd_live,
            "cap {cap}: forward bytes"
        );
        for attempt in ["first", "second"] {
            let err = fill_for(&t, root, 1.0)
                .and_then(|g| t.backward_with_grad(root, g))
                .expect_err("a cap below the backward's peak accepted it");
            assert!(
                matches!(err, OjasError::CapacityExceeded { cap: c, .. } if c == cap),
                "cap {cap} {attempt}: {err:?}"
            );
            assert_eq!(
                budget.live_bytes().unwrap(),
                fwd_live,
                "cap {cap} {attempt}: the failed backward kept bytes"
            );
            for v in m.leaves().into_iter().chain(std::iter::once(root)) {
                assert!(
                    matches!(t.grad(v), Ok(ojas_autograd::Grad::NotComputed)),
                    "cap {cap} {attempt}: {v:?} kept a gradient"
                );
            }
        }
        assert_eq!(
            next_var(&mut t, m.x),
            nodes,
            "cap {cap}: replayed nodes kept"
        );
        refused += 1;
    }
    eprintln!(
        "replay sweep: forward peak {fwd_peak}, backward peak {bwd_peak}, {refused} caps refused"
    );
    assert!(refused >= 8, "only {refused} caps were swept");

    let budget = Budget::new(bwd_peak);
    let mut t = Tape::new(CpuBackend::new(budget.clone()));
    let m = Model::new(&mut t);
    let root = m.forward(&mut t, true);
    let grad = fill_for(&t, root, 1.0).unwrap();
    t.backward_with_grad(root, grad)
        .expect("a cap equal to the backward's peak refused it");
    let got: Vec<Vec<u32>> = m
        .leaves()
        .into_iter()
        .map(|v| bits(t.grad(v).unwrap().present().unwrap()))
        .collect();
    assert_eq!(
        got, want,
        "the exact-cap backward differs from the roomy one"
    );
}

#[test]
fn checkpointed_bf16_forward_with_off_backward_matches_direct_bit_for_bit() {
    let run = |checkpoint: bool, backward_bf16: bool| -> Vec<Vec<u32>> {
        let mut t = Tape::new(Autocast::new(cpu(Numerics::Exact)));
        let m = Model::new(&mut t);
        let root = {
            let _region = t.backend().autocast_region(AutocastMode::Bf16).unwrap();
            m.forward(&mut t, checkpoint)
        };
        assert_eq!(t.backend().autocast_mode().unwrap(), AutocastMode::Off);
        if backward_bf16 {
            let _region = t.backend().autocast_region(AutocastMode::Bf16).unwrap();
            let grad = fill_for(&t, root, 1.0).unwrap();
            t.backward_with_grad(root, grad).unwrap();
            assert_eq!(t.backend().autocast_mode().unwrap(), AutocastMode::Bf16);
        } else {
            let grad = fill_for(&t, root, 1.0).unwrap();
            t.backward_with_grad(root, grad).unwrap();
            assert_eq!(t.backend().autocast_mode().unwrap(), AutocastMode::Off);
        }
        m.leaves()
            .into_iter()
            .map(|v| bits(t.grad(v).unwrap().present().unwrap()))
            .collect()
    };

    let direct_off = run(false, false);
    let ckpt_off = run(true, false);
    assert_eq!(
        ckpt_off, direct_off,
        "checkpointed bf16 forward + Off backward must match uncheckpointed bit-for-bit"
    );

    let direct_bf16 = run(false, true);
    let ckpt_bf16 = run(true, true);
    assert_eq!(
        ckpt_bf16, direct_bf16,
        "checkpointed bf16 forward + Bf16 backward must match uncheckpointed bit-for-bit"
    );
}

#[test]
fn rec_add_aligns_tags_with_residual_add_backward_and_keeps_sharing() {
    let budget = Budget::new(1 << 22);
    let make = |seed: u64| {
        Tensor::from_f32(&vals(seed, ROWS * DIM, -1.0, 1.0), &[ROWS, DIM], &budget).unwrap()
    };
    let x_t = make(101);
    let w_t = Tensor::from_f32(&vals(102, DIM * DIM, -0.5, 0.5), &[DIM, DIM], &budget).unwrap();
    let w2_t = Tensor::from_f32(&vals(103, DIM * DIM, -0.5, 0.5), &[DIM, DIM], &budget).unwrap();

    // Mixed addends: `x` is untagged f32 leaf, `h = linear(x, w)` is bf16-tagged,
    // `y = add(x, h)`, `out = linear(y, w2)` -> grad into `add` is bf16-tagged inside
    // Bf16 backward, while `x` is untagged f32. Both branches of `add` must receive
    // COMPUTE_F32 gradients matching `Autocast::residual_add_backward`.
    let mut t = Tape::new(Autocast::new(cpu(Numerics::Exact)));
    let _region = t.backend().autocast_region(AutocastMode::Bf16).unwrap();
    let x = t.leaf(x_t.clone()).unwrap();
    let w = t.leaf(w_t.clone()).unwrap();
    let w2 = t.leaf(w2_t.clone()).unwrap();
    let h = t.linear(x, w).unwrap();
    let y = t.add(x, h).unwrap();
    let out = t.linear(y, w2).unwrap();
    let grad = fill_for(&t, out, 1.0).unwrap();
    t.backward_with_grad(out, grad).unwrap();

    // Manual reference using Autocast::residual_add_backward directly.
    let ac = Autocast::new(cpu(Numerics::Exact));
    let _r = ac.autocast_region(AutocastMode::Bf16).unwrap();
    let h_ref = ac.linear_forward(&x_t, &w_t).unwrap();
    let y_ref = ac.residual_add_forward(&x_t, &h_ref).unwrap();
    let seed = Tensor::from_f32(&vec![1.0; ROWS * DIM], &[ROWS, DIM], ac.budget()).unwrap();
    let (gy_ref, _) = ac.linear_backward(&y_ref, &w2_t, &seed).unwrap();
    assert!(gy_ref.bf16_exact(), "upstream linear grad is bf16-tagged");
    let (mut gx_ref, gh_ref) = ac.residual_add_backward(&x_t, &h_ref, &gy_ref).unwrap();
    assert!(
        !gx_ref.bf16_exact(),
        "mixed addend residual_add_backward clears bf16 tag"
    );
    assert!(!gh_ref.bf16_exact());
    let (gx_lin, _) = ac.linear_backward(&x_t, &w_t, &gh_ref).unwrap();
    ac.accumulate_grad(&mut gx_ref, &gx_lin).unwrap();

    let gx_tape = t.grad(x).unwrap().present().unwrap();
    assert_eq!(
        bits(gx_tape),
        bits(&gx_ref),
        "leaf x grad must match residual_add_backward"
    );
    assert_eq!(gx_tape.bf16_exact(), gx_ref.bf16_exact());
}
