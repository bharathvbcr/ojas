//! Frozen leaves (`Tape::frozen_leaf`) and `ojas_core::BackendModule::linear_backward_input`.
//!
//! A frozen leaf has no gradient (absent, not zero) and costs no weight
//! gradient: a linear with a frozen weight runs the dX-only backward, whose
//! result equals the full path's `grad_input` bit for bit and which never
//! allocates the weight-gradient buffer (measured on the backend's budget).

mod common;

use common::{bits, data};
use ojas_autograd::{Grad, Tape};
use ojas_core::{BackendCore, BackendModule, Budget, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_test_support::refusal::expect_refusal;

const BIG: u64 = 1 << 28;

fn t(budget: &Budget, seed: u32, shape: &[usize]) -> Tensor {
    let n = shape.iter().product();
    Tensor::from_f32(&data(seed, n), shape, budget).unwrap()
}

fn ones_like(budget: &Budget, shape: &[usize]) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::from_f32(&vec![1.0; n], shape, budget).unwrap()
}

/// Highest live bytes above the starting level while `f` runs, and the live
/// bytes `f`'s result keeps.
fn measure<R>(budget: &Budget, f: impl FnOnce() -> R) -> (R, u64, u64) {
    let before = budget.live_bytes().unwrap();
    budget.reset_peak();
    let out = f();
    let peak = budget.peak_bytes() - before;
    let kept = budget.live_bytes().unwrap() - before;
    (out, peak, kept)
}

#[test]
fn dx_only_equals_the_full_path_bit_for_bit_and_allocates_no_dw() {
    for numerics in [Numerics::Exact, Numerics::Fast] {
        for (rows, kin, nout) in [(1, 64, 256), (3, 40, 17), (96, 128, 512), (130, 70, 90)] {
            let budget = Budget::new(BIG);
            let be = CpuBackend::new(budget.clone()).with_numerics(numerics);
            let x = t(&budget, 1, &[rows, kin]);
            let w = t(&budget, 2, &[nout, kin]);
            let g = t(&budget, 3, &[rows, nout]);
            let dx_bytes = (rows * kin * 4) as u64;
            let dw_bytes = (nout * kin * 4) as u64;
            let ((full_dx, _full_dw), full_peak, full_kept) =
                measure(&budget, || be.linear_backward(&x, &w, &g).unwrap());
            let (only, peak, kept) =
                measure(&budget, || be.linear_backward_input(&x, &w, &g).unwrap());
            assert_eq!(
                bits(&only),
                bits(&full_dx),
                "{numerics:?} {rows}x{kin}x{nout}"
            );
            assert_eq!(kept, dx_bytes, "only dX stays live");
            assert_eq!(full_kept, dx_bytes + dw_bytes);
            assert!(peak >= dx_bytes);
            assert!(
                peak <= full_peak - dw_bytes,
                "dX-only peak {peak} must be the full peak {full_peak} less dW {dw_bytes}"
            );
        }
    }
}

#[test]
fn dx_only_accepts_the_bf16_weight_the_full_path_accepts() {
    let budget = Budget::new(BIG);
    let be = CpuBackend::new(budget.clone());
    let x = t(&budget, 1, &[4, 32]);
    let w = t(&budget, 2, &[48, 32]);
    let g = t(&budget, 3, &[4, 48]);
    let wb = be.to_bf16(&w).unwrap();
    let (full_dx, _) = be.linear_backward(&x, &wb, &g).unwrap();
    let only = be.linear_backward_input(&x, &wb, &g).unwrap();
    assert_eq!(bits(&only), bits(&full_dx));
}

#[test]
fn dx_only_refuses_what_the_full_path_refuses() {
    let budget = Budget::new(BIG);
    let be = CpuBackend::new(budget.clone());
    let x = t(&budget, 1, &[4, 32]);
    let w = t(&budget, 2, &[48, 32]);
    let bad = t(&budget, 3, &[4, 47]);
    expect_refusal(
        "full path, grad_output of the wrong width",
        be.linear_backward(&x, &w, &bad),
        |e| {
            matches!(
                e,
                OjasError::Shape {
                    op: "linear_backward",
                    ..
                }
            )
        },
    );
    expect_refusal(
        // The dX-only path validates through the full path's dims check, so
        // the refusal carries the full path's op name.
        "dX-only path, grad_output of the wrong width",
        be.linear_backward_input(&x, &w, &bad),
        |e| {
            matches!(
                e,
                OjasError::Shape {
                    op: "linear_backward",
                    ..
                }
            )
        },
    );
    let mut nan = data(3, 4 * 48);
    nan[5] = f32::NAN;
    let g = Tensor::from_f32(&nan, &[4, 48], &budget).unwrap();
    expect_refusal(
        "full path, NaN grad_output",
        be.linear_backward(&x, &w, &g),
        |e| {
            matches!(
                e,
                OjasError::NonFinite {
                    op: "linear_backward"
                }
            )
        },
    );
    expect_refusal(
        "dX-only path, NaN grad_output",
        be.linear_backward_input(&x, &w, &g),
        |e| {
            matches!(
                e,
                OjasError::NonFinite {
                    op: "linear_backward_input"
                }
            )
        },
    );
}

/// `loss = sum(linear(linear(x, w1), w2))` where `frozen` picks which
/// leaves are recorded frozen.
fn run(frozen_w1: bool, frozen_w2: bool) -> (Vec<Option<Vec<u32>>>, u64) {
    let budget = Budget::new(BIG);
    let mut tape = Tape::new(CpuBackend::new(budget.clone()));
    let x = tape.leaf(t(&budget, 1, &[6, 16])).unwrap();
    let mk = |tape: &mut Tape<CpuBackend>, seed, shape: &[usize], frozen| {
        let value = t(&budget, seed, shape);
        if frozen {
            tape.frozen_leaf(value).unwrap()
        } else {
            tape.leaf(value).unwrap()
        }
    };
    let w1 = mk(&mut tape, 2, &[24, 16], frozen_w1);
    let w2 = mk(&mut tape, 3, &[8, 24], frozen_w2);
    let h = tape.linear(x, w1).unwrap();
    let y = tape.linear(h, w2).unwrap();
    let rows = y;
    let seed = ones_like(&Budget::new(BIG), tape.value(rows).unwrap().shape());
    let before = budget.live_bytes().unwrap();
    tape.backward_with_grad(rows, seed).unwrap();
    let grown = budget.live_bytes().unwrap() - before;
    let grads = [x, w1, w2]
        .iter()
        .map(|&v| tape.grad(v).unwrap().present().map(bits))
        .collect();
    (grads, grown)
}

#[test]
fn a_frozen_leaf_has_no_gradient_and_the_others_are_unchanged() {
    let (full, full_bytes) = run(false, false);
    let (frozen, frozen_bytes) = run(true, true);
    assert!(full.iter().all(Option::is_some));
    assert_eq!(frozen[0], full[0], "dX unchanged bit for bit");
    assert!(
        frozen[1].is_none() && frozen[2].is_none(),
        "absent, not zero"
    );
    assert_eq!(full_bytes - frozen_bytes, ((24 * 16 + 8 * 24) * 4) as u64);
    let (mixed, _) = run(true, false);
    assert!(mixed[1].is_none());
    assert_eq!(mixed[0], full[0]);
    assert_eq!(mixed[2], full[2]);
}

#[test]
fn take_grad_of_a_frozen_leaf_is_none() {
    let budget = Budget::new(BIG);
    let mut tape = Tape::new(CpuBackend::new(budget.clone()));
    let x = tape.leaf(t(&budget, 1, &[2, 4])).unwrap();
    let w = tape.frozen_leaf(t(&budget, 2, &[3, 4])).unwrap();
    let y = tape.linear(x, w).unwrap();
    let seed = ones_like(&budget, tape.value(y).unwrap().shape());
    tape.backward_with_grad(y, seed).unwrap();
    assert!(matches!(tape.take_grad(w).unwrap(), Grad::Frozen));
    assert!(tape.take_grad(x).unwrap().present().is_some());
}

#[test]
fn a_frozen_leaf_used_twice_and_through_views_takes_no_gradient() {
    let budget = Budget::new(BIG);
    let mut tape = Tape::new(CpuBackend::new(budget.clone()));
    let x = tape.leaf(t(&budget, 1, &[2, 4])).unwrap();
    let w = tape.frozen_leaf(t(&budget, 2, &[4, 4])).unwrap();
    let view = tape.reshape(w, &[4, 4]).unwrap();
    let a = tape.linear(x, w).unwrap();
    let b = tape.linear(a, view).unwrap();
    let seed = ones_like(&budget, tape.value(b).unwrap().shape());
    tape.backward_with_grad(b, seed).unwrap();
    assert!(
        matches!(tape.grad(w).unwrap(), Grad::Frozen)
            && matches!(tape.grad(view).unwrap(), Grad::Frozen)
    );
    assert!(tape.grad(x).unwrap().present().is_some());

    // The same tensor recorded as a trainable leaf is a separate leaf.
    let mut tape = Tape::new(CpuBackend::new(budget.clone()));
    let x = tape.leaf(t(&budget, 1, &[2, 4])).unwrap();
    let frozen = tape.frozen_leaf(t(&budget, 2, &[4, 4])).unwrap();
    let live = tape.leaf(t(&budget, 2, &[4, 4])).unwrap();
    let a = tape.linear(x, frozen).unwrap();
    let b = tape.linear(a, live).unwrap();
    let seed = ones_like(&budget, tape.value(b).unwrap().shape());
    tape.backward_with_grad(b, seed).unwrap();
    assert!(matches!(tape.grad(frozen).unwrap(), Grad::Frozen));
    assert!(tape.grad(live).unwrap().present().is_some());
}

#[test]
fn a_graph_of_only_frozen_leaves_backwards_without_allocating() {
    let budget = Budget::new(BIG);
    let mut tape = Tape::new(CpuBackend::new(budget.clone()));
    let x = tape.frozen_leaf(t(&budget, 1, &[2, 4])).unwrap();
    let w = tape.frozen_leaf(t(&budget, 2, &[3, 4])).unwrap();
    let y = tape.linear(x, w).unwrap();
    let seed = ones_like(&Budget::new(BIG), tape.value(y).unwrap().shape());
    let ((), peak, kept) = measure(&budget, || tape.backward_with_grad(y, seed).unwrap());
    assert_eq!((peak, kept), (0, 0));
    assert!(
        matches!(tape.grad(x).unwrap(), Grad::Frozen)
            && matches!(tape.grad(w).unwrap(), Grad::Frozen)
            && matches!(tape.grad(y).unwrap(), Grad::NotComputed)
    );
}

#[test]
fn a_frozen_embedding_table_costs_no_table_sized_gradient() {
    let budget = Budget::new(BIG);
    let vocab = 512;
    let dim = 16;
    let table_bytes = (vocab * dim * 4) as u64;
    let peak_of = |frozen: bool| {
        let mut tape = Tape::new(CpuBackend::new(budget.clone()));
        let value = t(&budget, 1, &[vocab, dim]);
        let table = if frozen {
            tape.frozen_leaf(value).unwrap()
        } else {
            tape.leaf(value).unwrap()
        };
        let w = tape.leaf(t(&budget, 2, &[8, dim])).unwrap();
        let ids = Tensor::from_u32(&[3, 7, 7], &[3], &budget).unwrap();
        let e = tape.embedding(table, ids).unwrap();
        let y = tape.linear(e, w).unwrap();
        let seed = ones_like(&Budget::new(BIG), tape.value(y).unwrap().shape());
        let ((), peak, _) = measure(&budget, || tape.backward_with_grad(y, seed).unwrap());
        assert_eq!(tape.grad(table).unwrap().present().is_some(), !frozen);
        peak
    };
    assert!(peak_of(false) >= table_bytes);
    assert!(peak_of(true) < table_bytes);
}

#[test]
fn a_frozen_leaf_inside_a_checkpoint_body_is_refused() {
    let budget = Budget::new(BIG);
    let mut tape = Tape::new(CpuBackend::new(budget.clone()));
    let x = tape.leaf(t(&budget, 1, &[2, 4])).unwrap();
    let w = t(&budget, 2, &[3, 4]);
    let refused = tape.checkpoint(|tp| {
        let f = tp.frozen_leaf(w)?;
        Ok(vec![tp.linear(x, f)?])
    });
    // A leaf recorded inside the body cannot be recomputed: the segment's own
    // Shape refusal, named for the checkpoint (ojas-autograd/src/tape.rs:1458,
    // 1468, from `segment_outputs` with `OP = "Tape::checkpoint"`).
    expect_refusal(
        "a frozen leaf recorded inside a checkpoint body",
        refused,
        |e| {
            matches!(
                e,
                OjasError::Shape { op: "Tape::checkpoint", detail } if detail.contains("recorded a leaf")
            )
        },
    );
}

#[test]
fn a_checkpointed_segment_over_a_frozen_weight_matches_the_direct_walk() {
    let budget = Budget::new(BIG);
    let direct = {
        let mut tape = Tape::new(CpuBackend::new(budget.clone()));
        let x = tape.leaf(t(&budget, 1, &[2, 4])).unwrap();
        let w = tape.frozen_leaf(t(&budget, 2, &[4, 4])).unwrap();
        let y = tape.linear(x, w).unwrap();
        let seed = ones_like(&budget, tape.value(y).unwrap().shape());
        tape.backward_with_grad(y, seed).unwrap();
        bits(tape.grad(x).unwrap().present().unwrap())
    };
    let mut tape = Tape::new(CpuBackend::new(budget.clone()));
    let x = tape.leaf(t(&budget, 1, &[2, 4])).unwrap();
    let w = tape.frozen_leaf(t(&budget, 2, &[4, 4])).unwrap();
    let y = tape.checkpoint(|tp| Ok(vec![tp.linear(x, w)?])).unwrap()[0];
    let seed = ones_like(&budget, tape.value(y).unwrap().shape());
    tape.backward_with_grad(y, seed).unwrap();
    assert_eq!(bits(tape.grad(x).unwrap().present().unwrap()), direct);
    assert!(matches!(tape.grad(w).unwrap(), Grad::Frozen));
}

// ---- a frozen input and `linear_backward_weight` ---------------------------

/// `y = linear(x, w)` with `x` frozen or live; the bits of `grad(w)`, whether
/// `x` has a gradient, and the backward's peak and kept bytes.
fn linear_run(
    frozen_x: bool,
    numerics: Numerics,
    (rows, kin, nout): (usize, usize, usize),
) -> (Vec<u32>, bool, u64, u64) {
    let budget = Budget::new(BIG);
    let mut tape = Tape::new(CpuBackend::new(budget.clone()).with_numerics(numerics));
    let xv = t(&budget, 1, &[rows, kin]);
    let x = if frozen_x {
        tape.frozen_leaf(xv).unwrap()
    } else {
        tape.leaf(xv).unwrap()
    };
    let w = tape.leaf(t(&budget, 2, &[nout, kin])).unwrap();
    let y = tape.linear(x, w).unwrap();
    let seed = ones_like(&Budget::new(BIG), tape.value(y).unwrap().shape());
    let ((), peak, kept) = measure(&budget, || tape.backward_with_grad(y, seed).unwrap());
    (
        bits(tape.grad(w).unwrap().present().unwrap()),
        tape.grad(x).unwrap().present().is_some(),
        peak,
        kept,
    )
}

#[test]
fn a_frozen_input_takes_the_dw_only_backward_and_never_forms_dx() {
    for numerics in [Numerics::Exact, Numerics::Fast] {
        for (rows, kin, nout) in [(1, 64, 256), (3, 40, 17), (96, 128, 512)] {
            let (full_w, full_has_x, full_peak, full_kept) =
                linear_run(false, numerics, (rows, kin, nout));
            let (only_w, only_has_x, peak, kept) = linear_run(true, numerics, (rows, kin, nout));
            assert!(full_has_x && !only_has_x, "absent, not zero");
            assert_eq!(only_w, full_w, "{numerics:?} {rows}x{kin}x{nout}: dW bits");
            let dx_bytes = (rows * kin * 4) as u64;
            assert_eq!(full_kept - kept, dx_bytes, "dX is not kept");
            assert!(
                peak <= full_peak - dx_bytes,
                "dW-only peak {peak} must be the full peak {full_peak} less dX {dx_bytes}"
            );
        }
    }
}

#[test]
fn a_frozen_input_chain_gives_every_weight_the_full_paths_gradient() {
    let run_chain = |frozen_x: bool| {
        let budget = Budget::new(BIG);
        let mut tape = Tape::new(CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact));
        let xv = t(&budget, 1, &[6, 16]);
        let x = if frozen_x {
            tape.frozen_leaf(xv).unwrap()
        } else {
            tape.leaf(xv).unwrap()
        };
        let w1 = tape.leaf(t(&budget, 2, &[24, 16])).unwrap();
        let w2 = tape.leaf(t(&budget, 3, &[8, 24])).unwrap();
        let h = tape.linear(x, w1).unwrap();
        let a = tape.silu(h).unwrap();
        let y = tape.linear(a, w2).unwrap();
        let seed = ones_like(&budget, tape.value(y).unwrap().shape());
        tape.backward_with_grad(y, seed).unwrap();
        (
            bits(tape.grad(w1).unwrap().present().unwrap()),
            bits(tape.grad(w2).unwrap().present().unwrap()),
        )
    };
    assert_eq!(run_chain(true), run_chain(false));
}

#[test]
fn a_linear_with_both_operands_frozen_inside_a_trainable_graph_gives_neither_a_gradient() {
    // Both frozen is the frozen-weight arm (dX only, dropped by the frozen
    // input); the trainable head after it still gets its gradient.
    let budget = Budget::new(BIG);
    let mut tape = Tape::new(CpuBackend::new(budget.clone()));
    let x = tape.frozen_leaf(t(&budget, 1, &[2, 4])).unwrap();
    let w = tape.frozen_leaf(t(&budget, 2, &[3, 4])).unwrap();
    let other = tape.leaf(t(&budget, 3, &[3, 3])).unwrap();
    let y = tape.linear(x, w).unwrap();
    let z = tape.linear(y, other).unwrap();
    let seed = ones_like(&budget, tape.value(z).unwrap().shape());
    tape.backward_with_grad(z, seed).unwrap();
    assert!(
        matches!(tape.grad(x).unwrap(), Grad::Frozen)
            && matches!(tape.grad(w).unwrap(), Grad::Frozen)
    );
    assert!(tape.grad(other).unwrap().present().is_some());
}

#[test]
fn a_frozen_input_through_a_view_takes_the_dw_only_backward() {
    let budget = Budget::new(BIG);
    let reference = |frozen: bool| {
        let mut tape = Tape::new(CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact));
        let xv = t(&budget, 1, &[2, 3, 8]);
        let x = if frozen {
            tape.frozen_leaf(xv).unwrap()
        } else {
            tape.leaf(xv).unwrap()
        };
        let flat = tape.reshape(x, &[6, 8]).unwrap();
        let w = tape.leaf(t(&budget, 2, &[5, 8])).unwrap();
        let y = tape.linear(flat, w).unwrap();
        let seed = ones_like(&budget, tape.value(y).unwrap().shape());
        tape.backward_with_grad(y, seed).unwrap();
        (
            bits(tape.grad(w).unwrap().present().unwrap()),
            tape.grad(x).unwrap().present().is_some(),
        )
    };
    let (live_w, live_x) = reference(false);
    let (frozen_w, frozen_x) = reference(true);
    assert!(live_x && !frozen_x);
    assert_eq!(frozen_w, live_w);
}

#[test]
fn a_frozen_input_of_linear_bias_gives_the_weight_and_bias_the_full_paths_gradients() {
    let run_bias = |frozen_x: bool| {
        let budget = Budget::new(BIG);
        let mut tape = Tape::new(CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact));
        let xv = t(&budget, 1, &[6, 16]);
        let x = if frozen_x {
            tape.frozen_leaf(xv).unwrap()
        } else {
            tape.leaf(xv).unwrap()
        };
        let w = tape.leaf(t(&budget, 2, &[24, 16])).unwrap();
        let b = tape.leaf(t(&budget, 3, &[24])).unwrap();
        let y = tape.linear_bias(x, w, b).unwrap();
        let seed = ones_like(&budget, tape.value(y).unwrap().shape());
        tape.backward_with_grad(y, seed).unwrap();
        (
            bits(tape.grad(w).unwrap().present().unwrap()),
            bits(tape.grad(b).unwrap().present().unwrap()),
            tape.grad(x).unwrap().present().is_some(),
        )
    };
    let (live_w, live_b, live_x) = run_bias(false);
    let (frozen_w, frozen_b, frozen_x) = run_bias(true);
    assert!(live_x && !frozen_x, "absent, not zero");
    assert_eq!(frozen_w, live_w, "dW bits");
    assert_eq!(frozen_b, live_b, "db bits");
}

#[test]
fn detach_shares_storage_yields_frozen_and_stops_gradient() {
    let budget = Budget::new(BIG);
    let mut tape = Tape::new(CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact));
    let x = tape.leaf(t(&budget, 11, &[3, 4])).unwrap();
    let h = tape.relu(x).unwrap();

    let live_before = budget.live_bytes().unwrap();
    let d = tape.detach(h).unwrap();
    let live_after = budget.live_bytes().unwrap();

    assert_eq!(
        live_after, live_before,
        "detach must share storage with zero copy"
    );
    assert!(tape.value(d).unwrap().shares_allocation());
    assert_eq!(bits(tape.value(d).unwrap()), bits(tape.value(h).unwrap()));

    let d_flat = tape.reshape(d, &[12]).unwrap();
    let d_perm = tape.permute(d, &[1, 0]).unwrap();

    // Combine detached branch (weight 5.0) and attached branch (weight 3.0).
    let lhs = tape.scale(d, 5.0).unwrap();
    let rhs = tape.scale(h, 3.0).unwrap();
    let sum = tape.add(lhs, rhs).unwrap();
    let seed = ones_like(&budget, tape.value(sum).unwrap().shape());
    tape.backward_with_grad(sum, seed).unwrap();

    assert!(matches!(tape.grad(d).unwrap(), Grad::Frozen));
    assert!(matches!(tape.take_grad(d).unwrap(), Grad::Frozen));
    assert!(matches!(tape.grad(d_flat).unwrap(), Grad::Frozen));
    assert!(matches!(tape.grad(d_perm).unwrap(), Grad::Frozen));

    let gx = tape
        .grad(x)
        .unwrap()
        .present()
        .unwrap()
        .to_f32_vec()
        .unwrap();
    let xv = tape.value(x).unwrap().to_f32_vec().unwrap();
    for (g, v) in gx.iter().zip(&xv) {
        let expected: f32 = if *v > 0.0 { 3.0 } else { 0.0 };
        assert_eq!(g.to_bits(), expected.to_bits());
    }

    // Verify into_backend consumes the tape cleanly.
    let _be = tape.into_backend();
}

#[test]
fn detach_works_inside_checkpoint_body() {
    let budget = Budget::new(BIG);
    let xv = t(&budget, 17, &[4, 8]);

    // Reference without checkpoint.
    let (ref_out, ref_gx) = {
        let mut tape = Tape::new(CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact));
        let x = tape.leaf(xv.clone()).unwrap();
        let h = tape.relu(x).unwrap();
        let d = tape.detach(h).unwrap();
        let y = tape.add(h, d).unwrap();
        let seed = ones_like(&budget, tape.value(y).unwrap().shape());
        tape.backward_with_grad(y, seed).unwrap();
        (
            bits(tape.value(y).unwrap()),
            bits(tape.grad(x).unwrap().present().unwrap()),
        )
    };

    // With checkpoint around the detach.
    let (ckpt_out, ckpt_gx) = {
        let mut tape = Tape::new(CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact));
        let x = tape.leaf(xv).unwrap();
        let y = tape
            .checkpoint(|t| {
                let h = t.relu(x)?;
                let d = t.detach(h)?;
                Ok(vec![t.add(h, d)?])
            })
            .unwrap()[0];
        let seed = ones_like(&budget, tape.value(y).unwrap().shape());
        tape.backward_with_grad(y, seed).unwrap();
        (
            bits(tape.value(y).unwrap()),
            bits(tape.grad(x).unwrap().present().unwrap()),
        )
    };

    assert_eq!(ckpt_out, ref_out);
    assert_eq!(ckpt_gx, ref_gx);
}
