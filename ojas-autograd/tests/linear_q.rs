//! `Tape::linear_q`: a linear over a frozen, resident affine-quantised weight (card ft-5f743c19).
//!
//! The record holds the packed weight and dequantises it to a transient in the forward and again
//! in the backward, so a tape over `linear_q` must give the same values and input gradients, bit
//! for bit, as a tape over a frozen dense leaf holding the host dequantisation of the same
//! quantisation, with and without `checkpoint` (a replay re-runs the record against moved
//! indices), and the same gradient as the backward calls chained by hand
//! (`dequant_affine_bf16`, then `linear_backward_input`, per layer).
//!
//! The dense reference uses the host dequantiser, so this is a composition check, not an oracle
//! for the dequantiser itself (W2's mlx goldens are).

mod common;

use common::Resident;
use ojas_autograd::{Tape, Var};
use ojas_core::{
    dequantize_affine_bf16, f32_to_bf16, quantize_affine, AffineSpec, Backend, BackendId,
    BackendModule, Budget, OjasError, PlacedAffine, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_test_support::vals::vals_range as vals;

const ROWS: usize = 6;
const D0: usize = 128;
const D1: usize = 192;

fn cpu() -> CpuBackend {
    CpuBackend::new(Budget::new(1 << 28))
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_f32_vec()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// Both widths the quantiser has goldens for: every composition check runs at each.
fn specs() -> [AffineSpec; 2] {
    [AffineSpec::q8(), AffineSpec::q4()]
}

/// A bf16 weight `[out, inn]` quantised at `spec` (group 64), as `mx.quantize` does.
fn quantised(
    seed: u64,
    out: usize,
    inn: usize,
    spec: AffineSpec,
    budget: &Budget,
) -> ojas_core::AffineQuantized {
    let bf: Vec<u16> = vals(seed, out * inn, -1.5, 1.5)
        .into_iter()
        .map(f32_to_bf16)
        .collect();
    let w = Tensor::from_bf16_bits(&bf, &[out, inn], budget).unwrap();
    quantize_affine(&w, spec, budget).unwrap()
}

struct Weights {
    q1: ojas_core::AffineQuantized,
    q2: ojas_core::AffineQuantized,
}

fn weights(spec: AffineSpec, budget: &Budget) -> Weights {
    Weights {
        q1: quantised(11, D1, D0, spec, budget),
        q2: quantised(12, D0, D1, spec, budget),
    }
}

fn x_leaf<B: Backend>(tape: &mut Tape<B>) -> Var {
    let budget = tape.backend().budget().clone();
    common::place_leaf(
        tape,
        Tensor::from_f32(&vals(7, ROWS * D0, -1.0, 1.0), &[ROWS, D0], &budget).unwrap(),
    )
    .unwrap()
}

/// The result `(y2 bits, dx bits)` of the two-layer chain over packed weights, optionally with
/// both linears in one checkpointed segment.
fn packed_chain(w: &Weights, checkpointed: bool) -> (Vec<u32>, Vec<u32>) {
    let be = cpu();
    let (p1, p2) = (
        w.q1.clone().place(&be).unwrap(),
        w.q2.clone().place(&be).unwrap(),
    );
    let mut tape = Tape::new(be);
    let x = x_leaf(&mut tape);
    let y2 = if checkpointed {
        tape.checkpoint(|t| {
            let a = t.linear_q(x, &p1)?;
            Ok(vec![t.linear_q(a, &p2)?])
        })
        .unwrap()[0]
    } else {
        let a = tape.linear_q(x, &p1).unwrap();
        tape.linear_q(a, &p2).unwrap()
    };
    let ones =
        Tensor::from_f32(&[1.0f32; ROWS * D0], &[ROWS, D0], tape.backend().budget()).unwrap();
    tape.backward_with_grad(y2, ones).unwrap();
    (
        bits(tape.value(y2).unwrap()),
        bits(tape.grad(x).unwrap().present().expect("x takes a gradient")),
    )
}

/// The same chain over frozen dense leaves holding the host dequantisation.
fn dense_chain(w: &Weights, checkpointed: bool) -> (Vec<u32>, Vec<u32>) {
    let be = cpu();
    let budget = be.budget().clone();
    let d1 = dequantize_affine_bf16(&w.q1, &budget).unwrap();
    let d2 = dequantize_affine_bf16(&w.q2, &budget).unwrap();
    let mut tape = Tape::new(be);
    let x = x_leaf(&mut tape);
    let (f1, f2) = (tape.frozen_leaf(d1).unwrap(), tape.frozen_leaf(d2).unwrap());
    let y2 = if checkpointed {
        tape.checkpoint(|t| {
            let a = t.linear(x, f1)?;
            Ok(vec![t.linear(a, f2)?])
        })
        .unwrap()[0]
    } else {
        let a = tape.linear(x, f1).unwrap();
        tape.linear(a, f2).unwrap()
    };
    let ones = Tensor::from_f32(&[1.0f32; ROWS * D0], &[ROWS, D0], &budget).unwrap();
    tape.backward_with_grad(y2, ones).unwrap();
    (
        bits(tape.value(y2).unwrap()),
        bits(tape.grad(x).unwrap().present().expect("x takes a gradient")),
    )
}

#[test]
fn linear_q_equals_a_frozen_dense_leaf_bitwise_without_checkpointing() {
    for spec in specs() {
        let w = weights(spec, &Budget::new(1 << 28));
        let (packed, dense) = (packed_chain(&w, false), dense_chain(&w, false));
        assert_eq!(packed.0, dense.0, "{spec:?}: forward values differ");
        assert_eq!(packed.1, dense.1, "{spec:?}: input gradients differ");
        // Not vacuous: the chain produces non-trivial values and gradients.
        assert!(packed.0.iter().any(|&b| b != 0) && packed.1.iter().any(|&b| b != 0));
    }
    // The two widths are different weights: a q4 run that silently read q8 would not pass both.
    let (q8, q4) = (
        packed_chain(&weights(AffineSpec::q8(), &Budget::new(1 << 28)), false),
        packed_chain(&weights(AffineSpec::q4(), &Budget::new(1 << 28)), false),
    );
    assert_ne!(
        q8.0, q4.0,
        "q8 and q4 give the same forward: the width is not exercised"
    );
}

/// Inside a checkpointed segment the replay re-records the two linears against moved indices; a
/// missed `moved` arm would read the wrong `x` and the gradient would differ.
#[test]
fn linear_q_equals_a_frozen_dense_leaf_bitwise_under_checkpoint() {
    for spec in specs() {
        let w = weights(spec, &Budget::new(1 << 28));
        let (packed, dense) = (packed_chain(&w, true), dense_chain(&w, true));
        assert_eq!(packed.0, dense.0, "{spec:?}");
        assert_eq!(packed.1, dense.1, "{spec:?}");
        // And checkpointing changes nothing about the values.
        assert_eq!(packed, packed_chain(&w, false), "{spec:?}");
    }
}

/// AGENTS.md step 6: the tape's gradient is the backward chained by hand, bit for bit.
#[test]
fn linear_q_gradient_is_the_hand_chained_backward() {
    for spec in specs() {
        let w = weights(spec, &Budget::new(1 << 28));
        let be = cpu();
        let (p1, p2) = (
            w.q1.clone().place(&be).unwrap(),
            w.q2.clone().place(&be).unwrap(),
        );
        let mut tape = Tape::new(be.clone());
        let x = x_leaf(&mut tape);
        let a = tape.linear_q(x, &p1).unwrap();
        let y2 = tape.linear_q(a, &p2).unwrap();
        let budget = be.budget().clone();
        let seed = Tensor::from_f32(&[1.0f32; ROWS * D0], &[ROWS, D0], &budget).unwrap();
        tape.backward_with_grad(y2, seed.clone()).unwrap();

        let deq = |p: &PlacedAffine| {
            be.dequant_affine_bf16(p.packed(), p.scales(), p.biases(), p.spec())
                .unwrap()
        };
        let (w1, w2) = (deq(&p1), deq(&p2));
        let g1 = be
            .linear_backward_input(tape.value(a).unwrap(), &w2, &seed)
            .unwrap();
        let gx = be
            .linear_backward_input(tape.value(x).unwrap(), &w1, &g1)
            .unwrap();
        assert_eq!(
            bits(tape.grad(x).unwrap().present().unwrap()),
            bits(&gx),
            "{spec:?}"
        );
    }
}

/// The forward value is `linear_forward` over the dequantised weight: no extra rounding.
#[test]
fn linear_q_forward_is_linear_forward_over_the_dequantisation() {
    for spec in specs() {
        let w = weights(spec, &Budget::new(1 << 28));
        let be = cpu();
        let p1 = w.q1.clone().place(&be).unwrap();
        let mut tape = Tape::new(be.clone());
        let x = x_leaf(&mut tape);
        let y = tape.linear_q(x, &p1).unwrap();
        let dense = be
            .dequant_affine_bf16(p1.packed(), p1.scales(), p1.biases(), p1.spec())
            .unwrap();
        let want = be.linear_forward(tape.value(x).unwrap(), &dense).unwrap();
        assert_eq!(bits(tape.value(y).unwrap()), bits(&want), "{spec:?}");
        assert_eq!(tape.value(y).unwrap().shape(), [ROWS, D1]);
    }
}

/// A frozen weight takes no gradient, and the dequantised weight is never a value of the tape.
#[test]
fn linear_q_records_one_value_and_no_dense_weight() {
    let w = weights(AffineSpec::q8(), &Budget::new(1 << 28));
    let be = cpu();
    let p1 = w.q1.clone().place(&be).unwrap();
    let mut tape = Tape::new(be);
    let x = x_leaf(&mut tape);
    let before = tape.len();
    let y = tape.linear_q(x, &p1).unwrap();
    let after = tape.len();
    assert_eq!((before, after), (1, 2), "one record, one value");
    assert_eq!(y.index(), 1);
    for v in tape.values() {
        assert_ne!(
            v.shape(),
            [D1, D0],
            "a dense [out, in] weight is on the tape"
        );
    }
}

// ---- refusals: before any dispatch, and nothing is recorded -----------------------------------

#[test]
fn an_input_of_the_wrong_width_is_a_shape_refusal_and_records_nothing() {
    let w = weights(AffineSpec::q8(), &Budget::new(1 << 28));
    let be = cpu();
    let p1 = w.q1.clone().place(&be).unwrap();
    let mut tape = Tape::new(be);
    let budget = tape.backend().budget().clone();
    let wrong = tape
        .leaf(Tensor::from_f32(&[0.5f32; ROWS * (D0 + 1)], &[ROWS, D0 + 1], &budget).unwrap())
        .unwrap();
    match tape.linear_q(wrong, &p1) {
        Err(OjasError::Shape { op, detail }) => {
            assert_eq!(op, "Tape::linear_q");
            assert!(detail.contains("128"), "{detail}");
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(tape.len(), 1, "a refusal records nothing");
}

#[test]
fn a_variable_that_is_not_on_the_tape_is_out_of_range() {
    let w = weights(AffineSpec::q8(), &Budget::new(1 << 28));
    let be = cpu();
    let p1 = w.q1.clone().place(&be).unwrap();
    let mut tape = Tape::new(be.clone());
    let mut other = Tape::new(be);
    let ghost = x_leaf(&mut other);
    match tape.linear_q(ghost, &p1) {
        Err(OjasError::OutOfRange { op, .. }) => assert_eq!(op, "Tape::linear_q"),
        other => panic!("{other:?}"),
    }
}

/// D9: a weight is placed once, where the tape computes. Host parts on a device tape and device
/// parts on a host tape are both `Placement`, with nothing recorded.
#[test]
fn a_weight_placed_elsewhere_is_a_placement_refusal_both_ways() {
    let w = weights(AffineSpec::q8(), &Budget::new(1 << 28));
    // Host parts on a device tape (the double reports Wgpu).
    let host = w.q1.clone().place(&cpu()).unwrap();
    assert_eq!(host.backend(), BackendId::Cpu);
    let mut device_tape = Tape::new(Resident::new());
    let x = x_leaf(&mut device_tape);
    match device_tape.linear_q(x, &host) {
        Err(OjasError::Placement {
            op,
            expected,
            found,
        }) => {
            assert_eq!(op, "Tape::linear_q");
            assert_eq!((expected, found), (Some(BackendId::Wgpu), None));
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(device_tape.len(), 1);

    // Device parts on a host tape.
    let on_device = w.q1.clone().place(&Resident::new()).unwrap();
    assert_eq!(on_device.backend(), BackendId::Wgpu);
    assert!(
        on_device.packed().device().is_some(),
        "the parts were uploaded"
    );
    let mut host_tape = Tape::new(cpu());
    let x = x_leaf(&mut host_tape);
    match host_tape.linear_q(x, &on_device) {
        Err(OjasError::Placement {
            op,
            expected,
            found,
        }) => {
            assert_eq!(op, "Tape::linear_q");
            assert_eq!((expected, found), (None, Some(BackendId::Wgpu)));
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(host_tape.len(), 1);
}

/// A rank-1 input whose only extent equals the weight's width is refused before any dispatch, as
/// the doc says, whatever a backend's linear would do with it.
#[test]
fn a_rank_one_input_is_a_shape_refusal_and_records_nothing() {
    let w = weights(AffineSpec::q8(), &Budget::new(1 << 28));
    let be = cpu();
    let p1 = w.q1.clone().place(&be).unwrap();
    let mut tape = Tape::new(be);
    let budget = tape.backend().budget().clone();
    let flat = tape
        .leaf(Tensor::from_f32(&[0.5f32; D0], &[D0], &budget).unwrap())
        .unwrap();
    match tape.linear_q(flat, &p1) {
        Err(OjasError::Shape { op, .. }) => assert_eq!(op, "Tape::linear_q"),
        other => panic!("{other:?}"),
    }
    assert_eq!(tape.len(), 1);
}

/// `Tape::dequants` counts the dequantisations a tape dispatched: one per `linear_q` forward,
/// one per backward through it, one more per replayed forward under `checkpoint`, none for a
/// dense linear, and `clear` zeroes it.
#[test]
fn the_tape_counts_its_dequantisations() {
    let w = weights(AffineSpec::q8(), &Budget::new(1 << 28));
    for checkpointed in [false, true] {
        let be = cpu();
        let (p1, p2) = (
            w.q1.clone().place(&be).unwrap(),
            w.q2.clone().place(&be).unwrap(),
        );
        let mut tape = Tape::new(be);
        assert_eq!(tape.dequants(), 0);
        let x = x_leaf(&mut tape);
        let y2 = if checkpointed {
            tape.checkpoint(|t| {
                let a = t.linear_q(x, &p1)?;
                Ok(vec![t.linear_q(a, &p2)?])
            })
            .unwrap()[0]
        } else {
            let a = tape.linear_q(x, &p1).unwrap();
            tape.linear_q(a, &p2).unwrap()
        };
        assert_eq!(tape.dequants(), 2, "after the forward");
        let ones =
            Tensor::from_f32(&[1.0f32; ROWS * D0], &[ROWS, D0], tape.backend().budget()).unwrap();
        tape.backward_with_grad(y2, ones).unwrap();
        assert_eq!(
            tape.dequants(),
            if checkpointed { 6 } else { 4 },
            "after the backward"
        );
        tape.clear();
        assert_eq!(tape.dequants(), 0, "after clear");
    }
    // A dense chain dispatches none.
    let be = cpu();
    let budget = be.budget().clone();
    let d1 = dequantize_affine_bf16(&w.q1, &budget).unwrap();
    let mut tape = Tape::new(be);
    let x = x_leaf(&mut tape);
    let f1 = tape.frozen_leaf(d1).unwrap();
    let y = tape.linear(x, f1).unwrap();
    let ones = Tensor::from_f32(&[1.0f32; ROWS * D1], &[ROWS, D1], &budget).unwrap();
    tape.backward_with_grad(y, ones).unwrap();
    assert_eq!(tape.dequants(), 0);
}
