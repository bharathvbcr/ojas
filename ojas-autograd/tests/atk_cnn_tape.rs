//! Attack tests for the Tape arms of the lane M ops on the CPU (cards
//! ft-4f11ce5a and ft-96023b34):
//!
//! - `linear` and `linear_bias` with every combination of frozen input,
//!   weight and bias (and a rank past `MAX_BROADCAST_RANK`): a gradient is
//!   present exactly when its operand is trainable, and every present one
//!   equals the all-trainable run bit for bit;
//! - BatchNorm2d with a frozen input, weight or bias;
//! - five training steps of a tiny CNN on one tape cleared between steps,
//!   direct and checkpointed: the running statistics advance once per step
//!   and a checkpoint replay does not update them again;
//! - tanh, reduce_mean and reduce_sum in a checkpoint against the direct walk
//!   and against an `f64` reference;
//! - a refused op leaves the tape as it was; a stale variable after `clear`
//!   is a typed error; a cleared tape computes the same bits again.

mod atk_cnn_net;

use atk_cnn_net::{bits, host, pattern, t, train, EPS, MOMENTUM};
use ojas_autograd::{Tape, Var};
use ojas_core::{Budget, Numerics, OjasError, MAX_BROADCAST_RANK};
use ojas_cpu::CpuBackend;

fn cpu() -> CpuBackend {
    CpuBackend::new(Budget::new(1 << 28)).with_numerics(Numerics::Exact)
}

fn grad_bits(tape: &Tape<CpuBackend>, var: Var) -> Option<Vec<u32>> {
    tape.grad(var).unwrap().present().map(|g| bits(&host(g)))
}

fn ones_for(tape: &Tape<CpuBackend>, var: Var) -> ojas_core::Tensor {
    let v = tape.value(var).unwrap();
    t(&vec![1.0; v.num_elements().unwrap()], v.shape())
}

type Grads = (
    Option<Vec<u32>>,
    Option<Vec<u32>>,
    Option<Vec<u32>>,
    Vec<u32>,
);

/// `z = linear(linear(x, w), other)` with `x` and `w` frozen or live: the bits of
/// each gradient that exists, and `other`'s.
fn linear_run(frozen_x: bool, frozen_w: bool) -> Grads {
    let mut tape = Tape::new(cpu());
    let xv = t(&pattern(6 * 8, 1, 1.0), &[6, 8]);
    let wv = t(&pattern(5 * 8, 2, 1.0), &[5, 8]);
    let x = if frozen_x {
        tape.frozen_leaf(xv).unwrap()
    } else {
        tape.leaf(xv).unwrap()
    };
    let w = if frozen_w {
        tape.frozen_leaf(wv).unwrap()
    } else {
        tape.leaf(wv).unwrap()
    };
    let other = tape.leaf(t(&pattern(3 * 5, 3, 1.0), &[3, 5])).unwrap();
    let y = tape.linear(x, w).unwrap();
    let z = tape.linear(y, other).unwrap();
    let ones = ones_for(&tape, z);
    tape.backward_with_grad(z, ones).unwrap();
    (
        grad_bits(&tape, x),
        grad_bits(&tape, w),
        None,
        grad_bits(&tape, other).unwrap(),
    )
}

#[test]
fn linear_gives_a_gradient_exactly_to_its_trainable_operands_in_every_frozen_combination() {
    let full = linear_run(false, false);
    assert!(full.0.is_some() && full.1.is_some());
    for (frozen_x, frozen_w) in [(false, true), (true, false), (true, true)] {
        let got = linear_run(frozen_x, frozen_w);
        let what = format!("frozen x {frozen_x}, frozen w {frozen_w}");
        assert_eq!(got.0.is_some(), !frozen_x, "{what}: dX is absent, not zero");
        assert_eq!(got.1.is_some(), !frozen_w, "{what}: dW is absent, not zero");
        if let Some(dx) = &got.0 {
            assert_eq!(Some(dx), full.0.as_ref(), "{what}: dX bits");
        }
        if let Some(dw) = &got.1 {
            assert_eq!(Some(dw), full.1.as_ref(), "{what}: dW bits");
        }
        assert_eq!(got.3, full.3, "{what}: the head after it");
    }
}

/// `z = linear(linear_bias(x, w, b), other)` over the given input shape.
fn bias_run(x_shape: &[usize], frozen: [bool; 3]) -> Grads {
    let mut tape = Tape::new(cpu());
    let rows: usize = x_shape[..x_shape.len() - 1].iter().product();
    let k = x_shape[x_shape.len() - 1];
    let leaf = |tape: &mut Tape<CpuBackend>, data: Vec<f32>, shape: &[usize], frozen: bool| {
        let tensor = t(&data, shape);
        if frozen {
            tape.frozen_leaf(tensor).unwrap()
        } else {
            tape.leaf(tensor).unwrap()
        }
    };
    let x = leaf(&mut tape, pattern(rows * k, 1, 1.0), x_shape, frozen[0]);
    let w = leaf(&mut tape, pattern(5 * k, 2, 1.0), &[5, k], frozen[1]);
    let b = leaf(&mut tape, pattern(5, 3, 1.0), &[5], frozen[2]);
    let y = tape.linear_bias(x, w, b).unwrap();
    // The head after it keeps the whole graph trainable even when all three
    // operands are frozen.
    let other = tape.leaf(t(&pattern(3 * 5, 4, 1.0), &[3, 5])).unwrap();
    let z = tape.linear(y, other).unwrap();
    let ones = ones_for(&tape, z);
    tape.backward_with_grad(z, ones).unwrap();
    (
        grad_bits(&tape, x),
        grad_bits(&tape, w),
        grad_bits(&tape, b),
        grad_bits(&tape, other).unwrap(),
    )
}

fn check_bias_combinations(x_shape: &[usize]) {
    let full = bias_run(x_shape, [false; 3]);
    assert!(full.0.is_some() && full.1.is_some() && full.2.is_some());
    for mask in 1u8..8 {
        let frozen = [mask & 1 != 0, mask & 2 != 0, mask & 4 != 0];
        let got = bias_run(x_shape, frozen);
        let what = format!("{x_shape:?} frozen (x, w, b) {frozen:?}");
        assert_eq!(got.0.is_some(), !frozen[0], "{what}: dX");
        assert_eq!(got.1.is_some(), !frozen[1], "{what}: dW");
        assert_eq!(got.2.is_some(), !frozen[2], "{what}: db");
        for (name, part, reference) in [
            ("dX", &got.0, &full.0),
            ("dW", &got.1, &full.1),
            ("db", &got.2, &full.2),
        ] {
            if part.is_some() {
                assert_eq!(part, reference, "{what}: {name} bits");
            }
        }
        assert_eq!(got.3, full.3, "{what}: the head after it");
    }
}

#[test]
fn linear_bias_gives_a_gradient_exactly_to_its_trainable_operands_in_all_eight_combinations() {
    check_bias_combinations(&[6, 8]);
    check_bias_combinations(&[2, 3, 8]);
}

#[test]
fn linear_bias_past_the_broadcast_rank_still_gives_the_full_paths_gradients() {
    // Rank MAX_BROADCAST_RANK + 2: the frozen-input arm falls back to the
    // full backward and drops dX.
    let mut shape = vec![1usize; MAX_BROADCAST_RANK + 1];
    shape[0] = 2;
    shape.push(8);
    check_bias_combinations(&shape);
}

type BnGrads = (Option<Vec<u32>>, Option<Vec<u32>>, Option<Vec<u32>>);

fn bn_run(frozen: [bool; 3]) -> BnGrads {
    let mut tape = Tape::new(cpu());
    let leaf = |tape: &mut Tape<CpuBackend>, data: Vec<f32>, shape: &[usize], frozen: bool| {
        let tensor = t(&data, shape);
        if frozen {
            tape.frozen_leaf(tensor).unwrap()
        } else {
            tape.leaf(tensor).unwrap()
        }
    };
    let x = leaf(
        &mut tape,
        pattern(3 * 2 * 4, 1, 2.0),
        &[3, 2, 2, 2],
        frozen[0],
    );
    let w = leaf(&mut tape, vec![1.5, 0.5], &[2], frozen[1]);
    let b = leaf(&mut tape, vec![0.25, -0.25], &[2], frozen[2]);
    let (y, _) = tape
        .batch_norm2d(
            x,
            w,
            b,
            &t(&[0.0; 2], &[2]),
            &t(&[1.0; 2], &[2]),
            true,
            MOMENTUM,
            EPS,
        )
        .unwrap();
    // Distinct weights, so the plain sum's zero input gradient cannot pass.
    let c = tape
        .frozen_leaf(t(&pattern(3 * 2 * 4, 9, 1.0), &[3, 2, 2, 2]))
        .unwrap();
    let loss = tape.mul(y, c).unwrap();
    let ones = ones_for(&tape, loss);
    tape.backward_with_grad(loss, ones).unwrap();
    (
        grad_bits(&tape, x),
        grad_bits(&tape, w),
        grad_bits(&tape, b),
    )
}

#[test]
fn batch_norm_gives_a_gradient_exactly_to_its_trainable_operands() {
    let full = bn_run([false; 3]);
    assert!(full.0.is_some() && full.1.is_some() && full.2.is_some());
    for mask in 1u8..7 {
        let frozen = [mask & 1 != 0, mask & 2 != 0, mask & 4 != 0];
        let got = bn_run(frozen);
        let what = format!("frozen (x, w, b) {frozen:?}");
        assert_eq!(got.0.is_some(), !frozen[0], "{what}: dx");
        assert_eq!(got.1.is_some(), !frozen[1], "{what}: dweight");
        assert_eq!(got.2.is_some(), !frozen[2], "{what}: dbias");
        for (name, part, reference) in [
            ("dx", &got.0, &full.0),
            ("dweight", &got.1, &full.1),
            ("dbias", &got.2, &full.2),
        ] {
            if part.is_some() {
                assert_eq!(part, reference, "{what}: {name} bits");
            }
        }
    }
}

#[test]
fn five_training_steps_advance_the_running_statistics_and_repeat_exactly() {
    let first = train(Tape::new(cpu()), 5, false, 1e-5);
    let second = train(Tape::new(cpu()), 5, false, 1e-5);
    assert_eq!(first.running_mean.len(), 5);
    assert_eq!(first, second, "two identical runs differ");
    for pair in first
        .running_mean
        .windows(2)
        .chain(first.running_var.windows(2))
    {
        assert_ne!(
            pair[0], pair[1],
            "a step left the statistics where they were"
        );
    }
}

#[test]
fn a_checkpoint_replay_does_not_update_the_running_statistics_again() {
    let direct = train(Tape::new(cpu()), 5, false, 1e-5);
    let replayed = train(Tape::new(cpu()), 5, true, 1e-5);
    assert_eq!(replayed.running_mean, direct.running_mean, "running mean");
    assert_eq!(replayed.running_var, direct.running_var, "running var");
    assert_eq!(
        replayed.params, direct.params,
        "parameters after five steps"
    );
}

fn reference_run(checkpointed: bool) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let mut tape = Tape::new(cpu());
    let data = pattern(3 * 4 * 5, 1, 2.0);
    let x = tape.leaf(t(&data, &[3, 4, 5])).unwrap();
    let s = if checkpointed {
        tape.checkpoint(|tp| {
            let h = tp.tanh(x)?;
            let m = tp.reduce_mean(h, 1)?;
            Ok(vec![tp.reduce_sum(m, 0)?])
        })
        .unwrap()[0]
    } else {
        let h = tape.tanh(x).unwrap();
        let m = tape.reduce_mean(h, 1).unwrap();
        tape.reduce_sum(m, 0).unwrap()
    };
    assert_eq!(tape.value(s).unwrap().shape(), [5].as_slice());
    let value = host(tape.value(s).unwrap());
    let ones = ones_for(&tape, s);
    tape.backward_with_grad(s, ones).unwrap();
    let grad = host(tape.grad(x).unwrap().present().unwrap());
    (bits(&grad), value, grad)
}

#[test]
fn tanh_reduce_mean_reduce_sum_in_a_checkpoint_equal_the_direct_walk_and_the_f64_reference() {
    let (direct_bits, value, grad) = reference_run(false);
    let (replayed_bits, replayed_value, _) = reference_run(true);
    assert_eq!(replayed_bits, direct_bits, "checkpointed gradient bits");
    assert_eq!(
        bits(&replayed_value),
        bits(&value),
        "checkpointed value bits"
    );
    let data = pattern(3 * 4 * 5, 1, 2.0);
    for (k, &got) in value.iter().enumerate() {
        let want: f64 = (0..3)
            .map(|i| {
                (0..4)
                    .map(|j| f64::from(data[(i * 4 + j) * 5 + k]).tanh())
                    .sum::<f64>()
                    / 4.0
            })
            .sum();
        assert!((f64::from(got) - want).abs() <= 1e-6, "value {k}");
    }
    for (i, g) in grad.iter().enumerate() {
        let y = f64::from(data[i]).tanh();
        let want = (1.0 - y * y) / 4.0;
        assert!((f64::from(*g) - want).abs() <= 1e-6, "dx[{i}]");
    }
}

#[test]
fn a_refused_op_leaves_the_tape_as_it_was() {
    let mut tape = Tape::new(cpu());
    let x = tape.leaf(t(&pattern(12, 1, 1.0), &[3, 4])).unwrap();
    assert!(matches!(
        tape.reduce_sum(x, 2),
        Err(OjasError::Shape {
            op: "reduce_sum",
            ..
        })
    ));
    assert!(matches!(
        tape.reduce_mean(x, usize::MAX),
        Err(OjasError::Shape {
            op: "reduce_mean",
            ..
        })
    ));
    // Nothing was recorded for either: the next variable is the next index.
    let y = tape.tanh(x).unwrap();
    assert_eq!(y.index(), x.index() + 1);
    let one = tape.leaf(t(&[1.0, 2.0], &[1, 2, 1, 1])).unwrap();
    let c = tape.leaf(t(&[1.0; 2], &[2])).unwrap();
    let refused = tape.batch_norm2d(
        one,
        c,
        c,
        &t(&[0.0; 2], &[2]),
        &t(&[1.0; 2], &[2]),
        true,
        0.1,
        EPS,
    );
    assert!(matches!(
        refused,
        Err(OjasError::Shape {
            op: "batch_norm_forward",
            ..
        })
    ));
    let z = tape.tanh(y).unwrap();
    assert_eq!(
        z.index(),
        one.index() + 2,
        "the refused batch_norm2d recorded nothing"
    );
    let ones = ones_for(&tape, z);
    tape.backward_with_grad(z, ones).unwrap();
    assert!(matches!(tape.grad(x), Ok(ojas_autograd::Grad::Present(_))));
}

#[test]
fn a_stale_variable_after_clear_is_a_typed_error_and_the_tape_computes_the_same_bits_again() {
    let mut tape = Tape::new(cpu());
    let run = |tape: &mut Tape<CpuBackend>| {
        let x = tape.leaf(t(&pattern(12, 1, 1.0), &[3, 4])).unwrap();
        let h = tape.tanh(x).unwrap();
        let m = tape.reduce_mean(h, 0).unwrap();
        let ones = ones_for(tape, m);
        tape.backward_with_grad(m, ones).unwrap();
        (
            x,
            h,
            m,
            bits(&host(tape.grad(x).unwrap().present().unwrap())),
        )
    };
    let (x, h, m, first) = run(&mut tape);
    tape.clear();
    let mut other = Tape::new(cpu());
    let foreign = other.leaf(t(&[1.0], &[1])).unwrap();
    for stale in [x, h, m, foreign] {
        assert!(tape.value(stale).is_err(), "{stale:?}");
        assert!(tape.grad(stale).is_err(), "{stale:?}");
    }
    let named = |got: Result<Var, OjasError>, op: &str| match got {
        Err(OjasError::OutOfRange { op: named, .. }) => assert_eq!(named, op),
        other => panic!("{op}: expected OutOfRange, got {other:?}"),
    };
    named(tape.tanh(m), "Tape::tanh");
    named(tape.reduce_sum(m, 0), "Tape::reduce_sum");
    named(tape.reduce_mean(m, 0), "Tape::reduce_mean");
    named(tape.avg_pool2d(m, [1, 1], [1, 1]), "Tape::avg_pool2d");
    let refused = tape.batch_norm2d(x, h, m, &t(&[0.0], &[1]), &t(&[1.0], &[1]), false, 0.1, EPS);
    assert!(matches!(
        refused,
        Err(OjasError::OutOfRange {
            op: "Tape::batch_norm2d",
            ..
        })
    ));
    let (_, _, _, again) = run(&mut tape);
    assert_eq!(again, first, "a cleared tape computes different bits");
}
