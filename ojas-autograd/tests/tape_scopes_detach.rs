#![forbid(unsafe_code)]

use ojas_autograd::{Grad, Tape};
use ojas_core::{BackendCore, Budget, CeChunk, DType, OjasError, Tensor};
use ojas_cpu::CpuBackend;

fn cpu_tape(bytes: u64) -> (Budget, Tape<CpuBackend>) {
    let budget = Budget::new(bytes);
    let tape = Tape::new(CpuBackend::new(budget.clone()));
    (budget, tape)
}

#[test]
fn eval_and_train_mode_scopes_nest_and_restore_on_ok_and_err() {
    let (_budget, mut tape) = cpu_tape(1 << 20);
    assert!(tape.is_training());
    assert!(tape.is_grad_enabled());

    let out = tape
        .with_eval_mode(|t| {
            assert!(!t.is_training());
            assert!(t.is_grad_enabled());
            t.with_train_mode(|t2| {
                assert!(t2.is_training());
                Ok(42usize)
            })
        })
        .unwrap();
    assert_eq!(out, 42);
    assert!(tape.is_training());

    let err: Result<(), OjasError> = tape.with_eval_mode(|t| {
        assert!(!t.is_training());
        Err(OjasError::NonFinite { op: "test" })
    });
    assert!(matches!(err, Err(OjasError::NonFinite { .. })));
    assert!(tape.is_training());

    let err: Result<(), OjasError> = tape.with_eval_mode(|t| {
        t.with_train_mode(|t2| {
            assert!(t2.is_training());
            Err(OjasError::NonFinite { op: "test" })
        })
    });
    assert!(matches!(err, Err(OjasError::NonFinite { .. })));
    assert!(tape.is_training());

    let err: Result<(), OjasError> = tape.with_no_grad(|t| {
        assert!(!t.is_grad_enabled());
        Err(OjasError::NonFinite { op: "test" })
    });
    assert!(matches!(err, Err(OjasError::NonFinite { .. })));
    assert!(tape.is_grad_enabled());
}

#[test]
fn with_no_grad_preserves_outer_vars_and_skips_backward_state() {
    let (budget, mut tape) = cpu_tape(16 << 20);
    let x = tape
        .leaf(Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], &budget).unwrap())
        .unwrap();
    let w = tape
        .leaf(Tensor::from_f32(&[0.5, -0.5, 1.0, 0.25], &[2, 2], &budget).unwrap())
        .unwrap();
    let targets = Tensor::from_u32(&[0, 1], &[2], &budget).unwrap();
    let chunk = CeChunk { rows: 2, cols: 2 };

    let (y_ng, loss_ng, leaf_ng) = tape
        .with_no_grad(|t| {
            let y = t.linear(x, w)?;
            let loss = t.linear_cross_entropy(x, w, targets.clone(), None, chunk)?;
            let l = t.leaf(Tensor::from_f32(&[2.0, 2.0, 2.0, 2.0], &[2, 2], &budget)?)?;
            Ok((y, loss, l))
        })
        .unwrap();

    // Outer vars remain valid and usable after with_no_grad exits.
    assert!(tape.is_grad_enabled());
    assert_eq!(tape.value(x).unwrap().shape(), &[2, 2]);
    assert_eq!(tape.value(w).unwrap().shape(), &[2, 2]);
    assert!(matches!(tape.grad(y_ng).unwrap(), Grad::Frozen));
    assert!(matches!(tape.grad(loss_ng).unwrap(), Grad::Frozen));
    assert!(matches!(tape.grad(leaf_ng).unwrap(), Grad::Frozen));

    // Backward on a node created inside with_no_grad succeeds cleanly and does
    // not propagate gradients into outer leaves.
    tape.backward(loss_ng).unwrap();
    assert!(matches!(tape.grad(x).unwrap(), Grad::NotComputed));
    assert!(matches!(tape.grad(w).unwrap(), Grad::NotComputed));
    assert!(matches!(tape.grad(loss_ng).unwrap(), Grad::Frozen));

    // Mixing an outer trainable var with a no_grad var propagates gradients only
    // to the trainable branch.
    tape.clear_grads();
    let z = tape.mul(x, y_ng).unwrap();
    let sum_cols = tape.reduce_sum(z, 1).unwrap();
    let scalar = tape.reduce_sum(sum_cols, 0).unwrap();
    tape.backward(scalar).unwrap();
    let gx = tape
        .grad(x)
        .unwrap()
        .present()
        .expect("x receives gradient through direct mul branch")
        .to_f32_vec()
        .unwrap();
    let y_vals = tape.value(y_ng).unwrap().to_f32_vec().unwrap();
    assert_eq!(gx, y_vals);
    assert!(matches!(tape.grad(w).unwrap(), Grad::NotComputed));
}

#[test]
fn with_no_grad_refused_inside_checkpoint_and_checkpoint_runs_under_no_grad() {
    let (budget, mut tape) = cpu_tape(8 << 20);
    let x = tape
        .leaf(Tensor::from_f32(&[1.0, 2.0], &[1, 2], &budget).unwrap())
        .unwrap();
    let len_before = tape.len();

    let err = tape
        .checkpoint(|t| t.with_no_grad(|t2| Ok(vec![t2.relu(x)?])))
        .unwrap_err();
    assert!(matches!(
        err,
        OjasError::Unsupported {
            op: "Tape::with_no_grad",
            ..
        }
    ));
    assert!(tape.is_grad_enabled());
    assert_eq!(tape.len(), len_before);

    // Calling checkpoint while already in with_no_grad runs eagerly.
    let expected_var = tape.relu(x).unwrap();
    let expected = tape.value(expected_var).unwrap().to_f32_vec().unwrap();
    let out = tape
        .with_no_grad(|t| {
            let outs = t.checkpoint(|t2| Ok(vec![t2.relu(x)?]))?;
            Ok(outs[0])
        })
        .unwrap();
    assert_eq!(tape.value(out).unwrap().to_f32_vec().unwrap(), expected);
    assert!(matches!(tape.grad(out).unwrap(), Grad::Frozen));
}

#[test]
fn detach_stops_gradient_returns_frozen_and_shares_storage() {
    let (budget, mut tape) = cpu_tape(8 << 20);
    let x_t = Tensor::from_f32(&[2.0, -3.0, 4.0], &[1, 3], &budget).unwrap();
    let x = tape.leaf(x_t).unwrap();

    let live_before = budget.live_bytes().unwrap();
    let d = tape.detach(x).unwrap();
    // Detach shares tensor storage without copying bytes.
    assert_eq!(budget.live_bytes().unwrap(), live_before);
    assert!(tape.value(x).unwrap().shares_allocation());
    assert!(tape.value(d).unwrap().shares_allocation());
    assert_eq!(
        tape.value(d).unwrap().to_f32_vec().unwrap(),
        vec![2.0, -3.0, 4.0]
    );
    assert!(matches!(tape.grad(d).unwrap(), Grad::Frozen));

    // y = sum(x * detach(x)) => dy/dx = detach(x), NOT 2 * x.
    let prod = tape.mul(x, d).unwrap();
    let s1 = tape.reduce_sum(prod, 1).unwrap();
    let loss = tape.reduce_sum(s1, 0).unwrap();
    tape.backward(loss).unwrap();

    assert!(matches!(tape.grad(d).unwrap(), Grad::Frozen));
    let gx = tape
        .grad(x)
        .unwrap()
        .present()
        .expect("x receives gradient")
        .to_f32_vec()
        .unwrap();
    assert_eq!(gx, vec![2.0, -3.0, 4.0]);
}

#[test]
fn detach_succeeds_inside_checkpoint() {
    let (budget, mut tape) = cpu_tape(8 << 20);
    let x = tape
        .leaf(Tensor::from_f32(&[3.0, -5.0, 7.0], &[1, 3], &budget).unwrap())
        .unwrap();

    // Case 1: detach as an intermediate node inside checkpoint.
    let outs = tape
        .checkpoint(|t| {
            let d = t.detach(x)?;
            let y = t.mul(x, d)?;
            Ok(vec![y])
        })
        .unwrap();
    let s1 = tape.reduce_sum(outs[0], 1).unwrap();
    let loss = tape.reduce_sum(s1, 0).unwrap();
    tape.backward(loss).unwrap();

    let gx = tape
        .grad(x)
        .unwrap()
        .present()
        .expect("x receives gradient from non-detached branch")
        .to_f32_vec()
        .unwrap();
    assert_eq!(gx, vec![3.0, -5.0, 7.0]);

    // Case 2: detach returned directly as checkpoint output stops all gradient flow.
    tape.clear();
    let x2 = tape
        .leaf(Tensor::from_f32(&[1.0, 2.0, 3.0], &[1, 3], &budget).unwrap())
        .unwrap();
    let outs2 = tape.checkpoint(|t| Ok(vec![t.detach(x2)?])).unwrap();
    let s1 = tape.reduce_sum(outs2[0], 1).unwrap();
    let loss2 = tape.reduce_sum(s1, 0).unwrap();
    tape.backward(loss2).unwrap();
    assert!(matches!(tape.grad(x2).unwrap(), Grad::NotComputed));
}

#[test]
fn tape_argmax_computes_row_indices_and_is_frozen() {
    let (budget, mut tape) = cpu_tape(4 << 20);
    let logits = tape
        .leaf(Tensor::from_f32(&[0.1, 2.5, -1.0, 4.0, 3.5, 4.1], &[2, 3], &budget).unwrap())
        .unwrap();
    let preds = tape.argmax(logits).unwrap();
    assert!(matches!(tape.grad(preds).unwrap(), Grad::Frozen));
    let val = tape.value(preds).unwrap();
    assert_eq!(val.dtype(), DType::U32);
    assert_eq!(val.shape(), &[2]);
    let host = tape.backend().download(val).unwrap();
    assert_eq!(host.to_u32_vec().unwrap(), vec![1, 2]);
}
