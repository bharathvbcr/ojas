//! Attack tests for lane A (ft-4e2e0193) through the autograd Tape: a forward
//! recorded under Metal bf16 accumulation, then `backward()` refuses naming the
//! attention op, leaves no gradients, and the tape is usable after `clear()`.
//!
//! The same tape records the forward again with the flag off and its backward runs.
//! The flag-on forward then flag-off backward run is the documented gap (owner
//! decision), pinned as today's behaviour.

#![cfg(target_os = "macos")]

use ojas_autograd::{Tape, Var};
use ojas_core::{BackendCore, Budget, OjasError, Tensor};
use ojas_metal::MetalBackend;
use ojas_test_support::skip::{open_or_skip, Gpu};
use ojas_test_support::vals::vals;

/// The Metal backend, or `None` when `OJAS_ALLOW_NO_GPU=1` and none opens
/// (a missing device fails the test otherwise).
fn backend() -> Option<MetalBackend> {
    open_or_skip(
        Gpu::Metal,
        "MetalBackend::new",
        MetalBackend::new(Budget::new(1 << 30)),
    )
}

fn host(seed: u64, shape: &[usize], scale: f32) -> Tensor {
    let n: usize = shape.iter().product();
    let budget = Budget::new(1 << 26);
    Tensor::from_f32(&vals(seed, n, scale), shape, &budget).expect("host tensor")
}

/// A device gradient read back to the host.
fn values(t: &Tensor) -> Vec<f32> {
    let host = t.to_host(&Budget::new(1 << 28)).expect("download");
    host.to_f32_vec().expect("gradient values")
}

/// The leaves and the output of one recorded attention.
struct Graph {
    leaves: Vec<Var>,
    out: Var,
}

/// Causal attention `[1, 2, 40, 32]`.
fn record_sdpa(tape: &mut Tape<MetalBackend>) -> Graph {
    let s = [1usize, 2, 40, 32];
    let q = tape.leaf(host(1, &s, 1.0)).expect("q");
    let k = tape.leaf(host(2, &s, 1.0)).expect("k");
    let v = tape.leaf(host(3, &s, 1.0)).expect("v");
    let out = tape
        .causal_sdpa(q, k, v, None)
        .expect("causal_sdpa forward");
    Graph {
        leaves: vec![q, k, v],
        out,
    }
}

/// General attention with a trainable bias (so `bias_grad` is true), key lengths
/// and Tq != Tk.
fn record_attn(tape: &mut Tape<MetalBackend>) -> Graph {
    let (tq, tk) = (5usize, 40usize);
    let q = tape.leaf(host(1, &[1, 2, tq, 32], 1.0)).expect("q");
    let k = tape.leaf(host(2, &[1, 2, tk, 32], 1.0)).expect("k");
    let v = tape.leaf(host(3, &[1, 2, tk, 32], 1.0)).expect("v");
    let bias = tape.leaf(host(4, &[1, 2, tq, tk], 0.25)).expect("bias");
    let budget = Budget::new(1 << 20);
    let lens = Tensor::from_u32(&[(tk - 3) as u32], &[1], &budget).expect("lens");
    let out = tape
        .attention(q, k, v, Some(bias), Some(lens), false, None)
        .expect("attention forward");
    Graph {
        leaves: vec![q, k, v, bias],
        out,
    }
}

fn refused(what: &str, r: Result<(), OjasError>, op: &str) {
    match r {
        Err(OjasError::Unsupported { op: got, detail }) => {
            assert_eq!(got, op, "{what}: refused under another op name");
            assert!(
                detail.contains("bf16 accumulation")
                    && detail.contains("set_bf16_accumulation(false)"),
                "{what}: detail does not name the cause and the fix: {detail}"
            );
        }
        Err(e) => panic!("{what}: expected Unsupported for {op}, got {e:?}"),
        Ok(()) => panic!("{what}: backward ran under bf16 accumulation instead of refusing"),
    }
}

fn check_refused_then_reusable(record: fn(&mut Tape<MetalBackend>) -> Graph, op: &str) {
    let Some(m) = backend() else {
        return;
    };
    let live0 = m.budget().live_bytes().expect("live bytes");
    let mut tape = Tape::new(m.clone());

    let ones = |t: &Tape<MetalBackend>, var: Var| {
        let v = t.value(var).unwrap();
        Tensor::from_f32(
            &vec![1.0; v.num_elements().unwrap()],
            v.shape(),
            t.backend().budget(),
        )
        .unwrap()
    };

    // Forward under the flag, backward under the flag: refused, no gradient kept.
    m.set_bf16_accumulation(true);
    let g = record(&mut tape);
    let seed = ones(&tape, g.out);
    refused(
        "tape backward under bf16",
        tape.backward_with_grad(g.out, seed),
        op,
    );
    for (i, leaf) in g.leaves.iter().enumerate() {
        assert!(
            matches!(tape.grad(*leaf).unwrap(), ojas_autograd::Grad::NotComputed),
            "leaf {i} kept a gradient across a refused backward"
        );
    }
    // A second backward on the same recorded tape refuses the same way.
    let seed = ones(&tape, g.out);
    refused(
        "tape backward again",
        tape.backward_with_grad(g.out, seed),
        op,
    );

    // clear() releases everything the refused backward touched.
    tape.clear();
    m.sync().expect("sync after the refusal");
    assert_eq!(
        m.budget().live_bytes().expect("live bytes"),
        live0,
        "a refused backward leaked budget past clear()"
    );

    // The same tape, flag off: forward and backward run.
    m.set_bf16_accumulation(false);
    if m.has_tensorops() {
        let g = record(&mut tape);
        let seed = ones(&tape, g.out);
        tape.backward_with_grad(g.out, seed)
            .expect("f32 backward on the reused tape");
        for (i, leaf) in g.leaves.iter().enumerate() {
            let grad = tape
                .grad(*leaf)
                .unwrap()
                .present()
                .unwrap_or_else(|| panic!("leaf {i}: no gradient"));
            let v = values(grad);
            assert!(
                v.iter().all(|x| x.is_finite()),
                "leaf {i}: non-finite gradient"
            );
        }
        tape.clear();
    } else {
        eprintln!("skipped the f32 half: this device has no TensorOps");
    }

    // And back on again: the refusal returns on the same tape.
    m.set_bf16_accumulation(true);
    let g = record(&mut tape);
    let seed = ones(&tape, g.out);
    refused(
        "tape backward on again",
        tape.backward_with_grad(g.out, seed),
        op,
    );
    tape.clear();
    m.set_bf16_accumulation(false);
}

#[test]
fn tape_causal_sdpa_backward_refuses_under_bf16_and_the_tape_is_reusable_after_clear() {
    check_refused_then_reusable(record_sdpa, "causal_sdpa_backward");
}

#[test]
fn tape_attention_backward_refuses_under_bf16_and_the_tape_is_reusable_after_clear() {
    check_refused_then_reusable(record_attn, "attention_backward");
}

/// DOCUMENTED GAP, owner decision (card ft-4e2e0193): the forward recorded with the
/// flag on and the backward walked with the flag off is not refused. Pinned as
/// today's behaviour; if the owner closes the gap, change this test.
#[test]
fn tape_bf16_forward_then_f32_backward_runs_the_documented_gap() {
    let Some(m) = backend() else {
        return;
    };
    if !m.has_tensorops() {
        eprintln!("skipped: this device has no TensorOps, so the f32 backward cannot run");
        return;
    }
    for record in [
        record_sdpa as fn(&mut Tape<MetalBackend>) -> Graph,
        record_attn,
    ] {
        let mut tape = Tape::new(m.clone());
        m.set_bf16_accumulation(true);
        let g = record(&mut tape);
        m.set_bf16_accumulation(false);
        let seed = {
            let v = tape.value(g.out).unwrap();
            Tensor::from_f32(
                &vec![1.0; v.num_elements().unwrap()],
                v.shape(),
                tape.backend().budget(),
            )
            .unwrap()
        };
        tape.backward_with_grad(g.out, seed)
            .expect("documented gap: the backward runs");
        for (i, leaf) in g.leaves.iter().enumerate() {
            let grad = tape
                .grad(*leaf)
                .unwrap()
                .present()
                .unwrap_or_else(|| panic!("leaf {i}: no gradient"));
            let v = values(grad);
            assert!(
                v.iter().all(|x| x.is_finite()),
                "leaf {i}: non-finite gradient"
            );
        }
        tape.clear();
    }
}
