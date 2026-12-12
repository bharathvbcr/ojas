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
                    && detail.contains("with_bf16_accumulation(false)"),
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
    let mut tape_bf16 = Tape::new(m.with_bf16_accumulation(true));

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
    let g = record(&mut tape_bf16);
    let seed = ones(&tape_bf16, g.out);
    refused(
        "tape backward under bf16",
        tape_bf16.backward_with_grad(g.out, seed),
        op,
    );
    for (i, leaf) in g.leaves.iter().enumerate() {
        assert!(
            matches!(
                tape_bf16.grad(*leaf).unwrap(),
                ojas_autograd::Grad::NotComputed
            ),
            "leaf {i} kept a gradient across a refused backward"
        );
    }
    // A second backward on the same recorded tape refuses the same way.
    let seed = ones(&tape_bf16, g.out);
    refused(
        "tape backward again",
        tape_bf16.backward_with_grad(g.out, seed),
        op,
    );

    // clear() releases everything the refused backward touched.
    tape_bf16.clear();
    m.sync().expect("sync after the refusal");
    assert_eq!(
        m.budget().live_bytes().expect("live bytes"),
        live0,
        "a refused backward leaked budget past clear()"
    );

    // Sibling handle with flag off: forward and backward run.
    let mut tape_f32 = Tape::new(m.with_bf16_accumulation(false));
    if m.has_tensorops() {
        let g = record(&mut tape_f32);
        let seed = ones(&tape_f32, g.out);
        tape_f32
            .backward_with_grad(g.out, seed)
            .expect("f32 backward on sibling f32 tape");
        for (i, leaf) in g.leaves.iter().enumerate() {
            let grad = tape_f32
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
        tape_f32.clear();
    } else {
        eprintln!("skipped the f32 half: this device has no TensorOps");
    }

    // And the bf16 tape still refuses on reuse: sibling f32 handle never mutated it.
    let g = record(&mut tape_bf16);
    let seed = ones(&tape_bf16, g.out);
    refused(
        "tape backward on again",
        tape_bf16.backward_with_grad(g.out, seed),
        op,
    );
    tape_bf16.clear();
}

#[test]
fn tape_causal_sdpa_backward_refuses_under_bf16_and_the_tape_is_reusable_after_clear() {
    check_refused_then_reusable(record_sdpa, "causal_sdpa_backward");
}

#[test]
fn tape_attention_backward_refuses_under_bf16_and_the_tape_is_reusable_after_clear() {
    check_refused_then_reusable(record_attn, "attention_backward");
}

/// With immutable per-handle execution policies, a tape opened on a bf16 handle
/// cannot be silently flipped to f32 between forward and backward by a sibling
/// handle.
#[test]
fn sibling_f32_handle_cannot_flip_bf16_tape_to_run_backward() {
    let Some(m) = backend() else {
        return;
    };
    for (record, op) in [
        (
            record_sdpa as fn(&mut Tape<MetalBackend>) -> Graph,
            "causal_sdpa_backward",
        ),
        (record_attn, "attention_backward"),
    ] {
        let mut tape = Tape::new(m.with_bf16_accumulation(true));
        let g = record(&mut tape);
        let _sibling_f32 = m.with_bf16_accumulation(false);
        let seed = {
            let v = tape.value(g.out).unwrap();
            Tensor::from_f32(
                &vec![1.0; v.num_elements().unwrap()],
                v.shape(),
                tape.backend().budget(),
            )
            .unwrap()
        };
        refused(
            "sibling f32 handle must not mutate bf16 tape policy",
            tape.backward_with_grad(g.out, seed),
            op,
        );
        tape.clear();
    }
}
