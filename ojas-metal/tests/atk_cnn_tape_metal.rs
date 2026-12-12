//! The tiny CNN on the Tape on a real Metal device (cards ft-4f11ce5a and
//! ft-96023b34): five training steps on one cleared-and-reused tape, direct
//! and with BatchNorm, ReLU and pooling in a checkpointed segment.
//!
//! - Each step's running statistics are checked against the convolution's own
//!   output (the shared `train` does that) and must advance.
//! - A checkpoint replay must not update them again: the checkpointed run's
//!   statistics equal the direct run's within the Metal tolerance (the
//!   documented bit-equality holds under Exact numerics and on the CPU only).
//! - The Metal trajectory stays near the CPU's after five steps.
//!
//! A missing device fails the test.
#![cfg(target_os = "macos")]

#[path = "../../ojas-autograd/tests/atk_cnn_net/mod.rs"]
mod atk_cnn_net;

use atk_cnn_net::{train, Trace};
use ojas_autograd::Tape;
use ojas_core::Budget;
use ojas_cpu::CpuBackend;
use ojas_metal::MetalBackend;
use ojas_test_support::skip::{open_or_skip, Gpu};

/// The Metal backend, or `None` when `OJAS_ALLOW_NO_GPU=1` and none opens
/// (a missing device fails the test otherwise).
fn metal() -> Option<MetalBackend> {
    open_or_skip(
        Gpu::Metal,
        "MetalBackend::new",
        MetalBackend::new(Budget::new(8 << 30)),
    )
}

fn values(bits: &[u32]) -> Vec<f32> {
    bits.iter().copied().map(f32::from_bits).collect()
}

fn near(what: &str, got: &[u32], want: &[u32], tol: f32) {
    let (got, want) = (values(got), values(want));
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() <= tol * (1.0 + w.abs()),
            "{what}[{i}]: {g} vs {w}"
        );
    }
}

fn near_trace(what: &str, got: &Trace, want: &Trace, tol: f32) {
    for (step, (g, w)) in got.running_mean.iter().zip(&want.running_mean).enumerate() {
        near(&format!("{what} running mean, step {step}"), g, w, tol);
    }
    for (step, (g, w)) in got.running_var.iter().zip(&want.running_var).enumerate() {
        near(&format!("{what} running var, step {step}"), g, w, tol);
    }
    near(
        &format!("{what} parameters"),
        &got.params,
        &want.params,
        tol,
    );
}

#[test]
fn the_cnn_trains_five_steps_on_metal_with_advancing_statistics_near_the_cpu() {
    let Some(m) = metal() else {
        return;
    };
    let on_metal = train(Tape::new(m), 5, false, 1e-4);
    let on_cpu = train(
        Tape::new(CpuBackend::new(Budget::new(1 << 28))),
        5,
        false,
        1e-5,
    );
    assert_eq!(on_metal.running_mean.len(), 5);
    near_trace("metal against cpu", &on_metal, &on_cpu, 2e-3);
}

#[test]
fn a_checkpoint_replay_on_metal_does_not_update_the_running_statistics_again() {
    let (Some(a), Some(b)) = (metal(), metal()) else {
        return;
    };
    let direct = train(Tape::new(a), 5, false, 1e-4);
    let replayed = train(Tape::new(b), 5, true, 1e-4);
    near_trace("checkpointed against direct", &replayed, &direct, 1e-4);
}
