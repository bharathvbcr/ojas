//! The CPU (`Numerics::Exact`) LoRA step's loss and gradient bits on the tiny fixture, pinned:
//! a change to how the tower forms a LoRA site (here, the up-projection accumulated into the
//! base output through `BackendFloat::linear_accumulate` instead of a linear and an add) must
//! leave every bit where it was, with activation checkpointing off and per block. The pins were
//! recorded at 8850840, before that change, and `Numerics::Exact` bits do not depend on the
//! machine or the thread count.

mod qwen35_common;

use ojas_model::ActivationCheckpoint;
use qwen35_common::lora::*;
use qwen35_common::*;

/// FNV-1a over the loss bits and every gradient's module name and bits, in target order.
fn digest(run: &LoraRun) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |bytes: &[u8]| {
        for b in bytes {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    eat(&run.loss.to_bits().to_le_bytes());
    for (module, a, b) in &run.grads {
        eat(module.as_bytes());
        for v in a.iter().chain(b) {
            eat(&v.to_bits().to_le_bytes());
        }
    }
    h
}

/// Recorded at 8850840 (the linear and the add), with checkpointing off and per block.
///
/// `PINNED_DIGEST` was re-recorded (it was `0x8827_3d27_8cfb_8c6c`) when `ojas-cpu`'s
/// `causal_sdpa_backward` gained fixed, thread-count-independent query-row chunking and
/// ascending `(query_head_in_group, chunk)` partial reduction for passes above
/// `2 * TASK_WORK` (the change that re-recorded `qwen35_readout`'s `PIN_GRADS` and
/// `exact_golden.rs`). Both `PINNED_LOSS_BITS` (1 ULP, from `0x412f_7b22`) and
/// `PINNED_DIGEST` (from `0x300d_97a1_b703_1b42`) were re-recorded again when GDN
/// switched to the shared chunked WY decomposition in `ojas-core::gdn_wy`.
const PINNED_LOSS_BITS: u32 = 0x412f_7b21;
const PINNED_DIGEST: u64 = 0x5c9c_19af_f54d_0b6d;

fn step(activations: ActivationCheckpoint) -> (u32, u64) {
    let (d, host, sites) = (data(), host_params(), fixture_sites(&lora_file(), true));
    let o = Opts {
        activations,
        ..Opts::new()
    };
    let run = lora_step(cpu(), &host, &sites, &d, &o);
    (run.loss.to_bits(), digest(&run))
}

#[test]
fn the_lora_step_keeps_its_pinned_bits() {
    let off = step(ActivationCheckpoint::Off);
    let blocks = step(ActivationCheckpoint::Blocks);
    // Checkpointing changes memory, not values.
    assert_eq!(off, blocks, "per-block checkpointing changed the step");
    assert_eq!(off, (PINNED_LOSS_BITS, PINNED_DIGEST), "got {off:#x?}");
}
