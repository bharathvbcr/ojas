//! The resident q4 base on the Tape, on the CPU backend. q4 carries every clause q8 carries except
//! the multi-step final-adapter comparison against torch (see `qwen35_lora_fq8.rs`).
//!
//! The base is `tests/fixtures/qwen35_tiny_q4` (mlx 0.31.2 q4, group 64) loaded through the explicit
//! opt-in `load_hf_affine_pinned` with its ten adapted linears packed, and its fake-quant twin
//! `qwen35_tiny_fq4` (`mx.dequantize` of the same call, held dense in bf16). Every q8 clause of
//! `qwen35_q8_tape.rs` that says "packed equals dense" is asserted here for q4: the loss and every
//! adapter gradient bit for bit under Off, Blocks and bf16 autocast, Blocks equal to Off, the eager
//! forward, every part's dequantisation per field, and the dequantisation counts. A control shows
//! the q4 and q8 runs differ, so a q4 run that silently read q8 could not pass.

mod common;
mod qwen35_common;
mod qwen35_q8_common;

use ojas_core::Autocast;
use ojas_model::qwen35::{
    bind, bind_frozen_base, forward_hidden, forward_hidden_lora_base, FrozenWeight,
};
use ojas_model::{ActivationCheckpoint, Eval};
use qwen35_common::lora::*;
use qwen35_common::*;
use qwen35_q8_common::*;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn fixed(run: &LoraRun) -> Vec<Vec<u32>> {
    run.grads
        .iter()
        .flat_map(|(_, a, b)| [bits(a), bits(b)])
        .collect()
}

/// The fq4 base over the dense frozen path against the q4 base over the packed path, both over
/// fresh backends `mk` makes, with non-zero `B` so every layer's dX reaches an adapter.
fn assert_q4_equals_fq4<B: ojas_core::Backend>(
    mk: impl Fn() -> B,
    activations: ActivationCheckpoint,
    bf16: bool,
) -> LoraRun {
    let fx = FQ4;
    let (d, sites) = (fx.data(), fixture_sites(&fx.file(), true));
    let opts = || Opts {
        activations,
        bf16,
        ..fx.opts()
    };
    let dense = lora_step(mk(), &fq4_host(), &sites, &d, &opts());
    let backend = mk();
    let packed_base = load_q4(&backend);
    let packed = lora_step_base(backend, &packed_base, &sites, &d, &opts());
    assert_eq!(
        packed.loss.to_bits(),
        dense.loss.to_bits(),
        "loss {} against {}",
        packed.loss,
        dense.loss
    );
    assert_eq!(fixed(&packed), fixed(&dense), "adapter gradients differ");
    assert!(packed
        .grads
        .iter()
        .any(|(_, a, b)| a.iter().chain(b).any(|&x| x != 0.0)));
    packed
}

#[test]
fn q4_base_loss_and_adapter_grads_equal_fq4_bitwise_off() {
    assert_q4_equals_fq4(cpu, ActivationCheckpoint::Off, false);
}

#[test]
fn q4_base_loss_and_adapter_grads_equal_fq4_bitwise_blocks() {
    assert_q4_equals_fq4(cpu, ActivationCheckpoint::Blocks, false);
}

#[test]
fn q4_base_equals_fq4_bitwise_under_bf16_autocast_off_and_blocks() {
    for activations in [ActivationCheckpoint::Off, ActivationCheckpoint::Blocks] {
        assert_q4_equals_fq4(|| Autocast::new(cpu()), activations, true);
    }
}

/// Checkpointing changes memory, not values, over the q4 base too; and the q4 run is not the q8
/// run (the control that the width is exercised).
#[test]
fn the_q4_base_gives_the_same_bits_under_off_and_blocks_and_differs_from_q8() {
    let off = assert_q4_equals_fq4(cpu, ActivationCheckpoint::Off, false);
    let fx = FQ4;
    let (d, sites) = (fx.data(), fixture_sites(&fx.file(), true));
    let run = |activations, q4: bool| {
        let backend = cpu();
        let base = if q4 {
            load_q4(&backend)
        } else {
            load_q8(&backend)
        };
        let o = Opts {
            activations,
            ..fx.opts()
        };
        lora_step_base(backend, &base, &sites, &d, &o)
    };
    let blocks = run(ActivationCheckpoint::Blocks, true);
    assert_eq!(off.loss.to_bits(), blocks.loss.to_bits());
    assert_eq!(fixed(&off), fixed(&blocks));
    let q8 = run(ActivationCheckpoint::Off, false);
    assert_ne!(
        q8.loss.to_bits(),
        off.loss.to_bits(),
        "q4 and q8 give the same loss"
    );
}

/// An eager forward over the packed q4 base equals the eager forward over the fq4 base.
#[test]
fn eval_over_the_q4_base_equals_eval_over_the_fq4_base_bitwise() {
    let (s, d) = (spec(), FQ4.data());
    let mut e = Eval::new(cpu());
    let dense = bind(&mut e, &fq4_host()).unwrap();
    let want = forward_hidden(
        &mut e,
        &s,
        &dense,
        &d.ids,
        &d.tables,
        ActivationCheckpoint::Off,
    )
    .unwrap();
    let base = load_q4(e.backend());
    let packed = bind_frozen_base(&mut e, &base).unwrap();
    let got = forward_hidden_lora_base(
        &mut e,
        &s,
        &packed,
        None,
        &d.ids,
        &d.tables,
        ActivationCheckpoint::Off,
    )
    .unwrap();
    assert_eq!(got.shape(), want.shape());
    let (got, want) = (got.to_f32_vec().unwrap(), want.to_f32_vec().unwrap());
    assert!(want.iter().any(|&x| x != 0.0));
    assert_eq!(bits(&got), bits(&want));
}

/// All 16 parts, per field: each packed q4 part dequantises to its fq4 field, at width 4.
#[test]
fn every_frozen_weight_dequantises_to_the_fq4_field_cpu() {
    let be = cpu();
    let (q4, fq4) = (load_q4(&be), fq4_host());
    let (packed, dense) = (wrapped_fields(&q4), wrapped_fields(&fq4));
    assert_eq!((packed.len(), dense.len()), (WRAPPED_PARTS, WRAPPED_PARTS));
    for ((name, w), (other, want)) in packed.into_iter().zip(dense) {
        assert_eq!(name, other);
        let FrozenWeight::Quant(q) = w else {
            panic!("{name} is not packed");
        };
        assert_eq!(q.spec(), ojas_core::AffineSpec::q4(), "{name}");
        assert_eq!([q.rows(), q.cols()], want.shape(), "{name}");
        assert_eq!(
            host_bits(&be, &dequant(&be, q)),
            want.bf16_slice().unwrap(),
            "{name}"
        );
    }
}

/// The dequantisation counts do not depend on the width: twice per part without checkpointing,
/// three times under Blocks, nothing at the bind.
#[test]
fn a_q4_step_dequantises_two_or_three_times_per_linear() {
    let base = load_q4(&cpu());
    let off = counted_step(cpu(), &base, ActivationCheckpoint::Off, false);
    assert_eq!(
        (off.after_bind, off.after_forward, off.after_backward),
        (0, WRAPPED_PARTS, 2 * WRAPPED_PARTS)
    );
    let blocks = counted_step(cpu(), &base, ActivationCheckpoint::Blocks, false);
    assert_eq!(
        (
            blocks.after_bind,
            blocks.after_forward,
            blocks.after_backward
        ),
        (0, WRAPPED_PARTS, 3 * WRAPPED_PARTS)
    );
}

/// Over the full (b') schedule (`STEPS` AdamW steps from the fq4 fixture's init, B starting
/// at zero, the same batch every step) the resident q4 base gives the fq4 twin's losses and final
/// adapters bit for bit. The resident run dequantised twice per wrapped part on every step and the
/// twin never did, so the packed path ran; every B ended non-zero, so the later steps had a
/// non-zero dA.
#[test]
fn the_full_adamw_schedule_over_the_q4_base_equals_the_fq4_twin_bitwise() {
    let backend = cpu();
    let packed = trajectory_over(
        FQ4,
        backend.clone(),
        &load_q4(&backend),
        &FQ4.config(),
        adamw(),
    );
    let twin = trajectory_over(
        FQ4,
        cpu(),
        &fq4_host().frozen_view(),
        &FQ4.config(),
        adamw(),
    );
    assert_eq!(packed.losses.len(), STEPS);
    assert_eq!(bits(&packed.losses), bits(&twin.losses), "losses");
    assert_eq!(packed.finals.len(), twin.finals.len());
    for (p, t) in packed.finals.iter().zip(&twin.finals) {
        assert_eq!(p.0, t.0);
        assert_eq!(bits(&p.1), bits(&t.1), "{}: final A", p.0);
        assert_eq!(bits(&p.2), bits(&t.2), "{}: final B", p.0);
        assert!(p.2.iter().any(|x| *x != 0.0), "{}: B never moved", p.0);
    }
    assert_eq!(twin.dequants, 0, "a dense base dequantises nothing");
    assert_eq!(packed.dequants, (STEPS * 2 * WRAPPED_PARTS) as u64);
}
