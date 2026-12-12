//! The resident q4 base on the Tape on Metal: the packed q4 weights are placed on
//! the device by the opt-in loader `load_hf_affine_pinned`, a linear over one dequantises it on the
//! device (tessl's `dequant_affine_q4_bf16`), and the loss and every adapter gradient equal the
//! fq4 dense base's bit for bit under Off, Blocks and bf16 autocast; every part dequantises to its
//! fq4 field on the device. Run with `--test-threads=1`. A missing device fails unless
//! `OJAS_ALLOW_NO_GPU=1`.

#![cfg(target_os = "macos")]

mod common;
#[path = "../../ojas-model/tests/qwen35_common/mod.rs"]
mod qwen35_common;
#[path = "../../ojas-model/tests/qwen35_q8_common/mod.rs"]
mod qwen35_q8_common;

use ojas_core::{AffineSpec, Autocast, BackendId, Budget};
use ojas_metal::MetalBackend;
use ojas_model::qwen35::FrozenWeight;
use ojas_model::ActivationCheckpoint;
use qwen35_common::lora::*;
use qwen35_q8_common::*;

fn metal() -> Option<MetalBackend> {
    ojas_test_support::skip::open_or_skip(
        ojas_test_support::skip::Gpu::Metal,
        "MetalBackend::new",
        MetalBackend::new(Budget::new(8 << 30)),
    )
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn fixed(run: &LoraRun) -> Vec<Vec<u32>> {
    run.grads
        .iter()
        .flat_map(|(_, a, b)| [bits(a), bits(b)])
        .collect()
}

fn assert_same(packed: &LoraRun, dense: &LoraRun) {
    assert_eq!(
        packed.loss.to_bits(),
        dense.loss.to_bits(),
        "loss {} against {}",
        packed.loss,
        dense.loss
    );
    assert_eq!(fixed(packed), fixed(dense), "adapter gradients differ");
    assert!(packed
        .grads
        .iter()
        .any(|(_, a, b)| a.iter().chain(b).any(|&x| x != 0.0)));
}

/// Metal over the fq4 dense base against Metal over the packed q4 base, on the one device.
fn run_pair(m: &MetalBackend, activations: ActivationCheckpoint, bf16: bool) {
    let fx = FQ4;
    let (d, sites) = (fx.data(), fixture_sites(&fx.file(), true));
    let opts = || Opts {
        activations,
        bf16,
        ..fx.opts()
    };
    let base = load_q4(m);
    let (dense, packed) = if bf16 {
        (
            lora_step(Autocast::new(m.clone()), &fq4_host(), &sites, &d, &opts()),
            lora_step_base(Autocast::new(m.clone()), &base, &sites, &d, &opts()),
        )
    } else {
        (
            lora_step(m.clone(), &fq4_host(), &sites, &d, &opts()),
            lora_step_base(m.clone(), &base, &sites, &d, &opts()),
        )
    };
    assert_same(&packed, &dense);
}

#[test]
fn q4_base_loss_and_adapter_grads_equal_fq4_bitwise_off_metal() {
    let Some(m) = metal() else { return };
    run_pair(&m, ActivationCheckpoint::Off, false);
}

#[test]
fn q4_base_loss_and_adapter_grads_equal_fq4_bitwise_blocks_metal() {
    let Some(m) = metal() else { return };
    run_pair(&m, ActivationCheckpoint::Blocks, false);
}

#[test]
fn q4_base_equals_fq4_bitwise_under_bf16_autocast_metal() {
    let Some(m) = metal() else { return };
    for activations in [ActivationCheckpoint::Off, ActivationCheckpoint::Blocks] {
        run_pair(&m, activations, true);
    }
}

/// All 16 parts, per field, through the device's own q4 dequantisation.
#[test]
fn every_frozen_weight_dequantises_to_the_fq4_field_metal() {
    let Some(m) = metal() else { return };
    let (q4, fq4) = (load_q4(&m), fq4_host());
    let (packed, dense) = (wrapped_fields(&q4), wrapped_fields(&fq4));
    assert_eq!((packed.len(), dense.len()), (WRAPPED_PARTS, WRAPPED_PARTS));
    for ((name, w), (other, want)) in packed.into_iter().zip(dense) {
        assert_eq!(name, other);
        let FrozenWeight::Quant(q) = w else {
            panic!("{name} is not packed");
        };
        assert_eq!(q.backend(), BackendId::Metal, "{name}");
        assert_eq!(q.spec(), AffineSpec::q4(), "{name}");
        assert!(
            q.packed().device().is_some(),
            "{name}: parts are on the device"
        );
        assert_eq!([q.rows(), q.cols()], want.shape(), "{name}");
        assert_eq!(
            host_bits(&m, &dequant(&m, q)),
            want.bf16_slice().unwrap(),
            "{name}"
        );
    }
}
