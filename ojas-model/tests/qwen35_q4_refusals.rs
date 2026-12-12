//! The q4 opt-in and its refusals (the default loader accepts 8 bits only; 4 bits is an explicit
//! opt-in).
//!
//! - The default resident loader (`load_hf_q8_pinned`) keeps refusing the real q4 file, typed, with
//!   nothing charged; only `load_hf_affine_pinned` reads it. (The fake-config refusal of
//!   `qwen35_q8_refusals.rs`, `a_q4_config_is_unsupported_resident_bits`, stays as the default-path
//!   test.)
//! - The opt-in reads q8 exactly as the default loader does, part for part.
//! - The quantizer record and the config must agree on the width, both ways, named by field.
//! - The adapter checkpoint of a q4 run carries `bits = 4` and round-trips; it does not resume on the
//!   q8 base nor on the fq4 fake-quant base, and a q8 or fake-quant checkpoint does not resume on
//!   the q4 base.

mod common;
mod qwen35_common;
mod qwen35_q8_common;

use ojas_core::DType;
use ojas_io::SafeTensors;
use ojas_model::lora::LoraConfig;
use ojas_model::qwen35::adapters::{
    lora_a_name, lora_b_name, read_adapter_checkpoint, write_adapter_checkpoint, AdapterCheckpoint,
    AdapterEntry, AdapterError, BaseIdentity, DataState, Expected, ExpectedEntry, QuantStorage,
    QuantizerRecord, ADAPTERS_FILE, KEY_QUANT_BITS,
};
use ojas_model::qwen35::{load_hf_q8_pinned, FrozenWeight};
use qwen35_common::*;
use qwen35_q8_common::*;

#[test]
fn the_default_loader_refuses_the_q4_file_and_charges_nothing() {
    let b = budget();
    let r = load_hf_q8_pinned(
        &spec(),
        &q4_path(),
        &q4_identity(),
        &q4_config(),
        PREFIX,
        DType::Bf16,
        DType::F32,
        &b,
        &cpu(),
    );
    match r.map(|_| ()) {
        Err(AdapterError::UnsupportedResidentBits { bits }) => assert_eq!(bits, 4),
        other => panic!("{other:?}"),
    }
    assert_eq!(b.live_bytes().unwrap(), 0);
    // The control: the opt-in reads the same file.
    let base = load_affine_from(&q4_path(), &q4_identity(), &q4_config(), &cpu()).unwrap();
    assert_eq!(wrapped_fields(&base).len(), WRAPPED_PARTS);
}

#[test]
fn the_opt_in_reads_q8_part_for_part_as_the_default_loader_does() {
    let be = cpu();
    let (by_default, by_opt_in) = (
        load_q8(&be),
        load_affine_from(&q8_path(), &q8_identity(), &q8_config(), &be).unwrap(),
    );
    let (a, b) = (wrapped_fields(&by_default), wrapped_fields(&by_opt_in));
    assert_eq!(a.len(), WRAPPED_PARTS);
    for ((name, x), (other, y)) in a.into_iter().zip(b) {
        assert_eq!(name, other);
        let (FrozenWeight::Quant(x), FrozenWeight::Quant(y)) = (x, y) else {
            panic!("{name} is not packed");
        };
        assert_eq!(x.spec(), y.spec(), "{name}");
        assert_eq!(
            host_bits(&be, &dequant(&be, x)),
            host_bits(&be, &dequant(&be, y)),
            "{name}"
        );
    }
}

#[test]
fn a_record_and_config_that_disagree_on_the_width_are_named_by_field() {
    // A q8 record over the q4 file and config; a q4 record over the q8 file and config.
    let cases = [
        (q4_path(), Some(q8_record()), q4_config(), "Some(8)", "4"),
        (q8_path(), Some(q4_record()), q8_config(), "Some(4)", "8"),
    ];
    for (path, record, config, want_record, want_config) in cases {
        let r = load_affine_from(&path, &identity_of(&path, record), &config, &cpu());
        match r.map(|_| ()) {
            Err(AdapterError::ResidentQuantizerDisagrees {
                field,
                record,
                config,
            }) => {
                assert_eq!(field, "bits");
                assert_eq!(
                    (record.as_str(), config.as_str()),
                    (want_record, want_config)
                );
            }
            other => panic!("{other:?}"),
        }
    }
}

const MODULE: &str = "model.layers.1.self_attn.q_proj";

fn checkpoint(base: BaseIdentity) -> AdapterCheckpoint {
    let entry = |name: String, shape: &[usize]| {
        let n: usize = shape.iter().product();
        AdapterEntry {
            name,
            shape: shape.to_vec(),
            values: vec![0.25; n],
            moment1: vec![0.0; n],
            moment2: vec![0.0; n],
        }
    };
    AdapterCheckpoint {
        lora: LoraConfig::new(4, 8.0, 0.0).unwrap(),
        step: 3,
        data: DataState {
            rng_state: vec![1, 2, 3],
            consumed_digest: "00ff10aa".repeat(4),
        },
        base,
        entries: vec![
            entry(lora_a_name(MODULE), &[4, 64]),
            entry(lora_b_name(MODULE), &[64, 4]),
        ],
    }
}

fn expecting(c: &AdapterCheckpoint, base: BaseIdentity) -> Expected {
    Expected {
        base,
        lora: c.lora,
        entries: c
            .entries
            .iter()
            .map(|e| ExpectedEntry {
                name: e.name.clone(),
                shape: e.shape.clone(),
            })
            .collect(),
    }
}

/// A twin-trained run's record (QB's interface item 2): fake-quant storage, no bits.
fn fq4_identity() -> BaseIdentity {
    identity_of(
        &fq4_path(),
        Some(QuantizerRecord {
            storage: QuantStorage::FakeQuantBf16,
            bits: None,
            ..q8_record()
        }),
    )
}

#[test]
fn a_q4_checkpoint_round_trips_with_bits_4_and_resumes_on_nothing_else() {
    let tmp = Tmp::new("q4-ckpt");
    let dir = tmp.0.join("ckpt");
    let ckpt = checkpoint(q4_identity());
    write_adapter_checkpoint(&dir, &ckpt).unwrap();
    let meta = SafeTensors::open(&dir.join(ADAPTERS_FILE))
        .unwrap()
        .metadata()
        .clone();
    assert_eq!(
        meta.get(KEY_QUANT_BITS).map(String::as_str),
        Some("4"),
        "the q4 checkpoint records its width: {meta:?}"
    );
    let back = read_adapter_checkpoint(&dir, &expecting(&ckpt, q4_identity())).unwrap();
    assert_eq!(back.base.quantizer, Some(q4_record()));
    assert_eq!(back.entries, ckpt.entries);
    // On the q8 base (resident too, another file): the sha refuses it.
    match read_adapter_checkpoint(&dir, &expecting(&ckpt, q8_identity())) {
        Err(AdapterError::BaseMismatch { expected, found }) => {
            assert_eq!(
                (expected, found),
                (q8_identity().sha256, q4_identity().sha256)
            )
        }
        other => panic!("{:?}", other.map(|_| ())),
    }
    // On the fq4 twin: refused as resident-on-fake-quant, before the sha.
    match read_adapter_checkpoint(&dir, &expecting(&ckpt, fq4_identity())) {
        Err(AdapterError::ResidentOnFakeQuantBase { expected }) => {
            assert_eq!(expected, Some(QuantStorage::FakeQuantBf16))
        }
        other => panic!("{:?}", other.map(|_| ())),
    }
}

#[test]
fn q8_and_twin_checkpoints_do_not_resume_on_the_q4_base() {
    let tmp = Tmp::new("on-q4");
    let q8_dir = tmp.0.join("q8");
    let q8 = checkpoint(q8_identity());
    write_adapter_checkpoint(&q8_dir, &q8).unwrap();
    match read_adapter_checkpoint(&q8_dir, &expecting(&q8, q4_identity())) {
        Err(AdapterError::BaseMismatch { .. }) => {}
        other => panic!("{:?}", other.map(|_| ())),
    }
    let twin_dir = tmp.0.join("twin");
    let twin = checkpoint(fq4_identity());
    write_adapter_checkpoint(&twin_dir, &twin).unwrap();
    match read_adapter_checkpoint(&twin_dir, &expecting(&twin, q4_identity())) {
        Err(AdapterError::FakeQuantOnResidentBase { found }) => {
            assert_eq!(found, Some(QuantStorage::FakeQuantBf16))
        }
        other => panic!("{:?}", other.map(|_| ())),
    }
    // A dense (no-record) checkpoint is refused on the q4 base as not resident, too.
    let dense_dir = tmp.0.join("dense");
    let dense = checkpoint(BaseIdentity {
        quantizer: None,
        ..fq4_identity()
    });
    write_adapter_checkpoint(&dense_dir, &dense).unwrap();
    match read_adapter_checkpoint(&dense_dir, &expecting(&dense, q4_identity())) {
        Err(AdapterError::FakeQuantOnResidentBase { found }) => assert_eq!(found, None),
        other => panic!("{:?}", other.map(|_| ())),
    }
    // The control: the twin checkpoint resumes on its own base.
    read_adapter_checkpoint(&twin_dir, &expecting(&twin, fq4_identity())).unwrap();
}
