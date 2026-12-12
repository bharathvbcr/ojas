//! `TapeStepProvider::open_lora_resident` on Metal: the packed q8 or q4
//! base is placed on the device and frozen through the freeze hook (codes, scales and biases),
//! the pre-flight's dry run runs over it, and two optimizer steps equal `open_lora` over the
//! base's fake-quant twin on the same device bit for bit: losses, gradients, parameters. Run with
//! `--test-threads=1`. A missing device fails unless `OJAS_ALLOW_NO_GPU=1`.

#![cfg(target_os = "macos")]

mod common;
#[path = "../../ojas-model/tests/qwen35_common/mod.rs"]
mod qwen35_common;
#[path = "../../ojas-model/tests/qwen35_q8_common/mod.rs"]
mod qwen35_q8_common;

use std::path::Path;

use ojas_core::{Budget, DType, Tensor};
use ojas_io::{JsonValue, SafeTensors};
use ojas_metal::MetalBackend;
use ojas_model::preflight::{Calibration, Point};
use ojas_model::qwen35::adapters::{QuantStorage, QuantizerRecord};
use ojas_model::qwen35::{
    lora_targets, BaseStorageKind, DeviceHooks, LoraInit, OpenConfig, TapeStepProvider, LORA_KINDS,
};
use ojas_model::{ActivationCheckpoint, DEFAULT_CE_CHUNK};
use ojas_train::lappi::step::{
    AdamWHyper, BankMode, RowTargets, SequenceJob, StepError, StepProvider,
};
use qwen35_common::lora::*;
use qwen35_common::*;
use qwen35_q8_common::*;

type M = TapeStepProvider<MetalBackend>;

fn hooks() -> DeviceHooks<MetalBackend> {
    DeviceHooks {
        freeze: Some(Box::new(|m: &MetalBackend, t: &Tensor| m.freeze_checked(t))),
        rebind: Some(Box::new(|m: &MetalBackend, b: Budget| m.with_budget(b))),
    }
}

fn cfg(path: &Path, record: QuantizerRecord, activations: ActivationCheckpoint) -> OpenConfig {
    OpenConfig {
        spec: spec(),
        prefix: PREFIX.to_string(),
        base_path: path.to_path_buf(),
        base_file: None,
        base_id: identity_of(path, Some(record)),
        linears: DType::Bf16,
        table: DType::Bf16,
        widest: 16,
        chunk: DEFAULT_CE_CHUNK,
        activations,
    }
}

fn init(twin: &Path) -> LoraInit {
    LoraInit {
        config: config(),
        targets: lora_targets(
            &spec(),
            &SafeTensors::open(twin).unwrap(),
            PREFIX,
            &LORA_KINDS,
        )
        .unwrap(),
        adapters: fixture_sites(&lora_file(), true),
    }
}

fn preflighted(mut p: M) -> M {
    let calibration = Calibration::from_points(
        "tiny",
        1,
        &[
            Point {
                tokens: 8,
                peak_bytes: 1 << 20,
            },
            Point {
                tokens: 16,
                peak_bytes: 2 << 20,
            },
        ],
    )
    .unwrap();
    p.preflight(&calibration, 16, &[16], 1 << 30, 0).unwrap();
    p
}

fn job(t: usize, salt: usize) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let tokens: Vec<u32> = (0..t)
        .map(|i| ((i * 37 + salt * 101 + 11) % 8320) as u32)
        .collect();
    let positions: Vec<u32> = (t / 2..t).map(|p| p as u32).collect();
    let targets = positions
        .iter()
        .map(|&p| tokens[(p as usize + 1) % t])
        .collect();
    (tokens, positions, targets)
}

fn bits_all(v: &[Vec<f32>]) -> Vec<Vec<u32>> {
    v.iter()
        .map(|x| x.iter().map(|f| f.to_bits()).collect())
        .collect()
}

/// Two steps of two sequences: per step the loss bits, the gradients, the parameters after it
/// and the dequant count.
/// One step: loss bits, gradient bits, parameter bits after it, dequant count.
type Seen = (Vec<u64>, Vec<Vec<u32>>, Vec<Vec<u32>>, u64);

fn run(p: &mut M) -> Vec<Seen> {
    let n = p.parameters().iter().filter(|s| s.trainable).count();
    let (lr_scale, wd) = (vec![1.0; n], vec![0.01; n]);
    let hyper = AdamWHyper {
        lr: 5e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        grad_scale: 0.5,
    };
    (0..2)
        .map(|s| {
            let mut losses = Vec::new();
            for (k, (t, salt)) in [(8 + s, s), (12, s + 50)].into_iter().enumerate() {
                let (tokens, positions, targets) = job(t, salt);
                let j = SequenceJob {
                    tokens: &tokens,
                    rows: RowTargets {
                        positions: &positions,
                        targets: &targets,
                        scale: 1.0,
                    },
                    hidden_at: &[],
                };
                let mode = if k == 0 {
                    BankMode::Overwrite
                } else {
                    BankMode::Add
                };
                let l = p.accumulate(&j, mode, None).unwrap();
                losses.push(l.to_bits());
            }
            let grads = bits_all(&p.read_gradients().unwrap());
            let next = p.step_count() + 1;
            p.adamw_step(&hyper, next, &lr_scale, &wd).unwrap();
            let params = bits_all(&p.read_parameters().unwrap());
            (losses, grads, params, p.dequants_last_step())
        })
        .collect()
}

fn twin_record() -> QuantizerRecord {
    QuantizerRecord {
        storage: QuantStorage::FakeQuantBf16,
        bits: None,
        ..q8_record()
    }
}

fn pair(packed: &Path, twin: &Path, record: QuantizerRecord, config: &JsonValue, bits: u32) {
    for activations in [ActivationCheckpoint::Off, ActivationCheckpoint::Blocks] {
        let Some(backend) = common::metal_or_skip(Budget::new(2 << 30)) else {
            return;
        };
        let dense = TapeStepProvider::open_lora(
            backend.clone(),
            hooks(),
            cfg(twin, twin_record(), activations),
            init(twin),
        )
        .unwrap();
        let resident = TapeStepProvider::open_lora_resident(
            backend,
            hooks(),
            cfg(packed, record.clone(), activations),
            config,
            init(twin),
        )
        .unwrap();
        let r = resident.base_report();
        assert_eq!(
            (r.storage, r.bits, r.group_size),
            (BaseStorageKind::ResidentPacked, Some(bits), Some(64))
        );
        let (mut dense, mut resident) = (preflighted(dense), preflighted(resident));
        let (a, b) = (run(&mut dense), run(&mut resident));
        let per = if activations == ActivationCheckpoint::Off {
            2
        } else {
            3
        };
        for (s, (x, y)) in a.iter().zip(&b).enumerate() {
            assert_eq!(x.0, y.0, "{bits}-bit {activations:?} step {s}: losses");
            assert_eq!(x.1, y.1, "{bits}-bit {activations:?} step {s}: gradients");
            assert_eq!(x.2, y.2, "{bits}-bit {activations:?} step {s}: parameters");
            assert_eq!((x.3, y.3), (0, 2 * per * WRAPPED_PARTS as u64));
        }
    }
}

#[test]
fn a_resident_q8_run_equals_the_fq8_twin_run_bitwise_metal() {
    pair(&q8_path(), &fq8_path(), q8_record(), &q8_config(), 8);
}

#[test]
fn a_resident_q4_run_equals_the_fq4_twin_run_bitwise_metal() {
    pair(&q4_path(), &fq4_path(), q4_record(), &q4_config(), 4);
}

/// The control the parity needs on the device too: the freeze hook marked the packed parts, so
/// the dry run and steps above ran over frozen device tensors, and a refusal is typed.
#[test]
fn a_twin_record_over_the_packed_file_is_refused_on_metal() {
    let Some(backend) = common::metal_or_skip(Budget::new(2 << 30)) else {
        return;
    };
    let r = TapeStepProvider::open_lora_resident(
        backend,
        hooks(),
        cfg(&q8_path(), twin_record(), ActivationCheckpoint::Off),
        &q8_config(),
        init(&fq8_path()),
    );
    match r {
        Err(StepError::Contract(e)) => assert!(e.contains("resident"), "{e}"),
        Err(e) => panic!("{e}"),
        Ok(_) => panic!("opened"),
    }
}
