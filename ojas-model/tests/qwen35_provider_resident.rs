//! `TapeStepProvider::open_lora_resident`, CPU: a LoRA provider
//! over a resident packed base (MLX affine q8 or q4), against `open_lora` over the base's dense
//! fake-quant twin (`qwen35_tiny_fq8`, `qwen35_tiny_fq4`) with the same adapters and jobs.
//!
//! - Every loss, every gradient in the bank and every parameter after each optimizer step equals
//!   the twin run's bit for bit, under Off and Blocks, q8 and q4.
//! - `dequants_last_step` is 0 over a dense base and, over a packed one, what a counting backend
//!   saw in that step: 2 per packed part per sequence (Off), 3 under Blocks.
//! - `base_report` names the storage, the width and the bytes held packed and dense.
//! - The refusals: a record that is not `ResidentPacked`, a config without or disagreeing with
//!   the record, another file's sha, and the LoRA refusals `open_lora` has.
//! - The resident checkpoint records its width and resumes only on its own base; a twin-trained
//!   checkpoint does not resume on it.

mod common;
mod qwen35_common;
mod qwen35_q8_common;

use std::path::Path;

use ojas_core::{AdamWConfig, Backend, DType};
use ojas_io::{JsonValue, SafeTensors};
use ojas_model::lora::LoraConfig;
use ojas_model::qwen35::adapters::{
    QuantStorage, QuantizerRecord, ADAPTERS_FILE, KEY_QUANT_BITS, KEY_QUANT_STORAGE,
};
use ojas_model::qwen35::{
    load_hf_affine_pinned, lora_targets, BaseReport, BaseStorageKind, DeviceHooks, LoraInit,
    OpenConfig, TapeStepProvider, LORA_KINDS,
};
use ojas_model::{ActivationCheckpoint, DEFAULT_CE_CHUNK};
use ojas_train::lappi::step::{
    BankMode, CheckpointContext, RowTargets, SequenceJob, StepError, StepProvider,
};
use qwen35_common::lora::*;
use qwen35_common::*;
use qwen35_q8_common::*;

use crate::common::Probe;

/// One quantised arm: the packed base and its twin.
#[derive(Clone, Copy, Debug)]
enum Arm {
    Q8,
    Q4,
}

impl Arm {
    fn packed(self) -> std::path::PathBuf {
        match self {
            Arm::Q8 => q8_path(),
            Arm::Q4 => q4_path(),
        }
    }
    fn twin(self) -> std::path::PathBuf {
        match self {
            Arm::Q8 => fq8_path(),
            Arm::Q4 => fq4_path(),
        }
    }
    fn config(self) -> JsonValue {
        match self {
            Arm::Q8 => q8_config(),
            Arm::Q4 => q4_config(),
        }
    }
    fn record(self) -> QuantizerRecord {
        match self {
            Arm::Q8 => q8_record(),
            Arm::Q4 => q4_record(),
        }
    }
    fn bits(self) -> u32 {
        match self {
            Arm::Q8 => 8,
            Arm::Q4 => 4,
        }
    }
}

/// The twin-trained run's record (QB's interface item 2).
fn twin_record() -> QuantizerRecord {
    QuantizerRecord {
        storage: QuantStorage::FakeQuantBf16,
        bits: None,
        ..q8_record()
    }
}

fn cfg(
    path: &Path,
    record: Option<QuantizerRecord>,
    activations: ActivationCheckpoint,
) -> OpenConfig {
    OpenConfig {
        spec: spec(),
        prefix: PREFIX.to_string(),
        base_path: path.to_path_buf(),
        base_file: None,
        base_id: identity_of(path, record),
        linears: DType::Bf16,
        table: DType::Bf16,
        widest: 16,
        chunk: DEFAULT_CE_CHUNK,
        activations,
    }
}

fn resident_cfg(arm: Arm, activations: ActivationCheckpoint) -> OpenConfig {
    cfg(&arm.packed(), Some(arm.record()), activations)
}

fn twin_cfg(arm: Arm, activations: ActivationCheckpoint) -> OpenConfig {
    cfg(&arm.twin(), Some(twin_record()), activations)
}

/// The targets come from the twin: its tensors have the dense shapes (the packed file stores the
/// wrapped weights as `U32` words, which `lora_targets` refuses).
fn init(arm: Arm) -> LoraInit {
    let twin = SafeTensors::open(&arm.twin()).unwrap();
    LoraInit {
        config: config(),
        targets: lora_targets(&spec(), &twin, PREFIX, &LORA_KINDS).unwrap(),
        adapters: fixture_sites(&lora_file(), true),
    }
}

fn open_resident<B: Backend>(
    backend: B,
    arm: Arm,
    activations: ActivationCheckpoint,
) -> TapeStepProvider<B> {
    TapeStepProvider::open_lora_resident(
        backend,
        DeviceHooks::default(),
        resident_cfg(arm, activations),
        &arm.config(),
        init(arm),
    )
    .unwrap()
}

fn open_twin<B: Backend>(
    backend: B,
    arm: Arm,
    activations: ActivationCheckpoint,
) -> TapeStepProvider<B> {
    TapeStepProvider::open_lora(
        backend,
        DeviceHooks::default(),
        twin_cfg(arm, activations),
        init(arm),
    )
    .unwrap()
}

struct Job {
    tokens: Vec<u32>,
    positions: Vec<u32>,
    targets: Vec<u32>,
    hidden: Vec<u32>,
    scale: f32,
}

impl Job {
    fn view(&self) -> SequenceJob<'_> {
        SequenceJob {
            tokens: &self.tokens,
            rows: RowTargets {
                positions: &self.positions,
                targets: &self.targets,
                scale: self.scale,
            },
            hidden_at: &self.hidden,
        }
    }
}

fn job(t: usize, salt: usize, scale: f32, with_hidden: bool) -> Job {
    let tokens: Vec<u32> = (0..t)
        .map(|i| ((i * 37 + salt * 101 + 11) % 8320) as u32)
        .collect();
    let positions: Vec<u32> = (t / 2..t).map(|p| p as u32).collect();
    let targets = positions
        .iter()
        .map(|&p| tokens[(p as usize + 1) % t])
        .collect();
    Job {
        tokens,
        positions,
        targets,
        hidden: if with_hidden {
            vec![0, (t - 1) as u32]
        } else {
            Vec::new()
        },
        scale,
    }
}

fn outside(_: &[u32], hidden: &[f32]) -> Result<Vec<f32>, StepError> {
    Ok(hidden.iter().map(|x| 0.01 * x).collect())
}

fn hyper() -> AdamWConfig {
    AdamWConfig {
        lr: 5e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.0,
        grad_scale: 0.5,
    }
}

fn bits32(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn bits_all(v: &[Vec<f32>]) -> Vec<Vec<u32>> {
    v.iter().map(|x| bits32(x)).collect()
}

/// What one step shows: the two sequences' loss bits, the bank's gradients, the parameters
/// after the update and the dequantisations the step counted.
#[derive(Debug, PartialEq)]
struct Seen {
    losses: [u64; 2],
    grads: Vec<Vec<u32>>,
    params: Vec<Vec<u32>>,
    dequants: u64,
}

/// `steps` optimizer steps of two sequences each (the first with the outside loss).
fn run<B: Backend>(p: &mut TapeStepProvider<B>, steps: usize) -> Vec<Seen> {
    let n = p.parameters().iter().filter(|s| s.trainable).count();
    let lr_scale = vec![1.0; n];
    let wd = vec![0.01; n];
    (0..steps)
        .map(|s| {
            let a = job(8 + s % 3, s, 1.0, true);
            let b = job(12, s + 50, 0.5, false);
            let mut ext = outside;
            let la = p
                .accumulate(&a.view(), BankMode::Overwrite, Some(&mut ext))
                .unwrap();
            let lb = p.accumulate(&b.view(), BankMode::Add, None).unwrap();
            let grads = bits_all(&p.read_gradients().unwrap());
            let next = p.step_count() + 1;
            p.adamw_step(&hyper(), next, &lr_scale, &wd).unwrap();
            Seen {
                losses: [la.to_bits(), lb.to_bits()],
                grads,
                params: bits_all(&p.read_parameters().unwrap()),
                dequants: p.dequants_last_step(),
            }
        })
        .collect()
}

/// The resident run equals the twin run bit for bit, step by step; only the dequant count
/// differs (0 for the dense twin).
fn assert_resident_equals_twin(arm: Arm, activations: ActivationCheckpoint) {
    let mut twin = open_twin(cpu(), arm, activations);
    let mut resident = open_resident(cpu(), arm, activations);
    assert_eq!(
        twin.parameters(),
        resident.parameters(),
        "{arm:?}: the tables differ"
    );
    let (a, b) = (run(&mut twin, 3), run(&mut resident, 3));
    let per = match activations {
        ActivationCheckpoint::Off => 2,
        _ => 3,
    };
    for (s, (t, r)) in a.iter().zip(&b).enumerate() {
        assert_eq!(
            t.losses, r.losses,
            "{arm:?} {activations:?} step {s}: losses"
        );
        assert_eq!(
            t.grads, r.grads,
            "{arm:?} {activations:?} step {s}: gradients"
        );
        assert_eq!(
            t.params, r.params,
            "{arm:?} {activations:?} step {s}: parameters"
        );
        assert_eq!(t.dequants, 0, "a dense base dequantises nothing");
        assert_eq!(
            r.dequants,
            2 * per * WRAPPED_PARTS as u64,
            "{arm:?} {activations:?}"
        );
    }
    assert!(
        b[0].grads
            .iter()
            .flatten()
            .any(|&x| f32::from_bits(x) != 0.0),
        "an all-zero gradient checks nothing"
    );
}

#[test]
fn a_resident_q8_run_equals_the_fq8_twin_run_bitwise_off_and_blocks() {
    for a in [ActivationCheckpoint::Off, ActivationCheckpoint::Blocks] {
        assert_resident_equals_twin(Arm::Q8, a);
    }
}

#[test]
fn a_resident_q4_run_equals_the_fq4_twin_run_bitwise_off_and_blocks() {
    for a in [ActivationCheckpoint::Off, ActivationCheckpoint::Blocks] {
        assert_resident_equals_twin(Arm::Q4, a);
    }
}

/// The control: the q4 and q8 resident runs differ, so a run that read the wrong width could not
/// pass the parity above.
#[test]
fn the_q4_and_q8_resident_runs_differ() {
    let mut q8 = open_resident(cpu(), Arm::Q8, ActivationCheckpoint::Off);
    let mut q4 = open_resident(cpu(), Arm::Q4, ActivationCheckpoint::Off);
    let (a, b) = (run(&mut q8, 1), run(&mut q4, 1));
    assert_ne!(a[0].losses, b[0].losses);
}

/// The count is measured, not derived: a counting backend sees exactly the dequantisations the
/// provider reports, per step, and none before the first.
#[test]
fn dequants_last_step_is_what_a_counting_backend_saw() {
    // The control: a dense base on the counting backend dispatches no dequantisation at all.
    let probe = Probe::new(cpu());
    let mut twin = open_twin(&probe, Arm::Q8, ActivationCheckpoint::Off);
    run(&mut twin, 1);
    assert_eq!(dequant_dispatches(&probe), 0, "a dense base dequantised");
    for (arm, activations) in [
        (Arm::Q8, ActivationCheckpoint::Off),
        (Arm::Q4, ActivationCheckpoint::Blocks),
    ] {
        let probe = Probe::new(cpu());
        let mut p = open_resident(&probe, arm, activations);
        assert_eq!(p.dequants_last_step(), 0, "no step yet");
        assert_eq!(
            dequant_dispatches(&probe),
            0,
            "the open dequantises nothing"
        );
        // One sequence at a time, so a disagreement says which call dispatched what.
        let n = p.parameters().iter().filter(|s| s.trainable).count();
        let (lr_scale, wd) = (vec![1.0; n], vec![0.01; n]);
        for s in 0..2 {
            let before = dequant_dispatches(&probe);
            let a = job(8 + s, s, 1.0, false);
            p.accumulate(&a.view(), BankMode::Overwrite, None).unwrap();
            let after_a = dequant_dispatches(&probe);
            let b = job(12, s + 50, 0.5, false);
            p.accumulate(&b.view(), BankMode::Add, None).unwrap();
            let after_b = dequant_dispatches(&probe);
            let next = p.step_count() + 1;
            p.adamw_step(&hyper(), next, &lr_scale, &wd).unwrap();
            let after_step = dequant_dispatches(&probe);
            eprintln!(
                "{arm:?} {activations:?} step {s}: sequence a {}, sequence b {}, the update {}, provider {}",
                after_a - before,
                after_b - after_a,
                after_step - after_b,
                p.dequants_last_step()
            );
            assert_eq!(
                p.dequants_last_step(),
                (after_step - before) as u64,
                "{arm:?} {activations:?} step {s}"
            );
        }
    }
}

#[test]
fn base_report_names_the_storage_width_and_bytes() {
    for arm in [Arm::Q8, Arm::Q4] {
        let p = open_resident(cpu(), arm, ActivationCheckpoint::Off);
        let base = load_hf_affine_pinned(
            &spec(),
            &arm.packed(),
            &identity_of(&arm.packed(), Some(arm.record())),
            &arm.config(),
            PREFIX,
            DType::Bf16,
            DType::Bf16,
            &budget(),
            &cpu(),
        )
        .unwrap();
        assert_eq!(
            p.base_report(),
            BaseReport {
                storage: BaseStorageKind::ResidentPacked,
                bits: Some(arm.bits()),
                group_size: Some(64),
                packed_bytes: packed_bytes(&base),
                dense_bytes: dense_host_bytes(&base),
            },
            "{arm:?}"
        );
        assert!(p.describe().contains("LoRA"));
    }
    let twin = open_twin(cpu(), Arm::Q8, ActivationCheckpoint::Off);
    let r = twin.base_report();
    assert_eq!(
        (r.storage, r.bits, r.group_size, r.packed_bytes),
        (BaseStorageKind::Dense, None, None, 0)
    );
    // The dense twin holds every byte dense: more than the packed base's dense part.
    let q8 = open_resident(cpu(), Arm::Q8, ActivationCheckpoint::Off).base_report();
    assert!(r.dense_bytes > q8.dense_bytes);
    assert!(
        q8.packed_bytes < r.dense_bytes - q8.dense_bytes,
        "packing saved nothing"
    );
}

fn refusal(r: Result<TapeStepProvider<ojas_cpu::CpuBackend>, StepError>) -> String {
    match r {
        Err(e) => e.to_string(),
        Ok(_) => panic!("the provider opened"),
    }
}

#[test]
fn open_lora_resident_refuses_what_the_resident_loader_refuses() {
    let arm = Arm::Q8;
    let open = |c: OpenConfig, config: &JsonValue, lora: LoraInit| {
        TapeStepProvider::open_lora_resident(cpu(), DeviceHooks::default(), c, config, lora)
    };
    let off = ActivationCheckpoint::Off;
    // A twin record, and no record, over the packed file.
    let e = refusal(open(
        cfg(&arm.packed(), Some(twin_record()), off),
        &arm.config(),
        init(arm),
    ));
    assert!(e.contains("resident"), "{e}");
    let e = refusal(open(
        cfg(&arm.packed(), None, off),
        &arm.config(),
        init(arm),
    ));
    assert!(e.contains("resident"), "{e}");
    // The twin's (dense) config: no quantization block.
    let e = refusal(open(resident_cfg(arm, off), &fq8_config(), init(arm)));
    assert!(e.contains("quantization"), "{e}");
    // The q4 config under the q8 record and file.
    let e = refusal(open(resident_cfg(arm, off), &q4_config(), init(arm)));
    assert!(e.contains("bits"), "{e}");
    // Another file's sha.
    let mut c = resident_cfg(arm, off);
    c.base_id.sha256 = identity_of(&q4_path(), None).sha256;
    let e = refusal(open(c, &arm.config(), init(arm)));
    assert!(e.contains("sha") || e.contains("base"), "{e}");
    // The dense twin file under the resident record: the loader finds no packed weight.
    let e = refusal(open(
        cfg(&arm.twin(), Some(arm.record()), off),
        &arm.config(),
        init(arm),
    ));
    assert!(!e.is_empty());
    // The LoRA refusals open_lora has: a dropout, and a target without a site.
    let mut lora = init(arm);
    lora.config = LoraConfig::new(RANK, ALPHA, 0.1).unwrap();
    let e = refusal(open(resident_cfg(arm, off), &arm.config(), lora));
    assert!(e.contains("dropout"), "{e}");
    let mut lora = init(arm);
    lora.targets.pop();
    let e = refusal(open(resident_cfg(arm, off), &arm.config(), lora));
    assert!(e.contains("target"), "{e}");
}

/// The resident loader opens and hashes `base_path` itself, so a handle the caller already
/// hashed (`OpenConfig::base_file`, taken by a dense base) is refused, not set aside unread.
#[test]
fn open_lora_resident_refuses_a_pre_hashed_base_file() {
    let arm = Arm::Q8;
    let mut c = resident_cfg(arm, ActivationCheckpoint::Off);
    c.base_file = Some(std::sync::Arc::new(
        ojas_io::sha256::HashedFile::open(&arm.packed()).unwrap(),
    ));
    let e = refusal(TapeStepProvider::open_lora_resident(
        cpu(),
        DeviceHooks::default(),
        c,
        &arm.config(),
        init(arm),
    ));
    assert!(e.contains("base_file"), "{e}");
}

#[test]
fn the_resident_checkpoint_records_its_width_and_resumes_only_on_its_own_base() {
    let tmp = Tmp::new("resident-ckpt");
    let ctx = CheckpointContext {
        optimizer_step: 2,
        seed: 7,
        epoch: 0,
        consumed_digest: "ab".repeat(32),
    };
    let mut q4 = open_resident(cpu(), Arm::Q4, ActivationCheckpoint::Off);
    run(&mut q4, 2);
    let dir = tmp.0.join("q4");
    q4.save_state_with(&dir, &ctx).unwrap();
    let meta = SafeTensors::open(&dir.join(ADAPTERS_FILE))
        .unwrap()
        .metadata()
        .clone();
    assert_eq!(meta.get(KEY_QUANT_BITS).map(String::as_str), Some("4"));
    assert_eq!(
        meta.get(KEY_QUANT_STORAGE).map(String::as_str),
        Some(QuantStorage::RESIDENT_PACKED)
    );
    // Resumes on a fresh resident q4 provider, to the same parameters.
    let mut again = open_resident(cpu(), Arm::Q4, ActivationCheckpoint::Off);
    again.load_state_with(&dir, &ctx).unwrap();
    assert_eq!(
        bits_all(&again.read_parameters().unwrap()),
        bits_all(&q4.read_parameters().unwrap())
    );
    // Not on the q8 resident base, nor on the fq4 twin.
    let mut q8 = open_resident(cpu(), Arm::Q8, ActivationCheckpoint::Off);
    assert!(q8.load_state_with(&dir, &ctx).is_err());
    let mut twin = open_twin(cpu(), Arm::Q4, ActivationCheckpoint::Off);
    assert!(twin.load_state_with(&dir, &ctx).is_err());
    // A twin-trained checkpoint does not resume on the resident base.
    run(&mut twin, 2);
    let tdir = tmp.0.join("twin");
    twin.save_state_with(&tdir, &ctx).unwrap();
    let mut q4b = open_resident(cpu(), Arm::Q4, ActivationCheckpoint::Off);
    assert!(q4b.load_state_with(&tdir, &ctx).is_err());
}
