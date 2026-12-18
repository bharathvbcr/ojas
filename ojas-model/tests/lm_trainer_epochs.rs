//! The trainer of ojas-train over `TapeStepProvider<CpuBackend>` on the widened tiny Qwen3.5
//! fixture, for more than one epoch, checkpointing every step: the multi-epoch path through the
//! real provider's resume checks (step, seed and epoch, consumed digest), which the toy driver
//! tests never reached before the toy held the same checks.
//!
//! Bug: `train_epochs` read each epoch-end checkpoint back, moved it to the next epoch with
//! `ResumeState::advance_to_epoch` and handed the provider a context carrying the NEW epoch and
//! the next epoch's chained digest, though the provider's files were written under the old ones.
//! The provider refused ("the adapter checkpoint's data-order state is not the loop's seed and
//! epoch") at the first epoch boundary, so no run of more than one epoch could finish. Expected:
//! the provider is handed the context its checkpoint was written in, the run crosses every
//! boundary, and a run killed and resumed (mid-epoch, or from an epoch-end checkpoint) is
//! byte-equal to the uninterrupted run; a checkpoint of another seed or epoch is still refused.

mod common;
mod qwen35_common;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ojas_core::DType;
use ojas_io::sha256::open_sha256_hex;
use ojas_model::qwen35::adapters::BaseIdentity;
use ojas_model::qwen35::lm_objective::{NextToken, WindowBatch};
use ojas_model::qwen35::{DeviceHooks, LoraInit, OpenConfig, TapeStepProvider};
use ojas_model::{ActivationCheckpoint, DEFAULT_CE_CHUNK};
use ojas_train::lappi::recipe::OptimizerRecipe;
use ojas_train::lappi::run_control::{MonotonicClock, WallClockCap};
use ojas_train::lappi::schedule::LrSchedule;
use ojas_train::lappi::step::StepProvider;
use ojas_train::lappi::trainer::{
    train, train_epochs, CheckpointPolicy, EpochSource, Hooks, LappiTrainConfig, ResumeState,
    TrainError, TrainResult,
};
use qwen35_common::lora::*;
use qwen35_common::*;

type P = TapeStepProvider<ojas_cpu::CpuBackend>;

const BASE_FILE: &str = "model.safetensors";
const T: usize = 8;
/// Batches (one optimizer step each) per epoch.
const EPOCH_LEN: u64 = 4;
const SEED: u64 = 11;

static DIRS: AtomicU64 = AtomicU64::new(0);

struct Tmp(PathBuf);

impl Tmp {
    fn new() -> Self {
        let n = DIRS.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("ojas lm epochs {}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir(&p).unwrap();
        Self(p)
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn open() -> P {
    let sha = open_sha256_hex(&dir().join(BASE_FILE)).unwrap().1;
    TapeStepProvider::open_lora(
        cpu(),
        DeviceHooks::default(),
        OpenConfig {
            spec: spec(),
            prefix: PREFIX.to_string(),
            base_path: dir().join(BASE_FILE),
            base_file: None,
            base_id: BaseIdentity {
                file_name: BASE_FILE.to_string(),
                sha256: sha,
                quantizer: None,
                shards: Vec::new(),
            },
            linears: DType::F32,
            table: DType::F32,
            widest: T,
            chunk: DEFAULT_CE_CHUNK,
            activations: ActivationCheckpoint::Off,
        },
        LoraInit {
            config: config(),
            targets: targets(),
            adapters: fixture_sites(&lora_file(), true),
        },
    )
    .unwrap()
}

/// A run of `epochs` epochs of `EPOCH_LEN` steps under `seed`, a checkpoint after every step.
fn config_for(dir: &Path, epochs: u64, seed: u64) -> LappiTrainConfig {
    LappiTrainConfig {
        schedule: LrSchedule::new(5e-3, EPOCH_LEN * epochs, 2, 5e-4).unwrap(),
        cap: WallClockCap::new(3600.0).unwrap(),
        grad_accum: 1,
        optimizer: OptimizerRecipe {
            lr: 5e-3,
            beta2: 0.999,
            lower_layers: None,
        },
        max_grad_norm: 1.0,
        epoch: 0,
        epochs,
        seed,
        checkpoint: Some(CheckpointPolicy {
            dir: dir.to_path_buf(),
            every: 1,
        }),
        eta: None,
    }
}

/// Epoch `epoch`'s windows over a deterministic id stream (the fixture's vocabulary is 8320).
/// Every epoch's windows differ, so a resume that replayed the wrong epoch's data would show.
fn epoch_batches(epoch: u64) -> Vec<Result<WindowBatch, TrainError>> {
    (0..EPOCH_LEN)
        .map(|i| {
            let ids: Vec<u32> = (0..=T as u64)
                .map(|k| ((i * 997 + k * 37 + 11 + epoch * 4099) % 8320) as u32)
                .collect();
            WindowBatch::full(i, &ids)
        })
        .collect()
}

/// `train_epochs` over `epoch_batches`; with `kill = Some((e, i))` the source fails at batch
/// `i` of epoch `e`, as a process killed there would stop (the checkpoints already written
/// stay on disk).
fn run_epochs(
    p: &mut P,
    cfg: &LappiTrainConfig,
    kill: Option<(u64, u64)>,
    resume: Option<ResumeState>,
) -> Result<TrainResult, TrainError> {
    train_epochs(
        p,
        &mut NextToken::new(1).unwrap().with_shard_digest("a".repeat(64)),
        |epoch| {
            let batches: Vec<Result<WindowBatch, TrainError>> = epoch_batches(epoch)
                .into_iter()
                .enumerate()
                .map(|(i, b)| match kill {
                    Some((e, at)) if e == epoch && at == i as u64 => {
                        Err(TrainError::Refused("killed".into()))
                    }
                    _ => b,
                })
                .collect();
            Ok(EpochSource {
                batches,
                count: EPOCH_LEN,
            })
        },
        cfg,
        &MonotonicClock::new(),
        resume,
        &mut Hooks::default(),
    )
}

fn bits(v: &[Vec<f32>]) -> Vec<Vec<u32>> {
    v.iter()
        .map(|x| x.iter().map(|y| y.to_bits()).collect())
        .collect()
}

/// Every file of a checkpoint, relative path and bytes.
fn files(ckpt: &Path) -> Vec<(String, Vec<u8>)> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<(String, Vec<u8>)>) {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                walk(root, &p, out);
            } else {
                let rel = p.strip_prefix(root).unwrap().to_string_lossy().into_owned();
                out.push((rel, std::fs::read(&p).unwrap()));
            }
        }
    }
    let mut out = Vec::new();
    walk(ckpt, ckpt, &mut out);
    out.sort();
    out
}

/// The one checkpoint a policy directory holds.
fn only_checkpoint(dir: &Path) -> PathBuf {
    let entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    assert_eq!(entries.len(), 1, "{entries:?}");
    entries.into_iter().next().unwrap()
}

/// The resumed run equals the uninterrupted one: every step record and loss point (the plan of
/// epochs and batch indices it trained), the consumed digest, the adapters, both moments and the
/// final checkpoint's files byte for byte.
fn assert_same_run(straight: (&mut P, &TrainResult), resumed: (&mut P, &TrainResult)) {
    let ((sp, sr), (rp, rr)) = (straight, resumed);
    assert_eq!(sr.optimizer_steps, rr.optimizer_steps);
    assert_eq!(sr.steps.len(), rr.steps.len());
    for (x, y) in sr.steps.iter().zip(&rr.steps) {
        assert_eq!(x.optimizer_step, y.optimizer_step);
        assert_eq!(x.lr.to_bits(), y.lr.to_bits());
        assert_eq!(x.loss.to_bits(), y.loss.to_bits());
        assert_eq!(x.grad_norm.to_bits(), y.grad_norm.to_bits());
        assert_eq!(x.clip_coefficient.to_bits(), y.clip_coefficient.to_bits());
    }
    assert_eq!(
        sr.loss_log, rr.loss_log,
        "the plan of (epoch, index) differs"
    );
    assert_eq!(sr.consumed_digest, rr.consumed_digest);
    assert_eq!(sr.consumed_n, rr.consumed_n);
    assert_eq!(
        bits(&sp.read_parameters().unwrap()),
        bits(&rp.read_parameters().unwrap())
    );
    let (ma, mb) = (sp.read_moments().unwrap(), rp.read_moments().unwrap());
    assert_eq!(ma.len(), mb.len());
    for ((m1, v1), (m2, v2)) in ma.iter().zip(&mb) {
        assert_eq!(
            bits(std::slice::from_ref(m1)),
            bits(std::slice::from_ref(m2))
        );
        assert_eq!(
            bits(std::slice::from_ref(v1)),
            bits(std::slice::from_ref(v2))
        );
    }
    assert_eq!(
        files(sr.final_checkpoint.as_ref().unwrap()),
        files(rr.final_checkpoint.as_ref().unwrap()),
        "trainer.json, host.f32, the adapters and the moments, byte for byte"
    );
}

/// The shape of the failing run: two epochs of four steps, a checkpoint every step.
#[test]
fn two_epochs_checkpointing_every_step_cross_the_boundary_on_the_tape_provider() {
    let t = Tmp::new();
    let mut p = open();
    let r = run_epochs(&mut p, &config_for(&t.0, 2, SEED), None, None)
        .unwrap_or_else(|e| panic!("train_epochs: {e}"));
    assert_eq!(r.optimizer_steps, 2 * EPOCH_LEN);
    assert_eq!(p.step_count(), 2 * EPOCH_LEN);
    let epochs: Vec<u64> = r.loss_log.points().iter().map(|pt| pt.epoch).collect();
    assert_eq!(epochs, [0, 0, 0, 0, 1, 1, 1, 1]);
    // One resume point is left, the last step's, and it reads back.
    let last = only_checkpoint(&t.0);
    assert_eq!(Some(&last), r.final_checkpoint.as_ref());
    let state = ResumeState::read(&last).unwrap();
    assert_eq!((state.epoch, state.next_index), (1, EPOCH_LEN));
}

#[test]
fn three_epochs_killed_in_the_second_and_resumed_equal_the_uninterrupted_run() {
    let (a, b) = (Tmp::new(), Tmp::new());
    let mut straight = open();
    let sr = run_epochs(&mut straight, &config_for(&a.0, 3, SEED), None, None)
        .unwrap_or_else(|e| panic!("train_epochs: {e}"));
    assert_eq!(sr.optimizer_steps, 3 * EPOCH_LEN);

    // Killed at batch 2 of epoch 1: the checkpoint after step EPOCH_LEN + 2 is on disk.
    let cfg = config_for(&b.0, 3, SEED);
    let mut killed = open();
    let err = run_epochs(&mut killed, &cfg, Some((1, 2)), None).unwrap_err();
    assert!(
        matches!(&err, TrainError::Refused(m) if m == "killed"),
        "{err}"
    );
    drop(killed);
    let state = ResumeState::read(&only_checkpoint(&b.0)).unwrap();
    assert_eq!(
        (state.epoch, state.next_index, state.optimizer_step),
        (1, 2, EPOCH_LEN + 2)
    );
    let mut resumed = open();
    let rr = run_epochs(&mut resumed, &cfg, None, Some(state))
        .unwrap_or_else(|e| panic!("resumed train_epochs: {e}"));
    assert_same_run((&mut straight, &sr), (&mut resumed, &rr));
}

/// The boundary from the outside: a checkpoint cut exactly at the end of epoch 0 (by a `train`
/// call that ran out of data there) resumes through `train_epochs`, which advances it.
#[test]
fn a_resume_from_an_epoch_end_checkpoint_equals_the_uninterrupted_run() {
    let (a, b) = (Tmp::new(), Tmp::new());
    let mut straight = open();
    let sr = run_epochs(&mut straight, &config_for(&a.0, 3, SEED), None, None)
        .unwrap_or_else(|e| panic!("train_epochs: {e}"));

    let cfg = config_for(&b.0, 3, SEED);
    let mut first = open();
    let head = train(
        &mut first,
        &mut NextToken::new(1).unwrap().with_shard_digest("a".repeat(64)),
        epoch_batches(0),
        &cfg,
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap_or_else(|e| panic!("train: {e}"));
    let state = ResumeState::read(head.final_checkpoint.as_ref().unwrap()).unwrap();
    assert_eq!((state.epoch, state.next_index), (0, EPOCH_LEN));
    drop(first);
    let mut resumed = open();
    let rr = run_epochs(&mut resumed, &cfg, None, Some(state))
        .unwrap_or_else(|e| panic!("resumed train_epochs: {e}"));
    assert_same_run((&mut straight, &sr), (&mut resumed, &rr));
}

/// A checkpoint whose provider files were written under another seed, presented with a
/// trainer.json that claims this run's seed, is refused by the provider's own record; a
/// checkpoint moved to another epoch by hand (not by `advance_to_epoch`) is refused too.
#[test]
fn a_checkpoint_of_another_seed_or_epoch_is_still_refused() {
    let t = Tmp::new();
    let other = SEED + 1;
    let cfg = config_for(&t.0, 3, other);
    let mut killed = open();
    run_epochs(&mut killed, &cfg, Some((1, 2)), None).unwrap_err();
    let ckpt = only_checkpoint(&t.0);
    let body = ckpt.join("trainer.json");
    let text = std::fs::read_to_string(&body).unwrap();
    let tampered = text.replace(&format!("\"seed\":{other}"), &format!("\"seed\":{SEED}"));
    assert_ne!(text, tampered, "the seed member was not found");
    std::fs::write(&body, tampered).unwrap();
    let state = ResumeState::read(&ckpt).unwrap();
    assert_eq!(state.seed, SEED);
    let mut p = open();
    let err = run_epochs(&mut p, &config_for(&t.0, 3, SEED), None, Some(state)).unwrap_err();
    assert!(
        err.to_string()
            .contains("data-order state is not the loop's seed and epoch"),
        "{err}"
    );
    std::fs::write(&body, text).unwrap();

    // The same mid-epoch-1 checkpoint presented as epoch 2.
    let mut state = ResumeState::read(&ckpt).unwrap();
    state.epoch = 2;
    let mut p = open();
    let err = run_epochs(&mut p, &cfg, None, Some(state)).unwrap_err();
    assert!(err.to_string().contains("epoch"), "{err}");
    assert_eq!(
        p.step_count(),
        0,
        "a refused resume left the provider moved"
    );
}
