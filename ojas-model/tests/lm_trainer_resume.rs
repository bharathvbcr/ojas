//! Gate A of the wave-8 bar: the trainer of
//! ojas-train over `TapeStepProvider<CpuBackend>` on the widened tiny Qwen3.5 fixture, through the
//! window objective of `qwen35::lm_objective`, with an accumulation group of 2. A run stopped at a
//! checkpoint and resumed in a fresh provider is bitwise equal to the uninterrupted run: every step
//! record, the adapters, both AdamW moments, and the checkpoint files themselves.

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
    train, train_with_after_step, train_with_after_step_and_shard, CheckpointPolicy, Hooks,
    ResumeState, ShardResume, TableRule, TrainConfig, TrainError, TrainResult,
};
use qwen35_common::lora::*;
use qwen35_common::*;

type P = TapeStepProvider<ojas_cpu::CpuBackend>;

const BASE_FILE: &str = "model.safetensors";
const T: usize = 8;
const ACCUM: u32 = 2;
const STEPS: u64 = 6;
const CKPT_EVERY: u64 = 3;
const SEED: u64 = 11;

static DIRS: AtomicU64 = AtomicU64::new(0);

struct Tmp(PathBuf);

impl Tmp {
    fn new() -> Self {
        let n = DIRS.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("ojas lm resume {}-{n}", std::process::id()));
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
                shards: Vec::new(),
                quantizer: None,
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

fn config_for(dir: &Path) -> TrainConfig {
    TrainConfig {
        schedule: LrSchedule::new(5e-3, STEPS, 2, 5e-4).unwrap(),
        cap: WallClockCap::new(3600.0).unwrap(),
        grad_accum: ACCUM,
        optimizer: OptimizerRecipe {
            lr: 5e-3,
            beta2: 0.999,
            lower_layers: None,
        },
        max_grad_norm: 1.0,
        epoch: 0,
        epochs: 1,
        seed: SEED,
        checkpoint: Some(CheckpointPolicy {
            dir: dir.to_path_buf(),
            every: CKPT_EVERY,
        }),
        eta: None,
    }
}

/// `n` window batches over a deterministic id stream (the fixture's vocabulary is 8320).
fn batches(n: u64) -> Vec<Result<WindowBatch, TrainError>> {
    (0..n)
        .map(|i| {
            let ids: Vec<u32> = (0..=T as u64)
                .map(|k| ((i * 997 + k * 37 + 11) % 8320) as u32)
                .collect();
            WindowBatch::full(i, &ids)
        })
        .collect()
}

fn run(p: &mut P, dir: &Path, n_batches: u64, resume: Option<ResumeState>) -> TrainResult {
    train(
        p,
        &mut NextToken::new(ACCUM).unwrap(),
        batches(n_batches),
        &config_for(dir),
        &MonotonicClock::new(),
        resume,
        &mut Hooks::default(),
    )
    .expect("train")
}

fn bits(v: &[Vec<f32>]) -> Vec<Vec<u32>> {
    v.iter()
        .map(|x| x.iter().map(|y| y.to_bits()).collect())
        .collect()
}

/// Every file of the checkpoint (trainer.json, host.f32, and provider/, which holds the provider's files
/// directly), relative path and bytes.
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

#[test]
fn a_stopped_and_resumed_run_is_bitwise_the_uninterrupted_run() {
    let (a, b) = (Tmp::new(), Tmp::new());
    let total = STEPS * u64::from(ACCUM);

    let mut straight = open();
    let ru = run(&mut straight, &a.0, total, None);
    assert_eq!(ru.optimizer_steps, STEPS);

    // Stopped after CKPT_EVERY steps: the source ends at a group boundary (DataExhausted writes the
    // checkpoint of the step it reached), then a fresh provider resumes from it.
    let mut first = open();
    let r1 = run(&mut first, &b.0, CKPT_EVERY * u64::from(ACCUM), None);
    assert_eq!(r1.optimizer_steps, CKPT_EVERY);
    let ckpt = r1.final_checkpoint.clone().expect("checkpoint at the stop");
    let state = ResumeState::read(&ckpt).expect("read the checkpoint");
    assert_eq!(state.optimizer_step, CKPT_EVERY);
    drop(first);
    let mut resumed = open();
    let r2 = run(&mut resumed, &b.0, total, Some(state));
    assert_eq!(r2.optimizer_steps, STEPS);

    assert_eq!(ru.steps.len(), r2.steps.len());
    for (x, y) in ru.steps.iter().zip(&r2.steps) {
        assert_eq!(x.optimizer_step, y.optimizer_step);
        assert_eq!(x.lr.to_bits(), y.lr.to_bits());
        assert_eq!(x.loss.to_bits(), y.loss.to_bits());
        assert_eq!(x.grad_norm.to_bits(), y.grad_norm.to_bits());
        assert_eq!(x.clip_coefficient.to_bits(), y.clip_coefficient.to_bits());
    }
    assert_eq!(ru.consumed_digest, r2.consumed_digest);
    assert_eq!(
        bits(&straight.read_parameters().unwrap()),
        bits(&resumed.read_parameters().unwrap())
    );
    let (ma, mb) = (
        straight.read_moments().unwrap(),
        resumed.read_moments().unwrap(),
    );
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
    // The step-STEPS checkpoints are byte-identical files.
    let fa = files(r2.final_checkpoint.as_ref().unwrap());
    let fu = files(ru.final_checkpoint.as_ref().unwrap());
    assert_eq!(
        fa, fu,
        "trainer.json, host.f32, adapters.safetensors and the moments, byte for byte"
    );
    // The provider's files sit directly under the checkpoint's provider/ (no provider/provider/).
    let names: Vec<String> = fa.iter().map(|(n, _)| n.clone()).collect();
    assert!(
        names.iter().any(|n| n == "provider/adapters.safetensors")
            && names.iter().any(|n| n == "provider/moments.safetensors")
            && !names.iter().any(|n| n.starts_with("provider/provider")),
        "{names:?}"
    );
    // The loss is a per-token mean, not shrunk by the accumulation group.
    assert!(ru.steps[0].loss > 1.0, "loss {}", ru.steps[0].loss);
}

#[test]
fn the_moments_survive_a_checkpoint_round_trip_through_the_provider() {
    let t = Tmp::new();
    let mut p = open();
    let r = run(&mut p, &t.0, CKPT_EVERY * u64::from(ACCUM), None);
    // A file at the checkpoint root beside trainer.json (an extension's sidecar) does not
    // disturb the trainer's read, and resuming from such a checkpoint works.
    let ckpt = r.final_checkpoint.as_ref().unwrap();
    std::fs::write(ckpt.join("sidecar.json"), "{\"canonical\":false}").unwrap();
    let state = ResumeState::read(ckpt).unwrap();
    let mut q = open();
    let mut hooked = 0u32;
    let cfg = config_for(&t.0);
    // Resuming only to the checkpoint's own step takes no step; the loaded state is what is read.
    let r2 = train_with_after_step(
        &mut q,
        &mut NextToken::new(ACCUM).unwrap(),
        batches(STEPS * u64::from(ACCUM)),
        &TrainConfig {
            checkpoint: None,
            ..cfg
        },
        TableRule::Full,
        &MonotonicClock::new(),
        Some(state),
        &mut Hooks::default(),
        &mut |_: &mut P, _| {
            hooked += 1;
            Err(TrainError::Refused(
                "stop after the first resumed step".into(),
            ))
        },
    );
    assert!(r2.is_err());
    assert_eq!(hooked, 1);
    assert_eq!(q.step_count(), CKPT_EVERY + 1);
    // Before that step the loaded moments were exactly the saved ones: re-run from the same
    // checkpoint to the same point without the hook and compare the post-step state.
    let mut u = open();
    let state2 = ResumeState::read(r.final_checkpoint.as_ref().unwrap()).unwrap();
    let r3 = train(
        &mut u,
        &mut NextToken::new(ACCUM).unwrap(),
        batches(STEPS * u64::from(ACCUM))
            .into_iter()
            .take((CKPT_EVERY as usize + 1) * ACCUM as usize),
        &TrainConfig {
            checkpoint: None,
            ..config_for(&t.0)
        },
        &MonotonicClock::new(),
        Some(state2),
        &mut Hooks::default(),
    )
    .unwrap();
    assert_eq!(r3.optimizer_steps, CKPT_EVERY + 1);
    assert_eq!(
        bits(&q.read_parameters().unwrap()),
        bits(&u.read_parameters().unwrap())
    );
}

#[test]
fn shard_resume_seeks_in_o1_time_matches_weights_and_refuses_mismatch() {
    let (a, b) = (Tmp::new(), Tmp::new());
    let total = STEPS * u64::from(ACCUM);
    let shard = ShardResume {
        shard_sha256: "a".repeat(64),
    };

    // Uninterrupted baseline.
    let mut straight = open();
    let ru = train_with_after_step_and_shard(
        &mut straight,
        &mut NextToken::new(ACCUM).unwrap(),
        batches(total),
        &config_for(&a.0),
        TableRule::Full,
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
        None,
        &shard,
    )
    .expect("baseline shard train");

    // Stop after CKPT_EVERY steps.
    let mut first = open();
    let r1 = train_with_after_step_and_shard(
        &mut first,
        &mut NextToken::new(ACCUM).unwrap(),
        batches(CKPT_EVERY * u64::from(ACCUM)),
        &config_for(&b.0),
        TableRule::Full,
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
        None,
        &shard,
    )
    .expect("first shard segment");
    let ckpt = r1.final_checkpoint.clone().expect("checkpoint");
    let state = ResumeState::read(&ckpt).expect("read shard checkpoint");
    assert_eq!(
        state.shard_sha256.as_deref(),
        Some(shard.shard_sha256.as_str())
    );
    let start_idx = state.next_index;
    assert_eq!(start_idx, CKPT_EVERY * u64::from(ACCUM));

    // Mismatched shard digest is refused immediately without pulling batches.
    let wrong_shard = ShardResume {
        shard_sha256: "b".repeat(64),
    };
    let mut bad_p = open();
    let err = train_with_after_step_and_shard(
        &mut bad_p,
        &mut NextToken::new(ACCUM).unwrap(),
        std::iter::empty::<Result<WindowBatch, TrainError>>(),
        &config_for(&b.0),
        TableRule::Full,
        &MonotonicClock::new(),
        Some(state.clone()),
        &mut Hooks::default(),
        None,
        &wrong_shard,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("shard"),
        "expected shard mismatch error, got: {err}"
    );

    // Wrong starting batch index is refused.
    let mut wrong_idx_p = open();
    let wrong_start = batches(total).into_iter().skip(start_idx as usize + 1);
    let err = train_with_after_step_and_shard(
        &mut wrong_idx_p,
        &mut NextToken::new(ACCUM).unwrap(),
        wrong_start,
        &config_for(&b.0),
        TableRule::Full,
        &MonotonicClock::new(),
        Some(state.clone()),
        &mut Hooks::default(),
        None,
        &shard,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("expected batch index"),
        "expected cursor mismatch error, got: {err}"
    );

    // O(1) seeked resume: only batches `start_idx..total` are yielded (0..start_idx never touched).
    let mut resumed = open();
    let seeked = batches(total).into_iter().skip(start_idx as usize);
    let r2 = train_with_after_step_and_shard(
        &mut resumed,
        &mut NextToken::new(ACCUM).unwrap(),
        seeked,
        &config_for(&b.0),
        TableRule::Full,
        &MonotonicClock::new(),
        Some(state),
        &mut Hooks::default(),
        None,
        &shard,
    )
    .expect("seeked shard resume");

    assert_eq!(r2.optimizer_steps, STEPS);
    assert_eq!(ru.steps.len(), r2.steps.len());
    for (x, y) in ru.steps.iter().zip(&r2.steps) {
        assert_eq!(x.optimizer_step, y.optimizer_step);
        assert_eq!(x.lr.to_bits(), y.lr.to_bits());
        assert_eq!(x.loss.to_bits(), y.loss.to_bits());
        assert_eq!(x.grad_norm.to_bits(), y.grad_norm.to_bits());
        assert_eq!(x.clip_coefficient.to_bits(), y.clip_coefficient.to_bits());
    }
    assert_eq!(
        bits(&straight.read_parameters().unwrap()),
        bits(&resumed.read_parameters().unwrap())
    );
}
