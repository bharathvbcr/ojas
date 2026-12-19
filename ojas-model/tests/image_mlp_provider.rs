//! `ImageMlpProvider` (`ojas-model/src/image_mlp.rs`) trained through the
//! generalized `ojas_train::train` tensor-batch loop:
//! - Bit-identical checkpoint resume (parameters, moments, losses, digest).
//! - Loss reduction on synthetic striped images.
//! - >256-class classification (`classes = 300`, no `u8` token-stream cap).

use std::io::Cursor;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use ojas_core::{Backend, Budget, Numerics, Tensor};
use ojas_cpu::CpuBackend;
use ojas_data::{Augment, ImageSamplerConfig, ImageSet, Normalization};
use ojas_model::image_mlp::{
    EpochBatches, ImageMlpModel, ImageMlpProvider, ImageMlpSpec, ImageTensorBatch, STATE_FILE,
};
use ojas_train::lappi::recipe::OptimizerRecipe;
use ojas_train::lappi::run_control::{MonotonicClock, WallClockCap};
use ojas_train::lappi::schedule::LrSchedule;
use ojas_train::lappi::step::BatchStepProvider;
use ojas_train::lappi::trainer::{
    CheckpointPolicy, EpochSource, Hooks, LappiTrainConfig, ResumeState, TrainResult,
};
use ojas_train::{parameters_digest, train, train_epochs};

const N: usize = 96;
const BATCH: usize = 8;
const PIXELS: usize = 28 * 28;
const HIDDEN: usize = 32;
const CLASSES: usize = 10;
const SEED: u64 = 7;
const LR: f64 = 2e-3;

static DIRS: AtomicU64 = AtomicU64::new(0);

struct Tmp(PathBuf);

impl Tmp {
    fn new() -> Self {
        let n = DIRS.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("ojas-image-mlp-{}-{n}", std::process::id()));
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

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn bits_all(v: &[Vec<f32>]) -> Vec<Vec<u32>> {
    v.iter().map(|x| bits(x)).collect()
}

fn idx_fixture() -> (Vec<u8>, Vec<u8>) {
    let mut img = vec![0, 0, 8, 3];
    for d in [N as u32, 28, 28] {
        img.extend_from_slice(&d.to_be_bytes());
    }
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    for i in 0..N {
        for p in 0..PIXELS {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let noise = ((s >> 33) % 60) as u8;
            img.push(if p % CLASSES == i % CLASSES {
                200 + noise / 2
            } else {
                noise
            });
        }
    }
    let mut lab = vec![0, 0, 8, 1];
    lab.extend_from_slice(&(N as u32).to_be_bytes());
    lab.extend((0..N).map(|i| (i % CLASSES) as u8));
    (img, lab)
}

fn image_set() -> ImageSet {
    let (img, lab) = idx_fixture();
    ImageSet::from_mnist(Cursor::new(img), Cursor::new(lab), &Budget::new(1 << 24)).unwrap()
}

fn sampler_config() -> ImageSamplerConfig {
    ImageSamplerConfig {
        batch: BATCH,
        seed: SEED,
        drop_last: true,
        normalization: Normalization::MNIST,
        augment: Augment::NONE,
    }
}

fn spec() -> ImageMlpSpec {
    ImageMlpSpec {
        pixels: PIXELS,
        hidden: HIDDEN,
        classes: CLASSES,
        seed: 11,
    }
}

fn cpu() -> CpuBackend {
    CpuBackend::new(Budget::new(8 << 30)).with_numerics(Numerics::Exact)
}

fn config(total_steps: u64, checkpoint: Option<CheckpointPolicy>) -> LappiTrainConfig {
    LappiTrainConfig {
        schedule: LrSchedule::new(LR, total_steps, 1, LR / 10.0).unwrap(),
        cap: WallClockCap::new(3600.0).unwrap(),
        grad_accum: 1,
        optimizer: OptimizerRecipe {
            lr: LR,
            beta2: 0.999,
            lower_layers: None,
        },
        max_grad_norm: 1.0,
        epoch: 0,
        epochs: 1,
        seed: SEED,
        checkpoint,
        eta: None,
    }
}

fn run<B: Backend>(
    provider: &mut ImageMlpProvider<B>,
    set: &ImageSet,
    total_steps: u64,
    batches: usize,
    checkpoint: Option<CheckpointPolicy>,
    resume: Option<ResumeState>,
) -> TrainResult {
    let batch_budget = Budget::new(1 << 26);
    train(
        provider,
        EpochBatches::new(set, sampler_config(), 0, &batch_budget)
            .unwrap()
            .take(batches),
        &config(total_steps, checkpoint),
        &MonotonicClock::new(),
        resume,
        &mut Hooks::default(),
    )
    .unwrap()
}

fn losses(r: &TrainResult) -> Vec<f64> {
    r.steps.iter().map(|s| s.loss).collect()
}

fn loss_bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

type State = (Vec<Vec<u32>>, Vec<(Vec<u32>, Vec<u32>)>);

fn state<B: Backend>(p: &mut ImageMlpProvider<B>) -> State {
    (
        bits_all(&p.read_parameters().unwrap()),
        p.read_moments()
            .unwrap()
            .iter()
            .map(|(m, v)| (bits(m), bits(v)))
            .collect(),
    )
}

#[test]
fn six_straight_steps_equal_three_a_checkpoint_a_fresh_provider_and_three_more() {
    let set = image_set();
    let mut straight = ImageMlpModel::open(cpu(), spec()).unwrap();
    let whole = run(&mut straight, &set, 6, 6, None, None);
    assert_eq!(whole.optimizer_steps, 6);

    let tmp = Tmp::new();
    let policy = CheckpointPolicy {
        dir: tmp.0.join("checkpoints"),
        every: 0,
    };
    let mut first = ImageMlpModel::open(cpu(), spec()).unwrap();
    let head = run(&mut first, &set, 6, 3, Some(policy), None);
    assert_eq!(head.optimizer_steps, 3);
    let ckpt = head.final_checkpoint.clone().expect("checkpoint at step 3");
    assert!(ckpt.join("provider").join(STATE_FILE).is_file());

    let mut resumed = ImageMlpModel::open(cpu(), ImageMlpSpec { seed: 99, ..spec() }).unwrap();
    assert_ne!(state(&mut resumed).0, state(&mut first).0);
    let tail = run(
        &mut resumed,
        &set,
        6,
        6,
        None,
        Some(ResumeState::read(&ckpt).unwrap()),
    );
    assert_eq!(tail.optimizer_steps, 6);
    assert_eq!(resumed.step_count(), 6);
    assert_eq!(loss_bits(&losses(&whole)), loss_bits(&losses(&tail)));
    assert_eq!(whole.consumed_digest, tail.consumed_digest);
    assert_eq!(
        parameters_digest(&mut straight).unwrap(),
        parameters_digest(&mut resumed).unwrap()
    );
    assert_eq!(state(&mut straight), state(&mut resumed));
}

#[test]
fn image_mlp_learns_and_reduces_loss() {
    let set = image_set();
    let mut provider = ImageMlpModel::open(cpu(), spec()).unwrap();
    let res = run(&mut provider, &set, 12, 12, None, None);
    assert_eq!(res.optimizer_steps, 12);
    let ls = losses(&res);
    assert!(
        ls.last().unwrap() < ls.first().unwrap(),
        "expected loss to drop: first={} last={}",
        ls.first().unwrap(),
        ls.last().unwrap()
    );
}

#[test]
fn image_mlp_trains_with_more_than_256_classes_without_u8_cap() {
    const BIG_CLASSES: usize = 300;
    const SMALL_PIXELS: usize = 16;
    const BATCH_SZ: usize = 4;
    let b = cpu();
    let batch_budget = Budget::new(1 << 24);
    let big_spec = ImageMlpSpec {
        pixels: SMALL_PIXELS,
        hidden: 24,
        classes: BIG_CLASSES,
        seed: 42,
    };
    let mut provider = ImageMlpModel::open(b, big_spec).unwrap();

    // Build 4 batches with labels spanning > 256 (e.g. 260..299).
    let batches: Vec<Result<ImageTensorBatch, _>> = (0..4u64)
        .map(|idx| {
            let images =
                Tensor::randn_seeded(&[BATCH_SZ, SMALL_PIXELS], 100 + idx, 0, &batch_budget)
                    .unwrap();
            let labels_vec: Vec<u32> = (0..BATCH_SZ)
                .map(|k| ((260 + idx as usize * BATCH_SZ + k) % BIG_CLASSES) as u32)
                .collect();
            let labels = Tensor::from_u32(&labels_vec, &[BATCH_SZ], &batch_budget).unwrap();
            Ok(ImageTensorBatch {
                index: idx,
                sample_indices: (0..BATCH_SZ as u32).map(|k| idx as u32 * 4 + k).collect(),
                images,
                labels,
            })
        })
        .collect();

    let res = train(
        &mut provider,
        batches,
        &config(4, None),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap();
    assert_eq!(res.optimizer_steps, 4);
    assert!(res.steps.iter().all(|s| s.loss.is_finite()));
}

/// The classifier's checkpoint records the seed, epoch and consumed digest it was cut at and its
/// resume refuses any other, so a run of more than one epoch crosses each boundary only if the
/// loop hands it the context the epoch-end checkpoint was written in (not the next epoch's).
#[test]
fn two_epochs_checkpointing_every_step_cross_the_boundary() {
    let set = image_set();
    let batch_budget = Budget::new(1 << 24);
    let count = EpochBatches::new(&set, sampler_config(), 0, &batch_budget)
        .unwrap()
        .count() as u64;
    let tmp = Tmp::new();
    let mut cfg = config(
        2 * count,
        Some(CheckpointPolicy {
            dir: tmp.0.join("checkpoints"),
            every: 1,
        }),
    );
    cfg.epochs = 2;
    let mut p = ImageMlpModel::open(cpu(), spec()).unwrap();
    let r = train_epochs(
        &mut p,
        |epoch| {
            Ok(EpochSource {
                batches: EpochBatches::new(&set, sampler_config(), epoch, &batch_budget)?,
                count,
            })
        },
        &cfg,
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap_or_else(|e| panic!("train_epochs: {e}"));
    assert_eq!(r.optimizer_steps, 2 * count);
    assert_eq!(p.step_count(), 2 * count);
}
