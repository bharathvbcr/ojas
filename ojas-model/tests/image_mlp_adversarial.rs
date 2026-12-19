//! Adversarial tests for the migrated `ImageMlpModel` / `TapeModelAdapter`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use ojas_core::{Budget, Numerics, Tensor};
use ojas_cpu::CpuBackend;
use ojas_model::image_mlp::{ImageMlpModel, ImageMlpSpec, ImageTensorBatch, STATE_FILE};
use ojas_train::lappi::step::{
    AdamWConfig, BankMode, BatchStepProvider, CheckpointContext, StepError,
};

static DIRS: AtomicU64 = AtomicU64::new(0);

struct Tmp(PathBuf);

impl Tmp {
    fn new() -> Self {
        let n = DIRS.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("ojas-image-mlp-adv-{}-{n}", std::process::id()));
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

fn cpu() -> CpuBackend {
    CpuBackend::new(Budget::new(64 * 1024 * 1024)).with_numerics(Numerics::Exact)
}

fn spec() -> ImageMlpSpec {
    ImageMlpSpec {
        pixels: 16,
        hidden: 12,
        classes: 10,
        seed: 7,
    }
}

fn sample_batch(budget: &Budget, b: usize, pixels: usize, label: u32) -> ImageTensorBatch {
    ImageTensorBatch {
        index: 0,
        sample_indices: (0..b as u32).collect(),
        images: Tensor::randn_seeded(&[b, pixels], 1, 0, budget).unwrap(),
        labels: Tensor::from_u32(&vec![label; b], &[b], budget).unwrap(),
    }
}

#[test]
fn invalid_specs_are_refused() {
    for bad in [
        ImageMlpSpec {
            pixels: 0,
            ..spec()
        },
        ImageMlpSpec {
            hidden: 0,
            ..spec()
        },
        ImageMlpSpec {
            classes: 0,
            ..spec()
        },
    ] {
        assert!(matches!(
            ImageMlpModel::open(cpu(), bad),
            Err(StepError::Contract(_))
        ));
    }
}

#[test]
fn out_of_range_label_and_bad_shape_are_refused() {
    let budget = Budget::new(1 << 20);
    let mut p = ImageMlpModel::open(cpu(), spec()).unwrap();

    // Label >= classes
    let bad_label = sample_batch(&budget, 2, 16, 10);
    assert!(p.accumulate(&bad_label, BankMode::Overwrite).is_err());

    // Wrong pixel count
    let bad_shape = sample_batch(&budget, 2, 15, 0);
    assert!(p.accumulate(&bad_shape, BankMode::Overwrite).is_err());
}

#[test]
fn add_before_overwrite_and_wrong_step_are_refused() {
    let budget = Budget::new(1 << 20);
    let mut p = ImageMlpModel::open(cpu(), spec()).unwrap();
    let batch = sample_batch(&budget, 2, 16, 3);

    assert!(matches!(
        p.accumulate(&batch, BankMode::Add),
        Err(StepError::Contract(_))
    ));
    assert!(matches!(p.grad_sq_norm(), Err(StepError::Contract(_))));

    p.accumulate(&batch, BankMode::Overwrite).unwrap();
    let hyper = AdamWConfig {
        lr: 1e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        grad_scale: 1.0,
        weight_decay: 0.0,
    };
    // Step 2 instead of 1 must be refused without moving parameters.
    let before = p.read_parameters().unwrap();
    assert!(matches!(
        p.adamw_step(&hyper, 2, &[1.0, 1.0], &[0.0, 0.0]),
        Err(StepError::Contract(_))
    ));
    assert_eq!(p.step_count(), 0);
    assert_eq!(p.read_parameters().unwrap(), before);
}

#[test]
fn checkpoint_load_rejects_mismatched_metadata_atomically() {
    let budget = Budget::new(1 << 20);
    let mut p = ImageMlpModel::open(cpu(), spec()).unwrap();
    let batch = sample_batch(&budget, 2, 16, 1);
    p.accumulate(&batch, BankMode::Overwrite).unwrap();
    let hyper = AdamWConfig {
        lr: 1e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        grad_scale: 1.0,
        weight_decay: 0.0,
    };
    p.adamw_step(&hyper, 1, &[1.0, 1.0], &[0.0, 0.0]).unwrap();

    let tmp = Tmp::new();
    let ctx = CheckpointContext {
        optimizer_step: 1,
        seed: 7,
        epoch: 0,
        consumed_digest: "abc".into(),
    };
    let written = p.save_state_with(&tmp.0, &ctx).unwrap();
    assert_eq!(written, vec![tmp.0.join(STATE_FILE)]);

    // Wrong digest refused without mutating target provider.
    let mut other = ImageMlpModel::open(cpu(), ImageMlpSpec { seed: 99, ..spec() }).unwrap();
    let before = other.read_parameters().unwrap();
    let bad_ctx = CheckpointContext {
        consumed_digest: "wrong".into(),
        ..ctx.clone()
    };
    assert!(other.load_state_with(&tmp.0, &bad_ctx).is_err());
    assert_eq!(other.step_count(), 0);
    assert_eq!(other.read_parameters().unwrap(), before);
}
