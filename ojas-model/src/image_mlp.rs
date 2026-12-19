//! Image MLP (`linear(W1) -> silu -> linear_cross_entropy(W2)`) on [`TapeModelAdapter`].

use ojas_autograd::{Tape, Var};
use ojas_core::{Backend, Budget, OjasError, Tensor};
use ojas_data::{ImageBatchSampler, ImageSamplerConfig, ImageSet};
use ojas_train::lappi::{
    run_control::ConsumedPrefix,
    step::StepError,
    trainer::{ConsumedBatch, TrainError},
};
use ojas_train::{ModelStep, ParamRegistry, TapeModelAdapter};

use crate::{init::init_param, names::Init, DEFAULT_CE_CHUNK};

/// Checkpoint file written inside the provider directory.
pub const STATE_FILE: &str = "image_mlp.safetensors";

/// Shape and initialization seed of an image MLP classifier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageMlpSpec {
    /// Input feature dimension (flattened pixels).
    pub pixels: usize,
    /// Hidden layer width.
    pub hidden: usize,
    /// Output class count.
    pub classes: usize,
    /// Initialization seed.
    pub seed: u64,
}

/// Micro-batch of normalized `F32` images `[B, pixels]` and `U32` labels `[B]`.
#[derive(Clone, Debug)]
pub struct ImageTensorBatch {
    /// Batch index within the epoch.
    pub index: u64,
    /// Original dataset indices of the samples in this batch.
    pub sample_indices: Vec<u32>,
    /// Normalized `F32` image tensor of shape `[B, pixels]`.
    pub images: Tensor,
    /// `U32` class label tensor of shape `[B]`.
    pub labels: Tensor,
}

impl ConsumedBatch for ImageTensorBatch {
    fn index(&self) -> u64 {
        self.index
    }

    fn fold_into(&self, prefix: &mut ConsumedPrefix) -> Result<(), TrainError> {
        let bytes: Vec<u8> = self
            .sample_indices
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        prefix.fold(&[&self.index.to_be_bytes(), &bytes]);
        Ok(())
    }
}

/// Differentiable model for `linear(W1) -> silu -> linear_cross_entropy(W2)`.
#[derive(Clone, Debug)]
pub struct ImageMlpModel(pub ImageMlpSpec);

/// [`BatchStepProvider`](ojas_core::step::BatchStepProvider) for [`ImageMlpModel`].
pub type ImageMlpProvider<B> = TapeModelAdapter<B, ImageMlpModel>;

impl ImageMlpModel {
    /// Build a [`TapeModelAdapter`] with seeded normal weights (`std = 1 / sqrt(fan_in)`).
    pub fn open<B: Backend>(
        backend: B,
        spec: ImageMlpSpec,
    ) -> Result<ImageMlpProvider<B>, StepError> {
        if spec.pixels == 0 || spec.hidden == 0 || spec.classes == 0 {
            return Err(StepError::Contract(format!("invalid spec: {spec:?}")));
        }
        let mut reg = ParamRegistry::new();
        let layers = [
            ("classifier.w1.weight", [spec.hidden, spec.pixels]),
            ("classifier.w2.weight", [spec.classes, spec.hidden]),
        ];
        for (name, shape) in layers {
            let std = (1.0 / (shape[1] as f64).sqrt()) as f32;
            let vals = init_param(name, &shape, Init::Normal { std }, spec.seed)
                .map_err(|e| StepError::Backend(e.to_string()))?;
            let t = Tensor::from_f32(&vals, &shape, backend.budget())
                .map_err(|e| StepError::Backend(e.to_string()))?;
            reg.add(name, t)?;
        }
        TapeModelAdapter::new(backend, Self(spec), reg)
    }
}

impl ModelStep<ImageTensorBatch> for ImageMlpModel {
    fn forward<B: Backend>(
        &mut self,
        tape: &mut Tape<&B>,
        params: &[Var],
        batch: &ImageTensorBatch,
    ) -> Result<Var, OjasError> {
        let x = tape.frozen_leaf(batch.images.clone())?;
        let h = tape.linear(x, params[0])?;
        let h = tape.silu(h)?;
        tape.linear_cross_entropy(h, params[1], batch.labels.clone(), None, DEFAULT_CE_CHUNK)
    }

    fn describe(&self) -> String {
        let s = &self.0;
        format!("ImageMlp({}x{}x{})", s.pixels, s.hidden, s.classes)
    }

    fn checkpoint_metadata(&self) -> Vec<(String, String)> {
        vec![
            ("pixels".into(), self.0.pixels.to_string()),
            ("hidden".into(), self.0.hidden.to_string()),
            ("classes".into(), self.0.classes.to_string()),
        ]
    }

    fn state_file(&self) -> &str {
        STATE_FILE
    }
}

/// Yields normalized [`ImageTensorBatch`] micro-batches for one epoch.
pub struct EpochBatches<'a> {
    sampler: ImageBatchSampler<'a>,
    budget: &'a Budget,
    epoch: u64,
    batch: usize,
    next: usize,
    batches: usize,
}

fn refused(e: impl std::fmt::Display) -> TrainError {
    TrainError::Refused(e.to_string())
}

impl<'a> EpochBatches<'a> {
    /// Construct a new epoch batch iterator over `set`.
    pub fn new(
        set: &'a ImageSet,
        cfg: ImageSamplerConfig,
        epoch: u64,
        budget: &'a Budget,
    ) -> Result<Self, TrainError> {
        let batch = cfg.batch;
        let sampler = ImageBatchSampler::new(set, cfg).map_err(refused)?;
        let batches = sampler.images_per_epoch().div_ceil(batch);
        Ok(Self {
            sampler,
            budget,
            epoch,
            batch,
            next: 0,
            batches,
        })
    }
}

impl Iterator for EpochBatches<'_> {
    type Item = Result<ImageTensorBatch, TrainError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next >= self.batches {
            return None;
        }
        let index = self.next as u64;
        self.next += 1;
        let mut x = vec![0.0f32; self.sampler.batch_floats()];
        let mut y = vec![0u32; self.batch];
        let got = match self.sampler.next_batch(&mut x, &mut y) {
            Ok(0) => return None,
            Ok(n) => n,
            Err(e) => return Some(Err(refused(e))),
        };
        let pixels = self.sampler.batch_floats() / self.batch;
        let start = index as usize * self.batch;
        let Some(sample_indices) = (start..start + got)
            .map(|o| {
                self.sampler
                    .index_at(self.epoch, o)
                    .and_then(|i| u32::try_from(i).ok())
            })
            .collect()
        else {
            return Some(Err(refused("bad ordinal or index overflow")));
        };
        let build = || -> Result<ImageTensorBatch, OjasError> {
            let images = Tensor::from_f32(&x[..got * pixels], &[got, pixels], self.budget)?;
            let labels = Tensor::from_u32(&y[..got], &[got], self.budget)?;
            Ok(ImageTensorBatch {
                index,
                sample_indices,
                images,
                labels,
            })
        };
        Some(build().map_err(refused))
    }
}
