//! Curated umbrella facade for the `ojas` training framework.
//!
//! Import [`prelude`] (`use ojas::prelude::*;`) to bring all backend traits, tensors, budgets, CPU
//! execution, autograd, model training, data loading, IO, and disambiguated
//! config/schedule aliases into scope in a single line:
//!
//! ```rust
//! use ojas::prelude::*;
//!
//! let cpu = CpuBackend::new(Budget::new(1 << 20));
//! // y = x @ W^T, W is [out, in].
//! let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], cpu.budget()).unwrap();
//! let w = Tensor::from_f32(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], &[2, 3], cpu.budget()).unwrap();
//! let y = cpu.linear_forward(&x, &w).unwrap();
//! assert_eq!(y.shape(), &[2, 2]);
//! assert_eq!(y.to_f32_vec().unwrap(), vec![1.0, 2.0, 4.0, 5.0]);
//! ```
//!
//! Heavy GPU backends are opt-in via Cargo features (`wgpu`, `metal`, `hip`) so
//! lightweight callers do not pull in GPU dependencies by default.

#![forbid(unsafe_code)]

/// Nanolab trainer configuration (`ojas_model::TrainConfig`).
pub type NanolabTrainConfig = ojas_model::TrainConfig;

/// Lappi trainer configuration (`ojas_train::lappi::trainer::TrainConfig`).
pub type LappiTrainConfig = ojas_train::lappi::trainer::TrainConfig;

/// Nanolab learning-rate schedule (`ojas_cpu::LrSchedule`).
pub type NanolabLrSchedule = ojas_cpu::LrSchedule;

/// Lappi learning-rate schedule (`ojas_train::lappi::schedule::LrSchedule`).
pub type LappiLrSchedule = ojas_train::lappi::schedule::LrSchedule;

/// Safetensors archive reader (`ojas_io::SafeTensors`).
pub type SafeTensors<'a> = ojas_io::SafeTensors<'a>;

/// Step-provider AdamW hyperparameters (`ojas_core::step::AdamWHyper`).
pub type StepAdamWHyper = ojas_core::step::AdamWHyper;

/// Curated core tensor, budget, backend trait, autocast, and step-provider APIs.
///
/// Excludes internal `*_dims` shape validators and backend hardware constants.
pub mod core {
    pub use ojas_core::{
        step, AdamWConfig, AffineBits, AffineQuantized, AffineSpec, AttentionBias, AttentionOpts,
        Autocast, AutocastGuard, AutocastMode, Backend, BackendCore, BackendFloat, BackendId,
        BackendInt, BackendModule, Budget, BudgetTrimHandler, CeChunk, CheckpointPrefix,
        CheckpointV1, DType, DataCursor, DeviceBuffer, HostElement, MuonNs5Config, NamedBlob,
        Ns5Precision, Numerics, OjasError, OptimizerCheckpoint, OptimizerKind, PlacedAffine,
        Reservation, RopeLayout, Scratch, Tensor,
    };
}

/// Curated reverse-mode autograd tape and finite-difference gradcheck helpers.
pub mod autograd {
    pub use ojas_autograd::{
        central_diff, gradients_match, reduce_micrograds, Tape, TinyTrain, TokenBatch, Var,
    };
}

/// Curated CPU reference backend, learning-rate schedules, and hybrid optimizer helpers.
pub mod cpu {
    pub use ojas_cpu::{
        clip_grads, mean_micrograds, optim_group, scaled_lr, CosineSchedule, CpuBackend,
        GradAccumulator, HybridOptimizer, HybridParam, LrSchedule, OptimGroup, WsdSchedule,
    };
}

/// Curated token bin, dataset, dataloader, image dataset, sampler, RNG, and BPE tokenizer APIs.
pub mod data {
    pub use ojas_data::{
        load_hf_gpt2, load_hf_gpt2_dir, load_npy_tensor, stack_tensors, Augment, AugmentDraw,
        Batch, BatchSampler, BinLayout, Bpe, BpeBuilder, Collate, CounterRng, DataError,
        DataLoader, DataLoaderConfig, Dataset, DatasetError, DefaultCollate, ImageBatchSampler,
        ImageDataset, ImageError, ImageSamplerConfig, ImageSet, Normalization, SamplerConfig,
        SamplerRngState, TensorDataset, TokenBin, TokenWidth,
    };
}

/// Curated safetensors, checkpoint v1, JSON, NPY, and SHA-256 IO APIs.
pub mod io {
    pub use ojas_io::{
        affine_spec_from_config, decode_checkpoint, encode_checkpoint, encode_safetensors, json,
        npy, parse_json, parse_json_with, read_affine_quantized, read_checkpoint,
        read_checkpoint_from, safetensors, sha256, write_checkpoint, write_safetensors,
        AffineLoadError, CheckpointView, Dtype, IoError, JsonLimits, JsonNumber, JsonObj,
        JsonValue, OwnedSlab, SafeTensors, SafeTensorsWriter, StDtype, TensorInfo, TensorOut,
        TensorSource, TensorSpec,
    };
}

/// Curated nanolab GPT, Qwen3.5, LoRA, graph, and trainer APIs.
pub mod model {
    pub use ojas_model::{
        bind, block, block_with, causal_attention, forward_hidden, forward_logits, forward_loss,
        image_mlp, init_params, load_model, load_params, load_spec, lora, param_bytes, param_count,
        param_table, preflight, qwen35, ActivationCheckpoint, BlockOut, BlockParams, Eval, Graph,
        Init, ModelParams, ModelSpec, MomentsRef, NonFinitePolicy, ParamInfo, Rope, SaveError,
        SavePoll, StepReport, TrainConfig, TrainState, Trainer,
    };
}

/// Curated Lappi training loop, schedules, recipes, and SHA-256 helpers.
pub mod train {
    pub use ojas_train::{lappi, prelude, sha256};
}

/// Optional portable GPU backend (`wgpu` feature).
#[cfg(feature = "wgpu")]
pub use ojas_wgpu as wgpu;

/// Optional Apple Silicon Metal 4 backend (`metal` feature).
#[cfg(feature = "metal")]
pub use ojas_metal as metal;

/// Optional HIP probe (`hip` feature).
#[cfg(feature = "hip")]
pub use ojas_hip as hip;

/// Unified prelude for researchers and application code.
///
/// Brings all backend traits, tensors, budgets, CPU backend, autograd, model
/// training, data loading, IO, and disambiguated config/schedule aliases into
/// scope without name collisions.
pub mod prelude {
    pub use crate::{
        LappiLrSchedule, LappiTrainConfig, NanolabLrSchedule, NanolabTrainConfig, SafeTensors,
        StepAdamWHyper,
    };
    pub use ojas_autograd::prelude::*;
    pub use ojas_core::prelude::*;
    pub use ojas_cpu::{
        CosineSchedule, CpuBackend, GradAccumulator, HybridOptimizer, HybridParam, OptimGroup,
        WsdSchedule,
    };
    pub use ojas_data::{
        load_npy_tensor, stack_tensors, Batch, BatchSampler, Bpe, Collate, CounterRng, DataError,
        DataLoader, DataLoaderConfig, Dataset, DatasetError, DefaultCollate, ImageDataset,
        SamplerConfig, TensorDataset, TokenBin,
    };
    pub use ojas_io::{
        read_checkpoint, write_checkpoint, CheckpointView, IoError, SafeTensorsWriter,
    };
    pub use ojas_model::{
        init_params, load_model, load_params, load_spec, ActivationCheckpoint, Eval, Graph,
        ModelParams, ModelSpec, NonFinitePolicy, StepReport, TrainState, Trainer,
    };
    pub use ojas_train::lappi::recipe::OptimizerRecipe;
    pub use ojas_train::lappi::step::{ParamSpec, StepError, StepProvider};
    pub use ojas_train::lappi::trainer::{Progress, StepRecord, TrainError, TrainResult};
}
