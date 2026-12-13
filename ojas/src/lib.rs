//! Curated umbrella facade for the `ojas` training framework.
//!
//! Import [`prelude`] (`use ojas::prelude::*;`) to bring all backend traits, tensors, budgets, CPU
//! execution, autograd, device planning, GPT and `StepProvider` training,
//! schedules, inference, data loading, and IO into scope in a single line:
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

/// GPT trainer configuration (`ojas_model::TrainConfig`).
pub use ojas_model::TrainConfig as GptTrainConfig;

/// `StepProvider` training loop configuration (`ojas_train::StepLoopConfig`).
pub use ojas_train::StepLoopConfig;

/// Multiplier learning-rate schedule (`ojas_train::MultiplierLrSchedule`).
pub use ojas_train::MultiplierLrSchedule;

/// Absolute learning-rate schedule (`ojas_train::AbsoluteLrSchedule`).
pub use ojas_train::AbsoluteLrSchedule;

/// Deprecated compatibility alias for [`GptTrainConfig`].
#[deprecated(note = "use `GptTrainConfig` instead")]
pub type NanolabTrainConfig = ojas_model::TrainConfig;

/// Deprecated compatibility alias for [`StepLoopConfig`].
#[deprecated(note = "use `StepLoopConfig` instead")]
pub type LappiTrainConfig = ojas_train::StepLoopConfig;

/// Deprecated compatibility alias for [`MultiplierLrSchedule`].
#[deprecated(note = "use `MultiplierLrSchedule` instead")]
pub use ojas_train::MultiplierLrSchedule as NanolabLrSchedule;

/// Deprecated compatibility alias for [`AbsoluteLrSchedule`].
#[deprecated(note = "use `AbsoluteLrSchedule` instead")]
pub type LappiLrSchedule = ojas_train::AbsoluteLrSchedule;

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

/// Curated CPU reference backend and host gradient accumulation / hybrid optimizer helpers.
pub mod cpu {
    pub use ojas_cpu::{
        clip_grads, mean_micrograds, CpuBackend, GradAccumulator, HybridOptimizer, HybridParam,
    };
    #[deprecated(note = "moved to `ojas::schedule`")]
    pub use ojas_train::schedule::{
        optim_group, scaled_lr, CosineSchedule, MultiplierLrSchedule as LrSchedule, OptimGroup,
        WsdSchedule,
    };
}

/// Curated token bin, image dataset, sampler, RNG, and BPE tokenizer APIs.
pub mod data {
    pub use ojas_data::{
        load_hf_gpt2, load_hf_gpt2_dir, Augment, AugmentDraw, Batch, BatchSampler, BinLayout, Bpe,
        BpeBuilder, CounterRng, DataError, ImageBatchSampler, ImageError, ImageSamplerConfig,
        ImageSet, Normalization, SamplerConfig, SamplerRngState, TokenBin, TokenWidth,
    };
}

/// Curated device selection, host resource probing, and memory planning APIs.
pub mod device {
    pub use ojas_device::{
        available_disk_bytes, cached_bandwidth, free_bytes_fit, leak_unless_idle,
        measure_bandwidth, poll_until, probe, probe_host, probe_pressure, probe_system,
        probe_topology, require_kind, Bandwidth, BandwidthConfig, BandwidthError, CacheBudget,
        CoreCluster, CpuTopology, Device, DeviceError, DeviceInfo, FreeShortfall, GemmBlocks,
        HostMemory, MemoryArchitecture, MemoryPressure, MemoryProbe, MemoryReport, ResourcePlan,
        ResourcePolicy, SystemProfile,
    };
}

/// Curated KV-cached GPT and Qwen3.5 inference and token sampling APIs.
pub mod infer {
    pub use ojas_infer::{
        argmax_token, sample_token, BlockWeights, CpuGpt, DeviceDecoder, GenerateConfig, GptConfig,
        GptWeights, HostTraffic, KvCache, Qwen35Decoder, SamplingConfig, SplitMix64,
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

/// Curated GPT, Qwen3.5, LoRA, graph, and device trainer APIs.
pub mod model {
    pub use ojas_model::{
        bind, block, block_with, causal_attention, forward_hidden, forward_logits, forward_loss,
        image_mlp, init_params, load_model, load_params, load_spec, lora, param_bytes, param_count,
        param_table, preflight, qwen35, ActivationCheckpoint, BlockOut, BlockParams, Eval, Graph,
        Init, ModelParams, ModelSpec, MomentsRef, NonFinitePolicy, ParamInfo, Rope, SaveError,
        SavePoll, StepReport, TrainConfig, TrainState, Trainer,
    };
}

/// Unified backend-neutral learning-rate schedules and hybrid optimizer grouping helpers.
pub mod schedule {
    pub use ojas_train::schedule::{
        optim_group, scaled_lr, AbsoluteLrSchedule, CosineSchedule, Decay, MultiplierLrSchedule,
        OptimGroup, ScheduleError, WsdSchedule, ADAM_HYBRID_WEIGHT_DECAY, COSINE_FLOOR_FRAC,
        MAX_LOSS_POINTS, MUON_MOMENTUM, MUON_WEIGHT_DECAY, WSD_DECAY_FRAC,
    };
}

/// Curated `StepProvider` training loop, schedules, recipes, and SHA-256 helpers.
pub mod train {
    #[allow(deprecated)]
    #[deprecated(
        note = "use semantic modules (`step_loop`, `schedule`, `recipe`, `step`, `lm`, `run_control`, `adamw`, `mock`, `pyjson`) instead"
    )]
    pub use ojas_train::lappi;
    pub use ojas_train::{
        adamw, lm, mock, optim_group, prelude, pyjson, recipe, run_control, schedule, sha256, step,
        step_loop, AbsoluteLrSchedule, MultiplierLrSchedule, OptimGroup, StepLoopConfig,
    };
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
/// Brings all backend traits, tensors, budgets, CPU backend, autograd, device
/// planning, GPT and `StepProvider` training, schedules, inference, data
/// loading, and IO into scope without name collisions.
pub mod prelude {
    pub use crate::{
        AbsoluteLrSchedule, GptTrainConfig, MultiplierLrSchedule, SafeTensors, StepAdamWHyper,
        StepLoopConfig,
    };
    pub use ojas_autograd::prelude::*;
    pub use ojas_core::prelude::*;
    pub use ojas_cpu::{CpuBackend, GradAccumulator, HybridOptimizer, HybridParam};
    pub use ojas_data::{Batch, BatchSampler, Bpe, CounterRng, DataError, SamplerConfig, TokenBin};
    pub use ojas_device::{
        probe_system, Device, DeviceError, DeviceInfo, MemoryProbe, MemoryReport, ResourcePlan,
        ResourcePolicy, SystemProfile,
    };
    pub use ojas_infer::{
        argmax_token, sample_token, CpuGpt, DeviceDecoder, GenerateConfig, KvCache, Qwen35Decoder,
        SamplingConfig,
    };
    pub use ojas_io::{
        read_checkpoint, write_checkpoint, CheckpointView, IoError, SafeTensorsWriter,
    };
    pub use ojas_model::{
        init_params, load_model, load_params, load_spec, ActivationCheckpoint, Eval, Graph,
        ModelParams, ModelSpec, NonFinitePolicy, StepReport, TrainState, Trainer,
    };
    pub use ojas_train::lm::{NextToken, WindowBatch};
    pub use ojas_train::recipe::OptimizerRecipe;
    pub use ojas_train::run_control::{ConsumedPrefix, MonotonicClock, WallClockCap};
    pub use ojas_train::schedule::{
        optim_group, scaled_lr, CosineSchedule, Decay, OptimGroup, ScheduleError, WsdSchedule,
    };
    pub use ojas_train::step::{
        BankMode, HiddenGrad, ParamSpec, SequenceJob, StepError, StepProvider, StorageDtype,
    };
    pub use ojas_train::step_loop::{
        train, CheckpointPolicy, Hooks, Objective, Progress, ResumeState, StepRecord, Termination,
        TrainError, TrainResult,
    };
}
