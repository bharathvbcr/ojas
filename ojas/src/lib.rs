//! Curated umbrella facade for the `ojas` training framework.
//!
//! Import [`prelude`] (`use ojas::prelude::*;`) to bring all backend traits, tensors, budgets, CPU
//! execution, device probing, autograd, unified model training, inference, schedules, data loading,
//! and IO into scope in a single line:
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
//! Heavy GPU backends are opt-in via Cargo features (`wgpu`, `hip`) so
//! lightweight callers do not pull in GPU dependencies by default. For Apple
//! Silicon Metal 4 acceleration, use the `ojas-metal` crate from the
//! [`tessl`](https://github.com/bharathvbcr/tessl) repository.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// GPT trainer configuration: the unified [`ojas_train::trainer::TrainConfig`], which
/// `ojas_model::TrainConfig` re-exports.
pub type GptTrainConfig = ojas_model::TrainConfig;

/// Step-loop trainer configuration: the same unified [`ojas_train::trainer::TrainConfig`].
pub type StepLoopTrainConfig = ojas_train::trainer::TrainConfig;

/// GPT learning-rate schedule (`ojas_core::LrSchedule`).
pub type GptLrSchedule = ojas_core::LrSchedule;

/// Step-loop learning-rate schedule (`ojas_core::LrSchedule`).
pub type StepLoopLrSchedule = ojas_core::LrSchedule;

/// Legacy alias for [`GptTrainConfig`].
#[deprecated(note = "use `GptTrainConfig` instead")]
pub type NanolabTrainConfig = GptTrainConfig;

/// Legacy alias for [`StepLoopTrainConfig`].
#[deprecated(note = "use `StepLoopTrainConfig` instead")]
pub type LappiTrainConfig = StepLoopTrainConfig;

/// Legacy alias for [`GptLrSchedule`].
#[deprecated(note = "use `GptLrSchedule` instead")]
pub type NanolabLrSchedule = GptLrSchedule;

/// Legacy alias for [`StepLoopLrSchedule`].
#[deprecated(note = "use `StepLoopLrSchedule` instead")]
pub type LappiLrSchedule = StepLoopLrSchedule;

/// Safetensors archive reader (`ojas_io::SafeTensors`).
pub type SafeTensors<'a> = ojas_io::SafeTensors<'a>;

/// Curated core tensor, budget, backend trait, autocast, and step-provider APIs.
///
/// Excludes internal `*_dims` shape validators and backend hardware constants.
pub mod core {
    pub use ojas_core::{
        step, AdamConfig, AdamWConfig, AffineBits, AffineQuantized, AffineSpec, AttentionBias,
        AttentionOpts, Autocast, AutocastGuard, AutocastMode, Backend, BackendCore, BackendFloat,
        BackendId, BackendInt, BackendModule, BackendOptim, Budget, BudgetTrimHandler, CeChunk,
        CheckpointPrefix, CheckpointV1, DType, DataCursor, DeviceBuffer, GradScaler,
        GradScalerConfig, HostElement, LrSchedule, MuonNs5Config, NamedBlob, Ns5Precision,
        Numerics, OjasError, OptimizerCheckpoint, OptimizerKind, PlacedAffine, Reservation,
        RmspropConfig, RopeLayout, Scratch, SgdConfig, Tensor,
    };
}

/// Curated reverse-mode autograd tape and finite-difference gradcheck helpers.
pub mod autograd {
    pub use ojas_autograd::{
        central_diff, gradients_match, reduce_micrograds, Tape, TinyTrain, TokenBatch, Var,
    };
}

/// Curated post-hoc probability calibration, reliability diagnostics, binary discrimination metrics, prior-shift diagnostics, and dual-threshold selective classification APIs.
pub mod calibrate {
    pub use ojas_calibrate::{
        adjust_prior_prob, adjust_prior_probs, confusion_matrix, f1_score, f_beta, mcc,
        optimize_threshold, pr_auc, pr_curve, precision, recall, roc_auc, roc_curve,
        threshold_sweep, youden_j, BinningStrategy, CalibrationReport, Calibrator, ConfusionMatrix,
        CostMatrix, DecisionOutcome, DualThresholdMode, DualThresholdObjective,
        DualThresholdPolicy, DualThresholdSolution, DualThresholdSolver, IsotonicCalibrator,
        PlattConfig, PlattScaler, PrPoint, PriorShiftReport, ReliabilityBin, RiskCoveragePoint,
        RocPoint, TemperatureConfig, TemperatureScaler, ThresholdObjective, ThresholdOptimization,
        ThresholdSweepPoint, SCHEMA_VERSION,
    };
}

/// Curated CPU reference backend and hybrid optimizer helpers.
pub mod cpu {
    pub use ojas_cpu::{
        clip_grads, mean_micrograds, CpuBackend, GradAccumulator, HybridOptimizer, HybridParam,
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

/// Curated device selection, host/system probing, and resource planning APIs.
pub mod device {
    pub use ojas_device::{
        available_disk_bytes, cached_bandwidth, measure_bandwidth, probe, probe_host,
        probe_pressure, probe_system, probe_topology, require_kind, Bandwidth, BandwidthConfig,
        BandwidthError, CacheBudget, CoreCluster, CpuTopology, Device, DeviceError, DeviceInfo,
        GemmBlocks, HostMemory, MemoryArchitecture, MemoryPressure, MemoryProbe, MemoryReport,
        ResourcePlan, ResourcePolicy, SystemProfile,
    };
}

/// Curated GPT and Qwen3.5 inference, KV cache, and token sampling APIs.
pub mod infer {
    pub use ojas_infer::{
        argmax_token, sample_token, BlockParams, BlockWeights, CpuGpt, DeviceDecoder,
        GenerateConfig, GptConfig, GptWeights, HostTraffic, KvCache, ModelParams, ModelSpec,
        Qwen35Decoder, SamplingConfig, SplitMix64,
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

/// Curated GPT, Qwen3.5, LoRA, graph, and GPT step-provider APIs.
pub mod model {
    pub use ojas_model::{
        bind, block, block_with, causal_attention, forward_hidden, forward_logits, forward_loss,
        gpt_train_config, gpt_trainer, image_mlp, init_params, load_model, load_params, load_spec,
        lora, param_bytes, param_count, param_table, preflight, qwen35, resume_gpt_trainer,
        ActivationCheckpoint, BlockOut, BlockParams, Eval, GptProviderConfig, GptStepProvider,
        GptTrainerExt, Graph, Init, ModelParams, ModelSpec, MomentsRef, NonFinitePolicy, ParamInfo,
        Rope, SaveError, SavePoll, StepReport, TrainConfig, TrainState, Trainer, DEFAULT_CE_CHUNK,
    };
}

/// Curated composable neural-network layers, stateful optimizers, parameter store, and trainer APIs.
///
/// Re-exported under `ojas::nn` rather than [`prelude`] so types such as `Eval`, `Trainer`,
/// `StepReport`, and `LrSchedule` do not collide with the GPT/model training exports in
/// [`prelude`].
pub mod nn {
    pub use ojas_nn::{
        extract_grads, extract_grads_and_clear, AdamW, AnyModule, BatchNorm2d, Conv2d,
        DenseArchitecture, DenseCausalLm, DenseCausalLmConfig, Dropout, Embedding, Eval,
        EvalSequential, Executor, Flatten, Gelu, GroupNorm, GroupedQueryAttention, LayerNorm,
        Linear, LoadReport, LrSchedule, Module, MultiOptimizer, Muon, Optimizer, ParamGroup,
        ParamStore, Parameter, Relu, RmsNorm, RotaryEmbedding, Sequential, Sgd, SgdConfig, Sigmoid,
        Silu, StepReport, SwiGluMlp, Tanh, Trainer, TrainerConfig, TransformerBlock,
    };
}

/// Backend-neutral learning-rate schedules for GPT and step-loop training.
pub mod schedule {
    pub use ojas_train::schedule::{
        scaled_lr, Decay, LrSchedule, ScheduleError, COSINE_FLOOR_FRAC, WSD_DECAY_FRAC,
    };
}

/// Unified training engine, learning-rate schedules, optimizer recipes, and SHA-256 helpers:
/// everything `ojas_train` exports, plus `step_loop`, the earlier name of its training modules.
pub mod train {
    pub use ojas_train::lappi as step_loop;
    pub use ojas_train::*;
}

/// Optional portable GPU backend (`wgpu` feature).
#[cfg(feature = "wgpu")]
pub use ojas_wgpu as wgpu;

/// Optional HIP probe (`hip` feature).
#[cfg(feature = "hip")]
pub use ojas_hip as hip;

/// Unified prelude for researchers and application code.
///
/// Brings all backend traits, tensors, budgets, CPU backend, device probing,
/// autograd, unified model training, inference, backend-neutral schedules, data
/// loading, and IO into scope without name collisions.
pub mod prelude {
    pub use crate::schedule::scaled_lr;
    pub use crate::{
        GptLrSchedule, GptTrainConfig, SafeTensors, StepLoopLrSchedule, StepLoopTrainConfig,
    };
    pub use ojas_autograd::prelude::*;
    pub use ojas_core::prelude::*;
    pub use ojas_cpu::{CpuBackend, GradAccumulator, HybridOptimizer, HybridParam};
    pub use ojas_data::{
        load_npy_tensor, stack_tensors, Batch, BatchSampler, Bpe, Collate, CounterRng, DataError,
        DataLoader, DataLoaderConfig, Dataset, DatasetError, DefaultCollate, ImageDataset,
        SamplerConfig, TensorDataset, TokenBin,
    };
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
        gpt_train_config, gpt_trainer, init_params, load_model, load_params, load_spec,
        resume_gpt_trainer, ActivationCheckpoint, Eval, GptProviderConfig, GptStepProvider,
        GptTrainerExt, Graph, ModelParams, ModelSpec, StepReport,
    };
    pub use ojas_train::recipe::{OptimGroup, OptimizerRecipe};
    pub use ojas_train::schedule::{Decay, LrSchedule};
    pub use ojas_train::step::{ParamSpec, StepError, StepProvider};
    pub use ojas_train::trainer::{
        NonFinitePolicy, Progress, StepRecord, TrainConfig, TrainError, TrainResult, TrainState,
        Trainer,
    };
}
