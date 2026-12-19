//! Curated umbrella facade for the `ojas` training framework (published as `ojas-ml`).
//!
//! Import [`prelude`] (`use ojas_ml::prelude::*;`) to bring all backend traits, tensors, budgets, CPU
//! execution, device probing, autograd, model training, inference, schedules, data loading, IO,
//! and semantic config/schedule aliases into scope in a single line:
//!
//! ```rust
//! use ojas_ml::prelude::*;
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
//! lightweight callers do not pull in GPU dependencies by default. The Apple
//! Silicon Metal 4 backend (`ojas-metal`) lives in the `tessl` repository and
//! the NVIDIA CUDA backend (`ojas-cuda`) lives in its own repository.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// GPT trainer configuration (`ojas_model::TrainConfig`).
pub type GptTrainConfig = ojas_model::TrainConfig;

/// Step-loop trainer configuration (`ojas_train::lappi::trainer::LappiTrainConfig`).
pub type StepLoopTrainConfig = ojas_train::lappi::trainer::LappiTrainConfig;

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

/// Curated GPT, Qwen3.5, LoRA, graph, and trainer APIs.
pub mod model {
    pub use ojas_model::{
        bind, block, block_with, causal_attention, forward_hidden, forward_logits, forward_loss,
        image_mlp, init_params, load_model, load_params, load_spec, lora, param_bytes, param_count,
        param_table, preflight, qwen35, ActivationCheckpoint, BlockOut, BlockParams, Eval, Graph,
        Init, ModelParams, ModelSpec, MomentsRef, NonFinitePolicy, ParamInfo, Rope, SaveError,
        SavePoll, StepReport, TrainConfig, TrainState, Trainer, DEFAULT_CE_CHUNK,
    };
}

/// Curated composable neural-network layers, stateful optimizers, parameter store, and trainer APIs.
///
/// Re-exported under `ojas_ml::nn` rather than [`prelude`] so types such as `Eval`, `Trainer`,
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
    pub use crate::{GptLrSchedule, StepLoopLrSchedule};
    pub use ojas_cpu::{scaled_lr, CosineSchedule, WsdSchedule};
    pub use ojas_train::lappi::schedule::{Decay, ScheduleError};
}

/// Curated step-loop training, schedules, recipes, metrics, and SHA-256 helpers.
pub mod train {
    #[deprecated(note = "use `ojas_ml::train::step_loop` instead")]
    pub use ojas_train::lappi;
    pub use ojas_train::lappi as step_loop;
    pub use ojas_train::{metrics, prelude, sha256};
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
/// autograd, model training, inference, backend-neutral schedules, data
/// loading, IO, and semantic config/schedule aliases into scope without name
/// collisions.
pub mod prelude {
    pub use crate::schedule::{scaled_lr, CosineSchedule, Decay, WsdSchedule};
    pub use crate::{
        GptLrSchedule, GptTrainConfig, SafeTensors, StepLoopLrSchedule, StepLoopTrainConfig,
    };
    pub use ojas_autograd::prelude::*;
    pub use ojas_core::prelude::*;
    pub use ojas_cpu::{CpuBackend, GradAccumulator, HybridOptimizer, HybridParam, OptimGroup};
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
        init_params, load_model, load_params, load_spec, ActivationCheckpoint, Eval, Graph,
        ModelParams, ModelSpec, NonFinitePolicy, StepReport, TrainState, Trainer,
    };
    pub use ojas_train::lappi::recipe::OptimizerRecipe;
    pub use ojas_train::lappi::step::{ParamSpec, StepError, StepProvider};
    pub use ojas_train::lappi::trainer::{Progress, StepRecord, TrainError, TrainResult};
}
