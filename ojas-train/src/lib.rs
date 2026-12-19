//! Unified training engine, learning-rate schedules, optimizer recipes, and Tape model adapter over ojas.
//!
//! - [`trainer`]: [`trainer::Trainer`] parameterized by any [`step::StepProvider`],
//!   plus generalized [`train`] / [`train_epochs`] entry points over [`step::BatchStepProvider`].
//! - [`adapter`]: [`ParamRegistry`], [`ModelStep`], and [`TapeModelAdapter`]
//!   for training arbitrary custom models over generic tensor batches with
//!   automatic gradient accumulation, [`ojas_autograd::Tape::clear`], device
//!   AdamW, and safetensors checkpointing.
//! - [`optim`]: reusable device-resident all-or-nothing [`optim::DeviceAdamW`].
//! - [`sha256`]: re-exported from `ojas_io::sha256`.
//!
//! This crate does not depend on `ojas-qwen35` or `tessl`, and builds on every
//! platform.
//!
//! # Example
//!
//! ```
//! use ojas_train::schedule::LrSchedule;
//!
//! let schedule = LrSchedule::new(1e-3, 100, 10, 1e-4)?;
//! let lr_start = schedule.lr_at(0)?;
//! let lr_peak = schedule.lr_at(10)?;
//! let lr_end = schedule.lr_at(99)?;
//! assert!(lr_start < lr_peak);
//! assert!((lr_peak - 1e-3).abs() < 1e-12);
//! assert!(lr_end >= 1e-4 && lr_end < lr_peak);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod adamw;
pub mod adapter;
pub mod dp;
pub mod dpo;
pub mod lm;
pub mod metrics;
pub mod mock;
pub mod optim;
pub mod pyjson;
pub mod recipe;
pub mod run_control;
pub mod schedule;
pub mod step;
pub mod trainer;

pub use adapter::{ModelStep, ParamRegistry, TapeModelAdapter};
pub use metrics::{
    confusion_matrix, f1_score, mcc, optimize_threshold, pr_auc, pr_curve, precision, recall,
    roc_auc, roc_curve, threshold_sweep, youden_j, ConfusionMatrix, CostMatrix, MetricsError,
    PrPoint, RocPoint, ThresholdObjective, ThresholdOptimization, ThresholdSweepPoint,
};
pub use ojas_io::sha256;
pub use trainer::{
    parameters_digest_batch as parameters_digest, train_batches as train,
    train_batches_epochs as train_epochs,
};

/// Curated user-facing training loop, schedule, recipe, and step-provider types for `ojas-train`.
pub mod prelude {
    pub use crate::dp::{
        DataParallelCoordinator, DpConfig, DpError, DpStepOutput, GradientReducer, HostAllReduce,
    };
    pub use crate::dpo::{
        dpo_eval_pair, dpo_logits_loss_on_tape, dpo_margin_loss_on_tape, log_sigmoid_f64,
        sigmoid_f64, softplus_f64, DpoConfig, DpoError, DpoPairEval, DpoStepMetrics, DpoTrainer,
    };
    pub use crate::metrics::{
        confusion_matrix, f1_score, mcc, optimize_threshold, pr_auc, pr_curve, precision, recall,
        roc_auc, roc_curve, threshold_sweep, youden_j, ConfusionMatrix, CostMatrix, MetricsError,
        PrPoint, RocPoint, ThresholdObjective, ThresholdOptimization, ThresholdSweepPoint,
    };
    pub use crate::recipe::{optim_group, EntryHyper, OptimGroup, OptimizerRecipe};
    pub use crate::run_control::{Clock, MonotonicClock, WallClockCap};
    pub use crate::schedule::{
        scaled_lr, Decay, DecayJson, LrSchedule, LrScheduleJson, PlateauMode, ReduceOnPlateau,
        ReduceOnPlateauConfig, ScheduleError, ThresholdMode,
    };
    pub use crate::sha256;
    pub use crate::step::{
        AdapterMode, BankMode, ForwardScore, ParamSpec, SequenceJob, StepError, StepProvider,
        StorageDtype,
    };
    pub use crate::trainer::{
        CheckpointPolicy, EpochSource, EtaRule, Hooks, NonFinitePolicy, Objective, Progress,
        ResumeState, StepRecord, TableRule, Termination, TrainConfig, TrainError, TrainResult,
        TrainState, Trainer,
    };
    pub use ojas_core::AdamWConfig;
}
