//! Training loop, schedules, optimizer recipes, and Tape model adapter over ojas.
//!
//! All sequence training workloads, from GPT pre-training (`GptStepProvider` in `ojas-model`)
//! to Qwen3.5 LoRA fine-tuning, run through one loop: [`trainer::Trainer`] owns a
//! [`step::StepProvider`] and its [`trainer::TrainConfig`], and the borrowing free functions
//! ([`trainer::train`], [`trainer::train_epochs`] and their `_with_table` forms) drive the same
//! loop over a provider the caller keeps.
//!
//! - [`adapter`]: [`ParamRegistry`], [`ModelStep`], and [`TapeModelAdapter`]
//!   for training arbitrary custom models over generic tensor batches with
//!   automatic gradient accumulation, [`ojas_autograd::Tape::clear`], device
//!   AdamW, and safetensors checkpointing; [`train`] / [`train_epochs`] run it through the
//!   same loop as the sequence trainer.
//! - [`optim`]: reusable device-resident all-or-nothing [`optim::DeviceAdamW`].
//! - [`step`], [`trainer`], [`schedule`], [`recipe`], [`adamw`], [`mock`], [`run_control`],
//!   [`pyjson`], [`lm`]: the training modules that came from Lappi's `qd-train`.
//! - [`lappi`]: the same modules under their earlier `ojas_train::lappi::*` paths.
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

/// The training modules under the paths they had before they moved to the crate root
/// (`ojas_train::lappi::trainer` is [`trainer`], and so on). Lappi's `qd-train` and older
/// callers import through here; each name is the one module, not a copy.
pub mod lappi {
    pub use crate::{adamw, lm, mock, pyjson, recipe, run_control, schedule, step, trainer};
}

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
        train, CheckpointPolicy, EpochSource, EtaRule, Hooks, LappiTrainConfig, NonFinitePolicy,
        Objective, Progress, ResumeState, StepRecord, TableRule, Termination, TrainConfig,
        TrainError, TrainResult, TrainState, Trainer,
    };
    pub use ojas_core::AdamWConfig;
}
