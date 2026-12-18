//! Training loop, schedules and recipes over ojas.
//!
//! **Here now:** [`sha256`], re-exported from `ojas_io::sha256` (its home, so
//! the checkpoint loader can hash a base file): a hand-rolled FIPS 180-4
//! SHA-256, streaming and one-shot, for artifact and checkpoint digests. ojas
//! has no `sha2` dependency, so this is the one implementation in the
//! workspace.
//!
//! **Moved in (phase A):** Lappi's `qd-train` modules `step`, `trainer`,
//! `schedule`, `recipe`, `adamw`, `mock`, `run_control` and `pyjson`, imported
//! with their history under [`lappi`]. JSON goes through `ojas_io::json` and
//! digests through `ojas_io::sha256`.
//!
//! This crate depends on `ojas-core` and `ojas-io` only. It does not depend on
//! `ojas-qwen35` or tessl, and it builds on every platform.
//!
//! # Example
//!
//! ```
//! use ojas_train::lappi::schedule::LrSchedule;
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

pub mod dp;
pub mod dpo;
pub mod lappi;
pub mod metrics;

pub use metrics::{
    confusion_matrix, f1_score, mcc, optimize_threshold, pr_auc, pr_curve, precision, recall,
    roc_auc, roc_curve, threshold_sweep, youden_j, ConfusionMatrix, CostMatrix, MetricsError,
    PrPoint, RocPoint, ThresholdObjective, ThresholdOptimization, ThresholdSweepPoint,
};
pub use ojas_io::sha256;

/// Curated user-facing training loop, schedule, recipe, and step-provider types for `ojas-train`.
pub mod prelude {
    pub use crate::dp::{
        DataParallelCoordinator, DpConfig, DpError, DpStepOutput, GradientReducer, HostAllReduce,
    };
    pub use crate::dpo::{
        dpo_eval_pair, sigmoid_f64, softplus_f64, train_dpo, DpoConfig, DpoError, DpoObjective,
        DpoPairEval, DpoPairInput, DpoStepMetrics, DpoTrainer, TapeDpoConfig, TapeDpoStepMetrics,
    };
    pub use crate::lappi::recipe::{EntryHyper, OptimizerRecipe};
    pub use crate::lappi::schedule::{
        Decay, DecayJson, LrSchedule, LrScheduleJson, PlateauMode, ReduceOnPlateau,
        ReduceOnPlateauConfig, ScheduleError, ThresholdMode,
    };
    pub use crate::lappi::step::{
        AdapterMode, BankMode, ParamSpec, SequenceJob, StepError, StepProvider, StorageDtype,
    };
    pub use crate::lappi::trainer::{
        train, CheckpointPolicy, EtaRule, Hooks, LappiTrainConfig, Objective, Progress,
        ResumeState, StepRecord, Termination, TrainError, TrainResult,
    };
    pub use crate::metrics::{
        confusion_matrix, f1_score, mcc, optimize_threshold, pr_auc, pr_curve, precision, recall,
        roc_auc, roc_curve, threshold_sweep, youden_j, ConfusionMatrix, CostMatrix, MetricsError,
        PrPoint, RocPoint, ThresholdObjective, ThresholdOptimization, ThresholdSweepPoint,
    };
    pub use crate::sha256;
    pub use ojas_core::AdamWConfig;
}
