//! Training loop, schedules, optimizer, and Tape model adapter over ojas.
//!
//! - [`adapter`]: [`ParamRegistry`], [`ModelStep`], and [`TapeModelAdapter`]
//!   for training arbitrary custom models over generic tensor batches with
//!   automatic gradient accumulation, [`ojas_autograd::Tape::clear`], device
//!   AdamW, and safetensors checkpointing.
//! - [`optim`]: reusable device-resident all-or-nothing [`optim::DeviceAdamW`].
//! - [`lappi`]: Lappi's `qd-train` modules (`step`, `trainer`, `schedule`,
//!   `recipe`, `adamw`, `mock`, `run_control`, `pyjson`), with generalized
//!   [`train`] / [`train_epochs`] entry points alongside the legacy
//!   [`lappi::trainer::train`] sequence loop.
//! - [`sha256`]: re-exported from `ojas_io::sha256`.
//!
//! This crate does not depend on `ojas-qwen35` or `tessl`, and builds on every
//! platform.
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

pub mod adapter;
pub mod dp;
pub mod lappi;
pub mod optim;

pub use adapter::{ModelStep, ParamRegistry, TapeModelAdapter};
pub use lappi::trainer::{
    parameters_digest_batch as parameters_digest, train_batches as train,
    train_batches_epochs as train_epochs,
};
pub use ojas_io::sha256;

/// Curated user-facing training loop, schedule, recipe, and step-provider types for `ojas-train`.
pub mod prelude {
    pub use crate::dp::{
        DataParallelCoordinator, DpConfig, DpError, DpStepOutput, GradientReducer, HostAllReduce,
    };
    pub use crate::lappi::recipe::{EntryHyper, OptimizerRecipe};
    pub use crate::lappi::schedule::{
        Decay, LrSchedule, PlateauMode, ReduceOnPlateau, ReduceOnPlateauConfig, ScheduleError,
        ThresholdMode,
    };
    pub use crate::lappi::step::{
        AdamWHyper, BankMode, ParamSpec, SequenceJob, StepError, StepProvider, StorageDtype,
    };
    pub use crate::lappi::trainer::{
        train, CheckpointPolicy, EtaRule, Hooks, Objective, Progress, ResumeState, StepRecord,
        Termination, TrainConfig, TrainError, TrainResult,
    };
    pub use crate::sha256;
}
