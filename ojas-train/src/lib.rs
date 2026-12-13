//! Training loop, schedules and recipes over ojas.
//!
//! **Semantic modules:**
//! - [`step_loop`]: `StepProvider` training loop, checkpointing, and resume state
//!   ([`StepLoopConfig`], `train`, `Hooks`, `ResumeState`).
//! - [`schedule`]: backend-neutral learning-rate schedules
//!   ([`MultiplierLrSchedule`], [`CosineSchedule`], [`WsdSchedule`],
//!   [`AbsoluteLrSchedule`], [`scaled_lr`]) and hybrid optimizer parameter
//!   grouping ([`OptimGroup`], [`optim_group`]).
//! - [`recipe`]: per-parameter optimizer recipe tables (`OptimizerRecipe`).
//! - [`step`]: `StepProvider` contract re-exported from `ojas-core`.
//! - [`lm`], [`run_control`], [`adamw`], [`mock`], [`pyjson`]: next-token
//!   objective, wall-clock/loss logging, host AdamW, toy provider, and
//!   canonical Python JSON formatting.
//! - [`sha256`]: re-exported from `ojas_io::sha256` for artifact and checkpoint
//!   digests.
//!
//! This crate depends on `ojas-core` and `ojas-io` only. It does not depend on
//! `ojas-qwen35` or tessl, and it builds on every platform.
//!
//! # Example
//!
//! ```
//! use ojas_train::schedule::AbsoluteLrSchedule;
//!
//! let schedule = AbsoluteLrSchedule::new(1e-3, 100, 10, 1e-4)?;
//! let lr_start = schedule.lr_at(0)?;
//! let lr_peak = schedule.lr_at(10)?;
//! let lr_end = schedule.lr_at(99)?;
//! assert!(lr_start < lr_peak);
//! assert!((lr_peak - 1e-3).abs() < 1e-12);
//! assert!(lr_end >= 1e-4 && lr_end < lr_peak);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![forbid(unsafe_code)]

#[path = "lappi/mod.rs"]
mod internal;
mod multiplier_schedule;
mod optim_group;

/// `StepProvider` training loop, checkpoint policy, hooks, and resume state.
pub mod step_loop {
    /// Unambiguous alias for the `StepProvider` training loop configuration.
    pub use crate::internal::trainer::TrainConfig as StepLoopConfig;
    pub use crate::internal::trainer::*;
}

/// Backend-neutral learning-rate schedules and hybrid optimizer grouping helpers.
pub mod schedule {
    pub use crate::internal::schedule::{
        Decay, LrSchedule as AbsoluteLrSchedule, MAX_LOSS_POINTS, ScheduleError,
    };
    pub use crate::multiplier_schedule::{
        COSINE_FLOOR_FRAC, CosineSchedule, MultiplierLrSchedule, WSD_DECAY_FRAC, WsdSchedule,
        scaled_lr,
    };
    pub use crate::optim_group::{
        ADAM_HYBRID_WEIGHT_DECAY, MUON_MOMENTUM, MUON_WEIGHT_DECAY, OptimGroup, optim_group,
    };
}

pub use crate::internal::{adamw, lm, mock, pyjson, recipe, run_control, step};

pub use crate::multiplier_schedule::{
    COSINE_FLOOR_FRAC, CosineSchedule, MultiplierLrSchedule, WSD_DECAY_FRAC, WsdSchedule, scaled_lr,
};
pub use crate::optim_group::{
    ADAM_HYBRID_WEIGHT_DECAY, MUON_MOMENTUM, MUON_WEIGHT_DECAY, OptimGroup, optim_group,
};
pub use crate::schedule::AbsoluteLrSchedule;
pub use crate::step_loop::StepLoopConfig;
pub use ojas_io::sha256;

/// Deprecated compatibility module for callers migrating from `ojas_train::lappi`.
#[deprecated(
    note = "use top-level modules (`step_loop`, `schedule`, `recipe`, `step`, `lm`, `run_control`, `adamw`, `mock`, `pyjson`) instead"
)]
pub mod lappi {
    pub use crate::internal::{
        adamw, lm, mock, pyjson, recipe, run_control, schedule, step, trainer,
    };
}

/// Curated user-facing training loop, schedule, recipe, and step-provider types for `ojas-train`.
pub mod prelude {
    pub use crate::internal::recipe::{EntryHyper, OptimizerRecipe};
    pub use crate::internal::schedule::{Decay, LrSchedule, ScheduleError};
    pub use crate::internal::step::{
        AdamWHyper, BankMode, ParamSpec, SequenceJob, StepError, StepProvider, StorageDtype,
    };
    pub use crate::internal::trainer::{
        CheckpointPolicy, EtaRule, Hooks, Objective, Progress, ResumeState, StepRecord,
        Termination, TrainConfig, TrainError, TrainResult, train,
    };
    pub use crate::multiplier_schedule::{
        CosineSchedule, MultiplierLrSchedule, WsdSchedule, scaled_lr,
    };
    pub use crate::optim_group::{OptimGroup, optim_group};
    pub use crate::schedule::AbsoluteLrSchedule;
    pub use crate::sha256;
    pub use crate::step_loop::StepLoopConfig;
}
