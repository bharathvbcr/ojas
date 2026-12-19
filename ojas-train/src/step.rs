//! The step-provider contract, re-exported from [`ojas_core::step`].
//!
//! The contract has one definition, in `ojas-core`, so a backend crate can implement it without
//! depending on this trainer. This module re-exports the contract under `ojas_train::step`.
//! Read the contract itself, and its eight rules, in `ojas-core/src/step.rs`.

pub use ojas_core::step::{
    accumulate_rows, check_batch, check_batch_request, check_per_entry, refuse_lr_scale,
    AdamWConfig, AdapterMode, BankMode, BatchStepProvider, CheckpointContext, ForwardScore,
    HiddenGrad, PackedSequenceJob, ParamSpec, PreferencePairJob, PreferencePairReport, RowBatch,
    RowTargets, SequenceJob, SequenceProviderAdapter, StepError, StepProvider, StorageDtype,
};
