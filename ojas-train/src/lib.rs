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

#![forbid(unsafe_code)]

pub mod adapter;
pub mod lappi;
pub mod optim;

pub use adapter::{ModelStep, ParamRegistry, TapeModelAdapter};
pub use lappi::trainer::{
    parameters_digest_batch as parameters_digest, train_batches as train,
    train_batches_epochs as train_epochs,
};
pub use ojas_io::sha256;
