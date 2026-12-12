//! Collective communication primitives and distributed training wrappers for
//! `ojas`.
//!
//! # Modules
//!
//! - [`collective`]: the [`CollectiveBackend`] trait and [`ReduceOp`] enum.
//! - [`tcp`]: deterministic TCP/Gloo-compatible collective backend using only
//!   `std::net` (zero external dependencies, `#![forbid(unsafe_code)]`).
//! - [`ddp`]: [`DistributedDataParallel`] gradient bucketing over any
//!   [`CollectiveBackend`].
//! - [`zero1`]: [`Zero1Optimizer`] optimizer state sharding over any
//!   [`CollectiveBackend`] and [`ojas_core::BackendModule`].
//! - `nccl` (feature `nccl`): runtime dynamic FFI bindings to NVIDIA NCCL.
//! - `rccl` (feature `rccl`): runtime dynamic FFI bindings to AMD RCCL.

#![cfg_attr(not(any(feature = "nccl", feature = "rccl")), forbid(unsafe_code))]

pub mod collective;
pub mod ddp;
#[cfg(feature = "nccl")]
pub mod nccl;
#[cfg(feature = "rccl")]
pub mod rccl;
pub mod tcp;
pub mod zero1;

pub use collective::{CollectiveBackend, ReduceOp};
pub use ddp::{DdpConfig, DistributedDataParallel};
#[cfg(feature = "nccl")]
pub use nccl::NcclCollective;
#[cfg(feature = "rccl")]
pub use rccl::RcclCollective;
pub use tcp::TcpCollective;
pub use zero1::{Zero1Optimizer, Zero1Rule};
