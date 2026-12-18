//! Distributed training primitives for `ojas`:
//!
//! - [`CpuCollectiveGroup`] / [`CpuCollective`]: deterministic in-process
//!   multi-rank [`ojas_core::BackendCollective`] with bounded wait timeouts,
//!   fixed-rank-order `f64` reductions, and [`ojas_core::Budget`]-tracked buffers.
//! - [`DistributedDataParallel`]: data-parallel parameter broadcast and
//!   `ReduceOp::Mean` gradient synchronization.
//! - [`FullyShardedDataParallel`]: ZeRO-3 / FSDP parameter and optimizer state
//!   sharding (`1 / world_size` per rank), `Budget`-tracked `all_gather`
//!   buffers freed on drop, `reduce_scatter` gradient synchronization, and
//!   full-model rank-0 checkpoint consolidation.

#![forbid(unsafe_code)]

pub mod collective;
pub mod ddp;
pub mod fsdp;

pub use collective::{CpuCollective, CpuCollectiveGroup};
pub use ddp::DistributedDataParallel;
pub use fsdp::{FullyShardedDataParallel, ShardedParamInfo};
