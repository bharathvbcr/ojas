//! Collective communication trait extension for distributed training.
//!
//! [`BackendCollective`] defines device-resident `all_reduce`,
//! `reduce_scatter`, `all_gather`, and `broadcast` primitives implemented by
//! deterministic CPU collectives (`ojas-dist`), NCCL (`ojas-cuda`), and RCCL
//! (`ojas-hip`). Backends without compiled collective runtimes fail closed with
//! [`OjasError::Unsupported`] rather than silently falling back to single-rank
//! or host execution.

use crate::error::OjasError;
use crate::tensor::Tensor;

/// Reduction operation applied by [`BackendCollective::all_reduce`] and
/// [`BackendCollective::reduce_scatter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    /// Element-wise sum across all ranks (in fixed rank order under `Exact`).
    Sum,
    /// Element-wise arithmetic mean across all ranks (`Sum / world_size`).
    Mean,
    /// Element-wise maximum across all ranks.
    Max,
    /// Element-wise minimum across all ranks.
    Min,
}

/// Device-resident collective communication primitives for multi-rank
/// distributed training (DDP and FSDP).
pub trait BackendCollective: Send + Sync {
    /// Zero-based rank of this participant in `0..self.world_size()`.
    fn rank(&self) -> usize;

    /// Total number of ranks in this collective group (`>= 1`).
    fn world_size(&self) -> usize;

    /// Reduce `tensor` across all ranks using `op` and write the result back
    /// into `tensor` on every rank.
    fn all_reduce(&self, tensor: &mut Tensor, op: ReduceOp) -> Result<(), OjasError>;

    /// Reduce `input` across all ranks using `op` and scatter equal-sized
    /// contiguous shards along the flat element dimension so each rank receives
    /// its `1 / world_size` slice.
    ///
    /// `input.num_elements()` must be divisible by `self.world_size()`.
    fn reduce_scatter(&self, input: &Tensor, op: ReduceOp) -> Result<Tensor, OjasError>;

    /// Gather equal-sized `shard` tensors from all ranks in rank order
    /// `0..world_size` into a single 1D contiguous tensor of length
    /// `shard.num_elements() * world_size`.
    fn all_gather(&self, shard: &Tensor) -> Result<Tensor, OjasError>;

    /// Broadcast `tensor` from `root` (`0..world_size`) to all ranks,
    /// overwriting `tensor` on non-root ranks.
    fn broadcast(&self, tensor: &mut Tensor, root: usize) -> Result<(), OjasError>;
}
