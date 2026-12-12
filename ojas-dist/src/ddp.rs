//! Distributed Data Parallel (DDP) gradient bucketing over any
//! [`CollectiveBackend`].

use std::sync::Arc;

use ojas_core::{Budget, OjasError, Tensor};

use crate::collective::{read_finite_f32, tensor_numel, write_f32, CollectiveBackend, ReduceOp};

/// Configuration for [`DistributedDataParallel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DdpConfig {
    /// Maximum size of each contiguous gradient bucket in bytes (default: 25 MiB).
    pub bucket_cap_bytes: usize,
    /// Reduction applied across ranks when synchronizing gradients (default: `ReduceOp::Mean`).
    pub reduce_op: ReduceOp,
}

impl Default for DdpConfig {
    fn default() -> Self {
        Self {
            bucket_cap_bytes: 25 * 1024 * 1024,
            reduce_op: ReduceOp::Mean,
        }
    }
}

/// Distributed Data Parallel wrapper that broadcasts initial parameters and
/// synchronizes gradients in contiguous buckets across all ranks.
pub struct DistributedDataParallel<C: CollectiveBackend> {
    comm: Arc<C>,
    config: DdpConfig,
}

impl<C: CollectiveBackend> DistributedDataParallel<C> {
    /// Construct a new DDP coordinator over `comm`.
    pub fn new(comm: Arc<C>, config: DdpConfig) -> Result<Self, OjasError> {
        const OP: &str = "ddp_new";
        if config.bucket_cap_bytes == 0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "bucket_cap_bytes must be greater than zero".to_string(),
            });
        }
        Ok(Self { comm, config })
    }

    /// Underlying collective communicator.
    pub fn comm(&self) -> &C {
        &self.comm
    }

    /// Current DDP configuration.
    pub fn config(&self) -> DdpConfig {
        self.config
    }

    /// Partition parameter indices into contiguous buckets in reverse parameter
    /// order (matching backward-pass readiness order), capping each bucket at
    /// `bucket_cap_bytes` (a single tensor larger than the cap gets its own
    /// bucket).
    pub fn plan_buckets(param_numels: &[usize], bucket_cap_bytes: usize) -> Vec<Vec<usize>> {
        let cap_elems = (bucket_cap_bytes / 4).max(1);
        let mut buckets: Vec<Vec<usize>> = Vec::new();
        let mut current: Vec<usize> = Vec::new();
        let mut current_elems: usize = 0;

        for idx in (0..param_numels.len()).rev() {
            let n = param_numels[idx];
            if !current.is_empty() && current_elems.saturating_add(n) > cap_elems {
                buckets.push(std::mem::take(&mut current));
                current_elems = 0;
            }
            current.push(idx);
            current_elems = current_elems.saturating_add(n);
            if current_elems >= cap_elems {
                buckets.push(std::mem::take(&mut current));
                current_elems = 0;
            }
        }
        if !current.is_empty() {
            buckets.push(current);
        }
        buckets
    }

    /// Broadcast all model parameters from `root` so every rank begins from
    /// identical weights.
    pub fn broadcast_parameters(
        &self,
        params: &mut [Tensor],
        root: usize,
    ) -> Result<(), OjasError> {
        for p in params {
            self.comm.broadcast(p, root)?;
        }
        Ok(())
    }

    /// Synchronize gradients across all ranks using contiguous buckets.
    ///
    /// Transactional with respect to non-finite values: if any gradient on any
    /// rank is non-finite (or overflows during reduction), this returns
    /// `Err(OjasError::NonFinite { .. })` and leaves every gradient tensor in
    /// `grads` untouched.
    pub fn sync_gradients(&self, grads: &mut [Tensor], budget: &Budget) -> Result<(), OjasError> {
        const OP: &str = "ddp_sync_gradients";
        if grads.is_empty() {
            return Ok(());
        }

        // Read & validate all local gradients first. Even if a local gradient
        // is non-finite, we still participate in the first bucket collective
        // with a non-finite tensor so peers receive the error rather than
        // hanging, OR if world_size == 1 we return immediately.
        let numels: Vec<usize> = grads.iter().map(tensor_numel).collect();
        let buckets = Self::plan_buckets(&numels, self.config.bucket_cap_bytes);

        let mut reduced_buckets: Vec<(Vec<usize>, Vec<f32>)> = Vec::with_capacity(buckets.len());
        let mut first_err: Option<OjasError> = None;

        for bucket in buckets {
            let total_elems: usize = bucket.iter().map(|&i| numels[i]).sum();
            let mut flat = Vec::with_capacity(total_elems);
            let mut local_nonfinite = false;
            for &idx in &bucket {
                match read_finite_f32(OP, &grads[idx]) {
                    Ok(vals) => flat.extend_from_slice(&vals),
                    Err(OjasError::NonFinite { .. }) => {
                        local_nonfinite = true;
                        // Fill with NaN so the collective propagates NonFinite to all ranks.
                        flat.resize(total_elems, f32::NAN);
                        break;
                    }
                    Err(e) => {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                        flat.resize(total_elems, f32::NAN);
                        break;
                    }
                }
            }
            if local_nonfinite && first_err.is_none() {
                first_err = Some(OjasError::NonFinite { op: OP });
            }
            let mut flat_tensor = Tensor::from_f32(&flat, &[total_elems], budget)?;
            match self
                .comm
                .all_reduce(&mut flat_tensor, self.config.reduce_op)
            {
                Ok(()) => {
                    let out_vals = flat_tensor.to_f32_vec()?;
                    reduced_buckets.push((bucket, out_vals));
                }
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }

        if let Some(err) = first_err {
            return Err(err);
        }

        // Commit reduced values only after all buckets succeeded cleanly.
        for (bucket, vals) in reduced_buckets {
            let mut offset = 0usize;
            for idx in bucket {
                let n = numels[idx];
                write_f32(OP, &mut grads[idx], &vals[offset..offset + n])?;
                offset += n;
            }
        }
        Ok(())
    }
}
