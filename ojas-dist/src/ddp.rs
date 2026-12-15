//! Distributed Data Parallel (`DDP`) wrapper over any [`Backend`] and
//! [`BackendCollective`].

use ojas_core::{Backend, BackendCollective, OjasError, ReduceOp, Tensor};
use ojas_nn::{Optimizer, Parameter};

/// Replicates model parameters across all ranks (broadcasting from rank 0 on
/// construction) and synchronizes gradients with `ReduceOp::Mean` before each
/// optimizer step.
pub struct DistributedDataParallel<B: Backend, C: BackendCollective> {
    backend: B,
    collective: C,
    params: Vec<Parameter>,
}

impl<B: Backend, C: BackendCollective> DistributedDataParallel<B, C> {
    /// Wrap `params` for DDP and broadcast every parameter from rank 0 so all
    /// ranks begin with bit-identical weights.
    pub fn new(backend: B, collective: C, params: Vec<Parameter>) -> Result<Self, OjasError> {
        for p in &params {
            p.with_tensor_mut(|t| collective.broadcast(t, 0))?;
        }
        Ok(Self {
            backend,
            collective,
            params,
        })
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn collective(&self) -> &C {
        &self.collective
    }

    pub fn params(&self) -> &[Parameter] {
        &self.params
    }

    /// Average every present gradient tensor across all ranks in place using
    /// [`ReduceOp::Mean`].
    pub fn sync_grads(&self, grads: &mut [Option<Tensor>]) -> Result<(), OjasError> {
        const OP: &str = "DistributedDataParallel::sync_grads";
        if grads.len() != self.params.len() {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "expected {} gradients, got {}",
                    self.params.len(),
                    grads.len()
                ),
            });
        }
        for g in grads.iter_mut().flatten() {
            self.collective.all_reduce(g, ReduceOp::Mean)?;
        }
        Ok(())
    }

    /// Synchronize gradients across all ranks and apply one optimizer step.
    pub fn step<O: Optimizer<B>>(
        &self,
        optimizer: &mut O,
        grads: &mut [Option<Tensor>],
    ) -> Result<(), OjasError> {
        self.sync_grads(grads)?;
        optimizer.step_with_grads(&self.backend, grads)
    }
}
