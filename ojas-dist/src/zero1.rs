//! ZeRO Stage 1 (`Zero1Optimizer`): optimizer state sharding across ranks over
//! any [`CollectiveBackend`] and [`BackendModule`].
//!
//! Each rank owns a `1 / world_size` contiguous shard of the flattened
//! optimizer state (moments / momentum buffers). On every step:
//! 1. Gradients are flattened (zero-padded to a multiple of `world_size`) and
//!    averaged across ranks via `reduce_scatter(ReduceOp::Mean)` so each rank
//!    receives only its owned gradient shard.
//! 2. Each rank runs the backend optimizer step (`adamw_step`, `adam_step`, or
//!    `sgd_step`) solely on its local parameter & optimizer state shard.
//! 3. Updated parameter shards are synchronized across all ranks via
//!    `all_gather` and written back into the model's parameter tensors.

use std::sync::Arc;

use ojas_core::{
    AdamConfig, AdamWConfig, BackendModule, Budget, DType, OjasError, SgdConfig, Tensor,
};

use crate::collective::{read_finite_f32, tensor_numel, write_f32, CollectiveBackend, ReduceOp};

/// Optimizer update rule used by [`Zero1Optimizer`].
#[derive(Debug, Clone, Copy)]
pub enum Zero1Rule {
    /// Decoupled weight-decay AdamW (`BackendModule::adamw_step`).
    AdamW(AdamWConfig),
    /// Standard coupled-L2 Adam (`BackendModule::adam_step`).
    Adam(AdamConfig),
    /// SGD with optional momentum (`BackendModule::sgd_step`).
    Sgd(SgdConfig),
}

enum ShardState {
    AdamW {
        cfg: AdamWConfig,
        m1: Tensor,
        m2: Tensor,
    },
    Adam {
        cfg: AdamConfig,
        m1: Tensor,
        m2: Tensor,
    },
    Sgd {
        cfg: SgdConfig,
        momentum: Option<Tensor>,
    },
}

/// ZeRO-1 optimizer that partitions optimizer states across `world_size` ranks.
pub struct Zero1Optimizer<C: CollectiveBackend> {
    comm: Arc<C>,
    param_numels: Vec<usize>,
    total_numel: usize,
    padded_numel: usize,
    shard_len: usize,
    step: u64,
    state: ShardState,
}

impl<C: CollectiveBackend> Zero1Optimizer<C> {
    /// Construct a ZeRO-1 optimizer sharded across `comm.world_size()` ranks
    /// for the given `params`. Only `1 / world_size` of the optimizer state is
    /// allocated on each rank.
    pub fn new(
        comm: Arc<C>,
        params: &[Tensor],
        rule: Zero1Rule,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        const OP: &str = "zero1_new";
        if params.is_empty() {
            return Err(OjasError::Shape {
                op: OP,
                detail: "zero1 requires at least one parameter tensor".to_string(),
            });
        }
        let mut param_numels = Vec::with_capacity(params.len());
        let mut total_numel: usize = 0;
        for p in params {
            if p.dtype() != DType::F32 {
                return Err(OjasError::Dtype {
                    op: OP,
                    expected: DType::F32,
                    got: p.dtype(),
                });
            }
            let n = tensor_numel(p);
            param_numels.push(n);
            total_numel = total_numel
                .checked_add(n)
                .ok_or_else(|| OjasError::OutOfRange {
                    op: OP,
                    detail: "total parameter count overflows usize".to_string(),
                })?;
        }
        let world_size = comm.world_size();
        let shard_len = total_numel.div_ceil(world_size).max(1);
        let padded_numel =
            shard_len
                .checked_mul(world_size)
                .ok_or_else(|| OjasError::OutOfRange {
                    op: OP,
                    detail: "padded parameter count overflows usize".to_string(),
                })?;

        let state = match rule {
            Zero1Rule::AdamW(cfg) => ShardState::AdamW {
                cfg,
                m1: Tensor::zeros(&[shard_len], DType::F32, budget)?,
                m2: Tensor::zeros(&[shard_len], DType::F32, budget)?,
            },
            Zero1Rule::Adam(cfg) => ShardState::Adam {
                cfg,
                m1: Tensor::zeros(&[shard_len], DType::F32, budget)?,
                m2: Tensor::zeros(&[shard_len], DType::F32, budget)?,
            },
            Zero1Rule::Sgd(cfg) => {
                let momentum = if cfg.momentum > 0.0 {
                    Some(Tensor::zeros(&[shard_len], DType::F32, budget)?)
                } else {
                    None
                };
                ShardState::Sgd { cfg, momentum }
            }
        };

        Ok(Self {
            comm,
            param_numels,
            total_numel,
            padded_numel,
            shard_len,
            step: 0,
            state,
        })
    }

    /// Number of parameter elements owned by this rank's optimizer shard.
    pub fn shard_len(&self) -> usize {
        self.shard_len
    }

    /// Total number of unpadded parameter elements across all registered tensors.
    pub fn total_numel(&self) -> usize {
        self.total_numel
    }

    /// Completed optimizer step count.
    pub fn step_count(&self) -> u64 {
        self.step
    }

    /// Bytes of optimizer state held locally on this rank (`~1 / world_size` of
    /// an unsharded optimizer).
    pub fn local_state_bytes(&self) -> usize {
        match &self.state {
            ShardState::AdamW { .. } | ShardState::Adam { .. } => self.shard_len * 4 * 2,
            ShardState::Sgd { momentum, .. } => {
                if momentum.is_some() {
                    self.shard_len * 4
                } else {
                    0
                }
            }
        }
    }

    /// Perform one distributed ZeRO-1 optimizer step:
    /// `reduce_scatter(Mean)` gradients -> local shard optimizer step ->
    /// `all_gather` updated parameters.
    ///
    /// If any rank supplies a non-finite gradient or parameter, all ranks
    /// return `Err(OjasError::NonFinite { .. })` without mutating `params` or
    /// local optimizer state.
    pub fn step<B: BackendModule>(
        &mut self,
        backend: &B,
        params: &mut [Tensor],
        grads: &[Tensor],
        lr_override: Option<f64>,
        budget: &Budget,
    ) -> Result<(), OjasError> {
        const OP: &str = "zero1_step";
        if params.len() != self.param_numels.len() || grads.len() != self.param_numels.len() {
            return Err(OjasError::Shape {
                op: OP,
                detail: "params/grads length does not match registered count".to_string(),
            });
        }
        for (i, (p, g)) in params.iter().zip(grads.iter()).enumerate() {
            if tensor_numel(p) != self.param_numels[i] || tensor_numel(g) != self.param_numels[i] {
                return Err(OjasError::Shape {
                    op: OP,
                    detail: format!("param/grad {i} len mismatch"),
                });
            }
        }

        // Flatten params and grads (padding tail to `padded_numel`).
        let mut flat_params = Vec::with_capacity(self.padded_numel);
        let mut flat_grads = Vec::with_capacity(self.padded_numel);
        let mut local_nonfinite = false;

        for p in params.iter() {
            match read_finite_f32(OP, p) {
                Ok(v) => flat_params.extend_from_slice(&v),
                Err(OjasError::NonFinite { .. }) => {
                    local_nonfinite = true;
                    break;
                }
                Err(e) => return Err(e),
            }
        }
        for g in grads.iter() {
            match read_finite_f32(OP, g) {
                Ok(v) => flat_grads.extend_from_slice(&v),
                Err(OjasError::NonFinite { .. }) => {
                    local_nonfinite = true;
                    break;
                }
                Err(e) => return Err(e),
            }
        }

        if local_nonfinite {
            flat_grads.clear();
            flat_grads.resize(self.padded_numel, f32::NAN);
        } else {
            flat_params.resize(self.padded_numel, 0.0);
            flat_grads.resize(self.padded_numel, 0.0);
        }

        let flat_grad_tensor = Tensor::from_f32(&flat_grads, &[self.padded_numel], budget)?;
        let mut local_grad_shard = Tensor::zeros(&[self.shard_len], DType::F32, budget)?;

        // 1. Reduce-scatter averaged gradients so each rank gets its shard.
        self.comm
            .reduce_scatter(&flat_grad_tensor, &mut local_grad_shard, ReduceOp::Mean)?;

        // 2. Step only this rank's parameter shard + local optimizer state.
        let shard_start = self.comm.rank() * self.shard_len;
        let shard_end = shard_start + self.shard_len;
        let mut local_param_shard = Tensor::from_f32(
            &flat_params[shard_start..shard_end],
            &[self.shard_len],
            budget,
        )?;

        let step_num = self.step;
        match &mut self.state {
            ShardState::AdamW { cfg, m1, m2 } => {
                let mut c = *cfg;
                if let Some(lr) = lr_override {
                    c.lr = lr;
                }
                backend.adamw_step(
                    &mut local_param_shard,
                    &local_grad_shard,
                    m1,
                    m2,
                    step_num,
                    c,
                )?;
            }
            ShardState::Adam { cfg, m1, m2 } => {
                let mut c = *cfg;
                if let Some(lr) = lr_override {
                    c.lr = lr;
                }
                backend.adam_step(
                    &mut local_param_shard,
                    &local_grad_shard,
                    m1,
                    m2,
                    step_num,
                    c,
                )?;
            }
            ShardState::Sgd { cfg, momentum } => {
                let mut c = *cfg;
                if let Some(lr) = lr_override {
                    c.lr = lr;
                }
                c.first_step = step_num == 0;
                backend.sgd_step(
                    &mut local_param_shard,
                    &local_grad_shard,
                    momentum.as_mut(),
                    c,
                )?;
            }
        }

        // 3. All-gather updated parameter shards across all ranks.
        let mut gathered_params = Tensor::zeros(&[self.padded_numel], DType::F32, budget)?;
        self.comm
            .all_gather(&local_param_shard, &mut gathered_params)?;

        // 4. Write gathered parameters back into each parameter tensor.
        let gathered = gathered_params.to_f32_vec()?;
        let mut offset = 0usize;
        for (p, &n) in params.iter_mut().zip(&self.param_numels) {
            write_f32(OP, p, &gathered[offset..offset + n])?;
            offset += n;
        }
        self.step += 1;
        Ok(())
    }
}
