//! Fully Sharded Data Parallel (`FSDP` / ZeRO-3) over any [`Backend`] and
//! [`BackendCollective`].
//!
//! Parameters and AdamW optimizer states (`moment1`, `moment2`) are sharded
//! evenly across `world_size` ranks (`1 / world_size` resident memory per rank).
//! Full parameters are reconstructed on demand via `Budget`-tracked `all_gather`
//! buffers that are immediately released on drop; gradients are synchronized and
//! sharded via `reduce_scatter(ReduceOp::Mean)` before each rank steps its own
//! local parameter and moment shards.

use ojas_core::{
    AdamWConfig, Backend, BackendCollective, Budget, CheckpointV1, DType, DataCursor, NamedBlob,
    OjasError, OptimizerCheckpoint, ReduceOp, Tensor,
};

/// Metadata describing one sharded parameter inside [`FullyShardedDataParallel`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardedParamInfo {
    pub name: String,
    pub full_shape: Vec<usize>,
    pub full_numel: usize,
    pub padded_numel: usize,
    pub shard_len: usize,
}

struct ShardedParam {
    info: ShardedParamInfo,
    shard: Tensor,
    moment1: Tensor,
    moment2: Tensor,
}

/// FSDP (ZeRO-3) parameter and optimizer-state shard manager.
pub struct FullyShardedDataParallel<B: Backend, C: BackendCollective> {
    backend: B,
    collective: C,
    budget: Budget,
    config: AdamWConfig,
    step: u64,
    shards: Vec<ShardedParam>,
}

impl<B: Backend, C: BackendCollective> FullyShardedDataParallel<B, C> {
    /// Shard `named_full_params` across `collective.world_size()` ranks.
    ///
    /// Each full parameter is broadcast from rank 0 (guaranteeing identical
    /// initialization across ranks), sliced to this rank's contiguous
    /// `1 / world_size` shard (zero-padded if `numel % world_size != 0`), and
    /// paired with local `moment1` and `moment2` shard tensors charged to
    /// `budget`. The caller can drop `named_full_params` immediately after
    /// construction so only `1 / world_size` of parameters and optimizer states
    /// remain resident.
    pub fn new(
        backend: B,
        collective: C,
        named_full_params: &[(String, Tensor)],
        config: AdamWConfig,
        budget: Budget,
    ) -> Result<Self, OjasError> {
        const OP: &str = "FullyShardedDataParallel::new";
        ojas_core::backend_contract::check_adamw(config, 0)?;
        let ws = collective.world_size();
        let rank = collective.rank();
        if ws == 0 || rank >= ws {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("invalid rank {rank} for world_size {ws}"),
            });
        }

        let mut shards = Vec::with_capacity(named_full_params.len());
        for (name, full) in named_full_params {
            if full.dtype() != DType::F32 {
                return Err(OjasError::Dtype {
                    op: OP,
                    expected: DType::F32,
                    got: full.dtype(),
                });
            }
            let full_shape = full.shape().to_vec();
            let full_numel = full.num_elements()?;
            let shard_len = full_numel.div_ceil(ws);
            let padded_numel = shard_len * ws;

            // Broadcast full initial weights from rank 0 in a temporary buffer
            // that is dropped before moving to the next parameter.
            let host_vals = backend.download(full)?.to_f32_vec()?;
            let mut bcast_buf = Tensor::from_f32(&host_vals, &full_shape, &budget)?;
            collective.broadcast(&mut bcast_buf, 0)?;
            let synced = bcast_buf.to_f32_vec()?;
            drop(bcast_buf);

            let start = rank * shard_len;
            let mut local_vals = vec![0.0f32; shard_len];
            for (i, dst) in local_vals.iter_mut().enumerate() {
                let global_idx = start + i;
                if global_idx < full_numel {
                    *dst = synced[global_idx];
                }
            }

            let shard = backend.upload(&Tensor::from_f32(&local_vals, &[shard_len], &budget)?)?;
            let moment1 = backend.upload(&Tensor::zeros(&[shard_len], DType::F32, &budget)?)?;
            let moment2 = backend.upload(&Tensor::zeros(&[shard_len], DType::F32, &budget)?)?;
            shards.push(ShardedParam {
                info: ShardedParamInfo {
                    name: name.clone(),
                    full_shape,
                    full_numel,
                    padded_numel,
                    shard_len,
                },
                shard,
                moment1,
                moment2,
            });
        }

        Ok(Self {
            backend,
            collective,
            budget,
            config,
            step: 0,
            shards,
        })
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn collective(&self) -> &C {
        &self.collective
    }

    pub fn budget(&self) -> &Budget {
        &self.budget
    }

    pub fn step_count(&self) -> u64 {
        self.step
    }

    pub fn param_infos(&self) -> Vec<ShardedParamInfo> {
        self.shards.iter().map(|s| s.info.clone()).collect()
    }

    /// Total bytes of sharded parameters + optimizer moments resident on this rank.
    pub fn local_shard_bytes(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.info.shard_len * std::mem::size_of::<f32>() * 3)
            .sum()
    }

    /// Reconstruct full unsharded parameter tensors via `all_gather`, charged
    /// to `self.budget`. Dropping the returned `Vec<Tensor>` immediately frees
    /// all gather buffers back to `self.budget`.
    pub fn gather_all(&self) -> Result<Vec<Tensor>, OjasError> {
        let mut out = Vec::with_capacity(self.shards.len());
        for sp in &self.shards {
            let gathered = self.collective.all_gather(&sp.shard)?;
            let vals = gathered.to_f32_vec()?;
            drop(gathered);
            let trimmed = &vals[..sp.info.full_numel];
            let full = self.backend.upload(&Tensor::from_f32(
                trimmed,
                &sp.info.full_shape,
                &self.budget,
            )?)?;
            out.push(full);
        }
        Ok(out)
    }

    /// Gather all parameters, run `f(&full_params)` (e.g. forward + backward),
    /// and guarantee that all gather buffers are dropped before returning.
    pub fn with_gathered_params<R>(
        &self,
        f: impl FnOnce(&[Tensor]) -> Result<R, OjasError>,
    ) -> Result<R, OjasError> {
        let full = self.gather_all()?;
        let res = f(&full);
        drop(full);
        res
    }

    /// Reduce-scatter full-shape gradients with [`ReduceOp::Mean`] and step
    /// each rank's local parameter and AdamW moment shards in place.
    pub fn reduce_scatter_and_step(&mut self, full_grads: &[Tensor]) -> Result<(), OjasError> {
        const OP: &str = "FullyShardedDataParallel::reduce_scatter_and_step";
        if full_grads.len() != self.shards.len() {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "expected {} gradients, got {}",
                    self.shards.len(),
                    full_grads.len()
                ),
            });
        }
        ojas_core::backend_contract::check_adamw(self.config, self.step)?;

        let mut grad_shards = Vec::with_capacity(self.shards.len());
        for (sp, g) in self.shards.iter().zip(full_grads) {
            if g.shape() != sp.info.full_shape.as_slice() {
                return Err(OjasError::Shape {
                    op: OP,
                    detail: format!(
                        "gradient '{}' shape {:?} != expected {:?}",
                        sp.info.name,
                        g.shape(),
                        sp.info.full_shape
                    ),
                });
            }
            let mut vals = self.backend.download(g)?.to_f32_vec()?;
            if vals.len() < sp.info.padded_numel {
                vals.resize(sp.info.padded_numel, 0.0);
            }
            let padded = Tensor::from_f32(&vals, &[sp.info.padded_numel], &self.budget)?;
            let local_grad_host = self.collective.reduce_scatter(&padded, ReduceOp::Mean)?;
            drop(padded);
            let local_grad = self.backend.upload(&local_grad_host)?;
            grad_shards.push(local_grad);
        }

        let step_before = self.step;
        for (sp, lg) in self.shards.iter_mut().zip(&grad_shards) {
            self.backend.adamw_step(
                &mut sp.shard,
                lg,
                &mut sp.moment1,
                &mut sp.moment2,
                step_before,
                self.config,
            )?;
        }
        self.backend.sync()?;
        self.step = self
            .step
            .checked_add(1)
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: "step counter overflow".to_string(),
            })?;
        Ok(())
    }

    /// Gather all sharded parameters across ranks and return a consolidated
    /// full-model [`CheckpointV1`] on rank 0 (`Ok(None)` on non-zero ranks).
    pub fn consolidate_checkpoint(
        &self,
        config_bytes: Vec<u8>,
    ) -> Result<Option<CheckpointV1>, OjasError> {
        let full = self.gather_all()?;
        if self.collective.rank() != 0 {
            drop(full);
            return Ok(None);
        }
        let mut weights = Vec::with_capacity(self.shards.len());
        for (sp, t) in self.shards.iter().zip(full) {
            let host = self.backend.download(&t)?;
            let vals = host.to_f32_vec()?;
            let mut bytes = Vec::with_capacity(vals.len() * std::mem::size_of::<f32>());
            for v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            weights.push(NamedBlob {
                name: sp.info.name.clone(),
                dtype: DType::F32,
                shape: sp.info.full_shape.iter().map(|&d| d as u64).collect(),
                byte_offset: 0,
                bytes,
            });
        }
        Ok(Some(CheckpointV1 {
            config: config_bytes,
            tokenizer_hash: [0u8; 32],
            git_sha: [0u8; 20],
            weights,
            optimizer: OptimizerCheckpoint::default(),
            step: self.step,
            rng_state: Vec::new(),
            data_cursor: DataCursor {
                shard: 0,
                token_index: 0,
            },
            shard_digest: None,
        }))
    }
}
