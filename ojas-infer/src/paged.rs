//! Paged KV-cache block pool and per-sequence block table.
//!
//! Instead of pre-allocating a contiguous `[1, max_seq, n_kv_head, head_dim]`
//! tensor per sequence, [`PagedKvPool`] allocates one shared pool of
//! `num_blocks` fixed-size token blocks (`[num_blocks, block_size, n_kv_head,
//! head_dim]`) per layer, charged to the backend's [`ojas_core::Budget`].
//! Each active sequence holds a [`BlockTable`] mapping its logical token
//! blocks to physical block indices in the pool. Exhausting the free-block
//! list refuses allocation with [`OjasError::CapacityExceeded`] without
//! mutating any existing sequence's table.

use ojas_core::{Backend, OjasError, Tensor};
use ojas_model::ModelSpec;

use crate::cache::KvCacheDType;

/// Configuration for a [`PagedKvPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedKvConfig {
    /// Tokens stored per physical block (must be `>= 1`).
    pub block_size: usize,
    /// Total physical blocks in the pool (must be `>= 1`).
    pub num_blocks: usize,
    /// Storage precision of the KV tensors (`F32`, `Bf16`, or `Fp8E4m3`).
    pub kv_dtype: KvCacheDType,
}

impl PagedKvConfig {
    /// Create a pool configuration with `F32` storage.
    pub const fn new(block_size: usize, num_blocks: usize) -> Self {
        Self {
            block_size,
            num_blocks,
            kv_dtype: KvCacheDType::F32,
        }
    }

    /// Set the KV cache storage precision.
    pub const fn with_kv_dtype(mut self, kv_dtype: KvCacheDType) -> Self {
        self.kv_dtype = kv_dtype;
        self
    }
}

/// Per-sequence mapping from logical token blocks to physical block indices
/// in a [`PagedKvPool`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BlockTable {
    blocks: Vec<u32>,
    len: usize,
}

impl BlockTable {
    /// Physical block indices currently owned by this sequence.
    pub fn blocks(&self) -> &[u32] {
        &self.blocks
    }

    /// Number of committed token positions in this sequence.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether this sequence has zero committed positions.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of physical blocks currently allocated to this sequence.
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Physical slot (`block_id * block_size + offset`) for logical position `pos`,
    /// or `None` if `pos` is not covered by the allocated blocks.
    pub fn slot_for(&self, pos: usize, block_size: usize) -> Option<u32> {
        if block_size == 0 {
            return None;
        }
        let blk = *self.blocks.get(pos / block_size)?;
        let slot = (blk as usize)
            .checked_mul(block_size)?
            .checked_add(pos % block_size)?;
        u32::try_from(slot).ok()
    }
}

/// Shared per-layer paged KV-cache pool resident on a [`Backend`].
pub struct PagedKvPool {
    pub(crate) keys: Vec<Tensor>,
    pub(crate) values: Vec<Tensor>,
    free_blocks: Vec<u32>,
    block_size: usize,
    num_blocks: usize,
    n_layer: usize,
    n_kv_head: usize,
    head_dim: usize,
    kv_dtype: KvCacheDType,
}

impl PagedKvPool {
    /// Allocate `spec.n_layer` key and value pool tensors of shape
    /// `[num_blocks, block_size, n_kv_head, head_dim]` on `backend`, charged to
    /// `backend.budget()`.
    pub fn new<B: Backend>(
        backend: &B,
        spec: &ModelSpec,
        config: PagedKvConfig,
    ) -> Result<Self, OjasError> {
        const OP: &str = "PagedKvPool::new";
        spec.validate()?;
        if config.block_size == 0 || config.num_blocks == 0 {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "block_size ({}) and num_blocks ({}) must be non-zero",
                    config.block_size, config.num_blocks
                ),
            });
        }
        let total_slots = config
            .num_blocks
            .checked_mul(config.block_size)
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: "num_blocks * block_size overflows".into(),
            })?;
        if u32::try_from(total_slots).is_err() {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("total pool slots {total_slots} exceeds u32::MAX"),
            });
        }

        let dtype = config.kv_dtype.dtype();
        let bytes = [
            config.num_blocks,
            config.block_size,
            spec.n_kv_head,
            spec.head_dim,
            spec.n_layer,
            2,
            dtype.size(),
        ]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .and_then(|b| u64::try_from(b).ok())
        .ok_or_else(|| OjasError::OutOfRange {
            op: OP,
            detail: "paged KV pool byte length overflows".into(),
        })?;
        // Refuse an over-budget pool upfront before allocating any layer tensor.
        drop(backend.budget().try_reserve(bytes)?);

        let shape = [
            config.num_blocks,
            config.block_size,
            spec.n_kv_head,
            spec.head_dim,
        ];
        let mut keys = Vec::with_capacity(spec.n_layer);
        let mut values = Vec::with_capacity(spec.n_layer);
        for _ in 0..spec.n_layer {
            let k_host = Tensor::zeros(&shape, dtype, backend.budget())?;
            let k_dev = backend.upload(&k_host)?;
            drop(k_host);
            let v_host = Tensor::zeros(&shape, dtype, backend.budget())?;
            let v_dev = backend.upload(&v_host)?;
            drop(v_host);
            keys.push(k_dev);
            values.push(v_dev);
        }

        // Stack-ordered free list (popping gives block 0, 1, 2, ... first).
        let free_blocks: Vec<u32> = (0..config.num_blocks as u32).rev().collect();

        Ok(Self {
            keys,
            values,
            free_blocks,
            block_size: config.block_size,
            num_blocks: config.num_blocks,
            n_layer: spec.n_layer,
            n_kv_head: spec.n_kv_head,
            head_dim: spec.head_dim,
            kv_dtype: config.kv_dtype,
        })
    }

    /// Number of token slots per physical block.
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Total number of physical blocks in the pool.
    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    /// Number of currently unallocated physical blocks.
    pub fn free_blocks(&self) -> usize {
        self.free_blocks.len()
    }

    /// Number of currently allocated physical blocks.
    pub fn used_blocks(&self) -> usize {
        self.num_blocks - self.free_blocks.len()
    }

    /// Storage precision of the paged KV cache pool.
    pub fn kv_dtype(&self) -> KvCacheDType {
        self.kv_dtype
    }

    /// Bytes per physical block across all layers (both K and V).
    pub fn block_bytes(&self) -> u64 {
        (2 * self.n_layer
            * self.block_size
            * self.n_kv_head
            * self.head_dim
            * self.kv_dtype.bytes_per_element()) as u64
    }

    /// Total logical element bytes of the entire pool.
    pub fn pool_bytes(&self) -> usize {
        2 * self.n_layer
            * self.num_blocks
            * self.block_size
            * self.n_kv_head
            * self.head_dim
            * self.kv_dtype.bytes_per_element()
    }

    /// How many additional physical blocks `table` needs to hold
    /// `table.len() + additional_tokens` tokens.
    pub fn blocks_needed_for(&self, table: &BlockTable, additional_tokens: usize) -> usize {
        let new_len = table.len.saturating_add(additional_tokens);
        let total_needed = new_len.div_ceil(self.block_size);
        total_needed.saturating_sub(table.blocks.len())
    }

    /// Reserve physical blocks for `additional_tokens` on `table` and return
    /// `(slot_mapping, newly_allocated_blocks)`.
    ///
    /// Does **not** advance `table.len` until [`Self::commit`] is called; if
    /// the subsequent forward pass fails, call [`Self::rollback`] with
    /// `newly_allocated_blocks` to return them to the free list.
    ///
    /// Refuses with [`OjasError::CapacityExceeded`] without mutating `table`
    /// or the free list when fewer blocks are free than required.
    pub fn reserve_slots(
        &mut self,
        table: &mut BlockTable,
        additional_tokens: usize,
    ) -> Result<(Vec<u32>, usize), OjasError> {
        let need = self.blocks_needed_for(table, additional_tokens);
        if need > self.free_blocks.len() {
            let bb = self.block_bytes();
            let live = (self.used_blocks() as u64).saturating_mul(bb);
            return Err(OjasError::CapacityExceeded {
                requested: live.saturating_add((need as u64).saturating_mul(bb)),
                cap: (self.num_blocks as u64).saturating_mul(bb),
                live,
            });
        }
        for _ in 0..need {
            let blk = self.free_blocks.pop().expect("checked free_blocks.len()");
            table.blocks.push(blk);
        }
        let mut slots = Vec::with_capacity(additional_tokens);
        for offset in 0..additional_tokens {
            let pos = table.len + offset;
            let blk = table.blocks[pos / self.block_size];
            slots.push(blk * (self.block_size as u32) + (pos % self.block_size) as u32);
        }
        Ok((slots, need))
    }

    /// Commit `additional_tokens` after a forward step succeeds.
    pub fn commit(&self, table: &mut BlockTable, additional_tokens: usize) {
        table.len += additional_tokens;
    }

    /// Roll back `newly_allocated_blocks` popped by [`Self::reserve_slots`] when
    /// a forward step fails before commit.
    pub fn rollback(&mut self, table: &mut BlockTable, newly_allocated_blocks: usize) {
        for _ in 0..newly_allocated_blocks {
            if let Some(blk) = table.blocks.pop() {
                self.free_blocks.push(blk);
            }
        }
    }

    /// Free every physical block owned by `table` back to the pool.
    pub fn free_sequence(&mut self, table: &mut BlockTable) {
        while let Some(blk) = table.blocks.pop() {
            self.free_blocks.push(blk);
        }
        table.len = 0;
    }
}
