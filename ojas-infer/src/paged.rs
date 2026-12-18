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
    pending_cow: Option<(u32, u32)>,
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

    /// Uncommitted copy-on-write `(src_block, dst_block)` pair created by
    /// [`PagedKvPool::reserve_slots`], if any.
    pub fn pending_cow(&self) -> Option<(u32, u32)> {
        self.pending_cow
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
    ref_counts: Vec<u32>,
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
        let ref_counts = vec![0u32; config.num_blocks];

        Ok(Self {
            keys,
            values,
            free_blocks,
            ref_counts,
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

    /// Current reference count of physical block `block_id`, or `0` if out of
    /// range or unallocated.
    pub fn ref_count(&self, block_id: u32) -> usize {
        self.ref_counts.get(block_id as usize).copied().unwrap_or(0) as usize
    }

    /// Fork `src` into a new [`BlockTable`] sharing all physical blocks of
    /// `src` with zero block copies, incrementing every shared block's
    /// reference count by 1.
    pub fn fork_sequence(&mut self, src: &BlockTable) -> BlockTable {
        for &blk in &src.blocks {
            if let Some(rc) = self.ref_counts.get_mut(blk as usize) {
                *rc += 1;
            }
        }
        BlockTable {
            blocks: src.blocks.clone(),
            len: src.len,
            pending_cow: None,
        }
    }

    /// Whether appending `additional_tokens` to `table` requires a
    /// copy-on-write duplication of its partially filled shared tail block.
    pub fn needs_cow(&self, table: &BlockTable, additional_tokens: usize) -> bool {
        if additional_tokens == 0 || table.len.is_multiple_of(self.block_size) {
            return false;
        }
        table
            .blocks
            .last()
            .is_some_and(|&blk| self.ref_count(blk) > 1)
    }

    /// How many additional physical blocks `table` needs to hold
    /// `table.len() + additional_tokens` tokens (including a copy-on-write
    /// block when `table` ends inside a shared partially filled tail block).
    pub fn blocks_needed_for(&self, table: &BlockTable, additional_tokens: usize) -> usize {
        let new_len = table.len.saturating_add(additional_tokens);
        let total_needed = new_len.div_ceil(self.block_size);
        let growth = total_needed.saturating_sub(table.blocks.len());
        growth + usize::from(self.needs_cow(table, additional_tokens))
    }

    /// Reserve physical blocks for `additional_tokens` on `table` and return
    /// `(slot_mapping, newly_allocated_blocks)`.
    ///
    /// If `table` ends inside a shared partially filled tail block
    /// (`ref_count > 1`), allocates a private copy-on-write block, replaces
    /// the tail entry in `table`, updates reference counts, and records the
    /// `(src_block, dst_block)` copy pair in [`BlockTable::pending_cow`]. The
    /// caller must execute [`Self::copy_cow_blocks`] on the active backend
    /// before writing new tokens into the returned slots.
    ///
    /// Does **not** advance `table.len` until [`Self::commit`] is called; if
    /// the subsequent forward pass fails, call [`Self::rollback`] with
    /// `newly_allocated_blocks` to return newly allocated blocks and restore
    /// any copy-on-write tail swap and reference counts.
    ///
    /// Refuses with [`OjasError::CapacityExceeded`] without mutating `table`,
    /// reference counts, or the free list when fewer blocks are free than
    /// required.
    pub fn reserve_slots(
        &mut self,
        table: &mut BlockTable,
        additional_tokens: usize,
    ) -> Result<(Vec<u32>, usize), OjasError> {
        if table.pending_cow.is_some() {
            return Err(OjasError::Shape {
                op: "PagedKvPool::reserve_slots",
                detail: "block table already has an uncommitted copy-on-write reservation".into(),
            });
        }
        let cow = self.needs_cow(table, additional_tokens);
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
        let growth = need - usize::from(cow);
        if cow {
            let new_blk = self.free_blocks.pop().expect("checked free_blocks.len()");
            let last = table
                .blocks
                .last_mut()
                .expect("needs_cow implies non-empty block table");
            let old_blk = *last;
            *last = new_blk;
            self.ref_counts[old_blk as usize] -= 1;
            self.ref_counts[new_blk as usize] = 1;
            table.pending_cow = Some((old_blk, new_blk));
        }
        for _ in 0..growth {
            let blk = self.free_blocks.pop().expect("checked free_blocks.len()");
            self.ref_counts[blk as usize] = 1;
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

    /// Execute copy-on-write block copies `(src_block, dst_block)` across all
    /// layers (both K and V pools) on `backend`, charging the `block_mapping`
    /// transfer tensor to `backend.budget()`.
    pub fn copy_cow_blocks<B: Backend>(
        &mut self,
        backend: &B,
        pairs: &[(u32, u32)],
    ) -> Result<(), OjasError> {
        if pairs.is_empty() {
            return Ok(());
        }
        let mut flat = Vec::with_capacity(pairs.len() * 2);
        for &(src_blk, dst_blk) in pairs {
            flat.push(src_blk);
            flat.push(dst_blk);
        }
        let mapping_host = Tensor::from_u32(&flat, &[pairs.len(), 2], backend.budget())?;
        let mapping_dev = backend.upload(&mapping_host)?;
        drop(mapping_host);
        for layer_idx in 0..self.n_layer {
            backend.paged_kv_copy_blocks(&mut self.keys[layer_idx], &mapping_dev)?;
            backend.paged_kv_copy_blocks(&mut self.values[layer_idx], &mapping_dev)?;
        }
        Ok(())
    }

    /// Reserve slots on `table` and immediately execute any required
    /// copy-on-write block duplication on `backend`, charging the copy
    /// metadata to `backend.budget()`.
    ///
    /// All-or-nothing: if pool capacity, `backend.budget()`, or
    /// `backend.paged_kv_copy_blocks` fails, `table`, reference counts, and
    /// `free_blocks` are restored unchanged.
    pub fn reserve_slots_with_cow<B: Backend>(
        &mut self,
        backend: &B,
        table: &mut BlockTable,
        additional_tokens: usize,
    ) -> Result<(Vec<u32>, usize), OjasError> {
        if self.needs_cow(table, additional_tokens) {
            // Pre-check budget for the [1, 2] U32 mapping tensor before mutating state.
            let mapping_bytes = (2 * std::mem::size_of::<u32>()) as u64;
            drop(backend.budget().try_reserve(mapping_bytes)?);
        }
        let (slots, newly_allocated) = self.reserve_slots(table, additional_tokens)?;
        if let Some(pair) = table.pending_cow {
            if let Err(e) = self.copy_cow_blocks(backend, &[pair]) {
                self.rollback(table, newly_allocated);
                return Err(e);
            }
        }
        Ok((slots, newly_allocated))
    }

    /// Commit `additional_tokens` after a forward step succeeds.
    pub fn commit(&self, table: &mut BlockTable, additional_tokens: usize) {
        table.len += additional_tokens;
        table.pending_cow = None;
    }

    /// Roll back `newly_allocated_blocks` popped by [`Self::reserve_slots`] when
    /// a forward step fails before commit, restoring any copy-on-write tail
    /// block swap and decrementing reference counts (returning blocks to
    /// `free_blocks` only when their reference count reaches zero).
    pub fn rollback(&mut self, table: &mut BlockTable, newly_allocated_blocks: usize) {
        let cow = table.pending_cow.take();
        let growth = newly_allocated_blocks.saturating_sub(usize::from(cow.is_some()));
        for _ in 0..growth {
            if let Some(blk) = table.blocks.pop() {
                let rc = &mut self.ref_counts[blk as usize];
                *rc = rc.saturating_sub(1);
                if *rc == 0 {
                    self.free_blocks.push(blk);
                }
            }
        }
        if let Some((old_blk, new_blk)) = cow {
            if let Some(last) = table.blocks.last_mut() {
                *last = old_blk;
            }
            self.ref_counts[old_blk as usize] += 1;
            let rc = &mut self.ref_counts[new_blk as usize];
            *rc = rc.saturating_sub(1);
            if *rc == 0 {
                self.free_blocks.push(new_blk);
            }
        }
    }

    /// Decrement reference counts for every physical block referenced by
    /// `table` and return a block to `free_blocks` only when its count reaches
    /// zero.
    pub fn free_sequence(&mut self, table: &mut BlockTable) {
        table.pending_cow = None;
        while let Some(blk) = table.blocks.pop() {
            let rc = &mut self.ref_counts[blk as usize];
            *rc = rc.saturating_sub(1);
            if *rc == 0 {
                self.free_blocks.push(blk);
            }
        }
        table.len = 0;
    }
}
