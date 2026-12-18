//! Paged KV cache block pool and block-table indexing.
//!
//! Instead of allocating one contiguous `[1, max_seq, n_kv_head, head_dim]` ring buffer per
//! sequence, concurrent requests share a fixed [`Budget`]-bounded [`KvBlockPool`] of physical
//! page blocks. Each sequence owns a [`BlockTable`] mapping logical block index `pos / block_size`
//! to a physical block index `0..num_blocks`.
//!
//! Supported page dtypes ([`KvPageDType`]):
//! - [`KvPageDType::F32`]: pool tensor is `DType::F32` with shape
//!   `[num_blocks, block_size, n_kv_head, head_dim]`.
//! - [`KvPageDType::Bf16`]: pool tensor is `DType::Bf16` with shape
//!   `[num_blocks, block_size, n_kv_head, head_dim]`.
//! - [`KvPageDType::Q8`]: self-contained symmetric per-(slot, head) int8 quantization stored in
//!   `DType::U32` with shape `[num_blocks, block_size, n_kv_head, q8_words_per_head(head_dim)]`,
//!   where word `0` holds `scale.to_bits()` (`f32`) and words `1..` pack 4 signed `i8` codes per
//!   little-endian `u32` word (`val ≈ scale * (code as f32)`).

use crate::{Backend, Budget, DType, OjasError, Reservation, Tensor};

/// Storage precision of physical KV page blocks in a [`KvBlockPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KvPageDType {
    /// Full 32-bit IEEE float (`DType::F32`).
    F32,
    /// Brain floating point (`DType::Bf16`, 2x memory reduction vs `F32`).
    Bf16,
    /// Symmetric per-(slot, head) 8-bit integer quantization packed in `DType::U32`
    /// (word 0 = f32 scale bits, words 1.. = 4 little-endian `i8` codes per `u32`).
    Q8,
}

impl KvPageDType {
    /// Underlying [`Tensor`] [`DType`] used to store a page pool of this precision.
    pub const fn tensor_dtype(self) -> DType {
        match self {
            KvPageDType::F32 => DType::F32,
            KvPageDType::Bf16 => DType::Bf16,
            KvPageDType::Q8 => DType::U32,
        }
    }

    /// Last-axis element count of the pool tensor `[num_blocks, block_size, n_kv_head, last_dim]`
    /// for a given `head_dim`.
    pub const fn last_dim(self, head_dim: usize) -> usize {
        match self {
            KvPageDType::F32 | KvPageDType::Bf16 => head_dim,
            KvPageDType::Q8 => q8_words_per_head(head_dim),
        }
    }

    /// Bytes required per `(slot, kv_head)` vector of length `head_dim`.
    pub fn bytes_per_head_slot(self, head_dim: usize) -> Option<usize> {
        self.last_dim(head_dim)
            .checked_mul(self.tensor_dtype().size())
    }
}

/// Number of `u32` words per `(slot, kv_head)` for [`KvPageDType::Q8`]:
/// 1 word for the `f32` scale bits + `ceil(head_dim / 4)` words for signed `i8` codes.
pub const fn q8_words_per_head(head_dim: usize) -> usize {
    1 + head_dim.div_ceil(4)
}

/// Quantize one `f32` head vector `[head_dim]` into a [`KvPageDType::Q8`] packed `u32` row
/// (`dst.len() == q8_words_per_head(src.len())`).
///
/// Deterministic: `max_abs = max(|src[i]|)`, `scale = max_abs / 127.0` (0.0 when all zeros),
/// `code = round(src[i] / scale).clamp(-127.0, 127.0) as i8`.
pub fn pack_q8_head(src: &[f32], dst: &mut [u32]) {
    debug_assert_eq!(dst.len(), q8_words_per_head(src.len()));
    let mut max_abs = 0.0f32;
    for &v in src {
        max_abs = max_abs.max(v.abs());
    }
    let scale = if max_abs == 0.0 { 0.0 } else { max_abs / 127.0 };
    dst[0] = scale.to_bits();
    let inv_scale = if scale == 0.0 { 0.0 } else { 1.0 / scale };
    for (w_idx, chunk) in src.chunks(4).enumerate() {
        let mut word = 0u32;
        for (lane, &v) in chunk.iter().enumerate() {
            let q = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
            word |= ((q as u8) as u32) << (lane * 8);
        }
        dst[1 + w_idx] = word;
    }
}

/// Dequantize one [`KvPageDType::Q8`] packed `u32` row (`src.len() == q8_words_per_head(dst.len())`)
/// back into `f32`.
pub fn unpack_q8_head(src: &[u32], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), q8_words_per_head(dst.len()));
    let scale = f32::from_bits(src[0]);
    for (w_idx, chunk) in dst.chunks_mut(4).enumerate() {
        let word = src[1 + w_idx];
        for (lane, out) in chunk.iter_mut().enumerate() {
            let q = ((word >> (lane * 8)) & 0xFF) as u8 as i8;
            *out = (q as f32) * scale;
        }
    }
}

/// Explicit logical-to-physical block index mapping for a single sequence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockTable {
    block_size: usize,
    seq_len: usize,
    blocks: Vec<u32>,
}

impl BlockTable {
    /// Create an empty block table for a sequence with pages of `block_size` tokens.
    pub fn new(block_size: usize) -> Result<Self, OjasError> {
        if block_size == 0 {
            return Err(OjasError::Shape {
                op: "BlockTable::new",
                detail: "block_size must be >= 1".to_string(),
            });
        }
        Ok(Self {
            block_size,
            seq_len: 0,
            blocks: Vec::new(),
        })
    }

    /// Tokens per physical KV block.
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Number of valid tokens currently committed in this sequence.
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Physical block indices owned by this sequence, in logical block order.
    pub fn blocks(&self) -> &[u32] {
        &self.blocks
    }

    /// Number of physical blocks currently assigned to this sequence.
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Total token capacity across currently allocated blocks.
    pub fn capacity_tokens(&self) -> usize {
        self.blocks.len().saturating_mul(self.block_size)
    }

    /// Append a physical block index to this sequence's table.
    pub fn push_block(&mut self, physical_block: u32) {
        self.blocks.push(physical_block);
    }

    /// Advance committed sequence length by `n` tokens, refusing if not enough blocks are allocated.
    pub fn advance(&mut self, n: usize) -> Result<(), OjasError> {
        let new_len = self
            .seq_len
            .checked_add(n)
            .ok_or_else(|| OjasError::OutOfRange {
                op: "BlockTable::advance",
                detail: "sequence length overflows usize".to_string(),
            })?;
        if new_len > self.capacity_tokens() {
            return Err(OjasError::OutOfRange {
                op: "BlockTable::advance",
                detail: format!(
                    "sequence length {new_len} exceeds allocated block capacity {}",
                    self.capacity_tokens()
                ),
            });
        }
        self.seq_len = new_len;
        Ok(())
    }

    /// Physical slot index `physical_block * block_size + offset` for logical token `pos`.
    pub fn physical_slot(&self, pos: usize) -> Result<u32, OjasError> {
        let logical_block = pos / self.block_size;
        let offset = pos % self.block_size;
        let &phys = self
            .blocks
            .get(logical_block)
            .ok_or_else(|| OjasError::OutOfRange {
                op: "BlockTable::physical_slot",
                detail: format!(
                "logical position {pos} (block {logical_block}) has no allocated physical block \
                 (have {})",
                self.blocks.len()
            ),
            })?;
        let slot = (phys as usize)
            .checked_mul(self.block_size)
            .and_then(|base| base.checked_add(offset))
            .and_then(|s| u32::try_from(s).ok())
            .ok_or_else(|| OjasError::OutOfRange {
                op: "BlockTable::physical_slot",
                detail: format!("physical slot for block {phys} offset {offset} overflows u32"),
            })?;
        Ok(slot)
    }

    /// Drain all physical block indices so they can be returned to a [`KvBlockPool`].
    pub fn take_blocks(&mut self) -> Vec<u32> {
        self.seq_len = 0;
        std::mem::take(&mut self.blocks)
    }

    /// Pack a batch of block tables into a `[B, max_blocks_per_seq]` `U32` host tensor
    /// (zero-padded for shorter sequences) and a `[B]` `U32` `seq_lens` host tensor.
    pub fn pack_batch(
        tables: &[&BlockTable],
        budget: &Budget,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "BlockTable::pack_batch";
        if tables.is_empty() {
            return Err(OjasError::Shape {
                op: OP,
                detail: "batch of block tables cannot be empty".to_string(),
            });
        }
        let max_blocks = tables
            .iter()
            .map(|t| t.blocks.len())
            .max()
            .unwrap_or(0)
            .max(1);
        let mut flat_tables = vec![0u32; tables.len() * max_blocks];
        let mut seq_lens = Vec::with_capacity(tables.len());
        for (b, table) in tables.iter().enumerate() {
            flat_tables[b * max_blocks..b * max_blocks + table.blocks.len()]
                .copy_from_slice(&table.blocks);
            let len_u32 = u32::try_from(table.seq_len).map_err(|_| OjasError::OutOfRange {
                op: OP,
                detail: format!("seq_len {} overflows u32", table.seq_len),
            })?;
            seq_lens.push(len_u32);
        }
        let bt_tensor = Tensor::from_u32(&flat_tables, &[tables.len(), max_blocks], budget)?;
        let sl_tensor = Tensor::from_u32(&seq_lens, &[tables.len()], budget)?;
        Ok((bt_tensor, sl_tensor))
    }
}

/// Fixed [`Budget`]-bounded pool of physical KV page blocks shared across concurrent sequences.
///
/// Tracks per-layer `k_pools` and `v_pools` tensors resident on a backend, plus a deterministic
/// LIFO free list of physical block indices `0..num_blocks`. All pool memory is reserved and
/// allocated upfront against the backend's [`Budget`]; releasing blocks returns them to the free
/// list immediately, and dropping the pool releases every reserved byte back to the [`Budget`].
#[derive(Debug)]
pub struct KvBlockPool {
    n_layer: usize,
    num_blocks: usize,
    block_size: usize,
    n_kv_head: usize,
    head_dim: usize,
    page_dtype: KvPageDType,
    free_list: Vec<u32>,
    in_use: Vec<bool>,
    k_pools: Vec<Tensor>,
    v_pools: Vec<Tensor>,
    reserved_bytes: u64,
    // Upfront metadata reservation for block table tracking (0 if all bytes are in tensors).
    _meta_reservation: Option<Reservation>,
}

impl KvBlockPool {
    /// Compute the total tensor bytes required for `n_layer` K+V pools of the given geometry.
    pub fn required_bytes(
        n_layer: usize,
        num_blocks: usize,
        block_size: usize,
        n_kv_head: usize,
        head_dim: usize,
        page_dtype: KvPageDType,
    ) -> Result<u64, OjasError> {
        const OP: &str = "KvBlockPool::required_bytes";
        if [n_layer, num_blocks, block_size, n_kv_head, head_dim].contains(&0) {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "all pool dimensions must be non-zero: n_layer={n_layer}, \
                     num_blocks={num_blocks}, block_size={block_size}, \
                     n_kv_head={n_kv_head}, head_dim={head_dim}"
                ),
            });
        }
        let per_head =
            page_dtype
                .bytes_per_head_slot(head_dim)
                .ok_or_else(|| OjasError::OutOfRange {
                    op: OP,
                    detail: "head slot bytes overflow usize".to_string(),
                })?;
        let per_tensor = num_blocks
            .checked_mul(block_size)
            .and_then(|n| n.checked_mul(n_kv_head))
            .and_then(|n| n.checked_mul(per_head))
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: "pool tensor bytes overflow usize".to_string(),
            })?;
        let total = (n_layer as u64)
            .checked_mul(2)
            .and_then(|n| n.checked_mul(per_tensor as u64))
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: "total pool bytes overflow u64".to_string(),
            })?;
        Ok(total)
    }

    /// Allocate a [`KvBlockPool`] resident on `backend`, checking upfront against `backend.budget()`.
    ///
    /// If the pool does not fit in `backend.budget()`, returns [`OjasError::CapacityExceeded`]
    /// before allocating any device memory.
    pub fn new<B: Backend + ?Sized>(
        backend: &B,
        n_layer: usize,
        num_blocks: usize,
        block_size: usize,
        n_kv_head: usize,
        head_dim: usize,
        page_dtype: KvPageDType,
    ) -> Result<Self, OjasError> {
        const OP: &str = "KvBlockPool::new";
        if u32::try_from(num_blocks).is_err() {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("num_blocks {num_blocks} exceeds u32::MAX"),
            });
        }
        let total_bytes = Self::required_bytes(
            n_layer, num_blocks, block_size, n_kv_head, head_dim, page_dtype,
        )?;
        let budget = backend.budget();
        // Upfront budget check before allocating any layer tensor.
        budget.check_room(total_bytes)?;

        let shape = [
            num_blocks,
            block_size,
            n_kv_head,
            page_dtype.last_dim(head_dim),
        ];
        let dtype = page_dtype.tensor_dtype();

        let mut k_pools = Vec::with_capacity(n_layer);
        let mut v_pools = Vec::with_capacity(n_layer);
        for _ in 0..n_layer {
            let k_host = Tensor::zeros(&shape, dtype, budget)?;
            let k_dev = if backend.id() == crate::BackendId::Cpu {
                k_host
            } else {
                let uploaded = backend.upload(&k_host)?;
                drop(k_host);
                uploaded
            };
            k_pools.push(k_dev);

            let v_host = Tensor::zeros(&shape, dtype, budget)?;
            let v_dev = if backend.id() == crate::BackendId::Cpu {
                v_host
            } else {
                let uploaded = backend.upload(&v_host)?;
                drop(v_host);
                uploaded
            };
            v_pools.push(v_dev);
        }

        // Deterministic allocation order: pop() yields 0, 1, 2, ...
        let free_list: Vec<u32> = (0..num_blocks as u32).rev().collect();
        let in_use = vec![false; num_blocks];

        Ok(Self {
            n_layer,
            num_blocks,
            block_size,
            n_kv_head,
            head_dim,
            page_dtype,
            free_list,
            in_use,
            k_pools,
            v_pools,
            reserved_bytes: total_bytes,
            _meta_reservation: None,
        })
    }

    /// Number of transformer layers in the pool.
    pub fn n_layer(&self) -> usize {
        self.n_layer
    }

    /// Total physical blocks managed by the pool.
    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    /// Tokens per physical block.
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Number of key/value heads per layer.
    pub fn n_kv_head(&self) -> usize {
        self.n_kv_head
    }

    /// Dimension of each attention head.
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Storage dtype used for paged KV entries.
    pub fn page_dtype(&self) -> KvPageDType {
        self.page_dtype
    }

    /// Total bytes reserved upfront across all layers and blocks.
    pub fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes
    }

    /// Number of currently unallocated physical blocks.
    pub fn free_blocks(&self) -> usize {
        self.free_list.len()
    }

    /// Number of currently allocated physical blocks.
    pub fn live_blocks(&self) -> usize {
        self.num_blocks - self.free_list.len()
    }

    /// Bytes corresponding to a single physical block across all layers (K + V).
    pub fn bytes_per_block(&self) -> u64 {
        self.reserved_bytes / (self.num_blocks as u64)
    }

    /// Allocate one physical block index, or return [`OjasError::CapacityExceeded`] if the pool
    /// is exhausted.
    pub fn allocate_block(&mut self) -> Result<u32, OjasError> {
        let Some(block_id) = self.free_list.pop() else {
            let bpb = self.bytes_per_block();
            return Err(OjasError::CapacityExceeded {
                requested: bpb,
                cap: self.reserved_bytes,
                live: self.reserved_bytes,
                detail: None,
            });
        };
        self.in_use[block_id as usize] = true;
        Ok(block_id)
    }

    /// Ensure `table` has enough physical blocks to hold `target_tokens` tokens.
    ///
    /// All-or-nothing: if fewer free blocks remain than needed, returns
    /// [`OjasError::CapacityExceeded`] and allocates nothing.
    pub fn ensure_blocks_for(
        &mut self,
        table: &mut BlockTable,
        target_tokens: usize,
    ) -> Result<usize, OjasError> {
        let needed_blocks = target_tokens.div_ceil(self.block_size);
        let missing = needed_blocks.saturating_sub(table.num_blocks());
        if missing == 0 {
            return Ok(0);
        }
        if missing > self.free_list.len() {
            let bpb = self.bytes_per_block();
            return Err(OjasError::CapacityExceeded {
                requested: (missing as u64).saturating_mul(bpb),
                cap: self.reserved_bytes,
                live: (self.live_blocks() as u64).saturating_mul(bpb),
                detail: None,
            });
        }
        for _ in 0..missing {
            let id = self.allocate_block()?;
            table.push_block(id);
        }
        Ok(missing)
    }

    /// Return a single physical block to the free list.
    ///
    /// Refuses out-of-range or double-free with [`OjasError::OutOfRange`].
    pub fn free_block(&mut self, block_id: u32) -> Result<(), OjasError> {
        const OP: &str = "KvBlockPool::free_block";
        let idx = block_id as usize;
        if idx >= self.num_blocks {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("block_id {block_id} >= num_blocks {}", self.num_blocks),
            });
        }
        if !self.in_use[idx] {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("block_id {block_id} is already free (double free)"),
            });
        }
        self.in_use[idx] = false;
        self.free_list.push(block_id);
        Ok(())
    }

    /// Free every physical block owned by `table` and reset `table` to empty.
    pub fn free_table(&mut self, table: &mut BlockTable) -> Result<(), OjasError> {
        let blocks = table.take_blocks();
        for id in blocks {
            self.free_block(id)?;
        }
        Ok(())
    }

    /// Immutable access to layer `layer`'s `(k_pool, v_pool)` tensors.
    pub fn layer(&self, layer: usize) -> Result<(&Tensor, &Tensor), OjasError> {
        if layer >= self.n_layer {
            return Err(OjasError::OutOfRange {
                op: "KvBlockPool::layer",
                detail: format!("layer {layer} >= n_layer {}", self.n_layer),
            });
        }
        Ok((&self.k_pools[layer], &self.v_pools[layer]))
    }

    /// Mutable access to layer `layer`'s `(k_pool, v_pool)` tensors.
    pub fn layer_mut(&mut self, layer: usize) -> Result<(&mut Tensor, &mut Tensor), OjasError> {
        if layer >= self.n_layer {
            return Err(OjasError::OutOfRange {
                op: "KvBlockPool::layer_mut",
                detail: format!("layer {layer} >= n_layer {}", self.n_layer),
            });
        }
        Ok((&mut self.k_pools[layer], &mut self.v_pools[layer]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_head_pack_unpack_round_trips_accurately() {
        let src: Vec<f32> = (0..18).map(|i| (i as f32 - 8.5) * 0.25).collect();
        let mut packed = vec![0u32; q8_words_per_head(src.len())];
        pack_q8_head(&src, &mut packed);
        let mut out = vec![0.0f32; src.len()];
        unpack_q8_head(&packed, &mut out);
        let max_err = src
            .iter()
            .zip(&out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.02, "max_err={max_err}");
    }

    #[test]
    fn q8_head_all_zeros_round_trips_to_zero() {
        let src = vec![0.0f32; 8];
        let mut packed = vec![0u32; q8_words_per_head(8)];
        pack_q8_head(&src, &mut packed);
        let mut out = vec![1.0f32; 8];
        unpack_q8_head(&packed, &mut out);
        assert_eq!(out, vec![0.0f32; 8]);
    }

    #[test]
    fn block_table_indexing_and_pack_batch() {
        let budget = Budget::new(1 << 20);
        let mut t0 = BlockTable::new(4).unwrap();
        t0.push_block(3);
        t0.push_block(1);
        t0.advance(6).unwrap();
        assert_eq!(t0.physical_slot(0).unwrap(), 12);
        assert_eq!(t0.physical_slot(3).unwrap(), 15);
        assert_eq!(t0.physical_slot(4).unwrap(), 4);
        assert_eq!(t0.physical_slot(5).unwrap(), 5);

        let mut t1 = BlockTable::new(4).unwrap();
        t1.push_block(2);
        t1.advance(2).unwrap();

        let (bt, sl) = BlockTable::pack_batch(&[&t0, &t1], &budget).unwrap();
        assert_eq!(bt.shape(), &[2, 2]);
        assert_eq!(bt.to_u32_vec().unwrap(), vec![3, 1, 2, 0]);
        assert_eq!(sl.shape(), &[2]);
        assert_eq!(sl.to_u32_vec().unwrap(), vec![6, 2]);
    }
}
