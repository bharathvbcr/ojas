//! Collation traits ([`Collate`], [`DefaultCollate`], [`stack_tensors`]) and
//! deterministic, resumable [`DataLoader`].
//!
//! When shuffling is enabled, [`DataLoader`] visits every sample in `0..len`
//! exactly once per epoch using a 4-round Feistel permutation driven by
//! [`CounterRng`] keyed by `(seed, epoch)` and cycle-walked into `0..len`.
//! This requires O(1) memory and reproduces the exact sample order across
//! platforms and [`DataCursor`] checkpoint resumes.

use crate::dataset::{Dataset, DatasetError};
use crate::rng::CounterRng;
use ojas_core::{Budget, DType, DataCursor, Scratch, Tensor};

/// Feistel rounds for per-epoch permutation (matches [`crate::BatchSampler`]).
const ROUNDS: usize = 4;

/// Odd 64-bit per-epoch key spacing so `(seed, epoch)` pairs do not collide.
const EPOCH_STEP: u64 = 0xD1B5_4A32_D192_ED03;

/// Combines a vector of samples fetched from a [`Dataset`] into a single
/// [`Budget`]-charged mini-batch.
pub trait Collate<Item> {
    /// Mini-batch type produced by [`Collate::collate`].
    type Batch;

    /// Collate `items` into a batch, charging any newly allocated tensors to
    /// `budget`.
    fn collate(&self, items: Vec<Item>, budget: &Budget) -> Result<Self::Batch, DatasetError>;
}

/// Default collator that stacks sample tensors along a new leading batch axis
/// (axis 0) into [`Budget`]-charged tensors.
///
/// Supports `Tensor`, `(Tensor, Tensor)`, `(Tensor, Tensor, Tensor)`, and
/// `Vec<Tensor>`.
#[derive(Clone, Copy, Debug, Default)]
pub struct DefaultCollate;

/// Stack `tensors` along a new leading axis 0 into a contiguous
/// [`Budget`]-charged [`Tensor`].
///
/// All tensors must be host-resident, contiguous, and share the same shape and
/// [`DType`]. Stacking `B` tensors of shape `[d1, ..., dk]` produces shape
/// `[B, d1, ..., dk]`; stacking `B` scalar tensors of shape `[]` produces shape
/// `[B]`.
pub fn stack_tensors(tensors: &[Tensor], budget: &Budget) -> Result<Tensor, DatasetError> {
    if tensors.is_empty() {
        return Err(DatasetError::Empty {
            detail: "stack_tensors requires at least one tensor".to_string(),
        });
    }
    let first = &tensors[0];
    let sample_shape = first.shape();
    let dtype = first.dtype();
    for (idx, t) in tensors.iter().enumerate() {
        if t.device().is_some() {
            return Err(DatasetError::InvalidConfig {
                detail: format!("stack_tensors: item {idx} is on device; expected host tensor"),
            });
        }
        if !t.is_contiguous()? {
            return Err(DatasetError::ShapeMismatch {
                detail: format!("stack_tensors: item {idx} is not contiguous"),
            });
        }
        if t.dtype() != dtype {
            return Err(DatasetError::DtypeMismatch {
                detail: format!(
                    "stack_tensors: item {idx} has dtype {:?}, expected {dtype:?}",
                    t.dtype()
                ),
            });
        }
        if t.shape() != sample_shape {
            return Err(DatasetError::ShapeMismatch {
                detail: format!(
                    "stack_tensors: item {idx} has shape {:?}, expected {sample_shape:?}",
                    t.shape()
                ),
            });
        }
    }

    let batch = tensors.len();
    let sample_elems = first.num_elements()?;
    let total_elems =
        batch
            .checked_mul(sample_elems)
            .ok_or_else(|| DatasetError::ShapeMismatch {
                detail: "stack_tensors: batch element count overflows usize".to_string(),
            })?;
    let mut batch_shape = Vec::with_capacity(sample_shape.len() + 1);
    batch_shape.push(batch);
    batch_shape.extend_from_slice(sample_shape);

    match dtype {
        DType::F32 => {
            let mut scratch = Scratch::<f32>::try_alloc(total_elems, budget)?;
            let dst = scratch.as_mut_slice();
            for (i, t) in tensors.iter().enumerate() {
                let src = t.f32_slice()?;
                let start = i * sample_elems;
                dst[start..start + sample_elems].copy_from_slice(src);
            }
            Ok(Tensor::from_scratch(scratch, &batch_shape)?)
        }
        DType::U32 => {
            let mut scratch = Scratch::<u32>::try_alloc(total_elems, budget)?;
            let dst = scratch.as_mut_slice();
            for (i, t) in tensors.iter().enumerate() {
                let src = t.u32_slice()?;
                let start = i * sample_elems;
                dst[start..start + sample_elems].copy_from_slice(src);
            }
            Ok(Tensor::from_scratch(scratch, &batch_shape)?)
        }
        DType::Bf16 => {
            let mut scratch = Scratch::<u16>::try_alloc(total_elems, budget)?;
            let dst = scratch.as_mut_slice();
            for (i, t) in tensors.iter().enumerate() {
                let src = t.bf16_slice()?;
                let start = i * sample_elems;
                dst[start..start + sample_elems].copy_from_slice(src);
            }
            Ok(Tensor::from_half_scratch(
                scratch,
                DType::Bf16,
                &batch_shape,
            )?)
        }
        DType::F16 => {
            let mut scratch = Scratch::<u16>::try_alloc(total_elems, budget)?;
            let dst = scratch.as_mut_slice();
            for (i, t) in tensors.iter().enumerate() {
                let mut cursor = i * sample_elems;
                t.for_each_ne_piece(64 << 10, |piece: &[u8]| {
                    let (chunks, _) = piece.as_chunks::<2>();
                    for c in chunks {
                        dst[cursor] = u16::from_ne_bytes(*c);
                        cursor += 1;
                    }
                    Ok(())
                })?;
            }
            Ok(Tensor::from_half_scratch(
                scratch,
                DType::F16,
                &batch_shape,
            )?)
        }
        DType::F64 => {
            let mut dst = Vec::with_capacity(total_elems);
            for t in tensors {
                if let ojas_core::HostSlice::F64(s) = t.host_slice()? {
                    dst.extend_from_slice(s);
                }
            }
            Ok(Tensor::from_f64(&dst, &batch_shape, budget)?)
        }
        DType::Fp8E4M3 => {
            let mut dst = Vec::with_capacity(total_elems);
            for t in tensors {
                if let ojas_core::HostSlice::Fp8E4M3(s) = t.host_slice()? {
                    dst.extend_from_slice(s);
                }
            }
            Ok(Tensor::from_fp8_e4m3_bits(&dst, &batch_shape, budget)?)
        }
        DType::Fp8E5M2 => {
            let mut dst = Vec::with_capacity(total_elems);
            for t in tensors {
                if let ojas_core::HostSlice::Fp8E5M2(s) = t.host_slice()? {
                    dst.extend_from_slice(s);
                }
            }
            Ok(Tensor::from_fp8_e5m2_bits(&dst, &batch_shape, budget)?)
        }
        DType::I8 => {
            let mut dst = Vec::with_capacity(total_elems);
            for t in tensors {
                if let ojas_core::HostSlice::I8(s) = t.host_slice()? {
                    dst.extend_from_slice(s);
                }
            }
            Ok(Tensor::from_i8(&dst, &batch_shape, budget)?)
        }
        DType::I16 => {
            let mut dst = Vec::with_capacity(total_elems);
            for t in tensors {
                if let ojas_core::HostSlice::I16(s) = t.host_slice()? {
                    dst.extend_from_slice(s);
                }
            }
            Ok(Tensor::from_i16(&dst, &batch_shape, budget)?)
        }
        DType::I32 => {
            let mut dst = Vec::with_capacity(total_elems);
            for t in tensors {
                if let ojas_core::HostSlice::I32(s) = t.host_slice()? {
                    dst.extend_from_slice(s);
                }
            }
            Ok(Tensor::from_i32(&dst, &batch_shape, budget)?)
        }
        DType::I64 => {
            let mut dst = Vec::with_capacity(total_elems);
            for t in tensors {
                if let ojas_core::HostSlice::I64(s) = t.host_slice()? {
                    dst.extend_from_slice(s);
                }
            }
            Ok(Tensor::from_i64(&dst, &batch_shape, budget)?)
        }
        DType::U8 => {
            let mut dst = Vec::with_capacity(total_elems);
            for t in tensors {
                if let ojas_core::HostSlice::U8(s) = t.host_slice()? {
                    dst.extend_from_slice(s);
                }
            }
            Ok(Tensor::from_u8(&dst, &batch_shape, budget)?)
        }
        DType::Bool => {
            let mut dst = Vec::with_capacity(total_elems);
            for t in tensors {
                if let ojas_core::HostSlice::Bool(s) = t.host_slice()? {
                    dst.extend(s.iter().map(|&b| b != 0));
                }
            }
            Ok(Tensor::from_bool(&dst, &batch_shape, budget)?)
        }
    }
}

impl Collate<Tensor> for DefaultCollate {
    type Batch = Tensor;

    fn collate(&self, items: Vec<Tensor>, budget: &Budget) -> Result<Self::Batch, DatasetError> {
        stack_tensors(&items, budget)
    }
}

impl Collate<(Tensor, Tensor)> for DefaultCollate {
    type Batch = (Tensor, Tensor);

    fn collate(
        &self,
        items: Vec<(Tensor, Tensor)>,
        budget: &Budget,
    ) -> Result<Self::Batch, DatasetError> {
        if items.is_empty() {
            return Err(DatasetError::Empty {
                detail: "collate requires at least one item".to_string(),
            });
        }
        let mut xs = Vec::with_capacity(items.len());
        let mut ys = Vec::with_capacity(items.len());
        for (x, y) in items {
            xs.push(x);
            ys.push(y);
        }
        let bx = stack_tensors(&xs, budget)?;
        let by = stack_tensors(&ys, budget)?;
        Ok((bx, by))
    }
}

impl Collate<(Tensor, Tensor, Tensor)> for DefaultCollate {
    type Batch = (Tensor, Tensor, Tensor);

    fn collate(
        &self,
        items: Vec<(Tensor, Tensor, Tensor)>,
        budget: &Budget,
    ) -> Result<Self::Batch, DatasetError> {
        if items.is_empty() {
            return Err(DatasetError::Empty {
                detail: "collate requires at least one item".to_string(),
            });
        }
        let mut a = Vec::with_capacity(items.len());
        let mut b = Vec::with_capacity(items.len());
        let mut c = Vec::with_capacity(items.len());
        for (x, y, z) in items {
            a.push(x);
            b.push(y);
            c.push(z);
        }
        let ba = stack_tensors(&a, budget)?;
        let bb = stack_tensors(&b, budget)?;
        let bc = stack_tensors(&c, budget)?;
        Ok((ba, bb, bc))
    }
}

impl Collate<Vec<Tensor>> for DefaultCollate {
    type Batch = Vec<Tensor>;

    fn collate(
        &self,
        items: Vec<Vec<Tensor>>,
        budget: &Budget,
    ) -> Result<Self::Batch, DatasetError> {
        if items.is_empty() {
            return Err(DatasetError::Empty {
                detail: "collate requires at least one item".to_string(),
            });
        }
        let cols = items[0].len();
        if cols == 0 {
            return Err(DatasetError::Empty {
                detail: "collate received empty tensor tuple".to_string(),
            });
        }
        for (idx, row) in items.iter().enumerate().skip(1) {
            if row.len() != cols {
                return Err(DatasetError::ShapeMismatch {
                    detail: format!(
                        "collate: item {idx} has {} tensors, expected {cols}",
                        row.len()
                    ),
                });
            }
        }
        let mut columns: Vec<Vec<Tensor>> =
            (0..cols).map(|_| Vec::with_capacity(items.len())).collect();
        for row in items {
            for (col, tensor) in row.into_iter().enumerate() {
                columns[col].push(tensor);
            }
        }
        columns
            .iter()
            .map(|col| stack_tensors(col, budget))
            .collect()
    }
}

/// Configuration for [`DataLoader`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DataLoaderConfig {
    /// Number of samples per mini-batch (must be > 0).
    pub batch_size: usize,
    /// When `true`, visit each epoch in a deterministic permutation keyed by
    /// `(seed, epoch)`. When `false`, visit samples in sequential `0..len` order.
    pub shuffle: bool,
    /// When `true`, skip the trailing partial batch of an epoch when
    /// `len % batch_size != 0`.
    pub drop_last: bool,
    /// Seed for per-epoch [`CounterRng`] shuffling.
    pub seed: u64,
}

impl DataLoaderConfig {
    /// Create a sequential, non-dropping configuration with the given
    /// `batch_size` and seed `0`.
    pub fn new(batch_size: usize) -> Self {
        Self {
            batch_size,
            shuffle: false,
            drop_last: false,
            seed: 0,
        }
    }

    /// Enable or disable per-epoch shuffling.
    pub fn with_shuffle(mut self, shuffle: bool) -> Self {
        self.shuffle = shuffle;
        self
    }

    /// Enable or disable dropping the trailing partial batch of an epoch.
    pub fn with_drop_last(mut self, drop_last: bool) -> Self {
        self.drop_last = drop_last;
        self
    }

    /// Set the deterministic shuffle seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// Deterministic, resumable mini-batch loader over any [`Dataset`].
///
/// Iterating a `DataLoader` (via [`DataLoader::next_batch`] or [`Iterator`])
/// yields batches for the current epoch until the epoch ends (`None`). Call
/// [`DataLoader::next_epoch`] to advance to the next epoch and reset the
/// position to `0`.
///
/// Checkpointing uses [`DataCursor`]: `shard` stores the epoch and
/// `token_index` stores the ordinal position within that epoch.
#[derive(Debug)]
pub struct DataLoader<D, C = DefaultCollate> {
    dataset: D,
    collate: C,
    config: DataLoaderConfig,
    budget: Budget,
    len: usize,
    half_bits: u32,
    epoch: u64,
    position: usize,
}

impl<D: Dataset> DataLoader<D, DefaultCollate>
where
    DefaultCollate: Collate<D::Item>,
{
    /// Construct a `DataLoader` using [`DefaultCollate`] starting at epoch `0`,
    /// position `0`.
    pub fn new(dataset: D, config: DataLoaderConfig, budget: Budget) -> Result<Self, DatasetError> {
        Self::resume_with_collate(
            dataset,
            DefaultCollate,
            config,
            budget,
            DataCursor::default(),
        )
    }

    /// Construct a `DataLoader` using [`DefaultCollate`] resumed at `cursor`.
    pub fn resume(
        dataset: D,
        config: DataLoaderConfig,
        budget: Budget,
        cursor: DataCursor,
    ) -> Result<Self, DatasetError> {
        Self::resume_with_collate(dataset, DefaultCollate, config, budget, cursor)
    }
}

impl<D: Dataset, C: Collate<D::Item>> DataLoader<D, C> {
    /// Construct a `DataLoader` with a custom [`Collate`] implementation
    /// starting at epoch `0`, position `0`.
    pub fn with_collate(
        dataset: D,
        collate: C,
        config: DataLoaderConfig,
        budget: Budget,
    ) -> Result<Self, DatasetError> {
        Self::resume_with_collate(dataset, collate, config, budget, DataCursor::default())
    }

    /// Construct a `DataLoader` with a custom [`Collate`] implementation
    /// resumed at `cursor`.
    ///
    /// `cursor.shard` is the epoch and `cursor.token_index` is the ordinal
    /// position within that epoch (`0..=dataset.len()`).
    pub fn resume_with_collate(
        dataset: D,
        collate: C,
        config: DataLoaderConfig,
        budget: Budget,
        cursor: DataCursor,
    ) -> Result<Self, DatasetError> {
        if config.batch_size == 0 {
            return Err(DatasetError::InvalidConfig {
                detail: "DataLoader batch_size must be non-zero".to_string(),
            });
        }
        let len = dataset.len();
        if len == 0 {
            return Err(DatasetError::Empty {
                detail: "DataLoader requires a non-empty dataset".to_string(),
            });
        }
        let len_u64 = u64::try_from(len).map_err(|_| DatasetError::InvalidConfig {
            detail: "dataset length exceeds u64".to_string(),
        })?;
        if cursor.token_index > len_u64 {
            return Err(DatasetError::InvalidConfig {
                detail: format!(
                    "cursor position {} exceeds dataset length {len}",
                    cursor.token_index
                ),
            });
        }
        let bits = if len <= 1 {
            1
        } else {
            u64::BITS - (len_u64 - 1).leading_zeros()
        };
        let half_bits = bits.div_ceil(2).max(1);
        Ok(Self {
            dataset,
            collate,
            config,
            budget,
            len,
            half_bits,
            epoch: cursor.shard,
            position: cursor.token_index as usize,
        })
    }

    /// Borrow the underlying dataset.
    pub fn dataset(&self) -> &D {
        &self.dataset
    }

    /// Loader configuration.
    pub fn config(&self) -> &DataLoaderConfig {
        &self.config
    }

    /// Budget charged for collated batch tensors.
    pub fn budget(&self) -> &Budget {
        &self.budget
    }

    /// Current epoch number.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Number of samples in the dataset.
    pub fn sample_count(&self) -> usize {
        self.len
    }

    /// Number of batches yielded in one full epoch.
    pub fn batches_per_epoch(&self) -> usize {
        if self.config.drop_last {
            self.len / self.config.batch_size
        } else {
            self.len.div_ceil(self.config.batch_size)
        }
    }

    /// Current checkpoint cursor (`shard = epoch`, `token_index = position`).
    pub fn cursor(&self) -> DataCursor {
        DataCursor {
            shard: self.epoch,
            token_index: self.position as u64,
        }
    }

    /// Advance to the next epoch and reset the position to `0`.
    pub fn next_epoch(&mut self) -> Result<(), DatasetError> {
        self.epoch = self
            .epoch
            .checked_add(1)
            .ok_or_else(|| DatasetError::InvalidConfig {
                detail: "epoch counter overflows u64".to_string(),
            })?;
        self.position = 0;
        Ok(())
    }

    /// Set the epoch explicitly and reset the position to `0`.
    pub fn set_epoch(&mut self, epoch: u64) {
        self.epoch = epoch;
        self.position = 0;
    }

    /// Dataset index visited at `ordinal` in `epoch`.
    pub fn sample_index(&self, epoch: u64, ordinal: usize) -> Result<usize, DatasetError> {
        if ordinal >= self.len {
            return Err(DatasetError::IndexOutOfBounds {
                index: ordinal,
                len: self.len,
            });
        }
        if !self.config.shuffle || self.len <= 1 {
            return Ok(ordinal);
        }
        Ok(self.permute(epoch, ordinal as u64) as usize)
    }

    /// Fetch and collate the next mini-batch of the current epoch.
    ///
    /// Returns `None` once the current epoch is exhausted (respecting
    /// `drop_last`). On error, the cursor does not advance.
    pub fn next_batch(&mut self) -> Option<Result<C::Batch, DatasetError>> {
        let remaining = self.len.saturating_sub(self.position);
        if remaining == 0 || (self.config.drop_last && remaining < self.config.batch_size) {
            return None;
        }
        let count = self.config.batch_size.min(remaining);
        let mut items = Vec::with_capacity(count);
        for offset in 0..count {
            let ordinal = self.position + offset;
            let idx = match self.sample_index(self.epoch, ordinal) {
                Ok(i) => i,
                Err(e) => return Some(Err(e)),
            };
            match self.dataset.get(idx) {
                Ok(item) => items.push(item),
                Err(e) => return Some(Err(e)),
            }
        }
        match self.collate.collate(items, &self.budget) {
            Ok(batch) => {
                self.position += count;
                Some(Ok(batch))
            }
            Err(e) => Some(Err(e)),
        }
    }

    /// Bijection on `0..self.len` keyed by `(seed, epoch)` via 4-round Feistel
    /// cycle-walking with [`CounterRng`].
    fn permute(&self, epoch: u64, ordinal: u64) -> u64 {
        let keys = self.round_keys(epoch);
        let n = self.len as u64;
        let mut v = ordinal;
        loop {
            v = self.feistel(v, &keys);
            if v < n {
                return v;
            }
        }
    }

    fn round_keys(&self, epoch: u64) -> [u64; ROUNDS] {
        let mut rng = CounterRng::new(self.config.seed);
        rng.set_state(self.config.seed ^ epoch.wrapping_mul(EPOCH_STEP));
        let mut keys = [0u64; ROUNDS];
        for key in keys.iter_mut() {
            *key = rng.next_u64();
        }
        keys
    }

    fn feistel(&self, v: u64, keys: &[u64; ROUNDS]) -> u64 {
        let h = self.half_bits;
        let mask = (1u64 << h) - 1;
        let mut left = (v >> h) & mask;
        let mut right = v & mask;
        for &key in keys {
            let f = CounterRng::new(right ^ key).next_u64() & mask;
            let next = left ^ f;
            left = right;
            right = next;
        }
        (left << h) | right
    }
}

impl<D: Dataset, C: Collate<D::Item>> Iterator for DataLoader<D, C> {
    type Item = Result<C::Batch, DatasetError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_batch()
    }
}
