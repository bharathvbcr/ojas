//! Deterministic, [`Budget`]-aware prefetching [`DataLoader`] for both
//! random-access [`Dataset`] and streaming [`IterableDataset`] sources.
//!
//! - When `num_workers == 0`, batches are loaded and collated synchronously on
//!   the caller thread with zero background threads.
//! - When `num_workers > 0`, background worker threads prepare up to
//!   `prefetch_batches` ahead into a bounded reorder buffer keyed by monotonic
//!   batch sequence numbers, guaranteeing bit-identical batch ordering across
//!   all worker counts.
//! - Every sample receives a deterministic [`CounterRng`] seeded from
//!   `(seed, epoch, index)` via [`counter_stream`].
//! - All collated batches are charged to [`Budget`] (or `budget.child(cap)`
//!   when `max_prefetch_bytes` is configured). Workers hitting
//!   `CapacityExceeded` while earlier batches are still queued wait for the
//!   consumer to drain them rather than failing spuriously, while the worker
//!   for the next expected batch propagates `CapacityExceeded` immediately so
//!   deadlocks cannot occur.
//! - Dropping [`DataLoader`] signals shutdown, drops all queued prefetched
//!   batches (releasing their `Budget` reservations), and joins every worker
//!   thread cleanly.

use crate::dataset::{Dataset, IterableDataset, SampleIter, SamplePair, TargetSample, TensorBatch};
use crate::error::DataError;
use crate::rng::{counter_stream, CounterRng};
use ojas_core::{Budget, DataCursor, Tensor};
use std::collections::{BTreeMap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// Feistel rounds matching `ojas-data`'s O(1)-memory permutation (`sampler.rs`).
const FEISTEL_ROUNDS: usize = 4;
const EPOCH_STEP: u64 = 0xD1B5_4A32_D192_ED03;

/// Collates a slice of decoded samples into a single mini-batch charged to
/// `budget`.
///
/// Taking `&[Item]` allows background prefetch workers to retry collation
/// after transient [`Budget`] backpressure without re-reading items from disk.
pub trait Collate<Item>: Send + Sync {
    type Batch: Send;

    fn collate(&self, items: &[Item], budget: &Budget) -> Result<Self::Batch, DataError>;
}

/// Default collator that stacks [`SamplePair`]s into a [`Budget`]-charged
/// [`TensorBatch`].
#[derive(Clone, Copy, Debug, Default)]
pub struct TensorBatchCollate;

impl Collate<SamplePair> for TensorBatchCollate {
    type Batch = TensorBatch;

    fn collate(&self, items: &[SamplePair], budget: &Budget) -> Result<Self::Batch, DataError> {
        if items.is_empty() {
            return Err(DataError::new("TensorBatchCollate: empty batch"));
        }
        let batch_size = items.len();
        let x_sample_shape = &items[0].x_shape;
        let x_sample_len = items[0].x.len();

        let total_x = batch_size
            .checked_mul(x_sample_len)
            .ok_or_else(|| DataError::new("TensorBatchCollate: x element count overflows"))?;
        let mut x_flat = Vec::new();
        x_flat
            .try_reserve_exact(total_x)
            .map_err(|_| DataError::new("TensorBatchCollate: x staging allocation refused"))?;

        for (i, item) in items.iter().enumerate() {
            if item.x_shape != *x_sample_shape || item.x.len() != x_sample_len {
                return Err(DataError::new(format!(
                    "TensorBatchCollate: sample {i} x_shape {:?} (len {}) differs from sample 0 {:?} (len {})",
                    item.x_shape,
                    item.x.len(),
                    x_sample_shape,
                    x_sample_len
                )));
            }
            x_flat.extend_from_slice(&item.x);
        }

        let mut x_batch_shape = Vec::with_capacity(x_sample_shape.len() + 1);
        x_batch_shape.push(batch_size);
        x_batch_shape.extend_from_slice(x_sample_shape);
        let x = Tensor::from_f32(&x_flat, &x_batch_shape, budget)?;

        let y = match &items[0].y {
            TargetSample::None => {
                for (i, item) in items.iter().enumerate().skip(1) {
                    if !matches!(item.y, TargetSample::None) {
                        return Err(DataError::new(format!(
                            "TensorBatchCollate: sample {i} has target while sample 0 has None"
                        )));
                    }
                }
                None
            }
            TargetSample::F32 {
                values: first_vals,
                shape: y_sample_shape,
            } => {
                let y_sample_len = first_vals.len();
                let total_y = batch_size.checked_mul(y_sample_len).ok_or_else(|| {
                    DataError::new("TensorBatchCollate: y element count overflows")
                })?;
                let mut y_flat = Vec::new();
                y_flat.try_reserve_exact(total_y).map_err(|_| {
                    DataError::new("TensorBatchCollate: y staging allocation refused")
                })?;
                for (i, item) in items.iter().enumerate() {
                    match &item.y {
                        TargetSample::F32 { values, shape }
                            if shape == y_sample_shape && values.len() == y_sample_len =>
                        {
                            y_flat.extend_from_slice(values);
                        }
                        _ => {
                            return Err(DataError::new(format!(
                                "TensorBatchCollate: sample {i} target shape/dtype mismatch"
                            )));
                        }
                    }
                }
                let mut y_batch_shape = Vec::with_capacity(y_sample_shape.len() + 1);
                y_batch_shape.push(batch_size);
                y_batch_shape.extend_from_slice(y_sample_shape);
                Some(Tensor::from_f32(&y_flat, &y_batch_shape, budget)?)
            }
            TargetSample::U32 {
                values: first_vals,
                shape: y_sample_shape,
            } => {
                let y_sample_len = first_vals.len();
                let total_y = batch_size.checked_mul(y_sample_len).ok_or_else(|| {
                    DataError::new("TensorBatchCollate: y element count overflows")
                })?;
                let mut y_flat = Vec::new();
                y_flat.try_reserve_exact(total_y).map_err(|_| {
                    DataError::new("TensorBatchCollate: y staging allocation refused")
                })?;
                for (i, item) in items.iter().enumerate() {
                    match &item.y {
                        TargetSample::U32 { values, shape }
                            if shape == y_sample_shape && values.len() == y_sample_len =>
                        {
                            y_flat.extend_from_slice(values);
                        }
                        _ => {
                            return Err(DataError::new(format!(
                                "TensorBatchCollate: sample {i} target shape/dtype mismatch"
                            )));
                        }
                    }
                }
                let mut y_batch_shape = Vec::with_capacity(y_sample_shape.len() + 1);
                y_batch_shape.push(batch_size);
                y_batch_shape.extend_from_slice(y_sample_shape);
                Some(Tensor::from_u32(&y_flat, &y_batch_shape, budget)?)
            }
        };

        Ok(TensorBatch { x, y })
    }
}

/// Closure-backed custom [`Collate`] implementation.
pub struct FnCollate<F>(pub F);

impl<Item, B, F> Collate<Item> for FnCollate<F>
where
    B: Send,
    F: Fn(&[Item], &Budget) -> Result<B, DataError> + Send + Sync,
{
    type Batch = B;

    fn collate(&self, items: &[Item], budget: &Budget) -> Result<Self::Batch, DataError> {
        (self.0)(items, budget)
    }
}

/// Configuration for [`DataLoader`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DataLoaderConfig {
    /// Mini-batch size (must be `>= 1`).
    pub batch_size: usize,
    /// Number of background worker threads (`0` = synchronous on caller thread).
    pub num_workers: usize,
    /// Maximum number of batches prefetched ahead when `num_workers > 0`
    /// (must be `>= 1` when `num_workers > 0`).
    pub prefetch_batches: usize,
    /// Optional strict upper bound in bytes on live prefetched host memory.
    /// When `Some(cap)`, [`DataLoader`] charges batches to `budget.child(cap)`.
    pub max_prefetch_bytes: Option<u64>,
    /// Shuffle sample order per epoch (random-access [`Dataset`] only).
    pub shuffle: bool,
    /// Deterministic base seed for shuffling and per-sample [`CounterRng`].
    pub seed: u64,
    /// Drop the trailing incomplete batch of an epoch when `remaining < batch_size`.
    pub drop_last: bool,
}

impl DataLoaderConfig {
    /// Create a default configuration for `batch_size` (`num_workers: 0`,
    /// `prefetch_batches: 2`, `shuffle: false`, `seed: 0`, `drop_last: false`).
    pub fn new(batch_size: usize) -> Self {
        Self {
            batch_size,
            num_workers: 0,
            prefetch_batches: 2,
            max_prefetch_bytes: None,
            shuffle: false,
            seed: 0,
            drop_last: false,
        }
    }

    pub fn with_workers(mut self, num_workers: usize) -> Self {
        self.num_workers = num_workers;
        self
    }

    pub fn with_prefetch_batches(mut self, prefetch_batches: usize) -> Self {
        self.prefetch_batches = prefetch_batches;
        self
    }

    pub fn with_max_prefetch_bytes(mut self, max_prefetch_bytes: u64) -> Self {
        self.max_prefetch_bytes = Some(max_prefetch_bytes);
        self
    }

    pub fn with_shuffle(mut self, shuffle: bool) -> Self {
        self.shuffle = shuffle;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn with_drop_last(mut self, drop_last: bool) -> Self {
        self.drop_last = drop_last;
        self
    }

    fn validate(&self) -> Result<(), DataError> {
        if self.batch_size == 0 {
            return Err(DataError::new("DataLoader: batch_size must be >= 1"));
        }
        if self.num_workers > 0 && self.prefetch_batches == 0 {
            return Err(DataError::new(
                "DataLoader: prefetch_batches must be >= 1 when num_workers > 0",
            ));
        }
        if let Some(cap) = self.max_prefetch_bytes {
            if cap == 0 {
                return Err(DataError::new(
                    "DataLoader: max_prefetch_bytes must be >= 1 when set",
                ));
            }
        }
        Ok(())
    }
}

/// Deterministic O(1)-memory index schedule over `0..len`.
#[derive(Clone, Debug)]
struct RandomSchedule {
    len: usize,
    batch_size: usize,
    shuffle: bool,
    seed: u64,
    drop_last: bool,
    half_bits: u32,
    epoch: u64,
    pos: usize,
}

#[derive(Debug)]
struct BatchSpec {
    epoch: u64,
    indices: Vec<usize>,
    next_cursor: DataCursor,
}

impl RandomSchedule {
    fn new(len: usize, config: DataLoaderConfig, cursor: DataCursor) -> Result<Self, DataError> {
        if len == 0 {
            return Err(DataError::new("DataLoader: dataset is empty"));
        }
        if config.drop_last && len < config.batch_size {
            return Err(DataError::new(format!(
                "DataLoader: drop_last is set but dataset len {len} < batch_size {}",
                config.batch_size
            )));
        }
        if cursor.token_index >= len as u64 {
            return Err(DataError::new(format!(
                "DataLoader: cursor token_index {} out of bounds for dataset len {len}",
                cursor.token_index
            )));
        }
        let n = len as u64;
        let bits = u64::BITS - (n - 1).leading_zeros();
        let half_bits = bits.div_ceil(2).max(1);
        let mut sched = Self {
            len,
            batch_size: config.batch_size,
            shuffle: config.shuffle,
            seed: config.seed,
            drop_last: config.drop_last,
            half_bits,
            epoch: cursor.shard,
            pos: cursor.token_index as usize,
        };
        sched.normalize_cursor()?;
        Ok(sched)
    }

    fn cursor(&self) -> DataCursor {
        DataCursor {
            shard: self.epoch,
            token_index: self.pos as u64,
        }
    }

    fn normalize_cursor(&mut self) -> Result<(), DataError> {
        let left = self.len - self.pos;
        if left == 0 || (self.drop_last && left < self.batch_size) {
            self.epoch = self
                .epoch
                .checked_add(1)
                .ok_or_else(|| DataError::new("DataLoader: epoch counter overflows"))?;
            self.pos = 0;
        }
        Ok(())
    }

    fn next_batch_spec(&mut self) -> Result<BatchSpec, DataError> {
        let epoch = self.epoch;
        let count = self.batch_size.min(self.len - self.pos);
        let mut indices = Vec::with_capacity(count);
        for k in 0..count {
            let ordinal = (self.pos + k) as u64;
            let idx = if self.shuffle {
                feistel_permute(self.seed, epoch, ordinal, self.len as u64, self.half_bits) as usize
            } else {
                self.pos + k
            };
            indices.push(idx);
        }
        self.pos += count;
        self.normalize_cursor()?;
        Ok(BatchSpec {
            epoch,
            indices,
            next_cursor: self.cursor(),
        })
    }
}

fn feistel_permute(seed: u64, epoch: u64, ordinal: u64, len: u64, half_bits: u32) -> u64 {
    let mut rng = CounterRng::new(seed);
    rng.set_state(seed ^ epoch.wrapping_mul(EPOCH_STEP));
    let mut keys = [0u64; FEISTEL_ROUNDS];
    for key in &mut keys {
        *key = rng.next_u64();
    }
    let mask = (1u64 << half_bits) - 1;
    let mut v = ordinal;
    loop {
        let mut left = (v >> half_bits) & mask;
        let mut right = v & mask;
        for &key in &keys {
            let f = CounterRng::new(right ^ key).next_u64() & mask;
            let next = left ^ f;
            left = right;
            right = next;
        }
        v = (left << half_bits) | right;
        if v < len {
            return v;
        }
    }
}

struct ReadySlot<B> {
    next_cursor: DataCursor,
    result: Result<B, DataError>,
}

struct ReorderState<B> {
    next_expected_seq: u64,
    next_collate_seq: u64,
    waiting_seq: Option<u64>,
    ready: BTreeMap<u64, ReadySlot<B>>,
    shutdown: bool,
}

/// Shared synchronization primitives for async worker pools.
struct AsyncCore<B, Q> {
    state: Mutex<(ReorderState<B>, Q)>,
    task_cv: Condvar,
    ready_cv: Condvar,
}

fn lock_unpoison<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

struct RandomQueue {
    schedule: RandomSchedule,
    next_dispatch_seq: u64,
    max_in_flight: u64,
}

struct RawBatchTask<Item> {
    seq_no: u64,
    next_cursor: DataCursor,
    items: Result<Vec<Item>, DataError>,
}

struct IterableQueue<Item> {
    pending: VecDeque<RawBatchTask<Item>>,
    next_dispatch_seq: u64,
    max_in_flight: u64,
}

/// Internal driver backing [`DataLoader`].
trait LoaderDriver<B: Send>: Send {
    fn next_batch(&mut self) -> Result<(B, DataCursor), DataError>;
    fn shutdown(&mut self);
}

struct SyncRandomDriver<D, C> {
    dataset: Arc<D>,
    collator: Arc<C>,
    budget: Budget,
    schedule: RandomSchedule,
}

impl<D, C> LoaderDriver<C::Batch> for SyncRandomDriver<D, C>
where
    D: Dataset + 'static,
    C: Collate<D::Item> + 'static,
{
    fn next_batch(&mut self) -> Result<(C::Batch, DataCursor), DataError> {
        let mut temp_sched = self.schedule.clone();
        let spec = temp_sched.next_batch_spec()?;
        let mut items = Vec::with_capacity(spec.indices.len());
        for &idx in &spec.indices {
            let mut rng = counter_stream(self.schedule.seed, spec.epoch, idx as u64);
            items.push(self.dataset.get(idx, &mut rng)?);
        }
        let batch = self.collator.collate(&items, &self.budget)?;
        self.schedule = temp_sched;
        Ok((batch, spec.next_cursor))
    }

    fn shutdown(&mut self) {}
}

struct AsyncRandomDriver<B: Send> {
    core: Arc<AsyncCore<B, RandomQueue>>,
    workers: Vec<JoinHandle<()>>,
}

impl<B: Send + 'static> AsyncRandomDriver<B> {
    fn spawn<D, C>(
        dataset: Arc<D>,
        collator: Arc<C>,
        budget: Budget,
        config: DataLoaderConfig,
        schedule: RandomSchedule,
    ) -> Self
    where
        D: Dataset + 'static,
        C: Collate<D::Item, Batch = B> + 'static,
    {
        let core = Arc::new(AsyncCore {
            state: Mutex::new((
                ReorderState {
                    next_expected_seq: 0,
                    next_collate_seq: 0,
                    waiting_seq: None,
                    ready: BTreeMap::new(),
                    shutdown: false,
                },
                RandomQueue {
                    schedule,
                    next_dispatch_seq: 0,
                    max_in_flight: config.prefetch_batches as u64,
                },
            )),
            task_cv: Condvar::new(),
            ready_cv: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(config.num_workers);
        for _ in 0..config.num_workers {
            let core_w = Arc::clone(&core);
            let ds = Arc::clone(&dataset);
            let col = Arc::clone(&collator);
            let bdg = budget.clone();
            let seed = config.seed;
            workers.push(thread::spawn(move || loop {
                let (seq_no, spec_res, fallback_cursor) = {
                    let mut guard = lock_unpoison(&core_w.state);
                    while !guard.0.shutdown
                        && guard
                            .1
                            .next_dispatch_seq
                            .saturating_sub(guard.0.next_expected_seq)
                            >= guard.1.max_in_flight
                    {
                        guard = core_w
                            .task_cv
                            .wait(guard)
                            .unwrap_or_else(|e| e.into_inner());
                    }
                    if guard.0.shutdown {
                        return;
                    }
                    let seq = guard.1.next_dispatch_seq;
                    guard.1.next_dispatch_seq += 1;
                    let fallback = guard.1.schedule.cursor();
                    let spec = guard.1.schedule.next_batch_spec();
                    (seq, spec, fallback)
                };

                let (next_cursor, result) = match spec_res {
                    Err(err) => (fallback_cursor, Err(err)),
                    Ok(spec) => {
                        let loaded = catch_unwind(AssertUnwindSafe(|| {
                            let mut items = Vec::with_capacity(spec.indices.len());
                            for &idx in &spec.indices {
                                let mut rng = counter_stream(seed, spec.epoch, idx as u64);
                                items.push(ds.get(idx, &mut rng)?);
                            }
                            Ok::<Vec<D::Item>, DataError>(items)
                        }));
                        let items_res = match loaded {
                            Ok(r) => r,
                            Err(_) => Err(DataError::new(
                                "DataLoader: worker panicked while reading dataset sample",
                            )),
                        };
                        let batch_res = match items_res {
                            Err(err) => Err(err),
                            Ok(items) => collate_with_backpressure(
                                &core_w,
                                seq_no,
                                &items,
                                col.as_ref(),
                                &bdg,
                            ),
                        };
                        (spec.next_cursor, batch_res)
                    }
                };

                let mut guard = lock_unpoison(&core_w.state);
                while !guard.0.shutdown && guard.0.next_collate_seq != seq_no {
                    guard = core_w
                        .task_cv
                        .wait(guard)
                        .unwrap_or_else(|e| e.into_inner());
                }
                if guard.0.shutdown {
                    drop(result);
                    return;
                }
                guard.0.next_collate_seq += 1;
                guard.0.ready.insert(
                    seq_no,
                    ReadySlot {
                        next_cursor,
                        result,
                    },
                );
                core_w.task_cv.notify_all();
                core_w.ready_cv.notify_all();
            }));
        }

        Self { core, workers }
    }
}

impl<B: Send> LoaderDriver<B> for AsyncRandomDriver<B> {
    fn next_batch(&mut self) -> Result<(B, DataCursor), DataError> {
        let slot = {
            let mut guard = lock_unpoison(&self.core.state);
            loop {
                let expected = guard.0.next_expected_seq;
                if let Some(slot) = guard.0.ready.remove(&expected) {
                    guard.0.waiting_seq = None;
                    guard.0.next_expected_seq += 1;
                    self.core.task_cv.notify_all();
                    break slot;
                }
                if guard.0.shutdown {
                    guard.0.waiting_seq = None;
                    return Err(DataError::new("DataLoader: loader has been shut down"));
                }
                guard.0.waiting_seq = Some(expected);
                self.core.task_cv.notify_all();
                guard = self
                    .core
                    .ready_cv
                    .wait(guard)
                    .unwrap_or_else(|e| e.into_inner());
            }
        };
        slot.result.map(|batch| (batch, slot.next_cursor))
    }

    fn shutdown(&mut self) {
        {
            let mut guard = lock_unpoison(&self.core.state);
            guard.0.shutdown = true;
            guard.0.ready.clear();
            self.core.task_cv.notify_all();
            self.core.ready_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

struct SyncIterableDriver<D: IterableDataset, C> {
    dataset: Arc<D>,
    collator: Arc<C>,
    budget: Budget,
    config: DataLoaderConfig,
    epoch: u64,
    ordinal: u64,
    current_iter: Option<SampleIter<D::Item>>,
    _marker: std::marker::PhantomData<D::Item>,
}

fn collate_with_backpressure<Item, B, C, Q>(
    core: &AsyncCore<B, Q>,
    seq_no: u64,
    items: &[Item],
    collator: &C,
    budget: &Budget,
) -> Result<B, DataError>
where
    B: Send,
    C: Collate<Item, Batch = B>,
{
    // Wait until it is this batch's turn to reserve Budget so future batches
    // can never starve `next_expected_seq` under tight Budget caps.
    {
        let mut guard = lock_unpoison(&core.state);
        while !guard.0.shutdown && guard.0.next_collate_seq != seq_no {
            guard = core.task_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        if guard.0.shutdown {
            return Err(DataError::new("DataLoader: shut down"));
        }
    }

    loop {
        let consumer_waiting_on_me = {
            let guard = lock_unpoison(&core.state);
            if guard.0.shutdown {
                return Err(DataError::new("DataLoader: shut down"));
            }
            guard.0.waiting_seq == Some(seq_no)
        };
        let res = catch_unwind(AssertUnwindSafe(|| collator.collate(items, budget)));
        match res {
            Ok(Ok(batch)) => return Ok(batch),
            Ok(Err(err)) if err.is_capacity_exceeded() => {
                let guard = lock_unpoison(&core.state);
                if guard.0.shutdown {
                    return Err(DataError::new("DataLoader: shut down"));
                }
                if consumer_waiting_on_me {
                    // The consumer was already blocked inside `next_batch()`
                    // waiting for `seq_no` before this `collate` attempt began,
                    // and `ready` is guaranteed empty because
                    // `next_collate_seq == seq_no == next_expected_seq`.
                    // Fail immediately instead of deadlocking.
                    return Err(err);
                }
                if guard.0.waiting_seq == Some(seq_no) {
                    // The consumer started waiting for `seq_no` while our
                    // previous `collate` attempt was running against stale
                    // budget usage from earlier batches. Retry immediately.
                    drop(guard);
                    continue;
                }
                let (guard, _) = core
                    .task_cv
                    .wait_timeout(guard, Duration::from_millis(2))
                    .unwrap_or_else(|e| e.into_inner());
                drop(guard);
            }
            Ok(Err(err)) => return Err(err),
            Err(_) => {
                return Err(DataError::new(
                    "DataLoader: worker panicked during batch collation",
                ));
            }
        }
    }
}

/// Pulls the next batch of raw items from an [`IterableDataset`] iterator,
/// advancing epochs cleanly and respecting `drop_last`.
fn pull_iterable_batch<D: IterableDataset>(
    dataset: &D,
    config: DataLoaderConfig,
    epoch: &mut u64,
    ordinal: &mut u64,
    iter_slot: &mut Option<SampleIter<D::Item>>,
) -> Result<(Vec<D::Item>, DataCursor), DataError> {
    let mut empty_epochs = 0u8;
    loop {
        if iter_slot.is_none() {
            *iter_slot = Some(dataset.iter_epoch(*epoch, *ordinal, config.seed)?);
        }
        let iter = iter_slot.as_mut().expect("iterator initialized");
        let mut items = Vec::with_capacity(config.batch_size);
        let mut hit_eof = false;

        while items.len() < config.batch_size {
            match iter.next() {
                Some(Ok(item)) => {
                    items.push(item);
                    *ordinal += 1;
                }
                Some(Err(err)) => {
                    return Err(err);
                }
                None => {
                    hit_eof = true;
                    break;
                }
            }
        }

        if !hit_eof {
            let next_cursor = DataCursor {
                shard: *epoch,
                token_index: *ordinal,
            };
            return Ok((items, next_cursor));
        }

        // Reached end of epoch.
        *iter_slot = None;
        let next_epoch = epoch
            .checked_add(1)
            .ok_or_else(|| DataError::new("DataLoader: epoch counter overflows"))?;
        *epoch = next_epoch;
        *ordinal = 0;

        if !items.is_empty() && !config.drop_last {
            let next_cursor = DataCursor {
                shard: *epoch,
                token_index: 0,
            };
            return Ok((items, next_cursor));
        }

        if items.is_empty() {
            empty_epochs += 1;
            if empty_epochs >= 2 {
                return Err(DataError::new(
                    "DataLoader: iterable dataset yielded no samples in an epoch",
                ));
            }
        } else if config.drop_last {
            // Dropped trailing partial batch; check if whole epoch had < batch_size.
            empty_epochs += 1;
            if empty_epochs >= 2 {
                return Err(DataError::new(
                    "DataLoader: drop_last is set but iterable dataset has fewer samples than batch_size",
                ));
            }
        }
    }
}

impl<D, C> LoaderDriver<C::Batch> for SyncIterableDriver<D, C>
where
    D: IterableDataset + 'static,
    C: Collate<D::Item> + 'static,
{
    fn next_batch(&mut self) -> Result<(C::Batch, DataCursor), DataError> {
        let mut epoch = self.epoch;
        let mut ordinal = self.ordinal;
        let (items, next_cursor) = pull_iterable_batch(
            self.dataset.as_ref(),
            self.config,
            &mut epoch,
            &mut ordinal,
            &mut self.current_iter,
        )?;
        let batch = self.collator.collate(&items, &self.budget)?;
        self.epoch = epoch;
        self.ordinal = ordinal;
        Ok((batch, next_cursor))
    }

    fn shutdown(&mut self) {
        self.current_iter = None;
    }
}

struct AsyncIterableDriver<Item: Send, B: Send> {
    core: Arc<AsyncCore<B, IterableQueue<Item>>>,
    producer: Option<JoinHandle<()>>,
    workers: Vec<JoinHandle<()>>,
}

impl<Item: Send + 'static, B: Send + 'static> AsyncIterableDriver<Item, B> {
    fn spawn<D, C>(
        dataset: Arc<D>,
        collator: Arc<C>,
        budget: Budget,
        config: DataLoaderConfig,
        cursor: DataCursor,
    ) -> Self
    where
        D: IterableDataset<Item = Item> + 'static,
        C: Collate<Item, Batch = B> + 'static,
    {
        let core = Arc::new(AsyncCore {
            state: Mutex::new((
                ReorderState {
                    next_expected_seq: 0,
                    next_collate_seq: 0,
                    waiting_seq: None,
                    ready: BTreeMap::new(),
                    shutdown: false,
                },
                IterableQueue {
                    pending: VecDeque::new(),
                    next_dispatch_seq: 0,
                    max_in_flight: config.prefetch_batches as u64,
                },
            )),
            task_cv: Condvar::new(),
            ready_cv: Condvar::new(),
        });

        // Producer thread streams raw batches into bounded `pending` queue.
        let core_p = Arc::clone(&core);
        let ds_p = Arc::clone(&dataset);
        let producer = thread::spawn(move || {
            let mut epoch = cursor.shard;
            let mut ordinal = cursor.token_index;
            let mut iter_slot = None;
            loop {
                let seq_no = {
                    let mut guard = lock_unpoison(&core_p.state);
                    while !guard.0.shutdown
                        && guard
                            .1
                            .next_dispatch_seq
                            .saturating_sub(guard.0.next_expected_seq)
                            >= guard.1.max_in_flight
                    {
                        guard = core_p
                            .task_cv
                            .wait(guard)
                            .unwrap_or_else(|e| e.into_inner());
                    }
                    if guard.0.shutdown {
                        return;
                    }
                    let seq = guard.1.next_dispatch_seq;
                    guard.1.next_dispatch_seq += 1;
                    seq
                };

                let pulled = catch_unwind(AssertUnwindSafe(|| {
                    pull_iterable_batch(
                        ds_p.as_ref(),
                        config,
                        &mut epoch,
                        &mut ordinal,
                        &mut iter_slot,
                    )
                }));

                let task = match pulled {
                    Ok(Ok((items, next_cursor))) => RawBatchTask {
                        seq_no,
                        next_cursor,
                        items: Ok(items),
                    },
                    Ok(Err(err)) => RawBatchTask {
                        seq_no,
                        next_cursor: DataCursor {
                            shard: epoch,
                            token_index: ordinal,
                        },
                        items: Err(err),
                    },
                    Err(_) => RawBatchTask {
                        seq_no,
                        next_cursor: DataCursor {
                            shard: epoch,
                            token_index: ordinal,
                        },
                        items: Err(DataError::new(
                            "DataLoader: producer panicked while streaming IterableDataset",
                        )),
                    },
                };

                let mut guard = lock_unpoison(&core_p.state);
                if guard.0.shutdown {
                    return;
                }
                guard.1.pending.push_back(task);
                core_p.task_cv.notify_all();
            }
        });

        let mut workers = Vec::with_capacity(config.num_workers);
        for _ in 0..config.num_workers {
            let core_w = Arc::clone(&core);
            let col = Arc::clone(&collator);
            let bdg = budget.clone();
            workers.push(thread::spawn(move || loop {
                let task = {
                    let mut guard = lock_unpoison(&core_w.state);
                    while !guard.0.shutdown && guard.1.pending.is_empty() {
                        guard = core_w
                            .task_cv
                            .wait(guard)
                            .unwrap_or_else(|e| e.into_inner());
                    }
                    if guard.0.shutdown {
                        return;
                    }
                    match guard.1.pending.pop_front() {
                        Some(t) => t,
                        None => continue,
                    }
                };

                let result = match task.items {
                    Err(err) => Err(err),
                    Ok(items) => {
                        collate_with_backpressure(&core_w, task.seq_no, &items, col.as_ref(), &bdg)
                    }
                };

                let mut guard = lock_unpoison(&core_w.state);
                while !guard.0.shutdown && guard.0.next_collate_seq != task.seq_no {
                    guard = core_w
                        .task_cv
                        .wait(guard)
                        .unwrap_or_else(|e| e.into_inner());
                }
                if guard.0.shutdown {
                    drop(result);
                    return;
                }
                guard.0.next_collate_seq += 1;
                guard.0.ready.insert(
                    task.seq_no,
                    ReadySlot {
                        next_cursor: task.next_cursor,
                        result,
                    },
                );
                core_w.task_cv.notify_all();
                core_w.ready_cv.notify_all();
            }));
        }

        Self {
            core,
            producer: Some(producer),
            workers,
        }
    }
}

impl<Item: Send, B: Send> LoaderDriver<B> for AsyncIterableDriver<Item, B> {
    fn next_batch(&mut self) -> Result<(B, DataCursor), DataError> {
        let slot = {
            let mut guard = lock_unpoison(&self.core.state);
            loop {
                let expected = guard.0.next_expected_seq;
                if let Some(slot) = guard.0.ready.remove(&expected) {
                    guard.0.waiting_seq = None;
                    guard.0.next_expected_seq += 1;
                    self.core.task_cv.notify_all();
                    break slot;
                }
                if guard.0.shutdown {
                    guard.0.waiting_seq = None;
                    return Err(DataError::new("DataLoader: loader has been shut down"));
                }
                guard.0.waiting_seq = Some(expected);
                self.core.task_cv.notify_all();
                guard = self
                    .core
                    .ready_cv
                    .wait(guard)
                    .unwrap_or_else(|e| e.into_inner());
            }
        };
        slot.result.map(|batch| (batch, slot.next_cursor))
    }

    fn shutdown(&mut self) {
        {
            let mut guard = lock_unpoison(&self.core.state);
            guard.0.shutdown = true;
            guard.0.ready.clear();
            guard.1.pending.clear();
            self.core.task_cv.notify_all();
            self.core.ready_cv.notify_all();
        }
        if let Some(handle) = self.producer.take() {
            let _ = handle.join();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Deterministic, [`Budget`]-charged prefetching mini-batch loader.
pub struct DataLoader<B: Send = TensorBatch> {
    driver: Box<dyn LoaderDriver<B>>,
    budget: Budget,
    config: DataLoaderConfig,
    cursor: DataCursor,
}

impl<B: Send + 'static> DataLoader<B> {
    /// Construct a `DataLoader` over a random-access [`Dataset`] starting at
    /// `DataCursor::default()` (epoch 0, sample 0).
    pub fn new<D, C>(
        dataset: Arc<D>,
        collator: Arc<C>,
        budget: Budget,
        config: DataLoaderConfig,
    ) -> Result<Self, DataError>
    where
        D: Dataset + 'static,
        C: Collate<D::Item, Batch = B> + 'static,
    {
        Self::resume(dataset, collator, budget, config, DataCursor::default())
    }

    /// Resume a `DataLoader` over a random-access [`Dataset`] from `cursor`.
    pub fn resume<D, C>(
        dataset: Arc<D>,
        collator: Arc<C>,
        budget: Budget,
        config: DataLoaderConfig,
        cursor: DataCursor,
    ) -> Result<Self, DataError>
    where
        D: Dataset + 'static,
        C: Collate<D::Item, Batch = B> + 'static,
    {
        config.validate()?;
        let schedule = RandomSchedule::new(dataset.len(), config, cursor)?;
        let effective_cursor = schedule.cursor();
        let prefetch_budget = match config.max_prefetch_bytes {
            Some(cap) => budget.child(cap),
            None => budget,
        };
        let driver: Box<dyn LoaderDriver<B>> = if config.num_workers == 0 {
            Box::new(SyncRandomDriver {
                dataset,
                collator,
                budget: prefetch_budget.clone(),
                schedule,
            })
        } else {
            Box::new(AsyncRandomDriver::spawn(
                dataset,
                collator,
                prefetch_budget.clone(),
                config,
                schedule,
            ))
        };
        Ok(Self {
            driver,
            budget: prefetch_budget,
            config,
            cursor: effective_cursor,
        })
    }

    /// Construct a `DataLoader` over a streaming [`IterableDataset`] starting
    /// at `DataCursor::default()`.
    pub fn from_iterable<D, C>(
        dataset: Arc<D>,
        collator: Arc<C>,
        budget: Budget,
        config: DataLoaderConfig,
    ) -> Result<Self, DataError>
    where
        D: IterableDataset + 'static,
        C: Collate<D::Item, Batch = B> + 'static,
    {
        Self::resume_iterable(dataset, collator, budget, config, DataCursor::default())
    }

    /// Resume a `DataLoader` over a streaming [`IterableDataset`] from `cursor`.
    pub fn resume_iterable<D, C>(
        dataset: Arc<D>,
        collator: Arc<C>,
        budget: Budget,
        config: DataLoaderConfig,
        cursor: DataCursor,
    ) -> Result<Self, DataError>
    where
        D: IterableDataset + 'static,
        C: Collate<D::Item, Batch = B> + 'static,
    {
        config.validate()?;
        let prefetch_budget = match config.max_prefetch_bytes {
            Some(cap) => budget.child(cap),
            None => budget,
        };
        let driver: Box<dyn LoaderDriver<B>> = if config.num_workers == 0 {
            Box::new(SyncIterableDriver {
                dataset,
                collator,
                budget: prefetch_budget.clone(),
                config,
                epoch: cursor.shard,
                ordinal: cursor.token_index,
                current_iter: None,
                _marker: std::marker::PhantomData,
            })
        } else {
            Box::new(AsyncIterableDriver::spawn(
                dataset,
                collator,
                prefetch_budget.clone(),
                config,
                cursor,
            ))
        };
        Ok(Self {
            driver,
            budget: prefetch_budget,
            config,
            cursor,
        })
    }

    /// Fetch the next mini-batch in deterministic sequence order.
    ///
    /// On error, [`Self::cursor`] does not advance.
    pub fn next_batch(&mut self) -> Result<B, DataError> {
        let (batch, next_cursor) = self.driver.next_batch()?;
        self.cursor = next_cursor;
        Ok(batch)
    }

    /// Position where the next [`Self::next_batch`] call will start.
    ///
    /// Identical across worker counts (`num_workers == 0` vs `num_workers > 0`)
    /// regardless of how many batches background workers have prefetched ahead.
    pub fn cursor(&self) -> DataCursor {
        self.cursor
    }

    /// The [`Budget`] charged by prefetched batches (either the caller's budget
    /// or its `max_prefetch_bytes` child).
    pub fn budget(&self) -> &Budget {
        &self.budget
    }

    /// Active [`DataLoaderConfig`].
    pub fn config(&self) -> DataLoaderConfig {
        self.config
    }
}

impl<B: Send> Drop for DataLoader<B> {
    fn drop(&mut self) {
        self.driver.shutdown();
    }
}
