//! Seeded, epoch-based `(x, y)` batches over a [`TokenBin`].
//!
//! Windows do not overlap. Window `k` covers tokens `[k*T, k*T + T]`
//! (`T + 1` tokens: `x` is the first `T`, `y` the last `T`), for
//! `k < W = (len - 1) / T`. Each epoch visits every window exactly once,
//! in an order that is a pseudorandom permutation of `0..W` keyed by
//! `(seed, epoch)` through [`CounterRng`]. A batch takes the next `B`
//! windows of that stream and continues into the next epoch when one ends,
//! so the window sequence does not depend on `B`.
//!
//! The permutation is a 4-round Feistel network on the smallest even
//! number of bits covering `W`, cycle-walked back into `0..W`. It needs no
//! per-epoch table, so a cursor resumes in O(1) memory whatever `W` is.
//!
//! Resume uses [`DataCursor`] from the checkpoint schema: `shard` is the
//! epoch and `token_index` is the ordinal of the next window inside that
//! epoch (not a token offset). The seed, `T` and `B` are configuration, not
//! cursor state; resuming with a different seed or `T` is a different
//! stream.
//!
//! nanolab's `Batcher.batch` samples starts uniformly with replacement
//! (`torch.randint`), overlapping and with no epochs. This sampler is the
//! without-replacement, exactly-once alternative; it does not reproduce
//! torch's stream.
//!
//! The checkpoint's `rng_state` is [`SamplerRngState`]: the permutation's
//! identity and key, so a resume can refuse a stream it would not reproduce.

use crate::error::DataError;
use crate::rng::CounterRng;
use crate::tokens::TokenBin;
use ojas_core::{Budget, DataCursor, Reservation};
use std::borrow::Cow;
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread::{self, JoinHandle};

/// Feistel rounds. Four rounds of a keyed bijection give a pseudorandom
/// permutation (Luby-Rackoff); the round function is SplitMix64.
const ROUNDS: usize = 4;

/// Per-epoch key spacing, an odd 64-bit constant (the SplitMix64 gamma's
/// sibling from Steele et al.), so `(seed, epoch)` pairs do not collide by
/// simple addition.
const EPOCH_STEP: u64 = 0xD1B5_4A32_D192_ED03;

/// Version of the [`SamplerRngState`] byte layout.
pub const RNG_STATE_VERSION: u32 = 1;

/// Generator tag of the permutation [`BatchSampler`] runs today:
/// `ROUNDS`-round Feistel, SplitMix64 ([`CounterRng`]) round function and
/// keys, `EPOCH_STEP` epoch spacing, cycle-walked into `0..W`. Any change
/// that moves a window start for the same `(seed, W, epoch, ordinal)` needs
/// a new tag; `permutation_is_pinned` in the tests holds this one fixed.
pub const RNG_GENERATOR_FEISTEL4_SPLITMIX64: u32 = 1;

/// Encoded length of [`SamplerRngState`].
pub const RNG_STATE_BYTES: usize = 16;

/// The sampler's random state as stored in a checkpoint's `rng_state`.
///
/// The sampler draws nothing as it runs: its order is a keyed permutation of
/// `(seed, epoch, ordinal)`, and the checkpoint's `data_cursor` holds the
/// epoch and ordinal. What remains is which permutation and which key:
///
/// | Bytes | Type | Field |
/// | :--- | :--- | :--- |
/// | `0..4` | `u32` LE | version, [`RNG_STATE_VERSION`] |
/// | `4..8` | `u32` LE | generator, [`RNG_GENERATOR_FEISTEL4_SPLITMIX64`] |
/// | `8..16` | `u64` LE | seed ([`SamplerConfig::seed`]) |
///
/// Any other length, version or generator is refused, never migrated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplerRngState {
    pub seed: u64,
}

impl SamplerRngState {
    pub fn encode(&self) -> [u8; RNG_STATE_BYTES] {
        let mut out = [0u8; RNG_STATE_BYTES];
        out[0..4].copy_from_slice(&RNG_STATE_VERSION.to_le_bytes());
        out[4..8].copy_from_slice(&RNG_GENERATOR_FEISTEL4_SPLITMIX64.to_le_bytes());
        out[8..16].copy_from_slice(&self.seed.to_le_bytes());
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, DataError> {
        let bytes: &[u8; RNG_STATE_BYTES] = bytes.try_into().map_err(|_| {
            DataError::new(format!(
                "rng_state: {} bytes, the v{RNG_STATE_VERSION} layout is {RNG_STATE_BYTES}",
                bytes.len()
            ))
        })?;
        let word = |at: usize| {
            let mut w = [0u8; 4];
            w.copy_from_slice(&bytes[at..at + 4]);
            u32::from_le_bytes(w)
        };
        let version = word(0);
        if version != RNG_STATE_VERSION {
            return Err(DataError::new(format!(
                "rng_state: version {version}, expected {RNG_STATE_VERSION}"
            )));
        }
        let generator = word(4);
        if generator != RNG_GENERATOR_FEISTEL4_SPLITMIX64 {
            return Err(DataError::new(format!(
                "rng_state: generator {generator}, this sampler is \
                 {RNG_GENERATOR_FEISTEL4_SPLITMIX64}"
            )));
        }
        let mut seed = [0u8; 8];
        seed.copy_from_slice(&bytes[8..16]);
        Ok(Self {
            seed: u64::from_le_bytes(seed),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SamplerConfig {
    /// `T`, tokens per row of `x` and of `y`.
    pub seq_len: usize,
    /// `B`, rows per batch.
    pub batch: usize,
    pub seed: u64,
}

/// One batch, row-major `[batch, seq_len]`. `y[r][i] == x[r][i + 1]` for
/// `i < seq_len - 1`, and `y[r][seq_len - 1]` is the token after the window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Batch {
    pub x: Vec<u32>,
    pub y: Vec<u32>,
    pub batch: usize,
    pub seq_len: usize,
}

#[derive(Debug)]
pub struct BatchSampler<'a> {
    bin: Cow<'a, TokenBin>,
    cfg: SamplerConfig,
    windows: u64,
    /// Bits per Feistel half.
    half_bits: u32,
    epoch: u64,
    ordinal: u64,
    /// One window of `seq_len + 1` ids, and the raw file bytes behind it, reused by every
    /// row of every batch so `next_batch` allocates the same number of times at any `B`.
    row: Vec<u32>,
    raw: Vec<u8>,
}

impl<'a> BatchSampler<'a> {
    /// Start at epoch 0, window 0. Refuses `T == 0`, `B == 0`, and a bin
    /// with fewer than `T + 1` tokens.
    pub fn new(bin: &'a TokenBin, cfg: SamplerConfig) -> Result<Self, DataError> {
        Self::resume(bin, cfg, DataCursor::default())
    }

    /// Continue from `cursor`. `cursor.token_index` must be below
    /// [`Self::windows_per_epoch`].
    pub fn resume(
        bin: &'a TokenBin,
        cfg: SamplerConfig,
        cursor: DataCursor,
    ) -> Result<Self, DataError> {
        Self::build(Cow::Borrowed(bin), cfg, cursor)
    }

    fn build(
        bin: Cow<'a, TokenBin>,
        cfg: SamplerConfig,
        cursor: DataCursor,
    ) -> Result<Self, DataError> {
        if cfg.seq_len == 0 || cfg.batch == 0 {
            return Err(DataError::new(format!(
                "sampler: seq_len {} and batch {} must be non-zero",
                cfg.seq_len, cfg.batch
            )));
        }
        let t = u64::try_from(cfg.seq_len)
            .map_err(|_| DataError::new("sampler: seq_len exceeds u64"))?;
        let need = t
            .checked_add(1)
            .ok_or_else(|| DataError::new("sampler: seq_len + 1 overflows"))?;
        if bin.len() < need {
            return Err(DataError::new(format!(
                "sampler: a window needs {need} tokens, the bin has {}",
                bin.len()
            )));
        }
        // Row buffers are allocated per batch; refuse sizes that cannot be.
        cfg.batch
            .checked_mul(cfg.seq_len)
            .and_then(|n| n.checked_add(cfg.seq_len))
            .ok_or_else(|| DataError::new("sampler: batch * seq_len overflows"))?;
        let windows = (bin.len() - 1) / t;
        if cursor.token_index >= windows {
            return Err(DataError::new(format!(
                "sampler: cursor window {} is past the {windows} windows of an epoch",
                cursor.token_index
            )));
        }
        let bits = u64::BITS - (windows - 1).leading_zeros();
        let half_bits = bits.div_ceil(2).max(1);
        let row_len = cfg
            .seq_len
            .checked_add(1)
            .ok_or_else(|| DataError::new("sampler: seq_len + 1 overflows"))?;
        let mut row = Vec::new();
        row.try_reserve_exact(row_len)
            .map_err(|_| DataError::new("sampler: allocation of the row buffer refused"))?;
        row.resize(row_len, 0);
        Ok(Self {
            bin,
            cfg,
            windows,
            half_bits,
            epoch: cursor.shard,
            ordinal: cursor.token_index,
            row,
            raw: Vec::new(),
        })
    }

    /// `W`, the windows in one epoch.
    pub fn windows_per_epoch(&self) -> u64 {
        self.windows
    }

    /// Where the next batch starts. Store it in the checkpoint.
    pub fn cursor(&self) -> DataCursor {
        DataCursor {
            shard: self.epoch,
            token_index: self.ordinal,
        }
    }

    /// Move the cursor to `cursor` in O(1) without reallocating the scratch buffers.
    /// Refuses `cursor.token_index >= windows_per_epoch`.
    pub fn reposition(&mut self, cursor: DataCursor) -> Result<(), DataError> {
        if cursor.token_index >= self.windows {
            return Err(DataError::new(format!(
                "sampler: cursor window {} is past the {} windows of an epoch",
                cursor.token_index, self.windows
            )));
        }
        self.epoch = cursor.shard;
        self.ordinal = cursor.token_index;
        Ok(())
    }

    /// The underlying token bin.
    pub fn bin(&self) -> &TokenBin {
        self.bin.as_ref()
    }

    /// Token offset of the `ordinal`-th window of `epoch`.
    pub fn window_start(&self, epoch: u64, ordinal: u64) -> Result<u64, DataError> {
        if ordinal >= self.windows {
            return Err(DataError::new(format!(
                "sampler: window {ordinal} past {} per epoch",
                self.windows
            )));
        }
        let k = self.permute(epoch, ordinal);
        Ok(k * self.cfg.seq_len as u64)
    }

    /// The next `B` windows. On error the cursor does not move.
    pub fn next_batch(&mut self) -> Result<Batch, DataError> {
        let (t, b) = (self.cfg.seq_len, self.cfg.batch);
        let mut epoch = self.epoch;
        let mut ordinal = self.ordinal;
        let mut starts = Vec::new();
        starts
            .try_reserve_exact(b)
            .map_err(|_| DataError::new("sampler: allocation of the batch refused"))?;
        for _ in 0..b {
            starts.push(self.window_start(epoch, ordinal)?);
            ordinal += 1;
            if ordinal == self.windows {
                ordinal = 0;
                epoch = epoch
                    .checked_add(1)
                    .ok_or_else(|| DataError::new("sampler: epoch counter overflows"))?;
            }
        }
        let n = b * t;
        let mut x = Vec::new();
        let mut y = Vec::new();
        x.try_reserve_exact(n)
            .and_then(|_| y.try_reserve_exact(n))
            .map_err(|_| DataError::new(format!("sampler: allocation of 2 x {n} ids refused")))?;
        for start in starts {
            self.bin
                .read_into_u32_with(start, &mut self.row, &mut self.raw)?;
            x.extend_from_slice(&self.row[..t]);
            y.extend_from_slice(&self.row[1..]);
        }
        self.epoch = epoch;
        self.ordinal = ordinal;
        Ok(Batch {
            x,
            y,
            batch: b,
            seq_len: t,
        })
    }

    /// A bijection on `0..windows`, keyed by `(seed, epoch)`.
    fn permute(&self, epoch: u64, ordinal: u64) -> u64 {
        let keys = self.round_keys(epoch);
        let mut v = ordinal;
        // Cycle-walk: the Feistel network permutes `0..2^(2h)` and
        // `2^(2h) < 4 * windows`, so this ends after a few steps on
        // average and always ends, because `ordinal` is on its own cycle.
        loop {
            v = self.feistel(v, &keys);
            if v < self.windows {
                return v;
            }
        }
    }

    fn round_keys(&self, epoch: u64) -> [u64; ROUNDS] {
        let mut rng = CounterRng::new(self.cfg.seed);
        rng.set_state(self.cfg.seed ^ epoch.wrapping_mul(EPOCH_STEP));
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

impl BatchSampler<'static> {
    /// Start at epoch 0, window 0, owning a [`TokenBin`] handle.
    pub fn new_owned(bin: TokenBin, cfg: SamplerConfig) -> Result<Self, DataError> {
        Self::resume_owned(bin, cfg, DataCursor::default())
    }

    /// Continue from `cursor`, owning a [`TokenBin`] handle so the sampler can be stored
    /// in a long-lived struct or moved onto a worker thread.
    pub fn resume_owned(
        bin: TokenBin,
        cfg: SamplerConfig,
        cursor: DataCursor,
    ) -> Result<Self, DataError> {
        Self::build(Cow::Owned(bin), cfg, cursor)
    }
}

/// One prefetched batch paired with its post-batch cursor and the [`Budget`] reservation
/// covering its `x` and `y` buffers while queued.
///
/// `batch` is declared before `_reservation` so the `Vec`s drop before the charge is released.
struct PrefetchedBatch {
    batch: Batch,
    next_cursor: DataCursor,
    _reservation: Reservation,
}

/// Background prefetching wrapper around [`BatchSampler`].
///
/// A single safe-Rust worker thread runs [`BatchSampler::next_batch`] ahead of the training
/// thread into a bounded [`std::sync::mpsc::sync_channel`]. Every queued batch is charged to
/// `budget` via [`Reservation`] before allocation so host prefetch memory is strictly bounded
/// and reflected in [`Budget::peak_bytes`].
///
/// [`Self::next_batch`] delivers `(Batch, DataCursor)` pairs in exact [`BatchSampler`] order
/// so cursor advancement stays transactional on the training thread. Dropping the sampler
/// closes the channel and joins the worker thread so every reservation is released before
/// `drop` returns.
type PrefetchRx = Receiver<Result<PrefetchedBatch, DataError>>;

pub struct PrefetchSampler {
    rx: Option<PrefetchRx>,
    permit_tx: Option<SyncSender<()>>,
    worker: Option<JoinHandle<()>>,
    bin: TokenBin,
    cfg: SamplerConfig,
    cursor: DataCursor,
    depth: usize,
    budget: Budget,
    batch_bytes: u64,
    windows: u64,
}

impl PrefetchSampler {
    /// Start prefetching from epoch 0, window 0 with at most `depth` batches in flight.
    pub fn new(
        bin: TokenBin,
        cfg: SamplerConfig,
        depth: usize,
        budget: Budget,
    ) -> Result<Self, DataError> {
        Self::resume(bin, cfg, DataCursor::default(), depth, budget)
    }

    /// Start prefetching from `cursor` with at most `depth` batches in flight.
    ///
    /// Refuses `depth == 0`, invalid sampler configs or cursors, and a `budget` whose cap
    /// cannot hold even one batch.
    pub fn resume(
        bin: TokenBin,
        cfg: SamplerConfig,
        cursor: DataCursor,
        depth: usize,
        budget: Budget,
    ) -> Result<Self, DataError> {
        if depth == 0 {
            return Err(DataError::new("prefetch: depth must be at least 1"));
        }
        let sampler = BatchSampler::resume_owned(bin.clone(), cfg.clone(), cursor)?;
        let windows = sampler.windows_per_epoch();
        let batch_bytes = Self::batch_bytes(&cfg)?;
        if batch_bytes > budget.cap_bytes() {
            return Err(DataError::new(format!(
                "prefetch: one batch needs {batch_bytes} bytes, above budget cap {}",
                budget.cap_bytes()
            )));
        }
        let (rx, permit_tx, worker) =
            Self::spawn_worker(sampler, depth, budget.clone(), batch_bytes)?;
        Ok(Self {
            rx: Some(rx),
            permit_tx: Some(permit_tx),
            worker: Some(worker),
            bin,
            cfg,
            cursor,
            depth,
            budget,
            batch_bytes,
            windows,
        })
    }

    fn batch_bytes(cfg: &SamplerConfig) -> Result<u64, DataError> {
        let elems = u64::try_from(cfg.batch)
            .ok()
            .and_then(|b| {
                u64::try_from(cfg.seq_len)
                    .ok()
                    .and_then(|t| b.checked_mul(t))
            })
            .ok_or_else(|| DataError::new("prefetch: batch * seq_len overflows u64"))?;
        elems
            .checked_mul(2 * std::mem::size_of::<u32>() as u64)
            .ok_or_else(|| DataError::new("prefetch: batch byte size overflows u64"))
    }

    fn spawn_worker(
        mut sampler: BatchSampler<'static>,
        depth: usize,
        budget: Budget,
        batch_bytes: u64,
    ) -> Result<(PrefetchRx, SyncSender<()>, JoinHandle<()>), DataError> {
        // Explicit slot permits guarantee at most `depth` active reservations exist at any
        // instant: the worker acquires a permit before calling `budget.try_reserve`, and
        // `next_batch` returns that permit only after dropping the received `Reservation`.
        let (permit_tx, permit_rx) = mpsc::sync_channel::<()>(depth);
        for _ in 0..depth {
            let _ = permit_tx.send(());
        }
        let (tx, rx) = mpsc::sync_channel::<Result<PrefetchedBatch, DataError>>(depth);
        let worker = thread::Builder::new()
            .name("ojas-prefetch".to_string())
            .spawn(move || loop {
                if permit_rx.recv().is_err() {
                    break;
                }
                let reservation = match budget.try_reserve(batch_bytes) {
                    Ok(r) => r,
                    Err(err) => {
                        let _ = tx.send(Err(DataError::new(format!("prefetch budget: {err}"))));
                        break;
                    }
                };
                match sampler.next_batch() {
                    Ok(batch) => {
                        let item = PrefetchedBatch {
                            batch,
                            next_cursor: sampler.cursor(),
                            _reservation: reservation,
                        };
                        if tx.send(Ok(item)).is_err() {
                            break;
                        }
                    }
                    Err(err) => {
                        drop(reservation);
                        let _ = tx.send(Err(err));
                        break;
                    }
                }
            })
            .map_err(|e| DataError::new(format!("prefetch: failed to spawn worker: {e}")))?;
        Ok((rx, permit_tx, worker))
    }

    fn stop_worker(&mut self) {
        // Drop both channel ends first so any blocked `permit_rx.recv` or `tx.send` fails
        // immediately and releases queued reservations, then join the worker so no
        // reservation survives past this call.
        drop(self.permit_tx.take());
        drop(self.rx.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }

    /// `W`, the windows in one epoch.
    pub fn windows_per_epoch(&self) -> u64 {
        self.windows
    }

    /// Cursor after the last batch delivered by [`Self::next_batch`], or the initial/repositioned
    /// cursor if no batch has been delivered since.
    pub fn cursor(&self) -> DataCursor {
        self.cursor
    }

    /// Bytes charged to the [`Budget`] per queued batch.
    pub fn batch_bytes_per_item(&self) -> u64 {
        self.batch_bytes
    }

    /// Deliver the next `(Batch, DataCursor)` pair in exact [`BatchSampler`] order.
    ///
    /// On error the cursor does not move.
    pub fn next_batch(&mut self) -> Result<(Batch, DataCursor), DataError> {
        let rx = self
            .rx
            .as_ref()
            .ok_or_else(|| DataError::new("prefetch: worker is stopped"))?;
        let item = rx
            .recv()
            .map_err(|_| DataError::new("prefetch: worker channel closed unexpectedly"))??;
        let PrefetchedBatch {
            batch,
            next_cursor,
            _reservation,
        } = item;
        // Release the prefetch queue's reservation before returning the slot permit to the
        // worker so active reservations never exceed `depth`.
        drop(_reservation);
        if let Some(permit_tx) = self.permit_tx.as_ref() {
            let _ = permit_tx.send(());
        }
        self.cursor = next_cursor;
        Ok((batch, next_cursor))
    }

    /// Discard any queued batches and restart prefetching from `cursor`.
    ///
    /// Stops and joins the previous worker before spawning the new one so all prior
    /// [`Budget`] reservations are released first.
    pub fn reposition(&mut self, cursor: DataCursor) -> Result<(), DataError> {
        let sampler = BatchSampler::resume_owned(self.bin.clone(), self.cfg.clone(), cursor)?;
        self.stop_worker();
        let (rx, permit_tx, worker) =
            Self::spawn_worker(sampler, self.depth, self.budget.clone(), self.batch_bytes)?;
        self.rx = Some(rx);
        self.permit_tx = Some(permit_tx);
        self.worker = Some(worker);
        self.cursor = cursor;
        Ok(())
    }
}

impl Drop for PrefetchSampler {
    fn drop(&mut self) {
        self.stop_worker();
    }
}
