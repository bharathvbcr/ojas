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
use ojas_core::{Budget, DataCursor, OjasError, Reservation};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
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
    /// Seed (`seed`).
    pub seed: u64,
}

impl SamplerRngState {
    /// Executes or returns encode.
    pub fn encode(&self) -> [u8; RNG_STATE_BYTES] {
        let mut out = [0u8; RNG_STATE_BYTES];
        out[0..4].copy_from_slice(&RNG_STATE_VERSION.to_le_bytes());
        out[4..8].copy_from_slice(&RNG_GENERATOR_FEISTEL4_SPLITMIX64.to_le_bytes());
        out[8..16].copy_from_slice(&self.seed.to_le_bytes());
        out
    }

    /// Executes or returns decode.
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
/// Struct `SamplerConfig`.
pub struct SamplerConfig {
    /// `T`, tokens per row of `x` and of `y`.
    pub seq_len: usize,
    /// `B`, rows per batch.
    pub batch: usize,
    /// Seed (`seed`).
    pub seed: u64,
}

/// One batch, row-major `[batch, seq_len]`. `y[r][i] == x[r][i + 1]` for
/// `i < seq_len - 1`, and `y[r][seq_len - 1]` is the token after the window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Batch {
    /// X (`x`).
    pub x: Vec<u32>,
    /// Y (`y`).
    pub y: Vec<u32>,
    /// Batch (`batch`).
    pub batch: usize,
    /// Seq len (`seq_len`).
    pub seq_len: usize,
}

#[derive(Debug)]
/// Struct `BatchSampler`.
pub struct BatchSampler<'a> {
    bin: &'a TokenBin,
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

fn prefetch_data_err(err: DataError) -> OjasError {
    OjasError::OutOfRange {
        op: "PrefetchSampler",
        detail: err.detail().to_string(),
    }
}

/// A prefetched [`Batch`] paired with its post-batch [`DataCursor`] and
/// [`Budget`] [`Reservation`].
///
/// `batch` is declared before `_reservation` so dropping a `PrefetchedBatch`
/// frees the token vectors before releasing the budget charge.
#[derive(Debug)]
pub struct PrefetchedBatch {
    batch: Batch,
    cursor: DataCursor,
    _reservation: Reservation,
}

impl PrefetchedBatch {
    /// Borrow the prefetched [`Batch`].
    pub fn batch(&self) -> &Batch {
        &self.batch
    }

    /// Return the post-batch [`DataCursor`] to commit once the step succeeds.
    pub fn cursor(&self) -> DataCursor {
        self.cursor
    }

    /// Consume the wrapper, releasing the budget reservation as the batch is
    /// moved out.
    pub fn into_parts(self) -> (Batch, DataCursor) {
        let Self {
            batch,
            cursor,
            _reservation,
        } = self;
        drop(_reservation);
        (batch, cursor)
    }
}

/// Bounded, budget-accounted background prefetcher over [`BatchSampler`].
///
/// Runs a safe-Rust worker thread reading windows into a bounded
/// `std::sync::mpsc::sync_channel`. Every queued batch buffer and worker
/// scratch buffer is charged to the caller's [`Budget`] via [`Reservation`].
/// The worker never mutates any external [`DataCursor`]; each yielded
/// [`PrefetchedBatch`] carries its post-batch cursor so the training thread
/// commits cursor updates only when a step succeeds.
///
/// Dropping `PrefetchSampler` signals the worker to stop, closes the channel
/// receiver so any blocked send wakes immediately, and joins the worker thread
/// so no threads or reservations leak.
#[derive(Debug)]
pub struct PrefetchSampler {
    rx: Option<Receiver<Result<PrefetchedBatch, OjasError>>>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl PrefetchSampler {
    /// Bytes charged for one prefetched [`Batch`] (`x` and `y` `u32` buffers).
    pub fn batch_buffer_bytes(cfg: &SamplerConfig) -> Result<u64, OjasError> {
        let b = u64::try_from(cfg.batch).map_err(|_| OjasError::OutOfRange {
            op: "PrefetchSampler::batch_buffer_bytes",
            detail: "batch exceeds u64".into(),
        })?;
        let t = u64::try_from(cfg.seq_len).map_err(|_| OjasError::OutOfRange {
            op: "PrefetchSampler::batch_buffer_bytes",
            detail: "seq_len exceeds u64".into(),
        })?;
        b.checked_mul(t)
            .and_then(|n| n.checked_mul(2 * std::mem::size_of::<u32>() as u64))
            .ok_or_else(|| OjasError::OutOfRange {
                op: "PrefetchSampler::batch_buffer_bytes",
                detail: "batch buffer bytes overflow u64".into(),
            })
    }

    /// Bytes charged for the worker's reusable scratch buffers (`row`, `raw`,
    /// and window `starts`).
    pub fn scratch_buffer_bytes(bin: &TokenBin, cfg: &SamplerConfig) -> Result<u64, OjasError> {
        let row_elems = u64::try_from(cfg.seq_len)
            .ok()
            .and_then(|t| t.checked_add(1))
            .ok_or_else(|| OjasError::OutOfRange {
                op: "PrefetchSampler::scratch_buffer_bytes",
                detail: "seq_len + 1 overflows u64".into(),
            })?;
        let row_bytes = row_elems
            .checked_mul(std::mem::size_of::<u32>() as u64)
            .ok_or_else(|| OjasError::OutOfRange {
                op: "PrefetchSampler::scratch_buffer_bytes",
                detail: "row buffer bytes overflow u64".into(),
            })?;
        let raw_bytes = row_elems
            .checked_mul(bin.bytes_per_token() as u64)
            .ok_or_else(|| OjasError::OutOfRange {
                op: "PrefetchSampler::scratch_buffer_bytes",
                detail: "raw buffer bytes overflow u64".into(),
            })?;
        let starts_bytes = u64::try_from(cfg.batch)
            .ok()
            .and_then(|b| b.checked_mul(std::mem::size_of::<u64>() as u64))
            .ok_or_else(|| OjasError::OutOfRange {
                op: "PrefetchSampler::scratch_buffer_bytes",
                detail: "starts buffer bytes overflow u64".into(),
            })?;
        row_bytes
            .checked_add(raw_bytes)
            .and_then(|s| s.checked_add(starts_bytes))
            .ok_or_else(|| OjasError::OutOfRange {
                op: "PrefetchSampler::scratch_buffer_bytes",
                detail: "scratch buffer bytes overflow u64".into(),
            })
    }

    /// Start prefetching from epoch 0, window 0.
    pub fn new(
        bin: Arc<TokenBin>,
        cfg: SamplerConfig,
        queue_depth: usize,
        budget: Budget,
    ) -> Result<Self, OjasError> {
        Self::resume(bin, cfg, DataCursor::default(), queue_depth, budget)
    }

    /// Start prefetching from `cursor` with a bounded channel of `queue_depth`
    /// items charged against `budget`.
    ///
    /// Refuses `queue_depth == 0`, invalid sampler configs or cursors, and a
    /// budget that cannot hold the worker's scratch plus at least one batch.
    pub fn resume(
        bin: Arc<TokenBin>,
        cfg: SamplerConfig,
        cursor: DataCursor,
        queue_depth: usize,
        budget: Budget,
    ) -> Result<Self, OjasError> {
        if queue_depth == 0 {
            return Err(OjasError::OutOfRange {
                op: "PrefetchSampler::resume",
                detail: "queue_depth must be non-zero".into(),
            });
        }
        // Validate config and cursor synchronously before reserving or spawning.
        let _ = BatchSampler::resume(&bin, cfg.clone(), cursor).map_err(prefetch_data_err)?;
        let scratch_bytes = Self::scratch_buffer_bytes(&bin, &cfg)?;
        let batch_bytes = Self::batch_buffer_bytes(&cfg)?;
        let scratch_res = budget.try_reserve(scratch_bytes)?;
        if let Err(err) = budget.check_room(batch_bytes) {
            drop(scratch_res);
            return Err(err);
        }

        let (tx, rx) = mpsc::sync_channel::<Result<PrefetchedBatch, OjasError>>(queue_depth);
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);

        let worker = thread::Builder::new()
            .name("ojas-prefetch-sampler".into())
            .spawn(move || {
                // Keep `_scratch_res` alive for the full lifetime of `sampler`,
                // declared before `sampler` so `sampler` drops first (freeing
                // its buffers) and `_scratch_res` releases the budget second.
                let _scratch_res = scratch_res;
                let mut sampler = match BatchSampler::resume(&bin, cfg, cursor) {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = tx.send(Err(prefetch_data_err(e)));
                        return;
                    }
                };
                while !worker_stop.load(Ordering::Acquire) {
                    let res = match budget.try_reserve(batch_bytes) {
                        Ok(r) => r,
                        Err(err) => {
                            let _ = tx.send(Err(err));
                            break;
                        }
                    };
                    match sampler.next_batch() {
                        Ok(batch) => {
                            let next_cursor = sampler.cursor();
                            let item = PrefetchedBatch {
                                batch,
                                cursor: next_cursor,
                                _reservation: res,
                            };
                            if tx.send(Ok(item)).is_err() {
                                break;
                            }
                        }
                        Err(err) => {
                            drop(res);
                            let _ = tx.send(Err(prefetch_data_err(err)));
                            break;
                        }
                    }
                }
            })
            .map_err(|e| OjasError::OutOfRange {
                op: "PrefetchSampler::resume",
                detail: format!("failed to spawn prefetch worker: {e}"),
            })?;

        Ok(Self {
            rx: Some(rx),
            stop,
            worker: Some(worker),
        })
    }

    /// Receive the next prefetched batch and its post-batch [`DataCursor`].
    pub fn next_batch(&mut self) -> Result<PrefetchedBatch, OjasError> {
        let Some(rx) = &self.rx else {
            return Err(OjasError::OutOfRange {
                op: "PrefetchSampler::next_batch",
                detail: "prefetch sampler is closed".into(),
            });
        };
        match rx.recv() {
            Ok(item) => item,
            Err(_) => Err(OjasError::OutOfRange {
                op: "PrefetchSampler::next_batch",
                detail: "prefetch worker terminated unexpectedly".into(),
            }),
        }
    }
}

impl Drop for PrefetchSampler {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        // Drop the receiver first so any worker blocked in `tx.send(...)`
        // wakes immediately with `SendError` and exits cleanly.
        drop(self.rx.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod prefetch_tests {
    use super::*;
    use std::fs::{File, OpenOptions};
    use std::io::Write;
    use std::sync::atomic::AtomicU64;

    static SEQ: AtomicU64 = AtomicU64::new(0);

    struct TmpFile(std::path::PathBuf);
    impl Drop for TmpFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn write_u32_bin(tag: &str, tokens: &[u32]) -> TmpFile {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "ojas-prefetch-{}-{tag}-{n}.bin",
            std::process::id()
        ));
        let mut f = File::create(&path).unwrap();
        for &t in tokens {
            f.write_all(&t.to_le_bytes()).unwrap();
        }
        TmpFile(path)
    }

    #[test]
    fn prefetch_matches_batch_sampler_across_epochs_resume_and_error_injection() {
        // 33 tokens with T=4 gives W = (33 - 1) / 4 = 8 windows per epoch.
        // With B=3, batches cross epoch boundaries at steps 3, 6, 8, ...
        let tokens: Vec<u32> = (100..133).collect();
        let tmp = write_u32_bin("parity", &tokens);
        let bin = Arc::new(TokenBin::open_headerless_u32(&tmp.0).unwrap());
        let cfg = SamplerConfig {
            seq_len: 4,
            batch: 3,
            seed: 0xDEAD_BEEF,
        };

        let mut sync_sampler = BatchSampler::new(&bin, cfg.clone()).unwrap();
        let budget = Budget::new(1 << 20);
        let mut prefetch =
            PrefetchSampler::new(Arc::clone(&bin), cfg.clone(), 4, budget.clone()).unwrap();

        let mut checkpoint_cursor = DataCursor::default();
        for step in 0..12 {
            let expected = sync_sampler.next_batch().unwrap();
            let expected_cursor = sync_sampler.cursor();
            let got = prefetch.next_batch().unwrap();
            assert_eq!(got.batch(), &expected, "batch mismatch at step {step}");
            assert_eq!(
                got.cursor(),
                expected_cursor,
                "cursor mismatch at step {step}"
            );
            if step == 5 {
                checkpoint_cursor = expected_cursor;
            }
        }
        drop(prefetch);
        assert_eq!(budget.live_bytes().unwrap(), 0);

        // Resume from mid-epoch cursor and verify exact parity across another epoch boundary.
        let mut sync_resumed = BatchSampler::resume(&bin, cfg.clone(), checkpoint_cursor).unwrap();
        let mut prefetch_resumed = PrefetchSampler::resume(
            Arc::clone(&bin),
            cfg.clone(),
            checkpoint_cursor,
            3,
            budget.clone(),
        )
        .unwrap();
        for step in 0..8 {
            let expected = sync_resumed.next_batch().unwrap();
            let expected_cursor = sync_resumed.cursor();
            let got = prefetch_resumed.next_batch().unwrap();
            assert_eq!(got.batch(), &expected, "resumed batch mismatch at {step}");
            assert_eq!(
                got.cursor(),
                expected_cursor,
                "resumed cursor mismatch at {step}"
            );
        }
        drop(prefetch_resumed);
        assert_eq!(budget.live_bytes().unwrap(), 0);

        // Error injection: truncate the underlying file after opening so reads fail with EOF.
        let trunc_tmp = write_u32_bin("trunc", &tokens);
        let trunc_bin = Arc::new(TokenBin::open_headerless_u32(&trunc_tmp.0).unwrap());
        OpenOptions::new()
            .write(true)
            .open(&trunc_tmp.0)
            .unwrap()
            .set_len(4)
            .unwrap();
        let mut sync_err = BatchSampler::new(&trunc_bin, cfg.clone()).unwrap();
        assert!(sync_err.next_batch().is_err());
        assert_eq!(sync_err.cursor(), DataCursor::default());

        let mut prefetch_err =
            PrefetchSampler::new(Arc::clone(&trunc_bin), cfg, 2, budget.clone()).unwrap();
        assert!(prefetch_err.next_batch().is_err());
        drop(prefetch_err);
        assert_eq!(budget.live_bytes().unwrap(), 0);
    }

    #[test]
    fn prefetch_charges_budget_refuses_small_cap_and_releases_on_drop() {
        let tokens: Vec<u32> = (0..65).collect();
        let tmp = write_u32_bin("budget", &tokens);
        let bin = Arc::new(TokenBin::open_headerless_u32(&tmp.0).unwrap());
        let cfg = SamplerConfig {
            seq_len: 8,
            batch: 4,
            seed: 42,
        };
        let scratch = PrefetchSampler::scratch_buffer_bytes(&bin, &cfg).unwrap();
        let one_batch = PrefetchSampler::batch_buffer_bytes(&cfg).unwrap();
        assert_eq!(one_batch, (2 * 4 * 8 * 4) as u64);

        // Cap too small for scratch + 1 batch is refused cleanly with CapacityExceeded.
        let tiny = Budget::new(scratch + one_batch - 1);
        let err = PrefetchSampler::new(Arc::clone(&bin), cfg.clone(), 2, tiny.clone()).unwrap_err();
        assert!(
            matches!(err, OjasError::CapacityExceeded { .. }),
            "expected CapacityExceeded, got {err:?}"
        );
        assert_eq!(tiny.live_bytes().unwrap(), 0);

        // Cap fits scratch + 1 batch, but queue_depth=3 requires more: first batch succeeds,
        // queued prefetch hits CapacityExceeded cleanly.
        let tight = Budget::new(scratch + one_batch);
        let mut tight_pf =
            PrefetchSampler::new(Arc::clone(&bin), cfg.clone(), 3, tight.clone()).unwrap();
        let first = tight_pf.next_batch().unwrap();
        assert_eq!(tight.peak_bytes(), scratch + one_batch);
        assert!(tight.live_bytes().unwrap() >= one_batch);
        let second = tight_pf.next_batch();
        assert!(
            matches!(second, Err(OjasError::CapacityExceeded { .. })),
            "expected CapacityExceeded when queue exceeds cap, got {second:?}"
        );
        drop(first);
        drop(tight_pf);
        assert_eq!(tight.live_bytes().unwrap(), 0);

        // Generous budget: queued batches are charged while live and return to 0 on drop.
        let generous = Budget::new(scratch + 5 * one_batch);
        let mut pf = PrefetchSampler::new(Arc::clone(&bin), cfg, 2, generous.clone()).unwrap();
        let held = pf.next_batch().unwrap();
        assert!(generous.live_bytes().unwrap() >= scratch + one_batch);
        assert!(generous.peak_bytes() >= scratch + one_batch);
        drop(held);
        drop(pf);
        assert_eq!(generous.live_bytes().unwrap(), 0);
    }
}
