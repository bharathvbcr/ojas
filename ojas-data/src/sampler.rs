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
use ojas_core::DataCursor;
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

/// Sentinel target id written at EOS boundary positions in [`PackedBatch::targets`]
/// so downstream next-token losses skip cross-document transitions.
pub const PACKED_IGNORE_TARGET: u32 = u32::MAX;

/// Version of the [`PackedSamplerState`] checkpoint layout.
pub const PACKED_STATE_VERSION: u32 = 2;

/// Encoded length in bytes of [`PackedSamplerState`].
pub const PACKED_STATE_BYTES: usize = 76;

/// Configuration for deterministic multi-shard sequence packing and async
/// prefetching ([`MultiShardPacker`] and [`PackedPrefetchSampler`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedSamplerConfig {
    /// Window length `T` per sampled sequence before optional EOS splitting.
    pub seq_len: usize,
    /// Maximum packed token capacity per emitted [`PackedBatch`].
    pub pack_tokens: usize,
    /// Deterministic Feistel permutation seed.
    pub seed: u64,
    /// Bounded prefetch queue depth (in packed batches) for [`PackedPrefetchSampler`].
    pub prefetch_depth: usize,
    /// Optional EOS token id: when `Some(eos)`, splits windows at `eos`
    /// boundaries (inclusive of `eos`) so packed attention/GDN/RoPE reset
    /// between documents.
    pub eos_token: Option<u32>,
}

/// Versioned checkpoint state for [`MultiShardPacker`] / [`PackedPrefetchSampler`].
///
/// Refuses incompatible resume configs (different version, generator, seed,
/// `pack_tokens`, `seq_len`, shard count, total window count, `eos_token`, or
/// ordered shard content digest).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedSamplerState {
    /// Permutation seed used to shuffle windows.
    pub seed: u64,
    /// Maximum token budget per packed batch.
    pub pack_tokens: u32,
    /// Fixed window length drawn from shards.
    pub seq_len: u32,
    /// Number of token shards in the corpus.
    pub shard_count: u32,
    /// Total number of windows across all shards.
    pub total_windows: u64,
    /// Optional EOS token id used for segment splitting and target masking.
    pub eos_token: Option<u32>,
    /// Ordered SHA-256 digest over each shard's width, token count, and token bytes.
    pub shards_digest: [u8; 32],
}

impl PackedSamplerState {
    /// Encode the sampler state into a fixed-size versioned binary record.
    pub fn encode(&self) -> [u8; PACKED_STATE_BYTES] {
        let mut out = [0u8; PACKED_STATE_BYTES];
        out[0..4].copy_from_slice(&PACKED_STATE_VERSION.to_le_bytes());
        out[4..8].copy_from_slice(&RNG_GENERATOR_FEISTEL4_SPLITMIX64.to_le_bytes());
        out[8..16].copy_from_slice(&self.seed.to_le_bytes());
        out[16..20].copy_from_slice(&self.pack_tokens.to_le_bytes());
        out[20..24].copy_from_slice(&self.seq_len.to_le_bytes());
        out[24..28].copy_from_slice(&self.shard_count.to_le_bytes());
        out[28..36].copy_from_slice(&self.total_windows.to_le_bytes());
        let (has_eos, eos_val) = match self.eos_token {
            Some(eos) => (1u32, eos),
            None => (0u32, 0u32),
        };
        out[36..40].copy_from_slice(&has_eos.to_le_bytes());
        out[40..44].copy_from_slice(&eos_val.to_le_bytes());
        out[44..76].copy_from_slice(&self.shards_digest);
        out
    }

    /// Decode a versioned binary record produced by [`Self::encode`].
    pub fn decode(bytes: &[u8]) -> Result<Self, DataError> {
        if bytes.len() >= 4 {
            let version = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
            if version != PACKED_STATE_VERSION {
                return Err(DataError::new(format!(
                    "packed_state: version {version}, expected {PACKED_STATE_VERSION}"
                )));
            }
        }
        let bytes: &[u8; PACKED_STATE_BYTES] = bytes.try_into().map_err(|_| {
            DataError::new(format!(
                "packed_state: {} bytes, v{PACKED_STATE_VERSION} layout is {PACKED_STATE_BYTES}",
                bytes.len()
            ))
        })?;
        let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let u64_at = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        let generator = u32_at(4);
        if generator != RNG_GENERATOR_FEISTEL4_SPLITMIX64 {
            return Err(DataError::new(format!(
                "packed_state: generator {generator}, expected {RNG_GENERATOR_FEISTEL4_SPLITMIX64}"
            )));
        }
        let has_eos = u32_at(36);
        let eos_val = u32_at(40);
        let eos_token = match has_eos {
            0 => {
                if eos_val != 0 {
                    return Err(DataError::new(format!(
                        "packed_state: non-zero eos payload {eos_val} when eos_token is None"
                    )));
                }
                None
            }
            1 => {
                if eos_val == PACKED_IGNORE_TARGET {
                    return Err(DataError::new(
                        "packed_state: eos_token cannot equal PACKED_IGNORE_TARGET",
                    ));
                }
                Some(eos_val)
            }
            other => {
                return Err(DataError::new(format!(
                    "packed_state: invalid eos_token flag {other}, expected 0 or 1"
                )));
            }
        };
        let mut shards_digest = [0u8; 32];
        shards_digest.copy_from_slice(&bytes[44..76]);
        Ok(Self {
            seed: u64_at(8),
            pack_tokens: u32_at(16),
            seq_len: u32_at(20),
            shard_count: u32_at(24),
            total_windows: u64_at(28),
            eos_token,
            shards_digest,
        })
    }

    /// Refuse resuming if any stream-defining parameter disagrees.
    pub fn verify_compatible(
        &self,
        cfg: &PackedSamplerConfig,
        shard_count: usize,
        total_windows: u64,
        shards_digest: &[u8; 32],
    ) -> Result<(), DataError> {
        if self.seed != cfg.seed {
            return Err(DataError::new(format!(
                "packed_state: seed {} does not match config seed {}",
                self.seed, cfg.seed
            )));
        }
        if self.pack_tokens as usize != cfg.pack_tokens {
            return Err(DataError::new(format!(
                "packed_state: pack_tokens {} does not match config {}",
                self.pack_tokens, cfg.pack_tokens
            )));
        }
        if self.seq_len as usize != cfg.seq_len {
            return Err(DataError::new(format!(
                "packed_state: seq_len {} does not match config {}",
                self.seq_len, cfg.seq_len
            )));
        }
        if self.shard_count as usize != shard_count {
            return Err(DataError::new(format!(
                "packed_state: shard_count {} does not match {}",
                self.shard_count, shard_count
            )));
        }
        if self.total_windows != total_windows {
            return Err(DataError::new(format!(
                "packed_state: total_windows {} does not match {}",
                self.total_windows, total_windows
            )));
        }
        if self.eos_token != cfg.eos_token {
            return Err(DataError::new(format!(
                "packed_state: eos_token {:?} does not match config {:?}",
                self.eos_token, cfg.eos_token
            )));
        }
        if self.shards_digest != *shards_digest {
            return Err(DataError::new(
                "packed_state: ordered shard digest does not match configured shards",
            ));
        }
        Ok(())
    }
}

/// One packed multi-sequence batch whose host memory is charged to an
/// [`ojas_core::Budget`] for its entire lifetime.
#[derive(Debug)]
pub struct PackedBatch {
    /// Concatenated input token ids for all packed segments.
    pub tokens: Vec<u32>,
    /// Concatenated next-token targets aligned with `tokens`.
    /// EOS boundary positions carry [`PACKED_IGNORE_TARGET`] when `eos_token` is set.
    pub targets: Vec<u32>,
    /// Cumulative segment boundary offsets (`[0, ..., tokens.len()]`).
    pub cu_seqlens: Vec<u32>,
    /// Deterministic post-pack cursor (save in checkpoint after consuming).
    pub cursor: DataCursor,
    reserved_bytes: u64,
    _reservation: ojas_core::Reservation,
}

impl PackedBatch {
    /// Host bytes reserved in [`ojas_core::Budget`] for this batch.
    pub fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes
    }

    /// Number of packed segments in this batch.
    pub fn num_segments(&self) -> usize {
        self.cu_seqlens.len().saturating_sub(1)
    }
}

/// Deterministic multi-shard sequence packer backed by positioned reads and
/// [`ojas_core::Budget`]-bounded host buffers.
#[derive(Debug)]
pub struct MultiShardPacker {
    shards: Vec<std::sync::Arc<TokenBin>>,
    /// Prefix sums of window counts per shard (`len == shards.len() + 1`).
    shard_prefix: Vec<u64>,
    shards_digest: [u8; 32],
    total_windows: u64,
    half_bits: u32,
    cfg: PackedSamplerConfig,
    epoch: u64,
    ordinal: u64,
    budget: ojas_core::Budget,
    row: Vec<u32>,
    raw: Vec<u8>,
}

impl MultiShardPacker {
    /// Construct a new packer starting at the beginning of epoch 0.
    pub fn new(
        shards: Vec<std::sync::Arc<TokenBin>>,
        cfg: PackedSamplerConfig,
        budget: ojas_core::Budget,
    ) -> Result<Self, DataError> {
        Self::resume(shards, cfg, DataCursor::default(), None, budget)
    }

    /// Resume a packer at `cursor`, validating optional checkpoint `state`.
    pub fn resume(
        shards: Vec<std::sync::Arc<TokenBin>>,
        cfg: PackedSamplerConfig,
        cursor: DataCursor,
        state: Option<&PackedSamplerState>,
        budget: ojas_core::Budget,
    ) -> Result<Self, DataError> {
        if shards.is_empty() {
            return Err(DataError::new(
                "packed sampler: requires at least one shard",
            ));
        }
        if cfg.seq_len == 0 || cfg.pack_tokens < cfg.seq_len {
            return Err(DataError::new(format!(
                "packed sampler: seq_len {} must be > 0 and <= pack_tokens {}",
                cfg.seq_len, cfg.pack_tokens
            )));
        }
        if cfg.prefetch_depth == 0 {
            return Err(DataError::new(
                "packed sampler: prefetch_depth must be >= 1",
            ));
        }
        if cfg.eos_token == Some(PACKED_IGNORE_TARGET) {
            return Err(DataError::new(
                "packed sampler: eos_token cannot equal PACKED_IGNORE_TARGET",
            ));
        }
        u32::try_from(cfg.pack_tokens)
            .map_err(|_| DataError::new("packed sampler: pack_tokens exceeds u32"))?;
        u32::try_from(cfg.seq_len)
            .map_err(|_| DataError::new("packed sampler: seq_len exceeds u32"))?;
        u32::try_from(shards.len())
            .map_err(|_| DataError::new("packed sampler: shard count exceeds u32"))?;

        let t = u64::try_from(cfg.seq_len)
            .map_err(|_| DataError::new("packed sampler: seq_len exceeds u64"))?;
        let mut shard_prefix = Vec::with_capacity(shards.len() + 1);
        shard_prefix.push(0u64);
        let mut total_windows = 0u64;
        let mut hasher = ojas_io::sha256::Sha256::new();
        hasher.update(&(shards.len() as u64).to_le_bytes());
        for (i, bin) in shards.iter().enumerate() {
            if bin.len() < t + 1 {
                return Err(DataError::new(format!(
                    "packed sampler: shard {i} has {} tokens, needs at least {}",
                    bin.len(),
                    t + 1
                )));
            }
            let w = (bin.len() - 1) / t;
            total_windows = total_windows
                .checked_add(w)
                .ok_or_else(|| DataError::new("packed sampler: total window count overflows"))?;
            shard_prefix.push(total_windows);
            bin.update_content_digest(&mut hasher)?;
        }
        let shards_digest = hasher.finalize();
        if let Some(st) = state {
            st.verify_compatible(&cfg, shards.len(), total_windows, &shards_digest)?;
        }
        if cursor.token_index >= total_windows {
            return Err(DataError::new(format!(
                "packed sampler: cursor ordinal {} >= total_windows {total_windows}",
                cursor.token_index
            )));
        }
        let bits = u64::BITS - (total_windows - 1).leading_zeros();
        let half_bits = bits.div_ceil(2).max(1);
        let row_len = cfg
            .seq_len
            .checked_add(1)
            .ok_or_else(|| DataError::new("packed sampler: seq_len + 1 overflows"))?;
        let mut row = Vec::new();
        row.try_reserve_exact(row_len)
            .map_err(|_| DataError::new("packed sampler: row buffer allocation refused"))?;
        row.resize(row_len, 0);
        Ok(Self {
            shards,
            shard_prefix,
            shards_digest,
            total_windows,
            half_bits,
            cfg,
            epoch: cursor.shard,
            ordinal: cursor.token_index,
            budget,
            row,
            raw: Vec::new(),
        })
    }

    /// Total number of `seq_len` windows across all configured shards.
    pub fn total_windows(&self) -> u64 {
        self.total_windows
    }

    /// Current deterministic cursor position in the multi-shard stream.
    pub fn cursor(&self) -> DataCursor {
        DataCursor {
            shard: self.epoch,
            token_index: self.ordinal,
        }
    }

    /// Snapshot of the versioned sampler configuration and shard geometry.
    pub fn state(&self) -> PackedSamplerState {
        PackedSamplerState {
            seed: self.cfg.seed,
            pack_tokens: self.cfg.pack_tokens as u32,
            seq_len: self.cfg.seq_len as u32,
            shard_count: self.shards.len() as u32,
            total_windows: self.total_windows,
            eos_token: self.cfg.eos_token,
            shards_digest: self.shards_digest,
        }
    }

    fn locate_window(&self, global_k: u64) -> (usize, u64) {
        let shard_idx = self.shard_prefix.partition_point(|&p| p <= global_k) - 1;
        let local_k = global_k - self.shard_prefix[shard_idx];
        (shard_idx, local_k * self.cfg.seq_len as u64)
    }

    fn permute(&self, epoch: u64, ordinal: u64) -> u64 {
        let mut rng = CounterRng::new(self.cfg.seed);
        rng.set_state(self.cfg.seed ^ epoch.wrapping_mul(EPOCH_STEP));
        let mut keys = [0u64; ROUNDS];
        for key in keys.iter_mut() {
            *key = rng.next_u64();
        }
        let h = self.half_bits;
        let mask = (1u64 << h) - 1;
        let mut v = ordinal;
        loop {
            let mut left = (v >> h) & mask;
            let mut right = v & mask;
            for &key in &keys {
                let f = CounterRng::new(right ^ key).next_u64() & mask;
                let next = left ^ f;
                left = right;
                right = next;
            }
            v = (left << h) | right;
            if v < self.total_windows {
                return v;
            }
        }
    }

    /// Assemble the next [`PackedBatch`], reserving its host bytes from
    /// [`ojas_core::Budget`] before allocating. On error the cursor is unchanged.
    pub fn next_packed(&mut self) -> Result<PackedBatch, DataError> {
        let seg_len = self.cfg.seq_len;
        let windows_per_pack = (self.cfg.pack_tokens / seg_len).max(1);
        let total_tokens = windows_per_pack * seg_len;
        // Worst-case cu_seqlens length when EOS splitting is enabled is
        // `total_tokens + 1`; otherwise `windows_per_pack + 1`.
        let max_cu_len = if self.cfg.eos_token.is_some() {
            total_tokens + 1
        } else {
            windows_per_pack + 1
        };
        let reserve_elems = total_tokens
            .checked_mul(2)
            .and_then(|n| n.checked_add(max_cu_len))
            .ok_or_else(|| DataError::new("packed sampler: buffer byte size overflows"))?;
        let reserved_bytes = (reserve_elems as u64)
            .checked_mul(4)
            .ok_or_else(|| DataError::new("packed sampler: buffer byte size overflows"))?;
        let reservation = self
            .budget
            .try_reserve(reserved_bytes)
            .map_err(|e| DataError::new(format!("packed sampler: {e}")))?;

        let mut epoch = self.epoch;
        let mut ordinal = self.ordinal;
        let mut picks = Vec::with_capacity(windows_per_pack);
        for _ in 0..windows_per_pack {
            let k = self.permute(epoch, ordinal);
            picks.push(self.locate_window(k));
            ordinal += 1;
            if ordinal == self.total_windows {
                ordinal = 0;
                epoch = epoch
                    .checked_add(1)
                    .ok_or_else(|| DataError::new("packed sampler: epoch counter overflows"))?;
            }
        }

        let mut tokens = Vec::new();
        let mut targets = Vec::new();
        let mut cu_seqlens = Vec::new();
        tokens
            .try_reserve_exact(total_tokens)
            .and_then(|_| targets.try_reserve_exact(total_tokens))
            .and_then(|_| cu_seqlens.try_reserve_exact(max_cu_len))
            .map_err(|_| DataError::new("packed sampler: host allocation refused"))?;
        cu_seqlens.push(0u32);

        for (shard_idx, start) in picks {
            self.shards[shard_idx].read_into_u32_with(start, &mut self.row, &mut self.raw)?;
            let base_offset = tokens.len();
            tokens.extend_from_slice(&self.row[..seg_len]);
            targets.extend_from_slice(&self.row[1..=seg_len]);
            if let Some(eos) = self.cfg.eos_token {
                let mut seg_start = 0usize;
                for (i, &tok) in self.row[..seg_len].iter().enumerate() {
                    if tok == eos {
                        targets[base_offset + i] = PACKED_IGNORE_TARGET;
                        let end = base_offset + i + 1;
                        cu_seqlens.push(end as u32);
                        seg_start = i + 1;
                    }
                }
                if seg_start < seg_len {
                    cu_seqlens.push((base_offset + seg_len) as u32);
                }
            } else {
                cu_seqlens.push((base_offset + seg_len) as u32);
            }
        }

        self.epoch = epoch;
        self.ordinal = ordinal;
        let cursor = DataCursor {
            shard: self.epoch,
            token_index: self.ordinal,
        };
        Ok(PackedBatch {
            tokens,
            targets,
            cu_seqlens,
            cursor,
            reserved_bytes,
            _reservation: reservation,
        })
    }
}

/// Asynchronous, [`ojas_core::Budget`]-bounded prefetching sampler over one or
/// more [`TokenBin`] shards.
///
/// A background worker thread runs [`MultiShardPacker::next_packed`] into a
/// bounded `sync_channel` of depth `cfg.prefetch_depth`. Every queued
/// [`PackedBatch`] holds its own [`ojas_core::Reservation`] until consumed and
/// dropped. Dropping `PackedPrefetchSampler` signals the worker, drains the
/// queue (releasing all reservations), and joins the thread cleanly.
pub struct PackedPrefetchSampler {
    rx: Option<std::sync::mpsc::Receiver<Result<PackedBatch, DataError>>>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
    state: PackedSamplerState,
}

impl PackedPrefetchSampler {
    /// Spawn a background worker thread prefetching packed batches from `cursor`.
    pub fn spawn(
        shards: Vec<std::sync::Arc<TokenBin>>,
        cfg: PackedSamplerConfig,
        cursor: DataCursor,
        expected_state: Option<&PackedSamplerState>,
        budget: ojas_core::Budget,
    ) -> Result<Self, DataError> {
        let depth = cfg.prefetch_depth;
        let mut packer = MultiShardPacker::resume(shards, cfg, cursor, expected_state, budget)?;
        let state = packer.state();
        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<PackedBatch, DataError>>(depth);
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let worker_stop = std::sync::Arc::clone(&stop);
        let worker = std::thread::Builder::new()
            .name("ojas-packed-prefetch-sampler".to_string())
            .spawn(move || {
                while !worker_stop.load(std::sync::atomic::Ordering::Relaxed) {
                    let item = packer.next_packed();
                    let is_err = item.is_err();
                    if tx.send(item).is_err() || is_err {
                        break;
                    }
                }
            })
            .map_err(|e| DataError::new(format!("prefetch sampler: spawn failed: {e}")))?;
        Ok(Self {
            rx: Some(rx),
            stop,
            worker: Some(worker),
            state,
        })
    }

    /// Versioned sampler state captured when the worker was spawned.
    pub fn state(&self) -> PackedSamplerState {
        self.state
    }

    /// Receive the next prefetched [`PackedBatch`] in deterministic order.
    pub fn next_batch(&mut self) -> Result<PackedBatch, DataError> {
        let rx = self
            .rx
            .as_ref()
            .ok_or_else(|| DataError::new("prefetch sampler: already closed"))?;
        rx.recv()
            .map_err(|_| DataError::new("prefetch sampler: worker stopped unexpectedly"))?
    }
}

impl Drop for PackedPrefetchSampler {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        // Drop receiver first so any blocked `tx.send(...)` wakes immediately
        // and drops queued `PackedBatch` reservations.
        self.rx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

/// Default bounded prefetch queue depth in steps for [`PrefetchSampler`].
pub const DEFAULT_PREFETCH_STEPS: usize = 2;

/// Maximum bounded prefetch queue depth in steps for [`PrefetchSampler`].
pub const MAX_PREFETCH_STEPS: usize = 4;

type PrefetchItem = Result<(Vec<Batch>, DataCursor), DataError>;

/// Bounded background prefetcher over an [`Arc<TokenBin>`] and a persistent
/// [`BatchSampler`].
///
/// The background worker keeps a single [`BatchSampler`] alive across steps so
/// its `row` and `raw` scratch buffers are reused rather than rebuilt per step,
/// and buffers at most `depth` (`1..=MAX_PREFETCH_STEPS`) upcoming steps so
/// host memory stays bounded.
#[derive(Debug)]
pub struct PrefetchSampler {
    bin: Arc<TokenBin>,
    cfg: SamplerConfig,
    accum: usize,
    depth: usize,
    rx: Option<Receiver<PrefetchItem>>,
    worker: Option<JoinHandle<()>>,
}

impl PrefetchSampler {
    /// Start a bounded background prefetch worker at `cursor`, producing steps
    /// of `accum` micro-batches each with queue capacity `depth`
    /// (`1..=MAX_PREFETCH_STEPS`).
    pub fn new(
        bin: Arc<TokenBin>,
        cfg: SamplerConfig,
        cursor: DataCursor,
        accum: usize,
        depth: usize,
    ) -> Result<Self, DataError> {
        if accum == 0 {
            return Err(DataError::new("prefetch: accum must be non-zero"));
        }
        if depth == 0 || depth > MAX_PREFETCH_STEPS {
            return Err(DataError::new(format!(
                "prefetch: depth {depth} must be in 1..={MAX_PREFETCH_STEPS}"
            )));
        }
        // Validate bin, cfg, and cursor synchronously before spawning the worker.
        BatchSampler::resume(&bin, cfg.clone(), cursor)?;
        let mut this = Self {
            bin,
            cfg,
            accum,
            depth,
            rx: None,
            worker: None,
        };
        this.spawn_worker(cursor)?;
        Ok(this)
    }

    /// Receive the next prefetched step (`accum` micro-batches and the cursor
    /// after them).
    pub fn next_step(&mut self) -> Result<(Vec<Batch>, DataCursor), DataError> {
        let rx = self
            .rx
            .as_ref()
            .ok_or_else(|| DataError::new("prefetch: worker is not running"))?;
        match rx.recv() {
            Ok(item) => item,
            Err(_) => Err(DataError::new("prefetch: worker channel closed")),
        }
    }

    /// Drain the prefetch queue, join the background worker cleanly, and
    /// restart prefetching from `cursor`.
    pub fn reset(&mut self, cursor: DataCursor) -> Result<(), DataError> {
        // Validate before tearing down or restarting.
        BatchSampler::resume(&self.bin, self.cfg.clone(), cursor)?;
        self.stop_worker();
        self.spawn_worker(cursor)
    }

    /// Shared reference to the underlying [`TokenBin`].
    pub fn bin(&self) -> &Arc<TokenBin> {
        &self.bin
    }

    /// Bounded prefetch queue depth in steps.
    pub fn depth(&self) -> usize {
        self.depth
    }

    fn spawn_worker(&mut self, cursor: DataCursor) -> Result<(), DataError> {
        let (tx, rx) = mpsc::sync_channel::<PrefetchItem>(self.depth);
        let bin = Arc::clone(&self.bin);
        let cfg = self.cfg.clone();
        let accum = self.accum;
        let handle = thread::Builder::new()
            .name("ojas-prefetch".to_string())
            .spawn(move || {
                let mut sampler = match BatchSampler::resume(&bin, cfg, cursor) {
                    Ok(s) => s,
                    Err(err) => {
                        let _ = tx.send(Err(err));
                        return;
                    }
                };
                loop {
                    let mut batches = Vec::with_capacity(accum);
                    let mut failed = None;
                    for _ in 0..accum {
                        match sampler.next_batch() {
                            Ok(batch) => batches.push(batch),
                            Err(err) => {
                                failed = Some(err);
                                break;
                            }
                        }
                    }
                    let item = match failed {
                        Some(err) => Err(err),
                        None => Ok((batches, sampler.cursor())),
                    };
                    let is_err = item.is_err();
                    if tx.send(item).is_err() || is_err {
                        break;
                    }
                }
            })
            .map_err(|e| DataError::new(format!("prefetch: spawn worker: {e}")))?;
        self.rx = Some(rx);
        self.worker = Some(handle);
        Ok(())
    }

    fn stop_worker(&mut self) {
        // Dropping the receiver unblocks any pending sync_channel::send in the
        // worker immediately so join completes without deadlock.
        drop(self.rx.take());
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for PrefetchSampler {
    fn drop(&mut self) {
        self.stop_worker();
    }
}
