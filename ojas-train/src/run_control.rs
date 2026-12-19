//! The run's bookkeeping, ported from `python/qd_train/run_control.py`: the wall-clock cap and
//! the clock it is measured on, the loss log and its digest, and the consumed-batch digest.
//!
//! Each piece keeps the property its Python original exists for:
//!
//! * [`WallClockCap`] is mandatory and bounded by [`MAX_CAP_S`] (the program's own 40 h,
//!   read-only under rule 2); [`RunClock`] refuses a clock that steps backwards rather than
//!   clamping it, because a clamped clock extends the cap silently.
//! * [`LossLog`] is strictly increasing in optimizer step, and its digest is sha256 over the
//!   exact numbers (`float.hex`), so two runs agree iff their digests agree -- and the digest
//!   is the one Python computes over the same points (`tests/pyjson_oracle.rs`).
//!
//! * [`tensor_ref_digest`] and [`sidecar_digest`] are `TensorRef.digest` and `_sidecar_digest`,
//!   the repo's canonical digest of a tensor set, which pins the span-head init file
//!   (Amendment 2 (iv); `tests/head_init.rs` checks them against Python's own functions).
//!
//! The consumed-batch digest ([`ConsumedPrefix`]) is here too; only the shard-specific folding
//! of a `Batch` (`Batch::fold_into`) lives beside the `Batch`, in `shards`.

use std::fmt;
use std::time::Instant;

use ojas_io::json::JsonValue as Value;
use ojas_io::sha256::{sha256, Sha256, Sha256State};

use super::pyjson::{dumps, float_hex, obj, PyJsonError, CANONICAL_ASCII};

/// `run_control.MAX_CAP_S`: 40 h. A cap above the program's cap is not a cap.
pub const MAX_CAP_S: f64 = 40.0 * 3600.0;

/// The cap a run that says `quick` carries when it names none (`real_ft_run.WALL_CLOCK_CAP_S`).
/// A registered run has no such default: see [`WallClockCap::resolve`]
/// (GAP-LORA2B-REDUCED-RUN-DEFAULT-CAP-1800S-2026-10-17: a registered run silently stopped after
/// about 13 steps on this value).
pub const QUICK_CAP_S: f64 = 1_800.0;

/// The value at which the ledger's canonical `ft` form omits `wall_clock_cap_s`. It is a
/// serialisation rule, kept equal to Python's so row hashes agree; it is never a run cap.
pub const DEFAULT_CAP_S: f64 = QUICK_CAP_S;

#[derive(Debug, Clone, PartialEq)]
/// Enumeration `RunControlError`.
pub enum RunControlError {
    /// `Invalid` variant (invalid).
    Invalid(String),
    /// Clock moved backwards relative to the high-water mark.
    ClockBackwards {
        /// Observed current timestamp in seconds.
        now: f64,
        /// Previous high-water timestamp in seconds.
        high_water: f64,
    },
}

impl fmt::Display for RunControlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(m) => f.write_str(m),
            Self::ClockBackwards { now, high_water } => write!(
                f,
                "the clock went backwards: {now}s elapsed now against {high_water}s already observed. \
                 Clamping the difference away would extend the cap by the size of the step back; fix \
                 the clock, the cap cannot be trusted until you do."
            ),
        }
    }
}

impl std::error::Error for RunControlError {}

/// The hard stop: positive, finite, at most [`MAX_CAP_S`]. There is no value meaning "no cap".
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WallClockCap {
    cap_s: f64,
}

impl WallClockCap {
    /// Creates a new instance.
    pub fn new(cap_s: f64) -> Result<Self, RunControlError> {
        if !cap_s.is_finite() {
            return Err(RunControlError::Invalid(format!(
                "cap_s must be finite, got {cap_s}"
            )));
        }
        if cap_s <= 0.0 {
            return Err(RunControlError::Invalid(format!(
                "cap_s must be positive, got {cap_s}"
            )));
        }
        if cap_s > MAX_CAP_S {
            return Err(RunControlError::Invalid(format!(
                "cap_s {cap_s}s exceeds MAX_CAP_S {MAX_CAP_S}s (40 h), the program's own cap. Rule 2: \
                 a kill criterion is read-only. Report that the cap was hit; do not raise it."
            )));
        }
        Ok(Self { cap_s })
    }

    /// The cap a run starts with. A registered run (`quick == false`) must name its cap: `None`
    /// is refused, never filled with a default. Only a run that says `quick` may omit it, and
    /// then it gets [`QUICK_CAP_S`]. The result is validated like [`WallClockCap::new`].
    pub fn resolve(cap_s: Option<f64>, quick: bool) -> Result<Self, RunControlError> {
        match (cap_s, quick) {
            (Some(c), _) => Self::new(c),
            (None, true) => Self::new(QUICK_CAP_S),
            (None, false) => Err(RunControlError::Invalid(
                "a registered run must name its wall-clock cap: there is no default. Pass the \
                 cap the registration was sized for, or mark the run quick (which excludes it \
                 from every decision)."
                    .into(),
            )),
        }
    }

    /// Executes or returns cap s.
    pub fn cap_s(&self) -> f64 {
        self.cap_s
    }

    /// Maximum allowed wall-clock cap ([`MAX_CAP_S`]), for runs without a tighter deadline.
    pub fn max() -> Self {
        Self { cap_s: MAX_CAP_S }
    }

    /// Executes or returns expired.
    pub fn expired(&self, elapsed_s: f64) -> bool {
        elapsed_s >= self.cap_s
    }
}

/// A monotonic source of seconds. Injected so a test drives the cap in microseconds.
pub trait Clock {
    /// Executes or returns now s.
    fn now_s(&self) -> f64;
}

/// `time.monotonic`'s counterpart.
pub struct MonotonicClock {
    origin: Instant,
}

impl MonotonicClock {
    /// Creates a new instance.
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
        }
    }
}

impl Default for MonotonicClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for MonotonicClock {
    fn now_s(&self) -> f64 {
        self.origin.elapsed().as_secs_f64()
    }
}

/// Elapsed time against a cap, with `RunControl.elapsed_s`'s refusal of a clock that steps back.
pub struct RunClock<'c> {
    clock: &'c dyn Clock,
    t0: f64,
    high_water: f64,
    cap: WallClockCap,
}

impl<'c> RunClock<'c> {
    /// Executes or returns start.
    pub fn start(clock: &'c dyn Clock, cap: WallClockCap) -> Result<Self, RunControlError> {
        let t0 = clock.now_s();
        if !t0.is_finite() {
            return Err(RunControlError::Invalid(format!(
                "clock reading at start is {t0}"
            )));
        }
        Ok(Self {
            clock,
            t0,
            high_water: 0.0,
            cap,
        })
    }

    /// Executes or returns elapsed s.
    pub fn elapsed_s(&mut self) -> Result<f64, RunControlError> {
        let now = self.clock.now_s();
        if !now.is_finite() {
            return Err(RunControlError::Invalid(format!("clock reading is {now}")));
        }
        let elapsed = now - self.t0;
        if elapsed < self.high_water {
            return Err(RunControlError::ClockBackwards {
                now: elapsed,
                high_water: self.high_water,
            });
        }
        self.high_water = elapsed;
        Ok(elapsed)
    }

    /// Polled by the loop at an optimizer-step boundary only.
    pub fn expired(&mut self) -> Result<bool, RunControlError> {
        let e = self.elapsed_s()?;
        Ok(self.cap.expired(e))
    }

    /// Executes or returns cap.
    pub fn cap(&self) -> WallClockCap {
        self.cap
    }
}

/// One optimizer step's loss, tagged with the batch it came from (`LossPoint`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LossPoint {
    /// Optimizer step (`optimizer_step`).
    pub optimizer_step: u64,
    /// Epoch (`epoch`).
    pub epoch: u64,
    /// Batch index (`batch_index`).
    pub batch_index: u64,
    /// Loss (`loss`).
    pub loss: f64,
}

impl LossPoint {
    fn validate(&self) -> Result<(), RunControlError> {
        if !self.loss.is_finite() {
            return Err(RunControlError::Invalid(format!(
                "LossPoint.loss must be finite, got {}",
                self.loss
            )));
        }
        if self.loss < 0.0 {
            return Err(RunControlError::Invalid(format!(
                "LossPoint.loss must be non-negative, got {}. A negative cross-entropy is not a small \
                 loss; it is a masking or normalisation bug.",
                self.loss
            )));
        }
        Ok(())
    }

    /// `LossPoint.to_json`: `{"epoch", "index", "loss_hex", "step"}`.
    pub fn to_json(&self) -> Result<Value, PyJsonError> {
        obj([
            ("step", Value::from(self.optimizer_step)),
            ("epoch", Value::from(self.epoch)),
            ("index", Value::from(self.batch_index)),
            ("loss_hex", Value::from(float_hex(self.loss)?)),
        ])
    }
}

/// The loss trajectory, append-only and strictly increasing in optimizer step.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LossLog {
    points: Vec<LossPoint>,
}

impl LossLog {
    /// Creates a new instance.
    pub fn new() -> Self {
        Self::default()
    }

    /// Executes or returns append.
    pub fn append(&mut self, point: LossPoint) -> Result<(), RunControlError> {
        point.validate()?;
        if self.points.len() as u64 >= super::schedule::MAX_LOSS_POINTS {
            return Err(RunControlError::Invalid(
                "loss log reached MAX_LOSS_POINTS; a loop that logs more steps than any schedule \
                 declares is not terminating"
                    .into(),
            ));
        }
        if let Some(last) = self.points.last() {
            if point.optimizer_step <= last.optimizer_step {
                return Err(RunControlError::Invalid(format!(
                    "optimizer step {} follows {}: the loss log is strictly increasing in step",
                    point.optimizer_step, last.optimizer_step
                )));
            }
        }
        self.points.push(point);
        Ok(())
    }

    /// Executes or returns points.
    pub fn points(&self) -> &[LossPoint] {
        &self.points
    }

    /// Executes or returns len.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Executes or returns is empty.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Executes or returns last.
    pub fn last(&self) -> Option<&LossPoint> {
        self.points.last()
    }

    /// Executes or returns to json.
    pub fn to_json(&self) -> Result<Value, PyJsonError> {
        Ok(Value::Array(
            self.points
                .iter()
                .map(LossPoint::to_json)
                .collect::<Result<_, _>>()?,
        ))
    }

    /// `LossLog.digest`: sha256 over `json.dumps([...], sort_keys=True, separators=(",", ":"))`.
    pub fn digest(&self) -> Result<String, PyJsonError> {
        let body = dumps(&self.to_json()?, CANONICAL_ASCII)?;
        Ok(hex(&sha256(body.as_bytes())))
    }
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    ojas_io::sha256::to_hex(bytes)
}

/// `run_control.ConsumedPrefix.DOMAIN`.
pub const CONSUMED_PREFIX_DOMAIN: &[u8] = b"qd-consumed-prefix-v1";
/// Rust-only (Python's trainer has one epoch): the tag between the domain and the earlier
/// epoch's digest in [`ConsumedPrefix::continuing`].
const CONSUMED_PREFIX_EPOCH_LINK: &[u8] = b"qd-consumed-prefix-epoch-link-v1";

/// `run_control.ConsumedPrefix`: a running sha256 over the batches consumed, in order. What
/// one batch folds is the caller's (`Batch::fold_into` for a shard `Batch`).
#[derive(Clone)]
pub struct ConsumedPrefix {
    hasher: Sha256,
    n: u64,
}

impl Default for ConsumedPrefix {
    fn default() -> Self {
        Self::new()
    }
}

/// One length-prefixed part fed into [`ConsumedPrefix::fold_parts`].
#[derive(Clone, Copy)]
pub enum FoldPart<'a> {
    /// Raw bytes.
    Bytes(&'a [u8]),
    /// `u32` values hashed as little-endian bytes without heap allocation.
    U32Le(&'a [u32]),
}

impl ConsumedPrefix {
    /// An empty prefix, seeded with the domain string.
    pub fn new() -> Self {
        let mut hasher = Sha256::new();
        hasher.update(CONSUMED_PREFIX_DOMAIN);
        Self { hasher, n: 0 }
    }

    /// A prefix that continues an earlier epoch's: seeded with the domain string, then the
    /// earlier digest (length-prefixed) and its fold count, so the digest of a second epoch
    /// commits to everything the first consumed and `n_folded` counts across epochs. Epoch 0
    /// never calls this, so its digest is `new()`'s and the Python oracle's.
    pub fn continuing(prior_digest: &str, prior_n: u64) -> Self {
        let mut prefix = Self::new();
        prefix.hasher.update(CONSUMED_PREFIX_EPOCH_LINK);
        prefix
            .hasher
            .update(&(prior_digest.len() as u64).to_be_bytes());
        prefix.hasher.update(prior_digest.as_bytes());
        prefix.n = prior_n;
        prefix
    }

    /// `ConsumedPrefix.fold(*parts)`: every part length-prefixed, the count first.
    pub fn fold(&mut self, parts: &[&[u8]]) {
        let mut head = [0u8; 5];
        head[1..5].copy_from_slice(&(parts.len() as u32).to_be_bytes());
        self.hasher.update(&head);
        for p in parts {
            self.hasher.update(&(p.len() as u64).to_be_bytes());
            self.hasher.update(p);
        }
        self.n += 1;
    }

    /// Like [`Self::fold`], but streams [`FoldPart::U32Le`] through a fixed stack buffer
    /// with zero heap allocations, producing the exact same SHA-256 digest as [`Self::fold`]
    /// over materialized byte slices.
    pub fn fold_parts(&mut self, parts: &[FoldPart<'_>]) {
        let mut head = [0u8; 5];
        head[1..5].copy_from_slice(&(parts.len() as u32).to_be_bytes());
        self.hasher.update(&head);
        let mut buf = [0u8; 256];
        for part in parts {
            match part {
                FoldPart::Bytes(p) => {
                    self.hasher.update(&(p.len() as u64).to_be_bytes());
                    self.hasher.update(p);
                }
                FoldPart::U32Le(vals) => {
                    let byte_len = (vals.len() as u64) * 4;
                    self.hasher.update(&byte_len.to_be_bytes());
                    for chunk in vals.chunks(64) {
                        let n = chunk.len() * 4;
                        for (i, &v) in chunk.iter().enumerate() {
                            buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                        }
                        self.hasher.update(&buf[..n]);
                    }
                }
            }
        }
        self.n += 1;
    }

    /// Fold an 8-byte big-endian `index` followed by little-endian `u32` slices without
    /// heap-allocating temporary byte vectors. Produces the exact same digest as calling
    /// [`ConsumedPrefix::fold`] with `[&index.to_be_bytes(), &le_bytes(s0), ...]`.
    pub fn fold_index_and_u32_slices(&mut self, index: u64, slices: &[&[u32]]) {
        let n_parts = 1 + slices.len();
        let mut head = [0u8; 5];
        head[1..5].copy_from_slice(&(n_parts as u32).to_be_bytes());
        self.hasher.update(&head);
        self.hasher.update(&8u64.to_be_bytes());
        self.hasher.update(&index.to_be_bytes());
        let mut buf = [0u8; 256];
        for slice in slices {
            let byte_len = (slice.len() as u64) * 4;
            self.hasher.update(&byte_len.to_be_bytes());
            for chunk in slice.chunks(64) {
                for (dst, &val) in buf.as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
                    *dst = val.to_le_bytes();
                }
                self.hasher.update(&buf[..chunk.len() * 4]);
            }
        }
        self.n += 1;
    }

    /// Snapshot the intermediate SHA-256 state and fold count for O(1) checkpoint resume.
    pub fn snapshot(&self) -> (Sha256State, u64) {
        (self.hasher.snapshot(), self.n)
    }

    /// Restore a [`ConsumedPrefix`] directly from a checkpoint snapshot.
    pub fn from_snapshot(state: Sha256State, n: u64) -> Result<Self, RunControlError> {
        let hasher = Sha256::from_snapshot(state)
            .map_err(|e| RunControlError::Invalid(format!("invalid sha256 snapshot: {e}")))?;
        Ok(Self { hasher, n })
    }

    /// Batches folded.
    pub fn n_folded(&self) -> u64 {
        self.n
    }

    /// The digest so far.
    pub fn hexdigest(&self) -> String {
        hex(&self.hasher.clone().finalize())
    }
}

/// Domain tag for constant-time cursor-based consumed digests.
const CURSOR_DIGEST_DOMAIN: &[u8] = b"qd-cursor-digest-v1";

/// Constant-time digest of a training cursor, bound to any prior-epoch link,
/// optional token-shard digest, seed, epoch, and batches consumed in this epoch.
pub fn cursor_digest(
    prior: Option<(&str, u64)>,
    shard_digest: Option<&str>,
    seed: u64,
    epoch: u64,
    consumed_in_epoch: u64,
) -> String {
    let mut h = Sha256::new();
    h.update(CURSOR_DIGEST_DOMAIN);
    match prior {
        Some((digest, n)) => {
            h.update(&[1u8]);
            h.update(&(digest.len() as u64).to_be_bytes());
            h.update(digest.as_bytes());
            h.update(&n.to_be_bytes());
        }
        None => h.update(&[0u8]),
    }
    match shard_digest {
        Some(digest) => {
            h.update(&[1u8]);
            h.update(&(digest.len() as u64).to_be_bytes());
            h.update(digest.as_bytes());
        }
        None => h.update(&[0u8]),
    }
    h.update(&seed.to_be_bytes());
    h.update(&epoch.to_be_bytes());
    h.update(&consumed_in_epoch.to_be_bytes());
    hex(&h.finalize())
}

/// `run_control._TENSOR_REF_DOMAIN`.
pub const TENSOR_REF_DOMAIN: &[u8] = b"qd-tensor-ref-v1";
/// `run_control._SIDECAR_DOMAIN`.
pub const SIDECAR_DOMAIN: &[u8] = b"qd-checkpoint-sidecar-v1";

/// `TensorRef.digest` (`run_control.py:1140-1158`): sha256 over the domain, then the dtype name,
/// the shape and the bytes, each length-prefixed big-endian (u32 for the name and the rank, u64
/// for every axis and the byte count). `data` is the tensor's little-endian bytes. A byte count
/// that disagrees with the shape is refused, as `TensorRef` refuses it.
pub fn tensor_ref_digest(
    dtype: &str,
    shape: &[usize],
    element_bytes: usize,
    data: &[u8],
) -> Result<String, RunControlError> {
    let elems = shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .and_then(|n| n.checked_mul(element_bytes))
        .ok_or_else(|| RunControlError::Invalid(format!("shape {shape:?} overflows")))?;
    if elems != data.len() {
        return Err(RunControlError::Invalid(format!(
            "a {dtype} tensor of shape {shape:?} is {elems} bytes and this one carries {}",
            data.len()
        )));
    }
    let name_len =
        u32::try_from(dtype.len()).map_err(|e| RunControlError::Invalid(e.to_string()))?;
    let rank = u32::try_from(shape.len()).map_err(|e| RunControlError::Invalid(e.to_string()))?;
    let mut h = Sha256::new();
    h.update(TENSOR_REF_DOMAIN);
    h.update(&name_len.to_be_bytes());
    h.update(dtype.as_bytes());
    h.update(&rank.to_be_bytes());
    for &axis in shape {
        h.update(&(axis as u64).to_be_bytes());
    }
    h.update(&(data.len() as u64).to_be_bytes());
    h.update(data);
    Ok(hex(&h.finalize()))
}

/// `run_control._sidecar_digest` (`run_control.py:1308-1322`): sha256 over the domain, the
/// count (u64 big-endian), then for each name in sorted order its UTF-8 length (u64), the name
/// and the 32 raw bytes of its tensor digest. Python sorts `str` by code point and UTF-8 byte
/// order is code-point order, so sorting the Rust strings gives the same sequence. A repeated
/// name, or a digest that is not 64 lowercase hex characters, is refused.
pub fn sidecar_digest(tensors: &[(String, String)]) -> Result<String, RunControlError> {
    let mut sorted: Vec<&(String, String)> = tensors.iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    if let Some(w) = sorted.windows(2).find(|w| w[0].0 == w[1].0) {
        return Err(RunControlError::Invalid(format!(
            "{} is named twice in one tensor set",
            w[0].0
        )));
    }
    let mut h = Sha256::new();
    h.update(SIDECAR_DOMAIN);
    h.update(&(sorted.len() as u64).to_be_bytes());
    for (name, digest) in sorted {
        let raw = unhex32(digest).ok_or_else(|| {
            RunControlError::Invalid(format!("{name}: digest {digest:?} is not a sha256"))
        })?;
        h.update(&(name.len() as u64).to_be_bytes());
        h.update(name.as_bytes());
        h.update(&raw);
    }
    Ok(hex(&h.finalize()))
}

fn unhex32(s: &str) -> Option<[u8; 32]> {
    let b = s.as_bytes();
    if b.len() != 64 {
        return None;
    }
    let nibble = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    };
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        *o = (nibble(b[2 * i])? << 4) | nibble(b[2 * i + 1])?;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn an_empty_prefix_has_a_real_digest() {
        let empty = ConsumedPrefix::new().hexdigest();
        assert_eq!(empty.len(), 64);
        let mut one = ConsumedPrefix::new();
        one.fold(&[b"ab"]);
        let mut two = ConsumedPrefix::new();
        two.fold(&[b"a", b"b"]);
        assert_ne!(
            one.hexdigest(),
            two.hexdigest(),
            "parts are length-prefixed"
        );
    }

    struct Fake(Cell<f64>);
    impl Clock for Fake {
        fn now_s(&self) -> f64 {
            self.0.get()
        }
    }

    #[test]
    fn the_cap_is_mandatory_bounded_and_refuses_a_clock_that_steps_back() {
        assert!(WallClockCap::new(0.0).is_err());
        assert!(WallClockCap::new(f64::INFINITY).is_err());
        assert!(WallClockCap::new(MAX_CAP_S + 1.0).is_err());
        let clock = Fake(Cell::new(100.0));
        let mut rc = RunClock::start(&clock, WallClockCap::new(10.0).unwrap()).unwrap();
        clock.0.set(105.0);
        assert!(!rc.expired().unwrap());
        clock.0.set(110.0);
        assert!(
            rc.expired().unwrap(),
            "elapsed == cap is expired, as Python's >="
        );
        clock.0.set(104.0);
        assert!(matches!(
            rc.elapsed_s(),
            Err(RunControlError::ClockBackwards { .. })
        ));
    }

    #[test]
    fn a_registered_run_has_no_default_cap_and_only_quick_may_omit_it() {
        assert!(matches!(
            WallClockCap::resolve(None, false),
            Err(RunControlError::Invalid(m)) if m.contains("no default")
        ));
        assert_eq!(
            WallClockCap::resolve(Some(21_600.0), false)
                .unwrap()
                .cap_s(),
            21_600.0
        );
        assert_eq!(
            WallClockCap::resolve(None, true).unwrap().cap_s(),
            QUICK_CAP_S
        );
        assert!(
            WallClockCap::resolve(Some(0.0), true).is_err(),
            "an explicit bad cap is not defaulted"
        );
        assert!(WallClockCap::resolve(Some(MAX_CAP_S + 1.0), false).is_err());
    }

    #[test]
    fn the_loss_log_is_strictly_increasing_and_refuses_what_is_not_a_loss() {
        let mut log = LossLog::new();
        let p = |s, l| LossPoint {
            optimizer_step: s,
            epoch: 0,
            batch_index: s,
            loss: l,
        };
        log.append(p(0, 1.5)).unwrap();
        assert!(log.append(p(0, 1.0)).is_err(), "a repeated step");
        assert!(log.append(p(1, f64::NAN)).is_err());
        assert!(log.append(p(1, -0.5)).is_err());
        log.append(p(1, 0.75)).unwrap();
        assert_eq!(
            dumps(&log.to_json().unwrap(), CANONICAL_ASCII).unwrap(),
            "[{\"epoch\":0,\"index\":0,\"loss_hex\":\"0x1.8000000000000p+0\",\"step\":0},\
             {\"epoch\":0,\"index\":1,\"loss_hex\":\"0x1.8000000000000p-1\",\"step\":1}]"
        );
    }
}
