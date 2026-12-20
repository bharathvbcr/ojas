//! The training loop: `trainer._train_loop` (`python/qd_train/trainer.py:730-952`) and
//! `QwenDecisionStep.apply` (`python/qd_train/backbone.py:1187-1195`), over any
//! [`StepProvider`].
//!
//! **One optimizer step**, as the PyTorch trainer takes it (`grad_accum` micro-batches, 1 in
//! every `tools/real_ft_run.py` run):
//!
//! 1. Each micro-batch's sequences go through [`StepProvider::accumulate`] one at a time into
//!    the bank (the first sequence of the step overwrites, the rest add), with the batch-mean
//!    scale its [`Objective`] chose; a loss outside the model (Lappi's span head) reads hidden
//!    states and hands its gradient back through the callback, and accumulates its own
//!    parameters' gradients on the host ([`HostParams`]). A provider that runs several
//!    sequences of one width in one pass ([`StepProvider::batch_rows`], under a `RowBatch` its
//!    caller selected) gets them grouped by width instead (`row_passes`); by default every
//!    sequence is its own pass, in plan order.
//! 2. The micro-batch's loss is the objective's; a **non-finite loss stops the run here**,
//!    before the clip, before AdamW, so no moment ever sees it (`AccumulationGroup.add`, rule 3).
//!    Under [`NonFinitePolicy::SkipBatch`] the group it fell in is dropped instead, up to
//!    [`MAX_CONSECUTIVE_SKIPS`] in a row.
//! 3. When the group is full: the group's loss is the plain mean of its micro-batches' (rule 4;
//!    the gradients are summed, not averaged -- torch's `backward()` per micro-batch does the
//!    same). The clip coefficient is `max_norm / (norm + 1e-6)`, at most 1, from the provider's
//!    squared norm plus the host parameters' (`clip_grad_norm_` over tower and head together);
//!    a non-finite norm is refused before AdamW -- stricter than torch, which would write NaN
//!    parameters, and the reason this loop can promise the moments never move on a bad step.
//! 4. AdamW: the provider with per-entry learning-rate scales and weight decays from Lappi's
//!    recipe ([`super::recipe`]), the host parameters with the same scalars at scale 1.0 (the
//!    span head joins the base group), the same `t`, the same clip coefficient.
//! 5. The cap is polled only between groups (rule 2), so no half-accumulated gradient is
//!    discarded; overshoot is at most one step.
//!
//! **Bookkeeping**, each a port: the loss log and its digest, the consumed-batch digest, strictly
//! increasing batch indices, refusal of a partial group at the end of the data (rule 1), a
//! checkpoint that resumes the exact trajectory (the consumed digest of the skipped prefix must
//! match), and the three termination reasons.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fmt;
use std::fs;
use std::io::{Read as _, Write as _};
use std::path::{Component, Path, PathBuf};

use ojas_io::json::{parse_json, JsonValue as Value, DEFAULT_MAX_INPUT_BYTES};
use ojas_io::sha256::{handle_sha256_hex, sha256, Sha256};
use ojas_io::{open_nofollow, read_regular_text, IoError};

use super::adamw::{adamw_entry_check, EntryState, Moments};
use super::pyjson::{dumps, float_fromhex, float_hex, obj, PyJsonError, CANONICAL};
use super::recipe::{self, OptimizerRecipe};
use super::run_control::{
    cursor_digest, hex, Clock, ConsumedPrefix, LossLog, LossPoint, RunClock, RunControlError,
    WallClockCap,
};
use super::schedule::{Decay, DecayJson, LrSchedule, LrScheduleJson, ScheduleError};
use super::step::{
    AdamWConfig, BankMode, BatchStepProvider, CheckpointContext, PackedSequenceJob, ParamSpec,
    RowTargets, SequenceJob, StepError, StepProvider,
};

/// `run_control.MAX_GRAD_ACCUM`.
pub const MAX_GRAD_ACCUM: u32 = 4096;

/// Maximum consecutive non-finite batches skipped under [`NonFinitePolicy::SkipBatch`] before
/// failing with [`TrainError::NonFinite`].
pub const MAX_CONSECUTIVE_SKIPS: u32 = 8;

/// What [`Trainer`] does when a step produces a non-finite loss or gradient norm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NonFinitePolicy {
    /// Refuse the step immediately and return [`TrainError::NonFinite`]. No optimizer step is
    /// applied and no moment moves.
    #[default]
    Abort,
    /// Skip the batch without applying an optimizer step. After [`MAX_CONSECUTIVE_SKIPS`]
    /// consecutive skips, fail with [`TrainError::NonFinite`].
    SkipBatch,
}

/// Lifecycle state of a [`Trainer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TrainState {
    /// Ready to execute training steps.
    #[default]
    Ready,
    /// A fatal error left model or optimizer state inconsistent (for example a mid-update
    /// failure). Further training steps are refused with [`TrainError::Poisoned`].
    Poisoned,
}

/// The checkpoint directory format this module writes and reads. v2 adds each host entry's own
/// AdamW step count (`host_steps`). A v1 checkpoint has no counts and is refused: resuming it
/// would have to guess them.
pub const CHECKPOINT_FORMAT: &str = "qd-train-checkpoint-v2";

/// Largest `trainer.json` a resume reads: the byte limit of the JSON parser that then reads it,
/// so a body the parser would refuse is refused before it is allocated.
pub const MAX_TRAINER_JSON_BYTES: u64 = DEFAULT_MAX_INPUT_BYTES as u64;

/// Largest `host.f32` a resume reads (4 GiB: the host parameters and both moments of a head,
/// not a model). The file must also be exactly the size its `host_entries` shapes imply.
pub const MAX_HOST_STATE_BYTES: u64 = 1 << 32;

/// Largest single provider file a checkpoint hashes (256 GiB). It is hashed in bounded chunks,
/// never held, so this bounds time, not memory.
pub const MAX_PROVIDER_FILE_BYTES: u64 = 1 << 38;

/// Most files, and deepest nesting, found under a checkpoint's `provider/` directory. A provider
/// writes a handful of files (the adapter provider writes two, one level down).
const MAX_PROVIDER_FILES: usize = 4096;
const MAX_PROVIDER_DEPTH: usize = 8;

#[derive(Debug, Clone, PartialEq)]
/// Enumeration `TrainError`.
pub enum TrainError {
    /// `TrainerContractViolation`: the run was asked to do something its contract forbids.
    Refused(String),
    /// A non-finite loss or gradient norm. The step it belongs to was not applied.
    NonFinite(String),
    /// The trainer is poisoned after a prior fatal mid-update error and cannot step further.
    Poisoned(String),
    /// `Step` variant (step).
    Step(StepError),
    /// `Schedule` variant (schedule).
    Schedule(ScheduleError),
    /// `RunControl` variant (run control).
    RunControl(RunControlError),
    /// `Json` variant (json).
    Json(PyJsonError),
    /// `Io` variant (io).
    Io(String),
}

impl fmt::Display for TrainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused(m) => write!(f, "refused: {m}"),
            Self::NonFinite(m) => write!(f, "non-finite: {m}"),
            Self::Poisoned(m) => write!(f, "trainer poisoned: {m}"),
            Self::Step(e) => e.fmt(f),
            Self::Schedule(e) => e.fmt(f),
            Self::RunControl(e) => e.fmt(f),
            Self::Json(e) => e.fmt(f),
            Self::Io(m) => write!(f, "io: {m}"),
        }
    }
}

/// The wrapped errors were `#[error(transparent)]`: `source()` is the inner error's own
/// source, not the inner error.
impl std::error::Error for TrainError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Step(e) => e.source(),
            Self::Schedule(e) => e.source(),
            Self::RunControl(e) => e.source(),
            Self::Json(e) => e.source(),
            Self::Refused(_) | Self::NonFinite(_) | Self::Poisoned(_) | Self::Io(_) => None,
        }
    }
}

impl From<StepError> for TrainError {
    fn from(e: StepError) -> Self {
        Self::Step(e)
    }
}

impl From<ScheduleError> for TrainError {
    fn from(e: ScheduleError) -> Self {
        Self::Schedule(e)
    }
}

impl From<RunControlError> for TrainError {
    fn from(e: RunControlError) -> Self {
        Self::RunControl(e)
    }
}

impl From<PyJsonError> for TrainError {
    fn from(e: PyJsonError) -> Self {
        Self::Json(e)
    }
}

fn io(path: &Path, e: impl std::fmt::Display) -> TrainError {
    TrainError::Io(format!("{}: {e}", path.display()))
}

/// An ojas-io failure, which already names its path. What the file system said stays
/// [`TrainError::Io`]; what ojas-io itself refused (not a regular file, a symbolic link, over a
/// cap, not UTF-8) is [`TrainError::Refused`].
fn from_io(e: IoError) -> TrainError {
    if e.is_refusal() || e.io_kind().is_none() {
        TrainError::Refused(e.detail().to_owned())
    } else {
        TrainError::Io(e.detail().to_owned())
    }
}

/// Open the regular file at `path` without following a symbolic link, refusing one longer than
/// `cap` bytes. `what` names the cap in the refusal. The one open every checkpoint-internal
/// file other than `trainer.json` goes through.
fn open_capped(path: &Path, cap: u64, what: &str) -> Result<(fs::File, u64), TrainError> {
    let file = open_nofollow(path).map_err(from_io)?;
    let len = file.metadata().map_err(|e| io(path, e))?.len();
    if len > cap {
        return Err(TrainError::Refused(format!(
            "{}: {len} bytes, above the {cap}-byte {what}",
            path.display()
        )));
    }
    Ok((file, len))
}

/// The sha256 of the regular file at `path`, hashed in bounded chunks from one handle.
fn file_digest(path: &Path, cap: u64, what: &str) -> Result<String, TrainError> {
    let (file, _) = open_capped(path, cap, what)?;
    handle_sha256_hex(&file).map_err(|e| match from_io(e) {
        TrainError::Io(d) => TrainError::Io(format!("{}: {d}", path.display())),
        TrainError::Refused(d) => TrainError::Refused(format!("{}: {d}", path.display())),
        other => other,
    })
}

/// A `provider_files` key is a plain relative name: one or more normal components, UTF-8, no
/// NUL, written with `/`. This is exactly what the checkpoint writer records (the path of a file
/// the provider wrote, under the provider directory), so the one function builds the key on
/// write and judges it on read; anything else (`/dev/zero`, `..`, `a/./b`, `a//b`, `a/`, the
/// empty string) is a key the writer never produces and is refused.
fn provider_key(rel: &Path) -> Result<String, TrainError> {
    let mut key = String::new();
    for part in rel.components() {
        let Component::Normal(name) = part else {
            return Err(TrainError::Refused(format!(
                "provider file {rel:?} is not a plain relative name"
            )));
        };
        let name = name.to_str().ok_or_else(|| {
            TrainError::Refused(format!("provider file {rel:?} is not valid UTF-8"))
        })?;
        if !key.is_empty() {
            key.push('/');
        }
        key.push_str(name);
    }
    if key.is_empty() {
        return Err(TrainError::Refused(
            "a provider file with an empty name".into(),
        ));
    }
    Ok(key)
}

/// A recorded key, accepted only if it is already in [`provider_key`]'s form.
fn recorded_provider_key(raw: &str) -> Result<String, TrainError> {
    let refused = || {
        TrainError::Refused(format!(
            "provider_files key {raw:?} is not a plain relative name"
        ))
    };
    if raw.contains('\0') {
        return Err(refused());
    }
    match provider_key(Path::new(raw)) {
        Ok(key) if key == raw => Ok(key),
        _ => Err(refused()),
    }
}

/// Every regular file under `dir`, as [`provider_key`] names them. A symbolic link, a FIFO, a
/// device or a socket is refused without being opened; nesting and file count are bounded.
fn provider_tree(dir: &Path) -> Result<BTreeSet<String>, TrainError> {
    fn walk(
        dir: &Path,
        rel: &mut Vec<String>,
        out: &mut BTreeSet<String>,
    ) -> Result<(), TrainError> {
        if rel.len() >= MAX_PROVIDER_DEPTH {
            return Err(TrainError::Refused(format!(
                "{}: provider files nested deeper than {MAX_PROVIDER_DEPTH}",
                dir.display()
            )));
        }
        for entry in fs::read_dir(dir).map_err(|e| io(dir, e))? {
            let entry = entry.map_err(|e| io(dir, e))?;
            let path = entry.path();
            let name = entry.file_name().into_string().map_err(|n| {
                TrainError::Refused(format!("{}: {n:?} is not valid UTF-8", dir.display()))
            })?;
            let kind = entry.file_type().map_err(|e| io(&path, e))?;
            if kind.is_symlink() {
                return Err(TrainError::Refused(format!(
                    "{}: a provider file may not be a symbolic link",
                    path.display()
                )));
            } else if kind.is_dir() {
                rel.push(name);
                walk(&path, rel, out)?;
                rel.pop();
            } else if kind.is_file() {
                if out.len() >= MAX_PROVIDER_FILES {
                    return Err(TrainError::Refused(format!(
                        "{}: more than {MAX_PROVIDER_FILES} provider files",
                        dir.display()
                    )));
                }
                let key = rel
                    .iter()
                    .map(String::as_str)
                    .chain(std::iter::once(name.as_str()))
                    .collect::<Vec<_>>()
                    .join("/");
                out.insert(key);
            } else {
                return Err(TrainError::Refused(format!(
                    "{}: not a regular file or directory",
                    path.display()
                )));
            }
        }
        Ok(())
    }
    // The walk refuses links below `dir`; `dir` itself must not be one either, or the whole
    // tree would be read from wherever it points.
    let top = fs::symlink_metadata(dir).map_err(|e| io(dir, e))?;
    if !top.file_type().is_dir() {
        return Err(TrainError::Refused(format!(
            "{}: the provider directory is not a plain directory",
            dir.display()
        )));
    }
    let mut out = BTreeSet::new();
    walk(dir, &mut Vec::new(), &mut out)?;
    Ok(out)
}

/// The bytes of `host.f32`: opened without following a link, exactly `expected` bytes long
/// (judged from the handle's length before anything is allocated, and at most
/// [`MAX_HOST_STATE_BYTES`]), read once from that handle, and refused if it changed length
/// while it was read.
fn read_host_state(path: &Path, expected: u64) -> Result<Vec<u8>, TrainError> {
    let (mut file, len) = open_capped(path, MAX_HOST_STATE_BYTES, "host state byte cap")?;
    if len != expected {
        return Err(TrainError::Refused(format!(
            "{} is {len} bytes, {} than its entries ({expected} bytes)",
            path.display(),
            if len < expected { "shorter" } else { "longer" }
        )));
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(usize::try_from(len).map_err(|_| {
            TrainError::Refused(format!("{}: {len} bytes do not fit memory", path.display()))
        })?)
        .map_err(|e| io(path, e))?;
    (&mut file)
        .take(len.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| io(path, e))?;
    if bytes.len() as u64 != len {
        return Err(TrainError::Refused(format!(
            "{} changed length while it was read ({len} bytes, then {})",
            path.display(),
            bytes.len()
        )));
    }
    Ok(bytes)
}

/// The recorded provider files are exactly the files in the provider directory. The provider
/// loads from that directory, so a file there that the checkpoint did not hash would be loaded
/// unchecked, and a hashed file that is gone would be loaded from nothing.
fn check_provider_set(provider_dir: &Path, keys: &BTreeSet<String>) -> Result<(), TrainError> {
    let found = provider_tree(provider_dir)?;
    let unlisted: Vec<&String> = found.difference(keys).collect();
    let missing: Vec<&String> = keys.difference(&found).collect();
    if unlisted.is_empty() && missing.is_empty() {
        return Ok(());
    }
    Err(TrainError::Refused(format!(
        "{}: the files here are not the files provider_files lists; unlisted {unlisted:?} \
         (not covered by the checkpoint's digests: delete them, e.g. a Finder .DS_Store), \
         listed but absent {missing:?}",
        provider_dir.display()
    )))
}

/// A batch the loop can account for: its index in the epoch's order, and the bytes that say
/// what it trains on.
pub trait ConsumedBatch {
    /// `Batch.index`: strictly increasing within an epoch.
    fn index(&self) -> u64;

    /// Fold this batch into `prefix` exactly as `trainer._fold` does, so the digest is the one
    /// Python computes over the same batch: for a real shard `Batch`,
    /// the shard `Batch::fold_into`; for anything else, one call to [`ConsumedPrefix::fold`]
    /// with the parts `[index (8 bytes BE), bucket (8 bytes BE), tokens, lengths, slot_kind,
    /// target_index, span_target, line_starts]`, each array as its numpy buffer's bytes (C
    /// order, its own dtype) and an absent optional array as no bytes.
    fn fold_into(&self, prefix: &mut ConsumedPrefix) -> Result<(), TrainError>;
}

/// Parameters trained on the host beside the provider's (Lappi's span head).
///
/// A gradient is `None` until a loss reaches the tensor, as torch's `p.grad` is after
/// `zero_grad(set_to_none=True)`. The loop skips a `None` entry's AdamW step entirely
/// ([`super::adamw::adamw_entry_step`]). This matters for the span head: a letter-only batch
/// never reaches it.
pub trait HostParams {
    /// One entry per tensor, in a fixed order.
    fn entries(&self) -> Vec<ParamSpec>;
    /// Reset every gradient to `None`. Called at the start of each optimizer step.
    fn zero_grads(&mut self);
    /// Every gradient, in [`HostParams::entries`] order: `None` where no loss reached the tensor
    /// since [`HostParams::zero_grads`].
    fn grads(&self) -> Vec<Option<&[f32]>>;
    /// Every value, in [`HostParams::entries`] order.
    fn values(&self) -> Vec<&[f32]>;
    /// `(value, gradient)` of every tensor, in [`HostParams::entries`] order.
    fn values_and_grads(&mut self) -> Vec<(&mut [f32], Option<&[f32]>)>;
}

/// One sequence of a micro-batch, as the objective plans it.
#[derive(Debug, Clone, PartialEq)]
pub struct SequenceWork {
    /// Tokens (`tokens`).
    pub tokens: Vec<u32>,
    /// Positions (`positions`).
    pub positions: Vec<u32>,
    /// Targets (`targets`).
    pub targets: Vec<u32>,
    /// Hidden at (`hidden_at`).
    pub hidden_at: Vec<u32>,
}

/// What a micro-batch contributed to the run's counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BatchCounts {
    /// Supervised tokens (`supervised_tokens`).
    pub supervised_tokens: u64,
    /// Span rows (`span_rows`).
    pub span_rows: u64,
    /// Padded positions (`padded_positions`).
    pub padded_positions: u64,
    /// Total positions (`total_positions`).
    pub total_positions: u64,
}

impl BatchCounts {
    fn add(&mut self, o: &BatchCounts) {
        self.supervised_tokens += o.supervised_tokens;
        self.span_rows += o.span_rows;
        self.padded_positions += o.padded_positions;
        self.total_positions += o.total_positions;
    }
}

/// A micro-batch's plan: its sequences, the scale of the provider's own row loss, its counts.
#[derive(Debug, Clone, PartialEq)]
pub struct MicroBatchPlan {
    /// Sequences (`sequences`).
    pub sequences: Vec<SequenceWork>,
    /// Row scale (`row_scale`).
    pub row_scale: f32,
    /// Counts (`counts`).
    pub counts: BatchCounts,
}

/// A borrowed packed multi-sequence plan that avoids cloning tokens/targets when the
/// [`StepProvider`] supports packed execution ([`StepProvider::supports_packed`]).
#[derive(Debug, Clone, PartialEq)]
pub struct PackedBatchPlan<'a> {
    /// Borrowed concatenated input token ids.
    pub tokens: &'a [u32],
    /// Optional explicit scored token positions in `0..tokens.len()`.
    /// When `None`, every position `0..targets.len()` is scored.
    pub positions: Option<Vec<u32>>,
    /// Concatenated target token ids aligned with `positions` (or `0..tokens.len()` when
    /// `positions` is `None`).
    pub targets: Cow<'a, [u32]>,
    /// Cumulative segment boundary offsets (`[0, ..., tokens.len()]`).
    pub cu_seqlens: Cow<'a, [u32]>,
    /// Loss scale applied to every scored row in this packed micro-batch.
    pub row_scale: f32,
    /// Row and token counts contributed by this micro-batch.
    pub counts: BatchCounts,
}

/// A micro-batch's loss and its named channels (Lappi: `letter`, `span`).
#[derive(Debug, Clone, PartialEq)]
pub struct MicroLoss {
    /// Total (`total`).
    pub total: f64,
    /// Channels (`channels`).
    pub channels: Vec<(String, f64)>,
}

/// What the loop trains toward: how a batch becomes sequence jobs, the loss outside the model,
/// and how the micro-batch's loss is formed. Lappi's letter + span objective is
/// `LetterSpanObjective` (the `objective` module).
pub trait Objective {
    /// Public item.
    type Batch: ConsumedBatch;

    /// The ledger's run kind (`ft`).
    fn run_kind(&self) -> &'static str;

    /// Plan one micro-batch. Called once per batch, before any of its sequences runs.
    fn plan(&mut self, batch: &Self::Batch) -> Result<MicroBatchPlan, TrainError>;

    /// Optional borrowed packed multi-sequence plan. When [`StepProvider::supports_packed`] is
    /// true and this returns `Ok(Some(..))`, [`Trainer::train`] executes the entire micro-batch in a
    /// single [`StepProvider::accumulate_packed`] call without cloning token/target buffers.
    fn plan_packed<'b>(
        &mut self,
        _batch: &'b Self::Batch,
    ) -> Result<Option<PackedBatchPlan<'b>>, TrainError> {
        Ok(None)
    }

    /// Plan one micro-batch by value, avoiding cloning batch vectors when possible.
    /// Defaults to delegating to [`Objective::plan`].
    fn plan_owned(&mut self, batch: Self::Batch) -> Result<MicroBatchPlan, TrainError> {
        self.plan(&batch)
    }

    /// Optional content digest (e.g. SHA-256 hex) of the backing token shard, bound into
    /// checkpoints and verified in constant time on resume.
    fn shard_digest(&self) -> Option<&str>;

    /// The outside loss's gradient at sequence `seq` of the batch last planned: `hidden` is
    /// `[positions.len(), width]`, row-major; returns the same shape. Accumulates the host
    /// parameters' own gradients as a side effect.
    fn hidden_grad(
        &mut self,
        seq: usize,
        positions: &[u32],
        hidden: &[f32],
        width: usize,
    ) -> Result<Vec<f32>, TrainError>;

    /// Close the micro-batch last planned, given the provider's unscaled row-loss sum per
    /// sequence.
    fn close(&mut self, row_loss_sums: &[f64]) -> Result<MicroLoss, TrainError>;

    /// The host parameters this objective trains, if any.
    fn host(&mut self) -> Option<&mut dyn HostParams>;

    /// The host parameters, read-only.
    fn host_ref(&self) -> Option<&dyn HostParams>;
}

/// Why a loop stopped (`TerminationReason`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Termination {
    /// `DataExhausted` variant (data exhausted).
    DataExhausted,
    /// `StepsExhausted` variant (steps exhausted).
    StepsExhausted,
    /// `WallClockCap` variant (wall clock cap).
    WallClockCap,
    /// [`EtaRule`]: the projected run would not finish inside the cap, so it stopped early
    /// rather than be cut off by it.
    EtaRule,
}

impl Termination {
    /// Executes or returns as str.
    pub fn as_str(&self) -> &'static str {
        match self {
            Termination::DataExhausted => "data_exhausted",
            Termination::StepsExhausted => "steps_exhausted",
            Termination::WallClockCap => "wall_clock_cap",
            Termination::EtaRule => "eta_rule",
        }
    }

    /// Whether the run ended because it ran out of work, not because it ran out of time.
    pub fn finished(&self) -> bool {
        matches!(
            self,
            Termination::DataExhausted | Termination::StepsExhausted
        )
    }
}

/// Rung (d)'s early stop (`AUDIT/ojas-training-2026-10-01/fable-rung-d-resize.md`): once
/// optimizer step `at_step` has completed, project this process's elapsed time to the end of
/// the schedule and stop with [`Termination::EtaRule`] when the projection exceeds the cap
/// less `margin_s`. For a fresh run that is `elapsed / at_step * total_steps > cap - margin_s`
/// (rung (d): `elapsed / 10 * 200 > 21600 - 900`). A resumed run's clock and cap are its own
/// process's, so the projection is over the steps this process took and has left
/// (`at_step - first_step` of `total_steps - first_step`); a run resumed at or past `at_step`
/// was projected by the process that took that step, and is not projected again.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EtaRule {
    /// At step (`at_step`).
    pub at_step: u64,
    /// Margin s (`margin_s`).
    pub margin_s: f64,
}

impl EtaRule {
    /// Refuse a rule that could not fire or could not stop anything; `train` calls this before
    /// the clock starts, and a command line can call it before anything is read.
    pub fn validate(&self, total_steps: u64, cap_s: f64) -> Result<(), TrainError> {
        if self.at_step == 0 || self.at_step >= total_steps {
            return Err(TrainError::Refused(format!(
                "the ETA rule's step {} must be in [1, {total_steps}): at step 0 nothing has been timed, \
                 and at the last step there is nothing left to stop",
                self.at_step
            )));
        }
        if !(self.margin_s.is_finite() && self.margin_s >= 0.0 && self.margin_s < cap_s) {
            return Err(TrainError::Refused(format!(
                "the ETA rule's margin {} s must be finite, non-negative and under the {cap_s} s cap",
                self.margin_s
            )));
        }
        Ok(())
    }

    /// The projected seconds for this process's whole schedule, when the rule is evaluated
    /// after `optimizer_step` steps (only at `at_step`, and only by the process that took it).
    fn projection(
        &self,
        optimizer_step: u64,
        first_step: u64,
        total_steps: u64,
        elapsed_s: f64,
    ) -> Option<f64> {
        if optimizer_step != self.at_step || first_step >= self.at_step {
            return None;
        }
        let taken = (self.at_step - first_step) as f64;
        Some(elapsed_s / taken * (total_steps - first_step) as f64)
    }

    /// Whether a projection stops the run: it exceeds the cap less the margin.
    pub fn stops(&self, projected_s: f64, cap_s: f64) -> bool {
        projected_s > cap_s - self.margin_s
    }
}

/// Write a checkpoint every `every` optimizer steps (and at the end) into `dir`.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckpointPolicy {
    /// Dir (`dir`).
    pub dir: PathBuf,
    /// Every (`every`).
    pub every: u64,
}

/// Everything about a run that is recipe rather than data.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct TrainConfig {
    /// Schedule (`schedule`).
    pub schedule: LrSchedule,
    /// Cap (`cap`).
    pub cap: WallClockCap,
    /// Grad accum (`grad_accum`).
    pub grad_accum: u32,
    /// Optimizer (`optimizer`).
    pub optimizer: OptimizerRecipe,
    /// Max grad norm (`max_grad_norm`).
    pub max_grad_norm: f64,
    /// The epoch this call trains. [`Trainer::train`] runs exactly one; [`Trainer::train_epochs`]
    /// sets it itself.
    pub epoch: u64,
    /// How many epochs the whole run has (at least 1; `epoch < epochs`). The schedule's
    /// `total_steps` covers all of them. A checkpoint of a run of more than one epoch records it,
    /// and a resume of another count is refused; a one-epoch checkpoint records nothing.
    pub epochs: u64,
    /// Seed (`seed`).
    pub seed: u64,
    /// Checkpoint (`checkpoint`).
    pub checkpoint: Option<CheckpointPolicy>,
    /// Eta (`eta`).
    pub eta: Option<EtaRule>,
    /// Policy for handling non-finite losses or gradient norms.
    pub on_nonfinite: NonFinitePolicy,
    /// Optional SHA-256 of the tokenizer used to produce the training stream (`[0; 32]` when
    /// unset). When non-zero, checkpoints record it and resume refuses a mismatch.
    pub tokenizer_hash: [u8; 32],
    /// Optional 20-byte git commit SHA for checkpoint provenance (`[0; 20]` when unset).
    pub git_sha: [u8; 20],
}

impl TrainConfig {
    /// Construct a `TrainConfig` with standard defaults (`grad_accum = 1`, `max_grad_norm = 1.0`,
    /// `epochs = 1`, `seed = 0`, `on_nonfinite = NonFinitePolicy::Abort`).
    pub fn new(schedule: LrSchedule, optimizer: OptimizerRecipe, cap: WallClockCap) -> Self {
        Self {
            schedule,
            cap,
            grad_accum: 1,
            optimizer,
            max_grad_norm: 1.0,
            epoch: 0,
            epochs: 1,
            seed: 0,
            checkpoint: None,
            eta: None,
            on_nonfinite: NonFinitePolicy::Abort,
            tokenizer_hash: [0u8; 32],
            git_sha: [0u8; 20],
        }
    }

    /// Construct a `TrainConfig` for hybrid Muon + AdamW GPT pre-training (matrix_lr = 0.02,
    /// adam_lr = 0.004, uncapped wall-clock).
    pub fn gpt(grad_accum: u32, seed: u64, schedule: LrSchedule) -> Self {
        Self {
            schedule,
            cap: WallClockCap::max(),
            grad_accum,
            optimizer: OptimizerRecipe::hybrid(0.02, 0.004),
            max_grad_norm: 1.0,
            epoch: 0,
            epochs: 1,
            seed,
            checkpoint: None,
            eta: None,
            on_nonfinite: NonFinitePolicy::Abort,
            tokenizer_hash: [0u8; 32],
            git_sha: [0u8; 20],
        }
    }

    /// Override the learning-rate schedule.
    #[must_use]
    pub fn with_schedule(mut self, schedule: LrSchedule) -> Self {
        self.schedule = schedule;
        self
    }

    /// Override the wall-clock cap.
    #[must_use]
    pub fn with_cap(mut self, cap: WallClockCap) -> Self {
        self.cap = cap;
        self
    }

    /// Override the optimizer recipe.
    #[must_use]
    pub fn with_optimizer(mut self, optimizer: OptimizerRecipe) -> Self {
        self.optimizer = optimizer;
        self
    }

    /// Set the gradient accumulation micro-batch count.
    #[must_use]
    pub fn with_grad_accum(mut self, grad_accum: u32) -> Self {
        self.grad_accum = grad_accum;
        self
    }

    /// Set the global gradient clipping norm threshold.
    #[must_use]
    pub fn with_max_grad_norm(mut self, max_grad_norm: f64) -> Self {
        self.max_grad_norm = max_grad_norm;
        self
    }

    /// Set the zero-based epoch index for this training call.
    #[must_use]
    pub fn with_epoch(mut self, epoch: u64) -> Self {
        self.epoch = epoch;
        self
    }

    /// Set the total number of epochs in the run.
    #[must_use]
    pub fn with_epochs(mut self, epochs: u64) -> Self {
        self.epochs = epochs;
        self
    }

    /// Set the deterministic training seed.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set or clear the periodic checkpoint policy.
    #[must_use]
    pub fn with_checkpoint(mut self, checkpoint: Option<CheckpointPolicy>) -> Self {
        self.checkpoint = checkpoint;
        self
    }

    /// Set or clear the ETA early-stopping rule.
    #[must_use]
    pub fn with_eta(mut self, eta: Option<EtaRule>) -> Self {
        self.eta = eta;
        self
    }

    /// Set the policy for handling non-finite losses or gradient norms.
    #[must_use]
    pub fn with_on_nonfinite(mut self, on_nonfinite: NonFinitePolicy) -> Self {
        self.on_nonfinite = on_nonfinite;
        self
    }

    /// Set the SHA-256 tokenizer hash recorded in checkpoints for provenance.
    #[must_use]
    pub fn with_tokenizer_hash(mut self, tokenizer_hash: [u8; 32]) -> Self {
        self.tokenizer_hash = tokenizer_hash;
        self
    }

    /// Set the 20-byte git commit SHA recorded in checkpoints for provenance.
    #[must_use]
    pub fn with_git_sha(mut self, git_sha: [u8; 20]) -> Self {
        self.git_sha = git_sha;
        self
    }
}

/// The name this config had before [`TrainConfig`]; Lappi and older callers still use it.
pub type LappiTrainConfig = TrainConfig;

/// One optimizer step, as it was taken.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepRecord {
    /// Optimizer step (`optimizer_step`).
    pub optimizer_step: u64,
    /// Lr (`lr`).
    pub lr: f64,
    /// Loss (`loss`).
    pub loss: f64,
    /// The global gradient norm before clipping (tower and host together).
    pub grad_norm: f64,
    /// Clip coefficient (`clip_coefficient`).
    pub clip_coefficient: f64,
}

/// Handed to `on_progress` after every optimizer step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Progress {
    /// Record (`record`).
    pub record: StepRecord,
    /// Total steps (`total_steps`).
    pub total_steps: u64,
    /// Micro batches (`micro_batches`).
    pub micro_batches: u64,
    /// Elapsed s (`elapsed_s`).
    pub elapsed_s: f64,
}

/// What a loop did, and why it stopped.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainResult {
    /// Termination (`termination`).
    pub termination: Termination,
    /// Optimizer steps (`optimizer_steps`).
    pub optimizer_steps: u64,
    /// Micro batches (`micro_batches`).
    pub micro_batches: u64,
    /// Counts (`counts`).
    pub counts: BatchCounts,
    /// Loss log (`loss_log`).
    pub loss_log: LossLog,
    /// Steps (`steps`).
    pub steps: Vec<StepRecord>,
    /// Per micro-batch, per channel, in consumption order.
    pub channel_log: Vec<(String, Vec<f64>)>,
    /// Consumed digest (`consumed_digest`).
    pub consumed_digest: String,
    /// Consumed n (`consumed_n`).
    pub consumed_n: u64,
    /// The next batch index (`Position.index`).
    pub next_index: u64,
    /// Wall clock s (`wall_clock_s`).
    pub wall_clock_s: f64,
    /// The checkpoint written at the end, if a policy was given.
    pub final_checkpoint: Option<PathBuf>,
    /// The [`EtaRule`]'s projection of this process's schedule, when this process evaluated it.
    pub eta_projected_s: Option<f64>,
}

impl TrainResult {
    /// Executes or returns loss log digest.
    pub fn loss_log_digest(&self) -> Result<String, PyJsonError> {
        self.loss_log.digest()
    }
}

/// Where the consumed-batch digest stood when an epoch began: the earlier epochs' digest and
/// how many batches they folded. The epoch's own digest is chained onto it
/// ([`ConsumedPrefix::continuing`]), so the digest is never reset between epochs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpochLink {
    /// Digest (`digest`).
    pub digest: String,
    /// N (`n`).
    pub n: u64,
}

impl EpochLink {
    fn as_pair(&self) -> (&str, u64) {
        (self.digest.as_str(), self.n)
    }
}

/// A checkpoint read back: where the run was and what it had done.
#[derive(Debug, Clone, PartialEq)]
pub struct ResumeState {
    /// Dir (`dir`).
    pub dir: PathBuf,
    /// Epoch (`epoch`).
    pub epoch: u64,
    /// How many epochs the run this checkpoint belongs to has (1 when it recorded none).
    pub epochs: u64,
    /// `None` in epoch 0; in a later epoch, what the earlier epochs consumed.
    pub epoch_link: Option<EpochLink>,
    /// Next index (`next_index`).
    pub next_index: u64,
    /// Optimizer step (`optimizer_step`).
    pub optimizer_step: u64,
    /// Seed (`seed`).
    pub seed: u64,
    /// Schedule (`schedule`).
    pub schedule: LrSchedule,
    /// Grad accum (`grad_accum`).
    pub grad_accum: u32,
    /// Loss log (`loss_log`).
    pub loss_log: LossLog,
    /// Steps (`steps`).
    pub steps: Vec<StepRecord>,
    /// Channel log (`channel_log`).
    pub channel_log: Vec<(String, Vec<f64>)>,
    /// Consumed digest (`consumed_digest`).
    pub consumed_digest: String,
    /// Optional content digest of the backing token shard recorded at checkpoint time.
    pub shard_digest: Option<String>,
    /// The context the checkpoint's provider directory was written under: its own step, seed,
    /// epoch and consumed digest, as `trainer.json` records them. [`ResumeState::advance_to_epoch`]
    /// moves the position (epoch, index, digest) and never this, so a resume hands the provider
    /// the context its files record, not the next epoch's.
    pub provider_context: CheckpointContext,
    /// Host entries (`host_entries`).
    pub host_entries: Vec<ParamSpec>,
    /// Host values (`host_values`).
    pub host_values: Vec<Vec<f32>>,
    /// Each host entry's moments and its own AdamW step count.
    pub host_state: Vec<EntryState>,
    /// Tokenizer SHA-256 recorded in the checkpoint (`[0; 32]` when absent).
    pub tokenizer_hash: [u8; 32],
}

/// Optional callbacks.
#[derive(Default)]
pub struct Hooks<'h> {
    /// On progress (`on_progress`).
    pub on_progress: Option<&'h mut dyn FnMut(&Progress)>,
}

struct Group {
    losses: Vec<f64>,
    channels: Vec<Vec<(String, f64)>>,
}

impl Group {
    fn open(&self) -> bool {
        !self.losses.is_empty()
    }
}

/// Which per-entry optimizer table a run's every learning-rate scale and weight decay come from.
#[derive(Debug, Clone, Copy)]
pub enum TableRule<'a> {
    /// [`recipe::optimizer_table`]: the full fine-tune recipe (every entry at 1.0, or the
    /// lower-layer split). [`Trainer::train`] and [`Trainer::train_epochs`] run this rule when
    /// `cfg.optimizer.matrix_lr` is `None`.
    Full,
    /// [`recipe::lora_optimizer_table`]: the adapters at 1.0, D17 and the span head at
    /// [`recipe::HEAD_LR_SCALE`], told apart by the caller's host names.
    Lora(recipe::LoraHostNames<'a>),
    /// Hybrid Muon + AdamW recipe: 2D matrix parameters classified by [`recipe::optim_group`] use
    /// `cfg.optimizer.matrix_lr` and [`recipe::MUON_WEIGHT_DECAY`]; all other parameters use
    /// `cfg.optimizer.lr` and [`recipe::ADAM_HYBRID_WEIGHT_DECAY`], scaled by
    /// [`LrSchedule::multiplier`].
    Hybrid,
}

/// A trainable provider entry named as a LoRA adapter leaf (`<module>.lora_A.weight` or
/// `<module>.lora_B.weight`).
fn is_lora_adapter_leaf(name: &str) -> bool {
    name.ends_with(".lora_A.weight") || name.ends_with(".lora_B.weight")
}

/// One planned sequence as the provider's job, at the micro-batch's row scale.
fn sequence_job(seq: &SequenceWork, row_scale: f32) -> SequenceJob<'_> {
    SequenceJob {
        tokens: &seq.tokens,
        rows: RowTargets {
            positions: &seq.positions,
            targets: &seq.targets,
            scale: row_scale,
        },
        hidden_at: &seq.hidden_at,
    }
}

/// Keep the objective's own error in `slot` and hand the provider a contract error naming it.
fn keep_objective_error(slot: &mut Option<TrainError>, e: TrainError) -> StepError {
    let msg = e.to_string();
    *slot = Some(e);
    StepError::Contract(format!("the objective's hidden-state loss failed: {msg}"))
}

/// The passes a micro-batch's sequences run in, as indices into `sequences`
/// ([`StepProvider::batch_rows`], contract item 8 of [`super::step`]).
///
/// When the provider answers 1 for every width (its default, and what a provider answers under
/// `RowBatch::Off`), each sequence is its own pass in plan order: the per-row loop, call for
/// call. Otherwise the sequences are grouped by width, the widths in the order they first appear
/// and each width's sequences in plan order, and cut into passes of the provider's count for that
/// width (the last pass of a width may be shorter). The bank then sums the passes' gradients in
/// that order. An empty sequence is not asked about: its own pass refuses it, as the per-row loop
/// does.
fn row_passes<P: StepProvider + ?Sized>(
    provider: &mut P,
    sequences: &[SequenceWork],
) -> Result<Vec<Vec<usize>>, TrainError> {
    let mut widths: Vec<(usize, Vec<usize>)> = Vec::new();
    for (i, s) in sequences.iter().enumerate() {
        let w = s.tokens.len();
        match widths.iter_mut().find(|(x, _)| *x == w) {
            Some((_, v)) => v.push(i),
            None => widths.push((w, vec![i])),
        }
    }
    let mut counts = Vec::with_capacity(widths.len());
    for (w, idx) in &widths {
        let r = if *w == 0 {
            1
        } else {
            provider.batch_rows(*w, idx.len())?
        };
        if r == 0 || r > idx.len() {
            return Err(TrainError::Refused(format!(
                "the provider answered {r} sequences per pass for {} sequences of {w} tokens; a \
                 pass holds 1 up to that count",
                idx.len()
            )));
        }
        counts.push(r);
    }
    if counts.iter().all(|&r| r == 1) {
        return Ok((0..sequences.len()).map(|i| vec![i]).collect());
    }
    Ok(widths
        .iter()
        .zip(&counts)
        .flat_map(|((_, idx), &r)| idx.chunks(r).map(<[usize]>::to_vec))
        .collect())
}

/// One plan sequence's outside-loss gradient: `(sequence, positions, hidden) -> gradient`.
type RowGrad<'a> = dyn FnMut(usize, &[u32], &[f32]) -> Result<Vec<f32>, StepError> + 'a;

/// The outside loss of a pass of several sequences: `flat` holds positions `row * tokens +
/// position` (rows ascending, [`StepProvider::accumulate_batch`]) and `hidden` their
/// `[flat.len(), width]` states. Each row's run is handed to `grad` as the plan's sequence
/// `pass[row]` with its own positions, in row order, and the gradients are joined in the same
/// order. A position out of the pass, a row out of order or a block of the wrong size is refused.
fn split_outside(
    flat: &[u32],
    hidden: &[f32],
    tokens: usize,
    width: usize,
    pass: &[usize],
    grad: &mut RowGrad<'_>,
) -> Result<Vec<f32>, StepError> {
    let contract = |m: String| StepError::Contract(m);
    if tokens == 0 || flat.len().checked_mul(width) != Some(hidden.len()) {
        return Err(contract(format!(
            "{} hidden values for {} positions of width {width}",
            hidden.len(),
            flat.len()
        )));
    }
    let mut out = Vec::with_capacity(hidden.len());
    let mut last_row: Option<usize> = None;
    let mut k = 0;
    while k < flat.len() {
        let row = flat[k] as usize / tokens;
        if row >= pass.len() || last_row.is_some_and(|r| row <= r) {
            return Err(contract(format!(
                "flat position {} is row {row} of a pass of {} after row {last_row:?}; rows come \
                 ascending, each once",
                flat[k],
                pass.len()
            )));
        }
        last_row = Some(row);
        let end = k + flat[k..]
            .iter()
            .take_while(|&&f| f as usize / tokens == row)
            .count();
        let local: Vec<u32> = flat[k..end]
            .iter()
            .map(|&f| f - (row * tokens) as u32)
            .collect();
        let g = grad(pass[row], &local, &hidden[k * width..end * width])?;
        if g.len() != (end - k) * width {
            return Err(contract(format!(
                "the outside loss returned {} values for {} positions of width {width}",
                g.len(),
                end - k
            )));
        }
        out.extend(g);
        k = end;
    }
    Ok(out)
}

/// Internal adapter unifying the legacy [`StepProvider`] + [`Objective`] loop
/// and the generalized [`BatchStepProvider`] tensor-batch loop so both share the
/// exact same [`train_core`] implementation with zero drift.
trait StepDriver {
    type Batch: ConsumedBatch;
    type Provider;

    fn provider_mut(&mut self) -> &mut Self::Provider;

    fn parameters(&self) -> &[ParamSpec];
    fn supports_lr_scale(&self) -> bool;
    fn describe(&self) -> String;
    fn step_count(&self) -> u64;
    fn grad_sq_norm(&mut self) -> Result<f64, StepError>;
    #[allow(clippy::too_many_arguments)]
    fn step_optimizer(
        &mut self,
        hyper: &AdamWConfig,
        step: u64,
        lr: f64,
        coef: f64,
        lr_scale: &[f64],
        weight_decay: &[f64],
        host_rows: &[recipe::EntryHyper],
        host_state: &mut [EntryState],
    ) -> Result<(), OptimizerStepError>;
    fn save_state_with_digests(
        &mut self,
        dir: &Path,
        context: &CheckpointContext,
    ) -> Result<Vec<(PathBuf, Option<String>)>, StepError>;
    fn load_state_with(&mut self, dir: &Path, context: &CheckpointContext)
        -> Result<(), StepError>;

    fn host(&mut self) -> Option<&mut dyn HostParams>;
    fn host_ref(&self) -> Option<&dyn HostParams>;

    fn shard_digest(&self) -> Option<&str> {
        None
    }

    fn requires_shard_digest(&self) -> bool {
        false
    }

    fn can_coalesce_group(&self) -> bool {
        false
    }

    fn try_accumulate_packed(
        &mut self,
        _batch: &Self::Batch,
        _index: u64,
        _grad_accum: u32,
        _first_in_group: &mut bool,
    ) -> Result<Option<(MicroLoss, BatchCounts)>, TrainError> {
        Ok(None)
    }

    fn accumulate_micro_batch(
        &mut self,
        batch: Self::Batch,
        index: u64,
        first_in_group: &mut bool,
    ) -> Result<(MicroLoss, BatchCounts), TrainError>;

    fn accumulate_group<F>(
        &mut self,
        first: (u64, Self::Batch),
        accum_n: usize,
        first_in_group: &mut bool,
        mut pull_next: F,
    ) -> Result<Vec<(u64, MicroLoss, BatchCounts)>, TrainError>
    where
        F: FnMut(usize) -> Result<(u64, Self::Batch), TrainError>,
    {
        let mut out = Vec::with_capacity(accum_n);
        let (idx0, b0) = first;
        let (loss0, counts0) = self.accumulate_micro_batch(b0, idx0, first_in_group)?;
        out.push((idx0, loss0, counts0));
        for k in 1..accum_n {
            let (idx, b) = pull_next(k)?;
            let (loss, counts) = self.accumulate_micro_batch(b, idx, first_in_group)?;
            out.push((idx, loss, counts));
        }
        Ok(out)
    }
}

struct SequenceDriver<'a, P, O> {
    provider: &'a mut P,
    objective: &'a mut O,
    packed_positions: Vec<u32>,
}

impl<'a, P: StepProvider, O: Objective> SequenceDriver<'a, P, O> {
    fn new(provider: &'a mut P, objective: &'a mut O) -> Self {
        Self {
            provider,
            objective,
            packed_positions: Vec::new(),
        }
    }
}

impl<P: StepProvider, O: Objective> SequenceDriver<'_, P, O> {
    fn run_single_plan(
        &mut self,
        plan: MicroBatchPlan,
        first_in_group: &mut bool,
    ) -> Result<(MicroLoss, BatchCounts), TrainError> {
        if *first_in_group {
            if let Some(h) = self.objective.host() {
                h.zero_grads();
            }
        }
        let width = self.provider.hidden_size();
        let passes = row_passes(self.provider, &plan.sequences)?;
        let mut row_sums = vec![0.0f64; plan.sequences.len()];
        for pass in &passes {
            let mode = if *first_in_group {
                BankMode::Overwrite
            } else {
                BankMode::Add
            };
            *first_in_group = false;
            // The objective's own error is kept and preferred over the provider's report of it.
            let mut objective_error: Option<TrainError> = None;
            if let &[i] = pass.as_slice() {
                let seq = &plan.sequences[i];
                let job = sequence_job(seq, plan.row_scale);
                let result = if seq.hidden_at.is_empty() {
                    self.provider.accumulate(&job, mode, None)
                } else {
                    let obj = &mut *self.objective;
                    let err = &mut objective_error;
                    let mut ext = |pos: &[u32], hidden: &[f32]| -> Result<Vec<f32>, StepError> {
                        obj.hidden_grad(i, pos, hidden, width)
                            .map_err(|e| keep_objective_error(err, e))
                    };
                    self.provider.accumulate(&job, mode, Some(&mut ext))
                };
                match (result, objective_error) {
                    (Ok(sum), None) => row_sums[i] = sum,
                    (_, Some(e)) => return Err(e),
                    (Err(e), None) => return Err(e.into()),
                }
                continue;
            }
            let jobs: Vec<SequenceJob<'_>> = pass
                .iter()
                .map(|&i| sequence_job(&plan.sequences[i], plan.row_scale))
                .collect();
            let tokens = plan.sequences[pass[0]].tokens.len();
            let result = if pass.iter().all(|&i| plan.sequences[i].hidden_at.is_empty()) {
                self.provider.accumulate_batch(&jobs, mode, None)
            } else {
                let obj = &mut *self.objective;
                let err = &mut objective_error;
                let mut ext = |flat: &[u32], hidden: &[f32]| -> Result<Vec<f32>, StepError> {
                    split_outside(flat, hidden, tokens, width, pass, &mut |i, pos, h| {
                        obj.hidden_grad(i, pos, h, width)
                            .map_err(|e| keep_objective_error(err, e))
                    })
                };
                self.provider.accumulate_batch(&jobs, mode, Some(&mut ext))
            };
            match (result, objective_error) {
                (Ok(sums), None) if sums.len() == pass.len() => {
                    for (&i, sum) in pass.iter().zip(sums) {
                        row_sums[i] = sum;
                    }
                }
                (Ok(sums), None) => {
                    return Err(TrainError::Refused(format!(
                        "the provider returned {} row sums for a pass of {} sequences",
                        sums.len(),
                        pass.len()
                    )));
                }
                (_, Some(e)) => return Err(e),
                (Err(e), None) => return Err(e.into()),
            }
        }
        let loss = self.objective.close(&row_sums)?;
        Ok((loss, plan.counts))
    }
}

impl<P: StepProvider, O: Objective> StepDriver for SequenceDriver<'_, P, O> {
    type Batch = O::Batch;
    type Provider = P;

    fn provider_mut(&mut self) -> &mut P {
        self.provider
    }

    fn parameters(&self) -> &[ParamSpec] {
        self.provider.parameters()
    }

    fn supports_lr_scale(&self) -> bool {
        self.provider.supports_lr_scale()
    }

    fn describe(&self) -> String {
        self.provider.describe()
    }

    fn step_count(&self) -> u64 {
        self.provider.step_count()
    }

    fn grad_sq_norm(&mut self) -> Result<f64, StepError> {
        self.provider.grad_sq_norm()
    }

    fn step_optimizer(
        &mut self,
        hyper: &AdamWConfig,
        step: u64,
        lr: f64,
        coef: f64,
        lr_scale: &[f64],
        weight_decay: &[f64],
        host_rows: &[recipe::EntryHyper],
        host_state: &mut [EntryState],
    ) -> Result<(), OptimizerStepError> {
        // One snapshot of the host tensors serves the shape check, the refusal check and the
        // step: `values_and_grads` is read once, so the three cannot disagree, and every host
        // entry is checked BEFORE the provider moves, so the step is atomic across the provider
        // and the host (a refusal after the provider stepped would leave it a step ahead of the
        // host and of `optimizer_step`, as the non-finite-norm refusal never does). The checked
        // entries hold the borrows of the objective's tensors and of `host_state`, so what is
        // applied after the provider's step is what was checked.
        let snapshot = self
            .objective
            .host()
            .map(|h| h.values_and_grads())
            .unwrap_or_default();
        if snapshot.len() != host_rows.len() || host_state.len() != host_rows.len() {
            return Err(OptimizerStepError::Refused(TrainError::Refused(
                "the host parameters no longer match the optimizer table".into(),
            )));
        }
        let mut checked = Vec::with_capacity(snapshot.len());
        // Each host entry steps on its own count, and not at all without a gradient.
        for (((value, grad), s), row) in snapshot
            .into_iter()
            .zip(host_state.iter_mut())
            .zip(host_rows)
        {
            if grad.is_some_and(|g| g.len() != value.len()) || s.moments.m.len() != value.len() {
                return Err(OptimizerStepError::Refused(TrainError::Refused(
                    "a host tensor's gradient or moments do not fit it".into(),
                )));
            }
            checked.push(
                adamw_entry_check(value, grad, s, row, lr, coef)
                    .map_err(|e| OptimizerStepError::Refused(e.into()))?,
            );
        }
        self.provider
            .adamw_step(hyper, step, lr_scale, weight_decay)
            .map_err(|e| OptimizerStepError::Applying(e.into()))?;
        for entry in checked {
            entry.apply();
        }
        Ok(())
    }

    fn save_state_with_digests(
        &mut self,
        dir: &Path,
        context: &CheckpointContext,
    ) -> Result<Vec<(PathBuf, Option<String>)>, StepError> {
        self.provider.save_state_with_digests(dir, context)
    }

    fn load_state_with(
        &mut self,
        dir: &Path,
        context: &CheckpointContext,
    ) -> Result<(), StepError> {
        self.provider.load_state_with(dir, context)
    }

    fn host(&mut self) -> Option<&mut dyn HostParams> {
        self.objective.host()
    }

    fn host_ref(&self) -> Option<&dyn HostParams> {
        self.objective.host_ref()
    }

    fn shard_digest(&self) -> Option<&str> {
        self.objective.shard_digest()
    }

    fn requires_shard_digest(&self) -> bool {
        true
    }

    fn can_coalesce_group(&self) -> bool {
        self.objective.host_ref().is_none()
    }

    fn try_accumulate_packed(
        &mut self,
        batch: &Self::Batch,
        index: u64,
        grad_accum: u32,
        first_in_group: &mut bool,
    ) -> Result<Option<(MicroLoss, BatchCounts)>, TrainError> {
        if !self.provider.supports_packed() {
            return Ok(None);
        }
        let Some(packed_plan) = self.objective.plan_packed(batch)? else {
            return Ok(None);
        };
        let use_packed = packed_plan.cu_seqlens.len() > 2
            || !(grad_accum > 1 && self.objective.host_ref().is_none() && *first_in_group);
        if !use_packed {
            return Ok(None);
        }
        if *first_in_group {
            if let Some(h) = self.objective.host() {
                h.zero_grads();
            }
        }
        let mode = if *first_in_group {
            BankMode::Overwrite
        } else {
            BankMode::Add
        };
        *first_in_group = false;
        let positions_slice: &[u32] = if let Some(ref pos) = packed_plan.positions {
            pos.as_slice()
        } else {
            let n_targets = packed_plan.targets.len();
            if self.packed_positions.len() < n_targets {
                let start = self.packed_positions.len();
                self.packed_positions.reserve(n_targets - start);
                for p in start..n_targets {
                    self.packed_positions.push(u32::try_from(p).map_err(|_| {
                        TrainError::Refused(format!("batch {index}: {n_targets} rows overflow u32"))
                    })?);
                }
            }
            &self.packed_positions[..n_targets]
        };
        let job = PackedSequenceJob {
            tokens: packed_plan.tokens,
            cu_seqlens: &packed_plan.cu_seqlens,
            rows: RowTargets {
                positions: positions_slice,
                targets: &packed_plan.targets,
                scale: packed_plan.row_scale,
            },
            hidden_at: &[],
        };
        let sum = self.provider.accumulate_packed(&job, mode, None)?;
        let batch_counts = packed_plan.counts;
        let row_sums = [sum];
        let loss = self.objective.close(&row_sums)?;
        Ok(Some((loss, batch_counts)))
    }

    fn accumulate_micro_batch(
        &mut self,
        batch: Self::Batch,
        index: u64,
        first_in_group: &mut bool,
    ) -> Result<(MicroLoss, BatchCounts), TrainError> {
        let plan = self.objective.plan_owned(batch)?;
        if plan.sequences.is_empty() {
            return Err(TrainError::Refused(format!(
                "batch {index} planned no sequence"
            )));
        }
        self.run_single_plan(plan, first_in_group)
    }

    fn accumulate_group<F>(
        &mut self,
        first: (u64, Self::Batch),
        accum_n: usize,
        first_in_group: &mut bool,
        mut pull_next: F,
    ) -> Result<Vec<(u64, MicroLoss, BatchCounts)>, TrainError>
    where
        F: FnMut(usize) -> Result<(u64, Self::Batch), TrainError>,
    {
        // Pull and plan the full accumulation group so sequences of equal width across
        // micro-batches can coalesce into multi-row passes through `accumulate_batch`.
        let mut plans: Vec<(u64, MicroBatchPlan)> = Vec::with_capacity(accum_n);
        let (first_idx, first_batch) = first;
        let first_plan = self.objective.plan_owned(first_batch)?;
        if first_plan.sequences.is_empty() {
            return Err(TrainError::Refused(format!(
                "batch {first_idx} planned no sequence"
            )));
        }
        plans.push((first_idx, first_plan));
        for k in 1..accum_n {
            let (idx, next_batch) = pull_next(k)?;
            let next_plan = self.objective.plan_owned(next_batch)?;
            if next_plan.sequences.is_empty() {
                return Err(TrainError::Refused(format!(
                    "batch {idx} planned no sequence"
                )));
            }
            plans.push((idx, next_plan));
        }
        let scale0 = plans[0].1.row_scale;
        let rows0: usize = plans[0].1.sequences.iter().map(|s| s.targets.len()).sum();
        let can_coalesce = plans.iter().all(|(_, p)| {
            p.row_scale == scale0
                && p.sequences.iter().all(|s| s.hidden_at.is_empty())
                && p.sequences.iter().map(|s| s.targets.len()).sum::<usize>() == rows0
        });
        let mut out = Vec::with_capacity(plans.len());
        if can_coalesce {
            let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(plans.len());
            let total_seqs: usize = plans.iter().map(|(_, p)| p.sequences.len()).sum();
            let mut all_seqs: Vec<SequenceWork> = Vec::with_capacity(total_seqs);
            for (_, p) in &mut plans {
                let start = all_seqs.len();
                let len = p.sequences.len();
                all_seqs.append(&mut p.sequences);
                ranges.push((start, len));
            }
            let passes = row_passes(self.provider, &all_seqs)?;
            let mut row_sums = vec![0.0f64; all_seqs.len()];
            for pass in &passes {
                let mode = if *first_in_group {
                    BankMode::Overwrite
                } else {
                    BankMode::Add
                };
                *first_in_group = false;
                if let &[i] = pass.as_slice() {
                    let job = sequence_job(&all_seqs[i], scale0);
                    row_sums[i] = self.provider.accumulate(&job, mode, None)?;
                    continue;
                }
                let jobs: Vec<SequenceJob<'_>> = pass
                    .iter()
                    .map(|&i| sequence_job(&all_seqs[i], scale0))
                    .collect();
                let sums = self.provider.accumulate_batch(&jobs, mode, None)?;
                if sums.len() != pass.len() {
                    return Err(TrainError::Refused(format!(
                        "the provider returned {} row sums for a pass of {} sequences",
                        sums.len(),
                        pass.len()
                    )));
                }
                for (&i, sum) in pass.iter().zip(sums) {
                    row_sums[i] = sum;
                }
            }
            for ((b_idx, plan), (start, len)) in plans.into_iter().zip(ranges) {
                let loss = self.objective.close(&row_sums[start..start + len])?;
                out.push((b_idx, loss, plan.counts));
            }
        } else {
            for (b_idx, plan) in plans {
                let (loss, counts) = self.run_single_plan(plan, first_in_group)?;
                out.push((b_idx, loss, counts));
            }
        }
        Ok(out)
    }
}

struct BatchDriver<'a, P, B> {
    provider: &'a mut P,
    _batch: std::marker::PhantomData<fn(&B)>,
}

impl<'a, P, B> BatchDriver<'a, P, B>
where
    P: BatchStepProvider<B>,
    B: ConsumedBatch,
{
    fn new(provider: &'a mut P) -> Self {
        Self {
            provider,
            _batch: std::marker::PhantomData,
        }
    }
}

impl<P, B> StepDriver for BatchDriver<'_, P, B>
where
    P: BatchStepProvider<B>,
    B: ConsumedBatch,
{
    type Batch = B;
    type Provider = P;

    fn provider_mut(&mut self) -> &mut P {
        self.provider
    }

    fn parameters(&self) -> &[ParamSpec] {
        self.provider.parameters()
    }

    fn supports_lr_scale(&self) -> bool {
        self.provider.supports_lr_scale()
    }

    fn describe(&self) -> String {
        self.provider.describe()
    }

    fn step_count(&self) -> u64 {
        self.provider.step_count()
    }

    fn grad_sq_norm(&mut self) -> Result<f64, StepError> {
        self.provider.grad_sq_norm()
    }

    fn step_optimizer(
        &mut self,
        hyper: &AdamWConfig,
        step: u64,
        _lr: f64,
        _coef: f64,
        lr_scale: &[f64],
        weight_decay: &[f64],
        _host_rows: &[recipe::EntryHyper],
        _host_state: &mut [EntryState],
    ) -> Result<(), OptimizerStepError> {
        self.provider
            .adamw_step(hyper, step, lr_scale, weight_decay)
            .map_err(|e| OptimizerStepError::Applying(e.into()))
    }

    fn save_state_with_digests(
        &mut self,
        dir: &Path,
        context: &CheckpointContext,
    ) -> Result<Vec<(PathBuf, Option<String>)>, StepError> {
        self.provider.save_state_with_digests(dir, context)
    }

    fn load_state_with(
        &mut self,
        dir: &Path,
        context: &CheckpointContext,
    ) -> Result<(), StepError> {
        self.provider.load_state_with(dir, context)
    }

    fn host(&mut self) -> Option<&mut dyn HostParams> {
        None
    }

    fn host_ref(&self) -> Option<&dyn HostParams> {
        None
    }

    fn accumulate_micro_batch(
        &mut self,
        batch: B,
        _index: u64,
        first_in_group: &mut bool,
    ) -> Result<(MicroLoss, BatchCounts), TrainError> {
        let mode = if *first_in_group {
            BankMode::Overwrite
        } else {
            BankMode::Add
        };
        *first_in_group = false;
        let loss = self.provider.accumulate(&batch, mode)?;
        Ok((
            MicroLoss {
                total: loss,
                channels: Vec::new(),
            },
            BatchCounts::default(),
        ))
    }
}

/// Run the loop. `batches` yields this epoch's batches in order; a resume skips (and hashes)
/// those before the checkpoint's position. The optimizer table is [`TableRule::Hybrid`] when
/// `cfg.optimizer.matrix_lr` is `Some`, otherwise [`TableRule::Full`]; a LoRA run with host
/// entries is refused under the full table and runs through [`train_with_table`].
///
/// This is the borrowing form of [`Trainer::train`]: the caller keeps the provider and the
/// config, and the run's poison state lives only as long as this call.
pub fn train<P, O, I>(
    provider: &mut P,
    objective: &mut O,
    batches: I,
    cfg: &TrainConfig,
    clock: &dyn Clock,
    resume: Option<ResumeState>,
    hooks: &mut Hooks<'_>,
) -> Result<TrainResult, TrainError>
where
    P: StepProvider,
    O: Objective,
    I: IntoIterator<Item = Result<O::Batch, TrainError>>,
{
    train_with_table(
        provider,
        objective,
        batches,
        cfg,
        default_table_rule(cfg),
        clock,
        resume,
        hooks,
    )
}

/// [`train`] under the optimizer table `rule` names.
///
/// Under [`TableRule::Full`], a provider whose trainable entries are LoRA adapter leaves next to
/// host entries (D17, the span head) is refused: the full table would train the heads at the
/// adapters' rate, where Lappi's LoRA recipe (`lora.lora_param_groups`) trains them at
/// [`recipe::HEAD_LR_SCALE`], so the run would be a different recipe from the one its row names.
#[allow(clippy::too_many_arguments)]
pub fn train_with_table<P, O, I>(
    provider: &mut P,
    objective: &mut O,
    batches: I,
    cfg: &TrainConfig,
    rule: TableRule<'_>,
    clock: &dyn Clock,
    resume: Option<ResumeState>,
    hooks: &mut Hooks<'_>,
) -> Result<TrainResult, TrainError>
where
    P: StepProvider,
    O: Objective,
    I: IntoIterator<Item = Result<O::Batch, TrainError>>,
{
    let mut driver = SequenceDriver::new(provider, objective);
    train_core(
        &mut driver,
        &mut Health::default(),
        batches,
        cfg,
        rule,
        clock,
        resume,
        hooks,
        None,
    )
}

/// A callback that sees the provider after every optimizer step ([`train_with_after_step`],
/// [`Trainer::train_with_after_step`]).
pub type AfterStep<'a, P> = dyn FnMut(&mut P, &Progress) -> Result<(), TrainError> + 'a;

/// [`train_with_table`] with `after_step` called as `after_step(provider, progress)` once per
/// optimizer step: after AdamW has applied the step, the loss log and `optimizer_step` have moved,
/// and `on_progress` has run, and before the checkpoint policy and the ETA rule. That is the one
/// point where the provider holds exactly the weights of `progress.record.optimizer_step + 1`
/// completed steps and its gradient bank is empty, so a forward-only evaluation (the provider's
/// value-only path) sees the post-step model and the next micro-batch overwrites the bank as it
/// always does. An `Err` stops the run before any further step or checkpoint; the step it follows
/// has been applied, and no checkpoint of it is written. The hook is additive: `Hooks` is
/// unchanged, so every existing caller compiles as it was.
#[allow(clippy::too_many_arguments)]
pub fn train_with_after_step<P, O, I>(
    provider: &mut P,
    objective: &mut O,
    batches: I,
    cfg: &TrainConfig,
    rule: TableRule<'_>,
    clock: &dyn Clock,
    resume: Option<ResumeState>,
    hooks: &mut Hooks<'_>,
    after_step: &mut AfterStep<'_, P>,
) -> Result<TrainResult, TrainError>
where
    P: StepProvider,
    O: Objective,
    I: IntoIterator<Item = Result<O::Batch, TrainError>>,
{
    let mut driver = SequenceDriver::new(provider, objective);
    train_core(
        &mut driver,
        &mut Health::default(),
        batches,
        cfg,
        rule,
        clock,
        resume,
        hooks,
        Some(after_step),
    )
}

/// Run the generalized training loop over any [`BatchStepProvider`] and
/// [`ConsumedBatch`] payload without requiring `SequenceJob`, `vocab_size`, or
/// `hidden_size`. The optimizer table is chosen as [`train`] chooses it.
pub fn train_batches<P, B, I>(
    provider: &mut P,
    batches: I,
    cfg: &TrainConfig,
    clock: &dyn Clock,
    resume: Option<ResumeState>,
    hooks: &mut Hooks<'_>,
) -> Result<TrainResult, TrainError>
where
    P: BatchStepProvider<B>,
    B: ConsumedBatch,
    I: IntoIterator<Item = Result<B, TrainError>>,
{
    train_batches_with_table(
        provider,
        batches,
        cfg,
        default_table_rule(cfg),
        clock,
        resume,
        hooks,
    )
}

/// [`train_batches`] under the optimizer table `rule` names.
#[allow(clippy::too_many_arguments)]
pub fn train_batches_with_table<P, B, I>(
    provider: &mut P,
    batches: I,
    cfg: &TrainConfig,
    rule: TableRule<'_>,
    clock: &dyn Clock,
    resume: Option<ResumeState>,
    hooks: &mut Hooks<'_>,
) -> Result<TrainResult, TrainError>
where
    P: BatchStepProvider<B>,
    B: ConsumedBatch,
    I: IntoIterator<Item = Result<B, TrainError>>,
{
    let mut driver = BatchDriver::new(provider);
    train_core(
        &mut driver,
        &mut Health::default(),
        batches,
        cfg,
        rule,
        clock,
        resume,
        hooks,
        None,
    )
}

/// [`train_batches_with_table`] with an `after_step` callback (see [`train_with_after_step`]).
#[allow(clippy::too_many_arguments)]
pub fn train_batches_with_after_step<P, B, I>(
    provider: &mut P,
    batches: I,
    cfg: &TrainConfig,
    rule: TableRule<'_>,
    clock: &dyn Clock,
    resume: Option<ResumeState>,
    hooks: &mut Hooks<'_>,
    after_step: &mut AfterStep<'_, P>,
) -> Result<TrainResult, TrainError>
where
    P: BatchStepProvider<B>,
    B: ConsumedBatch,
    I: IntoIterator<Item = Result<B, TrainError>>,
{
    let mut driver = BatchDriver::new(provider);
    train_core(
        &mut driver,
        &mut Health::default(),
        batches,
        cfg,
        rule,
        clock,
        resume,
        hooks,
        Some(after_step),
    )
}

/// The table rule a call that names none runs: [`TableRule::Hybrid`] when the recipe carries a
/// Muon matrix rate, otherwise [`TableRule::Full`].
fn default_table_rule(cfg: &TrainConfig) -> TableRule<'static> {
    if cfg.optimizer.matrix_lr.is_some() {
        TableRule::Hybrid
    } else {
        TableRule::Full
    }
}

/// The poison state one loop run reads and writes: a [`Trainer`]'s own, kept across its calls,
/// or a throwaway one for a borrowing free function.
#[derive(Debug, Default)]
struct Health {
    state: TrainState,
    cause: Option<String>,
}

impl Health {
    fn ensure_ready(&self) -> Result<(), TrainError> {
        match self.state {
            TrainState::Ready => Ok(()),
            TrainState::Poisoned => Err(TrainError::Poisoned(
                self.cause
                    .clone()
                    .unwrap_or_else(|| "prior fatal step error".into()),
            )),
        }
    }

    fn poison(&mut self, cause: String) {
        self.state = TrainState::Poisoned;
        self.cause = Some(cause);
    }
}

/// Unified training engine over any [`StepProvider`].
///
/// Owns a provider and a [`TrainConfig`], tracks [`TrainState`] (transitioning to
/// [`TrainState::Poisoned`] if a mid-update failure leaves weights or moments inconsistent), and
/// drives single-epoch and multi-epoch training loops with wall-clock caps, gradient accumulation,
/// non-finite handling, and strict checkpoint resume. Every method runs the same loop as the
/// borrowing free functions ([`train`], [`train_with_table`], [`train_with_after_step`],
/// [`train_epochs`], [`train_epochs_with_table`]); the trainer adds the poison state that
/// outlives one call.
pub struct Trainer<P: StepProvider> {
    provider: P,
    config: TrainConfig,
    health: Health,
}

impl<P: StepProvider> Trainer<P> {
    /// Create a new trainer over `provider` with `config`.
    pub fn new(provider: P, config: TrainConfig) -> Self {
        Self {
            provider,
            config,
            health: Health::default(),
        }
    }

    /// Borrow the underlying [`StepProvider`].
    pub fn provider(&self) -> &P {
        &self.provider
    }

    /// Mutably borrow the underlying [`StepProvider`].
    pub fn provider_mut(&mut self) -> &mut P {
        &mut self.provider
    }

    /// Consume the trainer and return the underlying [`StepProvider`].
    pub fn into_provider(self) -> P {
        self.provider
    }

    /// Borrow the active [`TrainConfig`].
    pub fn config(&self) -> &TrainConfig {
        &self.config
    }

    /// Mutably borrow the active [`TrainConfig`].
    pub fn config_mut(&mut self) -> &mut TrainConfig {
        &mut self.config
    }

    /// Number of completed optimizer steps reported by the provider.
    pub fn step_count(&self) -> u64 {
        self.provider.step_count()
    }

    /// Current lifecycle state of the trainer: poisoned when a step of this trainer failed
    /// mid-update, when [`Self::mark_poisoned`] was called, or when the provider reports itself
    /// poisoned ([`StepProvider::is_poisoned`]).
    pub fn state(&self) -> TrainState {
        if self.health.state == TrainState::Poisoned || self.provider.is_poisoned() {
            TrainState::Poisoned
        } else {
            TrainState::Ready
        }
    }

    /// If [`Self::state`] is [`TrainState::Poisoned`], the error that poisoned it.
    pub fn poison_cause(&self) -> Option<&str> {
        self.health
            .cause
            .as_deref()
            .or_else(|| self.provider.poison_reason())
    }

    /// Mark the trainer as [`TrainState::Poisoned`] with the given cause.
    pub fn mark_poisoned(&mut self, cause: impl Into<String>) {
        self.health.poison(cause.into());
    }

    /// Refuse a training call on a poisoned trainer, whether this trainer or the provider
    /// recorded the poison.
    fn ensure_ready(&self) -> Result<(), TrainError> {
        match self.state() {
            TrainState::Ready => Ok(()),
            TrainState::Poisoned => Err(TrainError::Poisoned(
                self.poison_cause()
                    .unwrap_or("prior fatal step error")
                    .to_owned(),
            )),
        }
    }

    /// Run one epoch of the loop ([`train`] over the owned provider and config). Uses
    /// [`TableRule::Hybrid`] when `config.optimizer.matrix_lr` is `Some`, otherwise
    /// [`TableRule::Full`].
    pub fn train<O, I>(
        &mut self,
        objective: &mut O,
        batches: I,
        clock: &dyn Clock,
        resume: Option<ResumeState>,
        hooks: &mut Hooks<'_>,
    ) -> Result<TrainResult, TrainError>
    where
        O: Objective,
        I: IntoIterator<Item = Result<O::Batch, TrainError>>,
    {
        let rule = default_table_rule(&self.config);
        self.train_with_table(objective, batches, rule, clock, resume, hooks)
    }

    /// [`Self::train`] under the optimizer table `rule` names ([`train_with_table`]).
    pub fn train_with_table<O, I>(
        &mut self,
        objective: &mut O,
        batches: I,
        rule: TableRule<'_>,
        clock: &dyn Clock,
        resume: Option<ResumeState>,
        hooks: &mut Hooks<'_>,
    ) -> Result<TrainResult, TrainError>
    where
        O: Objective,
        I: IntoIterator<Item = Result<O::Batch, TrainError>>,
    {
        self.ensure_ready()?;
        let mut driver = SequenceDriver::new(&mut self.provider, objective);
        train_core(
            &mut driver,
            &mut self.health,
            batches,
            &self.config,
            rule,
            clock,
            resume,
            hooks,
            None,
        )
    }

    /// [`Self::train_with_table`] with `after_step` called as `after_step(provider, progress)` once
    /// per optimizer step ([`train_with_after_step`] states exactly when).
    #[allow(clippy::too_many_arguments)]
    pub fn train_with_after_step<O, I>(
        &mut self,
        objective: &mut O,
        batches: I,
        rule: TableRule<'_>,
        clock: &dyn Clock,
        resume: Option<ResumeState>,
        hooks: &mut Hooks<'_>,
        after_step: &mut AfterStep<'_, P>,
    ) -> Result<TrainResult, TrainError>
    where
        O: Objective,
        I: IntoIterator<Item = Result<O::Batch, TrainError>>,
    {
        self.ensure_ready()?;
        let mut driver = SequenceDriver::new(&mut self.provider, objective);
        train_core(
            &mut driver,
            &mut self.health,
            batches,
            &self.config,
            rule,
            clock,
            resume,
            hooks,
            Some(after_step),
        )
    }

    /// Run every epoch of `config.epochs` ([`train_epochs`] over the owned provider and
    /// config).
    pub fn train_epochs<O, I, F>(
        &mut self,
        objective: &mut O,
        source: F,
        clock: &dyn Clock,
        resume: Option<ResumeState>,
        hooks: &mut Hooks<'_>,
    ) -> Result<TrainResult, TrainError>
    where
        O: Objective,
        I: IntoIterator<Item = Result<O::Batch, TrainError>>,
        F: FnMut(u64) -> Result<EpochSource<I>, TrainError>,
    {
        let rule = default_table_rule(&self.config);
        self.train_epochs_with_table(objective, source, rule, clock, resume, hooks)
    }

    /// [`Self::train_epochs`] under the optimizer table `rule` names
    /// ([`train_epochs_with_table`]).
    pub fn train_epochs_with_table<O, I, F>(
        &mut self,
        objective: &mut O,
        source: F,
        rule: TableRule<'_>,
        clock: &dyn Clock,
        resume: Option<ResumeState>,
        hooks: &mut Hooks<'_>,
    ) -> Result<TrainResult, TrainError>
    where
        O: Objective,
        I: IntoIterator<Item = Result<O::Batch, TrainError>>,
        F: FnMut(u64) -> Result<EpochSource<I>, TrainError>,
    {
        self.ensure_ready()?;
        let mut driver = SequenceDriver::new(&mut self.provider, objective);
        train_epochs_core(
            &mut driver,
            &mut self.health,
            source,
            &self.config,
            rule,
            clock,
            resume,
            hooks,
            "train_epochs",
        )
    }
}

/// How a driver's optimizer step failed: before anything moved (a refusal, the run can be
/// retried) or while the update was being applied (weights or moments may be part-written, so
/// the run is poisoned).
enum OptimizerStepError {
    Refused(TrainError),
    Applying(TrainError),
}

/// A micro-batch loss the loop may not train on: a non-finite total or channel, as the message
/// [`TrainError::NonFinite`] carries.
fn nonfinite_loss(loss: &MicroLoss, epoch: u64, index: u64) -> Option<String> {
    let where_ = format!("epoch {epoch}, batch {index}");
    if !loss.total.is_finite() {
        return Some(format!(
            "the step returned a non-finite loss {} at {where_}. A run that keeps going trains on \
             NaN gradients; this step was not applied and no moment moved",
            loss.total
        ));
    }
    loss.channels
        .iter()
        .find(|(_, v)| !v.is_finite())
        .map(|(name, v)| format!("non-finite {name} loss {v} at {where_}"))
}

/// Apply [`NonFinitePolicy`] to one non-finite finding. `Ok(())` means the caller drops the
/// accumulation group and goes on; under [`NonFinitePolicy::Abort`], or past
/// [`MAX_CONSECUTIVE_SKIPS`] consecutive skips, the run stops with [`TrainError::NonFinite`].
fn skip_or_refuse(
    policy: NonFinitePolicy,
    consecutive_skips: &mut u32,
    msg: String,
) -> Result<(), TrainError> {
    match policy {
        NonFinitePolicy::Abort => Err(TrainError::NonFinite(msg)),
        NonFinitePolicy::SkipBatch => {
            *consecutive_skips += 1;
            if *consecutive_skips > MAX_CONSECUTIVE_SKIPS {
                return Err(TrainError::NonFinite(format!(
                    "exceeded {MAX_CONSECUTIVE_SKIPS} consecutive non-finite skips: {msg}"
                )));
            }
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn train_core<D, I>(
    driver: &mut D,
    health: &mut Health,
    batches: I,
    cfg: &TrainConfig,
    rule: TableRule<'_>,
    clock: &dyn Clock,
    resume: Option<ResumeState>,
    hooks: &mut Hooks<'_>,
    mut after_step: Option<&mut AfterStep<'_, D::Provider>>,
) -> Result<TrainResult, TrainError>
where
    D: StepDriver,
    I: IntoIterator<Item = Result<D::Batch, TrainError>>,
{
    health.ensure_ready()?;
    // ---- everything refusable is refused before the clock starts -------------------------
    if !(1..=MAX_GRAD_ACCUM).contains(&cfg.grad_accum) {
        return Err(TrainError::Refused(format!(
            "grad_accum must be in [1, {MAX_GRAD_ACCUM}], got {}",
            cfg.grad_accum
        )));
    }
    if !(cfg.max_grad_norm.is_finite() && cfg.max_grad_norm > 0.0) {
        return Err(TrainError::Refused(format!(
            "max_grad_norm must be positive, got {}",
            cfg.max_grad_norm
        )));
    }
    if cfg.epochs == 0 || cfg.epoch >= cfg.epochs {
        return Err(TrainError::Refused(format!(
            "epoch {} of {} epoch(s): a run has at least one epoch and trains one inside it",
            cfg.epoch, cfg.epochs
        )));
    }
    cfg.optimizer.validate()?;
    if let Some(eta) = &cfg.eta {
        eta.validate(cfg.schedule.total_steps(), cfg.cap.cap_s())?;
    }
    let is_hybrid = matches!(rule, TableRule::Hybrid);
    if is_hybrid {
        if cfg.optimizer.matrix_lr.is_none() {
            return Err(TrainError::Refused(
                "TableRule::Hybrid requires OptimizerRecipe::matrix_lr to be Some".into(),
            ));
        }
    } else if let Some(matrix_lr) = cfg.optimizer.matrix_lr {
        return Err(TrainError::Refused(format!(
            "the recipe carries a Muon matrix rate ({matrix_lr}) and the table rule is not \
             TableRule::Hybrid: the run would ignore it and train every entry with AdamW"
        )));
    } else if cfg.schedule.peak_lr() != cfg.optimizer.lr {
        return Err(TrainError::Refused(format!(
            "the schedule peaks at {} but the recipe's lr is {}: two learning rates for one run",
            cfg.schedule.peak_lr(),
            cfg.optimizer.lr
        )));
    }
    // Frozen entries have no gradient, moments or step: the optimizer table, the per-entry
    // vectors and the provider's bank are all the trainable subsequence.
    let entries: Vec<ParamSpec> = driver
        .parameters()
        .iter()
        .filter(|e| e.trainable)
        .cloned()
        .collect();
    let host_entries = driver.host_ref().map(|h| h.entries()).unwrap_or_default();
    // Every per-entry number the optimizer uses comes out of this one table (Amendment 2 (ii)).
    let table = match rule {
        TableRule::Full => {
            if !host_entries.is_empty() {
                if let Some(leaf) = entries.iter().find(|e| is_lora_adapter_leaf(&e.name)) {
                    return Err(TrainError::Refused(format!(
                        "{} is a LoRA adapter leaf and the objective holds {} host entries: the full \
                         optimizer table would train the heads at the adapters' rate, not the LoRA \
                         recipe's {}x; run it through Trainer::train_with_table(TableRule::Lora)",
                        leaf.name,
                        host_entries.len(),
                        recipe::HEAD_LR_SCALE
                    )));
                }
            }
            recipe::optimizer_table(&entries, &host_entries, &cfg.optimizer)?
        }
        TableRule::Lora(names) => {
            recipe::lora_optimizer_table(&entries, &host_entries, &cfg.optimizer, &names)?
        }
        TableRule::Hybrid => {
            let matrix_lr = cfg.optimizer.matrix_lr.unwrap_or(cfg.optimizer.lr);
            let adam_lr = cfg.optimizer.lr;
            entries
                .iter()
                .chain(host_entries.iter())
                .map(|e| {
                    let is_embedding = e.name == "wte.weight"
                        || e.name == "lm_head.weight"
                        || e.name.contains("embed");
                    let group = recipe::optim_group(e.shape.len(), is_embedding);
                    let (lr_scale, wd) = match group {
                        recipe::OptimGroup::MuonMatrix => (matrix_lr, recipe::MUON_WEIGHT_DECAY),
                        recipe::OptimGroup::AdamEmbedding | recipe::OptimGroup::AdamVector => {
                            (adam_lr, recipe::ADAM_HYBRID_WEIGHT_DECAY)
                        }
                    };
                    recipe::EntryHyper {
                        name: e.name.clone(),
                        lr_scale,
                        weight_decay: wd,
                        beta1: recipe::BETA1,
                        beta2: cfg.optimizer.beta2,
                        eps: recipe::EPS,
                    }
                })
                .collect()
        }
    };
    let (provider_rows, host_rows) = table.split_at(entries.len());
    let lr_scale: Vec<f64> = provider_rows.iter().map(|e| e.lr_scale).collect();
    let weight_decay: Vec<f64> = provider_rows.iter().map(|e| e.weight_decay).collect();
    let host_rows = host_rows.to_vec();
    // One AdamWConfig serves every entry, so eps and the betas must be one value across the table.
    let Some(first) = table.first() else {
        return Err(TrainError::Refused(
            "the model has no parameters to train".into(),
        ));
    };
    let (beta1, beta2, eps) = (first.beta1, first.beta2, first.eps);
    if let Some(e) = table
        .iter()
        .find(|e| e.beta1 != beta1 || e.beta2 != beta2 || e.eps != eps)
    {
        return Err(TrainError::Refused(format!(
            "{} has betas ({}, {}) and eps {} but the step applies ({beta1}, {beta2}) and {eps} to every entry",
            e.name, e.beta1, e.beta2, e.eps
        )));
    }
    if is_hybrid && !driver.supports_lr_scale() {
        return Err(TrainError::Refused(format!(
            "TableRule::Hybrid hands every entry its own rate (Muon matrices and AdamW vectors) and \
             this provider ({}) has no per-entry learning rate",
            driver.describe()
        )));
    }
    if lr_scale.iter().any(|s| *s != 1.0) && !driver.supports_lr_scale() {
        return Err(TrainError::Refused(format!(
            "the recipe asks for a layer-wise learning rate ({:?}) and this provider ({}) has no \
             per-entry learning rate. Folding the scale into one rate or running two updates would \
             change the optimizer under test, so the run is refused before it starts",
            cfg.optimizer.lower_layers,
            driver.describe()
        )));
    }
    let mut host_state: Vec<EntryState> = host_entries
        .iter()
        .map(|e| e.numel().map(EntryState::zeros))
        .collect::<Result<_, _>>()?;

    let shard_digest = driver.shard_digest().map(str::to_owned);
    if (cfg.checkpoint.is_some() || resume.is_some())
        && driver.requires_shard_digest()
        && shard_digest.as_deref().is_none_or(str::is_empty)
    {
        return Err(TrainError::Refused(
            "checkpointed or resumed runs require a non-empty objective shard_digest".into(),
        ));
    }
    let mut optimizer_step = 0u64;
    let mut log = LossLog::new();
    let mut steps: Vec<StepRecord> = Vec::new();
    let mut channel_log: Vec<(String, Vec<f64>)> = Vec::new();
    let mut start_index = 0u64;
    let mut resume_digest: Option<String> = None;
    let mut epoch_link: Option<EpochLink> = None;
    let mut resumed_from: Option<PathBuf> = None;
    if let Some(r) = resume {
        if r.seed != cfg.seed {
            return Err(TrainError::Refused(format!(
                "checkpoint was taken at seed {} but this run's seed is {}; the batch order is a \
                 function of the seed",
                r.seed, cfg.seed
            )));
        }
        if r.tokenizer_hash != cfg.tokenizer_hash {
            return Err(TrainError::Refused(
                "checkpoint tokenizer_hash differs from this run's tokenizer_hash".into(),
            ));
        }
        if r.shard_digest != shard_digest {
            return Err(TrainError::Refused(format!(
                "checkpoint was taken on shard_digest {:?} but this run's shard_digest is {:?}: \
                 different token shard",
                r.shard_digest, shard_digest
            )));
        }
        if r.epoch != cfg.epoch {
            return Err(TrainError::Refused(format!(
                "checkpoint is at epoch {} but this call was given epoch {}; a checkpoint's position \
                 is in its own epoch's batch order, so the only way to the next epoch is \
                 ResumeState::advance_to_epoch",
                r.epoch, cfg.epoch
            )));
        }
        if r.epochs != cfg.epochs {
            return Err(TrainError::Refused(format!(
                "checkpoint belongs to a run of {} epoch(s) but this run has {}; the schedule and the \
                 batch plan of a run are fixed by its epoch count",
                r.epochs, cfg.epochs
            )));
        }
        if r.schedule != cfg.schedule || r.grad_accum != cfg.grad_accum {
            return Err(TrainError::Refused(
                "the checkpoint's schedule or grad_accum differs from this run's: the resumed run \
                 would use rates the original never would have"
                    .into(),
            ));
        }
        if r.host_entries != host_entries {
            return Err(TrainError::Refused(
                "the checkpoint's host parameters describe a different head".into(),
            ));
        }
        r.check_provider_context()?;
        driver.load_state_with(&r.dir.join("provider"), &r.provider_context)?;
        if driver.step_count() != r.optimizer_step {
            return Err(TrainError::Refused(format!(
                "the provider's restored step count is {} but the checkpoint is at step {}",
                driver.step_count(),
                r.optimizer_step
            )));
        }
        if let Some(h) = driver.host() {
            for ((value, _), saved) in h.values_and_grads().into_iter().zip(&r.host_values) {
                if value.len() != saved.len() {
                    return Err(TrainError::Refused(
                        "a host tensor changed size since the checkpoint".into(),
                    ));
                }
                value.copy_from_slice(saved);
            }
        }
        if let Some(s) = r.host_state.iter().find(|s| s.steps > r.optimizer_step) {
            return Err(TrainError::Refused(format!(
                "a host entry has taken {} AdamW steps in a checkpoint at optimizer step {}",
                s.steps, r.optimizer_step
            )));
        }
        resumed_from = Some(r.dir.clone());
        host_state = r.host_state;
        optimizer_step = r.optimizer_step;
        log = r.loss_log;
        steps = r.steps;
        channel_log = r.channel_log;
        start_index = r.next_index;
        resume_digest = Some(r.consumed_digest);
        epoch_link = r.epoch_link;
    } else if driver.step_count() != 0 {
        return Err(TrainError::Refused(format!(
            "a fresh run was handed a provider that has already taken {} step(s)",
            driver.step_count()
        )));
    }
    let first_step = optimizer_step;
    let total_steps = cfg.schedule.total_steps();
    let max_micro = total_steps
        .checked_mul(u64::from(cfg.grad_accum))
        .ok_or_else(|| TrainError::Refused("total_steps * grad_accum overflows".into()))?;

    let mut clock = RunClock::start(clock, cfg.cap)?;
    let prior_n = epoch_link.as_ref().map_or(0, |l| l.n);
    let mut consumed_in_epoch = start_index;
    let make_digest = |in_epoch: u64| {
        cursor_digest(
            epoch_link.as_ref().map(EpochLink::as_pair),
            shard_digest.as_deref(),
            cfg.seed,
            cfg.epoch,
            in_epoch,
        )
    };
    let mut source = batches.into_iter();
    let mut pending: Option<D::Batch> = None;

    // ---- O(1) resume: verify cursor digest against shard_digest, seed, epoch, cursor -----
    if let Some(want) = &resume_digest {
        let got = make_digest(start_index);
        if &got != want {
            return Err(TrainError::Refused(format!(
                "the cursor digest at index {start_index} is {got} but the checkpoint recorded \
                 {want}: mismatched shard digest, seed, epoch, or cursor state"
            )));
        }
    }
    if start_index > 0 {
        let Some(first) = source.next() else {
            return Err(TrainError::Refused(format!(
                "resume wanted batch index {start_index} but the source ended first; this is not \
                 the source the checkpoint was taken from"
            )));
        };
        let first = first?;
        let landed = if first.index() == start_index {
            first
        } else if first.index() < start_index {
            let mut cur = first;
            loop {
                let remaining = start_index - cur.index();
                let step = usize::try_from(remaining - 1).map_err(|_| {
                    TrainError::Refused(format!(
                        "resume index {start_index} exceeds addressable skip distance"
                    ))
                })?;
                let Some(next_b) = source.nth(step) else {
                    return Err(TrainError::Refused(format!(
                        "resume wanted batch index {start_index} but the source ended first; this \
                         is not the source the checkpoint was taken from"
                    )));
                };
                cur = next_b?;
                if cur.index() >= start_index {
                    break cur;
                }
            }
        } else {
            first
        };
        if landed.index() != start_index {
            return Err(TrainError::Refused(format!(
                "resume wanted batch index {start_index} but the source jumped to {}",
                landed.index()
            )));
        }
        pending = Some(landed);
    }

    let mut group = Group {
        losses: Vec::new(),
        channels: Vec::new(),
    };
    let mut micro_batches = 0u64;
    let mut counts = BatchCounts::default();
    let mut last_index: Option<u64> = start_index.checked_sub(1);
    let mut first_in_group = true;
    let mut consecutive_skips = 0u32;
    let mut last_checkpoint: Option<PathBuf> = None;
    let mut eta_projected_s: Option<f64> = None;
    let termination;

    loop {
        if optimizer_step >= total_steps {
            termination = Termination::StepsExhausted;
            break;
        }
        if !group.open() && clock.expired()? {
            termination = Termination::WallClockCap;
            break;
        }
        if micro_batches >= max_micro {
            return Err(TrainError::Refused(format!(
                "consumed {micro_batches} batches without completing the schedule's {total_steps} steps"
            )));
        }
        let batch = match pending.take() {
            Some(b) => b,
            None => match source.next() {
                Some(b) => b?,
                None => {
                    if group.open() {
                        return Err(TrainError::Refused(format!(
                            "the source ended {} micro-batch(es) into an accumulation group of {}: \
                             applying a partial group would take a step at a different effective \
                             batch size than every other step",
                            group.losses.len(),
                            cfg.grad_accum
                        )));
                    }
                    termination = Termination::DataExhausted;
                    break;
                }
            },
        };
        let mut index = batch.index();
        if let Some(last) = last_index {
            if index <= last {
                return Err(TrainError::Refused(format!(
                    "batch index {index} follows {last}; indices within an epoch are strictly increasing"
                )));
            }
        }
        last_index = Some(index);
        consumed_in_epoch += 1;

        // Every micro-batch of this pass: one for the packed and single paths, a whole
        // accumulation group when the driver coalesces it.
        let admitted: Vec<(u64, MicroLoss, BatchCounts)> = if let Some((loss, batch_counts)) =
            driver.try_accumulate_packed(&batch, index, cfg.grad_accum, &mut first_in_group)?
        {
            vec![(index, loss, batch_counts)]
        } else if cfg.grad_accum > 1 && driver.can_coalesce_group() && first_in_group {
            let accum_n = cfg.grad_accum as usize;
            driver.accumulate_group(
                (index, batch),
                accum_n,
                &mut first_in_group,
                |k| {
                    if micro_batches + k as u64 >= max_micro {
                        return Err(TrainError::Refused(format!(
                            "consumed {} batches without completing the schedule's {total_steps} steps",
                            micro_batches + k as u64
                        )));
                    }
                    let next_batch = match source.next() {
                        Some(b) => b?,
                        None => {
                            return Err(TrainError::Refused(format!(
                                "the source ended {k} micro-batch(es) into an accumulation group of {}: \
                                 applying a partial group would take a step at a different effective \
                                 batch size than every other step",
                                cfg.grad_accum
                            )));
                        }
                    };
                    index = next_batch.index();
                    if let Some(last) = last_index {
                        if index <= last {
                            return Err(TrainError::Refused(format!(
                                "batch index {index} follows {last}; indices within an epoch are strictly increasing"
                            )));
                        }
                    }
                    last_index = Some(index);
                    consumed_in_epoch += 1;
                    Ok((index, next_batch))
                },
            )?
        } else {
            let (loss, batch_counts) =
                driver.accumulate_micro_batch(batch, index, &mut first_in_group)?;
            vec![(index, loss, batch_counts)]
        };
        // A non-finite loss is refused before the clip and before the optimizer, so no moment
        // ever sees it. Under `NonFinitePolicy::SkipBatch` the whole accumulation group it fell
        // in is dropped (the bank is overwritten by the next group's first micro-batch).
        if let Some(msg) = admitted
            .iter()
            .find_map(|(b_idx, loss, _)| nonfinite_loss(loss, cfg.epoch, *b_idx))
        {
            skip_or_refuse(cfg.on_nonfinite, &mut consecutive_skips, msg)?;
            group.losses.clear();
            group.channels.clear();
            first_in_group = true;
            continue;
        }
        for (_, loss, batch_counts) in admitted {
            group.losses.push(loss.total);
            group.channels.push(loss.channels);
            micro_batches += 1;
            counts.add(&batch_counts);
        }
        if group.losses.len() < cfg.grad_accum as usize {
            continue;
        }

        // ---- the group is full: clip, optimizer step, log ------------------------------
        let group_loss = group.losses.iter().sum::<f64>() / group.losses.len() as f64;
        let pending_channels: Vec<Vec<(String, f64)>> = std::mem::take(&mut group.channels);
        group.losses.clear();
        first_in_group = true;

        let lr = if is_hybrid {
            // Under the hybrid table each entry's `lr_scale` is its absolute peak rate (Muon or
            // AdamW), so the step's rate is the schedule's multiplier.
            cfg.schedule
                .multiplier(optimizer_step)
                .map_err(|e| TrainError::Schedule(ScheduleError::Invalid(e.to_string())))?
        } else {
            cfg.schedule.lr_at(optimizer_step)?
        };
        let tower_sq = driver.grad_sq_norm()?;
        // `clip_grad_norm_` reads only parameters whose grad is not None.
        let host_sq: f64 = driver
            .host_ref()
            .map(|h| {
                h.grads()
                    .into_iter()
                    .flatten()
                    .map(|g| g.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>())
                    .sum()
            })
            .unwrap_or(0.0);
        let sq = tower_sq + host_sq;
        let coef = match recipe::clip_coefficient(sq, cfg.max_grad_norm) {
            Ok(c) => c,
            Err(e) => {
                let msg = format!(
                    "at epoch {}, batch {index}: {e}; this step was not applied",
                    cfg.epoch
                );
                skip_or_refuse(cfg.on_nonfinite, &mut consecutive_skips, msg)?;
                continue;
            }
        };
        consecutive_skips = 0;
        let hyper = AdamWConfig {
            lr,
            beta1,
            beta2,
            eps,
            grad_scale: coef,
            weight_decay: 0.0,
        };
        let t = optimizer_step + 1;
        match driver.step_optimizer(
            &hyper,
            t,
            lr,
            coef,
            &lr_scale,
            &weight_decay,
            &host_rows,
            &mut host_state,
        ) {
            Ok(()) => {}
            Err(OptimizerStepError::Refused(e)) => return Err(e),
            Err(OptimizerStepError::Applying(e)) => {
                health.poison(e.to_string());
                return Err(e);
            }
        }
        for ch in pending_channels {
            for (name, v) in ch {
                match channel_log.iter_mut().find(|(n, _)| *n == name) {
                    Some((_, vs)) => vs.push(v),
                    None => channel_log.push((name, vec![v])),
                }
            }
        }
        log.append(LossPoint {
            optimizer_step,
            epoch: cfg.epoch,
            batch_index: index,
            loss: group_loss,
        })?;
        let record = StepRecord {
            optimizer_step,
            lr,
            loss: group_loss,
            grad_norm: sq.sqrt(),
            clip_coefficient: coef,
        };
        steps.push(record);
        optimizer_step += 1;
        if hooks.on_progress.is_some() || after_step.is_some() {
            let progress = Progress {
                record,
                total_steps,
                micro_batches,
                elapsed_s: clock.elapsed_s()?,
            };
            if let Some(cb) = hooks.on_progress.as_mut() {
                cb(&progress);
            }
            if let Some(after) = after_step.as_mut() {
                after(driver.provider_mut(), &progress)?;
            }
        }
        if let Some(policy) = &cfg.checkpoint {
            let done = optimizer_step - first_step;
            if policy.every > 0 && done.is_multiple_of(policy.every) {
                let consumed_digest = make_digest(consumed_in_epoch);
                let state = CheckpointBody {
                    epoch: cfg.epoch,
                    epochs: cfg.epochs,
                    next_index: index + 1,
                    optimizer_step,
                    seed: cfg.seed,
                    schedule: &cfg.schedule,
                    grad_accum: cfg.grad_accum,
                    loss_log: &log,
                    steps: &steps,
                    channel_log: &channel_log,
                    consumed_digest: &consumed_digest,
                    consumed_n: prior_n + consumed_in_epoch,
                    shard_digest: shard_digest.as_deref(),
                    epoch_link: epoch_link.as_ref(),
                    tokenizer_hash: cfg.tokenizer_hash,
                };
                last_checkpoint = Some(write_checkpoint(
                    &policy.dir,
                    &state,
                    driver,
                    &host_state,
                    previous_resume_point(
                        last_checkpoint.as_deref(),
                        resumed_from.as_deref(),
                        &policy.dir,
                    ),
                )?);
            }
        }
        if let Some(eta) = &cfg.eta {
            if let Some(projected) =
                eta.projection(optimizer_step, first_step, total_steps, clock.elapsed_s()?)
            {
                eta_projected_s = Some(projected);
                if eta.stops(projected, cfg.cap.cap_s()) {
                    termination = Termination::EtaRule;
                    break;
                }
            }
        }
    }

    let next_index = last_index.map_or(start_index, |i| i + 1);
    let consumed_digest = make_digest(consumed_in_epoch);
    let consumed_n = prior_n + consumed_in_epoch;
    let wall = clock.elapsed_s()?;
    if let Some(policy) = &cfg.checkpoint {
        // A call that took no step (resumed at the cap, at the end of the schedule, or right
        // after an epoch advance that the cap then stopped) has nothing to add to the checkpoint
        // it resumed from, when that one is already this call's step in this call's directory:
        // that checkpoint is its resume point, not a name to refuse.
        if optimizer_step == first_step && last_checkpoint.is_none() {
            if let Some(from) = &resumed_from {
                if from.parent() == Some(policy.dir.as_path())
                    && from.file_name().and_then(|n| n.to_str())
                        == Some(checkpoint_name(optimizer_step).as_str())
                {
                    last_checkpoint = Some(from.clone());
                }
            }
        }
        let already = last_checkpoint.as_ref().is_some_and(|p| {
            p.file_name().and_then(|n| n.to_str()) == Some(checkpoint_name(optimizer_step).as_str())
        });
        if !already {
            let state = CheckpointBody {
                epoch: cfg.epoch,
                epochs: cfg.epochs,
                next_index,
                optimizer_step,
                seed: cfg.seed,
                schedule: &cfg.schedule,
                grad_accum: cfg.grad_accum,
                loss_log: &log,
                steps: &steps,
                channel_log: &channel_log,
                consumed_digest: &consumed_digest,
                consumed_n,
                shard_digest: shard_digest.as_deref(),
                epoch_link: epoch_link.as_ref(),
                tokenizer_hash: cfg.tokenizer_hash,
            };
            last_checkpoint = Some(write_checkpoint(
                &policy.dir,
                &state,
                driver,
                &host_state,
                previous_resume_point(
                    last_checkpoint.as_deref(),
                    resumed_from.as_deref(),
                    &policy.dir,
                ),
            )?);
        }
    }
    Ok(TrainResult {
        termination,
        optimizer_steps: optimizer_step,
        micro_batches,
        counts,
        loss_log: log,
        steps,
        channel_log,
        consumed_digest,
        consumed_n,
        next_index,
        wall_clock_s: wall,
        final_checkpoint: last_checkpoint,
        eta_projected_s,
    })
}

/// One epoch's data as [`Trainer::train_epochs`] asks for it: the batches in order and how many
/// there are. The count is the caller's plan (the loop cannot know it: a truncated source also
/// ends with `DataExhausted`); it is what proves an epoch finished before the next one starts.
pub struct EpochSource<I> {
    /// Batches (`batches`).
    pub batches: I,
    /// Count (`count`).
    pub count: u64,
}

/// Run every epoch of `cfg.epochs`, one [`train`] call each, from `resume` (or the start) to the
/// last. Epoch `e`'s data is `source(e)`, drawn by the caller from (seed, `e`); between epochs the
/// epoch-end checkpoint is read back and moved on with [`ResumeState::advance_to_epoch`], so the
/// step count, the moments, the loss log and the consumed digest continue and the schedule (whose
/// `total_steps` covers all epochs) is one cosine over the run, never restarted. The provider
/// loads that checkpoint under the context it was written in
/// ([`ResumeState::provider_context`]: the finished epoch and its digest), not the next epoch's. A resume
/// checkpoint from the middle of epoch `k` continues into epoch `k` and on to the end; one cut at
/// the very end of an epoch moves straight on to the next.
///
/// The wall-clock cap is the run's: each epoch gets what the earlier ones left. The ETA rule is
/// refused for more than one epoch (its projection is over one process's steps and one cap), and
/// so is a run with no checkpoint policy (the epoch-end checkpoint is how the model crosses an
/// epoch). A run that stops early (`WallClockCap`, `EtaRule`) returns that epoch's result, whose
/// checkpoint resumes it. The result is the last epoch's, its micro-batch and position counters
/// and wall clock summed over the epochs this call ran. An epoch-end checkpoint the next epoch
/// has superseded is removed. The optimizer table is chosen as [`train`] chooses it.
pub fn train_epochs<P, O, I, F>(
    provider: &mut P,
    objective: &mut O,
    source: F,
    cfg: &TrainConfig,
    clock: &dyn Clock,
    resume: Option<ResumeState>,
    hooks: &mut Hooks<'_>,
) -> Result<TrainResult, TrainError>
where
    P: StepProvider,
    O: Objective,
    I: IntoIterator<Item = Result<O::Batch, TrainError>>,
    F: FnMut(u64) -> Result<EpochSource<I>, TrainError>,
{
    train_epochs_with_table(
        provider,
        objective,
        source,
        cfg,
        default_table_rule(cfg),
        clock,
        resume,
        hooks,
    )
}

/// [`train_epochs`] under the optimizer table `rule` names (see [`train_with_table`]); every
/// epoch's [`train_with_table`] call runs the same rule.
#[allow(clippy::too_many_arguments)]
pub fn train_epochs_with_table<P, O, I, F>(
    provider: &mut P,
    objective: &mut O,
    source: F,
    cfg: &TrainConfig,
    rule: TableRule<'_>,
    clock: &dyn Clock,
    resume: Option<ResumeState>,
    hooks: &mut Hooks<'_>,
) -> Result<TrainResult, TrainError>
where
    P: StepProvider,
    O: Objective,
    I: IntoIterator<Item = Result<O::Batch, TrainError>>,
    F: FnMut(u64) -> Result<EpochSource<I>, TrainError>,
{
    let mut driver = SequenceDriver::new(provider, objective);
    train_epochs_core(
        &mut driver,
        &mut Health::default(),
        source,
        cfg,
        rule,
        clock,
        resume,
        hooks,
        "train_epochs",
    )
}

/// Multi-epoch generalized training loop over any [`BatchStepProvider`] and
/// [`ConsumedBatch`]: [`train_epochs`]'s rules, each epoch run as [`train_batches`] runs one.
pub fn train_batches_epochs<P, B, I, F>(
    provider: &mut P,
    source: F,
    cfg: &TrainConfig,
    clock: &dyn Clock,
    resume: Option<ResumeState>,
    hooks: &mut Hooks<'_>,
) -> Result<TrainResult, TrainError>
where
    P: BatchStepProvider<B>,
    B: ConsumedBatch,
    I: IntoIterator<Item = Result<B, TrainError>>,
    F: FnMut(u64) -> Result<EpochSource<I>, TrainError>,
{
    let mut driver = BatchDriver::new(provider);
    train_epochs_core(
        &mut driver,
        &mut Health::default(),
        source,
        cfg,
        default_table_rule(cfg),
        clock,
        resume,
        hooks,
        "train_batches_epochs",
    )
}

/// The one epoch loop behind [`train_epochs`], [`train_batches_epochs`] and
/// [`Trainer::train_epochs`]; `entry` names the public function in its refusals.
#[allow(clippy::too_many_arguments)]
fn train_epochs_core<D, I, F>(
    driver: &mut D,
    health: &mut Health,
    mut source: F,
    cfg: &TrainConfig,
    rule: TableRule<'_>,
    clock: &dyn Clock,
    resume: Option<ResumeState>,
    hooks: &mut Hooks<'_>,
    entry: &str,
) -> Result<TrainResult, TrainError>
where
    D: StepDriver,
    I: IntoIterator<Item = Result<D::Batch, TrainError>>,
    F: FnMut(u64) -> Result<EpochSource<I>, TrainError>,
{
    if cfg.epochs == 0 {
        return Err(TrainError::Refused(
            "a run has at least one epoch, got 0".into(),
        ));
    }
    if cfg.epoch != 0 {
        return Err(TrainError::Refused(format!(
            "{entry} owns the epoch and starts a fresh run at 0 (a resume carries its own), \
             got epoch {}",
            cfg.epoch
        )));
    }
    if cfg.epochs > 1 {
        if cfg.eta.is_some() {
            return Err(TrainError::Refused(
                "the ETA rule projects one process's steps against one cap and is not defined \
                 across epochs; give no rule for a run of more than one epoch"
                    .into(),
            ));
        }
        if cfg.checkpoint.is_none() {
            return Err(TrainError::Refused(
                "a run of more than one epoch needs a checkpoint policy: the epoch-end checkpoint \
                 is how the model and optimizer cross into the next epoch"
                    .into(),
            ));
        }
    }
    let mut run_clock = RunClock::start(clock, cfg.cap)?;
    let mut state = resume;
    let mut epoch = state.as_ref().map_or(0, |r| r.epoch);
    if epoch >= cfg.epochs {
        return Err(TrainError::Refused(format!(
            "the checkpoint is at epoch {epoch} of a run of {} epoch(s)",
            cfg.epochs
        )));
    }
    let mut micro_batches = 0u64;
    let mut counts = BatchCounts::default();
    // The epoch-end checkpoint an epoch crosses from is its `train_core` call's resume point, so
    // that call's first checkpoint removes it (`previous_resume_point`); this loop removes nothing
    // itself. A second removal here failed every run of more than one epoch with NotFound once
    // that call took over.
    loop {
        let EpochSource { batches, count } = source(epoch)?;
        if let Some(s) = &state {
            if s.next_index == count && epoch + 1 < cfg.epochs {
                // Cut exactly at an epoch's end: nothing of this epoch is left to train.
                state = state
                    .take()
                    .map(|s| s.advance_to_epoch(epoch + 1, count))
                    .transpose()?;
                epoch += 1;
                continue;
            }
        }
        let mut epoch_cfg = cfg.clone();
        epoch_cfg.epoch = epoch;
        let elapsed = run_clock.elapsed_s()?;
        if elapsed > 0.0 {
            epoch_cfg.cap = WallClockCap::new(cfg.cap.cap_s() - elapsed)?;
        }
        let mut result = train_core(
            driver,
            health,
            batches,
            &epoch_cfg,
            rule,
            clock,
            state.take(),
            hooks,
            None,
        )?;
        micro_batches += result.micro_batches;
        counts.add(&result.counts);
        result.micro_batches = micro_batches;
        result.counts = counts;
        result.wall_clock_s = run_clock.elapsed_s()?;
        if epoch + 1 == cfg.epochs || result.termination != Termination::DataExhausted {
            if result.termination == Termination::StepsExhausted && epoch + 1 < cfg.epochs {
                return Err(TrainError::Refused(format!(
                    "the schedule's {} steps ended inside epoch {epoch} of {}: its total_steps \
                     must cover every epoch",
                    cfg.schedule.total_steps(),
                    cfg.epochs
                )));
            }
            return Ok(result);
        }
        if run_clock.expired()? {
            result.termination = Termination::WallClockCap;
            return Ok(result);
        }
        let Some(ckpt) = result.final_checkpoint.clone() else {
            return Err(TrainError::Refused(format!(
                "epoch {epoch} wrote no checkpoint to carry into epoch {}",
                epoch + 1
            )));
        };
        state = Some(ResumeState::read(&ckpt)?.advance_to_epoch(epoch + 1, count)?);
        epoch += 1;
    }
}

/// sha256 over every trainable parameter's f32 bytes for a [`BatchStepProvider`].
pub fn parameters_digest_batch<P, B>(provider: &mut P) -> Result<String, TrainError>
where
    P: BatchStepProvider<B>,
    B: ?Sized,
{
    let mut h = Sha256::new();
    let values = provider.read_parameters()?;
    let entries: Vec<ParamSpec> = provider
        .parameters()
        .iter()
        .filter(|e| e.trainable)
        .cloned()
        .collect();
    if values.len() != entries.len() {
        return Err(TrainError::Refused(
            "the provider read a different number of tensors than it lists as trainable".into(),
        ));
    }
    for (e, v) in entries.iter().zip(&values) {
        h.update(&(e.name.len() as u64).to_le_bytes());
        h.update(e.name.as_bytes());
        h.update(&(e.shape.len() as u64).to_le_bytes());
        for d in &e.shape {
            h.update(&(*d as u64).to_le_bytes());
        }
        for x in v {
            h.update(&x.to_le_bytes());
        }
    }
    Ok(hex(&h.finalize()))
}

/// sha256 over every trainable parameter's f32 bytes (provider entries, then host entries, each with its
/// name and shape), the identity of a trained model for a repeat-run comparison.
pub fn parameters_digest<P: StepProvider>(
    provider: &mut P,
    host: Option<&dyn HostParams>,
) -> Result<String, TrainError> {
    let mut h = Sha256::new();
    let values = provider.read_parameters()?;
    let entries: Vec<ParamSpec> = provider
        .parameters()
        .iter()
        .filter(|e| e.trainable)
        .cloned()
        .collect();
    if values.len() != entries.len() {
        return Err(TrainError::Refused(
            "the provider read a different number of tensors than it lists as trainable".into(),
        ));
    }
    let mut feed = |e: &ParamSpec, v: &[f32]| {
        h.update(&(e.name.len() as u64).to_le_bytes());
        h.update(e.name.as_bytes());
        h.update(&(e.shape.len() as u64).to_le_bytes());
        for d in &e.shape {
            h.update(&(*d as u64).to_le_bytes());
        }
        for x in v {
            h.update(&x.to_le_bytes());
        }
    };
    for (e, v) in entries.iter().zip(&values) {
        feed(e, v);
    }
    if let Some(host) = host {
        for (e, v) in host.entries().iter().zip(host.values()) {
            feed(e, v);
        }
    }
    Ok(hex(&h.finalize()))
}

// ---- checkpoints ------------------------------------------------------------------------

struct CheckpointBody<'a> {
    epoch: u64,
    epochs: u64,
    next_index: u64,
    optimizer_step: u64,
    seed: u64,
    schedule: &'a LrSchedule,
    grad_accum: u32,
    loss_log: &'a LossLog,
    steps: &'a [StepRecord],
    channel_log: &'a [(String, Vec<f64>)],
    consumed_digest: &'a str,
    consumed_n: u64,
    shard_digest: Option<&'a str>,
    epoch_link: Option<&'a EpochLink>,
    tokenizer_hash: [u8; 32],
}

fn checkpoint_name(step: u64) -> String {
    format!("ckpt-{step:08}")
}

/// The checkpoint the next write replaces: the one this call wrote last, or, before it has
/// written any, the one it resumed from. One resume point stays in the policy directory, so a
/// resumed run removes the checkpoint it started from once its own is durable. The resumed-from
/// directory is removed only when it is a `ckpt-<digits>` entry directly in `policy_dir`; a
/// checkpoint resumed from anywhere else (an archive, a copy) is never this call's to delete.
fn previous_resume_point<'a>(
    last_written: Option<&'a Path>,
    resumed_from: Option<&'a Path>,
    policy_dir: &Path,
) -> Option<&'a Path> {
    let ours = |p: &&Path| {
        p.parent() == Some(policy_dir)
            && p.file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| n.strip_prefix("ckpt-"))
                .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
    };
    last_written.or(resumed_from.filter(ours))
}

fn hex_list(xs: &[f64]) -> Result<Value, PyJsonError> {
    Ok(Value::Array(
        xs.iter()
            .map(|x| float_hex(*x).map(Value::from))
            .collect::<Result<_, _>>()?,
    ))
}

fn write_synced(path: &Path, bytes: &[u8]) -> Result<(), TrainError> {
    let mut f = fs::File::options()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| io(path, e))?;
    f.write_all(bytes).map_err(|e| io(path, e))?;
    f.sync_all().map_err(|e| io(path, e))
}

fn sync_dir(dir: &Path) -> Result<(), TrainError> {
    fs::File::open(dir)
        .and_then(|f| f.sync_all())
        .map_err(|e| io(dir, e))
}

/// Write `<dir>/ckpt-<step>/` through a staging directory and a rename, then remove the
/// previous checkpoint: one resume point, replaced atomically (`CheckpointSink`'s policy).
fn write_checkpoint<D: StepDriver>(
    dir: &Path,
    body: &CheckpointBody<'_>,
    driver: &mut D,
    host_state: &[EntryState],
    previous: Option<&Path>,
) -> Result<PathBuf, TrainError> {
    fs::create_dir_all(dir).map_err(|e| io(dir, e))?;
    let name = checkpoint_name(body.optimizer_step);
    let final_dir = dir.join(&name);
    let staging = dir.join(format!(".{name}.partial"));
    if final_dir.exists() || staging.exists() {
        return Err(TrainError::Refused(format!(
            "{} or its staging directory already exists",
            final_dir.display()
        )));
    }
    fs::create_dir(&staging).map_err(|e| io(&staging, e))?;
    let provider_dir = staging.join("provider");
    fs::create_dir(&provider_dir).map_err(|e| io(&provider_dir, e))?;
    let written = driver.save_state_with_digests(
        &provider_dir,
        &CheckpointContext {
            optimizer_step: body.optimizer_step,
            seed: body.seed,
            epoch: body.epoch,
            consumed_digest: body.consumed_digest.to_owned(),
        },
    )?;
    let mut provider_files = Vec::new();
    let mut provider_keys = BTreeSet::new();
    for (path, precomputed) in &written {
        let rel = path.strip_prefix(&provider_dir).map_err(|_| {
            TrainError::Refused(format!(
                "{} was written outside the provider directory",
                path.display()
            ))
        })?;
        let key = provider_key(rel)?;
        if !provider_keys.insert(key.clone()) {
            return Err(TrainError::Refused(format!(
                "the provider listed {key:?} twice"
            )));
        }
        let digest = match precomputed {
            Some(d) => {
                if d.len() != 64 || !d.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
                    return Err(TrainError::Refused(format!(
                        "the provider returned a malformed sha256 digest for {key:?}"
                    )));
                }
                // Still check that the path is a regular file (nofollow) within the cap,
                // without re-reading its payload from disk.
                let _ = open_capped(path, MAX_PROVIDER_FILE_BYTES, "provider file cap")?;
                d.clone()
            }
            None => file_digest(path, MAX_PROVIDER_FILE_BYTES, "provider file cap")?,
        };
        provider_files.push((key, Value::from(digest)));
    }
    // A checkpoint whose provider directory holds more or less than it lists could not be
    // resumed (the reader refuses it), so it is not written.
    check_provider_set(&provider_dir, &provider_keys)?;

    // Host values and moments: raw little-endian f32, value then m then v per entry. Each
    // entry's own AdamW step count goes in trainer.json beside its name.
    let mut host_bytes = Vec::new();
    let host_entries = driver.host_ref().map(|h| h.entries()).unwrap_or_default();
    if host_entries.len() != host_state.len() {
        return Err(TrainError::Refused(format!(
            "{} host entries and {} optimizer states",
            host_entries.len(),
            host_state.len()
        )));
    }
    if let Some(h) = driver.host_ref() {
        for (v, s) in h.values().iter().zip(host_state) {
            for x in v.iter().chain(&s.moments.m).chain(&s.moments.v) {
                host_bytes.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
    let host_path = staging.join("host.f32");
    write_synced(&host_path, &host_bytes)?;

    // Only a checkpoint past epoch 0 has a link; epoch 0's body is byte-for-byte what it was.
    let epoch_link_json = body
        .epoch_link
        .map(|l| {
            Ok::<_, PyJsonError>((
                "epoch_link",
                obj([
                    ("digest", Value::from(l.digest.clone())),
                    ("n", Value::from(l.n)),
                ])?,
            ))
        })
        .transpose()?;
    // Only a run of several epochs records its count: a one-epoch body is byte-for-byte what it
    // was before epochs existed.
    let epochs_json = (body.epochs > 1).then(|| ("epochs", Value::from(body.epochs)));
    // Only record tokenizer_hash when non-zero so checkpoints without one stay byte-identical.
    let tokenizer_hash_json = (body.tokenizer_hash != [0u8; 32])
        .then(|| ("tokenizer_hash", Value::from(hex(&body.tokenizer_hash))));
    let shard_digest_json = body.shard_digest.map(|d| ("shard_digest", Value::from(d)));
    let body_json = obj([
        ("format", Value::from(CHECKPOINT_FORMAT)),
        ("epoch", Value::from(body.epoch)),
        ("next_index", Value::from(body.next_index)),
        ("optimizer_step", Value::from(body.optimizer_step)),
        ("seed", Value::from(body.seed)),
        ("schedule", body.schedule.to_json()?),
        ("grad_accum", Value::from(body.grad_accum)),
        ("loss_log", body.loss_log.to_json()?),
        (
            "steps",
            Value::Array(
                body.steps
                    .iter()
                    .map(|s| {
                        obj([
                            ("step", Value::from(s.optimizer_step)),
                            ("lr_hex", Value::from(float_hex(s.lr)?)),
                            ("loss_hex", Value::from(float_hex(s.loss)?)),
                            ("grad_norm_hex", Value::from(float_hex(s.grad_norm)?)),
                            ("clip_hex", Value::from(float_hex(s.clip_coefficient)?)),
                        ])
                    })
                    .collect::<Result<_, _>>()?,
            ),
        ),
        (
            "channel_log",
            obj(body
                .channel_log
                .iter()
                .map(|(n, vs)| Ok((n.clone(), hex_list(vs)?)))
                .collect::<Result<Vec<_>, PyJsonError>>()?)?,
        ),
        ("consumed_digest", Value::from(body.consumed_digest)),
        ("consumed_n", Value::from(body.consumed_n)),
        ("provider_files", obj(provider_files)?),
        (
            "host_entries",
            Value::Array(
                host_entries
                    .iter()
                    .zip(host_state)
                    .map(|(e, s)| {
                        obj([
                            ("name", Value::from(e.name.clone())),
                            ("shape", Value::from(e.shape.clone())),
                            ("adamw_steps", Value::from(s.steps)),
                        ])
                    })
                    .collect::<Result<Vec<_>, PyJsonError>>()?,
            ),
        ),
        ("host_sha256", Value::from(hex(&sha256(&host_bytes)))),
    ]
    .into_iter()
    .chain(epoch_link_json)
    .chain(epochs_json)
    .chain(tokenizer_hash_json)
    .chain(shard_digest_json))?;
    write_synced(
        &staging.join("trainer.json"),
        dumps(&body_json, CANONICAL)?.as_bytes(),
    )?;
    sync_dir(&staging)?;
    fs::rename(&staging, &final_dir).map_err(|e| io(&final_dir, e))?;
    sync_dir(dir)?;
    if let Some(prev) = previous {
        if prev != final_dir {
            fs::remove_dir_all(prev).map_err(|e| io(prev, e))?;
        }
    }
    Ok(final_dir)
}

fn field<'a>(v: &'a Value, key: &str, path: &Path) -> Result<&'a Value, TrainError> {
    match v.field_opt(key) {
        Ok(Some(found)) => Ok(found),
        Ok(None) | Err(_) => Err(TrainError::Refused(format!(
            "{}: checkpoint has no {key:?}",
            path.display()
        ))),
    }
}

fn as_u64(v: &Value, key: &str, path: &Path) -> Result<u64, TrainError> {
    field(v, key, path)?.as_u64().map_err(|_| {
        TrainError::Refused(format!(
            "{}: {key:?} is not a non-negative integer",
            path.display()
        ))
    })
}

fn as_hex(v: &Value, path: &Path) -> Result<f64, TrainError> {
    let s = v.as_str().map_err(|_| {
        TrainError::Refused(format!("{}: expected a float.hex string", path.display()))
    })?;
    Ok(float_fromhex(s)?)
}

fn as_array<'a>(v: &'a Value, what: &str) -> Result<&'a [Value], TrainError> {
    v.as_array()
        .map_err(|_| TrainError::Refused(what.to_owned()))
}

fn as_object<'a>(v: &'a Value, what: &str) -> Result<&'a [(String, Value)], TrainError> {
    v.as_object()
        .map_err(|_| TrainError::Refused(what.to_owned()))
}

/// The schedule's `"decay"` member: absent is cosine (every checkpoint written before decay
/// kinds existed, and Python's own); anything unrecognised or ill-typed is refused.
fn read_decay(sched: &Value, path: &Path) -> Result<Decay, TrainError> {
    Decay::from_json(sched)
        .map_err(|e| TrainError::Refused(format!("{}: schedule decay: {e}", path.display())))
}

impl ResumeState {
    /// Move a checkpoint taken at the end of epoch `self.epoch` to the start of `epoch`, the
    /// next one: position 0, the consumed digest chained onto the finished epoch's. Everything
    /// else (step count, loss log, host moments, the provider directory and the context it was
    /// written under, [`ResumeState::provider_context`]) is carried as it is, so the schedule and
    /// the optimizer continue where the last epoch stopped.
    ///
    /// `epoch_batches` is how many batches epoch `self.epoch` has, from the caller's plan; the
    /// loop cannot know it (a truncated source also ends with `DataExhausted`). It is refused
    /// unless the checkpoint consumed exactly that many, and unless `epoch` is the immediate
    /// successor (no skipped epoch, no going back) and the schedule still has steps to take.
    pub fn advance_to_epoch(mut self, epoch: u64, epoch_batches: u64) -> Result<Self, TrainError> {
        if self.epoch.checked_add(1) != Some(epoch) {
            return Err(TrainError::Refused(format!(
                "a checkpoint at epoch {} can only advance to epoch {}, not {epoch}",
                self.epoch,
                self.epoch.saturating_add(1)
            )));
        }
        if epoch_batches == 0 {
            return Err(TrainError::Refused(
                "an epoch has at least one batch; advancing past a zero-length epoch proves nothing"
                    .into(),
            ));
        }
        if self.next_index != epoch_batches {
            return Err(TrainError::Refused(format!(
                "epoch {} is not finished: the checkpoint consumed {} of its {epoch_batches} batches",
                self.epoch, self.next_index
            )));
        }
        let total = self.schedule.total_steps();
        if self.optimizer_step >= total {
            return Err(TrainError::Refused(format!(
                "the schedule has no steps left ({} of {total} taken); epoch {epoch} would train \
                 nothing",
                self.optimizer_step
            )));
        }
        let link = EpochLink {
            digest: self.consumed_digest.clone(),
            n: self.epoch_link.as_ref().map_or(0, |l| l.n) + self.next_index,
        };
        if epoch >= self.epochs {
            return Err(TrainError::Refused(format!(
                "the run has {} epoch(s); epoch {epoch} is past its last",
                self.epochs
            )));
        }
        self.consumed_digest = cursor_digest(
            Some(link.as_pair()),
            self.shard_digest.as_deref(),
            self.seed,
            epoch,
            0,
        );
        self.epoch_link = Some(link);
        self.epoch = epoch;
        self.next_index = 0;
        Ok(self)
    }

    /// Refuse a resume whose provider context is not one this position can stand on. Two shapes
    /// are accepted: the checkpoint's own (the same epoch and consumed digest), and, after
    /// [`ResumeState::advance_to_epoch`], the epoch-end checkpoint's of the epoch just before,
    /// at position 0 of this one, with this epoch's digest chained onto it. Anything else (a
    /// position moved by hand, a context of another step or seed) is refused before the provider
    /// is touched; the provider then checks its own record against the context.
    fn check_provider_context(&self) -> Result<(), TrainError> {
        let c = &self.provider_context;
        if c.optimizer_step != self.optimizer_step || c.seed != self.seed {
            return Err(TrainError::Refused(format!(
                "the checkpoint's provider files were written at step {} under seed {}, but the \
                 resume is at step {} under seed {}",
                c.optimizer_step, c.seed, self.optimizer_step, self.seed
            )));
        }
        if c.epoch == self.epoch {
            if c.consumed_digest == self.consumed_digest {
                return Ok(());
            }
            return Err(TrainError::Refused(format!(
                "the checkpoint's provider files were written in epoch {} under another consumed \
                 digest than the resume position's",
                c.epoch
            )));
        }
        let advanced = c.epoch.checked_add(1) == Some(self.epoch)
            && self.next_index == 0
            && self.epoch_link.as_ref().is_some_and(|l| {
                l.digest == c.consumed_digest
                    && cursor_digest(
                        Some(l.as_pair()),
                        self.shard_digest.as_deref(),
                        self.seed,
                        self.epoch,
                        0,
                    ) == self.consumed_digest
            });
        if advanced {
            return Ok(());
        }
        Err(TrainError::Refused(format!(
            "the resume is at epoch {} index {} but the checkpoint's provider files were written \
             in epoch {}; a checkpoint crosses into the next epoch only from that epoch's end, \
             through ResumeState::advance_to_epoch",
            self.epoch, self.next_index, c.epoch
        )))
    }

    /// Read `ckpt_dir` (one `ckpt-<step>` directory), checking every recorded digest.
    pub fn read(ckpt_dir: &Path) -> Result<Self, TrainError> {
        let body_path = ckpt_dir.join("trainer.json");
        let text = read_regular_text(&body_path, MAX_TRAINER_JSON_BYTES, "trainer.json byte cap")
            .map_err(from_io)?;
        let v = parse_json(&text).map_err(|e| io(&body_path, e))?;
        let p = body_path.as_path();
        if field(&v, "format", p)?.as_str().ok() != Some(CHECKPOINT_FORMAT) {
            return Err(TrainError::Refused(format!(
                "{}: not a {CHECKPOINT_FORMAT} checkpoint",
                p.display()
            )));
        }
        let sched = field(&v, "schedule", p)?;
        let schedule = LrSchedule::with_decay(
            field(sched, "peak_lr", p)?
                .as_f64()
                .map_err(|_| TrainError::Refused("peak_lr".into()))?,
            as_u64(sched, "total_steps", p)?,
            as_u64(sched, "warmup_steps", p)?,
            field(sched, "min_lr", p)?
                .as_f64()
                .map_err(|_| TrainError::Refused("min_lr".into()))?,
            read_decay(sched, p)?,
        )?;
        let mut loss_log = LossLog::new();
        for pt in as_array(field(&v, "loss_log", p)?, "loss_log")? {
            loss_log.append(LossPoint {
                optimizer_step: as_u64(pt, "step", p)?,
                epoch: as_u64(pt, "epoch", p)?,
                batch_index: as_u64(pt, "index", p)?,
                loss: as_hex(field(pt, "loss_hex", p)?, p)?,
            })?;
        }
        let mut steps = Vec::new();
        for s in as_array(field(&v, "steps", p)?, "steps")? {
            steps.push(StepRecord {
                optimizer_step: as_u64(s, "step", p)?,
                lr: as_hex(field(s, "lr_hex", p)?, p)?,
                loss: as_hex(field(s, "loss_hex", p)?, p)?,
                grad_norm: as_hex(field(s, "grad_norm_hex", p)?, p)?,
                clip_coefficient: as_hex(field(s, "clip_hex", p)?, p)?,
            });
        }
        let mut channel_log = Vec::new();
        for (name, vals) in as_object(field(&v, "channel_log", p)?, "channel_log")? {
            let xs = as_array(vals, "channel_log values")?
                .iter()
                .map(|x| as_hex(x, p))
                .collect::<Result<Vec<_>, _>>()?;
            channel_log.push((name.clone(), xs));
        }
        let provider_dir = ckpt_dir.join("provider");
        // Every key is a plain relative name the writer could have produced, the listed set is
        // exactly the files in `provider/` (the provider loads from that directory), and each
        // file is hashed from one capped, no-follow handle in bounded chunks.
        let mut provider_keys = BTreeSet::new();
        let mut recorded = Vec::new();
        for (raw, digest) in as_object(field(&v, "provider_files", p)?, "provider_files")? {
            let key = recorded_provider_key(raw)?;
            if !provider_keys.insert(key.clone()) {
                return Err(TrainError::Refused(format!(
                    "{}: provider_files lists {key:?} twice",
                    p.display()
                )));
            }
            recorded.push((key, digest));
        }
        check_provider_set(&provider_dir, &provider_keys)?;
        for (key, digest) in recorded {
            let path = provider_dir.join(&key);
            let got = file_digest(&path, MAX_PROVIDER_FILE_BYTES, "provider file cap")?;
            if Some(got.as_str()) != digest.as_str().ok() {
                return Err(TrainError::Refused(format!(
                    "{} does not match its recorded sha256",
                    path.display()
                )));
            }
        }
        let mut host_entries = Vec::new();
        let mut host_steps = Vec::new();
        for e in as_array(field(&v, "host_entries", p)?, "host_entries")? {
            let name = field(e, "name", p)?
                .as_str()
                .map_err(|_| TrainError::Refused("host entry name".into()))?;
            let shape = as_array(field(e, "shape", p)?, "host entry shape")?
                .iter()
                .map(|d| {
                    d.as_u64()
                        .ok()
                        .and_then(|d| usize::try_from(d).ok())
                        .ok_or_else(|| TrainError::Refused("host dim".into()))
                })
                .collect::<Result<Vec<_>, _>>()?;
            host_steps.push(as_u64(e, "adamw_steps", p)?);
            host_entries.push(ParamSpec::new(name, &shape));
        }
        let host_path = ckpt_dir.join("host.f32");
        // Value, first moment and second moment of every entry, as f32: the size the shapes
        // imply, in checked arithmetic, is judged against the file before a byte is read.
        let mut host_floats = 0u64;
        for e in &host_entries {
            let n = u64::try_from(e.numel()?).ok();
            host_floats = n
                .and_then(|n| n.checked_mul(3))
                .and_then(|n| host_floats.checked_add(n))
                .ok_or_else(|| {
                    TrainError::Refused(format!(
                        "{}: the host entries' sizes overflow",
                        p.display()
                    ))
                })?;
        }
        let host_expected = host_floats.checked_mul(4).ok_or_else(|| {
            TrainError::Refused(format!("{}: the host entries' sizes overflow", p.display()))
        })?;
        let host_bytes = read_host_state(&host_path, host_expected)?;
        if Some(hex(&sha256(&host_bytes)).as_str()) != field(&v, "host_sha256", p)?.as_str().ok() {
            return Err(TrainError::Refused(format!(
                "{} does not match its recorded sha256",
                host_path.display()
            )));
        }
        let floats: Vec<f32> = host_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let mut at = 0usize;
        let mut host_values = Vec::new();
        let mut host_state = Vec::new();
        for (e, &steps) in host_entries.iter().zip(&host_steps) {
            let n = e.numel()?;
            let take = |at: &mut usize| -> Result<Vec<f32>, TrainError> {
                let end = *at + n;
                let s = floats.get(*at..end).ok_or_else(|| {
                    TrainError::Refused(format!(
                        "{} is shorter than its entries",
                        host_path.display()
                    ))
                })?;
                *at = end;
                Ok(s.to_vec())
            };
            host_values.push(take(&mut at)?);
            host_state.push(EntryState {
                moments: Moments {
                    m: take(&mut at)?,
                    v: take(&mut at)?,
                },
                steps,
            });
        }
        if at != floats.len() {
            return Err(TrainError::Refused(format!(
                "{} is longer than its entries",
                host_path.display()
            )));
        }
        let grad_accum = u32::try_from(as_u64(&v, "grad_accum", p)?)
            .map_err(|e| TrainError::Refused(e.to_string()))?;
        let epoch = as_u64(&v, "epoch", p)?;
        let epoch_link = match v.field_opt("epoch_link").map_err(|e| io(p, e))? {
            None => None,
            Some(l) => {
                let digest = field(l, "digest", p)?
                    .as_str()
                    .ok()
                    .filter(|d| d.len() == 64 && d.bytes().all(|b| b.is_ascii_hexdigit()))
                    .ok_or_else(|| {
                        TrainError::Refused(format!(
                            "{}: epoch_link.digest is not a sha256 hex digest",
                            p.display()
                        ))
                    })?
                    .to_string();
                Some(EpochLink {
                    digest,
                    n: as_u64(l, "n", p)?,
                })
            }
        };
        // advance_to_epoch is the only way past epoch 0 and always sets the link; epoch 0 never
        // has one. The other two shapes are bodies no run wrote.
        if (epoch == 0) != epoch_link.is_none() {
            return Err(TrainError::Refused(format!(
                "{}: epoch {epoch} with {} epoch_link; a checkpoint past epoch 0 carries the link \
                 to the epochs before it and an epoch-0 checkpoint carries none",
                p.display(),
                if epoch_link.is_some() { "an" } else { "no" }
            )));
        }
        let epochs = match v.field_opt("epochs").map_err(|e| io(p, e))? {
            None => 1,
            Some(e) => e.as_u64().ok().filter(|&n| n > 1).ok_or_else(|| {
                TrainError::Refused(format!(
                    "{}: \"epochs\" is {e:?}; a checkpoint records it only for a run of more than one",
                    p.display()
                ))
            })?,
        };
        if epoch >= epochs {
            return Err(TrainError::Refused(format!(
                "{}: epoch {epoch} of a run of {epochs} epoch(s)",
                p.display()
            )));
        }
        let optimizer_step = as_u64(&v, "optimizer_step", p)?;
        let seed = as_u64(&v, "seed", p)?;
        let consumed_digest = field(&v, "consumed_digest", p)?
            .as_str()
            .map_err(|_| TrainError::Refused("consumed_digest".into()))?
            .to_string();
        let tokenizer_hash = match v.field_opt("tokenizer_hash").map_err(|e| io(p, e))? {
            None => [0u8; 32],
            Some(th) => {
                let s = th.as_str().map_err(|_| {
                    TrainError::Refused(format!("{}: tokenizer_hash is not a string", p.display()))
                })?;
                if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(TrainError::Refused(format!(
                        "{}: tokenizer_hash is not a 64-char hex sha256",
                        p.display()
                    )));
                }
                let mut out = [0u8; 32];
                for (i, chunk) in s.as_bytes().as_chunks::<2>().0.iter().enumerate() {
                    let invalid = || {
                        TrainError::Refused(format!("{}: invalid tokenizer_hash hex", p.display()))
                    };
                    let pair = std::str::from_utf8(chunk).map_err(|_| invalid())?;
                    out[i] = u8::from_str_radix(pair, 16).map_err(|_| invalid())?;
                }
                out
            }
        };
        let shard_digest = match v.field_opt("shard_digest").map_err(|e| io(p, e))? {
            None => None,
            Some(s) => Some(
                s.as_str()
                    .map_err(|_| TrainError::Refused("shard_digest".into()))?
                    .to_string(),
            ),
        };
        let state = Self {
            dir: ckpt_dir.to_path_buf(),
            epoch,
            epochs,
            epoch_link,
            next_index: as_u64(&v, "next_index", p)?,
            optimizer_step,
            seed,
            schedule,
            grad_accum,
            loss_log,
            steps,
            channel_log,
            // The provider files were written by this same checkpoint, under its own position.
            provider_context: CheckpointContext {
                optimizer_step,
                seed,
                epoch,
                consumed_digest: consumed_digest.clone(),
            },
            consumed_digest,
            shard_digest,
            host_entries,
            host_values,
            host_state,
            tokenizer_hash,
        };
        if state.loss_log.len() as u64 != state.optimizer_step
            || state.steps.len() as u64 != state.optimizer_step
        {
            return Err(TrainError::Refused(format!(
                "{}: {} loss points and {} step records for optimizer step {}",
                p.display(),
                state.loss_log.len(),
                state.steps.len(),
                state.optimizer_step
            )));
        }
        Ok(state)
    }
}

#[cfg(test)]
mod builder_tests {
    use super::*;

    #[test]
    fn train_config_builders_set_all_fields() {
        let sched = LrSchedule::real_ft(1e-4, 10).unwrap();
        let opt = OptimizerRecipe::adamw(1e-4);
        let cap = WallClockCap::new(600.0).unwrap();

        let base = TrainConfig::new(sched, opt.clone(), cap);
        assert_eq!(base.grad_accum, 1);
        assert_eq!(base.max_grad_norm, 1.0);
        assert_eq!(base.epoch, 0);
        assert_eq!(base.epochs, 1);
        assert_eq!(base.seed, 0);
        assert_eq!(base.checkpoint, None);
        assert_eq!(base.eta, None);
        assert_eq!(base.on_nonfinite, NonFinitePolicy::Abort);
        assert_eq!(base.tokenizer_hash, [0u8; 32]);
        assert_eq!(base.git_sha, [0u8; 20]);

        let ckpt = CheckpointPolicy {
            dir: PathBuf::from("/tmp/ckpt"),
            every: 5,
        };
        let eta = EtaRule {
            at_step: 10,
            margin_s: 60.0,
        };
        let tok_hash = [0xABu8; 32];
        let git_sha = [0xCDu8; 20];
        let new_sched = LrSchedule::real_ft(2e-4, 20).unwrap();
        let new_opt = OptimizerRecipe::hybrid(0.02, 1e-3);
        let new_cap = WallClockCap::new(1200.0).unwrap();

        let built = base
            .with_schedule(new_sched)
            .with_cap(new_cap)
            .with_optimizer(new_opt.clone())
            .with_grad_accum(4)
            .with_max_grad_norm(0.5)
            .with_epoch(1)
            .with_epochs(3)
            .with_seed(42)
            .with_checkpoint(Some(ckpt.clone()))
            .with_eta(Some(eta))
            .with_on_nonfinite(NonFinitePolicy::SkipBatch)
            .with_tokenizer_hash(tok_hash)
            .with_git_sha(git_sha);

        assert_eq!(built.schedule, new_sched);
        assert_eq!(built.cap, new_cap);
        assert_eq!(built.optimizer, new_opt);
        assert_eq!(built.grad_accum, 4);
        assert_eq!(built.max_grad_norm, 0.5);
        assert_eq!(built.epoch, 1);
        assert_eq!(built.epochs, 3);
        assert_eq!(built.seed, 42);
        assert_eq!(built.checkpoint, Some(ckpt));
        assert_eq!(built.eta, Some(eta));
        assert_eq!(built.on_nonfinite, NonFinitePolicy::SkipBatch);
        assert_eq!(built.tokenizer_hash, tok_hash);
        assert_eq!(built.git_sha, git_sha);
    }
}
