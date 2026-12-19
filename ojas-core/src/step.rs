//! The step-provider contract: what a model must offer a training loop that is not its own.
//!
//! **One definition, below every extension.** Backend crates (`ojas-metal`, out-of-tree extensions, ...) and
//! the trainer (`ojas-train`) both reach this contract through `ojas-core`, so a provider crate
//! need not depend on the trainer to implement it. `ojas_train::step` re-exports these
//! items.
//!
//! **Model-generic on purpose.** Nothing here names a Lappi type: no batch, no shard, no span
//! head, no ledger. It speaks only of token sequences, parameter-table entries, a gradient bank,
//! gradients at hidden states and AdamW. Its implementors are ojas's Tape model
//! (`ojas-model`'s `TapeStepProvider`), the CPU `ToyProvider` mock in `ojas-train`, and Lappi's
//! `qd-train-metal` provider over tessl's Qwen3.5 step.
//!
//! **The contract, as the loop relies on it:**
//!
//! 1. A step is a sequence of [`StepProvider::accumulate`] calls, one per sequence. The first
//!    call of a step passes [`BankMode::Overwrite`] and every later one [`BankMode::Add`], so the
//!    bank holds the SUM of the sequences' gradients (tessl's `train_step_into(.., accumulate)`).
//! 2. Each sequence's own loss is a cross-entropy over the full vocabulary at chosen positions
//!    ([`RowTargets`]): the provider returns the *unscaled* sum of those cross-entropies and adds
//!    `scale` times its gradient to the bank, so a batch mean over `N` rows spread across many
//!    calls is `scale = 1 / N` in each (tessl's `Supervise::Rows`).
//! 3. A loss outside the model reads the final hidden state (after the final norm) at
//!    [`SequenceJob::hidden_at`] and returns its gradient there through the callback. The
//!    positions are **distinct** and below the sequence length: a caller whose loss reads one
//!    position twice pre-sums the two gradient rows before handing them back. The callback's
//!    gradient is added to the provider's own before the backward, and is NOT scaled by the
//!    provider: whatever weight the outside loss carries, the callback has already applied.
//! 4. [`StepProvider::grad_sq_norm`] is the sum of squares of the whole bank (f64), the square of
//!    the global L2 norm `torch.nn.utils.clip_grad_norm_` takes over the model's parameters.
//! 5. [`StepProvider::adamw_step`] is `torch.optim.AdamW`'s single-tensor update with
//!    `amsgrad`/`maximize` off, every gradient first multiplied by `hyper.grad_scale` (the clip
//!    coefficient). Learning rate and decoupled weight decay are per parameter-table entry:
//!    entry `i` uses `lr = hyper.lr * lr_scale[i]` and `weight_decay[i]`. Both vectors come
//!    from the caller's recipe -- a provider never substitutes defaults of its own. `step` is the
//!    1-based count this update makes; a provider whose own count disagrees refuses, because a
//!    bias correction at the wrong `t` is a silently different optimizer.
//!
//!    **The bank is never clipped where a reader can see it.** Unlike
//!    [`BackendOptim::clip_grad_norm`](crate::BackendOptim::clip_grad_norm), which rewrites
//!    `.grad` in place as torch does, `grad_scale` is applied only to the gradients this update
//!    consumes. A gradient read from the bank before the step keeps its unscaled values after it,
//!    whether it was read as a host copy or as a device handle sharing the bank's storage. After the step the bank holds either the
//!    unscaled sums (the `ToyProvider` mock, which scales each gradient as it reads it) or nothing
//!    (`TapeStepProvider` and `ImageMlpProvider` move the gradients out, so the next step starts
//!    at [`BankMode::Overwrite`] as item 1 requires). It never holds `g * grad_scale`. A
//!    diagnostic that wants the clipped gradient forms it from the norm (item 4) and the
//!    coefficient it passed. Whether the scale is folded into the optimizer's read or run as a
//!    separate pass is the provider's choice.
//! 6. A provider that cannot honour a per-entry learning rate says so through
//!    [`StepProvider::supports_lr_scale`] and refuses any `lr_scale` entry other than 1.0 in
//!    `adamw_step`. It never folds the scale into a single rate or runs two updates.
//! 7. Every method fails closed: a refusal is an `Err`, and nothing moves after an `Err` from
//!    `adamw_step` is returned before its first write.
//! 8. **Several sequences in one pass is opt-in.** [`StepProvider::batch_rows`] says how many
//!    sequences of one width the provider runs in one forward and backward
//!    ([`StepProvider::accumulate_batch`]); its default is 1, and a loop that is told 1 for every
//!    width runs item 1 exactly, one `accumulate` per sequence in the plan's order. A provider
//!    that answers more for a width does so only under a [`RowBatch`] its caller selected, because
//!    a pass over several rows sums each weight gradient over all of them at once, which is not the
//!    sum of the per-row gradients added one after another: the values agree to rounding, the bits
//!    need not. Such a pass still adds into the bank under one [`BankMode`] (the first pass of a
//!    step overwrites), and a provider that cannot run the rows it was asked for refuses, it never
//!    runs fewer.

use std::fmt;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

/// One parameter-table entry: its name and its shape, as the model's reference implementation
/// (transformers, for Qwen3.5) names and shapes it. Values read through
/// [`StepProvider::read_parameters`] are row-major in exactly this shape.
///
/// An entry is trainable or frozen. A frozen entry (a quantized or bf16 base weight a LoRA
/// adapter rides on) is listed so the table is complete, but it has no gradient, no moments and
/// no AdamW step: every per-entry vector, [`StepProvider::grad_sq_norm`],
/// [`StepProvider::read_parameters`] and `ojas_train::trainer::parameters_digest` cover
/// the trainable subsequence only, in [`StepProvider::parameters`] order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamSpec {
    /// Name (`name`).
    pub name: String,
    /// Shape (`shape`).
    pub shape: Vec<usize>,
    /// Whether the optimizer updates this entry.
    pub trainable: bool,
    /// How the provider stores the entry's values. Values read back are f32 regardless.
    pub storage: StorageDtype,
}

/// How a provider stores an entry's values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum StorageDtype {
    /// `F32` variant (f32).
    F32,
    /// `Bf16` variant (bf16).
    Bf16,
}

impl ParamSpec {
    /// A trainable f32 entry.
    pub fn new(name: impl Into<String>, shape: &[usize]) -> Self {
        Self {
            name: name.into(),
            shape: shape.to_vec(),
            trainable: true,
            storage: StorageDtype::F32,
        }
    }

    /// A frozen entry stored as `storage`.
    pub fn frozen(name: impl Into<String>, shape: &[usize], storage: StorageDtype) -> Self {
        Self {
            name: name.into(),
            shape: shape.to_vec(),
            trainable: false,
            storage,
        }
    }

    /// Element count, refusing a shape whose product overflows.
    pub fn numel(&self) -> Result<usize, StepError> {
        self.shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                StepError::Contract(format!(
                    "{}: shape {:?} overflows usize",
                    self.name, self.shape
                ))
            })
    }
}

/// What the loop knows about a checkpoint when it saves or resumes one, for a provider whose
/// own state must agree with it (a LoRA provider that records the step its adapters were taken
/// at). The Objective's host entries (D17, the span head) are not here: the loop checkpoints
/// them itself, and the provider's checkpoint holds the provider's entries only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointContext {
    /// Optimizer steps taken when the checkpoint was cut.
    pub optimizer_step: u64,
    /// The run's seed (the batch order is a function of it).
    pub seed: u64,
    /// The epoch the checkpoint is in: at a save, the epoch being trained; at a resume, the
    /// epoch the checkpoint was written in (an epoch advance moves the loop, not this).
    pub epoch: u64,
    /// The consumed-batch digest at the checkpoint, lowercase hex.
    pub consumed_digest: String,
}

/// Whether a sequence's gradients replace the bank or add to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BankMode {
    /// `Overwrite` variant (overwrite).
    Overwrite,
    /// `Add` variant (add).
    Add,
}

/// The positions a sequence's own cross-entropy scores, the token each predicts, and the
/// gradient's weight. `positions[i]` predicts `targets[i]`.
#[derive(Debug, Clone, Copy)]
pub struct RowTargets<'a> {
    /// Positions (`positions`).
    pub positions: &'a [u32],
    /// Targets (`targets`).
    pub targets: &'a [u32],
    /// Scale (`scale`).
    pub scale: f32,
}

/// One sequence's work.
#[derive(Debug, Clone, Copy)]
pub struct SequenceJob<'a> {
    /// The unpadded token sequence, positions from 0.
    pub tokens: &'a [u32],
    /// Rows (`rows`).
    pub rows: RowTargets<'a>,
    /// Distinct positions whose final hidden state a loss outside the model reads.
    pub hidden_at: &'a [u32],
}

/// Whether trainable adapters (such as LoRA branches) are active during a
/// forward-only scoring pass ([`StepProvider::score_forward`] or
/// [`StepProvider::score_forward_hidden`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdapterMode {
    /// Run with trainable adapters active (policy scoring).
    Enabled,
    /// Bypass trainable adapters and score with the resident frozen base weights
    /// alone (reference scoring).
    Disabled,
}

/// Output of [`StepProvider::score_forward_hidden`]: the unscaled sum of row
/// cross-entropies and the final hidden states extracted at `job.hidden_at`.
#[derive(Debug, Clone, PartialEq)]
pub struct ForwardScore {
    /// Unscaled sum of the row cross-entropies (`0.0` for no rows).
    pub loss_sum: f64,
    /// Row-major `f32` final hidden states at `job.hidden_at`
    /// (`job.hidden_at.len() * hidden` values; empty when `job.hidden_at` is empty).
    pub hidden: Vec<f32>,
}

/// One DPO preference pair submitted for on-device loss and gradient accumulation
/// ([`StepProvider::accumulate_preference_pair`]).
#[derive(Debug, Clone, Copy)]
pub struct PreferencePairJob<'a> {
    /// Chosen completion sequence and supervised response token positions.
    pub chosen: SequenceJob<'a>,
    /// Rejected completion sequence and supervised response token positions.
    pub rejected: SequenceJob<'a>,
    /// Positive finite DPO inverse-temperature `beta > 0`.
    pub beta: f64,
    /// Number of preference pairs accumulated per optimizer step (`>= 1`).
    pub accum: usize,
    /// Optional cached frozen-reference completion log-probabilities `(chosen, rejected)`.
    pub cached_ref_logps: Option<(f64, f64)>,
}

impl PreferencePairJob<'_> {
    /// Validate chosen/rejected jobs, `beta`, `accum`, and optional cached reference log-probs.
    pub fn validate(&self, vocab: usize) -> Result<(), StepError> {
        self.chosen.validate(vocab)?;
        self.rejected.validate(vocab)?;
        if !self.chosen.hidden_at.is_empty() || !self.rejected.hidden_at.is_empty() {
            return Err(StepError::Contract(
                "preference pair jobs do not accept hidden_at positions".into(),
            ));
        }
        if !(self.beta.is_finite() && self.beta > 0.0) {
            return Err(StepError::Contract(format!(
                "preference pair beta must be finite and > 0, got {}",
                self.beta
            )));
        }
        if self.accum == 0 {
            return Err(StepError::Contract(
                "preference pair accum must be at least 1".into(),
            ));
        }
        if let Some((rc, rr)) = self.cached_ref_logps {
            if !rc.is_finite() || !rr.is_finite() {
                return Err(StepError::Contract(format!(
                    "cached reference log-probabilities ({rc}, {rr}) must be finite"
                )));
            }
        }
        Ok(())
    }
}

/// Host summary returned by [`StepProvider::finish_preference_step`] for each
/// preference pair accumulated since the last step boundary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreferencePairReport {
    /// DPO pair loss `softplus(-margin)`.
    pub loss: f64,
    /// DPO log-ratio margin `reward_chosen - reward_rejected`.
    pub margin: f64,
    /// Implicit chosen reward `beta * (policy_chosen_logp - ref_chosen_logp)`.
    pub reward_chosen: f64,
    /// Implicit rejected reward `beta * (policy_rejected_logp - ref_rejected_logp)`.
    pub reward_rejected: f64,
    /// Frozen-reference chosen completion log-probability.
    pub ref_chosen_logp: f64,
    /// Frozen-reference rejected completion log-probability.
    pub ref_rejected_logp: f64,
    /// Number of adapter-disabled reference forward passes executed for this pair (`0` or `2`).
    pub ref_forward_passes: u64,
}

impl SequenceJob<'_> {
    /// The checks every provider needs before it runs anything: lengths agree, positions are in
    /// range, the row positions and the outside loss's positions are each distinct, the scale is
    /// finite and non-negative. Scale 0 with rows is legal and value-only, for DISTINCT row
    /// positions; a repeated row position is refused at any scale, 0 included.
    pub fn validate(&self, vocab: usize) -> Result<(), StepError> {
        self.validate_inner(vocab, false)
    }

    /// Like [`SequenceJob::validate`], but permits finite negative row scales so signed-scale
    /// objectives (such as DPO rejected-completion passes) can pass explicit negative weights.
    /// Non-finite scales (NaN, infinity) and all other structural violations are still refused.
    pub fn validate_signed(&self, vocab: usize) -> Result<(), StepError> {
        self.validate_inner(vocab, true)
    }

    fn validate_inner(&self, vocab: usize, allow_negative_scale: bool) -> Result<(), StepError> {
        let t = self.tokens.len();
        if t == 0 {
            return Err(StepError::Contract(
                "a sequence needs at least one token".into(),
            ));
        }
        if let Some(bad) = self.tokens.iter().find(|&&id| id as usize >= vocab) {
            return Err(StepError::Contract(format!(
                "token {bad} >= vocabulary {vocab}"
            )));
        }
        let rows = &self.rows;
        if rows.positions.len() != rows.targets.len() {
            return Err(StepError::Contract(format!(
                "{} row positions for {} targets",
                rows.positions.len(),
                rows.targets.len()
            )));
        }
        if allow_negative_scale {
            if !rows.scale.is_finite() {
                return Err(StepError::Contract(format!(
                    "row scale {} must be finite",
                    rows.scale
                )));
            }
        } else if !(rows.scale.is_finite() && rows.scale >= 0.0) {
            return Err(StepError::Contract(format!(
                "row scale {} must be finite and >= 0",
                rows.scale
            )));
        }
        if let Some(bad) = rows.positions.iter().find(|&&p| p as usize >= t) {
            return Err(StepError::Contract(format!(
                "row position {bad} >= {t} tokens"
            )));
        }
        if let Some(bad) = rows.targets.iter().find(|&&id| id as usize >= vocab) {
            return Err(StepError::Contract(format!(
                "row target {bad} >= vocabulary {vocab}"
            )));
        }
        let mut rows_seen = rows.positions.to_vec();
        rows_seen.sort_unstable();
        if let Some(w) = rows_seen.windows(2).find(|w| w[0] == w[1]) {
            return Err(StepError::Contract(format!(
                "row position {} is scored twice; row positions are distinct",
                w[0]
            )));
        }
        let mut seen = self.hidden_at.to_vec();
        seen.sort_unstable();
        if let Some(w) = seen.windows(2).find(|w| w[0] == w[1]) {
            return Err(StepError::Contract(format!(
                "hidden position {} is requested twice; positions are distinct and the caller pre-sums",
                w[0]
            )));
        }
        if let Some(bad) = self.hidden_at.iter().find(|&&p| p as usize >= t) {
            return Err(StepError::Contract(format!(
                "hidden position {bad} >= {t} tokens"
            )));
        }
        Ok(())
    }
}

/// One packed multi-sequence batch: `S` unpadded sequences concatenated into
/// `tokens` (total length `T`), with segment boundaries `cu_seqlens` of length
/// `S + 1` (`cu_seqlens[0] == 0`, strictly increasing, `cu_seqlens[S] == T`).
/// Segment `s` occupies token positions `cu_seqlens[s]..cu_seqlens[s + 1]`.
///
/// Cross-entropy `rows` and optional `hidden_at` positions index into `0..T`
/// across the concatenated buffer and must each be distinct.
#[derive(Debug, Clone, Copy)]
pub struct PackedSequenceJob<'a> {
    /// Concatenated unpadded token sequences, total length `T`.
    pub tokens: &'a [u32],
    /// Cumulative segment lengths `[0, T_0, T_0 + T_1, ..., T]`, length `S + 1`.
    pub cu_seqlens: &'a [u32],
    /// Row cross-entropy targets across the packed buffer.
    pub rows: RowTargets<'a>,
    /// Distinct positions in `0..T` whose final hidden state an outside loss reads.
    pub hidden_at: &'a [u32],
}

impl PackedSequenceJob<'_> {
    /// Validate segment boundaries, token vocabulary bounds, and distinct row/hidden positions.
    pub fn validate(&self, vocab: usize) -> Result<(), StepError> {
        if self.cu_seqlens.len() < 2 {
            return Err(StepError::Contract(
                "packed job needs at least one segment (cu_seqlens.len() >= 2)".into(),
            ));
        }
        if self.cu_seqlens[0] != 0 {
            return Err(StepError::Contract(format!(
                "packed job cu_seqlens[0] is {}, expected 0",
                self.cu_seqlens[0]
            )));
        }
        for (i, w) in self.cu_seqlens.windows(2).enumerate() {
            if w[1] <= w[0] {
                return Err(StepError::Contract(format!(
                    "packed job segment {i} is empty or non-increasing ({} -> {})",
                    w[0], w[1]
                )));
            }
        }
        let last = *self.cu_seqlens.last().unwrap() as usize;
        if last != self.tokens.len() {
            return Err(StepError::Contract(format!(
                "packed job cu_seqlens ends at {last}, but tokens has length {}",
                self.tokens.len()
            )));
        }
        SequenceJob {
            tokens: self.tokens,
            rows: self.rows,
            hidden_at: self.hidden_at,
        }
        .validate(vocab)
    }

    /// Number of packed segments `S`.
    pub fn num_segments(&self) -> usize {
        self.cu_seqlens.len().saturating_sub(1)
    }

    /// Length of the longest constituent segment.
    pub fn max_segment_len(&self) -> usize {
        self.cu_seqlens
            .windows(2)
            .map(|w| (w[1] - w[0]) as usize)
            .max()
            .unwrap_or(0)
    }
}

pub use crate::AdamWConfig;

impl crate::AdamWConfig {
    /// Validate the step-provider AdamW hyperparameters (`lr > 0`, `beta1`/`beta2` in `[0, 1)`,
    /// `eps > 0`, `grad_scale > 0`, all finite).
    pub fn validate(&self) -> Result<(), StepError> {
        let ok = self.lr.is_finite()
            && self.lr > 0.0
            && (0.0..1.0).contains(&self.beta1)
            && (0.0..1.0).contains(&self.beta2)
            && self.eps.is_finite()
            && self.eps > 0.0
            && self.grad_scale.is_finite()
            && self.grad_scale > 0.0;
        if ok {
            Ok(())
        } else {
            Err(StepError::Contract(format!(
                "AdamW hyperparameters out of range: {self:?}"
            )))
        }
    }
}

/// The gradient of a loss outside the model at the hidden states it read: called with the
/// positions and a row-major `[positions.len(), hidden]` block of final hidden states, it
/// returns a block of the same shape.
pub type HiddenGrad<'a> = dyn FnMut(&[u32], &[f32]) -> Result<Vec<f32>, StepError> + 'a;

/// How many sequences of one width a provider may run in one forward and backward
/// ([`StepProvider::accumulate_batch`]). Selected by the caller, never by the provider: anything
/// but [`RowBatch::Off`] sums a pass's weight gradients over all its rows at once, so its bits
/// are not the per-row path's (contract item 8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RowBatch {
    /// One sequence per pass: the per-row path, bit for bit. The default.
    #[default]
    Off,
    /// As many sequences of a width as the provider measures to fit, up to the width's count.
    Auto,
    /// At most this many per pass (2 or more); a provider that cannot fit them refuses.
    Rows(NonZeroUsize),
}

impl RowBatch {
    /// `off`, `auto`, or a row count of 2 or more. One row per pass is `off`, so `1` is
    /// refused rather than given a second spelling.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "off" => Ok(Self::Off),
            "auto" => Ok(Self::Auto),
            n => match n.parse::<usize>() {
                Ok(0 | 1) => Err(format!(
                    "row batch {n}: one sequence per pass is \"off\"; a count is 2 or more"
                )),
                Ok(n) => NonZeroUsize::new(n)
                    .map(Self::Rows)
                    .ok_or_else(|| format!("row batch {n} is not a count")),
                Err(_) => Err(format!(
                    "row batch {n:?} is not off, auto or a row count of 2 or more"
                )),
            },
        }
    }

    /// The spelling [`RowBatch::parse`] takes.
    pub fn as_string(self) -> String {
        match self {
            Self::Off => "off".to_owned(),
            Self::Auto => "auto".to_owned(),
            Self::Rows(n) => n.to_string(),
        }
    }
}

/// The checks every [`StepProvider::accumulate_batch`] makes before it runs anything: at least
/// one sequence, every sequence of the first one's width (no padding), and `rows * width` within
/// the `u32` flat position a pass's outside loss reads. Returns the width. Each sequence's own
/// checks ([`SequenceJob::validate`]) are the provider's, as for `accumulate`.
pub fn check_batch(jobs: &[SequenceJob<'_>]) -> Result<usize, StepError> {
    let Some(first) = jobs.first() else {
        return Err(StepError::Contract(
            "a pass needs at least one sequence".into(),
        ));
    };
    let width = first.tokens.len();
    if let Some((i, j)) = jobs
        .iter()
        .enumerate()
        .find(|(_, j)| j.tokens.len() != width)
    {
        return Err(StepError::Contract(format!(
            "sequence {i} of a pass has {} tokens and sequence 0 has {width}: a pass is one width, \
             unpadded",
            j.tokens.len()
        )));
    }
    let flat = (jobs.len() as u64).checked_mul(width as u64);
    if flat.is_none_or(|n| n > u64::from(u32::MAX)) {
        return Err(StepError::Contract(format!(
            "{} sequences of {width} tokens exceed the u32 flat positions of a pass",
            jobs.len()
        )));
    }
    Ok(width)
}

/// [`StepProvider::accumulate_batch`]'s default, for a provider that overrides it and still runs
/// some passes row by row: `jobs` ([`check_batch`]) one at a time through
/// [`StepProvider::accumulate`], the first under `mode` and the rest under [`BankMode::Add`],
/// with `external` called once per row that has outside positions, at that row's flat indices.
pub fn accumulate_rows<P: StepProvider + ?Sized>(
    provider: &mut P,
    jobs: &[SequenceJob<'_>],
    mode: BankMode,
    mut external: Option<&mut HiddenGrad<'_>>,
) -> Result<Vec<f64>, StepError> {
    let width = check_batch(jobs)?;
    let mut sums = Vec::with_capacity(jobs.len());
    for (r, job) in jobs.iter().enumerate() {
        let row_mode = if r == 0 { mode } else { BankMode::Add };
        let sum = if job.hidden_at.is_empty() {
            provider.accumulate(job, row_mode, None)?
        } else {
            let outside = external.as_deref_mut().ok_or_else(|| {
                StepError::Contract(
                    "hidden positions were requested without a gradient callback".into(),
                )
            })?;
            // In range: `check_batch` bounds rows * width by u32.
            let base = (r * width) as u32;
            let mut row = |pos: &[u32], hidden: &[f32]| {
                let flat: Vec<u32> = pos.iter().map(|&p| base + p).collect();
                outside(&flat, hidden)
            };
            provider.accumulate(job, row_mode, Some(&mut row))?
        };
        sums.push(sum);
    }
    Ok(sums)
}

/// The checks of a [`StepProvider::batch_rows`] question: a width and a count of at least 1.
pub fn check_batch_request(width: usize, want: usize) -> Result<(), StepError> {
    if width == 0 || want == 0 {
        return Err(StepError::Contract(format!(
            "a pass of {want} sequences of {width} tokens: both are at least 1"
        )));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
/// Enumeration `StepError`.
pub enum StepError {
    /// The caller asked for something the contract above does not allow.
    Contract(String),
    /// The provider cannot do this at all (for example a per-entry learning rate).
    Unsupported(String),
    /// The provider's backend failed.
    Backend(String),
    /// `Io` variant (io).
    Io(String),
}

impl fmt::Display for StepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Contract(m) => write!(f, "refused: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported: {m}"),
            Self::Backend(m) => write!(f, "backend: {m}"),
            Self::Io(m) => write!(f, "io: {m}"),
        }
    }
}

impl std::error::Error for StepError {}

/// A model a training loop can drive one sequence at a time. See the module docs for the
/// contract every method is held to.
pub trait StepProvider {
    /// Every parameter-table entry, in the provider's fixed order, frozen ones included
    /// ([`ParamSpec::trainable`]). The `lr_scale` and `weight_decay` vectors, the gradient bank
    /// and [`StepProvider::read_parameters`] are indexed by the TRAINABLE subsequence of this
    /// order. A provider whose entries are all trainable sees no difference.
    fn parameters(&self) -> &[ParamSpec];

    /// Width of the hidden state [`HiddenGrad`] blocks carry.
    fn hidden_size(&self) -> usize;

    /// Vocabulary size: tokens and row targets are below it.
    fn vocab_size(&self) -> usize;

    /// Forward and backward one sequence into the bank. Returns the unscaled sum of the row
    /// cross-entropies (0.0 for no rows). `external` is called once, with `job.hidden_at`,
    /// when that is non-empty, and must be `Some` then.
    fn accumulate(
        &mut self,
        job: &SequenceJob<'_>,
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<f64, StepError>;

    /// Forward-only scoring of one sequence without running backward or touching the gradient
    /// bank. Returns the unscaled sum of the row cross-entropies (`0.0` for no rows).
    ///
    /// When `adapters` is [`AdapterMode::Disabled`], a LoRA provider bypasses its trainable
    /// adapters and scores with the resident frozen base weights alone (zero duplicate base
    /// storage). Providers that do not support adapter-toggleable forward scoring fail closed
    /// with [`StepError::Unsupported`].
    fn score_forward(
        &mut self,
        _job: &SequenceJob<'_>,
        _adapters: AdapterMode,
    ) -> Result<f64, StepError> {
        Err(StepError::Unsupported(
            "this provider does not support adapter-toggleable forward-only scoring".into(),
        ))
    }

    /// Forward-only scoring of one sequence that also extracts the final hidden states
    /// (after the final norm) at `job.hidden_at` without running backward or touching
    /// the gradient bank.
    ///
    /// Returns [`ForwardScore`] containing the unscaled row cross-entropy sum (`0.0` for
    /// no rows) and the row-major `f32` hidden vectors at `job.hidden_at` (empty when
    /// `job.hidden_at` is empty). Providers that do not support forward-only hidden
    /// extraction fail closed with [`StepError::Unsupported`].
    fn score_forward_hidden(
        &mut self,
        _job: &SequenceJob<'_>,
        _adapters: AdapterMode,
    ) -> Result<ForwardScore, StepError> {
        Err(StepError::Unsupported(
            "this provider does not support forward-only hidden-state scoring".into(),
        ))
    }

    /// Like [`StepProvider::accumulate`], but accepts explicit signed row scales (positive or
    /// negative finite normal `f32`, or `0.0` for value-only) so alignment objectives such as
    /// DPO can accumulate positive chosen and negative rejected gradients without changing
    /// default non-negative SFT validation.
    ///
    /// Providers that do not support signed row scales fail closed with
    /// [`StepError::Unsupported`].
    fn accumulate_signed(
        &mut self,
        _job: &SequenceJob<'_>,
        _mode: BankMode,
        _external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<f64, StepError> {
        Err(StepError::Unsupported(
            "this provider does not support signed row scales".into(),
        ))
    }

    /// Whether [`Self::accumulate_preference_pair`] and [`Self::finish_preference_step`]
    /// are supported on this provider.
    fn supports_device_dpo(&self) -> bool {
        false
    }

    /// Queue one DPO preference pair on device — reference log-probs (or cached
    /// reuse), policy log-probs, native `softplus` / `sigmoid` DPO loss & weight,
    /// and sequential single-sequence chosen and rejected backward passes into
    /// the gradient bank — without synchronizing or reading back to the host.
    ///
    /// Call [`Self::finish_preference_step`] once after all pairs in the
    /// accumulation window have been queued to synchronize and retrieve per-pair
    /// [`PreferencePairReport`] metrics.
    fn accumulate_preference_pair(
        &mut self,
        _pair: &PreferencePairJob<'_>,
        _mode: BankMode,
    ) -> Result<(), StepError> {
        Err(StepError::Unsupported(
            "this provider does not support on-device preference-pair accumulation".into(),
        ))
    }

    /// Synchronize once at the end of a preference-pair accumulation window and
    /// drain the per-pair [`PreferencePairReport`] values queued by
    /// [`Self::accumulate_preference_pair`].
    fn finish_preference_step(&mut self) -> Result<Vec<PreferencePairReport>, StepError> {
        Err(StepError::Unsupported(
            "this provider does not support on-device preference-pair accumulation".into(),
        ))
    }

    /// Whether [`Self::accumulate_packed`] is supported on this provider.
    fn supports_packed(&self) -> bool {
        false
    }

    /// Forward and backward a packed multi-sequence batch on a single tape with exact
    /// segment isolation at every boundary in `job.cu_seqlens`. Returns the unscaled sum
    /// of the row cross-entropies across all packed segments.
    fn accumulate_packed(
        &mut self,
        _job: &PackedSequenceJob<'_>,
        _mode: BankMode,
        _external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<f64, StepError> {
        Err(StepError::Unsupported(
            "this provider does not support packed multi-sequence execution".into(),
        ))
    }

    /// The most sequences of `width` tokens this provider runs in one pass of
    /// [`StepProvider::accumulate_batch`], between 1 and `want`. The default is 1: every
    /// sequence is its own pass, and a loop told 1 for every width runs the per-row path
    /// (contract item 8). A provider answering more does so only under a [`RowBatch`] its caller
    /// selected, and measures what it answers (a device provider by a dry run under its budget).
    fn batch_rows(&mut self, width: usize, want: usize) -> Result<usize, StepError> {
        check_batch_request(width, want)?;
        Ok(1)
    }

    /// Forward and backward `jobs` (one width, [`check_batch`]) into the bank as one pass, the
    /// bank under `mode` for the pass. Returns each sequence's unscaled row cross-entropy sum, in
    /// `jobs` order. `external` is called with the pass's outside-loss positions as flat indices
    /// `row * width + position`, rows ascending and each row's positions in its job's order, and
    /// a row-major block of their hidden states; it returns the block's gradient. It must be
    /// `Some` when any job has `hidden_at`.
    ///
    /// The default runs the jobs one at a time through [`StepProvider::accumulate`], the first
    /// under `mode` and the rest under [`BankMode::Add`], each its own pass: exactly the per-row
    /// path, with `external` called once per row that has outside positions.
    fn accumulate_batch(
        &mut self,
        jobs: &[SequenceJob<'_>],
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<Vec<f64>, StepError> {
        accumulate_rows(self, jobs, mode, external)
    }

    /// Sum of squares of every gradient in the bank.
    fn grad_sq_norm(&mut self) -> Result<f64, StepError>;

    /// Whether `adamw_step` honours an `lr_scale` other than 1.0.
    fn supports_lr_scale(&self) -> bool;

    /// One AdamW update of every parameter from the bank; `step` is the 1-based count it makes.
    ///
    /// `hyper.grad_scale` never reaches the bank where a reader can see it: see the module
    /// docs' item 5.
    ///
    /// Every provider entry is stepped, with this one model-wide count. That is torch's
    /// per-parameter AdamW only while every entry has a gradient on every step. A transformer
    /// tower does: each entry is on the forward path of every sequence. The span head does not,
    /// so it is a host entry (`ojas_train::adamw::adamw_entry_step`). A provider whose
    /// model can leave an entry without a gradient breaks this contract.
    fn adamw_step(
        &mut self,
        hyper: &crate::AdamWConfig,
        step: u64,
        lr_scale: &[f64],
        weight_decay: &[f64],
    ) -> Result<(), StepError>;

    /// Optimizer steps taken so far (torch's `state["step"]`).
    fn step_count(&self) -> u64;

    /// Every trainable parameter's current value, f32, row-major in its [`ParamSpec::shape`], in
    /// [`StepProvider::parameters`] order (frozen entries skipped).
    fn read_parameters(&mut self) -> Result<Vec<Vec<f32>>, StepError>;

    /// A short description of what runs (backend, kernels, operand precision), for the ledger.
    fn describe(&self) -> String;

    /// Write the parameters, both moments and the step count under `dir` (which exists and
    /// is empty); returns the files written. Enough for [`StepProvider::load_state`] to resume
    /// the exact trajectory.
    fn save_state(&mut self, dir: &Path) -> Result<Vec<PathBuf>, StepError>;

    /// Restore what [`StepProvider::save_state`] wrote.
    fn load_state(&mut self, dir: &Path) -> Result<(), StepError>;

    /// [`StepProvider::save_state`] with the loop's checkpoint context. The loop calls this
    /// form; a provider that does not need the context keeps the default.
    fn save_state_with(
        &mut self,
        dir: &Path,
        _context: &CheckpointContext,
    ) -> Result<Vec<PathBuf>, StepError> {
        self.save_state(dir)
    }

    /// [`StepProvider::save_state_with`], returning each written file paired with an optional
    /// precomputed lowercase-hex SHA-256 digest of its on-disk bytes. The loop calls this form
    /// and skips re-reading any file whose digest is supplied; providers that do not compute
    /// digests while writing keep the default.
    fn save_state_with_digests(
        &mut self,
        dir: &Path,
        context: &CheckpointContext,
    ) -> Result<Vec<(PathBuf, Option<String>)>, StepError> {
        Ok(self
            .save_state_with(dir, context)?
            .into_iter()
            .map(|p| (p, None))
            .collect())
    }

    /// [`StepProvider::load_state`] with the loop's checkpoint context: the one the resumed
    /// checkpoint was written under, also when the loop resumes it at the start of the next
    /// epoch. The loop calls this form.
    fn load_state_with(
        &mut self,
        dir: &Path,
        _context: &CheckpointContext,
    ) -> Result<(), StepError> {
        self.load_state(dir)
    }

    /// Whether the provider has entered a poisoned state after a mid-update or deferred device
    /// failure. Providers that do not track internal poisoning keep the default `false`.
    fn is_poisoned(&self) -> bool {
        false
    }

    /// The first error message that poisoned this provider, if [`StepProvider::is_poisoned`].
    fn poison_reason(&self) -> Option<&str> {
        None
    }
}

impl<P: StepProvider + ?Sized> StepProvider for &mut P {
    fn parameters(&self) -> &[ParamSpec] {
        (**self).parameters()
    }

    fn hidden_size(&self) -> usize {
        (**self).hidden_size()
    }

    fn vocab_size(&self) -> usize {
        (**self).vocab_size()
    }

    fn accumulate(
        &mut self,
        job: &SequenceJob<'_>,
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<f64, StepError> {
        (**self).accumulate(job, mode, external)
    }

    fn score_forward(
        &mut self,
        job: &SequenceJob<'_>,
        adapters: AdapterMode,
    ) -> Result<f64, StepError> {
        (**self).score_forward(job, adapters)
    }

    fn score_forward_hidden(
        &mut self,
        job: &SequenceJob<'_>,
        adapters: AdapterMode,
    ) -> Result<ForwardScore, StepError> {
        (**self).score_forward_hidden(job, adapters)
    }

    fn supports_device_dpo(&self) -> bool {
        (**self).supports_device_dpo()
    }

    fn accumulate_preference_pair(
        &mut self,
        pair: &PreferencePairJob<'_>,
        mode: BankMode,
    ) -> Result<(), StepError> {
        (**self).accumulate_preference_pair(pair, mode)
    }

    fn finish_preference_step(&mut self) -> Result<Vec<PreferencePairReport>, StepError> {
        (**self).finish_preference_step()
    }

    fn accumulate_signed(
        &mut self,
        job: &SequenceJob<'_>,
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<f64, StepError> {
        (**self).accumulate_signed(job, mode, external)
    }

    fn supports_packed(&self) -> bool {
        (**self).supports_packed()
    }

    fn accumulate_packed(
        &mut self,
        job: &PackedSequenceJob<'_>,
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<f64, StepError> {
        (**self).accumulate_packed(job, mode, external)
    }

    fn batch_rows(&mut self, width: usize, want: usize) -> Result<usize, StepError> {
        (**self).batch_rows(width, want)
    }

    fn accumulate_batch(
        &mut self,
        jobs: &[SequenceJob<'_>],
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<Vec<f64>, StepError> {
        (**self).accumulate_batch(jobs, mode, external)
    }

    fn grad_sq_norm(&mut self) -> Result<f64, StepError> {
        (**self).grad_sq_norm()
    }

    fn supports_lr_scale(&self) -> bool {
        (**self).supports_lr_scale()
    }

    fn adamw_step(
        &mut self,
        hyper: &crate::AdamWConfig,
        step: u64,
        lr_scale: &[f64],
        weight_decay: &[f64],
    ) -> Result<(), StepError> {
        (**self).adamw_step(hyper, step, lr_scale, weight_decay)
    }

    fn step_count(&self) -> u64 {
        (**self).step_count()
    }

    fn read_parameters(&mut self) -> Result<Vec<Vec<f32>>, StepError> {
        (**self).read_parameters()
    }

    fn describe(&self) -> String {
        (**self).describe()
    }

    fn save_state(&mut self, dir: &Path) -> Result<Vec<PathBuf>, StepError> {
        (**self).save_state(dir)
    }

    fn load_state(&mut self, dir: &Path) -> Result<(), StepError> {
        (**self).load_state(dir)
    }

    fn save_state_with(
        &mut self,
        dir: &Path,
        context: &CheckpointContext,
    ) -> Result<Vec<PathBuf>, StepError> {
        (**self).save_state_with(dir, context)
    }

    fn save_state_with_digests(
        &mut self,
        dir: &Path,
        context: &CheckpointContext,
    ) -> Result<Vec<(PathBuf, Option<String>)>, StepError> {
        (**self).save_state_with_digests(dir, context)
    }

    fn load_state_with(
        &mut self,
        dir: &Path,
        context: &CheckpointContext,
    ) -> Result<(), StepError> {
        (**self).load_state_with(dir, context)
    }

    fn is_poisoned(&self) -> bool {
        (**self).is_poisoned()
    }

    fn poison_reason(&self) -> Option<&str> {
        (**self).poison_reason()
    }
}

/// A model a training loop can drive with an arbitrary batch payload `B`.
///
/// Unlike [`StepProvider`], this contract imposes no language-model abstractions
/// (`SequenceJob`, `vocab_size`, `hidden_size`, or `HiddenGrad`) on vision,
/// regression, or other custom architectures. Existing [`StepProvider`]
/// implementations interoperate via [`SequenceProviderAdapter`].
pub trait BatchStepProvider<B: ?Sized> {
    /// Every parameter-table entry, in the provider's fixed order, frozen ones
    /// included ([`ParamSpec::trainable`]).
    fn parameters(&self) -> &[ParamSpec];

    /// Forward and backward one batch into the gradient bank. Returns the
    /// micro-batch's scalar loss.
    fn accumulate(&mut self, batch: &B, mode: BankMode) -> Result<f64, StepError>;

    /// Sum of squares of every gradient in the bank (f64).
    fn grad_sq_norm(&mut self) -> Result<f64, StepError>;

    /// Whether [`BatchStepProvider::adamw_step`] honours an `lr_scale` other
    /// than `1.0`. Defaults to `false`.
    fn supports_lr_scale(&self) -> bool {
        false
    }

    /// One AdamW update of every trainable parameter from the bank; `step` is
    /// the 1-based count it makes.
    fn adamw_step(
        &mut self,
        hyper: &AdamWConfig,
        step: u64,
        lr_scale: &[f64],
        weight_decay: &[f64],
    ) -> Result<(), StepError>;

    /// Optimizer steps taken so far.
    fn step_count(&self) -> u64;

    /// Every trainable parameter's current value, f32, row-major in its
    /// [`ParamSpec::shape`], in [`BatchStepProvider::parameters`] order
    /// (frozen entries skipped).
    fn read_parameters(&mut self) -> Result<Vec<Vec<f32>>, StepError>;

    /// Short description of the model and backend for the ledger.
    fn describe(&self) -> String {
        "custom model".to_owned()
    }

    /// Write parameters, moments, and step count under `dir`.
    fn save_state(&mut self, _dir: &Path) -> Result<Vec<PathBuf>, StepError> {
        Err(StepError::Unsupported(
            "this provider does not implement standalone save_state".into(),
        ))
    }

    /// Restore what [`BatchStepProvider::save_state`] wrote.
    fn load_state(&mut self, _dir: &Path) -> Result<(), StepError> {
        Err(StepError::Unsupported(
            "this provider does not implement standalone load_state".into(),
        ))
    }

    /// [`BatchStepProvider::save_state`] with the loop's [`CheckpointContext`].
    fn save_state_with(
        &mut self,
        dir: &Path,
        _context: &CheckpointContext,
    ) -> Result<Vec<PathBuf>, StepError> {
        self.save_state(dir)
    }

    /// [`BatchStepProvider::save_state_with`], returning each written file paired with an optional
    /// precomputed lowercase-hex SHA-256 digest of its on-disk bytes.
    fn save_state_with_digests(
        &mut self,
        dir: &Path,
        context: &CheckpointContext,
    ) -> Result<Vec<(PathBuf, Option<String>)>, StepError> {
        Ok(self
            .save_state_with(dir, context)?
            .into_iter()
            .map(|p| (p, None))
            .collect())
    }

    /// [`BatchStepProvider::load_state`] with the loop's [`CheckpointContext`].
    fn load_state_with(
        &mut self,
        dir: &Path,
        _context: &CheckpointContext,
    ) -> Result<(), StepError> {
        self.load_state(dir)
    }
}

/// Compatibility adapter exposing any [`StepProvider`] as a
/// [`BatchStepProvider`] over [`SequenceJob`] batches (with no external hidden
/// callback).
pub struct SequenceProviderAdapter<P>(pub P);

impl<P> SequenceProviderAdapter<P> {
    /// Consume the adapter and return the wrapped [`StepProvider`].
    pub fn into_inner(self) -> P {
        self.0
    }

    /// Shared reference to the wrapped [`StepProvider`].
    pub fn inner(&self) -> &P {
        &self.0
    }

    /// Mutable reference to the wrapped [`StepProvider`].
    pub fn inner_mut(&mut self) -> &mut P {
        &mut self.0
    }
}

impl<P: StepProvider> BatchStepProvider<SequenceJob<'_>> for SequenceProviderAdapter<P> {
    fn parameters(&self) -> &[ParamSpec] {
        self.0.parameters()
    }

    fn accumulate(&mut self, batch: &SequenceJob<'_>, mode: BankMode) -> Result<f64, StepError> {
        self.0.accumulate(batch, mode, None)
    }

    fn grad_sq_norm(&mut self) -> Result<f64, StepError> {
        self.0.grad_sq_norm()
    }

    fn supports_lr_scale(&self) -> bool {
        self.0.supports_lr_scale()
    }

    fn adamw_step(
        &mut self,
        hyper: &AdamWConfig,
        step: u64,
        lr_scale: &[f64],
        weight_decay: &[f64],
    ) -> Result<(), StepError> {
        self.0.adamw_step(hyper, step, lr_scale, weight_decay)
    }

    fn step_count(&self) -> u64 {
        self.0.step_count()
    }

    fn read_parameters(&mut self) -> Result<Vec<Vec<f32>>, StepError> {
        self.0.read_parameters()
    }

    fn describe(&self) -> String {
        self.0.describe()
    }

    fn save_state(&mut self, dir: &Path) -> Result<Vec<PathBuf>, StepError> {
        self.0.save_state(dir)
    }

    fn load_state(&mut self, dir: &Path) -> Result<(), StepError> {
        self.0.load_state(dir)
    }

    fn save_state_with(
        &mut self,
        dir: &Path,
        context: &CheckpointContext,
    ) -> Result<Vec<PathBuf>, StepError> {
        self.0.save_state_with(dir, context)
    }

    fn load_state_with(
        &mut self,
        dir: &Path,
        context: &CheckpointContext,
    ) -> Result<(), StepError> {
        self.0.load_state_with(dir, context)
    }
}

/// `lr_scale` and `weight_decay` fit `n` entries and hold finite values in range. A shared
/// check so every provider refuses the same malformed vectors with the same words.
pub fn check_per_entry(n: usize, lr_scale: &[f64], weight_decay: &[f64]) -> Result<(), StepError> {
    if lr_scale.len() != n || weight_decay.len() != n {
        return Err(StepError::Contract(format!(
            "{} lr scales and {} weight decays for {n} parameters",
            lr_scale.len(),
            weight_decay.len()
        )));
    }
    if let Some((i, s)) = lr_scale
        .iter()
        .enumerate()
        .find(|(_, s)| !(s.is_finite() && **s > 0.0))
    {
        return Err(StepError::Contract(format!(
            "entry {i}: lr scale {s} must be finite and > 0"
        )));
    }
    if let Some((i, w)) = weight_decay
        .iter()
        .enumerate()
        .find(|(_, w)| !(w.is_finite() && **w >= 0.0))
    {
        return Err(StepError::Contract(format!(
            "entry {i}: weight decay {w} must be finite and >= 0"
        )));
    }
    Ok(())
}

/// The refusal a provider without per-entry learning rates makes (contract item 6).
pub fn refuse_lr_scale(lr_scale: &[f64], who: &str) -> Result<(), StepError> {
    match lr_scale.iter().enumerate().find(|(_, s)| **s != 1.0) {
        None => Ok(()),
        Some((i, s)) => Err(StepError::Unsupported(format!(
            "{who} has no per-entry learning rate, and entry {i} asks for {s}x. Folding it into one \
             rate or running two updates would change the optimizer under test, so it is refused"
        ))),
    }
}

/// Muon decoupled weight decay. Nanolab `weight_decay` default, 2-D only.
pub const MUON_WEIGHT_DECAY: f64 = 0.1;

/// AdamW weight decay on embeddings and vectors in the Muon hybrid.
pub const ADAM_HYBRID_WEIGHT_DECAY: f64 = 0.0;

/// Nanolab `muon_momentum` default used by this hybrid step.
pub const MUON_MOMENTUM: f64 = 0.99;

/// Which optimizer owns a parameter in the Muon+AdamW hybrid split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptimGroup {
    /// Hidden matrix. Muon NS5, weight decay [`MUON_WEIGHT_DECAY`].
    MuonMatrix,
    /// Token embedding or tied head. AdamW, weight decay 0.
    AdamEmbedding,
    /// Bias, norm scale, or any other vector. AdamW, weight decay 0.
    AdamVector,
}

/// `embedding` wins over rank: an embedding matrix does not go to Muon.
pub fn optim_group(ndim: usize, embedding: bool) -> OptimGroup {
    if embedding {
        OptimGroup::AdamEmbedding
    } else if ndim >= 2 {
        OptimGroup::MuonMatrix
    } else {
        OptimGroup::AdamVector
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `fn` names declared directly inside the block that opens with `header` (the four-space
    /// indented items, up to the block's closing `}` at column 0).
    fn method_names(src: &str, header: &str) -> std::collections::BTreeSet<String> {
        let start = src
            .find(header)
            .unwrap_or_else(|| panic!("{header:?} is not in step.rs"));
        src[start..]
            .lines()
            .skip(1)
            .take_while(|l| *l != "}")
            .filter_map(|l| l.strip_prefix("    fn "))
            .map(|rest| rest.split(['(', '<']).next().unwrap_or(rest).to_owned())
            .collect()
    }

    /// A method the `&mut P` impl does not forward falls back to the trait default, which for
    /// every optional capability is a refusal or `false`: a provider passed by reference would
    /// silently lose it (device DPO did, when the forwarding impl predated it).
    #[test]
    fn the_mut_ref_impl_forwards_every_provider_method() {
        let src = include_str!("step.rs");
        let declared = method_names(src, "pub trait StepProvider {");
        let forwarded = method_names(
            src,
            "impl<P: StepProvider + ?Sized> StepProvider for &mut P {",
        );
        assert!(declared.len() > 20, "{declared:?}");
        assert_eq!(declared, forwarded);
    }

    fn job<'a>(
        tokens: &'a [u32],
        pos: &'a [u32],
        tgt: &'a [u32],
        hidden: &'a [u32],
    ) -> SequenceJob<'a> {
        SequenceJob {
            tokens,
            rows: RowTargets {
                positions: pos,
                targets: tgt,
                scale: 0.5,
            },
            hidden_at: hidden,
        }
    }

    #[test]
    fn a_job_is_checked_before_anything_runs() {
        let toks = [1u32, 2, 3];
        assert!(job(&toks, &[1], &[3], &[0, 2]).validate(8).is_ok());
        assert!(
            job(&[], &[], &[], &[]).validate(8).is_err(),
            "empty sequence"
        );
        assert!(
            job(&toks, &[3], &[3], &[]).validate(8).is_err(),
            "row past the end"
        );
        assert!(
            job(&toks, &[1], &[9], &[]).validate(8).is_err(),
            "target past the vocabulary"
        );
        assert!(
            job(&toks, &[1, 2], &[3], &[]).validate(8).is_err(),
            "lengths differ"
        );
        assert!(
            job(&toks, &[], &[], &[2, 2]).validate(8).is_err(),
            "a repeated hidden position"
        );
        assert!(
            job(&toks, &[], &[], &[3]).validate(8).is_err(),
            "hidden past the end"
        );
        assert!(
            job(&[1, 9], &[], &[], &[]).validate(8).is_err(),
            "token past the vocabulary"
        );
        assert!(
            job(&toks, &[1, 1], &[3, 4], &[]).validate(8).is_err(),
            "a repeated row position"
        );
        let mut zero = job(&toks, &[1], &[3], &[]);
        zero.rows.scale = 0.0;
        assert!(zero.validate(8).is_ok(), "scale 0 with rows is value-only");
        let mut zero_dup = job(&toks, &[1, 1], &[3, 4], &[]);
        zero_dup.rows.scale = 0.0;
        assert!(
            zero_dup.validate(8).is_err(),
            "a repeated row position is refused at scale 0 too"
        );
        let mut nan = job(&toks, &[1], &[3], &[]);
        nan.rows.scale = f32::NAN;
        assert!(nan.validate(8).is_err());
        assert!(nan.validate_signed(8).is_err());

        let mut neg = job(&toks, &[1], &[3], &[]);
        neg.rows.scale = -0.25;
        assert!(
            neg.validate(8).is_err(),
            "default SFT validate must refuse negative scale"
        );
        assert!(
            neg.validate_signed(8).is_ok(),
            "validate_signed accepts finite negative scale"
        );
        let mut neg_inf = job(&toks, &[1], &[3], &[]);
        neg_inf.rows.scale = f32::NEG_INFINITY;
        assert!(neg_inf.validate_signed(8).is_err());
    }

    #[test]
    fn score_forward_and_accumulate_signed_default_to_unsupported() {
        let toks = [1u32, 2, 3];
        let j = job(&toks, &[1], &[2], &[]);
        let mut p = Calls::default();
        assert!(matches!(
            p.score_forward(&j, AdapterMode::Enabled),
            Err(StepError::Unsupported(_))
        ));
        assert!(matches!(
            p.score_forward(&j, AdapterMode::Disabled),
            Err(StepError::Unsupported(_))
        ));
        assert!(matches!(
            p.score_forward_hidden(&j, AdapterMode::Enabled),
            Err(StepError::Unsupported(_))
        ));
        assert!(matches!(
            p.score_forward_hidden(&j, AdapterMode::Disabled),
            Err(StepError::Unsupported(_))
        ));
        assert!(matches!(
            p.accumulate_signed(&j, BankMode::Overwrite, None),
            Err(StepError::Unsupported(_))
        ));
    }

    #[test]
    fn a_row_batch_is_off_auto_or_two_rows_and_more() {
        assert_eq!(RowBatch::default(), RowBatch::Off);
        assert_eq!(RowBatch::parse("off"), Ok(RowBatch::Off));
        assert_eq!(RowBatch::parse("auto"), Ok(RowBatch::Auto));
        let four = RowBatch::parse("4").unwrap();
        assert_eq!(four, RowBatch::Rows(NonZeroUsize::new(4).unwrap()));
        for (spelling, rb) in [
            ("off", RowBatch::Off),
            ("auto", RowBatch::Auto),
            ("4", four),
        ] {
            assert_eq!(rb.as_string(), spelling);
        }
        for bad in ["0", "1", "-2", "two", "", "auto "] {
            assert!(RowBatch::parse(bad).is_err(), "{bad:?} is refused");
        }
    }

    #[test]
    fn a_pass_is_one_width_and_not_empty() {
        let (a, b, c) = ([1u32, 2, 3], [4u32, 5, 6], [7u32, 8]);
        let jobs = [job(&a, &[1], &[3], &[]), job(&b, &[], &[], &[0])];
        assert_eq!(check_batch(&jobs), Ok(3));
        assert!(check_batch(&[]).is_err(), "no sequence");
        let mixed = [job(&a, &[], &[], &[]), job(&c, &[], &[], &[])];
        assert!(check_batch(&mixed).is_err(), "two widths in one pass");
        assert!(check_batch_request(3, 2).is_ok());
        assert!(check_batch_request(0, 2).is_err());
        assert!(check_batch_request(3, 0).is_err());
    }

    /// Records every call, so the default `accumulate_batch` can be compared with the per-row
    /// calls it stands for.
    #[derive(Default)]
    struct Calls {
        log: Vec<(Vec<u32>, BankMode, Vec<u32>)>,
        outside: Vec<Vec<u32>>,
    }

    impl StepProvider for Calls {
        fn parameters(&self) -> &[ParamSpec] {
            &[]
        }
        fn hidden_size(&self) -> usize {
            1
        }
        fn vocab_size(&self) -> usize {
            16
        }
        fn accumulate(
            &mut self,
            job: &SequenceJob<'_>,
            mode: BankMode,
            external: Option<&mut HiddenGrad<'_>>,
        ) -> Result<f64, StepError> {
            let mut seen = Vec::new();
            if !job.hidden_at.is_empty() {
                let cb = external.ok_or_else(|| StepError::Contract("no callback".into()))?;
                let hidden: Vec<f32> = job.hidden_at.iter().map(|&p| p as f32).collect();
                let back = cb(job.hidden_at, &hidden)?;
                seen = back.iter().map(|&x| x as u32).collect();
            }
            self.log.push((job.tokens.to_vec(), mode, seen));
            Ok(job.tokens[0] as f64)
        }
        fn grad_sq_norm(&mut self) -> Result<f64, StepError> {
            Ok(0.0)
        }
        fn supports_lr_scale(&self) -> bool {
            false
        }
        fn adamw_step(
            &mut self,
            _: &crate::AdamWConfig,
            _: u64,
            _: &[f64],
            _: &[f64],
        ) -> Result<(), StepError> {
            Ok(())
        }
        fn step_count(&self) -> u64 {
            0
        }
        fn read_parameters(&mut self) -> Result<Vec<Vec<f32>>, StepError> {
            Ok(Vec::new())
        }
        fn describe(&self) -> String {
            "calls".into()
        }
        fn save_state(&mut self, _: &Path) -> Result<Vec<PathBuf>, StepError> {
            Ok(Vec::new())
        }
        fn load_state(&mut self, _: &Path) -> Result<(), StepError> {
            Ok(())
        }
    }

    #[test]
    fn the_default_pass_is_the_per_row_calls_in_order() {
        let (a, b, c) = ([1u32, 2, 3], [4u32, 5, 6], [7u32, 8, 9]);
        let jobs = [
            job(&a, &[], &[], &[2]),
            job(&b, &[], &[], &[]),
            job(&c, &[], &[], &[0, 1]),
        ];
        let mut p = Calls::default();
        assert_eq!(
            p.batch_rows(3, 3),
            Ok(1),
            "the default runs one row per pass"
        );
        assert!(p.batch_rows(0, 3).is_err());
        let mut outside_calls: Vec<Vec<u32>> = Vec::new();
        let mut cb = |flat: &[u32], hidden: &[f32]| -> Result<Vec<f32>, StepError> {
            outside_calls.push(flat.to_vec());
            // Hand back the flat index, to show which one the row's callback saw.
            assert_eq!(flat.len(), hidden.len());
            Ok(flat.iter().map(|&f| f as f32).collect())
        };
        let sums = p
            .accumulate_batch(&jobs, BankMode::Overwrite, Some(&mut cb))
            .unwrap();
        p.outside = outside_calls;
        assert_eq!(sums, vec![1.0, 4.0, 7.0]);
        let modes: Vec<BankMode> = p.log.iter().map(|(_, m, _)| *m).collect();
        assert_eq!(
            modes,
            vec![BankMode::Overwrite, BankMode::Add, BankMode::Add],
            "the first row under the pass's mode, the rest added"
        );
        assert_eq!(p.log[0].0, a.to_vec());
        assert_eq!(p.log[2].0, c.to_vec());
        // Row 0's position 2 is flat 2; row 2's positions 0 and 1 are flat 6 and 7.
        assert_eq!(p.outside, vec![vec![2], vec![6, 7]]);
        assert_eq!(p.log[2].2, vec![6, 7]);

        let mut q = Calls::default();
        assert!(
            q.accumulate_batch(&jobs, BankMode::Add, None).is_err(),
            "outside positions without a callback are refused"
        );
        let mixed = [job(&a, &[], &[], &[]), job(&[1, 2], &[], &[], &[])];
        let mut m = Calls::default();
        assert!(m.accumulate_batch(&mixed, BankMode::Add, None).is_err());
        assert!(m.log.is_empty(), "nothing ran before the width check");
    }

    #[test]
    fn per_entry_vectors_are_checked_and_an_unsupported_scale_is_refused() {
        assert!(check_per_entry(2, &[1.0, 0.1], &[0.01, 0.01]).is_ok());
        assert!(check_per_entry(2, &[1.0], &[0.01, 0.01]).is_err());
        assert!(check_per_entry(1, &[0.0], &[0.01]).is_err());
        assert!(check_per_entry(1, &[1.0], &[-0.01]).is_err());
        assert!(refuse_lr_scale(&[1.0, 1.0], "x").is_ok());
        assert!(matches!(
            refuse_lr_scale(&[1.0, 0.1], "x"),
            Err(StepError::Unsupported(_))
        ));
    }
}
