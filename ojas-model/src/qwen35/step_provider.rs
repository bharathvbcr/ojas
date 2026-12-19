//! The Qwen3.5 Tape tower as a training loop's [`StepProvider`].
//!
//! [`TapeStepProvider`] owns everything one LoRA (or, to compare against the
//! tessl provider, full) fine-tune step touches: the backend, the frozen base
//! placed through [`place_hf_pinned`] (so its sha256 is checked against the
//! run's [`BaseIdentity`]), the trainable leaves with their AdamW moments, the
//! f32 gradient [`AdapterBank`], the step count and the RoPE tables uploaded
//! once at the run's widest bucket (each forward narrows them to its own
//! sequence, [`crate::qwen35::forward_hidden_lora`]).
//!
//! # One sequence per call
//!
//! [`StepProvider::accumulate`] runs one sequence on its own tape: bind the
//! base frozen, the adapters as tape leaves, run the tower to the final norm,
//! gather rows, back-propagate into the trainable leaves, and drop the tape.
//! Each leaf's gradient goes to the bank under the loop's [`BankMode`], so a
//! step's device peak is its widest sequence's, never the batch's. The
//! returned value is the unscaled sum of the row cross-entropies (the fused
//! cross-entropy's mean times the row count).
//!
//! # Several sequences per pass (opt-in)
//!
//! Under a [`RowBatch`] other than `Off` ([`TapeStepProvider::set_row_batch`]),
//! [`StepProvider::accumulate_batch`] runs sequences of one width as the rows of one
//! `[rows, t]` forward and one backward: each row keeps its own cross-entropy (and so its own
//! value, seeded with its own scale), the outside loss reads every row's positions in one
//! gather and one callback (flat indices `row * t + position`), and each leaf's gradient is
//! summed over all `rows * t` positions by the backend in one fixed order, then folded into the
//! bank once. That sum is not the per-row path's sequence of bank additions, so the bits differ
//! from it (to rounding); runs of one choice repeat bit for bit. How many rows a pass holds is
//! measured, not assumed: [`StepProvider::batch_rows`] dry-runs passes under the last passing
//! pre-flight's cap and keeps the largest that fit (`Auto`) or refuses a count that does not
//! (`Rows(n)`); [`TapeStepProvider::row_fits`] lists every dry run. One sequence, and every
//! sequence under `Off`, is the per-row path unchanged.
//!
//! Rows alone with one sequence: the mean cross-entropy seeded with
//! `scale * rows` ([`ojas_autograd::Tape::backward_seeded`]), so the bank gets
//! `scale` times the gradient of the sum. An outside loss alone (D17 or the
//! span head): the gathered hidden tensor `hv` `[m, d]` is seeded directly with
//! the caller's `f32` gradient `dh` via [`ojas_autograd::Tape::backward_with_grad`]
//! (preserving full 23-bit `f32` mantissa precision across CPU, Metal, and CUDA
//! without routing `dh` through a synthetic `tape.linear` GEMM). Both (or
//! multiple rows): [`ojas_autograd::Tape::backward_with_grads`] seeds each CE
//! root with its `f32` scale and `hv` directly with `dh` in one backward pass;
//! the combined arm still refuses every scale the rows-only seed would (a
//! subnormal one included), by running the tape's own seed check before its
//! backward. Scale 0 takes the value from
//! [`ojas_autograd::Tape::linear_cross_entropy_value`] (no node, no `[V, d]`
//! gradient), and with no outside loss runs no backward at all: the bank gets
//! zero markers ([`AdapterBank::accumulate_zero`]: no tensor is allocated, so a
//! full fine-tune's `[V, d]` embedding gradient is never materialised for a
//! step that has none), and an `Overwrite` still replaces the previous step's
//! sums. The update materialises a marker as zeros for its own duration only.
//!
//! D17 and the span head are not here. The loop's objective owns them and
//! checkpoints them itself; this provider's entries are the adapters.
//!
//! # Entries and leaves
//!
//! The loop's table has one entry per Hugging Face tensor of a LoRA site: `A`
//! `[r, in]` and the fused `B` `[out, r]` ([`LoraTarget::fuse_b`], PEFT's
//! shape). The model holds a fused `B` as parts (one per output block), each a
//! separate tape leaf. AdamW is elementwise, so the update, the gradient bank
//! and the squared norm run per leaf with the entry's learning rate and
//! weight decay, which is the fused entry's update exactly. Values and moments
//! are fused only to be read ([`StepProvider::read_parameters`]) or saved.
//!
//! # Checkpoints
//!
//! [`StepProvider::save_state_with`] writes the adapter checkpoint of
//! `docs/adapter-checkpoint.md` (values and moments of every LoRA entry, the
//! step, the data-order state from the loop's context, the base's identity)
//! directly into `<dir>` (the directory the loop hands over: `adapters.safetensors` and
//! `moments.safetensors` sit in it, no sub-directory); [`StepProvider::load_state_with`] reads it back
//! under the same identity, rank and alpha, and refuses a checkpoint whose
//! step, seed, epoch or consumed digest is not the loop's. The plain
//! `save_state` and `load_state` refuse: the context is required. A LoRA
//! dropout other than 0 is refused at open, because no dropout stream is
//! checkpointed.
//!
//! # The device
//!
//! On a backend that is not the CPU, [`StepProvider::accumulate`] refuses until
//! [`TapeStepProvider::preflight`] has passed: it plans the widest bucket
//! against the calibration, then runs one real step at that width under a child
//! budget (through [`DeviceHooks::rebind`]) and refuses with the shape if it
//! does not fit.
//!
//! The tower is generic over [`ojas_core::Backend`], and the trait has no
//! method for the two things a device-resident training step needs beyond
//! it: marking a frozen weight so the device refuses any write to it, and
//! rebinding the backend to a smaller [`Budget`] once a plan is known. Both
//! are inherent methods of the concrete backend (`MetalBackend::freeze_checked`
//! and `MetalBackend::with_budget`). A trait method would have to be
//! forwarded by every wrapper backend (autocast, tracing, test doubles), and
//! a wrapper that forgets one silently drops the guarantee (bug class
//! ft-fe7dcee6); a pair of closures the caller owns cannot be forgotten by a
//! wrapper, because no wrapper sits between them and the concrete backend.
//!
//! A Metal caller passes
//!
//! ```ignore
//! DeviceHooks {
//!     freeze: Some(Box::new(|m, t| m.freeze_checked(t))),
//!     rebind: Some(Box::new(|m, b| m.with_budget(b))),
//! }
//! ```
//!
//! and a CPU caller uses [`DeviceHooks::default`], which has neither: a
//! missing hook means the backend has no such notion, not that the step
//! skipped it. `freeze` is applied once to each frozen base tensor when the
//! LoRA provider opens, then the backend is synchronised.
//!
//! The pre-flight's dry run measures only what the backend `rebind` returns
//! charges to the budget it was handed. An allocation made on any other budget
//! (the original backend's, a hook that ignores its argument) is invisible to
//! the measured peak, and the pre-flight still passes: the hook is trusted to
//! rebind, and cannot be checked for it here.
//!
//! # The update
//!
//! [`StepProvider::adamw_step`] judges the whole batch before the bank gives
//! anything up: [`crate::qwen35::optim::check_all`] (the one owner of the
//! refusal rule) runs on the bank's gradients, scaled as the clip scale will
//! scale them, and only an accepted batch empties the bank and is applied. A
//! refused update therefore leaves every gradient sum, parameter and moment as
//! it was and the step count unchanged. The norm
//! ([`StepProvider::grad_sq_norm`]) and that check share one host readback of
//! each gradient ([`AdapterBank::scan`]), so a step costs one download per
//! gradient, not two; the check reads only each gradient's magnitude and
//! finiteness, so a step that asks for no norm does not compute one. The clip
//! scale is applied to local copies before the bank lets go, so a backend
//! refusing it ([`StepProvider::adamw_step`] returns the error) also leaves the
//! sums. A refusal after the update has begun (the backend refusing one entry,
//! [`OptimError::Applied`]) has already consumed the sums: those are not
//! recoverable.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ojas_autograd::{Tape, Var};
use ojas_core::{AdamWConfig, Backend, BackendId, Budget, CeChunk, DType, OjasError, Tensor};
use ojas_data::CounterRng;
use ojas_io::sha256::HashedFile;
use ojas_train::lappi::step::{
    accumulate_rows, check_batch, check_batch_request, check_per_entry, AdapterMode, BankMode,
    CheckpointContext, ForwardScore, HiddenGrad, PackedSequenceJob, ParamSpec, PreferencePairJob,
    PreferencePairReport, RowBatch, RowTargets, SequenceJob, StepError, StepProvider, StorageDtype,
};

use crate::block::ActivationCheckpoint;
use crate::lora::{LoraConfig, LoraSite};
use crate::preflight::{self, Calibration, PreflightError};
use crate::qwen35::adapters::{
    lora_a_name, lora_b_name, read_adapter_checkpoint, write_adapter_checkpoint_with_digests,
    AdapterCheckpoint, AdapterEntry, AdapterError, BaseIdentity, DataState, Expected,
    ExpectedEntry,
};
use crate::qwen35::bank::{AdapterBank, BankEntry, BankError};
use crate::qwen35::optim::{
    apply_all, apply_all_no_sync, check_all, check_all_metadata, AdamWEntry, GradKnown, OptimError,
};
use crate::qwen35::params::is_wrapped_tensor;
use crate::qwen35::{
    bind_frozen_base, forward_hidden_lora_base, forward_hidden_packed_lora_base, fuse_grads,
    hf_tensors, load_hf_affine_pinned, place_hf_hashed, place_hf_pinned, FrozenWeight, HfKind,
    LoraForward, LoraTarget, Qwen35Lora, Qwen35Mixer, Qwen35Params, Qwen35Spec, Qwen35Tables,
};
use ojas_io::JsonValue;

/// Freeze a weight on the device.
pub type FreezeHook<B> = Box<dyn Fn(&B, &Tensor) -> Result<(), OjasError>>;

/// Both AdamW moments of every trainable entry, in table order: `(first, second)`.
pub type HostMoments = Vec<(Vec<f32>, Vec<f32>)>;

/// Another handle on the backend that charges the given budget.
pub type RebindHook<B> = Box<dyn Fn(&B, Budget) -> B>;

/// Configuration for opt-in fixed-shape CUDA Graph capture on [`TapeStepProvider`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphCaptureConfig {
    /// Number of eager warmup steps to run before capturing the fixed-shape graph.
    pub warmup_steps: u64,
}

impl Default for GraphCaptureConfig {
    fn default() -> Self {
        Self { warmup_steps: 2 }
    }
}

/// Execution policy for [`TapeStepProvider`].
///
/// [`StepExecutionPolicy::Eager`] is the default and keeps exact per-op execution
/// and dynamic sequence-length support. [`StepExecutionPolicy::GraphCapture`] is
/// opt-in and requires fixed shapes across micro-batches; dynamic sequence lengths
/// or variable-shape micro-batches are refused loudly with `OjasError::Unsupported`
/// rather than silently falling back to eager execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StepExecutionPolicy {
    #[default]
    /// `Eager` variant (eager).
    Eager,
    /// `GraphCapture` variant (graph capture).
    GraphCapture(GraphCaptureConfig),
}

/// Fixed shape signature for a captured forward+backward micro-batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GraphStepShape {
    /// Seq len (`seq_len`).
    pub seq_len: usize,
    /// Supervised rows (`supervised_rows`).
    pub supervised_rows: usize,
}

/// Opt-in device-side optimizer hook: runs gradient norm calculation, clip-scale
/// computation, multi-tensor in-place AdamW, and step-boundary finiteness checking
/// on the device without mid-step host round-trips.
///
/// Arguments: `(backend, entries, step_before_update, grad_scale)`.
/// Must return `Err(OjasError::NonFinite { .. })` if any loss or updated adapter
/// state is non-finite so the provider does not commit `step += 1`.
pub type DeviceOptimHook<B> =
    Box<dyn Fn(&B, &mut [AdamWEntry<'_>], u64, f32) -> Result<(), OjasError>>;

/// Opt-in step-boundary finiteness check hook: validates finiteness of the updated
/// adapter leaves and moments at the step boundary before committing `step += 1`.
pub type StepBoundaryCheckHook<B> =
    Box<dyn Fn(&B, &[Tensor], &[(Tensor, Tensor)]) -> Result<(), OjasError>>;

/// Opt-in graph capture-and-replay hook for fixed-shape forward+backward micro-batches.
///
/// Arguments: `(backend, shape, mode, job, run_eager_body)`.
/// The hook decides whether to warm up, capture, or replay for `shape`, invoking
/// `run_eager_body` during warmup or capture and returning the micro-batch loss sum.
pub type GraphStepHook<B> = Box<
    dyn FnMut(
        &B,
        GraphStepShape,
        BankMode,
        &SequenceJob<'_>,
        &mut dyn FnMut() -> Result<f64, StepError>,
    ) -> Result<f64, StepError>,
>;

/// The optional device operations a step provider needs from a concrete
/// backend `B`; see the module docs.
pub struct DeviceHooks<B> {
    /// Mark `tensor` frozen on `backend` so a write to it is refused.
    pub freeze: Option<FreezeHook<B>>,
    /// A handle on `backend`'s device charging a different budget.
    pub rebind: Option<RebindHook<B>>,
}

impl<B> Default for DeviceHooks<B> {
    fn default() -> Self {
        Self {
            freeze: None,
            rebind: None,
        }
    }
}

/// What both constructors need: the base, the shape of a run and its memory
/// policy.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct OpenConfig {
    /// Spec (`spec`).
    pub spec: Qwen35Spec,
    /// The Hugging Face tensor prefix (`"model."`, or `"model.language_model."`).
    pub prefix: String,
    /// The single-file base checkpoint.
    pub base_path: PathBuf,
    /// `base_path` already opened and hashed by the caller
    /// ([`HashedFile::open`]), or `None` to open and hash it here. When set,
    /// its path must be `base_path` as given and the base is placed through
    /// [`place_hf_hashed`]: the pin is checked against the digest taken when
    /// the caller opened it and the bytes are read from that same open file,
    /// so the file is read once to hash it, not twice.
    pub base_file: Option<Arc<HashedFile>>,
    /// The base the run is pinned to: [`place_hf_pinned`] refuses any other.
    pub base_id: BaseIdentity,
    /// Storage of the linear weights, [`DType::F32`] or [`DType::Bf16`].
    pub linears: DType,
    /// Storage of the tied embedding table, [`DType::F32`] or [`DType::Bf16`].
    pub table: DType,
    /// The widest sequence in tokens: the tables are built for it.
    pub widest: usize,
    /// Chunk (`chunk`).
    pub chunk: CeChunk,
    /// Activations (`activations`).
    pub activations: ActivationCheckpoint,
}

impl OpenConfig {
    /// Construct an [`OpenConfig`] with the required base and sequence-width
    /// parameters and safe defaults for optional fields (`base_file: None`,
    /// `linears: DType::F32`, `table: DType::F32`, `chunk: DEFAULT_CE_CHUNK`,
    /// `activations: ActivationCheckpoint::Off`).
    pub fn new(
        spec: Qwen35Spec,
        prefix: impl Into<String>,
        base_path: impl Into<PathBuf>,
        base_id: BaseIdentity,
        widest: usize,
    ) -> Self {
        Self {
            spec,
            prefix: prefix.into(),
            base_path: base_path.into(),
            base_file: None,
            base_id,
            linears: DType::F32,
            table: DType::F32,
            widest,
            chunk: crate::DEFAULT_CE_CHUNK,
            activations: ActivationCheckpoint::Off,
        }
    }

    /// Attach a pre-opened, pre-hashed base file handle (`base_file`).
    pub fn with_base_file(mut self, base_file: Arc<HashedFile>) -> Self {
        self.base_file = Some(base_file);
        self
    }

    /// Set the storage dtype of the linear weights (`linears`).
    pub fn with_linears(mut self, linears: DType) -> Self {
        self.linears = linears;
        self
    }

    /// Set the storage dtype of the tied embedding table (`table`).
    pub fn with_table(mut self, table: DType) -> Self {
        self.table = table;
        self
    }

    /// Set the cross-entropy chunk policy (`chunk`).
    pub fn with_chunk(mut self, chunk: CeChunk) -> Self {
        self.chunk = chunk;
        self
    }

    /// Set the activation checkpointing policy (`activations`).
    pub fn with_activations(mut self, activations: ActivationCheckpoint) -> Self {
        self.activations = activations;
        self
    }
}

/// The adapters of a LoRA run.
#[derive(Clone, Debug)]
pub struct LoraInit {
    /// Rank, alpha and dropout; the dropout must be 0.
    pub config: LoraConfig,
    /// Every adapted linear, in [`Qwen35Lora::sites`] order
    /// ([`crate::qwen35::lora_targets`]).
    pub targets: Vec<LoraTarget>,
    /// One site per target and none other, host or device tensors, all `F32`.
    pub adapters: Qwen35Lora<LoraSite<Tensor>>,
}

/// How the frozen base of a provider is held ([`BaseReport::storage`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BaseStorageKind {
    /// Every base tensor is dense ([`TapeStepProvider::open_lora`], [`TapeStepProvider::open_full`]).
    Dense,
    /// The wrapped linears are packed and resident, dequantised per use
    /// ([`TapeStepProvider::open_lora_resident`]).
    ResidentPacked,
}

/// What a provider's frozen base holds, for the run summary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BaseReport {
    /// Storage (`storage`).
    pub storage: BaseStorageKind,
    /// The code width of the packed weights; `None` for a dense base.
    pub bits: Option<u32>,
    /// The quantisation group; `None` for a dense base.
    pub group_size: Option<usize>,
    /// Bytes the packed weights hold (codes, scales and biases); 0 for a dense base.
    pub packed_bytes: u64,
    /// Bytes every dense base tensor holds, at its storage dtype. A full fine-tune's base is its
    /// leaves, counted here as they were loaded.
    pub dense_bytes: u64,
}

impl BaseReport {
    /// The report of `base`: its packed weights' spec (they all share one) and bytes, and the
    /// bytes of everything held dense.
    fn of(base: &Qwen35Params<Tensor, FrozenWeight<Tensor>>) -> Result<Self, OjasError> {
        let mut dense = 0u64;
        let mut packed = 0u64;
        let mut spec = None;
        base.try_map_base(
            &mut |t| {
                let n = t.num_elements()? * t.dtype().size();
                dense += n as u64;
                Ok::<(), OjasError>(())
            },
            &mut |q| {
                packed += q.nbytes()? as u64;
                match spec {
                    None => spec = Some(q.spec()),
                    Some(s) if s == q.spec() => {}
                    Some(s) => {
                        return Err(OjasError::OutOfRange {
                            op: "BaseReport",
                            detail: format!(
                                "packed weights of two specs: {s:?} and {:?}",
                                q.spec()
                            ),
                        })
                    }
                }
                Ok(q.clone())
            },
        )?;
        Ok(match spec {
            None => Self {
                storage: BaseStorageKind::Dense,
                bits: None,
                group_size: None,
                packed_bytes: 0,
                dense_bytes: dense,
            },
            Some(s) => Self {
                storage: BaseStorageKind::ResidentPacked,
                bits: Some(s.bits().bits()),
                group_size: Some(s.group_size()),
                packed_bytes: packed,
                dense_bytes: dense,
            },
        })
    }
}

/// Where a LoRA provider's base comes from.
enum BaseSource<'a> {
    /// [`place_hf_pinned`]: every tensor dense.
    Dense,
    /// [`load_hf_affine_pinned`] with the packed file's `config.json`.
    Resident(&'a JsonValue),
}

enum Trainable {
    Lora {
        /// The frozen base: every wrapped weight `Dense` for [`TapeStepProvider::open_lora`],
        /// `Quant` for [`TapeStepProvider::open_lora_resident`].
        base: Qwen35Params<Tensor, FrozenWeight<Tensor>>,
        config: LoraConfig,
        targets: Vec<LoraTarget>,
    },
    /// Every base parameter is trained. Only the structure is kept here: the
    /// live values are the provider's leaves.
    Full { template: Qwen35Params<()> },
}

#[derive(Clone, Copy, Debug)]
enum Role {
    LoraA,
    LoraB { target: usize },
    Hf,
}

/// A trainable table entry and the consecutive leaves that make it up.
struct EntryMap {
    leaves: Range<usize>,
    role: Role,
}

/// Why a sequence's run failed: the backend or the caller's callback.
enum Fail {
    Core(OjasError),
    Step(StepError),
}

impl From<OjasError> for Fail {
    fn from(e: OjasError) -> Self {
        Self::Core(e)
    }
}

impl From<StepError> for Fail {
    fn from(e: StepError) -> Self {
        Self::Step(e)
    }
}

impl Fail {
    fn into_step(self) -> StepError {
        match self {
            Self::Core(e) => core_err(e),
            Self::Step(e) => e,
        }
    }

    /// For a caller that must keep an [`OjasError`] (the pre-flight's dry
    /// run reads [`OjasError::CapacityExceeded`]).
    fn into_ojas(self) -> OjasError {
        match self {
            Self::Core(e) => e,
            Self::Step(e) => OjasError::OutOfRange {
                op: "TapeStepProvider::preflight",
                detail: e.to_string(),
            },
        }
    }
}

pub(crate) fn core_err(e: OjasError) -> StepError {
    StepError::Backend(e.to_string())
}

fn contract(detail: impl Into<String>) -> StepError {
    StepError::Contract(detail.into())
}

fn check_reserved_tokens(
    spec: &Qwen35Spec,
    tokens: &[u32],
    targets: &[u32],
) -> Result<(), StepError> {
    if let Some(id) = tokens
        .iter()
        .find(|id| spec.reserved_token_ids.contains(id))
    {
        return Err(contract(format!(
            "token {id} is reserved (a vision special token); a text-only run refuses it"
        )));
    }
    if let Some(id) = targets
        .iter()
        .find(|id| spec.reserved_token_ids.contains(id))
    {
        return Err(contract(format!(
            "row target {id} is reserved (a vision special token); a text-only run cannot train \
             toward it"
        )));
    }
    Ok(())
}

/// The refusals that depend on the model's config (`Qwen35Spec::reserved_token_ids` and
/// `max_positions`), the one owner both [`TapeStepProvider::accumulate`]'s path and
/// [`TapeStepProvider::preflight`]'s dry run go through, before any gather, loss or tape
/// write: a token id in the reserved set, as an input or as a row target (a text-only run
/// must neither embed a vision special token nor train toward one), and a sequence longer
/// than `max_positions` when the config sets one.
fn check_config_limits(spec: &Qwen35Spec, job: &SequenceJob<'_>) -> Result<(), StepError> {
    check_reserved_tokens(spec, job.tokens, job.rows.targets)?;
    if let Some(max) = spec.max_positions {
        if job.tokens.len() > max {
            return Err(contract(format!(
                "a sequence of {} tokens is longer than max_position_embeddings {max}",
                job.tokens.len()
            )));
        }
    }
    Ok(())
}

/// Config-limit checks for a [`PackedSequenceJob`]: reserved token ids and
/// per-segment `max_positions`.
fn check_packed_config_limits(
    spec: &Qwen35Spec,
    job: &PackedSequenceJob<'_>,
) -> Result<(), StepError> {
    check_reserved_tokens(spec, job.tokens, job.rows.targets)?;
    if let Some(max) = spec.max_positions {
        let widest = job.max_segment_len();
        if widest > max {
            return Err(contract(format!(
                "a packed segment of {widest} tokens is longer than max_position_embeddings {max}"
            )));
        }
    }
    Ok(())
}

/// The pre-flight dry run's tokens: `bucket` of them, cycling through the ids the config does
/// not reserve, so the measured step is one a real run could take.
fn dry_run_tokens(spec: &Qwen35Spec, bucket: usize) -> Result<Vec<u32>, StepError> {
    let vocab = u32::try_from(spec.vocab)
        .map_err(|_| contract(format!("vocabulary {} does not fit u32", spec.vocab)))?;
    let allowed: Vec<u32> = (0..vocab)
        .filter(|id| !spec.reserved_token_ids.contains(id))
        .collect();
    if allowed.is_empty() {
        return Err(contract(
            "every token id in the vocabulary is reserved; there is nothing to dry-run with",
        ));
    }
    Ok((0..bucket).map(|i| allowed[i % allowed.len()]).collect())
}

fn adapter_err(e: AdapterError) -> StepError {
    match e {
        AdapterError::Unreadable { .. } => StepError::Io(e.to_string()),
        AdapterError::Core(_) => StepError::Backend(e.to_string()),
        other => StepError::Contract(other.to_string()),
    }
}

pub(crate) fn bank_err(e: BankError) -> StepError {
    match e {
        BankError::Core { .. } | BankError::NonFinite { .. } => StepError::Backend(e.to_string()),
        other => StepError::Contract(other.to_string()),
    }
}

fn bank_to_ojas(e: BankError) -> OjasError {
    match e {
        BankError::Core { source, .. } => source,
        other => OjasError::OutOfRange {
            op: "TapeStepProvider::preflight",
            detail: other.to_string(),
        },
    }
}

fn preflight_err(e: PreflightError) -> StepError {
    match e {
        PreflightError::Step(source) => core_err(source),
        other => StepError::Contract(other.to_string()),
    }
}

fn storage_of(dtype: DType) -> Result<StorageDtype, StepError> {
    match dtype {
        DType::F32 => Ok(StorageDtype::F32),
        DType::Bf16 => Ok(StorageDtype::Bf16),
        other => Err(contract(format!(
            "a base stored as {other:?} has no storage dtype in the parameter table"
        ))),
    }
}

fn encode_rng(seed: u64, epoch: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(16);
    out.extend_from_slice(&seed.to_le_bytes());
    out.extend_from_slice(&epoch.to_le_bytes());
    out
}

/// What one sequence's run reads, borrowed from the provider.
struct Seq<'a> {
    spec: &'a Qwen35Spec,
    tables: &'a Qwen35Tables,
    trainable: &'a Trainable,
    leaves: &'a [Tensor],
    activations: ActivationCheckpoint,
    chunk: CeChunk,
}

/// One leaf's gradient out of a sequence.
enum LeafGrad {
    /// `F32`, placed on the backend.
    Dense(Tensor),
    /// All zeros, not allocated ([`AdapterBank::accumulate_zero`]).
    Zero,
}

/// Fold one leaf's gradient into `bank`.
fn fold_grad<K: Backend>(
    bank: &mut AdapterBank,
    backend: &K,
    entry: usize,
    mode: BankMode,
    grad: LeafGrad,
) -> Result<(), BankError> {
    match grad {
        LeafGrad::Dense(g) => bank.accumulate(backend, entry, mode, g),
        LeafGrad::Zero => bank.accumulate_zero(entry, mode),
    }
}

struct SeqOut {
    /// The unscaled sum of each sequence's row cross-entropies, in job order.
    values: Vec<f64>,
    /// One gradient per leaf, in leaf order, summed over the pass's sequences.
    grads: Vec<LeafGrad>,
    /// The dequantisations the sequence's tape issued ([`Tape::dequants`]).
    dequants: u64,
}

fn leaf_at(leaves: &[Tensor], at: usize) -> Result<&Tensor, OjasError> {
    leaves.get(at).ok_or_else(|| OjasError::OutOfRange {
        op: "TapeStepProvider",
        detail: format!("leaf {at} of {}", leaves.len()),
    })
}

/// Each loss tensor's first element, read in one [`ojas_core::lend`]: the lend
/// waits and reports a deferred device fault before it reads, so the fault
/// surfaces here rather than as a silent NaN, and on a backend that lends in
/// place nothing is copied.
fn scalars<K: Backend>(backend: &K, ts: &[&Tensor]) -> Result<Vec<f32>, OjasError> {
    if ts.is_empty() {
        return Ok(Vec::new());
    }
    let (firsts, _) = ojas_core::lend(backend, ts, FirstEach(Vec::with_capacity(ts.len())))?;
    if firsts.0.len() != ts.len() {
        return Err(OjasError::OutOfRange {
            op: "TapeStepProvider",
            detail: format!("{} of {} loss tensors were read", firsts.0.len(), ts.len()),
        });
    }
    Ok(firsts.0)
}

/// The first element of every lent `F32` window, in order; an empty window is refused.
struct FirstEach(Vec<f32>);

impl ojas_core::HostFold for FirstEach {
    fn fold(&mut self, _: usize, window: ojas_core::HostSlice<'_>) -> Result<(), OjasError> {
        match window {
            ojas_core::HostSlice::F32(v) => {
                let first = v.first().copied().ok_or_else(|| OjasError::OutOfRange {
                    op: "TapeStepProvider",
                    detail: "the loss tensor is empty".into(),
                })?;
                self.0.push(first);
                Ok(())
            }
            other => Err(OjasError::Dtype {
                op: "TapeStepProvider",
                expected: ojas_core::DType::F32,
                got: other.dtype(),
            }),
        }
    }
}

/// Writes an owned `Vec<f32>` straight into backend storage via [`ojas_core::upload_from`].
struct VecF32Source(Vec<f32>);

impl ojas_core::HostSource for VecF32Source {
    fn write(&mut self, sink: &mut ojas_core::HostSink<'_>) -> Result<(), OjasError> {
        let ojas_core::HostSink::F32(s) = sink else {
            return Err(OjasError::Dtype {
                op: "TapeStepProvider",
                expected: DType::F32,
                got: sink.dtype(),
            });
        };
        s.extend(self.0.iter().copied());
        Ok(())
    }
}

/// Collects every lent `F32` window into its own `Vec<f32>`, in argument order.
struct CollectF32(Vec<Vec<f32>>);

impl ojas_core::HostFold for CollectF32 {
    fn fold(&mut self, _: usize, window: ojas_core::HostSlice<'_>) -> Result<(), OjasError> {
        match window {
            ojas_core::HostSlice::F32(v) => {
                self.0.push(v.to_vec());
                Ok(())
            }
            other => Err(OjasError::Dtype {
                op: "TapeStepProvider",
                expected: ojas_core::DType::F32,
                got: other.dtype(),
            }),
        }
    }
}

/// Rows `positions` of `table` `[T, d]`, `[n, d]`, with a scatter-add backward.
fn gather<B: Backend>(
    tape: &mut Tape<B>,
    table: Var,
    positions: &[u32],
    budget: &Budget,
) -> Result<Var, OjasError> {
    let ids = Tensor::from_u32(positions, &[positions.len()], budget)?;
    tape.embedding(table, ids)
}

/// Refuse a row seed that [`Tape::backward_seeded`] would refuse.
///
/// The rows-only arm seeds its backward with `seed`, so the tape's own seed
/// check applies. The combined arm multiplies `seed` into the CE term and
/// seeds the root with 1, which would let a subnormal scale through. This
/// runs the tape's check, not a copy of it, on a one-leaf scratch tape, so
/// both arms refuse the same scales with the same error. It runs before the
/// combined backward and writes no gradient anywhere real.
fn refuse_unseedable<K: Backend>(backend: &K, seed: f32, budget: &Budget) -> Result<(), OjasError> {
    let mut probe = Tape::new(backend);
    let leaf = probe.leaf(Tensor::from_f32(&[0.0], &[1], budget)?)?;
    probe.backward_seeded(leaf, seed)
}

/// Like [`refuse_unseedable`], but accepts any non-zero normal signed `f32` seed
/// (routing positive seeds to `backward_seeded` and negative seeds to
/// `backward_seeded_signed`).
fn refuse_unseedable_signed<K: Backend>(
    backend: &K,
    seed: f32,
    budget: &Budget,
) -> Result<(), OjasError> {
    if seed > 0.0 {
        return refuse_unseedable(backend, seed, budget);
    }
    let mut probe = Tape::new(backend);
    let leaf = probe.leaf(Tensor::from_f32(&[0.0], &[1], budget)?)?;
    probe.backward_seeded_signed(leaf, seed)
}

/// Forward-only scoring pass for one sequence without running backward or
/// touching the gradient bank.
///
/// When `adapters` is [`AdapterMode::Disabled`] on `Trainable::Lora`, only the
/// resident frozen base weights are bound (`lora: None`) into
/// [`forward_hidden_lora_base`], adding zero duplicate base weight storage and
/// skipping LoRA branches completely.
fn run_score_forward<K: Backend>(
    backend: &K,
    seq: &Seq<'_>,
    job: &SequenceJob<'_>,
    adapters: AdapterMode,
    extract_hidden: bool,
) -> Result<ForwardScore, Fail> {
    let spec = seq.spec;
    let d = spec.hidden;
    let budget = backend.budget().clone();
    let t = job.tokens.len();
    let ids = Tensor::from_u32(job.tokens, &[1, t], &budget)?;
    let mut tape = Tape::new(backend);

    let (params, lora_fwd) = match seq.trainable {
        Trainable::Lora {
            base,
            config,
            targets,
        } => {
            let params = bind_frozen_base(&mut tape, base)?;
            let lora_fwd = match adapters {
                AdapterMode::Disabled => None,
                AdapterMode::Enabled => {
                    let mut sites = Qwen35Lora::<LoraSite<Var>>::empty(spec);
                    let mut at = 0usize;
                    for target in targets {
                        let a = tape.frozen_leaf(leaf_at(seq.leaves, at)?.clone())?;
                        at += 1;
                        let mut b = Vec::with_capacity(target.out_parts.len());
                        for _ in &target.out_parts {
                            let part = tape.frozen_leaf(leaf_at(seq.leaves, at)?.clone())?;
                            at += 1;
                            b.push(part);
                        }
                        let slot = sites.slot_mut(target.layer, target.kind).ok_or_else(|| {
                            contract(format!("{}: no such LoRA slot", target.name))
                        })?;
                        *slot = Some(LoraSite { a, b });
                    }
                    let mut rng = CounterRng::new(0);
                    let fwd = LoraForward::new(&mut tape, sites, config, 1, t, &mut rng, &budget)?;
                    Some(fwd)
                }
            };
            (params, lora_fwd)
        }
        Trainable::Full { template } => {
            if adapters == AdapterMode::Disabled {
                return Err(Fail::Step(StepError::Unsupported(
                    "adapter-disabled forward scoring requires Trainable::Lora; Trainable::Full \
                     has no separate adapters to toggle"
                        .into(),
                )));
            }
            let mut leaves = seq.leaves.iter();
            let bound = template.try_map(&mut |_| {
                let value = leaves.next().ok_or_else(|| OjasError::OutOfRange {
                    op: "TapeStepProvider",
                    detail: "fewer leaves than parameters".into(),
                })?;
                tape.frozen_leaf(value.clone())
            })?;
            (bound.frozen_view(), None)
        }
    };

    let h = forward_hidden_lora_base(
        &mut tape,
        spec,
        &params,
        lora_fwd.as_ref(),
        &ids,
        seq.tables,
        seq.activations,
    )?;

    let need_rows = !job.rows.positions.is_empty();
    let need_hidden = extract_hidden && !job.hidden_at.is_empty();
    let table = if need_rows || need_hidden {
        Some(tape.reshape(h, &[t, d])?)
    } else {
        None
    };

    let loss_sum = if need_rows {
        let table = table.expect("table allocated when need_rows is true");
        let n = job.rows.positions.len();
        let x = gather(&mut tape, table, job.rows.positions, &budget)?;
        let targets = Tensor::from_u32(job.rows.targets, &[n], &budget)?;
        let lm_head = params.lm_head.unwrap_or(params.embed);
        let loss = tape.linear_cross_entropy_value(x, lm_head, &targets, None, seq.chunk)?;
        let firsts = scalars(backend, &[&loss])?;
        f64::from(firsts[0]) * n as f64
    } else {
        0.0
    };

    let hidden = if need_hidden {
        let table = table.expect("table allocated when need_hidden is true");
        let hv = gather(&mut tape, table, job.hidden_at, &budget)?;
        backend.sync()?;
        let (mut collected, _) = ojas_core::lend(
            backend,
            &[tape.value(hv)?],
            CollectF32(Vec::with_capacity(1)),
        )?;
        collected.0.pop().ok_or_else(|| {
            contract("lend returned no hidden window for forward hidden extraction")
        })?
    } else {
        Vec::new()
    };

    backend.sync()?;
    drop(tape);
    Ok(ForwardScore { loss_sum, hidden })
}

/// Device-resident `[1]` completion log-probability sum without `backend.sync()`
/// or host readback.
fn run_score_forward_device<K: Backend>(
    backend: &K,
    seq: &Seq<'_>,
    job: &SequenceJob<'_>,
    adapters: AdapterMode,
) -> Result<Tensor, Fail> {
    let spec = seq.spec;
    let d = spec.hidden;
    let budget = backend.budget().clone();
    let t = job.tokens.len();
    if job.rows.positions.is_empty() {
        return Ok(backend.fill(&[1], DType::F32, 0.0)?);
    }
    let ids = Tensor::from_u32(job.tokens, &[1, t], &budget)?;
    let mut tape = Tape::new(backend);

    let (params, lora_fwd) = match seq.trainable {
        Trainable::Lora {
            base,
            config,
            targets,
        } => {
            let params = bind_frozen_base(&mut tape, base)?;
            let lora_fwd = match adapters {
                AdapterMode::Disabled => None,
                AdapterMode::Enabled => {
                    let mut sites = Qwen35Lora::<LoraSite<Var>>::empty(spec);
                    let mut at = 0usize;
                    for target in targets {
                        let a = tape.frozen_leaf(leaf_at(seq.leaves, at)?.clone())?;
                        at += 1;
                        let mut b = Vec::with_capacity(target.out_parts.len());
                        for _ in &target.out_parts {
                            let part = tape.frozen_leaf(leaf_at(seq.leaves, at)?.clone())?;
                            at += 1;
                            b.push(part);
                        }
                        let slot = sites.slot_mut(target.layer, target.kind).ok_or_else(|| {
                            contract(format!("{}: no such LoRA slot", target.name))
                        })?;
                        *slot = Some(LoraSite { a, b });
                    }
                    let mut rng = CounterRng::new(0);
                    let fwd = LoraForward::new(&mut tape, sites, config, 1, t, &mut rng, &budget)?;
                    Some(fwd)
                }
            };
            (params, lora_fwd)
        }
        Trainable::Full { .. } => {
            return Err(Fail::Step(StepError::Unsupported(
                "on-device preference-pair accumulation requires Trainable::Lora".into(),
            )));
        }
    };

    let h = forward_hidden_lora_base(
        &mut tape,
        spec,
        &params,
        lora_fwd.as_ref(),
        &ids,
        seq.tables,
        seq.activations,
    )?;
    let table = tape.reshape(h, &[t, d])?;
    let n = job.rows.positions.len();
    let x = gather(&mut tape, table, job.rows.positions, &budget)?;
    let targets = Tensor::from_u32(job.rows.targets, &[n], &budget)?;
    let mean_ce = tape
        .linear_cross_entropy_value(x, params.embed, &targets, None, seq.chunk)?
        .reshape(&[1])?;
    let sum_logp = backend.scale_forward(&mean_ce, -(n as f32))?;
    drop(tape);
    Ok(sum_logp)
}

/// Single-sequence backward weighted by a device-resident `[1]` `ce_weight`
/// scalar tensor (for `w * ce_mean`), without calling `backend.sync()`.
fn run_dpo_weighted_backward<K: Backend>(
    backend: &K,
    seq: &Seq<'_>,
    job: &SequenceJob<'_>,
    ce_weight: Tensor,
) -> Result<(Vec<LeafGrad>, u64), Fail> {
    let spec = seq.spec;
    let d = spec.hidden;
    let budget = backend.budget().clone();
    if job.rows.positions.is_empty() {
        return Ok((seq.leaves.iter().map(|_| LeafGrad::Zero).collect(), 0));
    }
    let t = job.tokens.len();
    let ids = Tensor::from_u32(job.tokens, &[1, t], &budget)?;
    let mut tape = Tape::new(backend);

    let (params, lora_fwd, leaf_vars) = match seq.trainable {
        Trainable::Lora {
            base,
            config,
            targets,
        } => {
            let params = bind_frozen_base(&mut tape, base)?;
            let mut sites = Qwen35Lora::<LoraSite<Var>>::empty(spec);
            let mut vars = Vec::with_capacity(seq.leaves.len());
            let mut at = 0usize;
            for target in targets {
                let a = tape.leaf(leaf_at(seq.leaves, at)?.clone())?;
                at += 1;
                vars.push(a);
                let mut b = Vec::with_capacity(target.out_parts.len());
                for _ in &target.out_parts {
                    let part = tape.leaf(leaf_at(seq.leaves, at)?.clone())?;
                    at += 1;
                    vars.push(part);
                    b.push(part);
                }
                let slot = sites
                    .slot_mut(target.layer, target.kind)
                    .ok_or_else(|| contract(format!("{}: no such LoRA slot", target.name)))?;
                *slot = Some(LoraSite { a, b });
            }
            let mut rng = CounterRng::new(0);
            let fwd = LoraForward::new(&mut tape, sites, config, 1, t, &mut rng, &budget)?;
            (params, Some(fwd), vars)
        }
        Trainable::Full { .. } => {
            return Err(Fail::Step(StepError::Unsupported(
                "on-device preference-pair accumulation requires Trainable::Lora".into(),
            )));
        }
    };

    let h = forward_hidden_lora_base(
        &mut tape,
        spec,
        &params,
        lora_fwd.as_ref(),
        &ids,
        seq.tables,
        seq.activations,
    )?;
    let table = tape.reshape(h, &[t, d])?;
    let n = job.rows.positions.len();
    let x = gather(&mut tape, table, job.rows.positions, &budget)?;
    let targets = Tensor::from_u32(job.rows.targets, &[n], &budget)?;
    let ce = tape.linear_cross_entropy(x, params.embed, targets, None, seq.chunk)?;
    let ce_1d = tape.reshape(ce, &[1])?;
    let w_leaf = tape.frozen_leaf(ce_weight)?;
    let root = tape.mul(w_leaf, ce_1d)?;
    tape.backward(root)?;

    let grads = leaf_vars
        .iter()
        .map(|v| {
            tape.take_grad(*v)?
                .present()
                .map(LeafGrad::Dense)
                .ok_or_else(|| OjasError::OutOfRange {
                    op: "TapeStepProvider",
                    detail: format!("leaf {} has no gradient after the backward", v.index()),
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let dequants = tape.dequants();
    drop(tape);
    Ok((grads, dequants))
}

/// Execution mode for [`run_pass`]: either an unpacked batch of equal-width
/// sequences or one packed multi-sequence job.
enum PassMode<'a, 'b> {
    Unpacked(&'a [SequenceJob<'b>]),
    Packed(&'a PackedSequenceJob<'b>),
}

impl<'a, 'b> PassMode<'a, 'b> {
    fn row(&self, r: usize) -> (&RowTargets<'b>, &'b [u32]) {
        match self {
            Self::Unpacked(jobs) => (&jobs[r].rows, jobs[r].hidden_at),
            Self::Packed(job) => (&job.rows, job.hidden_at),
        }
    }
}

/// One pass on a fresh tape over `backend`, which is dropped before this
/// returns: either an unpacked batch of `jobs` (one width, at least one; the
/// caller has checked each) as the rows of one `[jobs.len(), t]` forward, or a
/// packed multi-sequence job as a `[1, t]` forward, followed by one backward
/// and one closing `backend.sync()`. See the module docs for the backward's
/// root.
///
/// One job (or a packed job) is the per-row step exactly: its CE seeds the
/// backward (`backward_seeded`), or the outside loss seeds `hv` directly in
/// `f32` (`backward_with_grad`), or both are seeded together in one backward
/// pass (`backward_with_grads`). With several unpacked jobs each row keeps its
/// own CE (so its own value) and each CE root receives its row's `f32` seed
/// alongside the direct `f32` external gradient `dh` at `hv`. The weight
/// gradients the backward leaves are sums over the pass's `n_rows * t`
/// positions in the backend's own fixed order.
fn run_pass<K: Backend>(
    backend: &K,
    seq: &Seq<'_>,
    mode: PassMode<'_, '_>,
    external: Option<&mut HiddenGrad<'_>>,
) -> Result<SeqOut, Fail> {
    let spec = seq.spec;
    let d = spec.hidden;
    let budget = backend.budget().clone();
    let (n_rows, t, ids) = match mode {
        PassMode::Unpacked(jobs) => {
            let t = jobs.first().map_or(0, |j| j.tokens.len());
            let n_rows = jobs.len();
            let all_tokens: Vec<u32> = jobs.iter().flat_map(|j| j.tokens.iter().copied()).collect();
            let ids = Tensor::from_u32(&all_tokens, &[n_rows, t], &budget)?;
            (n_rows, t, ids)
        }
        PassMode::Packed(job) => {
            let t = job.tokens.len();
            let ids = Tensor::from_u32(job.tokens, &[1, t], &budget)?;
            (1, t, ids)
        }
    };
    let mut tape = Tape::new(backend);

    let (params, lora_fwd, leaf_vars) = match seq.trainable {
        Trainable::Lora {
            base,
            config,
            targets,
        } => {
            let params = bind_frozen_base(&mut tape, base)?;
            let mut sites = Qwen35Lora::<LoraSite<Var>>::empty(spec);
            let mut vars = Vec::with_capacity(seq.leaves.len());
            let mut at = 0usize;
            for target in targets {
                let a = tape.leaf(leaf_at(seq.leaves, at)?.clone())?;
                at += 1;
                vars.push(a);
                let mut b = Vec::with_capacity(target.out_parts.len());
                for _ in &target.out_parts {
                    let part = tape.leaf(leaf_at(seq.leaves, at)?.clone())?;
                    at += 1;
                    vars.push(part);
                    b.push(part);
                }
                let slot = sites
                    .slot_mut(target.layer, target.kind)
                    .ok_or_else(|| contract(format!("{}: no such LoRA slot", target.name)))?;
                *slot = Some(LoraSite { a, b });
            }
            let mut rng = CounterRng::new(0);
            let fwd = LoraForward::new(&mut tape, sites, config, n_rows, t, &mut rng, &budget)?;
            (params, Some(fwd), vars)
        }
        Trainable::Full { template } => {
            let mut leaves = seq.leaves.iter();
            let bound = template.try_map(&mut |_| {
                let value = leaves.next().ok_or_else(|| OjasError::OutOfRange {
                    op: "TapeStepProvider",
                    detail: "fewer leaves than parameters".into(),
                })?;
                tape.leaf(value.clone())
            })?;
            let vars: Vec<Var> = bound.values().into_iter().copied().collect();
            (bound.frozen_view(), None, vars)
        }
    };

    let h = match mode {
        PassMode::Unpacked(_) => forward_hidden_lora_base(
            &mut tape,
            spec,
            &params,
            lora_fwd.as_ref(),
            &ids,
            seq.tables,
            seq.activations,
        )?,
        PassMode::Packed(job) => forward_hidden_packed_lora_base(
            &mut tape,
            spec,
            &params,
            lora_fwd.as_ref(),
            &ids,
            job.cu_seqlens,
            seq.tables,
            seq.activations,
        )?,
    };
    let table = tape.reshape(h, &[n_rows * t, d])?;

    // Each row's CE over its own positions (flat `r * t + p`), in row order: the
    // seeded node and its seed for the backward, the loss tensor for the value.
    let mut ces: Vec<(Var, f32)> = Vec::new();
    let mut losses: Vec<Tensor> = Vec::new();
    let mut scored: Vec<(usize, usize)> = Vec::new();
    for r in 0..n_rows {
        let (rows, _) = mode.row(r);
        let n = rows.positions.len();
        if n == 0 {
            continue;
        }
        let scale = rows.scale;
        let base = (r * t) as u32;
        let flat: Vec<u32> = rows.positions.iter().map(|&p| base + p).collect();
        let x = gather(&mut tape, table, &flat, &budget)?;
        let targets = Tensor::from_u32(rows.targets, &[n], &budget)?;
        if scale != 0.0 {
            if !scale.is_finite() {
                return Err(OjasError::NonFinite {
                    op: "TapeStepProvider::run_pass",
                }
                .into());
            }
            if scale < 0.0 && !scale.is_normal() {
                return Err(OjasError::OutOfRange {
                    op: "TapeStepProvider::run_pass",
                    detail: format!("row scale {scale:e} must be a non-zero normal f32"),
                }
                .into());
            }
            let lm_head = params.lm_head.unwrap_or(params.embed);
            let loss = tape.linear_cross_entropy(x, lm_head, targets, None, seq.chunk)?;
            losses.push(tape.value(loss)?.clone());
            ces.push((loss, scale * n as f32));
        } else {
            let lm_head = params.lm_head.unwrap_or(params.embed);
            let loss = tape.linear_cross_entropy_value(x, lm_head, &targets, None, seq.chunk)?;
            losses.push(loss);
        }
        scored.push((r, n));
    }
    let firsts = scalars(backend, &losses.iter().collect::<Vec<_>>())?;
    let mut values = vec![0.0f64; n_rows];
    for (&(r, n), v) in scored.iter().zip(&firsts) {
        values[r] = f64::from(*v) * n as f64;
    }

    let hidden_flat: Vec<u32> = (0..n_rows)
        .flat_map(|r| {
            let (_, hidden_at) = mode.row(r);
            let base = (r * t) as u32;
            hidden_at.iter().map(move |&p| base + p)
        })
        .collect();
    let ext: Option<(Var, Tensor)> = if hidden_flat.is_empty() {
        None
    } else {
        let callback = external.ok_or_else(|| {
            contract("hidden positions were requested without a gradient callback")
        })?;
        let m = hidden_flat.len();
        let hv = gather(&mut tape, table, &hidden_flat, &budget)?;
        backend.sync()?;
        let (mut collected, _) = ojas_core::lend(
            backend,
            &[tape.value(hv)?],
            CollectF32(Vec::with_capacity(1)),
        )?;
        let host = collected.0.pop().ok_or_else(|| {
            contract("lend returned no hidden window for external gradient callback")
        })?;
        let dh = callback(&hidden_flat, &host)?;
        if dh.len() != m * d {
            return Err(contract(format!(
                "the outside loss returned {} values for {m} positions of width {d}",
                dh.len()
            ))
            .into());
        }
        if let Some(i) = dh.iter().position(|x| !x.is_finite()) {
            return Err(contract(format!(
                "the outside loss's gradient is {} at element {i}",
                dh[i]
            ))
            .into());
        }
        let dh = Tensor::from_f32(&dh, &[m, d], &budget)?;
        Some((hv, dh))
    };

    let backward = match (ces.as_slice(), ext) {
        ([], None) => false,
        (&[(c, seed)], None) => {
            if seed > 0.0 {
                tape.backward_seeded(c, seed)?;
            } else {
                tape.backward_seeded_signed(c, seed)?;
            }
            true
        }
        ([], Some((hv, dh))) => {
            tape.backward_with_grad(hv, dh)?;
            true
        }
        (terms, ext) => {
            let mut roots: Vec<(Var, Tensor)> =
                Vec::with_capacity(terms.len() + usize::from(ext.is_some()));
            for &(c, seed) in terms {
                refuse_unseedable_signed(backend, seed, &budget)?;
                let shape = tape.value(c)?.shape().to_vec();
                roots.push((c, Tensor::from_f32(&[seed], &shape, &budget)?));
            }
            if let Some((hv, dh)) = ext {
                roots.push((hv, dh));
            }
            tape.backward_with_grads(roots)?;
            true
        }
    };

    let grads = if backward {
        leaf_vars
            .iter()
            .map(|v| {
                tape.take_grad(*v)?
                    .present()
                    .map(LeafGrad::Dense)
                    .ok_or_else(|| OjasError::OutOfRange {
                        op: "TapeStepProvider",
                        detail: format!("leaf {} has no gradient after the backward", v.index()),
                    })
            })
            .collect::<Result<Vec<_>, _>>()?
    } else {
        seq.leaves.iter().map(|_| LeafGrad::Zero).collect()
    };
    backend.sync()?;
    let dequants = tape.dequants();
    drop(tape);
    Ok(SeqOut {
        values,
        grads,
        dequants,
    })
}

/// Synthetic jobs for a dry run: `rows` sequences of `width` tokens (the config's allowed
/// ids, each row from its own offset), each scoring its last position and reading it for the
/// outside loss, so a dry run exercises every part of a step at that shape.
struct DryRows {
    tokens: Vec<Vec<u32>>,
    last: [u32; 1],
    targets: Vec<[u32; 1]>,
}

impl DryRows {
    fn new(spec: &Qwen35Spec, width: usize, rows: usize) -> Result<Self, StepError> {
        let one = dry_run_tokens(spec, width)?;
        let tokens: Vec<Vec<u32>> = (0..rows)
            .map(|r| (0..width).map(|i| one[(i + r) % width]).collect())
            .collect();
        let targets = tokens.iter().map(|t| [t[0]]).collect();
        Ok(Self {
            tokens,
            last: [(width - 1) as u32],
            targets,
        })
    }

    fn jobs(&self) -> Vec<SequenceJob<'_>> {
        self.tokens
            .iter()
            .zip(&self.targets)
            .map(|(tokens, target)| SequenceJob {
                tokens,
                rows: RowTargets {
                    positions: &self.last,
                    targets: target,
                    scale: 1.0,
                },
                hidden_at: &self.last,
            })
            .collect()
    }
}

/// One measurement of a pass of several rows ([`TapeStepProvider::batch_rows`]): a dry run of
/// `rows` sequences of `width` tokens under a child budget capped at the room the pre-flight's
/// cap leaves, and whether it fit. `peak_bytes` is the child budget's peak: what the pass charged
/// above what was live when it began (a refused pass's peak is where it stopped).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowFit {
    /// Width (`width`).
    pub width: usize,
    /// Rows (`rows`).
    pub rows: usize,
    /// Fits (`fits`).
    pub fits: bool,
    /// Peak bytes (`peak_bytes`).
    pub peak_bytes: u64,
    /// The child budget's cap: the pre-flight's cap less what was live.
    pub room_bytes: u64,
}

/// The most passes of [`TapeStepProvider::batch_rows`]'s search at one width: a bisection
/// over 1..=count takes at most `log2(count) + 1`, so 40 covers any `usize`.
const MAX_FIT_TRIES: usize = 40;

/// Device-resident `[1]` scalar tensors queued by [`StepProvider::accumulate_preference_pair`]
/// and read back in a single sync by [`StepProvider::finish_preference_step`].
struct PendingDpoPair {
    loss: Tensor,
    margin: Tensor,
    reward_chosen: Tensor,
    reward_rejected: Tensor,
    ref_chosen_logp: Tensor,
    ref_rejected_logp: Tensor,
    ref_forward_passes: u64,
}

/// The Qwen3.5 Tape tower, driven one sequence at a time. See the module docs.
pub struct TapeStepProvider<B: Backend> {
    backend: B,
    hooks: DeviceHooks<B>,
    spec: Qwen35Spec,
    prefix: String,
    tables: Qwen35Tables,
    widest: usize,
    trainable: Trainable,
    /// Every trainable tensor, in leaf order.
    leaves: Vec<Tensor>,
    /// AdamW's first and second moments of each leaf.
    moments: Vec<(Tensor, Tensor)>,
    /// The entry each leaf belongs to.
    leaf_entry: Vec<usize>,
    leaf_names: Vec<String>,
    /// The trainable entries and their leaves, in [`StepProvider::parameters`]
    /// order.
    entries: Vec<EntryMap>,
    /// Frozen base entries first, then the trainable entries.
    table: Vec<ParamSpec>,
    bank: AdapterBank,
    step: u64,
    activations: ActivationCheckpoint,
    chunk: CeChunk,
    base_id: BaseIdentity,
    preflighted: bool,
    /// The caller's choice of sequences per pass ([`StepProvider::batch_rows`]).
    row_batch: RowBatch,
    /// The bytes the last passing pre-flight planned against (its cap less the bytes held by
    /// others): what a pass of several rows must fit, measured by a dry run.
    pass_cap: Option<u64>,
    /// Per width, the most rows known to fit one pass and the fewest known not to.
    row_limits: BTreeMap<usize, (usize, Option<usize>)>,
    /// Every dry run of a pass of several rows, in the order they ran.
    row_fits: Vec<RowFit>,
    /// Passes of two or more sequences [`StepProvider::accumulate_batch`] has run.
    multi_row_passes: u64,
    base_report: BaseReport,
    /// Dequantisations of the sequences accumulated since the last `Overwrite`.
    dequants_pending: u64,
    /// [`TapeStepProvider::dequants_last_step`].
    dequants_last_step: u64,
    execution_policy: StepExecutionPolicy,
    captured_shape: Option<GraphStepShape>,
    device_optim_hook: Option<DeviceOptimHook<B>>,
    step_boundary_check_hook: Option<StepBoundaryCheckHook<B>>,
    graph_step_hook: Option<GraphStepHook<B>>,
    pending_dpo: Vec<PendingDpoPair>,
}

/// How many leaves each Hugging Face tensor of [`hf_tensors`] is made of:
/// `in_proj_qkv` and `conv1d` are three parts and `q_proj` two.
fn full_leaf_counts(spec: &Qwen35Spec) -> Vec<usize> {
    let mut counts = vec![1];
    for kind in &spec.layers {
        counts.push(1);
        match kind {
            Qwen35Mixer::GatedDeltaNet => counts.extend([3, 3, 1, 1, 1, 1, 1, 1, 1]),
            Qwen35Mixer::Attention => counts.extend([2, 1, 1, 1, 1, 1]),
        }
        counts.extend([1, 1, 1, 1]);
    }
    counts.push(1);
    counts
}

impl<B: Backend> TapeStepProvider<B> {
    /// A LoRA provider: the base frozen, `lora`'s adapters trained.
    ///
    /// Refused: a LoRA dropout other than 0, an adapter whose shape or dtype
    /// is not its target's, a target without a site and a site without a
    /// target, and any base [`place_hf_pinned`] refuses.
    pub fn open_lora(
        backend: B,
        hooks: DeviceHooks<B>,
        cfg: OpenConfig,
        lora: LoraInit,
    ) -> Result<Self, StepError> {
        Self::open_lora_from(backend, hooks, cfg, lora, BaseSource::Dense)
    }

    /// A LoRA provider over a resident packed base (MLX affine q8 or q4): the ten adapted linears
    /// stay packed on the backend and every linear over one dequantises it per use, so the dense
    /// weight is never held. Everything else is [`Self::open_lora`]'s, and a run is bit for bit
    /// the run `open_lora` makes over the base's dense twin (each packed weight dequantised once
    /// into bf16) with `linears = Bf16`.
    ///
    /// `cfg.base_path` is the packed file and `cfg.base_id` its identity, whose record must say
    /// [`crate::qwen35::adapters::QuantStorage::ResidentPacked`] with the file's width;
    /// `base_config` is the packed file's `config.json`; `cfg.linears` and `cfg.table` are the
    /// storage of the dense tensors. This is the explicit opt-in to a q4 base:
    /// the base is read by [`load_hf_affine_pinned`], and every refusal of it applies (a record
    /// that is not resident, a config without a quantization block or disagreeing with the
    /// record, another file, a quantised tensor outside the adapted kinds), as do the LoRA
    /// refusals of [`Self::open_lora`].
    ///
    /// The table's frozen entries are the base's Hugging Face tensors at their dense shapes; a
    /// packed weight is listed at [`StorageDtype::Bf16`], the dtype each use dequantises it to.
    /// How the base is held is [`Self::base_report`].
    pub fn open_lora_resident(
        backend: B,
        hooks: DeviceHooks<B>,
        cfg: OpenConfig,
        base_config: &JsonValue,
        lora: LoraInit,
    ) -> Result<Self, StepError> {
        Self::open_lora_from(backend, hooks, cfg, lora, BaseSource::Resident(base_config))
    }

    /// How the frozen base is held: storage, width and bytes.
    pub fn base_report(&self) -> BaseReport {
        self.base_report
    }

    /// The dequantisations of the last optimizer step: every `dequant_affine_bf16` the tapes of
    /// the sequences accumulated into that step issued, all summed (from its `Overwrite` to the
    /// step). 0 before the first step and for a dense base; the pre-flight's dry run is not
    /// counted.
    pub fn dequants_last_step(&self) -> u64 {
        self.dequants_last_step
    }

    fn open_lora_from(
        backend: B,
        hooks: DeviceHooks<B>,
        cfg: OpenConfig,
        lora: LoraInit,
        source: BaseSource<'_>,
    ) -> Result<Self, StepError> {
        let LoraInit {
            config,
            targets,
            adapters,
        } = lora;
        if config.dropout() != 0.0 {
            return Err(contract(format!(
                "LoRA dropout {} is not 0: no dropout stream is checkpointed, so the run could not \
                 resume",
                config.dropout()
            )));
        }
        if targets.is_empty() {
            return Err(contract("a LoRA provider needs at least one target"));
        }
        if adapters.sites().len() != targets.len() {
            return Err(contract(format!(
                "{} adapters for {} targets: every site needs a target and every target a site",
                adapters.sites().len(),
                targets.len()
            )));
        }
        let rank = config.rank();
        let mut seen = BTreeSet::new();
        let mut leaves = Vec::new();
        let mut entries = Vec::new();
        let mut trainable_specs = Vec::new();
        let mut leaf_names = Vec::new();
        let mut leaf_entry = Vec::new();
        for (index, target) in targets.iter().enumerate() {
            if !seen.insert(target.name.clone()) {
                return Err(contract(format!("{}: a duplicate target", target.name)));
            }
            let site = adapters
                .slot(target.layer, target.kind)
                .and_then(Option::as_ref)
                .ok_or_else(|| contract(format!("{}: the target has no adapter", target.name)))?;
            let expect_a = [rank, target.in_features];
            if site.a.shape() != expect_a || site.a.dtype() != DType::F32 {
                return Err(contract(format!(
                    "{}: A is {:?} {:?}, expected F32 {expect_a:?}",
                    target.name,
                    site.a.dtype(),
                    site.a.shape()
                )));
            }
            if site.b.len() != target.out_parts.len() {
                return Err(contract(format!(
                    "{}: {} B parts for {} output parts",
                    target.name,
                    site.b.len(),
                    target.out_parts.len()
                )));
            }
            for (b, &rows) in site.b.iter().zip(&target.out_parts) {
                if b.shape() != [rows, rank] || b.dtype() != DType::F32 {
                    return Err(contract(format!(
                        "{}: a B part is {:?} {:?}, expected F32 {:?}",
                        target.name,
                        b.dtype(),
                        b.shape(),
                        [rows, rank]
                    )));
                }
            }
            let module = target.module();
            let out_total: usize = target.out_parts.iter().sum();
            let a_name = lora_a_name(module);
            let b_name = lora_b_name(module);
            trainable_specs.push(ParamSpec::new(a_name.clone(), &expect_a));
            trainable_specs.push(ParamSpec::new(b_name.clone(), &[out_total, rank]));

            let start = leaves.len();
            leaves.push(crate::upload_host_tensor(&backend, &site.a).map_err(core_err)?);
            leaf_names.push(a_name);
            leaf_entry.push(entries.len());
            entries.push(EntryMap {
                leaves: start..start + 1,
                role: Role::LoraA,
            });
            let b_start = leaves.len();
            for (part, b) in site.b.iter().enumerate() {
                leaves.push(crate::upload_host_tensor(&backend, b).map_err(core_err)?);
                leaf_names.push(if site.b.len() == 1 {
                    b_name.clone()
                } else {
                    format!("{b_name}[{part}]")
                });
                leaf_entry.push(entries.len());
            }
            entries.push(EntryMap {
                leaves: b_start..leaves.len(),
                role: Role::LoraB { target: index },
            });
        }
        // The caller's handles must not keep an allocation shared: AdamW
        // writes the leaves in place.
        drop(adapters);

        let (base, packed) = match source {
            BaseSource::Dense => (load_base(&backend, &cfg)?.frozen_view(), false),
            BaseSource::Resident(config) => {
                // The resident loader reads the dense tensors on the host and places only the
                // packed parts; each dense tensor is uploaded here once, as `place_hf_pinned`
                // places a dense base, so no tape uploads it again per sequence. The host copy is
                // dropped as soon as its upload returns.
                let host = load_resident_base(&backend, &cfg, config)?;
                let placed = host
                    .try_map_base(&mut |t| crate::upload_host_tensor(&backend, t), &mut |q| {
                        Ok(q.clone())
                    })
                    .map_err(core_err)?;
                drop(host);
                (placed, true)
            }
        };
        if let Some(freeze) = &hooks.freeze {
            // A packed weight's scales and biases are frozen like any float tensor. Its codes
            // are U32 words, which a backend's freeze (a guard over float buffers: Metal's
            // `freeze_checked` takes F32 and Bf16 only) does not take.
            base.try_map_base(&mut |t| freeze(&backend, t), &mut |q| {
                for t in [q.scales(), q.biases()] {
                    freeze(&backend, t)?;
                }
                Ok(q.clone())
            })
            .map_err(core_err)?;
            backend.sync().map_err(core_err)?;
        }
        let base_report = BaseReport::of(&base).map_err(core_err)?;
        let mut table = Vec::new();
        for t in hf_tensors(&cfg.spec, &cfg.prefix) {
            let storage = match t.kind {
                HfKind::Table => storage_of(cfg.table)?,
                HfKind::Linear if packed && is_wrapped_tensor(&t.name) => StorageDtype::Bf16,
                HfKind::Linear => storage_of(cfg.linears)?,
                HfKind::Plain => StorageDtype::F32,
            };
            table.push(ParamSpec::frozen(t.name, &t.shape, storage));
        }
        table.extend(trainable_specs);
        Self::assemble(
            backend,
            hooks,
            cfg,
            Trainable::Lora {
                base,
                config,
                targets,
            },
            leaves,
            leaf_entry,
            leaf_names,
            entries,
            table,
            base_report,
        )
    }

    /// A provider that trains every base parameter, to compare against the
    /// tessl provider entry for entry. Its table is [`hf_tensors`]; it has no
    /// checkpoint (the adapter layout names LoRA entries) and needs an `F32`
    /// base, which AdamW writes in place.
    pub fn open_full(
        backend: B,
        hooks: DeviceHooks<B>,
        cfg: OpenConfig,
    ) -> Result<Self, StepError> {
        if cfg.linears != DType::F32 || cfg.table != DType::F32 {
            return Err(contract(
                "a full fine-tune updates the base in place and needs an F32 base",
            ));
        }
        let base = load_base(&backend, &cfg)?;
        let base_report = BaseReport::of(&base.frozen_view()).map_err(core_err)?;
        let template = base
            .try_map(&mut |_| Ok::<(), OjasError>(()))
            .map_err(core_err)?;
        let leaves: Vec<Tensor> = base.values().into_iter().cloned().collect();
        // The loaded tensors are the leaves now: drop the originals so each
        // allocation has one owner.
        drop(base);
        let hf = hf_tensors(&cfg.spec, &cfg.prefix);
        let counts = full_leaf_counts(&cfg.spec);
        if counts.len() != hf.len() || counts.iter().sum::<usize>() != leaves.len() {
            return Err(contract(format!(
                "{} leaves in {} entries do not match {} Hugging Face tensors",
                leaves.len(),
                counts.len(),
                hf.len()
            )));
        }
        let mut entries = Vec::with_capacity(hf.len());
        let mut table = Vec::with_capacity(hf.len());
        let mut leaf_names = Vec::with_capacity(leaves.len());
        let mut leaf_entry = Vec::with_capacity(leaves.len());
        let mut at = 0usize;
        for (t, &count) in hf.iter().zip(&counts) {
            for part in 0..count {
                leaf_names.push(if count == 1 {
                    t.name.clone()
                } else {
                    format!("{}[{part}]", t.name)
                });
                leaf_entry.push(entries.len());
            }
            entries.push(EntryMap {
                leaves: at..at + count,
                role: Role::Hf,
            });
            table.push(ParamSpec::new(t.name.clone(), &t.shape));
            at += count;
        }
        Self::assemble(
            backend,
            hooks,
            cfg,
            Trainable::Full { template },
            leaves,
            leaf_entry,
            leaf_names,
            entries,
            table,
            base_report,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble(
        backend: B,
        hooks: DeviceHooks<B>,
        cfg: OpenConfig,
        trainable: Trainable,
        leaves: Vec<Tensor>,
        leaf_entry: Vec<usize>,
        leaf_names: Vec<String>,
        entries: Vec<EntryMap>,
        table: Vec<ParamSpec>,
        base_report: BaseReport,
    ) -> Result<Self, StepError> {
        if cfg.widest == 0 {
            return Err(contract("the widest sequence is 0 tokens"));
        }
        let tables = Qwen35Tables::new_on(&cfg.spec, cfg.widest, &backend).map_err(core_err)?;
        // Each moment is made on the backend (`fill`): no host buffer is
        // zeroed, charged and uploaded beside it, so the open holds one copy
        // of every moment, not two. A backend without `fill` refuses here.
        let mut moments = Vec::with_capacity(leaves.len());
        for leaf in &leaves {
            let zeros = || backend.fill(leaf.shape(), DType::F32, 0.0);
            moments.push((zeros().map_err(core_err)?, zeros().map_err(core_err)?));
        }
        let bank_entries = leaves
            .iter()
            .zip(&leaf_names)
            .map(|(leaf, name)| BankEntry {
                name: name.clone(),
                shape: leaf.shape().to_vec(),
            })
            .collect();
        let bank = AdapterBank::new(bank_entries).map_err(bank_err)?;
        Ok(Self {
            backend,
            hooks,
            spec: cfg.spec,
            prefix: cfg.prefix,
            tables,
            widest: cfg.widest,
            trainable,
            leaves,
            moments,
            leaf_entry,
            leaf_names,
            entries,
            table,
            bank,
            step: 0,
            activations: cfg.activations,
            chunk: cfg.chunk,
            base_id: cfg.base_id,
            preflighted: false,
            row_batch: RowBatch::Auto,
            pass_cap: None,
            row_limits: BTreeMap::new(),
            row_fits: Vec::new(),
            multi_row_passes: 0,
            base_report,
            dequants_pending: 0,
            dequants_last_step: 0,
            execution_policy: StepExecutionPolicy::Eager,
            captured_shape: None,
            device_optim_hook: None,
            step_boundary_check_hook: None,
            graph_step_hook: None,
            pending_dpo: Vec::new(),
        })
    }

    /// Executes or returns backend.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// The activation-checkpoint choice the next step runs with.
    pub fn activations(&self) -> ActivationCheckpoint {
        self.activations
    }

    /// Change the activation-checkpoint choice of an open provider (memory for time; the
    /// gradients are the same bits, see [`ActivationCheckpoint`]). The pre-flight's pass was for
    /// the old choice, so the gate closes until [`TapeStepProvider::preflight`] passes again.
    pub fn set_activations(&mut self, activations: ActivationCheckpoint) {
        if activations != self.activations {
            self.activations = activations;
            self.preflighted = false;
            self.pass_cap = None;
            self.row_limits.clear();
            self.captured_shape = None;
        }
    }

    /// How many sequences of one width the next steps may run in one pass. [`RowBatch::Auto`]
    /// (the default) batches as many same-width rows as fit in the pre-flight budget.
    /// [`RowBatch::Off`] answers 1 for every width, so the loop runs the per-row path bit for bit.
    /// Anything else sums a pass's weight gradients over its rows at once (`ojas_core::step`,
    /// item 8): the values are the per-row path's to rounding, not its bits. A change forgets
    /// every measured fit.
    pub fn set_row_batch(&mut self, row_batch: RowBatch) {
        if row_batch != self.row_batch {
            self.row_batch = row_batch;
            self.row_limits.clear();
        }
    }

    /// The choice [`TapeStepProvider::set_row_batch`] made.
    pub fn row_batch(&self) -> RowBatch {
        self.row_batch
    }

    /// Every dry run [`StepProvider::batch_rows`] has made, in order: the shape, whether it fit,
    /// and what it charged.
    pub fn row_fits(&self) -> &[RowFit] {
        &self.row_fits
    }

    /// How many passes of two or more sequences have run (dry runs not counted): 0 means every
    /// step so far was the per-row path.
    pub fn multi_row_passes(&self) -> u64 {
        self.multi_row_passes
    }

    /// One dry run of `rows` sequences of `width` tokens as one pass, under a child budget of
    /// the backend's whose cap is `pass_cap` less what the backend's budget holds now (through
    /// [`DeviceHooks::rebind`]), into a scratch bank. A capacity refusal is "does not fit"; any
    /// other failure is returned.
    fn measure_pass(
        &mut self,
        width: usize,
        rows: usize,
        pass_cap: u64,
    ) -> Result<bool, StepError> {
        let rebind = self.hooks.rebind.as_ref().ok_or_else(|| {
            StepError::Unsupported(
                "measuring a pass of several rows needs DeviceHooks::rebind to charge a child \
                 budget; without it nothing would be measured"
                    .into(),
            )
        })?;
        let dry = DryRows::new(&self.spec, width, rows)?;
        let jobs = dry.jobs();
        for job in &jobs {
            check_config_limits(&self.spec, job)?;
        }
        let parent = self.backend.budget();
        let live = parent.live_bytes().map_err(core_err)?;
        let room = pass_cap.saturating_sub(live);
        let child = parent.child(room);
        let scratch = rebind(&self.backend, child.clone());
        let seq = self.seq();
        let mut zero =
            |_: &[u32], h: &[f32]| -> Result<Vec<f32>, StepError> { Ok(vec![0.0; h.len()]) };
        let ran =
            run_pass(&scratch, &seq, PassMode::Unpacked(&jobs), Some(&mut zero)).and_then(|out| {
                let mut bank = AdapterBank::new(self.bank.entries().to_vec())
                    .map_err(|e| Fail::Core(bank_to_ojas(e)))?;
                for (i, g) in out.grads.into_iter().enumerate() {
                    fold_grad(&mut bank, &scratch, i, BankMode::Overwrite, g)
                        .map_err(|e| Fail::Core(bank_to_ojas(e)))?;
                }
                Ok(())
            });
        drop(scratch);
        let fits = match ran {
            Ok(()) => true,
            Err(Fail::Core(OjasError::CapacityExceeded { .. })) => false,
            Err(Fail::Core(OjasError::OutOfRange {
                op: "Budget::try_reserve",
                ..
            })) => false,
            Err(other) => return Err(other.into_step()),
        };
        self.row_fits.push(RowFit {
            width,
            rows,
            fits,
            peak_bytes: child.peak_bytes(),
            room_bytes: room,
        });
        Ok(fits)
    }

    /// The most rows of `width`, at most `want`, that one pass fits under `pass_cap`: one row
    /// is the per-row step the pre-flight admitted; above it a bisection between the most rows
    /// known to fit and the fewest known not to, each probe a dry run ([`Self::measure_pass`]),
    /// remembered per width. `exact` measures `want` alone and answers it or the most known to
    /// fit below it.
    fn fit_rows(
        &mut self,
        width: usize,
        want: usize,
        pass_cap: u64,
        exact: bool,
    ) -> Result<usize, StepError> {
        let (mut lo, mut hi) = self.row_limits.get(&width).copied().unwrap_or((1, None));
        let mut tries = 0usize;
        loop {
            let top = hi.map_or(want, |h| want.min(h - 1));
            if lo >= top || (exact && top < want) {
                break;
            }
            let probe = if exact || lo + 1 == top {
                top
            } else if hi.is_none() {
                want
            } else {
                lo + (top - lo).div_ceil(2)
            };
            tries += 1;
            if tries > MAX_FIT_TRIES {
                return Err(StepError::Backend(format!(
                    "the pass search at {width} tokens ran {MAX_FIT_TRIES} dry runs without \
                     settling ({lo} fit, {hi:?} did not)"
                )));
            }
            if self.measure_pass(width, probe, pass_cap)? {
                lo = probe;
            } else {
                hi = Some(probe);
            }
            if exact {
                break;
            }
        }
        self.row_limits.insert(width, (lo, hi));
        Ok(lo.min(want))
    }

    /// The current execution policy ([`StepExecutionPolicy::Eager`] by default).
    pub fn execution_policy(&self) -> StepExecutionPolicy {
        self.execution_policy
    }

    /// Opt in to fixed-shape graph capture or switch back to eager execution.
    /// Changing the policy invalidates any previously recorded capture shape.
    pub fn set_execution_policy(&mut self, policy: StepExecutionPolicy) {
        if policy != self.execution_policy {
            self.execution_policy = policy;
            self.captured_shape = None;
        }
    }

    /// Invalidate any recorded fixed capture shape (for example after an explicit
    /// sequence-length reconfiguration between runs).
    pub fn invalidate_graphs(&mut self) {
        self.captured_shape = None;
    }

    /// Install an opt-in device-side optimizer hook (grad norm, clip-scale,
    /// multi-tensor in-place AdamW, and step-boundary finiteness check on device).
    pub fn set_device_optim_hook(&mut self, hook: Option<DeviceOptimHook<B>>) {
        self.device_optim_hook = hook;
    }

    /// Install an opt-in step-boundary finiteness check hook, called before
    /// committing `step += 1`.
    pub fn set_step_boundary_check_hook(&mut self, hook: Option<StepBoundaryCheckHook<B>>) {
        self.step_boundary_check_hook = hook;
    }

    /// Install an opt-in fixed-shape graph capture/replay hook.
    pub fn set_graph_step_hook(&mut self, hook: Option<GraphStepHook<B>>) {
        self.graph_step_hook = hook;
        self.captured_shape = None;
    }

    /// The gradient bank, per trainable leaf: the seam for a caller that adds
    /// a gradient the tape did not produce, and for tests that poison one.
    pub fn bank(&self) -> &AdapterBank {
        &self.bank
    }

    /// Executes or returns bank mut.
    pub fn bank_mut(&mut self) -> &mut AdapterBank {
        &mut self.bank
    }

    /// Number of trainable tensors (a fused `B` counts once per part).
    pub fn leaf_count(&self) -> usize {
        self.leaves.len()
    }

    fn accumulate_into_bank(
        &mut self,
        job: &SequenceJob<'_>,
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
        allow_negative_scale: bool,
    ) -> Result<f64, StepError> {
        self.require_ready()?;
        if allow_negative_scale {
            job.validate_signed(self.spec.vocab)?;
        } else {
            job.validate(self.spec.vocab)?;
        }
        check_config_limits(&self.spec, job)?;
        if job.tokens.len() > self.widest {
            return Err(contract(format!(
                "a sequence of {} tokens is wider than the {} the tables were built for",
                job.tokens.len(),
                self.widest
            )));
        }
        if let StepExecutionPolicy::GraphCapture(_) = self.execution_policy {
            if external.is_some() {
                return Err(core_err(OjasError::Unsupported {
                    op: "TapeStepProvider::graph_capture",
                    detail: "external host hidden-gradient callbacks are not supported under \
                             StepExecutionPolicy::GraphCapture; select StepExecutionPolicy::Eager"
                        .to_string(),
                }));
            }
            if job.rows.scale <= 0.0 || job.rows.positions.is_empty() {
                return Err(core_err(OjasError::Unsupported {
                    op: "TapeStepProvider::graph_capture",
                    detail:
                        "non-positive-scale or empty-row micro-batches are not supported under \
                             StepExecutionPolicy::GraphCapture; select StepExecutionPolicy::Eager"
                            .to_string(),
                }));
            }
            let shape = GraphStepShape {
                seq_len: job.tokens.len(),
                supervised_rows: job.rows.positions.len(),
            };
            if let Some(expected) = self.captured_shape {
                if expected != shape {
                    return Err(core_err(OjasError::Unsupported {
                        op: "TapeStepProvider::graph_capture",
                        detail: format!(
                            "dynamic sequence length or variable-shape micro-batch \
                             (got seq_len={}, supervised_rows={}; captured seq_len={}, \
                             supervised_rows={}) is refused under StepExecutionPolicy::GraphCapture \
                             (no silent fallback to eager); select StepExecutionPolicy::Eager for \
                             dynamic shapes",
                            shape.seq_len,
                            shape.supervised_rows,
                            expected.seq_len,
                            expected.supervised_rows,
                        ),
                    }));
                }
            }
            let Some(mut hook) = self.graph_step_hook.take() else {
                return Err(core_err(OjasError::Unsupported {
                    op: "TapeStepProvider::graph_capture",
                    detail: "StepExecutionPolicy::GraphCapture was requested without a backend \
                             graph capture hook; select StepExecutionPolicy::Eager for eager \
                             execution"
                        .to_string(),
                }));
            };
            self.captured_shape = Some(shape);
            let backend_ref = &self.backend;
            let seq = Seq {
                spec: &self.spec,
                tables: &self.tables,
                trainable: &self.trainable,
                leaves: &self.leaves,
                activations: self.activations,
                chunk: self.chunk,
            };
            let bank = &mut self.bank;
            let result = hook(backend_ref, shape, mode, job, &mut || {
                let out = run_pass(backend_ref, &seq, PassMode::Unpacked(&[*job]), None)
                    .map_err(Fail::into_step)?;
                for (i, grad) in out.grads.into_iter().enumerate() {
                    if let Err(e) = fold_grad(bank, backend_ref, i, mode, grad) {
                        bank.clear();
                        return Err(bank_err(e));
                    }
                }
                Ok(out.values.first().copied().unwrap_or(0.0))
            });
            self.graph_step_hook = Some(hook);
            return result;
        }
        let out = run_pass(
            &self.backend,
            &self.seq(),
            PassMode::Unpacked(&[*job]),
            external,
        )
        .map_err(Fail::into_step)?;
        self.fold_pass(out.grads, out.dequants, mode)?;
        Ok(out.values.first().copied().unwrap_or(0.0))
    }

    /// Fold a pass's leaf gradients into the bank under `mode`, counting the pass's
    /// dequantisations toward the step being accumulated.
    fn fold_pass(
        &mut self,
        grads: Vec<LeafGrad>,
        dequants: u64,
        mode: BankMode,
    ) -> Result<(), StepError> {
        if mode == BankMode::Overwrite {
            self.dequants_pending = 0;
        }
        self.dequants_pending += dequants;
        for (i, grad) in grads.into_iter().enumerate() {
            if let Err(e) = fold_grad(&mut self.bank, &self.backend, i, mode, grad) {
                // A half-written bank must not look complete.
                self.bank.clear();
                return Err(bank_err(e));
            }
        }
        Ok(())
    }

    /// [`StepProvider::accumulate_batch`] for a pass of two or more: every job checked as
    /// `accumulate` checks it, the pass admitted by [`StepProvider::batch_rows`]'s measure, then
    /// one [`run_pass`] and one fold.
    fn accumulate_pass(
        &mut self,
        jobs: &[SequenceJob<'_>],
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<Vec<f64>, StepError> {
        self.require_ready()?;
        let width = check_batch(jobs)?;
        for job in jobs {
            job.validate(self.spec.vocab)?;
            check_config_limits(&self.spec, job)?;
        }
        if width > self.widest {
            return Err(contract(format!(
                "a sequence of {width} tokens is wider than the {} the tables were built for",
                self.widest
            )));
        }
        let admitted = self.batch_rows(width, jobs.len())?;
        if admitted < jobs.len() {
            return Err(contract(format!(
                "a pass of {} sequences of {width} tokens was asked for and {admitted} are \
                 admitted (row batch {}); a pass is never run with fewer",
                jobs.len(),
                self.row_batch.as_string()
            )));
        }
        let out = run_pass(
            &self.backend,
            &self.seq(),
            PassMode::Unpacked(jobs),
            external,
        )
        .map_err(Fail::into_step)?;
        self.fold_pass(out.grads, out.dequants, mode)?;
        self.multi_row_passes += 1;
        Ok(out.values)
    }

    fn accumulate_packed_into_bank(
        &mut self,
        job: &PackedSequenceJob<'_>,
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<f64, StepError> {
        self.require_ready()?;
        job.validate(self.spec.vocab)?;
        check_packed_config_limits(&self.spec, job)?;
        let widest = job.max_segment_len();
        if widest > self.widest {
            return Err(contract(format!(
                "a packed segment of {widest} tokens is wider than the {} the tables were built for",
                self.widest
            )));
        }
        let out = run_pass(&self.backend, &self.seq(), PassMode::Packed(job), external)
            .map_err(Fail::into_step)?;
        self.fold_pass(out.grads, out.dequants, mode)?;
        Ok(out.values.into_iter().next().unwrap_or(0.0))
    }

    fn seq(&self) -> Seq<'_> {
        Seq {
            spec: &self.spec,
            tables: &self.tables,
            trainable: &self.trainable,
            leaves: &self.leaves,
            activations: self.activations,
            chunk: self.chunk,
        }
    }

    fn require_ready(&self) -> Result<(), StepError> {
        if self.backend.id() != BackendId::Cpu && !self.preflighted {
            return Err(contract(format!(
                "the {:?} backend has not passed the memory pre-flight: call preflight() before the \
                 first step",
                self.backend.id()
            )));
        }
        Ok(())
    }

    fn host(&self, t: &Tensor) -> Result<Vec<f32>, StepError> {
        let (mut collected, _) =
            ojas_core::lend(&self.backend, &[t], CollectF32(Vec::with_capacity(1)))
                .map_err(core_err)?;
        collected
            .0
            .pop()
            .ok_or_else(|| contract("lend returned no tensor window"))
    }

    fn device_tensor(&self, values: &[f32], shape: &[usize]) -> Result<Tensor, StepError> {
        ojas_core::upload_from(
            &self.backend,
            shape,
            DType::F32,
            VecF32Source(values.to_vec()),
        )
        .map(|(t, _)| t)
        .map_err(core_err)
    }

    /// One entry's values (or moments) from its leaves' host copies: a fused
    /// `B` from its parts, everything else concatenated.
    fn fuse(&self, role: Role, parts: Vec<Vec<f32>>) -> Vec<f32> {
        match (role, &self.trainable) {
            (
                Role::LoraB { target },
                Trainable::Lora {
                    config, targets, ..
                },
            ) => targets[target].fuse_b(&self.spec, &parts, config.rank()),
            _ => parts.concat(),
        }
    }

    fn trainable_specs(&self) -> impl Iterator<Item = &ParamSpec> {
        self.table.iter().filter(|p| p.trainable)
    }

    /// Every LoRA entry with its values and both moments, `B` fused.
    fn host_entries(&self) -> Result<Vec<AdapterEntry>, StepError> {
        if !matches!(self.trainable, Trainable::Lora { .. }) {
            return Err(StepError::Unsupported(
                "only the LoRA provider has adapter entries".into(),
            ));
        }
        let leaf_count: usize = self.entries.iter().map(|e| e.leaves.len()).sum();
        let mut refs: Vec<&Tensor> = Vec::with_capacity(leaf_count * 3);
        for e in &self.entries {
            for i in e.leaves.clone() {
                refs.push(&self.leaves[i]);
                refs.push(&self.moments[i].0);
                refs.push(&self.moments[i].1);
            }
        }
        let (collected, _) = ojas_core::lend(
            &self.backend,
            &refs,
            CollectF32(Vec::with_capacity(refs.len())),
        )
        .map_err(core_err)?;
        let mut iter = collected.0.into_iter();
        self.entries
            .iter()
            .zip(self.trainable_specs())
            .map(|(e, spec)| {
                let n = e.leaves.len();
                let (mut values, mut m1, mut m2) = (
                    Vec::with_capacity(n),
                    Vec::with_capacity(n),
                    Vec::with_capacity(n),
                );
                for _ in 0..n {
                    values.push(iter.next().ok_or_else(|| {
                        contract("lend returned fewer leaf values than requested")
                    })?);
                    m1.push(iter.next().ok_or_else(|| {
                        contract("lend returned fewer first moments than requested")
                    })?);
                    m2.push(iter.next().ok_or_else(|| {
                        contract("lend returned fewer second moments than requested")
                    })?);
                }
                Ok(AdapterEntry {
                    name: spec.name.clone(),
                    shape: spec.shape.clone(),
                    values: self.fuse(e.role, values),
                    moment1: self.fuse(e.role, m1),
                    moment2: self.fuse(e.role, m2),
                })
            })
            .collect()
    }

    /// Both AdamW moments of every trainable entry, in table order, `B`
    /// fused (LoRA provider).
    pub fn read_moments(&mut self) -> Result<HostMoments, StepError> {
        Ok(self
            .host_entries()?
            .into_iter()
            .map(|e| (e.moment1, e.moment2))
            .collect())
    }

    /// The bank's gradient of every trainable entry, in table order, `B`
    /// fused (LoRA provider): what the next `adamw_step` would apply before
    /// the clip scale.
    pub fn read_gradients(&self) -> Result<Vec<Vec<f32>>, StepError> {
        if !matches!(self.trainable, Trainable::Lora { .. }) {
            return Err(StepError::Unsupported(
                "only the LoRA provider reads fused gradients".into(),
            ));
        }
        self.entries
            .iter()
            .map(|e| {
                let mut parts = Vec::new();
                for i in e.leaves.clone() {
                    parts.push(self.host(&self.bank.grad_on(&self.backend, i).map_err(bank_err)?)?);
                }
                Ok(self.fuse(e.role, parts))
            })
            .collect()
    }

    /// Export the current LoRA configuration, targets, and host `F32` adapter
    /// sites charged to `budget`, ready for [`Qwen35Lora::merge_bf16`].
    #[allow(clippy::type_complexity)]
    pub fn export_lora(
        &self,
        budget: &Budget,
    ) -> Result<(LoraConfig, Vec<LoraTarget>, Qwen35Lora<LoraSite<Tensor>>), StepError> {
        let Trainable::Lora {
            config, targets, ..
        } = &self.trainable
        else {
            return Err(StepError::Unsupported(
                "only the LoRA provider exports adapters".into(),
            ));
        };
        let mut adapters = Qwen35Lora::empty(&self.spec);
        for (idx, target) in targets.iter().enumerate() {
            let a_entry = &self.entries[2 * idx];
            let b_entry = &self.entries[2 * idx + 1];
            let a_leaf = &self.leaves[a_entry.leaves.start];
            let a_vals = self.host(a_leaf)?;
            let a = Tensor::from_f32(&a_vals, a_leaf.shape(), budget).map_err(core_err)?;
            let mut b = Vec::with_capacity(b_entry.leaves.len());
            for i in b_entry.leaves.clone() {
                let leaf = &self.leaves[i];
                let vals = self.host(leaf)?;
                b.push(Tensor::from_f32(&vals, leaf.shape(), budget).map_err(core_err)?);
            }
            let slot = adapters
                .slot_mut(target.layer, target.kind)
                .ok_or_else(|| contract(format!("{}: target has no adapter slot", target.name)))?;
            *slot = Some(LoraSite { a, b });
        }
        Ok((*config, targets.clone(), adapters))
    }

    /// The memory pre-flight: plan the run's widest bucket against
    /// `calibration` and `cap_bytes` ([`preflight::plan`]), then run one real
    /// step at that bucket's width under a child budget of the backend's
    /// ([`preflight::dry_run`], through [`DeviceHooks::rebind`]) into a scratch
    /// bank, and refuse with the shape if either does not fit. A pass is what
    /// lets [`StepProvider::accumulate`] run on a device backend.
    ///
    /// `widest_tokens` is the widest sequence of the run; it is rounded up to
    /// `buckets` and must not exceed the width the provider was opened for.
    /// `external_live_bytes` is device memory held by someone else that the
    /// calibrated peak does not contain. The dry run scores one row and reads
    /// one hidden position, with a zero outside gradient, so it exercises
    /// every part of a step but allocates what the widest sequence does.
    /// Without a rebind hook the dry run could measure nothing, so the
    /// pre-flight refuses rather than pass unmeasured. The dry run sees only
    /// what the rebound backend charges to the budget the hook is handed
    /// ([`preflight::dry_run`]): an allocation made through the original
    /// backend, or by a hook that ignores its budget, is invisible to the
    /// measured peak and the pre-flight still passes.
    pub fn preflight(
        &mut self,
        calibration: &Calibration,
        widest_tokens: usize,
        buckets: &[u64],
        cap_bytes: u64,
        external_live_bytes: u64,
    ) -> Result<preflight::Plan, StepError> {
        // A pass is for one plan: a later pre-flight that refuses must not
        // leave the gate open on an earlier pass.
        self.preflighted = false;
        let tokens = i64::try_from(widest_tokens)
            .map_err(|_| contract(format!("{widest_tokens} tokens do not fit i64")))?;
        self.pass_cap = None;
        self.row_limits.clear();
        let plan = preflight::plan(calibration, tokens, buckets, cap_bytes, external_live_bytes)
            .map_err(preflight_err)?;
        let bucket = usize::try_from(plan.bucket)
            .map_err(|_| contract(format!("bucket {} does not fit usize", plan.bucket)))?;
        if bucket > self.widest {
            return Err(contract(format!(
                "the planned bucket of {bucket} tokens is wider than the {} tokens the tables were \
                 built for",
                self.widest
            )));
        }
        if let Some(max) = self.spec.max_positions {
            if bucket > max {
                return Err(contract(format!(
                    "the planned bucket of {bucket} tokens is longer than max_position_embeddings \
                     {max}"
                )));
            }
        }
        let rebind = self.hooks.rebind.as_ref().ok_or_else(|| {
            StepError::Unsupported(
                "the pre-flight's dry run needs DeviceHooks::rebind to charge a child budget; \
                 without it nothing would be measured"
                    .into(),
            )
        })?;
        let tokens = dry_run_tokens(&self.spec, bucket)?;
        let last = [(bucket - 1) as u32];
        let target = [tokens[0]];
        let seq = self.seq();
        let job = SequenceJob {
            tokens: &tokens,
            rows: RowTargets {
                positions: &last,
                targets: &target,
                scale: 1.0,
            },
            hidden_at: &last,
        };
        check_config_limits(&self.spec, &job)?;
        preflight::dry_run(
            &self.backend,
            i64::try_from(bucket).unwrap_or(i64::MAX),
            cap_bytes,
            external_live_bytes,
            |budget| {
                let scratch = rebind(&self.backend, budget.clone());
                let mut zero = |_: &[u32], h: &[f32]| -> Result<Vec<f32>, StepError> {
                    Ok(vec![0.0; h.len()])
                };
                let out = run_pass(&scratch, &seq, PassMode::Unpacked(&[job]), Some(&mut zero))
                    .map_err(Fail::into_ojas)?;
                let mut bank =
                    AdapterBank::new(self.bank.entries().to_vec()).map_err(bank_to_ojas)?;
                for (i, g) in out.grads.into_iter().enumerate() {
                    fold_grad(&mut bank, &scratch, i, BankMode::Overwrite, g)
                        .map_err(bank_to_ojas)?;
                }
                Ok(out.values.first().copied().unwrap_or(0.0))
            },
        )
        .map_err(preflight_err)?;
        self.preflighted = true;
        self.pass_cap = Some(cap_bytes.saturating_sub(external_live_bytes));
        Ok(plan)
    }

    fn score_forward_inner(
        &mut self,
        job: &SequenceJob<'_>,
        adapters: AdapterMode,
        extract_hidden: bool,
    ) -> Result<ForwardScore, StepError> {
        if adapters == AdapterMode::Disabled && matches!(self.trainable, Trainable::Full { .. }) {
            return Err(StepError::Unsupported(
                "adapter-disabled forward scoring requires Trainable::Lora; Trainable::Full has \
                 no separate adapters to toggle"
                    .into(),
            ));
        }
        if let StepExecutionPolicy::GraphCapture(_) = self.execution_policy {
            return Err(StepError::Unsupported(
                "forward-only scoring is not supported under StepExecutionPolicy::GraphCapture; \
                 select StepExecutionPolicy::Eager"
                    .into(),
            ));
        }
        self.require_ready()?;
        job.validate(self.spec.vocab)?;
        check_config_limits(&self.spec, job)?;
        if job.tokens.len() > self.widest {
            return Err(contract(format!(
                "a sequence of {} tokens is wider than the {} the tables were built for",
                job.tokens.len(),
                self.widest
            )));
        }
        run_score_forward(&self.backend, &self.seq(), job, adapters, extract_hidden)
            .map_err(Fail::into_step)
    }
}

/// One AdamW entry per leaf, each with its entry's learning rate and weight
/// decay. Takes the provider's fields separately so the caller can keep
/// borrowing its backend.
#[allow(clippy::too_many_arguments)]
fn adamw_batch<'a>(
    leaves: &'a mut [Tensor],
    moments: &'a mut [(Tensor, Tensor)],
    grads: &'a [Tensor],
    names: &'a [String],
    leaf_entry: &'a [usize],
    hyper: &AdamWConfig,
    lr_scale: &[f64],
    weight_decay: &[f64],
) -> Vec<AdamWEntry<'a>> {
    leaves
        .iter_mut()
        .zip(moments.iter_mut())
        .zip(grads)
        .zip(names)
        .zip(leaf_entry)
        .map(|((((param, (m1, m2)), grad), name), &entry)| AdamWEntry {
            name: name.as_str(),
            param,
            grad,
            moment1: m1,
            moment2: m2,
            config: AdamWConfig {
                lr: hyper.lr * lr_scale[entry],
                beta1: hyper.beta1,
                beta2: hyper.beta2,
                eps: hyper.eps,
                weight_decay: weight_decay[entry],
                grad_scale: 1.0,
            },
        })
        .collect()
}

/// The pinned base, decoded straight onto `backend` ([`place_hf_pinned`]): on the CPU and on
/// Metal each tensor is written once into its own storage and no host tower exists; on a backend
/// without that route each is staged on the host one at a time and uploaded, so the open holds
/// the device tower plus one tensor at most.
///
/// A pin or header failure is the checkpoint's ([`adapter_err`]). A failure while reading or
/// placing a tensor (a short read, a device allocation, a budget refusal on the backend) is the
/// backend's or the base file's, not the adapter checkpoint's, so it is reported as
/// [`core_err`] reports any backend error.
///
/// With [`OpenConfig::base_file`] set, the handle's path must be `cfg.base_path` (compared as
/// given, never resolved) and the pin is checked against it ([`place_hf_hashed`]); a handle
/// opened from any other path is the checkpoint's [`AdapterError::InvalidField`].
fn load_base<B: Backend>(backend: &B, cfg: &OpenConfig) -> Result<Qwen35Params<Tensor>, StepError> {
    match &cfg.base_file {
        None => place_hf_pinned(
            backend,
            &cfg.spec,
            &cfg.base_path,
            &cfg.base_id,
            &cfg.prefix,
            cfg.linears,
            cfg.table,
        ),
        Some(file) if file.path() != cfg.base_path.as_path() => Err(AdapterError::InvalidField {
            field: "base_file",
            detail: format!(
                "the hashed handle was opened from {}, not the base path {}",
                file.path().display(),
                cfg.base_path.display()
            ),
        }),
        Some(file) => place_hf_hashed(
            backend,
            &cfg.spec,
            file,
            &cfg.base_id,
            &cfg.prefix,
            cfg.linears,
            cfg.table,
        ),
    }
    .map_err(|e| match e {
        AdapterError::Core(e) => core_err(e),
        other => adapter_err(other),
    })
}

/// [`load_base`] of a resident packed base ([`load_hf_affine_pinned`]), charged to the backend's
/// budget, with the same error mapping.
fn load_resident_base<B: Backend>(
    backend: &B,
    cfg: &OpenConfig,
    config: &JsonValue,
) -> Result<Qwen35Params<Tensor, FrozenWeight<Tensor>>, StepError> {
    // The resident loader opens and hashes `base_path` itself; a handle hashed by the caller
    // ([`OpenConfig::base_file`]) is refused rather than set aside unread.
    if cfg.base_file.is_some() {
        return Err(adapter_err(AdapterError::InvalidField {
            field: "base_file",
            detail: "a resident base is opened and hashed from base_path; a pre-hashed handle \
                     is taken only by a dense base"
                .to_string(),
        }));
    }
    load_hf_affine_pinned(
        &cfg.spec,
        &cfg.base_path,
        &cfg.base_id,
        config,
        &cfg.prefix,
        cfg.linears,
        cfg.table,
        backend.budget(),
        backend,
    )
    .map_err(|e| match e {
        AdapterError::Core(e) => core_err(e),
        other => adapter_err(other),
    })
}

impl<B: Backend> StepProvider for TapeStepProvider<B> {
    fn parameters(&self) -> &[ParamSpec] {
        &self.table
    }

    fn hidden_size(&self) -> usize {
        self.spec.hidden
    }

    fn vocab_size(&self) -> usize {
        self.spec.vocab
    }

    fn accumulate(
        &mut self,
        job: &SequenceJob<'_>,
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<f64, StepError> {
        let result = self.accumulate_into_bank(job, mode, external, false);
        if result.is_err() && mode == BankMode::Overwrite {
            // A refused first sequence of a step must not leave the previous
            // sum for the following `Add`s to extend (the bank's own rule for
            // a refused `Overwrite`, held here for every refusal).
            self.bank.clear();
        }
        result
    }

    fn score_forward(
        &mut self,
        job: &SequenceJob<'_>,
        adapters: AdapterMode,
    ) -> Result<f64, StepError> {
        self.score_forward_inner(job, adapters, false)
            .map(|out| out.loss_sum)
    }

    fn score_forward_hidden(
        &mut self,
        job: &SequenceJob<'_>,
        adapters: AdapterMode,
    ) -> Result<ForwardScore, StepError> {
        self.score_forward_inner(job, adapters, true)
    }

    fn accumulate_signed(
        &mut self,
        job: &SequenceJob<'_>,
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<f64, StepError> {
        let result = self.accumulate_into_bank(job, mode, external, true);
        if result.is_err() && mode == BankMode::Overwrite {
            self.bank.clear();
        }
        result
    }

    fn supports_device_dpo(&self) -> bool {
        matches!(self.trainable, Trainable::Lora { .. })
            && matches!(self.execution_policy, StepExecutionPolicy::Eager)
    }

    fn accumulate_preference_pair(
        &mut self,
        pair: &PreferencePairJob<'_>,
        mode: BankMode,
    ) -> Result<(), StepError> {
        if !self.supports_device_dpo() {
            return Err(StepError::Unsupported(
                "on-device preference-pair accumulation requires Trainable::Lora and \
                 StepExecutionPolicy::Eager"
                    .into(),
            ));
        }
        let result = (|| -> Result<(), StepError> {
            self.require_ready()?;
            pair.validate(self.spec.vocab)?;
            check_config_limits(&self.spec, &pair.chosen)?;
            check_config_limits(&self.spec, &pair.rejected)?;
            if pair.chosen.tokens.len() > self.widest || pair.rejected.tokens.len() > self.widest {
                return Err(contract(format!(
                    "preference pair sequence lengths ({}, {}) exceed widest {}",
                    pair.chosen.tokens.len(),
                    pair.rejected.tokens.len(),
                    self.widest
                )));
            }
            if mode == BankMode::Overwrite {
                self.pending_dpo.clear();
                self.dequants_pending = 0;
            }
            let budget = self.backend.budget().clone();
            let seq = self.seq();

            // 1. Reference log-probs on device (cache upload or AdapterMode::Disabled).
            let (ref_c_lp, ref_r_lp, ref_passes) = match pair.cached_ref_logps {
                Some((rc, rr)) => {
                    let rc_t = self
                        .backend
                        .upload(&Tensor::from_f32(&[rc as f32], &[1], &budget).map_err(core_err)?)
                        .map_err(core_err)?;
                    let rr_t = self
                        .backend
                        .upload(&Tensor::from_f32(&[rr as f32], &[1], &budget).map_err(core_err)?)
                        .map_err(core_err)?;
                    (rc_t, rr_t, 0u64)
                }
                None => {
                    let rc_t = run_score_forward_device(
                        &self.backend,
                        &seq,
                        &pair.chosen,
                        AdapterMode::Disabled,
                    )
                    .map_err(Fail::into_step)?;
                    let rr_t = run_score_forward_device(
                        &self.backend,
                        &seq,
                        &pair.rejected,
                        AdapterMode::Disabled,
                    )
                    .map_err(Fail::into_step)?;
                    (rc_t, rr_t, 2u64)
                }
            };

            // 2. Policy log-probs on device (AdapterMode::Enabled, no sync).
            let pol_c_lp =
                run_score_forward_device(&self.backend, &seq, &pair.chosen, AdapterMode::Enabled)
                    .map_err(Fail::into_step)?;
            let pol_r_lp =
                run_score_forward_device(&self.backend, &seq, &pair.rejected, AdapterMode::Enabled)
                    .map_err(Fail::into_step)?;

            // 3. On-device DPO margin, softplus(-margin) loss, and sigmoid(-margin) weights.
            let beta_f32 = pair.beta as f32;
            let diff_c = self
                .backend
                .sub_forward(&pol_c_lp, &ref_c_lp)
                .map_err(core_err)?;
            let diff_r = self
                .backend
                .sub_forward(&pol_r_lp, &ref_r_lp)
                .map_err(core_err)?;
            let reward_chosen = self
                .backend
                .scale_forward(&diff_c, beta_f32)
                .map_err(core_err)?;
            let reward_rejected = self
                .backend
                .scale_forward(&diff_r, beta_f32)
                .map_err(core_err)?;
            let margin = self
                .backend
                .sub_forward(&reward_chosen, &reward_rejected)
                .map_err(core_err)?;
            let neg_margin = self
                .backend
                .scale_forward(&margin, -1.0)
                .map_err(core_err)?;
            let loss = self
                .backend
                .softplus_forward(&neg_margin)
                .map_err(core_err)?;
            let sig_neg_margin = self
                .backend
                .sigmoid_forward(&neg_margin)
                .map_err(core_err)?;

            let n_c = pair.chosen.rows.positions.len() as f64;
            let n_r = pair.rejected.rows.positions.len() as f64;
            let chosen_coeff = (pair.beta * n_c / (pair.accum as f64)) as f32;
            let rejected_coeff = -(pair.beta * n_r / (pair.accum as f64)) as f32;
            let ce_w_c = self
                .backend
                .scale_forward(&sig_neg_margin, chosen_coeff)
                .map_err(core_err)?;
            let ce_w_r = self
                .backend
                .scale_forward(&sig_neg_margin, rejected_coeff)
                .map_err(core_err)?;

            // 4. Sequential single-sequence chosen then rejected backward (no sync).
            let (chosen_grads, chosen_dq) =
                run_dpo_weighted_backward(&self.backend, &seq, &pair.chosen, ce_w_c)
                    .map_err(Fail::into_step)?;
            let (rejected_grads, rejected_dq) =
                run_dpo_weighted_backward(&self.backend, &seq, &pair.rejected, ce_w_r)
                    .map_err(Fail::into_step)?;

            for (i, g) in chosen_grads.into_iter().enumerate() {
                fold_grad(&mut self.bank, &self.backend, i, mode, g).map_err(bank_err)?;
            }
            for (i, g) in rejected_grads.into_iter().enumerate() {
                fold_grad(&mut self.bank, &self.backend, i, BankMode::Add, g).map_err(bank_err)?;
            }
            self.dequants_pending += chosen_dq + rejected_dq;
            self.pending_dpo.push(PendingDpoPair {
                loss,
                margin,
                reward_chosen,
                reward_rejected,
                ref_chosen_logp: ref_c_lp,
                ref_rejected_logp: ref_r_lp,
                ref_forward_passes: ref_passes,
            });
            Ok(())
        })();
        if result.is_err() && mode == BankMode::Overwrite {
            self.bank.clear();
            self.pending_dpo.clear();
        }
        result
    }

    fn finish_preference_step(&mut self) -> Result<Vec<PreferencePairReport>, StepError> {
        if !self.supports_device_dpo() {
            return Err(StepError::Unsupported(
                "on-device preference-pair accumulation requires Trainable::Lora and \
                 StepExecutionPolicy::Eager"
                    .into(),
            ));
        }
        let pending = std::mem::take(&mut self.pending_dpo);
        self.backend.sync().map_err(core_err)?;
        let mut refs: Vec<&Tensor> = Vec::with_capacity(pending.len() * 6);
        for p in &pending {
            refs.push(&p.loss);
            refs.push(&p.margin);
            refs.push(&p.reward_chosen);
            refs.push(&p.reward_rejected);
            refs.push(&p.ref_chosen_logp);
            refs.push(&p.ref_rejected_logp);
        }
        let vals = if refs.is_empty() {
            Vec::new()
        } else {
            scalars(&self.backend, &refs).map_err(core_err)?
        };
        let mut reports = Vec::with_capacity(pending.len());
        for (idx, p) in pending.into_iter().enumerate() {
            let base = idx * 6;
            reports.push(PreferencePairReport {
                loss: f64::from(vals[base]),
                margin: f64::from(vals[base + 1]),
                reward_chosen: f64::from(vals[base + 2]),
                reward_rejected: f64::from(vals[base + 3]),
                ref_chosen_logp: f64::from(vals[base + 4]),
                ref_rejected_logp: f64::from(vals[base + 5]),
                ref_forward_passes: p.ref_forward_passes,
            });
        }
        Ok(reports)
    }

    fn supports_packed(&self) -> bool {
        true
    }

    fn accumulate_packed(
        &mut self,
        job: &PackedSequenceJob<'_>,
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<f64, StepError> {
        let result = self.accumulate_packed_into_bank(job, mode, external);
        if result.is_err() && mode == BankMode::Overwrite {
            self.bank.clear();
        }
        result
    }

    /// Under [`RowBatch::Off`], 1. Otherwise the count the choice allows (`want` under `Auto`,
    /// at most `n` under `Rows(n)`), held to what one pass fits: on a provider that has passed a
    /// pre-flight, by dry runs under the pre-flight's cap ([`TapeStepProvider::row_fits`] lists
    /// them); a CPU provider that never ran one has no cap to measure against, and its budget
    /// refuses at the allocation. `Auto` answers the most that fit; `Rows(n)` refuses when its
    /// count does not fit, never answering fewer.
    fn batch_rows(&mut self, width: usize, want: usize) -> Result<usize, StepError> {
        check_batch_request(width, want)?;
        if width > self.widest {
            return Err(contract(format!(
                "a pass of {width} tokens is wider than the {} the tables were built for",
                self.widest
            )));
        }
        let (count, exact) = match self.row_batch {
            RowBatch::Off => return Ok(1),
            RowBatch::Auto => (want, false),
            RowBatch::Rows(n) => (n.get().min(want), true),
        };
        if count == 1 {
            return Ok(1);
        }
        let Some(pass_cap) = self.pass_cap else {
            self.require_ready()?;
            return Ok(count);
        };
        let fit = self.fit_rows(width, count, pass_cap, exact)?;
        if exact && fit < count {
            return Err(contract(format!(
                "row batch {}: a pass of {count} sequences of {width} tokens does not fit the \
                 pre-flight's {pass_cap} bytes (dry run: {:?}); budgets refuse, so the run is \
                 refused rather than run with fewer",
                self.row_batch.as_string(),
                self.row_fits.last()
            )));
        }
        Ok(fit)
    }

    /// One sequence is [`StepProvider::accumulate`]. Under [`RowBatch::Off`] several run row by
    /// row ([`accumulate_rows`], the per-row path); otherwise they are one pass, which
    /// [`TapeStepProvider::batch_rows`] must admit whole.
    fn accumulate_batch(
        &mut self,
        jobs: &[SequenceJob<'_>],
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<Vec<f64>, StepError> {
        if let [job] = jobs {
            return self.accumulate(job, mode, external).map(|v| vec![v]);
        }
        if self.row_batch == RowBatch::Off {
            return accumulate_rows(self, jobs, mode, external);
        }
        let result = self.accumulate_pass(jobs, mode, external);
        if result.is_err() && mode == BankMode::Overwrite {
            self.bank.clear();
        }
        result
    }

    fn grad_sq_norm(&mut self) -> Result<f64, StepError> {
        self.bank.sq_norm_scanned(&self.backend).map_err(bank_err)
    }

    fn supports_lr_scale(&self) -> bool {
        true
    }

    /// `ojas_core::step`'s item 5: the gradients are moved out of the bank, leaving it empty, and
    /// `grad_scale` is a separate `scale_grad` pass over them. That pass writes in place only a
    /// tensor it solely owns. A handle taken from [`Self::bank`] before the step shares the
    /// storage, so the backend replaces the tensor instead and the handle keeps its unscaled
    /// values.
    fn adamw_step(
        &mut self,
        hyper: &AdamWConfig,
        step: u64,
        lr_scale: &[f64],
        weight_decay: &[f64],
    ) -> Result<(), StepError> {
        hyper.validate()?;
        check_per_entry(self.entries.len(), lr_scale, weight_decay)?;
        if step != self.step + 1 {
            return Err(contract(format!(
                "AdamW step {step} asked of a provider that has taken {} steps; the next is {}",
                self.step,
                self.step + 1
            )));
        }
        let scale = hyper.grad_scale as f32;
        if let Some(device_optim) = &self.device_optim_hook {
            let grads = self.bank.grads_on(&self.backend).map_err(bank_err)?;
            let mut batch = adamw_batch(
                &mut self.leaves,
                &mut self.moments,
                &grads,
                &self.leaf_names,
                &self.leaf_entry,
                hyper,
                lr_scale,
                weight_decay,
            );
            check_all_metadata(&mut batch, self.step)
                .map_err(|e: OptimError| StepError::Backend(e.to_string()))?;
            device_optim(&self.backend, &mut batch, self.step, scale).map_err(core_err)?;
            self.bank.clear();
            self.step += 1;
            return Ok(());
        }
        if let Some(boundary_check) = &self.step_boundary_check_hook {
            let grads = self.bank.grads_on(&self.backend).map_err(bank_err)?;
            {
                let mut batch = adamw_batch(
                    &mut self.leaves,
                    &mut self.moments,
                    &grads,
                    &self.leaf_names,
                    &self.leaf_entry,
                    hyper,
                    lr_scale,
                    weight_decay,
                );
                check_all_metadata(&mut batch, self.step)
                    .map_err(|e: OptimError| StepError::Backend(e.to_string()))?;
            }
            let mut batch = adamw_batch(
                &mut self.leaves,
                &mut self.moments,
                &grads,
                &self.leaf_names,
                &self.leaf_entry,
                hyper,
                lr_scale,
                weight_decay,
            );
            // `grad_scale` is applied inside `adamw_step_scaled`, as on the eager path.
            apply_all_no_sync(&self.backend, &mut batch, self.step, scale)
                .map_err(|e: OptimError| StepError::Backend(e.to_string()))?;
            // Validate finiteness at the step boundary before committing `self.step += 1`.
            boundary_check(&self.backend, &self.leaves, &self.moments).map_err(core_err)?;
            self.bank.clear();
            self.step += 1;
            return Ok(());
        }
        // Everything that can refuse runs while the bank still holds the sums:
        // the finiteness and shape rule is `check_all`, on the gradients as the
        // clip scale will leave them, and the readback is the norm's (or the
        // first, if no norm was asked for).
        let known: Vec<GradKnown> = self
            .bank
            .scan(&self.backend, false)
            .map_err(bank_err)?
            .iter()
            .map(|s| GradKnown {
                max_abs: s.max_abs,
                non_finite: s.non_finite,
            })
            .collect();
        let grads = self.bank.grads_on(&self.backend).map_err(bank_err)?;
        {
            let mut batch = adamw_batch(
                &mut self.leaves,
                &mut self.moments,
                &grads,
                &self.leaf_names,
                &self.leaf_entry,
                hyper,
                lr_scale,
                weight_decay,
            );
            check_all(
                &self.backend,
                &mut batch,
                self.step,
                self.backend.budget(),
                scale,
                Some(&known),
            )
            .map_err(|e: OptimError| StepError::Backend(e.to_string()))?;
        }
        // Accepted: the update begins, and the bank gives its sums up.
        // `grad_scale` is applied inside `adamw_step_scaled`, avoiding a
        // separate `scale_grad` pass over every gradient tensor.
        self.bank.clear();
        let mut batch = adamw_batch(
            &mut self.leaves,
            &mut self.moments,
            &grads,
            &self.leaf_names,
            &self.leaf_entry,
            hyper,
            lr_scale,
            weight_decay,
        );
        apply_all(&self.backend, &mut batch, self.step, scale)
            .map_err(|e: OptimError| StepError::Backend(e.to_string()))?;
        self.step += 1;
        self.dequants_last_step = std::mem::take(&mut self.dequants_pending);
        Ok(())
    }

    fn step_count(&self) -> u64 {
        self.step
    }

    fn read_parameters(&mut self) -> Result<Vec<Vec<f32>>, StepError> {
        match &self.trainable {
            Trainable::Lora { .. } => {
                Ok(self.host_entries()?.into_iter().map(|e| e.values).collect())
            }
            Trainable::Full { template } => {
                let mut leaves = self.leaves.iter();
                let params = template
                    .try_map(&mut |_| {
                        leaves.next().cloned().ok_or_else(|| OjasError::OutOfRange {
                            op: "TapeStepProvider",
                            detail: "fewer leaves than parameters".into(),
                        })
                    })
                    .map_err(core_err)?;
                let fused = fuse_grads(&self.spec, &params, &self.prefix, self.backend.budget())
                    .map_err(core_err)?;
                Ok(fused.into_iter().map(|h| h.values).collect())
            }
        }
    }

    fn describe(&self) -> String {
        let kind = match self.trainable {
            Trainable::Lora { .. } => "LoRA",
            Trainable::Full { .. } => "full",
        };
        format!(
            "ojas Qwen3.5 Tape tower ({kind}) on the {:?} backend: {} trainable entries in {} \
             tensors, activations {:?}, base {} ({})",
            self.backend.id(),
            self.entries.len(),
            self.leaves.len(),
            self.activations,
            self.base_id.file_name,
            self.base_id.sha256,
        )
    }

    fn save_state(&mut self, _dir: &Path) -> Result<Vec<PathBuf>, StepError> {
        Err(StepError::Unsupported(
            "the Tape provider's checkpoint records the loop's seed, epoch and consumed digest: \
             a CheckpointContext is required, use save_state_with"
                .into(),
        ))
    }

    fn load_state(&mut self, _dir: &Path) -> Result<(), StepError> {
        Err(StepError::Unsupported(
            "the Tape provider's resume checks the loop's seed, epoch and consumed digest: a \
             CheckpointContext is required, use load_state_with"
                .into(),
        ))
    }

    fn save_state_with(
        &mut self,
        dir: &Path,
        context: &CheckpointContext,
    ) -> Result<Vec<PathBuf>, StepError> {
        Ok(self
            .save_state_with_digests(dir, context)?
            .into_iter()
            .map(|(path, _)| path)
            .collect())
    }

    fn save_state_with_digests(
        &mut self,
        dir: &Path,
        context: &CheckpointContext,
    ) -> Result<Vec<(PathBuf, Option<String>)>, StepError> {
        let Trainable::Lora { config, .. } = &self.trainable else {
            return Err(StepError::Unsupported(
                "the adapter checkpoint holds LoRA entries; the full provider has none".into(),
            ));
        };
        if self.step != context.optimizer_step {
            return Err(contract(format!(
                "the provider is at step {} but the checkpoint context says {}",
                self.step, context.optimizer_step
            )));
        }
        let ckpt = AdapterCheckpoint {
            lora: *config,
            step: self.step,
            data: DataState {
                rng_state: encode_rng(context.seed, context.epoch),
                consumed_digest: context.consumed_digest.clone(),
            },
            base: self.base_id.clone(),
            entries: self.host_entries()?,
        };
        let files = write_adapter_checkpoint_with_digests(dir, &ckpt).map_err(adapter_err)?;
        Ok(files
            .into_iter()
            .map(|(path, digest)| (path, Some(digest)))
            .collect())
    }

    fn load_state_with(
        &mut self,
        dir: &Path,
        context: &CheckpointContext,
    ) -> Result<(), StepError> {
        let Trainable::Lora {
            config, targets, ..
        } = &self.trainable
        else {
            return Err(StepError::Unsupported(
                "the adapter checkpoint holds LoRA entries; the full provider has none".into(),
            ));
        };
        let expected = Expected {
            base: self.base_id.clone(),
            lora: *config,
            entries: self
                .trainable_specs()
                .map(|p| ExpectedEntry {
                    name: p.name.clone(),
                    shape: p.shape.clone(),
                })
                .collect(),
        };
        let ckpt = read_adapter_checkpoint(dir, &expected).map_err(adapter_err)?;
        if ckpt.step != context.optimizer_step {
            return Err(contract(format!(
                "the adapter checkpoint is at step {} but the loop resumes at step {}",
                ckpt.step, context.optimizer_step
            )));
        }
        if ckpt.data.rng_state != encode_rng(context.seed, context.epoch) {
            return Err(contract(
                "the adapter checkpoint's data-order state is not the loop's seed and epoch",
            ));
        }
        if ckpt.data.consumed_digest != context.consumed_digest {
            return Err(contract(
                "the adapter checkpoint's consumed-data digest is not the loop's",
            ));
        }
        let rank = config.rank();
        let mut leaves = self.leaves.clone();
        let mut moments: Vec<(Tensor, Tensor)> = Vec::with_capacity(self.leaves.len());
        moments.extend(self.moments.iter().cloned());
        for (e, entry) in self.entries.iter().zip(&ckpt.entries) {
            let split = |v: &[f32]| -> Vec<Vec<f32>> {
                match e.role {
                    Role::LoraB { target } => targets[target].split_b(&self.spec, v, rank),
                    _ => vec![v.to_vec()],
                }
            };
            let (values, m1, m2) = (
                split(&entry.values),
                split(&entry.moment1),
                split(&entry.moment2),
            );
            if values.len() != e.leaves.len() {
                return Err(contract(format!(
                    "{}: {} parts for {} tensors",
                    entry.name,
                    values.len(),
                    e.leaves.len()
                )));
            }
            for (k, i) in e.leaves.clone().enumerate() {
                let shape = self.leaves[i].shape().to_vec();
                leaves[i] = self.device_tensor(&values[k], &shape)?;
                moments[i] = (
                    self.device_tensor(&m1[k], &shape)?,
                    self.device_tensor(&m2[k], &shape)?,
                );
            }
        }
        self.leaves = leaves;
        self.moments = moments;
        self.step = ckpt.step;
        self.bank.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preflight::{Calibration, Point};
    use crate::qwen35::hf_tensors;
    use crate::qwen35::spec::{Qwen35Mixer, Qwen35Spec};
    use ojas_core::Budget;
    use ojas_cpu::CpuBackend;
    use ojas_io::sha256::open_sha256_hex;
    use ojas_io::{write_safetensors, StDtype, TensorOut};

    fn tiny_spec() -> Qwen35Spec {
        Qwen35Spec {
            vocab: 32,
            hidden: 16,
            intermediate: 32,
            layers: vec![
                Qwen35Mixer::GatedDeltaNet,
                Qwen35Mixer::Attention,
                Qwen35Mixer::GatedDeltaNet,
                Qwen35Mixer::Attention,
            ],
            q_heads: 2,
            kv_heads: 1,
            head_dim: 8,
            rotary_dim: 4,
            rope_theta: 10_000.0,
            gdn_heads: 2,
            gdn_key_dim: 8,
            gdn_value_dim: 8,
            conv_width: 4,
            eps: 1e-6,
            max_positions: Some(64),
            reserved_token_ids: Vec::new(),
            attn_output_gate: true,
            tie_word_embeddings: true,
            zero_centered_rmsnorm: true,
        }
    }

    fn write_tiny_base(spec: &Qwen35Spec, prefix: &str, path: &Path) -> BaseIdentity {
        let mut owned: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
        for t in hf_tensors(spec, prefix) {
            let n: usize = t.shape.iter().product();
            let shape: Vec<u64> = t.shape.iter().map(|&d| d as u64).collect();
            let bytes: Vec<u8> = (0..n)
                .flat_map(|i| (((i % 7) as f32 - 3.0) * 0.02_f32).to_le_bytes())
                .collect();
            owned.push((t.name, shape, bytes));
        }
        let outs: Vec<TensorOut<'_>> = owned
            .iter()
            .map(|(name, shape, data)| TensorOut {
                name: name.as_str(),
                dtype: StDtype::F32,
                shape: shape.as_slice(),
                data: data.as_slice(),
            })
            .collect();
        write_safetensors(path, &outs, &[]).unwrap();
        let (_, sha) = open_sha256_hex(path).unwrap();
        BaseIdentity::single("model.safetensors".to_owned(), sha, None)
    }

    #[test]
    fn preflight_enforces_effective_card_cap_during_dry_run_and_triggers_blocks_fallback() {
        let dir = std::env::temp_dir().join(format!(
            "ojas-step-provider-card-cap-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let spec = tiny_spec();
        let prefix = "model.language_model.";
        let base_path = dir.join("model.safetensors");
        let base_id = write_tiny_base(&spec, prefix, &base_path);

        // Generous parent budget (1 GiB): without dry-run cap enforcement, a tighter
        // effective card cap below parent.cap_bytes() would never trigger CapacityExceeded.
        let parent_budget = Budget::new(1 << 30);
        let backend = CpuBackend::new(parent_budget.clone());
        let hooks = DeviceHooks {
            rebind: Some(Box::new(|_be: &CpuBackend, child: Budget| {
                CpuBackend::new(child)
            })),
            ..DeviceHooks::default()
        };

        let cfg = OpenConfig::new(spec, prefix.to_owned(), base_path, base_id, 16)
            .with_activations(ActivationCheckpoint::Off);
        let mut provider = TapeStepProvider::open_full(backend, hooks, cfg).unwrap();
        let resident = parent_budget.live_bytes().unwrap();

        // A permissive analytic calibration that admits under the tighter card cap so the
        // dry run itself is the gate that distinguishes Off from Blocks.
        let permissive_cal = Calibration::from_points(
            "tiny",
            resident,
            &[
                Point {
                    tokens: 8,
                    peak_bytes: resident + 1_024,
                },
                Point {
                    tokens: 16,
                    peak_bytes: resident + 2_048,
                },
            ],
        )
        .unwrap();

        // Measure actual dry-run peak for Off vs Blocks under the generous parent cap.
        let measured_peak = |p: &mut TapeStepProvider<CpuBackend>, act: ActivationCheckpoint| {
            p.set_activations(act);
            parent_budget.reset_peak();
            p.preflight(&permissive_cal, 16, &[16], 1 << 30, 0).unwrap();
            parent_budget.peak_bytes()
        };
        let off_peak = measured_peak(&mut provider, ActivationCheckpoint::Off);
        let blocks_peak = measured_peak(&mut provider, ActivationCheckpoint::Blocks);
        assert!(
            off_peak > blocks_peak,
            "Off peak ({off_peak}) must exceed Blocks peak ({blocks_peak})"
        );

        // Choose a card-limited effective cap strictly between Blocks and Off peaks,
        // still far below parent_budget.cap_bytes() (1 GiB).
        let card_cap = blocks_peak + (off_peak - blocks_peak) / 2;
        assert!(card_cap < parent_budget.cap_bytes());

        // Auto-style admission: try Off first -> dry run refuses against card_cap ->
        // fall back to Blocks -> dry run succeeds under the same card_cap.
        provider.set_activations(ActivationCheckpoint::Off);
        let off_err = provider
            .preflight(&permissive_cal, 16, &[16], card_cap, 0)
            .unwrap_err();
        let StepError::Contract(msg) = &off_err else {
            panic!("expected Contract dry-run refusal under card_cap={card_cap}, got {off_err:?}");
        };
        assert!(
            msg.contains("dry-run charge") && msg.contains(&card_cap.to_string()),
            "expected dry-run refusal naming card_cap={card_cap}, got {msg}"
        );

        provider.set_activations(ActivationCheckpoint::Blocks);
        provider
            .preflight(&permissive_cal, 16, &[16], card_cap, 0)
            .expect("Blocks fallback must pass dry run under card_cap");
        assert_eq!(provider.activations(), ActivationCheckpoint::Blocks);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
