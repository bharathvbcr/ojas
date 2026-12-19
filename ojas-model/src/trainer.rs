//! GPT [`StepProvider`] and device-resident training step (`docs/framework-design.md` §3).
//!
//! [`GptStepProvider`] owns the nanolab GPT parameters (uniquely), their
//! Muon+AdamW hybrid optimizer moments, the step counter, RoPE tables,
//! optional token bin with its sampler cursor, and a [`TrainState`]. It
//! implements [`ojas_core::step::StepProvider`] so the unified
//! [`ojas_train::trainer::Trainer`] drives GPT training through both:
//!
//! - The generic [`StepProvider`] loop (`Trainer::train`, `Trainer::train_epochs`),
//!   supporting wall-clock caps, multi-epoch runs, [`NonFinitePolicy`], and
//!   unified checkpointing;
//! - The nanolab sampled / token-batch stepping API ([`GptTrainerExt::step_sampled`],
//!   [`GptTrainerExt::step_tokens`]) and Checkpoint v1 directory save/resume
//!   ([`GptTrainerExt::save`], [`resume_gpt_trainer`]).
//!
//! An error in steps 1-4 (schedule, forward/backward, grad clipping) leaves
//! parameters, moments, step and cursor unchanged. An error in steps 5-6
//! (optimizer apply or closing sync) marks the provider [`TrainState::Poisoned`];
//! every later step is refused with [`OjasError::Poisoned`]. One error in step 6
//! is not that: an [`OjasError::WaitTimeout`] from the closing `backend.sync()`
//! after every update applied leaves the provider `Ready` with
//! [`GptStepProvider::pending_settle`] set, commits the step, and returns
//! `WaitTimeout`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use ojas_autograd::Tape;
use ojas_core::backend_contract::next_step;
use ojas_core::step::{
    check_per_entry, BankMode, HiddenGrad, ParamSpec, SequenceJob, StepError, StepProvider,
    StorageDtype,
};
use ojas_core::{
    AdamWConfig, AutocastGuard, AutocastMode, Backend, BackendId, CeChunk, DType, DataCursor,
    MuonNs5Config, Ns5Precision, OjasError, OptimizerKind, Tensor,
};
use ojas_data::{
    Batch, BatchSampler, DataError, PrefetchSampler, SamplerConfig, TokenBin,
    DEFAULT_PREFETCH_STEPS,
};
use ojas_io::{encode_f32_as, quote, write_safetensors, SafeTensors, StDtype, TensorOut};
use ojas_train::recipe::{
    OptimGroup, OptimizerRecipe, ADAM_HYBRID_WEIGHT_DECAY, MUON_MOMENTUM, MUON_WEIGHT_DECAY,
};
use ojas_train::schedule::{scaled_lr, Decay, LrSchedule};
use ojas_train::trainer::{
    NonFinitePolicy, TrainConfig, TrainState, Trainer, MAX_CONSECUTIVE_SKIPS,
};
use std::sync::Arc;

use crate::block::{
    bind, bind_frozen, forward_loss, forward_loss_with_lora, hidden, ActivationCheckpoint, Rope,
};
use crate::checkpoint::{SaveError, SavePoll};
use crate::init::{fnv1a, fnv1a_extend};
use crate::lora::{BlockLora, LoraConfig, LoraPair, LoraTargets, ModelLora};
use crate::names::{param_table, Init, ParamInfo};
use crate::spec::ModelSpec;

/// nanolab `matrix_lr`: the Muon peak learning rate.
pub const NANOLAB_MATRIX_LR: f64 = 0.025;
/// nanolab `lr`: the AdamW peak learning rate for the embedding and vectors.
pub const NANOLAB_ADAM_LR: f64 = 6e-4;
/// nanolab `grad_clip`.
pub const NANOLAB_GRAD_CLIP: f32 = 1.0;
/// Default fused-CE tile: 1024 rows by 8192 vocabulary columns, 32 MiB of
/// f32 logits. Backends clamp a tile larger than the problem.
pub const DEFAULT_CE_CHUNK: CeChunk = CeChunk {
    rows: 1024,
    cols: 8192,
};

/// Largest accumulation count: the count must be exact in `f32`, and `1 / K`
/// a normal `f32` seed ([`ojas_autograd::Tape::backward_seeded`] refuses a
/// subnormal one).
const MAX_ACCUM: usize = 1 << 24;

/// GPT-specific provider settings that pair with the unified
/// [`ojas_train::trainer::TrainConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GptProviderConfig {
    /// `B`, rows per micro-batch (used by sampled stepping and Checkpoint v1 metadata).
    pub batch: usize,
    /// `T`, tokens per row (initial RoPE table length; used by sampled stepping and Checkpoint v1).
    pub seq_len: usize,
    /// Target id that does not count toward the loss (nanolab's `-1`).
    pub ignore_index: Option<u32>,
    /// Fused cross-entropy tile dimensions.
    pub chunk: CeChunk,
    /// Matmul-class bf16 region for the forward and backward. Off omits the
    /// key from [`Self::to_json`], so a run id hashed from that text stays
    /// the same as a config written before the field existed.
    pub autocast: AutocastMode,
    /// Precision of Muon's Newton-Schulz iterate. F32 omits the key from
    /// [`Self::to_json`], as `autocast` Off does. [`Ns5Precision::Bf16`] is
    /// stock nanolab's.
    pub muon_ns5: Ns5Precision,
    /// Whether each block's activations are recomputed in the backward
    /// instead of kept ([`ActivationCheckpoint`]). It trades compute for
    /// memory and leaves every value the same, so it is not part of
    /// [`Self::to_json`] or the run id, and a resume may change it.
    pub activations: ActivationCheckpoint,
}

impl GptProviderConfig {
    /// Default GPT provider settings for `(batch, seq_len)`: no ignored target,
    /// default fused-CE tile, f32 forward/backward, f32 Muon NS5, activation
    /// checkpointing off.
    pub fn new(batch: usize, seq_len: usize) -> Self {
        Self {
            batch,
            seq_len,
            ignore_index: None,
            chunk: DEFAULT_CE_CHUNK,
            autocast: AutocastMode::Off,
            muon_ns5: Ns5Precision::F32,
            activations: ActivationCheckpoint::Off,
        }
    }

    /// Validate the provider-only fields (without a [`TrainConfig`]).
    pub fn validate_provider(&self) -> Result<(), OjasError> {
        const OP: &str = "GptProviderConfig::validate";
        let range = |detail: String| OjasError::OutOfRange { op: OP, detail };
        if self.batch == 0 || self.seq_len == 0 {
            return Err(range(format!(
                "batch {} and seq_len {} must be non-zero",
                self.batch, self.seq_len
            )));
        }
        if self.chunk.rows == 0 || self.chunk.cols == 0 {
            return Err(range(format!("CE chunk {:?} has a zero side", self.chunk)));
        }
        Ok(())
    }

    /// Validate the combined `(GptProviderConfig, TrainConfig)` pair for
    /// nanolab sampled stepping and Checkpoint v1.
    pub fn validate(&self, train: &TrainConfig) -> Result<(), OjasError> {
        const OP: &str = "GptProviderConfig::validate";
        let range = |detail: String| OjasError::OutOfRange { op: OP, detail };
        self.validate_provider()?;
        let accum = train.grad_accum as usize;
        if accum == 0 {
            return Err(range(format!(
                "batch {}, seq_len {} and accum {} must be non-zero",
                self.batch, self.seq_len, accum
            )));
        }
        if accum > MAX_ACCUM {
            return Err(range(format!("accum {accum} exceeds {MAX_ACCUM}")));
        }
        let matrix_lr = matrix_lr_of(train);
        let adam_lr = train.optimizer.lr;
        for (name, lr) in [("matrix_lr", matrix_lr), ("adam_lr", adam_lr)] {
            if !(lr.is_finite() && lr >= 0.0) {
                return Err(range(format!("{name} {lr} is not finite and non-negative")));
            }
        }
        let grad_clip = train.max_grad_norm as f32;
        if train.max_grad_norm == f64::INFINITY || grad_clip == f32::INFINITY {
            return Err(range(
                "grad_clip inf is refused: torch's clip_grad_norm_(max_norm=inf) measures the \
                 norm without clipping, but this config is serialized to JSON, which cannot \
                 carry inf; use f32::MAX to clip nothing"
                    .to_string(),
            ));
        }
        if !(train.max_grad_norm.is_finite() && grad_clip.is_finite() && grad_clip > 0.0) {
            return Err(range(format!(
                "grad_clip {} is not finite and positive (torch's clip_grad_norm_ with \
                 max_norm 0 zeroes every gradient)",
                train.max_grad_norm
            )));
        }
        Ok(())
    }

    /// Every field that shapes the run, as one flat JSON object with
    /// sorted keys — byte-for-byte identical to the Checkpoint v1 format.
    /// `tokenizer_hash` and `git_sha` are not included; the checkpoint
    /// holds them in their own fields.
    pub fn to_json(&self, train: &TrainConfig) -> String {
        let (schedule, decay_frac) = match train.schedule.decay() {
            Decay::Cosine => ("cosine", 0.0f64),
            Decay::Wsd { decay_frac } => ("wsd", decay_frac),
            Decay::Constant => ("constant", 0.0),
            Decay::Linear => ("linear", 0.0),
            Decay::Step { .. } => ("step", 0.0),
            Decay::Exponential { .. } => ("exponential", 0.0),
            Decay::OneCycle { .. } => ("one_cycle", 0.0),
        };
        let on_nonfinite = match train.on_nonfinite {
            NonFinitePolicy::Abort => "abort",
            NonFinitePolicy::SkipBatch => "skip_batch",
        };
        let autocast = match self.autocast {
            AutocastMode::Off => "",
            AutocastMode::Bf16 => "\"autocast\":\"bf16\",",
            AutocastMode::F16 => "\"autocast\":\"f16\",",
            AutocastMode::Fp8 => "\"autocast\":\"fp8\",",
        };
        let muon_ns5 = match self.muon_ns5 {
            Ns5Precision::F32 => "",
            Ns5Precision::Bf16 => "\"muon_ns5\":\"bf16\",",
        };
        let matrix_lr = matrix_lr_of(train);
        let adam_lr = train.optimizer.lr;
        let grad_clip = train.max_grad_norm as f32;
        format!(
            "{{\"accum\":{},\"adam_lr\":{:?},{autocast}\"batch\":{},\"chunk_cols\":{},\
             \"chunk_rows\":{},\"data_seed\":{},\"decay_frac\":{:?},\"grad_clip\":{:?},\
             \"ignore\":{},\"ignore_index\":{},\"matrix_lr\":{:?},{muon_ns5}\"on_nonfinite\":{},\
             \"schedule\":{},\"seq_len\":{},\"total_steps\":{},\"warmup_steps\":{}}}",
            train.grad_accum,
            adam_lr,
            self.batch,
            self.chunk.cols,
            self.chunk.rows,
            train.seed,
            decay_frac,
            grad_clip,
            self.ignore_index.is_some(),
            self.ignore_index.unwrap_or(0),
            matrix_lr,
            quote(on_nonfinite),
            quote(schedule),
            self.seq_len,
            train.schedule.total_steps(),
            train.schedule.warmup_steps(),
        )
    }
}

/// Build a unified [`TrainConfig`] with nanolab's optimizer defaults:
/// Muon `0.025`, AdamW `6e-4`, clip `1.0`, abort on non-finite.
pub fn gpt_train_config(accum: usize, data_seed: u64, schedule: LrSchedule) -> TrainConfig {
    let mut cfg = TrainConfig::gpt(accum.min(u32::MAX as usize) as u32, data_seed, schedule);
    cfg.optimizer = OptimizerRecipe::hybrid(NANOLAB_MATRIX_LR, NANOLAB_ADAM_LR);
    cfg.max_grad_norm = f64::from(NANOLAB_GRAD_CLIP);
    cfg
}

fn matrix_lr_of(train: &TrainConfig) -> f64 {
    train.optimizer.matrix_lr.unwrap_or(train.optimizer.lr)
}

fn initial_lr(group: OptimGroup, train: &TrainConfig) -> f64 {
    match group {
        OptimGroup::MuonMatrix => matrix_lr_of(train),
        OptimGroup::AdamEmbedding | OptimGroup::AdamVector => train.optimizer.lr,
    }
}

/// What one sampled or token-batch step did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepReport {
    /// Token-weighted mean of the micro-batch losses: each is weighted by
    /// its share of the step's valid targets, which is the plain mean of
    /// the K losses when every micro-batch has the same count.
    pub loss: f32,
    /// Global gradient norm before clipping.
    pub grad_norm: f32,
    /// Schedule multiplier applied to every group's peak LR.
    pub lr_multiplier: f64,
    /// Completed steps after this one.
    pub step: u64,
    /// Tokens in this step's micro-batches.
    pub tokens: u64,
}

/// A parameter's optimizer state.
pub(crate) enum Moments {
    Muon {
        momentum: Tensor,
    },
    AdamW {
        m: Tensor,
        v: Tensor,
    },
    /// Never receives a gradient (layer 0's `vr_lambda`); never stepped.
    Frozen,
}

/// Borrowed view of a parameter's optimizer state.
#[derive(Clone, Copy, Debug)]
pub enum MomentsRef<'a> {
    /// Muon optimizer momentum buffer.
    Muon {
        /// Momentum tensor.
        momentum: &'a Tensor,
    },
    /// AdamW first and second moment buffers.
    AdamW {
        /// First-moment (`exp_avg`) tensor.
        m: &'a Tensor,
        /// Second-moment (`exp_avg_sq`) tensor.
        v: &'a Tensor,
    },
    /// Frozen parameter with no optimizer state.
    Frozen,
}

pub(crate) struct Slot {
    pub(crate) info: ParamInfo,
    pub(crate) value: Tensor,
    pub(crate) moments: Moments,
}

pub(crate) struct LoraTrainState {
    pub(crate) config: LoraConfig,
    pub(crate) targets: LoraTargets,
    pub(crate) enabled: bool,
    /// Trainable LoRA `A` and `B` slots in layer/projection order (`A`, `B`, `A`, `B`, ...).
    pub(crate) slots: Vec<Slot>,
    /// Optional frozen scale constants (one per `(A, B)` pair when `alpha / r != 1.0`).
    pub(crate) scales: Vec<Option<Tensor>>,
}

/// What one completed step charged at its peak, above the live bytes it
/// started from, for micro-batches of at most `rows` rows, `k` of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StepPeak {
    pub(crate) rows: usize,
    pub(crate) k: usize,
    pub(crate) bytes: u64,
}

/// The nanolab GPT [`StepProvider`] on any [`Backend`].
///
/// Wraps the model parameters, Muon+AdamW hybrid moments, RoPE tables,
/// gradient bank, and optional [`TokenBin`] sampler so a single
/// [`ojas_train::trainer::Trainer<GptStepProvider<B>>`] drives both the
/// generic `StepProvider` loop and nanolab sampled stepping / Checkpoint v1.
pub struct GptStepProvider<B: Backend> {
    pub(crate) spec: ModelSpec,
    pub(crate) provider_cfg: GptProviderConfig,
    pub(crate) tape: Tape<B>,
    pub(crate) slots: Vec<Slot>,
    pub(crate) lora: Option<LoraTrainState>,
    pub(crate) param_specs: Vec<ParamSpec>,
    pub(crate) rope: Rope,
    pub(crate) step: u64,
    pub(crate) prefetcher: Option<PrefetchSampler>,
    pub(crate) cursor: DataCursor,
    /// Gradient bank for [`StepProvider::accumulate`] / [`StepProvider::adamw_step`],
    /// one slot per trainable parameter in [`param_table`] order.
    grad_bank: Vec<Option<Tensor>>,
    /// Set once an optimizer, sync or settle error left the parameters
    /// partly updated; read through [`Self::state`]. Atomic so a `&self`
    /// path ([`Self::save`], [`Self::settle`]) can poison.
    pub(crate) poisoned: AtomicBool,
    /// The first error that poisoned this provider; read through
    /// [`Self::poison_cause`].
    pub(crate) poison_cause: OnceLock<String>,
    /// A step whose optimizer updates all applied, but whose closing
    /// `sync` timed out ([`OjasError::WaitTimeout`]): the device may still
    /// be finishing it.
    pub(crate) pending_settle: AtomicBool,
    /// 16 lowercase hex digits; fixed at construction and preserved across resumes.
    pub(crate) run: String,
    /// SHA-256 hex digest of the backing `TokenBin`, computed at construction
    /// or resume via `TokenBin::validate_and_sha256` (empty when constructed
    /// without a `TokenBin` via [`Self::new`]).
    pub(crate) shard_digest: String,
    /// The most scratch any one optimizer call of this provider charges
    /// ([`ojas_core::BackendCore::optimizer_scratch_bytes`]); 0 where unreported.
    pub(crate) optimizer_scratch: u64,
    /// The budget a completed step took above its starting live bytes, and
    /// the micro-batch shape that took it.
    pub(crate) step_peak: Option<StepPeak>,
    /// Steps in a row that [`Self::step_sampled`] skipped for a non-finite value;
    /// see [`MAX_CONSECUTIVE_SKIPS`]. Cleared by a committed step.
    pub(crate) consecutive_skips: u32,
}

/// Bytes a provider allocates for its own state beyond the caller's
/// tensors: a copy of every parameter, its moments (Muon one, AdamW two,
/// frozen none) and the RoPE tables for `seq_len`. Checked arithmetic; no
/// allocation.
pub(crate) fn state_bytes(
    table: &[ParamInfo],
    spec: &ModelSpec,
    seq_len: usize,
) -> Result<u64, OjasError> {
    let overflow = || OjasError::OutOfRange {
        op: "GptStepProvider::state_bytes",
        detail: "trainer state size overflows u64".to_string(),
    };
    let mut total = 0u64;
    for info in table {
        let elems = ojas_core::shape_product(&info.shape)? as u64;
        let copies = match (info.trains, info.group) {
            (false, _) => 1,
            (true, OptimGroup::MuonMatrix) => 2,
            (true, OptimGroup::AdamEmbedding | OptimGroup::AdamVector) => 3,
        };
        total = elems
            .checked_mul(4 * copies)
            .and_then(|b| total.checked_add(b))
            .ok_or_else(overflow)?;
    }
    let rope = (seq_len as u64)
        .checked_mul(spec.head_dim as u64)
        .and_then(|n| n.checked_mul(8))
        .ok_or_else(overflow)?;
    total.checked_add(rope).ok_or_else(overflow)
}

/// The largest scratch one optimizer call on any trainable parameter of
/// `table` charges on `backend`.
pub(crate) fn optimizer_scratch<'a, B: Backend + ?Sized>(
    backend: &B,
    table: impl IntoIterator<Item = &'a ParamInfo>,
) -> Result<u64, OjasError> {
    let mut most = 0u64;
    for info in table.into_iter().filter(|info| info.trains) {
        let (kind, rows, cols) = match (info.group, info.shape.as_slice()) {
            (OptimGroup::MuonMatrix, &[rows, cols]) => (OptimizerKind::MuonNs5, rows, cols),
            (OptimGroup::MuonMatrix, other) => {
                return Err(OjasError::Shape {
                    op: "GptStepProvider::optimizer_scratch",
                    detail: format!("{}: Muon needs a matrix, got {other:?}", info.name),
                })
            }
            _ => (
                OptimizerKind::AdamW,
                1,
                ojas_core::shape_product(&info.shape)?,
            ),
        };
        if let Some(bytes) = backend.optimizer_scratch_bytes(kind, rows, cols)? {
            most = most.max(bytes);
        }
    }
    Ok(most)
}

fn data_error(err: DataError) -> OjasError {
    OjasError::OutOfRange {
        op: "Trainer::data",
        detail: err.detail().to_string(),
    }
}

/// Domain tag of the run-id hash.
const RUN_TAG: &[u8] = b"ojas-run-v1\0";

/// The run id of a provider built from `params` and `(provider_cfg, train_cfg)`.
fn compute_run_id(
    spec: &ModelSpec,
    provider_cfg: &GptProviderConfig,
    train_cfg: &TrainConfig,
    params: &[Tensor],
) -> Result<String, OjasError> {
    let mut hash = fnv1a(RUN_TAG);
    for text in [spec.to_json()?, provider_cfg.to_json(train_cfg)] {
        hash = fnv1a_extend(hash, text.as_bytes());
        hash = fnv1a_extend(hash, &[0]);
    }
    for p in params {
        for x in p.f32_slice()? {
            hash = fnv1a_extend(hash, &x.to_ne_bytes());
        }
    }
    Ok(format!("{hash:016x}"))
}

fn compute_provider_run_id(spec: &ModelSpec, params: &[Tensor]) -> Result<String, OjasError> {
    let mut hash = fnv1a(RUN_TAG);
    let text = spec.to_json()?;
    hash = fnv1a_extend(hash, text.as_bytes());
    hash = fnv1a_extend(hash, &[0]);
    for p in params {
        for x in p.f32_slice()? {
            hash = fnv1a_extend(hash, &x.to_ne_bytes());
        }
    }
    Ok(format!("{hash:016x}"))
}

fn build_param_specs(slots: &[Slot]) -> Vec<ParamSpec> {
    slots
        .iter()
        .map(|s| {
            if s.info.trains {
                ParamSpec::new(s.info.name.clone(), &s.info.shape)
            } else {
                ParamSpec::frozen(s.info.name.clone(), &s.info.shape, StorageDtype::F32)
            }
        })
        .collect()
}

fn core_to_step_err(err: OjasError) -> StepError {
    match err {
        OjasError::NonFinite { op } => StepError::Backend(format!("non-finite in {op}")),
        other => StepError::Backend(other.to_string()),
    }
}

impl Slot {
    pub(crate) fn new(info: ParamInfo, value: Tensor, moments: Moments) -> Self {
        Self {
            info,
            value,
            moments,
        }
    }
}

impl<B: Backend> GptStepProvider<B> {
    /// Construct a [`GptStepProvider`] at step 0 without attaching a [`TokenBin`].
    ///
    /// Use this constructor when driving the model through
    /// [`ojas_train::trainer::Trainer::new`] + [`Trainer::train`] (for example
    /// with [`ojas_train::lm::NextToken`]).
    ///
    /// Before uploading weights, [`GptStepProvider::new`] probes required backend
    /// operations (`clip_grad_norm`, `rms_qk_norm_forward`,
    /// `rope_half_split_forward`, `per_head_sigmoid_gate_forward`, and
    /// `value_residual_blend_forward` when `spec.n_layer > 1`) so an
    /// incomplete backend fails at construction with
    /// [`OjasError::Unsupported`] instead of wasting forward and backward
    /// compute mid-step.
    pub fn new(
        backend: B,
        spec: ModelSpec,
        params: &[Tensor],
        provider_cfg: GptProviderConfig,
    ) -> Result<Self, OjasError> {
        const OP: &str = "GptStepProvider::new";
        spec.validate_for_training()?;
        provider_cfg.validate_provider()?;
        if provider_cfg.seq_len > spec.max_seq {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "seq_len {} exceeds max_seq {}",
                    provider_cfg.seq_len, spec.max_seq
                ),
            });
        }
        let table = param_table(&spec)?;
        check_host_params(OP, &table, params)?;
        let run = compute_provider_run_id(&spec, params)?;
        let slots = upload_initial_slots(&backend, &spec, &table, params, provider_cfg.seq_len)?;
        Self::assemble(
            backend,
            spec,
            provider_cfg,
            None,
            slots,
            0,
            DataCursor::default(),
            run,
            String::new(),
        )
    }

    /// Construct a [`GptStepProvider`] at step 0 and cursor `(0, 0)` backed by `bin`,
    /// validating both `provider_cfg` and `train_cfg` and fixing the Checkpoint v1 `run_id`.
    pub fn with_bin(
        backend: B,
        spec: ModelSpec,
        params: &[Tensor],
        bin: TokenBin,
        provider_cfg: GptProviderConfig,
        train_cfg: &TrainConfig,
    ) -> Result<Self, OjasError> {
        const OP: &str = "GptStepProvider::with_bin";
        let cursor = DataCursor::default();
        let (sampler, shard_digest) =
            Self::check_setup(&spec, &provider_cfg, train_cfg, &bin, cursor)?;
        let table = param_table(&spec)?;
        check_host_params(OP, &table, params)?;
        let run = compute_run_id(&spec, &provider_cfg, train_cfg, params)?;
        let slots = upload_initial_slots(&backend, &spec, &table, params, provider_cfg.seq_len)?;
        Self::assemble(
            backend,
            spec,
            provider_cfg,
            Some((bin, sampler, train_cfg.grad_accum as usize)),
            slots,
            0,
            cursor,
            run,
            shard_digest,
        )
    }

    /// Construct a LoRA [`GptStepProvider`] at step 0 and cursor `(0, 0)`: every base
    /// weight in `params` is frozen (zero optimizer moments, never updated) and only
    /// the per-projection LoRA adapters (`A`, `B`) selected by `targets` are trained
    /// with AdamW.
    #[allow(clippy::too_many_arguments)]
    pub fn with_bin_and_lora(
        backend: B,
        spec: ModelSpec,
        params: &[Tensor],
        bin: TokenBin,
        provider_cfg: GptProviderConfig,
        train_cfg: &TrainConfig,
        lora_cfg: LoraConfig,
        targets: LoraTargets,
        lora_seed: u64,
    ) -> Result<Self, OjasError> {
        const OP: &str = "GptStepProvider::with_bin_and_lora";
        let cursor = DataCursor::default();
        let (sampler, shard_digest) =
            Self::check_setup(&spec, &provider_cfg, train_cfg, &bin, cursor)?;
        let table = param_table(&spec)?;
        check_host_params(OP, &table, params)?;
        let host_lora = ModelLora::init(&spec, lora_cfg, targets, lora_seed, backend.budget())?;
        let run = compute_run_id(&spec, &provider_cfg, train_cfg, params)?;
        Self::preflight_backend(&backend, &spec)?;
        let mut base_slots = Vec::with_capacity(table.len());
        for (mut info, host) in table.into_iter().zip(params) {
            info.trains = false;
            let value = fresh(&backend, host)?;
            base_slots.push(Slot::new(info, value, Moments::Frozen));
        }
        let mut lora_slots = Vec::new();
        let mut lora_scales = Vec::new();
        let mut push_pair = |prefix: &str, pair: &LoraPair<Tensor>| -> Result<(), OjasError> {
            let a_info = ParamInfo {
                name: format!("{prefix}.lora_A.weight"),
                shape: pair.a.shape().to_vec(),
                init: Init::Zeros,
                group: OptimGroup::AdamVector,
                trains: true,
            };
            let b_info = ParamInfo {
                name: format!("{prefix}.lora_B.weight"),
                shape: pair.b.shape().to_vec(),
                init: Init::Zeros,
                group: OptimGroup::AdamVector,
                trains: true,
            };
            for (info, host) in [(a_info, &pair.a), (b_info, &pair.b)] {
                let value = fresh(&backend, host)?;
                let zeros = || {
                    fresh(
                        &backend,
                        &Tensor::zeros(&info.shape, DType::F32, backend.budget())?,
                    )
                };
                let moments = Moments::AdamW {
                    m: zeros()?,
                    v: zeros()?,
                };
                lora_slots.push(Slot::new(info, value, moments));
            }
            let scale_dev = match &pair.scale {
                Some(s) => Some(fresh(&backend, s)?),
                None => None,
            };
            lora_scales.push(scale_dev);
            Ok(())
        };
        for (layer, block) in host_lora.blocks.iter().enumerate() {
            let is_hf = spec.arch.is_hf();
            let (m, ffn) = if is_hf {
                (
                    format!("model.layers.{layer}.self_attn"),
                    format!("model.layers.{layer}.mlp"),
                )
            } else {
                (
                    format!("blocks.{layer}.mixer"),
                    format!("blocks.{layer}.ffn"),
                )
            };
            if let Some(p) = &block.q_proj {
                push_pair(&format!("{m}.q_proj"), p)?;
            }
            if let Some(p) = &block.k_proj {
                push_pair(&format!("{m}.k_proj"), p)?;
            }
            if let Some(p) = &block.v_proj {
                push_pair(&format!("{m}.v_proj"), p)?;
            }
            if let Some(p) = &block.o_proj {
                push_pair(&format!("{m}.o_proj"), p)?;
            }
            if let Some(p) = &block.ffn_gate {
                let name = if is_hf {
                    format!("{ffn}.gate_proj")
                } else {
                    format!("{ffn}.gate")
                };
                push_pair(&name, p)?;
            }
            if let Some(p) = &block.ffn_up {
                let name = if is_hf {
                    format!("{ffn}.up_proj")
                } else {
                    format!("{ffn}.up")
                };
                push_pair(&name, p)?;
            }
            if let Some(p) = &block.ffn_down {
                let name = if is_hf {
                    format!("{ffn}.down_proj")
                } else {
                    format!("{ffn}.down")
                };
                push_pair(&name, p)?;
            }
        }
        drop(host_lora);
        let optimizer_scratch = optimizer_scratch(&backend, lora_slots.iter().map(|s| &s.info))?;
        let mut provider = Self::assemble(
            backend,
            spec,
            provider_cfg,
            Some((bin, sampler, train_cfg.grad_accum as usize)),
            base_slots,
            0,
            cursor,
            run,
            shard_digest,
        )?;
        provider.optimizer_scratch = optimizer_scratch;
        provider.lora = Some(LoraTrainState {
            config: lora_cfg,
            targets,
            enabled: true,
            slots: lora_slots,
            scales: lora_scales,
        });
        Ok(provider)
    }

    /// Every refusal of a sampled-trainer setup that needs no parameter: the spec,
    /// the config, `seq_len` against `max_seq`, and `cursor` against the
    /// sampler over `bin`. Returns the sampler config and the streaming
    /// SHA-256 hex digest of `bin`.
    pub(crate) fn check_setup(
        spec: &ModelSpec,
        provider_cfg: &GptProviderConfig,
        train_cfg: &TrainConfig,
        bin: &TokenBin,
        cursor: DataCursor,
    ) -> Result<(SamplerConfig, String), OjasError> {
        spec.validate_for_training()?;
        provider_cfg.validate(train_cfg)?;
        if provider_cfg.seq_len > spec.max_seq {
            return Err(OjasError::Shape {
                op: "Trainer::new",
                detail: format!(
                    "seq_len {} exceeds max_seq {}",
                    provider_cfg.seq_len, spec.max_seq
                ),
            });
        }
        let shard_digest = bin.validate_and_sha256(spec.vocab).map_err(data_error)?;
        let sampler = SamplerConfig {
            seq_len: provider_cfg.seq_len,
            batch: provider_cfg.batch,
            seed: train_cfg.seed,
        };
        BatchSampler::resume(bin, sampler.clone(), cursor).map_err(data_error)?;
        Ok((sampler, shard_digest))
    }

    /// Lightweight capability probe run at construction / resume so backends
    /// missing required trainer ops fail with [`OjasError::Unsupported`]
    /// before allocating weights or wasting a forward/backward pass.
    ///
    /// Deliberately avoids invoking `embedding_forward`, `adamw_step`, or
    /// `muon_ns5_step` so call-recording probes see only real step invocations.
    pub(crate) fn preflight_backend(backend: &B, spec: &ModelSpec) -> Result<(), OjasError> {
        let budget = backend.budget();
        let mut g = [backend.upload(&Tensor::from_f32(&[1.0], &[1], budget)?)?];
        let _ = backend.clip_grad_norm(&mut g, 2.0)?;
        drop(g);

        let x = backend.upload(&Tensor::from_f32(&[1.0, 1.0], &[1, 1, 1, 2], budget)?)?;
        if spec.qk_norm {
            let w = backend.upload(&Tensor::from_f32(&[1.0, 1.0], &[2], budget)?)?;
            let _ = backend.rms_qk_norm_forward(&x, &x, &w, &w, spec.eps())?;
        }
        let cos = backend.upload(&Tensor::from_f32(&[1.0, 1.0], &[1, 2], budget)?)?;
        let sin = backend.upload(&Tensor::from_f32(&[0.0, 0.0], &[1, 2], budget)?)?;
        let _ = backend.rope_half_split_forward(&x, &cos, &sin)?;
        if spec.qkv_bias {
            let h = backend.upload(&Tensor::from_f32(&[1.0, 1.0], &[1, 1, 2], budget)?)?;
            let lw = backend.upload(&Tensor::from_f32(&[1.0, 1.0], &[1, 2], budget)?)?;
            let lb = backend.upload(&Tensor::from_f32(&[0.0], &[1], budget)?)?;
            let _ = backend.linear_bias_forward(&h, &lw, &lb)?;
        }
        if spec.gated_attention {
            let h = backend.upload(&Tensor::from_f32(&[1.0, 1.0], &[1, 1, 2], budget)?)?;
            let gw = backend.upload(&Tensor::from_f32(&[1.0, 1.0], &[1, 2], budget)?)?;
            let gb = backend.upload(&Tensor::from_f32(&[0.0], &[1], budget)?)?;
            let _ = backend.per_head_sigmoid_gate_forward(&h, &gw, &gb, &x)?;
        }
        if spec.value_residual && spec.n_layer > 1 {
            let lambda = backend.upload(&Tensor::from_f32(&[0.5], &[], budget)?)?;
            let _ = backend.value_residual_blend_forward(&x, &x, &lambda)?;
        }
        Ok(())
    }

    /// The one constructor: `slots` follow [`param_table`] and are owned by
    /// the provider alone. Every check is the caller's, done before.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn assemble(
        backend: B,
        spec: ModelSpec,
        provider_cfg: GptProviderConfig,
        prefetch: Option<(TokenBin, SamplerConfig, usize)>,
        slots: Vec<Slot>,
        step: u64,
        cursor: DataCursor,
        run: String,
        shard_digest: String,
    ) -> Result<Self, OjasError> {
        let rope = Rope::new_on(&spec, provider_cfg.seq_len, &backend)?;
        let optimizer_scratch = optimizer_scratch(&backend, slots.iter().map(|s| &s.info))?;
        let param_specs = build_param_specs(&slots);
        let trainable_count = slots
            .iter()
            .filter(|s| !matches!(s.moments, Moments::Frozen))
            .count();
        let prefetcher = match prefetch {
            Some((bin, sampler, accum)) => Some(
                PrefetchSampler::new(
                    Arc::new(bin),
                    sampler,
                    cursor,
                    accum,
                    DEFAULT_PREFETCH_STEPS,
                )
                .map_err(data_error)?,
            ),
            None => None,
        };
        Ok(Self {
            spec,
            provider_cfg,
            tape: Tape::new(backend),
            slots,
            lora: None,
            param_specs,
            rope,
            step,
            prefetcher,
            cursor,
            grad_bank: vec![None; trainable_count],
            poisoned: AtomicBool::new(false),
            poison_cause: OnceLock::new(),
            pending_settle: AtomicBool::new(false),
            run,
            shard_digest,
            optimizer_scratch,
            step_peak: None,
            consecutive_skips: 0,
        })
    }

    /// Executes or returns backend.
    pub fn backend(&self) -> &B {
        self.tape.backend()
    }

    /// Executes or returns spec.
    pub fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    /// Returns the GPT provider configuration.
    pub fn provider_config(&self) -> &GptProviderConfig {
        &self.provider_cfg
    }

    /// Completed optimizer steps.
    pub fn step_count(&self) -> u64 {
        self.step
    }

    /// Where the next sampled batch starts: `shard` is the sampler epoch,
    /// `token_index` the ordinal of the next window within it.
    pub fn cursor(&self) -> DataCursor {
        self.cursor
    }

    /// The run id (16 lowercase hex digits), fixed at construction and
    /// kept by [`Self::resume_from`].
    pub fn run_id(&self) -> &str {
        &self.run
    }

    /// SHA-256 hex digest of the backing [`TokenBin`], computed via
    /// [`TokenBin::validate_and_sha256`].
    pub fn shard_digest(&self) -> &str {
        &self.shard_digest
    }

    /// Executes or returns state.
    pub fn state(&self) -> TrainState {
        if self.poisoned.load(Ordering::Acquire) {
            TrainState::Poisoned
        } else {
            TrainState::Ready
        }
    }

    /// The first error that poisoned this provider, if [`Self::state`] is
    /// [`TrainState::Poisoned`].
    pub fn poison_cause(&self) -> Option<&str> {
        self.poison_cause.get().map(String::as_str)
    }

    fn poison(&self, err: &OjasError) {
        let _ = self.poison_cause.set(err.to_string());
        self.poisoned.store(true, Ordering::Release);
    }

    /// Whether a step's closing `sync` timed out and has not been settled
    /// yet. The provider is still [`TrainState::Ready`].
    pub fn pending_settle(&self) -> bool {
        self.pending_settle.load(Ordering::Acquire)
    }

    /// Settle a held timeout before the provider is used again: while
    /// [`Self::pending_settle`] is set, `backend.sync()` must succeed.
    pub fn settle(&self) -> Result<(), OjasError> {
        if !self.pending_settle() {
            return Ok(());
        }
        match self.tape.backend().sync() {
            Ok(()) => {
                self.pending_settle.store(false, Ordering::Release);
                Ok(())
            }
            Err(err @ OjasError::WaitTimeout { .. }) => Err(err),
            Err(err) => {
                self.poison(&err);
                self.pending_settle.store(false, Ordering::Release);
                Err(err)
            }
        }
    }

    /// `Ready`, and any held timeout settled: the entry check of every call
    /// that reads or updates the parameters.
    pub(crate) fn ready_settled(&self) -> Result<(), OjasError> {
        self.ready()?;
        self.settle()
    }

    /// Every parameter with its table row, in [`param_table`] order.
    pub fn params(&self) -> impl Iterator<Item = (&ParamInfo, &Tensor)> {
        self.slots.iter().map(|s| (&s.info, &s.value))
    }

    /// The parameter called `name`.
    pub fn param(&self, name: &str) -> Option<&Tensor> {
        self.slot(name).map(|s| &s.value)
    }

    /// Every LoRA adapter parameter with its table row, if this provider was
    /// built with [`Self::with_bin_and_lora`].
    pub fn lora_params(&self) -> Option<impl Iterator<Item = (&ParamInfo, &Tensor)>> {
        self.lora
            .as_ref()
            .map(|l| l.slots.iter().map(|s| (&s.info, &s.value)))
    }

    /// Whether LoRA adapters are configured and enabled on this provider.
    pub fn lora_enabled(&self) -> bool {
        self.lora.as_ref().is_some_and(|l| l.enabled)
    }

    /// Toggle LoRA adapters on or off (no-op if this provider has no adapters).
    pub fn set_lora_enabled(&mut self, enabled: bool) {
        if let Some(l) = &mut self.lora {
            l.enabled = enabled;
        }
    }

    /// Clone the current LoRA adapters as a [`ModelLora<Tensor>`] (e.g. for
    /// eager evaluation via [`crate::forward_logits_with_lora`]).
    pub fn model_lora(&self) -> Option<ModelLora<Tensor>> {
        let lora = self.lora.as_ref()?;
        let mut slot_iter = lora.slots.iter();
        let mut scale_iter = lora.scales.iter();
        let mut take_pair = |enabled: bool| -> Option<LoraPair<Tensor>> {
            if !enabled {
                return None;
            }
            let a = slot_iter.next()?.value.clone();
            let b = slot_iter.next()?.value.clone();
            let scale = scale_iter.next()?.clone();
            Some(LoraPair { a, b, scale })
        };
        let t = lora.targets;
        let mut blocks = Vec::with_capacity(self.spec.n_layer);
        for _ in 0..self.spec.n_layer {
            blocks.push(BlockLora {
                q_proj: take_pair(t.q_proj),
                k_proj: take_pair(t.k_proj),
                v_proj: take_pair(t.v_proj),
                o_proj: take_pair(t.o_proj),
                ffn_gate: take_pair(t.ffn_gate),
                ffn_up: take_pair(t.ffn_up),
                ffn_down: take_pair(t.ffn_down),
            });
        }
        Some(ModelLora {
            config: lora.config,
            enabled: lora.enabled,
            blocks,
        })
    }

    /// The optimizer state of the parameter called `name`.
    pub fn moments(&self, name: &str) -> Option<MomentsRef<'_>> {
        self.slot(name).map(|s| match &s.moments {
            Moments::Muon { momentum } => MomentsRef::Muon { momentum },
            Moments::AdamW { m, v } => MomentsRef::AdamW { m, v },
            Moments::Frozen => MomentsRef::Frozen,
        })
    }

    fn slot(&self, name: &str) -> Option<&Slot> {
        self.slots.iter().find(|s| s.info.name == name)
    }

    /// One step on the next K sampled micro-batches from the attached [`TokenBin`].
    pub fn step_sampled(&mut self, cfg: &TrainConfig) -> Result<StepReport, OjasError> {
        self.ready_settled()?;
        let Some(prefetcher) = self.prefetcher.as_mut() else {
            return Err(OjasError::OutOfRange {
                op: "Trainer::step",
                detail: "no TokenBin attached to GptStepProvider; use GptStepProvider::with_bin"
                    .to_string(),
            });
        };
        let before = self.step;
        let (batches, after) = match prefetcher.next_step() {
            Ok(step) => step,
            Err(err) => {
                let _ = prefetcher.reset(self.cursor);
                return Err(data_error(err));
            }
        };
        match self.run(&batches, cfg) {
            Ok(report) => {
                self.cursor = after;
                Ok(report)
            }
            Err(err) if self.step != before => {
                self.cursor = after;
                Err(err)
            }
            Err(err) => {
                let skippable = self.state() == TrainState::Ready
                    && cfg.on_nonfinite == NonFinitePolicy::SkipBatch
                    && matches!(err, OjasError::NonFinite { .. });
                if !skippable {
                    if let Some(p) = self.prefetcher.as_mut() {
                        let _ = p.reset(self.cursor);
                    }
                    return Err(err);
                }
                if self.consecutive_skips >= MAX_CONSECUTIVE_SKIPS {
                    // Skipping forever would hide a run that no longer
                    // trains: stop, keep the cursor, and say why.
                    if let Some(p) = self.prefetcher.as_mut() {
                        let _ = p.reset(self.cursor);
                    }
                    return Err(OjasError::OutOfRange {
                        op: "Trainer::step",
                        detail: format!(
                            "{} consecutive non-finite steps under SkipBatch (last: {err}); \
                             the run is not recovering",
                            self.consecutive_skips + 1
                        ),
                    });
                }
                self.cursor = after;
                self.consecutive_skips += 1;
                Err(err)
            }
        }
    }

    /// One step on caller-supplied micro-batches (K = `batches.len()`).
    /// The sampler cursor does not move.
    pub fn step_tokens(
        &mut self,
        batches: &[Batch],
        cfg: &TrainConfig,
    ) -> Result<StepReport, OjasError> {
        self.ready_settled()?;
        self.run(batches, cfg)
    }

    pub(crate) fn preflight_bytes(&self, rows: usize, k: usize) -> u64 {
        let measured = match self.step_peak {
            Some(p) if rows >= p.rows && k >= p.k => p.bytes,
            _ => 0,
        };
        measured.max(self.optimizer_scratch)
    }

    fn record_peak(&mut self, rows: usize, k: usize, bytes: u64) {
        let replace = match self.step_peak {
            None => true,
            Some(p) if rows == p.rows && k == p.k => bytes > p.bytes,
            Some(p) => rows >= p.rows && k >= p.k,
        };
        if replace {
            self.step_peak = Some(StepPeak { rows, k, bytes });
        }
    }

    pub(crate) fn ready(&self) -> Result<(), OjasError> {
        match self.state() {
            TrainState::Ready => Ok(()),
            TrainState::Poisoned => Err(OjasError::Poisoned),
        }
    }

    fn run(&mut self, batches: &[Batch], cfg: &TrainConfig) -> Result<StepReport, OjasError> {
        const OP: &str = "Trainer::step";
        self.ready()?;
        let mult = cfg.schedule.multiplier(self.step)?;
        let next = next_step(self.step)?;
        let k = batches.len();
        if k == 0 || k > MAX_ACCUM {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("{k} micro-batches; expected 1..={MAX_ACCUM}"),
            });
        }
        let mut tokens = 0u64;
        for b in batches {
            let n = b.batch.checked_mul(b.seq_len);
            if b.seq_len != self.provider_cfg.seq_len
                || b.batch == 0
                || n != Some(b.x.len())
                || n != Some(b.y.len())
            {
                return Err(OjasError::Shape {
                    op: OP,
                    detail: format!(
                        "micro-batch [{}, {}] with {} ids and {} targets; seq_len is {}",
                        b.batch,
                        b.seq_len,
                        b.x.len(),
                        b.y.len(),
                        self.provider_cfg.seq_len
                    ),
                });
            }
            tokens = tokens.saturating_add(b.x.len() as u64);
        }
        let rows = batches.iter().map(|b| b.batch).max().unwrap_or(0);
        let counts = batches
            .iter()
            .map(|b| valid_targets(&b.y, self.provider_cfg.ignore_index))
            .collect::<Vec<u64>>();
        if counts.iter().all(|&n| n == 0) {
            for b in batches {
                check_ids(&b.x, self.spec.vocab)?;
            }
        }
        let weights = MicroWeights::new(&counts)?;
        let configs = self.optimizer_configs(mult, cfg)?;
        let budget = self.tape.backend().budget().clone();
        budget.check_room(self.preflight_bytes(rows, k))?;
        let live_before = budget.live_bytes()?;
        budget.reset_peak();
        let result = self.gradients(batches, &weights);
        self.tape.clear();
        let (mut grads, loss_sum) = result?;
        let grad_norm = self
            .tape
            .backend()
            .clip_grad_norm(&mut grads, cfg.max_grad_norm as f32)?;
        budget.check_room(self.optimizer_scratch)?;
        if let Err(err) = self.apply(&grads, &configs) {
            self.poison(&err);
            return Err(err);
        }
        match self.tape.backend().sync() {
            Ok(()) => {}
            Err(err @ OjasError::WaitTimeout { .. }) => {
                self.pending_settle.store(true, Ordering::Release);
                drop(grads);
                self.commit(
                    next,
                    rows,
                    k,
                    budget.peak_bytes().saturating_sub(live_before),
                );
                return Err(err);
            }
            Err(err) => {
                self.poison(&err);
                return Err(err);
            }
        }
        let loss = match self.read_loss(&loss_sum) {
            Ok(loss) => loss,
            Err(err) => {
                self.poison(&err);
                return Err(err);
            }
        };
        drop(grads);
        if self.provider_cfg.autocast == AutocastMode::Fp8 {
            if let Err(err) = self.tape.backend().step_fp8_scaling() {
                self.poison(&err);
                return Err(err);
            }
        }
        self.commit(
            next,
            rows,
            k,
            budget.peak_bytes().saturating_sub(live_before),
        );
        Ok(StepReport {
            loss: weights.report(loss),
            grad_norm,
            lr_multiplier: mult,
            step: next,
            tokens,
        })
    }

    fn optimizer_configs(
        &self,
        mult: f64,
        cfg: &TrainConfig,
    ) -> Result<Vec<StepConfig>, OjasError> {
        let active_slots = match &self.lora {
            Some(lora) => lora.slots.as_slice(),
            None => self.slots.as_slice(),
        };
        active_slots
            .iter()
            .filter(|s| !matches!(s.moments, Moments::Frozen))
            .map(|s| {
                let lr = scaled_lr(initial_lr(s.info.group, cfg), mult)?;
                Ok(match s.moments {
                    Moments::Muon { .. } => StepConfig::Muon(MuonNs5Config {
                        lr,
                        momentum: MUON_MOMENTUM,
                        weight_decay: MUON_WEIGHT_DECAY,
                        nesterov: true,
                        ns5: self.provider_cfg.muon_ns5,
                    }),
                    _ => {
                        let mut adamw = AdamWConfig::nanolab(lr, ADAM_HYBRID_WEIGHT_DECAY);
                        adamw.beta2 = cfg.optimizer.beta2;
                        StepConfig::AdamW(adamw)
                    }
                })
            })
            .collect()
    }

    /// Non-Off modes enter a region. Off does not call [`ojas_core::BackendCore::autocast_region`].
    fn enter_autocast(backend: &B, mode: AutocastMode) -> Result<Option<AutocastGuard>, OjasError> {
        match mode {
            AutocastMode::Off => Ok(None),
            AutocastMode::Bf16 | AutocastMode::F16 | AutocastMode::Fp8 => {
                Ok(Some(backend.autocast_region(mode)?))
            }
        }
    }

    fn gradients(
        &mut self,
        batches: &[Batch],
        weights: &MicroWeights,
    ) -> Result<(Vec<Tensor>, Tensor), OjasError> {
        const OP: &str = "Trainer::step";
        if weights.weights.len() != batches.len() {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "{} weights for {} micro-batches",
                    weights.weights.len(),
                    batches.len()
                ),
            });
        }
        let Self {
            spec,
            provider_cfg,
            tape,
            slots,
            lora,
            rope,
            ..
        } = self;
        let active_slots = match lora.as_ref() {
            Some(l) => l.slots.as_slice(),
            None => slots.as_slice(),
        };
        let mut accs: Vec<Option<Tensor>> = active_slots
            .iter()
            .filter(|s| !matches!(s.moments, Moments::Frozen))
            .map(|_| None)
            .collect();
        let mut loss_sum: Option<Tensor> = None;
        let values: Vec<Tensor> = slots.iter().map(|s| s.value.clone()).collect();
        for (batch, &weight) in batches.iter().zip(&weights.weights) {
            if weight == 0.0 {
                check_ids(&batch.x, spec.vocab)?;
                continue;
            }
            tape.clear();
            let budget = tape.backend().budget().clone();
            let ids = Tensor::from_u32(&batch.x, &[batch.batch, batch.seq_len], &budget)?;
            let targets = Tensor::from_u32(&batch.y, &[batch.x.len()], &budget)?;
            let (loss_value, taken) = {
                let _region = Self::enter_autocast(tape.backend(), provider_cfg.autocast)?;
                if let Some(lora_state) = lora.as_ref() {
                    if !lora_state.enabled {
                        return Err(OjasError::OutOfRange {
                            op: OP,
                            detail:
                                "cannot run a LoRA training step while LoRA adapters are disabled"
                                    .to_string(),
                        });
                    }
                    let params = bind_frozen(tape, spec, &values)?;
                    let mut lora_vars = Vec::with_capacity(lora_state.slots.len());
                    for s in &lora_state.slots {
                        lora_vars.push(tape.leaf(s.value.clone())?);
                    }
                    let mut var_iter = lora_vars.iter().copied();
                    let mut scale_iter = lora_state.scales.iter();
                    let mut bind_pair = |enabled: bool| -> Result<
                        Option<LoraPair<ojas_autograd::Var>>,
                        OjasError,
                    > {
                        if !enabled {
                            return Ok(None);
                        }
                        let a = var_iter.next().ok_or_else(|| OjasError::Shape {
                            op: OP,
                            detail: "LoRA slot list ended early".to_string(),
                        })?;
                        let b = var_iter.next().ok_or_else(|| OjasError::Shape {
                            op: OP,
                            detail: "LoRA slot list ended early".to_string(),
                        })?;
                        let scale = match scale_iter.next().and_then(|s| s.as_ref()) {
                            Some(s) => Some(tape.frozen_leaf(s.clone())?),
                            None => None,
                        };
                        Ok(Some(LoraPair { a, b, scale }))
                    };
                    let t = lora_state.targets;
                    let mut blocks = Vec::with_capacity(spec.n_layer);
                    for _ in 0..spec.n_layer {
                        blocks.push(BlockLora {
                            q_proj: bind_pair(t.q_proj)?,
                            k_proj: bind_pair(t.k_proj)?,
                            v_proj: bind_pair(t.v_proj)?,
                            o_proj: bind_pair(t.o_proj)?,
                            ffn_gate: bind_pair(t.ffn_gate)?,
                            ffn_up: bind_pair(t.ffn_up)?,
                            ffn_down: bind_pair(t.ffn_down)?,
                        });
                    }
                    let model_lora = ModelLora {
                        config: lora_state.config,
                        enabled: true,
                        blocks,
                    };
                    let loss = forward_loss_with_lora(
                        tape,
                        spec,
                        &params,
                        Some(&model_lora),
                        &ids,
                        &targets,
                        rope,
                        provider_cfg.ignore_index,
                        provider_cfg.chunk,
                        provider_cfg.activations,
                    )?;
                    let loss_value = tape.value(loss)?.clone();
                    tape.backward_seeded(loss, weight)?;
                    let mut taken = Vec::with_capacity(accs.len());
                    for (slot, var) in lora_state.slots.iter().zip(lora_vars) {
                        let grad = match tape.take_grad(var)? {
                            ojas_autograd::Grad::Present(grad) => grad,
                            _ => {
                                return Err(OjasError::Shape {
                                    op: OP,
                                    detail: format!("{} received no gradient", slot.info.name),
                                });
                            }
                        };
                        taken.push(grad);
                    }
                    (loss_value, taken)
                } else {
                    let params = bind(tape, spec, &values)?;
                    let loss = forward_loss(
                        tape,
                        spec,
                        &params,
                        &ids,
                        &targets,
                        rope,
                        provider_cfg.ignore_index,
                        provider_cfg.chunk,
                        provider_cfg.activations,
                    )?;
                    let loss_value = tape.value(loss)?.clone();
                    tape.backward_seeded(loss, weight)?;
                    let mut taken = Vec::with_capacity(accs.len());
                    for (slot, var) in slots.iter().zip(params.into_flat()) {
                        if matches!(slot.moments, Moments::Frozen) {
                            continue;
                        }
                        let grad = match tape.take_grad(var)? {
                            ojas_autograd::Grad::Present(grad) => grad,
                            _ => {
                                return Err(OjasError::Shape {
                                    op: OP,
                                    detail: format!("{} received no gradient", slot.info.name),
                                });
                            }
                        };
                        taken.push(grad);
                    }
                    (loss_value, taken)
                }
            };
            if taken.len() != accs.len() {
                return Err(OjasError::Shape {
                    op: OP,
                    detail: "accumulator count disagrees with the trainable slots".to_string(),
                });
            }
            for (acc, grad) in accs.iter_mut().zip(taken) {
                match acc {
                    Some(sum) => tape.backend().accumulate_grad(sum, &grad)?,
                    None => *acc = Some(grad),
                }
            }
            let mut loss_value = loss_value;
            if !weights.uniform && weight != 1.0 {
                tape.backend().scale_grad(&mut loss_value, weight)?;
            }
            loss_sum = Some(match loss_sum {
                None => loss_value,
                Some(sum) => tape.backend().residual_add_forward(&sum, &loss_value)?,
            });
        }
        drop(values);
        let grads = accs
            .into_iter()
            .collect::<Option<Vec<Tensor>>>()
            .ok_or_else(|| OjasError::Shape {
                op: OP,
                detail: "a trainable parameter has no accumulated gradient".to_string(),
            })?;
        let loss_sum = loss_sum.ok_or_else(|| OjasError::OutOfRange {
            op: OP,
            detail: "no micro-batch".to_string(),
        })?;
        Ok((grads, loss_sum))
    }

    fn apply(&mut self, grads: &[Tensor], configs: &[StepConfig]) -> Result<(), OjasError> {
        let backend = self.tape.backend();
        let step = self.step;
        let active_slots = match &mut self.lora {
            Some(lora) => lora.slots.as_mut_slice(),
            None => self.slots.as_mut_slice(),
        };
        let trainable = active_slots
            .iter_mut()
            .filter(|s| !matches!(s.moments, Moments::Frozen));
        for ((slot, grad), config) in trainable.zip(grads).zip(configs) {
            match (&mut slot.moments, config) {
                (Moments::Muon { momentum }, StepConfig::Muon(c)) => {
                    backend.muon_ns5_step(&mut slot.value, grad, momentum, *c)?
                }
                (Moments::AdamW { m, v }, StepConfig::AdamW(c)) => {
                    backend.adamw_step(&mut slot.value, grad, m, v, step, *c)?
                }
                _ => {
                    return Err(OjasError::Shape {
                        op: "Trainer::step",
                        detail: format!("{}: optimizer state and config disagree", slot.info.name),
                    })
                }
            }
        }
        Ok(())
    }

    fn commit(&mut self, next: u64, rows: usize, k: usize, peak: u64) {
        self.step = next;
        self.consecutive_skips = 0;
        self.record_peak(rows, k, peak);
    }

    /// Step 6, after the sync: read the loss sum back once via [`ojas_core::lend`].
    fn read_loss(&self, loss_sum: &Tensor) -> Result<f32, OjasError> {
        let backend = self.tape.backend();
        let (ReadScalarLoss(loss), _) =
            ojas_core::lend(backend, &[loss_sum], ReadScalarLoss(None))?;
        loss.ok_or_else(|| OjasError::Shape {
            op: "Trainer::step",
            detail: "loss has 0 elements".to_string(),
        })
    }

    fn rope_for(&self, t: usize) -> Result<Rope, OjasError> {
        if t <= self.rope.len() {
            self.rope.slice(0, t)
        } else {
            let backend = self.tape.backend();
            Rope::new_on(&self.spec, t, backend)
        }
    }

    fn zero_grad_bank(&mut self) -> Result<(), OjasError> {
        let backend = self.tape.backend();
        let budget = backend.budget().clone();
        let mut idx = 0usize;
        for slot in &self.slots {
            if matches!(slot.moments, Moments::Frozen) {
                continue;
            }
            let z = fresh(
                backend,
                &Tensor::zeros(&slot.info.shape, DType::F32, &budget)?,
            )?;
            self.grad_bank[idx] = Some(z);
            idx += 1;
        }
        Ok(())
    }
}

/// [`GptStepProvider::read_loss`]'s fold: reads a single finite scalar loss in place.
struct ReadScalarLoss(Option<f32>);

impl ojas_core::HostFold for ReadScalarLoss {
    fn fold(&mut self, _: usize, window: ojas_core::HostSlice<'_>) -> Result<(), OjasError> {
        let scalar = match window {
            ojas_core::HostSlice::F32(&[v]) => v,
            ojas_core::HostSlice::Bf16(&[b]) => ojas_core::bf16_to_f32(b),
            ojas_core::HostSlice::F16(&[b]) => ojas_io::f16_to_f32(b),
            ojas_core::HostSlice::F32(other) => {
                return Err(OjasError::Shape {
                    op: "Trainer::step",
                    detail: format!("loss has {} elements", other.len()),
                });
            }
            ojas_core::HostSlice::Bf16(other) | ojas_core::HostSlice::F16(other) => {
                return Err(OjasError::Shape {
                    op: "Trainer::step",
                    detail: format!("loss has {} elements", other.len()),
                });
            }
            other => {
                return Err(OjasError::Dtype {
                    op: "Trainer::step",
                    expected: DType::F32,
                    got: other.dtype(),
                });
            }
        };
        if !scalar.is_finite() {
            return Err(OjasError::NonFinite {
                op: "Trainer::step",
            });
        }
        self.0 = Some(scalar);
        Ok(())
    }
}

impl<B: Backend> StepProvider for GptStepProvider<B> {
    fn parameters(&self) -> &[ParamSpec] {
        &self.param_specs
    }

    fn hidden_size(&self) -> usize {
        self.spec.n_embd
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
        self.ready_settled().map_err(core_to_step_err)?;
        job.validate(self.spec.vocab)?;
        let t = job.tokens.len();
        if t > self.spec.max_seq {
            return Err(StepError::Contract(format!(
                "sequence length {t} exceeds max_seq {}",
                self.spec.max_seq
            )));
        }
        let d = self.spec.n_embd;
        let rope = self.rope_for(t).map_err(core_to_step_err)?;
        let values: Vec<Tensor> = self.slots.iter().map(|s| s.value.clone()).collect();
        self.tape.clear();
        let budget = self.tape.backend().budget().clone();
        let ids = Tensor::from_u32(job.tokens, &[1, t], &budget).map_err(core_to_step_err)?;

        let (ce_sum, taken_opt) = {
            let _region = Self::enter_autocast(self.tape.backend(), self.provider_cfg.autocast)
                .map_err(core_to_step_err)?;
            let params = bind(&mut self.tape, &self.spec, &values).map_err(core_to_step_err)?;
            let head = *params.head();
            let h = hidden(
                &mut self.tape,
                &self.spec,
                &params,
                None,
                &ids,
                &rope,
                self.provider_cfg.activations,
            )
            .map_err(core_to_step_err)?;
            let table = self.tape.reshape(h, &[t, d]).map_err(core_to_step_err)?;

            let n_rows = job.rows.positions.len();
            let mut ce_node = None;
            let mut ce_sum = 0.0f64;
            if n_rows > 0 {
                let pos_t = Tensor::from_u32(job.rows.positions, &[n_rows], &budget)
                    .map_err(core_to_step_err)?;
                let x = self
                    .tape
                    .embedding(table, pos_t)
                    .map_err(core_to_step_err)?;
                let tgt_t = Tensor::from_u32(job.rows.targets, &[n_rows], &budget)
                    .map_err(core_to_step_err)?;
                let loss_tensor = if job.rows.scale > 0.0 {
                    let loss = self
                        .tape
                        .linear_cross_entropy(x, head, tgt_t, None, self.provider_cfg.chunk)
                        .map_err(core_to_step_err)?;
                    let lv = self.tape.value(loss).map_err(core_to_step_err)?.clone();
                    ce_node = Some((loss, job.rows.scale * n_rows as f32));
                    lv
                } else {
                    self.tape
                        .linear_cross_entropy_value(x, head, &tgt_t, None, self.provider_cfg.chunk)
                        .map_err(core_to_step_err)?
                };
                self.tape.backend().sync().map_err(core_to_step_err)?;
                let host = self
                    .tape
                    .backend()
                    .download(&loss_tensor)
                    .map_err(core_to_step_err)?;
                let vals = host.to_f32_vec().map_err(core_to_step_err)?;
                let mean = vals
                    .first()
                    .copied()
                    .ok_or_else(|| StepError::Backend("empty loss tensor".into()))?;
                ce_sum = f64::from(mean) * (n_rows as f64);
            }

            let ext_node = if job.hidden_at.is_empty() {
                None
            } else {
                let callback = external.ok_or_else(|| {
                    StepError::Contract(
                        "hidden positions were requested without a gradient callback".into(),
                    )
                })?;
                let m = job.hidden_at.len();
                let h_pos =
                    Tensor::from_u32(job.hidden_at, &[m], &budget).map_err(core_to_step_err)?;
                let hv = self
                    .tape
                    .embedding(table, h_pos)
                    .map_err(core_to_step_err)?;
                self.tape.backend().sync().map_err(core_to_step_err)?;
                let hv_val = self.tape.value(hv).map_err(core_to_step_err)?.clone();
                let host = self
                    .tape
                    .backend()
                    .download(&hv_val)
                    .map_err(core_to_step_err)?
                    .to_f32_vec()
                    .map_err(core_to_step_err)?;
                let dh = callback(job.hidden_at, &host)?;
                if dh.len() != m * d {
                    return Err(StepError::Contract(format!(
                        "the outside loss returned {} values for {m} positions of width {d}",
                        dh.len()
                    )));
                }
                if let Some(i) = dh.iter().position(|x| !x.is_finite()) {
                    return Err(StepError::Contract(format!(
                        "the outside loss's gradient is {} at element {i}",
                        dh[i]
                    )));
                }
                let dh_t = Tensor::from_f32(&dh, &[1, m * d], &budget).map_err(core_to_step_err)?;
                let w = self.tape.frozen_leaf(dh_t).map_err(core_to_step_err)?;
                let x = self
                    .tape
                    .reshape(hv, &[1, m * d])
                    .map_err(core_to_step_err)?;
                Some(self.tape.linear(x, w).map_err(core_to_step_err)?)
            };

            let did_backward = match (ce_node, ext_node) {
                (None, None) => false,
                (Some((c, seed)), None) => {
                    self.tape
                        .backward_seeded(c, seed)
                        .map_err(core_to_step_err)?;
                    true
                }
                (None, Some(e)) => {
                    self.tape.backward(e).map_err(core_to_step_err)?;
                    true
                }
                (Some((c, seed)), Some(e)) => {
                    let k = self
                        .tape
                        .frozen_leaf(
                            Tensor::from_f32(&[seed], &[1, 1], &budget)
                                .map_err(core_to_step_err)?,
                        )
                        .map_err(core_to_step_err)?;
                    let c = self.tape.reshape(c, &[1, 1]).map_err(core_to_step_err)?;
                    let scaled = self.tape.mul(k, c).map_err(core_to_step_err)?;
                    let root = self.tape.add(scaled, e).map_err(core_to_step_err)?;
                    self.tape.backward(root).map_err(core_to_step_err)?;
                    true
                }
            };

            let taken_opt = if did_backward {
                let mut taken = Vec::with_capacity(self.grad_bank.len());
                for (slot, var) in self.slots.iter().zip(params.into_flat()) {
                    if matches!(slot.moments, Moments::Frozen) {
                        continue;
                    }
                    let grad = match self.tape.take_grad(var).map_err(core_to_step_err)? {
                        ojas_autograd::Grad::Present(g) => g,
                        _ => fresh(
                            self.tape.backend(),
                            &Tensor::zeros(&slot.info.shape, DType::F32, &budget)
                                .map_err(core_to_step_err)?,
                        )
                        .map_err(core_to_step_err)?,
                    };
                    taken.push(grad);
                }
                Some(taken)
            } else {
                None
            };
            (ce_sum, taken_opt)
        };

        self.tape.clear();
        drop(values);

        match (mode, taken_opt) {
            (BankMode::Overwrite, Some(taken)) => {
                for (slot, g) in self.grad_bank.iter_mut().zip(taken) {
                    *slot = Some(g);
                }
            }
            (BankMode::Add, Some(taken)) => {
                let backend = self.tape.backend();
                for (slot, g) in self.grad_bank.iter_mut().zip(taken) {
                    match slot {
                        Some(sum) => backend.accumulate_grad(sum, &g).map_err(core_to_step_err)?,
                        None => *slot = Some(g),
                    }
                }
            }
            (BankMode::Overwrite, None) => {
                self.zero_grad_bank().map_err(core_to_step_err)?;
            }
            (BankMode::Add, None) => {}
        }

        Ok(ce_sum)
    }

    fn grad_sq_norm(&mut self) -> Result<f64, StepError> {
        self.ready_settled().map_err(core_to_step_err)?;
        let backend = self.tape.backend();
        backend.sync().map_err(core_to_step_err)?;
        let mut sum_sq = 0.0f64;
        for (i, slot) in self.grad_bank.iter().enumerate() {
            let Some(g) = slot else {
                return Err(StepError::Contract(format!(
                    "grad_sq_norm called before accumulate filled slot {i}"
                )));
            };
            let host = backend.download(g).map_err(core_to_step_err)?;
            for &v in host.f32_slice().map_err(core_to_step_err)? {
                if !v.is_finite() {
                    return Ok(f64::NAN);
                }
                let vf = f64::from(v);
                sum_sq += vf * vf;
            }
        }
        Ok(sum_sq)
    }

    fn supports_lr_scale(&self) -> bool {
        true
    }

    fn adamw_step(
        &mut self,
        hyper: &AdamWConfig,
        step: u64,
        lr_scale: &[f64],
        weight_decay: &[f64],
    ) -> Result<(), StepError> {
        self.ready_settled().map_err(core_to_step_err)?;
        let expected_step = self
            .step
            .checked_add(1)
            .ok_or_else(|| StepError::Contract("step counter overflowed u64".into()))?;
        if step != expected_step {
            return Err(StepError::Contract(format!(
                "step {step} disagrees with provider step {}",
                self.step
            )));
        }
        let n_trainable = self.grad_bank.len();
        check_per_entry(n_trainable, lr_scale, weight_decay)?;
        if !(hyper.grad_scale.is_finite() && hyper.grad_scale > 0.0) {
            return Err(StepError::Contract(format!(
                "grad_scale must be finite and positive, got {}",
                hyper.grad_scale
            )));
        }
        if self.grad_bank.iter().any(Option::is_none) {
            return Err(StepError::Contract(
                "adamw_step called with an unfilled gradient bank".into(),
            ));
        }

        let mut configs = Vec::with_capacity(n_trainable);
        let mut idx = 0usize;
        for slot in &self.slots {
            if matches!(slot.moments, Moments::Frozen) {
                continue;
            }
            let lr = scaled_lr(lr_scale[idx], hyper.lr).map_err(core_to_step_err)?;
            let wd = weight_decay[idx];
            configs.push(match slot.moments {
                Moments::Muon { .. } => StepConfig::Muon(MuonNs5Config {
                    lr,
                    momentum: MUON_MOMENTUM,
                    weight_decay: wd,
                    nesterov: true,
                    ns5: self.provider_cfg.muon_ns5,
                }),
                Moments::AdamW { .. } => StepConfig::AdamW(AdamWConfig {
                    lr,
                    beta1: hyper.beta1,
                    beta2: hyper.beta2,
                    eps: hyper.eps,
                    weight_decay: wd,
                    grad_scale: 1.0,
                }),
                Moments::Frozen => unreachable!(),
            });
            idx += 1;
        }

        let mut grads: Vec<Tensor> = self
            .grad_bank
            .iter_mut()
            .map(|g| g.take().expect("checked non-empty"))
            .collect();
        if hyper.grad_scale != 1.0 {
            let scale = hyper.grad_scale as f32;
            let backend = self.tape.backend();
            for g in &mut grads {
                backend.scale_grad(g, scale).map_err(core_to_step_err)?;
            }
        }
        if let Err(err) = self.apply(&grads, &configs) {
            self.poison(&err);
            return Err(core_to_step_err(err));
        }
        match self.tape.backend().sync() {
            Ok(()) => {
                self.step = step;
                self.consecutive_skips = 0;
                Ok(())
            }
            Err(err @ OjasError::WaitTimeout { .. }) => {
                self.pending_settle.store(true, Ordering::Release);
                self.step = step;
                self.consecutive_skips = 0;
                Err(core_to_step_err(err))
            }
            Err(err) => {
                self.poison(&err);
                Err(core_to_step_err(err))
            }
        }
    }

    fn step_count(&self) -> u64 {
        self.step
    }

    fn read_parameters(&mut self) -> Result<Vec<Vec<f32>>, StepError> {
        self.ready_settled().map_err(core_to_step_err)?;
        let backend = self.tape.backend();
        backend.sync().map_err(core_to_step_err)?;
        let mut out = Vec::with_capacity(self.grad_bank.len());
        for slot in &self.slots {
            if matches!(slot.moments, Moments::Frozen) {
                continue;
            }
            let host = backend.download(&slot.value).map_err(core_to_step_err)?;
            out.push(host.to_f32_vec().map_err(core_to_step_err)?);
        }
        Ok(out)
    }

    fn describe(&self) -> String {
        format!(
            "gpt(layers={}, d={}, vocab={})",
            self.spec.n_layer, self.spec.n_embd, self.spec.vocab
        )
    }

    fn save_state(&mut self, dir: &Path) -> Result<Vec<PathBuf>, StepError> {
        self.ready_settled().map_err(core_to_step_err)?;
        let backend = self.tape.backend();
        backend.sync().map_err(core_to_step_err)?;
        let mut encoded: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
        let enc = |t: &Tensor| -> Result<Vec<u8>, StepError> {
            let host = backend.download(t).map_err(core_to_step_err)?;
            encode_f32_as(StDtype::F32, host.f32_slice().map_err(core_to_step_err)?)
                .map_err(|e| StepError::Backend(format!("encode: {}", e.detail())))
        };
        for slot in &self.slots {
            let shape: Vec<u64> = slot.info.shape.iter().map(|&d| d as u64).collect();
            encoded.push((
                format!("param.{}", slot.info.name),
                shape.clone(),
                enc(&slot.value)?,
            ));
            match &slot.moments {
                Moments::Frozen => {}
                Moments::Muon { momentum } => {
                    encoded.push((
                        format!("muon.{}", slot.info.name),
                        shape.clone(),
                        enc(momentum)?,
                    ));
                }
                Moments::AdamW { m, v } => {
                    encoded.push((format!("adam_m.{}", slot.info.name), shape.clone(), enc(m)?));
                    encoded.push((format!("adam_v.{}", slot.info.name), shape.clone(), enc(v)?));
                }
            }
        }
        let step_str = self.step.to_string();
        let tensors: Vec<TensorOut<'_>> = encoded
            .iter()
            .map(|(name, shape, data)| TensorOut {
                name,
                dtype: StDtype::F32,
                shape,
                data,
            })
            .collect();
        let path = dir.join("gpt_state.safetensors");
        let meta = [("ojas.step", step_str.as_str())];
        write_safetensors(&path, &tensors, &meta)
            .map_err(|e| StepError::Backend(format!("save_state: {}", e.detail())))?;
        Ok(vec![path])
    }

    fn load_state(&mut self, dir: &Path) -> Result<(), StepError> {
        self.ready_settled().map_err(core_to_step_err)?;
        let path = dir.join("gpt_state.safetensors");
        let file = fs::File::open(&path)
            .map_err(|e| StepError::Backend(format!("load_state {}: {e}", path.display())))?;
        let st = SafeTensors::from_file(file)
            .map_err(|e| StepError::Backend(format!("load_state: {}", e.detail())))?;
        let step: u64 = st
            .metadata()
            .get("ojas.step")
            .ok_or_else(|| StepError::Contract("gpt_state.safetensors missing ojas.step".into()))?
            .parse()
            .map_err(|e| StepError::Contract(format!("invalid ojas.step: {e}")))?;
        let backend = self.tape.backend();
        let budget = backend.budget().clone();
        let read_t = |name: &str, shape: &[usize]| -> Result<Tensor, StepError> {
            let host = Tensor::from_le_reader(shape, DType::F32, &budget, |offset, chunk| {
                st.read_into(name, offset, chunk)
                    .map_err(|e| OjasError::OutOfRange {
                        op: "GptStepProvider::load_state",
                        detail: e.detail().to_string(),
                    })
            })
            .map_err(core_to_step_err)?;
            backend.upload(&host).map_err(core_to_step_err)
        };
        let mut new_slots = Vec::with_capacity(self.slots.len());
        for slot in &self.slots {
            let value = read_t(&format!("param.{}", slot.info.name), &slot.info.shape)?;
            let moments = match &slot.moments {
                Moments::Frozen => Moments::Frozen,
                Moments::Muon { .. } => Moments::Muon {
                    momentum: read_t(&format!("muon.{}", slot.info.name), &slot.info.shape)?,
                },
                Moments::AdamW { .. } => Moments::AdamW {
                    m: read_t(&format!("adam_m.{}", slot.info.name), &slot.info.shape)?,
                    v: read_t(&format!("adam_v.{}", slot.info.name), &slot.info.shape)?,
                },
            };
            new_slots.push(Slot::new(slot.info.clone(), value, moments));
        }
        self.slots = new_slots;
        self.step = step;
        for g in &mut self.grad_bank {
            *g = None;
        }
        Ok(())
    }

    fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    fn poison_reason(&self) -> Option<&str> {
        self.poison_cause.get().map(String::as_str)
    }
}

/// Construct a unified [`Trainer<GptStepProvider<B>>`] for nanolab GPT training
/// backed by `bin` (supports both `Trainer::train` and [`GptTrainerExt`] methods).
pub fn gpt_trainer<B: Backend>(
    backend: B,
    spec: ModelSpec,
    params: &[Tensor],
    bin: TokenBin,
    provider_cfg: GptProviderConfig,
    train_cfg: TrainConfig,
) -> Result<Trainer<GptStepProvider<B>>, OjasError> {
    let provider = GptStepProvider::with_bin(backend, spec, params, bin, provider_cfg, &train_cfg)?;
    Ok(Trainer::new(provider, train_cfg))
}

/// Construct a unified [`Trainer<GptStepProvider<B>>`] with frozen base weights and
/// trainable per-projection LoRA adapters selected by `targets`.
#[allow(clippy::too_many_arguments)]
pub fn gpt_trainer_with_lora<B: Backend>(
    backend: B,
    spec: ModelSpec,
    params: &[Tensor],
    bin: TokenBin,
    provider_cfg: GptProviderConfig,
    train_cfg: TrainConfig,
    lora_cfg: LoraConfig,
    targets: LoraTargets,
    lora_seed: u64,
) -> Result<Trainer<GptStepProvider<B>>, OjasError> {
    let provider = GptStepProvider::with_bin_and_lora(
        backend,
        spec,
        params,
        bin,
        provider_cfg,
        &train_cfg,
        lora_cfg,
        targets,
        lora_seed,
    )?;
    Ok(Trainer::new(provider, train_cfg))
}

/// Extension methods on [`Trainer<GptStepProvider<B>>`] for nanolab sampled
/// stepping, token-batch stepping, and Checkpoint v1 directory save/resume.
pub trait GptTrainerExt<B: Backend> {
    /// One step on the next `grad_accum` sampled micro-batches from the attached `TokenBin`.
    fn step_sampled(&mut self) -> Result<StepReport, OjasError>;
    /// One step on caller-supplied micro-batches without advancing the sampler cursor.
    fn step_tokens(&mut self, batches: &[Batch]) -> Result<StepReport, OjasError>;
    /// Save a Checkpoint v1 directory (`model.safetensors`, `optim.safetensors`, `state.ojck`).
    fn save(&self, dir: &Path) -> Result<(), OjasError>;
    /// [`Self::save`] that polls `poll` between tensors and before the swap.
    fn save_polled(&self, dir: &Path, poll: SavePoll<'_>) -> Result<(), SaveError>;
    /// Settle a held [`OjasError::WaitTimeout`] from a previous step's closing sync.
    fn settle(&self) -> Result<(), OjasError>;
    /// Whether a previous step's closing sync timed out and has not been settled yet.
    fn pending_settle(&self) -> bool;
    /// Current sampler cursor `(epoch, window_ordinal)`.
    fn cursor(&self) -> DataCursor;
    /// 16 lowercase hex digit run id.
    fn run_id(&self) -> &str;
    /// SHA-256 hex digest of the backing `TokenBin`.
    fn shard_digest(&self) -> &str;
    /// Underlying backend.
    fn backend(&self) -> &B;
    /// Model specification.
    fn spec(&self) -> &ModelSpec;
    /// GPT-specific provider config.
    fn provider_config(&self) -> &GptProviderConfig;
    /// Borrow parameter `name`.
    fn param(&self, name: &str) -> Option<&Tensor>;
    /// Borrow optimizer moments for `name`.
    fn moments(&self, name: &str) -> Option<MomentsRef<'_>>;
}

impl<B: Backend> GptTrainerExt<B> for Trainer<GptStepProvider<B>> {
    fn step_sampled(&mut self) -> Result<StepReport, OjasError> {
        let cfg = self.config().clone();
        self.provider_mut().step_sampled(&cfg)
    }

    fn step_tokens(&mut self, batches: &[Batch]) -> Result<StepReport, OjasError> {
        let cfg = self.config().clone();
        self.provider_mut().step_tokens(batches, &cfg)
    }

    fn save(&self, dir: &Path) -> Result<(), OjasError> {
        self.provider().save(dir, self.config())
    }

    fn save_polled(&self, dir: &Path, poll: SavePoll<'_>) -> Result<(), SaveError> {
        self.provider().save_polled(dir, self.config(), poll)
    }

    fn settle(&self) -> Result<(), OjasError> {
        self.provider().settle()
    }

    fn pending_settle(&self) -> bool {
        self.provider().pending_settle()
    }

    fn cursor(&self) -> DataCursor {
        self.provider().cursor()
    }

    fn run_id(&self) -> &str {
        self.provider().run_id()
    }

    fn shard_digest(&self) -> &str {
        self.provider().shard_digest()
    }

    fn backend(&self) -> &B {
        self.provider().backend()
    }

    fn spec(&self) -> &ModelSpec {
        self.provider().spec()
    }

    fn provider_config(&self) -> &GptProviderConfig {
        self.provider().provider_config()
    }

    fn param(&self, name: &str) -> Option<&Tensor> {
        self.provider().param(name)
    }

    fn moments(&self, name: &str) -> Option<MomentsRef<'_>> {
        self.provider().moments(name)
    }
}

fn check_host_params(
    op: &'static str,
    table: &[ParamInfo],
    params: &[Tensor],
) -> Result<(), OjasError> {
    if params.len() != table.len() {
        return Err(OjasError::Shape {
            op,
            detail: format!("{} tensors for {} parameters", params.len(), table.len()),
        });
    }
    for (info, host) in table.iter().zip(params) {
        if host.dtype() != DType::F32 || host.shape() != info.shape.as_slice() {
            return Err(OjasError::Shape {
                op,
                detail: format!(
                    "{}: {:?} {:?}, expected F32 {:?}",
                    info.name,
                    host.dtype(),
                    host.shape(),
                    info.shape
                ),
            });
        }
    }
    Ok(())
}

fn upload_initial_slots<B: Backend>(
    backend: &B,
    spec: &ModelSpec,
    table: &[ParamInfo],
    params: &[Tensor],
    seq_len: usize,
) -> Result<Vec<Slot>, OjasError> {
    backend
        .budget()
        .check_room(state_bytes(table, spec, seq_len)?)?;
    GptStepProvider::preflight_backend(backend, spec)?;
    let mut slots = Vec::with_capacity(table.len());
    for (info, host) in table.iter().zip(params) {
        let value = fresh(backend, host)?;
        let zeros = || {
            fresh(
                backend,
                &Tensor::zeros(&info.shape, DType::F32, backend.budget())?,
            )
        };
        let moments = match (info.trains, info.group) {
            (false, _) => Moments::Frozen,
            (true, OptimGroup::MuonMatrix) => Moments::Muon { momentum: zeros()? },
            (true, OptimGroup::AdamEmbedding | OptimGroup::AdamVector) => Moments::AdamW {
                m: zeros()?,
                v: zeros()?,
            },
        };
        slots.push(Slot::new(info.clone(), value, moments));
    }
    Ok(slots)
}

fn valid_targets(targets: &[u32], ignore: Option<u32>) -> u64 {
    targets.iter().filter(|&&t| ignore != Some(t)).count() as u64
}

fn check_ids(ids: &[u32], vocab: usize) -> Result<(), OjasError> {
    for (n, &id) in ids.iter().enumerate() {
        if u64::from(id) >= vocab as u64 {
            return Err(OjasError::OutOfRange {
                op: "Trainer::step",
                detail: format!("token id {id} at {n} is outside vocab {vocab}"),
            });
        }
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq)]
struct MicroWeights {
    weights: Vec<f32>,
    uniform: bool,
    run: usize,
}

impl MicroWeights {
    fn new(counts: &[u64]) -> Result<Self, OjasError> {
        const OP: &str = "Trainer::step";
        let mut total = 0u64;
        for &n in counts {
            total = total.checked_add(n).ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: "valid target count overflows u64".to_string(),
            })?;
        }
        let Some(first) = counts.iter().copied().find(|&n| n > 0) else {
            return Err(OjasError::NonFinite { op: OP });
        };
        let run = counts.iter().filter(|&&n| n > 0).count();
        let uniform = counts.iter().all(|&n| n == 0 || n == first);
        let weights = counts
            .iter()
            .map(|&n| match n {
                0 => 0.0,
                _ if uniform => 1.0 / run as f32,
                _ => (n as f64 / total as f64) as f32,
            })
            .collect();
        Ok(Self {
            weights,
            uniform,
            run,
        })
    }

    fn report(&self, loss_sum: f32) -> f32 {
        if self.uniform {
            loss_sum / self.run as f32
        } else {
            loss_sum
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum StepConfig {
    Muon(MuonNs5Config),
    AdamW(AdamWConfig),
}

/// A new allocation on `backend` holding `host`'s values, owned by the
/// caller alone. A host tensor is required: on the CPU, `ojas_core::BackendCore::upload`
/// of a host tensor shares it, whereas [`ojas_core::upload_from`] always allocates
/// fresh storage on both CPU and Metal.
fn fresh<B: Backend + ?Sized>(backend: &B, host: &Tensor) -> Result<Tensor, OjasError> {
    if host.device().is_some() {
        return Err(OjasError::Placement {
            op: "Trainer::new",
            expected: None,
            found: host.device(),
        });
    }
    if backend.id() == BackendId::Cpu && !host.is_contiguous()? {
        return Tensor::from_f32(host.f32_slice()?, host.shape(), backend.budget());
    }
    crate::upload_host_tensor(backend, host)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_core::{Budget, Numerics};
    use ojas_cpu::CpuBackend;
    use ojas_train::lm::{NextToken, WindowBatch};
    use ojas_train::run_control::MonotonicClock;

    #[test]
    fn equal_counts_keep_the_one_over_k_seed() {
        for k in [1usize, 2, 3, 5, 6, 7, 10, 100, 1000, 4096] {
            for n in [1u64, 3, 64, 4096] {
                let w = MicroWeights::new(&vec![n; k]).unwrap();
                assert!(w.uniform && w.run == k);
                let seed = (1.0 / k as f32).to_bits();
                assert!(w.weights.iter().all(|x| x.to_bits() == seed), "k {k} n {n}");
            }
        }
        for k in 1..=MAX_ACCUM as u64 {
            let general = (1.0f64 / k as f64) as f32;
            let seed = 1.0f32 / k as f32;
            assert_eq!(general.to_bits(), seed.to_bits(), "k {k}");
            let by_share = (7.0f64 / (7 * k) as f64) as f32;
            assert_eq!(by_share.to_bits(), seed.to_bits(), "k {k} share");
        }
    }

    #[test]
    fn uneven_counts_weigh_by_share_and_an_empty_batch_by_zero() {
        let w = MicroWeights::new(&[8, 1]).unwrap();
        assert!(!w.uniform);
        assert_eq!(
            w.weights,
            vec![(8.0f64 / 9.0) as f32, (1.0f64 / 9.0) as f32]
        );
        let w = MicroWeights::new(&[0, 5, 0, 5]).unwrap();
        assert!(w.uniform && w.run == 2);
        assert_eq!(w.weights, vec![0.0, 0.5, 0.0, 0.5]);
        assert_eq!(w.report(3.0), 1.5);
        let w = MicroWeights::new(&[3, 0, 1]).unwrap();
        assert_eq!(w.weights, vec![0.75, 0.0, 0.25]);
        assert_eq!(w.report(3.0), 3.0);
        assert!(matches!(
            MicroWeights::new(&[0, 0]),
            Err(OjasError::NonFinite { .. })
        ));
        assert!(matches!(
            MicroWeights::new(&[u64::MAX, 1]),
            Err(OjasError::OutOfRange { .. })
        ));
    }

    #[test]
    fn ids_outside_the_vocabulary_are_refused() {
        assert!(check_ids(&[0, 255], 256).is_ok());
        assert!(matches!(
            check_ids(&[1, 256], 256),
            Err(OjasError::OutOfRange { .. })
        ));
        assert_eq!(valid_targets(&[7, 1, 7, 2], Some(7)), 2);
        assert_eq!(valid_targets(&[7, 1, 7, 2], None), 4);
    }

    #[test]
    fn a_trainable_slot_without_a_gradient_fails_the_step_and_changes_nothing() {
        let spec = ModelSpec::tiny();
        let budget = Budget::new(1 << 30);
        let params = crate::init_params(&spec, 5, &budget).unwrap();
        let path = std::env::temp_dir().join(format!(
            "ojas-model-trainer-unit-{}.bin",
            std::process::id()
        ));
        let tokens: Vec<u8> = (0..20_000u32)
            .flat_map(|i| (((i * 5 + 3) % 256) as u16).to_le_bytes())
            .collect();
        std::fs::write(&path, &tokens).unwrap();
        let bin = TokenBin::open_headerless(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let schedule = LrSchedule::cosine(2, 40).unwrap();
        let train_cfg = gpt_train_config(1, 1337, schedule);
        let provider_cfg = GptProviderConfig::new(2, 32);
        let backend = CpuBackend::new(Budget::new(1 << 30)).with_numerics(Numerics::Exact);
        let mut t = gpt_trainer(backend, spec, &params, bin, provider_cfg, train_cfg).unwrap();
        let unused = t
            .provider()
            .slots
            .iter()
            .position(|s| !s.info.trains)
            .unwrap();
        let zeros = || Tensor::zeros(&[1], DType::F32, t.backend().budget()).unwrap();
        let moments = Moments::AdamW {
            m: zeros(),
            v: zeros(),
        };
        let name = t.provider().slots[unused].info.name.clone();
        t.provider_mut().slots[unused].moments = moments;
        let before: Vec<Vec<f32>> = t
            .provider()
            .slots
            .iter()
            .map(|s| s.value.to_f32_vec().unwrap())
            .collect();
        let x: Vec<u32> = (0..64).map(|i| (i * 29 + 1) % 256).collect();
        let y: Vec<u32> = x.iter().map(|v| (v * 5 + 3) % 256).collect();
        let batch = Batch {
            x,
            y,
            batch: 2,
            seq_len: 32,
        };
        let err = t.step_tokens(&[batch]).unwrap_err();
        assert!(
            matches!(&err, OjasError::Shape { detail, .. }
                if *detail == format!("{name} received no gradient")),
            "{err:?}"
        );
        assert_eq!(t.step_count(), 0);
        for (slot, want) in t.provider().slots.iter().zip(&before) {
            assert_eq!(
                &slot.value.to_f32_vec().unwrap(),
                want,
                "{}",
                slot.info.name
            );
        }
    }

    #[test]
    fn gpt_step_provider_trains_through_unified_trainer_loop() {
        let spec = ModelSpec::tiny();
        let budget = Budget::new(1 << 30);
        let params = crate::init_params(&spec, 7, &budget).unwrap();
        let backend = CpuBackend::new(Budget::new(1 << 30)).with_numerics(Numerics::Exact);
        let provider =
            GptStepProvider::new(backend, spec, &params, GptProviderConfig::new(1, 16)).unwrap();
        let schedule = LrSchedule::cosine(1, 10).unwrap();
        let cfg = gpt_train_config(1, 42, schedule);
        let mut trainer = Trainer::new(provider, cfg);
        let before = trainer.provider_mut().read_parameters().unwrap();
        let mk_batch = |index: u64, mul: u32, add: u32| {
            let seq: Vec<u32> = (0..17u32)
                .map(|i| (i * mul + add) % spec.vocab as u32)
                .collect();
            Ok(WindowBatch {
                index,
                tokens: seq[..16].to_vec(),
                targets: seq[1..17].to_vec(),
            })
        };
        let windows = vec![mk_batch(0, 5, 3), mk_batch(1, 7, 1)];
        let mut obj = NextToken::new(1).unwrap();
        let mut hooks = ojas_train::trainer::Hooks::default();
        let out = trainer
            .train(&mut obj, windows, &MonotonicClock::new(), None, &mut hooks)
            .unwrap();
        let after = trainer.provider_mut().read_parameters().unwrap();
        assert_eq!(out.optimizer_steps, 2);
        assert_eq!(trainer.step_count(), 2);
        assert!(out.loss_log.points().iter().all(|p| p.loss.is_finite()));
        assert_ne!(
            before, after,
            "unified trainer loop must update trainable parameters"
        );
    }
}
