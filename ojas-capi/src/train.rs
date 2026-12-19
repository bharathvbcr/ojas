//! Training: TRAIN_OPEN, TRAIN_STEP (sampled or caller tokens), SAVE and
//! RESUME, over `ojas_model::Trainer` on the session's device.
//!
//! Every call holds the session's model for its whole run and ends with
//! [`crate::settled`], so a fault a device deferred is this call's error.
//! A cancelled save leaves the old checkpoint whole and no stage; a save into
//! a directory that is neither empty nor a checkpoint is refused untouched.
//! A cancelled step commits nothing: the session's backend refuses ops once
//! the call is cancelled, but only ops before the trainer's optimizer
//! (`crate::gate`). A step that fails in its optimizer or finish leaves the
//! trainer poisoned (`ojas:E_POISONED:`); Step, Save and Sample then refuse
//! until a Resume.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use ojas_autograd::Tape;
use ojas_core::{
    AdamWConfig, Autocast, AutocastMode, Backend, BackendId, DType, OjasError, Tensor,
};
use ojas_cpu::{scaled_lr, CosineSchedule, LrSchedule, WsdSchedule};
use ojas_data::{Batch, BinLayout, TokenBin, TokenWidth};
use ojas_model::{ModelSpec, NonFinitePolicy, SaveError, TrainConfig, Trainer};

use crate::gate::Check;
use crate::load::{self, Verified, PLACEMENT_FIELDS};
use crate::lora::{forward_logits_eval, forward_logits_tape, LoraState};
use crate::model::{on_model, Build, Model, Weights};
use crate::score::validate_token_ids;
use crate::session;
use crate::wire::{field, required, tag, Fields, Kind, Reader};

pub const BIN_HEADERLESS: u32 = 0;
pub const BIN_FINEWEB: u32 = 1;
pub const BIN_HEADERLESS_U32: u32 = 2;
pub const BIN_FINEWEB_U32: u32 = 3;

pub const SCHEDULE_COSINE: u32 = 0;
pub const SCHEDULE_WSD: u32 = 1;

pub const STEP_SAMPLED: u32 = 0;
pub const STEP_TOKENS: u32 = 1;
/// Train step mode: weighted/masked binary cross-entropy with logits.
pub const STEP_BCE: u32 = 2;
/// Train step mode: Direct Preference Optimization (DPO).
pub const STEP_DPO: u32 = 3;

/// Training objective: next-token cross-entropy (default).
pub const OBJ_NEXT_TOKEN_CE: u32 = 0;
/// Training objective: binary cross-entropy with logits (`STEP_BCE`).
pub const OBJ_BCE_LOGITS: u32 = 1;
/// Training objective: Direct Preference Optimization (`STEP_DPO`).
pub const OBJ_DPO: u32 = 2;

/// Bytes of a TRAIN_STEP result: loss f32, grad norm f32, Muon LR f64,
/// AdamW LR f64, step u64, tokens u64.
pub const STEP_RESULT_BYTES: usize = 40;

const TRAIN_FIELDS: [(u32, &str, Kind); 20] = [
    (tag::TOKEN_BIN, "token_bin", Kind::Str),
    (tag::BIN_FORMAT, "bin_format", Kind::U32),
    (tag::BATCH, "batch", Kind::U32),
    (tag::SEQ, "seq", Kind::U32),
    (tag::ACCUM, "accum", Kind::U32),
    (tag::DATA_SEED, "data_seed", Kind::U64),
    (tag::SCHEDULE, "schedule", Kind::U32),
    (tag::WARMUP, "warmup", Kind::U64),
    (tag::TOTAL, "total", Kind::U64),
    (tag::DECAY_FRAC, "decay_frac", Kind::F64),
    (tag::MATRIX_LR, "matrix_lr", Kind::F64),
    (tag::ADAM_LR, "adam_lr", Kind::F64),
    (tag::GRAD_CLIP, "grad_clip", Kind::F32),
    (tag::ON_NONFINITE, "on_nonfinite", Kind::U32),
    (tag::TOKENIZER_HASH, "tokenizer_hash", Kind::Bytes32),
    (tag::AUTOCAST, "autocast", Kind::U32),
    (tag::OBJECTIVE, "objective", Kind::U32),
    (tag::DPO_BETA, "dpo_beta", Kind::F32),
    (tag::DPO_LORA_REF_TOGGLE, "dpo_lora_ref_toggle", Kind::U32),
    (tag::BCE_POS_WEIGHT, "bce_pos_weight", Kind::F32),
];

/// Session-bound trainer state for BCE and DPO objectives.
pub struct ObjectiveTrainer {
    /// Objective selector (`OBJ_BCE_LOGITS` or `OBJ_DPO`).
    pub objective: u32,
    /// Shared training hyperparameters (LR, schedule, grad_clip, etc.).
    pub cfg: TrainConfig,
    /// DPO inverse-temperature `beta` (positive finite).
    pub dpo_beta: f32,
    /// When true, `STEP_DPO` computes reference log-probs by toggling the
    /// session's attached LoRA adapter off instead of requiring caller values.
    pub dpo_lora_ref_toggle: bool,
    /// Positive-class weight for `OBJ_BCE_LOGITS` (positive finite, default 1.0).
    pub bce_pos_weight: f32,
    /// Completed optimizer steps.
    pub step: u64,
    /// Cumulative tokens processed.
    pub tokens: u64,
    /// AdamW `(m1, m2)` buffers per trainable tensor, lazily initialized on
    /// first step so attaching/detaching LoRA before step 1 matches cleanly.
    pub moments: Vec<(Tensor, Tensor)>,
    /// Whether `moments` were sized for LoRA (`true`) or base weights (`false`).
    pub moments_for_lora: Option<bool>,
}

/// A token bin and the config to train on it.
struct Setup {
    bin: TokenBin,
    cfg: TrainConfig,
}

/// Parsed open request: either the standard next-token CE trainer or an
/// objective trainer (BCE / DPO).
enum OpenSetup {
    NextToken(Setup),
    Objective(ObjectiveTrainer),
}

fn usize_of(f: &Fields<'_>, t: u32) -> Result<usize, String> {
    usize::try_from(required(f.u32(t), t)?).map_err(|_| "train: size exceeds usize".to_string())
}

fn parse_train_config(f: &Fields<'_>) -> Result<TrainConfig, String> {
    let warmup = required(f.u64(tag::WARMUP), tag::WARMUP)?;
    let total = required(f.u64(tag::TOTAL), tag::TOTAL)?;
    let show = |e: OjasError| crate::ojas_error("train", &e);
    let schedule = match required(f.u32(tag::SCHEDULE), tag::SCHEDULE)? {
        SCHEDULE_COSINE => {
            if f.f64(tag::DECAY_FRAC).is_some() {
                return Err(
                    "train: decay_frac is a WSD field; the cosine schedule refuses it".into(),
                );
            }
            LrSchedule::from(CosineSchedule::new(warmup, total).map_err(show)?)
        }
        SCHEDULE_WSD => {
            let decay = required(f.f64(tag::DECAY_FRAC), tag::DECAY_FRAC)?;
            LrSchedule::from(WsdSchedule::new(warmup, total, decay).map_err(show)?)
        }
        other => return Err(format!("train: unknown schedule {other}")),
    };
    let mut cfg = TrainConfig::nanolab(
        usize_of(f, tag::BATCH)?,
        usize_of(f, tag::SEQ)?,
        usize_of(f, tag::ACCUM)?,
        required(f.u64(tag::DATA_SEED), tag::DATA_SEED)?,
        schedule,
    );
    cfg.matrix_lr = required(f.f64(tag::MATRIX_LR), tag::MATRIX_LR)?;
    cfg.adam_lr = required(f.f64(tag::ADAM_LR), tag::ADAM_LR)?;
    cfg.grad_clip = required(f.f32(tag::GRAD_CLIP), tag::GRAD_CLIP)?;
    cfg.on_nonfinite = match required(f.u32(tag::ON_NONFINITE), tag::ON_NONFINITE)? {
        0 => NonFinitePolicy::Abort,
        1 => NonFinitePolicy::SkipBatch,
        other => return Err(format!("train: unknown on_nonfinite {other}")),
    };
    if let Some(hash) = f.bytes32(tag::TOKENIZER_HASH) {
        cfg.tokenizer_hash = hash;
    }
    cfg.autocast = autocast_mode(f.u32(tag::AUTOCAST))?;
    cfg.validate().map_err(show)?;
    Ok(cfg)
}

/// Every field is required except `decay_frac` (WSD only, and refused for
/// cosine) and `tokenizer_hash` (zeros). The bin is opened under the root.
fn setup(f: &Fields<'_>) -> Result<Setup, String> {
    let cfg = parse_train_config(f)?;
    let raw = required(f.str(tag::TOKEN_BIN), tag::TOKEN_BIN)?;
    let format = required(f.u32(tag::BIN_FORMAT), tag::BIN_FORMAT)?;
    let bin = open_bin(raw, format)?;
    Ok(Setup { bin, cfg })
}

fn open_setup(f: &Fields<'_>) -> Result<OpenSetup, String> {
    let objective = f.u32(tag::OBJECTIVE).unwrap_or(OBJ_NEXT_TOKEN_CE);
    match objective {
        OBJ_NEXT_TOKEN_CE => {
            if f.f32(tag::DPO_BETA).is_some()
                || f.u32(tag::DPO_LORA_REF_TOGGLE).is_some()
                || f.f32(tag::BCE_POS_WEIGHT).is_some()
            {
                return Err(
                    "train_open: BCE/DPO option fields are refused for OBJ_NEXT_TOKEN_CE".into(),
                );
            }
            Ok(OpenSetup::NextToken(setup(f)?))
        }
        OBJ_BCE_LOGITS => {
            if f.f32(tag::DPO_BETA).is_some() || f.u32(tag::DPO_LORA_REF_TOGGLE).is_some() {
                return Err("train_open: DPO option fields are refused for OBJ_BCE_LOGITS".into());
            }
            let pos_weight = f.f32(tag::BCE_POS_WEIGHT).unwrap_or(1.0);
            if !pos_weight.is_finite() || pos_weight <= 0.0 {
                return Err(format!(
                    "train_open: bce_pos_weight {pos_weight} must be finite and positive"
                ));
            }
            let cfg = parse_train_config(f)?;
            Ok(OpenSetup::Objective(ObjectiveTrainer {
                objective: OBJ_BCE_LOGITS,
                cfg,
                dpo_beta: 0.1,
                dpo_lora_ref_toggle: false,
                bce_pos_weight: pos_weight,
                step: 0,
                tokens: 0,
                moments: Vec::new(),
                moments_for_lora: None,
            }))
        }
        OBJ_DPO => {
            if f.f32(tag::BCE_POS_WEIGHT).is_some() {
                return Err("train_open: bce_pos_weight is refused for OBJ_DPO".into());
            }
            let beta = f.f32(tag::DPO_BETA).unwrap_or(0.1);
            if !beta.is_finite() || beta <= 0.0 {
                return Err(format!(
                    "train_open: dpo_beta {beta} must be finite and positive"
                ));
            }
            let lora_ref_toggle = match f.u32(tag::DPO_LORA_REF_TOGGLE) {
                None | Some(1) => true,
                Some(0) => false,
                Some(other) => {
                    return Err(format!(
                        "train_open: dpo_lora_ref_toggle must be 0 or 1, got {other}"
                    ));
                }
            };
            let cfg = parse_train_config(f)?;
            Ok(OpenSetup::Objective(ObjectiveTrainer {
                objective: OBJ_DPO,
                cfg,
                dpo_beta: beta,
                dpo_lora_ref_toggle: lora_ref_toggle,
                bce_pos_weight: 1.0,
                step: 0,
                tokens: 0,
                moments: Vec::new(),
                moments_for_lora: None,
            }))
        }
        other => Err(format!("train_open: unknown objective {other}")),
    }
}

/// Absent or 0 is off. 1 is bf16. Anything else fails closed.
fn autocast_mode(value: Option<u32>) -> Result<AutocastMode, String> {
    match value {
        None | Some(0) => Ok(AutocastMode::Off),
        Some(1) => Ok(AutocastMode::Bf16),
        Some(other) => Err(format!("train: unknown autocast {other}")),
    }
}

/// The token bin `raw` under the root. [`TokenBin::from_file`] takes the
/// descriptor opened here with `O_NOFOLLOW`; nothing is reopened by path.
fn open_bin(raw: &str, format: u32) -> Result<TokenBin, String> {
    let layout = match format {
        BIN_HEADERLESS => BinLayout::Headerless(TokenWidth::U16),
        BIN_FINEWEB => BinLayout::FineWeb(None),
        BIN_HEADERLESS_U32 => BinLayout::Headerless(TokenWidth::U32),
        BIN_FINEWEB_U32 => BinLayout::FineWeb(Some(TokenWidth::U32)),
        other => return Err(format!("train: unknown bin_format {other}")),
    };
    let Verified { path, file } = Verified::open(raw)?;
    TokenBin::from_file(file, layout)
        .map_err(|e| format!("token bin: {}: {}", path.display(), e.detail()))
}

/// TRAIN_OPEN: `id: u64`, then the train fields. The session's resident
/// weights become the trainer's (`Trainer::new` copies them; the resident
/// copy is dropped only once the trainer exists). A session that already
/// trains is refused.
pub fn open_request(bytes: &[u8], mut check: Check) -> Result<(), String> {
    check()?;
    let mut r = Reader::new(bytes);
    let id = r.u64()?;
    let f = Fields::read(&mut r, &TRAIN_FIELDS)?;
    r.finish()?;
    let session = session::require(id)?;
    let parsed = open_setup(&f)?;
    let mut guard = session.lock_state()?;
    let state = &mut *guard;
    if state.objective.is_some() {
        return Err("train_open: this model already has a trainer".to_string());
    }
    match parsed {
        OpenSetup::NextToken(setup) => {
            let armed = state.slot.arm(check);
            on_model!(&mut state.engine, m => {
                let opened = open_on(m, setup).map_err(|e| armed.report("train_open", &e));
                m.finished("train_open", &armed, opened)
            })
        }
        OpenSetup::Objective(obj) => {
            let has_ce = on_model!(&state.engine, m => m.trainer().is_some());
            if has_ce {
                return Err("train_open: this model already has a trainer".to_string());
            }
            state.objective = Some(obj);
            Ok(())
        }
    }
}

fn open_on<B: Backend + Clone>(m: &mut Model<B>, setup: Setup) -> Result<(), OjasError> {
    let Weights::Resident(weights) = &m.weights else {
        return Err(OjasError::Unsupported {
            op: "train_open",
            detail: "this model already has a trainer".to_string(),
        });
    };
    // `Trainer::new` copies host tensors; a device tensor comes back first.
    let host = weights
        .iter()
        .map(|t| match t.device() {
            Some(_) => m.backend.download(t),
            None => Ok(t.clone()),
        })
        .collect::<Result<Vec<Tensor>, OjasError>>()?;
    let trainer = Trainer::new(
        Autocast::new(m.backend.clone()),
        m.spec,
        &host,
        setup.bin,
        setup.cfg,
    )?;
    m.weights = Weights::Training(Box::new(trainer));
    Ok(())
}

/// What one step returns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepOut {
    pub loss: f32,
    pub grad_norm: f32,
    /// The Muon learning rate this step applied (`matrix_lr` x schedule).
    pub matrix_lr: f64,
    /// The AdamW learning rate this step applied (`adam_lr` x schedule).
    pub adam_lr: f64,
    /// Completed steps after this one.
    pub step: u64,
    pub tokens: u64,
}

impl StepOut {
    pub fn to_bytes(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(STEP_RESULT_BYTES);
        out.extend_from_slice(&self.loss.to_le_bytes());
        out.extend_from_slice(&self.grad_norm.to_le_bytes());
        out.extend_from_slice(&self.matrix_lr.to_le_bytes());
        out.extend_from_slice(&self.adam_lr.to_le_bytes());
        out.extend_from_slice(&self.step.to_le_bytes());
        out.extend_from_slice(&self.tokens.to_le_bytes());
        out
    }
}

/// Parsed `OP_TRAIN_STEP` payload.
enum StepMode {
    Sampled,
    Tokens(Vec<Batch>),
    Bce(BceStepInput),
    Dpo(DpoStepInput),
}

struct BceStepInput {
    prompt: Vec<u32>,
    batch: usize,
    seq: usize,
    candidates: Option<Vec<u32>>,
    targets: Vec<f32>,
    weights: Option<Vec<f32>>,
    mask: Option<Vec<f32>>,
}

struct DpoStepInput {
    chosen: Vec<u32>,
    rejected: Vec<u32>,
    batch: usize,
    seq_c: usize,
    seq_r: usize,
    prompt_len: usize,
    ref_chosen_logp: Option<Vec<f32>>,
    ref_rejected_logp: Option<Vec<f32>>,
}

fn read_bce_input(r: &mut Reader<'_>) -> Result<BceStepInput, String> {
    let f = Fields::read(
        r,
        &[
            field(tag::PROMPT, Kind::U32s),
            field(tag::BATCH, Kind::U32),
            field(tag::CANDIDATE_TOKENS, Kind::U32s),
            field(tag::BCE_TARGETS, Kind::F32s),
            field(tag::BCE_WEIGHTS, Kind::F32s),
            field(tag::BCE_MASK, Kind::F32s),
        ],
    )?;
    let prompt = required(f.u32s(tag::PROMPT), tag::PROMPT)?;
    let batch = usize::try_from(f.u32(tag::BATCH).unwrap_or(1))
        .map_err(|_| "train_step: batch exceeds usize".to_string())?;
    if batch == 0 || prompt.is_empty() || !prompt.len().is_multiple_of(batch) {
        return Err(format!(
            "train_step: shape: prompt length {} is not a positive multiple of batch {batch}",
            prompt.len()
        ));
    }
    let seq = prompt.len() / batch;
    let targets = required(f.f32s(tag::BCE_TARGETS), tag::BCE_TARGETS)?;
    Ok(BceStepInput {
        prompt,
        batch,
        seq,
        candidates: f.u32s(tag::CANDIDATE_TOKENS),
        targets,
        weights: f.f32s(tag::BCE_WEIGHTS),
        mask: f.f32s(tag::BCE_MASK),
    })
}

fn read_dpo_input(r: &mut Reader<'_>) -> Result<DpoStepInput, String> {
    let f = Fields::read(
        r,
        &[
            field(tag::CHOSEN_IDS, Kind::U32s),
            field(tag::REJECTED_IDS, Kind::U32s),
            field(tag::BATCH, Kind::U32),
            field(tag::PROMPT_LEN, Kind::U32),
            field(tag::REF_CHOSEN_LOGP, Kind::F32s),
            field(tag::REF_REJECTED_LOGP, Kind::F32s),
        ],
    )?;
    let chosen = required(f.u32s(tag::CHOSEN_IDS), tag::CHOSEN_IDS)?;
    let rejected = required(f.u32s(tag::REJECTED_IDS), tag::REJECTED_IDS)?;
    let batch = usize::try_from(f.u32(tag::BATCH).unwrap_or(1))
        .map_err(|_| "train_step: batch exceeds usize".to_string())?;
    if batch == 0
        || chosen.is_empty()
        || rejected.is_empty()
        || !chosen.len().is_multiple_of(batch)
        || !rejected.len().is_multiple_of(batch)
    {
        return Err(
            "train_step: shape: chosen/rejected ids must be positive multiples of batch".into(),
        );
    }
    let seq_c = chosen.len() / batch;
    let seq_r = rejected.len() / batch;
    let prompt_len = usize::try_from(f.u32(tag::PROMPT_LEN).unwrap_or(1))
        .map_err(|_| "train_step: prompt_len exceeds usize".to_string())?;
    if prompt_len == 0 || prompt_len >= seq_c || prompt_len >= seq_r {
        return Err(format!(
            "train_step: shape: prompt_len {prompt_len} must satisfy 1 <= prompt_len < min(seq_c={seq_c}, seq_r={seq_r})"
        ));
    }
    Ok(DpoStepInput {
        chosen,
        rejected,
        batch,
        seq_c,
        seq_r,
        prompt_len,
        ref_chosen_logp: f.f32s(tag::REF_CHOSEN_LOGP),
        ref_rejected_logp: f.f32s(tag::REF_REJECTED_LOGP),
    })
}

/// TRAIN_STEP: `id: u64, mode: u32`. Mode [`STEP_SAMPLED`] takes nothing
/// more and steps on the trainer's next K sampled micro-batches. Mode
/// [`STEP_TOKENS`] takes `k: u32, seq: u32`, then per micro-batch
/// `rows: u32, x: [u32; rows*seq], y: [u32; rows*seq]`; the cursor does not
/// move. Modes [`STEP_BCE`] and [`STEP_DPO`] take TLV option records.
pub fn step_request(bytes: &[u8], mut check: Check) -> Result<StepOut, String> {
    check()?;
    let mut r = Reader::new(bytes);
    let id = r.u64()?;
    let mode = match r.u32()? {
        STEP_SAMPLED => StepMode::Sampled,
        STEP_TOKENS => StepMode::Tokens(read_batches(&mut r)?),
        STEP_BCE => StepMode::Bce(read_bce_input(&mut r)?),
        STEP_DPO => StepMode::Dpo(read_dpo_input(&mut r)?),
        other => return Err(format!("train_step: shape: unknown mode {other}")),
    };
    r.finish()?;
    let session = session::require(id)?;
    let mut guard = session.lock_state()?;
    let state = &mut *guard;
    let has_any_trainer =
        state.objective.is_some() || on_model!(&state.engine, m => m.trainer().is_some());
    if has_any_trainer && state.decoder.take().is_some() {
        state.decoder_invalidated = true;
    }
    match mode {
        StepMode::Sampled => {
            let armed = state.slot.arm(check);
            on_model!(&mut state.engine, m => {
                let stepped = m
                    .settle_pending(&armed)
                    .and_then(|()| step_on(m, None))
                    .map_err(|e| armed.report("train_step", &e));
                m.finished("train_step", &armed, stepped)
            })
        }
        StepMode::Tokens(batches) => {
            let armed = state.slot.arm(check);
            on_model!(&mut state.engine, m => {
                let stepped = m
                    .settle_pending(&armed)
                    .and_then(|()| step_on(m, Some(&batches)))
                    .map_err(|e| armed.report("train_step", &e));
                m.finished("train_step", &armed, stepped)
            })
        }
        StepMode::Bce(input) => {
            let Some(obj) = state.objective.as_mut() else {
                return Err("train_step: no BCE trainer is open on this model".to_string());
            };
            if obj.objective != OBJ_BCE_LOGITS {
                return Err("train_step: open trainer objective is not OBJ_BCE_LOGITS".to_string());
            }
            let lora = state.lora.as_mut();
            let armed = state.slot.arm(check);
            on_model!(&mut state.engine, m => {
                let stepped = m
                    .settle_pending(&armed)
                    .and_then(|()| step_bce_on(m, obj, lora, &input))
                    .map_err(|e| armed.report("train_step", &e));
                m.finished("train_step", &armed, stepped)
            })
        }
        StepMode::Dpo(input) => {
            let Some(obj) = state.objective.as_mut() else {
                return Err("train_step: no DPO trainer is open on this model".to_string());
            };
            if obj.objective != OBJ_DPO {
                return Err("train_step: open trainer objective is not OBJ_DPO".to_string());
            }
            let lora = state.lora.as_mut();
            let armed = state.slot.arm(check);
            on_model!(&mut state.engine, m => {
                let stepped = m
                    .settle_pending(&armed)
                    .and_then(|()| step_dpo_on(m, obj, lora, &input))
                    .map_err(|e| armed.report("train_step", &e));
                m.finished("train_step", &armed, stepped)
            })
        }
    }
}

fn read_batches(r: &mut Reader<'_>) -> Result<Vec<Batch>, String> {
    let k = r.u32()?;
    if k == 0 {
        return Err("train_step: shape: no micro-batches".to_string());
    }
    let seq = usize::try_from(r.u32()?).map_err(|_| "train_step: shape: seq".to_string())?;
    // Not reserved from `k`: each batch is read, and length-checked, in turn.
    let mut batches = Vec::new();
    for _ in 0..k {
        let rows = usize::try_from(r.u32()?).map_err(|_| "train_step: shape: rows".to_string())?;
        let n = rows
            .checked_mul(seq)
            .ok_or_else(|| "train_step: shape: rows * seq overflows".to_string())?;
        let x = r.values(n, u32::from_le_bytes)?;
        let y = r.values(n, u32::from_le_bytes)?;
        batches.push(Batch {
            x,
            y,
            batch: rows,
            seq_len: seq,
        });
    }
    Ok(batches)
}

fn trainer_mut<B: Backend>(m: &mut Model<B>) -> Result<&mut Trainer<Autocast<B>>, OjasError> {
    match &mut m.weights {
        Weights::Training(t) => Ok(t),
        Weights::Resident(_) => Err(OjasError::Unsupported {
            op: "train",
            detail: "no trainer is open on this model; call TrainOpen or Resume".to_string(),
        }),
    }
}

fn step_on<B: Backend>(m: &mut Model<B>, batches: Option<&[Batch]>) -> Result<StepOut, OjasError> {
    // Release any cached inference scheduler so the trainer retains unique
    // ownership of its parameter tensors during in-place optimizer updates.
    m.sample_pool = None;
    m.sample_pool_step = None;
    let trainer = trainer_mut(m)?;
    let report = match batches {
        None => trainer.step()?,
        Some(batches) => trainer.step_tokens(batches)?,
    };
    let cfg = trainer.config();
    Ok(StepOut {
        loss: report.loss,
        grad_norm: report.grad_norm,
        matrix_lr: scaled_lr(cfg.matrix_lr, report.lr_multiplier)?,
        adam_lr: scaled_lr(cfg.adam_lr, report.lr_multiplier)?,
        step: report.step,
        tokens: report.tokens,
    })
}

/// Apply clipped AdamW updates to either the attached LoRA tensors or the
/// session's resident weights. Runs `clip_grad_norm` (gated by `CancelSlot`)
/// before committing any `adamw_step`, so a cancel before optimizer commit
/// leaves weights, moments, and counters untouched.
fn apply_objective_adamw<B: Backend + Clone>(
    m: &mut Model<B>,
    obj: &mut ObjectiveTrainer,
    lora: Option<&mut LoraState>,
    mut grads: Vec<Tensor>,
    train_lora: bool,
    loss: f32,
    step_tokens: u64,
) -> Result<StepOut, OjasError> {
    let grad_norm = m.backend.clip_grad_norm(&mut grads, obj.cfg.grad_clip)?;
    if !grad_norm.is_finite() {
        return Err(OjasError::NonFinite { op: "train_step" });
    }
    let next_step = obj.step + 1;
    let lr_mult = obj.cfg.schedule.multiplier(obj.step)?;
    let adam_lr = scaled_lr(obj.cfg.adam_lr, lr_mult)?;
    let matrix_lr = scaled_lr(obj.cfg.matrix_lr, lr_mult)?;

    let param_shapes: Vec<Vec<usize>> = if train_lora {
        lora.as_ref()
            .ok_or_else(|| OjasError::Unsupported {
                op: "train_step",
                detail: "LoRA adapter missing during optimizer commit".into(),
            })?
            .all_tensors()
            .iter()
            .map(|t| t.shape().to_vec())
            .collect()
    } else {
        m.resident_mut()?
            .iter()
            .map(|t| t.shape().to_vec())
            .collect()
    };
    if param_shapes.len() != grads.len() {
        return Err(OjasError::Shape {
            op: "train_step",
            detail: format!(
                "param count {} != grad count {}",
                param_shapes.len(),
                grads.len()
            ),
        });
    }

    // Lazily allocate or re-verify AdamW moments before committing.
    let budget = m.backend.budget().clone();
    if obj.moments_for_lora != Some(train_lora) || obj.moments.len() != param_shapes.len() {
        let mut moments = Vec::with_capacity(param_shapes.len());
        for shape in &param_shapes {
            let z1 = Tensor::zeros(shape, DType::F32, &budget)?;
            let z2 = Tensor::zeros(shape, DType::F32, &budget)?;
            let m1 = if m.backend.id() == BackendId::Cpu {
                z1
            } else {
                m.backend.upload(&z1)?
            };
            let m2 = if m.backend.id() == BackendId::Cpu {
                z2
            } else {
                m.backend.upload(&z2)?
            };
            moments.push((m1, m2));
        }
        obj.moments = moments;
        obj.moments_for_lora = Some(train_lora);
    }

    let adam_cfg = AdamWConfig {
        lr: adam_lr,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.0,
        grad_scale: 1.0,
    };
    if train_lora {
        let l = lora.ok_or_else(|| OjasError::Unsupported {
            op: "train_step",
            detail: "LoRA adapter missing during optimizer commit".into(),
        })?;
        for ((param, grad), (m1, m2)) in l
            .all_tensors_mut()
            .into_iter()
            .zip(grads.iter())
            .zip(obj.moments.iter_mut())
        {
            m.backend
                .adamw_step(param, grad, m1, m2, next_step, adam_cfg)?;
        }
    } else {
        let backend = m.backend.clone();
        for ((param, grad), (m1, m2)) in m
            .resident_mut()?
            .iter_mut()
            .zip(grads.iter())
            .zip(obj.moments.iter_mut())
        {
            backend.adamw_step(param, grad, m1, m2, next_step, adam_cfg)?;
        }
    }
    obj.step = next_step;
    obj.tokens = obj.tokens.saturating_add(step_tokens);
    m.sample_pool = None;
    m.sample_pool_step = None;

    Ok(StepOut {
        loss,
        grad_norm,
        matrix_lr,
        adam_lr,
        step: obj.step,
        tokens: obj.tokens,
    })
}

/// Numerically stable `sigmoid(x)` in f32.
#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Numerically stable `softplus(x) = ln(1 + exp(x))` in f32.
#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

fn step_bce_on<B: Backend + Clone>(
    m: &mut Model<B>,
    obj: &mut ObjectiveTrainer,
    lora: Option<&mut LoraState>,
    input: &BceStepInput,
) -> Result<StepOut, OjasError> {
    let vocab = m.spec.vocab;
    validate_token_ids("train_step", &input.prompt, vocab)?;
    if let Some(ref cands) = input.candidates {
        if cands.is_empty() {
            return Err(OjasError::Shape {
                op: "train_step",
                detail: "candidate_tokens must not be empty".into(),
            });
        }
        validate_token_ids("train_step", cands, vocab)?;
    }
    let cols = input.candidates.as_ref().map_or(vocab, Vec::len);
    let last_only = if input.targets.len() == input.batch * cols {
        true
    } else if input.targets.len() == input.batch * input.seq * cols {
        false
    } else {
        return Err(OjasError::Shape {
            op: "train_step",
            detail: format!(
                "bce_targets length {} must be batch*cols ({}) or batch*seq*cols ({})",
                input.targets.len(),
                input.batch * cols,
                input.batch * input.seq * cols
            ),
        });
    };
    if let Some(ref w) = input.weights {
        if w.len() != input.targets.len() || w.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err(OjasError::OutOfRange {
                op: "train_step",
                detail: "bce_weights must match bce_targets length and be finite >= 0".into(),
            });
        }
    }
    if let Some(ref mk) = input.mask {
        if mk.len() != input.targets.len() || mk.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err(OjasError::OutOfRange {
                op: "train_step",
                detail: "bce_mask must match bce_targets length and be finite >= 0".into(),
            });
        }
    }
    if input.targets.iter().any(|v| !v.is_finite()) {
        return Err(OjasError::NonFinite { op: "train_step" });
    }

    let budget = m.backend.budget().clone();
    let ids = Tensor::from_u32(&input.prompt, &[input.batch, input.seq], &budget)?;
    let base_params = m.params()?;
    let train_lora = lora.as_deref().is_some_and(|l| l.enabled);

    let mut tape = Tape::new(m.backend.clone());
    let (logits_var, trainable) =
        forward_logits_tape(&mut tape, &m.spec, &base_params, lora.as_deref(), &ids)?;
    let logits_dev = tape.value(logits_var)?.clone();
    let logits_host = match logits_dev.device() {
        Some(_) => m.backend.download(&logits_dev)?,
        None => logits_dev,
    };
    let logits_vals = logits_host.to_f32_vec()?;

    let mut d_logits = vec![0.0f32; input.batch * input.seq * vocab];
    let mut loss_sum = 0.0f64;
    let mut weight_sum = 0.0f64;
    let pos_w = obj.bce_pos_weight;

    let mut idx = 0usize;
    for b in 0..input.batch {
        let t_range = if last_only {
            (input.seq - 1)..input.seq
        } else {
            0..input.seq
        };
        for t in t_range {
            let row_off = (b * input.seq + t) * vocab;
            for c in 0..cols {
                let v_idx = match input.candidates.as_ref() {
                    Some(cands) => cands[c] as usize,
                    None => c,
                };
                let target = input.targets[idx];
                let w = input.weights.as_ref().map_or(1.0f32, |ws| ws[idx]);
                let mk = input.mask.as_ref().map_or(1.0f32, |ms| ms[idx]);
                let eff_w = w * mk;
                idx += 1;
                if eff_w == 0.0 {
                    continue;
                }
                let z = logits_vals[row_off + v_idx];
                if !z.is_finite() {
                    return Err(OjasError::NonFinite { op: "train_step" });
                }
                // Numerically stable pos-weighted BCE with logits:
                // loss = (1 - t) * z + (pos_w * t + (1 - t)) * softplus(-z)
                // d/dz = sigmoid(z) * (pos_w * t + (1 - t)) - pos_w * t
                let coeff = pos_w * target + (1.0 - target);
                let elem_loss = (1.0 - target) * z + coeff * softplus_f32(-z);
                let elem_grad = sigmoid_f32(z) * coeff - pos_w * target;
                loss_sum += f64::from(eff_w) * f64::from(elem_loss);
                weight_sum += f64::from(eff_w);
                d_logits[row_off + v_idx] += eff_w * elem_grad;
            }
        }
    }
    if weight_sum <= 0.0 || !weight_sum.is_finite() {
        return Err(OjasError::OutOfRange {
            op: "train_step",
            detail: "effective BCE weight sum must be positive".into(),
        });
    }
    let inv_w = (1.0 / weight_sum) as f32;
    for g in &mut d_logits {
        *g *= inv_w;
    }
    let loss = (loss_sum / weight_sum) as f32;
    if !loss.is_finite() {
        return Err(OjasError::NonFinite { op: "train_step" });
    }

    let d_logits_host = Tensor::from_f32(&d_logits, &[input.batch, input.seq, vocab], &budget)?;
    let d_logits_dev = if m.backend.id() == BackendId::Cpu {
        d_logits_host
    } else {
        m.backend.upload(&d_logits_host)?
    };
    tape.backward_with_grad(logits_var, d_logits_dev)?;

    let mut grads = Vec::with_capacity(trainable.len());
    for var in trainable {
        let g = match tape.take_grad(var)?.present() {
            Some(t) => t,
            None => {
                let shape = tape.value(var)?.shape().to_vec();
                let z = Tensor::zeros(&shape, DType::F32, &budget)?;
                if m.backend.id() == BackendId::Cpu {
                    z
                } else {
                    m.backend.upload(&z)?
                }
            }
        };
        grads.push(g);
    }
    drop(tape);
    drop(base_params);

    let step_tokens = (input.batch * input.seq) as u64;
    apply_objective_adamw(m, obj, lora, grads, train_lora, loss, step_tokens)
}

/// Compute per-sequence summed response log-probabilities from `[batch, seq, vocab]` logits
/// (scoring positions `prompt_len - 1 .. seq - 1` against next tokens `prompt_len .. seq`).
fn sequence_response_logps<B: Backend>(
    backend: &B,
    logits: &Tensor,
    ids: &[u32],
    batch: usize,
    seq: usize,
    vocab: usize,
    prompt_len: usize,
) -> Result<(Vec<f32>, Vec<f32>), OjasError> {
    let lp_dev = backend.log_softmax_forward(logits)?;
    let lp_host = match lp_dev.device() {
        Some(_) => backend.download(&lp_dev)?,
        None => lp_dev,
    };
    let lp_vals = lp_host.to_f32_vec()?;
    if lp_vals.iter().any(|v| !v.is_finite()) {
        return Err(OjasError::NonFinite { op: "train_step" });
    }
    let mut seq_logps = vec![0.0f32; batch];
    for b in 0..batch {
        let mut acc = 0.0f64;
        for t in (prompt_len - 1)..(seq - 1) {
            let target = ids[b * seq + t + 1] as usize;
            let lp = lp_vals[(b * seq + t) * vocab + target];
            acc += f64::from(lp);
        }
        seq_logps[b] = acc as f32;
    }
    Ok((seq_logps, lp_vals))
}

/// Build `dL/d(logits)` for summed response log-probs with per-sequence upstream weight `d_seq[b]`.
fn response_logp_grad(
    log_probs: &[f32],
    ids: &[u32],
    batch: usize,
    seq: usize,
    vocab: usize,
    prompt_len: usize,
    d_seq: &[f32],
) -> Vec<f32> {
    let mut grad = vec![0.0f32; batch * seq * vocab];
    for b in 0..batch {
        let scale = d_seq[b];
        if scale == 0.0 {
            continue;
        }
        for t in (prompt_len - 1)..(seq - 1) {
            let target = ids[b * seq + t + 1] as usize;
            let row_off = (b * seq + t) * vocab;
            for v in 0..vocab {
                let p = log_probs[row_off + v].exp();
                let indicator = if v == target { 1.0f32 } else { 0.0f32 };
                grad[row_off + v] = scale * (indicator - p);
            }
        }
    }
    grad
}

fn step_dpo_on<B: Backend + Clone>(
    m: &mut Model<B>,
    obj: &mut ObjectiveTrainer,
    mut lora: Option<&mut LoraState>,
    input: &DpoStepInput,
) -> Result<StepOut, OjasError> {
    let vocab = m.spec.vocab;
    validate_token_ids("train_step", &input.chosen, vocab)?;
    validate_token_ids("train_step", &input.rejected, vocab)?;

    let budget = m.backend.budget().clone();
    let chosen_ids = Tensor::from_u32(&input.chosen, &[input.batch, input.seq_c], &budget)?;
    let rejected_ids = Tensor::from_u32(&input.rejected, &[input.batch, input.seq_r], &budget)?;
    let base_params = m.params()?;

    // 1. Reference log-probs: either single-model LoRA-toggled pass or caller-supplied.
    let (ref_c, ref_r) = if obj.dpo_lora_ref_toggle {
        let Some(l) = lora.as_deref_mut() else {
            return Err(OjasError::Unsupported {
                op: "train_step",
                detail: "DPO with dpo_lora_ref_toggle requires an attached LoRA adapter".into(),
            });
        };
        let prev_enabled = l.enabled;
        l.enabled = false;
        let ref_res = (|| -> Result<(Vec<f32>, Vec<f32>), OjasError> {
            let ref_logits_c = forward_logits_eval(
                m.backend.clone(),
                &m.spec,
                &base_params,
                Some(&*l),
                &chosen_ids,
                None,
            )?;
            let (rc, _) = sequence_response_logps(
                &m.backend,
                &ref_logits_c,
                &input.chosen,
                input.batch,
                input.seq_c,
                vocab,
                input.prompt_len,
            )?;
            let ref_logits_r = forward_logits_eval(
                m.backend.clone(),
                &m.spec,
                &base_params,
                Some(&*l),
                &rejected_ids,
                None,
            )?;
            let (rr, _) = sequence_response_logps(
                &m.backend,
                &ref_logits_r,
                &input.rejected,
                input.batch,
                input.seq_r,
                vocab,
                input.prompt_len,
            )?;
            Ok((rc, rr))
        })();
        // Always restore LoRA enabled state before propagating any error.
        l.enabled = prev_enabled;
        ref_res?
    } else {
        let rc = input
            .ref_chosen_logp
            .clone()
            .ok_or_else(|| OjasError::Shape {
                op: "train_step",
                detail: "ref_chosen_logp is required when dpo_lora_ref_toggle is 0".into(),
            })?;
        let rr = input
            .ref_rejected_logp
            .clone()
            .ok_or_else(|| OjasError::Shape {
                op: "train_step",
                detail: "ref_rejected_logp is required when dpo_lora_ref_toggle is 0".into(),
            })?;
        if rc.len() != input.batch || rr.len() != input.batch {
            return Err(OjasError::Shape {
                op: "train_step",
                detail: "ref_chosen_logp and ref_rejected_logp must have length batch".into(),
            });
        }
        if rc.iter().chain(rr.iter()).any(|v| !v.is_finite()) {
            return Err(OjasError::NonFinite { op: "train_step" });
        }
        (rc, rr)
    };

    // 2. Policy forward passes on tapes (with LoRA active if attached & enabled).
    let train_lora = lora.as_deref().is_some_and(|l| l.enabled);
    if obj.dpo_lora_ref_toggle && !train_lora {
        return Err(OjasError::Unsupported {
            op: "train_step",
            detail: "DPO with dpo_lora_ref_toggle requires the attached LoRA adapter to be enabled"
                .into(),
        });
    }

    let mut tape_c = Tape::new(m.backend.clone());
    let (logits_c_var, train_c) = forward_logits_tape(
        &mut tape_c,
        &m.spec,
        &base_params,
        lora.as_deref(),
        &chosen_ids,
    )?;
    let logits_c_dev = tape_c.value(logits_c_var)?.clone();
    let (pi_c, lp_c) = sequence_response_logps(
        &m.backend,
        &logits_c_dev,
        &input.chosen,
        input.batch,
        input.seq_c,
        vocab,
        input.prompt_len,
    )?;

    let mut tape_r = Tape::new(m.backend.clone());
    let (logits_r_var, train_r) = forward_logits_tape(
        &mut tape_r,
        &m.spec,
        &base_params,
        lora.as_deref(),
        &rejected_ids,
    )?;
    let logits_r_dev = tape_r.value(logits_r_var)?.clone();
    let (pi_r, lp_r) = sequence_response_logps(
        &m.backend,
        &logits_r_dev,
        &input.rejected,
        input.batch,
        input.seq_r,
        vocab,
        input.prompt_len,
    )?;

    // 3. Exact DPO loss & per-sequence upstream gradients.
    let beta = obj.dpo_beta;
    let inv_batch = 1.0f32 / input.batch as f32;
    let mut loss_sum = 0.0f64;
    let mut d_pi_c = vec![0.0f32; input.batch];
    let mut d_pi_r = vec![0.0f32; input.batch];
    for b in 0..input.batch {
        let margin = beta * ((pi_c[b] - ref_c[b]) - (pi_r[b] - ref_r[b]));
        let pair_loss = softplus_f32(-margin);
        loss_sum += f64::from(pair_loss);
        let sig_neg = sigmoid_f32(-margin);
        d_pi_c[b] = -beta * sig_neg * inv_batch;
        d_pi_r[b] = beta * sig_neg * inv_batch;
    }
    let loss = (loss_sum / input.batch as f64) as f32;
    if !loss.is_finite() {
        return Err(OjasError::NonFinite { op: "train_step" });
    }

    // 4. Backward passes and gradient accumulation.
    let d_logits_c = response_logp_grad(
        &lp_c,
        &input.chosen,
        input.batch,
        input.seq_c,
        vocab,
        input.prompt_len,
        &d_pi_c,
    );
    let d_logits_c_host =
        Tensor::from_f32(&d_logits_c, &[input.batch, input.seq_c, vocab], &budget)?;
    let d_logits_c_dev = if m.backend.id() == BackendId::Cpu {
        d_logits_c_host
    } else {
        m.backend.upload(&d_logits_c_host)?
    };
    tape_c.backward_with_grad(logits_c_var, d_logits_c_dev)?;

    let d_logits_r = response_logp_grad(
        &lp_r,
        &input.rejected,
        input.batch,
        input.seq_r,
        vocab,
        input.prompt_len,
        &d_pi_r,
    );
    let d_logits_r_host =
        Tensor::from_f32(&d_logits_r, &[input.batch, input.seq_r, vocab], &budget)?;
    let d_logits_r_dev = if m.backend.id() == BackendId::Cpu {
        d_logits_r_host
    } else {
        m.backend.upload(&d_logits_r_host)?
    };
    tape_r.backward_with_grad(logits_r_var, d_logits_r_dev)?;

    let mut grads = Vec::with_capacity(train_c.len());
    for (vc, vr) in train_c.into_iter().zip(train_r) {
        let mut gc = match tape_c.take_grad(vc)?.present() {
            Some(t) => t,
            None => {
                let shape = tape_c.value(vc)?.shape().to_vec();
                let z = Tensor::zeros(&shape, DType::F32, &budget)?;
                if m.backend.id() == BackendId::Cpu {
                    z
                } else {
                    m.backend.upload(&z)?
                }
            }
        };
        if let Some(gr) = tape_r.take_grad(vr)?.present() {
            m.backend.accumulate_grad(&mut gc, &gr)?;
        }
        grads.push(gc);
    }
    drop(tape_c);
    drop(tape_r);
    drop(base_params);

    let step_tokens = (input.batch * (input.seq_c + input.seq_r)) as u64;
    apply_objective_adamw(m, obj, lora, grads, train_lora, loss, step_tokens)
}

/// SAVE: `id: u64`, then the checkpoint directory (the rest of the payload),
/// relative to the root. It may not exist yet; its parent must.
/// `Trainer::save_polled` writes a staging directory and swaps it in whole.
/// An existing directory is replaced only when it is empty or an earlier
/// checkpoint (`ojas_model::check_save_target`); any other is refused and
/// left as it was. The cancel check runs before each tensor is downloaded
/// and once more before the swap (the session's backend does not poll its
/// downloads), so a cancel lands within one tensor's write and leaves the
/// old checkpoint intact with no stage.
pub fn save_request(bytes: &[u8], mut check: Check) -> Result<(), String> {
    check()?;
    let mut r = Reader::new(bytes);
    let id = r.u64()?;
    let raw = r.rest_str()?;
    let dir = load::resolve_dir_under_root(&session::root()?, raw, false)?;
    let session = session::require(id)?;
    let mut guard = session.lock_state()?;
    let state = &mut *guard;
    // One check serves both the backend's per-op poll and SAVE's own.
    let check = Arc::new(Mutex::new(check));
    let armed = state.slot.arm({
        let check = Arc::clone(&check);
        Box::new(move || (check.lock().unwrap_or_else(|e| e.into_inner()))())
    });
    let mut poll = move || (check.lock().unwrap_or_else(|e| e.into_inner()))();
    on_model!(&mut state.engine, m => {
        let saved = m
            .settle_pending(&armed)
            .map_err(SaveError::from)
            .and_then(|()| trainer_mut(m).map_err(SaveError::from))
            .and_then(|t| t.save_polled(&dir, &mut poll))
            .map_err(|e| match e {
                SaveError::Cancelled(msg) => msg,
                SaveError::TargetRefused(detail) => {
                    crate::kinded(crate::ErrorKind::Target, format!("save: {detail}"))
                }
                SaveError::Failed(e) => armed.report("save", &e),
            });
        m.finished("save", &armed, saved)
    })
}

/// A trainer restored from a checkpoint directory.
struct FromCheckpoint {
    dir: PathBuf,
    spec: ModelSpec,
    setup: Setup,
}

impl Build for FromCheckpoint {
    fn param_bytes(&self) -> Option<u64> {
        ojas_model::param_bytes(&self.spec).ok()
    }

    fn build<B: Backend + Clone>(self, backend: B) -> Result<Model<B>, OjasError> {
        let trainer = Trainer::resume_from(
            Autocast::new(backend.clone()),
            &self.dir,
            self.setup.bin,
            self.setup.cfg,
        )?;
        Ok(Model {
            backend,
            spec: *trainer.spec(),
            weights: Weights::Training(Box::new(trainer)),
            sample_pool: None,
            sample_pool_step: None,
        })
    }
}

/// RESUME: `{path (the checkpoint directory), placement fields, train
/// fields}`. The train config must equal the saved one field for field and
/// the tokenizer hash the saved hash (`Trainer::resume_from`). A new session
/// is returned; nothing is added on a refusal.
pub fn resume_request(bytes: &[u8], mut check: Check) -> Result<session::Session, String> {
    check()?;
    let mut r = Reader::new(bytes);
    let mut allowed = PLACEMENT_FIELDS.to_vec();
    allowed.extend(TRAIN_FIELDS);
    allowed.push((tag::PATH, "path", Kind::Str));
    let f = Fields::read(&mut r, &allowed)?;
    r.finish()?;
    let placement = load::placement(&f)?;
    let raw = required(f.str(tag::PATH), tag::PATH)?;
    let dir = load::resolve_dir_under_root(&session::root()?, raw, true)?;
    session::check_room()?;
    // The spec header decides the same refusals LOAD makes (an unsupported
    // Metal head_dim, parameters over the budget), before the device opens.
    let spec = load::checkpoint_spec(&dir)?;
    load::preflight("resume", &placement, &spec)?;
    let setup = setup(&f)?;
    load::create(
        Some(dir.clone()),
        &placement,
        check,
        FromCheckpoint { dir, spec, setup },
    )
}

#[cfg(test)]
mod tests {
    use super::autocast_mode;
    use ojas_core::AutocastMode;

    #[test]
    fn autocast_tag_is_optional_and_fails_closed() {
        assert_eq!(autocast_mode(None).unwrap(), AutocastMode::Off);
        assert_eq!(autocast_mode(Some(0)).unwrap(), AutocastMode::Off);
        assert_eq!(autocast_mode(Some(1)).unwrap(), AutocastMode::Bf16);
        let err = autocast_mode(Some(2)).unwrap_err();
        assert!(err.contains("unknown autocast 2"), "{err}");
        assert!(autocast_mode(Some(u32::MAX)).is_err());
    }
}
