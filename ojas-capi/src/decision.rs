//! Binary decision model session opcodes backed by
//! [`ojas_nn::BinaryDecisionHead`], [`ojas_core::BackendModule::bce_with_logits_forward`],
//! [`ojas_autograd::Tape`], and [`ojas_nn::AdamW`].
//!
//! - `OP_DECISION_NEW`: initializes a `BinaryDecisionHead` session on CPU,
//!   Metal, wgpu, or CUDA (fail-closed if unavailable), returning the standard
//!   `session_result` (`id: u64, tensors: u32, budget: u64`).
//! - `OP_DECISION_SCORE`: evaluates `BinaryDecisionHead` in eval mode
//!   (`set_training(false)`) on `[batch, in_features]` and returns `[f32; batch]`.
//! - `OP_DECISION_BCE_STEP`: executes one forward/backward BCE-with-logits step
//!   on `Tape`, clips gradients if configured, and commits with `AdamW`
//!   (phase-aware cancellation safe via `gate::COMMIT_OPS`).

use std::sync::Arc;

use ojas_autograd::Tape;
use ojas_core::{AdamWConfig, Backend, Budget, LossReduction, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_nn::{
    extract_grads_and_clear, AdamW, BinaryDecisionHead, Eval, Module, Optimizer, ParamStore,
};

use crate::gate::{Armed, BackendCancelHooks, CancelSlot, Check, Gated};
use crate::load::{self, PLACEMENT_FIELDS};
use crate::model::{self, Opened};
use crate::session::{self, Lease};
use crate::wire::{required, tag, Fields, Kind, Reader};

/// Default AdamW learning rate for a new decision session.
const DEFAULT_LR: f64 = 1e-2;
/// Default AdamW weight decay for a new decision session.
const DEFAULT_WEIGHT_DECAY: f64 = 0.0;

const DECISION_NEW_FIELDS: [(u32, &str, Kind); 11] = [
    (tag::IN_FEATURES, "in_features", Kind::U32),
    (tag::USE_BIAS, "use_bias", Kind::U32),
    (tag::DROPOUT_P, "dropout_p", Kind::F32),
    (tag::SEED, "seed", Kind::U64),
    (tag::LR, "lr", Kind::F64),
    (tag::WEIGHT_DECAY, "weight_decay", Kind::F64),
    (tag::GRAD_CLIP, "grad_clip", Kind::F32),
    PLACEMENT_FIELDS[0],
    PLACEMENT_FIELDS[1],
    PLACEMENT_FIELDS[2],
    PLACEMENT_FIELDS[3],
];

const DECISION_SCORE_FIELDS: [(u32, &str, Kind); 2] = [
    (tag::BATCH, "batch", Kind::U32),
    (tag::FEATURES, "features", Kind::F32s),
];

const DECISION_STEP_FIELDS: [(u32, &str, Kind); 5] = [
    (tag::BATCH, "batch", Kind::U32),
    (tag::FEATURES, "features", Kind::F32s),
    (tag::LABELS_F32, "labels_f32", Kind::F32s),
    (tag::SAMPLE_WEIGHTS, "sample_weights", Kind::F32s),
    (tag::POS_WEIGHT, "pos_weight", Kind::F32),
];

/// Result of one `OP_DECISION_BCE_STEP`: `loss: f32, grad_norm: f32, step: u64` (16 bytes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecisionStepOut {
    /// Mean binary cross-entropy loss for this batch.
    pub loss: f32,
    /// Global L2 gradient norm before optional clipping.
    pub grad_norm: f32,
    /// Completed optimizer step count (1-based after the first step).
    pub step: u64,
}

impl DecisionStepOut {
    /// Encode as 16 little-endian bytes.
    pub fn to_bytes(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16);
        out.extend_from_slice(&self.loss.to_le_bytes());
        out.extend_from_slice(&self.grad_norm.to_le_bytes());
        out.extend_from_slice(&self.step.to_le_bytes());
        out
    }
}

/// Device-resident binary decision model + AdamW optimizer state.
pub struct DecisionModel<B: Backend + Clone> {
    backend: B,
    head: BinaryDecisionHead,
    store: ParamStore,
    optim: AdamW<B>,
    grad_clip: Option<f32>,
    poisoned: bool,
}

impl<B: Backend + Clone> DecisionModel<B> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        backend: B,
        in_features: usize,
        use_bias: bool,
        dropout_p: Option<f32>,
        seed: u64,
        lr: f64,
        weight_decay: f64,
        grad_clip: Option<f32>,
    ) -> Result<Self, OjasError> {
        let budget = backend.budget().clone();
        let mut store = ParamStore::new();
        let head = BinaryDecisionHead::new(
            "decision",
            in_features,
            use_bias,
            dropout_p,
            seed,
            &budget,
            &mut store,
        )?;
        let cfg = AdamWConfig {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay,
            grad_scale: 1.0,
        };
        let optim = AdamW::new(&backend, store.trainable(), cfg, &budget)?;
        Ok(Self {
            backend,
            head,
            store,
            optim,
            grad_clip,
            poisoned: false,
        })
    }

    fn tensor_count(&self) -> u32 {
        self.store.len() as u32
    }

    fn finished<T>(
        &self,
        context: &str,
        armed: &Armed,
        result: Result<T, String>,
    ) -> Result<T, String> {
        let closed = if result.is_err() && armed.tripped().is_some() {
            let sync_res = armed.with_bounded_drain(|| self.backend.sync());
            armed.discard_pending();
            match sync_res {
                Ok(()) => result,
                Err(fault) if crate::kind_of(&fault).is_some() => {
                    Err(crate::ojas_error(context, &fault))
                }
                Err(_) => result,
            }
        } else if result.is_ok() {
            armed.with_commit_phase(|| crate::settled(context, &self.backend, result))
        } else {
            match self.backend.sync() {
                Ok(()) => result,
                Err(fault) => Err(armed.report(context, &fault)),
            }
        };
        match closed {
            Err(msg) if self.poisoned => Err(crate::poisoned_message(msg)),
            other => other,
        }
    }

    fn score(&self, batch: usize, features: &[f32]) -> Result<Vec<f32>, OjasError> {
        if self.poisoned {
            return Err(OjasError::Poisoned);
        }
        let in_features = self.head.in_features();
        let expected = batch
            .checked_mul(in_features)
            .ok_or_else(|| OjasError::Shape {
                op: "decision_score",
                detail: "batch * in_features overflows".to_string(),
            })?;
        if batch == 0 || features.len() != expected {
            return Err(OjasError::Shape {
                op: "decision_score",
                detail: format!(
                    "expected {expected} feature floats for [{batch}, {in_features}], got {}",
                    features.len()
                ),
            });
        }
        let budget = self.backend.budget();
        let x_host = Tensor::from_f32(features, &[batch, in_features], budget)?;
        let x = self.backend.upload(&x_host)?;
        self.head.set_training(false);
        let mut eval = Eval::new(self.backend.clone());
        let logits_dev = self.head.forward(&mut eval, x)?;
        let logits_host = self.backend.download(&logits_dev)?;
        logits_host.to_f32_vec()
    }

    fn bce_step(
        &mut self,
        armed: &Armed,
        batch: usize,
        features: &[f32],
        labels: &[f32],
        sample_weights: Option<&[f32]>,
        pos_weight: Option<f32>,
    ) -> Result<DecisionStepOut, OjasError> {
        if self.poisoned {
            return Err(OjasError::Poisoned);
        }
        let in_features = self.head.in_features();
        let expected = batch
            .checked_mul(in_features)
            .ok_or_else(|| OjasError::Shape {
                op: "decision_bce_step",
                detail: "batch * in_features overflows".to_string(),
            })?;
        if batch == 0 || features.len() != expected {
            return Err(OjasError::Shape {
                op: "decision_bce_step",
                detail: format!(
                    "expected {expected} feature floats for [{batch}, {in_features}], got {}",
                    features.len()
                ),
            });
        }
        if labels.len() != batch {
            return Err(OjasError::Shape {
                op: "decision_bce_step",
                detail: format!("expected {batch} labels, got {}", labels.len()),
            });
        }
        if let Some(w) = sample_weights {
            if w.len() != batch {
                return Err(OjasError::Shape {
                    op: "decision_bce_step",
                    detail: format!("expected {batch} sample weights, got {}", w.len()),
                });
            }
        }
        if let Some(pw) = pos_weight {
            if !pw.is_finite() || pw <= 0.0 {
                return Err(OjasError::OutOfRange {
                    op: "decision_bce_step",
                    detail: format!("pos_weight must be finite and > 0, got {pw}"),
                });
            }
        }

        let budget: Budget = self.backend.budget().clone();
        let x_host = Tensor::from_f32(features, &[batch, in_features], &budget)?;
        let y_host = Tensor::from_f32(labels, &[batch, 1], &budget)?;
        let x = self.backend.upload(&x_host)?;
        let y = self.backend.upload(&y_host)?;

        let w_dev = match sample_weights {
            Some(w) => {
                let w_host = Tensor::from_f32(w, &[batch, 1], &budget)?;
                Some(self.backend.upload(&w_host)?)
            }
            None => None,
        };
        let pw_dev = match pos_weight {
            Some(pw) => {
                let pw_host = Tensor::from_f32(&[pw], &[1], &budget)?;
                Some(self.backend.upload(&pw_host)?)
            }
            None => None,
        };

        self.head.set_training(true);
        let mut tape = Tape::new(self.backend.clone());
        let x_var = tape.frozen_leaf(x)?;
        let y_var = tape.frozen_leaf(y)?;
        let logits_var = self.head.forward(&mut tape, x_var)?;

        let loss_var = if w_dev.is_none() && pw_dev.is_none() {
            tape.bce_with_logits(logits_var, y_var)?
        } else {
            tape.bce_with_logits_with_opts(
                logits_var,
                y_var,
                LossReduction::Mean,
                pw_dev,
                w_dev,
                None,
            )?
        };

        let loss_tensor = tape.value(loss_var)?.clone();
        let loss_host = self.backend.download(&loss_tensor)?;
        let loss_vals = loss_host.to_f32_vec()?;
        let loss = *loss_vals.first().ok_or_else(|| OjasError::Shape {
            op: "decision_bce_step",
            detail: "empty loss tensor".to_string(),
        })?;
        if !loss.is_finite() {
            return Err(OjasError::NonFinite {
                op: "decision_bce_step",
            });
        }

        tape.backward(loss_var)?;

        let trainable = self.store.trainable();
        let mut grad_tensors = extract_grads_and_clear(&mut tape, &trainable)?;
        let mut sq_norm = 0.0f64;
        for g in grad_tensors.iter().flatten() {
            let g_host = self.backend.download(g)?;
            for v in g_host.to_f32_vec()? {
                if !v.is_finite() {
                    return Err(OjasError::NonFinite {
                        op: "decision_bce_step",
                    });
                }
                sq_norm += f64::from(v) * f64::from(v);
            }
        }
        let grad_norm = sq_norm.sqrt() as f32;
        if !grad_norm.is_finite() {
            return Err(OjasError::NonFinite {
                op: "decision_bce_step",
            });
        }

        drop(tape);

        if let Some(max_norm) = self.grad_clip {
            if grad_norm > max_norm {
                let mut present_indices = Vec::new();
                let mut present = Vec::new();
                for (i, slot) in grad_tensors.iter_mut().enumerate() {
                    if let Some(t) = slot.take() {
                        present_indices.push(i);
                        present.push(t);
                    }
                }
                if !present.is_empty() {
                    self.backend.clip_grad_norm(&mut present, max_norm)?;
                }
                for (i, t) in present_indices.into_iter().zip(present) {
                    grad_tensors[i] = Some(t);
                }
            }
        }

        // Commit phase: latch `in_commit_phase` so a late cancel cannot
        // interrupt the optimizer update mid-parameter.
        let step_res =
            armed.with_commit_phase(|| self.optim.step_with_grads(&self.backend, &grad_tensors));
        if let Err(err) = step_res {
            self.poisoned = true;
            return Err(err);
        }

        Ok(DecisionStepOut {
            loss,
            grad_norm,
            step: self.optim.step_count(),
        })
    }
}

/// Type-erased device engine for a binary decision session.
pub enum DecisionEngine {
    /// CPU backend.
    Cpu(DecisionModel<Gated<CpuBackend>>),
    /// Metal backend (macOS).
    #[cfg(target_os = "macos")]
    Metal(DecisionModel<Gated<ojas_metal::MetalBackend>>),
    /// Portable wgpu backend.
    Wgpu(DecisionModel<Gated<Arc<ojas_wgpu::WgpuBackend>>>),
    /// External provider or dynamic CUDA plugin backend.
    External(DecisionModel<Gated<Arc<dyn Backend + Send + Sync>>>),
}

macro_rules! on_decision {
    ($engine:expr, $m:ident => $body:expr) => {
        match $engine {
            $crate::decision::DecisionEngine::Cpu($m) => $body,
            #[cfg(target_os = "macos")]
            $crate::decision::DecisionEngine::Metal($m) => $body,
            $crate::decision::DecisionEngine::Wgpu($m) => $body,
            $crate::decision::DecisionEngine::External($m) => $body,
        }
    };
}

/// Session state for a binary decision model (`SessionBody::Decision`).
pub struct DecisionState {
    /// Device-resident decision model + optimizer.
    pub engine: DecisionEngine,
    /// Per-session cancellation slot shared with `Gated<_>`.
    pub slot: Arc<CancelSlot>,
    /// Declared last so it drops after `engine` releases its budget charge.
    pub _lease: Lease,
}

/// `OP_DECISION_NEW`: create a new binary decision session.
pub fn new_request(input: &[u8], mut check: Check) -> Result<session::Session, String> {
    check()?;
    let mut r = Reader::new(input);
    let f = Fields::read(&mut r, &DECISION_NEW_FIELDS)?;
    r.finish()?;

    let in_features = usize::try_from(required(f.u32(tag::IN_FEATURES), tag::IN_FEATURES)?)
        .map_err(|_| "decision_new: in_features overflows usize".to_string())?;
    if in_features == 0 {
        return Err("decision_new: in_features must be > 0".to_string());
    }
    let use_bias = match f.u32(tag::USE_BIAS).unwrap_or(1) {
        0 => false,
        1 => true,
        other => {
            return Err(format!(
                "decision_new: use_bias must be 0 or 1, got {other}"
            ))
        }
    };
    let dropout_p = f.f32(tag::DROPOUT_P);
    if let Some(p) = dropout_p {
        if !p.is_finite() || !(0.0..1.0).contains(&p) {
            return Err(format!(
                "decision_new: dropout_p must be in [0, 1), got {p}"
            ));
        }
    }
    let seed = f.u64(tag::SEED).unwrap_or(0);
    let lr = f.f64(tag::LR).unwrap_or(DEFAULT_LR);
    if !lr.is_finite() || lr <= 0.0 {
        return Err(format!("decision_new: lr must be finite and > 0, got {lr}"));
    }
    let weight_decay = f.f64(tag::WEIGHT_DECAY).unwrap_or(DEFAULT_WEIGHT_DECAY);
    if !weight_decay.is_finite() || weight_decay < 0.0 {
        return Err(format!(
            "decision_new: weight_decay must be finite and >= 0, got {weight_decay}"
        ));
    }
    let grad_clip = f.f32(tag::GRAD_CLIP);
    if let Some(c) = grad_clip {
        if !c.is_finite() || c <= 0.0 {
            return Err(format!(
                "decision_new: grad_clip must be finite and > 0, got {c}"
            ));
        }
    }

    let placement = load::placement(&f)?;
    session::check_room()?;
    let (opened, lease, budget_bytes) = model::open(&placement, &mut check)?;

    let slot = Arc::new(CancelSlot::default());
    match &opened {
        #[cfg(target_os = "macos")]
        Opened::Metal(b) => {
            let m_poll = b.clone();
            let m_commit = b.clone();
            slot.attach_backend_hooks(BackendCancelHooks {
                set_cancel_poll: Box::new(move |poll| m_poll.set_cancel_poll(poll)),
                set_commit_phase: Box::new(move |in_commit| m_commit.set_commit_phase(in_commit)),
                discard_pending: Box::new(|| {}),
            });
        }
        Opened::Wgpu(b) => {
            let ctx_poll = b.context().clone();
            let ctx_commit = b.context().clone();
            let ctx_discard = b.context().clone();
            slot.attach_backend_hooks(BackendCancelHooks {
                set_cancel_poll: Box::new(move |poll| ctx_poll.set_cancel_poll(poll)),
                set_commit_phase: Box::new(move |in_commit| ctx_commit.set_commit_phase(in_commit)),
                discard_pending: Box::new(move || ctx_discard.discard_pending()),
            });
        }
        Opened::Cpu(_) | Opened::External { .. } | Opened::CudaPlugin(_) => {}
    }

    let armed = slot.arm(check);
    let engine = match opened {
        Opened::Cpu(b) => DecisionModel::new(
            Gated::new(b, Arc::clone(&slot)),
            in_features,
            use_bias,
            dropout_p,
            seed,
            lr,
            weight_decay,
            grad_clip,
        )
        .map(DecisionEngine::Cpu),
        #[cfg(target_os = "macos")]
        Opened::Metal(b) => {
            let g = Gated::new(b, Arc::clone(&slot));
            let sync = g.clone();
            let res = DecisionModel::new(
                g,
                in_features,
                use_bias,
                dropout_p,
                seed,
                lr,
                weight_decay,
                grad_clip,
            )
            .map(DecisionEngine::Metal);
            settle_decision_build(&sync, &armed, res)
        }
        Opened::Wgpu(b) => {
            let g = Gated::new(b, Arc::clone(&slot));
            let sync = g.clone();
            let res = DecisionModel::new(
                g,
                in_features,
                use_bias,
                dropout_p,
                seed,
                lr,
                weight_decay,
                grad_clip,
            )
            .map(DecisionEngine::Wgpu);
            settle_decision_build(&sync, &armed, res)
        }
        Opened::External { backend, .. } => {
            let g = Gated::new(backend, Arc::clone(&slot));
            let sync = g.clone();
            let res = DecisionModel::new(
                g,
                in_features,
                use_bias,
                dropout_p,
                seed,
                lr,
                weight_decay,
                grad_clip,
            )
            .map(DecisionEngine::External);
            settle_decision_build(&sync, &armed, res)
        }
        Opened::CudaPlugin(b) => {
            let backend: Arc<dyn Backend + Send + Sync> = Arc::new(b);
            let g = Gated::new(backend, Arc::clone(&slot));
            let sync = g.clone();
            let res = DecisionModel::new(
                g,
                in_features,
                use_bias,
                dropout_p,
                seed,
                lr,
                weight_decay,
                grad_clip,
            )
            .map(DecisionEngine::External);
            settle_decision_build(&sync, &armed, res)
        }
    }
    .map_err(|e| armed.report("decision_new", &e))?;
    drop(armed);

    let tensors = on_decision!(&engine, m => m.tensor_count());
    let state = DecisionState {
        engine,
        slot,
        _lease: lease,
    };
    session::insert_decision(tensors, placement.device, budget_bytes, state)
}

fn settle_decision_build<B: Backend>(
    backend: &B,
    armed: &Armed,
    built: Result<DecisionEngine, OjasError>,
) -> Result<DecisionEngine, OjasError> {
    if built.is_err() && armed.tripped().is_some() {
        armed.discard_pending();
        return built;
    }
    match backend.sync() {
        Ok(()) => built,
        Err(fault) => Err(fault),
    }
}

/// `OP_DECISION_SCORE`: `id: u64`, TLV `{batch, features}` -> `[f32; batch]`.
pub fn score_request(input: &[u8], mut check: Check) -> Result<Vec<u8>, String> {
    check()?;
    let mut r = Reader::new(input);
    let id = r.u64()?;
    let f = Fields::read(&mut r, &DECISION_SCORE_FIELDS)?;
    r.finish()?;

    let batch = usize::try_from(required(f.u32(tag::BATCH), tag::BATCH)?)
        .map_err(|_| "decision_score: batch overflows usize".to_string())?;
    let features = required(f.f32s(tag::FEATURES), tag::FEATURES)?;

    let session = session::require(id)?;
    let mut guard = session.lock_decision()?;
    let state = &mut *guard;
    let armed = state.slot.arm(check);
    let logits = on_decision!(&state.engine, m => {
        let res = m
            .score(batch, &features)
            .map_err(|e| armed.report("decision_score", &e));
        m.finished("decision_score", &armed, res)
    })?;

    let mut out = Vec::with_capacity(logits.len() * 4);
    for v in logits {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

/// `OP_DECISION_BCE_STEP`: `id: u64`, TLV `{batch, features, labels_f32,
/// sample_weights?, pos_weight?}` -> [`DecisionStepOut`] (16 bytes).
pub fn bce_step_request(input: &[u8], mut check: Check) -> Result<DecisionStepOut, String> {
    check()?;
    let mut r = Reader::new(input);
    let id = r.u64()?;
    let f = Fields::read(&mut r, &DECISION_STEP_FIELDS)?;
    r.finish()?;

    let batch = usize::try_from(required(f.u32(tag::BATCH), tag::BATCH)?)
        .map_err(|_| "decision_bce_step: batch overflows usize".to_string())?;
    let features = required(f.f32s(tag::FEATURES), tag::FEATURES)?;
    let labels = required(f.f32s(tag::LABELS_F32), tag::LABELS_F32)?;
    let sample_weights = f.f32s(tag::SAMPLE_WEIGHTS);
    let pos_weight = f.f32(tag::POS_WEIGHT);

    let session = session::require(id)?;
    let mut guard = session.lock_decision()?;
    let state = &mut *guard;
    let armed = state.slot.arm(check);
    on_decision!(&mut state.engine, m => {
        let res = m
            .bce_step(&armed, batch, &features, &labels, sample_weights.as_deref(), pos_weight)
            .map_err(|e| armed.report("decision_bce_step", &e));
        m.finished("decision_bce_step", &armed, res)
    })
}
