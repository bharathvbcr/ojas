//! Versioned task-graph execution opcodes (`OP_WORKLOAD_OPEN`, `OP_WORKLOAD_RUN`).
//!
//! Provides a compact, extensible execution surface for LLM scoring (logits,
//! log-probabilities, 4D attention masks, KV prefix sharing), weighted BCE
//! training, LoRA adapter management, and single-model LoRA-toggled DPO
//! alignment without adding per-task C ABI symbols or opcodes.
//!
//! Every manifest is validated upfront at `OP_WORKLOAD_OPEN` before any device
//! tensor is allocated:
//! - Unknown TLV tags, repeated tags, >`MAX_FIELDS` entries, and trailing
//!   bytes are refused.
//! - Unknown manifest versions, recursive/cyclic graphs, and online GRPO
//!   rollout graphs fail closed.
//! - Device capabilities and `Numerics::Exact` constraints are checked upfront
//!   with zero silent CPU fallback.
//! - Memory budget requirements are checked against the session's [`Budget`]
//!   before allocation.

use std::collections::HashMap;
use std::path::Path;

use ojas_autograd::{Grad, Tape, Var};
use ojas_core::{
    AdamWConfig, AttentionOpts, Backend, BackendId, DType, Numerics, OjasError, Tensor,
};
use ojas_data::CounterRng;
use ojas_io::{encode_safetensors, StDtype, TensorOut};
use ojas_model::lora::{lora_down, scaled_b, LoraConfig, LoraSite};
use ojas_model::{block_with, Eval, Graph, ModelParams, ModelSpec, Rope};

use crate::gate::Check;
use crate::model::{on_model, Model};
use crate::session;
use crate::wire::{field, required, tag, Fields, Kind, Reader};
use crate::{Refusal, RefusalDevice, RefusalReason};

/// Current version of the workload manifest and output frame wire format.
pub const WORKLOAD_MANIFEST_VERSION: u32 = 1;

/// Workload kind: LLM scoring (logits / log-probabilities, 4D masks, prefix sharing).
pub const WORKLOAD_KIND_SCORING: u32 = 1;
/// Workload kind: weighted binary cross-entropy training with optional LoRA.
pub const WORKLOAD_KIND_BCE_TRAIN: u32 = 2;
/// Workload kind: single-model LoRA-toggled DPO alignment training.
pub const WORKLOAD_KIND_DPO_TRAIN: u32 = 3;
/// Workload kind: online GRPO rollout graph (explicitly rejected until DPO plateaus).
pub const WORKLOAD_KIND_GRPO: u32 = 4;

/// `OP_WORKLOAD_RUN` action: execute one batch or training step.
pub const WORKLOAD_ACTION_RUN: u32 = 1;
/// `OP_WORKLOAD_RUN` action: toggle the workload's LoRA adapter on or off.
pub const WORKLOAD_ACTION_TOGGLE_LORA: u32 = 2;
/// `OP_WORKLOAD_RUN` action: close the workload handle and release its tensors.
pub const WORKLOAD_ACTION_CLOSE: u32 = 3;

/// Scoring output mode: raw logits `[B, T, V]`.
pub const SCORE_OUTPUT_LOGITS: u32 = 1;
/// Scoring output mode: log-probabilities `[B, T, V]` via `log_softmax`.
pub const SCORE_OUTPUT_LOG_PROBS: u32 = 2;
/// Scoring output mode: both logits and log-probabilities.
pub const SCORE_OUTPUT_BOTH: u32 = 3;

/// BCE pooling mode: score the final token position (`[B]`).
pub const BCE_POOL_LAST_TOKEN: u32 = 0;
/// BCE pooling mode: score every token position (`[B, T]`).
pub const BCE_POOL_PER_TOKEN: u32 = 1;

/// Graph flag bit indicating a recursive/cyclic graph (rejected at open).
pub const GRAPH_FLAG_RECURSIVE: u32 = 1 << 0;
/// Graph flag bit indicating an online GRPO rollout graph (rejected at open).
pub const GRAPH_FLAG_GRPO_ROLLOUT: u32 = 1 << 1;

/// Maximum compiled workloads open simultaneously on one model session.
const MAX_WORKLOADS_PER_SESSION: usize = 16;

/// `[B, T, H, D]` <-> `[B, H, T, D]`.
const SWAP_TIME_HEADS: [usize; 4] = [0, 2, 1, 3];

/// Per-layer LoRA adapters attached to a nanolab model's attention projections
/// (`q_proj`, `k_proj`, `v_proj`, `o_proj`).
struct LayerLora {
    q: LoraSite<Tensor>,
    k: LoraSite<Tensor>,
    v: LoraSite<Tensor>,
    o: LoraSite<Tensor>,
}

/// AdamW moments for one trainable parameter tensor.
struct AdamState {
    m1: Tensor,
    m2: Tensor,
}

/// Compiled LoRA adapter set plus optional AdamW optimizer moments.
struct LoraState {
    config: LoraConfig,
    enabled: bool,
    layers: Vec<LayerLora>,
    moments: Vec<AdamState>,
}

impl LoraState {
    fn param_count(&self) -> usize {
        // Each layer has 4 sites (q, k, v, o), each with 1 `a` + 1 `b` = 8 tensors.
        self.layers.len() * 8
    }

    fn iter_params(&self) -> Vec<&Tensor> {
        let mut out = Vec::with_capacity(self.param_count());
        for layer in &self.layers {
            out.push(&layer.q.a);
            out.push(&layer.q.b[0]);
            out.push(&layer.k.a);
            out.push(&layer.k.b[0]);
            out.push(&layer.v.a);
            out.push(&layer.v.b[0]);
            out.push(&layer.o.a);
            out.push(&layer.o.b[0]);
        }
        out
    }

    fn iter_params_and_moments_mut(&mut self) -> Vec<(&mut Tensor, &mut AdamState)> {
        let mut params = Vec::with_capacity(self.layers.len() * 8);
        for layer in &mut self.layers {
            params.push(&mut layer.q.a);
            params.push(&mut layer.q.b[0]);
            params.push(&mut layer.k.a);
            params.push(&mut layer.k.b[0]);
            params.push(&mut layer.v.a);
            params.push(&mut layer.v.b[0]);
            params.push(&mut layer.o.a);
            params.push(&mut layer.o.b[0]);
        }
        params.into_iter().zip(self.moments.iter_mut()).collect()
    }
}

/// Trainable binary classification head `[1, n_embd]` for BCE workloads.
struct BceHead {
    weight: Tensor,
    m1: Tensor,
    m2: Tensor,
}

/// Validated manifest configuration stored in a compiled workload handle.
#[derive(Clone, Copy, Debug)]
struct WorkloadConfig {
    kind: u32,
    max_batch: usize,
    max_seq: usize,
    output_mode: u32,
    use_4d_mask: bool,
    prefix_sharing: bool,
    pooling: u32,
    lr: f64,
    weight_decay: f64,
    beta: f32,
    grad_clip: f32,
}

/// One compiled workload attached to a model session.
pub struct CompiledWorkload {
    cfg: WorkloadConfig,
    lora: Option<LoraState>,
    bce_head: Option<BceHead>,
    step: u64,
}

/// Table of compiled workloads owned by a [`crate::model::ModelState`].
#[derive(Default)]
pub struct WorkloadTable {
    next_id: u64,
    entries: HashMap<u64, CompiledWorkload>,
}

impl WorkloadTable {
    fn insert(&mut self, w: CompiledWorkload) -> Result<u64, String> {
        if self.entries.len() >= MAX_WORKLOADS_PER_SESSION {
            return Err(crate::kinded(
                crate::ErrorKind::Capacity,
                format!(
                    "workload_open: at most {MAX_WORKLOADS_PER_SESSION} workloads may be open \
                     on one model"
                ),
            ));
        }
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or_else(|| "workload_open: workload id overflow".to_string())?;
        let id = self.next_id;
        self.entries.insert(id, w);
        Ok(id)
    }

    fn get_mut(&mut self, id: u64) -> Result<&mut CompiledWorkload, String> {
        self.entries
            .get_mut(&id)
            .ok_or_else(|| format!("workload_run: unknown workload id {id}"))
    }

    fn remove(&mut self, id: u64) -> Result<(), String> {
        self.entries
            .remove(&id)
            .map(|_| ())
            .ok_or_else(|| format!("workload_run: unknown workload id {id}"))
    }
}

fn refusal_device_of(id: BackendId) -> Option<RefusalDevice> {
    match id {
        BackendId::Cpu => Some(RefusalDevice::Cpu),
        BackendId::Metal => Some(RefusalDevice::Metal),
        BackendId::Wgpu => Some(RefusalDevice::Wgpu),
        BackendId::Cuda => Some(RefusalDevice::Cuda),
        BackendId::Hip => None,
    }
}

fn unsupported_workload_numerics(id: BackendId, detail: impl std::fmt::Display) -> String {
    crate::refusal(
        Refusal::unsupported(refusal_device_of(id), RefusalReason::UnsupportedNumerics),
        detail,
    )
}

/// Estimate upfront bytes needed for LoRA adapters, optional BCE head, and
/// AdamW moments so `OP_WORKLOAD_OPEN` fails closed before allocating tensors.
fn estimate_workload_bytes(
    spec: &ModelSpec,
    lora_rank: Option<usize>,
    with_optimizer: bool,
    with_bce_head: bool,
) -> Result<u64, String> {
    let f32_bytes = |elems: usize| -> Result<u64, String> {
        (elems as u64)
            .checked_mul(4)
            .ok_or_else(|| "workload_open: byte estimate overflow".to_string())
    };
    let mut total = 0u64;
    let multiplier = if with_optimizer { 3u64 } else { 1u64 }; // param + m1 + m2

    if let Some(r) = lora_rank {
        let q_out = spec.n_head * spec.head_dim;
        let kv_out = spec.n_kv_head * spec.head_dim;
        let d = spec.n_embd;
        // Per layer: q (d->q_out), k (d->kv_out), v (d->kv_out), o (q_out->d)
        let per_layer_elems =
            r * (d + q_out) + r * (d + kv_out) + r * (d + kv_out) + r * (q_out + d);
        let all_layers = per_layer_elems
            .checked_mul(spec.n_layer)
            .ok_or_else(|| "workload_open: LoRA size overflow".to_string())?;
        let lora_bytes = f32_bytes(all_layers)?
            .checked_mul(multiplier)
            .ok_or_else(|| "workload_open: LoRA budget overflow".to_string())?;
        total = total
            .checked_add(lora_bytes)
            .ok_or_else(|| "workload_open: total budget overflow".to_string())?;
    }

    if with_bce_head {
        let head_bytes = f32_bytes(spec.n_embd)?
            .checked_mul(multiplier)
            .ok_or_else(|| "workload_open: head budget overflow".to_string())?;
        total = total
            .checked_add(head_bytes)
            .ok_or_else(|| "workload_open: total budget overflow".to_string())?;
    }

    Ok(total)
}

/// Probe backend support for ops required by a workload before allocating
/// persistent workload tensors. Fails closed with `ojas:REFUSAL[...]` on
/// unsupported ops or `Numerics::Exact` violations, with zero CPU fallback.
fn probe_backend_capabilities<B: Backend>(
    backend: &B,
    cfg: &WorkloadConfig,
    autocast: u32,
) -> Result<(), String> {
    let id = backend.id();
    if id == BackendId::Cpu && backend.numerics() == Numerics::Exact && autocast != 0 {
        return Err(unsupported_workload_numerics(
            id,
            "workload_open: CPU Numerics::Exact does not allow bf16 autocast",
        ));
    }
    if autocast > 1 {
        return Err(format!("workload_open: unknown autocast mode {autocast}"));
    }

    // Probe required kernels on tiny 1-element device tensors so any backend
    // that lacks a required kernel fails closed at OP_WORKLOAD_OPEN before
    // allocating adapter/optimizer state.
    let budget = backend.budget();
    let probe_err = |op: &str, err: OjasError| -> String {
        crate::ojas_error_on(&format!("workload_open: {op}"), &err, refusal_device_of(id))
    };

    if cfg.kind == WORKLOAD_KIND_SCORING
        && (cfg.output_mode == SCORE_OUTPUT_LOG_PROBS || cfg.output_mode == SCORE_OUTPUT_BOTH)
    {
        let t = Tensor::from_f32(&[0.0f32, 1.0], &[1, 2], budget)
            .map_err(|e| probe_err("log_softmax", e))?;
        let dev_t = backend
            .upload(&t)
            .map_err(|e| probe_err("log_softmax", e))?;
        let _ = backend
            .log_softmax_forward(&dev_t)
            .map_err(|e| probe_err("log_softmax_forward", e))?;
    }

    if cfg.use_4d_mask {
        let q = Tensor::from_f32(&[0.0f32; 2], &[1, 1, 1, 2], budget)
            .map_err(|e| probe_err("attention_4d", e))?;
        let bias = Tensor::from_f32(&[0.0f32], &[1, 1, 1, 1], budget)
            .map_err(|e| probe_err("attention_4d", e))?;
        let dq = backend
            .upload(&q)
            .map_err(|e| probe_err("attention_4d", e))?;
        let db = backend
            .upload(&bias)
            .map_err(|e| probe_err("attention_4d", e))?;
        let opts = AttentionOpts {
            causal: false,
            bias: Some(&db),
            ..AttentionOpts::default()
        };
        let _ = backend
            .attention_forward(&dq, &dq, &dq, opts)
            .map_err(|e| probe_err("attention_forward(4d_mask)", e))?;
    }

    if cfg.kind == WORKLOAD_KIND_BCE_TRAIN || cfg.kind == WORKLOAD_KIND_DPO_TRAIN {
        let x = Tensor::from_f32(&[0.0f32], &[1], budget)
            .map_err(|e| probe_err("bce_with_logits", e))?;
        let y = Tensor::from_f32(&[1.0f32], &[1], budget)
            .map_err(|e| probe_err("bce_with_logits", e))?;
        let dx = backend
            .upload(&x)
            .map_err(|e| probe_err("bce_with_logits", e))?;
        let dy = backend
            .upload(&y)
            .map_err(|e| probe_err("bce_with_logits", e))?;
        let _ = backend
            .bce_with_logits_forward(&dx, &dy)
            .map_err(|e| probe_err("bce_with_logits_forward", e))?;
        let _ = backend
            .bce_with_logits_backward(&dx, &dy)
            .map_err(|e| probe_err("bce_with_logits_backward", e))?;
    }

    if cfg.kind == WORKLOAD_KIND_DPO_TRAIN {
        let t = Tensor::from_f32(&[0.0f32, 1.0], &[1, 2], budget)
            .map_err(|e| probe_err("log_softmax", e))?;
        let dev_t = backend
            .upload(&t)
            .map_err(|e| probe_err("log_softmax", e))?;
        let out = backend
            .log_softmax_forward(&dev_t)
            .map_err(|e| probe_err("log_softmax_forward", e))?;
        let _ = backend
            .log_softmax_backward(&out, &dev_t)
            .map_err(|e| probe_err("log_softmax_backward", e))?;
    }

    Ok(())
}

/// `OP_WORKLOAD_OPEN`: parse and validate a versioned TLV workload manifest,
/// verify device capabilities and budget upfront, allocate adapter/head state,
/// and return the 8-byte `workload_id: u64`.
pub fn open_request(bytes: &[u8], mut check: Check) -> Result<Vec<u8>, String> {
    check()?;
    let mut r = Reader::new(bytes);
    let model_id = r.u64()?;
    let manifest_version = r.u32()?;
    if manifest_version != WORKLOAD_MANIFEST_VERSION {
        return Err(format!(
            "workload_open: unsupported manifest version {manifest_version}; expected {WORKLOAD_MANIFEST_VERSION}"
        ));
    }
    let kind = r.u32()?;

    let allowed = [
        field(tag::WORKLOAD_MAX_BATCH, Kind::U32),
        field(tag::WORKLOAD_MAX_SEQ, Kind::U32),
        field(tag::WORKLOAD_OUTPUT_MODE, Kind::U32),
        field(tag::WORKLOAD_USE_4D_MASK, Kind::U32),
        field(tag::WORKLOAD_PREFIX_SHARING, Kind::U32),
        field(tag::WORKLOAD_LORA_RANK, Kind::U32),
        field(tag::WORKLOAD_LORA_ALPHA, Kind::F32),
        field(tag::WORKLOAD_LORA_DROPOUT, Kind::F32),
        field(tag::WORKLOAD_LORA_ENABLED, Kind::U32),
        field(tag::WORKLOAD_LR, Kind::F64),
        field(tag::WORKLOAD_WEIGHT_DECAY, Kind::F64),
        field(tag::WORKLOAD_BETA, Kind::F32),
        field(tag::GRAD_CLIP, Kind::F32),
        field(tag::SEED, Kind::U64),
        field(tag::AUTOCAST, Kind::U32),
        field(tag::WORKLOAD_GRAPH_FLAGS, Kind::U32),
        field(tag::WORKLOAD_POOLING, Kind::U32),
    ];
    let f = Fields::read(&mut r, &allowed)?;
    r.finish()?;

    // Reject online GRPO rollout graphs and recursive/cyclic graphs upfront.
    let graph_flags = f.u32(tag::WORKLOAD_GRAPH_FLAGS).unwrap_or(0);
    if graph_flags & !(GRAPH_FLAG_RECURSIVE | GRAPH_FLAG_GRPO_ROLLOUT) != 0 {
        return Err(format!(
            "workload_open: unknown graph_flags {graph_flags:#x}"
        ));
    }
    if graph_flags & GRAPH_FLAG_RECURSIVE != 0 {
        return Err(crate::refusal(
            Refusal::unsupported(None, RefusalReason::UnsupportedOp),
            "workload_open: recursive task graphs are not supported",
        ));
    }
    if kind == WORKLOAD_KIND_GRPO || (graph_flags & GRAPH_FLAG_GRPO_ROLLOUT != 0) {
        return Err(crate::refusal(
            Refusal::unsupported(None, RefusalReason::UnsupportedOp),
            "workload_open: online GRPO rollout graphs are rejected until DPO alignment plateaus",
        ));
    }
    if !matches!(
        kind,
        WORKLOAD_KIND_SCORING | WORKLOAD_KIND_BCE_TRAIN | WORKLOAD_KIND_DPO_TRAIN
    ) {
        return Err(format!("workload_open: unknown workload kind {kind}"));
    }

    let max_batch = usize::try_from(f.u32(tag::WORKLOAD_MAX_BATCH).unwrap_or(1))
        .map_err(|_| "workload_open: max_batch exceeds usize".to_string())?;
    let max_seq_opt = f
        .u32(tag::WORKLOAD_MAX_SEQ)
        .map(|v| usize::try_from(v).map_err(|_| "workload_open: max_seq exceeds usize".to_string()))
        .transpose()?;
    if max_batch == 0 {
        return Err("workload_open: shape: max_batch must be >= 1".to_string());
    }

    let output_mode = f
        .u32(tag::WORKLOAD_OUTPUT_MODE)
        .unwrap_or(SCORE_OUTPUT_LOGITS);
    if !matches!(
        output_mode,
        SCORE_OUTPUT_LOGITS | SCORE_OUTPUT_LOG_PROBS | SCORE_OUTPUT_BOTH
    ) {
        return Err(format!("workload_open: invalid output_mode {output_mode}"));
    }

    let use_4d_mask = match f.u32(tag::WORKLOAD_USE_4D_MASK).unwrap_or(0) {
        0 => false,
        1 => true,
        other => return Err(format!("workload_open: invalid use_4d_mask {other}")),
    };
    let prefix_sharing = match f.u32(tag::WORKLOAD_PREFIX_SHARING).unwrap_or(0) {
        0 => false,
        1 => true,
        other => return Err(format!("workload_open: invalid prefix_sharing {other}")),
    };
    let pooling = f.u32(tag::WORKLOAD_POOLING).unwrap_or(BCE_POOL_LAST_TOKEN);
    if !matches!(pooling, BCE_POOL_LAST_TOKEN | BCE_POOL_PER_TOKEN) {
        return Err(format!("workload_open: invalid pooling mode {pooling}"));
    }

    let lora_rank = f
        .u32(tag::WORKLOAD_LORA_RANK)
        .map(|v| {
            usize::try_from(v).map_err(|_| "workload_open: lora_rank exceeds usize".to_string())
        })
        .transpose()?;
    let lora_alpha = f.f32(tag::WORKLOAD_LORA_ALPHA);
    let lora_dropout = f.f32(tag::WORKLOAD_LORA_DROPOUT).unwrap_or(0.0);
    let lora_enabled = match f.u32(tag::WORKLOAD_LORA_ENABLED) {
        None => lora_rank.is_some(),
        Some(0) => false,
        Some(1) => true,
        Some(other) => return Err(format!("workload_open: invalid lora_enabled {other}")),
    };

    if kind == WORKLOAD_KIND_DPO_TRAIN && lora_rank.is_none() {
        return Err("workload_open: DPO workload requires lora_rank >= 1".to_string());
    }

    let lora_cfg = match lora_rank {
        Some(r) => {
            let alpha = lora_alpha.unwrap_or(r as f32);
            Some(
                LoraConfig::new(r, alpha, lora_dropout)
                    .map_err(|e| format!("workload_open: {e}"))?,
            )
        }
        None => {
            if lora_alpha.is_some() || f.f32(tag::WORKLOAD_LORA_DROPOUT).is_some() {
                return Err("workload_open: lora_alpha/lora_dropout require lora_rank".to_string());
            }
            None
        }
    };

    let lr = f.f64(tag::WORKLOAD_LR).unwrap_or(1e-3);
    let weight_decay = f.f64(tag::WORKLOAD_WEIGHT_DECAY).unwrap_or(0.0);
    let beta = f.f32(tag::WORKLOAD_BETA).unwrap_or(0.1);
    let grad_clip = f.f32(tag::GRAD_CLIP).unwrap_or(1.0);
    let seed = f.u64(tag::SEED).unwrap_or(42);
    let autocast = f.u32(tag::AUTOCAST).unwrap_or(0);

    if kind != WORKLOAD_KIND_SCORING {
        if !lr.is_finite() || lr <= 0.0 {
            return Err(format!("workload_open: lr {lr} must be finite and > 0"));
        }
        if !weight_decay.is_finite() || weight_decay < 0.0 {
            return Err(format!(
                "workload_open: weight_decay {weight_decay} must be finite and >= 0"
            ));
        }
        if !grad_clip.is_finite() || grad_clip < 0.0 {
            return Err(format!(
                "workload_open: grad_clip {grad_clip} must be finite and >= 0"
            ));
        }
    }
    if kind == WORKLOAD_KIND_DPO_TRAIN && (!beta.is_finite() || beta <= 0.0) {
        return Err(format!(
            "workload_open: DPO beta {beta} must be finite and > 0"
        ));
    }

    let session = session::require(model_id)?;
    let mut guard = session.lock_state()?;
    let state = &mut *guard;
    let armed = state.slot.arm(check);

    let spec = state.engine.spec();
    let max_seq = max_seq_opt.unwrap_or(spec.max_seq);
    if max_seq == 0 || max_seq > spec.max_seq {
        return Err(format!(
            "workload_open: shape: max_seq {max_seq} outside 1..={}",
            spec.max_seq
        ));
    }

    // Validate LoRA rank against model projection dimensions upfront.
    if let Some(lc) = &lora_cfg {
        let q_out = spec.n_head * spec.head_dim;
        let kv_out = spec.n_kv_head * spec.head_dim;
        lc.check_shape(spec.n_embd, q_out)
            .map_err(|e| format!("workload_open: {e}"))?;
        lc.check_shape(spec.n_embd, kv_out)
            .map_err(|e| format!("workload_open: {e}"))?;
        lc.check_shape(q_out, spec.n_embd)
            .map_err(|e| format!("workload_open: {e}"))?;
    }

    let cfg = WorkloadConfig {
        kind,
        max_batch,
        max_seq,
        output_mode,
        use_4d_mask,
        prefix_sharing,
        pooling,
        lr,
        weight_decay,
        beta,
        grad_clip,
    };

    let compiled_res = on_model!(&state.engine, m => {
        let res = build_workload(m, cfg, lora_cfg, lora_enabled, seed, autocast)
            .map_err(|e| match armed.tripped() {
                Some(cancel) => cancel,
                None => e,
            });
        m.finished("workload_open", &armed, res)
    });
    drop(armed);

    let compiled = compiled_res?;
    let workload_id = state.workloads.insert(compiled)?;
    Ok(workload_id.to_le_bytes().to_vec())
}

fn build_workload<B: Backend + Clone>(
    m: &Model<B>,
    cfg: WorkloadConfig,
    lora_cfg: Option<LoraConfig>,
    lora_enabled: bool,
    seed: u64,
    autocast: u32,
) -> Result<CompiledWorkload, String> {
    let backend = &m.backend;
    let spec = &m.spec;

    // 1. Validate backend capabilities and Numerics::Exact before allocating.
    probe_backend_capabilities(backend, &cfg, autocast)?;

    // 2. Validate upfront memory budget before allocating persistent tensors.
    let with_optimizer = cfg.kind != WORKLOAD_KIND_SCORING;
    let with_bce_head = cfg.kind == WORKLOAD_KIND_BCE_TRAIN;
    let need_bytes = estimate_workload_bytes(
        spec,
        lora_cfg.map(|c| c.rank()),
        with_optimizer,
        with_bce_head,
    )?;
    backend
        .budget()
        .check_room(need_bytes)
        .map_err(|e| crate::ojas_error("workload_open", &e))?;

    // 3. Allocate LoRA adapters (and AdamW moments when training) on device.
    let mut rng = CounterRng::new(seed);
    let lora = if let Some(lc) = lora_cfg {
        let q_out = spec.n_head * spec.head_dim;
        let kv_out = spec.n_kv_head * spec.head_dim;
        let d = spec.n_embd;
        let mut layers = Vec::with_capacity(spec.n_layer);
        for _ in 0..spec.n_layer {
            let init_site = |in_f: usize,
                             out_f: usize,
                             rng: &mut CounterRng|
             -> Result<LoraSite<Tensor>, String> {
                let host = LoraSite::init(&lc, in_f, &[out_f], rng, backend.budget())
                    .map_err(|e| crate::ojas_error("workload_open", &OjasError::from(e)))?;
                let dev_a = backend
                    .upload(&host.a)
                    .map_err(|e| crate::ojas_error("workload_open", &e))?;
                let dev_b = backend
                    .upload(&host.b[0])
                    .map_err(|e| crate::ojas_error("workload_open", &e))?;
                Ok(LoraSite {
                    a: dev_a,
                    b: vec![dev_b],
                })
            };
            layers.push(LayerLora {
                q: init_site(d, q_out, &mut rng)?,
                k: init_site(d, kv_out, &mut rng)?,
                v: init_site(d, kv_out, &mut rng)?,
                o: init_site(q_out, d, &mut rng)?,
            });
        }
        let mut state = LoraState {
            config: lc,
            enabled: lora_enabled,
            layers,
            moments: Vec::new(),
        };
        if with_optimizer {
            let mut moments = Vec::with_capacity(state.param_count());
            for p in state.iter_params() {
                let m1 = backend
                    .upload(
                        &Tensor::zeros(p.shape(), DType::F32, backend.budget())
                            .map_err(|e| crate::ojas_error("workload_open", &e))?,
                    )
                    .map_err(|e| crate::ojas_error("workload_open", &e))?;
                let m2 = backend
                    .upload(
                        &Tensor::zeros(p.shape(), DType::F32, backend.budget())
                            .map_err(|e| crate::ojas_error("workload_open", &e))?,
                    )
                    .map_err(|e| crate::ojas_error("workload_open", &e))?;
                moments.push(AdamState { m1, m2 });
            }
            state.moments = moments;
        }
        Some(state)
    } else {
        None
    };

    // 4. Allocate binary classification head `[1, n_embd]` for BCE training.
    let bce_head = if with_bce_head {
        let weight = backend
            .upload(
                &Tensor::zeros(&[1, spec.n_embd], DType::F32, backend.budget())
                    .map_err(|e| crate::ojas_error("workload_open", &e))?,
            )
            .map_err(|e| crate::ojas_error("workload_open", &e))?;
        let m1 = backend
            .upload(
                &Tensor::zeros(&[1, spec.n_embd], DType::F32, backend.budget())
                    .map_err(|e| crate::ojas_error("workload_open", &e))?,
            )
            .map_err(|e| crate::ojas_error("workload_open", &e))?;
        let m2 = backend
            .upload(
                &Tensor::zeros(&[1, spec.n_embd], DType::F32, backend.budget())
                    .map_err(|e| crate::ojas_error("workload_open", &e))?,
            )
            .map_err(|e| crate::ojas_error("workload_open", &e))?;
        Some(BceHead { weight, m1, m2 })
    } else {
        None
    };

    Ok(CompiledWorkload {
        cfg,
        lora,
        bce_head,
        step: 0,
    })
}

/// `OP_WORKLOAD_RUN`: execute one batch/step, toggle LoRA, or close a compiled
/// workload handle.
pub fn run_request(bytes: &[u8], mut check: Check) -> Result<Vec<u8>, String> {
    check()?;
    let mut r = Reader::new(bytes);
    let model_id = r.u64()?;
    let workload_id = r.u64()?;
    let action = r.u32()?;

    let allowed = [
        field(tag::BATCH, Kind::U32),
        field(tag::SEQ, Kind::U32),
        field(tag::WORKLOAD_TOKENS, Kind::U32s),
        field(tag::WORKLOAD_PREFIX_TOKENS, Kind::U32s),
        field(tag::WORKLOAD_MASK_4D, Kind::F32s),
        field(tag::WORKLOAD_MASK_SHAPE, Kind::U32s),
        field(tag::WORKLOAD_TARGETS, Kind::F32s),
        field(tag::WORKLOAD_WEIGHTS, Kind::F32s),
        field(tag::WORKLOAD_CHOSEN_TOKENS, Kind::U32s),
        field(tag::WORKLOAD_REJECTED_TOKENS, Kind::U32s),
        field(tag::WORKLOAD_CHOSEN_SEQ, Kind::U32),
        field(tag::WORKLOAD_REJECTED_SEQ, Kind::U32),
        field(tag::WORKLOAD_PROMPT_LEN, Kind::U32),
        field(tag::WORKLOAD_LORA_ENABLED, Kind::U32),
        field(tag::WORKLOAD_SAVE_DIR, Kind::Str),
    ];
    let f = Fields::read(&mut r, &allowed)?;
    r.finish()?;

    let session = session::require(model_id)?;
    let mut guard = session.lock_state()?;
    let state = &mut *guard;

    match action {
        WORKLOAD_ACTION_CLOSE => {
            state.workloads.remove(workload_id)?;
            Ok(Vec::new())
        }
        WORKLOAD_ACTION_TOGGLE_LORA => {
            let enabled = match required(
                f.u32(tag::WORKLOAD_LORA_ENABLED),
                tag::WORKLOAD_LORA_ENABLED,
            )? {
                0 => false,
                1 => true,
                other => return Err(format!("workload_run: invalid lora_enabled {other}")),
            };
            let w = state.workloads.get_mut(workload_id)?;
            let Some(lora) = w.lora.as_mut() else {
                return Err("workload_run: workload has no LoRA adapter attached".to_string());
            };
            lora.enabled = enabled;
            Ok(Vec::new())
        }
        WORKLOAD_ACTION_RUN => {
            let armed = state.slot.arm(check);
            let workload = state.workloads.get_mut(workload_id)?;
            let res = on_model!(&state.engine, m => {
                let inner = match workload.cfg.kind {
                    WORKLOAD_KIND_SCORING => run_scoring(m, workload, &f),
                    WORKLOAD_KIND_BCE_TRAIN => run_bce_step(m, workload, &f),
                    WORKLOAD_KIND_DPO_TRAIN => run_dpo_step(m, workload, &f),
                    other => Err(format!("workload_run: unsupported workload kind {other}")),
                }
                .map_err(|e| match armed.tripped() {
                    Some(cancel) => cancel,
                    None => e,
                });
                m.finished("workload_run", &armed, inner)
            });
            drop(armed);
            res
        }
        other => Err(format!("workload_run: unknown action {other}")),
    }
}

/// Per-layer LoRA variables `(qa, qb, ka, kb, va, vb, oa, ob)`.
type LoraLayerVars<V> = (V, V, V, V, V, V, V, V);

/// Per-layer optional LoRA scaling constants `(q, k, v, o)`.
type LoraScaleConsts<V> = (Option<V>, Option<V>, Option<V>, Option<V>);

/// Single-projection LoRA parameters `(a, b, scale, scale_const)`.
type LoraProj<'a, V> = (&'a V, &'a V, f32, Option<&'a V>);

/// Return value of [`register_lora_on_tape`].
type TapeLoraBundle = (
    Vec<LoraLayerVars<Var>>,
    Vec<Var>,
    Option<Vec<LoraScaleConsts<Var>>>,
);

/// Apply `x W^T` plus optional LoRA branch `(alpha / r) (x A^T) B^T` over any [`Graph`].
fn linear_with_lora<G: Graph>(
    g: &mut G,
    x: &G::V,
    w: &G::V,
    lora: Option<LoraProj<'_, G::V>>,
) -> Result<G::V, OjasError> {
    let base = g.linear(x, w)?;
    let Some((a, b, scale, scale_const)) = lora else {
        return Ok(base);
    };
    let h = lora_down(g, x, a, None)?;
    let sb = scaled_b(g, b, scale, scale_const)?;
    let delta = g.linear(&h, &sb)?;
    g.add(&base, &delta)
}

/// Forward pass through the nanolab transformer returning final hidden states
/// `[B, T, n_embd]` (after final RMSNorm) over any [`Graph`], with optional
/// LoRA adapters and custom attention closure.
#[allow(clippy::too_many_arguments)]
fn forward_hidden_with<G: Graph>(
    g: &mut G,
    spec: &ModelSpec,
    params: &ModelParams<G::V>,
    lora_vars: Option<&[LoraLayerVars<G::V>]>,
    lora_scale: f32,
    lora_scale_consts: Option<&[LoraScaleConsts<G::V>]>,
    ids: &Tensor,
    rope: &Rope,
    batch: usize,
    mut attn: impl FnMut(&mut G, usize, &G::V, &G::V, &G::V) -> Result<G::V, OjasError>,
) -> Result<G::V, OjasError> {
    let seq = rope.len();
    let mut x = g.embedding(&params.tok_emb, ids)?;
    let mut v0: Option<G::V> = None;

    for (layer_idx, block_p) in params.blocks.iter().enumerate() {
        let out = if let Some(lv) = lora_vars {
            let (qa, qb, ka, kb, va, vb, oa, ob) = &lv[layer_idx];
            let sc = lora_scale_consts.map(|s| &s[layer_idx]);
            // Run the nanolab block with LoRA applied to q, k, v, o projections.
            let h = g.rms_norm(&x, &block_p.norm1, spec.rms_eps as f32)?;
            let q = linear_with_lora(
                g,
                &h,
                &block_p.q_proj,
                Some((qa, qb, lora_scale, sc.and_then(|s| s.0.as_ref()))),
            )?;
            let k = linear_with_lora(
                g,
                &h,
                &block_p.k_proj,
                Some((ka, kb, lora_scale, sc.and_then(|s| s.1.as_ref()))),
            )?;
            let v = linear_with_lora(
                g,
                &h,
                &block_p.v_proj,
                Some((va, vb, lora_scale, sc.and_then(|s| s.2.as_ref()))),
            )?;
            let q = g.reshape(&q, &[batch, seq, spec.n_head, spec.head_dim])?;
            let k = g.reshape(&k, &[batch, seq, spec.n_kv_head, spec.head_dim])?;
            let raw_v = g.reshape(&v, &[batch, seq, spec.n_kv_head, spec.head_dim])?;
            let q = g.rms_norm(&q, &block_p.q_norm, spec.rms_eps as f32)?;
            let k = g.rms_norm(&k, &block_p.k_norm, spec.rms_eps as f32)?;
            let q = g.rope(&q, &rope.cos, &rope.sin)?;
            let k = g.rope(&k, &rope.cos, &rope.sin)?;
            let v_in = match &v0 {
                Some(v0_v) => g.vres(&raw_v, v0_v, &block_p.vr_lambda)?,
                None => raw_v.clone(),
            };
            let a = attn(g, layer_idx, &q, &k, &v_in)?;
            let a = g.gate(&h, &block_p.gate_w, &block_p.gate_b, &a)?;
            let a = g.reshape(&a, &[batch, seq, spec.n_head * spec.head_dim])?;
            let proj = linear_with_lora(
                g,
                &a,
                &block_p.o_proj,
                Some((oa, ob, lora_scale, sc.and_then(|s| s.3.as_ref()))),
            )?;
            let x1 = g.add(&x, &proj)?;
            let h2 = g.rms_norm(&x1, &block_p.norm2, spec.rms_eps as f32)?;
            let fg = g.linear(&h2, &block_p.ffn_gate)?;
            let fg = g.silu(&fg)?;
            let fu = g.linear(&h2, &block_p.ffn_up)?;
            let fm = g.mul(&fg, &fu)?;
            let fd = g.linear(&fm, &block_p.ffn_down)?;
            let x2 = g.add(&x1, &fd)?;
            ojas_model::BlockOut { x: x2, raw_v }
        } else {
            block_with(
                g,
                spec,
                block_p,
                &x,
                v0.as_ref(),
                rope,
                batch,
                |g, q, k, v| attn(g, layer_idx, q, k, v),
            )?
        };
        if v0.is_none() {
            v0 = Some(out.raw_v);
        }
        x = out.x;
    }

    g.rms_norm(&x, &params.norm_f, spec.rms_eps as f32)
}

fn validate_tokens(
    tokens: &[u32],
    batch: usize,
    seq: usize,
    vocab: usize,
    label: &str,
) -> Result<(), String> {
    let expected = batch
        .checked_mul(seq)
        .ok_or_else(|| format!("{label}: batch * seq overflows"))?;
    if tokens.len() != expected {
        return Err(format!(
            "{label}: shape: expected {expected} tokens ({batch}x{seq}), got {}",
            tokens.len()
        ));
    }
    for &tok in tokens {
        if (tok as usize) >= vocab {
            return Err(format!(
                "{label}: out of range: token id {tok} >= vocab {vocab}"
            ));
        }
    }
    Ok(())
}

/// Execute a scoring batch: returns logits and/or log-probabilities in a typed
/// binary frame (`version: u32, kind: u32, batch: u32, seq: u32, vocab: u32,
/// flags: u32, [logits], [log_probs]`).
fn run_scoring<B: Backend + Clone>(
    m: &Model<B>,
    workload: &mut CompiledWorkload,
    f: &Fields<'_>,
) -> Result<Vec<u8>, String> {
    let cfg = workload.cfg;
    let spec = &m.spec;
    let backend = &m.backend;
    let budget = backend.budget();

    let batch = usize::try_from(required(f.u32(tag::BATCH), tag::BATCH)?)
        .map_err(|_| "workload_run: batch exceeds usize".to_string())?;
    let seq = usize::try_from(required(f.u32(tag::SEQ), tag::SEQ)?)
        .map_err(|_| "workload_run: seq exceeds usize".to_string())?;
    let tokens = required(f.u32s(tag::WORKLOAD_TOKENS), tag::WORKLOAD_TOKENS)?;

    if batch == 0 || batch > cfg.max_batch {
        return Err(format!(
            "workload_run: shape: batch {batch} outside 1..={}",
            cfg.max_batch
        ));
    }
    if seq == 0 || seq > cfg.max_seq {
        return Err(format!(
            "workload_run: shape: seq {seq} outside 1..={}",
            cfg.max_seq
        ));
    }
    validate_tokens(&tokens, batch, seq, spec.vocab, "workload_run")?;

    let prefix_tokens = f.u32s(tag::WORKLOAD_PREFIX_TOKENS);
    if prefix_tokens.is_some() && !cfg.prefix_sharing {
        return Err(
            "workload_run: prefix_tokens provided but workload was opened without prefix_sharing"
                .to_string(),
        );
    }
    let prefix_len = prefix_tokens.as_ref().map_or(0, Vec::len);
    if prefix_len > 0 {
        validate_tokens(
            prefix_tokens.as_ref().unwrap(),
            1,
            prefix_len,
            spec.vocab,
            "workload_run(prefix)",
        )?;
        if prefix_len + seq > cfg.max_seq {
            return Err(format!(
                "workload_run: shape: prefix_len ({prefix_len}) + seq ({seq}) > max_seq ({})",
                cfg.max_seq
            ));
        }
    }

    let mask_tensor = if let Some(mask_vals) = f.f32s(tag::WORKLOAD_MASK_4D) {
        if !cfg.use_4d_mask {
            return Err(
                "workload_run: mask_4d provided but workload was opened without use_4d_mask"
                    .to_string(),
            );
        }
        let shape_u32 = required(f.u32s(tag::WORKLOAD_MASK_SHAPE), tag::WORKLOAD_MASK_SHAPE)?;
        if shape_u32.len() != 4 {
            return Err(format!(
                "workload_run: shape: mask_shape must have 4 dims, got {}",
                shape_u32.len()
            ));
        }
        let shape: Vec<usize> = shape_u32.iter().map(|&d| d as usize).collect();
        let expected: usize = shape
            .iter()
            .try_fold(1usize, |a, &b| a.checked_mul(b))
            .ok_or_else(|| "workload_run: mask shape overflow".to_string())?;
        if mask_vals.len() != expected {
            return Err(format!(
                "workload_run: shape: mask_4d has {} values, shape {:?} needs {expected}",
                mask_vals.len(),
                shape
            ));
        }
        let host = Tensor::from_f32(&mask_vals, &shape, budget)
            .map_err(|e| crate::ojas_error("workload_run", &e))?;
        Some(
            backend
                .upload(&host)
                .map_err(|e| crate::ojas_error("workload_run", &e))?,
        )
    } else {
        None
    };

    let lora_active = match f.u32(tag::WORKLOAD_LORA_ENABLED) {
        Some(0) => false,
        Some(1) => {
            if workload.lora.is_none() {
                return Err("workload_run: lora_enabled=1 but no LoRA adapter is attached".into());
            }
            true
        }
        Some(other) => return Err(format!("workload_run: invalid lora_enabled {other}")),
        None => workload.lora.as_ref().is_some_and(|l| l.enabled),
    };

    let flat_params = m
        .params()
        .map_err(|e| crate::ojas_error("workload_run", &e))?;
    let model_params = ModelParams::from_flat(spec, flat_params)
        .map_err(|e| crate::ojas_error("workload_run", &e))?;

    let mut eval = Eval::new(backend.clone());
    let lora_vars: Option<Vec<_>> = if lora_active {
        let l = workload.lora.as_ref().unwrap();
        Some(
            l.layers
                .iter()
                .map(|ly| {
                    (
                        ly.q.a.clone(),
                        ly.q.b[0].clone(),
                        ly.k.a.clone(),
                        ly.k.b[0].clone(),
                        ly.v.a.clone(),
                        ly.v.b[0].clone(),
                        ly.o.a.clone(),
                        ly.o.b[0].clone(),
                    )
                })
                .collect(),
        )
    } else {
        None
    };
    let lora_scale: f32 = workload.lora.as_ref().map_or(1.0, |l| l.config.scaling());
    let lora_scale_consts: Option<Vec<_>> = if lora_active && (lora_scale - 1.0_f32).abs() > 0.0 {
        let l = workload.lora.as_ref().unwrap();
        let make_const = |t: &Tensor| -> Result<Option<Tensor>, String> {
            let n: usize = t.shape().iter().product();
            let host = Tensor::from_f32(&vec![lora_scale; n], t.shape(), budget)
                .map_err(|e| crate::ojas_error("workload_run", &e))?;
            backend
                .upload(&host)
                .map(Some)
                .map_err(|e| crate::ojas_error("workload_run", &e))
        };
        let mut out = Vec::with_capacity(l.layers.len());
        for ly in &l.layers {
            out.push((
                make_const(&ly.q.b[0])?,
                make_const(&ly.k.b[0])?,
                make_const(&ly.v.b[0])?,
                make_const(&ly.o.b[0])?,
            ));
        }
        Some(out)
    } else {
        None
    };

    // If prefix sharing is active, run the shared prefix once (batch = 1) to
    // capture per-layer prefix K/V caches `[1, Hkv, P, D]`, then score all `B`
    // continuation branches against `[prefix_kv; branch_kv]`.
    let mut prefix_kv: Vec<(Tensor, Tensor)> = Vec::new();
    if let Some(ptoks) = prefix_tokens.as_ref() {
        if !ptoks.is_empty() {
            let p_ids_host = Tensor::from_u32(ptoks, &[1, prefix_len], budget)
                .map_err(|e| crate::ojas_error("workload_run", &e))?;
            let p_ids = backend
                .upload(&p_ids_host)
                .map_err(|e| crate::ojas_error("workload_run", &e))?;
            let p_rope = Rope::rows_on(spec, 0, prefix_len, backend)
                .map_err(|e| crate::ojas_error("workload_run", &e))?;
            let window = spec.attention_window();
            let _ = forward_hidden_with(
                &mut eval,
                spec,
                &model_params,
                lora_vars.as_deref(),
                lora_scale,
                lora_scale_consts.as_deref(),
                &p_ids,
                &p_rope,
                1,
                |g, _layer_idx, q, k, v| {
                    let qh = g.permute(q, &SWAP_TIME_HEADS)?;
                    let kh = g.permute(k, &SWAP_TIME_HEADS)?;
                    let vh = g.permute(v, &SWAP_TIME_HEADS)?;
                    prefix_kv.push((kh.clone(), vh.clone()));
                    let y = g.sdpa(&qh, &kh, &vh, window)?;
                    g.permute(&y, &SWAP_TIME_HEADS)
                },
            )
            .map_err(|e| crate::ojas_error("workload_run", &e))?;
        }
    }

    let ids_host = Tensor::from_u32(&tokens, &[batch, seq], budget)
        .map_err(|e| crate::ojas_error("workload_run", &e))?;
    let ids = backend
        .upload(&ids_host)
        .map_err(|e| crate::ojas_error("workload_run", &e))?;
    let rope = Rope::rows_on(spec, prefix_len, seq, backend)
        .map_err(|e| crate::ojas_error("workload_run", &e))?;
    let window = spec.attention_window();

    let hidden = forward_hidden_with(
        &mut eval,
        spec,
        &model_params,
        lora_vars.as_deref(),
        lora_scale,
        lora_scale_consts.as_deref(),
        &ids,
        &rope,
        batch,
        |g, layer_idx, q, k, v| {
            let qh = g.permute(q, &SWAP_TIME_HEADS)?;
            let mut kh = g.permute(k, &SWAP_TIME_HEADS)?;
            let mut vh = g.permute(v, &SWAP_TIME_HEADS)?;

            if !prefix_kv.is_empty() {
                let (pk, pv) = &prefix_kv[layer_idx];
                // Replicate [1, Hkv, P, D] across batch B and concat along seq axis 2.
                let pk_b = if batch == 1 {
                    pk.clone()
                } else {
                    let refs: Vec<&Tensor> = std::iter::repeat_n(pk, batch).collect();
                    g.backend().concat(&refs, 0)?
                };
                let pv_b = if batch == 1 {
                    pv.clone()
                } else {
                    let refs: Vec<&Tensor> = std::iter::repeat_n(pv, batch).collect();
                    g.backend().concat(&refs, 0)?
                };
                kh = g.backend().concat(&[&pk_b, &kh], 2)?;
                vh = g.backend().concat(&[&pv_b, &vh], 2)?;
            }

            let y = if let Some(bias) = mask_tensor.as_ref() {
                let opts = AttentionOpts {
                    causal: false,
                    window,
                    bias: Some(bias),
                    ..AttentionOpts::default()
                };
                g.backend().attention_forward(&qh, &kh, &vh, opts)?
            } else if !prefix_kv.is_empty() {
                // Build causal mask for continuation queries over [prefix_len + seq] keys.
                let tk = prefix_len + seq;
                let mut mask_vals = vec![0.0f32; seq * tk];
                for qi in 0..seq {
                    let max_k = prefix_len + qi;
                    for ki in (max_k + 1)..tk {
                        mask_vals[qi * tk + ki] = -1e9;
                    }
                }
                let mask_host =
                    Tensor::from_f32(&mask_vals, &[1, 1, seq, tk], g.backend().budget())?;
                let mask_dev = g.backend().upload(&mask_host)?;
                let opts = AttentionOpts {
                    causal: false,
                    window,
                    bias: Some(&mask_dev),
                    ..AttentionOpts::default()
                };
                g.backend().attention_forward(&qh, &kh, &vh, opts)?
            } else {
                g.sdpa(&qh, &kh, &vh, window)?
            };
            g.permute(&y, &SWAP_TIME_HEADS)
        },
    )
    .map_err(|e| crate::ojas_error("workload_run", &e))?;

    let lm_head = model_params
        .lm_head
        .as_ref()
        .unwrap_or(&model_params.tok_emb);
    let logits_dev = backend
        .linear_forward(&hidden, lm_head)
        .map_err(|e| crate::ojas_error("workload_run", &e))?;

    let want_logits =
        cfg.output_mode == SCORE_OUTPUT_LOGITS || cfg.output_mode == SCORE_OUTPUT_BOTH;
    let want_log_probs =
        cfg.output_mode == SCORE_OUTPUT_LOG_PROBS || cfg.output_mode == SCORE_OUTPUT_BOTH;

    let logits_host = if want_logits {
        Some(
            backend
                .download(&logits_dev)
                .map_err(|e| crate::ojas_error("workload_run", &e))?,
        )
    } else {
        None
    };

    let log_probs_host = if want_log_probs {
        let lp_dev = backend
            .log_softmax_forward(&logits_dev)
            .map_err(|e| crate::ojas_error("workload_run", &e))?;
        Some(
            backend
                .download(&lp_dev)
                .map_err(|e| crate::ojas_error("workload_run", &e))?,
        )
    } else {
        None
    };

    let mut flags = 0u32;
    if want_logits {
        flags |= 1;
    }
    if want_log_probs {
        flags |= 2;
    }

    let n_elems = batch * seq * spec.vocab;
    let total_bytes = 24
        + if want_logits { n_elems * 4 } else { 0 }
        + if want_log_probs { n_elems * 4 } else { 0 };
    let mut out = Vec::new();
    out.try_reserve_exact(total_bytes).map_err(|_| {
        crate::kinded(
            crate::ErrorKind::Capacity,
            "workload_run: output staging OOM",
        )
    })?;
    out.extend_from_slice(&WORKLOAD_MANIFEST_VERSION.to_le_bytes());
    out.extend_from_slice(&WORKLOAD_KIND_SCORING.to_le_bytes());
    out.extend_from_slice(&(batch as u32).to_le_bytes());
    out.extend_from_slice(&(seq as u32).to_le_bytes());
    out.extend_from_slice(&(spec.vocab as u32).to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());

    if let Some(t) = logits_host {
        let slice = t
            .f32_slice()
            .map_err(|e| crate::ojas_error("workload_run", &e))?;
        for &v in slice {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    if let Some(t) = log_probs_host {
        let slice = t
            .f32_slice()
            .map_err(|e| crate::ojas_error("workload_run", &e))?;
        for &v in slice {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    Ok(out)
}

/// Helper: clip and apply AdamW step across a list of `(param, m1, m2, grad)`
/// tensors, returning the pre-clip global L2 gradient norm.
fn apply_adamw_updates<B: Backend>(
    backend: &B,
    params_and_grads: Vec<(&mut Tensor, &mut Tensor, &mut Tensor, Tensor)>,
    step: u64,
    lr: f64,
    weight_decay: f64,
    grad_clip: f32,
) -> Result<f32, OjasError> {
    let mut sq_sum = 0.0f64;
    for (_, _, _, grad) in &params_and_grads {
        let host = backend.download(grad)?;
        for &v in host.f32_slice()? {
            if !v.is_finite() {
                return Err(OjasError::NonFinite {
                    op: "workload_step",
                });
            }
            sq_sum += f64::from(v) * f64::from(v);
        }
    }
    let grad_norm = sq_sum.sqrt() as f32;
    let clip_scale = if grad_clip > 0.0 && grad_norm > grad_clip {
        grad_clip / (grad_norm + ojas_core::backend_contract::CLIP_GRAD_NORM_EPS)
    } else {
        1.0
    };

    let adam_cfg = AdamWConfig::nanolab(lr, weight_decay);
    for (param, m1, m2, grad) in params_and_grads {
        let scaled_grad = if (clip_scale - 1.0).abs() > 0.0 {
            let host = backend.download(&grad)?;
            let vals: Vec<f32> = host.f32_slice()?.iter().map(|&v| v * clip_scale).collect();
            let t = Tensor::from_f32(&vals, host.shape(), backend.budget())?;
            backend.upload(&t)?
        } else {
            grad
        };
        backend.adamw_step(param, &scaled_grad, m1, m2, step, adam_cfg)?;
    }
    Ok(grad_norm)
}

/// Save LoRA adapter and/or BCE head weights into a verified directory under
/// `model_root`.
fn save_workload_checkpoint<B: Backend>(
    backend: &B,
    workload: &CompiledWorkload,
    save_dir: &str,
) -> Result<(), String> {
    let root = session::root()?;
    let dir = crate::load::resolve_dir_under_root(&root, save_dir, false)?;
    std::fs::create_dir_all(&dir).map_err(|e| format!("workload_save: {}: {e}", dir.display()))?;

    let mut named: Vec<(String, Tensor)> = Vec::new();
    if let Some(head) = &workload.bce_head {
        let host = backend
            .download(&head.weight)
            .map_err(|e| crate::ojas_error("workload_save", &e))?;
        named.push(("bce_head.weight".to_string(), host));
    }
    if let Some(lora) = &workload.lora {
        for (i, ly) in lora.layers.iter().enumerate() {
            for (name, tensor) in [
                (format!("blocks.{i}.q_proj.lora_a"), &ly.q.a),
                (format!("blocks.{i}.q_proj.lora_b"), &ly.q.b[0]),
                (format!("blocks.{i}.k_proj.lora_a"), &ly.k.a),
                (format!("blocks.{i}.k_proj.lora_b"), &ly.k.b[0]),
                (format!("blocks.{i}.v_proj.lora_a"), &ly.v.a),
                (format!("blocks.{i}.v_proj.lora_b"), &ly.v.b[0]),
                (format!("blocks.{i}.o_proj.lora_a"), &ly.o.a),
                (format!("blocks.{i}.o_proj.lora_b"), &ly.o.b[0]),
            ] {
                let host = backend
                    .download(tensor)
                    .map_err(|e| crate::ojas_error("workload_save", &e))?;
                named.push((name, host));
            }
        }
    }

    let refs: Vec<(&str, &Tensor)> = named.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let file_path = dir.join("workload_adapters.safetensors");
    write_safetensors_atomic(&file_path, &refs)
}

fn write_safetensors_atomic(path: &Path, tensors: &[(&str, &Tensor)]) -> Result<(), String> {
    let mut raw_bufs: Vec<Vec<u8>> = Vec::with_capacity(tensors.len());
    let mut shapes: Vec<Vec<u64>> = Vec::with_capacity(tensors.len());
    for (_, t) in tensors {
        let slice = t
            .f32_slice()
            .map_err(|e| crate::ojas_error("workload_save", &e))?;
        let mut bytes = Vec::with_capacity(slice.len() * 4);
        for &v in slice {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        raw_bufs.push(bytes);
        shapes.push(t.shape().iter().map(|&d| d as u64).collect());
    }
    let outs: Vec<TensorOut<'_>> = tensors
        .iter()
        .zip(shapes.iter())
        .zip(raw_bufs.iter())
        .map(|(((name, _), shape), data)| TensorOut {
            name,
            dtype: StDtype::F32,
            shape: shape.as_slice(),
            data: data.as_slice(),
        })
        .collect();
    let encoded = encode_safetensors(&outs, &[])
        .map_err(|e| format!("workload_save: encode safetensors: {e}"))?;
    let tmp = path.with_extension("safetensors.tmp");
    std::fs::write(&tmp, &encoded).map_err(|e| format!("workload_save: {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("workload_save: {}: {e}", path.display()))
}

/// Register LoRA tensors on a `Tape` as trainable leaves and return both the
/// structured per-layer tuples and the flat list of leaf `Var`s.
fn register_lora_on_tape<B: Backend>(
    tape: &mut Tape<B>,
    lora: &LoraState,
) -> Result<TapeLoraBundle, OjasError> {
    let mut layer_vars = Vec::with_capacity(lora.layers.len());
    let mut flat_vars = Vec::with_capacity(lora.param_count());
    for ly in &lora.layers {
        let qa = tape.leaf(ly.q.a.clone())?;
        let qb = tape.leaf(ly.q.b[0].clone())?;
        let ka = tape.leaf(ly.k.a.clone())?;
        let kb = tape.leaf(ly.k.b[0].clone())?;
        let va = tape.leaf(ly.v.a.clone())?;
        let vb = tape.leaf(ly.v.b[0].clone())?;
        let oa = tape.leaf(ly.o.a.clone())?;
        let ob = tape.leaf(ly.o.b[0].clone())?;
        flat_vars.extend([qa, qb, ka, kb, va, vb, oa, ob]);
        layer_vars.push((qa, qb, ka, kb, va, vb, oa, ob));
    }
    let scale = lora.config.scaling();
    let scale_consts = if (scale - 1.0).abs() > 0.0 {
        let budget = tape.backend().budget().clone();
        let mut make_c = |t: &Tensor| -> Result<Option<Var>, OjasError> {
            let n: usize = t.shape().iter().product();
            let host = Tensor::from_f32(&vec![scale; n], t.shape(), &budget)?;
            let dev = tape.backend().upload(&host)?;
            tape.frozen_leaf(dev).map(Some)
        };
        let mut out = Vec::with_capacity(lora.layers.len());
        for ly in &lora.layers {
            out.push((
                make_c(&ly.q.b[0])?,
                make_c(&ly.k.b[0])?,
                make_c(&ly.v.b[0])?,
                make_c(&ly.o.b[0])?,
            ));
        }
        Some(out)
    } else {
        None
    };
    Ok((layer_vars, flat_vars, scale_consts))
}

/// Execute one weighted BCE training step.
///
/// Output frame: `version: u32, kind: u32, step: u64, loss: f32, grad_norm: f32,
/// lora_enabled: u32, logits_len: u32, logits: [f32; logits_len]`.
fn run_bce_step<B: Backend + Clone>(
    m: &Model<B>,
    workload: &mut CompiledWorkload,
    f: &Fields<'_>,
) -> Result<Vec<u8>, String> {
    let cfg = workload.cfg;
    let spec = &m.spec;
    let backend = &m.backend;
    let budget = backend.budget();

    let batch = usize::try_from(required(f.u32(tag::BATCH), tag::BATCH)?)
        .map_err(|_| "workload_run: batch exceeds usize".to_string())?;
    let seq = usize::try_from(required(f.u32(tag::SEQ), tag::SEQ)?)
        .map_err(|_| "workload_run: seq exceeds usize".to_string())?;
    let tokens = required(f.u32s(tag::WORKLOAD_TOKENS), tag::WORKLOAD_TOKENS)?;
    let targets = required(f.f32s(tag::WORKLOAD_TARGETS), tag::WORKLOAD_TARGETS)?;
    let weights_opt = f.f32s(tag::WORKLOAD_WEIGHTS);
    let save_dir = f.str(tag::WORKLOAD_SAVE_DIR);

    if batch == 0 || batch > cfg.max_batch {
        return Err(format!(
            "workload_run: shape: batch {batch} outside 1..={}",
            cfg.max_batch
        ));
    }
    if seq == 0 || seq > cfg.max_seq {
        return Err(format!(
            "workload_run: shape: seq {seq} outside 1..={}",
            cfg.max_seq
        ));
    }
    validate_tokens(&tokens, batch, seq, spec.vocab, "workload_run(bce)")?;

    let expected_targets = if cfg.pooling == BCE_POOL_LAST_TOKEN {
        batch
    } else {
        batch * seq
    };
    if targets.len() != expected_targets {
        return Err(format!(
            "workload_run: shape: expected {expected_targets} BCE targets, got {}",
            targets.len()
        ));
    }
    for &t in &targets {
        if !t.is_finite() || !(0.0..=1.0).contains(&t) {
            return Err(format!(
                "workload_run: BCE target {t} must be finite and in [0, 1]"
            ));
        }
    }

    let weights: Vec<f32> = match weights_opt {
        Some(w) => {
            if w.len() != expected_targets {
                return Err(format!(
                    "workload_run: shape: expected {expected_targets} BCE weights, got {}",
                    w.len()
                ));
            }
            for &wv in &w {
                if !wv.is_finite() || wv < 0.0 {
                    return Err(format!(
                        "workload_run: BCE weight {wv} must be finite and >= 0"
                    ));
                }
            }
            w
        }
        None => vec![1.0f32; expected_targets],
    };
    let weight_sum: f64 = weights.iter().map(|&w| f64::from(w)).sum();
    if weight_sum <= 0.0 {
        return Err("workload_run: sum of BCE weights must be > 0".to_string());
    }

    let lora_active = match f.u32(tag::WORKLOAD_LORA_ENABLED) {
        Some(0) => false,
        Some(1) => {
            if workload.lora.is_none() {
                return Err("workload_run: lora_enabled=1 but no LoRA adapter is attached".into());
            }
            true
        }
        Some(other) => return Err(format!("workload_run: invalid lora_enabled {other}")),
        None => workload.lora.as_ref().is_some_and(|l| l.enabled),
    };

    let flat_params = m
        .params()
        .map_err(|e| crate::ojas_error("workload_run", &e))?;
    let mut tape = Tape::new(backend.clone());
    let frozen_base: Vec<Var> = flat_params
        .iter()
        .map(|p| tape.frozen_leaf(p.clone()))
        .collect::<Result<_, _>>()
        .map_err(|e| crate::ojas_error("workload_run", &e))?;
    let model_params = ModelParams::from_flat(spec, frozen_base)
        .map_err(|e| crate::ojas_error("workload_run", &e))?;

    let (lora_layer_vars, lora_flat_vars, lora_scale_consts, lora_scale) = if lora_active {
        let l = workload.lora.as_ref().unwrap();
        let (lv, fv, sc) = register_lora_on_tape(&mut tape, l)
            .map_err(|e| crate::ojas_error("workload_run", &e))?;
        (Some(lv), fv, sc, l.config.scaling())
    } else {
        (None, Vec::new(), None, 1.0)
    };

    let head_weight = workload
        .bce_head
        .as_ref()
        .ok_or_else(|| "workload_run: missing BCE head".to_string())?
        .weight
        .clone();
    let head_var = tape
        .leaf(head_weight)
        .map_err(|e| crate::ojas_error("workload_run", &e))?;

    let ids_host = Tensor::from_u32(&tokens, &[batch, seq], budget)
        .map_err(|e| crate::ojas_error("workload_run", &e))?;
    let ids = backend
        .upload(&ids_host)
        .map_err(|e| crate::ojas_error("workload_run", &e))?;
    let rope =
        Rope::rows_on(spec, 0, seq, backend).map_err(|e| crate::ojas_error("workload_run", &e))?;
    let window = spec.attention_window();

    let hidden = forward_hidden_with(
        &mut tape,
        spec,
        &model_params,
        lora_layer_vars.as_deref(),
        lora_scale,
        lora_scale_consts.as_deref(),
        &ids,
        &rope,
        batch,
        |g, _layer_idx, q, k, v| {
            let qh = g.permute(*q, &SWAP_TIME_HEADS)?;
            let kh = g.permute(*k, &SWAP_TIME_HEADS)?;
            let vh = g.permute(*v, &SWAP_TIME_HEADS)?;
            let y = g.sdpa(&qh, &kh, &vh, window)?;
            g.permute(y, &SWAP_TIME_HEADS)
        },
    )
    .map_err(|e| crate::ojas_error("workload_run", &e))?;

    // Project hidden states through the binary head `[1, n_embd]`.
    let raw_logits = tape
        .linear(hidden, head_var)
        .map_err(|e| crate::ojas_error("workload_run", &e))?; // [B, T, 1]
    let selected_logits = if cfg.pooling == BCE_POOL_LAST_TOKEN {
        let last = tape
            .slice(raw_logits, 1, seq - 1, 1)
            .map_err(|e| crate::ojas_error("workload_run", &e))?;
        tape.reshape(last, &[batch])
            .map_err(|e| crate::ojas_error("workload_run", &e))?
    } else {
        tape.reshape(raw_logits, &[batch * seq])
            .map_err(|e| crate::ojas_error("workload_run", &e))?
    };

    let logits_host = backend
        .download(
            tape.tensor(&selected_logits)
                .map_err(|e| crate::ojas_error("workload_run", &e))?,
        )
        .map_err(|e| crate::ojas_error("workload_run", &e))?;
    let logits_vals = logits_host
        .f32_slice()
        .map_err(|e| crate::ojas_error("workload_run", &e))?
        .to_vec();

    // Compute exact weighted BCE-with-logits loss and dLoss/dLogits, then seed
    // the tape backward pass from `selected_logits`.
    let mut loss_sum = 0.0f64;
    let mut dlogits = Vec::with_capacity(expected_targets);
    for i in 0..expected_targets {
        let x = f64::from(logits_vals[i]);
        let t = f64::from(targets[i]);
        let w = f64::from(weights[i]);
        if !x.is_finite() {
            return Err(crate::kinded(
                crate::ErrorKind::NonFinite,
                "workload_run: non-finite BCE logit",
            ));
        }
        // Numerically stable: max(x, 0) - x*t + ln(1 + exp(-|x|))
        let bce = x.max(0.0) - x * t + (-x.abs()).exp().ln_1p();
        loss_sum += w * bce;
        let sig = if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let ex = x.exp();
            ex / (1.0 + ex)
        };
        dlogits.push(((w / weight_sum) * (sig - t)) as f32);
    }
    let loss = (loss_sum / weight_sum) as f32;

    let dlogits_host = Tensor::from_f32(&dlogits, &[expected_targets], budget)
        .map_err(|e| crate::ojas_error("workload_run", &e))?;
    let dlogits_dev = backend
        .upload(&dlogits_host)
        .map_err(|e| crate::ojas_error("workload_run", &e))?;

    tape.backward_with_grad(selected_logits, dlogits_dev)
        .map_err(|e| crate::ojas_error("workload_run", &e))?;

    let head_grad = match tape
        .take_grad(head_var)
        .map_err(|e| crate::ojas_error("workload_run", &e))?
    {
        Grad::Present(g) => g,
        other => return Err(format!("workload_run: missing BCE head grad ({other:?})")),
    };

    let mut lora_grads = Vec::with_capacity(lora_flat_vars.len());
    for v in &lora_flat_vars {
        match tape
            .take_grad(*v)
            .map_err(|e| crate::ojas_error("workload_run", &e))?
        {
            Grad::Present(g) => lora_grads.push(g),
            other => return Err(format!("workload_run: missing LoRA grad ({other:?})")),
        }
    }
    drop(tape);

    let step = workload.step;
    let mut updates: Vec<(&mut Tensor, &mut Tensor, &mut Tensor, Tensor)> = Vec::new();
    let head = workload.bce_head.as_mut().unwrap();
    updates.push((&mut head.weight, &mut head.m1, &mut head.m2, head_grad));
    if lora_active {
        let lora = workload.lora.as_mut().unwrap();
        for ((p, mom), g) in lora
            .iter_params_and_moments_mut()
            .into_iter()
            .zip(lora_grads)
        {
            updates.push((p, &mut mom.m1, &mut mom.m2, g));
        }
    }

    let grad_norm = apply_adamw_updates(
        backend,
        updates,
        step,
        cfg.lr,
        cfg.weight_decay,
        cfg.grad_clip,
    )
    .map_err(|e| crate::ojas_error("workload_run", &e))?;
    workload.step = step + 1;

    if let Some(dir) = save_dir {
        save_workload_checkpoint(backend, workload, dir)?;
    }

    let mut out = Vec::with_capacity(32 + logits_vals.len() * 4);
    out.extend_from_slice(&WORKLOAD_MANIFEST_VERSION.to_le_bytes());
    out.extend_from_slice(&WORKLOAD_KIND_BCE_TRAIN.to_le_bytes());
    out.extend_from_slice(&workload.step.to_le_bytes());
    out.extend_from_slice(&loss.to_le_bytes());
    out.extend_from_slice(&grad_norm.to_le_bytes());
    out.extend_from_slice(&(u32::from(lora_active)).to_le_bytes());
    out.extend_from_slice(&(logits_vals.len() as u32).to_le_bytes());
    for &v in &logits_vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

/// Compute per-sequence summed log-probabilities of next tokens `[B]` on an
/// eager `Eval` pass (no grad, used for the LoRA-disabled reference pass).
fn eval_sequence_logprobs<B: Backend + Clone>(
    backend: &B,
    spec: &ModelSpec,
    model_params: &ModelParams<Tensor>,
    tokens: &[u32],
    batch: usize,
    seq: usize,
    prompt_len: usize,
) -> Result<Vec<f32>, OjasError> {
    let budget = backend.budget();
    let ids_host = Tensor::from_u32(tokens, &[batch, seq], budget)?;
    let ids = backend.upload(&ids_host)?;
    let rope = Rope::rows_on(spec, 0, seq, backend)?;
    let window = spec.attention_window();
    let mut eval = Eval::new(backend.clone());
    let hidden = forward_hidden_with(
        &mut eval,
        spec,
        model_params,
        None,
        1.0,
        None,
        &ids,
        &rope,
        batch,
        |g, _layer_idx, q, k, v| {
            let qh = g.permute(q, &SWAP_TIME_HEADS)?;
            let kh = g.permute(k, &SWAP_TIME_HEADS)?;
            let vh = g.permute(v, &SWAP_TIME_HEADS)?;
            let y = g.sdpa(&qh, &kh, &vh, window)?;
            g.permute(&y, &SWAP_TIME_HEADS)
        },
    )?;
    let lm_head = model_params
        .lm_head
        .as_ref()
        .unwrap_or(&model_params.tok_emb);
    let logits = backend.linear_forward(&hidden, lm_head)?;
    let log_probs = backend.log_softmax_forward(&logits)?;
    let lp_host = backend.download(&log_probs)?;
    let lp = lp_host.f32_slice()?;

    let vocab = spec.vocab;
    let start_t = prompt_len.min(seq.saturating_sub(1));
    let mut sums = vec![0.0f32; batch];
    for b in 0..batch {
        let mut s = 0.0f64;
        for t in start_t..(seq - 1) {
            let next_tok = tokens[b * seq + t + 1] as usize;
            let idx = (b * seq + t) * vocab + next_tok;
            s += f64::from(lp[idx]);
        }
        sums[b] = s as f32;
    }
    Ok(sums)
}

/// Compute per-sequence summed log-probabilities of next tokens `[B]` on a
/// `Tape` with LoRA enabled, returning the tape `Var` of shape `[B]`.
#[allow(clippy::too_many_arguments)]
fn tape_sequence_logprobs<B: Backend + Clone>(
    tape: &mut Tape<B>,
    spec: &ModelSpec,
    model_params: &ModelParams<Var>,
    lora_layer_vars: &[LoraLayerVars<Var>],
    lora_scale: f32,
    lora_scale_consts: Option<&[LoraScaleConsts<Var>]>,
    tokens: &[u32],
    batch: usize,
    seq: usize,
    prompt_len: usize,
) -> Result<Var, OjasError> {
    let budget = tape.backend().budget().clone();
    let ids_host = Tensor::from_u32(tokens, &[batch, seq], &budget)?;
    let ids = tape.backend().upload(&ids_host)?;
    let rope = Rope::rows_on(spec, 0, seq, tape.backend())?;
    let window = spec.attention_window();

    let hidden = forward_hidden_with(
        tape,
        spec,
        model_params,
        Some(lora_layer_vars),
        lora_scale,
        lora_scale_consts,
        &ids,
        &rope,
        batch,
        |g, _layer_idx, q, k, v| {
            let qh = g.permute(*q, &SWAP_TIME_HEADS)?;
            let kh = g.permute(*k, &SWAP_TIME_HEADS)?;
            let vh = g.permute(*v, &SWAP_TIME_HEADS)?;
            let y = g.sdpa(&qh, &kh, &vh, window)?;
            g.permute(y, &SWAP_TIME_HEADS)
        },
    )?;
    let lm_head = model_params.lm_head.unwrap_or(model_params.tok_emb);
    let logits = tape.linear(hidden, lm_head)?;
    let log_probs = tape.log_softmax(logits)?; // [B, T, V]

    // Build one-hot selection mask `[B, T, V]` for target next tokens in
    // `start_t..(seq - 1)` so `sum(log_probs * mask)` over T and V gives
    // exact sequence log-probs `[B]` on the tape!
    let vocab = spec.vocab;
    let start_t = prompt_len.min(seq.saturating_sub(1));
    let mut mask_vals = vec![0.0f32; batch * seq * vocab];
    for b in 0..batch {
        for t in start_t..(seq - 1) {
            let next_tok = tokens[b * seq + t + 1] as usize;
            mask_vals[(b * seq + t) * vocab + next_tok] = 1.0;
        }
    }
    let mask_host = Tensor::from_f32(&mask_vals, &[batch, seq, vocab], &budget)?;
    let mask_dev = tape.backend().upload(&mask_host)?;
    let mask_var = tape.frozen_leaf(mask_dev)?;
    let masked = tape.mul(log_probs, mask_var)?; // [B, T, V]
    let sum_v = tape.reduce_sum(masked, 2)?; // [B, T]
    tape.reduce_sum(sum_v, 1) // [B]
}

/// Execute one single-model LoRA-toggled DPO alignment step.
///
/// 1. Reference pass: LoRA disabled (base weights only, no grad).
/// 2. Policy pass: LoRA enabled (base weights frozen, LoRA trainable on Tape).
/// 3. Loss: `L_DPO = bce_with_logits(beta * ((pol_c - ref_c) - (pol_r - ref_r)), 1.0)`.
/// 4. Backward + AdamW step updating ONLY LoRA weights.
///
/// Output frame: `version: u32, kind: u32, step: u64, loss: f32, grad_norm: f32,
/// chosen_reward: f32, rejected_reward: f32, reward_margin: f32`.
fn run_dpo_step<B: Backend + Clone>(
    m: &Model<B>,
    workload: &mut CompiledWorkload,
    f: &Fields<'_>,
) -> Result<Vec<u8>, String> {
    let cfg = workload.cfg;
    let spec = &m.spec;
    let backend = &m.backend;
    let budget = backend.budget();

    let batch = usize::try_from(required(f.u32(tag::BATCH), tag::BATCH)?)
        .map_err(|_| "workload_run: batch exceeds usize".to_string())?;
    let chosen_seq = usize::try_from(required(
        f.u32(tag::WORKLOAD_CHOSEN_SEQ),
        tag::WORKLOAD_CHOSEN_SEQ,
    )?)
    .map_err(|_| "workload_run: chosen_seq exceeds usize".to_string())?;
    let rejected_seq = usize::try_from(required(
        f.u32(tag::WORKLOAD_REJECTED_SEQ),
        tag::WORKLOAD_REJECTED_SEQ,
    )?)
    .map_err(|_| "workload_run: rejected_seq exceeds usize".to_string())?;
    let chosen_tokens = required(
        f.u32s(tag::WORKLOAD_CHOSEN_TOKENS),
        tag::WORKLOAD_CHOSEN_TOKENS,
    )?;
    let rejected_tokens = required(
        f.u32s(tag::WORKLOAD_REJECTED_TOKENS),
        tag::WORKLOAD_REJECTED_TOKENS,
    )?;
    let prompt_len = usize::try_from(f.u32(tag::WORKLOAD_PROMPT_LEN).unwrap_or(0))
        .map_err(|_| "workload_run: prompt_len exceeds usize".to_string())?;
    let save_dir = f.str(tag::WORKLOAD_SAVE_DIR);

    if batch == 0 || batch > cfg.max_batch {
        return Err(format!(
            "workload_run: shape: batch {batch} outside 1..={}",
            cfg.max_batch
        ));
    }
    if chosen_seq < 2 || chosen_seq > cfg.max_seq {
        return Err(format!(
            "workload_run: shape: chosen_seq {chosen_seq} outside 2..={}",
            cfg.max_seq
        ));
    }
    if rejected_seq < 2 || rejected_seq > cfg.max_seq {
        return Err(format!(
            "workload_run: shape: rejected_seq {rejected_seq} outside 2..={}",
            cfg.max_seq
        ));
    }
    if prompt_len >= chosen_seq || prompt_len >= rejected_seq {
        return Err(format!(
            "workload_run: shape: prompt_len {prompt_len} must be < chosen_seq ({chosen_seq}) and rejected_seq ({rejected_seq})"
        ));
    }
    validate_tokens(
        &chosen_tokens,
        batch,
        chosen_seq,
        spec.vocab,
        "workload_run(dpo chosen)",
    )?;
    validate_tokens(
        &rejected_tokens,
        batch,
        rejected_seq,
        spec.vocab,
        "workload_run(dpo rejected)",
    )?;

    let flat_params = m
        .params()
        .map_err(|e| crate::ojas_error("workload_run", &e))?;
    let ref_model_params = ModelParams::from_flat(spec, flat_params.clone())
        .map_err(|e| crate::ojas_error("workload_run", &e))?;

    // 1. Reference pass with LoRA disabled (no grad).
    let ref_chosen = eval_sequence_logprobs(
        backend,
        spec,
        &ref_model_params,
        &chosen_tokens,
        batch,
        chosen_seq,
        prompt_len,
    )
    .map_err(|e| crate::ojas_error("workload_run", &e))?;
    let ref_rejected = eval_sequence_logprobs(
        backend,
        spec,
        &ref_model_params,
        &rejected_tokens,
        batch,
        rejected_seq,
        prompt_len,
    )
    .map_err(|e| crate::ojas_error("workload_run", &e))?;

    // 2. Policy pass with LoRA enabled on Tape (base weights frozen).
    let mut tape = Tape::new(backend.clone());
    let frozen_base: Vec<Var> = flat_params
        .iter()
        .map(|p| tape.frozen_leaf(p.clone()))
        .collect::<Result<_, _>>()
        .map_err(|e| crate::ojas_error("workload_run", &e))?;
    let pol_model_params = ModelParams::from_flat(spec, frozen_base)
        .map_err(|e| crate::ojas_error("workload_run", &e))?;

    let lora = workload
        .lora
        .as_ref()
        .ok_or_else(|| "workload_run: DPO requires LoRA adapters".to_string())?;
    let (lora_layer_vars, lora_flat_vars, lora_scale_consts) =
        register_lora_on_tape(&mut tape, lora)
            .map_err(|e| crate::ojas_error("workload_run", &e))?;
    let lora_scale = lora.config.scaling();

    let pol_chosen_var = tape_sequence_logprobs(
        &mut tape,
        spec,
        &pol_model_params,
        &lora_layer_vars,
        lora_scale,
        lora_scale_consts.as_deref(),
        &chosen_tokens,
        batch,
        chosen_seq,
        prompt_len,
    )
    .map_err(|e| crate::ojas_error("workload_run", &e))?;
    let pol_rejected_var = tape_sequence_logprobs(
        &mut tape,
        spec,
        &pol_model_params,
        &lora_layer_vars,
        lora_scale,
        lora_scale_consts.as_deref(),
        &rejected_tokens,
        batch,
        rejected_seq,
        prompt_len,
    )
    .map_err(|e| crate::ojas_error("workload_run", &e))?;

    let ref_chosen_t = backend
        .upload(
            &Tensor::from_f32(&ref_chosen, &[batch], budget)
                .map_err(|e| crate::ojas_error("workload_run", &e))?,
        )
        .map_err(|e| crate::ojas_error("workload_run", &e))?;
    let ref_rejected_t = backend
        .upload(
            &Tensor::from_f32(&ref_rejected, &[batch], budget)
                .map_err(|e| crate::ojas_error("workload_run", &e))?,
        )
        .map_err(|e| crate::ojas_error("workload_run", &e))?;
    let ref_chosen_var = tape
        .frozen_leaf(ref_chosen_t)
        .map_err(|e| crate::ojas_error("workload_run", &e))?;
    let ref_rejected_var = tape
        .frozen_leaf(ref_rejected_t)
        .map_err(|e| crate::ojas_error("workload_run", &e))?;

    // chosen_ratio = pol_chosen - ref_chosen
    // rejected_ratio = pol_rejected - ref_rejected
    // margins = beta * (chosen_ratio - rejected_ratio)
    // loss = bce_with_logits(margins, ones) = mean(-log(sigmoid(margins)))
    let chosen_diff = tape
        .sub(pol_chosen_var, ref_chosen_var)
        .map_err(|e| crate::ojas_error("workload_run", &e))?;
    let rejected_diff = tape
        .sub(pol_rejected_var, ref_rejected_var)
        .map_err(|e| crate::ojas_error("workload_run", &e))?;
    let chosen_reward_var = tape
        .scale(chosen_diff, cfg.beta)
        .map_err(|e| crate::ojas_error("workload_run", &e))?;
    let rejected_reward_var = tape
        .scale(rejected_diff, cfg.beta)
        .map_err(|e| crate::ojas_error("workload_run", &e))?;
    let margins = tape
        .sub(chosen_reward_var, rejected_reward_var)
        .map_err(|e| crate::ojas_error("workload_run", &e))?;

    let ones_t = backend
        .upload(
            &Tensor::from_f32(&vec![1.0f32; batch], &[batch], budget)
                .map_err(|e| crate::ojas_error("workload_run", &e))?,
        )
        .map_err(|e| crate::ojas_error("workload_run", &e))?;
    let ones_var = tape
        .frozen_leaf(ones_t)
        .map_err(|e| crate::ojas_error("workload_run", &e))?;
    let loss_var = tape
        .bce_with_logits(margins, ones_var)
        .map_err(|e| crate::ojas_error("workload_run", &e))?;

    let loss_val = backend
        .download(
            tape.tensor(&loss_var)
                .map_err(|e| crate::ojas_error("workload_run", &e))?,
        )
        .map_err(|e| crate::ojas_error("workload_run", &e))?
        .f32_slice()
        .map_err(|e| crate::ojas_error("workload_run", &e))?[0];
    let mean_of = |v: Var, tape: &Tape<B>| -> Result<f32, String> {
        let host = backend
            .download(
                tape.tensor(&v)
                    .map_err(|e| crate::ojas_error("workload_run", &e))?,
            )
            .map_err(|e| crate::ojas_error("workload_run", &e))?;
        let s = host
            .f32_slice()
            .map_err(|e| crate::ojas_error("workload_run", &e))?;
        Ok((s.iter().map(|&x| f64::from(x)).sum::<f64>() / (s.len() as f64)) as f32)
    };
    let chosen_reward = mean_of(chosen_reward_var, &tape)?;
    let rejected_reward = mean_of(rejected_reward_var, &tape)?;
    let reward_margin = chosen_reward - rejected_reward;

    tape.backward(loss_var)
        .map_err(|e| crate::ojas_error("workload_run", &e))?;

    let mut lora_grads = Vec::with_capacity(lora_flat_vars.len());
    for v in &lora_flat_vars {
        match tape
            .take_grad(*v)
            .map_err(|e| crate::ojas_error("workload_run", &e))?
        {
            Grad::Present(g) => lora_grads.push(g),
            other => return Err(format!("workload_run: missing DPO LoRA grad ({other:?})")),
        }
    }
    drop(tape);

    let step = workload.step;
    let lora_mut = workload.lora.as_mut().unwrap();
    let updates: Vec<_> = lora_mut
        .iter_params_and_moments_mut()
        .into_iter()
        .zip(lora_grads)
        .map(|((p, mom), g)| (p, &mut mom.m1, &mut mom.m2, g))
        .collect();
    let grad_norm = apply_adamw_updates(
        backend,
        updates,
        step,
        cfg.lr,
        cfg.weight_decay,
        cfg.grad_clip,
    )
    .map_err(|e| crate::ojas_error("workload_run", &e))?;
    workload.step = step + 1;

    if let Some(dir) = save_dir {
        save_workload_checkpoint(backend, workload, dir)?;
    }

    let mut out = Vec::with_capacity(36);
    out.extend_from_slice(&WORKLOAD_MANIFEST_VERSION.to_le_bytes());
    out.extend_from_slice(&WORKLOAD_KIND_DPO_TRAIN.to_le_bytes());
    out.extend_from_slice(&workload.step.to_le_bytes());
    out.extend_from_slice(&loss_val.to_le_bytes());
    out.extend_from_slice(&grad_norm.to_le_bytes());
    out.extend_from_slice(&chosen_reward.to_le_bytes());
    out.extend_from_slice(&rejected_reward.to_le_bytes());
    out.extend_from_slice(&reward_margin.to_le_bytes());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{admit, context_for, dispatch, OP_WORKLOAD_OPEN, OP_WORKLOAD_RUN};
    use crate::load::new_request;
    use crate::tests::never;
    use crate::wire::Writer;

    fn make_nano_model() -> u64 {
        let req = Writer::default()
            .u32(tag::VOCAB, 32)
            .u32(tag::N_EMBD, 16)
            .u32(tag::N_LAYER, 1)
            .u32(tag::N_HEAD, 2)
            .u32(tag::N_KV_HEAD, 2)
            .u32(tag::HEAD_DIM, 8)
            .u32(tag::HIDDEN, 32)
            .u32(tag::MAX_SEQ, 16)
            .f64(tag::ROPE_BASE, 10000.0)
            .f64(tag::RMS_EPS, 1e-6)
            .u64(tag::SEED, 7)
            .u32(tag::DEVICE, crate::load::DEVICE_CPU)
            .u32(tag::NUMERICS, 1) // Exact
            .finish();
        let sess = new_request(&req, never()).expect("new nano model");
        sess.id
    }

    fn open_payload(model_id: u64, version: u32, kind: u32, fields: Writer) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&model_id.to_le_bytes());
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&fields.finish());
        out
    }

    fn run_payload(model_id: u64, wid: u64, action: u32, fields: Writer) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&model_id.to_le_bytes());
        out.extend_from_slice(&wid.to_le_bytes());
        out.extend_from_slice(&action.to_le_bytes());
        out.extend_from_slice(&fields.finish());
        out
    }

    #[test]
    fn manifest_validation_fails_closed_on_bad_version_grpo_recursive_and_exact_autocast() {
        let id = make_nano_model();

        // Wrong manifest version.
        let bad_ver = open_payload(id, 99, WORKLOAD_KIND_SCORING, Writer::default());
        assert!(open_request(&bad_ver, never())
            .unwrap_err()
            .contains("unsupported manifest version"));

        // Online GRPO rollout graph rejected.
        let grpo = open_payload(
            id,
            WORKLOAD_MANIFEST_VERSION,
            WORKLOAD_KIND_GRPO,
            Writer::default(),
        );
        let err = open_request(&grpo, never()).unwrap_err();
        assert!(
            err.starts_with("ojas:REFUSAL[class=unsupported,reason=unsupported_op]:")
                && err.contains("GRPO"),
            "{err}"
        );

        // Recursive graph flag rejected.
        let rec = open_payload(
            id,
            WORKLOAD_MANIFEST_VERSION,
            WORKLOAD_KIND_SCORING,
            Writer::default().u32(tag::WORKLOAD_GRAPH_FLAGS, GRAPH_FLAG_RECURSIVE),
        );
        let err = open_request(&rec, never()).unwrap_err();
        assert!(err.contains("recursive"), "{err}");

        // Unknown TLV tag rejected.
        let unk = open_payload(
            id,
            WORKLOAD_MANIFEST_VERSION,
            WORKLOAD_KIND_SCORING,
            Writer::default().u32(999, 1),
        );
        assert!(open_request(&unk, never())
            .unwrap_err()
            .contains("unknown option field 999"));

        // Trailing bytes rejected.
        let mut trailing = open_payload(
            id,
            WORKLOAD_MANIFEST_VERSION,
            WORKLOAD_KIND_SCORING,
            Writer::default(),
        );
        trailing.push(0xFF);
        assert!(open_request(&trailing, never())
            .unwrap_err()
            .contains("trailing"));

        // CPU Numerics::Exact rejects bf16 autocast at open.
        let exact_bf16 = open_payload(
            id,
            WORKLOAD_MANIFEST_VERSION,
            WORKLOAD_KIND_SCORING,
            Writer::default().u32(tag::AUTOCAST, 1),
        );
        let err = open_request(&exact_bf16, never()).unwrap_err();
        assert!(
            err.starts_with(
                "ojas:REFUSAL[class=unsupported,device=cpu,reason=unsupported_numerics]:"
            ),
            "{err}"
        );

        session::try_free(id).unwrap();
    }

    #[test]
    fn workload_ops_are_refused_under_critical_memory_pressure() {
        for op in [OP_WORKLOAD_OPEN, OP_WORKLOAD_RUN] {
            let err = admit(op, ojas_device::MemoryPressure::Critical).unwrap_err();
            assert!(err.starts_with("ojas:E_PRESSURE:"), "{err}");
        }
    }

    #[test]
    fn scoring_bce_and_dpo_run_end_to_end_deterministically() {
        let id = make_nano_model();

        // 1. Scoring with 4D mask + log_probs.
        let open_s = open_payload(
            id,
            WORKLOAD_MANIFEST_VERSION,
            WORKLOAD_KIND_SCORING,
            Writer::default()
                .u32(tag::WORKLOAD_MAX_BATCH, 2)
                .u32(tag::WORKLOAD_MAX_SEQ, 8)
                .u32(tag::WORKLOAD_OUTPUT_MODE, SCORE_OUTPUT_BOTH)
                .u32(tag::WORKLOAD_USE_4D_MASK, 1)
                .u32(tag::WORKLOAD_PREFIX_SHARING, 1),
        );
        let wid_s = u64::from_le_bytes(
            crate::engine::bytes_of(
                dispatch(&context_for(OP_WORKLOAD_OPEN, false), &open_s).unwrap(),
            )
            .try_into()
            .unwrap(),
        );
        let mask = vec![0.0f32; 3 * 5]; // [1, 1, seq=3, prefix=2 + seq=3]
        let run_s = run_payload(
            id,
            wid_s,
            WORKLOAD_ACTION_RUN,
            Writer::default()
                .u32(tag::BATCH, 2)
                .u32(tag::SEQ, 3)
                .u32s(tag::WORKLOAD_PREFIX_TOKENS, &[1, 2])
                .u32s(tag::WORKLOAD_TOKENS, &[3, 4, 5, 6, 7, 8])
                .f32s(tag::WORKLOAD_MASK_4D, &mask)
                .u32s(tag::WORKLOAD_MASK_SHAPE, &[1, 1, 3, 5]),
        );
        let out1 = crate::engine::bytes_of(
            dispatch(&context_for(OP_WORKLOAD_RUN, false), &run_s).unwrap(),
        );
        let out2 = crate::engine::bytes_of(
            dispatch(&context_for(OP_WORKLOAD_RUN, false), &run_s).unwrap(),
        );
        assert_eq!(out1, out2, "CPU Exact scoring must be bit-identical");
        assert_eq!(out1.len(), 24 + 2 * (2 * 3 * 32) * 4);

        // 2. Weighted BCE training with LoRA.
        let open_b = open_payload(
            id,
            WORKLOAD_MANIFEST_VERSION,
            WORKLOAD_KIND_BCE_TRAIN,
            Writer::default()
                .u32(tag::WORKLOAD_MAX_BATCH, 2)
                .u32(tag::WORKLOAD_MAX_SEQ, 8)
                .u32(tag::WORKLOAD_LORA_RANK, 2)
                .f32(tag::WORKLOAD_LORA_ALPHA, 4.0)
                .f64(tag::WORKLOAD_LR, 1e-2),
        );
        let wid_b = u64::from_le_bytes(open_request(&open_b, never()).unwrap().try_into().unwrap());
        let run_b = run_payload(
            id,
            wid_b,
            WORKLOAD_ACTION_RUN,
            Writer::default()
                .u32(tag::BATCH, 2)
                .u32(tag::SEQ, 4)
                .u32s(tag::WORKLOAD_TOKENS, &[1, 2, 3, 4, 5, 6, 7, 8])
                .f32s(tag::WORKLOAD_TARGETS, &[1.0, 0.0])
                .f32s(tag::WORKLOAD_WEIGHTS, &[2.0, 1.0]),
        );
        let b1 = run_request(&run_b, never()).unwrap();
        let b2 = run_request(&run_b, never()).unwrap();
        let loss1 = f32::from_le_bytes(b1[16..20].try_into().unwrap());
        let loss2 = f32::from_le_bytes(b2[16..20].try_into().unwrap());
        assert!(loss1.is_finite() && loss2.is_finite());
        assert!(
            loss2 < loss1,
            "BCE loss should decrease: {loss1} -> {loss2}"
        );

        // 3. Single-model LoRA-toggled DPO.
        let open_d = open_payload(
            id,
            WORKLOAD_MANIFEST_VERSION,
            WORKLOAD_KIND_DPO_TRAIN,
            Writer::default()
                .u32(tag::WORKLOAD_MAX_BATCH, 2)
                .u32(tag::WORKLOAD_MAX_SEQ, 8)
                .u32(tag::WORKLOAD_LORA_RANK, 2)
                .f32(tag::WORKLOAD_LORA_ALPHA, 4.0)
                .f32(tag::WORKLOAD_BETA, 0.2)
                .f64(tag::WORKLOAD_LR, 1e-2),
        );
        let wid_d = u64::from_le_bytes(open_request(&open_d, never()).unwrap().try_into().unwrap());
        let run_d = run_payload(
            id,
            wid_d,
            WORKLOAD_ACTION_RUN,
            Writer::default()
                .u32(tag::BATCH, 1)
                .u32(tag::WORKLOAD_CHOSEN_SEQ, 4)
                .u32(tag::WORKLOAD_REJECTED_SEQ, 4)
                .u32s(tag::WORKLOAD_CHOSEN_TOKENS, &[1, 2, 3, 4])
                .u32s(tag::WORKLOAD_REJECTED_TOKENS, &[1, 2, 5, 6])
                .u32(tag::WORKLOAD_PROMPT_LEN, 1),
        );
        let d1 = run_request(&run_d, never()).unwrap();
        let d2 = run_request(&run_d, never()).unwrap();
        let dpo_loss1 = f32::from_le_bytes(d1[16..20].try_into().unwrap());
        let dpo_loss2 = f32::from_le_bytes(d2[16..20].try_into().unwrap());
        // At step 0, B=0 so policy == reference => margin == 0 => loss == ln(2).
        assert!(
            (dpo_loss1 - std::f32::consts::LN_2).abs() < 1e-5,
            "initial DPO loss should be ln(2), got {dpo_loss1}"
        );
        assert!(
            dpo_loss2 < dpo_loss1,
            "DPO loss should decrease after LoRA update: {dpo_loss1} -> {dpo_loss2}"
        );

        session::try_free(id).unwrap();
    }
}
