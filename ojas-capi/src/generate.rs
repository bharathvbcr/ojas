//! Next tokens.
//!
//! GENERATE mode [`GEN_LOGITS`] is [`ojas_infer::argmax_token`] of the
//! caller's host logits; it reads no model. A non-finite logit is an error
//! from that function, never token 0.
//!
//! SAMPLE runs the session's model: an [`ojas_infer::DeviceDecoder`] over
//! the session's current parameters (the trainer's, once one is open) on the
//! session's device, with a KV cache sized to the request, then
//! [`ojas_infer::DeviceDecoder::generate`] with temperature, top-k, top-p, a
//! seed, a token budget and stop tokens. Each forward reads back one
//! `[vocab]` logit row.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::{Duration, Instant};

use ojas_core::{Backend, BackendCore, KvPageDType, OjasError};
use ojas_infer::{
    argmax_token, BatchScheduler, BatchSchedulerConfig, BatchSequenceRequest, CancelReason,
    DeviceDecoder, GenerateConfig, PoolStats, RequestId, SamplingConfig, SplitMix64, StepEvent,
};
use ojas_model::ModelParams;

use crate::gate::Check;
use crate::model::{on_decoder, on_model, DecoderEngine, DecoderState, Engine, Model};
use crate::session;
use crate::wire::{field, required, tag, Fields, Kind, Reader};

/// Constant `GEN_LOGITS`.
pub const GEN_LOGITS: u32 = 1;
/// Decoder step mode: sample the next token.
pub const DECODER_STEP_SAMPLE: u32 = 0;
/// Decoder step mode: prefill prompt tokens into the KV cache.
pub const DECODER_STEP_PREFILL: u32 = 1;
/// Decoder step mode: score tokens and return selected or full logits.
pub const DECODER_STEP_LOGITS: u32 = 2;
/// Decoder step mode: score tokens and return token log-probabilities.
pub const DECODER_STEP_LOG_PROBS: u32 = 3;
/// Decoder step mode: score tokens and return pooled scores.
pub const DECODER_STEP_POOLED: u32 = 4;
/// Pooled batching session ABI version checked at FFI boundaries.
pub const BATCH_SESSION_ABI_VERSION: u32 = 1;
/// Default cap on concurrent requests in a session's pooled `BatchScheduler`.
pub const DEFAULT_MAX_CONCURRENT_REQUESTS: usize = 8;
/// Default KV block size (tokens per physical page) for pooled sessions.
pub const DEFAULT_KV_BLOCK_SIZE: usize = 8;
/// Default per-request deadline for `SAMPLE` calls.
pub const DEFAULT_SAMPLE_DEADLINE: Duration = Duration::from_secs(300);

/// Verify that a caller's ABI version matches [`BATCH_SESSION_ABI_VERSION`].
pub fn check_batch_abi_version(version: u32) -> Result<(), String> {
    if version != BATCH_SESSION_ABI_VERSION {
        return Err(format!(
            "batch_session: ABI version mismatch (caller={version}, expected={BATCH_SESSION_ABI_VERSION})"
        ));
    }
    Ok(())
}

/// Gusset-safe pooled continuous-batching session handle.
///
/// Enforces:
/// - ABI version check on construction,
/// - upfront `KvBlockPool` `Budget` reservation,
/// - strict `max_concurrent_requests` cap,
/// - per-request deadlines,
/// - panic isolation (`catch_unwind`) across every FFI-facing method.
pub struct PooledBatchSession<B: Backend> {
    scheduler: BatchScheduler<B>,
    poisoned: bool,
}

impl<B: Backend> PooledBatchSession<B> {
    /// Construct a new pooled batching session after verifying `abi_version`.
    pub fn new(
        abi_version: u32,
        backend: B,
        spec: &ojas_model::ModelSpec,
        params: &ModelParams<ojas_core::Tensor>,
        config: BatchSchedulerConfig,
    ) -> Result<Self, String> {
        check_batch_abi_version(abi_version)?;
        let res = catch_unwind(AssertUnwindSafe(|| {
            BatchScheduler::new(backend, spec, params, config)
        }));
        match res {
            Ok(Ok(scheduler)) => Ok(Self {
                scheduler,
                poisoned: false,
            }),
            Ok(Err(e)) => Err(crate::ojas_error("batch_session::new", &e)),
            Err(_) => Err(crate::kinded(
                crate::ErrorKind::Poisoned,
                "batch_session::new: panic isolated at FFI boundary",
            )),
        }
    }

    /// Return whether a prior FFI-isolated panic poisoned this session.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Return current KV block pool statistics for this session.
    pub fn pool_stats(&self) -> Result<PoolStats, String> {
        if self.poisoned {
            return Err(crate::kinded(
                crate::ErrorKind::Poisoned,
                "batch_session: handle is poisoned",
            ));
        }
        Ok(self.scheduler.pool_stats())
    }

    /// Submit a prompt generation request to the pooled scheduler.
    pub fn submit(
        &mut self,
        prompt: Vec<u32>,
        config: GenerateConfig,
        deadline: Option<Instant>,
    ) -> Result<RequestId, String> {
        if self.poisoned {
            return Err(crate::kinded(
                crate::ErrorKind::Poisoned,
                "batch_session::submit: handle is poisoned",
            ));
        }
        let res = catch_unwind(AssertUnwindSafe(|| {
            self.scheduler.submit(BatchSequenceRequest {
                prompt,
                config,
                deadline,
            })
        }));
        match res {
            Ok(Ok(id)) => Ok(id),
            Ok(Err(e)) => Err(crate::ojas_error("batch_session::submit", &e)),
            Err(_) => {
                self.poisoned = true;
                Err(crate::kinded(
                    crate::ErrorKind::Poisoned,
                    "batch_session::submit: panic isolated at FFI boundary",
                ))
            }
        }
    }

    /// Cancel an active request and reclaim its KV pages.
    pub fn cancel(&mut self, id: RequestId) -> Result<bool, String> {
        if self.poisoned {
            return Err(crate::kinded(
                crate::ErrorKind::Poisoned,
                "batch_session::cancel: handle is poisoned",
            ));
        }
        let res = catch_unwind(AssertUnwindSafe(|| self.scheduler.cancel(id)));
        match res {
            Ok(removed) => Ok(removed),
            Err(_) => {
                self.poisoned = true;
                Err(crate::kinded(
                    crate::ErrorKind::Poisoned,
                    "batch_session::cancel: panic isolated at FFI boundary",
                ))
            }
        }
    }

    /// Advance all active requests in the batch by one prefill/decode step.
    pub fn step(&mut self) -> Result<Vec<StepEvent>, String> {
        if self.poisoned {
            return Err(crate::kinded(
                crate::ErrorKind::Poisoned,
                "batch_session::step: handle is poisoned",
            ));
        }
        let res = catch_unwind(AssertUnwindSafe(|| self.scheduler.step()));
        match res {
            Ok(Ok(events)) => Ok(events),
            Ok(Err(e)) => Err(crate::ojas_error("batch_session::step", &e)),
            Err(_) => {
                self.poisoned = true;
                Err(crate::kinded(
                    crate::ErrorKind::Poisoned,
                    "batch_session::step: panic isolated at FFI boundary",
                ))
            }
        }
    }

    /// Return whether the session is unpoisoned and has active requests.
    pub fn has_active(&self) -> bool {
        !self.poisoned && self.scheduler.has_active()
    }
}

/// Argmax of `logits`.
pub fn argmax(logits: &[f32]) -> Result<u32, String> {
    argmax_token(logits).map_err(|e| crate::ojas_error("generate", &e))
}

/// Argmax of caller logits: the body of GENERATE mode [`GEN_LOGITS`], which
/// `engine::op_generate` calls with `probe == false`. `dispatch_bytes` runs
/// the memory-pressure admission before `op_generate` ever starts, so the
/// `probe == true` arm is that same `engine::admit` call followed by the same
/// body. It exists so `benches/generate_pressure.rs` times the two arms
/// without a session lookup or a wire parse in either; it is not part of the
/// API (`#[doc(hidden)]`) and has no other caller.
#[doc(hidden)]
pub fn generate_argmax(logits: &[f32], probe: bool) -> Result<u32, String> {
    if probe {
        crate::engine::admit(crate::OP_GENERATE, ojas_device::probe_pressure())?;
    }
    argmax(logits)
}

/// SAMPLE: `id: u64`, then `{temperature, top_k?, top_p?, seed,
/// max_new_tokens, stop?, prompt}`. Returns the new ids (a stop token, when
/// emitted, is the last).
pub fn sample_request(bytes: &[u8], mut check: Check) -> Result<Vec<u32>, String> {
    check()?;
    let mut r = Reader::new(bytes);
    let id = r.u64()?;
    let f = Fields::read(
        &mut r,
        &[
            field(tag::TEMPERATURE, Kind::F32),
            field(tag::TOP_K, Kind::U32),
            field(tag::TOP_P, Kind::F32),
            field(tag::SEED, Kind::U64),
            field(tag::MAX_NEW, Kind::U32),
            field(tag::STOP, Kind::U32s),
            field(tag::PROMPT, Kind::U32s),
        ],
    )?;
    r.finish()?;
    let to_usize =
        |v: u32| usize::try_from(v).map_err(|_| "sample: count exceeds usize".to_string());
    let cfg = GenerateConfig {
        sampling: SamplingConfig {
            temperature: required(f.f32(tag::TEMPERATURE), tag::TEMPERATURE)?,
            top_k: f.u32(tag::TOP_K).map(to_usize).transpose()?,
            top_p: f.f32(tag::TOP_P),
            repetition_penalty: None,
            frequency_penalty: None,
            presence_penalty: None,
        },
        seed: required(f.u64(tag::SEED), tag::SEED)?,
        max_new_tokens: to_usize(required(f.u32(tag::MAX_NEW), tag::MAX_NEW)?)?,
        stop_tokens: f.u32s(tag::STOP).unwrap_or_default(),
    };
    let prompt = required(f.u32s(tag::PROMPT), tag::PROMPT)?;
    let session = session::require(id)?;
    let mut guard = session.lock_state()?;
    let state = &mut *guard;
    let lora = state.lora.as_ref();
    // Initialize the session's pooled KV scheduler outside the per-request
    // decode cancel gate so repeated calls have deterministic poll counts.
    let init_res = on_model!(&mut state.engine, m => {
        ensure_sample_pool(m, lora).map_err(|e| crate::ojas_error("sample", &e))
    });
    let armed = state.slot.arm(check);
    if let Err(err) = init_res {
        return on_model!(&mut state.engine, m => m.finished("sample", &armed, Err(err)));
    }
    on_model!(&mut state.engine, m => {
        let ids = m
            .settle_pending(&armed)
            .and_then(|()| sample_on(m, lora, &prompt, &cfg))
            .map_err(|e| armed.report("sample", &e));
        m.finished("sample", &armed, ids)
    })
}

fn ensure_sample_pool<B: Backend + Clone>(
    m: &mut Model<B>,
    lora: Option<&crate::lora::LoraState>,
) -> Result<(), OjasError> {
    let current_step = m.trainer().map(ojas_model::Trainer::step_count);
    let need_init = m.sample_pool.is_none() || m.sample_pool_step != current_step;
    if need_init {
        m.sample_pool = None;
        let params = ModelParams::from_flat(&m.spec, crate::lora::effective_params(m, lora)?)?;
        let block_size = DEFAULT_KV_BLOCK_SIZE.min(m.spec.max_seq).max(1);
        let num_blocks = m.spec.max_seq.div_ceil(block_size).max(1);
        let sched_cfg = BatchSchedulerConfig {
            num_blocks,
            block_size,
            page_dtype: KvPageDType::F32,
            max_concurrent_requests: DEFAULT_MAX_CONCURRENT_REQUESTS,
            prefill_chunk_size: m.spec.max_seq.clamp(1, 64),
            max_seq_len: m.spec.max_seq,
        };
        let pool = BatchScheduler::new(m.backend.clone(), &m.spec, &params, sched_cfg)?;
        m.sample_pool = Some(pool);
        m.sample_pool_step = current_step;
    }
    Ok(())
}

fn sample_on<B: Backend + Clone>(
    m: &mut Model<B>,
    lora: Option<&crate::lora::LoraState>,
    prompt: &[u32],
    cfg: &GenerateConfig,
) -> Result<Vec<u32>, OjasError> {
    cfg.sampling.validate()?;
    if prompt.is_empty() {
        return Err(OjasError::Shape {
            op: "sample",
            detail: "prompt is empty".into(),
        });
    }
    let needed = prompt
        .len()
        .saturating_add(cfg.max_new_tokens.saturating_sub(1));
    if needed > m.spec.max_seq {
        let width = (m.spec.kv_width() as u64).saturating_mul(4);
        return Err(OjasError::CapacityExceeded {
            requested: (needed as u64).saturating_mul(width),
            cap: (m.spec.max_seq as u64).saturating_mul(width),
            live: 0,
            detail: None,
        });
    }
    ensure_sample_pool(m, lora)?;

    let pool = m.sample_pool.as_mut().expect("sample_pool initialized");
    let req_id = pool.submit(BatchSequenceRequest {
        prompt: prompt.to_vec(),
        config: cfg.clone(),
        deadline: Some(Instant::now() + DEFAULT_SAMPLE_DEADLINE),
    })?;

    loop {
        let events = match pool.step() {
            Ok(ev) => ev,
            Err(e) => {
                let _ = pool.cancel(req_id);
                return Err(e);
            }
        };
        for ev in events {
            match ev {
                StepEvent::Finished { id, tokens, .. } if id == req_id => return Ok(tokens),
                StepEvent::Cancelled { id, reason } if id == req_id => {
                    return match reason {
                        CancelReason::DeadlineExceeded => Err(OjasError::WaitTimeout {
                            backend: m.backend.id(),
                            waited_ms: DEFAULT_SAMPLE_DEADLINE.as_millis() as u64,
                            detail: "sample deadline exceeded".to_string(),
                        }),
                        CancelReason::CallerCancelled => Err(OjasError::Backend {
                            id: m.backend.id(),
                            detail: "sample cancelled".to_string(),
                        }),
                    };
                }
                _ => {}
            }
        }
    }
}

fn validate_stop_tokens(
    op: &'static str,
    stop_tokens: &[u32],
    vocab: usize,
) -> Result<(), OjasError> {
    for &id in stop_tokens {
        if !usize::try_from(id).is_ok_and(|row| row < vocab) {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("token id {id} >= vocab {vocab}"),
            });
        }
    }
    Ok(())
}

fn parse_sampling_fields(
    f: &Fields<'_>,
) -> Result<Option<(SamplingConfig, SplitMix64, Vec<u32>)>, String> {
    let temp = f.f32(tag::TEMPERATURE);
    let top_k = f.u32(tag::TOP_K);
    let top_p = f.f32(tag::TOP_P);
    let seed = f.u64(tag::SEED);
    let stop = f.u32s(tag::STOP);
    if temp.is_none() && top_k.is_none() && top_p.is_none() && seed.is_none() && stop.is_none() {
        return Ok(None);
    }
    let to_usize =
        |v: u32| usize::try_from(v).map_err(|_| "decoder: count exceeds usize".to_string());
    let sampling = SamplingConfig {
        temperature: temp.unwrap_or(0.0),
        top_k: top_k.map(to_usize).transpose()?,
        top_p,
        repetition_penalty: None,
        frequency_penalty: None,
        presence_penalty: None,
    };
    let rng = SplitMix64::new(seed.unwrap_or(0));
    let stop_tokens = stop.unwrap_or_default();
    Ok(Some((sampling, rng, stop_tokens)))
}

fn open_decoder_on<B: Backend + Clone>(
    m: &Model<B>,
    lora: Option<&crate::lora::LoraState>,
    capacity: usize,
) -> Result<DeviceDecoder<B>, OjasError> {
    let params = ModelParams::from_flat(&m.spec, crate::lora::effective_params(m, lora)?)?;
    DeviceDecoder::new(m.backend.clone(), &m.spec, &params, capacity)
}

fn require_decoder<'a>(
    state: &'a crate::model::ModelState,
    op: &str,
) -> Result<&'a DecoderState, String> {
    if let Some(dec) = state.decoder.as_ref() {
        return Ok(dec);
    }
    if state.decoder_invalidated {
        return Err(format!(
            "{op}: decoder was invalidated by a training step; open a new decoder"
        ));
    }
    Err(format!("{op}: no decoder is open on this model"))
}

fn require_decoder_mut<'a>(
    state: &'a mut crate::model::ModelState,
    op: &str,
) -> Result<&'a mut DecoderState, String> {
    let invalidated = state.decoder_invalidated;
    if let Some(dec) = state.decoder.as_mut() {
        return Ok(dec);
    }
    if invalidated {
        return Err(format!(
            "{op}: decoder was invalidated by a training step; open a new decoder"
        ));
    }
    Err(format!("{op}: no decoder is open on this model"))
}

/// DECODER_OPEN: `id: u64`, then `{capacity?, temperature?, top_k?, top_p?,
/// seed?, stop?}`. Allocates one persistent [`DeviceDecoder`] on the session's
/// device, charged to the session budget, and returns its capacity (`u32`).
pub fn decoder_open_request(bytes: &[u8], mut check: Check) -> Result<u32, String> {
    check()?;
    let mut r = Reader::new(bytes);
    let id = r.u64()?;
    let f = Fields::read(
        &mut r,
        &[
            field(tag::CAPACITY, Kind::U32),
            field(tag::TEMPERATURE, Kind::F32),
            field(tag::TOP_K, Kind::U32),
            field(tag::TOP_P, Kind::F32),
            field(tag::SEED, Kind::U64),
            field(tag::STOP, Kind::U32s),
        ],
    )?;
    r.finish()?;
    let requested_capacity = f
        .u32(tag::CAPACITY)
        .map(|v| usize::try_from(v).map_err(|_| "decoder_open: capacity exceeds usize".to_string()))
        .transpose()?;
    let (sampling, rng, stop_tokens) = match parse_sampling_fields(&f)? {
        Some(cfg) => cfg,
        None => (SamplingConfig::greedy(), SplitMix64::new(0), Vec::new()),
    };
    sampling
        .validate()
        .map_err(|e| crate::ojas_error("decoder_open", &e))?;

    let session = session::require(id)?;
    let mut guard = session.lock_state()?;
    let state = &mut *guard;
    if state.decoder.is_some() {
        return Err(
            "decoder_open: this model already has an open decoder; close it first".to_string(),
        );
    }
    let spec = state.engine.spec();
    validate_stop_tokens("decoder_open", &stop_tokens, spec.vocab)
        .map_err(|e| crate::ojas_error("decoder_open", &e))?;
    let capacity = requested_capacity.unwrap_or(spec.max_seq);
    let cap_u32 =
        u32::try_from(capacity).map_err(|_| "decoder_open: capacity exceeds u32".to_string())?;

    let lora = state.lora.as_ref();
    let armed = state.slot.arm(check);
    let decoder = match &state.engine {
        Engine::Cpu(m) => {
            let d =
                open_decoder_on(m, lora, capacity).map_err(|e| armed.report("decoder_open", &e));
            m.finished("decoder_open", &armed, d)
                .map(DecoderEngine::Cpu)?
        }
        #[cfg(target_os = "macos")]
        Engine::Metal(m) => {
            let d =
                open_decoder_on(m, lora, capacity).map_err(|e| armed.report("decoder_open", &e));
            m.finished("decoder_open", &armed, d)
                .map(DecoderEngine::Metal)?
        }
        Engine::Wgpu(m) => {
            let d =
                open_decoder_on(m, lora, capacity).map_err(|e| armed.report("decoder_open", &e));
            m.finished("decoder_open", &armed, d)
                .map(DecoderEngine::Wgpu)?
        }
        Engine::External(m) => {
            let d =
                open_decoder_on(m, lora, capacity).map_err(|e| armed.report("decoder_open", &e));
            m.finished("decoder_open", &armed, d)
                .map(DecoderEngine::External)?
        }
    };
    state.decoder = Some(DecoderState {
        decoder,
        sampling,
        rng,
        stop_tokens,
        last_token: None,
    });
    state.decoder_invalidated = false;
    Ok(cap_u32)
}

/// DECODER_STEP: `id: u64, mode: u32`, then `{prompt?, temperature?, top_k?,
/// top_p?, seed?, stop?}`.
///
/// - Mode [`DECODER_STEP_SAMPLE`] (0): forwards `prompt` (or the previous
///   step's emitted token when `prompt` is omitted), samples one next token,
///   and returns `token: u32, is_stop: u8, kv_len: u32` (9 bytes).
/// - Mode [`DECODER_STEP_PREFILL`] (1): forwards `prompt` into the KV cache
///   without sampling and returns `kv_len: u32` (4 bytes).
pub fn decoder_step_request(bytes: &[u8], mut check: Check) -> Result<Vec<u8>, String> {
    check()?;
    let mut r = Reader::new(bytes);
    let id = r.u64()?;
    let mode = r.u32()?;
    if mode > DECODER_STEP_POOLED {
        return Err(format!("decoder_step: shape: unknown mode {mode}"));
    }
    let f = Fields::read(
        &mut r,
        &[
            field(tag::PROMPT, Kind::U32s),
            field(tag::TEMPERATURE, Kind::F32),
            field(tag::TOP_K, Kind::U32),
            field(tag::TOP_P, Kind::F32),
            field(tag::SEED, Kind::U64),
            field(tag::STOP, Kind::U32s),
            field(tag::CANDIDATE_TOKENS, Kind::U32s),
            field(tag::TARGETS, Kind::U32s),
            field(tag::ATTN_MASK, Kind::F32s),
            field(tag::MASK_SHAPE, Kind::U32s),
            field(tag::POOL_MODE, Kind::U32),
            field(tag::KEEP_KV, Kind::U32),
        ],
    )?;
    r.finish()?;
    let prompt = f.u32s(tag::PROMPT);
    let candidates = f.u32s(tag::CANDIDATE_TOKENS);
    let targets = f.u32s(tag::TARGETS);
    let attn_mask = f.f32s(tag::ATTN_MASK);
    let mask_shape = f.u32s(tag::MASK_SHAPE);
    let pool_mode = f.u32(tag::POOL_MODE).unwrap_or(crate::score::POOL_MEAN);
    let keep_kv = match f.u32(tag::KEEP_KV) {
        None | Some(1) => true,
        Some(0) => false,
        Some(other) => {
            return Err(format!(
                "decoder_step: shape: keep_kv must be 0 or 1, got {other}"
            ));
        }
    };
    let mut override_cfg = parse_sampling_fields(&f)?;
    if let Some((ref sampling, _, _)) = override_cfg {
        sampling
            .validate()
            .map_err(|e| crate::ojas_error("decoder_step", &e))?;
    }

    let session = session::require(id)?;
    let mut guard = session.lock_state()?;
    let state = &mut *guard;
    let vocab = state.engine.spec().vocab;
    if let Some((_, _, ref stop_tokens)) = override_cfg {
        validate_stop_tokens("decoder_step", stop_tokens, vocab)
            .map_err(|e| crate::ojas_error("decoder_step", &e))?;
    }
    let invalidated = state.decoder_invalidated;
    let Some(dec) = state.decoder.as_mut() else {
        return if invalidated {
            Err(
                "decoder_step: decoder was invalidated by a training step; open a new decoder"
                    .to_string(),
            )
        } else {
            Err("decoder_step: no decoder is open on this model".to_string())
        };
    };

    let armed = state.slot.arm(check);
    match mode {
        DECODER_STEP_SAMPLE => {
            let single: [u32; 1];
            let tokens: &[u32] = match prompt.as_deref() {
                Some(p) => p,
                None => match dec.last_token {
                    Some(prev) => {
                        single = [prev];
                        &single
                    }
                    None => {
                        return Err(
                            "decoder_step: no tokens provided and no previous token to continue from"
                                .to_string(),
                        );
                    }
                },
            };
            let step_res = match override_cfg.as_mut() {
                Some((sampling, rng, _)) => on_decoder!(&mut dec.decoder, d => {
                    d.sample_step(tokens, sampling, rng).map(|tok| (tok, d.len()))
                }),
                None => on_decoder!(&mut dec.decoder, d => {
                    d.sample_step(tokens, &dec.sampling, &mut dec.rng)
                        .map(|tok| (tok, d.len()))
                }),
            }
            .map_err(|e| armed.report("decoder_step", &e));
            let (tok, kv_len) =
                on_model!(&state.engine, m => m.finished("decoder_step", &armed, step_res))?;
            if let Some((sampling, rng, stop_tokens)) = override_cfg {
                dec.sampling = sampling;
                dec.rng = rng;
                dec.stop_tokens = stop_tokens;
            }
            dec.last_token = Some(tok);
            let is_stop = u8::from(dec.stop_tokens.contains(&tok));
            let kv_len_u32 = u32::try_from(kv_len)
                .map_err(|_| "decoder_step: kv length exceeds u32".to_string())?;
            let mut out = Vec::with_capacity(9);
            out.extend_from_slice(&tok.to_le_bytes());
            out.push(is_stop);
            out.extend_from_slice(&kv_len_u32.to_le_bytes());
            Ok(out)
        }
        DECODER_STEP_PREFILL => {
            let tokens = prompt.as_deref().unwrap_or(&[]);
            let prefill_res = on_decoder!(&mut dec.decoder, d => {
                d.forward(tokens).map(|_| d.len())
            })
            .map_err(|e| armed.report("decoder_step", &e));
            let kv_len =
                on_model!(&state.engine, m => m.finished("decoder_step", &armed, prefill_res))?;
            if let Some((sampling, rng, stop_tokens)) = override_cfg {
                dec.sampling = sampling;
                dec.rng = rng;
                dec.stop_tokens = stop_tokens;
            }
            dec.last_token = None;
            let kv_len_u32 = u32::try_from(kv_len)
                .map_err(|_| "decoder_step: kv length exceeds u32".to_string())?;
            Ok(kv_len_u32.to_le_bytes().to_vec())
        }
        DECODER_STEP_LOGITS | DECODER_STEP_LOG_PROBS | DECODER_STEP_POOLED => {
            let tokens = prompt.as_deref().unwrap_or(&[]);
            if tokens.is_empty() {
                return Err("decoder_step: shape: prompt is required for scoring modes".to_string());
            }
            let score_mode = match mode {
                DECODER_STEP_LOGITS => crate::score::SCORE_LOGITS,
                DECODER_STEP_LOG_PROBS => crate::score::SCORE_LOG_PROBS,
                DECODER_STEP_POOLED => crate::score::SCORE_POOLED,
                _ => unreachable!(),
            };
            let spec = state.engine.spec();
            let step_res = on_decoder!(&mut dec.decoder, d => (|| -> Result<_, OjasError> {
                let prefix_len = d.len();
                let tk = prefix_len
                    .checked_add(tokens.len())
                    .ok_or_else(|| OjasError::OutOfRange {
                        op: "decoder_step",
                        detail: "kv length overflows".into(),
                    })?;
                let budget = d.backend().budget().clone();
                let bias = crate::score::build_attn_mask(
                    "decoder_step",
                    attn_mask.as_deref(),
                    mask_shape.as_deref(),
                    1,
                    spec.n_head,
                    tokens.len(),
                    tk,
                    &budget,
                )?;
                let logits = d.forward_scored(tokens, bias.as_ref(), keep_kv)?;
                let (rows, cols, values) = crate::score::extract_scores(
                    d.backend(),
                    &logits,
                    score_mode,
                    1,
                    tokens.len(),
                    spec.vocab,
                    candidates.as_deref(),
                    targets.as_deref(),
                    pool_mode,
                )?;
                Ok((d.len(), rows, cols, values))
            })())
            .map_err(|e| armed.report("decoder_step", &e));
            let (kv_len, rows, cols, values) =
                on_model!(&state.engine, m => m.finished("decoder_step", &armed, step_res))?;
            dec.last_token = None;
            let kv_len_u32 = u32::try_from(kv_len)
                .map_err(|_| "decoder_step: kv length exceeds u32".to_string())?;
            let count = u32::try_from(values.len())
                .map_err(|_| "decoder_step: output length exceeds u32".to_string())?;
            let mut out = Vec::with_capacity(16 + values.len() * 4);
            out.extend_from_slice(&kv_len_u32.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            out.extend_from_slice(&rows.to_le_bytes());
            out.extend_from_slice(&cols.to_le_bytes());
            for &v in &values {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        _ => unreachable!(),
    }
}

/// DECODER_LEN: `id: u64`. Returns the current KV-cache length (`u32`).
pub fn decoder_len_request(bytes: &[u8], mut check: Check) -> Result<u32, String> {
    check()?;
    let mut r = Reader::new(bytes);
    let id = r.u64()?;
    r.finish()?;
    let session = session::require(id)?;
    let guard = session.lock_state()?;
    let dec = require_decoder(&guard, "decoder_len")?;
    let len = on_decoder!(&dec.decoder, d => d.len());
    u32::try_from(len).map_err(|_| "decoder_len: kv length exceeds u32".to_string())
}

/// DECODER_TRUNCATE: `id: u64, len: u32`. Rewinds the KV cache to `len`.
pub fn decoder_truncate_request(bytes: &[u8], mut check: Check) -> Result<(), String> {
    check()?;
    let mut r = Reader::new(bytes);
    let id = r.u64()?;
    let len =
        usize::try_from(r.u32()?).map_err(|_| "decoder_truncate: len exceeds usize".to_string())?;
    r.finish()?;
    let session = session::require(id)?;
    let mut guard = session.lock_state()?;
    let dec = require_decoder_mut(&mut guard, "decoder_truncate")?;
    on_decoder!(&mut dec.decoder, d => d.truncate(len))
        .map_err(|e| crate::ojas_error("decoder_truncate", &e))?;
    dec.last_token = None;
    Ok(())
}

/// DECODER_RESET: `id: u64`. Clears the KV cache back to position 0 while
/// keeping allocated buffers.
pub fn decoder_reset_request(bytes: &[u8], mut check: Check) -> Result<(), String> {
    check()?;
    let mut r = Reader::new(bytes);
    let id = r.u64()?;
    r.finish()?;
    let session = session::require(id)?;
    let mut guard = session.lock_state()?;
    let dec = require_decoder_mut(&mut guard, "decoder_reset")?;
    on_decoder!(&mut dec.decoder, d => d.reset());
    dec.last_token = None;
    Ok(())
}

/// DECODER_CLOSE: `id: u64`. Drops the open decoder and releases its KV-cache
/// and RoPE memory back to the session budget.
pub fn decoder_close_request(bytes: &[u8], mut check: Check) -> Result<(), String> {
    check()?;
    let mut r = Reader::new(bytes);
    let id = r.u64()?;
    r.finish()?;
    let session = session::require(id)?;
    let mut guard = session.lock_state()?;
    if guard.decoder.take().is_some() {
        guard.decoder_invalidated = false;
        return Ok(());
    }
    if guard.decoder_invalidated {
        guard.decoder_invalidated = false;
        return Ok(());
    }
    Err("decoder_close: no decoder is open on this model".to_string())
}

#[cfg(test)]
mod generate_argmax_tests {
    use super::{argmax, generate_argmax};

    #[test]
    fn without_the_probe_matches_argmax_and_the_probe_either_matches_or_refuses() {
        let logits: Vec<f32> = (0..32).map(|i| i as f32 * 0.25).collect();
        let plain = argmax(&logits).unwrap();
        assert_eq!(generate_argmax(&logits, false).unwrap(), plain);
        match generate_argmax(&logits, true) {
            Ok(token) => assert_eq!(token, plain),
            Err(err) => assert!(
                err.contains("critical memory pressure"),
                "probe arm failed for another reason: {err}"
            ),
        }
    }
}
