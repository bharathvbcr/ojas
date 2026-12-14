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

use ojas_core::{Backend, KvPageDType, OjasError};
use ojas_infer::{
    argmax_token, BatchScheduler, BatchSchedulerConfig, CancelReason, GenerateConfig, PoolStats,
    RequestId, SamplingConfig, SequenceRequest, StepEvent,
};
use ojas_model::ModelParams;

use crate::gate::Check;
use crate::model::{on_model, Model};
use crate::session;
use crate::wire::{field, required, tag, Fields, Kind, Reader};

pub const GEN_LOGITS: u32 = 1;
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

    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    pub fn pool_stats(&self) -> Result<PoolStats, String> {
        if self.poisoned {
            return Err(crate::kinded(
                crate::ErrorKind::Poisoned,
                "batch_session: handle is poisoned",
            ));
        }
        Ok(self.scheduler.pool_stats())
    }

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
            self.scheduler.submit(SequenceRequest {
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
        },
        seed: required(f.u64(tag::SEED), tag::SEED)?,
        max_new_tokens: to_usize(required(f.u32(tag::MAX_NEW), tag::MAX_NEW)?)?,
        stop_tokens: f.u32s(tag::STOP).unwrap_or_default(),
    };
    let prompt = required(f.u32s(tag::PROMPT), tag::PROMPT)?;
    let session = session::require(id)?;
    let mut guard = session.lock_state()?;
    let state = &mut *guard;
    // Initialize the session's pooled KV scheduler outside the per-request
    // decode cancel gate so repeated calls have deterministic poll counts.
    let init_res = on_model!(&mut state.engine, m => {
        ensure_sample_pool(m).map_err(|e| crate::ojas_error("sample", &e))
    });
    if let Err(err) = init_res {
        return on_model!(&mut state.engine, m => m.finished("sample", Err(err)));
    }
    let armed = state.slot.arm(check);
    on_model!(&mut state.engine, m => {
        let ids = sample_on(m, &prompt, &cfg).map_err(|e| armed.report("sample", &e));
        m.finished("sample", ids)
    })
}

fn ensure_sample_pool<B: Backend + Clone>(m: &mut Model<B>) -> Result<(), OjasError> {
    let current_step = m.trainer().map(ojas_model::Trainer::step_count);
    let need_init = m.sample_pool.is_none() || m.sample_pool_step != current_step;
    if need_init {
        m.sample_pool = None;
        let params = ModelParams::from_flat(&m.spec, m.params()?)?;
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
        });
    }
    ensure_sample_pool(m)?;

    let pool = m.sample_pool.as_mut().expect("sample_pool initialized");
    let req_id = pool.submit(SequenceRequest {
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
