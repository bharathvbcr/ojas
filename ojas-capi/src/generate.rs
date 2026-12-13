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

use std::ops::ControlFlow;

use gusset::JobContext;
use ojas_core::{Backend, OjasError};
use ojas_infer::{argmax_token, DeviceDecoder, GenerateConfig, SamplingConfig};
use ojas_model::ModelParams;

use crate::gate::Check;
use crate::model::{on_model, Model};
use crate::session;
use crate::wire::{field, required, tag, Fields, Kind, Reader};

pub const GEN_LOGITS: u32 = 1;

pub const DECODER_RESET: u32 = 0;
pub const DECODER_TRUNCATE: u32 = 1;
pub const DECODER_LEN: u32 = 2;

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

fn parse_sample(bytes: &[u8]) -> Result<(u64, GenerateConfig, Vec<u32>), String> {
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
    Ok((id, cfg, prompt))
}

/// SAMPLE: `id: u64`, then `{temperature, top_k?, top_p?, seed,
/// max_new_tokens, stop?, prompt}`. Returns the new ids (a stop token, when
/// emitted, is the last).
pub fn sample_request(bytes: &[u8], mut check: Check) -> Result<Vec<u32>, String> {
    check()?;
    let (id, cfg, prompt) = parse_sample(bytes)?;
    let session = session::require(id)?;
    let mut guard = session.lock_state()?;
    let state = &mut *guard;
    let armed = state.slot.arm(check);
    on_model!(&state.engine, m => {
        let ids = sample_on(m, &prompt, &cfg).map_err(|e| armed.report("sample", &e));
        m.finished("sample", ids)
    })
}

fn sample_on<B: Backend + Clone>(
    m: &Model<B>,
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
    // The decoder forwards the prompt and every emitted token but the last.
    // A request past `max_seq` gets a cache of `max_seq`, and the decoder
    // refuses it as `CapacityExceeded` before any forward.
    let needed = prompt
        .len()
        .saturating_add(cfg.max_new_tokens.saturating_sub(1));
    let capacity = needed.clamp(1, m.spec.max_seq);
    let params = ModelParams::from_flat(&m.spec, m.params()?)?;
    let mut decoder = DeviceDecoder::new(m.backend.clone(), &m.spec, &params, capacity)?;
    decoder.generate(prompt, cfg)
}

/// SAMPLE_STREAM: same payload as SAMPLE, reusing the session's persistent
/// [`DeviceDecoder`] so multi-turn calls keep KV-cache state. Emits each
/// sampled `u32` token (little-endian) via [`JobContext::emit`] as it is
/// produced, stopping cleanly on cancellation.
pub fn sample_stream_request(
    ctx: &JobContext,
    bytes: &[u8],
    mut check: Check,
) -> Result<(), String> {
    check()?;
    let (id, cfg, prompt) = parse_sample(bytes)?;
    let session = session::require(id)?;
    let mut guard = session.lock_state()?;
    let state = &mut *guard;
    let armed = state.slot.arm(check);
    on_model!(&mut state.engine, m => {
        let res = sample_stream_on(ctx, m, &prompt, &cfg, &armed);
        m.finished("sample_stream", res)
    })
}

fn sample_stream_on<B: Backend + Clone>(
    ctx: &JobContext,
    m: &mut Model<B>,
    prompt: &[u32],
    cfg: &GenerateConfig,
    armed: &crate::gate::Armed,
) -> Result<(), String> {
    cfg.sampling
        .validate()
        .map_err(|e| armed.report("sample_stream", &e))?;
    if prompt.is_empty() {
        return Err(armed.report(
            "sample_stream",
            &OjasError::Shape {
                op: "sample_stream",
                detail: "prompt is empty".into(),
            },
        ));
    }
    let decoder = match &mut m.decoder {
        Some(decoder) => decoder,
        None => {
            let params = m
                .params()
                .and_then(|flat| ModelParams::from_flat(&m.spec, flat))
                .map_err(|e| armed.report("sample_stream", &e))?;
            let decoder = DeviceDecoder::new(m.backend.clone(), &m.spec, &params, m.spec.max_seq)
                .map_err(|e| armed.report("sample_stream", &e))?;
            m.decoder.insert(decoder)
        }
    };
    let mut emit_cancel: Option<gusset::CancelReason> = None;
    let res = decoder.generate_stream(prompt, cfg, |token| {
        if let Err(reason) = ctx.emit(&token.to_le_bytes()) {
            emit_cancel = Some(reason);
            return Ok(ControlFlow::Break(()));
        }
        Ok(ControlFlow::Continue(()))
    });
    if let Some(reason) = emit_cancel {
        return Err(format!("cancelled: {reason:?}"));
    }
    res.map_err(|e| armed.report("sample_stream", &e))
}

/// DECODER_CTRL: `id: u64, mode: u32`, plus `len: u64` when `mode == DECODER_TRUNCATE`.
/// Manages the session's persistent [`DeviceDecoder`] KV cache.
pub fn decoder_ctrl_request(bytes: &[u8], mut check: Check) -> Result<Vec<u8>, String> {
    check()?;
    let mut r = Reader::new(bytes);
    let id = r.u64()?;
    let mode = r.u32()?;
    let truncate_len = match mode {
        DECODER_RESET | DECODER_LEN => None,
        DECODER_TRUNCATE => {
            let raw = r.u64()?;
            let len = usize::try_from(raw)
                .map_err(|_| "decoder_ctrl: truncate len exceeds usize".to_string())?;
            Some(len)
        }
        other => return Err(format!("decoder_ctrl: unknown mode {other}")),
    };
    r.finish()?;
    let session = session::require(id)?;
    let mut guard = session.lock_state()?;
    let state = &mut *guard;
    let armed = state.slot.arm(check);
    on_model!(&mut state.engine, m => {
        let out = match mode {
            DECODER_RESET => {
                if let Some(decoder) = m.decoder.as_mut() {
                    decoder.reset();
                }
                Ok(Vec::new())
            }
            DECODER_TRUNCATE => {
                let len = truncate_len.unwrap_or(0);
                match m.decoder.as_mut() {
                    Some(decoder) => decoder
                        .truncate(len)
                        .map(|()| Vec::new())
                        .map_err(|e| armed.report("decoder_ctrl", &e)),
                    None if len == 0 => Ok(Vec::new()),
                    None => Err(armed.report(
                        "decoder_ctrl",
                        &OjasError::OutOfRange {
                            op: "decoder_ctrl",
                            detail: format!("truncate {len} past empty decoder"),
                        },
                    )),
                }
            }
            DECODER_LEN => {
                let len = m.decoder.as_ref().map_or(0usize, DeviceDecoder::len) as u64;
                Ok(len.to_le_bytes().to_vec())
            }
            _ => unreachable!("validated above"),
        };
        m.finished("decoder_ctrl", out)
    })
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
