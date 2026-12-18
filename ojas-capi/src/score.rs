//! Typed scoring (`OP_SCORE`) and shared logit/log-prob/pooled extraction for
//! both `OP_SCORE` and `OP_DECODER_STEP` scoring modes.
//!
//! All device math runs through the session's [`ojas_core::Backend`] so CPU
//! `Numerics::Exact` stays bit-exact and GPU backends never fall back to CPU.

use ojas_core::{Backend, OjasError, Tensor};

use crate::gate::Check;
use crate::lora::forward_logits_eval;
use crate::model::{on_model, Model};
use crate::session;
use crate::wire::{field, required, tag, Fields, Kind, Reader};

/// Score mode: return selected or full logits (`[rows, cols]`).
pub const SCORE_LOGITS: u32 = 0;
/// Score mode: return token log-probabilities (`log_softmax(logits)`).
pub const SCORE_LOG_PROBS: u32 = 1;
/// Score mode: return pooled scores across the sequence dimension.
pub const SCORE_POOLED: u32 = 2;

/// Pooling mode: select the last sequence position.
pub const POOL_LAST: u32 = 0;
/// Pooling mode: arithmetic mean across the sequence dimension.
pub const POOL_MEAN: u32 = 1;
/// Pooling mode: sum across the sequence dimension.
pub const POOL_SUM: u32 = 2;

/// Validate token IDs are within `0..vocab`.
pub(crate) fn validate_token_ids(
    op: &'static str,
    ids: &[u32],
    vocab: usize,
) -> Result<(), OjasError> {
    for &tok in ids {
        if !usize::try_from(tok).is_ok_and(|t| t < vocab) {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("token id {tok} >= vocab {vocab}"),
            });
        }
    }
    Ok(())
}

/// Validate and build an optional 4D additive attention mask `[mb, mh, mtq, mtk]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_attn_mask(
    op: &'static str,
    mask: Option<&[f32]>,
    shape: Option<&[u32]>,
    batch: usize,
    n_head: usize,
    tq: usize,
    tk: usize,
    budget: &ojas_core::Budget,
) -> Result<Option<Tensor>, OjasError> {
    match (mask, shape) {
        (None, None) => Ok(None),
        (Some(_), None) | (None, Some(_)) => Err(OjasError::Shape {
            op,
            detail: "attn_mask and mask_shape must be provided together".into(),
        }),
        (Some(values), Some(dims)) => {
            if dims.len() != 4 {
                return Err(OjasError::Shape {
                    op,
                    detail: format!("mask_shape must have 4 dimensions, got {}", dims.len()),
                });
            }
            let mb = dims[0] as usize;
            let mh = dims[1] as usize;
            let mtq = dims[2] as usize;
            let mtk = dims[3] as usize;
            if (mb != 1 && mb != batch) || (mh != 1 && mh != n_head) || mtq != tq || mtk != tk {
                return Err(OjasError::Shape {
                    op,
                    detail: format!(
                        "mask_shape [{mb}, {mh}, {mtq}, {mtk}] incompatible with batch={batch}, n_head={n_head}, tq={tq}, tk={tk}"
                    ),
                });
            }
            let expected = mb
                .checked_mul(mh)
                .and_then(|v| v.checked_mul(mtq))
                .and_then(|v| v.checked_mul(mtk))
                .ok_or_else(|| OjasError::Shape {
                    op,
                    detail: "mask_shape overflows".into(),
                })?;
            if values.len() != expected {
                return Err(OjasError::Shape {
                    op,
                    detail: format!(
                        "attn_mask length {} != product of mask_shape {expected}",
                        values.len()
                    ),
                });
            }
            if values.iter().any(|v| !v.is_finite()) {
                return Err(OjasError::NonFinite { op });
            }
            Ok(Some(Tensor::from_f32(values, &[mb, mh, mtq, mtk], budget)?))
        }
    }
}

/// Extract typed scores (`logits`, `log_probs`, or `pooled`) from `[batch, seq, vocab]` logits.
///
/// Returns `(rows, cols, values)` where `values.len() == rows * cols`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn extract_scores<B: Backend>(
    backend: &B,
    logits: &Tensor,
    mode: u32,
    batch: usize,
    seq: usize,
    vocab: usize,
    candidates: Option<&[u32]>,
    targets: Option<&[u32]>,
    pool_mode: u32,
) -> Result<(u32, u32, Vec<f32>), OjasError> {
    if let Some(cands) = candidates {
        if cands.is_empty() {
            return Err(OjasError::Shape {
                op: "score",
                detail: "candidate_tokens must not be empty".into(),
            });
        }
        validate_token_ids("score", cands, vocab)?;
    }
    if let Some(targs) = targets {
        let expected = batch.checked_mul(seq).ok_or_else(|| OjasError::Shape {
            op: "score",
            detail: "batch * seq overflows".into(),
        })?;
        if targs.len() != expected {
            return Err(OjasError::Shape {
                op: "score",
                detail: format!("targets length {} != batch*seq {expected}", targs.len()),
            });
        }
        validate_token_ids("score", targs, vocab)?;
    }
    if mode == SCORE_POOLED && pool_mode > POOL_SUM {
        return Err(OjasError::OutOfRange {
            op: "score",
            detail: format!("unknown pool_mode {pool_mode}"),
        });
    }

    let need_log_softmax = mode == SCORE_LOG_PROBS || (mode == SCORE_POOLED && targets.is_some());
    let source_dev = if need_log_softmax {
        backend.log_softmax_forward(logits)?
    } else {
        logits.clone()
    };
    let source_host = match source_dev.device() {
        Some(_) => backend.download(&source_dev)?,
        None => source_dev,
    };
    let data = source_host.to_f32_vec()?;
    let n_pos = batch * seq;
    if data.len() != n_pos * vocab {
        return Err(OjasError::Shape {
            op: "score",
            detail: format!("logits length {} != {}", data.len(), n_pos * vocab),
        });
    }
    if data.iter().any(|v| !v.is_finite()) {
        return Err(OjasError::NonFinite { op: "score" });
    }

    match mode {
        SCORE_LOGITS | SCORE_LOG_PROBS => {
            if mode == SCORE_LOG_PROBS {
                if let Some(targs) = targets {
                    let mut out = Vec::with_capacity(n_pos);
                    for (pos, &tok) in targs.iter().enumerate() {
                        out.push(data[pos * vocab + tok as usize]);
                    }
                    return Ok((n_pos as u32, 1, out));
                }
            }
            if let Some(cands) = candidates {
                let cols = cands.len();
                let mut out = Vec::with_capacity(n_pos * cols);
                for pos in 0..n_pos {
                    let row = &data[pos * vocab..(pos + 1) * vocab];
                    for &tok in cands {
                        out.push(row[tok as usize]);
                    }
                }
                Ok((n_pos as u32, cols as u32, out))
            } else {
                Ok((n_pos as u32, vocab as u32, data))
            }
        }
        SCORE_POOLED => {
            // Determine per-position vector width and extract per-position values.
            let (cols, per_pos): (usize, Vec<f32>) = if let Some(targs) = targets {
                let mut v = Vec::with_capacity(n_pos);
                for (pos, &tok) in targs.iter().enumerate() {
                    v.push(data[pos * vocab + tok as usize]);
                }
                (1, v)
            } else if let Some(cands) = candidates {
                let c = cands.len();
                let mut v = Vec::with_capacity(n_pos * c);
                for pos in 0..n_pos {
                    let row = &data[pos * vocab..(pos + 1) * vocab];
                    for &tok in cands {
                        v.push(row[tok as usize]);
                    }
                }
                (c, v)
            } else {
                (vocab, data)
            };

            let mut out = vec![0.0f32; batch * cols];
            for b in 0..batch {
                let dst = &mut out[b * cols..(b + 1) * cols];
                match pool_mode {
                    POOL_LAST => {
                        let last_pos = b * seq + (seq - 1);
                        dst.copy_from_slice(&per_pos[last_pos * cols..(last_pos + 1) * cols]);
                    }
                    POOL_MEAN | POOL_SUM => {
                        for t in 0..seq {
                            let pos = b * seq + t;
                            let src = &per_pos[pos * cols..(pos + 1) * cols];
                            for c in 0..cols {
                                dst[c] += src[c];
                            }
                        }
                        if pool_mode == POOL_MEAN {
                            let denom = seq as f32;
                            for v in dst.iter_mut() {
                                *v /= denom;
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            }
            if out.iter().any(|v| !v.is_finite()) {
                return Err(OjasError::NonFinite { op: "score" });
            }
            Ok((batch as u32, cols as u32, out))
        }
        other => Err(OjasError::OutOfRange {
            op: "score",
            detail: format!("unknown score mode {other}"),
        }),
    }
}

/// Encode `OP_SCORE` reply: `count: u32, rows: u32, cols: u32, values: [f32; count]`.
fn encode_score_output(rows: u32, cols: u32, values: &[f32]) -> Result<Vec<u8>, String> {
    let count =
        u32::try_from(values.len()).map_err(|_| "score: output length exceeds u32".to_string())?;
    let mut out = Vec::with_capacity(12 + values.len() * 4);
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&rows.to_le_bytes());
    out.extend_from_slice(&cols.to_le_bytes());
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

/// `OP_SCORE`: `id: u64, mode: u32`, then `{prompt, batch?, candidate_tokens?,
/// targets?, attn_mask?, mask_shape?, pool_mode?}`.
///
/// Returns `count: u32, rows: u32, cols: u32, values: [f32; count]`.
pub fn score_request(bytes: &[u8], mut check: Check) -> Result<Vec<u8>, String> {
    check()?;
    let mut r = Reader::new(bytes);
    let id = r.u64()?;
    let mode = r.u32()?;
    if mode > SCORE_POOLED {
        return Err(format!("score: shape: unknown mode {mode}"));
    }
    let f = Fields::read(
        &mut r,
        &[
            field(tag::PROMPT, Kind::U32s),
            field(tag::BATCH, Kind::U32),
            field(tag::CANDIDATE_TOKENS, Kind::U32s),
            field(tag::TARGETS, Kind::U32s),
            field(tag::ATTN_MASK, Kind::F32s),
            field(tag::MASK_SHAPE, Kind::U32s),
            field(tag::POOL_MODE, Kind::U32),
        ],
    )?;
    r.finish()?;

    let prompt = required(f.u32s(tag::PROMPT), tag::PROMPT)?;
    let batch = usize::try_from(f.u32(tag::BATCH).unwrap_or(1))
        .map_err(|_| "score: batch exceeds usize".to_string())?;
    if batch == 0 || prompt.is_empty() || !prompt.len().is_multiple_of(batch) {
        return Err(format!(
            "score: shape: prompt length {} is not a positive multiple of batch {batch}",
            prompt.len()
        ));
    }
    let seq = prompt.len() / batch;
    let candidates = f.u32s(tag::CANDIDATE_TOKENS);
    let targets = f.u32s(tag::TARGETS);
    let attn_mask = f.f32s(tag::ATTN_MASK);
    let mask_shape = f.u32s(tag::MASK_SHAPE);
    let pool_mode = f.u32(tag::POOL_MODE).unwrap_or(POOL_MEAN);

    let session = session::require(id)?;
    let mut guard = session.lock_state()?;
    let state = &mut *guard;
    let lora = state.lora.as_ref();
    let armed = state.slot.arm(check);

    let (rows, cols, values) = on_model!(&state.engine, m => {
        let res = m
            .settle_pending(&armed)
            .and_then(|()| {
                score_on(
                    m,
                    lora,
                    mode,
                    &prompt,
                    batch,
                    seq,
                    candidates.as_deref(),
                    targets.as_deref(),
                    attn_mask.as_deref(),
                    mask_shape.as_deref(),
                    pool_mode,
                )
            })
            .map_err(|e| armed.report("score", &e));
        m.finished("score", &armed, res)
    })?;
    encode_score_output(rows, cols, &values)
}

#[allow(clippy::too_many_arguments)]
fn score_on<B: Backend + Clone>(
    m: &Model<B>,
    lora: Option<&crate::lora::LoraState>,
    mode: u32,
    prompt: &[u32],
    batch: usize,
    seq: usize,
    candidates: Option<&[u32]>,
    targets: Option<&[u32]>,
    attn_mask: Option<&[f32]>,
    mask_shape: Option<&[u32]>,
    pool_mode: u32,
) -> Result<(u32, u32, Vec<f32>), OjasError> {
    validate_token_ids("score", prompt, m.spec.vocab)?;
    let budget = m.backend.budget().clone();
    let ids = Tensor::from_u32(prompt, &[batch, seq], &budget)?;
    let bias = build_attn_mask(
        "score",
        attn_mask,
        mask_shape,
        batch,
        m.spec.n_head,
        seq,
        seq,
        &budget,
    )?;
    let base_params = m.params()?;
    let logits = forward_logits_eval(
        m.backend.clone(),
        &m.spec,
        &base_params,
        lora,
        &ids,
        bias.as_ref(),
    )?;
    extract_scores(
        &m.backend,
        &logits,
        mode,
        batch,
        seq,
        m.spec.vocab,
        candidates,
        targets,
        pool_mode,
    )
}
