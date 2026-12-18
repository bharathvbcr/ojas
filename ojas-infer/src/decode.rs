//! The one decode loop, shared by [`crate::CpuGpt`] (host KV cache) and
//! [`crate::DeviceDecoder`] (device KV cache).
//!
//! The prompt is forwarded from the cache's current length. Every emitted
//! token except the last is forwarded, so `N` new tokens need
//! `prompt + N - 1` free positions (`prompt` when `N` is 0). That is checked
//! before any forward: a request that does not fit is
//! [`OjasError::CapacityExceeded`] and the cache is untouched.

use ojas_core::OjasError;

use crate::gpt::argmax_token;
use crate::sample::{
    draw, ranked_candidates, sample_token, sample_token_with_history, GenerateConfig,
    SamplingConfig, SplitMix64,
};

/// Refuse an id outside a vocabulary of `vocab` rows: every id a decoder
/// forwards, from a prompt, a stop list, a caller or a device pick.
pub(crate) fn check_token(op: &'static str, token: u32, vocab: usize) -> Result<(), OjasError> {
    if usize::try_from(token).is_ok_and(|row| row < vocab) {
        Ok(())
    } else {
        Err(OjasError::OutOfRange {
            op,
            detail: format!("token id {token} >= vocab {vocab}"),
        })
    }
}

/// A model plus its KV cache, forwarded from where the cache ends.
pub(crate) trait Forward {
    /// Positions still free in the cache.
    fn room(&self) -> usize;
    /// The error for a request of `needed` positions that do not fit.
    fn refusal(&self, needed: usize) -> OjasError;
    /// Rows of the model's vocabulary.
    fn vocab(&self) -> usize;
    /// Refuse an id outside the vocabulary ([`check_token`]).
    fn check_token(&self, op: &'static str, token: u32) -> Result<(), OjasError> {
        check_token(op, token, self.vocab())
    }
    /// Forward `tokens` from the cache's end; the last position's logits.
    fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, OjasError>;
    /// [`Self::forward`], then [`argmax_token`] of the logits.
    /// [`crate::DeviceDecoder`] overrides it to take the argmax where the
    /// logits are.
    fn forward_greedy(&mut self, tokens: &[u32]) -> Result<u32, OjasError> {
        argmax_token(&self.forward(tokens)?)
    }
    /// [`Self::forward`], then the `k` leaders of the logits as
    /// [`ranked_candidates`] gives them: finite `(id, logit)` pairs ranked by
    /// (logit desc, index asc), the refusals of [`sample_token`].
    /// [`crate::DeviceDecoder`] overrides it to select where the logits are
    /// (`ojas_core::BackendInt::topk_rows`) and read back only the `k` leaders.
    fn forward_top(&mut self, tokens: &[u32], k: usize) -> Result<Vec<(u32, f32)>, OjasError> {
        ranked_candidates(&self.forward(tokens)?, Some(k))
    }
}

/// Sampled continuation of `prompt`: [`sample_token`]'s draw with a
/// [`SplitMix64`] seeded from `cfg.seed`.
pub(crate) fn generate(
    f: &mut impl Forward,
    op: &'static str,
    prompt: &[u32],
    cfg: &GenerateConfig,
) -> Result<Vec<u32>, OjasError> {
    cfg.sampling.validate()?;
    let mut rng = SplitMix64::new(cfg.seed);
    decode(
        f,
        op,
        prompt,
        cfg.max_new_tokens,
        &cfg.stop_tokens,
        Pick::Sample(&cfg.sampling, &mut rng),
    )
}

/// How the decode loop picks the next id.
pub(crate) enum Pick<'a> {
    /// [`Forward::forward_greedy`]: `argmax_token`, which refuses `-inf`.
    Greedy,
    /// [`sample_token`]'s draw. When it needs only the leaders (temperature
    /// 0, or a `top_k`), it reads them through [`Forward::forward_top`];
    /// otherwise the whole logit row.
    Sample(&'a SamplingConfig, &'a mut SplitMix64),
}

impl Pick<'_> {
    fn next(
        &mut self,
        f: &mut impl Forward,
        tokens: &[u32],
        history: &[u32],
    ) -> Result<u32, OjasError> {
        match self {
            Pick::Greedy => f.forward_greedy(tokens),
            Pick::Sample(cfg, rng) => {
                if cfg.has_penalties() && !history.is_empty() {
                    return sample_token_with_history(&f.forward(tokens)?, history, cfg, rng);
                }
                let leaders = if cfg.temperature == 0.0 {
                    Some(1)
                } else {
                    cfg.top_k
                };
                match leaders {
                    Some(k) => draw(&f.forward_top(tokens, k)?, cfg, rng),
                    None => sample_token(&f.forward(tokens)?, cfg, rng),
                }
            }
        }
    }
}

/// Advance one decode step: validate `tokens` against the vocabulary and
/// remaining cache capacity before any forward, then forward `tokens` and pick
/// the next id using `pick`.
pub(crate) fn step(
    f: &mut impl Forward,
    op: &'static str,
    tokens: &[u32],
    mut pick: Pick<'_>,
) -> Result<u32, OjasError> {
    if tokens.is_empty() {
        return Err(OjasError::Shape {
            op,
            detail: "prompt is empty".into(),
        });
    }
    for &id in tokens {
        f.check_token(op, id)?;
    }
    if tokens.len() > f.room() {
        return Err(f.refusal(tokens.len()));
    }
    pick.next(f, tokens, &[])
}

/// Sample one next token after forwarding `tokens`, using `cfg` and `rng`
/// through [`Pick::Sample`]. Validates `cfg`, vocabulary bounds, and cache
/// capacity before any forward so a refused call leaves the cache and `rng`
/// untouched.
pub(crate) fn sample_step(
    f: &mut impl Forward,
    op: &'static str,
    tokens: &[u32],
    cfg: &SamplingConfig,
    rng: &mut SplitMix64,
) -> Result<u32, OjasError> {
    cfg.validate()?;
    step(f, op, tokens, Pick::Sample(cfg, rng))
}

/// The decode loop. `pick` picks each next id. A stop token is emitted and
/// ends the loop.
pub(crate) fn decode(
    f: &mut impl Forward,
    op: &'static str,
    prompt: &[u32],
    new_tokens: usize,
    stop_tokens: &[u32],
    mut pick: Pick<'_>,
) -> Result<Vec<u32>, OjasError> {
    if prompt.is_empty() {
        return Err(OjasError::Shape {
            op,
            detail: "prompt is empty".into(),
        });
    }
    for &id in prompt.iter().chain(stop_tokens) {
        f.check_token(op, id)?;
    }
    let needed = prompt
        .len()
        .checked_add(new_tokens.saturating_sub(1))
        .ok_or_else(|| OjasError::OutOfRange {
            op,
            detail: "prompt plus new tokens overflows".into(),
        })?;
    if needed > f.room() {
        return Err(f.refusal(needed));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(new_tokens)
        .map_err(|_| OjasError::OutOfRange {
            op,
            detail: format!("cannot allocate {new_tokens} output ids"),
        })?;
    if new_tokens == 0 {
        // Forwarded for its cache contract: the prompt is appended.
        f.forward(prompt)?;
        return Ok(out);
    }
    let mut history = Vec::with_capacity(prompt.len() + new_tokens);
    history.extend_from_slice(prompt);
    let mut next = pick.next(f, prompt, &history)?;
    loop {
        out.push(next);
        history.push(next);
        if out.len() == new_tokens || stop_tokens.contains(&next) {
            break;
        }
        next = pick.next(f, &[next], &history)?;
    }
    Ok(out)
}

/// Validate a batched token input: `tokens.len() == batch_size`, non-empty,
/// equal length `T >= 1` across all sequences, and every id `< vocab`.
/// Returns `T`.
pub(crate) fn check_batch_tokens(
    op: &'static str,
    tokens: &[&[u32]],
    batch_size: usize,
    vocab: usize,
) -> Result<usize, OjasError> {
    if tokens.len() != batch_size {
        return Err(OjasError::Shape {
            op,
            detail: format!(
                "batch has {} sequences, cache expects {batch_size}",
                tokens.len()
            ),
        });
    }
    let len = tokens.first().map_or(0, |s| s.len());
    if len == 0 {
        return Err(OjasError::Shape {
            op,
            detail: "no tokens".into(),
        });
    }
    for (b, seq) in tokens.iter().enumerate() {
        if seq.len() != len {
            return Err(OjasError::Shape {
                op,
                detail: format!(
                    "sequence {b} has length {}, expected {len} to match sequence 0",
                    seq.len()
                ),
            });
        }
        for &id in *seq {
            check_token(op, id, vocab)?;
        }
    }
    Ok(len)
}

/// A batched model plus its static KV cache (`B >= 1`).
pub(crate) trait ForwardBatch {
    fn batch_size(&self) -> usize;
    fn room(&self) -> usize;
    fn refusal(&self, needed: usize) -> OjasError;
    fn vocab(&self) -> usize;
    fn finished(&self) -> &[bool];
    fn reset_finished(&mut self);
    fn mark_finished(&mut self, index: usize);
    fn forward_batch(&mut self, tokens: &[&[u32]]) -> Result<Vec<Vec<f32>>, OjasError>;
    fn forward_greedy_batch(&mut self, tokens: &[&[u32]]) -> Result<Vec<u32>, OjasError> {
        let rows = self.forward_batch(tokens)?;
        rows.iter().map(|r| argmax_token(r)).collect()
    }
}

/// Batched greedy decoding for `B` equal-length prompts.
pub(crate) fn greedy_decode_batch(
    f: &mut impl ForwardBatch,
    op: &'static str,
    prompts: &[&[u32]],
    new_tokens: usize,
) -> Result<Vec<Vec<u32>>, OjasError> {
    decode_batch(f, op, prompts, new_tokens, &[], None, 0)
}

/// Batched sampled generation for `B` equal-length prompts, tracking
/// per-sequence finish masks and per-sequence history for sampling penalties.
pub(crate) fn generate_batch(
    f: &mut impl ForwardBatch,
    op: &'static str,
    prompts: &[&[u32]],
    cfg: &GenerateConfig,
) -> Result<Vec<Vec<u32>>, OjasError> {
    cfg.sampling.validate()?;
    decode_batch(
        f,
        op,
        prompts,
        cfg.max_new_tokens,
        &cfg.stop_tokens,
        Some(&cfg.sampling),
        cfg.seed,
    )
}

fn decode_batch(
    f: &mut impl ForwardBatch,
    op: &'static str,
    prompts: &[&[u32]],
    new_tokens: usize,
    stop_tokens: &[u32],
    sampling: Option<&SamplingConfig>,
    seed: u64,
) -> Result<Vec<Vec<u32>>, OjasError> {
    let batch = f.batch_size();
    let prompt_len = check_batch_tokens(op, prompts, batch, f.vocab())?;
    for &id in stop_tokens {
        check_token(op, id, f.vocab())?;
    }
    let needed = prompt_len
        .checked_add(new_tokens.saturating_sub(1))
        .ok_or_else(|| OjasError::OutOfRange {
            op,
            detail: "prompt plus new tokens overflows".into(),
        })?;
    if needed > f.room() {
        return Err(f.refusal(needed));
    }
    let mut out = Vec::with_capacity(batch);
    for _ in 0..batch {
        let mut seq = Vec::new();
        seq.try_reserve_exact(new_tokens)
            .map_err(|_| OjasError::OutOfRange {
                op,
                detail: format!("cannot allocate {new_tokens} output ids"),
            })?;
        out.push(seq);
    }
    f.reset_finished();
    if new_tokens == 0 {
        f.forward_batch(prompts)?;
        return Ok(out);
    }

    let mut rngs: Vec<SplitMix64> = (0..batch)
        .map(|b| SplitMix64::new(seed.wrapping_add(b as u64)))
        .collect();
    let mut histories: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| {
            let mut h = Vec::with_capacity(p.len() + new_tokens);
            h.extend_from_slice(p);
            h
        })
        .collect();

    let mut last_ids = match sampling {
        None => f.forward_greedy_batch(prompts)?,
        Some(cfg) => {
            let rows = f.forward_batch(prompts)?;
            let mut ids = Vec::with_capacity(batch);
            for b in 0..batch {
                ids.push(sample_token_with_history(
                    &rows[b],
                    &histories[b],
                    cfg,
                    &mut rngs[b],
                )?);
            }
            ids
        }
    };

    for step in 0..new_tokens {
        for b in 0..batch {
            if !f.finished()[b] {
                let id = last_ids[b];
                out[b].push(id);
                histories[b].push(id);
                if stop_tokens.contains(&id) {
                    f.mark_finished(b);
                }
            }
        }
        if step + 1 == new_tokens || f.finished().iter().all(|&done| done) {
            break;
        }
        let step_buf: Vec<[u32; 1]> = last_ids.iter().map(|&id| [id]).collect();
        let step_slices: Vec<&[u32]> = step_buf.iter().map(|s| s.as_slice()).collect();
        match sampling {
            None => {
                let next = f.forward_greedy_batch(&step_slices)?;
                for b in 0..batch {
                    if !f.finished()[b] {
                        last_ids[b] = next[b];
                    }
                }
            }
            Some(cfg) => {
                let rows = f.forward_batch(&step_slices)?;
                for b in 0..batch {
                    if !f.finished()[b] {
                        last_ids[b] =
                            sample_token_with_history(&rows[b], &histories[b], cfg, &mut rngs[b])?;
                    }
                }
            }
        }
    }
    Ok(out)
}
