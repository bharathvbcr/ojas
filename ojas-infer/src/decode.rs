//! The one decode loop, shared by [`crate::CpuGpt`] (host KV cache) and
//! [`crate::DeviceDecoder`] (device KV cache).
//!
//! The prompt is forwarded from the cache's current length. Every emitted
//! token except the last is forwarded, so `N` new tokens need
//! `prompt + N - 1` free positions (`prompt` when `N` is 0). That is checked
//! before any forward: a request that does not fit is
//! [`OjasError::CapacityExceeded`] and the cache is untouched.

use std::ops::ControlFlow;

use ojas_core::OjasError;

use crate::gpt::argmax_token;
use crate::sample::{
    draw, ranked_candidates, sample_token, GenerateConfig, SamplingConfig, SplitMix64,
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
/// [`SplitMix64`] seeded from `cfg.seed`, collecting emitted tokens into a
/// `Vec<u32>`.
pub(crate) fn generate(
    f: &mut impl Forward,
    op: &'static str,
    prompt: &[u32],
    cfg: &GenerateConfig,
) -> Result<Vec<u32>, OjasError> {
    cfg.sampling.validate()?;
    let mut rng = SplitMix64::new(cfg.seed);
    decode_vec(
        f,
        op,
        prompt,
        cfg.max_new_tokens,
        &cfg.stop_tokens,
        Pick::Sample(&cfg.sampling, &mut rng),
    )
}

/// Streaming sampled continuation of `prompt`: invokes `on_token` as each
/// token is sampled without buffering all ids first.
pub(crate) fn generate_stream(
    f: &mut impl Forward,
    op: &'static str,
    prompt: &[u32],
    cfg: &GenerateConfig,
    on_token: impl FnMut(u32) -> Result<ControlFlow<()>, OjasError>,
) -> Result<(), OjasError> {
    cfg.sampling.validate()?;
    let mut rng = SplitMix64::new(cfg.seed);
    decode(
        f,
        op,
        prompt,
        cfg.max_new_tokens,
        &cfg.stop_tokens,
        Pick::Sample(&cfg.sampling, &mut rng),
        on_token,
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
    fn next(&mut self, f: &mut impl Forward, tokens: &[u32]) -> Result<u32, OjasError> {
        match self {
            Pick::Greedy => f.forward_greedy(tokens),
            Pick::Sample(cfg, rng) => {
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

/// Collects tokens emitted by [`decode`] into a pre-reserved `Vec<u32>`.
pub(crate) fn decode_vec(
    f: &mut impl Forward,
    op: &'static str,
    prompt: &[u32],
    new_tokens: usize,
    stop_tokens: &[u32],
    pick: Pick<'_>,
) -> Result<Vec<u32>, OjasError> {
    let mut out = Vec::new();
    // Validate capacity/args inside `decode` first if `new_tokens` is huge?
    // Preserve exact check order: prompt/vocab/room before allocation, or
    // allocate on first token / after checks. We validate room via a small
    // guard only when reserving, so check room first if needed.
    let needed = prompt
        .len()
        .checked_add(new_tokens.saturating_sub(1))
        .ok_or_else(|| OjasError::OutOfRange {
            op,
            detail: "prompt plus new tokens overflows".into(),
        })?;
    if !prompt.is_empty() && needed <= f.room() {
        out.try_reserve_exact(new_tokens)
            .map_err(|_| OjasError::OutOfRange {
                op,
                detail: format!("cannot allocate {new_tokens} output ids"),
            })?;
    }
    decode(f, op, prompt, new_tokens, stop_tokens, pick, |tok| {
        out.push(tok);
        Ok(ControlFlow::Continue(()))
    })?;
    Ok(out)
}

/// The decode loop. `pick` picks each next id and hands it immediately to
/// `on_token`. A stop token is emitted and ends the loop. Returning
/// [`ControlFlow::Break`] or an error from `on_token` stops the loop before
/// forwarding the emitted token.
pub(crate) fn decode(
    f: &mut impl Forward,
    op: &'static str,
    prompt: &[u32],
    new_tokens: usize,
    stop_tokens: &[u32],
    mut pick: Pick<'_>,
    mut on_token: impl FnMut(u32) -> Result<ControlFlow<()>, OjasError>,
) -> Result<(), OjasError> {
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
    if new_tokens == 0 {
        // Forwarded for its cache contract: the prompt is appended.
        f.forward(prompt)?;
        return Ok(());
    }
    let mut emitted = 0usize;
    let mut next = pick.next(f, prompt)?;
    loop {
        emitted += 1;
        let flow = on_token(next)?;
        if flow.is_break() || emitted == new_tokens || stop_tokens.contains(&next) {
            break;
        }
        next = pick.next(f, &[next])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct StubForward {
        vocab: usize,
        room: usize,
        forwards: usize,
        seq: Vec<u32>,
    }

    impl Forward for StubForward {
        fn room(&self) -> usize {
            self.room
        }
        fn refusal(&self, needed: usize) -> OjasError {
            OjasError::CapacityExceeded {
                requested: needed as u64,
                cap: self.room as u64,
                live: 0,
            }
        }
        fn vocab(&self) -> usize {
            self.vocab
        }
        fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, OjasError> {
            let pick = self.seq[self.forwards % self.seq.len()];
            self.forwards += 1;
            self.room = self.room.saturating_sub(tokens.len());
            let mut logits = vec![-10.0f32; self.vocab];
            logits[pick as usize] = 10.0;
            Ok(logits)
        }
    }

    #[test]
    fn decode_invokes_sink_per_step_and_stops_on_break() {
        let mut f = StubForward {
            vocab: 16,
            room: 32,
            forwards: 0,
            seq: vec![1, 2, 3, 4, 5],
        };
        let mut seen = Vec::new();
        decode(&mut f, "test", &[0], 5, &[], Pick::Greedy, |tok| {
            seen.push(tok);
            if seen.len() == 2 {
                Ok(ControlFlow::Break(()))
            } else {
                Ok(ControlFlow::Continue(()))
            }
        })
        .expect("decode");
        assert_eq!(seen, vec![1, 2]);
        // Only 2 forwards ran (prompt -> 1, [1] -> 2); token 2 was never forwarded.
        assert_eq!(f.forwards, 2);
    }

    #[test]
    fn decode_propagates_sink_error_immediately() {
        let mut f = StubForward {
            vocab: 16,
            room: 32,
            forwards: 0,
            seq: vec![7, 8, 9],
        };
        let err = decode(&mut f, "test", &[0], 5, &[], Pick::Greedy, |_| {
            Err(OjasError::Shape {
                op: "sink",
                detail: "cancelled".into(),
            })
        })
        .unwrap_err();
        assert!(matches!(err, OjasError::Shape { op: "sink", .. }));
        assert_eq!(f.forwards, 1);
    }

    #[test]
    fn generate_and_generate_stream_match() {
        let cfg = GenerateConfig {
            max_new_tokens: 4,
            sampling: SamplingConfig::greedy(),
            seed: 42,
            stop_tokens: vec![],
        };
        let mut f1 = StubForward {
            vocab: 16,
            room: 32,
            forwards: 0,
            seq: vec![3, 1, 4, 1, 5],
        };
        let mut f2 = StubForward {
            vocab: 16,
            room: 32,
            forwards: 0,
            seq: vec![3, 1, 4, 1, 5],
        };
        let collected = generate(&mut f1, "test", &[0], &cfg).expect("generate");
        let mut streamed = Vec::new();
        generate_stream(&mut f2, "test", &[0], &cfg, |tok| {
            streamed.push(tok);
            Ok(ControlFlow::Continue(()))
        })
        .expect("generate_stream");
        assert_eq!(collected, streamed);
        assert_eq!(collected, vec![3, 1, 4, 1]);
    }
}
