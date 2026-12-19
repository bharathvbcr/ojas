//! Whisper cross-attention word-level timestamp alignment (DTW) and subtitle /
//! HyperFrames output formatters (zero external dependencies).
//!
//! Includes:
//! - Official OpenAI Whisper / HuggingFace `alignment_heads` lookup tables for
//!   `tiny`, `tiny.en`, `base`, `base.en`, `small`, `small.en`, `medium`, `medium.en`,
//!   `large-v1`, `large-v2`, `large-v3`, `large-v3-turbo` (+ `generation_config.json`
//!   reader and deterministic last-half-layers fallback)
//! - CPU reference [`normalize_median_mean`] matching GPU `whisper_align_zscore_median_mean_f32`
//! - Exact monotonic Dynamic Time Warping ([`dtw`])
//! - Word-level timestamp extraction ([`align_words`]) with punctuation merging and
//!   median-duration anomaly clamping matching OpenAI Whisper / `faster-whisper`
//! - HyperFrames `caption-skin.html` renderer, HyperFrames `GROUPS` JSON, SRT, VTT,
//!   and Whisper JSON formatters.

use std::fmt::Write as _;

use crate::io::json::{self, JsonLimits, JsonNumber, JsonValue};

/// Default 1D median filter width applied to cross-attention weights before DTW.
pub const DEFAULT_MEDFILT_WIDTH: usize = 7;

const TINY_EN_HEADS: &[(usize, usize)] = &[(1, 0), (2, 0), (2, 5), (3, 0), (3, 1), (3, 2), (3, 3), (3, 4)];
const TINY_HEADS: &[(usize, usize)] = &[(2, 2), (3, 0), (3, 2), (3, 3), (3, 4), (3, 5)];
const BASE_EN_HEADS: &[(usize, usize)] = &[(3, 3), (4, 7), (5, 1), (5, 5), (5, 7)];
const BASE_HEADS: &[(usize, usize)] = &[(3, 1), (4, 2), (4, 3), (4, 7), (5, 1), (5, 2), (5, 4), (5, 6)];
const SMALL_EN_HEADS: &[(usize, usize)] = &[
    (6, 6),
    (7, 0),
    (7, 3),
    (7, 8),
    (8, 2),
    (8, 5),
    (8, 7),
    (9, 0),
    (9, 4),
    (9, 8),
    (9, 10),
    (10, 0),
    (10, 1),
    (10, 2),
    (10, 3),
    (10, 6),
    (10, 11),
    (11, 2),
    (11, 4),
];
const SMALL_HEADS: &[(usize, usize)] = &[
    (5, 3),
    (5, 9),
    (8, 0),
    (8, 4),
    (8, 7),
    (8, 8),
    (9, 0),
    (9, 7),
    (9, 9),
    (10, 5),
];
const MEDIUM_EN_HEADS: &[(usize, usize)] = &[
    (11, 4),
    (14, 1),
    (14, 12),
    (14, 14),
    (15, 4),
    (16, 0),
    (16, 4),
    (16, 9),
    (17, 12),
    (17, 14),
    (18, 7),
    (18, 10),
    (18, 15),
    (20, 0),
    (20, 3),
    (20, 9),
    (20, 14),
    (21, 12),
];
const MEDIUM_HEADS: &[(usize, usize)] = &[(13, 15), (15, 4), (15, 15), (16, 1), (20, 0), (23, 4)];
const LARGE_V1_HEADS: &[(usize, usize)] = &[
    (9, 19),
    (11, 2),
    (11, 4),
    (11, 17),
    (22, 7),
    (22, 11),
    (22, 17),
    (23, 2),
    (23, 15),
];
const LARGE_V2_HEADS: &[(usize, usize)] = &[
    (10, 12),
    (13, 17),
    (16, 11),
    (16, 12),
    (16, 13),
    (17, 15),
    (17, 16),
    (18, 4),
    (18, 11),
    (18, 19),
    (19, 11),
    (21, 2),
    (21, 3),
    (22, 3),
    (22, 9),
    (22, 12),
    (23, 5),
    (23, 7),
    (23, 13),
    (25, 5),
    (26, 1),
    (26, 12),
    (27, 15),
];
const LARGE_V3_HEADS: &[(usize, usize)] = &[
    (7, 0),
    (10, 17),
    (12, 18),
    (13, 12),
    (16, 1),
    (17, 14),
    (19, 11),
    (21, 4),
    (24, 1),
    (25, 6),
];
const LARGE_V3_TURBO_HEADS: &[(usize, usize)] = &[(2, 4), (2, 11), (3, 3), (3, 6), (3, 11), (3, 14)];

/// Look up the official OpenAI Whisper / HuggingFace `(decoder_layer, head)` alignment
/// heads for a named Whisper checkpoint (e.g. `"tiny"`, `"openai/whisper-large-v3-turbo"`).
pub fn builtin_alignment_heads(model_name: &str) -> Option<Vec<(usize, usize)>> {
    let tail = model_name.rsplit('/').next().unwrap_or(model_name).trim();
    let lower = tail.to_ascii_lowercase();
    let norm = lower
        .strip_prefix("faster-whisper-")
        .or_else(|| lower.strip_prefix("whisper-"))
        .unwrap_or(&lower);
    let slice = match norm {
        "tiny.en" => TINY_EN_HEADS,
        "tiny" => TINY_HEADS,
        "base.en" => BASE_EN_HEADS,
        "base" => BASE_HEADS,
        "small.en" => SMALL_EN_HEADS,
        "small" => SMALL_HEADS,
        "medium.en" => MEDIUM_EN_HEADS,
        "medium" => MEDIUM_HEADS,
        "large-v1" => LARGE_V1_HEADS,
        "large-v2" => LARGE_V2_HEADS,
        "large-v3" | "large" => LARGE_V3_HEADS,
        "large-v3-turbo" | "turbo" => LARGE_V3_TURBO_HEADS,
        _ => return None,
    };
    Some(slice.to_vec())
}

/// Infer alignment heads from model architecture dimensions, falling back deterministically
/// to all attention heads in the last half of decoder layers (`(decoder_layers / 2)..decoder_layers`).
pub fn alignment_heads_for_dims(
    decoder_layers: usize,
    decoder_heads: usize,
    d_model: usize,
    vocab_size: usize,
) -> Vec<(usize, usize)> {
    let known: Option<&[(usize, usize)]> = match (decoder_layers, decoder_heads, d_model, vocab_size) {
        (4, 6, 384, 51864) => Some(TINY_EN_HEADS),
        (4, 6, 384, 51865 | 51866) => Some(TINY_HEADS),
        (6, 8, 512, 51864) => Some(BASE_EN_HEADS),
        (6, 8, 512, 51865 | 51866) => Some(BASE_HEADS),
        (12, 12, 768, 51864) => Some(SMALL_EN_HEADS),
        (12, 12, 768, 51865 | 51866) => Some(SMALL_HEADS),
        (24, 16, 1024, 51864) => Some(MEDIUM_EN_HEADS),
        (24, 16, 1024, 51865 | 51866) => Some(MEDIUM_HEADS),
        (32, 20, 1280, 51866) => Some(LARGE_V3_HEADS),
        (32, 20, 1280, 51865) => Some(LARGE_V2_HEADS),
        (4, 20, 1280, 51865 | 51866) => Some(LARGE_V3_TURBO_HEADS),
        _ => None,
    };
    if let Some(slice) = known {
        return slice.to_vec();
    }
    let start_layer = decoder_layers / 2;
    let mut fallback = Vec::with_capacity(decoder_layers.saturating_sub(start_layer) * decoder_heads);
    for l in start_layer..decoder_layers {
        for h in 0..decoder_heads {
            fallback.push((l, h));
        }
    }
    fallback
}

/// Parse optional `"alignment_heads": [[layer, head], ...]` from a HuggingFace
/// `generation_config.json` document.
pub fn parse_alignment_heads_json(generation_config_json: &str) -> Result<Option<Vec<(usize, usize)>>, String> {
    let limits = JsonLimits {
        max_depth: 16,
        ..JsonLimits::DEFAULT
    };
    let root = json::parse_json_with(generation_config_json, &limits)
        .map_err(|e| format!("whisper_align: generation_config.json: {}", e.detail()))?;
    if !matches!(root, JsonValue::Object(_)) {
        return Err("whisper_align: generation_config.json root is not an object".into());
    }
    let Some(val) = root.get("alignment_heads") else {
        return Ok(None);
    };
    match val {
        JsonValue::Null => Ok(None),
        JsonValue::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for (idx, pair) in items.iter().enumerate() {
                let JsonValue::Array(coords) = pair else {
                    return Err(format!("whisper_align: alignment_heads[{idx}] is not an array"));
                };
                match coords.as_slice() {
                    [JsonValue::Number(JsonNumber::U64(l)), JsonValue::Number(JsonNumber::U64(h))] => {
                        let l = usize::try_from(*l)
                            .map_err(|_| format!("whisper_align: alignment_heads[{idx}] layer overflows usize"))?;
                        let h = usize::try_from(*h)
                            .map_err(|_| format!("whisper_align: alignment_heads[{idx}] head overflows usize"))?;
                        out.push((l, h));
                    }
                    _ => {
                        return Err(format!(
                            "whisper_align: alignment_heads[{idx}] must be [layer, head] non-negative integers"
                        ));
                    }
                }
            }
            Ok(Some(out))
        }
        _ => Err("whisper_align: alignment_heads is not an array".into()),
    }
}

/// Resolve and bounds-check alignment heads in priority order:
/// 1. Explicit `alignment_heads` in `generation_config_json` (if present and non-empty)
/// 2. Built-in table for `model_name`
/// 3. Built-in table or last-half-layers fallback for `(decoder_layers, decoder_heads, d_model, vocab_size)`.
pub fn resolve_alignment_heads(
    model_name: Option<&str>,
    generation_config_json: Option<&str>,
    decoder_layers: usize,
    decoder_heads: usize,
    d_model: usize,
    vocab_size: usize,
) -> Result<Vec<(usize, usize)>, String> {
    if decoder_layers == 0 || decoder_heads == 0 {
        return Err(format!(
            "whisper_align: invalid decoder dims (layers={decoder_layers}, heads={decoder_heads})"
        ));
    }

    let heads = if let Some(json_text) = generation_config_json {
        if let Some(parsed) = parse_alignment_heads_json(json_text)? {
            if parsed.is_empty() {
                return Err("whisper_align: generation_config.json alignment_heads is empty".into());
            }
            parsed
        } else if let Some(builtin) = model_name.and_then(builtin_alignment_heads) {
            builtin
        } else {
            alignment_heads_for_dims(decoder_layers, decoder_heads, d_model, vocab_size)
        }
    } else if let Some(builtin) = model_name.and_then(builtin_alignment_heads) {
        builtin
    } else {
        alignment_heads_for_dims(decoder_layers, decoder_heads, d_model, vocab_size)
    };

    if heads.is_empty() {
        return Err("whisper_align: resolved alignment_heads is empty".into());
    }
    for &(l, h) in &heads {
        if l >= decoder_layers || h >= decoder_heads {
            return Err(format!(
                "whisper_align: alignment head ({l}, {h}) out of bounds for ({decoder_layers} layers, {decoder_heads} heads)"
            ));
        }
    }
    Ok(heads)
}

/// CPU reference post-processing for cross-attention alignment weights, matching
/// GPU `whisper_align_zscore_median_mean_f32`:
///
/// 1. For each `(head, tok)` row over `f in 0..n_frames`:
///    - `mean = sum(x) / n_frames`, `var = sum((x - mean)^2) / n_frames` (unbiased=false).
///    - `z[f] = if var > 1e-12 { (x[f] - mean) / sqrt(var) } else { 0.0 }`.
/// 2. Apply a 1D median filter of odd width `medfilt_width` (default 7) with
///    edge-replicated clamping `idx = (f + k - half).clamp(0, n_frames - 1)`.
/// 3. Average across `n_heads` -> row-major `[n_tok, n_frames]`.
pub fn normalize_median_mean(
    weights: &[f32],
    n_heads: usize,
    n_tok: usize,
    n_frames: usize,
    medfilt_width: usize,
) -> Result<Vec<f32>, String> {
    if n_heads == 0 || n_tok == 0 || n_frames == 0 {
        return Err(format!(
            "whisper_align: zero dimension in normalize_median_mean (heads={n_heads}, tok={n_tok}, frames={n_frames})"
        ));
    }
    if medfilt_width == 0 || medfilt_width.is_multiple_of(2) {
        return Err(format!(
            "whisper_align: medfilt_width ({medfilt_width}) must be a positive odd integer"
        ));
    }
    let expected = n_heads
        .checked_mul(n_tok)
        .and_then(|v| v.checked_mul(n_frames))
        .ok_or_else(|| "whisper_align: weights size overflow".to_string())?;
    if weights.len() != expected {
        return Err(format!(
            "whisper_align: weights length {} does not match [{n_heads}, {n_tok}, {n_frames}] ({expected})",
            weights.len()
        ));
    }
    for (i, &w) in weights.iter().enumerate() {
        if !w.is_finite() {
            return Err(format!("whisper_align: non-finite weight {w} at index {i}"));
        }
    }

    let out_len = n_tok * n_frames;
    let mut acc = vec![0.0_f64; out_len];
    let mut z_row = vec![0.0_f32; n_frames];
    let mut win = vec![0.0_f32; medfilt_width];
    let half = (medfilt_width / 2) as isize;
    let max_frame = (n_frames - 1) as isize;
    let inv_frames = 1.0_f64 / (n_frames as f64);

    for h in 0..n_heads {
        for t in 0..n_tok {
            let row_offset = (h * n_tok + t) * n_frames;
            let row = &weights[row_offset..row_offset + n_frames];

            let mut sum = 0.0_f64;
            for &v in row {
                sum += f64::from(v);
            }
            let mean = sum * inv_frames;

            let mut var_sum = 0.0_f64;
            for &v in row {
                let d = f64::from(v) - mean;
                var_sum += d * d;
            }
            let var = var_sum * inv_frames;

            if var > 1e-12 {
                let inv_std = 1.0_f64 / var.sqrt();
                for (dst, &v) in z_row.iter_mut().zip(row.iter()) {
                    *dst = ((f64::from(v) - mean) * inv_std) as f32;
                }
            } else {
                z_row.fill(0.0_f32);
            }

            let out_row = &mut acc[t * n_frames..(t + 1) * n_frames];
            if medfilt_width == 1 {
                for (dst, &z) in out_row.iter_mut().zip(z_row.iter()) {
                    *dst += f64::from(z);
                }
            } else {
                for (f, dst) in out_row.iter_mut().enumerate() {
                    let fi = f as isize;
                    for (k, slot) in win.iter_mut().enumerate() {
                        let idx = (fi + (k as isize) - half).clamp(0, max_frame) as usize;
                        *slot = z_row[idx];
                    }
                    win.sort_unstable_by(f32::total_cmp);
                    *dst += f64::from(win[medfilt_width / 2]);
                }
            }
        }
    }

    let inv_heads = 1.0_f64 / (n_heads as f64);
    Ok(acc.into_iter().map(|v| (v * inv_heads) as f32).collect())
}

/// Exact monotonic Dynamic Time Warping minimizing cumulative `cost` (`[rows, cols]`,
/// typically `-weights`) along steps `(i-1, j-1)`, `(i-1, j)`, `(i, j-1)`.
///
/// Returns `(text_indices, time_indices)` ordered from `(0, 0)` to `(rows - 1, cols - 1)`.
/// Refuses zero dimensions, shape mismatches, and any non-finite cost entry.
pub fn dtw(cost: &[f32], rows: usize, cols: usize) -> Result<(Vec<usize>, Vec<usize>), String> {
    if rows == 0 || cols == 0 {
        return Err(format!("whisper_align: dtw requires positive dims, got {rows}x{cols}"));
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| "whisper_align: dtw dimensions overflow".to_string())?;
    if cost.len() != expected {
        return Err(format!(
            "whisper_align: dtw cost length {} does not match {rows}x{cols} ({expected})",
            cost.len()
        ));
    }
    for (idx, &v) in cost.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!("whisper_align: dtw non-finite cost {v} at index {idx}"));
        }
    }

    let r1 = rows + 1;
    let c1 = cols + 1;
    let table_len = r1
        .checked_mul(c1)
        .ok_or_else(|| "whisper_align: dtw table size overflow".to_string())?;
    let mut dp = vec![f64::INFINITY; table_len];
    let mut trace = vec![0u8; table_len];
    dp[0] = 0.0;

    for i in 1..=rows {
        let prev_row = (i - 1) * c1;
        let cur_row = i * c1;
        let cost_row = (i - 1) * cols;
        for j in 1..=cols {
            let c0 = dp[prev_row + (j - 1)];
            let c1_val = dp[prev_row + j];
            let c2 = dp[cur_row + (j - 1)];
            let (best, dir) = if c0 <= c1_val && c0 <= c2 {
                (c0, 0u8)
            } else if c1_val <= c2 {
                (c1_val, 1u8)
            } else {
                (c2, 2u8)
            };
            dp[cur_row + j] = f64::from(cost[cost_row + (j - 1)]) + best;
            trace[cur_row + j] = dir;
        }
    }

    let mut text_indices = Vec::with_capacity(rows + cols);
    let mut time_indices = Vec::with_capacity(rows + cols);
    let mut i = rows;
    let mut j = cols;
    while i > 0 && j > 0 {
        text_indices.push(i - 1);
        time_indices.push(j - 1);
        match trace[i * c1 + j] {
            0 => {
                i -= 1;
                j -= 1;
            }
            1 => {
                i -= 1;
            }
            2 => {
                j -= 1;
            }
            other => {
                return Err(format!("whisper_align: unexpected DTW trace code {other}"));
            }
        }
    }
    text_indices.reverse();
    time_indices.reverse();
    Ok((text_indices, time_indices))
}

/// One aligned word with start/end seconds and average token probability.
#[derive(Clone, Debug, PartialEq)]
pub struct WordTimestamp {
    pub word: String,
    pub start: f64,
    pub end: f64,
    pub probability: f64,
}

/// Options controlling punctuation merging and anomaly duration clamping in [`align_words`].
#[derive(Clone, Debug, PartialEq)]
pub struct AlignOptions {
    /// Punctuation characters merged onto the *following* word (Whisper default).
    pub prepend_punctuations: String,
    /// Punctuation characters merged onto the *preceding* word (Whisper default).
    pub append_punctuations: String,
    /// Anomaly clamp multiplier over `min(0.7, median_word_duration)` (default `2.0`).
    /// Set `<= 0.0` to disable anomaly clamping.
    pub max_word_duration_factor: f64,
    /// Encoder frame rate in Hz (default `50.0`, i.e. 0.02s per encoder frame).
    pub frames_per_second: f64,
}

impl Default for AlignOptions {
    fn default() -> Self {
        Self {
            prepend_punctuations: "\"'“¿([{-".to_string(),
            append_punctuations: "\"'.。,，!！?？:：”)]}、".to_string(),
            max_word_duration_factor: 2.0,
            frames_per_second: crate::whisper_mel::ENCODER_FRAMES_PER_SECOND,
        }
    }
}

/// Align token-level cross-attention weights (`weights_mean`, row-major `[n_tok, n_frames]`,
/// output of GPU `whisper_align_zscore_median_mean_f32` or CPU [`normalize_median_mean`])
/// into word-level timestamps via DTW, punctuation merging, and median-duration anomaly
/// clamping.
///
/// `n_tok` must equal either `total_word_tokens` or `total_word_tokens + 1` (when the
/// caller includes a trailing EOT alignment row to bound the last word's end time).
#[allow(clippy::too_many_arguments)]
pub fn align_words(
    weights_mean: &[f32],
    n_tok: usize,
    n_frames: usize,
    words: &[String],
    word_tokens: &[Vec<u32>],
    token_probs: &[f32],
    time_offset: f64,
    num_frames_in_segment: Option<usize>,
    opts: &AlignOptions,
) -> Result<Vec<WordTimestamp>, String> {
    if words.len() != word_tokens.len() {
        return Err(format!(
            "whisper_align: words len ({}) != word_tokens len ({})",
            words.len(),
            word_tokens.len()
        ));
    }
    if !(time_offset.is_finite() && time_offset >= 0.0) {
        return Err(format!("whisper_align: invalid time_offset {time_offset}"));
    }
    if !(opts.frames_per_second.is_finite() && opts.frames_per_second > 0.0) {
        return Err(format!(
            "whisper_align: invalid frames_per_second {}",
            opts.frames_per_second
        ));
    }
    if words.is_empty() {
        return Ok(Vec::new());
    }
    if n_frames == 0 {
        return Err("whisper_align: n_frames must be > 0".into());
    }

    let mut total_tokens = 0usize;
    for (idx, wt) in word_tokens.iter().enumerate() {
        if wt.is_empty() {
            return Err(format!("whisper_align: word_tokens[{idx}] is empty"));
        }
        total_tokens = total_tokens
            .checked_add(wt.len())
            .ok_or_else(|| "whisper_align: token count overflow".to_string())?;
    }
    if n_tok != total_tokens && n_tok != total_tokens + 1 {
        return Err(format!(
            "whisper_align: n_tok ({n_tok}) must equal total word tokens ({total_tokens}) or + 1 (with EOT)"
        ));
    }
    if token_probs.len() < total_tokens {
        return Err(format!(
            "whisper_align: token_probs len ({}) < total word tokens ({total_tokens})",
            token_probs.len()
        ));
    }
    for (i, &p) in token_probs[..total_tokens].iter().enumerate() {
        if !p.is_finite() {
            return Err(format!("whisper_align: non-finite token probability {p} at index {i}"));
        }
    }

    let expected_w = n_tok
        .checked_mul(n_frames)
        .ok_or_else(|| "whisper_align: weights_mean size overflow".to_string())?;
    if weights_mean.len() != expected_w {
        return Err(format!(
            "whisper_align: weights_mean len ({}) != {n_tok} * {n_frames} ({expected_w})",
            weights_mean.len()
        ));
    }

    let eff_frames = match num_frames_in_segment {
        Some(0) => return Err("whisper_align: num_frames_in_segment must be > 0".into()),
        Some(f) => f.min(n_frames),
        None => n_frames,
    };

    // Negate weights into DTW cost matrix [n_tok, eff_frames].
    let mut cost = Vec::with_capacity(n_tok * eff_frames);
    for t in 0..n_tok {
        let row = &weights_mean[t * n_frames..t * n_frames + eff_frames];
        for &w in row {
            if !w.is_finite() {
                return Err(format!("whisper_align: non-finite alignment weight {w}"));
            }
            cost.push(-w);
        }
    }

    let (text_indices, time_indices) = dtw(&cost, n_tok, eff_frames)?;

    // First time index at which each token row t is entered along the DTW path.
    let mut jump_times = vec![0.0_f64; n_tok];
    let mut seen = vec![false; n_tok];
    for (&ti, &fi) in text_indices.iter().zip(time_indices.iter()) {
        if !seen[ti] {
            seen[ti] = true;
            jump_times[ti] = (fi as f64) / opts.frames_per_second;
        }
    }
    let last_time = (*time_indices.last().unwrap_or(&0) as f64) / opts.frames_per_second;

    // Build initial raw word alignments.
    struct RawWord {
        word: String,
        start: f64,
        end: f64,
        prob_sum: f64,
        tok_count: usize,
    }

    let mut raw: Vec<RawWord> = Vec::with_capacity(words.len());
    let mut tok_cursor = 0usize;
    for (w, wt) in words.iter().zip(word_tokens.iter()) {
        let tok_start = tok_cursor;
        let tok_end = tok_cursor + wt.len();
        tok_cursor = tok_end;

        let start = jump_times[tok_start];
        let end = if tok_end < jump_times.len() {
            jump_times[tok_end]
        } else {
            last_time
        }
        .max(start);

        let prob_sum: f64 = token_probs[tok_start..tok_end]
            .iter()
            .map(|&p| f64::from(p).clamp(0.0, 1.0))
            .sum();

        raw.push(RawWord {
            word: w.clone(),
            start,
            end,
            prob_sum,
            tok_count: wt.len(),
        });
    }

    // Merge prepended punctuations (right-to-left) into the following word.
    if !opts.prepend_punctuations.is_empty() && raw.len() >= 2 {
        let mut i = raw.len() - 2;
        let mut j = raw.len() - 1;
        loop {
            let trimmed = raw[i].word.trim();
            let is_prepended = (i == 0 || raw[i].word.starts_with(' '))
                && !trimmed.is_empty()
                && trimmed.chars().all(|c| opts.prepend_punctuations.contains(c));
            if is_prepended {
                let prefix = std::mem::take(&mut raw[i].word);
                let p_sum = raw[i].prob_sum;
                let p_cnt = raw[i].tok_count;
                raw[i].prob_sum = 0.0;
                raw[i].tok_count = 0;

                raw[j].word.insert_str(0, &prefix);
                raw[j].prob_sum += p_sum;
                raw[j].tok_count += p_cnt;
            } else {
                j = i;
            }
            if i == 0 {
                break;
            }
            i -= 1;
        }
    }

    // Merge appended punctuations (left-to-right) into the preceding word.
    if !opts.append_punctuations.is_empty() && raw.len() >= 2 {
        let mut i = 0usize;
        let mut j = 1usize;
        while j < raw.len() {
            if raw[j].word.is_empty() {
                j += 1;
                continue;
            }
            let is_appended = !raw[i].word.is_empty()
                && !raw[i].word.ends_with(' ')
                && !raw[j].word.starts_with(' ')
                && raw[j].word.chars().all(|c| opts.append_punctuations.contains(c));
            if is_appended {
                let suffix = std::mem::take(&mut raw[j].word);
                let s_sum = raw[j].prob_sum;
                let s_cnt = raw[j].tok_count;
                raw[j].prob_sum = 0.0;
                raw[j].tok_count = 0;

                raw[i].word.push_str(&suffix);
                raw[i].prob_sum += s_sum;
                raw[i].tok_count += s_cnt;
            } else {
                i = j;
            }
            j += 1;
        }
    }

    let mut aligned: Vec<WordTimestamp> = raw
        .into_iter()
        .filter(|r| !r.word.is_empty())
        .map(|r| {
            let probability = if r.tok_count > 0 {
                (r.prob_sum / (r.tok_count as f64)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            WordTimestamp {
                word: r.word,
                start: r.start,
                end: r.end.max(r.start),
                probability,
            }
        })
        .collect();

    // Median-duration anomaly clamping matching OpenAI Whisper / faster-whisper.
    if opts.max_word_duration_factor.is_finite() && opts.max_word_duration_factor > 0.0 && !aligned.is_empty() {
        let mut durs: Vec<f64> = aligned.iter().map(|w| w.end - w.start).filter(|&d| d > 0.0).collect();
        if !durs.is_empty() {
            durs.sort_by(f64::total_cmp);
            let median = if durs.len().is_multiple_of(2) {
                0.5 * (durs[durs.len() / 2 - 1] + durs[durs.len() / 2])
            } else {
                durs[durs.len() / 2]
            };
            let max_dur = median.min(0.7) * opts.max_word_duration_factor;

            // Clamp sentence-boundary anomalies.
            let n = aligned.len();
            for k in 0..n {
                let prev_sentence_end = k > 0 && ends_sentence(&aligned[k - 1].word);
                let cur_sentence_end = ends_sentence(&aligned[k].word);
                if (k == 0 || prev_sentence_end) && aligned[k].end - aligned[k].start > max_dur {
                    let floor = if k > 0 { aligned[k - 1].end } else { 0.0 };
                    aligned[k].start = (aligned[k].end - max_dur).max(floor);
                }
                if (k + 1 == n || cur_sentence_end) && aligned[k].end - aligned[k].start > max_dur {
                    aligned[k].end = aligned[k].start + max_dur;
                }
            }
        }
    }

    // Apply chunk time_offset and enforce monotonicity invariants.
    for w in &mut aligned {
        w.start = (w.start + time_offset).max(0.0);
        w.end = (w.end + time_offset).max(w.start);
    }

    Ok(aligned)
}

fn ends_sentence(word: &str) -> bool {
    let trimmed = word.trim_end();
    trimmed
        .chars()
        .last()
        .is_some_and(|c| matches!(c, '.' | '?' | '!' | '。' | '？' | '！'))
}

// ---------------------------------------------------------------------------
// HyperFrames caption grouping + HTML/JSON/SRT/VTT formatters
// ---------------------------------------------------------------------------

/// One word inside a [`CaptionGroup`], matching `caption-skin.html`'s `GROUPS[g].words[i]`.
#[derive(Clone, Debug, PartialEq)]
pub struct CaptionWord {
    pub text: String,
    pub start: f64,
    pub end: f64,
    /// Optional CSS class suffix (e.g. `"cap-num"`, `"cap-brand"`, `"cap-cta"`).
    pub kind: Option<String>,
}

/// One lower-third subtitle group displayed together in HyperFrames `caption-skin.html`.
#[derive(Clone, Debug, PartialEq)]
pub struct CaptionGroup {
    pub start: f64,
    pub end: f64,
    pub words: Vec<CaptionWord>,
}

/// Options controlling [`group_words_for_captions`].
#[derive(Clone, Debug, PartialEq)]
pub struct CaptionGroupOptions {
    /// Maximum words per subtitle group (default `5`).
    pub max_words: usize,
    /// Soft maximum character count per subtitle group (default `34`).
    pub max_chars: usize,
    /// Start a new group when the silent pause between consecutive words exceeds this (seconds, default `0.65`).
    pub max_pause_sec: f64,
    /// Start a new group after sentence-ending punctuation (`.`, `?`, `!`) (default `true`).
    pub break_on_sentence_end: bool,
    /// Automatically tag numeric tokens (containing ASCII digits) with `kind = Some("cap-num")` (default `true`).
    pub tag_numbers: bool,
}

impl Default for CaptionGroupOptions {
    fn default() -> Self {
        Self {
            max_words: 5,
            max_chars: 34,
            max_pause_sec: 0.65,
            break_on_sentence_end: true,
            tag_numbers: true,
        }
    }
}

/// One transcribed segment (used by SRT, VTT, and Whisper JSON formatters).
#[derive(Clone, Debug, PartialEq)]
pub struct TranscriptSegment {
    pub id: usize,
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub words: Vec<WordTimestamp>,
    pub avg_logprob: f64,
    pub no_speech_prob: f64,
    pub compression_ratio: f64,
}

/// Group aligned word timestamps into punchy lower-third subtitle lines for HyperFrames
/// (`caption-skin.html`), SRT, or VTT, preserving exact word `start`/`end` timestamps.
pub fn group_words_for_captions(words: &[WordTimestamp], opts: &CaptionGroupOptions) -> Vec<CaptionGroup> {
    let max_words = opts.max_words.max(1);
    let max_chars = opts.max_chars.max(1);

    let mut groups: Vec<CaptionGroup> = Vec::new();
    let mut cur_words: Vec<CaptionWord> = Vec::new();
    let mut cur_chars: usize = 0;

    let flush = |groups: &mut Vec<CaptionGroup>, cur_words: &mut Vec<CaptionWord>, cur_chars: &mut usize| {
        if let (Some(first), Some(last)) = (cur_words.first(), cur_words.last()) {
            let start = first.start;
            let end = last.end.max(start);
            groups.push(CaptionGroup {
                start,
                end,
                words: std::mem::take(cur_words),
            });
        }
        *cur_chars = 0;
    };

    for w in words {
        let text = w.word.trim();
        if text.is_empty() {
            continue;
        }
        let word_chars = text.chars().count();
        let start = if w.start.is_finite() { w.start.max(0.0) } else { 0.0 };
        let end = if w.end.is_finite() { w.end.max(start) } else { start };

        if let Some(prev) = cur_words.last() {
            let gap = start - prev.end;
            let too_many_words = cur_words.len() >= max_words;
            let too_many_chars = cur_chars + 1 + word_chars > max_chars;
            let long_pause = opts.max_pause_sec > 0.0 && gap > opts.max_pause_sec;
            let prev_ended_sentence = opts.break_on_sentence_end && ends_sentence(&prev.text);

            if too_many_words || too_many_chars || long_pause || prev_ended_sentence {
                flush(&mut groups, &mut cur_words, &mut cur_chars);
            }
        }

        let kind = if opts.tag_numbers && text.bytes().any(|b| b.is_ascii_digit()) {
            Some("cap-num".to_string())
        } else {
            None
        };

        if !cur_words.is_empty() {
            cur_chars += 1; // space separator
        }
        cur_chars += word_chars;
        cur_words.push(CaptionWord {
            text: text.to_string(),
            start,
            end,
            kind,
        });
    }

    flush(&mut groups, &mut cur_words, &mut cur_chars);
    groups
}

/// Emit JSON matching HyperFrames `caption-skin.html`'s `GROUPS` / `DURATION` contract:
/// `{ "duration": ..., "groups": [{ "start": ..., "end": ..., "words": [{ "text": ..., "start": ..., "end": ..., "kind"?: ... }] }] }`.
pub fn format_hyperframes_json(groups: &[CaptionGroup], duration: f64) -> String {
    let dur = sanitize_nonneg_time(duration);
    let mut out = String::with_capacity(groups.len() * 128 + 64);
    let _ = write!(out, "{{\"duration\":{dur:.3},\"groups\":");
    write_groups_json_array(&mut out, groups, false);
    out.push('}');
    out
}

/// Safely inject `GROUPS`, `DURATION`, and `#captions-root` `data-duration`/`data-width`/`data-height`
/// into a HyperFrames `caption-skin.html` template.
///
/// Escapes `<`, `>`, `&`, U+2028, U+2029 inside JSON strings so arbitrary transcribed
/// text can never break out of `<script>...</script>`. Fails closed if any required
/// placeholder is missing from `template_html` or if `duration`/`width`/`height` are invalid.
pub fn render_hyperframes_html(
    template_html: &str,
    groups: &[CaptionGroup],
    duration: f64,
    width: u32,
    height: u32,
) -> Result<String, String> {
    if !(duration.is_finite() && duration >= 0.0) {
        return Err(format!("whisper_align: invalid duration {duration}"));
    }
    if width == 0 || height == 0 {
        return Err(format!(
            "whisper_align: width ({width}) and height ({height}) must be > 0"
        ));
    }

    const P_DUR_ATTR: &str = "data-duration=\"0\"";
    const P_WIDTH_ATTR: &str = "data-width=\"0\"";
    const P_HEIGHT_ATTR: &str = "data-height=\"0\"";
    const P_GROUPS_VAR: &str = "var GROUPS = [];";
    const P_DUR_VAR: &str = "var DURATION = 0;";

    for marker in [P_DUR_ATTR, P_WIDTH_ATTR, P_HEIGHT_ATTR, P_GROUPS_VAR, P_DUR_VAR] {
        if !template_html.contains(marker) {
            return Err(format!(
                "whisper_align: caption-skin template is missing required placeholder {marker:?}"
            ));
        }
    }

    let mut groups_js = String::with_capacity(groups.len() * 128 + 32);
    groups_js.push_str("var GROUPS = ");
    write_groups_json_array(&mut groups_js, groups, true);
    groups_js.push(';');

    let out = template_html
        .replacen(P_DUR_ATTR, &format!("data-duration=\"{duration:.3}\""), 1)
        .replacen(P_WIDTH_ATTR, &format!("data-width=\"{width}\""), 1)
        .replacen(P_HEIGHT_ATTR, &format!("data-height=\"{height}\""), 1)
        .replacen(P_GROUPS_VAR, &groups_js, 1)
        .replacen(P_DUR_VAR, &format!("var DURATION = {duration:.3};"), 1);

    Ok(out)
}

/// Format transcript segments as SubRip (`.srt`).
pub fn format_srt(segments: &[TranscriptSegment]) -> String {
    let mut out = String::new();
    let mut cue_idx = 1usize;
    for seg in segments {
        let text = seg.text.trim();
        if text.is_empty() {
            continue;
        }
        let start = format_timestamp_srt(seg.start);
        let end = format_timestamp_srt(seg.end.max(seg.start));
        let _ = writeln!(out, "{cue_idx}\n{start} --> {end}\n{text}\n");
        cue_idx += 1;
    }
    out
}

/// Format caption groups as SubRip (`.srt`).
pub fn format_srt_from_groups(groups: &[CaptionGroup]) -> String {
    let mut out = String::new();
    let mut cue_idx = 1usize;
    for g in groups {
        let text = join_group_words(&g.words);
        if text.is_empty() {
            continue;
        }
        let start = format_timestamp_srt(g.start);
        let end = format_timestamp_srt(g.end.max(g.start));
        let _ = writeln!(out, "{cue_idx}\n{start} --> {end}\n{text}\n");
        cue_idx += 1;
    }
    out
}

/// Format transcript segments as WebVTT (`.vtt`).
pub fn format_vtt(segments: &[TranscriptSegment]) -> String {
    let mut out = String::from("WEBVTT\n\n");
    for seg in segments {
        let text = seg.text.trim();
        if text.is_empty() {
            continue;
        }
        let start = format_timestamp_vtt(seg.start);
        let end = format_timestamp_vtt(seg.end.max(seg.start));
        let _ = writeln!(out, "{start} --> {end}\n{text}\n");
    }
    out
}

/// Format caption groups as WebVTT (`.vtt`).
pub fn format_vtt_from_groups(groups: &[CaptionGroup]) -> String {
    let mut out = String::from("WEBVTT\n\n");
    for g in groups {
        let text = join_group_words(&g.words);
        if text.is_empty() {
            continue;
        }
        let start = format_timestamp_vtt(g.start);
        let end = format_timestamp_vtt(g.end.max(g.start));
        let _ = writeln!(out, "{start} --> {end}\n{text}\n");
    }
    out
}

/// Format transcription result as Whisper-compatible JSON with segment and word-level timestamps.
pub fn format_whisper_json(language: Option<&str>, duration: f64, segments: &[TranscriptSegment]) -> String {
    let full_text: String = segments
        .iter()
        .map(|s| s.text.trim())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    let dur = sanitize_nonneg_time(duration);

    let mut out = String::with_capacity(segments.len() * 256 + 128);
    out.push_str("{\"text\":");
    push_json_string(&mut out, &full_text, false);
    out.push_str(",\"language\":");
    match language {
        Some(lang) => push_json_string(&mut out, lang, false),
        None => out.push_str("null"),
    }
    let _ = write!(out, ",\"duration\":{dur:.3},\"segments\":[");
    for (si, seg) in segments.iter().enumerate() {
        if si > 0 {
            out.push(',');
        }
        let start = sanitize_nonneg_time(seg.start);
        let end = sanitize_nonneg_time(seg.end).max(start);
        let avg_lp = if seg.avg_logprob.is_finite() {
            seg.avg_logprob
        } else {
            0.0
        };
        let nsp = if seg.no_speech_prob.is_finite() {
            seg.no_speech_prob
        } else {
            0.0
        };
        let cr = if seg.compression_ratio.is_finite() {
            seg.compression_ratio
        } else {
            0.0
        };
        let _ = write!(
            out,
            "{{\"id\":{},\"start\":{start:.3},\"end\":{end:.3},\"text\":",
            seg.id
        );
        push_json_string(&mut out, &seg.text, false);
        let _ = write!(
            out,
            ",\"avg_logprob\":{avg_lp:.6},\"no_speech_prob\":{nsp:.6},\"compression_ratio\":{cr:.6},\"words\":["
        );
        for (wi, w) in seg.words.iter().enumerate() {
            if wi > 0 {
                out.push(',');
            }
            let ws = sanitize_nonneg_time(w.start);
            let we = sanitize_nonneg_time(w.end).max(ws);
            let wp = if w.probability.is_finite() {
                w.probability.clamp(0.0, 1.0)
            } else {
                0.0
            };
            out.push_str("{\"word\":");
            push_json_string(&mut out, &w.word, false);
            let _ = write!(out, ",\"start\":{ws:.3},\"end\":{we:.3},\"probability\":{wp:.6}}}");
        }
        out.push_str("]}");
    }
    out.push_str("]}");
    out
}

// ---------------------------------------------------------------------------
// Formatting helpers
// ---------------------------------------------------------------------------

fn sanitize_nonneg_time(t: f64) -> f64 {
    if t.is_finite() && t > 0.0 {
        t
    } else {
        0.0
    }
}

fn format_timestamp_parts(seconds: f64) -> (u64, u64, u64, u64) {
    let total_ms = (sanitize_nonneg_time(seconds) * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let total_s = total_ms / 1000;
    let s = total_s % 60;
    let total_m = total_s / 60;
    let m = total_m % 60;
    let h = total_m / 60;
    (h, m, s, ms)
}

fn format_timestamp_srt(seconds: f64) -> String {
    let (h, m, s, ms) = format_timestamp_parts(seconds);
    format!("{h:02}:{m:02}:{s:02},{ms:03}")
}

fn format_timestamp_vtt(seconds: f64) -> String {
    let (h, m, s, ms) = format_timestamp_parts(seconds);
    format!("{h:02}:{m:02}:{s:02}.{ms:03}")
}

fn join_group_words(words: &[CaptionWord]) -> String {
    words
        .iter()
        .map(|w| w.text.trim())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn write_groups_json_array(out: &mut String, groups: &[CaptionGroup], escape_html: bool) {
    out.push('[');
    for (gi, g) in groups.iter().enumerate() {
        if gi > 0 {
            out.push(',');
        }
        let gs = sanitize_nonneg_time(g.start);
        let ge = sanitize_nonneg_time(g.end).max(gs);
        let _ = write!(out, "{{\"start\":{gs:.3},\"end\":{ge:.3},\"words\":[");
        for (wi, w) in g.words.iter().enumerate() {
            if wi > 0 {
                out.push(',');
            }
            let ws = sanitize_nonneg_time(w.start);
            let we = sanitize_nonneg_time(w.end).max(ws);
            out.push_str("{\"text\":");
            push_json_string(out, &w.text, escape_html);
            let _ = write!(out, ",\"start\":{ws:.3},\"end\":{we:.3}");
            if let Some(ref kind) = w.kind {
                out.push_str(",\"kind\":");
                push_json_string(out, kind, escape_html);
            }
            out.push('}');
        }
        out.push_str("]}");
    }
    out.push(']');
}

fn push_json_string(out: &mut String, s: &str, escape_html: bool) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '<' if escape_html => out.push_str("\\u003c"),
            '>' if escape_html => out.push_str("\\u003e"),
            '&' if escape_html => out.push_str("\\u0026"),
            '\u{2028}' if escape_html => out.push_str("\\u2028"),
            '\u{2029}' if escape_html => out.push_str("\\u2029"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}
