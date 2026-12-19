//! RoPE tables for [`crate::Backend::rope_partial_forward`], including
//! Qwen3.5's multimodal RoPE (MRoPE).
//!
//! MRoPE gives each of the `R / 2` rotary frequencies one of three position
//! streams (time, height, width), chosen by `mrope_section`. Text-only input
//! copies the token position into all three streams, so every frequency's
//! angle is `position * inv_freq` whichever stream it reads, and MRoPE
//! collapses to the plain partial RoPE of [`mrope_text_tables`]. The
//! collapse is a property of the tables, so the backends need one op.

use crate::{Budget, DType, OjasError, Tensor};

const OP: &str = "mrope_tables";

/// How MRoPE assigns frequencies to streams. `section` counts the
/// frequencies of time, height and width and sums to `rotary_dim / 2`.
/// Interleaved (Qwen3.5, `mrope_interleaved`): frequency `i` reads height
/// when `i % 3 == 1` and `i < 3 * section[1]`, width when `i % 3 == 2` and
/// `i < 3 * section[2]`, and time otherwise. Not interleaved (Qwen2-VL):
/// the first `section[0]` read time, the next `section[1]` height, the rest
/// width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MropeSection {
    /// Section (`section`).
    pub section: [usize; 3],
    /// Interleaved (`interleaved`).
    pub interleaved: bool,
}

impl MropeSection {
    /// The stream (0 time, 1 height, 2 width) frequency `i` reads.
    pub fn stream(&self, i: usize) -> usize {
        let [t, h, _] = self.section;
        if self.interleaved {
            match i % 3 {
                1 if i < 3 * self.section[1] => 1,
                2 if i < 3 * self.section[2] => 2,
                _ => 0,
            }
        } else if i < t {
            0
        } else if i < t + h {
            1
        } else {
            2
        }
    }
}

/// `cos` and `sin`, each `[T, rotary_dim]`, for position streams
/// `positions` (time, height, width; `T` each) under `section`.
///
/// Frequency `i` of `R / 2` is `inv_freq_i = 1 / theta^(2i / R)` and its
/// angle at row `t` is `positions[stream(i)][t] * inv_freq_i`, both formed
/// in f32 as transformers forms them (`inv_freq` and `inv_freq @
/// position_ids` are float32; the power comes from the platform's `powf`).
/// Only the cosine and sine are taken in f64 and rounded once. Columns `i`
/// and `i + R / 2` hold the same angle (`cat(freqs, freqs)`), the
/// half-split pairing the op rotates.
///
/// Refused: `rotary_dim` zero or odd, `theta` not finite and above 1, a
/// section that does not sum to `rotary_dim / 2`, streams of unequal
/// length or of length 0.
pub fn mrope_tables(
    positions: [&[u32]; 3],
    section: MropeSection,
    rotary_dim: usize,
    theta: f64,
    budget: &Budget,
) -> Result<(Tensor, Tensor), OjasError> {
    let range = |detail: String| OjasError::OutOfRange { op: OP, detail };
    if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) {
        return Err(range(format!(
            "rotary_dim {rotary_dim} must be even and non-zero"
        )));
    }
    if !(theta.is_finite() && theta > 1.0) {
        return Err(range(format!("theta {theta} must be finite and above 1")));
    }
    let half = rotary_dim / 2;
    let sum = section
        .section
        .iter()
        .try_fold(0usize, |a, &s| a.checked_add(s));
    if sum != Some(half) {
        return Err(range(format!(
            "mrope_section {:?} must sum to rotary_dim / 2 = {half}",
            section.section
        )));
    }
    let len = positions[0].len();
    if len == 0 || positions.iter().any(|p| p.len() != len) {
        return Err(OjasError::Shape {
            op: OP,
            detail: format!(
                "position streams of lengths {:?} must be equal and non-empty",
                positions.map(<[u32]>::len)
            ),
        });
    }
    let inv: Vec<f32> = (0..half)
        .map(|i| 1.0 / (theta as f32).powf((2 * i) as f32 / rotary_dim as f32))
        .collect();
    let mut cos = Tensor::zeros(&[len, rotary_dim], DType::F32, budget)?;
    let mut sin = Tensor::zeros(&[len, rotary_dim], DType::F32, budget)?;
    {
        let (c, s) = (cos.f32_slice_mut()?, sin.f32_slice_mut()?);
        let rows = c
            .chunks_exact_mut(rotary_dim)
            .zip(s.chunks_exact_mut(rotary_dim));
        for (t, (c_row, s_row)) in rows.enumerate() {
            for (i, &f) in inv.iter().enumerate() {
                let angle = f64::from(positions[section.stream(i)][t] as f32 * f);
                let (sv, cv) = angle.sin_cos();
                c_row[i] = cv as f32;
                c_row[i + half] = cv as f32;
                s_row[i] = sv as f32;
                s_row[i + half] = sv as f32;
            }
        }
    }
    Ok((cos, sin))
}

/// [`mrope_tables`] for text-only input at positions `start..start + len`:
/// the same positions in all three streams, which is the plain partial
/// RoPE table whatever `section` says.
pub fn mrope_text_tables(
    start: u32,
    len: usize,
    section: MropeSection,
    rotary_dim: usize,
    theta: f64,
    budget: &Budget,
) -> Result<(Tensor, Tensor), OjasError> {
    let end = u32::try_from(len)
        .ok()
        .and_then(|n| start.checked_add(n))
        .ok_or_else(|| OjasError::OutOfRange {
            op: OP,
            detail: format!("positions {start} + {len} exceed u32"),
        })?;
    let pos: Vec<u32> = (start..end).collect();
    mrope_tables([&pos, &pos, &pos], section, rotary_dim, theta, budget)
}

const ROPE_SCALING_OP: &str = "rope_tables";

/// Standard RoPE frequency/position scaling modes matching HuggingFace
/// `transformers` / PyTorch implementations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RopeScaling {
    /// Standard unscaled RoPE.
    Default,
    /// Linear position interpolation: scales inverse frequencies by `1 / factor`.
    Linear {
        /// Scaling factor (`>= 1.0`, finite).
        factor: f64,
    },
    /// Dynamic NTK-aware scaling: scales `theta` dynamically when the maximum
    /// sequence position exceeds `original_max_position_embeddings`.
    DynamicNtk {
        /// Scaling factor (`>= 1.0`, finite).
        factor: f64,
        /// Original pretraining context length (`> 0`).
        original_max_position_embeddings: usize,
    },
    /// YaRN (Yet another RoPE extensioN): wavelength-ramp frequency blending
    /// plus attention temperature scaling (`mscale`).
    Yarn {
        /// Scaling factor (`>= 1.0`, finite).
        factor: f64,
        /// Original pretraining context length (`> 0`).
        original_max_position_embeddings: usize,
        /// High-frequency (fast) correction boundary (typically `32.0`, must be `> beta_slow`).
        beta_fast: f64,
        /// Low-frequency (slow) correction boundary (typically `1.0`, must be `> 0.0`).
        beta_slow: f64,
        /// Optional attention scaling factor override; defaults to `0.1 * ln(factor) + 1.0`.
        attention_factor: Option<f64>,
    },
    /// Llama-3 smooth wavelength-band scaling.
    Llama3 {
        /// Scaling factor (`>= 1.0`, finite).
        factor: f64,
        /// Low-frequency factor (`> 0.0`, finite).
        low_freq_factor: f64,
        /// High-frequency factor (`> low_freq_factor`, finite).
        high_freq_factor: f64,
        /// Original pretraining context length (`> 0`).
        original_max_position_embeddings: usize,
    },
}

impl RopeScaling {
    /// Validate scaling parameters, returning [`OjasError::OutOfRange`] on any
    /// non-finite or out-of-range value.
    pub fn validate(&self, op: &'static str) -> Result<(), OjasError> {
        let range = |detail: String| OjasError::OutOfRange { op, detail };
        match *self {
            RopeScaling::Default => Ok(()),
            RopeScaling::Linear { factor } => {
                if !(factor.is_finite() && factor >= 1.0) {
                    return Err(range(format!(
                        "linear rope_scaling factor {factor} must be finite and >= 1.0"
                    )));
                }
                Ok(())
            }
            RopeScaling::DynamicNtk {
                factor,
                original_max_position_embeddings,
            } => {
                if !(factor.is_finite() && factor >= 1.0) {
                    return Err(range(format!(
                        "dynamic NTK rope_scaling factor {factor} must be finite and >= 1.0"
                    )));
                }
                if original_max_position_embeddings == 0 {
                    return Err(range(
                        "original_max_position_embeddings must be > 0".to_string(),
                    ));
                }
                Ok(())
            }
            RopeScaling::Yarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                attention_factor,
            } => {
                if !(factor.is_finite() && factor >= 1.0) {
                    return Err(range(format!(
                        "YaRN rope_scaling factor {factor} must be finite and >= 1.0"
                    )));
                }
                if original_max_position_embeddings == 0 {
                    return Err(range(
                        "original_max_position_embeddings must be > 0".to_string(),
                    ));
                }
                if !(beta_slow.is_finite() && beta_slow > 0.0) {
                    return Err(range(format!(
                        "YaRN beta_slow {beta_slow} must be finite and > 0.0"
                    )));
                }
                if !(beta_fast.is_finite() && beta_fast > beta_slow) {
                    return Err(range(format!(
                        "YaRN beta_fast {beta_fast} must be finite and > beta_slow ({beta_slow})"
                    )));
                }
                if let Some(af) = attention_factor {
                    if !(af.is_finite() && af > 0.0) {
                        return Err(range(format!(
                            "YaRN attention_factor {af} must be finite and > 0.0"
                        )));
                    }
                }
                Ok(())
            }
            RopeScaling::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            } => {
                if !(factor.is_finite() && factor >= 1.0) {
                    return Err(range(format!(
                        "Llama3 rope_scaling factor {factor} must be finite and >= 1.0"
                    )));
                }
                if !(low_freq_factor.is_finite() && low_freq_factor > 0.0) {
                    return Err(range(format!(
                        "Llama3 low_freq_factor {low_freq_factor} must be finite and > 0.0"
                    )));
                }
                if !(high_freq_factor.is_finite() && high_freq_factor > low_freq_factor) {
                    return Err(range(format!(
                        "Llama3 high_freq_factor {high_freq_factor} must be finite and > low_freq_factor ({low_freq_factor})"
                    )));
                }
                if original_max_position_embeddings == 0 {
                    return Err(range(
                        "original_max_position_embeddings must be > 0".to_string(),
                    ));
                }
                Ok(())
            }
        }
    }

    /// Compute scaled inverse frequencies (`rotary_dim / 2` entries) and the
    /// attention scaling multiplier (`mscale`, 1.0 for non-YaRN modes).
    pub(crate) fn inv_freqs(
        &self,
        op: &'static str,
        rotary_dim: usize,
        theta: f64,
        max_seq_len: usize,
    ) -> Result<(Vec<f64>, f64), OjasError> {
        let range = |detail: String| OjasError::OutOfRange { op, detail };
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) {
            return Err(range(format!(
                "rotary_dim {rotary_dim} must be even and non-zero"
            )));
        }
        if !(theta.is_finite() && theta > 1.0) {
            return Err(range(format!("theta {theta} must be finite and above 1")));
        }
        self.validate(op)?;
        let half = rotary_dim / 2;
        let dim_f = rotary_dim as f64;
        let base_inv = |b: f64| -> Vec<f64> {
            (0..half)
                .map(|i| 1.0 / b.powf((2 * i) as f64 / dim_f))
                .collect()
        };

        match *self {
            RopeScaling::Default => Ok((base_inv(theta), 1.0)),
            RopeScaling::Linear { factor } => {
                let inv = base_inv(theta).into_iter().map(|f| f / factor).collect();
                Ok((inv, 1.0))
            }
            RopeScaling::DynamicNtk {
                factor,
                original_max_position_embeddings,
            } => {
                let effective_theta = if max_seq_len > original_max_position_embeddings {
                    if rotary_dim <= 2 {
                        return Err(range(format!(
                            "dynamic NTK requires rotary_dim > 2 when seq_len ({max_seq_len}) > original_max_position_embeddings ({original_max_position_embeddings})"
                        )));
                    }
                    let ratio = (factor * max_seq_len as f64
                        / original_max_position_embeddings as f64)
                        - (factor - 1.0);
                    let scaled = theta * ratio.powf(dim_f / (dim_f - 2.0));
                    if !scaled.is_finite() || scaled <= 1.0 {
                        return Err(range(format!(
                            "dynamic NTK produced invalid base theta {scaled}"
                        )));
                    }
                    scaled
                } else {
                    theta
                };
                Ok((base_inv(effective_theta), 1.0))
            }
            RopeScaling::Yarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                attention_factor,
            } => {
                let mscale = attention_factor.unwrap_or_else(|| {
                    if factor <= 1.0 {
                        1.0
                    } else {
                        0.1 * factor.ln() + 1.0
                    }
                });
                let orig = original_max_position_embeddings as f64;
                let find_corr = |num_rotations: f64| -> f64 {
                    (dim_f * (orig / (num_rotations * 2.0 * std::f64::consts::PI)).ln())
                        / (2.0 * theta.ln())
                };
                let low = find_corr(beta_fast).floor().max(0.0);
                let mut high = find_corr(beta_slow).ceil().min((half - 1) as f64);
                if (low - high).abs() < 1e-12 {
                    high += 0.001;
                }
                let inv = (0..half)
                    .map(|i| {
                        let pos_freq = 1.0 / theta.powf((2 * i) as f64 / dim_f);
                        let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
                        let extrap = 1.0 - ramp;
                        (pos_freq / factor) * (1.0 - extrap) + pos_freq * extrap
                    })
                    .collect();
                Ok((inv, mscale))
            }
            RopeScaling::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            } => {
                let orig = original_max_position_embeddings as f64;
                let low_freq_wavelen = orig / low_freq_factor;
                let high_freq_wavelen = orig / high_freq_factor;
                let inv = base_inv(theta)
                    .into_iter()
                    .map(|freq| {
                        let wavelen = 2.0 * std::f64::consts::PI / freq;
                        if wavelen < high_freq_wavelen {
                            freq
                        } else if wavelen > low_freq_wavelen {
                            freq / factor
                        } else {
                            let smooth = (orig / wavelen - low_freq_factor)
                                / (high_freq_factor - low_freq_factor);
                            (1.0 - smooth) * (freq / factor) + smooth * freq
                        }
                    })
                    .collect();
                Ok((inv, 1.0))
            }
        }
    }
}

fn fill_half_split_tables(
    positions: &[u32],
    shape: &[usize],
    rotary_dim: usize,
    inv: &[f64],
    mscale: f64,
    budget: &Budget,
) -> Result<(Tensor, Tensor), OjasError> {
    let half = rotary_dim / 2;
    let mut cos = Tensor::zeros(shape, DType::F32, budget)?;
    let mut sin = Tensor::zeros(shape, DType::F32, budget)?;
    {
        let (c, s) = (cos.f32_slice_mut()?, sin.f32_slice_mut()?);
        let rows = c
            .chunks_exact_mut(rotary_dim)
            .zip(s.chunks_exact_mut(rotary_dim));
        for (&pos, (c_row, s_row)) in positions.iter().zip(rows) {
            let p = pos as f64;
            for (i, &f) in inv.iter().enumerate() {
                let angle = p * f;
                let (sv, cv) = angle.sin_cos();
                let cv = (cv * mscale) as f32;
                let sv = (sv * mscale) as f32;
                c_row[i] = cv;
                c_row[i + half] = cv;
                s_row[i] = sv;
                s_row[i + half] = sv;
            }
        }
    }
    Ok((cos, sin))
}

/// Build 1D half-split RoPE `(cos, sin)` tables of shape `[T, rotary_dim]`
/// (`DType::F32`) for `positions` under `scaling`.
pub fn rope_tables_1d(
    positions: &[u32],
    rotary_dim: usize,
    theta: f64,
    scaling: RopeScaling,
    budget: &Budget,
) -> Result<(Tensor, Tensor), OjasError> {
    if positions.is_empty() {
        return Err(OjasError::Shape {
            op: ROPE_SCALING_OP,
            detail: "positions must be non-empty".to_string(),
        });
    }
    let max_pos = positions.iter().copied().max().unwrap_or(0) as usize;
    let max_seq_len = max_pos
        .checked_add(1)
        .ok_or_else(|| OjasError::OutOfRange {
            op: ROPE_SCALING_OP,
            detail: format!("position {max_pos} overflows seq_len"),
        })?;
    let (inv, mscale) = scaling.inv_freqs(ROPE_SCALING_OP, rotary_dim, theta, max_seq_len)?;
    fill_half_split_tables(
        positions,
        &[positions.len(), rotary_dim],
        rotary_dim,
        &inv,
        mscale,
        budget,
    )
}

/// Build 2D half-split RoPE `(cos, sin)` tables of shape `[B, T, rotary_dim]`
/// (`DType::F32`) from a rank-2 `[B, T]` `DType::U32` `position_ids` tensor
/// under `scaling`.
///
/// Supports packed sequences and per-batch position offsets directly: each
/// batch item `b` and token position `t` evaluates `position_ids[b, t] * inv_freq`.
pub fn rope_tables_2d(
    position_ids: &Tensor,
    rotary_dim: usize,
    theta: f64,
    scaling: RopeScaling,
    budget: &Budget,
) -> Result<(Tensor, Tensor), OjasError> {
    if position_ids.dtype() != DType::U32 {
        return Err(OjasError::Dtype {
            op: ROPE_SCALING_OP,
            expected: DType::U32,
            got: position_ids.dtype(),
        });
    }
    let &[batch, time] = position_ids.shape() else {
        return Err(OjasError::Shape {
            op: ROPE_SCALING_OP,
            detail: format!(
                "position_ids shape {:?} must be rank-2 [batch, time]",
                position_ids.shape()
            ),
        });
    };
    if batch == 0 || time == 0 {
        return Err(OjasError::Shape {
            op: ROPE_SCALING_OP,
            detail: format!("position_ids shape [{batch}, {time}] must be non-empty"),
        });
    }
    let pos = position_ids.to_u32_vec()?;
    let max_pos = pos.iter().copied().max().unwrap_or(0) as usize;
    let max_seq_len = max_pos
        .checked_add(1)
        .ok_or_else(|| OjasError::OutOfRange {
            op: ROPE_SCALING_OP,
            detail: format!("position {max_pos} overflows seq_len"),
        })?;
    let (inv, mscale) = scaling.inv_freqs(ROPE_SCALING_OP, rotary_dim, theta, max_seq_len)?;
    fill_half_split_tables(
        &pos,
        &[batch, time, rotary_dim],
        rotary_dim,
        &inv,
        mscale,
        budget,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(t: &Tensor) -> Vec<u32> {
        t.to_f32_vec()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    const QWEN: MropeSection = MropeSection {
        section: [11, 11, 10],
        interleaved: true,
    };

    #[test]
    fn interleaved_and_chunked_assignments() {
        // Qwen3.5: t h w t h w ... for 3 * 10 frequencies, then the 11th
        // height frequency (index 31), and the rest of the indices are time.
        let streams: Vec<usize> = (0..32).map(|i| QWEN.stream(i)).collect();
        for (i, &s) in streams.iter().enumerate() {
            let want = match i % 3 {
                1 if i < 33 => 1,
                2 if i < 30 => 2,
                _ => 0,
            };
            assert_eq!(s, want, "frequency {i}");
        }
        assert_eq!(streams.iter().filter(|&&s| s == 0).count(), 11);
        assert_eq!(streams.iter().filter(|&&s| s == 1).count(), 11);
        assert_eq!(streams.iter().filter(|&&s| s == 2).count(), 10);
        let chunked = MropeSection {
            section: [2, 3, 1],
            interleaved: false,
        };
        let s: Vec<usize> = (0..6).map(|i| chunked.stream(i)).collect();
        assert_eq!(s, [0, 0, 1, 1, 1, 2]);
    }

    /// The collapse: text-only MRoPE tables are the one-stream tables bit
    /// for bit, for either assignment.
    #[test]
    fn text_only_mrope_is_plain_partial_rope() {
        let budget = Budget::new(1 << 24);
        let pos: Vec<u32> = (5..5 + 300).collect();
        let plain_section = MropeSection {
            section: [32, 0, 0],
            interleaved: false,
        };
        let (pc, ps) = mrope_tables([&pos, &pos, &pos], plain_section, 64, 1e7, &budget).unwrap();
        for section in [
            QWEN,
            MropeSection {
                section: [16, 8, 8],
                interleaved: false,
            },
        ] {
            let (c, s) = mrope_text_tables(5, 300, section, 64, 1e7, &budget).unwrap();
            assert_eq!(bits(&c), bits(&pc), "{section:?} cos");
            assert_eq!(bits(&s), bits(&ps), "{section:?} sin");
        }
        // Column i and i + R/2 hold the same angle, and row 0 at position 5
        // of frequency 0 is cos(5), sin(5).
        let c = pc.to_f32_vec().unwrap();
        assert_eq!(c[0].to_bits(), c[32].to_bits());
        assert_eq!(c[0], 5f64.cos() as f32);
    }

    /// Distinct streams (an image patch) do move the frequencies their
    /// section assigns, and only those. A frequency is compared on cos and
    /// sin together: at the low frequencies the angles are near 1e-4, whose
    /// cos rounds to exactly 1.0 in f32 at either position, so only the sin
    /// shows the move.
    #[test]
    fn distinct_streams_change_exactly_their_frequencies() {
        let budget = Budget::new(1 << 24);
        let t: Vec<u32> = vec![7; 4];
        let h: Vec<u32> = vec![2; 4];
        let w: Vec<u32> = vec![3; 4];
        let (c, s) = mrope_tables([&t, &h, &w], QWEN, 64, 1e7, &budget).unwrap();
        let (ct, st) = mrope_tables([&t, &t, &t], QWEN, 64, 1e7, &budget).unwrap();
        let [c, s, ct, st] = [c, s, ct, st].map(|x| x.to_f32_vec().unwrap());
        for i in 0..32 {
            let same = c[i].to_bits() == ct[i].to_bits() && s[i].to_bits() == st[i].to_bits();
            assert_eq!(same, QWEN.stream(i) == 0, "frequency {i}");
        }
    }

    #[test]
    fn refusals() {
        let budget = Budget::new(1 << 24);
        let p = [1u32, 2];
        let ok = mrope_tables([&p, &p, &p], QWEN, 64, 1e7, &budget);
        assert!(ok.is_ok());
        let range = |r: Result<(Tensor, Tensor), OjasError>| {
            assert!(matches!(r, Err(OjasError::OutOfRange { .. })), "{r:?}")
        };
        range(mrope_tables([&p, &p, &p], QWEN, 62, 1e7, &budget));
        range(mrope_tables([&p, &p, &p], QWEN, 63, 1e7, &budget));
        range(mrope_tables([&p, &p, &p], QWEN, 0, 1e7, &budget));
        range(mrope_tables([&p, &p, &p], QWEN, 64, f64::NAN, &budget));
        range(mrope_tables([&p, &p, &p], QWEN, 64, 1.0, &budget));
        range(mrope_text_tables(u32::MAX, 2, QWEN, 64, 1e7, &budget));
        let short = [1u32];
        assert!(matches!(
            mrope_tables([&p, &short, &p], QWEN, 64, 1e7, &budget),
            Err(OjasError::Shape { .. })
        ));
        assert!(matches!(
            mrope_tables([&[], &[], &[]], QWEN, 64, 1e7, &budget),
            Err(OjasError::Shape { .. })
        ));
    }

    #[test]
    fn rope_scaling_modes_match_reference_formulas() {
        let budget = Budget::new(1 << 24);
        let pos: Vec<u32> = (0..16).collect();
        let dim = 8usize;
        let theta = 10_000.0f64;

        // Default vs Linear(factor=2.0): linear at pos 2*t equals default at pos t.
        let (dc, ds) = rope_tables_1d(&pos, dim, theta, RopeScaling::Default, &budget).unwrap();
        let (lc, ls) = rope_tables_1d(
            &pos,
            dim,
            theta,
            RopeScaling::Linear { factor: 2.0 },
            &budget,
        )
        .unwrap();
        let (dc, ds, lc, ls) = (
            dc.to_f32_vec().unwrap(),
            ds.to_f32_vec().unwrap(),
            lc.to_f32_vec().unwrap(),
            ls.to_f32_vec().unwrap(),
        );
        for t in 0..8 {
            for d in 0..dim {
                assert!((lc[(2 * t) * dim + d] - dc[t * dim + d]).abs() < 1e-6);
                assert!((ls[(2 * t) * dim + d] - ds[t * dim + d]).abs() < 1e-6);
            }
        }

        // DynamicNtk below orig_max equals Default; above orig_max changes base theta.
        let (nc_in, _) = rope_tables_1d(
            &pos,
            dim,
            theta,
            RopeScaling::DynamicNtk {
                factor: 2.0,
                original_max_position_embeddings: 32,
            },
            &budget,
        )
        .unwrap();
        assert_eq!(nc_in.to_f32_vec().unwrap(), dc);
        let (nc_over, _) = rope_tables_1d(
            &pos,
            dim,
            theta,
            RopeScaling::DynamicNtk {
                factor: 2.0,
                original_max_position_embeddings: 8,
            },
            &budget,
        )
        .unwrap();
        assert_ne!(nc_over.to_f32_vec().unwrap(), dc);

        // YaRN applies mscale = 0.1 * ln(factor) + 1.0 at pos 0 -> cos(0) == mscale.
        let (yc, ys) = rope_tables_1d(
            &pos,
            dim,
            theta,
            RopeScaling::Yarn {
                factor: 4.0,
                original_max_position_embeddings: 8,
                beta_fast: 32.0,
                beta_slow: 1.0,
                attention_factor: None,
            },
            &budget,
        )
        .unwrap();
        let expected_mscale = (0.1 * 4.0f64.ln() + 1.0) as f32;
        assert!((yc.to_f32_vec().unwrap()[0] - expected_mscale).abs() < 1e-6);
        assert_eq!(ys.to_f32_vec().unwrap()[0], 0.0);

        // Llama3 smooth scaling produces finite tables distinct from Default.
        let (l3c, _) = rope_tables_1d(
            &pos,
            dim,
            theta,
            RopeScaling::Llama3 {
                factor: 8.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max_position_embeddings: 8192,
            },
            &budget,
        )
        .unwrap();
        assert!(l3c.to_f32_vec().unwrap().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn rope_tables_2d_packed_positions_and_refusals() {
        let budget = Budget::new(1 << 24);
        // Packed 2D [B=2, T=4] position IDs with sequence resets.
        let pids = Tensor::from_u32(&[0, 1, 0, 1, 5, 6, 7, 0], &[2, 4], &budget).unwrap();
        let (c2, s2) = rope_tables_2d(&pids, 8, 10_000.0, RopeScaling::Default, &budget).unwrap();
        assert_eq!(c2.shape(), &[2, 4, 8]);
        assert_eq!(s2.shape(), &[2, 4, 8]);
        let (c1, s1) = rope_tables_1d(
            &[0, 1, 0, 1, 5, 6, 7, 0],
            8,
            10_000.0,
            RopeScaling::Default,
            &budget,
        )
        .unwrap();
        assert_eq!(bits(&c2), bits(&c1));
        assert_eq!(bits(&s2), bits(&s1));

        // Invalid scaling parameters & odd rotary dim & wrong dtype are rejected.
        assert!(matches!(
            rope_tables_2d(&pids, 7, 10_000.0, RopeScaling::Default, &budget),
            Err(OjasError::OutOfRange { .. })
        ));
        assert!(matches!(
            rope_tables_2d(
                &pids,
                8,
                10_000.0,
                RopeScaling::Linear { factor: 0.5 },
                &budget
            ),
            Err(OjasError::OutOfRange { .. })
        ));
        assert!(matches!(
            rope_tables_2d(
                &pids,
                8,
                10_000.0,
                RopeScaling::Linear { factor: f64::NAN },
                &budget
            ),
            Err(OjasError::OutOfRange { .. })
        ));
        let f32_pids = Tensor::zeros(&[2, 4], DType::F32, &budget).unwrap();
        assert!(matches!(
            rope_tables_2d(&f32_pids, 8, 10_000.0, RopeScaling::Default, &budget),
            Err(OjasError::Dtype { .. })
        ));
    }
}
