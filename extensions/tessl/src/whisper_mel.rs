//! Pure-Rust Whisper audio frontend: Slaney mel filterbank, periodic Hann
//! window, exact `f64` log-mel spectrogram reference, 30-second chunking, and
//! native macOS AudioToolbox 16 kHz decoding via [`crate::media::audio`].
//!
//! Matches OpenAI Whisper (`whisper/audio.py`) and HuggingFace
//! `WhisperFeatureExtractor` (`mel_scale="slaney"`, `norm="slaney"`,
//! `n_fft=400`, `hop_length=160`, `chunk_length=30`, `n_mels=80|128`).

use std::f64::consts::PI;
use std::path::Path;

use crate::media::audio::{decode_audio_file, AudioOptions};

/// Whisper target audio sample rate in Hz.
pub const SAMPLE_RATE: u32 = 16_000;
/// STFT window / DFT size in samples (25 ms at 16 kHz).
pub const N_FFT: usize = 400;
/// Number of real-FFT frequency bins (`N_FFT / 2 + 1`).
pub const N_FREQ_BINS: usize = N_FFT / 2 + 1;
/// STFT hop length in samples (10 ms at 16 kHz).
pub const HOP_LENGTH: usize = 160;
/// Duration of one Whisper encoder window in seconds.
pub const CHUNK_SECONDS: usize = 30;
/// Number of 16 kHz PCM samples in one 30-second chunk.
pub const CHUNK_SAMPLES: usize = SAMPLE_RATE as usize * CHUNK_SECONDS;
/// Number of log-mel frames per 30-second chunk (`CHUNK_SAMPLES / HOP_LENGTH`).
pub const N_FRAMES: usize = CHUNK_SAMPLES / HOP_LENGTH;
/// Reflect-padding width on each side for centered STFT (`N_FFT / 2`).
pub const PAD_SAMPLES: usize = N_FFT / 2;
/// Length of one reflect-padded 30-second chunk (`CHUNK_SAMPLES + 2 * PAD_SAMPLES`).
pub const PADDED_CHUNK_SAMPLES: usize = CHUNK_SAMPLES + 2 * PAD_SAMPLES;
/// Whisper encoder output frame rate after stride-2 conv stem (50 Hz = 20 ms/frame).
pub const ENCODER_FRAMES_PER_SECOND: f64 = 50.0;

/// Default maximum audio duration decoded by [`load_audio_16k`] (4 hours).
pub const DEFAULT_MAX_AUDIO_SECONDS: f64 = 14_400.0;

const SLANEY_F_SP: f64 = 200.0 / 3.0;
const SLANEY_MIN_LOG_HZ: f64 = 1000.0;
const SLANEY_MIN_LOG_MEL: f64 = SLANEY_MIN_LOG_HZ / SLANEY_F_SP; // 15.0

#[inline]
fn hz_to_mel_slaney(freq_hz: f64) -> f64 {
    if freq_hz >= SLANEY_MIN_LOG_HZ {
        let logstep = 6.4_f64.ln() / 27.0;
        SLANEY_MIN_LOG_MEL + (freq_hz / SLANEY_MIN_LOG_HZ).ln() / logstep
    } else {
        freq_hz / SLANEY_F_SP
    }
}

#[inline]
fn mel_to_hz_slaney(mel: f64) -> f64 {
    if mel >= SLANEY_MIN_LOG_MEL {
        let logstep = 6.4_f64.ln() / 27.0;
        SLANEY_MIN_LOG_HZ * (logstep * (mel - SLANEY_MIN_LOG_MEL)).exp()
    } else {
        SLANEY_F_SP * mel
    }
}

/// Compute a Slaney-normalized mel filterbank matrix in row-major `[n_mels, n_fft/2 + 1]`
/// layout with arbitrary parameters, matching `librosa.filters.mel(..., htk=False, norm="slaney")`.
pub fn slaney_mel_filterbank_params_f64(
    n_mels: usize,
    sample_rate: u32,
    n_fft: usize,
    f_min: f64,
    f_max: f64,
) -> Result<Vec<f64>, String> {
    if n_mels == 0 {
        return Err("whisper_mel: n_mels must be > 0".into());
    }
    if sample_rate == 0 {
        return Err("whisper_mel: sample_rate must be > 0".into());
    }
    if n_fft == 0 || !n_fft.is_multiple_of(2) {
        return Err(format!("whisper_mel: n_fft ({n_fft}) must be a positive even integer"));
    }
    let nyquist = f64::from(sample_rate) * 0.5;
    if !(f_min.is_finite() && f_max.is_finite()) || f_min < 0.0 || f_max <= f_min || f_max > nyquist {
        return Err(format!(
            "whisper_mel: invalid frequency bounds [{f_min}, {f_max}] for nyquist {nyquist}"
        ));
    }

    let n_bins = n_fft / 2 + 1;
    let total = n_mels
        .checked_mul(n_bins)
        .ok_or_else(|| "whisper_mel: filterbank dimensions overflow".to_string())?;

    let min_mel = hz_to_mel_slaney(f_min);
    let max_mel = hz_to_mel_slaney(f_max);
    let n_pts = n_mels + 2;
    let denom = (n_pts - 1) as f64;

    let mut mel_f = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let mel = min_mel + (max_mel - min_mel) * (i as f64) / denom;
        mel_f.push(mel_to_hz_slaney(mel));
    }

    let mut fft_freqs = Vec::with_capacity(n_bins);
    let bin_hz = f64::from(sample_rate) / (n_fft as f64);
    for k in 0..n_bins {
        fft_freqs.push((k as f64) * bin_hz);
    }

    let mut weights = vec![0.0_f64; total];
    for m in 0..n_mels {
        let f_left = mel_f[m];
        let f_center = mel_f[m + 1];
        let f_right = mel_f[m + 2];
        let d_left = f_center - f_left;
        let d_right = f_right - f_center;
        let span = f_right - f_left;
        if !(d_left > 0.0 && d_right > 0.0 && span > 0.0) {
            return Err(format!(
                "whisper_mel: degenerate mel triangle at band {m} ([{f_left}, {f_center}, {f_right}])"
            ));
        }
        let enorm = 2.0 / span;
        let row = &mut weights[m * n_bins..(m + 1) * n_bins];
        for (k, &freq) in fft_freqs.iter().enumerate() {
            let lower = (freq - f_left) / d_left;
            let upper = (f_right - freq) / d_right;
            let tri = lower.min(upper).max(0.0);
            row[k] = tri * enorm;
        }
    }

    Ok(weights)
}

/// Standard Whisper Slaney mel filterbank in `f64`, row-major `[n_mels, 201]`
/// (`sr = 16000`, `n_fft = 400`, `f_min = 0.0`, `f_max = 8000.0`).
/// Standard Whisper models use `n_mels = 80` (tiny..large-v2) or `n_mels = 128` (large-v3 / turbo).
pub fn slaney_mel_filterbank_f64(n_mels: usize) -> Result<Vec<f64>, String> {
    slaney_mel_filterbank_params_f64(n_mels, SAMPLE_RATE, N_FFT, 0.0, f64::from(SAMPLE_RATE) * 0.5)
}

/// Standard Whisper Slaney mel filterbank narrowed to `f32`, row-major `[n_mels, 201]`,
/// ready to upload to GPU `whisper_mel_log_norm_f32`.
pub fn slaney_mel_filterbank_f32(n_mels: usize) -> Result<Vec<f32>, String> {
    Ok(slaney_mel_filterbank_f64(n_mels)?
        .into_iter()
        .map(|v| v as f32)
        .collect())
}

/// Periodic Hann window of length [`N_FFT`] (`400`), matching `torch.hann_window(400, periodic=True)`.
pub fn periodic_hann_window_f64() -> [f64; N_FFT] {
    let mut w = [0.0_f64; N_FFT];
    let scale = 2.0 * PI / (N_FFT as f64);
    for (n, slot) in w.iter_mut().enumerate() {
        *slot = 0.5 * (1.0 - (scale * (n as f64)).cos());
    }
    w
}

/// Periodic Hann window of length [`N_FFT`] (`400`) in `f32`, ready to upload to GPU STFT.
pub fn periodic_hann_window_f32() -> [f32; N_FFT] {
    let w64 = periodic_hann_window_f64();
    let mut w32 = [0.0_f32; N_FFT];
    for (dst, &src) in w32.iter_mut().zip(w64.iter()) {
        *dst = src as f32;
    }
    w32
}

/// Fail-closed finiteness check over PCM samples.
pub fn validate_pcm_finite(pcm: &[f32]) -> Result<(), String> {
    for (i, &s) in pcm.iter().enumerate() {
        if !s.is_finite() {
            return Err(format!("whisper_mel: non-finite PCM sample {s} at index {i}"));
        }
    }
    Ok(())
}

/// Number of log-mel frames produced for `n_samples` of 16 kHz PCM after dropping the
/// final STFT frame (`stft[..., :-1]`), matching OpenAI Whisper.
#[inline]
pub fn stft_frame_count(n_samples: usize) -> usize {
    n_samples / HOP_LENGTH
}

/// 1D reflect padding matching `torch.nn.functional.pad(x, (pad, pad), mode="reflect")`.
///
/// Refuses non-finite samples and inputs with `pcm.len() <= pad`.
pub fn reflect_pad_1d(pcm: &[f32], pad: usize) -> Result<Vec<f32>, String> {
    validate_pcm_finite(pcm)?;
    if pad == 0 {
        return Ok(pcm.to_vec());
    }
    if pcm.len() <= pad {
        return Err(format!(
            "whisper_mel: cannot reflect-pad length {} by {pad} (need len > pad)",
            pcm.len()
        ));
    }
    let out_len = pcm
        .len()
        .checked_add(
            pad.checked_mul(2)
                .ok_or_else(|| "whisper_mel: pad size overflow".to_string())?,
        )
        .ok_or_else(|| "whisper_mel: padded length overflow".to_string())?;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..pad {
        out.push(pcm[pad - i]);
    }
    out.extend_from_slice(pcm);
    let last = pcm.len() - 1;
    for i in 0..pad {
        out.push(pcm[last - 1 - i]);
    }
    Ok(out)
}

/// Decode an audio/video file to 16 kHz mono `f32` PCM using native macOS AudioToolbox
/// ([`crate::media::audio::decode_audio_file`]).
///
/// Supports WAV, MP3, M4A/AAC, MP4, MOV, AIFF, CAF, FLAC, etc. Refuses empty or
/// non-finite PCM streams.
pub fn load_audio_16k(path: &Path) -> Result<Vec<f32>, String> {
    let opts = AudioOptions {
        sample_rate: SAMPLE_RATE,
        max_seconds: DEFAULT_MAX_AUDIO_SECONDS,
        ..AudioOptions::default()
    };
    load_audio_16k_with_options(path, &opts)
}

/// Like [`load_audio_16k`] with caller-supplied [`AudioOptions`].
/// `options.sample_rate` must equal [`SAMPLE_RATE`] (`16000`).
pub fn load_audio_16k_with_options(path: &Path, options: &AudioOptions) -> Result<Vec<f32>, String> {
    if options.sample_rate != SAMPLE_RATE {
        return Err(format!(
            "whisper_mel: AudioOptions.sample_rate must be {SAMPLE_RATE} Hz, got {}",
            options.sample_rate
        ));
    }
    let decoded = decode_audio_file(path, options).map_err(|e| format!("whisper_mel: {e}"))?;
    if decoded.samples.is_empty() {
        return Err(format!("whisper_mel: {} decoded to 0 samples", path.display()));
    }
    validate_pcm_finite(&decoded.samples)?;
    Ok(decoded.samples)
}

/// Extract one 30-second chunk (`480_000` samples) starting at `seek_sample`, zero-padding
/// the tail if fewer than 30 seconds remain.
///
/// Refuses `seek_sample > pcm.len()` and any non-finite sample in the copied window.
pub fn chunk_pcm_30s(pcm: &[f32], seek_sample: usize) -> Result<Vec<f32>, String> {
    if seek_sample > pcm.len() {
        return Err(format!(
            "whisper_mel: seek_sample ({seek_sample}) exceeds pcm length ({})",
            pcm.len()
        ));
    }
    let avail = (pcm.len() - seek_sample).min(CHUNK_SAMPLES);
    let slice = &pcm[seek_sample..seek_sample + avail];
    validate_pcm_finite(slice)?;
    let mut chunk = vec![0.0_f32; CHUNK_SAMPLES];
    chunk[..avail].copy_from_slice(slice);
    Ok(chunk)
}

/// Extract one 30-second chunk at `seek_sample` and reflect-pad it by [`PAD_SAMPLES`] (`200`)
/// on both ends (`480_400` samples total), ready for direct upload to the GPU STFT/log-mel kernel.
pub fn prepare_chunk_padded_30s(pcm: &[f32], seek_sample: usize) -> Result<Vec<f32>, String> {
    let chunk = chunk_pcm_30s(pcm, seek_sample)?;
    reflect_pad_1d(&chunk, PAD_SAMPLES)
}

/// Precomputed mixed-radix (`16 x 25 = 400`) DFT tables in `f64`.
///
/// Factoring `n = 16 * n1 + n2` (`n1 in 0..25`, `n2 in 0..16`) and
/// `k = 25 * k1 + k2` (`k1 in 0..16`, `k2 in 0..25`) reduces each 400-pt frame
/// from 80,400 complex ops to ~16,400 while remaining exact to `~1e-14` vs
/// the direct O(N^2) DFT.
struct Dft400Tables {
    // 25-point DFT matrix: [k2 * 25 + n1]
    cos25: [f64; 25 * 25],
    sin25: [f64; 25 * 25],
    // Twiddle exp(-i * 2*pi * n2 * k2 / 400): [n2 * 25 + k2]
    tw_cos: [f64; 16 * 25],
    tw_sin: [f64; 16 * 25],
    // 16-point DFT matrix: [k1 * 16 + n2]
    cos16: [f64; 16 * 16],
    sin16: [f64; 16 * 16],
}

impl Dft400Tables {
    fn new() -> Self {
        let mut cos25 = [0.0_f64; 25 * 25];
        let mut sin25 = [0.0_f64; 25 * 25];
        for k2 in 0..25 {
            for n1 in 0..25 {
                let angle = -2.0 * PI * ((k2 * n1) as f64) / 25.0;
                cos25[k2 * 25 + n1] = angle.cos();
                sin25[k2 * 25 + n1] = angle.sin();
            }
        }

        let mut tw_cos = [0.0_f64; 16 * 25];
        let mut tw_sin = [0.0_f64; 16 * 25];
        for n2 in 0..16 {
            for k2 in 0..25 {
                let angle = -2.0 * PI * ((n2 * k2) as f64) / 400.0;
                tw_cos[n2 * 25 + k2] = angle.cos();
                tw_sin[n2 * 25 + k2] = angle.sin();
            }
        }

        let mut cos16 = [0.0_f64; 16 * 16];
        let mut sin16 = [0.0_f64; 16 * 16];
        for k1 in 0..16 {
            for n2 in 0..16 {
                let angle = -2.0 * PI * ((k1 * n2) as f64) / 16.0;
                cos16[k1 * 16 + n2] = angle.cos();
                sin16[k1 * 16 + n2] = angle.sin();
            }
        }

        Self {
            cos25,
            sin25,
            tw_cos,
            tw_sin,
            cos16,
            sin16,
        }
    }

    /// Compute power spectrum `|X[k]|^2` for `k = 0..201` of a 400-sample real frame.
    fn power_spectrum(&self, frame: &[f64; N_FFT], power_out: &mut [f64; N_FREQ_BINS]) {
        // Stage 1: 16 independent 25-point real-input DFTs + twiddle multiply.
        // Stored as [k2][n2] so Stage 2 reads contiguously over n2 in 0..16.
        let mut mid_re = [[0.0_f64; 16]; 25];
        let mut mid_im = [[0.0_f64; 16]; 25];

        for n2 in 0..16 {
            let mut x_col = [0.0_f64; 25];
            for (n1, slot) in x_col.iter_mut().enumerate() {
                *slot = frame[16 * n1 + n2];
            }
            for k2 in 0..25 {
                let base = k2 * 25;
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                for (n1, &xv) in x_col.iter().enumerate() {
                    re += xv * self.cos25[base + n1];
                    im += xv * self.sin25[base + n1];
                }
                let tw_idx = n2 * 25 + k2;
                let tc = self.tw_cos[tw_idx];
                let ts = self.tw_sin[tw_idx];
                mid_re[k2][n2] = re * tc - im * ts;
                mid_im[k2][n2] = re * ts + im * tc;
            }
        }

        // Stage 2: for each k = 25 * k1 + k2 <= 200 (k1 in 0..=8), compute the k1 bin of the 16-pt DFT.
        for k1 in 0..=8 {
            let c16_base = k1 * 16;
            let k2_limit = if k1 == 8 { 1 } else { 25 }; // 25 * 8 + 0 = 200
            for k2 in 0..k2_limit {
                let mre = &mid_re[k2];
                let mim = &mid_im[k2];
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                for n2 in 0..16 {
                    let c = self.cos16[c16_base + n2];
                    let s = self.sin16[c16_base + n2];
                    re += mre[n2] * c - mim[n2] * s;
                    im += mre[n2] * s + mim[n2] * c;
                }
                power_out[25 * k1 + k2] = re * re + im * im;
            }
        }
    }
}

/// Exact `f64` reference log-mel spectrogram matching OpenAI Whisper (`whisper/audio.py`).
///
/// Steps:
/// 1. Validate all input PCM samples are finite, `n_mels > 0`, `pcm_16k.len() > 200`,
///    and `n_frames = pcm_16k.len() / 160 > 0`.
/// 2. Reflect-pad `pcm_16k` by `200` samples on both ends.
/// 3. For each frame `t in 0..n_frames` (dropping the last STFT frame, yielding `3000`
///    frames for a 30s `480_000`-sample chunk): multiply by the periodic 400-pt Hann
///    window and compute the exact `f64` 400-pt DFT power spectrum `|X[t, k]|^2` (`k = 0..201`).
/// 4. Project against the `[n_mels, 201]` Slaney mel filterbank.
/// 5. Apply `log10(max(val, 1e-10))`, clamp to `max(x, global_max - 8.0)`, and normalize
///    via `(x + 4.0) / 4.0`.
///
/// Returns row-major `[n_mels, n_frames]`.
pub fn log_mel_spectrogram_f64(pcm_16k: &[f32], n_mels: usize) -> Result<Vec<f64>, String> {
    if n_mels == 0 {
        return Err("whisper_mel: n_mels must be > 0".into());
    }
    let n_frames = stft_frame_count(pcm_16k.len());
    if n_frames == 0 {
        return Err(format!(
            "whisper_mel: pcm length {} is shorter than one hop ({HOP_LENGTH})",
            pcm_16k.len()
        ));
    }
    let padded = reflect_pad_1d(pcm_16k, PAD_SAMPLES)?;
    let window = periodic_hann_window_f64();
    let filterbank = slaney_mel_filterbank_f64(n_mels)?;
    let dft = Dft400Tables::new();

    // Precompute non-zero bin span per mel row for fast, bit-identical dot products.
    let mut mel_spans = Vec::with_capacity(n_mels);
    for m in 0..n_mels {
        let row = &filterbank[m * N_FREQ_BINS..(m + 1) * N_FREQ_BINS];
        let first = row.iter().position(|&v| v > 0.0).unwrap_or(0);
        let last = row.iter().rposition(|&v| v > 0.0).map_or(first, |idx| idx + 1);
        mel_spans.push((first, last));
    }

    let total = n_mels
        .checked_mul(n_frames)
        .ok_or_else(|| "whisper_mel: output spectrogram size overflow".to_string())?;
    let mut out = vec![0.0_f64; total];
    let mut windowed = [0.0_f64; N_FFT];
    let mut power = [0.0_f64; N_FREQ_BINS];
    let mut global_max = f64::NEG_INFINITY;

    for t in 0..n_frames {
        let start = t * HOP_LENGTH;
        for ((dst, &p), &w) in windowed.iter_mut().zip(&padded[start..start + N_FFT]).zip(&window) {
            *dst = f64::from(p) * w;
        }
        dft.power_spectrum(&windowed, &mut power);

        for (m, &(k_start, k_end)) in mel_spans.iter().enumerate() {
            let row = &filterbank[m * N_FREQ_BINS..(m + 1) * N_FREQ_BINS];
            let mut acc = 0.0_f64;
            for (&r, &p) in row[k_start..k_end].iter().zip(&power[k_start..k_end]) {
                acc += r * p;
            }
            let log_val = acc.max(1e-10_f64).log10();
            if log_val > global_max {
                global_max = log_val;
            }
            out[m * n_frames + t] = log_val;
        }
    }

    let floor = global_max - 8.0;
    for v in &mut out {
        *v = (v.max(floor) + 4.0) * 0.25;
    }
    Ok(out)
}
