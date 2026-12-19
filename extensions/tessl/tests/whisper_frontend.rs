#![cfg(target_os = "macos")]

//! Device-free tests for the pure-Rust Whisper frontend:
//! - `whisper_mel`: Slaney mel filterbank, periodic Hann window, exact f64 log-mel
//!   spectrogram (verified against naive O(N^2) DFT), 30s chunking, WAV AudioToolbox decode,
//!   and NaN/Inf fail-closed refusal.
//! - `whisper_tok`: GPT-2 byte-level BPE round-trip, merge priority, special/language/timestamp
//!   tokens, `non_speech_tokens`, `split_tokens_on_unicode`, `split_tokens_on_spaces`.
//! - `whisper_align`: built-in & JSON `alignment_heads`, `normalize_median_mean`, monotonic
//!   DTW recovery, `align_words` punctuation merging & anomaly clamping, HyperFrames
//!   `GROUPS` JSON & `caption-skin.html` rendering, SRT, VTT, and Whisper JSON formatters.

use std::f64::consts::PI;

use tessl::io::json::{self, JsonValue};
use tessl::whisper_align::{
    align_words, alignment_heads_for_dims, builtin_alignment_heads, dtw, format_hyperframes_json, format_srt,
    format_srt_from_groups, format_vtt, format_vtt_from_groups, format_whisper_json, group_words_for_captions,
    normalize_median_mean, parse_alignment_heads_json, render_hyperframes_html, resolve_alignment_heads, AlignOptions,
    CaptionGroupOptions, TranscriptSegment, WordTimestamp, DEFAULT_MEDFILT_WIDTH,
};
use tessl::whisper_mel::{
    chunk_pcm_30s, load_audio_16k, log_mel_spectrogram_f64, periodic_hann_window_f32, periodic_hann_window_f64,
    prepare_chunk_padded_30s, reflect_pad_1d, slaney_mel_filterbank_f32, slaney_mel_filterbank_f64,
    slaney_mel_filterbank_params_f64, stft_frame_count, CHUNK_SAMPLES, HOP_LENGTH, N_FFT, N_FRAMES, N_FREQ_BINS,
    PADDED_CHUNK_SAMPLES, PAD_SAMPLES, SAMPLE_RATE,
};
use tessl::whisper_tok::{normalize_language_code, WhisperTokenizer};

// ===========================================================================
// 1. whisper_mel tests
// ===========================================================================

#[test]
fn slaney_mel_filterbank_properties_80_and_128() {
    for n_mels in [80usize, 128usize] {
        let fb64 = slaney_mel_filterbank_f64(n_mels).expect("filterbank f64");
        let fb32 = slaney_mel_filterbank_f32(n_mels).expect("filterbank f32");
        assert_eq!(fb64.len(), n_mels * N_FREQ_BINS);
        assert_eq!(fb32.len(), n_mels * N_FREQ_BINS);

        for (i, (&v64, &v32)) in fb64.iter().zip(fb32.iter()).enumerate() {
            assert!(v64.is_finite() && v64 >= 0.0, "n_mels={n_mels} idx={i} val={v64}");
            assert!((v64 - f64::from(v32)).abs() <= 1e-6, "f32 cast drift at {i}");
        }

        // Every mel band has strictly positive total weight and its peak frequency
        // increases monotonically with band index.
        let mut prev_peak_bin = 0usize;
        for m in 0..n_mels {
            let row = &fb64[m * N_FREQ_BINS..(m + 1) * N_FREQ_BINS];
            let sum: f64 = row.iter().sum();
            assert!(sum > 0.0, "n_mels={n_mels} band {m} is all zeros");
            let (peak_bin, _) = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .expect("non-empty row");
            assert!(
                peak_bin >= prev_peak_bin,
                "n_mels={n_mels} band {m} peak_bin {peak_bin} < prev {prev_peak_bin}"
            );
            prev_peak_bin = peak_bin;
        }
    }

    // Exact Slaney area normalization check: for 80 mels at sr=16000, n_fft=400 (df=40 Hz),
    // the discrete integral sum(w) * df approximates 1.0 across well-resolved bands (m >= 20).
    let fb80 = slaney_mel_filterbank_f64(80).unwrap();
    let df = f64::from(SAMPLE_RATE) / (N_FFT as f64); // 40.0 Hz
    for m in 20..78 {
        let area: f64 = fb80[m * N_FREQ_BINS..(m + 1) * N_FREQ_BINS].iter().sum::<f64>() * df;
        assert!(
            (area - 1.0).abs() < 0.08,
            "band {m} Slaney area = {area} (expected ~1.0)"
        );
    }

    // Independent closed-form spot-check on mel band 0 (linear region below 1000 Hz):
    // f_min = 0 -> mel 0; f_max = 8000 -> mel = 15 + 27 * ln(8) / ln(6.4).
    let max_mel = 15.0 + 27.0 * 8.0_f64.ln() / 6.4_f64.ln();
    let f1 = (200.0 / 3.0) * (max_mel / 81.0);
    let f2 = (200.0 / 3.0) * (2.0 * max_mel / 81.0);
    // Bin k = 1 is at 40 Hz (between f1 ~ 37.24 Hz and f2 ~ 74.48 Hz).
    let expected_m0_k1 = ((f2 - 40.0) / (f2 - f1)) * (2.0 / f2);
    assert!(
        (fb80[1] - expected_m0_k1).abs() < 1e-14,
        "fb80[0, 1]={} vs closed form {expected_m0_k1}",
        fb80[1]
    );
}

#[test]
fn slaney_mel_filterbank_refuses_invalid_params() {
    assert!(slaney_mel_filterbank_f64(0).is_err());
    assert!(slaney_mel_filterbank_params_f64(80, 0, 400, 0.0, 8000.0).is_err());
    assert!(slaney_mel_filterbank_params_f64(80, 16000, 401, 0.0, 8000.0).is_err());
    assert!(slaney_mel_filterbank_params_f64(80, 16000, 400, 5000.0, 5000.0).is_err());
    assert!(slaney_mel_filterbank_params_f64(80, 16000, 400, 0.0, 8001.0).is_err());
    assert!(slaney_mel_filterbank_params_f64(80, 16000, 400, f64::NAN, 8000.0).is_err());
}

#[test]
fn periodic_hann_window_exact_values() {
    let w64 = periodic_hann_window_f64();
    let w32 = periodic_hann_window_f32();
    assert_eq!(w64.len(), N_FFT);
    assert!((w64[0] - 0.0).abs() < 1e-15);
    assert!((w64[N_FFT / 2] - 1.0).abs() < 1e-15);
    // Periodic property: w[N - 1] == w[1] > 0 (unlike symmetric Hann where w[N - 1] == 0).
    assert!(w64[1] > 0.0);
    assert!((w64[N_FFT - 1] - w64[1]).abs() < 1e-15);
    for (a, b) in w64.iter().zip(w32.iter()) {
        assert!((a - f64::from(*b)).abs() <= 1e-6);
    }
}

/// Independent naive O(N^2) STFT + Slaney log-mel oracle to verify our factored 16x25 DFT.
fn naive_log_mel_oracle(pcm: &[f32], n_mels: usize) -> Vec<f64> {
    let n_frames = pcm.len() / HOP_LENGTH;
    let padded = reflect_pad_1d(pcm, PAD_SAMPLES).unwrap();
    let win = periodic_hann_window_f64();
    let fb = slaney_mel_filterbank_f64(n_mels).unwrap();
    let mut out = vec![0.0_f64; n_mels * n_frames];
    let mut gmax = f64::NEG_INFINITY;

    for t in 0..n_frames {
        let base = t * HOP_LENGTH;
        let mut power = [0.0_f64; N_FREQ_BINS];
        for (k, p_slot) in power.iter_mut().enumerate() {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (n, (&p, &w)) in padded[base..base + N_FFT].iter().zip(&win).enumerate() {
                let x = f64::from(p) * w;
                let angle = -2.0 * PI * ((k * n) as f64) / (N_FFT as f64);
                re += x * angle.cos();
                im += x * angle.sin();
            }
            *p_slot = re * re + im * im;
        }
        for m in 0..n_mels {
            let mut acc = 0.0_f64;
            for (&f, &p) in fb[m * N_FREQ_BINS..(m + 1) * N_FREQ_BINS].iter().zip(&power) {
                acc += f * p;
            }
            let lv = acc.max(1e-10).log10();
            gmax = gmax.max(lv);
            out[m * n_frames + t] = lv;
        }
    }
    for v in &mut out {
        *v = (v.max(gmax - 8.0) + 4.0) * 0.25;
    }
    out
}

#[test]
fn log_mel_matches_naive_dft_oracle_and_clamps_dynamic_range() {
    // 10 frames (1600 samples = 0.1s) of multi-tone signal.
    let n_samples = 1600usize;
    let pcm: Vec<f32> = (0..n_samples)
        .map(|i| {
            let t = (i as f64) / f64::from(SAMPLE_RATE);
            (0.5 * (2.0 * PI * 440.0 * t).sin()
                + 0.3 * (2.0 * PI * 1850.0 * t).sin()
                + 0.2 * (2.0 * PI * 5200.0 * t).cos()) as f32
        })
        .collect();

    let fast = log_mel_spectrogram_f64(&pcm, 80).expect("log_mel 80");
    let oracle = naive_log_mel_oracle(&pcm, 80);
    assert_eq!(fast.len(), 80 * stft_frame_count(n_samples));
    let max_err = fast
        .iter()
        .zip(oracle.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_err < 1e-11,
        "factored 400-pt DFT drifted from naive O(N^2) oracle by {max_err}"
    );

    // Silence: log10(1e-10) = -10.0 -> (-10.0 + 4.0) / 4.0 = -1.5 everywhere.
    let silence = vec![0.0_f32; 1600];
    let mel_sil = log_mel_spectrogram_f64(&silence, 80).unwrap();
    for &v in &mel_sil {
        assert!((v - (-1.5)).abs() < 1e-12, "silence mel value {v} != -1.5");
    }

    // Dynamic range clamping: loud burst followed by silence must have (max - min) <= 2.0.
    let mut burst = vec![0.0_f32; 3200];
    for (i, slot) in burst.iter_mut().take(800).enumerate() {
        *slot = (2.0 * PI * 1000.0 * (i as f64) / 16000.0).sin() as f32;
    }
    let mel_burst = log_mel_spectrogram_f64(&burst, 128).unwrap();
    let max_v = mel_burst.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let min_v = mel_burst.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(
        (max_v - min_v) <= 2.0 + 1e-12,
        "dynamic range exceeded 8 dB / 4 = 2.0: max={max_v}, min={min_v}"
    );
}

#[test]
fn chunk_and_reflect_pad_30s_and_nan_refusal() {
    // Short 1s PCM -> 30s zero-padded chunk + 480_400 reflect-padded chunk.
    let short_pcm: Vec<f32> = (0..16_000).map(|i| ((i % 97) as f32) * 0.01).collect();
    let chunk = chunk_pcm_30s(&short_pcm, 0).expect("chunk 30s");
    assert_eq!(chunk.len(), CHUNK_SAMPLES);
    assert_eq!(&chunk[..16_000], &short_pcm[..]);
    assert!(chunk[16_000..].iter().all(|&x| x == 0.0));

    let padded = prepare_chunk_padded_30s(&short_pcm, 0).expect("padded 30s");
    assert_eq!(padded.len(), PADDED_CHUNK_SAMPLES);
    // Reflect symmetry around index 0: padded[0] == chunk[200], padded[199] == chunk[1], padded[200] == chunk[0].
    assert_eq!(padded[0], chunk[PAD_SAMPLES]);
    assert_eq!(padded[PAD_SAMPLES - 1], chunk[1]);
    assert_eq!(padded[PAD_SAMPLES], chunk[0]);
    assert_eq!(padded[PAD_SAMPLES + CHUNK_SAMPLES], chunk[CHUNK_SAMPLES - 2]);
    assert_eq!(stft_frame_count(CHUNK_SAMPLES), N_FRAMES);

    // Non-finite refusals.
    let mut bad_nan = vec![0.0_f32; 1600];
    bad_nan[777] = f32::NAN;
    assert!(log_mel_spectrogram_f64(&bad_nan, 80).is_err());
    assert!(reflect_pad_1d(&bad_nan, PAD_SAMPLES).is_err());
    assert!(chunk_pcm_30s(&bad_nan, 0).is_err());
    assert!(prepare_chunk_padded_30s(&bad_nan, 0).is_err());

    let mut bad_inf = vec![0.0_f32; 1600];
    bad_inf[42] = f32::INFINITY;
    assert!(log_mel_spectrogram_f64(&bad_inf, 80).is_err());

    // Out-of-bounds seek_sample and too-short reflect pad refused.
    assert!(chunk_pcm_30s(&short_pcm, short_pcm.len() + 1).is_err());
    assert!(reflect_pad_1d(&[0.0_f32; PAD_SAMPLES], PAD_SAMPLES).is_err());
}

#[test]
fn load_audio_16k_decodes_valid_wav_file() {
    // Write a minimal 16 kHz mono 16-bit PCM WAV (0.1s = 1600 samples) to temp dir.
    let n_samples: u32 = 1600;
    let data_bytes = n_samples * 2;
    let riff_size = 36 + data_bytes;
    let mut wav = Vec::with_capacity((44 + data_bytes) as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    wav.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes()); // byte rate
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..n_samples {
        let s = (0.5 * (2.0 * PI * 440.0 * f64::from(i) / f64::from(SAMPLE_RATE)).sin() * 32767.0).round() as i16;
        wav.extend_from_slice(&s.to_le_bytes());
    }

    let path = std::env::temp_dir().join(format!("tessl-whisper-mel-test-{}.wav", std::process::id()));
    std::fs::write(&path, &wav).expect("write temp wav");
    let decoded = load_audio_16k(&path);
    let _ = std::fs::remove_file(&path);

    let pcm = decoded.expect("decode wav via AudioToolbox");
    assert_eq!(pcm.len(), n_samples as usize);
    assert!(pcm.iter().all(|s| s.is_finite()));
    let peak = pcm.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
    assert!((peak - 0.5).abs() < 0.01, "expected ~0.5 peak amplitude, got {peak}");
}

// ===========================================================================
// 2. whisper_tok tests
// ===========================================================================

/// Build a self-contained synthetic Whisper `tokenizer.json` containing all 256 GPT-2
/// byte tokens, realistic BPE merges (both string and pair forms), and Whisper special +
/// language + timestamp tokens.
fn build_synthetic_whisper_tokenizer_json(multilingual: bool, use_array_merges: bool) -> String {
    // Replicate GPT-2 byte-to-unicode mapping to populate the 256 base byte tokens.
    let mut b2u = ['\0'; 256];
    let mut present = [false; 256];
    for b in 33u8..=126 {
        b2u[b as usize] = b as char;
        present[b as usize] = true;
    }
    for b in 161u8..=172 {
        b2u[b as usize] = b as char;
        present[b as usize] = true;
    }
    for b in 174u8..=255 {
        b2u[b as usize] = b as char;
        present[b as usize] = true;
    }
    let mut n = 0u32;
    for (b, &is_present) in present.iter().enumerate() {
        if !is_present {
            b2u[b] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }

    let mut vocab: Vec<(String, u32)> = Vec::new();
    for (id, &ch) in b2u.iter().enumerate() {
        vocab.push((ch.to_string(), id as u32));
    }

    // Add merged BPE tokens starting at ID 256.
    // Note: space (0x20) maps to 'Ġ' (U+0120).
    let merges_spec: &[(&str, &str)] = &[
        ("h", "e"),
        ("he", "l"),
        ("hel", "l"),
        ("hell", "o"),
        ("Ġ", "w"),
        ("Ġw", "o"),
        ("Ġwo", "r"),
        ("Ġwor", "l"),
        ("Ġworl", "d"),
        ("'", "s"),
        ("Ġ", "-"),
        ("Ġ", "'"),
        ("Ġ", "["),
        ("Ġ", "t"),
        ("Ġt", "e"),
        ("Ġte", "s"),
        ("Ġtes", "t"),
    ];
    let mut next_id = 256u32;
    for &(a, b) in merges_spec {
        vocab.push((format!("{a}{b}"), next_id));
        next_id += 1;
    }

    // Helper to JSON-escape a string.
    let esc = |s: &str| -> String {
        let mut out = String::from("\"");
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out.push('"');
        out
    };

    let mut added: Vec<(u32, String, bool)> = Vec::new();
    let eot_id = next_id;
    added.push((eot_id, "<|endoftext|>".into(), true));
    next_id += 1;
    let sot_id = next_id;
    added.push((sot_id, "<|startoftranscript|>".into(), true));
    next_id += 1;

    if multilingual {
        for lang in ["en", "zh", "de", "es", "fr", "ja", "yue"] {
            added.push((next_id, format!("<|{lang}|>"), true));
            next_id += 1;
        }
        added.push((next_id, "<|translate|>".into(), true));
        next_id += 1;
        added.push((next_id, "<|transcribe|>".into(), true));
        next_id += 1;
    }
    added.push((next_id, "<|startoflm|>".into(), true));
    next_id += 1;
    added.push((next_id, "<|startofprev|>".into(), true));
    next_id += 1;
    added.push((next_id, "<|nospeech|>".into(), true));
    next_id += 1;
    added.push((next_id, "<|notimestamps|>".into(), true));
    next_id += 1;

    // Add 1501 timestamp tokens <|0.00|> .. <|30.00|>.
    for step in 0..=1500u32 {
        let secs = f64::from(step) * 0.02;
        added.push((next_id, format!("<|{secs:.2}|>"), true));
        next_id += 1;
    }

    let mut json = String::from("{\"model\":{\"type\":\"BPE\",\"vocab\":{");
    for (i, (tok, id)) in vocab.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        json.push_str(&format!("{}:{id}", esc(tok)));
    }
    json.push_str("},\"merges\":[");
    for (i, &(a, b)) in merges_spec.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        if use_array_merges {
            json.push_str(&format!("[{},{}]", esc(a), esc(b)));
        } else {
            json.push_str(&esc(&format!("{a} {b}")));
        }
    }
    json.push_str("]},\"added_tokens\":[");
    for (i, (id, content, special)) in added.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        json.push_str(&format!(
            "{{\"id\":{id},\"content\":{},\"special\":{special}}}",
            esc(content)
        ));
    }
    json.push_str("]}");
    json
}

#[test]
fn tokenizer_bpe_roundtrip_specials_and_languages() {
    for use_array_merges in [false, true] {
        let json_text = build_synthetic_whisper_tokenizer_json(true, use_array_merges);
        let tok = WhisperTokenizer::from_json(&json_text).expect("parse tokenizer");
        assert!(tok.is_multilingual());

        // BPE merges should collapse "hello" and " world" and "'s" into single tokens!
        let ids = tok.encode("hello world's test").expect("encode");
        assert_eq!(
            ids.len(),
            4,
            "expected 4 merged tokens for 'hello world's test', got {ids:?}"
        );
        assert_eq!(tok.decode(&ids, true), "hello world's test");

        // Multi-byte UTF-8 round-trip (accents, CJK, 4-byte emoji).
        let unicode_text = "café 日本語 🚀! 42";
        let u_ids = tok.encode(unicode_text).expect("encode unicode");
        assert_eq!(tok.decode(&u_ids, true), unicode_text);

        // Special token accessors & timestamp math.
        assert!(tok.is_special(tok.sot()));
        assert!(tok.is_special(tok.eot()));
        assert!(tok.transcribe().is_some());
        assert!(tok.translate().is_some());
        assert!(tok.no_speech().is_some());
        assert!(tok.start_of_lm().is_some());
        assert!(tok.start_of_prev().is_some());

        let t0 = tok.timestamp_begin();
        let t_end = tok.timestamp_end();
        assert_eq!(t_end - t0, 1500);
        assert!(tok.is_timestamp(t0));
        assert!(tok.is_timestamp(t_end));
        assert!(!tok.is_timestamp(t0 - 1));
        assert!((tok.timestamp_seconds(t0).unwrap() - 0.0).abs() < 1e-12);
        assert!((tok.timestamp_seconds(t0 + 75).unwrap() - 1.50).abs() < 1e-12);
        assert!((tok.timestamp_seconds(t_end).unwrap() - 30.0).abs() < 1e-12);

        // Language aliases & SOT sequence.
        assert_eq!(normalize_language_code("Castilian"), Some("es"));
        assert_eq!(normalize_language_code("Mandarin"), Some("zh"));
        assert_eq!(normalize_language_code("<|YUE|>"), Some("yue"));
        assert_eq!(tok.language_token("English"), tok.language_token("en"));
        assert_eq!(tok.language_token("cantonese"), tok.language_token("yue"));

        let sot_seq = tok.sot_sequence(Some("Spanish"), false, true).unwrap();
        assert_eq!(
            sot_seq,
            vec![tok.sot(), tok.language_token("es").unwrap(), tok.transcribe().unwrap()]
        );
        let sot_no_ts = tok.sot_sequence(Some("en"), true, false).unwrap();
        assert_eq!(
            sot_no_ts,
            vec![
                tok.sot(),
                tok.language_token("en").unwrap(),
                tok.translate().unwrap(),
                tok.no_timestamps()
            ]
        );

        // decode vs decode_with_timestamps.
        let with_ts = vec![tok.sot(), t0 + 10, ids[0], t0 + 50, tok.eot()];
        assert_eq!(tok.decode(&with_ts, true), "hello");
        assert_eq!(tok.decode_with_timestamps(&with_ts), "<|0.20|>hello<|1.00|>");

        // non_speech_tokens suppresses symbols & spaced hyphens/apostrophes, not normal words or bare '-'.
        let suppress = tok.non_speech_tokens();
        let spaced_hyphen = tok.encode(" -").unwrap()[0];
        let bare_hyphen = tok.encode("-").unwrap()[0];
        let bracket = tok.encode("[").unwrap()[0];
        assert!(suppress.contains(&spaced_hyphen));
        assert!(suppress.contains(&bracket));
        assert!(!suppress.contains(&bare_hyphen));
        assert!(!suppress.contains(&ids[0]));
    }

    // English-only tokenizer refuses non-English and translate.
    let en_tok = WhisperTokenizer::from_json(&build_synthetic_whisper_tokenizer_json(false, false)).unwrap();
    assert!(!en_tok.is_multilingual());
    assert_eq!(
        en_tok.sot_sequence(Some("en"), false, true).unwrap(),
        vec![en_tok.sot()]
    );
    assert!(en_tok.sot_sequence(Some("es"), false, true).is_err());
    assert!(en_tok.sot_sequence(Some("en"), true, true).is_err());
}

#[test]
fn tokenizer_word_splitting_unicode_and_spaces() {
    let tok = WhisperTokenizer::from_json(&build_synthetic_whisper_tokenizer_json(true, false)).unwrap();

    // 4-byte emoji '🚀' (F0 9F 9A 80) spans 4 single-byte tokens in our synthetic vocab;
    // split_tokens_on_unicode must reassemble all 4 bytes into ONE word!
    let emoji_ids = tok.encode("🚀").unwrap();
    assert_eq!(emoji_ids.len(), 4);
    let (u_words, u_toks) = tok.split_tokens_on_unicode(&emoji_ids);
    assert_eq!(u_words, vec!["🚀".to_string()]);
    assert_eq!(u_toks, vec![emoji_ids]);

    // Space splitting keeps subwords glued to their word and splits punctuation cleanly.
    let sent_ids = tok.encode("hello world, test!").unwrap();
    let (s_words, s_toks) = tok.split_tokens_on_spaces(&sent_ids);
    assert_eq!(s_words, vec!["hello", " world", ",", " test", "!"]);
    let flattened: Vec<u32> = s_toks.into_iter().flatten().collect();
    assert_eq!(flattened, sent_ids);

    // Space-less languages dispatch to unicode splitting; English dispatches to space splitting.
    let cjk_ids = tok.encode("日本").unwrap();
    let (zh_words, _) = tok.split_to_word_tokens(&cjk_ids, Some("zh"));
    assert_eq!(zh_words, vec!["日", "本"]);
    let (en_words, _) = tok.split_to_word_tokens(&sent_ids, Some("en"));
    assert_eq!(en_words, vec!["hello", " world", ",", " test", "!"]);
}

#[test]
fn tokenizer_refuses_malformed_json() {
    assert!(WhisperTokenizer::from_json("{}").is_err());
    assert!(WhisperTokenizer::from_json("{\"model\":{\"type\":\"WordPiece\",\"vocab\":{},\"merges\":[]}}").is_err());
    // Missing required <|startoftranscript|>
    assert!(WhisperTokenizer::from_json("{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}").is_err());
}

// ===========================================================================
// 3. whisper_align tests (heads, normalize_median_mean, DTW, align_words)
// ===========================================================================

#[test]
fn alignment_heads_builtin_dims_json_and_bounds() {
    for name in [
        "tiny",
        "tiny.en",
        "base",
        "base.en",
        "small",
        "small.en",
        "medium",
        "medium.en",
        "large-v1",
        "large-v2",
        "large-v3",
        "large-v3-turbo",
        "openai/whisper-large-v3-turbo",
        "faster-whisper-small.en",
    ] {
        let heads = builtin_alignment_heads(name).unwrap_or_else(|| panic!("missing builtin for {name}"));
        assert!(!heads.is_empty(), "empty alignment heads for {name}");
    }

    assert_eq!(
        builtin_alignment_heads("large-v3-turbo").unwrap(),
        vec![(2, 4), (2, 11), (3, 3), (3, 6), (3, 11), (3, 14)]
    );
    assert_eq!(
        alignment_heads_for_dims(4, 20, 1280, 51866),
        builtin_alignment_heads("large-v3-turbo").unwrap()
    );

    // Deterministic last-half fallback for custom synthetic dims (4 layers, 2 heads -> layers 2, 3).
    assert_eq!(
        alignment_heads_for_dims(4, 2, 128, 1000),
        vec![(2, 0), (2, 1), (3, 0), (3, 1)]
    );

    // JSON override takes priority and bounds-checks fail closed.
    let gen_cfg = r#"{"alignment_heads": [[1, 0], [1, 1]]}"#;
    assert_eq!(parse_alignment_heads_json(gen_cfg).unwrap(), Some(vec![(1, 0), (1, 1)]));
    assert_eq!(
        resolve_alignment_heads(Some("tiny"), Some(gen_cfg), 2, 2, 128, 1000).unwrap(),
        vec![(1, 0), (1, 1)]
    );
    // Out-of-bounds layer in JSON must fail.
    let bad_cfg = r#"{"alignment_heads": [[5, 0]]}"#;
    assert!(resolve_alignment_heads(None, Some(bad_cfg), 2, 2, 128, 1000).is_err());
    assert!(resolve_alignment_heads(None, None, 0, 2, 128, 1000).is_err());
}

#[test]
fn normalize_median_mean_zscore_spike_removal_and_refusals() {
    // 1 head, 1 tok, 9 frames: constant row -> 0.0 (zero-variance guard).
    let flat = vec![3.5_f32; 9];
    let out_flat = normalize_median_mean(&flat, 1, 1, 9, DEFAULT_MEDFILT_WIDTH).unwrap();
    assert!(out_flat.iter().all(|&v| v == 0.0));

    // Single isolated spike in the middle is suppressed by width-7 median filter.
    let mut row = vec![1.0_f32; 15];
    row[7] = 100.0;
    let out_spike = normalize_median_mean(&row, 1, 1, 15, 7).unwrap();
    // All 15 entries after median-7 have the background z-score (negative, identical everywhere).
    let expected_bg = out_spike[0];
    assert!(expected_bg < 0.0);
    for &v in &out_spike {
        assert!(
            (v - expected_bg).abs() < 1e-6,
            "spike survived medfilt(7): {out_spike:?}"
        );
    }

    // Two heads average linearly when medfilt_width = 1.
    let two_heads = vec![
        0.0, 2.0, 4.0, 6.0, // head 0: z = [-1.3416, -0.4472, 0.4472, 1.3416]
        6.0, 4.0, 2.0, 0.0, // head 1: exact negation of head 0 -> mean == 0
    ];
    let out_avg = normalize_median_mean(&two_heads, 2, 1, 4, 1).unwrap();
    for &v in &out_avg {
        assert!(v.abs() < 1e-6, "opposite heads should average to 0, got {v}");
    }

    // Error paths: even medfilt width, zero dims, wrong len, NaN.
    assert!(normalize_median_mean(&flat, 1, 1, 9, 6).is_err());
    assert!(normalize_median_mean(&flat, 0, 1, 9, 7).is_err());
    assert!(normalize_median_mean(&flat, 1, 1, 8, 7).is_err());
    let mut bad = flat.clone();
    bad[4] = f32::NAN;
    assert!(normalize_median_mean(&bad, 1, 1, 9, 7).is_err());
}

#[test]
fn dtw_recovers_diagonal_shifted_pause_and_edge_cases() {
    // 1. Diagonal matrix: cost = -1 on diagonal, 0 elsewhere.
    let n = 6usize;
    let mut diag = vec![0.0_f32; n * n];
    for i in 0..n {
        diag[i * n + i] = -1.0;
    }
    let (ti, fi) = dtw(&diag, n, n).unwrap();
    assert_eq!(ti, (0..n).collect::<Vec<_>>());
    assert_eq!(fi, (0..n).collect::<Vec<_>>());

    // 2. Shifted with pause: 3 tokens across 20 frames.
    //    tok 0 active at frames 2..5, tok 1 active at frames 10..13 (pause 5..10), tok 2 active at frames 16..19.
    let rows = 3usize;
    let cols = 20usize;
    let mut cost = vec![0.0_f32; rows * cols];
    cost[2..5].fill(-5.0);
    cost[cols + 10..cols + 13].fill(-5.0);
    cost[2 * cols + 16..2 * cols + 19].fill(-5.0);
    let (t_path, f_path) = dtw(&cost, rows, cols).unwrap();
    assert_eq!((t_path[0], f_path[0]), (0, 0));
    assert_eq!((*t_path.last().unwrap(), *f_path.last().unwrap()), (rows - 1, cols - 1));
    // Verify strict monotonicity.
    for w in t_path.windows(2).zip(f_path.windows(2)) {
        let (dt, df) = (w.0[1] - w.0[0], w.1[1] - w.1[0]);
        assert!(matches!((dt, df), (1, 1) | (1, 0) | (0, 1)));
    }
    // Token 1 must enter at frame 10 and token 2 at frame 16!
    let t1_start = t_path.iter().position(|&t| t == 1).map(|k| f_path[k]).unwrap();
    let t2_start = t_path.iter().position(|&t| t == 2).map(|k| f_path[k]).unwrap();
    assert_eq!(t1_start, 10);
    assert_eq!(t2_start, 16);

    // 3. Single-row (1 x 5) and single-col (5 x 1).
    let (t1, f1) = dtw(&[0.0; 5], 1, 5).unwrap();
    assert_eq!(t1, vec![0, 0, 0, 0, 0]);
    assert_eq!(f1, vec![0, 1, 2, 3, 4]);
    let (t2, f2) = dtw(&[0.0; 5], 5, 1).unwrap();
    assert_eq!(t2, vec![0, 1, 2, 3, 4]);
    assert_eq!(f2, vec![0, 0, 0, 0, 0]);

    // 4. Error paths: empty, size mismatch, NaN, Inf.
    assert!(dtw(&[], 0, 5).is_err());
    assert!(dtw(&[], 5, 0).is_err());
    assert!(dtw(&[0.0; 4], 2, 3).is_err());
    assert!(dtw(&[0.0, f32::NAN, 0.0, 0.0], 2, 2).is_err());
    assert!(dtw(&[0.0, f32::INFINITY, 0.0, 0.0], 2, 2).is_err());
}

#[test]
fn align_words_punctuation_merging_offset_and_anomaly_clamping() {
    // Words: [" (", "hello", " world", "."] -> after merging -> [" (hello", " world."]
    // Plus trailing EOT row (5 total rows across 100 frames = 2.00s at 50 fps).
    let words: Vec<String> = [" (", "hello", " world", "."]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    let word_tokens = vec![vec![10], vec![11], vec![12], vec![13]];
    let token_probs = vec![0.8_f32, 0.9, 0.95, 0.85];
    let n_tok = 5usize; // 4 text tokens + 1 EOT
    let n_frames = 100usize;
    let mut weights = vec![0.0_f32; n_tok * n_frames];
    // Token 0 (" (") at frames 5..10 (0.10..0.20s)
    // Token 1 ("hello") at frames 10..30 (0.20..0.60s)
    // Token 2 (" world") at frames 35..60 (0.70..1.20s)
    // Token 3 (".") at frames 60..65 (1.20..1.30s)
    // Token 4 (EOT) at frames 65..100 (1.30..2.00s)
    weights[5..10].fill(5.0);
    weights[n_frames + 10..n_frames + 30].fill(5.0);
    weights[2 * n_frames + 35..2 * n_frames + 60].fill(5.0);
    weights[3 * n_frames + 60..3 * n_frames + 65].fill(5.0);
    weights[4 * n_frames + 65..4 * n_frames + 100].fill(5.0);

    let opts = AlignOptions::default();
    let aligned = align_words(
        &weights,
        n_tok,
        n_frames,
        &words,
        &word_tokens,
        &token_probs,
        30.0, // chunk time offset
        None,
        &opts,
    )
    .expect("align_words");

    assert_eq!(aligned.len(), 2, "punctuations should merge into 2 words: {aligned:?}");
    assert_eq!(aligned[0].word, " (hello");
    assert_eq!(aligned[1].word, " world.");
    // First word starts near 30.0 + 0.20 = 30.20, second word starts near 30.0 + 0.70 = 30.70.
    assert!((aligned[0].start - 30.20).abs() <= 0.05, "got {:?}", aligned[0]);
    assert!((aligned[1].start - 30.70).abs() <= 0.05, "got {:?}", aligned[1]);
    assert!(aligned[0].end >= aligned[0].start);
    assert!(aligned[1].end >= aligned[1].start);
    assert!((aligned[0].probability - 0.85).abs() < 1e-5);
    assert!((aligned[1].probability - 0.90).abs() < 1e-5);

    // Anomaly clamping test: 3 normal 0.3s words followed by a 5.0s trailing word -> clamped to <= 2 * 0.3 = 0.6s.
    let w4: Vec<String> = [" one", " two", " three", " four"]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    let wt4 = vec![vec![1], vec![2], vec![3], vec![4]];
    let tp4 = vec![0.9; 4];
    let nf = 300usize; // 6.0s at 50 fps
    let mut w_anom = vec![0.0_f32; 4 * nf];
    w_anom[0..15].fill(5.0); // 0.0..0.3s
    w_anom[nf + 15..nf + 30].fill(5.0); // 0.3..0.6s
    w_anom[2 * nf + 30..2 * nf + 45].fill(5.0); // 0.6..0.9s
    w_anom[3 * nf + 45..3 * nf + 300].fill(5.0); // 0.9..6.0s (5.1s anomaly!)
    let clamped = align_words(&w_anom, 4, nf, &w4, &wt4, &tp4, 0.0, None, &opts).unwrap();
    let last_dur = clamped[3].end - clamped[3].start;
    assert!(
        last_dur <= 0.65,
        "anomalously long last word was not clamped: dur={last_dur:.3}s ({clamped:?})"
    );
}

// ===========================================================================
// 4. HyperFrames HTML/JSON + SRT + VTT + Whisper JSON formatter tests
// ===========================================================================

const MINIMAL_CAPTION_SKIN: &str = r#"<div
  id="captions-root"
  data-composition-id="captions"
  data-timeline-locked
  data-start="0"
  data-duration="0"
  data-fps="30"
  data-width="0"
  data-height="0"
></div>
<script>
  var GROUPS = [];
  var DURATION = 0;
</script>"#;

#[test]
fn hyperframes_grouping_json_and_html_injection_and_xss_escape() {
    let words = vec![
        WordTimestamp {
            word: " Running".into(),
            start: 0.10,
            end: 0.45,
            probability: 0.98,
        },
        WordTimestamp {
            word: " 42x".into(),
            start: 0.46,
            end: 0.90,
            probability: 0.95,
        },
        WordTimestamp {
            word: " faster.".into(),
            start: 0.92,
            end: 1.40,
            probability: 0.99,
        },
        // Sentence break forces new group; include script-breakout text to test escaping.
        WordTimestamp {
            word: " </script><b>safe</b>".into(),
            start: 1.60,
            end: 2.10,
            probability: 0.91,
        },
    ];

    let groups = group_words_for_captions(&words, &CaptionGroupOptions::default());
    assert_eq!(groups.len(), 2);
    assert_eq!(groups[0].words.len(), 3);
    assert_eq!(groups[0].words[0].text, "Running");
    assert_eq!(groups[0].words[0].kind, None);
    assert_eq!(groups[0].words[1].text, "42x");
    assert_eq!(groups[0].words[1].kind.as_deref(), Some("cap-num"));
    assert!((groups[0].start - 0.10).abs() < 1e-9);
    assert!((groups[0].end - 1.40).abs() < 1e-9);
    assert_eq!(groups[1].words.len(), 1);

    // HyperFrames JSON must parse cleanly with tessl::io::json.
    let hf_json = format_hyperframes_json(&groups, 2.5);
    let parsed = json::parse_json(&hf_json).expect("valid hyperframes JSON");
    assert!(matches!(parsed.get("groups"), Some(JsonValue::Array(g)) if g.len() == 2));

    // HTML injection into caption-skin template must populate all attributes & safely escape `</script>`.
    let html = render_hyperframes_html(MINIMAL_CAPTION_SKIN, &groups, 2.5, 1920, 1080).expect("render html");
    assert!(html.contains("data-duration=\"2.500\""));
    assert!(html.contains("data-width=\"1920\""));
    assert!(html.contains("data-height=\"1080\""));
    assert!(html.contains("var DURATION = 2.500;"));
    assert!(html.contains("\"kind\":\"cap-num\""));
    assert!(html.contains("\\u003c/script\\u003e"));
    // Exactly one closing </script> tag (the template's own), never a second injected one!
    assert_eq!(html.matches("</script>").count(), 1);

    // Fail-closed checks on bad template / dims / duration.
    assert!(render_hyperframes_html("<html></html>", &groups, 2.5, 1920, 1080).is_err());
    assert!(render_hyperframes_html(MINIMAL_CAPTION_SKIN, &groups, 2.5, 0, 1080).is_err());
    assert!(render_hyperframes_html(MINIMAL_CAPTION_SKIN, &groups, -1.0, 1920, 1080).is_err());
    assert!(render_hyperframes_html(MINIMAL_CAPTION_SKIN, &groups, f64::NAN, 1920, 1080).is_err());
}

#[test]
fn srt_vtt_and_whisper_json_formatting() {
    let segments = vec![
        TranscriptSegment {
            id: 0,
            start: 0.125,
            end: 2.5,
            text: " Hello \"world\"!".into(),
            words: vec![
                WordTimestamp {
                    word: " Hello".into(),
                    start: 0.125,
                    end: 1.0,
                    probability: 0.95,
                },
                WordTimestamp {
                    word: " \"world\"!".into(),
                    start: 1.05,
                    end: 2.5,
                    probability: 0.92,
                },
            ],
            avg_logprob: -0.15,
            no_speech_prob: 0.01,
            compression_ratio: 1.1,
        },
        TranscriptSegment {
            id: 1,
            start: 3661.25, // 01:01:01.250
            end: 3665.0,
            text: " Next hour.".into(),
            words: vec![],
            avg_logprob: -0.2,
            no_speech_prob: 0.02,
            compression_ratio: 1.0,
        },
    ];

    let srt = format_srt(&segments);
    assert!(srt.contains("1\n00:00:00,125 --> 00:00:02,500\nHello \"world\"!\n"));
    assert!(srt.contains("2\n01:01:01,250 --> 01:01:05,000\nNext hour.\n"));

    let vtt = format_vtt(&segments);
    assert!(vtt.starts_with("WEBVTT\n\n"));
    assert!(vtt.contains("00:00:00.125 --> 00:00:02.500\nHello \"world\"!\n"));
    assert!(vtt.contains("01:01:01.250 --> 01:01:05.000\nNext hour.\n"));

    let groups = group_words_for_captions(&segments[0].words, &CaptionGroupOptions::default());
    assert!(format_srt_from_groups(&groups).contains("00:00:00,125 --> 00:00:02,500"));
    assert!(format_vtt_from_groups(&groups).contains("00:00:00.125 --> 00:00:02.500"));

    let w_json = format_whisper_json(Some("en"), 3665.0, &segments);
    let parsed = json::parse_json(&w_json).expect("valid whisper JSON");
    assert_eq!(parsed.get("language"), Some(&JsonValue::String("en".into())));
    assert!(matches!(parsed.get("segments"), Some(JsonValue::Array(s)) if s.len() == 2));
}
