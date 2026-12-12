//! GPU latency benchmark for `tessl::whisper` across synthetic Whisper-tiny,
//! Whisper-small, and Whisper-large-v3-turbo shapes and precisions
//! (`f32`, `bf16`, `f16`, `i8`).
//!
//! Environment overrides:
//! - `BENCH_MODELS=tiny,small,large-v3-turbo`
//! - `BENCH_PRECISIONS=f32,bf16,f16,i8`
//! - `BENCH_WARMUP=2`
//! - `BENCH_ITERS=5`
//! - `BENCH_DECODE_STEPS=32`

#[cfg(not(target_os = "macos"))]
fn main() {}

#[cfg(target_os = "macos")]
use std::sync::Arc;
#[cfg(target_os = "macos")]
use std::time::Instant;

#[cfg(target_os = "macos")]
use tessl::whisper::{WhisperConfig, WhisperHostWeights, WhisperModel, WhisperPrecision};
#[cfg(target_os = "macos")]
use tessl::whisper_mel::{prepare_chunk_padded_30s, CHUNK_SAMPLES, N_FRAMES};
#[cfg(target_os = "macos")]
use tessl::GpuRuntime;

#[cfg(target_os = "macos")]
struct Stats {
    median_ms: f64,
    min_ms: f64,
    max_ms: f64,
}

#[cfg(target_os = "macos")]
fn summarize(mut samples: Vec<f64>) -> Result<Stats, String> {
    if samples.is_empty() {
        return Err("cannot summarize zero samples".into());
    }
    if samples.iter().any(|v| !v.is_finite()) {
        return Err("non-finite timing sample".into());
    }
    samples.sort_by(f64::total_cmp);
    let n = samples.len();
    let median_ms = if !n.is_multiple_of(2) {
        samples[n / 2]
    } else {
        0.5 * (samples[n / 2 - 1] + samples[n / 2])
    };
    Ok(Stats {
        median_ms,
        min_ms: samples[0],
        max_ms: samples[n - 1],
    })
}

#[cfg(target_os = "macos")]
fn env_usize(name: &str, default: usize) -> Result<usize, String> {
    match std::env::var(name) {
        Ok(raw) => {
            let v: usize = raw
                .parse()
                .map_err(|_| format!("{name}={raw:?} is not a valid non-negative integer"))?;
            if v == 0 {
                return Err(format!("{name} must be >= 1"));
            }
            Ok(v)
        }
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(e) => Err(format!("{name}: {e}")),
    }
}

#[cfg(target_os = "macos")]
fn config_for_name(name: &str) -> Result<WhisperConfig, String> {
    match name.trim().to_ascii_lowercase().as_str() {
        "tiny" => Ok(WhisperConfig::tiny()),
        "small" => Ok(WhisperConfig::small()),
        "large-v3-turbo" | "turbo" => Ok(WhisperConfig::large_v3_turbo()),
        other => Err(format!(
            "unknown model preset {other:?}; expected tiny, small, or large-v3-turbo"
        )),
    }
}

#[cfg(target_os = "macos")]
fn synthetic_pcm_30s() -> Vec<f32> {
    (0..CHUNK_SAMPLES)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            0.25 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                + 0.15 * (2.0 * std::f32::consts::PI * 660.0 * t).cos()
        })
        .collect()
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn bench_one(
    rt: &Arc<GpuRuntime>,
    model_name: &str,
    cfg: &WhisperConfig,
    weights: &WhisperHostWeights,
    padded_pcm: &[f32],
    precision: WhisperPrecision,
    warmup: usize,
    iters: usize,
    decode_steps: usize,
) -> Result<(), String> {
    let model = WhisperModel::from_weights(rt, cfg.clone(), weights, precision)?;
    let weight_mib = model.weight_bytes() as f64 / (1024.0 * 1024.0);

    // Sanity check before timing: outputs must be finite and non-zero.
    let mel_check = model.compute_log_mel_gpu(padded_pcm, N_FRAMES as u32)?;
    let enc_check = model.encode_mel_gpu(&mel_check, N_FRAMES as u32)?;
    let hidden_check = enc_check.read_hidden_f32()?;
    if hidden_check.iter().any(|v| !v.is_finite()) || hidden_check.iter().all(|&v| v == 0.0) {
        return Err(format!(
            "{model_name}/{}: encoder hidden states invalid",
            precision.as_str()
        ));
    }
    let mut sess = model.new_decoder_session()?;
    let prompt = [
        50258u32.min(cfg.vocab_size - 1),
        50259u32.min(cfg.vocab_size - 1),
        50359u32.min(cfg.vocab_size - 1),
    ];
    let logits_check = model.decode_step(&mut sess, &enc_check, &prompt)?;
    if logits_check.iter().any(|v| !v.is_finite()) {
        return Err(format!(
            "{model_name}/{}: decoder logits non-finite",
            precision.as_str()
        ));
    }
    drop(enc_check);
    drop(mel_check);

    // 1. GPU log-mel (30s = 3000 frames).
    let mut mel_samples = Vec::with_capacity(iters);
    for r in 0..warmup + iters {
        rt.synchronize()?;
        let t0 = Instant::now();
        let mel = model.compute_log_mel_gpu(padded_pcm, N_FRAMES as u32)?;
        rt.synchronize()?;
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        drop(mel);
        if r >= warmup {
            mel_samples.push(dt);
        }
    }
    let mel_st = summarize(mel_samples)?;

    // 2. Full 30s audio encoder + cross-attention K/V precompute.
    let mel_gpu = model.compute_log_mel_gpu(padded_pcm, N_FRAMES as u32)?;
    let mut enc_samples = Vec::with_capacity(iters);
    for r in 0..warmup + iters {
        rt.synchronize()?;
        let t0 = Instant::now();
        let enc = model.encode_mel_gpu(&mel_gpu, N_FRAMES as u32)?;
        rt.synchronize()?;
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        drop(enc);
        if r >= warmup {
            enc_samples.push(dt);
        }
    }
    let enc_st = summarize(enc_samples)?;

    // 3. Single autoregressive decoder step (T_q = 1 with KV cache + cross-attention).
    let enc = model.encode_mel_gpu(&mel_gpu, N_FRAMES as u32)?;
    let mut dec_step_samples = Vec::with_capacity(iters);
    for r in 0..warmup + iters {
        sess.reset();
        let _ = model.decode_step(&mut sess, &enc, &prompt)?;
        rt.synchronize()?;
        let t0 = Instant::now();
        for step in 0..decode_steps {
            let tok = ((step * 17 + 100) as u32) % cfg.vocab_size;
            let _ = model.decode_step(&mut sess, &enc, &[tok])?;
        }
        rt.synchronize()?;
        let dt = (t0.elapsed().as_secs_f64() * 1e3) / (decode_steps as f64);
        if r >= warmup {
            dec_step_samples.push(dt);
        }
    }
    let dec_st = summarize(dec_step_samples)?;

    // 4. End-to-end 30s chunk (mel + encoder + prompt prefill + decode_steps tokens).
    let mut chunk_samples = Vec::with_capacity(iters);
    for r in 0..warmup + iters {
        rt.synchronize()?;
        let t0 = Instant::now();
        let m = model.compute_log_mel_gpu(padded_pcm, N_FRAMES as u32)?;
        let e = model.encode_mel_gpu(&m, N_FRAMES as u32)?;
        sess.reset();
        let _ = model.decode_step(&mut sess, &e, &prompt)?;
        for step in 0..decode_steps {
            let tok = ((step * 17 + 100) as u32) % cfg.vocab_size;
            let _ = model.decode_step(&mut sess, &e, &[tok])?;
        }
        rt.synchronize()?;
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        if r >= warmup {
            chunk_samples.push(dt);
        }
    }
    let chunk_st = summarize(chunk_samples)?;
    let rtfx = 30_000.0 / chunk_st.median_ms;

    println!(
        "{model_name:<15} {:<5} {:>7.1} MiB | mel {:>5.2}ms | enc {:>7.2}ms [{:.2}..{:.2}] | \
         dec/tok {:>6.2}ms [{:.2}..{:.2}] | 30s({decode_steps}t) {:>7.2}ms [{:.2}..{:.2}] ({:>5.1}x RT)",
        precision.as_str(),
        weight_mib,
        mel_st.median_ms,
        enc_st.median_ms,
        enc_st.min_ms,
        enc_st.max_ms,
        dec_st.median_ms,
        dec_st.min_ms,
        dec_st.max_ms,
        chunk_st.median_ms,
        chunk_st.min_ms,
        chunk_st.max_ms,
        rtfx,
    );
    Ok(())
}

#[cfg(target_os = "macos")]
fn run() -> Result<(), String> {
    let rt = GpuRuntime::new_inference()?;
    let warmup = env_usize("BENCH_WARMUP", 2)?;
    let iters = env_usize("BENCH_ITERS", 5)?;
    let decode_steps = env_usize("BENCH_DECODE_STEPS", 32)?;
    let models_env = std::env::var("BENCH_MODELS").unwrap_or_else(|_| "tiny,small,large-v3-turbo".to_string());
    let precs_env = std::env::var("BENCH_PRECISIONS").unwrap_or_else(|_| "f32,bf16,f16,i8".to_string());

    let precisions: Vec<WhisperPrecision> = precs_env
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(WhisperPrecision::parse)
        .collect::<Result<_, _>>()?;
    let model_names: Vec<String> = models_env
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect();

    println!(
        "bench_whisper: device={} warmup={warmup} iters={iters} decode_steps={decode_steps}",
        rt.device_name()
    );
    let pcm = synthetic_pcm_30s();
    let padded_pcm = prepare_chunk_padded_30s(&pcm, 0)?;

    for (idx, name) in model_names.iter().enumerate() {
        let cfg = config_for_name(name)?;
        let weights = WhisperHostWeights::synthetic(&cfg, 0x5748_4953 + idx as u64)?;
        for &prec in &precisions {
            bench_one(
                &rt,
                name,
                &cfg,
                &weights,
                &padded_pcm,
                prec,
                warmup,
                iters,
                decode_steps,
            )?;
        }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn main() {
    if let Err(e) = run() {
        eprintln!("bench_whisper: {e}");
        std::process::exit(1);
    }
}
