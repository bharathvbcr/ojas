//! End-to-end GPU tests for `tessl::whisper` against an independent f64 CPU
//! reference forward pass across `F32`, `Bf16`, `F16`, and `Int8`, plus
//! safetensors F32/F16/BF16 loading, GPU+DTW word-level timestamp alignment,
//! and adversarial zero-dispatch error checks.

#![cfg(target_os = "macos")]

mod common;

use common::{with_gpu, SplitMix};
use ojas_io::safetensors::{encode_f32_as, SafeTensors, StDtype};
use tessl::infer_trace;
use tessl::whisper::{WhisperConfig, WhisperHostWeights, WhisperModel, WhisperPrecision, DEFAULT_LAYER_NORM_EPS};
use tessl::whisper_align::{
    align_words, format_hyperframes_json, group_words_for_captions, normalize_median_mean, AlignOptions,
    CaptionGroupOptions, DEFAULT_MEDFILT_WIDTH,
};
use tessl::whisper_kernels::WHISPER_HEAD_DIM;

// ---------------------------------------------------------------------------
// Independent f64 CPU Whisper reference
// ---------------------------------------------------------------------------

fn erfc_f64(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 (max error <= 1.5e-7, sufficient for f32 parity).
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let r = t
        * (-z * z - 1.26551223
            + t * (1.00002368
                + t * (0.37409196
                    + t * (0.09678418
                        + t * (-0.18628806
                            + t * (0.27886807
                                + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
            .exp();
    if x >= 0.0 {
        r
    } else {
        2.0 - r
    }
}

fn gelu_erf_f64(x: f64) -> f64 {
    0.5 * x * erfc_f64(-x * std::f64::consts::FRAC_1_SQRT_2)
}

fn layer_norm_f64(x: &[f64], w: &[f32], b: &[f32], rows: usize, dim: usize, eps: f64) -> Vec<f64> {
    let mut out = vec![0.0f64; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let mean = row.iter().sum::<f64>() / (dim as f64);
        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (dim as f64);
        let inv = 1.0 / (var + eps).sqrt();
        for c in 0..dim {
            out[r * dim + c] = (row[c] - mean) * inv * f64::from(w[c]) + f64::from(b[c]);
        }
    }
    out
}

fn linear_nt_f64(x: &[f64], w: &[f32], b: Option<&[f32]>, m: usize, n: usize, k: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for p in 0..k {
                acc += x[i * k + p] * f64::from(w[j * k + p]);
            }
            if let Some(bias) = b {
                acc += f64::from(bias[j]);
            }
            out[i * n + j] = acc;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn conv1d_k3_f64(
    x_in: &[f64],
    channels_first: bool,
    w: &[f32],
    b: &[f32],
    c_in: usize,
    t_in: usize,
    c_out: usize,
    stride: usize,
) -> (Vec<f64>, usize) {
    let t_out = (t_in - 1) / stride + 1;
    let k_cols = 3 * c_in;
    let mut col = vec![0.0f64; t_out * k_cols];
    for to in 0..t_out {
        let center = (to * stride) as isize;
        for c in 0..c_in {
            for k in 0..3isize {
                let ti = center + k - 1;
                let v = if ti >= 0 && (ti as usize) < t_in {
                    let ti = ti as usize;
                    if channels_first {
                        x_in[c * t_in + ti]
                    } else {
                        x_in[ti * c_in + c]
                    }
                } else {
                    0.0
                };
                col[to * k_cols + c * 3 + k as usize] = v;
            }
        }
    }
    let out = linear_nt_f64(&col, w, Some(b), t_out, c_out, k_cols);
    (out, t_out)
}

#[allow(clippy::too_many_arguments)]
fn mha_f64(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    tq: usize,
    tk: usize,
    heads: usize,
    head_dim: usize,
    causal: bool,
) -> (Vec<f64>, Vec<f64>) {
    let d = heads * head_dim;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut out = vec![0.0f64; tq * d];
    let mut probs_all = vec![0.0f64; heads * tq * tk];

    for h in 0..heads {
        for i in 0..tq {
            let k_lim = if causal { (i + 1).min(tk) } else { tk };
            let mut max_s = f64::NEG_INFINITY;
            let mut scores = vec![f64::NEG_INFINITY; tk];
            for j in 0..k_lim {
                let mut dot = 0.0f64;
                for p in 0..head_dim {
                    dot += q[i * d + h * head_dim + p] * k[j * d + h * head_dim + p];
                }
                let s = dot * scale;
                scores[j] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut denom = 0.0f64;
            for j in 0..k_lim {
                let e = (scores[j] - max_s).exp();
                probs_all[(h * tq + i) * tk + j] = e;
                denom += e;
            }
            for j in 0..k_lim {
                let w = probs_all[(h * tq + i) * tk + j] / denom;
                probs_all[(h * tq + i) * tk + j] = w;
                for p in 0..head_dim {
                    out[i * d + h * head_dim + p] += w * v[j * d + h * head_dim + p];
                }
            }
        }
    }
    (out, probs_all)
}

struct RefForward {
    enc_hidden: Vec<f64>,
    logits: Vec<f64>,
    /// `[n_align, t_q, t_enc]` raw cross-attention probabilities matching `cfg.alignment_heads`.
    raw_align: Vec<f64>,
}

fn whisper_ref_f64(
    cfg: &WhisperConfig,
    w: &WhisperHostWeights,
    mel: &[f32],
    n_frames: usize,
    tokens: &[u32],
) -> RefForward {
    let d = cfg.d_model as usize;
    let mels = cfg.num_mel_bins as usize;
    let enc_ffn = cfg.encoder_ffn_dim as usize;
    let dec_ffn = cfg.decoder_ffn_dim as usize;
    let eps = f64::from(cfg.layer_norm_eps);

    // Encoder stem.
    let mel_f64: Vec<f64> = mel.iter().map(|&v| f64::from(v)).collect();
    let (mut h1, t1) = conv1d_k3_f64(
        &mel_f64,
        true,
        &w.conv1.weight,
        w.conv1.bias.as_deref().unwrap(),
        mels,
        n_frames,
        d,
        1,
    );
    for v in &mut h1 {
        *v = gelu_erf_f64(*v);
    }
    let (mut resid, t_enc) = conv1d_k3_f64(
        &h1,
        false,
        &w.conv2.weight,
        w.conv2.bias.as_deref().unwrap(),
        d,
        t1,
        d,
        2,
    );
    for (i, v) in resid.iter_mut().enumerate() {
        *v = gelu_erf_f64(*v) + f64::from(w.enc_embed_positions[i]);
    }

    // Encoder layers.
    for layer in &w.enc_layers {
        let ln = layer_norm_f64(
            &resid,
            &layer.self_attn_ln.weight,
            &layer.self_attn_ln.bias,
            t_enc,
            d,
            eps,
        );
        let q = linear_nt_f64(&ln, &layer.q_proj.weight, layer.q_proj.bias.as_deref(), t_enc, d, d);
        let k = linear_nt_f64(&ln, &layer.k_proj.weight, layer.k_proj.bias.as_deref(), t_enc, d, d);
        let v = linear_nt_f64(&ln, &layer.v_proj.weight, layer.v_proj.bias.as_deref(), t_enc, d, d);
        let (attn, _) = mha_f64(
            &q,
            &k,
            &v,
            t_enc,
            t_enc,
            cfg.encoder_attention_heads as usize,
            64,
            false,
        );
        let out = linear_nt_f64(
            &attn,
            &layer.out_proj.weight,
            layer.out_proj.bias.as_deref(),
            t_enc,
            d,
            d,
        );
        for (r, &o) in resid.iter_mut().zip(&out) {
            *r += o;
        }
        let ln2 = layer_norm_f64(&resid, &layer.final_ln.weight, &layer.final_ln.bias, t_enc, d, eps);
        let mut mid = linear_nt_f64(&ln2, &layer.fc1.weight, layer.fc1.bias.as_deref(), t_enc, enc_ffn, d);
        for x in &mut mid {
            *x = gelu_erf_f64(*x);
        }
        let ffn_out = linear_nt_f64(&mid, &layer.fc2.weight, layer.fc2.bias.as_deref(), t_enc, d, enc_ffn);
        for (r, &o) in resid.iter_mut().zip(&ffn_out) {
            *r += o;
        }
    }
    let enc_hidden = layer_norm_f64(&resid, &w.enc_ln.weight, &w.enc_ln.bias, t_enc, d, eps);

    // Decoder.
    let tq = tokens.len();
    let mut dec_resid = vec![0.0f64; tq * d];
    for (r, &tok) in tokens.iter().enumerate() {
        let tok = tok as usize;
        for c in 0..d {
            dec_resid[r * d + c] =
                f64::from(w.dec_embed_tokens[tok * d + c]) + f64::from(w.dec_embed_positions[r * d + c]);
        }
    }

    let n_align = cfg.alignment_heads.len();
    let mut raw_align = vec![0.0f64; n_align * tq * t_enc];

    for (layer_idx, layer) in w.dec_layers.iter().enumerate() {
        // Causal self-attention.
        let ln = layer_norm_f64(
            &dec_resid,
            &layer.self_attn_ln.weight,
            &layer.self_attn_ln.bias,
            tq,
            d,
            eps,
        );
        let q = linear_nt_f64(
            &ln,
            &layer.self_q_proj.weight,
            layer.self_q_proj.bias.as_deref(),
            tq,
            d,
            d,
        );
        let k = linear_nt_f64(
            &ln,
            &layer.self_k_proj.weight,
            layer.self_k_proj.bias.as_deref(),
            tq,
            d,
            d,
        );
        let v = linear_nt_f64(
            &ln,
            &layer.self_v_proj.weight,
            layer.self_v_proj.bias.as_deref(),
            tq,
            d,
            d,
        );
        let (sa, _) = mha_f64(&q, &k, &v, tq, tq, cfg.decoder_attention_heads as usize, 64, true);
        let sa_out = linear_nt_f64(
            &sa,
            &layer.self_out_proj.weight,
            layer.self_out_proj.bias.as_deref(),
            tq,
            d,
            d,
        );
        for (r, &o) in dec_resid.iter_mut().zip(&sa_out) {
            *r += o;
        }

        // Cross-attention.
        let ln_c = layer_norm_f64(
            &dec_resid,
            &layer.cross_attn_ln.weight,
            &layer.cross_attn_ln.bias,
            tq,
            d,
            eps,
        );
        let cq = linear_nt_f64(
            &ln_c,
            &layer.cross_q_proj.weight,
            layer.cross_q_proj.bias.as_deref(),
            tq,
            d,
            d,
        );
        let ck = linear_nt_f64(
            &enc_hidden,
            &layer.cross_k_proj.weight,
            layer.cross_k_proj.bias.as_deref(),
            t_enc,
            d,
            d,
        );
        let cv = linear_nt_f64(
            &enc_hidden,
            &layer.cross_v_proj.weight,
            layer.cross_v_proj.bias.as_deref(),
            t_enc,
            d,
            d,
        );
        let (ca, ca_probs) = mha_f64(
            &cq,
            &ck,
            &cv,
            tq,
            t_enc,
            cfg.decoder_attention_heads as usize,
            64,
            false,
        );
        for (slot, &(al_layer, al_head)) in cfg.alignment_heads.iter().enumerate() {
            if al_layer == layer_idx {
                let src_base = al_head * tq * t_enc;
                let dst_base = slot * tq * t_enc;
                raw_align[dst_base..dst_base + tq * t_enc].copy_from_slice(&ca_probs[src_base..src_base + tq * t_enc]);
            }
        }
        let ca_out = linear_nt_f64(
            &ca,
            &layer.cross_out_proj.weight,
            layer.cross_out_proj.bias.as_deref(),
            tq,
            d,
            d,
        );
        for (r, &o) in dec_resid.iter_mut().zip(&ca_out) {
            *r += o;
        }

        // FFN.
        let ln_f = layer_norm_f64(&dec_resid, &layer.final_ln.weight, &layer.final_ln.bias, tq, d, eps);
        let mut mid = linear_nt_f64(&ln_f, &layer.fc1.weight, layer.fc1.bias.as_deref(), tq, dec_ffn, d);
        for x in &mut mid {
            *x = gelu_erf_f64(*x);
        }
        let ffn_out = linear_nt_f64(&mid, &layer.fc2.weight, layer.fc2.bias.as_deref(), tq, d, dec_ffn);
        for (r, &o) in dec_resid.iter_mut().zip(&ffn_out) {
            *r += o;
        }
    }

    let dec_final = layer_norm_f64(&dec_resid, &w.dec_ln.weight, &w.dec_ln.bias, tq, d, eps);
    let lm_w = w.proj_out.as_deref().unwrap_or(&w.dec_embed_tokens);
    let logits = linear_nt_f64(&dec_final, lm_w, None, tq, cfg.vocab_size as usize, d);

    RefForward {
        enc_hidden,
        logits,
        raw_align,
    }
}

fn tiny_synthetic_config() -> WhisperConfig {
    let cfg = WhisperConfig {
        d_model: 128,
        encoder_layers: 2,
        decoder_layers: 2,
        encoder_attention_heads: 2,
        decoder_attention_heads: 2,
        encoder_ffn_dim: 256,
        decoder_ffn_dim: 256,
        num_mel_bins: 80,
        max_source_positions: 64,
        max_target_positions: 32,
        vocab_size: 64,
        layer_norm_eps: DEFAULT_LAYER_NORM_EPS,
        alignment_heads: vec![(0, 1), (1, 0), (1, 1)],
        suppress_tokens: vec![],
        begin_suppress_tokens: vec![],
        lang_to_id: Default::default(),
        decoder_start_token_id: Some(1),
        eos_token_id: Some(2),
        no_timestamps_token_id: Some(3),
        max_initial_timestamp_index: 50,
    };
    assert_eq!(cfg.head_dim(), WHISPER_HEAD_DIM);
    cfg.validate().unwrap();
    cfg
}

fn random_mel(n_mels: usize, n_frames: usize, seed: u64) -> Vec<f32> {
    let mut rng = SplitMix::new(seed);
    (0..n_mels * n_frames).map(|_| rng.unit() * 0.5).collect()
}

fn max_abs_diff(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want.iter())
        .map(|(&g, &w)| {
            assert!(g.is_finite(), "non-finite GPU output {g}");
            (f64::from(g) - w).abs()
        })
        .fold(0.0f64, f64::max)
}

fn max_abs_val(v: &[f64]) -> f64 {
    v.iter().map(|x| x.abs()).fold(0.0f64, f64::max)
}

/// Build an in-memory safetensors file from `WhisperHostWeights` in the chosen dtype,
/// optionally appending extra stray tensors.
fn build_safetensors(
    cfg: &WhisperConfig,
    w: &WhisperHostWeights,
    dtype: StDtype,
    extra: &[(&str, &[usize], &[f32])],
) -> SafeTensors<'static> {
    let d = cfg.d_model as usize;
    let mels = cfg.num_mel_bins as usize;
    let enc_ffn = cfg.encoder_ffn_dim as usize;
    let dec_ffn = cfg.decoder_ffn_dim as usize;
    let src_pos = cfg.max_source_positions as usize;
    let tgt_pos = cfg.max_target_positions as usize;
    let vocab = cfg.vocab_size as usize;

    let mut entries: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut push = |name: String, shape: Vec<usize>, vals: &[f32]| {
        entries.push((name, shape, vals.to_vec()));
    };

    push("model.encoder.conv1.weight".into(), vec![d, mels, 3], &w.conv1.weight);
    push(
        "model.encoder.conv1.bias".into(),
        vec![d],
        w.conv1.bias.as_deref().unwrap(),
    );
    push("model.encoder.conv2.weight".into(), vec![d, d, 3], &w.conv2.weight);
    push(
        "model.encoder.conv2.bias".into(),
        vec![d],
        w.conv2.bias.as_deref().unwrap(),
    );
    push(
        "model.encoder.embed_positions.weight".into(),
        vec![src_pos, d],
        &w.enc_embed_positions,
    );
    for (i, l) in w.enc_layers.iter().enumerate() {
        let p = |s: &str| format!("model.encoder.layers.{i}.{s}");
        push(p("self_attn_layer_norm.weight"), vec![d], &l.self_attn_ln.weight);
        push(p("self_attn_layer_norm.bias"), vec![d], &l.self_attn_ln.bias);
        push(p("self_attn.q_proj.weight"), vec![d, d], &l.q_proj.weight);
        push(p("self_attn.q_proj.bias"), vec![d], l.q_proj.bias.as_deref().unwrap());
        push(p("self_attn.k_proj.weight"), vec![d, d], &l.k_proj.weight);
        push(p("self_attn.v_proj.weight"), vec![d, d], &l.v_proj.weight);
        push(p("self_attn.v_proj.bias"), vec![d], l.v_proj.bias.as_deref().unwrap());
        push(p("self_attn.out_proj.weight"), vec![d, d], &l.out_proj.weight);
        push(
            p("self_attn.out_proj.bias"),
            vec![d],
            l.out_proj.bias.as_deref().unwrap(),
        );
        push(p("final_layer_norm.weight"), vec![d], &l.final_ln.weight);
        push(p("final_layer_norm.bias"), vec![d], &l.final_ln.bias);
        push(p("fc1.weight"), vec![enc_ffn, d], &l.fc1.weight);
        push(p("fc1.bias"), vec![enc_ffn], l.fc1.bias.as_deref().unwrap());
        push(p("fc2.weight"), vec![d, enc_ffn], &l.fc2.weight);
        push(p("fc2.bias"), vec![d], l.fc2.bias.as_deref().unwrap());
    }
    push("model.encoder.layer_norm.weight".into(), vec![d], &w.enc_ln.weight);
    push("model.encoder.layer_norm.bias".into(), vec![d], &w.enc_ln.bias);

    push(
        "model.decoder.embed_tokens.weight".into(),
        vec![vocab, d],
        &w.dec_embed_tokens,
    );
    push(
        "model.decoder.embed_positions.weight".into(),
        vec![tgt_pos, d],
        &w.dec_embed_positions,
    );
    for (i, l) in w.dec_layers.iter().enumerate() {
        let p = |s: &str| format!("model.decoder.layers.{i}.{s}");
        push(p("self_attn_layer_norm.weight"), vec![d], &l.self_attn_ln.weight);
        push(p("self_attn_layer_norm.bias"), vec![d], &l.self_attn_ln.bias);
        push(p("self_attn.q_proj.weight"), vec![d, d], &l.self_q_proj.weight);
        push(
            p("self_attn.q_proj.bias"),
            vec![d],
            l.self_q_proj.bias.as_deref().unwrap(),
        );
        push(p("self_attn.k_proj.weight"), vec![d, d], &l.self_k_proj.weight);
        push(p("self_attn.v_proj.weight"), vec![d, d], &l.self_v_proj.weight);
        push(
            p("self_attn.v_proj.bias"),
            vec![d],
            l.self_v_proj.bias.as_deref().unwrap(),
        );
        push(p("self_attn.out_proj.weight"), vec![d, d], &l.self_out_proj.weight);
        push(
            p("self_attn.out_proj.bias"),
            vec![d],
            l.self_out_proj.bias.as_deref().unwrap(),
        );
        push(p("encoder_attn_layer_norm.weight"), vec![d], &l.cross_attn_ln.weight);
        push(p("encoder_attn_layer_norm.bias"), vec![d], &l.cross_attn_ln.bias);
        push(p("encoder_attn.q_proj.weight"), vec![d, d], &l.cross_q_proj.weight);
        push(
            p("encoder_attn.q_proj.bias"),
            vec![d],
            l.cross_q_proj.bias.as_deref().unwrap(),
        );
        push(p("encoder_attn.k_proj.weight"), vec![d, d], &l.cross_k_proj.weight);
        push(p("encoder_attn.v_proj.weight"), vec![d, d], &l.cross_v_proj.weight);
        push(
            p("encoder_attn.v_proj.bias"),
            vec![d],
            l.cross_v_proj.bias.as_deref().unwrap(),
        );
        push(p("encoder_attn.out_proj.weight"), vec![d, d], &l.cross_out_proj.weight);
        push(
            p("encoder_attn.out_proj.bias"),
            vec![d],
            l.cross_out_proj.bias.as_deref().unwrap(),
        );
        push(p("final_layer_norm.weight"), vec![d], &l.final_ln.weight);
        push(p("final_layer_norm.bias"), vec![d], &l.final_ln.bias);
        push(p("fc1.weight"), vec![dec_ffn, d], &l.fc1.weight);
        push(p("fc1.bias"), vec![dec_ffn], l.fc1.bias.as_deref().unwrap());
        push(p("fc2.weight"), vec![d, dec_ffn], &l.fc2.weight);
        push(p("fc2.bias"), vec![d], l.fc2.bias.as_deref().unwrap());
    }
    push("model.decoder.layer_norm.weight".into(), vec![d], &w.dec_ln.weight);
    push("model.decoder.layer_norm.bias".into(), vec![d], &w.dec_ln.bias);
    for &(name, shape, vals) in extra {
        push(name.to_string(), shape.to_vec(), vals);
    }

    let tag = match dtype {
        StDtype::F32 => "F32",
        StDtype::F16 => "F16",
        StDtype::BF16 => "BF16",
        _ => panic!("unsupported test dtype"),
    };
    let mut header = String::from("{");
    let mut data: Vec<u8> = Vec::new();
    for (idx, (name, shape, vals)) in entries.iter().enumerate() {
        let start = data.len();
        let encoded = encode_f32_as(dtype, vals).unwrap();
        data.extend_from_slice(&encoded);
        if idx > 0 {
            header.push(',');
        }
        let dims: Vec<String> = shape.iter().map(usize::to_string).collect();
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"{tag}\",\"shape\":[{}],\"data_offsets\":[{start},{}]}}",
            dims.join(","),
            data.len()
        ));
    }
    header.push('}');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&data);
    SafeTensors::from_bytes(bytes).unwrap()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn encoder_and_decoder_f32_match_f64_reference() {
    with_gpu(|rt| {
        let cfg = tiny_synthetic_config();
        let weights = WhisperHostWeights::synthetic(&cfg, 42).unwrap();
        let n_frames = 128usize; // conv2 s=2 -> t_enc = 64
        let mel = random_mel(cfg.num_mel_bins as usize, n_frames, 7);
        let tokens = [1u32, 5, 11, 23, 37, 41];

        let reference = whisper_ref_f64(&cfg, &weights, &mel, n_frames, &tokens);
        let model = WhisperModel::from_weights(rt, cfg.clone(), &weights, WhisperPrecision::F32).unwrap();

        let enc = model.encode_mel(&mel, n_frames as u32).unwrap();
        assert_eq!(enc.t_enc, 64);
        let got_enc = enc.read_hidden_f32().unwrap();
        let enc_err = max_abs_diff(&got_enc, &reference.enc_hidden);
        assert!(enc_err <= 1e-4, "F32 encoder max abs error {enc_err:.3e} exceeds 1e-4");

        // 1. Batched prefill logits + raw cross-attention alignment weights.
        let (got_logits, got_align) = model.extract_raw_alignment(&enc, &tokens).unwrap();
        let logit_err = max_abs_diff(&got_logits, &reference.logits);
        assert!(
            logit_err <= 1e-4,
            "F32 batched decoder logits max abs error {logit_err:.3e} exceeds 1e-4"
        );
        let align_err = max_abs_diff(&got_align, &reference.raw_align);
        assert!(
            align_err <= 1e-4,
            "F32 cross-attention alignment max abs error {align_err:.3e} exceeds 1e-4"
        );

        // 2. Autoregressive KV-cached step-by-step decode matches batched prefill!
        let mut sess = model.new_decoder_session().unwrap();
        let v = cfg.vocab_size as usize;
        // Prefill first 3 tokens, then decode remaining 3 one token at a time.
        let prefill_logits = model.decode_step_all_logits(&mut sess, &enc, &tokens[..3]).unwrap();
        let prefill_err = max_abs_diff(&prefill_logits, &reference.logits[..3 * v]);
        assert!(
            prefill_err <= 1e-4,
            "F32 partial prefill max abs error {prefill_err:.3e} exceeds 1e-4"
        );
        for (i, &tok) in tokens[3..].iter().enumerate() {
            let step_logits = model.decode_step(&mut sess, &enc, &[tok]).unwrap();
            let row_idx = 3 + i;
            let step_err = max_abs_diff(&step_logits, &reference.logits[row_idx * v..(row_idx + 1) * v]);
            assert!(
                step_err <= 1e-4,
                "F32 KV-cached decode step {row_idx} max abs error {step_err:.3e} exceeds 1e-4"
            );
        }
        assert_eq!(sess.position(), tokens.len() as u32);
    });
}

#[test]
fn precision_modes_bf16_f16_int8_stay_close_to_f64_reference() {
    with_gpu(|rt| {
        let cfg = tiny_synthetic_config();
        let weights = WhisperHostWeights::synthetic(&cfg, 99).unwrap();
        let n_frames = 128usize;
        let mel = random_mel(cfg.num_mel_bins as usize, n_frames, 13);
        let tokens = [1u32, 7, 15, 29, 44];

        let reference = whisper_ref_f64(&cfg, &weights, &mel, n_frames, &tokens);
        let enc_scale = max_abs_val(&reference.enc_hidden).max(1.0);
        let logit_scale = max_abs_val(&reference.logits).max(1.0);

        for (prec, enc_rel_lim, logit_rel_lim) in [
            (WhisperPrecision::F16, 2.5e-2, 3.0e-2),
            (WhisperPrecision::Bf16, 6.0e-2, 8.0e-2),
            (WhisperPrecision::Int8, 1.5e-1, 2.0e-1),
        ] {
            let model = WhisperModel::from_weights(rt, cfg.clone(), &weights, prec).unwrap();
            let enc = model.encode_mel(&mel, n_frames as u32).unwrap();
            let got_enc = enc.read_hidden_f32().unwrap();
            let enc_rel = max_abs_diff(&got_enc, &reference.enc_hidden) / enc_scale;
            assert!(
                enc_rel <= enc_rel_lim,
                "{prec:?}: encoder rel error {enc_rel:.3e} > {enc_rel_lim:.3e}"
            );

            let (got_logits, got_align) = model.extract_raw_alignment(&enc, &tokens).unwrap();
            let logit_rel = max_abs_diff(&got_logits, &reference.logits) / logit_scale;
            assert!(
                logit_rel <= logit_rel_lim,
                "{prec:?}: decoder logits rel error {logit_rel:.3e} > {logit_rel_lim:.3e}"
            );
            assert!(
                got_align.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0001),
                "{prec:?}: alignment probabilities out of [0, 1]"
            );

            // Also verify single-token KV-cached decode in every precision arm.
            let mut sess = model.new_decoder_session().unwrap();
            let _ = model.decode_step(&mut sess, &enc, &tokens[..3]).unwrap();
            let step_logits = model.decode_step(&mut sess, &enc, &[tokens[3]]).unwrap();
            let v = cfg.vocab_size as usize;
            let step_rel = max_abs_diff(&step_logits, &reference.logits[3 * v..4 * v]) / logit_scale;
            assert!(
                step_rel <= logit_rel_lim,
                "{prec:?}: KV-cached step logits rel error {step_rel:.3e} > {logit_rel_lim:.3e}"
            );
        }
    });
}

#[test]
fn safetensors_loading_handles_f32_f16_bf16_and_refuses_stray_tensors() {
    with_gpu(|rt| {
        let cfg = tiny_synthetic_config();
        let weights = WhisperHostWeights::synthetic(&cfg, 123).unwrap();
        let n_frames = 128usize;
        let mel = random_mel(cfg.num_mel_bins as usize, n_frames, 21);

        let direct = WhisperModel::from_weights(rt, cfg.clone(), &weights, WhisperPrecision::F32).unwrap();
        let direct_enc = direct
            .encode_mel(&mel, n_frames as u32)
            .unwrap()
            .read_hidden_f32()
            .unwrap();

        for (st_dtype, prec, max_tol) in [
            (StDtype::F32, WhisperPrecision::F32, 0.0f64),
            (StDtype::F16, WhisperPrecision::F16, 0.05),
            (StDtype::BF16, WhisperPrecision::Bf16, 0.12),
        ] {
            let st = build_safetensors(&cfg, &weights, st_dtype, &[]);
            let loaded = WhisperModel::load_from_source(rt, &st, cfg.clone(), prec).unwrap();
            let got = loaded
                .encode_mel(&mel, n_frames as u32)
                .unwrap()
                .read_hidden_f32()
                .unwrap();
            let diff = got
                .iter()
                .zip(&direct_enc)
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
                .fold(0.0f64, f64::max);
            assert!(
                diff <= max_tol,
                "safetensors {st_dtype:?} -> {prec:?} diff {diff:.3e} > {max_tol:.3e}"
            );
        }

        // Unread stray tensor must be refused by name.
        let bad_st = build_safetensors(
            &cfg,
            &weights,
            StDtype::F32,
            &[("model.encoder.stray_bias", &[4], &[1.0; 4])],
        );
        let err = WhisperModel::load_from_source(rt, &bad_st, cfg, WhisperPrecision::F32)
            .err()
            .expect("stray tensor must be refused");
        assert!(err.contains("stray_bias"), "error should name stray tensor, got: {err}");
    });
}

#[test]
fn alignment_gpu_postproc_and_dtw_word_timestamps_end_to_end() {
    with_gpu(|rt| {
        let cfg = tiny_synthetic_config();
        let weights = WhisperHostWeights::synthetic(&cfg, 777).unwrap();
        let n_frames = 128usize;
        let mel = random_mel(cfg.num_mel_bins as usize, n_frames, 31);
        let sot_prefix = [1u32, 2, 3];
        let text_tokens = [10u32, 11, 12, 13, 14];
        let full: Vec<u32> = sot_prefix.iter().chain(&text_tokens).copied().collect();

        let model = WhisperModel::from_weights(rt, cfg.clone(), &weights, WhisperPrecision::F32).unwrap();
        let enc = model.encode_mel(&mel, n_frames as u32).unwrap();
        let num_frames = 50usize; // 1.00s active audio inside 64 encoder frames

        // Compare GPU post-processed alignment matrix against CPU whisper_align::normalize_median_mean.
        let (_, raw_all) = model.extract_raw_alignment(&enc, &full).unwrap();
        let n_align = cfg.alignment_heads.len();
        let t_q = full.len();
        let t_enc = enc.t_enc as usize;
        let mut sliced = Vec::with_capacity(n_align * text_tokens.len() * num_frames);
        for h in 0..n_align {
            for t in 0..text_tokens.len() {
                let base = (h * t_q + (sot_prefix.len() + t)) * t_enc;
                sliced.extend_from_slice(&raw_all[base..base + num_frames]);
            }
        }
        let cpu_mean =
            normalize_median_mean(&sliced, n_align, text_tokens.len(), num_frames, DEFAULT_MEDFILT_WIDTH).unwrap();
        let gpu_mean = model
            .compute_alignment_matrix_gpu(&enc, &sot_prefix, &text_tokens, num_frames, DEFAULT_MEDFILT_WIDTH)
            .unwrap();
        let err = gpu_mean
            .iter()
            .zip(&cpu_mean)
            .map(|(&g, &c)| (f64::from(g) - f64::from(c)).abs())
            .fold(0.0f64, f64::max);
        assert!(
            err <= 1e-4,
            "GPU vs CPU alignment post-proc max abs error {err:.3e} > 1e-4"
        );

        // Run DTW word alignment + HyperFrames JSON formatting end-to-end.
        let words = vec![" Hello".to_string(), " Whisper".to_string(), " 42.".to_string()];
        let word_tokens = vec![vec![10u32], vec![11, 12], vec![13, 14]];
        let token_probs = vec![0.95f32, 0.90, 0.88, 0.92, 0.99];
        let aligned = align_words(
            &gpu_mean,
            text_tokens.len(),
            num_frames,
            &words,
            &word_tokens,
            &token_probs,
            0.0,
            Some(num_frames),
            &AlignOptions::default(),
        )
        .unwrap();
        assert_eq!(aligned.len(), 3);
        for w in &aligned {
            assert!(w.start.is_finite() && w.end.is_finite() && w.end >= w.start);
            assert!(w.end <= 1.0 + 1e-6);
        }
        for pair in aligned.windows(2) {
            assert!(pair[1].start >= pair[0].start, "word timestamps must be monotonic");
        }
        let groups = group_words_for_captions(&aligned, &CaptionGroupOptions::default());
        assert!(!groups.is_empty());
        let hf_json = format_hyperframes_json(&groups, 1.0);
        assert!(hf_json.contains("\"groups\"") && hf_json.contains("\"duration\""));
    });
}

#[test]
fn invalid_config_and_shapes_refuse_with_zero_dispatches() {
    with_gpu(|rt| {
        // 1. Bad configs refuse before any GPU work.
        let mut bad_head_dim = tiny_synthetic_config();
        bad_head_dim.encoder_attention_heads = 4; // 128 / 4 = 32 != 64
        assert!(bad_head_dim.validate().is_err());

        let mut bad_zero = tiny_synthetic_config();
        bad_zero.d_model = 0;
        assert!(bad_zero.validate().is_err());

        let mut bad_eps = tiny_synthetic_config();
        bad_eps.layer_norm_eps = -1e-5;
        assert!(bad_eps.validate().is_err());

        let mut bad_align = tiny_synthetic_config();
        bad_align.alignment_heads = vec![(9, 0)];
        assert!(bad_align.validate().is_err());

        assert!(WhisperConfig::from_config_json(r#"{"model_type":"bert"}"#, None).is_err());

        // 2. Runtime/shape refusals dispatch ZERO GPU kernels.
        let cfg = tiny_synthetic_config();
        let weights = WhisperHostWeights::synthetic(&cfg, 5).unwrap();
        let model = WhisperModel::from_weights(rt, cfg.clone(), &weights, WhisperPrecision::F32).unwrap();
        let mel_ok = random_mel(cfg.num_mel_bins as usize, 16, 1);
        let enc_ok = model.encode_mel(&mel_ok, 16).unwrap();
        let mut sess = model.new_decoder_session().unwrap();

        infer_trace::set_enabled(true);
        let s0 = infer_trace::snapshot();

        // Zero frames, wrong mel len, NaN mel, too many frames.
        assert!(model.encode_mel(&[], 0).is_err());
        assert!(model.encode_mel(&mel_ok[..10], 16).is_err());
        let mut nan_mel = mel_ok.clone();
        nan_mel[7] = f32::NAN;
        assert!(model.encode_mel(&nan_mel, 16).is_err());
        let too_many_frames = (cfg.max_source_positions * 2 + 2) as usize;
        assert!(model
            .encode_mel(
                &vec![0.0; cfg.num_mel_bins as usize * too_many_frames],
                too_many_frames as u32
            )
            .is_err());

        // Empty tokens, OOB token id, exceeding max_target_positions.
        assert!(model.decode_step(&mut sess, &enc_ok, &[]).is_err());
        assert!(model.decode_step(&mut sess, &enc_ok, &[cfg.vocab_size]).is_err());
        let too_many_toks = vec![0u32; cfg.max_target_positions as usize + 1];
        assert!(model.decode_step(&mut sess, &enc_ok, &too_many_toks).is_err());

        // Bad alignment medfilt / num_frames.
        assert!(model.compute_alignment_matrix_gpu(&enc_ok, &[1], &[2], 0, 7).is_err());
        assert!(model
            .compute_alignment_matrix_gpu(&enc_ok, &[1], &[2], 4, 6) // even medfilt
            .is_err());

        let s1 = infer_trace::snapshot();
        infer_trace::set_enabled(false);
        assert_eq!(
            s1.since(&s0).dispatches,
            0,
            "invalid calls must refuse with zero GPU dispatches"
        );
    });
}

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|x| x.to_bits()).collect()
}

fn argmax(row: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best as u32
}

/// `decode_step_with` reads each single-token step's logits in place, from
/// the session's own logits buffer: no byte is copied to the host
/// (`GpuRuntime::take_host_copy_bytes`; Int8 still reads its GEMM scales on
/// the host, so there the counter is compared against that baseline). The
/// `Vec`-returning steps copy each row they return exactly once (today's code
/// copied a single-token row three times): `decode_step` one `[vocab]` row
/// however many tokens it ran, `decode_step_all_logits` `[tokens, vocab]`. Logits bits and
/// greedy tokens are the same through both entries, in every precision. A
/// refused step never calls the closure.
#[test]
fn decode_step_with_reads_logits_in_place_bit_identical_to_decode_step() {
    const STEPS: usize = 4;
    with_gpu(|rt| {
        let cfg = tiny_synthetic_config();
        let row_bytes = cfg.vocab_size as u64 * 4;
        let weights = WhisperHostWeights::synthetic(&cfg, 5).unwrap();
        let n_frames = 128usize;
        let mel = random_mel(cfg.num_mel_bins as usize, n_frames, 21);
        let prompt = [1u32, 9, 17];
        for prec in [
            WhisperPrecision::F32,
            WhisperPrecision::Bf16,
            WhisperPrecision::F16,
            WhisperPrecision::Int8,
        ] {
            let model = WhisperModel::from_weights(rt, cfg.clone(), &weights, prec).unwrap();
            let enc = model.encode_mel(&mel, n_frames as u32).unwrap();
            let (mut copied, mut in_place) = (
                model.new_decoder_session().unwrap(),
                model.new_decoder_session().unwrap(),
            );
            // Int8's GEMMs validate their scales and bias on the host
            // (`i8_pipeline::validate` reads them through `try_read_f32`), so
            // its counter carries those bytes on every pass; they are the same
            // for every entry at one shape, and the logits share is measured
            // over them. The other precisions read nothing else.
            let int8 = prec == WhisperPrecision::Int8;
            rt.take_host_copy_bytes();
            let all = model.decode_step_all_logits(&mut in_place, &enc, &prompt).unwrap();
            let all_bytes = rt.take_host_copy_bytes();
            let first = model.decode_step(&mut copied, &enc, &prompt).unwrap();
            let prompt_bytes = rt.take_host_copy_bytes();
            assert_eq!(
                all_bytes - prompt_bytes,
                (prompt.len() as u64 - 1) * row_bytes,
                "{prec:?}: decode_step_all_logits copies all its rows once, a prompt decode_step the last row"
            );
            if !int8 {
                assert_eq!(prompt_bytes, row_bytes, "{prec:?}: a prompt decode_step copies one row");
            }
            assert_eq!(bits(&first), bits(&all[(prompt.len() - 1) * first.len()..]));

            let mut next = argmax(&first);
            for k in 0..STEPS {
                rt.take_host_copy_bytes();
                let row = model.decode_step(&mut copied, &enc, &[next]).unwrap();
                let step_bytes = rt.take_host_copy_bytes();
                let (tok, got) = model
                    .decode_step_with(&mut in_place, &enc, next, |l| (argmax(l), bits(l)))
                    .unwrap();
                let with_bytes = rt.take_host_copy_bytes();
                assert_eq!(
                    step_bytes - with_bytes,
                    row_bytes,
                    "{prec:?} step {k}: decode_step copies one row more than decode_step_with"
                );
                if !int8 {
                    assert_eq!(with_bytes, 0, "{prec:?} step {k}: decode_step_with copied to the host");
                }
                assert_eq!(got, bits(&row), "{prec:?} step {k}: logits bits differ");
                assert_eq!(tok, argmax(&row), "{prec:?} step {k}: greedy token");
                next = tok;
            }
            assert_eq!(copied.position(), in_place.position());

            let mut called = false;
            let pos = in_place.position();
            assert!(model
                .decode_step_with(&mut in_place, &enc, cfg.vocab_size, |_| called = true)
                .is_err());
            assert!(!called, "{prec:?}: a refused step called the closure");
            assert_eq!(in_place.position(), pos, "{prec:?}: a refused step moved the session");
        }
    });
}
