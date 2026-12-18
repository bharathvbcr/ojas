//! Parity, gradcheck, multi-shard checkpoint loading, and fail-closed config
//! tests for `ojas_model::qwen3` (`Qwen3ForCausalLM` / `Qwen3Model` pure dense).

use std::fs;
use std::path::Path;

use ojas_autograd::{Grad, Tape};
use ojas_core::{Budget, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_io::{SafeTensorsWriter, StDtype, TensorSpec};
use ojas_model::qwen3::{
    bind, forward_hidden, forward_logits, forward_loss, hf_tensors, init_params, load_hf_from_path,
    Qwen3Params, Qwen3Spec, Qwen3Tables, LM_HEAD_NAME, MODEL_PREFIX,
};
use ojas_model::{ActivationCheckpoint, Eval, Graph, DEFAULT_CE_CHUNK};

fn rms_norm_f64(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let d = w.len();
    assert_eq!(x.len() % d, 0);
    let mut out = vec![0.0; x.len()];
    for (src, dst) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        let ms: f64 = src.iter().map(|&v| v * v).sum::<f64>() / d as f64;
        let inv = 1.0 / (ms + eps).sqrt();
        for i in 0..d {
            dst[i] = src[i] * inv * w[i];
        }
    }
    out
}

fn linear_f64(x: &[f64], in_dim: usize, w: &[f64], out_dim: usize) -> Vec<f64> {
    assert_eq!(x.len() % in_dim, 0);
    assert_eq!(w.len(), out_dim * in_dim);
    let rows = x.len() / in_dim;
    let mut out = vec![0.0; rows * out_dim];
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        for o in 0..out_dim {
            let wo = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = 0.0;
            for k in 0..in_dim {
                acc += xr[k] * wo[k];
            }
            out[r * out_dim + o] = acc;
        }
    }
    out
}

fn f32_to_f64(t: &Tensor) -> Vec<f64> {
    t.f32_slice()
        .unwrap()
        .iter()
        .map(|&v| f64::from(v))
        .collect()
}

/// Independent f64 reference implementation of PyTorch `Qwen3ForCausalLM`
/// (`Qwen3Model` + untied/tied `lm_head`).
fn reference_qwen3_forward(
    spec: &Qwen3Spec,
    params: &Qwen3Params<Tensor>,
    tokens: &[u32],
    b: usize,
    t: usize,
) -> (Vec<f64>, Vec<f64>) {
    let h = spec.hidden;
    let inter = spec.intermediate;
    let d = spec.head_dim;
    let half = d / 2;
    let eps = f64::from(spec.eps);
    let embed = f32_to_f64(&params.embed);

    // 1. Embedding lookup
    let mut x = vec![0.0; b * t * h];
    for (idx, &tok) in tokens.iter().enumerate() {
        let tok = tok as usize;
        x[idx * h..(idx + 1) * h].copy_from_slice(&embed[tok * h..(tok + 1) * h]);
    }

    // Precompute full RoPE cos/sin
    let mut cos = vec![0.0; t * d];
    let mut sin = vec![0.0; t * d];
    for pos in 0..t {
        for i in 0..half {
            let inv = spec.rope_theta.powf(-((2 * i) as f64) / d as f64);
            let (s, c) = ((pos as f64) * inv).sin_cos();
            cos[pos * d + i] = c;
            cos[pos * d + half + i] = c;
            sin[pos * d + i] = s;
            sin[pos * d + half + i] = s;
        }
    }

    let gqa_ratio = spec.q_heads / spec.kv_heads;
    let scale = 1.0 / (d as f64).sqrt();

    for layer in &params.layers {
        let h_in = rms_norm_f64(&x, &f32_to_f64(&layer.input_norm), eps);
        let q_proj = linear_f64(&h_in, h, &f32_to_f64(&layer.attn.wq), spec.q_heads * d);
        let k_proj = linear_f64(&h_in, h, &f32_to_f64(&layer.attn.wk), spec.kv_heads * d);
        let v_proj = linear_f64(&h_in, h, &f32_to_f64(&layer.attn.wv), spec.kv_heads * d);

        // Per-head QK RMSNorm
        let mut q = rms_norm_f64(&q_proj, &f32_to_f64(&layer.attn.q_norm), eps);
        let mut k = rms_norm_f64(&k_proj, &f32_to_f64(&layer.attn.k_norm), eps);

        // Full half-split RoPE
        for bi in 0..b {
            for pos in 0..t {
                for hi in 0..spec.q_heads {
                    let base = ((bi * t + pos) * spec.q_heads + hi) * d;
                    for i in 0..half {
                        let x1 = q[base + i];
                        let x2 = q[base + half + i];
                        let c = cos[pos * d + i];
                        let s = sin[pos * d + i];
                        q[base + i] = x1 * c - x2 * s;
                        q[base + half + i] = x2 * c + x1 * s;
                    }
                }
                for hi in 0..spec.kv_heads {
                    let base = ((bi * t + pos) * spec.kv_heads + hi) * d;
                    for i in 0..half {
                        let x1 = k[base + i];
                        let x2 = k[base + half + i];
                        let c = cos[pos * d + i];
                        let s = sin[pos * d + i];
                        k[base + i] = x1 * c - x2 * s;
                        k[base + half + i] = x2 * c + x1 * s;
                    }
                }
            }
        }

        // Causal GQA SDPA
        let mut attn = vec![0.0; b * t * spec.q_heads * d];
        for bi in 0..b {
            for qh in 0..spec.q_heads {
                let kvh = qh / gqa_ratio;
                for qi in 0..t {
                    let q_base = ((bi * t + qi) * spec.q_heads + qh) * d;
                    let mut scores = vec![0.0; qi + 1];
                    let mut max_s = f64::NEG_INFINITY;
                    for (ki, score) in scores.iter_mut().enumerate().take(qi + 1) {
                        let k_base = ((bi * t + ki) * spec.kv_heads + kvh) * d;
                        let mut dot = 0.0;
                        for j in 0..d {
                            dot += q[q_base + j] * k[k_base + j];
                        }
                        let s = dot * scale;
                        *score = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut denom = 0.0;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        denom += *s;
                    }
                    let out_base = ((bi * t + qi) * spec.q_heads + qh) * d;
                    for (ki, &score) in scores.iter().enumerate().take(qi + 1) {
                        let p = score / denom;
                        let v_base = ((bi * t + ki) * spec.kv_heads + kvh) * d;
                        for j in 0..d {
                            attn[out_base + j] += p * v_proj[v_base + j];
                        }
                    }
                }
            }
        }

        let o = linear_f64(&attn, spec.q_heads * d, &f32_to_f64(&layer.attn.wo), h);
        for (xi, oi) in x.iter_mut().zip(o.iter()) {
            *xi += *oi;
        }

        // SwiGLU MLP
        let h2 = rms_norm_f64(&x, &f32_to_f64(&layer.post_norm), eps);
        let gate = linear_f64(&h2, h, &f32_to_f64(&layer.gate), inter);
        let up = linear_f64(&h2, h, &f32_to_f64(&layer.up), inter);
        let act: Vec<f64> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let down = linear_f64(&act, inter, &f32_to_f64(&layer.down), h);
        for (xi, di) in x.iter_mut().zip(down.iter()) {
            *xi += *di;
        }
    }

    let hidden = rms_norm_f64(&x, &f32_to_f64(&params.norm), eps);
    let head_w = if spec.tie_word_embeddings {
        embed
    } else {
        f32_to_f64(params.lm_head.as_ref().unwrap())
    };
    let logits = linear_f64(&hidden, h, &head_w, spec.vocab);
    (hidden, logits)
}

#[test]
fn qwen3_forward_matches_f64_reference_and_eval_tape_are_bit_identical() {
    let spec = Qwen3Spec::tiny();
    let budget = Budget::new(1 << 28);
    let params = init_params(&spec, 42, &budget).unwrap();
    let (b, t) = (2, 6);
    let tok_ids: Vec<u32> = (0..(b * t))
        .map(|i| ((i * 7 + 3) % spec.vocab) as u32)
        .collect();
    let tokens = Tensor::from_u32(&tok_ids, &[b, t], &budget).unwrap();
    let tables = Qwen3Tables::new(&spec, t, &budget).unwrap();

    let (ref_hidden, ref_logits) = reference_qwen3_forward(&spec, &params, &tok_ids, b, t);

    let backend_eval = CpuBackend::new(Budget::new(1 << 28)).with_numerics(Numerics::Exact);
    let mut eval = Eval::new(backend_eval);
    let eval_p = bind(&mut eval, &params).unwrap();
    let eval_h = forward_hidden(
        &mut eval,
        &spec,
        &eval_p,
        &tokens,
        &tables,
        ActivationCheckpoint::Off,
    )
    .unwrap();
    let eval_l = forward_logits(
        &mut eval,
        &spec,
        &eval_p,
        &tokens,
        &tables,
        ActivationCheckpoint::Off,
    )
    .unwrap();

    let backend_tape = CpuBackend::new(Budget::new(1 << 28)).with_numerics(Numerics::Exact);
    let mut tape = Tape::new(backend_tape);
    let tape_p = bind(&mut tape, &params).unwrap();
    let tape_l_var = forward_logits(
        &mut tape,
        &spec,
        &tape_p,
        &tokens,
        &tables,
        ActivationCheckpoint::Blocks,
    )
    .unwrap();
    let tape_l = tape.tensor(&tape_l_var).unwrap().clone();

    // Eval and Tape must be bit-identical under Numerics::Exact.
    assert_eq!(eval_l.f32_slice().unwrap(), tape_l.f32_slice().unwrap());

    // Hidden and logits must match the independent f64 Qwen3ForCausalLM reference.
    let max_h_err = eval_h
        .f32_slice()
        .unwrap()
        .iter()
        .zip(ref_hidden.iter())
        .map(|(&g, &r)| (f64::from(g) - r).abs())
        .fold(0.0f64, f64::max);
    let max_l_err = eval_l
        .f32_slice()
        .unwrap()
        .iter()
        .zip(ref_logits.iter())
        .map(|(&g, &r)| (f64::from(g) - r).abs())
        .fold(0.0f64, f64::max);
    assert!(max_h_err < 1e-5, "hidden max err {max_h_err}");
    assert!(max_l_err < 1e-5, "logits max err {max_l_err}");
}

#[test]
fn qwen3_backward_matches_central_differences_including_untied_lm_head() {
    let spec = Qwen3Spec {
        vocab: 16,
        hidden: 16,
        intermediate: 24,
        num_layers: 1,
        q_heads: 2,
        kv_heads: 1,
        head_dim: 8,
        rope_theta: 1_000_000.0,
        eps: 1e-6,
        tie_word_embeddings: false,
        max_positions: Some(16),
    };
    let budget = Budget::new(1 << 28);
    let params = init_params(&spec, 99, &budget).unwrap();
    let (b, t) = (1, 4);
    let tok_ids: Vec<u32> = vec![1, 5, 3, 9];
    let tgt_ids: Vec<u32> = vec![5, 3, 9, 2];
    let tokens = Tensor::from_u32(&tok_ids, &[b, t], &budget).unwrap();
    let targets = Tensor::from_u32(&tgt_ids, &[b * t], &budget).unwrap();
    let tables = Qwen3Tables::new(&spec, t, &budget).unwrap();

    let backend = CpuBackend::new(Budget::new(1 << 28)).with_numerics(Numerics::Exact);
    let mut tape = Tape::new(backend);
    let bound = bind(&mut tape, &params).unwrap();
    let loss = forward_loss(
        &mut tape,
        &spec,
        &bound,
        &tokens,
        &targets,
        &tables,
        ActivationCheckpoint::Blocks,
        None,
        DEFAULT_CE_CHUNK,
    )
    .unwrap();
    tape.backward(loss).unwrap();

    let Grad::Present(grad_q_norm) = tape.take_grad(bound.layers[0].attn.q_norm).unwrap() else {
        panic!("expected q_norm gradient");
    };
    let Grad::Present(grad_lm_head) = tape.take_grad(bound.lm_head.unwrap()).unwrap() else {
        panic!("expected lm_head gradient");
    };

    let eval_loss = |p: &Qwen3Params<Tensor>| -> f64 {
        let be = CpuBackend::new(Budget::new(1 << 28)).with_numerics(Numerics::Exact);
        let mut ev = Eval::new(be);
        let bp = bind(&mut ev, p).unwrap();
        let l = forward_loss(
            &mut ev,
            &spec,
            &bp,
            &tokens,
            &targets,
            &tables,
            ActivationCheckpoint::Off,
            None,
            DEFAULT_CE_CHUNK,
        )
        .unwrap();
        f64::from(l.f32_slice().unwrap()[0])
    };

    let eps = 1e-3f32;
    // Check q_norm[0]
    let mut p_plus = params.clone();
    let mut p_minus = params.clone();
    {
        let mut v = p_plus.layers[0].attn.q_norm.f32_slice().unwrap().to_vec();
        v[0] += eps;
        p_plus.layers[0].attn.q_norm = Tensor::from_f32(&v, &[spec.head_dim], &budget).unwrap();
    }
    {
        let mut v = p_minus.layers[0].attn.q_norm.f32_slice().unwrap().to_vec();
        v[0] -= eps;
        p_minus.layers[0].attn.q_norm = Tensor::from_f32(&v, &[spec.head_dim], &budget).unwrap();
    }
    let fd_qn = (eval_loss(&p_plus) - eval_loss(&p_minus)) / (2.0 * f64::from(eps));
    let ana_qn = f64::from(grad_q_norm.f32_slice().unwrap()[0]);
    assert!(
        (fd_qn - ana_qn).abs() < 1e-3,
        "q_norm[0] grad mismatch: ana={ana_qn} fd={fd_qn}"
    );

    // Check untied lm_head[2 * hidden + 0]
    let idx = 2 * spec.hidden;
    let mut p_plus = params.clone();
    let mut p_minus = params.clone();
    {
        let mut v = p_plus
            .lm_head
            .as_ref()
            .unwrap()
            .f32_slice()
            .unwrap()
            .to_vec();
        v[idx] += eps;
        p_plus.lm_head = Some(Tensor::from_f32(&v, &[spec.vocab, spec.hidden], &budget).unwrap());
    }
    {
        let mut v = p_minus
            .lm_head
            .as_ref()
            .unwrap()
            .f32_slice()
            .unwrap()
            .to_vec();
        v[idx] -= eps;
        p_minus.lm_head = Some(Tensor::from_f32(&v, &[spec.vocab, spec.hidden], &budget).unwrap());
    }
    let fd_head = (eval_loss(&p_plus) - eval_loss(&p_minus)) / (2.0 * f64::from(eps));
    let ana_head = f64::from(grad_lm_head.f32_slice().unwrap()[idx]);
    assert!(
        (fd_head - ana_head).abs() < 1e-3,
        "lm_head[{idx}] grad mismatch: ana={ana_head} fd={fd_head}"
    );
}

fn write_shard(path: &Path, tensors: &[(&str, &Tensor)]) {
    let shapes: Vec<Vec<u64>> = tensors
        .iter()
        .map(|(_, t)| t.shape().iter().map(|&d| d as u64).collect())
        .collect();
    let specs: Vec<TensorSpec<'_>> = tensors
        .iter()
        .zip(shapes.iter())
        .map(|((name, _), shape)| TensorSpec {
            name,
            dtype: StDtype::F32,
            shape: shape.as_slice(),
        })
        .collect();
    let file = fs::File::create(path).unwrap();
    let mut w = SafeTensorsWriter::new(file, &specs, &[]).unwrap();
    for (name, t) in tensors {
        let bytes: Vec<u8> = t
            .f32_slice()
            .unwrap()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        w.write(name, &bytes).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn qwen3_multi_shard_checkpoint_roundtrip_and_moe_refusal() {
    let spec = Qwen3Spec::tiny();
    let budget = Budget::new(1 << 28);
    let params = init_params(&spec, 7, &budget).unwrap();

    let tmp = std::env::temp_dir().join(format!("ojas-qwen3-sharded-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let config_json = format!(
        r#"{{
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "vocab_size": {},
            "hidden_size": {},
            "intermediate_size": {},
            "num_hidden_layers": {},
            "num_attention_heads": {},
            "num_key_value_heads": {},
            "head_dim": {},
            "rope_theta": {},
            "rms_norm_eps": {},
            "tie_word_embeddings": false,
            "max_position_embeddings": 64,
            "hidden_act": "silu",
            "attention_bias": false
        }}"#,
        spec.vocab,
        spec.hidden,
        spec.intermediate,
        spec.num_layers,
        spec.q_heads,
        spec.kv_heads,
        spec.head_dim,
        spec.rope_theta,
        spec.eps
    );
    fs::write(tmp.join("config.json"), &config_json).unwrap();

    // Split tensors across 2 shards
    let mut all: Vec<(String, &Tensor)> = Vec::new();
    all.push((format!("{MODEL_PREFIX}embed_tokens.weight"), &params.embed));
    for (i, l) in params.layers.iter().enumerate() {
        let p = format!("{MODEL_PREFIX}layers.{i}.");
        all.push((format!("{p}input_layernorm.weight"), &l.input_norm));
        all.push((format!("{p}self_attn.q_proj.weight"), &l.attn.wq));
        all.push((format!("{p}self_attn.k_proj.weight"), &l.attn.wk));
        all.push((format!("{p}self_attn.v_proj.weight"), &l.attn.wv));
        all.push((format!("{p}self_attn.o_proj.weight"), &l.attn.wo));
        all.push((format!("{p}self_attn.q_norm.weight"), &l.attn.q_norm));
        all.push((format!("{p}self_attn.k_norm.weight"), &l.attn.k_norm));
        all.push((format!("{p}post_attention_layernorm.weight"), &l.post_norm));
        all.push((format!("{p}mlp.gate_proj.weight"), &l.gate));
        all.push((format!("{p}mlp.up_proj.weight"), &l.up));
        all.push((format!("{p}mlp.down_proj.weight"), &l.down));
    }
    all.push((format!("{MODEL_PREFIX}norm.weight"), &params.norm));
    all.push((LM_HEAD_NAME.to_string(), params.lm_head.as_ref().unwrap()));

    assert_eq!(all.len(), hf_tensors(&spec).unwrap().len());
    let mid = all.len() / 2;
    let shard1: Vec<(&str, &Tensor)> = all[..mid].iter().map(|(k, v)| (k.as_str(), *v)).collect();
    let shard2: Vec<(&str, &Tensor)> = all[mid..].iter().map(|(k, v)| (k.as_str(), *v)).collect();
    write_shard(&tmp.join("model-00001-of-00002.safetensors"), &shard1);
    write_shard(&tmp.join("model-00002-of-00002.safetensors"), &shard2);

    let mut entries = Vec::new();
    for (k, _) in &shard1 {
        entries.push(format!(r#""{k}": "model-00001-of-00002.safetensors""#));
    }
    for (k, _) in &shard2 {
        entries.push(format!(r#""{k}": "model-00002-of-00002.safetensors""#));
    }
    let index_json = format!(
        r#"{{"metadata": {{}}, "weight_map": {{{}}}}}"#,
        entries.join(",")
    );
    fs::write(tmp.join("model.safetensors.index.json"), index_json).unwrap();

    let (loaded_spec, loaded_params) = load_hf_from_path(&tmp, &budget).unwrap();
    assert_eq!(loaded_spec, spec);
    assert_eq!(
        loaded_params.embed.f32_slice().unwrap(),
        params.embed.f32_slice().unwrap()
    );
    assert_eq!(
        loaded_params.lm_head.as_ref().unwrap().f32_slice().unwrap(),
        params.lm_head.as_ref().unwrap().f32_slice().unwrap()
    );

    // Injecting sparse MoE key into config.json must fail closed before reading weights.
    let moe_config = config_json.replacen('{', r#"{"num_experts": 64,"#, 1);
    fs::write(tmp.join("config.json"), moe_config).unwrap();
    let err = load_hf_from_path(&tmp, &budget).unwrap_err();
    assert!(matches!(err, OjasError::Unsupported { .. }), "got {err:?}");

    let _ = fs::remove_dir_all(&tmp);
}
