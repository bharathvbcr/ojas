#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ojas_autograd::{central_diff, gradients_match, Tape};
use ojas_core::{AdamWConfig, Budget, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_io::{encode_f32_as, write_safetensors, StDtype, TensorOut};
use ojas_nn::{
    extract_grads_and_clear, AdamW, DenseArchitecture, DenseCausalLm, DenseCausalLmConfig, Eval,
    Executor, GroupedQueryAttention, Linear, LrSchedule, Module, ParamStore, RotaryEmbedding,
    SwiGluMlp, Trainer, TrainerConfig, TransformerBlock,
};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "ojas_nn_transformer_test_{label}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn exact_cpu(bytes: u64) -> (Budget, CpuBackend) {
    let budget = Budget::new(bytes);
    let backend = CpuBackend::with_threads(budget.clone(), 2).unwrap();
    (budget, backend)
}

fn f32_bits(xs: &[f32]) -> Vec<u32> {
    xs.iter().map(|v| v.to_bits()).collect()
}

fn assert_close_f64(label: &str, got: &[f32], want: &[f64], atol: f64, rtol: f64) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.is_finite(), "{label}[{i}]: non-finite {g}");
        let diff = (f64::from(g) - w).abs();
        let tol = atol + rtol * w.abs();
        assert!(
            diff <= tol,
            "{label}[{i}]: got={g} vs ref={w} (diff={diff:.3e} > tol={tol:.3e})"
        );
    }
}

/// Independent pure-f64 reference implementation of PyTorch/HuggingFace
/// Llama, Qwen2, and Mistral causal LM forward pass.
fn reference_dense_causal_lm_f64(
    cfg: &DenseCausalLmConfig,
    store: &ParamStore,
    ids: &[u32],
    batch: usize,
    seq: usize,
) -> Vec<f64> {
    let get = |name: &str| -> Vec<f64> {
        store
            .get(name)
            .unwrap_or_else(|| panic!("missing param {name}"))
            .tensor()
            .to_f32_vec()
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect()
    };
    let get_opt = |name: &str| -> Option<Vec<f64>> {
        store.get(name).map(|p| {
            p.tensor()
                .to_f32_vec()
                .unwrap()
                .into_iter()
                .map(f64::from)
                .collect()
        })
    };

    let h_dim = cfg.hidden_size;
    let i_dim = cfg.intermediate_size;
    let n_head = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let head_dim = cfg.head_dim;
    let q_dim = n_head * head_dim;
    let kv_dim = n_kv * head_dim;
    let eps = f64::from(cfg.rms_norm_eps);

    let rms_norm = |x: &[f64], w: &[f64], rows: usize, dim: usize| -> Vec<f64> {
        let mut out = vec![0.0; rows * dim];
        for r in 0..rows {
            let row = &x[r * dim..(r + 1) * dim];
            let mean_sq = row.iter().map(|v| v * v).sum::<f64>() / dim as f64;
            let inv = 1.0 / (mean_sq + eps).sqrt();
            for c in 0..dim {
                out[r * dim + c] = row[c] * inv * w[c];
            }
        }
        out
    };

    let linear = |x: &[f64],
                  w: &[f64],
                  b: Option<&[f64]>,
                  rows: usize,
                  in_d: usize,
                  out_d: usize|
     -> Vec<f64> {
        let mut out = vec![0.0; rows * out_d];
        for r in 0..rows {
            for o in 0..out_d {
                let mut acc = b.map_or(0.0, |bv| bv[o]);
                for k in 0..in_d {
                    acc += x[r * in_d + k] * w[o * in_d + k];
                }
                out[r * out_d + o] = acc;
            }
        }
        out
    };

    // Precompute RoPE cos/sin in f64
    let half = head_dim / 2;
    let mut cos = vec![0.0; seq * head_dim];
    let mut sin = vec![0.0; seq * head_dim];
    for t in 0..seq {
        for i in 0..half {
            let inv = cfg.rope_theta.powf(-((2 * i) as f64) / head_dim as f64);
            let (s, c) = ((t as f64) * inv).sin_cos();
            cos[t * head_dim + i] = c;
            cos[t * head_dim + half + i] = c;
            sin[t * head_dim + i] = s;
            sin[t * head_dim + half + i] = s;
        }
    }

    let apply_rope = |x: &[f64], heads: usize| -> Vec<f64> {
        let mut out = vec![0.0; batch * seq * heads * head_dim];
        for b in 0..batch {
            for t in 0..seq {
                for h in 0..heads {
                    let base = ((b * seq + t) * heads + h) * head_dim;
                    for i in 0..half {
                        let x1 = x[base + i];
                        let x2 = x[base + half + i];
                        let c = cos[t * head_dim + i];
                        let s = sin[t * head_dim + i];
                        out[base + i] = x1 * c - x2 * s;
                        out[base + half + i] = x2 * c + x1 * s;
                    }
                }
            }
        }
        out
    };

    // 1. Embedding lookup
    let emb = get("model.embed_tokens.weight");
    let rows = batch * seq;
    let mut hidden = vec![0.0; rows * h_dim];
    for r in 0..rows {
        let tok = ids[r] as usize;
        hidden[r * h_dim..(r + 1) * h_dim].copy_from_slice(&emb[tok * h_dim..(tok + 1) * h_dim]);
    }

    // 2. Transformer layers
    let scale = 1.0 / (head_dim as f64).sqrt();
    let group_size = n_head / n_kv;
    for l in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{l}");
        let norm1 = rms_norm(
            &hidden,
            &get(&format!("{p}.input_layernorm.weight")),
            rows,
            h_dim,
        );

        let q = linear(
            &norm1,
            &get(&format!("{p}.self_attn.q_proj.weight")),
            get_opt(&format!("{p}.self_attn.q_proj.bias")).as_deref(),
            rows,
            h_dim,
            q_dim,
        );
        let k = linear(
            &norm1,
            &get(&format!("{p}.self_attn.k_proj.weight")),
            get_opt(&format!("{p}.self_attn.k_proj.bias")).as_deref(),
            rows,
            h_dim,
            kv_dim,
        );
        let v = linear(
            &norm1,
            &get(&format!("{p}.self_attn.v_proj.weight")),
            get_opt(&format!("{p}.self_attn.v_proj.bias")).as_deref(),
            rows,
            h_dim,
            kv_dim,
        );

        let q = apply_rope(&q, n_head);
        let k = apply_rope(&k, n_kv);

        // Causal GQA SDPA (with optional sliding window)
        let mut attn = vec![0.0; batch * seq * q_dim];
        for b in 0..batch {
            for h in 0..n_head {
                let kvh = h / group_size;
                for tq in 0..seq {
                    let start_k = match cfg.sliding_window {
                        Some(w) => tq.saturating_add(1).saturating_sub(w),
                        None => 0,
                    };
                    let mut scores = Vec::with_capacity(tq - start_k + 1);
                    let mut max_s = f64::NEG_INFINITY;
                    let q_base = ((b * seq + tq) * n_head + h) * head_dim;
                    for tk in start_k..=tq {
                        let k_base = ((b * seq + tk) * n_kv + kvh) * head_dim;
                        let mut dot = 0.0;
                        for d in 0..head_dim {
                            dot += q[q_base + d] * k[k_base + d];
                        }
                        let s = dot * scale;
                        if s > max_s {
                            max_s = s;
                        }
                        scores.push(s);
                    }
                    let mut exps = Vec::with_capacity(scores.len());
                    let mut sum_exp = 0.0;
                    for s in scores {
                        let e = (s - max_s).exp();
                        sum_exp += e;
                        exps.push(e);
                    }
                    let out_base = ((b * seq + tq) * n_head + h) * head_dim;
                    for (idx, tk) in (start_k..=tq).enumerate() {
                        let prob = exps[idx] / sum_exp;
                        let v_base = ((b * seq + tk) * n_kv + kvh) * head_dim;
                        for d in 0..head_dim {
                            attn[out_base + d] += prob * v[v_base + d];
                        }
                    }
                }
            }
        }

        let o = linear(
            &attn,
            &get(&format!("{p}.self_attn.o_proj.weight")),
            get_opt(&format!("{p}.self_attn.o_proj.bias")).as_deref(),
            rows,
            q_dim,
            h_dim,
        );
        for i in 0..hidden.len() {
            hidden[i] += o[i];
        }

        let norm2 = rms_norm(
            &hidden,
            &get(&format!("{p}.post_attention_layernorm.weight")),
            rows,
            h_dim,
        );
        let gate = linear(
            &norm2,
            &get(&format!("{p}.mlp.gate_proj.weight")),
            get_opt(&format!("{p}.mlp.gate_proj.bias")).as_deref(),
            rows,
            h_dim,
            i_dim,
        );
        let up = linear(
            &norm2,
            &get(&format!("{p}.mlp.up_proj.weight")),
            get_opt(&format!("{p}.mlp.up_proj.bias")).as_deref(),
            rows,
            h_dim,
            i_dim,
        );
        let act: Vec<f64> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let down = linear(
            &act,
            &get(&format!("{p}.mlp.down_proj.weight")),
            get_opt(&format!("{p}.mlp.down_proj.bias")).as_deref(),
            rows,
            i_dim,
            h_dim,
        );
        for i in 0..hidden.len() {
            hidden[i] += down[i];
        }
    }

    // 3. Final norm + LM head
    let final_h = rms_norm(&hidden, &get("model.norm.weight"), rows, h_dim);
    let head_w = if cfg.tie_word_embeddings {
        emb
    } else {
        get("lm_head.weight")
    };
    linear(&final_h, &head_w, None, rows, h_dim, cfg.vocab_size)
}

#[test]
fn rotary_embedding_exact_tables_and_tape_eval_bit_identity() {
    let (budget, backend) = exact_cpu(16 * 1024 * 1024);
    let rope = RotaryEmbedding::new(8, 16, 10_000.0, &budget).unwrap();
    assert_eq!(rope.head_dim(), 8);
    assert_eq!(rope.max_seq_len(), 16);
    assert_eq!(rope.rope_theta(), 10_000.0);

    // Check analytical f64 table values
    let cos = rope.cos().to_f32_vec().unwrap();
    let sin = rope.sin().to_f32_vec().unwrap();
    for pos in 0..16 {
        for i in 0..4 {
            let inv = 10_000.0_f64.powf(-((2 * i) as f64) / 8.0);
            let (s, c) = ((pos as f64) * inv).sin_cos();
            assert_eq!(cos[pos * 8 + i].to_bits(), (c as f32).to_bits());
            assert_eq!(cos[pos * 8 + 4 + i].to_bits(), (c as f32).to_bits());
            assert_eq!(sin[pos * 8 + i].to_bits(), (s as f32).to_bits());
            assert_eq!(sin[pos * 8 + 4 + i].to_bits(), (s as f32).to_bits());
        }
    }

    // Tape vs Eval bit-identity with seq_len < max_seq_len and non-zero offset
    let x = Tensor::randn_seeded(&[2, 5, 3, 8], 11, 0, &budget).unwrap();
    let mut tape = Tape::new(backend.clone());
    let x_var = tape.frozen_leaf(x.clone()).unwrap();
    let y_tape_var = rope.apply(&mut tape, &x_var, 3).unwrap();
    let y_tape = tape.value(y_tape_var).unwrap().to_f32_vec().unwrap();

    let mut eval = Eval::new(backend.clone());
    let y_eval = rope.apply(&mut eval, &x, 3).unwrap().to_f32_vec().unwrap();
    assert_eq!(f32_bits(&y_tape), f32_bits(&y_eval));

    // Also Module::forward (offset 0)
    let mut tape = Tape::new(backend.clone());
    let x_var = tape.frozen_leaf(x.clone()).unwrap();
    let y_tape_var = rope.forward(&mut tape, x_var).unwrap();
    let y_tape = tape.value(y_tape_var).unwrap().to_f32_vec().unwrap();
    let y_eval = rope.forward(&mut eval, x).unwrap().to_f32_vec().unwrap();
    assert_eq!(f32_bits(&y_tape), f32_bits(&y_eval));

    // Error cases
    assert!(matches!(
        RotaryEmbedding::new(7, 8, 10_000.0, &budget),
        Err(OjasError::Shape { .. })
    ));
    assert!(matches!(
        RotaryEmbedding::new(8, 0, 10_000.0, &budget),
        Err(OjasError::Shape { .. })
    ));
    assert!(matches!(
        RotaryEmbedding::new(8, 8, -1.0, &budget),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        rope.cos_sin_slice(12, 5, &budget),
        Err(OjasError::OutOfRange { .. })
    ));
}

#[test]
fn composable_blocks_tape_eval_and_thread_count_bit_identity() {
    let (budget, backend_2t) = exact_cpu(32 * 1024 * 1024);
    let backend_1t = CpuBackend::with_threads(budget.clone(), 1).unwrap();
    let mut store = ParamStore::new();

    let rope = RotaryEmbedding::new(4, 16, 10_000.0, &budget).unwrap();
    let gqa = GroupedQueryAttention::new(
        "attn",
        16,
        4,
        2,
        4,
        true,
        false,
        Some(3),
        rope.clone(),
        1,
        &budget,
        &mut store,
    )
    .unwrap();
    let mlp = SwiGluMlp::new("mlp", 16, 24, false, 2, &budget, &mut store).unwrap();
    let block = TransformerBlock::new(
        "block",
        16,
        24,
        4,
        2,
        4,
        1e-5,
        true,
        false,
        false,
        Some(3),
        rope,
        3,
        &budget,
        &mut store,
    )
    .unwrap();

    let x = Tensor::randn_seeded(&[2, 5, 16], 42, 0, &budget).unwrap();

    // Standalone GQA, SwiGluMlp, TransformerBlock all bit-identical across Tape, Eval (2t), and Eval (1t)
    for (name, run_tape, run_eval_2t, run_eval_1t) in [
        (
            "gqa",
            {
                let mut t = Tape::new(backend_2t.clone());
                let v = t.frozen_leaf(x.clone()).unwrap();
                let o = gqa.forward(&mut t, v).unwrap();
                t.value(o).unwrap().to_f32_vec().unwrap()
            },
            {
                let mut e = Eval::new(backend_2t.clone());
                gqa.forward(&mut e, x.clone())
                    .unwrap()
                    .to_f32_vec()
                    .unwrap()
            },
            {
                let mut e = Eval::new(backend_1t.clone());
                gqa.forward(&mut e, x.clone())
                    .unwrap()
                    .to_f32_vec()
                    .unwrap()
            },
        ),
        (
            "mlp",
            {
                let mut t = Tape::new(backend_2t.clone());
                let v = t.frozen_leaf(x.clone()).unwrap();
                let o = mlp.forward(&mut t, v).unwrap();
                t.value(o).unwrap().to_f32_vec().unwrap()
            },
            {
                let mut e = Eval::new(backend_2t.clone());
                mlp.forward(&mut e, x.clone())
                    .unwrap()
                    .to_f32_vec()
                    .unwrap()
            },
            {
                let mut e = Eval::new(backend_1t.clone());
                mlp.forward(&mut e, x.clone())
                    .unwrap()
                    .to_f32_vec()
                    .unwrap()
            },
        ),
        (
            "block",
            {
                let mut t = Tape::new(backend_2t.clone());
                let v = t.frozen_leaf(x.clone()).unwrap();
                let o = block.forward(&mut t, v).unwrap();
                t.value(o).unwrap().to_f32_vec().unwrap()
            },
            {
                let mut e = Eval::new(backend_2t.clone());
                block
                    .forward(&mut e, x.clone())
                    .unwrap()
                    .to_f32_vec()
                    .unwrap()
            },
            {
                let mut e = Eval::new(backend_1t.clone());
                block
                    .forward(&mut e, x.clone())
                    .unwrap()
                    .to_f32_vec()
                    .unwrap()
            },
        ),
    ] {
        assert_eq!(
            f32_bits(&run_tape),
            f32_bits(&run_eval_2t),
            "{name}: tape vs eval mismatch"
        );
        assert_eq!(
            f32_bits(&run_eval_2t),
            f32_bits(&run_eval_1t),
            "{name}: 2t vs 1t mismatch"
        );
    }
}

#[test]
fn dense_causal_lm_llama_qwen2_mistral_reference_parity_and_gradcheck() {
    let configs = vec![
        (
            "llama_untied",
            DenseCausalLmConfig::llama(19, 16, 24, 2, 4, 2, 16, false).unwrap(),
        ),
        (
            "qwen2_tied_qkv_bias",
            DenseCausalLmConfig::qwen2(17, 16, 24, 2, 4, 2, 16, true).unwrap(),
        ),
        (
            "mistral_swa_untied",
            DenseCausalLmConfig::mistral(19, 16, 24, 2, 4, 2, 16, Some(2), false).unwrap(),
        ),
    ];

    for (label, cfg) in configs {
        let (budget, backend) = exact_cpu(64 * 1024 * 1024);
        let mut store = ParamStore::new();
        let model = DenseCausalLm::new(cfg.clone(), 7, &budget, &mut store).unwrap();

        let ids_vec = vec![1u32, 4, 2, 7, 3, 5, 0, 6];
        let targets_vec = vec![4u32, 2, 7, 0, 5, 0, 6, 1];
        let ids = Tensor::from_u32(&ids_vec, &[2, 4], &budget).unwrap();
        let targets = Tensor::from_u32(&targets_vec, &[2, 4], &budget).unwrap();

        // 1. Tape vs Eval bit-identical logits and loss
        let mut tape = Tape::new(backend.clone());
        let logits_tape_var = model.forward_logits(&mut tape, &ids).unwrap();
        let logits_tape = tape.value(logits_tape_var).unwrap().to_f32_vec().unwrap();

        let mut eval = Eval::new(backend.clone());
        let logits_eval = model
            .forward_logits(&mut eval, &ids)
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert_eq!(
            f32_bits(&logits_tape),
            f32_bits(&logits_eval),
            "{label}: Tape and Eval logits must be bit-identical"
        );

        let loss_eval = model
            .forward_loss(&mut eval, &ids, &targets, None)
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let mut tape_loss = Tape::new(backend.clone());
        let loss_var = model
            .forward_loss(&mut tape_loss, &ids, &targets, None)
            .unwrap();
        let loss_tape = tape_loss.value(loss_var).unwrap().to_f32_vec().unwrap();
        assert_eq!(
            f32_bits(&loss_tape),
            f32_bits(&loss_eval),
            "{label}: Tape and Eval loss must be bit-identical"
        );

        // 2. Match independent f64 reference logits
        let ref_logits = reference_dense_causal_lm_f64(&cfg, &store, &ids_vec, 2, 4);
        assert_close_f64(label, &logits_eval, &ref_logits, 1e-5, 1e-4);

        // 3. Analytical gradients from Tape::backward match central finite differences
        tape_loss.backward(loss_var).unwrap();
        let params = store.trainable();
        let grads = extract_grads_and_clear(&mut tape_loss, &params).unwrap();
        assert_eq!(grads.len(), params.len());

        // Check gradients on representative parameters across every layer type:
        // embed_tokens (including tied lm_head), norm1, q/k/v/o proj (and bias),
        // norm2, gate/up/down proj, final norm, and untied lm_head.
        for (p, g_opt) in params.iter().zip(grads.iter()) {
            let g = g_opt
                .as_ref()
                .unwrap_or_else(|| panic!("{label}: missing grad for {}", p.name()));
            let analytic = g.to_f32_vec().unwrap();
            let orig = p.tensor();
            let shape = orig.shape().to_vec();
            let orig_vals: Vec<f64> = orig
                .to_f32_vec()
                .unwrap()
                .into_iter()
                .map(f64::from)
                .collect();

            let numeric = central_diff(&orig_vals, 1e-3, |probe| {
                let probe_f32: Vec<f32> = probe.iter().map(|&v| v as f32).collect();
                let t = Tensor::from_f32(&probe_f32, &shape, &budget)?;
                p.set_tensor(t);
                let mut e = Eval::new(backend.clone());
                let loss = model.forward_loss(&mut e, &ids, &targets, None)?;
                Ok(f64::from(loss.to_f32_vec()?[0]))
            })
            .unwrap();
            p.set_tensor(orig);

            if let Err(msg) = gradients_match(&analytic, &numeric, 2e-2, 2e-2) {
                panic!("{label}: gradcheck failed for {}: {msg}", p.name());
            }
        }
    }
}

#[test]
fn trainer_trains_dense_causal_lm_and_custom_scoring_head() {
    let (budget, backend) = exact_cpu(64 * 1024 * 1024);

    // Scenario A: Causal LM training step via Trainer + AdamW
    {
        let cfg = DenseCausalLmConfig::llama(16, 16, 32, 1, 4, 2, 16, true).unwrap();
        let mut store = ParamStore::new();
        let model = DenseCausalLm::new(cfg, 10, &budget, &mut store).unwrap();
        let ids = Tensor::from_u32(&[1, 2, 3, 4, 2, 3, 4, 5], &[2, 4], &budget).unwrap();
        let targets = Tensor::from_u32(&[2, 3, 4, 5, 3, 4, 5, 6], &[2, 4], &budget).unwrap();

        let opt = AdamW::new(
            &backend,
            store.trainable(),
            AdamWConfig::nanolab(5e-2, 0.0),
            &budget,
        )
        .unwrap();
        let mut trainer = Trainer::new(
            backend.clone(),
            opt,
            TrainerConfig {
                grad_accum_steps: 1,
                max_grad_norm: Some(1.0),
                lr_schedule: LrSchedule::Constant(5e-2),
            },
        )
        .unwrap();

        let first = trainer
            .step(&[(&ids, &targets)], |tape, (bx, by)| {
                model.forward_loss(tape, bx, by, None)
            })
            .unwrap();
        let mut last = first.loss;
        for _ in 0..8 {
            last = trainer
                .step(&[(&ids, &targets)], |tape, (bx, by)| {
                    model.forward_loss(tape, bx, by, None)
                })
                .unwrap()
                .loss;
        }
        assert!(last.is_finite());
        assert!(
            last < first.loss,
            "causal LM loss should decrease: first={}, last={}",
            first.loss,
            last
        );
    }

    // Scenario B: Pretrained Qwen2 backbone + custom binary classification head
    {
        let cfg = DenseCausalLmConfig::qwen2(16, 16, 24, 1, 4, 2, 16, false).unwrap();
        let mut store = ParamStore::new();
        let backbone = DenseCausalLm::new(cfg, 20, &budget, &mut store).unwrap();
        let score_head = Linear::new("score_head", 16, 1, true, 21, &budget, &mut store).unwrap();

        let ids = Tensor::from_u32(&[1, 2, 3, 4, 5, 6, 7, 8], &[2, 4], &budget).unwrap();
        let labels = Tensor::from_f32(&[1.0, 0.0], &[2, 1], &budget).unwrap();

        let opt = AdamW::new(
            &backend,
            store.trainable(),
            AdamWConfig::nanolab(5e-2, 0.0),
            &budget,
        )
        .unwrap();
        let mut trainer = Trainer::new(
            backend.clone(),
            opt,
            TrainerConfig {
                grad_accum_steps: 1,
                max_grad_norm: Some(1.0),
                lr_schedule: LrSchedule::Constant(5e-2),
            },
        )
        .unwrap();

        let first = trainer
            .step(&[(&ids, &labels)], |tape, (bx, by)| {
                let hidden = backbone.forward_hidden(tape, bx)?;
                let pooled = tape.reduce_mean(hidden, 1)?;
                let logits = score_head.forward(tape, pooled)?;
                let target = tape.frozen_leaf((*by).clone())?;
                tape.bce_with_logits(logits, target)
            })
            .unwrap();
        let mut last = first.loss;
        for _ in 0..8 {
            last = trainer
                .step(&[(&ids, &labels)], |tape, (bx, by)| {
                    let hidden = backbone.forward_hidden(tape, bx)?;
                    let pooled = tape.reduce_mean(hidden, 1)?;
                    let logits = score_head.forward(tape, pooled)?;
                    let target = tape.frozen_leaf((*by).clone())?;
                    tape.bce_with_logits(logits, target)
                })
                .unwrap()
                .loss;
        }
        assert!(last.is_finite());
        assert!(
            last < first.loss,
            "scoring head loss should decrease: first={}, last={}",
            first.loss,
            last
        );
    }
}

#[test]
fn hf_config_parser_supports_llama_qwen2_mistral_and_rejects_unsupported() {
    let llama_json = r#"{
        "model_type": "llama",
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 500000.0,
        "hidden_act": "silu",
        "tie_word_embeddings": false
    }"#;
    let llama = DenseCausalLmConfig::from_hf_json(llama_json).unwrap();
    assert_eq!(llama.architecture, DenseArchitecture::Llama);
    assert_eq!(llama.architecture.model_type(), "llama");
    assert_eq!(llama.head_dim, 4);
    assert!(!llama.attention_bias);
    assert!(!llama.attention_output_bias);
    assert_eq!(llama.rope_theta, 500_000.0);
    assert_eq!(llama.sliding_window, None);

    let qwen2_json = r#"{
        "model_type": "qwen2",
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "use_sliding_window": false,
        "sliding_window": 4096,
        "tie_word_embeddings": true
    }"#;
    let qwen2 = DenseCausalLmConfig::from_hf_json(qwen2_json).unwrap();
    assert_eq!(qwen2.architecture, DenseArchitecture::Qwen2);
    assert!(qwen2.attention_bias);
    assert!(!qwen2.attention_output_bias);
    assert_eq!(qwen2.sliding_window, None);
    assert!(qwen2.tie_word_embeddings);

    let mistral_json = r#"{
        "model_type": "mistral",
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 64,
        "sliding_window": 8,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0
    }"#;
    let mistral = DenseCausalLmConfig::from_hf_json(mistral_json).unwrap();
    assert_eq!(mistral.architecture, DenseArchitecture::Mistral);
    assert_eq!(mistral.sliding_window, Some(8));
    assert!(!mistral.attention_bias);

    // Unsupported model_type -> OjasError::Unsupported
    let gpt2_json = r#"{
        "model_type": "gpt2",
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4
    }"#;
    assert!(matches!(
        DenseCausalLmConfig::from_hf_json(gpt2_json),
        Err(OjasError::Unsupported { .. })
    ));

    // Unsupported hidden_act -> OjasError::Unsupported
    let bad_act = llama_json.replace("\"silu\"", "\"gelu\"");
    assert!(matches!(
        DenseCausalLmConfig::from_hf_json(&bad_act),
        Err(OjasError::Unsupported { .. })
    ));

    // Unsupported rope_scaling -> OjasError::Unsupported
    let bad_rope = r#"{
        "model_type": "llama",
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 48,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "rope_scaling": {"type": "su", "factor": 4.0}
    }"#;
    assert!(matches!(
        DenseCausalLmConfig::from_hf_json(bad_rope),
        Err(OjasError::Unsupported { .. })
    ));

    // Unsupported quantization_config -> OjasError::Unsupported
    let quant_json = r#"{
        "model_type": "llama",
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 48,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "quantization_config": {"quant_method": "gptq"}
    }"#;
    assert!(matches!(
        DenseCausalLmConfig::from_hf_json(quant_json),
        Err(OjasError::Unsupported { .. })
    ));
}

#[test]
fn hf_dir_loader_roundtrips_single_bf16_and_sharded_checkpoints() {
    let (budget, backend) = exact_cpu(64 * 1024 * 1024);

    // 1. Single-file BF16 Qwen2 checkpoint with tied embeddings + duplicate lm_head.weight
    {
        let dir = TempDir::new("qwen2_bf16");
        let cfg_json = r#"{
            "model_type": "qwen2",
            "vocab_size": 16,
            "hidden_size": 8,
            "intermediate_size": 12,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "max_position_embeddings": 16,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "tie_word_embeddings": true
        }"#;
        fs::write(dir.path().join("config.json"), cfg_json).unwrap();

        let cfg = DenseCausalLmConfig::from_hf_json(cfg_json).unwrap();
        let mut src_store = ParamStore::new();
        let _src_model = DenseCausalLm::new(cfg, 99, &budget, &mut src_store).unwrap();

        let mut encoded: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
        for p in src_store.all() {
            let vals = p.tensor().to_f32_vec().unwrap();
            let shape: Vec<u64> = p.shape().iter().map(|&d| d as u64).collect();
            let raw = encode_f32_as(StDtype::BF16, &vals).unwrap();
            encoded.push((p.name(), shape, raw));
        }
        // Also include duplicate tied lm_head.weight to verify loader accepts it cleanly
        let emb_p = src_store.get("model.embed_tokens.weight").unwrap();
        let emb_raw = encode_f32_as(StDtype::BF16, &emb_p.tensor().to_f32_vec().unwrap()).unwrap();
        encoded.push((
            "lm_head.weight".to_string(),
            emb_p.shape().iter().map(|&d| d as u64).collect(),
            emb_raw,
        ));
        let entries: Vec<TensorOut<'_>> = encoded
            .iter()
            .map(|(n, s, d)| TensorOut {
                name: n.as_str(),
                dtype: StDtype::BF16,
                shape: s.as_slice(),
                data: d.as_slice(),
            })
            .collect();
        write_safetensors(&dir.path().join("model.safetensors"), &entries, &[]).unwrap();

        let (loaded_model, loaded_store) =
            DenseCausalLm::from_hf_dir(dir.path(), &backend, &budget).unwrap();
        assert_eq!(loaded_model.config().architecture, DenseArchitecture::Qwen2);
        assert_eq!(loaded_store.len(), src_store.len());

        let ids = Tensor::from_u32(&[0, 3, 7, 15], &[1, 4], &budget).unwrap();
        let mut eval = Eval::new(backend.clone());
        let logits = loaded_model.forward_logits(&mut eval, &ids).unwrap();
        assert_eq!(logits.shape(), &[1, 4, 16]);
        assert!(logits.to_f32_vec().unwrap().iter().all(|v| v.is_finite()));
    }

    // 2. Sharded Mistral checkpoint (model.safetensors.index.json + 2 shards)
    {
        let dir = TempDir::new("mistral_sharded");
        let cfg_json = r#"{
            "model_type": "mistral",
            "vocab_size": 16,
            "hidden_size": 8,
            "intermediate_size": 12,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "max_position_embeddings": 16,
            "sliding_window": 3,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "tie_word_embeddings": false
        }"#;
        fs::write(dir.path().join("config.json"), cfg_json).unwrap();

        let cfg = DenseCausalLmConfig::from_hf_json(cfg_json).unwrap();
        let mut src_store = ParamStore::new();
        let src_model = DenseCausalLm::new(cfg, 101, &budget, &mut src_store).unwrap();

        let params = src_store.all();
        let mid = params.len() / 2;
        let mut shard0_data = Vec::new();
        let mut shard1_data = Vec::new();
        let mut weight_map = BTreeMap::new();
        for (i, p) in params.iter().enumerate() {
            let vals = p.tensor().to_f32_vec().unwrap();
            let shape: Vec<u64> = p.shape().iter().map(|&d| d as u64).collect();
            let raw = encode_f32_as(StDtype::F32, &vals).unwrap();
            if i < mid {
                weight_map.insert(p.name(), "model-00001-of-00002.safetensors");
                shard0_data.push((p.name(), shape, raw));
            } else {
                weight_map.insert(p.name(), "model-00002-of-00002.safetensors");
                shard1_data.push((p.name(), shape, raw));
            }
        }
        let s0_entries: Vec<TensorOut<'_>> = shard0_data
            .iter()
            .map(|(n, s, d)| TensorOut {
                name: n,
                dtype: StDtype::F32,
                shape: s,
                data: d,
            })
            .collect();
        let s1_entries: Vec<TensorOut<'_>> = shard1_data
            .iter()
            .map(|(n, s, d)| TensorOut {
                name: n,
                dtype: StDtype::F32,
                shape: s,
                data: d,
            })
            .collect();
        write_safetensors(
            &dir.path().join("model-00001-of-00002.safetensors"),
            &s0_entries,
            &[],
        )
        .unwrap();
        write_safetensors(
            &dir.path().join("model-00002-of-00002.safetensors"),
            &s1_entries,
            &[],
        )
        .unwrap();

        let map_entries: Vec<String> = weight_map
            .iter()
            .map(|(k, v)| format!("\"{k}\":\"{v}\""))
            .collect();
        let index_json = format!("{{\"weight_map\":{{{}}}}}", map_entries.join(","));
        fs::write(dir.path().join("model.safetensors.index.json"), index_json).unwrap();

        let (loaded_model, _loaded_store) =
            DenseCausalLm::from_hf_dir(dir.path(), &backend, &budget).unwrap();
        let ids = Tensor::from_u32(&[1, 2, 3, 4], &[1, 4], &budget).unwrap();
        let mut eval = Eval::new(backend.clone());
        let want = src_model
            .forward_logits(&mut eval, &ids)
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let got = loaded_model
            .forward_logits(&mut eval, &ids)
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert_eq!(f32_bits(&got), f32_bits(&want));
    }
}

#[test]
fn hf_loader_fail_closed_validation_preserves_param_store() {
    let (budget, backend) = exact_cpu(32 * 1024 * 1024);
    let cfg = DenseCausalLmConfig::llama(12, 8, 12, 1, 2, 2, 16, false).unwrap();
    let mut store = ParamStore::new();
    let model = DenseCausalLm::new(cfg, 5, &budget, &mut store).unwrap();

    // Snapshot original weights so we can assert zero mutation after every refusal
    let snapshot: Vec<(String, Vec<u32>)> = store
        .all()
        .iter()
        .map(|p| (p.name(), f32_bits(&p.tensor().to_f32_vec().unwrap())))
        .collect();
    let assert_unchanged = || {
        for (name, bits) in &snapshot {
            let cur = f32_bits(&store.get(name).unwrap().tensor().to_f32_vec().unwrap());
            assert_eq!(&cur, bits, "parameter '{name}' was mutated on failed load");
        }
    };

    type RawEntry = (String, StDtype, Vec<u64>, Vec<u8>);
    fn build_raw<F>(store: &ParamStore, modify: F) -> Vec<RawEntry>
    where
        F: Fn(&str, &[usize], &[f32]) -> Option<RawEntry>,
    {
        let mut out = Vec::new();
        for p in store.all() {
            let vals = p.tensor().to_f32_vec().unwrap();
            if let Some(entry) = modify(&p.name(), &p.shape(), &vals) {
                out.push(entry);
            }
        }
        out
    }

    let dir = TempDir::new("fail_closed");

    // 1. Missing tensor -> OjasError::Shape
    {
        let path = dir.path().join("missing.safetensors");
        let items = build_raw(&store, |name, shape, vals| {
            if name == "lm_head.weight" {
                None
            } else {
                Some((
                    name.to_string(),
                    StDtype::F32,
                    shape.iter().map(|&d| d as u64).collect(),
                    encode_f32_as(StDtype::F32, vals).unwrap(),
                ))
            }
        });
        let entries: Vec<TensorOut<'_>> = items
            .iter()
            .map(|(n, dt, s, d)| TensorOut {
                name: n,
                dtype: *dt,
                shape: s,
                data: d,
            })
            .collect();
        write_safetensors(&path, &entries, &[]).unwrap();
        assert!(matches!(
            model.load_hf_weights(&store, &path, &backend, &budget),
            Err(OjasError::Shape { .. })
        ));
        assert_unchanged();
    }

    // 2. Unexpected tensor -> OjasError::Shape
    {
        let path = dir.path().join("unexpected.safetensors");
        let mut items = build_raw(&store, |name, shape, vals| {
            Some((
                name.to_string(),
                StDtype::F32,
                shape.iter().map(|&d| d as u64).collect(),
                encode_f32_as(StDtype::F32, vals).unwrap(),
            ))
        });
        items.push((
            "bogus.extra.weight".to_string(),
            StDtype::F32,
            vec![2],
            encode_f32_as(StDtype::F32, &[1.0, 2.0]).unwrap(),
        ));
        let entries: Vec<TensorOut<'_>> = items
            .iter()
            .map(|(n, dt, s, d)| TensorOut {
                name: n,
                dtype: *dt,
                shape: s,
                data: d,
            })
            .collect();
        write_safetensors(&path, &entries, &[]).unwrap();
        assert!(matches!(
            model.load_hf_weights(&store, &path, &backend, &budget),
            Err(OjasError::Shape { .. })
        ));
        assert_unchanged();
    }

    // 3. Wrong shape -> OjasError::Shape
    {
        let path = dir.path().join("bad_shape.safetensors");
        let items = build_raw(&store, |name, shape, vals| {
            if name == "model.norm.weight" {
                Some((
                    name.to_string(),
                    StDtype::F32,
                    vec![4],
                    encode_f32_as(StDtype::F32, &vals[..4]).unwrap(),
                ))
            } else {
                Some((
                    name.to_string(),
                    StDtype::F32,
                    shape.iter().map(|&d| d as u64).collect(),
                    encode_f32_as(StDtype::F32, vals).unwrap(),
                ))
            }
        });
        let entries: Vec<TensorOut<'_>> = items
            .iter()
            .map(|(n, dt, s, d)| TensorOut {
                name: n,
                dtype: *dt,
                shape: s,
                data: d,
            })
            .collect();
        write_safetensors(&path, &entries, &[]).unwrap();
        assert!(matches!(
            model.load_hf_weights(&store, &path, &backend, &budget),
            Err(OjasError::Shape { .. })
        ));
        assert_unchanged();
    }

    // 4. Unsupported dtype (I64) -> OjasError::Unsupported
    {
        let path = dir.path().join("bad_dtype.safetensors");
        let items = build_raw(&store, |name, shape, vals| {
            if name == "model.norm.weight" {
                let mut raw = Vec::with_capacity(vals.len() * 8);
                for _ in vals {
                    raw.extend_from_slice(&1i64.to_le_bytes());
                }
                Some((
                    name.to_string(),
                    StDtype::I64,
                    shape.iter().map(|&d| d as u64).collect(),
                    raw,
                ))
            } else {
                Some((
                    name.to_string(),
                    StDtype::F32,
                    shape.iter().map(|&d| d as u64).collect(),
                    encode_f32_as(StDtype::F32, vals).unwrap(),
                ))
            }
        });
        let entries: Vec<TensorOut<'_>> = items
            .iter()
            .map(|(n, dt, s, d)| TensorOut {
                name: n,
                dtype: *dt,
                shape: s,
                data: d,
            })
            .collect();
        write_safetensors(&path, &entries, &[]).unwrap();
        assert!(matches!(
            model.load_hf_weights(&store, &path, &backend, &budget),
            Err(OjasError::Unsupported { .. })
        ));
        assert_unchanged();
    }

    // 5. Non-finite weight (NaN) -> OjasError::NonFinite
    {
        let path = dir.path().join("nan_weight.safetensors");
        let items = build_raw(&store, |name, shape, vals| {
            let mut v = vals.to_vec();
            if name == "lm_head.weight" {
                v[0] = f32::NAN;
            }
            Some((
                name.to_string(),
                StDtype::F32,
                shape.iter().map(|&d| d as u64).collect(),
                encode_f32_as(StDtype::F32, &v).unwrap(),
            ))
        });
        let entries: Vec<TensorOut<'_>> = items
            .iter()
            .map(|(n, dt, s, d)| TensorOut {
                name: n,
                dtype: *dt,
                shape: s,
                data: d,
            })
            .collect();
        write_safetensors(&path, &entries, &[]).unwrap();
        assert!(matches!(
            model.load_hf_weights(&store, &path, &backend, &budget),
            Err(OjasError::NonFinite { .. })
        ));
        assert_unchanged();
    }
}

#[test]
fn tight_budget_returns_capacity_exceeded_cleanly() {
    // 1. RotaryEmbedding allocation exceeds budget
    let tiny = Budget::new(16);
    assert!(matches!(
        RotaryEmbedding::new(8, 16, 10_000.0, &tiny),
        Err(OjasError::CapacityExceeded { .. })
    ));

    // 2. DenseCausalLm::new exceeds budget
    let cfg = DenseCausalLmConfig::llama(32, 16, 32, 2, 4, 2, 32, false).unwrap();
    let small = Budget::new(256);
    let mut store = ParamStore::new();
    assert!(matches!(
        DenseCausalLm::new(cfg.clone(), 1, &small, &mut store),
        Err(OjasError::CapacityExceeded { .. })
    ));

    // 3. Forward pass under tight execution budget
    let init_budget = Budget::new(16 * 1024 * 1024);
    let mut store = ParamStore::new();
    let model = DenseCausalLm::new(cfg, 1, &init_budget, &mut store).unwrap();
    let ids = Tensor::from_u32(&[0, 1, 2, 3], &[1, 4], &init_budget).unwrap();
    let tight_exec_budget = Budget::new(64);
    let mut eval = Eval::new(CpuBackend::new(tight_exec_budget));
    assert!(matches!(
        model.forward_logits(&mut eval, &ids),
        Err(OjasError::CapacityExceeded { .. })
    ));

    // 4. Verify live budget returns to 0 after dropping all tensors/models
    drop(ids);
    drop(model);
    drop(store);
    assert_eq!(init_budget.live_bytes().unwrap(), 0);
}

#[test]
fn qwen3_8b_hf_config_parsing_and_validation() {
    let qwen3_8b_json = r#"{
        "model_type": "qwen3",
        "vocab_size": 151936,
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_hidden_layers": 36,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "max_position_embeddings": 40960,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "hidden_act": "silu",
        "attention_bias": false,
        "attention_dropout": 0.0,
        "tie_word_embeddings": false
    }"#;
    let cfg = DenseCausalLmConfig::from_hf_json(qwen3_8b_json).unwrap();
    assert_eq!(cfg.architecture, DenseArchitecture::Qwen3);
    assert_eq!(cfg.architecture.model_type(), "qwen3");
    assert_eq!(cfg.vocab_size, 151_936);
    assert_eq!(cfg.hidden_size, 4096);
    assert_eq!(cfg.intermediate_size, 12_288);
    assert_eq!(cfg.num_hidden_layers, 36);
    assert_eq!(cfg.num_attention_heads, 32);
    assert_eq!(cfg.num_key_value_heads, 8);
    assert_eq!(cfg.head_dim, 128);
    assert_eq!(cfg.max_position_embeddings, 40_960);
    assert!(!cfg.tie_word_embeddings);
    assert!(!cfg.attention_bias);
    assert!(!cfg.attention_output_bias);
    assert!(cfg.qk_norm);

    // Quantized Qwen3 config must still be rejected fail-closed.
    let quant_qwen3 = qwen3_8b_json.replace(
        r#""tie_word_embeddings": false"#,
        r#""tie_word_embeddings": false, "quantization_config": {"quant_method": "awq"}"#,
    );
    assert!(matches!(
        DenseCausalLmConfig::from_hf_json(&quant_qwen3),
        Err(OjasError::Unsupported { .. })
    ));
}

#[test]
fn gqa_qk_norm_applied_before_rope_differs_from_no_qk_norm() {
    let budget = Budget::new(64 * 1024 * 1024);
    let backend = CpuBackend::new(budget.clone());
    let mut eval = Eval::new(backend);

    let (hidden, num_heads, num_kv_heads, head_dim) = (16, 4, 2, 4);
    let rope = RotaryEmbedding::new(head_dim, 32, 10_000.0, &budget).unwrap();

    let mut store_plain = ParamStore::new();
    let gqa_plain = GroupedQueryAttention::new(
        "self_attn",
        hidden,
        num_heads,
        num_kv_heads,
        head_dim,
        false,
        false,
        None,
        rope.clone(),
        42,
        &budget,
        &mut store_plain,
    )
    .unwrap();
    assert!(gqa_plain.q_norm.is_none());
    assert!(gqa_plain.k_norm.is_none());

    let mut store_qk = ParamStore::new();
    let gqa_qk = GroupedQueryAttention::new_with_qk_norm(
        "self_attn",
        hidden,
        num_heads,
        num_kv_heads,
        head_dim,
        false,
        false,
        Some(1e-6),
        None,
        rope.clone(),
        42,
        &budget,
        &mut store_qk,
    )
    .unwrap();
    assert!(gqa_qk.q_norm.is_some());
    assert!(gqa_qk.k_norm.is_some());

    // Set non-uniform per-head QK-Norm weights so ordering relative to RoPE is observable.
    let q_norm_w = Tensor::from_f32(&[0.5, 1.5, 2.0, 0.25], &[head_dim], &budget).unwrap();
    let k_norm_w = Tensor::from_f32(&[1.25, 0.75, 0.5, 1.75], &[head_dim], &budget).unwrap();
    gqa_qk
        .q_norm
        .as_ref()
        .unwrap()
        .weight
        .set_tensor(q_norm_w.clone());
    gqa_qk
        .k_norm
        .as_ref()
        .unwrap()
        .weight
        .set_tensor(k_norm_w.clone());

    let x_data: Vec<f32> = (0..(2 * 3 * hidden))
        .map(|i| ((i as f32) * 0.37 - 1.2) * 2.5)
        .collect();
    let x = Tensor::from_f32(&x_data, &[2, 3, hidden], &budget).unwrap();

    let out_plain = gqa_plain
        .forward_with_offset(&mut eval, x.clone(), 3)
        .unwrap();
    let out_qk = gqa_qk.forward_with_offset(&mut eval, x.clone(), 3).unwrap();

    let plain_vals = out_plain.f32_slice().unwrap();
    let qk_vals = out_qk.f32_slice().unwrap();
    let max_diff = plain_vals
        .iter()
        .zip(qk_vals.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff > 1e-2,
        "expected QK-Norm to materially change attention output, max_diff={max_diff}"
    );

    // Independently verify pre-RoPE QK-Norm matches manual step-by-step execution.
    let q_proj = gqa_qk.q_proj.forward(&mut eval, x.clone()).unwrap();
    let k_proj = gqa_qk.k_proj.forward(&mut eval, x.clone()).unwrap();
    let v_proj = gqa_qk.v_proj.forward(&mut eval, x).unwrap();
    let q_r = eval.reshape(&q_proj, &[2, 3, num_heads, head_dim]).unwrap();
    let k_r = eval
        .reshape(&k_proj, &[2, 3, num_kv_heads, head_dim])
        .unwrap();
    let v_r = eval
        .reshape(&v_proj, &[2, 3, num_kv_heads, head_dim])
        .unwrap();
    let q_n = eval.rms_norm(&q_r, &q_norm_w, 1e-6).unwrap();
    let k_n = eval.rms_norm(&k_r, &k_norm_w, 1e-6).unwrap();
    let (q_rot, k_rot) = rope.apply_qk(&mut eval, &q_n, &k_n, 3).unwrap();
    let q_t = eval.permute(&q_rot, &[0, 2, 1, 3]).unwrap();
    let k_t = eval.permute(&k_rot, &[0, 2, 1, 3]).unwrap();
    let v_t = eval.permute(&v_r, &[0, 2, 1, 3]).unwrap();
    let attn = eval.causal_sdpa(&q_t, &k_t, &v_t, None).unwrap();
    let attn = eval.permute(&attn, &[0, 2, 1, 3]).unwrap();
    let attn = eval.reshape(&attn, &[2, 3, num_heads * head_dim]).unwrap();
    let expected = gqa_qk.o_proj.forward(&mut eval, attn).unwrap();

    assert_eq!(qk_vals, expected.f32_slice().unwrap());
}

#[test]
fn qwen3_dense_causal_lm_sharded_untied_hf_load() {
    let budget = Budget::new(64 * 1024 * 1024);
    let backend = CpuBackend::new(budget.clone());
    let mut eval = Eval::new(backend.clone());

    let cfg = DenseCausalLmConfig::qwen3(23, 16, 24, 2, 4, 2, 4, 32, false).unwrap();
    let mut src_store = ParamStore::new();
    let src_model = DenseCausalLm::new(cfg, 11, &budget, &mut src_store).unwrap();
    assert!(src_model.lm_head.is_some());
    assert!(src_store
        .all()
        .iter()
        .any(|p| p.name() == "model.layers.0.self_attn.q_norm.weight"));
    assert!(src_store
        .all()
        .iter()
        .any(|p| p.name() == "model.layers.0.self_attn.k_norm.weight"));

    let dir = TempDir::new("qwen3_sharded");

    let cfg_json = r#"{
        "model_type": "qwen3",
        "vocab_size": 23,
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "max_position_embeddings": 32,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": false
    }"#;
    fs::write(dir.path().join("config.json"), cfg_json).unwrap();

    let params = src_store.all();
    let mid = params.len() / 2;
    let shard1 = "model-00001-of-00002.safetensors";
    let shard2 = "model-00002-of-00002.safetensors";

    let mut weight_map_entries = Vec::new();
    for (shard_name, slice) in [(shard1, &params[..mid]), (shard2, &params[mid..])] {
        let mut owned: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
        for p in slice {
            let t = p.tensor();
            let shape: Vec<u64> = t.shape().iter().map(|&d| d as u64).collect();
            let bytes = encode_f32_as(StDtype::F32, t.f32_slice().unwrap()).unwrap();
            weight_map_entries.push(format!(r#""{}": "{}""#, p.name(), shard_name));
            owned.push((p.name(), shape, bytes));
        }
        let entries: Vec<TensorOut<'_>> = owned
            .iter()
            .map(|(n, s, d)| TensorOut {
                name: n,
                dtype: StDtype::F32,
                shape: s,
                data: d,
            })
            .collect();
        write_safetensors(&dir.path().join(shard_name), &entries, &[]).unwrap();
    }
    let index_json = format!(
        r#"{{"metadata": {{"total_size": 0}}, "weight_map": {{{}}}}}"#,
        weight_map_entries.join(", ")
    );
    fs::write(dir.path().join("model.safetensors.index.json"), index_json).unwrap();

    let (loaded, _loaded_store) =
        DenseCausalLm::from_hf_dir(dir.path(), &backend, &budget).unwrap();
    let ids = Tensor::from_u32(&[1, 5, 9, 2], &[1, 4], &budget).unwrap();
    let expected = src_model.forward_logits(&mut eval, &ids).unwrap();
    let actual = loaded.forward_logits(&mut eval, &ids).unwrap();
    assert_eq!(expected.f32_slice().unwrap(), actual.f32_slice().unwrap());
}

#[test]
fn hf_config_parses_all_rope_scaling_modes_and_builds_scaled_rope() {
    use ojas_core::{rope_tables_1d, RopeScaling};

    let cases: &[(&str, RopeScaling)] = &[
        (r#"{"rope_type": "default"}"#, RopeScaling::Default),
        (
            r#"{"type": "linear", "factor": 2.0}"#,
            RopeScaling::Linear { factor: 2.0 },
        ),
        (
            r#"{"rope_type": "dynamic", "factor": 2.5, "original_max_position_embeddings": 8}"#,
            RopeScaling::DynamicNtk {
                factor: 2.5,
                original_max_position_embeddings: 8,
            },
        ),
        (
            r#"{"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 8, "beta_fast": 32.0, "beta_slow": 1.0, "attention_factor": 1.1}"#,
            RopeScaling::Yarn {
                factor: 4.0,
                original_max_position_embeddings: 8,
                beta_fast: 32.0,
                beta_slow: 1.0,
                attention_factor: Some(1.1),
            },
        ),
        (
            r#"{"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8}"#,
            RopeScaling::Llama3 {
                factor: 8.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max_position_embeddings: 8,
            },
        ),
    ];

    let (budget, backend) = exact_cpu(64 * 1024 * 1024);
    for (scaling_json, expected) in cases {
        let json = format!(
            r#"{{
                "model_type": "llama",
                "vocab_size": 16,
                "hidden_size": 16,
                "intermediate_size": 24,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "max_position_embeddings": 16,
                "rope_theta": 10000.0,
                "rope_scaling": {scaling_json}
            }}"#
        );
        let cfg = DenseCausalLmConfig::from_hf_json(&json).unwrap();
        assert_eq!(cfg.rope_scaling, *expected);

        let rope = RotaryEmbedding::new_with_scaling(
            cfg.head_dim,
            cfg.max_position_embeddings,
            cfg.rope_theta,
            cfg.rope_scaling,
            &budget,
        )
        .unwrap();
        assert_eq!(rope.rope_scaling(), *expected);
        if *expected != RopeScaling::Default {
            let pos: Vec<u32> = (0..cfg.max_position_embeddings as u32).collect();
            let (ref_cos, ref_sin) =
                rope_tables_1d(&pos, cfg.head_dim, cfg.rope_theta, *expected, &budget).unwrap();
            assert_eq!(
                rope.cos().f32_slice().unwrap(),
                ref_cos.f32_slice().unwrap()
            );
            assert_eq!(
                rope.sin().f32_slice().unwrap(),
                ref_sin.f32_slice().unwrap()
            );
        }

        let mut store = ParamStore::new();
        let model = DenseCausalLm::new(cfg, 7, &budget, &mut store).unwrap();
        let ids = Tensor::from_u32(&[1, 2, 3, 4], &[1, 4], &budget).unwrap();
        let targets = Tensor::from_u32(&[2, 3, 4, 5], &[1, 4], &budget).unwrap();
        let mut tape = Tape::new(backend.clone());
        let loss = model.forward_loss(&mut tape, &ids, &targets, None).unwrap();
        assert!(tape.value(loss).unwrap().f32_slice().unwrap()[0].is_finite());
        tape.backward(loss).unwrap();
        let grads = extract_grads_and_clear(&mut tape, &store.trainable()).unwrap();
        assert!(!grads.is_empty());
    }
}

#[test]
fn swiglu_mlp_uses_fused_swiglu_forward_and_backward() {
    let (budget, backend) = exact_cpu(64 * 1024 * 1024);
    let mut store = ParamStore::new();
    let mlp = SwiGluMlp::new("mlp", 8, 12, false, 11, &budget, &mut store).unwrap();
    let x = Tensor::randn_seeded(&[2, 3, 8], 19, 0, &budget).unwrap();

    // Eval forward must match Tape forward bit-for-bit on Exact CPU.
    let mut eval = Eval::new(backend.clone());
    let eval_out = mlp.forward(&mut eval, x.clone()).unwrap();

    let mut tape = Tape::new(backend.clone());
    let x_var = tape.leaf(x.clone()).unwrap();
    let tape_out = mlp.forward(&mut tape, x_var).unwrap();
    assert_eq!(
        eval_out.f32_slice().unwrap(),
        tape.value(tape_out).unwrap().f32_slice().unwrap()
    );

    // Verify backward gradients through fused swiglu_backward are finite and non-zero.
    let target = Tensor::randn_seeded(&[2, 3, 8], 23, 0, &budget).unwrap();
    let target_var = tape.frozen_leaf(target).unwrap();
    let loss = tape.mse_loss(tape_out, target_var).unwrap();
    tape.backward(loss).unwrap();
    let x_grad = match tape.grad(x_var).unwrap() {
        ojas_autograd::Grad::Present(t) => t.f32_slice().unwrap().to_vec(),
        other => panic!("expected Grad::Present, got {other:?}"),
    };
    assert!(x_grad.iter().all(|v| v.is_finite()));
    assert!(x_grad.iter().any(|v| v.abs() > 1e-6));
    let grads = extract_grads_and_clear(&mut tape, &store.trainable()).unwrap();
    assert_eq!(grads.len(), 3);
}

#[test]
fn load_hf_weights_missing_path_returns_io_error() {
    let (budget, backend) = exact_cpu(64 * 1024 * 1024);
    let cfg = DenseCausalLmConfig::llama(32, 16, 32, 1, 2, 2, 16, false).unwrap();
    let mut store = ParamStore::new();
    let model = DenseCausalLm::new(cfg, 7, &budget, &mut store).unwrap();

    let missing = std::env::temp_dir().join(format!(
        "ojas-missing-hf-weights-{}.safetensors",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&missing);

    let err = model
        .load_hf_weights(&store, &missing, &backend, &budget)
        .unwrap_err();
    assert!(
        !matches!(err, OjasError::Backend { .. }),
        "missing safetensors file should not be classified as OjasError::Backend: {err:?}"
    );
    match err {
        OjasError::Io { op, detail } => {
            assert_eq!(op, "DenseCausalLm::load_hf_weights");
            assert!(
                detail.contains(&missing.display().to_string()),
                "expected missing path in detail: {detail}"
            );
        }
        other => panic!("expected OjasError::Io, got {other:?}"),
    }
}
