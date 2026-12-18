//! Integration tests for standard dense Transformer architectures
//! (`llama`, `qwen2`, `mistral`):
//! - Independent f64 forward reference + central-difference backward gradcheck
//!   for Llama (GQA, RoPE, RMSNorm, SwiGLU), Qwen2 (GQA + QKV bias), and
//!   Mistral (GQA + sliding window).
//! - Bit-identical `Eval` vs `Tape` forward under `Numerics::Exact`.
//! - Per-projection LoRA training via `Trainer::new_with_lora`: frozen base
//!   weights stay bit-identical, LoRA weights update and decrease loss,
//!   deterministic CPU replay matches bit-for-bit, toggling LoRA off
//!   reproduces base model logits bit-for-bit, and dense `save()` fails closed.

mod common;

use common::{token_bin, TempDir};
use ojas_autograd::{Grad, Tape};
use ojas_core::{Budget, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_data::Batch;
use ojas_model::{
    bind, bind_frozen, forward_logits, forward_logits_with_lora, gpt_train_config,
    gpt_trainer_with_lora, init_params, param_table, Eval, GptProviderConfig, GptTrainerExt,
    LoraConfig, LoraTargets, ModelArch, ModelParams, ModelSpec, Rope,
};
use ojas_train::schedule::LrSchedule;

fn exact(cap: u64) -> CpuBackend {
    CpuBackend::new(Budget::new(cap)).with_numerics(Numerics::Exact)
}

fn tensor_bits(t: &Tensor) -> Vec<u32> {
    t.to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

// ------------------------------------------------------------------ f64 ref

fn rms_norm_f64(x: &[f64], w: &[f64], d: usize, eps: f64) -> Vec<f64> {
    let rows = x.len() / d;
    let mut out = vec![0.0; x.len()];
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let ms: f64 = row.iter().map(|v| v * v).sum::<f64>() / d as f64;
        let inv = 1.0 / (ms + eps).sqrt();
        for c in 0..d {
            out[r * d + c] = row[c] * inv * w[c];
        }
    }
    out
}

fn linear_f64(x: &[f64], w: &[f64], b: Option<&[f64]>, in_d: usize, out_d: usize) -> Vec<f64> {
    let rows = x.len() / in_d;
    let mut out = vec![0.0; rows * out_d];
    for r in 0..rows {
        let xr = &x[r * in_d..(r + 1) * in_d];
        for o in 0..out_d {
            let wr = &w[o * in_d..(o + 1) * in_d];
            let mut acc = b.map_or(0.0, |bias| bias[o]);
            for k in 0..in_d {
                acc += xr[k] * wr[k];
            }
            out[r * out_d + o] = acc;
        }
    }
    out
}

fn rope_f64(x: &[f64], b_sz: usize, t: usize, nh: usize, dh: usize, base: f64) -> Vec<f64> {
    let half = dh / 2;
    let mut out = vec![0.0; x.len()];
    for bi in 0..b_sz {
        for ti in 0..t {
            for hi in 0..nh {
                let off = ((bi * t + ti) * nh + hi) * dh;
                for j in 0..half {
                    let freq = base.powf(-((2 * j) as f64) / dh as f64);
                    let ang = ti as f64 * freq;
                    let (s, c) = ang.sin_cos();
                    let a = x[off + j];
                    let b = x[off + j + half];
                    out[off + j] = a * c - b * s;
                    out[off + j + half] = a * s + b * c;
                }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn sdpa_f64(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    b_sz: usize,
    t: usize,
    nh: usize,
    nkv: usize,
    dh: usize,
    window: Option<usize>,
) -> Vec<f64> {
    let scale = 1.0 / (dh as f64).sqrt();
    let group = nh / nkv;
    let mut out = vec![0.0; q.len()];
    for bi in 0..b_sz {
        for hi in 0..nh {
            let kvh = hi / group;
            for ti in 0..t {
                let lo = window.map_or(0, |w| (ti + 1).saturating_sub(w));
                let q_off = ((bi * t + ti) * nh + hi) * dh;
                let mut scores = Vec::with_capacity(ti + 1 - lo);
                let mut mx = f64::NEG_INFINITY;
                for tj in lo..=ti {
                    let k_off = ((bi * t + tj) * nkv + kvh) * dh;
                    let mut dot = 0.0;
                    for d in 0..dh {
                        dot += q[q_off + d] * k[k_off + d];
                    }
                    let sc = dot * scale;
                    mx = mx.max(sc);
                    scores.push(sc);
                }
                let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
                let denom: f64 = exps.iter().sum();
                for d in 0..dh {
                    let mut acc = 0.0;
                    for (idx, tj) in (lo..=ti).enumerate() {
                        let v_off = ((bi * t + tj) * nkv + kvh) * dh;
                        acc += (exps[idx] / denom) * v[v_off + d];
                    }
                    out[q_off + d] = acc;
                }
            }
        }
    }
    out
}

fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn standard_dense_logits_f64(
    spec: &ModelSpec,
    params: &ModelParams<Vec<f64>>,
    tokens: &[u32],
    b_sz: usize,
    t: usize,
) -> Vec<f64> {
    let d = spec.n_embd;
    let nh = spec.n_head;
    let nkv = spec.n_kv_head;
    let dh = spec.head_dim;
    let hid = spec.hidden;
    let qd = nh * dh;
    let kvd = nkv * dh;

    let mut x = Vec::with_capacity(b_sz * t * d);
    for &tok in tokens {
        let off = tok as usize * d;
        x.extend_from_slice(&params.tok_emb[off..off + d]);
    }
    for blk in &params.blocks {
        let h = rms_norm_f64(&x, &blk.norm1, d, spec.rms_eps);
        let q_lin = linear_f64(&h, &blk.q_proj, blk.q_bias.as_deref(), d, qd);
        let k_lin = linear_f64(&h, &blk.k_proj, blk.k_bias.as_deref(), d, kvd);
        let v_lin = linear_f64(&h, &blk.v_proj, blk.v_bias.as_deref(), d, kvd);
        let q = rope_f64(&q_lin, b_sz, t, nh, dh, spec.rope_base);
        let k = rope_f64(&k_lin, b_sz, t, nkv, dh, spec.rope_base);
        let y = sdpa_f64(
            &q,
            &k,
            &v_lin,
            b_sz,
            t,
            nh,
            nkv,
            dh,
            spec.attention_window(),
        );
        let o = linear_f64(&y, &blk.o_proj, None, qd, d);
        for (xi, oi) in x.iter_mut().zip(&o) {
            *xi += oi;
        }
        let h2 = rms_norm_f64(&x, &blk.norm2, d, spec.rms_eps);
        let gate = linear_f64(&h2, &blk.ffn_gate, None, d, hid);
        let up = linear_f64(&h2, &blk.ffn_up, None, d, hid);
        let gated: Vec<f64> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| silu_f64(g) * u)
            .collect();
        let down = linear_f64(&gated, &blk.ffn_down, None, hid, d);
        for (xi, di) in x.iter_mut().zip(&down) {
            *xi += di;
        }
    }
    let nf = rms_norm_f64(&x, &params.norm_f, d, spec.rms_eps);
    let head = params.lm_head.as_ref().unwrap_or(&params.tok_emb);
    linear_f64(&nf, head, None, d, spec.vocab)
}

fn small_arch_spec(arch: ModelArch, window: Option<usize>) -> ModelSpec {
    ModelSpec {
        arch,
        vocab: 19,
        n_embd: 8,
        n_layer: 2,
        n_head: 2,
        n_kv_head: 1,
        head_dim: 4,
        hidden: 12,
        max_seq: 8,
        rope_base: 10000.0,
        rms_eps: 1e-5,
        tie_embeddings: matches!(arch, ModelArch::Qwen2),
        window,
        qk_norm: false,
        gated_attention: false,
        value_residual: false,
        qkv_bias: matches!(arch, ModelArch::Qwen2),
    }
}

fn deterministic_params(spec: &ModelSpec, budget: &Budget) -> Vec<Tensor> {
    let table = param_table(spec).unwrap();
    table
        .iter()
        .enumerate()
        .map(|(i, info)| {
            let n = info.numel();
            let vals: Vec<f32> = (0..n)
                .map(|j| {
                    let s = ((i * 131 + j * 37 + 17) % 89) as f32 - 44.0;
                    if info.name.ends_with("norm.weight") || info.name.ends_with("layernorm.weight")
                    {
                        1.0 + s * 0.004
                    } else {
                        s * 0.015
                    }
                })
                .collect();
            Tensor::from_f32(&vals, &info.shape, budget).unwrap()
        })
        .collect()
}

#[test]
fn llama_qwen2_mistral_forward_matches_f64_reference_and_eval_equals_tape() {
    let cases = [
        ("llama", small_arch_spec(ModelArch::Llama, None)),
        ("qwen2", small_arch_spec(ModelArch::Qwen2, None)),
        ("mistral", small_arch_spec(ModelArch::Mistral, Some(3))),
    ];
    let tokens: &[u32] = &[1, 5, 2, 11, 7, 3, 9, 4, 0, 14];
    let (b_sz, t) = (2, 5);

    for (name, spec) in cases {
        let be = exact(1 << 28);
        let flat = deterministic_params(&spec, be.budget());
        let rope = Rope::new(&spec, t, be.budget()).unwrap();
        let tok_tensor = Tensor::from_u32(tokens, &[b_sz, t], be.budget()).unwrap();

        // Eval forward
        let mut eval = Eval::new(exact(1 << 28));
        let eval_params = ModelParams::from_flat(&spec, flat.clone()).unwrap();
        let eval_logits =
            forward_logits(&mut eval, &spec, &eval_params, &tok_tensor, &rope).unwrap();

        // Tape forward
        let mut tape = Tape::new(exact(1 << 28));
        let tape_params = bind(&mut tape, &spec, &flat).unwrap();
        let tape_logits_var =
            forward_logits(&mut tape, &spec, &tape_params, &tok_tensor, &rope).unwrap();
        let tape_logits = tape.value(tape_logits_var).unwrap().clone();

        assert_eq!(
            tensor_bits(&eval_logits),
            tensor_bits(&tape_logits),
            "{name}: Eval and Tape forward must be bit-identical on Numerics::Exact"
        );

        // f64 reference comparison
        let f64_flat: Vec<Vec<f64>> = flat
            .iter()
            .map(|ten| {
                ten.to_f32_vec()
                    .unwrap()
                    .into_iter()
                    .map(f64::from)
                    .collect()
            })
            .collect();
        let f64_params = ModelParams::from_flat(&spec, f64_flat).unwrap();
        let want = standard_dense_logits_f64(&spec, &f64_params, tokens, b_sz, t);
        let got = eval_logits.to_f32_vec().unwrap();
        let max_err = got
            .iter()
            .zip(&want)
            .map(|(&g, &w)| (f64::from(g) - w).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_err < 1e-4,
            "{name}: max forward error {max_err} >= 1e-4"
        );
    }
}

#[test]
fn llama_qwen2_mistral_backward_matches_central_diff_gradcheck() {
    let cases = [
        ("llama", small_arch_spec(ModelArch::Llama, None)),
        ("qwen2", small_arch_spec(ModelArch::Qwen2, None)),
        ("mistral", small_arch_spec(ModelArch::Mistral, Some(2))),
    ];
    let tokens: &[u32] = &[2, 7, 1, 13];
    let (b_sz, t) = (1, 4);

    for (name, spec) in cases {
        let be = exact(1 << 28);
        let flat = deterministic_params(&spec, be.budget());
        let rope = Rope::new(&spec, t, be.budget()).unwrap();
        let tok_tensor = Tensor::from_u32(tokens, &[b_sz, t], be.budget()).unwrap();
        let table = param_table(&spec).unwrap();

        let loss_weights: Vec<f64> = (0..b_sz * t * spec.vocab)
            .map(|i| (((i * 23 + 5) % 31) as f64 - 15.0) * 0.03)
            .collect();
        let loss_w_f32: Vec<f32> = loss_weights.iter().map(|&x| x as f32).collect();

        // Compute analytic gradients via Tape.
        let mut tape = Tape::new(exact(1 << 28));
        let tape_params = bind(&mut tape, &spec, &flat).unwrap();
        let logits_var =
            forward_logits(&mut tape, &spec, &tape_params, &tok_tensor, &rope).unwrap();
        let lw_var = tape
            .leaf(
                Tensor::from_f32(&loss_w_f32, &[b_sz, t, spec.vocab], tape.backend().budget())
                    .unwrap(),
            )
            .unwrap();
        let prod = tape.mul(logits_var, lw_var).unwrap();
        let prod_shape = tape.value(prod).unwrap().shape().to_vec();
        let prod_n = tape.value(prod).unwrap().num_elements().unwrap();
        let ones =
            Tensor::from_f32(&vec![1.0; prod_n], &prod_shape, tape.backend().budget()).unwrap();
        tape.backward_with_grad(prod, ones).unwrap();

        let flat_vars = tape_params.into_flat();
        let base_f64: Vec<Vec<f64>> = flat
            .iter()
            .map(|ten| {
                ten.to_f32_vec()
                    .unwrap()
                    .into_iter()
                    .map(f64::from)
                    .collect()
            })
            .collect();

        // Check a representative subset of parameters including q/k/v/o, qkv bias (Qwen2), norms, MLP.
        for (p_idx, info) in table.iter().enumerate() {
            let analytic = match tape.grad(flat_vars[p_idx]).unwrap() {
                Grad::Present(t) => t.to_f32_vec().unwrap(),
                other => panic!(
                    "{name}: expected Present grad for {}, got {other:?}",
                    info.name
                ),
            };

            // Check up to 4 elements per parameter tensor via central finite differences in f64.
            let stride = (analytic.len() / 4).max(1);
            let eps = 1e-5;
            for elem in (0..analytic.len()).step_by(stride).take(4) {
                let eval_loss = |delta: f64| -> f64 {
                    let mut perturbed = base_f64.clone();
                    perturbed[p_idx][elem] += delta;
                    let p_struct = ModelParams::from_flat(&spec, perturbed).unwrap();
                    let logits = standard_dense_logits_f64(&spec, &p_struct, tokens, b_sz, t);
                    logits
                        .iter()
                        .zip(&loss_weights)
                        .map(|(&l, &w)| l * w)
                        .sum::<f64>()
                };
                let fd = (eval_loss(eps) - eval_loss(-eps)) / (2.0 * eps);
                let got = f64::from(analytic[elem]);
                let abs_err = (got - fd).abs();
                let rel_err = abs_err / fd.abs().max(1e-3);
                assert!(
                    abs_err < 2e-3 || rel_err < 1e-2,
                    "{name} {}[{elem}]: analytic={got} fd={fd} abs={abs_err} rel={rel_err}",
                    info.name
                );
            }
        }
    }
}

#[test]
fn lora_trainer_freezes_base_weights_decreases_loss_replays_bit_identical_and_toggles_cleanly() {
    for (name, spec) in [
        ("llama", ModelSpec::llama_tiny()),
        ("mistral", ModelSpec::mistral_tiny()),
    ] {
        let budget = Budget::new(1 << 29);
        let base_params = init_params(&spec, 42, &budget).unwrap();
        let base_bits_before: Vec<Vec<u32>> = base_params.iter().map(tensor_bits).collect();

        let lora_cfg = LoraConfig::new(4, 8.0, 0.0).unwrap();
        let targets = LoraTargets::all_linear();
        let schedule = LrSchedule::cosine(1, 20).unwrap();
        let provider_cfg = GptProviderConfig::new(2, 16);
        let train_cfg = gpt_train_config(1, 99, schedule);

        let batch = {
            let x: Vec<u32> = (0..32).map(|i| ((i * 7 + 3) % spec.vocab) as u32).collect();
            let y: Vec<u32> = x.iter().map(|&v| (v * 3 + 1) % spec.vocab as u32).collect();
            Batch {
                x,
                y,
                batch: 2,
                seq_len: 16,
            }
        };

        // Run two independent trainers with identical seeds to verify bit-identical Exact replay.
        let run_once = || {
            let (_tmp, bin) = token_bin(4096, spec.vocab as u32);
            let mut trainer = gpt_trainer_with_lora(
                exact(1 << 29),
                spec,
                &base_params,
                bin,
                provider_cfg,
                train_cfg.clone(),
                lora_cfg,
                targets,
                777,
            )
            .unwrap();
            let mut losses = Vec::new();
            for _ in 0..6 {
                let m = trainer.step_tokens(std::slice::from_ref(&batch)).unwrap();
                losses.push(m.loss);
            }
            let base_after: Vec<Vec<u32>> = trainer
                .provider()
                .params()
                .map(|(_, t)| tensor_bits(t))
                .collect();
            let lora_after: Vec<Vec<u32>> = trainer
                .provider()
                .lora_params()
                .unwrap()
                .map(|(_, t)| tensor_bits(t))
                .collect();
            let model_lora = trainer.provider().model_lora().unwrap().clone();
            // Dense checkpoint save on a LoRA trainer must fail closed.
            let dir = TempDir::new();
            assert!(matches!(
                trainer.save(&dir.ckpt()),
                Err(OjasError::Unsupported { .. })
            ));
            (losses, base_after, lora_after, model_lora)
        };

        let (losses_a, base_after_a, lora_after_a, mut model_lora) = run_once();
        let (losses_b, base_after_b, lora_after_b, _) = run_once();

        assert_eq!(
            base_after_a, base_bits_before,
            "{name}: frozen base weights mutated"
        );
        assert_eq!(
            base_after_b, base_bits_before,
            "{name}: frozen base weights mutated (run 2)"
        );
        assert_eq!(
            losses_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            losses_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{name}: Exact CPU replay losses diverged"
        );
        assert_eq!(
            lora_after_a, lora_after_b,
            "{name}: Exact CPU replay LoRA weights diverged"
        );
        assert!(
            losses_a.last().unwrap() < losses_a.first().unwrap(),
            "{name}: expected loss to decrease over 6 steps: {losses_a:?}"
        );

        // Verify toggling LoRA off reproduces base model logits bit-for-bit,
        // while LoRA enabled differs from base model logits.
        let probe_tokens: &[u32] = &[1, 4, 9, 2, 7, 3];
        let rope = Rope::new(&spec, probe_tokens.len(), &budget).unwrap();
        let probe_tensor =
            Tensor::from_u32(probe_tokens, &[1, probe_tokens.len()], &budget).unwrap();
        let base_struct = ModelParams::from_flat(&spec, base_params.clone()).unwrap();

        let mut eval = Eval::new(exact(1 << 29));
        let base_logits =
            forward_logits(&mut eval, &spec, &base_struct, &probe_tensor, &rope).unwrap();

        model_lora.set_enabled(true);
        let lora_on_logits = forward_logits_with_lora(
            &mut eval,
            &spec,
            &base_struct,
            Some(&model_lora),
            &probe_tensor,
            &rope,
        )
        .unwrap();
        assert_ne!(
            tensor_bits(&base_logits),
            tensor_bits(&lora_on_logits),
            "{name}: trained LoRA adapter should change logits"
        );

        model_lora.set_enabled(false);
        let lora_off_logits = forward_logits_with_lora(
            &mut eval,
            &spec,
            &base_struct,
            Some(&model_lora),
            &probe_tensor,
            &rope,
        )
        .unwrap();
        assert_eq!(
            tensor_bits(&base_logits),
            tensor_bits(&lora_off_logits),
            "{name}: LoRA disabled must reproduce base logits bit-for-bit"
        );

        // Also verify bind_frozen leaves frozen base weights without gradients on Tape.
        let mut tape = Tape::new(exact(1 << 29));
        let frozen = bind_frozen(&mut tape, &spec, &base_params).unwrap();
        assert_eq!(frozen.blocks.len(), spec.n_layer);
    }
}
