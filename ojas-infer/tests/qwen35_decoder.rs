//! Integration tests for `Qwen35Decoder`, `Qwen35Cache`, and `from_checkpoint`
//! constructors (`CpuGpt`, `DeviceDecoder`, `Qwen35Decoder`).

use std::path::Path;

use ojas_core::{
    f32_to_bf16, BackendModule, Budget, DType, GdnInputs, Numerics, OjasError, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_infer::{
    CpuGpt, DeviceDecoder, GenerateConfig, GptConfig, GptWeights, KvCache, Qwen35Cache,
    Qwen35Decoder, SamplingConfig,
};
use ojas_io::{write_safetensors, StDtype, TensorOut};
use ojas_model::lora::{Entropy, LoraConfig, LoraSite};
use ojas_model::qwen35::{
    bind, forward_hidden, forward_hidden_lora, AttnParams, GdnParams, LayerLora, LayerParams,
    MixerLora, MixerParams, Qwen35Lora, Qwen35Mixer, Qwen35Params, Qwen35Spec, Qwen35Tables,
};
use ojas_model::{param_table, ActivationCheckpoint, BlockParams, Eval, Graph};

struct DummyRng;
impl Entropy for DummyRng {
    fn next_u64(&mut self) -> u64 {
        0
    }
}

fn det_f32(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / ((1u64 << 31) as f32) - 1.0;
            u * scale
        })
        .collect()
}

fn tensor(seed: u64, shape: &[usize], scale: f32, budget: &Budget) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::from_f32(&det_f32(seed, n, scale), shape, budget).unwrap()
}

fn tiny_qwen35_spec(layers: Vec<Qwen35Mixer>) -> Qwen35Spec {
    Qwen35Spec {
        vocab: 16,
        hidden: 8,
        intermediate: 12,
        layers,
        q_heads: 2,
        kv_heads: 1,
        head_dim: 4,
        rotary_dim: 2,
        rope_theta: 10000.0,
        gdn_heads: 2,
        gdn_key_dim: 4,
        gdn_value_dim: 4,
        conv_width: 4,
        eps: 1e-6,
        max_positions: Some(32),
        reserved_token_ids: vec![],
    }
}

fn tiny_qwen35_params(spec: &Qwen35Spec, budget: &Budget) -> Qwen35Params<Tensor> {
    let mut seed = 100u64;
    let mut next = |shape: &[usize], scale: f32| {
        seed += 1;
        tensor(seed, shape, scale, budget)
    };
    let d = spec.hidden;
    let m = spec.intermediate;
    let [cq, ck, cv] = spec.gdn_qkv_channels();
    let layers = spec
        .layers
        .iter()
        .map(|&kind| {
            let mixer = match kind {
                Qwen35Mixer::Attention => MixerParams::Attention(AttnParams {
                    wq: next(&[spec.q_heads * spec.head_dim, d], 0.2),
                    wgate: next(&[spec.q_heads * spec.head_dim, d], 0.2),
                    wk: next(&[spec.kv_heads * spec.head_dim, d], 0.2),
                    wv: next(&[spec.kv_heads * spec.head_dim, d], 0.2),
                    wo: next(&[d, spec.q_heads * spec.head_dim], 0.2),
                    q_norm: next(&[spec.head_dim], 0.1),
                    k_norm: next(&[spec.head_dim], 0.1),
                }),
                Qwen35Mixer::GatedDeltaNet => MixerParams::GatedDeltaNet(GdnParams {
                    wq: next(&[cq, d], 0.2),
                    wk: next(&[ck, d], 0.2),
                    wv: next(&[cv, d], 0.2),
                    wz: next(&[cv, d], 0.2),
                    wb: next(&[spec.gdn_heads, d], 0.2),
                    wa: next(&[spec.gdn_heads, d], 0.2),
                    conv_q: next(&[cq, spec.conv_width], 0.2),
                    conv_k: next(&[ck, spec.conv_width], 0.2),
                    conv_v: next(&[cv, spec.conv_width], 0.2),
                    a_log: next(&[spec.gdn_heads], 0.1),
                    dt_bias: next(&[spec.gdn_heads], 0.1),
                    norm: next(&[spec.gdn_value_dim], 0.5),
                    out: next(&[d, cv], 0.2),
                }),
            };
            LayerParams {
                input_norm: next(&[d], 0.1),
                mixer,
                post_norm: next(&[d], 0.1),
                gate: next(&[m, d], 0.2),
                up: next(&[m, d], 0.2),
                down: next(&[d, m], 0.2),
            }
        })
        .collect();
    Qwen35Params {
        embed: next(&[spec.vocab, d], 0.3),
        layers,
        norm: next(&[d], 0.1),
    }
}

fn assert_bits_eq(a: &[f32], b: &[f32], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}: mismatch at index {i}: {x} (0x{:08x}) != {y} (0x{:08x})",
            x.to_bits(),
            y.to_bits()
        );
    }
}

#[test]
fn qwen35_decoder_matches_forward_hidden_bit_identically_on_cpu_exact() {
    let budget = Budget::new(64 * 1024 * 1024);
    let spec = tiny_qwen35_spec(vec![
        Qwen35Mixer::GatedDeltaNet,
        Qwen35Mixer::Attention,
        Qwen35Mixer::GatedDeltaNet,
        Qwen35Mixer::Attention,
    ]);
    let params = tiny_qwen35_params(&spec, &budget);
    let tokens: [u32; 7] = [3, 1, 14, 7, 0, 9, 5];

    // Reference: ojas_model::qwen35::forward_hidden under Numerics::Exact.
    let ref_cpu = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let tables = Qwen35Tables::new(&spec, 16, &budget).unwrap();
    let ids = Tensor::from_u32(&tokens, &[1, tokens.len()], &budget).unwrap();
    let mut eval = Eval::new(ref_cpu);
    let bound = bind(&mut eval, &params).unwrap();
    let ref_hidden = forward_hidden(
        &mut eval,
        &spec,
        &bound,
        &ids,
        &tables,
        ActivationCheckpoint::Off,
    )
    .unwrap();
    let ref_vals = ref_hidden.f32_slice().unwrap().to_vec();

    // 1. Full prefill in a single call.
    let cpu1 = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let mut dec1 = Qwen35Decoder::new(cpu1, &spec, &params, 16).unwrap();
    let got1 = dec1.forward_hidden(&tokens).unwrap();
    assert_bits_eq(got1.f32_slice().unwrap(), &ref_vals, "full prefill");

    // 2. Chunked prefill + single-token decode: [3], [1], [2], [1].
    let cpu2 = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let mut dec2 = Qwen35Decoder::new(cpu2, &spec, &params, 16).unwrap();
    let mut collected = Vec::new();
    for chunk in [&tokens[0..3], &tokens[3..4], &tokens[4..6], &tokens[6..7]] {
        let h = dec2.forward_hidden(chunk).unwrap();
        collected.extend_from_slice(h.f32_slice().unwrap());
    }
    assert_bits_eq(&collected, &ref_vals, "chunked prefill + decode");

    // 3. Token-by-token decode.
    let cpu3 = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let mut dec3 = Qwen35Decoder::new(cpu3, &spec, &params, 16).unwrap();
    let mut per_tok = Vec::new();
    for &tok in &tokens {
        let h = dec3.forward_hidden(&[tok]).unwrap();
        per_tok.extend_from_slice(h.f32_slice().unwrap());
    }
    assert_bits_eq(&per_tok, &ref_vals, "token-by-token decode");
}

#[test]
fn qwen35_decoder_with_lora_matches_forward_hidden_lora_bit_identically() {
    let budget = Budget::new(64 * 1024 * 1024);
    let spec = tiny_qwen35_spec(vec![Qwen35Mixer::GatedDeltaNet, Qwen35Mixer::Attention]);
    let params = tiny_qwen35_params(&spec, &budget);
    let cfg = LoraConfig::new(2, 4.0, 0.0).unwrap();
    let r = cfg.rank();
    let d = spec.hidden;
    let [cq, ck, cv] = spec.gdn_qkv_channels();
    let site = |seed: u64, in_f: usize, outs: &[usize]| LoraSite {
        a: tensor(seed, &[r, in_f], 0.25, &budget),
        b: outs
            .iter()
            .enumerate()
            .map(|(i, &o)| tensor(seed + 10 + i as u64, &[o, r], 0.25, &budget))
            .collect(),
    };
    let lora = Qwen35Lora {
        layers: vec![
            LayerLora {
                mixer: MixerLora::GatedDeltaNet {
                    qkv: Some(site(901, d, &[cq, ck, cv])),
                    z: Some(site(910, d, &[cv])),
                    out: Some(site(920, cv, &[d])),
                },
                gate: Some(site(930, d, &[spec.intermediate])),
                up: None,
                down: None,
            },
            LayerLora {
                mixer: MixerLora::Attention {
                    q: Some(site(
                        940,
                        d,
                        &[spec.q_heads * spec.head_dim, spec.q_heads * spec.head_dim],
                    )),
                    k: None,
                    v: Some(site(950, d, &[spec.kv_heads * spec.head_dim])),
                    o: Some(site(960, spec.q_heads * spec.head_dim, &[d])),
                },
                gate: None,
                up: Some(site(970, d, &[spec.intermediate])),
                down: Some(site(980, spec.intermediate, &[d])),
            },
        ],
    };

    let tokens: [u32; 5] = [2, 8, 4, 11, 1];
    let ref_cpu = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let tables = Qwen35Tables::new(&spec, 16, &budget).unwrap();
    let ids = Tensor::from_u32(&tokens, &[1, tokens.len()], &budget).unwrap();
    let mut eval = Eval::new(ref_cpu);
    let bound = bind(&mut eval, &params).unwrap();
    let bound_lora = lora
        .try_map(&mut |s| {
            let a = eval.param(&s.a)?;
            let mut b = Vec::with_capacity(s.b.len());
            for p in &s.b {
                b.push(eval.param(p)?);
            }
            Ok::<_, OjasError>(LoraSite { a, b })
        })
        .unwrap();
    let lora_fwd = ojas_model::qwen35::LoraForward::new(
        &mut eval,
        bound_lora,
        &cfg,
        1,
        tokens.len(),
        &mut DummyRng,
        &budget,
    )
    .unwrap();
    let ref_hidden = forward_hidden_lora(
        &mut eval,
        &spec,
        &bound,
        Some(&lora_fwd),
        &ids,
        &tables,
        ActivationCheckpoint::Off,
    )
    .unwrap();
    let ref_vals = ref_hidden.f32_slice().unwrap().to_vec();

    let cpu = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let mut dec = Qwen35Decoder::new_with_lora(cpu, &spec, &params, &lora, &cfg, 16).unwrap();
    let mut got = Vec::new();
    for chunk in [&tokens[0..2], &tokens[2..5]] {
        let h = dec.forward_hidden(chunk).unwrap();
        got.extend_from_slice(h.f32_slice().unwrap());
    }
    assert_bits_eq(&got, &ref_vals, "LoRA cached decode");
}

#[test]
fn qwen35_cache_charges_full_bytes_upfront_and_fails_closed() {
    let spec = tiny_qwen35_spec(vec![Qwen35Mixer::GatedDeltaNet, Qwen35Mixer::Attention]);
    let capacity = 16;
    let exact_bytes = Qwen35Cache::bytes_for(&spec, capacity).unwrap();
    assert!(exact_bytes > 0);

    // 1 byte short must fail with CapacityExceeded before allocating anything.
    let tight = Budget::new((exact_bytes - 1) as u64);
    let cpu_tight = CpuBackend::new(tight.clone()).with_numerics(Numerics::Exact);
    let err = Qwen35Cache::new(&cpu_tight, &spec, capacity).err().unwrap();
    assert!(
        matches!(err, OjasError::CapacityExceeded { .. }),
        "expected CapacityExceeded, got {err:?}"
    );
    assert_eq!(
        tight.live_bytes().unwrap(),
        0,
        "failed cache alloc must leak 0 bytes"
    );

    // Exact budget succeeds and charges exact_bytes.
    let fit = Budget::new(exact_bytes as u64);
    let cpu_fit = CpuBackend::new(fit.clone()).with_numerics(Numerics::Exact);
    let cache = Qwen35Cache::new(&cpu_fit, &spec, capacity).unwrap();
    assert_eq!(cache.bytes(), exact_bytes);
    assert_eq!(fit.live_bytes().unwrap(), exact_bytes as u64);
    drop(cache);
    assert_eq!(fit.live_bytes().unwrap(), 0);
}

#[test]
fn qwen35_decoder_reset_truncate_and_generate() {
    let budget = Budget::new(64 * 1024 * 1024);
    let spec = tiny_qwen35_spec(vec![Qwen35Mixer::GatedDeltaNet, Qwen35Mixer::Attention]);
    let params = tiny_qwen35_params(&spec, &budget);
    let cpu = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let mut dec = Qwen35Decoder::new(cpu, &spec, &params, 16).unwrap();

    let tokens: [u32; 5] = [1, 4, 2, 7, 3];
    let full_logits = dec.forward(&tokens).unwrap();
    assert_eq!(dec.len(), 5);

    // Out-of-range truncate fails cleanly without mutating len.
    assert!(matches!(dec.truncate(6), Err(OjasError::OutOfRange { .. })));
    assert_eq!(dec.len(), 5);

    // Truncate to 2 and replay [2, 7, 3]: bit-identical logits.
    dec.truncate(2).unwrap();
    assert_eq!(dec.len(), 2);
    let replayed_logits = dec.forward(&tokens[2..]).unwrap();
    assert_bits_eq(&replayed_logits, &full_logits, "truncate + replay");

    // Reset and re-run greedy_decode / generate.
    dec.reset();
    assert_eq!(dec.len(), 0);
    let greedy = dec.greedy_decode(&[1, 4], 3, &[]).unwrap();
    assert_eq!(greedy.len(), 3);
    assert!(greedy.iter().all(|&t| (t as usize) < spec.vocab));

    dec.reset();
    let gen_cfg = GenerateConfig {
        max_new_tokens: 3,
        stop_tokens: vec![],
        sampling: SamplingConfig::greedy(),
        seed: 42,
    };
    let sampled = dec.generate(&[1, 4], &gen_cfg).unwrap();
    assert_eq!(sampled, greedy);
}

#[test]
fn cpu_conv1d_step_and_gdn_step_match_full_ops_bit_identically() {
    let budget = Budget::new(32 * 1024 * 1024);
    let cpu = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);

    // Conv1d step vs forward.
    let x = tensor(1, &[2, 6, 8], 0.5, &budget);
    let w = tensor(2, &[8, 4], 0.4, &budget);
    let full = cpu.causal_conv1d_silu_forward(&x, &w).unwrap();

    // Split along time: T=2 then T=1 then T=3.
    let x_raw = x.f32_slice().unwrap();
    let slice_t = |t0: usize, len: usize| -> Tensor {
        let mut out = Vec::with_capacity(2 * len * 8);
        for b in 0..2 {
            for t in t0..t0 + len {
                let off = (b * 6 + t) * 8;
                out.extend_from_slice(&x_raw[off..off + 8]);
            }
        }
        Tensor::from_f32(&out, &[2, len, 8], &budget).unwrap()
    };
    let (y0, s0) = cpu
        .causal_conv1d_silu_step(&slice_t(0, 2), &w, None)
        .unwrap();
    let (y1, s1) = cpu
        .causal_conv1d_silu_step(&slice_t(2, 1), &w, Some(&s0))
        .unwrap();
    let (y2, _s2) = cpu
        .causal_conv1d_silu_step(&slice_t(3, 3), &w, Some(&s1))
        .unwrap();
    // Reassemble [2, 6, 8].
    let mut stitched = Vec::with_capacity(2 * 6 * 8);
    for b in 0..2 {
        stitched.extend_from_slice(&y0.f32_slice().unwrap()[b * 16..(b + 1) * 16]);
        stitched.extend_from_slice(&y1.f32_slice().unwrap()[b * 8..(b + 1) * 8]);
        stitched.extend_from_slice(&y2.f32_slice().unwrap()[b * 24..(b + 1) * 24]);
    }
    assert_bits_eq(
        &stitched,
        full.f32_slice().unwrap(),
        "conv1d step vs forward",
    );

    // GDN step vs chunked_gdn_forward.
    let q = tensor(10, &[1, 5, 2, 4], 0.3, &budget);
    let k = tensor(11, &[1, 5, 2, 4], 0.3, &budget);
    let v = tensor(12, &[1, 5, 2, 4], 0.3, &budget);
    let g = tensor(13, &[1, 5, 2], 0.1, &budget);
    let beta = tensor(14, &[1, 5, 2], 0.2, &budget);
    let gdn_full = cpu
        .chunked_gdn_forward(GdnInputs {
            q: &q,
            k: &k,
            v: &v,
            g: &g,
            beta: &beta,
            initial_state: None,
        })
        .unwrap();
    let (step_out, step_fin) = cpu
        .gdn_recurrent_step(GdnInputs {
            q: &q,
            k: &k,
            v: &v,
            g: &g,
            beta: &beta,
            initial_state: None,
        })
        .unwrap();
    assert_bits_eq(
        step_out.f32_slice().unwrap(),
        gdn_full.output.f32_slice().unwrap(),
        "gdn step output",
    );
    assert_bits_eq(
        step_fin.f32_slice().unwrap(),
        gdn_full.final_state.f32_slice().unwrap(),
        "gdn step final state",
    );
}

fn write_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

fn save_sharded_qwen35_hf(dir: &Path, spec: &Qwen35Spec, params: &Qwen35Params<Tensor>) {
    std::fs::create_dir_all(dir).unwrap();
    let mut entries: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let push_t = |entries: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: String, t: &Tensor| {
        entries.push((
            name,
            t.shape().to_vec(),
            write_bf16_bytes(t.f32_slice().unwrap()),
        ));
    };
    push_t(
        &mut entries,
        "model.embed_tokens.weight".to_string(),
        &params.embed,
    );
    push_t(&mut entries, "model.norm.weight".to_string(), &params.norm);
    for (i, l) in params.layers.iter().enumerate() {
        let p = format!("model.layers.{i}");
        push_t(
            &mut entries,
            format!("{p}.input_layernorm.weight"),
            &l.input_norm,
        );
        push_t(
            &mut entries,
            format!("{p}.post_attention_layernorm.weight"),
            &l.post_norm,
        );
        push_t(&mut entries, format!("{p}.mlp.gate_proj.weight"), &l.gate);
        push_t(&mut entries, format!("{p}.mlp.up_proj.weight"), &l.up);
        push_t(&mut entries, format!("{p}.mlp.down_proj.weight"), &l.down);
        match &l.mixer {
            MixerParams::Attention(m) => {
                // Fuse q and gate interleaved per head as HF Qwen3.5 stores q_proj.
                let q_raw = m.wq.f32_slice().unwrap();
                let g_raw = m.wgate.f32_slice().unwrap();
                let d = spec.hidden;
                let hd = spec.head_dim;
                let mut fused = Vec::with_capacity(q_raw.len() + g_raw.len());
                for h in 0..spec.q_heads {
                    let off = h * hd * d;
                    fused.extend_from_slice(&q_raw[off..off + hd * d]);
                    fused.extend_from_slice(&g_raw[off..off + hd * d]);
                }
                entries.push((
                    format!("{p}.self_attn.q_proj.weight"),
                    vec![2 * spec.q_heads * hd, d],
                    write_bf16_bytes(&fused),
                ));
                push_t(&mut entries, format!("{p}.self_attn.k_proj.weight"), &m.wk);
                push_t(&mut entries, format!("{p}.self_attn.v_proj.weight"), &m.wv);
                push_t(&mut entries, format!("{p}.self_attn.o_proj.weight"), &m.wo);
                push_t(
                    &mut entries,
                    format!("{p}.self_attn.q_norm.weight"),
                    &m.q_norm,
                );
                push_t(
                    &mut entries,
                    format!("{p}.self_attn.k_norm.weight"),
                    &m.k_norm,
                );
            }
            MixerParams::GatedDeltaNet(m) => {
                let mut qkv = Vec::new();
                qkv.extend_from_slice(m.wq.f32_slice().unwrap());
                qkv.extend_from_slice(m.wk.f32_slice().unwrap());
                qkv.extend_from_slice(m.wv.f32_slice().unwrap());
                let [cq, ck, cv] = spec.gdn_qkv_channels();
                entries.push((
                    format!("{p}.linear_attn.in_proj_qkv.weight"),
                    vec![cq + ck + cv, spec.hidden],
                    write_bf16_bytes(&qkv),
                ));
                let mut conv = Vec::new();
                conv.extend_from_slice(m.conv_q.f32_slice().unwrap());
                conv.extend_from_slice(m.conv_k.f32_slice().unwrap());
                conv.extend_from_slice(m.conv_v.f32_slice().unwrap());
                entries.push((
                    format!("{p}.linear_attn.conv1d.weight"),
                    vec![cq + ck + cv, 1, spec.conv_width],
                    write_bf16_bytes(&conv),
                ));
                push_t(
                    &mut entries,
                    format!("{p}.linear_attn.in_proj_z.weight"),
                    &m.wz,
                );
                push_t(
                    &mut entries,
                    format!("{p}.linear_attn.in_proj_b.weight"),
                    &m.wb,
                );
                push_t(
                    &mut entries,
                    format!("{p}.linear_attn.in_proj_a.weight"),
                    &m.wa,
                );
                push_t(&mut entries, format!("{p}.linear_attn.A_log"), &m.a_log);
                push_t(&mut entries, format!("{p}.linear_attn.dt_bias"), &m.dt_bias);
                push_t(
                    &mut entries,
                    format!("{p}.linear_attn.norm.weight"),
                    &m.norm,
                );
                push_t(
                    &mut entries,
                    format!("{p}.linear_attn.out_proj.weight"),
                    &m.out,
                );
            }
        }
    }

    let mid = entries.len() / 2;
    let shard1 = "model-00001-of-00002.safetensors";
    let shard2 = "model-00002-of-00002.safetensors";
    let write_shard = |name: &str, slice: &[(String, Vec<usize>, Vec<u8>)]| {
        let shapes_u64: Vec<Vec<u64>> = slice
            .iter()
            .map(|(_, s, _)| s.iter().map(|&d| d as u64).collect())
            .collect();
        let items: Vec<TensorOut<'_>> = slice
            .iter()
            .zip(&shapes_u64)
            .map(|((k, _, bytes), shape)| TensorOut {
                name: k.as_str(),
                dtype: StDtype::BF16,
                shape: shape.as_slice(),
                data: bytes.as_slice(),
            })
            .collect();
        write_safetensors(&dir.join(name), &items, &[]).unwrap();
    };
    write_shard(shard1, &entries[..mid]);
    write_shard(shard2, &entries[mid..]);

    let mut weight_map_entries = Vec::new();
    for (k, _, _) in &entries[..mid] {
        weight_map_entries.push(format!("\"{k}\": \"{shard1}\""));
    }
    for (k, _, _) in &entries[mid..] {
        weight_map_entries.push(format!("\"{k}\": \"{shard2}\""));
    }
    let index = format!(
        "{{\"metadata\": {{}}, \"weight_map\": {{{}}}}}",
        weight_map_entries.join(", ")
    );
    std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
}

#[test]
fn checkpoint_constructors_load_gpt_and_sharded_qwen35() {
    let budget = Budget::new(64 * 1024 * 1024);
    let tmp = std::env::temp_dir().join(format!("ojas_infer_ckpt_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. GPT single-file checkpoint with untied lm_head -> CpuGpt::from_checkpoint & DeviceDecoder::from_checkpoint.
    let mut gpt_spec = GptConfig::tiny();
    gpt_spec.tie_embeddings = false;
    let d = gpt_spec.n_embd;
    let q_w = gpt_spec.q_width();
    let kv_w = gpt_spec.kv_width();
    let h = gpt_spec.hidden;
    let mut seed = 500u64;
    let mut t = |shape: &[usize]| {
        seed += 1;
        tensor(seed, shape, 0.2, &budget)
    };
    let blocks = (0..gpt_spec.n_layer)
        .map(|_| BlockParams {
            norm1: t(&[d]),
            q_proj: t(&[q_w, d]),
            k_proj: t(&[kv_w, d]),
            v_proj: t(&[kv_w, d]),
            q_norm: t(&[gpt_spec.head_dim]),
            k_norm: t(&[gpt_spec.head_dim]),
            gate_w: t(&[gpt_spec.n_head, d]),
            gate_b: t(&[gpt_spec.n_head]),
            vr_lambda: t(&[1]),
            o_proj: t(&[d, q_w]),
            norm2: t(&[d]),
            ffn_gate: t(&[h, d]),
            ffn_up: t(&[h, d]),
            ffn_down: t(&[d, h]),
        })
        .collect();
    let gpt_params = GptWeights {
        tok_emb: t(&[gpt_spec.vocab, d]),
        norm_f: t(&[d]),
        lm_head: Some(t(&[gpt_spec.vocab, d])),
        blocks,
    };
    let gpt_path = tmp.join("gpt_untied.safetensors");
    let table = param_table(&gpt_spec).unwrap();
    let flat = gpt_params.clone().into_flat();
    let raw_bytes: Vec<Vec<u8>> = flat
        .iter()
        .map(|t| {
            let mut b = Vec::with_capacity(t.f32_slice().unwrap().len() * 4);
            for &v in t.f32_slice().unwrap() {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b
        })
        .collect();
    let shapes_u64: Vec<Vec<u64>> = table
        .iter()
        .map(|info| info.shape.iter().map(|&d| d as u64).collect())
        .collect();
    let items: Vec<TensorOut<'_>> = table
        .iter()
        .zip(&shapes_u64)
        .zip(&raw_bytes)
        .map(|((info, shape), bytes)| TensorOut {
            name: info.name.as_str(),
            dtype: StDtype::F32,
            shape: shape.as_slice(),
            data: bytes.as_slice(),
        })
        .collect();
    let spec_json = gpt_spec.to_json().unwrap();
    write_safetensors(&gpt_path, &items, &[("ojas.spec", spec_json.as_str())]).unwrap();

    let cpu_gpt = CpuGpt::from_checkpoint(&gpt_path, None, &budget).unwrap();
    let mut kv = KvCache::new(
        gpt_spec.n_layer,
        gpt_spec.n_kv_head,
        gpt_spec.head_dim,
        8,
        &budget,
    )
    .unwrap();
    let logits_cpu = cpu_gpt.forward_tokens(&[1, 2, 3], &mut kv).unwrap();

    let dev_cpu = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let mut dev = DeviceDecoder::from_checkpoint(dev_cpu, &gpt_path, None, 8).unwrap();
    let logits_dev = dev.forward(&[1, 2, 3]).unwrap();
    assert_eq!(logits_cpu.len(), gpt_spec.vocab);
    assert_eq!(logits_dev.len(), gpt_spec.vocab);
    for (a, b) in logits_cpu.iter().zip(&logits_dev) {
        assert!(
            (a - b).abs() < 1e-4,
            "cpu vs dev logits mismatch: {a} vs {b}"
        );
    }

    // 2. Sharded BF16 Qwen3.5 HF checkpoint -> Qwen35Decoder::from_checkpoint.
    let q_spec = tiny_qwen35_spec(vec![Qwen35Mixer::GatedDeltaNet, Qwen35Mixer::Attention]);
    let q_params = tiny_qwen35_params(&q_spec, &budget);
    let q_dir = tmp.join("qwen35_sharded");
    save_sharded_qwen35_hf(&q_dir, &q_spec, &q_params);

    let cpu_q = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let mut q_dec = Qwen35Decoder::from_checkpoint(
        cpu_q,
        &q_dir,
        &q_spec,
        "model.",
        DType::F32,
        DType::F32,
        16,
    )
    .unwrap();
    let out = q_dec.forward(&[1, 5, 2]).unwrap();
    assert_eq!(out.len(), q_spec.vocab);
    assert!(out.iter().all(|v| v.is_finite()));

    let _ = std::fs::remove_dir_all(&tmp);
}
