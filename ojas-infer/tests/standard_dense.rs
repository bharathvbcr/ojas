//! Integration tests for standard dense Transformer inference (`llama`,
//! `qwen2`, `mistral`) on `CpuGpt` and `DeviceDecoder` (CPU and WGPU when
//! available), loaded from Hugging Face `config.json` + `model.safetensors`
//! checkpoints.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use ojas_core::{Budget, Numerics, Tensor};
use ojas_cpu::CpuBackend;
use ojas_infer::{CpuGpt, DeviceDecoder, KvCache};
use ojas_io::{f32_to_bf16, write_safetensors, StDtype, TensorOut};
use ojas_model::{forward_logits, load_model_from_path, param_table, Eval, ModelSpec, Rope};

fn temp_dir(tag: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "ojas-infer-std-dense-{}-{}-{id}",
        std::process::id(),
        tag
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_hf_checkpoint(tag: &str, spec: &ModelSpec, config_json: &str) -> PathBuf {
    let dir = temp_dir(tag);
    std::fs::write(dir.join("config.json"), config_json).unwrap();
    let table = param_table(spec).unwrap();
    let mut encoded: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::with_capacity(table.len());
    for (idx, info) in table.iter().enumerate() {
        let mut bytes = Vec::with_capacity(info.numel() * 2);
        for j in 0..info.numel() {
            let s = ((idx * 131 + j * 37 + 11) % 89) as f32 - 44.0;
            let v = if info.name.ends_with("norm.weight") || info.name.ends_with("layernorm.weight")
            {
                1.0 + s * 0.005
            } else {
                s * 0.015
            };
            bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        let shape: Vec<u64> = info.shape.iter().map(|&d| d as u64).collect();
        encoded.push((info.name.clone(), shape, bytes));
    }
    let tensors: Vec<TensorOut<'_>> = encoded
        .iter()
        .map(|(name, shape, data)| TensorOut {
            name,
            dtype: StDtype::BF16,
            shape,
            data,
        })
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &tensors, &[]).unwrap();
    dir
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn last_pos_logits(all_logits: &Tensor, seq_len: usize, vocab: usize) -> Vec<f32> {
    let v = all_logits.to_f32_vec().unwrap();
    v[(seq_len - 1) * vocab..seq_len * vocab].to_vec()
}

#[test]
fn hf_llama_qwen2_and_mistral_prefill_and_decode_match_eval_on_cpu_and_device_decoder() {
    let cases: &[(&str, ModelSpec, &str)] = &[
        (
            "llama",
            ModelSpec {
                max_seq: 16,
                ..ModelSpec::llama_tiny()
            },
            r#"{
                "model_type": "llama",
                "vocab_size": 128,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "max_position_embeddings": 16,
                "rms_norm_eps": 1e-5,
                "rope_theta": 500000.0,
                "tie_word_embeddings": false
            }"#,
        ),
        (
            "qwen2",
            ModelSpec {
                max_seq: 16,
                tie_embeddings: true,
                ..ModelSpec::qwen2_tiny()
            },
            r#"{
                "model_type": "qwen2",
                "vocab_size": 128,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "max_position_embeddings": 16,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "tie_word_embeddings": true
            }"#,
        ),
        (
            "mistral",
            ModelSpec {
                max_seq: 16,
                window: Some(4),
                ..ModelSpec::mistral_tiny()
            },
            r#"{
                "model_type": "mistral",
                "vocab_size": 128,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "max_position_embeddings": 16,
                "rms_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "tie_word_embeddings": false,
                "sliding_window": 4
            }"#,
        ),
    ];

    let prompt: &[u32] = &[3, 17, 5];
    let decode_tokens: &[u32] = &[9, 21, 14, 2, 33];

    for (tag, expected_spec, cfg_json) in cases {
        let dir = write_hf_checkpoint(tag, expected_spec, cfg_json);
        let budget = Budget::new(1 << 28);
        let (spec, params) = load_model_from_path(&dir, None, &budget).unwrap();
        assert_eq!(spec, *expected_spec, "{tag}");

        let mut eval =
            Eval::new(CpuBackend::new(Budget::new(1 << 28)).with_numerics(Numerics::Exact));

        // CpuGpt prefill + decode (exceeds Mistral window=4 on step 2..5!).
        let cpu_gpt = CpuGpt::new(&spec, &params)
            .unwrap()
            .with_numerics(Numerics::Exact);
        let mut cpu_cache = KvCache::for_model(&cpu_gpt, spec.max_seq, &budget).unwrap();
        let mut seq: Vec<u32> = prompt.to_vec();

        let gpt_prefill = cpu_gpt.forward_tokens(prompt, &mut cpu_cache).unwrap();
        let seq_t = Tensor::from_u32(&seq, &[1, seq.len()], eval.backend().budget()).unwrap();
        let rope_p = Rope::new(&spec, seq.len(), eval.backend().budget()).unwrap();
        let eval_prefill = forward_logits(&mut eval, &spec, &params, &seq_t, &rope_p).unwrap();
        let want_prefill = last_pos_logits(&eval_prefill, seq.len(), spec.vocab);
        let d_prefill = max_abs_diff(&gpt_prefill, &want_prefill);
        assert!(d_prefill < 1e-4, "{tag} CpuGpt prefill diff {d_prefill}");

        // DeviceDecoder on CpuBackend
        let dev_be = CpuBackend::new(Budget::new(1 << 28)).with_numerics(Numerics::Exact);
        let mut decoder = DeviceDecoder::new(dev_be, &spec, &params, spec.max_seq).unwrap();
        let dev_prefill = decoder.forward(prompt).unwrap();
        let d_dev_prefill = max_abs_diff(&dev_prefill, &want_prefill);
        assert!(
            d_dev_prefill < 1e-4,
            "{tag} DeviceDecoder prefill diff {d_dev_prefill}"
        );

        for &tok in decode_tokens {
            seq.push(tok);
            let seq_t = Tensor::from_u32(&seq, &[1, seq.len()], eval.backend().budget()).unwrap();
            let rope_s = Rope::new(&spec, seq.len(), eval.backend().budget()).unwrap();
            let eval_step = forward_logits(&mut eval, &spec, &params, &seq_t, &rope_s).unwrap();
            let want = last_pos_logits(&eval_step, seq.len(), spec.vocab);

            let gpt_step = cpu_gpt.forward_token(tok, &mut cpu_cache).unwrap();
            let d_gpt = max_abs_diff(&gpt_step, &want);
            assert!(
                d_gpt < 1e-4,
                "{tag} CpuGpt decode len={} diff {d_gpt}",
                seq.len()
            );

            let dev_step = decoder.forward(&[tok]).unwrap();
            let d_dev = max_abs_diff(&dev_step, &want);
            assert!(
                d_dev < 1e-4,
                "{tag} DeviceDecoder decode len={} diff {d_dev}",
                seq.len()
            );
        }

        // Verify DeviceDecoder also runs on WGPU if a GPU adapter is present.
        if let Ok(wgpu_be) = ojas_wgpu::WgpuBackend::open(Budget::new(1 << 29)) {
            let mut wgpu_dec = DeviceDecoder::new(wgpu_be, &spec, &params, spec.max_seq).unwrap();
            let wgpu_prefill = wgpu_dec.forward(prompt).unwrap();
            let d_wgpu = max_abs_diff(&wgpu_prefill, &want_prefill);
            assert!(d_wgpu < 1e-3, "{tag} WGPU prefill diff {d_wgpu}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
