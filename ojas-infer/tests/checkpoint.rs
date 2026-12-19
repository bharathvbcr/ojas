//! Checkpoint-loading inference tests for [`CpuGpt::from_checkpoint`],
//! [`DeviceDecoder::from_checkpoint`], and [`Qwen35Decoder::from_checkpoint`].

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ojas_core::{Budget, DType};
use ojas_cpu::CpuBackend;
use ojas_infer::{
    CpuGpt, DeviceDecoder, GenerateConfig, KvCache, ModelSpec, Qwen35Decoder, SamplingConfig,
};
use ojas_io::{encode_f32_as, write_safetensors, StDtype, TensorOut};
use ojas_model::param_table;
use ojas_model::qwen35::{hf_tensors, Qwen35Mixer, Qwen35Spec};

fn tmp_dir(tag: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "ojas-infer-ckpt-test-{}-{}-{id}",
        std::process::id(),
        tag
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn gpt_spec(tie_embeddings: bool) -> ModelSpec {
    ModelSpec {
        vocab: 16,
        n_embd: 8,
        n_layer: 2,
        n_head: 2,
        n_kv_head: 1,
        head_dim: 4,
        hidden: 16,
        max_seq: 32,
        rope_base: 10_000.0,
        rms_eps: 1e-5,
        window: None,
        tie_embeddings,
        ..ModelSpec::tiny()
    }
}

fn det_values(seed: usize, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = ((seed * 131 + i * 37 + 11) % 89) as f32 - 44.0;
            x * scale
        })
        .collect()
}

fn to_out(slice: &[(String, Vec<u64>, StDtype, Vec<u8>)]) -> Vec<TensorOut<'_>> {
    slice
        .iter()
        .map(|(name, shape, dtype, data)| TensorOut {
            name,
            dtype: *dtype,
            shape,
            data,
        })
        .collect()
}

fn write_sharded(dir: &Path, tensors: &[(String, Vec<u64>, StDtype, Vec<u8>)]) -> PathBuf {
    let mid = tensors.len() / 2;
    let s1 = "model-00001-of-00002.safetensors";
    let s2 = "model-00002-of-00002.safetensors";
    write_safetensors(&dir.join(s1), &to_out(&tensors[..mid]), &[]).unwrap();
    write_safetensors(&dir.join(s2), &to_out(&tensors[mid..]), &[]).unwrap();
    let mut index = String::from("{\"metadata\":{},\"weight_map\":{");
    for (idx, (name, _, _, _)) in tensors.iter().enumerate() {
        if idx > 0 {
            index.push(',');
        }
        let shard = if idx < mid { s1 } else { s2 };
        index.push_str(&format!("\"{name}\":\"{shard}\""));
    }
    index.push_str("}}");
    let index_path = dir.join("model.safetensors.index.json");
    std::fs::write(&index_path, index).unwrap();
    index_path
}

#[test]
fn gpt_from_checkpoint_bf16_untied_sharded_matches_cpu_and_device() {
    let spec = gpt_spec(false);
    let table = param_table(&spec).unwrap();
    let dir = tmp_dir("gpt-untied-sharded");

    let tensors: Vec<(String, Vec<u64>, StDtype, Vec<u8>)> = table
        .iter()
        .enumerate()
        .map(|(i, info)| {
            let vals = det_values(i + 1, info.numel(), 0.02);
            let data = encode_f32_as(StDtype::BF16, &vals).unwrap();
            let shape = info.shape.iter().map(|&d| d as u64).collect();
            (info.name.clone(), shape, StDtype::BF16, data)
        })
        .collect();
    let index_path = write_sharded(&dir, &tensors);

    let budget = Budget::new(1 << 24);
    let cpu_gpt = CpuGpt::from_checkpoint(&index_path, Some(&spec), &budget).unwrap();
    let mut kv = KvCache::for_model(&cpu_gpt, 16, &budget).unwrap();
    let mut dev = DeviceDecoder::from_checkpoint(
        CpuBackend::new(Budget::new(1 << 24)),
        &index_path,
        Some(&spec),
        16,
    )
    .unwrap();

    let prompt = [1u32, 4, 7];
    let cpu_greedy = cpu_gpt.greedy_decode(&prompt, &mut kv, 5).unwrap();
    let dev_greedy = dev.greedy_decode(&prompt, 5).unwrap();
    assert_eq!(cpu_greedy.len(), 5);
    assert_eq!(cpu_greedy, dev_greedy);

    kv.reset();
    dev.reset();
    let cfg = GenerateConfig {
        max_new_tokens: 5,
        stop_tokens: vec![],
        sampling: SamplingConfig {
            temperature: 0.8,
            top_k: Some(6),
            top_p: Some(0.9),
            repetition_penalty: None,
            frequency_penalty: None,
            presence_penalty: None,
        },
        seed: 42,
    };
    let cpu_sampled = cpu_gpt.generate(&prompt, &mut kv, &cfg).unwrap();
    let dev_sampled = dev.generate(&prompt, &cfg).unwrap();
    assert_eq!(cpu_sampled.len(), 5);
    assert_eq!(cpu_sampled, dev_sampled);

    let _ = std::fs::remove_dir_all(&dir);
}

fn tiny_qwen35_spec() -> Qwen35Spec {
    Qwen35Spec {
        vocab: 24,
        hidden: 16,
        intermediate: 32,
        layers: vec![Qwen35Mixer::GatedDeltaNet, Qwen35Mixer::Attention],
        q_heads: 2,
        kv_heads: 1,
        head_dim: 8,
        rotary_dim: 4,
        rope_theta: 10_000.0,
        gdn_heads: 2,
        gdn_key_dim: 4,
        gdn_value_dim: 4,
        conv_width: 4,
        eps: 1e-6,
        max_positions: Some(32),
        reserved_token_ids: Vec::new(),
        attn_output_gate: true,
        tie_word_embeddings: true,
        zero_centered_rmsnorm: true,
    }
}

#[test]
fn qwen35_decoder_from_checkpoint_single_and_sharded_produce_identical_tokens() {
    let spec = tiny_qwen35_spec();
    let prefix = "model.";
    let hf = hf_tensors(&spec, prefix);
    let dir = tmp_dir("qwen35-ckpt");

    let tensors: Vec<(String, Vec<u64>, StDtype, Vec<u8>)> = hf
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let numel: usize = t.shape.iter().product();
            let scale = if t.name.ends_with("A_log") {
                0.05
            } else {
                0.02
            };
            let vals = det_values(i + 5, numel, scale);
            let data = encode_f32_as(StDtype::BF16, &vals).unwrap();
            let shape = t.shape.iter().map(|&d| d as u64).collect();
            (t.name.clone(), shape, StDtype::BF16, data)
        })
        .collect();

    let single_path = dir.join("single.safetensors");
    let single_out: Vec<TensorOut<'_>> = tensors
        .iter()
        .map(|(name, shape, dtype, data)| TensorOut {
            name,
            dtype: *dtype,
            shape,
            data,
        })
        .collect();
    write_safetensors(&single_path, &single_out, &[]).unwrap();

    let sharded_dir = dir.join("sharded");
    std::fs::create_dir_all(&sharded_dir).unwrap();
    let index_path = write_sharded(&sharded_dir, &tensors);

    let mut single_dec = Qwen35Decoder::from_checkpoint(
        CpuBackend::new(Budget::new(1 << 24)),
        &single_path,
        &spec,
        prefix,
        DType::F32,
        DType::F32,
        16,
    )
    .unwrap();
    let mut sharded_dec = Qwen35Decoder::from_checkpoint(
        CpuBackend::new(Budget::new(1 << 24)),
        &index_path,
        &spec,
        prefix,
        DType::F32,
        DType::F32,
        16,
    )
    .unwrap();

    let prompt = [2u32, 5, 9];
    let logits_single = single_dec.forward(&prompt).unwrap();
    let logits_sharded = sharded_dec.forward(&prompt).unwrap();
    assert_eq!(logits_single.len(), spec.vocab);
    assert!(logits_single.iter().all(|v| v.is_finite()));
    assert_eq!(logits_single, logits_sharded);

    let greedy_single = single_dec.greedy_decode(&prompt, 4, &[]).unwrap();
    let greedy_sharded = sharded_dec.greedy_decode(&prompt, 4, &[]).unwrap();
    assert_eq!(greedy_single.len(), 4);
    assert_eq!(greedy_single, greedy_sharded);

    let cfg = GenerateConfig {
        max_new_tokens: 4,
        stop_tokens: vec![],
        sampling: SamplingConfig {
            temperature: 0.7,
            top_k: Some(8),
            top_p: Some(0.95),
            repetition_penalty: None,
            frequency_penalty: None,
            presence_penalty: None,
        },
        seed: 123,
    };
    let gen_single = single_dec.generate(&prompt, &cfg).unwrap();
    let gen_sharded = sharded_dec.generate(&prompt, &cfg).unwrap();
    assert_eq!(gen_single.len(), 4);
    assert_eq!(gen_single, gen_sharded);

    let _ = std::fs::remove_dir_all(&dir);
}
