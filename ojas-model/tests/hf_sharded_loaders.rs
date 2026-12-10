//! Integration tests for unified HuggingFace sharded checkpoint loaders,
//! BF16/F16 widening, untied `lm_head.weight`, and sharded `BaseIdentity`.

use std::path::Path;

use ojas_core::{f32_to_bf16, Budget, DType};
use ojas_cpu::CpuBackend;
use ojas_io::{f32_to_f16, write_safetensors, CheckpointView, StDtype, TensorOut};
use ojas_model::lora::LoraConfig;
use ojas_model::qwen35::adapters::{
    read_adapter_checkpoint, verify_base_checkpoint, write_adapter_checkpoint, AdapterCheckpoint,
    AdapterEntry, AdapterError, BaseIdentity, DataState, Expected, ExpectedEntry,
};
use ojas_model::qwen35::{
    load_hf_pinned, load_hf_view, lora_targets_view, LoraKind, Qwen35Lora, Qwen35Mixer, Qwen35Spec,
};
use ojas_model::{load_checkpoint, load_params_view, param_table, ModelSpec};

fn write_bf16(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

fn write_f16(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    out
}

#[test]
fn sharded_gpt_checkpoint_widens_bf16_f16_and_supports_untied_lm_head() {
    let budget = Budget::new(32 * 1024 * 1024);
    let tmp = std::env::temp_dir().join(format!("ojas_model_sharded_gpt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let mut spec = ModelSpec::tiny();
    spec.tie_embeddings = false;
    let table = param_table(&spec).unwrap();
    assert!(table.iter().any(|p| p.name == "lm_head.weight"));

    // Split tensors across 2 shards; mix BF16 and F16 storage dtypes.
    let mut entries: Vec<(String, StDtype, Vec<u64>, Vec<u8>)> = Vec::new();
    for (idx, info) in table.iter().enumerate() {
        let n: usize = info.shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|i| ((i + idx) % 7) as f32 * 0.25).collect();
        let (dt, bytes) = if idx % 2 == 0 {
            (StDtype::BF16, write_bf16(&vals))
        } else {
            (StDtype::F16, write_f16(&vals))
        };
        let shape_u64 = info.shape.iter().map(|&d| d as u64).collect();
        entries.push((info.name.clone(), dt, shape_u64, bytes));
    }
    let mid = entries.len() / 2;
    let s1 = "model-00001-of-00002.safetensors";
    let s2 = "model-00002-of-00002.safetensors";
    for (name, slice) in [(s1, &entries[..mid]), (s2, &entries[mid..])] {
        let items: Vec<TensorOut<'_>> = slice
            .iter()
            .map(|(k, dt, shape, bytes)| TensorOut {
                name: k.as_str(),
                dtype: *dt,
                shape: shape.as_slice(),
                data: bytes.as_slice(),
            })
            .collect();
        write_safetensors(&tmp.join(name), &items, &[]).unwrap();
    }

    let wm: Vec<String> = entries[..mid]
        .iter()
        .map(|(k, _, _, _)| format!("\"{k}\": \"{s1}\""))
        .chain(
            entries[mid..]
                .iter()
                .map(|(k, _, _, _)| format!("\"{k}\": \"{s2}\"")),
        )
        .collect();
    std::fs::write(
        tmp.join("model.safetensors.index.json"),
        format!(
            "{{\"metadata\": {{}}, \"weight_map\": {{{}}}}}",
            wm.join(", ")
        ),
    )
    .unwrap();
    // Write sibling config.json (no ojas.model_spec in shard headers).
    std::fs::write(tmp.join("config.json"), spec.to_json().unwrap()).unwrap();

    let (loaded_spec, params) = load_checkpoint(&tmp, &budget).unwrap();
    assert_eq!(loaded_spec, spec);
    assert!(params.lm_head.is_some());
    assert_eq!(params.head().shape(), &[spec.vocab, spec.n_embd]);
    // Verify load_params_view directly too.
    let view = CheckpointView::open(&tmp).unwrap();
    let flat2 = load_params_view(&spec, &view, &budget).unwrap();
    assert_eq!(flat2.len(), table.len());
    assert_eq!(
        params.head().f32_slice().unwrap(),
        flat2.last().unwrap().f32_slice().unwrap()
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

fn tiny_spec() -> Qwen35Spec {
    Qwen35Spec {
        vocab: 8,
        hidden: 4,
        intermediate: 8,
        layers: vec![Qwen35Mixer::GatedDeltaNet, Qwen35Mixer::Attention],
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
        max_positions: Some(16),
        reserved_token_ids: vec![],
    }
}

fn write_sharded_qwen35(dir: &Path, spec: &Qwen35Spec) {
    std::fs::create_dir_all(dir).unwrap();
    let mut entries: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
    let mut add = |name: String, shape: Vec<usize>, val: f32| {
        let n: usize = shape.iter().product();
        entries.push((
            name,
            shape.into_iter().map(|d| d as u64).collect(),
            write_bf16(&vec![val; n]),
        ));
    };
    let d = spec.hidden;
    let m = spec.intermediate;
    let [cq, ck, cv] = spec.gdn_qkv_channels();
    add("model.embed_tokens.weight".into(), vec![spec.vocab, d], 0.5);
    add("model.norm.weight".into(), vec![d], 0.25);
    for (i, kind) in spec.layers.iter().enumerate() {
        let p = format!("model.layers.{i}");
        add(format!("{p}.input_layernorm.weight"), vec![d], 0.125);
        add(
            format!("{p}.post_attention_layernorm.weight"),
            vec![d],
            0.125,
        );
        add(format!("{p}.mlp.gate_proj.weight"), vec![m, d], 0.25);
        add(format!("{p}.mlp.up_proj.weight"), vec![m, d], 0.25);
        add(format!("{p}.mlp.down_proj.weight"), vec![d, m], 0.25);
        match kind {
            Qwen35Mixer::Attention => {
                add(
                    format!("{p}.self_attn.q_proj.weight"),
                    vec![2 * spec.q_heads * spec.head_dim, d],
                    0.25,
                );
                add(
                    format!("{p}.self_attn.k_proj.weight"),
                    vec![spec.kv_heads * spec.head_dim, d],
                    0.25,
                );
                add(
                    format!("{p}.self_attn.v_proj.weight"),
                    vec![spec.kv_heads * spec.head_dim, d],
                    0.25,
                );
                add(
                    format!("{p}.self_attn.o_proj.weight"),
                    vec![d, spec.q_heads * spec.head_dim],
                    0.25,
                );
                add(
                    format!("{p}.self_attn.q_norm.weight"),
                    vec![spec.head_dim],
                    0.125,
                );
                add(
                    format!("{p}.self_attn.k_norm.weight"),
                    vec![spec.head_dim],
                    0.125,
                );
            }
            Qwen35Mixer::GatedDeltaNet => {
                add(
                    format!("{p}.linear_attn.in_proj_qkv.weight"),
                    vec![cq + ck + cv, d],
                    0.25,
                );
                add(
                    format!("{p}.linear_attn.conv1d.weight"),
                    vec![cq + ck + cv, 1, spec.conv_width],
                    0.25,
                );
                add(
                    format!("{p}.linear_attn.in_proj_z.weight"),
                    vec![cv, d],
                    0.25,
                );
                add(
                    format!("{p}.linear_attn.in_proj_b.weight"),
                    vec![spec.gdn_heads, d],
                    0.25,
                );
                add(
                    format!("{p}.linear_attn.in_proj_a.weight"),
                    vec![spec.gdn_heads, d],
                    0.25,
                );
                add(
                    format!("{p}.linear_attn.A_log"),
                    vec![spec.gdn_heads],
                    0.125,
                );
                add(
                    format!("{p}.linear_attn.dt_bias"),
                    vec![spec.gdn_heads],
                    0.125,
                );
                add(
                    format!("{p}.linear_attn.norm.weight"),
                    vec![spec.gdn_value_dim],
                    0.5,
                );
                add(
                    format!("{p}.linear_attn.out_proj.weight"),
                    vec![d, cv],
                    0.25,
                );
            }
        }
    }

    let mid = entries.len() / 2;
    let s1 = "model-00001-of-00002.safetensors";
    let s2 = "model-00002-of-00002.safetensors";
    for (name, slice) in [(s1, &entries[..mid]), (s2, &entries[mid..])] {
        let items: Vec<TensorOut<'_>> = slice
            .iter()
            .map(|(k, shape, bytes)| TensorOut {
                name: k.as_str(),
                dtype: StDtype::BF16,
                shape: shape.as_slice(),
                data: bytes.as_slice(),
            })
            .collect();
        write_safetensors(&dir.join(name), &items, &[]).unwrap();
    }
    let wm: Vec<String> = entries[..mid]
        .iter()
        .map(|(k, _, _)| format!("\"{k}\": \"{s1}\""))
        .chain(
            entries[mid..]
                .iter()
                .map(|(k, _, _)| format!("\"{k}\": \"{s2}\"")),
        )
        .collect();
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        format!(
            "{{\"metadata\": {{}}, \"weight_map\": {{{}}}}}",
            wm.join(", ")
        ),
    )
    .unwrap();
}

#[test]
fn sharded_qwen35_base_identity_save_resume_tamper_refusal_and_merge_bf16() {
    let budget = Budget::new(32 * 1024 * 1024);
    let tmp = std::env::temp_dir().join(format!("ojas_model_sharded_q35_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let base_dir = tmp.join("base");
    let spec = tiny_spec();
    write_sharded_qwen35(&base_dir, &spec);

    // 1. BaseIdentity::from_path pins every shard digest.
    let base_id = BaseIdentity::from_path(&base_dir, None).unwrap();
    assert_eq!(base_id.shards.len(), 2);

    // 2. load_hf_view and load_hf_pinned succeed against the sharded directory.
    let view = CheckpointView::open(&base_dir).unwrap();
    let p_view = load_hf_view(&spec, &view, "model.", DType::F32, DType::F32, &budget).unwrap();
    let p_pinned = load_hf_pinned(
        &spec,
        &base_dir,
        &base_id,
        "model.",
        DType::F32,
        DType::F32,
        &budget,
    )
    .unwrap();
    assert_eq!(
        p_view.embed.f32_slice().unwrap(),
        p_pinned.embed.f32_slice().unwrap()
    );

    // 3. Save and reload adapter with sharded BaseIdentity.
    let cfg = LoraConfig::new(2, 4.0, 0.0).unwrap();
    let targets =
        lora_targets_view(&spec, &view, "model.", &[LoraKind::AttnQ, LoraKind::AttnO]).unwrap();
    let lora = Qwen35Lora::init(&spec, &targets, &cfg, 42, &budget).unwrap();
    let mut entries = Vec::new();
    let mut expected = Vec::new();
    for t in &targets {
        let site = lora.slot(t.layer, t.kind).unwrap().as_ref().unwrap();
        let a_name = ojas_model::qwen35::adapters::lora_a_name(t.module());
        let vals = site.a.f32_slice().unwrap().to_vec();
        let zeros = vec![0.0f32; vals.len()];
        expected.push(ExpectedEntry {
            name: a_name.clone(),
            shape: site.a.shape().to_vec(),
        });
        entries.push(AdapterEntry {
            name: a_name,
            shape: site.a.shape().to_vec(),
            values: vals,
            moment1: zeros.clone(),
            moment2: zeros,
        });
    }
    let ckpt = AdapterCheckpoint {
        lora: cfg,
        step: 1,
        data: DataState {
            rng_state: vec![1, 2, 3, 4],
            consumed_digest: "0".repeat(64),
        },
        base: base_id.clone(),
        entries,
    };
    let adapter_dir = tmp.join("adapter");
    write_adapter_checkpoint(&adapter_dir, &ckpt).unwrap();
    let exp = Expected {
        base: base_id.clone(),
        lora: cfg,
        entries: expected,
    };
    let loaded = read_adapter_checkpoint(&adapter_dir, &exp).unwrap();
    assert_eq!(loaded.base.shards, base_id.shards);
    verify_base_checkpoint(&base_dir, &loaded.base).unwrap();

    // 4. merge_bf16_view merges every target cleanly.
    let cpu = CpuBackend::new(budget.clone());
    let mut merged_names = Vec::new();
    lora.merge_bf16_view(&spec, &targets, &cfg, &view, &cpu, &mut |name, t| {
        assert_eq!(t.dtype(), DType::Bf16);
        merged_names.push(name.to_string());
        Ok(())
    })
    .unwrap();
    assert_eq!(merged_names.len(), targets.len());

    // 5. Tampering with one shard fails closed on verify_base_checkpoint.
    let shard2_path = base_dir.join("model-00002-of-00002.safetensors");
    let mut bytes = std::fs::read(&shard2_path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    std::fs::write(&shard2_path, bytes).unwrap();
    let err = verify_base_checkpoint(&base_dir, &loaded.base).unwrap_err();
    assert!(
        matches!(err, AdapterError::BaseMismatch { .. }),
        "expected BaseMismatch on tampered shard, got {err:?}"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}
