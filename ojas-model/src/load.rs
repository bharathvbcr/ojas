//! Parameters from a safetensors file with nanolab `state_dict` names.
//!
//! Rules (`docs/framework-design.md` §2):
//! - A leading `_orig_mod.` (from `torch.compile`) is stripped.
//! - Every name of [`param_table`] must be present exactly once, `F32`,
//!   with exactly the table's shape.
//! - `lm_head.weight` is accepted only when it is bit-equal to
//!   `tok_emb.weight` (the tie); any other extra tensor is refused.
//!
//!
//! Every name, dtype and shape, and the total bytes against the budget, are
//! checked from the header before any tensor data is read. Each tensor is
//! then decoded into charged storage in bounded chunks. The whole load is
//! checked before a tensor is returned, so a refusal hands back nothing.
//!
//! Values are not scanned: a non-finite weight is refused by the first op
//! that reads it (every backend checks its inputs), and the engine's tests
//! load such files on purpose to drive the deferred-fault paths.
//! `Trainer::resume_from` is the one reader that does scan: it refuses a
//! non-finite weight or moment with `OjasError::NonFinite` (ft-9c13f472 D9).

use std::collections::BTreeMap;
use std::path::Path;

use ojas_core::{Budget, DType, OjasError, Tensor};
use ojas_io::{parse_json, read_regular_text, CheckpointView, SafeTensors, StDtype, TensorSource};

use crate::names::{param_table, ModelParams};
use crate::spec::{ModelSpec, MAX_SPEC_BYTES, SPEC_METADATA_KEY};

/// The `torch.compile` wrapper prefix nanolab checkpoints may carry.
pub const COMPILED_PREFIX: &str = "_orig_mod.";

/// The output head tensor name (`lm_head.weight`). When [`ModelSpec::tie_embeddings`]
/// is true, accepted only as a bit-equal copy of `tok_emb.weight`; when false,
/// required and loaded as the untied head.
pub const LM_HEAD: &str = "lm_head.weight";

fn refuse(detail: String) -> OjasError {
    OjasError::Shape {
        op: "load_params",
        detail,
    }
}

/// The spec in `file`'s `__metadata__["ojas.spec"]` ([`ModelSpec::from_json`]).
/// A file without one is refused: the shape is never guessed from tensors.
pub fn load_spec(file: &SafeTensors<'_>) -> Result<ModelSpec, OjasError> {
    let text = file
        .metadata()
        .get(SPEC_METADATA_KEY)
        .ok_or_else(|| refuse(format!("no {SPEC_METADATA_KEY:?} in the file's metadata")))?;
    ModelSpec::from_json(text)
}

/// [`load_spec`], then [`load_params`] under that spec.
pub fn load_model(
    file: &SafeTensors<'_>,
    budget: &Budget,
) -> Result<(ModelSpec, Vec<Tensor>), OjasError> {
    let spec = load_spec(file)?;
    let params = load_params(&spec, file, budget)?;
    Ok((spec, params))
}

/// Load a dense transformer checkpoint (`nanolab-gpt`, `llama`, `qwen2`, or
/// `mistral`) from a `.safetensors` file, a `model.safetensors.index.json`,
/// or a directory containing either, via [`CheckpointView`].
///
/// When `spec` is `Some`, it is used directly and `__metadata__["ojas.spec"]`
/// is not required. When `spec` is `None`, the loader reads
/// `__metadata__["ojas.spec"]` (for single-file checkpoints) or a sibling
/// `config.json` in either `ojas-spec` JSON format or Hugging Face
/// `config.json` format.
pub fn load_model_from_path(
    path: &Path,
    spec: Option<&ModelSpec>,
    budget: &Budget,
) -> Result<(ModelSpec, ModelParams<Tensor>), OjasError> {
    let mut pre_resolved = spec.copied();
    if pre_resolved.is_none() && path.is_dir() {
        let config_path = path.join("config.json");
        match read_regular_text(&config_path, MAX_SPEC_BYTES as u64, "config.json") {
            Ok(text) => pre_resolved = Some(parse_config_json(&text)?),
            Err(e) if e.io_kind() == Some(std::io::ErrorKind::NotFound) => {}
            Err(e) => return Err(refuse(e.detail().to_string())),
        }
    }
    let view = CheckpointView::open(path)
        .map_err(|e| refuse(format!("{}: {}", path.display(), e.detail())))?;
    let resolved = match pre_resolved {
        Some(s) => s,
        None => {
            if let Some(text) = view.metadata().and_then(|m| m.get(SPEC_METADATA_KEY)) {
                ModelSpec::from_json(text)?
            } else {
                let config_dir = if path.is_dir() {
                    path
                } else {
                    path.parent().unwrap_or_else(|| Path::new("."))
                };
                let config_path = config_dir.join("config.json");
                let text = read_regular_text(&config_path, MAX_SPEC_BYTES as u64, "config.json")
                    .map_err(|e| {
                        if e.io_kind() == Some(std::io::ErrorKind::NotFound) {
                            refuse(format!(
                                "no {SPEC_METADATA_KEY:?} metadata, explicit ModelSpec, or {}",
                                config_path.display()
                            ))
                        } else {
                            refuse(e.detail().to_string())
                        }
                    })?;
                parse_config_json(&text)?
            }
        }
    };
    let flat = load_params(&resolved, &view, budget)?;
    let params = ModelParams::from_flat(&resolved, flat)?;
    Ok((resolved, params))
}

/// Parse `config.json` as either a Hugging Face config (when `"model_type"` is
/// present) or an `ojas-spec` JSON (`ojas-spec-v1`/`v2`/`v3`).
fn parse_config_json(text: &str) -> Result<ModelSpec, OjasError> {
    if let Ok(root) = parse_json(text) {
        if root.field_opt("model_type").ok().flatten().is_some() {
            return ModelSpec::from_hf_config_json(text);
        }
    }
    ModelSpec::from_json(text)
}

/// Every parameter of `spec` from `source` (a single [`SafeTensors`] file or a
/// sharded [`CheckpointView`]), in [`param_table`] order, as host `F32` tensors
/// charged to `budget`.
///
/// `F32`, `BF16`, and `F16` tensors are accepted; half-precision weights are
/// widened exactly to `F32` (matching [`SafeTensors::read_f32_widened`]).
/// When `spec.tie_embeddings` is false, `lm_head.weight` is part of
/// [`param_table`] and loaded as an independent tensor.
pub fn load_params<S: TensorSource + ?Sized>(
    spec: &ModelSpec,
    source: &S,
    budget: &Budget,
) -> Result<Vec<Tensor>, OjasError> {
    let table = param_table(spec)?;
    // Stored name for each stripped name; a collision is refused.
    let mut stored: BTreeMap<String, String> = BTreeMap::new();
    for raw in source.names() {
        let name = raw.trim_prefix(COMPILED_PREFIX);
        if let Some(prev) = stored.insert(name.to_string(), raw.to_string()) {
            return Err(refuse(format!(
                "{prev:?} and {raw:?} name the same parameter"
            )));
        }
    }
    // The header alone: every name, dtype and shape, and the total bytes
    // against the budget, before one byte of tensor data is read.
    let header = |name: &str, shape: &[usize]| -> Result<String, OjasError> {
        let raw = stored
            .get(name)
            .ok_or_else(|| refuse(format!("missing tensor {name:?}")))?;
        let info = source
            .tensor_info(raw)
            .map_err(|e| refuse(format!("{name}: {}", e.detail())))?;
        if !matches!(info.dtype, StDtype::F32 | StDtype::BF16 | StDtype::F16) {
            return Err(refuse(format!(
                "{name}: {:?}, expected F32, BF16, or F16",
                info.dtype
            )));
        }
        if !info
            .shape
            .iter()
            .map(|&d| d as usize)
            .eq(shape.iter().copied())
        {
            return Err(refuse(format!(
                "{name}: shape {:?} != {shape:?}",
                info.shape
            )));
        }
        Ok(raw.clone())
    };
    let mut raws = Vec::with_capacity(table.len());
    let mut total = 0u64;
    for info in &table {
        raws.push(header(&info.name, &info.shape)?);
        let bytes = (ojas_core::shape_product(&info.shape)? as u64)
            .checked_mul(4)
            .ok_or_else(|| refuse(format!("{}: byte size overflows", info.name)))?;
        total = total
            .checked_add(bytes)
            .ok_or_else(|| refuse("total parameter bytes overflow".to_string()))?;
    }
    let mut tied_head = None;
    for name in stored.keys() {
        if spec.tie_embeddings && name == LM_HEAD {
            // A head of another dtype or shape cannot be the tie.
            tied_head = Some(header(LM_HEAD, &table[0].shape).map_err(|_| untied())?);
        } else if !table.iter().any(|info| info.name == *name) {
            return Err(refuse(format!("unexpected tensor {name:?}")));
        }
    }
    budget.check_room(total)?;
    // Each tensor is decoded straight into charged storage in bounded
    // chunks, widening BF16/F16 to F32. Values are not scanned for finiteness
    // here (see the module doc).
    let mut values = Vec::with_capacity(table.len());
    for (info, raw) in table.iter().zip(&raws) {
        let mut tensor = Tensor::zeros(&info.shape, DType::F32, budget)?;
        source
            .read_f32_into(raw, &info.shape, tensor.f32_slice_mut()?)
            .map_err(|e| refuse(format!("{}: {}", info.name, e.detail())))?;
        values.push(tensor);
    }
    if let Some(raw) = tied_head {
        same_bits_as(source, &raw, &values[0])?;
    }
    Ok(values)
}

fn untied() -> OjasError {
    refuse(format!(
        "{LM_HEAD} is not bit-equal to tok_emb.weight; set tie_embeddings=false for an untied head"
    ))
}

/// `raw` in `source` holds exactly `emb`'s widened f32 bits.
fn same_bits_as<S: TensorSource + ?Sized>(
    source: &S,
    raw: &str,
    emb: &Tensor,
) -> Result<(), OjasError> {
    let emb = emb.f32_slice()?;
    let (_, head_vals) = source
        .read_f32(raw)
        .map_err(|e| refuse(format!("{LM_HEAD}: {}", e.detail())))?;
    let equal = head_vals.len() == emb.len()
        && head_vals
            .iter()
            .zip(emb)
            .all(|(a, b)| a.to_bits() == b.to_bits());
    if !equal {
        return Err(untied());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use ojas_io::{encode_f32_as, write_safetensors, SafeTensors, TensorOut};

    fn tmp_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ojas-model-load-test-{}-{}-{id}",
            std::process::id(),
            tag
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn tiny_spec(tie_embeddings: bool) -> ModelSpec {
        ModelSpec {
            vocab: 8,
            n_embd: 4,
            n_layer: 1,
            n_head: 2,
            n_kv_head: 1,
            head_dim: 2,
            hidden: 8,
            max_seq: 16,
            rope_base: 10_000.0,
            rms_eps: 1e-5,
            window: None,
            tie_embeddings,
            ..ModelSpec::tiny()
        }
    }

    fn sample_values(seed: u32, len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((seed as usize * 31 + i * 17) % 97) as f32 - 48.0;
                x * 0.03125
            })
            .collect()
    }

    #[test]
    fn loads_bf16_and_f16_without_ojas_spec_metadata() {
        let spec = tiny_spec(true);
        let table = param_table(&spec).unwrap();
        let dir = tmp_dir("bf16-f16");

        for (tag, dtype) in [("bf16", StDtype::BF16), ("f16", StDtype::F16)] {
            let encoded: Vec<(String, Vec<u64>, Vec<u8>)> = table
                .iter()
                .enumerate()
                .map(|(i, info)| {
                    let vals = sample_values(i as u32 + 1, info.numel());
                    let bytes = encode_f32_as(dtype, &vals).unwrap();
                    let shape = info.shape.iter().map(|&d| d as u64).collect();
                    (info.name.clone(), shape, bytes)
                })
                .collect();
            let items: Vec<TensorOut<'_>> = encoded
                .iter()
                .map(|(name, shape, data)| TensorOut {
                    name,
                    dtype,
                    shape,
                    data,
                })
                .collect();
            let path = dir.join(format!("{tag}.safetensors"));
            // No __metadata__["ojas.spec"] written at all.
            write_safetensors(&path, &items, &[]).unwrap();

            let st = SafeTensors::open(&path).unwrap();
            let budget = Budget::new(1 << 20);
            let loaded = load_params(&spec, &st, &budget).unwrap();
            assert_eq!(loaded.len(), table.len());
            for (info, tensor) in table.iter().zip(&loaded) {
                let (_, expected) = st.read_f32_widened(&info.name).unwrap();
                let got = tensor.f32_slice().unwrap();
                assert_eq!(got.len(), expected.len());
                for (a, b) in got.iter().zip(&expected) {
                    assert_eq!(a.to_bits(), b.to_bits(), "{tag} mismatch on {}", info.name);
                }
            }

            // load_model_from_path with explicit spec succeeds without ojas.spec.
            let (resolved, params) =
                load_model_from_path(&path, Some(&spec), &Budget::new(1 << 20)).unwrap();
            assert_eq!(resolved, spec);
            assert!(params.lm_head.is_none());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn loads_untied_sharded_checkpoint_and_checks_budget_up_front() {
        let spec = tiny_spec(false);
        let table = param_table(&spec).unwrap();
        let dir = tmp_dir("untied-sharded");

        let encoded: Vec<(String, Vec<u64>, Vec<u8>)> = table
            .iter()
            .enumerate()
            .map(|(i, info)| {
                let vals = sample_values(i as u32 + 10, info.numel());
                let bytes = encode_f32_as(StDtype::BF16, &vals).unwrap();
                let shape = info.shape.iter().map(|&d| d as u64).collect();
                (info.name.clone(), shape, bytes)
            })
            .collect();
        let mid = encoded.len() / 2;
        let shard1 = "model-00001-of-00002.safetensors";
        let shard2 = "model-00002-of-00002.safetensors";
        fn to_out(slice: &[(String, Vec<u64>, Vec<u8>)]) -> Vec<TensorOut<'_>> {
            slice
                .iter()
                .map(|(name, shape, data)| TensorOut {
                    name,
                    dtype: StDtype::BF16,
                    shape,
                    data,
                })
                .collect()
        }
        write_safetensors(&dir.join(shard1), &to_out(&encoded[..mid]), &[]).unwrap();
        write_safetensors(&dir.join(shard2), &to_out(&encoded[mid..]), &[]).unwrap();

        let mut weight_map = String::from("{\"metadata\":{},\"weight_map\":{");
        for (idx, (name, _, _)) in encoded.iter().enumerate() {
            if idx > 0 {
                weight_map.push(',');
            }
            let shard = if idx < mid { shard1 } else { shard2 };
            weight_map.push_str(&format!("\"{name}\":\"{shard}\""));
        }
        weight_map.push_str("}}");
        let index_path = dir.join("model.safetensors.index.json");
        std::fs::write(&index_path, weight_map).unwrap();

        // Budget smaller than total F32 bytes must fail before allocating anything.
        let total_f32_bytes: u64 = table.iter().map(|t| (t.numel() * 4) as u64).sum();
        let tight = Budget::new(total_f32_bytes - 4);
        assert!(matches!(
            load_model_from_path(&index_path, Some(&spec), &tight),
            Err(OjasError::CapacityExceeded { .. })
        ));
        assert_eq!(tight.live_bytes().unwrap(), 0);

        let budget = Budget::new(total_f32_bytes * 2);
        let (resolved, params) = load_model_from_path(&index_path, Some(&spec), &budget).unwrap();
        assert_eq!(resolved, spec);
        assert!(params.lm_head.is_some());
        assert_ne!(
            params.tok_emb.f32_slice().unwrap(),
            params.head().f32_slice().unwrap()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn loads_hf_llama_qwen2_and_mistral_from_config_json_and_refuses_moe() {
        let cases: &[(&str, ModelSpec, &str)] = &[
            (
                "llama",
                ModelSpec::llama_tiny(),
                r#"{
                    "model_type": "llama",
                    "vocab_size": 128,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "max_position_embeddings": 32,
                    "rms_norm_eps": 1e-5,
                    "rope_theta": 500000.0,
                    "tie_word_embeddings": false
                }"#,
            ),
            (
                "qwen2",
                ModelSpec::qwen2_tiny(),
                r#"{
                    "model_type": "qwen2",
                    "vocab_size": 128,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "max_position_embeddings": 32,
                    "rms_norm_eps": 1e-6,
                    "rope_theta": 1000000.0,
                    "tie_word_embeddings": false
                }"#,
            ),
            (
                "mistral",
                ModelSpec::mistral_tiny(),
                r#"{
                    "model_type": "mistral",
                    "vocab_size": 128,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "max_position_embeddings": 32,
                    "rms_norm_eps": 1e-5,
                    "rope_theta": 10000.0,
                    "tie_word_embeddings": false,
                    "sliding_window": 8
                }"#,
            ),
        ];

        for (tag, expected_spec, cfg_json) in cases {
            let dir = tmp_dir(&format!("hf-{tag}"));
            std::fs::write(dir.join("config.json"), cfg_json).unwrap();
            let table = param_table(expected_spec).unwrap();
            let mut encoded: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::with_capacity(table.len());
            for (idx, info) in table.iter().enumerate() {
                let mut bytes = Vec::with_capacity(info.numel() * 2);
                for j in 0..info.numel() {
                    let v = (((idx * 17 + j * 13) % 41) as f32 - 20.0) * 0.02;
                    bytes.extend_from_slice(&ojas_io::f32_to_bf16(v).to_le_bytes());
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

            let total_f32_bytes: u64 = table.iter().map(|t| (t.numel() * 4) as u64).sum();
            let tight = Budget::new(total_f32_bytes - 4);
            assert!(matches!(
                load_model_from_path(&dir, None, &tight),
                Err(OjasError::CapacityExceeded { .. })
            ));
            assert_eq!(tight.live_bytes().unwrap(), 0);

            let budget = Budget::new(total_f32_bytes * 2);
            let (resolved, params) = load_model_from_path(&dir, None, &budget).unwrap();
            assert_eq!(resolved, *expected_spec, "{tag}");
            assert_eq!(params.blocks[0].q_bias.is_some(), expected_spec.qkv_bias);
            assert_eq!(params.lm_head.is_some(), !expected_spec.tie_embeddings);
            let _ = std::fs::remove_dir_all(&dir);
        }

        // Unsupported MoE config fails closed before reading or allocating weights.
        let moe_dir = tmp_dir("hf-moe");
        std::fs::write(
            moe_dir.join("config.json"),
            r#"{"model_type":"mixtral","vocab_size":256,"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"max_position_embeddings":32}"#,
        )
        .unwrap();
        let budget = Budget::new(1 << 20);
        assert!(matches!(
            load_model_from_path(&moe_dir, None, &budget),
            Err(OjasError::Unsupported { .. })
        ));
        assert_eq!(budget.live_bytes().unwrap(), 0);
        let _ = std::fs::remove_dir_all(&moe_dir);
    }

    fn write_minimal_checkpoint_without_metadata(dir: &Path, spec: &ModelSpec) {
        let table = param_table(spec).unwrap();
        let encoded: Vec<(String, Vec<u64>, Vec<u8>)> = table
            .iter()
            .enumerate()
            .map(|(i, info)| {
                let vals = sample_values(i as u32 + 1, info.numel());
                let bytes = encode_f32_as(StDtype::F32, &vals).unwrap();
                let shape = info.shape.iter().map(|&d| d as u64).collect();
                (info.name.clone(), shape, bytes)
            })
            .collect();
        let items: Vec<TensorOut<'_>> = encoded
            .iter()
            .map(|(name, shape, data)| TensorOut {
                name,
                dtype: StDtype::F32,
                shape,
                data,
            })
            .collect();
        write_safetensors(&dir.join("model.safetensors"), &items, &[]).unwrap();
    }

    #[test]
    fn load_model_from_path_refuses_oversized_config_json() {
        let spec = tiny_spec(true);
        let dir = tmp_dir("oversized-config");
        write_minimal_checkpoint_without_metadata(&dir, &spec);

        let config_path = dir.join("config.json");
        std::fs::write(&config_path, vec![b' '; MAX_SPEC_BYTES + 1]).unwrap();

        let err = load_model_from_path(&dir, None, &Budget::new(1 << 20)).unwrap_err();
        assert!(
            matches!(&err, OjasError::Shape { op: "load_params", detail } if detail.contains("config.json")),
            "expected Shape refusal naming config.json, got {err:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn load_model_from_path_refuses_fifo_config_json_without_blocking() {
        let spec = tiny_spec(true);
        let dir = tmp_dir("fifo-config");
        write_minimal_checkpoint_without_metadata(&dir, &spec);

        // A symlink to a regular config.json continues to load cleanly.
        let real_cfg = dir.join("real-config.json");
        std::fs::write(&real_cfg, spec.to_json().unwrap()).unwrap();
        let config_path = dir.join("config.json");
        std::os::unix::fs::symlink(&real_cfg, &config_path).unwrap();
        let (resolved, _) = load_model_from_path(&dir, None, &Budget::new(1 << 20)).unwrap();
        assert_eq!(resolved, spec);
        std::fs::remove_file(&config_path).unwrap();

        // A FIFO at config.json must be refused without blocking.
        let made = std::process::Command::new("/usr/bin/mkfifo")
            .arg(&config_path)
            .status()
            .unwrap();
        assert!(made.success());

        let (tx, rx) = std::sync::mpsc::channel();
        let load_dir = dir.clone();
        std::thread::spawn(move || {
            let _ = tx.send(load_model_from_path(&load_dir, None, &Budget::new(1 << 20)));
        });
        let got = rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("FIFO config.json blocked load_model_from_path");
        let err = got.unwrap_err();
        assert!(
            matches!(&err, OjasError::Shape { op: "load_params", detail } if detail.contains("not a regular file")),
            "expected Shape refusal for non-regular file, got {err:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
