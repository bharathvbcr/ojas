//! Hugging Face `config.json` parser and fail-closed SafeTensors loader for
//! [`DenseCausalLm`].
//!
//! Supports standard `llama`, `qwen2`, `qwen3`, and `mistral` configurations and loads
//! single-file (`model.safetensors`) or sharded (`model.safetensors.index.json`)
//! checkpoints via [`ojas_io::CheckpointView`]. All architecture fields, tensor
//! names, shapes, dtypes, and finiteness are validated fail-closed before any
//! parameter in [`ParamStore`] is mutated.

use std::collections::BTreeSet;
use std::path::Path;

use ojas_core::{Backend, Budget, DType, OjasError, RopeScaling, Tensor};
use ojas_io::{
    parse_json_with, read_regular_text, CheckpointView, JsonLimits, JsonValue, StDtype,
    TensorSource,
};

use crate::param::ParamStore;
use crate::transformer::{DenseArchitecture, DenseCausalLm, DenseCausalLmConfig};

/// Maximum `config.json` size accepted by [`DenseCausalLmConfig::from_hf_config_file`].
const MAX_CONFIG_BYTES: usize = 16 * 1024 * 1024;

impl DenseCausalLmConfig {
    /// Parse and validate a Hugging Face `config.json` document into a
    /// [`DenseCausalLmConfig`].
    ///
    /// Accepts `model_type` values `"llama"`, `"qwen2"`, `"qwen3"`, and `"mistral"`; any
    /// other `model_type` is rejected with [`OjasError::Unsupported`]. Also
    /// refuses unsupported activations (`hidden_act != "silu"`), non-zero
    /// `attention_dropout`, unsupported `rope_scaling`, and `quantization_config`.
    pub fn from_hf_json(json_text: &str) -> Result<Self, OjasError> {
        const OP: &str = "DenseCausalLmConfig::from_hf_json";
        let limits = JsonLimits {
            max_input_bytes: MAX_CONFIG_BYTES,
            ..JsonLimits::DEFAULT
        };
        let root = parse_json_with(json_text, &limits).map_err(|e| OjasError::Shape {
            op: OP,
            detail: format!("invalid config.json: {e}"),
        })?;
        if root.as_object().is_err() {
            return Err(OjasError::Shape {
                op: OP,
                detail: "config.json root must be a JSON object".to_string(),
            });
        }

        let model_type = root.get_str("model_type").map_err(|e| OjasError::Shape {
            op: OP,
            detail: format!("missing or invalid model_type: {e}"),
        })?;
        let architecture = match model_type {
            "llama" => DenseArchitecture::Llama,
            "qwen2" => DenseArchitecture::Qwen2,
            "qwen3" => DenseArchitecture::Qwen3,
            "mistral" => DenseArchitecture::Mistral,
            other => {
                return Err(OjasError::Unsupported {
                    op: OP,
                    detail: format!(
                        "unsupported Hugging Face model_type '{other}' (expected 'llama', 'qwen2', 'qwen3', or 'mistral')"
                    ),
                });
            }
        };

        // Reject unsupported quantization, activations, and dropout fail-closed.
        if let Some(quant) = opt_non_null(&root, "quantization_config") {
            let _ = quant;
            return Err(OjasError::Unsupported {
                op: OP,
                detail: "quantization_config is not supported by DenseCausalLm".to_string(),
            });
        }
        if let Some(act_val) = opt_non_null(&root, "hidden_act") {
            let act = act_val.as_str().map_err(|e| OjasError::Shape {
                op: OP,
                detail: format!("hidden_act: {e}"),
            })?;
            if act != "silu" {
                return Err(OjasError::Unsupported {
                    op: OP,
                    detail: format!("unsupported hidden_act '{act}' (only 'silu' is supported)"),
                });
            }
        }
        if let Some(drop_val) = opt_non_null(&root, "attention_dropout") {
            let p = drop_val.as_f64().map_err(|e| OjasError::Shape {
                op: OP,
                detail: format!("attention_dropout: {e}"),
            })?;
            if !p.is_finite() || p < 0.0 {
                return Err(OjasError::OutOfRange {
                    op: OP,
                    detail: format!("attention_dropout ({p}) must be finite and >= 0"),
                });
            }
            if p != 0.0 {
                return Err(OjasError::Unsupported {
                    op: OP,
                    detail: format!(
                        "non-zero attention_dropout ({p}) is not supported by DenseCausalLm"
                    ),
                });
            }
        }

        let vocab_size = req_usize(&root, "vocab_size", OP)?;
        let hidden_size = req_usize(&root, "hidden_size", OP)?;
        let intermediate_size = req_usize(&root, "intermediate_size", OP)?;
        let num_hidden_layers = req_usize(&root, "num_hidden_layers", OP)?;
        let num_attention_heads = req_usize(&root, "num_attention_heads", OP)?;

        let num_key_value_heads = match opt_non_null(&root, "num_key_value_heads") {
            Some(v) => json_to_usize(v, "num_key_value_heads", OP)?,
            None => num_attention_heads,
        };
        let head_dim = match opt_non_null(&root, "head_dim") {
            Some(v) => json_to_usize(v, "head_dim", OP)?,
            None => {
                if num_attention_heads == 0 || !hidden_size.is_multiple_of(num_attention_heads) {
                    return Err(OjasError::Shape {
                        op: OP,
                        detail: format!(
                            "hidden_size ({hidden_size}) must be divisible by num_attention_heads ({num_attention_heads}) when head_dim is omitted"
                        ),
                    });
                }
                hidden_size / num_attention_heads
            }
        };
        let max_position_embeddings = match opt_non_null(&root, "max_position_embeddings") {
            Some(v) => json_to_usize(v, "max_position_embeddings", OP)?,
            None => 2048,
        };

        let default_eps = match architecture {
            DenseArchitecture::Mistral => 1e-5_f64,
            DenseArchitecture::Llama | DenseArchitecture::Qwen2 | DenseArchitecture::Qwen3 => {
                1e-6_f64
            }
        };
        let rms_norm_eps_f64 = match opt_non_null(&root, "rms_norm_eps") {
            Some(v) => v.as_f64().map_err(|e| OjasError::Shape {
                op: OP,
                detail: format!("rms_norm_eps: {e}"),
            })?,
            None => default_eps,
        };
        let rms_norm_eps = rms_norm_eps_f64 as f32;
        if !(rms_norm_eps.is_finite() && rms_norm_eps > 0.0) {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("rms_norm_eps ({rms_norm_eps_f64}) must be finite and > 0 in f32"),
            });
        }

        let rope_theta = read_rope_theta(&root, OP)?;
        let rope_scaling = match opt_non_null(&root, "rope_scaling") {
            Some(scaling) => parse_rope_scaling(OP, scaling, max_position_embeddings)?,
            None => RopeScaling::Default,
        };

        let use_sliding_window = match opt_non_null(&root, "use_sliding_window") {
            Some(v) => v.as_bool().map_err(|e| OjasError::Shape {
                op: OP,
                detail: format!("use_sliding_window: {e}"),
            })?,
            None => true,
        };
        let sliding_window = if !use_sliding_window {
            None
        } else {
            match opt_non_null(&root, "sliding_window") {
                Some(v) => Some(json_to_usize(v, "sliding_window", OP)?),
                None => None,
            }
        };

        let tie_word_embeddings = match opt_non_null(&root, "tie_word_embeddings") {
            Some(v) => v.as_bool().map_err(|e| OjasError::Shape {
                op: OP,
                detail: format!("tie_word_embeddings: {e}"),
            })?,
            None => false,
        };
        let mlp_bias = match opt_non_null(&root, "mlp_bias") {
            Some(v) => v.as_bool().map_err(|e| OjasError::Shape {
                op: OP,
                detail: format!("mlp_bias: {e}"),
            })?,
            None => false,
        };

        // In Hugging Face, Qwen2 always has QKV bias and no O-proj bias.
        // Qwen3 dense defaults to no QKV or O-proj bias (with per-head QK-Norm).
        // Llama and Mistral default to no attention bias; when `attention_bias: true`
        // is set on Llama/Mistral, it applies to Q, K, V, and O.
        let (attention_bias, attention_output_bias) = match architecture {
            DenseArchitecture::Qwen2 => {
                let qkv_bias = match opt_non_null(&root, "attention_bias") {
                    Some(v) => v.as_bool().map_err(|e| OjasError::Shape {
                        op: OP,
                        detail: format!("attention_bias: {e}"),
                    })?,
                    None => true,
                };
                (qkv_bias, false)
            }
            DenseArchitecture::Qwen3 => {
                let qkv_bias = match opt_non_null(&root, "attention_bias") {
                    Some(v) => v.as_bool().map_err(|e| OjasError::Shape {
                        op: OP,
                        detail: format!("attention_bias: {e}"),
                    })?,
                    None => false,
                };
                (qkv_bias, false)
            }
            DenseArchitecture::Llama | DenseArchitecture::Mistral => {
                let attn_bias = match opt_non_null(&root, "attention_bias") {
                    Some(v) => v.as_bool().map_err(|e| OjasError::Shape {
                        op: OP,
                        detail: format!("attention_bias: {e}"),
                    })?,
                    None => false,
                };
                (attn_bias, attn_bias)
            }
        };
        let qk_norm = architecture == DenseArchitecture::Qwen3;

        let cfg = Self {
            architecture,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            max_position_embeddings,
            rms_norm_eps,
            rope_theta,
            rope_scaling,
            sliding_window,
            attention_bias,
            attention_output_bias,
            mlp_bias,
            tie_word_embeddings,
            qk_norm,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Read and parse a Hugging Face `config.json` file from disk.
    pub fn from_hf_config_file(path: &Path) -> Result<Self, OjasError> {
        const OP: &str = "DenseCausalLmConfig::from_hf_config_file";
        let text =
            read_regular_text(path, MAX_CONFIG_BYTES as u64, "config.json cap").map_err(|e| {
                OjasError::Shape {
                    op: OP,
                    detail: format!("failed to read {}: {e}", path.display()),
                }
            })?;
        Self::from_hf_json(&text)
    }
}

impl DenseCausalLm {
    /// Load a [`DenseCausalLm`] and its [`ParamStore`] from a Hugging Face
    /// model directory containing `config.json` and either `model.safetensors`
    /// or `model.safetensors.index.json` + shards.
    ///
    /// All config fields, tensor names, shapes, dtypes, and finiteness are
    /// validated fail-closed and all allocations are charged to `budget`.
    pub fn from_hf_dir<B: Backend>(
        dir: &Path,
        backend: &B,
        budget: &Budget,
    ) -> Result<(Self, ParamStore), OjasError> {
        let config = DenseCausalLmConfig::from_hf_config_file(&dir.join("config.json"))?;
        let mut store = ParamStore::new();
        let model = Self::new(config, 0, budget, &mut store)?;
        model.load_hf_weights(&store, dir, backend, budget)?;
        Ok((model, store))
    }

    /// Validate and load Hugging Face SafeTensors weights into `store`
    /// all-or-nothing.
    ///
    /// `path` may be a single `.safetensors` file, a
    /// `model.safetensors.index.json` file, or a model directory containing
    /// either.
    ///
    /// Pre-flight validation verifies every expected parameter name, shape,
    /// and dtype (`F32`, `BF16`, or `F16`) and rejects unexpected tensor names
    /// before reading any tensor payload or mutating any parameter in `store`.
    pub fn load_hf_weights<B: Backend>(
        &self,
        store: &ParamStore,
        path: &Path,
        backend: &B,
        budget: &Budget,
    ) -> Result<(), OjasError> {
        const OP: &str = "DenseCausalLm::load_hf_weights";
        let view = CheckpointView::open(path).map_err(|e| OjasError::Backend {
            id: backend.id(),
            detail: format!("{OP} {}: {e}", path.display()),
        })?;

        // 1. Pre-flight fail-closed validation of all tensor names, shapes, and dtypes.
        let params = store.all();
        let mut expected_names = BTreeSet::new();
        for p in params {
            let name = p.name();
            let expected_shape = p.shape();
            let expected_u64: Vec<u64> = expected_shape.iter().map(|&d| d as u64).collect();
            let info = view.tensor_info(&name).ok_or_else(|| OjasError::Shape {
                op: OP,
                detail: format!("missing tensor '{name}' in {}", path.display()),
            })?;
            if info.shape != expected_u64 {
                return Err(OjasError::Shape {
                    op: OP,
                    detail: format!(
                        "tensor '{name}': expected shape {expected_shape:?}, got {:?}",
                        info.shape
                    ),
                });
            }
            validate_hf_dtype(OP, &name, info.dtype)?;
            expected_names.insert(name);
        }

        // Check for unexpected tensors in the checkpoint. When embeddings are tied,
        // Hugging Face checkpoints may optionally include a duplicate `lm_head.weight`;
        // allow it only if its shape and dtype also match `model.embed_tokens.weight`.
        for found_name in view.names() {
            if expected_names.contains(found_name) {
                continue;
            }
            if self.config().tie_word_embeddings && found_name == "lm_head.weight" {
                let emb_shape: Vec<u64> = self
                    .embed_tokens
                    .weight
                    .shape()
                    .iter()
                    .map(|&d| d as u64)
                    .collect();
                if let Some(info) = view.tensor_info(found_name) {
                    if info.shape != emb_shape {
                        return Err(OjasError::Shape {
                            op: OP,
                            detail: format!(
                                "tied tensor 'lm_head.weight' shape {:?} does not match embed_tokens {:?}",
                                info.shape, emb_shape
                            ),
                        });
                    }
                    validate_hf_dtype(OP, found_name, info.dtype)?;
                    continue;
                }
            }
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("unexpected tensor '{found_name}' in {}", path.display()),
            });
        }

        // 2. Stage all widened, finite, device-resident tensors before mutating `store`.
        let mut staged: Vec<(usize, Tensor)> = Vec::with_capacity(params.len());
        for (i, p) in params.iter().enumerate() {
            let name = p.name();
            let expected_shape = p.shape();
            let tensor =
                read_checkpoint_tensor(backend, &view, &name, &expected_shape, budget, OP)?;
            staged.push((i, tensor));
        }

        // 3. Commit all-or-nothing.
        store.apply_loaded(staged);
        Ok(())
    }
}

fn opt_non_null<'a>(obj: &'a JsonValue, key: &str) -> Option<&'a JsonValue> {
    match obj.get(key) {
        Some(v) if !v.is_null() => Some(v),
        _ => None,
    }
}

fn req_usize(obj: &JsonValue, key: &str, op: &'static str) -> Result<usize, OjasError> {
    let v = obj.field(key).map_err(|e| OjasError::Shape {
        op,
        detail: format!("missing required field '{key}': {e}"),
    })?;
    json_to_usize(v, key, op)
}

fn json_to_usize(val: &JsonValue, key: &str, op: &'static str) -> Result<usize, OjasError> {
    let n = val.as_u64().map_err(|e| OjasError::Shape {
        op,
        detail: format!("field '{key}': {e}"),
    })?;
    usize::try_from(n).map_err(|_| OjasError::OutOfRange {
        op,
        detail: format!("field '{key}' ({n}) overflows usize"),
    })
}

fn read_rope_theta(root: &JsonValue, op: &'static str) -> Result<f64, OjasError> {
    if let Some(v) = opt_non_null(root, "rope_theta") {
        return v.as_f64().map_err(|e| OjasError::Shape {
            op,
            detail: format!("rope_theta: {e}"),
        });
    }
    if let Some(rp) = opt_non_null(root, "rope_parameters") {
        let _ = rp.as_object().map_err(|e| OjasError::Shape {
            op,
            detail: format!("rope_parameters: {e}"),
        })?;
        if let Some(rt) = opt_non_null(rp, "rope_type") {
            let kind = rt.as_str().map_err(|e| OjasError::Shape {
                op,
                detail: format!("rope_parameters.rope_type: {e}"),
            })?;
            if kind != "default" {
                return Err(OjasError::Unsupported {
                    op,
                    detail: format!(
                        "unsupported rope_parameters.rope_type '{kind}' (only 'default' is supported)"
                    ),
                });
            }
        }
        if let Some(v) = opt_non_null(rp, "rope_theta") {
            return v.as_f64().map_err(|e| OjasError::Shape {
                op,
                detail: format!("rope_parameters.rope_theta: {e}"),
            });
        }
    }
    Ok(10_000.0)
}

fn parse_rope_scaling(
    op: &'static str,
    scaling: &JsonValue,
    default_orig_max_pos: usize,
) -> Result<RopeScaling, OjasError> {
    let _ = scaling.as_object().map_err(|e| OjasError::Shape {
        op,
        detail: format!("rope_scaling: {e}"),
    })?;
    let kind_val = opt_non_null(scaling, "rope_type").or_else(|| opt_non_null(scaling, "type"));
    let kind = match kind_val {
        Some(v) => v.as_str().map_err(|e| OjasError::Shape {
            op,
            detail: format!("rope_scaling type: {e}"),
        })?,
        None => {
            return Err(OjasError::Unsupported {
                op,
                detail: "rope_scaling object is missing 'rope_type'/'type'".to_string(),
            });
        }
    };
    let req_f64 = |key: &str| -> Result<f64, OjasError> {
        let v = opt_non_null(scaling, key).ok_or_else(|| OjasError::Shape {
            op,
            detail: format!("rope_scaling is missing required field '{key}'"),
        })?;
        v.as_f64().map_err(|e| OjasError::Shape {
            op,
            detail: format!("rope_scaling.{key}: {e}"),
        })
    };
    let opt_f64 = |key: &str| -> Result<Option<f64>, OjasError> {
        match opt_non_null(scaling, key) {
            Some(v) => v.as_f64().map(Some).map_err(|e| OjasError::Shape {
                op,
                detail: format!("rope_scaling.{key}: {e}"),
            }),
            None => Ok(None),
        }
    };
    let orig_max_pos = || -> Result<usize, OjasError> {
        match opt_non_null(scaling, "original_max_position_embeddings") {
            Some(v) => json_to_usize(v, "rope_scaling.original_max_position_embeddings", op),
            None => Ok(default_orig_max_pos),
        }
    };

    let parsed = match kind {
        "default" => RopeScaling::Default,
        "linear" => RopeScaling::Linear {
            factor: req_f64("factor")?,
        },
        "dynamic" => RopeScaling::DynamicNtk {
            factor: req_f64("factor")?,
            original_max_position_embeddings: orig_max_pos()?,
        },
        "yarn" => RopeScaling::Yarn {
            factor: req_f64("factor")?,
            original_max_position_embeddings: orig_max_pos()?,
            beta_fast: opt_f64("beta_fast")?.unwrap_or(32.0),
            beta_slow: opt_f64("beta_slow")?.unwrap_or(1.0),
            attention_factor: opt_f64("attention_factor")?,
        },
        "llama3" => RopeScaling::Llama3 {
            factor: req_f64("factor")?,
            low_freq_factor: opt_f64("low_freq_factor")?.unwrap_or(1.0),
            high_freq_factor: opt_f64("high_freq_factor")?.unwrap_or(4.0),
            original_max_position_embeddings: orig_max_pos()?,
        },
        other => {
            return Err(OjasError::Unsupported {
                op,
                detail: format!(
                    "unsupported rope_scaling type '{other}' (expected 'default', 'linear', 'dynamic', 'yarn', or 'llama3')"
                ),
            });
        }
    };
    parsed.validate(op)?;
    Ok(parsed)
}

fn validate_hf_dtype(op: &'static str, name: &str, dtype: StDtype) -> Result<(), OjasError> {
    match dtype {
        StDtype::F32 | StDtype::BF16 | StDtype::F16 => Ok(()),
        other => Err(OjasError::Unsupported {
            op,
            detail: format!(
                "tensor '{name}': unsupported dtype {other:?} (expected F32, BF16, or F16)"
            ),
        }),
    }
}

fn read_checkpoint_tensor<B: Backend>(
    backend: &B,
    view: &CheckpointView,
    name: &str,
    expected_shape: &[usize],
    budget: &Budget,
    op: &'static str,
) -> Result<Tensor, OjasError> {
    let shard = view.shard(name).map_err(|e| OjasError::Shape {
        op,
        detail: format!("missing tensor '{name}': {e}"),
    })?;
    let info = shard.tensor_info(name).map_err(|e| OjasError::Shape {
        op,
        detail: format!("missing tensor '{name}': {e}"),
    })?;
    let host = match info.dtype {
        StDtype::F32 => {
            let tensor =
                Tensor::from_le_reader(expected_shape, DType::F32, budget, |offset, chunk| {
                    shard
                        .read_into(name, offset, chunk)
                        .map_err(|e| OjasError::Backend {
                            id: backend.id(),
                            detail: format!("{op} '{name}': {e}"),
                        })
                })?;
            if !tensor.f32_slice()?.iter().all(|v| v.is_finite()) {
                return Err(OjasError::NonFinite { op });
            }
            tensor
        }
        StDtype::BF16 | StDtype::F16 => {
            let num_elems: u64 = expected_shape
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
                .ok_or_else(|| OjasError::OutOfRange {
                    op,
                    detail: format!("tensor '{name}' element count overflows u64"),
                })?;
            // Charge temporary host staging memory (raw half-width buffer + decoded Vec<f32>).
            let staging_bytes = num_elems
                .checked_mul(6)
                .ok_or_else(|| OjasError::OutOfRange {
                    op,
                    detail: format!("tensor '{name}' staging size overflows u64"),
                })?;
            let _staging = budget.try_reserve(staging_bytes)?;
            let (_shape, values) =
                shard
                    .read_f32_widened(name)
                    .map_err(|e| OjasError::Backend {
                        id: backend.id(),
                        detail: format!("{op} '{name}': {e}"),
                    })?;
            if !values.iter().all(|v| v.is_finite()) {
                return Err(OjasError::NonFinite { op });
            }
            let tensor = Tensor::from_f32(&values, expected_shape, budget)?;
            drop(values);
            drop(_staging);
            tensor
        }
        other => {
            return Err(OjasError::Unsupported {
                op,
                detail: format!(
                    "tensor '{name}': unsupported dtype {other:?} (expected F32, BF16, or F16)"
                ),
            });
        }
    };
    backend.upload(&host)
}
