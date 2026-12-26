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

use ojas_core::{f32_to_bf16, Backend, Budget, DType, OjasError, RopeScaling, Tensor};
use ojas_io::{
    parse_json_with, read_regular_text, CheckpointView, JsonLimits, JsonValue, StDtype,
    TensorSource,
};

use crate::layers::{Embedding, Linear, RmsNorm};
use crate::param::ParamStore;
use crate::transformer::{
    DenseArchitecture, DenseCausalLm, DenseCausalLmConfig, GroupedQueryAttention, RotaryEmbedding,
    SwiGluMlp, TransformerBlock,
};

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
        Self::from_hf_dir_with_dtype(dir, backend, budget, DType::F32)
    }

    /// Load a [`DenseCausalLm`] and its [`ParamStore`] from a Hugging Face
    /// model directory, storing 2D linear/embedding/head weights in
    /// `weight_dtype` (`DType::F32` or `DType::Bf16`) while keeping 1D norms
    /// and biases in `DType::F32`.
    pub fn from_hf_dir_with_dtype<B: Backend>(
        dir: &Path,
        backend: &B,
        budget: &Budget,
        weight_dtype: DType,
    ) -> Result<(Self, ParamStore), OjasError> {
        let config = DenseCausalLmConfig::from_hf_config_file(&dir.join("config.json"))?;
        Self::from_hf_path_with_dtype(config, dir, backend, budget, weight_dtype)
    }

    /// Load a [`DenseCausalLm`] and its [`ParamStore`] directly from a verified
    /// Hugging Face `config` and SafeTensors `path` (file, index, or directory),
    /// storing 2D weights in `weight_dtype` (`DType::F32` or `DType::Bf16`) and
    /// 1D norms/biases in `DType::F32`.
    ///
    /// Unlike calling [`Self::new`] followed by [`Self::load_hf_weights`], this
    /// streams each tensor directly from disk into `backend` (charging temporary
    /// host buffers to `host_budget`) without first allocating throwaway FP32
    /// base weights.
    pub fn from_hf_path_with_dtype<B: Backend>(
        config: DenseCausalLmConfig,
        path: &Path,
        backend: &B,
        host_budget: &Budget,
        weight_dtype: DType,
    ) -> Result<(Self, ParamStore), OjasError> {
        const OP: &str = "DenseCausalLm::from_hf_path_with_dtype";
        config.validate()?;
        validate_target_weight_dtype(OP, weight_dtype)?;
        let view = CheckpointView::open(path).map_err(|e| OjasError::Io {
            op: OP,
            detail: format!("{}: {e}", path.display()),
        })?;

        let expected = expected_param_specs(&config);
        validate_checkpoint_manifest(OP, path, &view, &expected, config.tie_word_embeddings)?;

        let rope = RotaryEmbedding::new_with_scaling(
            config.head_dim,
            config.max_position_embeddings,
            config.rope_theta,
            config.rope_scaling,
            host_budget,
        )?;
        let mut store = ParamStore::new();
        let mut load = |name: &str,
                        shape: &[usize]|
         -> Result<crate::param::Parameter, OjasError> {
            let target_dtype = if shape.len() == 2 {
                weight_dtype
            } else {
                DType::F32
            };
            let tensor =
                read_checkpoint_tensor(backend, &view, name, shape, host_budget, target_dtype, OP)?;
            store.register(name.to_owned(), tensor)
        };

        let embed_w = load(
            "model.embed_tokens.weight",
            &[config.vocab_size, config.hidden_size],
        )?;
        let embed_tokens = Embedding { weight: embed_w };

        let q_dim = config.num_attention_heads * config.head_dim;
        let kv_dim = config.num_key_value_heads * config.head_dim;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let prefix = format!("model.layers.{i}");
            let input_layernorm = RmsNorm {
                weight: load(
                    &format!("{prefix}.input_layernorm.weight"),
                    &[config.hidden_size],
                )?,
                eps: config.rms_norm_eps,
            };
            let attn = format!("{prefix}.self_attn");
            let q_proj = load_linear(
                &mut load,
                &format!("{attn}.q_proj"),
                config.hidden_size,
                q_dim,
                config.attention_bias,
            )?;
            let k_proj = load_linear(
                &mut load,
                &format!("{attn}.k_proj"),
                config.hidden_size,
                kv_dim,
                config.attention_bias,
            )?;
            let v_proj = load_linear(
                &mut load,
                &format!("{attn}.v_proj"),
                config.hidden_size,
                kv_dim,
                config.attention_bias,
            )?;
            let o_proj = load_linear(
                &mut load,
                &format!("{attn}.o_proj"),
                q_dim,
                config.hidden_size,
                config.attention_output_bias,
            )?;
            let (q_norm, k_norm) = if config.qk_norm {
                (
                    Some(RmsNorm {
                        weight: load(&format!("{attn}.q_norm.weight"), &[config.head_dim])?,
                        eps: config.rms_norm_eps,
                    }),
                    Some(RmsNorm {
                        weight: load(&format!("{attn}.k_norm.weight"), &[config.head_dim])?,
                        eps: config.rms_norm_eps,
                    }),
                )
            } else {
                (None, None)
            };
            let self_attn = GroupedQueryAttention::from_parts(
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm,
                k_norm,
                rope.clone(),
                config.sliding_window,
                config.hidden_size,
                config.num_attention_heads,
                config.num_key_value_heads,
                config.head_dim,
            );
            let post_attention_layernorm = RmsNorm {
                weight: load(
                    &format!("{prefix}.post_attention_layernorm.weight"),
                    &[config.hidden_size],
                )?,
                eps: config.rms_norm_eps,
            };
            let mlp_p = format!("{prefix}.mlp");
            let mlp = SwiGluMlp {
                gate_proj: load_linear(
                    &mut load,
                    &format!("{mlp_p}.gate_proj"),
                    config.hidden_size,
                    config.intermediate_size,
                    config.mlp_bias,
                )?,
                up_proj: load_linear(
                    &mut load,
                    &format!("{mlp_p}.up_proj"),
                    config.hidden_size,
                    config.intermediate_size,
                    config.mlp_bias,
                )?,
                down_proj: load_linear(
                    &mut load,
                    &format!("{mlp_p}.down_proj"),
                    config.intermediate_size,
                    config.hidden_size,
                    config.mlp_bias,
                )?,
            };
            layers.push(TransformerBlock {
                input_layernorm,
                self_attn,
                post_attention_layernorm,
                mlp,
            });
        }
        let norm = RmsNorm {
            weight: load("model.norm.weight", &[config.hidden_size])?,
            eps: config.rms_norm_eps,
        };
        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(load_linear(
                &mut load,
                "lm_head",
                config.hidden_size,
                config.vocab_size,
                false,
            )?)
        };
        Ok((
            DenseCausalLm::from_parts(config, embed_tokens, layers, norm, lm_head),
            store,
        ))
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
        self.load_hf_weights_with_dtype(store, path, backend, budget, DType::F32)
    }

    /// Validate and load Hugging Face SafeTensors weights into `store`
    /// all-or-nothing, storing 2D linear/embedding/head weights in
    /// `weight_dtype` (`DType::F32` or `DType::Bf16`) and keeping 1D norms
    /// and biases in `DType::F32`.
    pub fn load_hf_weights_with_dtype<B: Backend>(
        &self,
        store: &ParamStore,
        path: &Path,
        backend: &B,
        budget: &Budget,
        weight_dtype: DType,
    ) -> Result<(), OjasError> {
        const OP: &str = "DenseCausalLm::load_hf_weights";
        validate_target_weight_dtype(OP, weight_dtype)?;
        let view = CheckpointView::open(path).map_err(|e| OjasError::Io {
            op: OP,
            detail: format!("{}: {e}", path.display()),
        })?;

        // 1. Pre-flight fail-closed validation of all tensor names, shapes, and dtypes.
        let params = store.all();
        let expected: Vec<(String, Vec<usize>)> =
            params.iter().map(|p| (p.name(), p.shape())).collect();
        validate_checkpoint_manifest(
            OP,
            path,
            &view,
            &expected,
            self.config().tie_word_embeddings,
        )?;

        // 2. Stage all finite, device-resident tensors before mutating `store`.
        let mut staged: Vec<(usize, Tensor)> = Vec::with_capacity(params.len());
        for (i, p) in params.iter().enumerate() {
            let name = p.name();
            let expected_shape = p.shape();
            let target_dtype = if expected_shape.len() == 2 {
                weight_dtype
            } else {
                DType::F32
            };
            let tensor = read_checkpoint_tensor(
                backend,
                &view,
                &name,
                &expected_shape,
                budget,
                target_dtype,
                OP,
            )?;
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

fn validate_target_weight_dtype(op: &'static str, dtype: DType) -> Result<(), OjasError> {
    match dtype {
        DType::F32 | DType::Bf16 => Ok(()),
        other => Err(OjasError::Unsupported {
            op,
            detail: format!(
                "unsupported target weight storage dtype {other:?} (expected F32 or Bf16)"
            ),
        }),
    }
}

fn load_linear(
    load: &mut impl FnMut(&str, &[usize]) -> Result<crate::param::Parameter, OjasError>,
    prefix: &str,
    in_features: usize,
    out_features: usize,
    use_bias: bool,
) -> Result<Linear, OjasError> {
    let weight = load(&format!("{prefix}.weight"), &[out_features, in_features])?;
    let bias = if use_bias {
        Some(load(&format!("{prefix}.bias"), &[out_features])?)
    } else {
        None
    };
    Ok(Linear::from_params(weight, bias))
}

fn expected_param_specs(config: &DenseCausalLmConfig) -> Vec<(String, Vec<usize>)> {
    let mut specs = Vec::new();
    specs.push((
        "model.embed_tokens.weight".to_owned(),
        vec![config.vocab_size, config.hidden_size],
    ));
    let q_dim = config.num_attention_heads * config.head_dim;
    let kv_dim = config.num_key_value_heads * config.head_dim;
    for i in 0..config.num_hidden_layers {
        let p = format!("model.layers.{i}");
        specs.push((
            format!("{p}.input_layernorm.weight"),
            vec![config.hidden_size],
        ));
        let a = format!("{p}.self_attn");
        for (proj, out_d, in_d, bias) in [
            ("q_proj", q_dim, config.hidden_size, config.attention_bias),
            ("k_proj", kv_dim, config.hidden_size, config.attention_bias),
            ("v_proj", kv_dim, config.hidden_size, config.attention_bias),
            (
                "o_proj",
                config.hidden_size,
                q_dim,
                config.attention_output_bias,
            ),
        ] {
            specs.push((format!("{a}.{proj}.weight"), vec![out_d, in_d]));
            if bias {
                specs.push((format!("{a}.{proj}.bias"), vec![out_d]));
            }
        }
        if config.qk_norm {
            specs.push((format!("{a}.q_norm.weight"), vec![config.head_dim]));
            specs.push((format!("{a}.k_norm.weight"), vec![config.head_dim]));
        }
        specs.push((
            format!("{p}.post_attention_layernorm.weight"),
            vec![config.hidden_size],
        ));
        let m = format!("{p}.mlp");
        for (proj, out_d, in_d) in [
            ("gate_proj", config.intermediate_size, config.hidden_size),
            ("up_proj", config.intermediate_size, config.hidden_size),
            ("down_proj", config.hidden_size, config.intermediate_size),
        ] {
            specs.push((format!("{m}.{proj}.weight"), vec![out_d, in_d]));
            if config.mlp_bias {
                specs.push((format!("{m}.{proj}.bias"), vec![out_d]));
            }
        }
    }
    specs.push(("model.norm.weight".to_owned(), vec![config.hidden_size]));
    if !config.tie_word_embeddings {
        specs.push((
            "lm_head.weight".to_owned(),
            vec![config.vocab_size, config.hidden_size],
        ));
    }
    specs
}

fn validate_checkpoint_manifest(
    op: &'static str,
    path: &Path,
    view: &CheckpointView,
    expected: &[(String, Vec<usize>)],
    tie_word_embeddings: bool,
) -> Result<(), OjasError> {
    let mut expected_names = BTreeSet::new();
    let mut emb_shape: Option<Vec<u64>> = None;
    for (name, expected_shape) in expected {
        let expected_u64: Vec<u64> = expected_shape.iter().map(|&d| d as u64).collect();
        let info = view.tensor_info(name).ok_or_else(|| OjasError::Shape {
            op,
            detail: format!("missing tensor '{name}' in {}", path.display()),
        })?;
        if info.shape != expected_u64 {
            return Err(OjasError::Shape {
                op,
                detail: format!(
                    "tensor '{name}': expected shape {expected_shape:?}, got {:?}",
                    info.shape
                ),
            });
        }
        validate_hf_dtype(op, name, info.dtype)?;
        if name == "model.embed_tokens.weight" {
            emb_shape = Some(expected_u64);
        }
        expected_names.insert(name.as_str());
    }

    for found_name in view.names() {
        if expected_names.contains(found_name) {
            continue;
        }
        if tie_word_embeddings && found_name == "lm_head.weight" {
            if let (Some(info), Some(emb_s)) = (view.tensor_info(found_name), emb_shape.as_ref()) {
                if info.shape != *emb_s {
                    return Err(OjasError::Shape {
                        op,
                        detail: format!(
                            "tied tensor 'lm_head.weight' shape {:?} does not match embed_tokens {emb_s:?}",
                            info.shape
                        ),
                    });
                }
                validate_hf_dtype(op, found_name, info.dtype)?;
                continue;
            }
        }
        return Err(OjasError::Shape {
            op,
            detail: format!("unexpected tensor '{found_name}' in {}", path.display()),
        });
    }
    Ok(())
}

#[inline]
fn bf16_is_finite(bits: u16) -> bool {
    (bits & 0x7F80) != 0x7F80
}

fn read_checkpoint_tensor<B: Backend>(
    backend: &B,
    view: &CheckpointView,
    name: &str,
    expected_shape: &[usize],
    budget: &Budget,
    target_dtype: DType,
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
    let host = match (info.dtype, target_dtype) {
        // Fast path: stream BF16 directly from SafeTensors into a DType::Bf16 tensor without FP32 widening.
        (StDtype::BF16, DType::Bf16) => {
            let tensor =
                Tensor::from_le_reader(expected_shape, DType::Bf16, budget, |offset, chunk| {
                    shard
                        .read_into(name, offset, chunk)
                        .map_err(|e| OjasError::Io {
                            op,
                            detail: format!("'{name}': {e}"),
                        })
                })?;
            if !tensor.bf16_slice()?.iter().copied().all(bf16_is_finite) {
                return Err(OjasError::NonFinite { op });
            }
            tensor
        }
        (StDtype::F32, DType::F32) => {
            let tensor =
                Tensor::from_le_reader(expected_shape, DType::F32, budget, |offset, chunk| {
                    shard
                        .read_into(name, offset, chunk)
                        .map_err(|e| OjasError::Io {
                            op,
                            detail: format!("'{name}': {e}"),
                        })
                })?;
            if !tensor.f32_slice()?.iter().all(|v| v.is_finite()) {
                return Err(OjasError::NonFinite { op });
            }
            tensor
        }
        (StDtype::F32, DType::Bf16) => {
            let f32_tensor =
                Tensor::from_le_reader(expected_shape, DType::F32, budget, |offset, chunk| {
                    shard
                        .read_into(name, offset, chunk)
                        .map_err(|e| OjasError::Io {
                            op,
                            detail: format!("'{name}': {e}"),
                        })
                })?;
            let slice = f32_tensor.f32_slice()?;
            if !slice.iter().all(|v| v.is_finite()) {
                return Err(OjasError::NonFinite { op });
            }
            // The rounded copy is host scratch: charge it before it exists.
            let bits_bytes = u64::try_from(slice.len())
                .ok()
                .and_then(|n| n.checked_mul(2))
                .ok_or_else(|| OjasError::OutOfRange {
                    op,
                    detail: format!("tensor '{name}' bf16 staging size overflows u64"),
                })?;
            let staging = budget.try_reserve(bits_bytes)?;
            let bits: Vec<u16> = slice.iter().map(|&v| f32_to_bf16(v)).collect();
            drop(f32_tensor);
            // A finite f32 above bf16's largest finite value rounds to inf:
            // refuse it rather than store a non-finite weight.
            if !bits.iter().copied().all(bf16_is_finite) {
                return Err(OjasError::NonFinite { op });
            }
            let tensor = Tensor::from_bf16_bits(&bits, expected_shape, budget)?;
            drop(bits);
            drop(staging);
            tensor
        }
        (StDtype::BF16 | StDtype::F16, DType::F32) => {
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
            let (_shape, values) = shard.read_f32_widened(name).map_err(|e| OjasError::Io {
                op,
                detail: format!("'{name}': {e}"),
            })?;
            if !values.iter().all(|v| v.is_finite()) {
                return Err(OjasError::NonFinite { op });
            }
            let tensor = Tensor::from_f32(&values, expected_shape, budget)?;
            drop(values);
            drop(_staging);
            tensor
        }
        (StDtype::F16, DType::Bf16) => {
            let num_elems: u64 = expected_shape
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
                .ok_or_else(|| OjasError::OutOfRange {
                    op,
                    detail: format!("tensor '{name}' element count overflows u64"),
                })?;
            let staging_bytes = num_elems
                .checked_mul(6)
                .ok_or_else(|| OjasError::OutOfRange {
                    op,
                    detail: format!("tensor '{name}' staging size overflows u64"),
                })?;
            let _staging = budget.try_reserve(staging_bytes)?;
            let (_shape, values) = shard.read_f32_widened(name).map_err(|e| OjasError::Io {
                op,
                detail: format!("'{name}': {e}"),
            })?;
            if !values.iter().all(|v| v.is_finite()) {
                return Err(OjasError::NonFinite { op });
            }
            let bits: Vec<u16> = values.iter().map(|&v| f32_to_bf16(v)).collect();
            drop(values);
            let tensor = Tensor::from_bf16_bits(&bits, expected_shape, budget)?;
            drop(bits);
            drop(_staging);
            tensor
        }
        (other, _) => {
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
