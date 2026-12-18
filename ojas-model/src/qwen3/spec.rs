//! Validated Qwen 3 pure dense specification and fail-closed Hugging Face
//! `config.json` parser.

use ojas_core::OjasError;
use ojas_io::{parse_json_with, IoError, JsonLimits, JsonNumber, JsonValue};

use crate::spec::{MAX_LAYERS, MAX_SPEC_BYTES};

/// Allowlist of Hugging Face `config.json` keys accepted for Qwen 3 dense
/// checkpoints (`Qwen3ForCausalLM` / `Qwen3Model`). Any key outside this set
/// (including sparse MoE keys such as `num_experts`, `moe_intermediate_size`,
/// `decoder_sparse_step`, `num_experts_per_tok`) is refused fail-closed.
const QWEN3_ALLOWED_KEYS: &[&str] = &[
    // Mapped architectural keys
    "model_type",
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "max_position_embeddings",
    "rope_theta",
    "rms_norm_eps",
    "tie_word_embeddings",
    // Guarded architectural keys
    "architectures",
    "hidden_act",
    "attention_bias",
    "attn_output_gate",
    "mlp_bias",
    "attention_dropout",
    "rope_scaling",
    "rope_parameters",
    "use_sliding_window",
    "sliding_window",
    "max_window_layers",
    "layer_types",
    "mlp_only_layers",
    // Benign HF metadata keys
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "torch_dtype",
    "dtype",
    "transformers_version",
    "use_cache",
    "initializer_range",
    "pretraining_tp",
    "_name_or_path",
    "output_attentions",
    "output_hidden_states",
    "return_dict",
    "model_max_length",
    "num_labels",
    "id2label",
    "label2id",
];

/// Keys accepted inside `rope_parameters` when present.
const ROPE_PARAM_KEYS: &[&str] = &["rope_theta", "rope_type", "partial_rotary_factor"];

/// Shape and hyperparameters of a Qwen 3 pure dense text model
/// (`Qwen3ForCausalLM` / `Qwen3Model`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen3Spec {
    /// Vocabulary size (`vocab_size`).
    pub vocab: usize,
    /// Model hidden width (`hidden_size`).
    pub hidden: usize,
    /// SwiGLU MLP intermediate width (`intermediate_size`).
    pub intermediate: usize,
    /// Number of full-attention decoder layers (`num_hidden_layers`).
    pub num_layers: usize,
    /// Query attention heads (`num_attention_heads`), a multiple of `kv_heads`.
    pub q_heads: usize,
    /// Key/value attention heads (`num_key_value_heads`).
    pub kv_heads: usize,
    /// Per-head dimension (`head_dim`), even. Full RoPE covers all `head_dim` dims.
    pub head_dim: usize,
    /// RoPE base frequency (`rope_theta`).
    pub rope_theta: f64,
    /// RMSNorm epsilon (`rms_norm_eps`).
    pub eps: f32,
    /// Whether `lm_head.weight` is tied to `model.embed_tokens.weight`.
    /// `false` for Qwen 3 8B (separate `lm_head.weight`).
    pub tie_word_embeddings: bool,
    /// Maximum sequence length declared by the config (`max_position_embeddings`).
    pub max_positions: Option<usize>,
}

fn shape_err(detail: impl Into<String>) -> OjasError {
    OjasError::Shape {
        op: "Qwen3Spec::validate",
        detail: detail.into(),
    }
}

fn unsupported(detail: impl Into<String>) -> OjasError {
    OjasError::Unsupported {
        op: "Qwen3Spec::from_hf_config_json",
        detail: detail.into(),
    }
}

fn refuse_unknown_keys(obj: &JsonValue, allowed: &[&str], where_: &str) -> Result<(), OjasError> {
    if obj.as_object().is_err() {
        return Err(unsupported(format!("{where_} is not an object")));
    }
    obj.deny_unknown_keys_at(where_, allowed)
        .map_err(|e| unsupported(format!("{}; refusing rather than ignoring it", e.detail())))
}

impl Qwen3Spec {
    /// Canonical `Qwen/Qwen3-8B` dense specification: 36 layers, hidden 4096,
    /// intermediate 12288, 32 Q heads / 8 KV heads, `head_dim` 128, full RoPE
    /// (`rope_theta = 1e6`), vocab 151936, untied `lm_head`.
    pub const fn qwen3_8b() -> Self {
        Self {
            vocab: 151_936,
            hidden: 4096,
            intermediate: 12_288,
            num_layers: 36,
            q_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            rope_theta: 1_000_000.0,
            eps: 1e-6,
            tie_word_embeddings: false,
            max_positions: Some(40_960),
        }
    }

    /// Tiny Qwen 3 dense specification for fast unit, parity, and gradcheck tests.
    pub const fn tiny() -> Self {
        Self {
            vocab: 64,
            hidden: 32,
            intermediate: 64,
            num_layers: 2,
            q_heads: 4,
            kv_heads: 2,
            head_dim: 8,
            rope_theta: 1_000_000.0,
            eps: 1e-6,
            tie_word_embeddings: false,
            max_positions: Some(64),
        }
    }

    /// Validate dimensions and numeric parameters.
    pub fn validate(&self) -> Result<(), OjasError> {
        let counts = [
            ("vocab", self.vocab),
            ("hidden", self.hidden),
            ("intermediate", self.intermediate),
            ("num_layers", self.num_layers),
            ("q_heads", self.q_heads),
            ("kv_heads", self.kv_heads),
            ("head_dim", self.head_dim),
        ];
        if let Some((name, _)) = counts.iter().find(|(_, n)| *n == 0) {
            return Err(shape_err(format!("{name} is 0")));
        }
        if self.num_layers > MAX_LAYERS {
            return Err(shape_err(format!(
                "num_layers {} exceeds maximum supported {MAX_LAYERS}",
                self.num_layers
            )));
        }
        if !self.q_heads.is_multiple_of(self.kv_heads) {
            return Err(shape_err(format!(
                "q_heads {} is not a multiple of kv_heads {}",
                self.q_heads, self.kv_heads
            )));
        }
        if !self.head_dim.is_multiple_of(2) {
            return Err(shape_err(format!(
                "head_dim {} must be even",
                self.head_dim
            )));
        }
        if !(self.rope_theta.is_finite() && self.rope_theta > 1.0) {
            return Err(shape_err(format!(
                "rope_theta {} must be finite and above 1",
                self.rope_theta
            )));
        }
        if !(self.eps.is_finite() && self.eps > 0.0) {
            return Err(shape_err(format!(
                "eps {} must be finite and positive",
                self.eps
            )));
        }
        Ok(())
    }

    /// Parse and validate a Hugging Face `config.json` for a Qwen 3 pure dense
    /// checkpoint (`model_type == "qwen3"`).
    ///
    /// Refuses fail-closed on any unknown key (including sparse MoE keys such as
    /// `num_experts`, `moe_intermediate_size`, `decoder_sparse_step`), any
    /// non-`"qwen3"` `model_type`, gated attention (`attn_output_gate: true`),
    /// attention/MLP biases, non-SiLU activations, sliding window attention, or
    /// non-default `rope_scaling`.
    pub fn from_hf_config_json(text: &str) -> Result<Self, OjasError> {
        const OP: &str = "Qwen3Spec::from_hf_config_json";
        let limits = JsonLimits {
            max_input_bytes: MAX_SPEC_BYTES,
            ..JsonLimits::DEFAULT
        };
        let root = parse_json_with(text, &limits).map_err(|e| OjasError::Shape {
            op: OP,
            detail: e.detail().to_string(),
        })?;
        if root.as_object().is_err() {
            return Err(OjasError::Shape {
                op: OP,
                detail: "config.json root is not an object".into(),
            });
        }

        // Check model_type first so MoE / Qwen 3.5 / other families get a clear refusal.
        let model_type = root
            .get_str("model_type")
            .map_err(|e| unsupported(format!("missing or invalid model_type: {}", e.detail())))?;
        if model_type != "qwen3" {
            return Err(unsupported(format!(
                "unsupported model_type {model_type:?}; Qwen3Spec reads only \"qwen3\""
            )));
        }

        // Fail-closed allowlist check (rejects num_experts, moe_intermediate_size,
        // decoder_sparse_step, and any unrecognized key).
        refuse_unknown_keys(&root, QWEN3_ALLOWED_KEYS, "config")?;

        let io_shape = |e: IoError| OjasError::Shape {
            op: OP,
            detail: e.detail().to_string(),
        };

        // Guard architectures when present: must be Qwen3ForCausalLM or Qwen3Model.
        if let Some(archs) = root.field_opt("architectures").map_err(io_shape)? {
            if !matches!(archs, JsonValue::Null) {
                let arr = archs.as_array().map_err(io_shape)?;
                for entry in arr {
                    let name = entry.as_str().map_err(io_shape)?;
                    if name != "Qwen3ForCausalLM" && name != "Qwen3Model" {
                        return Err(unsupported(format!(
                            "unsupported architecture {name:?}; expected \"Qwen3ForCausalLM\" or \"Qwen3Model\""
                        )));
                    }
                }
            }
        }

        let count = |key: &str| -> Result<usize, OjasError> {
            let n = root.get_u64(key).map_err(io_shape)?;
            usize::try_from(n).map_err(|_| OjasError::OutOfRange {
                op: OP,
                detail: format!("{key} {n} exceeds usize"),
            })
        };
        let opt_bool = |key: &str| -> Result<Option<bool>, OjasError> {
            match root.field_opt(key).map_err(io_shape)? {
                None | Some(JsonValue::Null) => Ok(None),
                Some(_) => Ok(Some(root.get_bool(key).map_err(io_shape)?)),
            }
        };

        // Guard activation, biases, gating, dropout, sliding window, and layer_types.
        if let Some(val) = root.field_opt("hidden_act").map_err(io_shape)? {
            if !matches!(val, JsonValue::Null) {
                let act = root.get_str("hidden_act").map_err(io_shape)?;
                if act != "silu" {
                    return Err(unsupported(format!(
                        "unsupported hidden_act {act:?}; only \"silu\" is supported"
                    )));
                }
            }
        }
        if opt_bool("attention_bias")? == Some(true) {
            return Err(unsupported(
                "attention_bias=true is not supported for qwen3",
            ));
        }
        if opt_bool("attn_output_gate")? == Some(true) {
            return Err(unsupported(
                "attn_output_gate=true is not supported for qwen3 dense",
            ));
        }
        if opt_bool("mlp_bias")? == Some(true) {
            return Err(unsupported("mlp_bias=true is not supported for qwen3"));
        }
        if let Some(val) = root.field_opt("attention_dropout").map_err(io_shape)? {
            match val {
                JsonValue::Null => {}
                JsonValue::Number(JsonNumber::U64(0)) | JsonValue::Number(JsonNumber::I64(0)) => {}
                JsonValue::Number(JsonNumber::F64(x)) if *x == 0.0 => {}
                _ => {
                    return Err(unsupported(
                        "non-zero attention_dropout is not supported for qwen3",
                    ));
                }
            }
        }
        if opt_bool("use_sliding_window")? == Some(true) {
            return Err(unsupported(
                "use_sliding_window=true is not supported for qwen3 dense",
            ));
        }
        if let Some(sw) = root.field_opt("sliding_window").map_err(io_shape)? {
            if !matches!(sw, JsonValue::Null) {
                return Err(unsupported(
                    "non-null sliding_window is not supported for qwen3 dense",
                ));
            }
        }
        if let Some(mlp_only) = root.field_opt("mlp_only_layers").map_err(io_shape)? {
            match mlp_only {
                JsonValue::Null => {}
                JsonValue::Array(a) if a.is_empty() => {}
                _ => {
                    return Err(unsupported(
                        "non-empty mlp_only_layers is not supported for qwen3 dense",
                    ));
                }
            }
        }

        let num_layers = count("num_hidden_layers")?;
        if let Some(lt) = root.field_opt("layer_types").map_err(io_shape)? {
            if !matches!(lt, JsonValue::Null) {
                let arr = lt.as_array().map_err(io_shape)?;
                if arr.len() != num_layers {
                    return Err(OjasError::Shape {
                        op: OP,
                        detail: format!(
                            "layer_types has {} entries for num_hidden_layers {num_layers}",
                            arr.len()
                        ),
                    });
                }
                for (i, entry) in arr.iter().enumerate() {
                    let kind = entry.as_str().map_err(io_shape)?;
                    if kind != "full_attention" {
                        return Err(unsupported(format!(
                            "layer_types[{i}] is {kind:?}; qwen3 dense supports only \"full_attention\""
                        )));
                    }
                }
            }
        }

        // Guard rope_scaling.
        if let Some(rs) = root.field_opt("rope_scaling").map_err(io_shape)? {
            match rs {
                JsonValue::Null => {}
                JsonValue::Object(_) => {
                    let kind = rs
                        .field_opt("rope_type")
                        .ok()
                        .flatten()
                        .or_else(|| rs.field_opt("type").ok().flatten())
                        .and_then(|v| v.as_str().ok());
                    if kind != Some("default") {
                        return Err(unsupported(format!("unsupported rope_scaling: {kind:?}")));
                    }
                }
                _ => return Err(unsupported("unsupported rope_scaling value")),
            }
        }

        let vocab = count("vocab_size")?;
        let hidden = count("hidden_size")?;
        let intermediate = count("intermediate_size")?;
        let q_heads = count("num_attention_heads")?;
        let kv_heads = match root.field_opt("num_key_value_heads").map_err(io_shape)? {
            None | Some(JsonValue::Null) => q_heads,
            Some(_) => count("num_key_value_heads")?,
        };
        let head_dim = match root.field_opt("head_dim").map_err(io_shape)? {
            None | Some(JsonValue::Null) => {
                if q_heads == 0 || !hidden.is_multiple_of(q_heads) {
                    return Err(OjasError::Shape {
                        op: OP,
                        detail: format!(
                            "hidden_size {hidden} is not divisible by num_attention_heads {q_heads}"
                        ),
                    });
                }
                hidden / q_heads
            }
            Some(_) => count("head_dim")?,
        };

        // Read rope_theta from top-level or rope_parameters (refusing partial_rotary_factor != 1.0).
        let rope_theta = if let Some(rp) = root.field_opt("rope_parameters").map_err(io_shape)? {
            if matches!(rp, JsonValue::Null) {
                root.get_f64("rope_theta").map_err(io_shape)?
            } else {
                refuse_unknown_keys(rp, ROPE_PARAM_KEYS, "config.rope_parameters")?;
                if let Some(rt) = rp.field_opt("rope_type").map_err(io_shape)? {
                    if !matches!(rt, JsonValue::Null) && rt.as_str().map_err(io_shape)? != "default"
                    {
                        return Err(unsupported("rope_parameters.rope_type must be \"default\""));
                    }
                }
                if let Some(prf) = rp.field_opt("partial_rotary_factor").map_err(io_shape)? {
                    if !matches!(prf, JsonValue::Null) {
                        let f = prf.as_f64().map_err(io_shape)?;
                        if (f - 1.0).abs() > 0.0 {
                            return Err(unsupported(format!(
                                "partial_rotary_factor {f} is not supported for qwen3 dense (requires full RoPE = 1.0)"
                            )));
                        }
                    }
                }
                if rp.field_opt("rope_theta").map_err(io_shape)?.is_some() {
                    rp.get_f64("rope_theta").map_err(io_shape)?
                } else {
                    root.get_f64("rope_theta").map_err(io_shape)?
                }
            }
        } else {
            root.get_f64("rope_theta").map_err(io_shape)?
        };

        let eps_f64 = root.get_f64("rms_norm_eps").map_err(io_shape)?;
        let eps = eps_f64 as f32;
        if !(eps_f64.is_finite() && eps_f64 > 0.0 && eps.is_finite() && eps > 0.0) {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("rms_norm_eps {eps_f64} must be finite and positive in f32"),
            });
        }
        let tie_word_embeddings = opt_bool("tie_word_embeddings")?.unwrap_or(false);
        let max_positions = match root
            .field_opt("max_position_embeddings")
            .map_err(io_shape)?
        {
            None | Some(JsonValue::Null) => None,
            Some(_) => Some(count("max_position_embeddings")?),
        };

        let spec = Self {
            vocab,
            hidden,
            intermediate,
            num_layers,
            q_heads,
            kv_heads,
            head_dim,
            rope_theta,
            eps,
            tie_word_embeddings,
            max_positions,
        };
        spec.validate()?;
        Ok(spec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const QWEN3_8B_CONFIG: &str = r#"{
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": false,
        "attention_dropout": 0.0,
        "bos_token_id": 151643,
        "eos_token_id": 151645,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 4096,
        "initializer_range": 0.02,
        "intermediate_size": 12288,
        "max_position_embeddings": 40960,
        "max_window_layers": 36,
        "model_type": "qwen3",
        "num_attention_heads": 32,
        "num_hidden_layers": 36,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-06,
        "rope_scaling": null,
        "rope_theta": 1000000,
        "sliding_window": null,
        "tie_word_embeddings": false,
        "torch_dtype": "bfloat16",
        "transformers_version": "4.51.0",
        "use_cache": true,
        "use_sliding_window": false,
        "vocab_size": 151936
    }"#;

    #[test]
    fn qwen3_8b_config_parses_to_preset() {
        let spec = Qwen3Spec::from_hf_config_json(QWEN3_8B_CONFIG).unwrap();
        assert_eq!(spec, Qwen3Spec::qwen3_8b());
    }

    #[test]
    fn qwen3_refuses_moe_and_unknown_keys() {
        for (key, value) in [
            ("num_experts", "128"),
            ("moe_intermediate_size", "768"),
            ("decoder_sparse_step", "1"),
            ("num_experts_per_tok", "8"),
            ("unknown_future_knob", "true"),
        ] {
            let mutated = QWEN3_8B_CONFIG.replacen('{', &format!("{{\"{key}\": {value},"), 1);
            let err = Qwen3Spec::from_hf_config_json(&mutated)
                .expect_err(&format!("{key} must be refused"));
            assert!(
                matches!(err, OjasError::Unsupported { .. }),
                "expected Unsupported for {key}, got {err:?}"
            );
            assert!(
                err.to_string().contains(key),
                "error should name {key}, got {err}"
            );
        }
    }

    #[test]
    fn qwen3_refuses_moe_model_type_and_gated_attention() {
        let moe = QWEN3_8B_CONFIG.replace("\"qwen3\"", "\"qwen3_moe\"");
        assert!(matches!(
            Qwen3Spec::from_hf_config_json(&moe),
            Err(OjasError::Unsupported { .. })
        ));
        let gated = QWEN3_8B_CONFIG.replacen('{', "{\"attn_output_gate\": true,", 1);
        assert!(matches!(
            Qwen3Spec::from_hf_config_json(&gated),
            Err(OjasError::Unsupported { .. })
        ));
    }
}
