//! The unified Qwen 3 / Qwen 3.5 decoder specification and canonical
//! fail-closed Hugging Face `config.json` IR.
//!
//! Both pure dense Qwen 3 (`"qwen3"`) and hybrid Qwen 3.5 (`"qwen3_5"` /
//! `"qwen3_5_text"`) are represented by [`Qwen35Spec`] (aliased as
//! [`QwenDecoderSpec`]) using explicit capability flags:
//!
//! - `layers`: per-layer mixer (`Attention` or `GatedDeltaNet`);
//! - `attn_output_gate`: whether `q_proj` emits an interleaved output gate;
//! - `tie_word_embeddings`: whether `lm_head` is tied to `embed_tokens`;
//! - `zero_centered_rmsnorm`: `true` for Qwen 3.5 (`1 + w`), `false` for
//!   Qwen 3 dense (plain `w`).
//!
//! [`parse_hf_qwen_config`] is the single fail-closed Hugging Face config
//! parser shared by `ojas-model::qwen35::pinned_2b` and `ojas-qwen35`:
//! every key outside the allowlist (including sparse MoE keys such as
//! `num_experts`, `moe_intermediate_size`, `decoder_sparse_step`, and
//! `num_experts_per_tok`) is refused by name before any weight is opened.

use ojas_core::OjasError;
use ojas_io::{parse_json_with, JsonLimits, JsonNumber, JsonValue};

/// Which mixer a layer runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen35Mixer {
    /// The gated delta net (`"linear_attention"`).
    GatedDeltaNet,
    /// Softmax attention (`"full_attention"`), gated when
    /// [`Qwen35Spec::attn_output_gate`] is `true`.
    Attention,
}

/// Alias for [`Qwen35Mixer`] in generalized decoder contexts.
pub type QwenMixer = Qwen35Mixer;

/// The decoder's shape and capabilities. Every active count is positive;
/// GDN dimensions are required only when at least one layer is
/// [`Qwen35Mixer::GatedDeltaNet`]. See [`Qwen35Spec::validate`].
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen35Spec {
    /// Vocab (`vocab`).
    pub vocab: usize,
    /// Hidden (`hidden`).
    pub hidden: usize,
    /// Intermediate (`intermediate`).
    pub intermediate: usize,
    /// Layers (`layers`).
    pub layers: Vec<Qwen35Mixer>,
    /// Attention query heads, a multiple of `kv_heads`.
    pub q_heads: usize,
    /// Kv heads (`kv_heads`).
    pub kv_heads: usize,
    /// Head dim (`head_dim`).
    pub head_dim: usize,
    /// The leading `rotary_dim` of each attention head turn: `head_dim *
    /// partial_rotary_factor`, even.
    pub rotary_dim: usize,
    /// Rope theta (`rope_theta`).
    pub rope_theta: f64,
    /// Gated delta net heads. The delta rule has no head grouping, so key
    /// and value heads are one count. Zero when there are no GDN layers.
    pub gdn_heads: usize,
    /// Gdn key dim (`gdn_key_dim`). Zero when there are no GDN layers.
    pub gdn_key_dim: usize,
    /// Gdn value dim (`gdn_value_dim`). Zero when there are no GDN layers.
    pub gdn_value_dim: usize,
    /// Taps of the depthwise causal conv in front of the delta rule.
    /// Zero when there are no GDN layers.
    pub conv_width: usize,
    /// Eps (`eps`).
    pub eps: f32,
    /// Longest sequence the model's config declares, when it declares one. A
    /// sequence longer than this is refused by the provider before any work;
    /// `None` leaves the length bounded only by the tables' width.
    pub max_positions: Option<usize>,
    /// Token ids a text-only run must never see (a vision config's
    /// `image_token_id` and kin). The provider refuses a sequence holding one
    /// before any gather, loss or tape write.
    pub reserved_token_ids: Vec<u32>,
    /// Whether attention layers use an interleaved output gate in `q_proj`
    /// (`true` for Qwen 3.5 hybrid, `false` for Qwen 3 dense).
    pub attn_output_gate: bool,
    /// Whether the LM head is tied to `embed_tokens.weight` (`true` for
    /// Qwen 3.5 2B, `false` for untied Qwen 3 8B).
    pub tie_word_embeddings: bool,
    /// Whether RMSNorm weights are zero-centered (`1 + w`, Qwen 3.5) or
    /// standard (`w`, Qwen 3 dense).
    pub zero_centered_rmsnorm: bool,
}

/// Alias for [`Qwen35Spec`] in generalized decoder contexts.
pub type QwenDecoderSpec = Qwen35Spec;

fn refuse(detail: String) -> OjasError {
    OjasError::Shape {
        op: "Qwen35Spec::validate",
        detail,
    }
}

impl Qwen35Spec {
    /// True if at least one layer uses [`Qwen35Mixer::GatedDeltaNet`].
    pub fn has_gdn(&self) -> bool {
        self.layers.contains(&Qwen35Mixer::GatedDeltaNet)
    }

    /// True if every layer is [`Qwen35Mixer::Attention`] and no attention
    /// output gate is used.
    pub fn is_pure_dense(&self) -> bool {
        !self.has_gdn() && !self.attn_output_gate
    }

    /// Refuse a zero active count, query heads that are not a multiple of the
    /// KV heads, a rotary width that is odd or wider than a head, a theta that
    /// is not finite and above 1, and an eps that is not finite and positive.
    pub fn validate(&self) -> Result<(), OjasError> {
        let base_counts = [
            ("vocab", self.vocab),
            ("hidden", self.hidden),
            ("intermediate", self.intermediate),
            ("layers", self.layers.len()),
            ("q_heads", self.q_heads),
            ("kv_heads", self.kv_heads),
            ("head_dim", self.head_dim),
            ("rotary_dim", self.rotary_dim),
        ];
        if let Some((name, _)) = base_counts.iter().find(|(_, n)| *n == 0) {
            return Err(refuse(format!("{name} is 0")));
        }
        if self.has_gdn() {
            let gdn_counts = [
                ("gdn_heads", self.gdn_heads),
                ("gdn_key_dim", self.gdn_key_dim),
                ("gdn_value_dim", self.gdn_value_dim),
                ("conv_width", self.conv_width),
            ];
            if let Some((name, _)) = gdn_counts.iter().find(|(_, n)| *n == 0) {
                return Err(refuse(format!("{name} is 0")));
            }
        }
        if !self.q_heads.is_multiple_of(self.kv_heads) {
            return Err(refuse(format!(
                "q_heads {} is not a multiple of kv_heads {}",
                self.q_heads, self.kv_heads
            )));
        }
        if !self.rotary_dim.is_multiple_of(2) || self.rotary_dim > self.head_dim {
            return Err(refuse(format!(
                "rotary_dim {} must be even and at most head_dim {}",
                self.rotary_dim, self.head_dim
            )));
        }
        if !(self.rope_theta.is_finite() && self.rope_theta > 1.0) {
            return Err(refuse(format!(
                "rope_theta {} must be finite and above 1",
                self.rope_theta
            )));
        }
        if !(self.eps.is_finite() && self.eps > 0.0) {
            return Err(refuse(format!(
                "eps {} must be finite and positive",
                self.eps
            )));
        }
        Ok(())
    }

    /// Channels of `in_proj_qkv` and its conv: `[q | k | v]`.
    pub fn gdn_qkv_channels(&self) -> [usize; 3] {
        let k = self.gdn_heads * self.gdn_key_dim;
        [k, k, self.gdn_heads * self.gdn_value_dim]
    }
}

// ---------------------------------------------------------------------------
// Canonical fail-closed Hugging Face config IR and allowlist
// ---------------------------------------------------------------------------

/// `text_config` / flat config keys read by the unified Qwen 3 / 3.5 parser.
pub const QWEN_TEXT_READ: &[&str] = &[
    "attention_bias",
    "attention_dropout",
    "attn_output_gate",
    "full_attention_interval",
    "head_dim",
    "hidden_act",
    "hidden_size",
    "intermediate_size",
    "layer_types",
    "linear_conv_kernel_dim",
    "linear_key_head_dim",
    "linear_num_key_heads",
    "linear_num_value_heads",
    "linear_value_head_dim",
    "mamba_ssm_dtype",
    "max_position_embeddings",
    "max_window_layers",
    "mlp_only_layers",
    "model_type",
    "num_attention_heads",
    "num_hidden_layers",
    "num_key_value_heads",
    "partial_rotary_factor",
    "rms_norm_eps",
    "rope_parameters",
    "rope_scaling",
    "rope_theta",
    "rope_type",
    "sliding_window",
    "tie_word_embeddings",
    "use_sliding_window",
    "vocab_size",
];

/// `text_config` / flat config keys that do not change the text tower's step.
pub const QWEN_TEXT_INERT: &[(&str, &str)] = &[
    ("architectures", "class names; the tower is the same"),
    ("bos_token_id", "tokenizer metadata"),
    ("eos_token_id", "tokenizer metadata"),
    ("pad_token_id", "tokenizer metadata"),
    (
        "dtype",
        "checkpoint storage dtype; every weight is widened to f32",
    ),
    (
        "torch_dtype",
        "checkpoint storage dtype; every weight is widened to f32",
    ),
    (
        "initializer_range",
        "initialisation only; every weight comes from the checkpoint",
    ),
    ("use_cache", "the inference KV cache"),
    ("transformers_version", "provenance"),
    (
        "mtp_num_hidden_layers",
        "the MTP block is outside the text tower's forward and loss; its mtp.* tensors are not loaded",
    ),
    (
        "mtp_use_dedicated_embeddings",
        "the MTP block is outside the text tower's forward and loss; its mtp.* tensors are not loaded",
    ),
];

/// Root keys of a `Qwen3_5ForConditionalGeneration` wrapper config read by the parser.
pub const QWEN_ROOT_READ: &[&str] = &[
    "image_token_id",
    "model_type",
    "text_config",
    "tie_word_embeddings",
    "video_token_id",
    "vision_end_token_id",
    "vision_start_token_id",
];

/// Root keys of a wrapper config that do not change the text tower's step.
pub const QWEN_ROOT_INERT: &[(&str, &str)] = &[
    ("architectures", "class names; the tower is the same"),
    ("transformers_version", "provenance"),
    (
        "dtype",
        "checkpoint storage dtype; every weight is widened to f32",
    ),
    (
        "torch_dtype",
        "checkpoint storage dtype; every weight is widened to f32",
    ),
    (
        "vision_config",
        "the vision tower: text-only input never runs it, and its model.visual.* tensors are not loaded",
    ),
];

/// Vision special tokens a wrapper root config may declare.
pub const QWEN_RESERVED_TOKEN_KEYS: &[&str] = &[
    "image_token_id",
    "video_token_id",
    "vision_start_token_id",
    "vision_end_token_id",
];

/// Allowed keys inside `rope_parameters`.
pub const QWEN_ROPE_KEYS: &[&str] = &[
    "mrope_interleaved",
    "mrope_section",
    "partial_rotary_factor",
    "rope_theta",
    "rope_type",
];

/// Upper bound on `num_hidden_layers` to prevent unbounded allocation on untrusted configs.
pub const QWEN_MAX_HIDDEN_LAYERS: u32 = 1024;

const HF_JSON_LIMITS: JsonLimits = JsonLimits {
    max_depth: 32,
    max_input_bytes: 16 << 20,
    ..JsonLimits::DEFAULT
};

/// Parsed MRoPE fields from `rope_parameters`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QwenMrope {
    /// `mrope_section`: rotary dims per position axis.
    pub section: Vec<u32>,
    /// `mrope_interleaved`, when present.
    pub interleaved: Option<bool>,
}

/// Canonical capability-driven IR produced by [`parse_hf_qwen_config`].
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedQwenConfig {
    /// Normalized text model type: `"qwen3"` or `"qwen3_5_text"`.
    pub model_type: String,
    /// Where the tower's tensors live (`"model.language_model."` or `"model."`).
    pub tower_prefix: String,
    /// Validated decoder spec with explicit capability flags.
    pub spec: Qwen35Spec,
    /// Full-precision RMSNorm epsilon as read from JSON.
    pub rms_norm_eps: f64,
    /// GDN value heads (may differ from key heads before kernel-level refusal).
    pub gdn_value_heads: usize,
    /// Optional MRoPE settings.
    pub mrope: Option<QwenMrope>,
    /// Named vision reserved token ids from wrapper root.
    pub reserved_token_pairs: Vec<(String, u32)>,
}

fn shown(v: &JsonValue) -> String {
    match v {
        JsonValue::Object(_) => "an object".into(),
        JsonValue::Array(a) => format!("an array of {}", a.len()),
        JsonValue::String(s) => format!("the string {s:?}"),
        JsonValue::Number(JsonNumber::U64(n)) => format!("the number {n}"),
        JsonValue::Number(JsonNumber::I64(n)) => format!("the number {n}"),
        JsonValue::Number(JsonNumber::F64(x)) => format!("the number {x}"),
        JsonValue::Bool(b) => format!("{b}"),
        JsonValue::Null => "null".into(),
    }
}

fn member<'a>(obj: &'a JsonValue, key: &str) -> Result<Option<&'a JsonValue>, String> {
    obj.field_opt(key)
        .map_err(|e| format!("reading {key}: {}", e.detail()))
}

fn refuse_unknown(
    obj: &JsonValue,
    read: &[&str],
    inert: &[(&str, &str)],
    where_: &str,
) -> Result<(), String> {
    if obj.as_object().is_err() {
        return Err(format!("{where_} is not an object"));
    }
    let allowed: Vec<&str> = read
        .iter()
        .copied()
        .chain(inert.iter().map(|(k, _)| *k))
        .collect();
    obj.deny_unknown_keys_at(where_, &allowed)
        .map_err(|e| format!("{}; refusing rather than ignoring it", e.detail()))
}

fn uint_of(v: &JsonValue, path: &str) -> Result<u64, String> {
    v.as_u64()
        .map_err(|_| format!("{path} must be a non-negative integer, got {}", shown(v)))
}

fn dim_u32(obj: &JsonValue, key: &str) -> Result<u32, String> {
    let v = member(obj, key)?.ok_or_else(|| format!("text_config.{key} is missing"))?;
    let n = uint_of(v, &format!("text_config.{key}"))?;
    if n == 0 {
        return Err(format!("text_config.{key} is 0"));
    }
    u32::try_from(n).map_err(|_| format!("text_config.{key} = {n} exceeds u32"))
}

fn float_of(v: &JsonValue, path: &str) -> Result<f64, String> {
    match v {
        JsonValue::Number(_) => v
            .as_f64()
            .map_err(|e| format!("{path} is {}: {}", shown(v), e.detail())),
        other => Err(format!("{path} must be a number, got {}", shown(other))),
    }
}

fn require_val(obj: &JsonValue, key: &str, want: &JsonValue, why: &str) -> Result<(), String> {
    let Some(got) = member(obj, key)? else {
        return Ok(());
    };
    let same = match (got, want) {
        (JsonValue::Number(_), JsonValue::Number(_)) => {
            matches!((got.as_f64(), want.as_f64()), (Ok(a), Ok(b)) if a == b)
        }
        (a, b) => a == b,
    };
    if !same {
        return Err(format!(
            "text_config.{key} is {}; this provider implements only {} ({why})",
            shown(got),
            shown(want)
        ));
    }
    Ok(())
}

fn check_rope_type(v: Option<&JsonValue>, path: &str) -> Result<(), String> {
    match v {
        None => Ok(()),
        Some(JsonValue::String(s)) if s == "default" => Ok(()),
        Some(v) => Err(format!(
            "{path} is {}; only \"default\" is implemented",
            shown(v)
        )),
    }
}

/// Fail-closed parser for Hugging Face Qwen 3 dense (`"qwen3"`) and Qwen 3.5
/// hybrid (`"qwen3_5"` / `"qwen3_5_text"`) `config.json`.
///
/// When `require_model_type` is `true`, `model_type` must be explicitly present;
/// when `false`, a wrapper config with `text_config` defaults to `"qwen3_5_text"`.
/// In all modes, every key outside the allowlist (including sparse MoE keys
/// `num_experts`, `moe_intermediate_size`, `decoder_sparse_step`,
/// `num_experts_per_tok`) is refused by name.
pub fn parse_hf_qwen_config(
    text: &str,
    require_model_type: bool,
) -> Result<ParsedQwenConfig, String> {
    let root = parse_json_with(text, &HF_JSON_LIMITS)
        .map_err(|e| format!("config.json: {}", e.detail()))?;
    if root.as_object().is_err() {
        return Err("the root is not an object".into());
    }
    let (tc, tower_prefix, reserved_pairs, has_wrapper) = match member(&root, "text_config")? {
        Some(tc) => {
            refuse_unknown(&root, QWEN_ROOT_READ, QWEN_ROOT_INERT, "config")?;
            match member(&root, "model_type")? {
                Some(JsonValue::String(s)) if s == "qwen3_5" => {}
                None if !require_model_type => {}
                other => {
                    return Err(format!(
                        "config.model_type is {}; expected \"qwen3_5\" with a text_config",
                        other.map_or("missing".into(), shown)
                    ))
                }
            }
            let mut reserved = Vec::new();
            for &k in QWEN_RESERVED_TOKEN_KEYS {
                if let Some(v) = member(&root, k)? {
                    let id = uint_of(v, &format!("config.{k}"))?;
                    let id =
                        u32::try_from(id).map_err(|_| format!("config.{k} = {id} exceeds u32"))?;
                    reserved.push((k.to_string(), id));
                }
            }
            (tc, "model.language_model.".to_string(), reserved, true)
        }
        None => (&root, "model.".to_string(), Vec::new(), false),
    };

    refuse_unknown(tc, QWEN_TEXT_READ, QWEN_TEXT_INERT, "text_config")?;

    let model_type = match member(tc, "model_type")? {
        Some(JsonValue::String(s)) if s == "qwen3_5_text" => "qwen3_5_text".to_string(),
        Some(JsonValue::String(s)) if s == "qwen3" && !has_wrapper => "qwen3".to_string(),
        None if !require_model_type && has_wrapper => "qwen3_5_text".to_string(),
        other => {
            return Err(format!(
                "text_config.model_type is {}; expected \"qwen3\" or \"qwen3_5_text\"",
                other.map_or("missing".into(), shown)
            ))
        }
    };
    let is_qwen3_dense = model_type == "qwen3";

    let s = |v: &str| JsonValue::String(v.into());
    require_val(tc, "hidden_act", &s("silu"), "the MLP is SwiGLU")?;
    require_val(
        tc,
        "attention_bias",
        &JsonValue::Bool(false),
        "projections have no bias",
    )?;
    require_val(
        tc,
        "attention_dropout",
        &JsonValue::Number(JsonNumber::U64(0)),
        "dropout is not enabled",
    )?;
    require_val(
        tc,
        "use_sliding_window",
        &JsonValue::Bool(false),
        "sliding window attention is not enabled",
    )?;
    match member(tc, "sliding_window")? {
        None | Some(JsonValue::Null) => {}
        Some(v) => {
            return Err(format!(
                "text_config.sliding_window is {}; sliding window attention is not supported",
                shown(v)
            ))
        }
    }
    match member(tc, "mlp_only_layers")? {
        None => {}
        Some(JsonValue::Array(a)) if a.is_empty() => {}
        Some(v) => {
            return Err(format!(
                "text_config.mlp_only_layers is {}; every layer has a mixer here",
                shown(v)
            ))
        }
    }
    match member(tc, "rope_scaling")? {
        None | Some(JsonValue::Null) => {}
        Some(v) => {
            return Err(format!(
                "text_config.rope_scaling is {}; only plain RoPE is implemented",
                shown(v)
            ))
        }
    }

    let attn_output_gate = match member(tc, "attn_output_gate")? {
        Some(JsonValue::Bool(b)) => {
            if !is_qwen3_dense && !*b {
                return Err(
                    "text_config.attn_output_gate is false; this provider implements only true (qwen3_5 attention output is gated)"
                        .into(),
                );
            }
            if is_qwen3_dense && *b {
                return Err(
                    "text_config.attn_output_gate is true; qwen3 dense implements only false (no attention output gate)"
                        .into(),
                );
            }
            *b
        }
        Some(v) => {
            return Err(format!(
                "text_config.attn_output_gate must be a bool, got {}",
                shown(v)
            ))
        }
        None => !is_qwen3_dense,
    };
    let zero_centered_rmsnorm = !is_qwen3_dense;

    let tie_root = member(&root, "tie_word_embeddings")?;
    let tie_tc = member(tc, "tie_word_embeddings")?;
    let tie_word_embeddings = match (tie_root, tie_tc) {
        (Some(JsonValue::Bool(a)), Some(JsonValue::Bool(b))) => {
            if !is_qwen3_dense && (!*a || !*b) {
                return Err(
                    "tie_word_embeddings is false; qwen3_5 does not implement an untied LM head"
                        .into(),
                );
            }
            if a != b {
                return Err(format!(
                    "config.tie_word_embeddings ({a}) disagrees with text_config.tie_word_embeddings ({b})"
                ));
            }
            *a
        }
        (Some(JsonValue::Bool(b)), None) | (None, Some(JsonValue::Bool(b))) => {
            if !is_qwen3_dense && !*b {
                return Err(
                    "tie_word_embeddings is false; qwen3_5 does not implement an untied LM head"
                        .into(),
                );
            }
            *b
        }
        (None, None) => !is_qwen3_dense,
        (Some(v), _) | (_, Some(v)) => {
            return Err(format!(
                "tie_word_embeddings must be a bool, got {}",
                shown(v)
            ))
        }
    };

    let hidden = dim_u32(tc, "hidden_size")?;
    let intermediate = dim_u32(tc, "intermediate_size")?;
    let vocab = dim_u32(tc, "vocab_size")?;
    let q_heads = dim_u32(tc, "num_attention_heads")?;
    let kv_heads = dim_u32(tc, "num_key_value_heads")?;
    if !q_heads.is_multiple_of(kv_heads) {
        return Err(format!(
            "text_config.num_attention_heads {q_heads} is not a multiple of num_key_value_heads {kv_heads}"
        ));
    }
    let head_dim = match member(tc, "head_dim")? {
        Some(_) => dim_u32(tc, "head_dim")?,
        None if is_qwen3_dense && hidden.is_multiple_of(q_heads) => hidden / q_heads,
        None => return Err("text_config.head_dim is missing".into()),
    };

    let interval = match member(tc, "full_attention_interval")? {
        Some(_) => Some(dim_u32(tc, "full_attention_interval")?),
        None => None,
    };
    let layers: Vec<Qwen35Mixer> = match member(tc, "layer_types")? {
        Some(JsonValue::Array(a)) => a
            .iter()
            .enumerate()
            .map(|(i, t)| match t {
                JsonValue::String(s) if s == "linear_attention" => Ok(Qwen35Mixer::GatedDeltaNet),
                JsonValue::String(s) if s == "full_attention" => Ok(Qwen35Mixer::Attention),
                t => Err(format!(
                    "text_config.layer_types[{i}] is {}, not a known layer type",
                    shown(t)
                )),
            })
            .collect::<Result<_, _>>()?,
        Some(v) => {
            return Err(format!(
                "text_config.layer_types is {}, not an array",
                shown(v)
            ))
        }
        None => {
            let n_layers = dim_u32(tc, "num_hidden_layers")?;
            if n_layers > QWEN_MAX_HIDDEN_LAYERS {
                return Err(format!(
                    "text_config.num_hidden_layers {n_layers} exceeds maximum supported {QWEN_MAX_HIDDEN_LAYERS}"
                ));
            }
            if is_qwen3_dense {
                vec![Qwen35Mixer::Attention; n_layers as usize]
            } else {
                let every = interval.ok_or_else(|| {
                    "neither layer_types nor full_attention_interval is set".to_string()
                })?;
                (0..n_layers)
                    .map(|l| {
                        if (l + 1).is_multiple_of(every) {
                            Qwen35Mixer::Attention
                        } else {
                            Qwen35Mixer::GatedDeltaNet
                        }
                    })
                    .collect()
            }
        }
    };
    if layers.is_empty() {
        return Err("text_config.layer_types is empty".into());
    }
    if layers.len() > QWEN_MAX_HIDDEN_LAYERS as usize {
        return Err(format!(
            "text_config.layer_types has {} entries, exceeding maximum {QWEN_MAX_HIDDEN_LAYERS}",
            layers.len()
        ));
    }
    if member(tc, "num_hidden_layers")?.is_some() {
        let n_layers = dim_u32(tc, "num_hidden_layers")?;
        if layers.len() != n_layers as usize {
            return Err(format!(
                "text_config.layer_types has {} entries for num_hidden_layers {n_layers}",
                layers.len()
            ));
        }
    }
    if let Some(every) = interval {
        for (l, k) in layers.iter().enumerate() {
            let full = (l as u32 + 1).is_multiple_of(every);
            if full != (*k == Qwen35Mixer::Attention) {
                return Err(format!(
                    "text_config.layer_types[{l}] disagrees with full_attention_interval {every}"
                ));
            }
        }
    }

    let has_gdn = layers.contains(&Qwen35Mixer::GatedDeltaNet);
    if is_qwen3_dense && has_gdn {
        return Err("model_type \"qwen3\" cannot declare linear_attention layers".into());
    }
    let (gdn_key_heads, gdn_value_heads, gdn_key_dim, gdn_value_dim, conv_kernel) = if has_gdn {
        require_val(tc, "mamba_ssm_dtype", &s("float32"), "GDN state is f32")?;
        let key_heads = dim_u32(tc, "linear_num_key_heads")? as usize;
        let value_heads = match member(tc, "linear_num_value_heads")? {
            Some(_) => dim_u32(tc, "linear_num_value_heads")? as usize,
            None if !require_model_type => key_heads,
            None => return Err("text_config.linear_num_value_heads is missing".into()),
        };
        (
            key_heads,
            value_heads,
            dim_u32(tc, "linear_key_head_dim")? as usize,
            dim_u32(tc, "linear_value_head_dim")? as usize,
            dim_u32(tc, "linear_conv_kernel_dim")? as usize,
        )
    } else {
        (0, 0, 0, 0, 0)
    };

    // RoPE: rope_parameters (transformers 5), else flat fields.
    let (theta, factor, mrope) = match member(tc, "rope_parameters")? {
        Some(rope) => {
            refuse_unknown(rope, QWEN_ROPE_KEYS, &[], "text_config.rope_parameters")?;
            let rt = member(rope, "rope_type")?;
            let theta = float_of(
                member(rope, "rope_theta")?.ok_or_else(|| {
                    "text_config.rope_parameters.rope_theta is missing".to_string()
                })?,
                "text_config.rope_parameters.rope_theta",
            )?;
            let factor = match member(rope, "partial_rotary_factor")? {
                Some(v) => float_of(v, "text_config.rope_parameters.partial_rotary_factor")?,
                None => 1.0,
            };
            check_rope_type(rt, "text_config.rope_parameters.rope_type")?;
            for (k, want) in [("rope_theta", theta), ("partial_rotary_factor", factor)] {
                if let Some(v) = member(tc, k)? {
                    let got = float_of(v, &format!("text_config.{k}"))?;
                    if got != want {
                        return Err(format!(
                            "text_config.{k} = {got} disagrees with rope_parameters.{k} = {want}"
                        ));
                    }
                }
            }
            if let Some(t) = member(tc, "rope_type")? {
                check_rope_type(Some(t), "text_config.rope_type")?;
            }
            let mrope = match (
                member(rope, "mrope_section")?,
                member(rope, "mrope_interleaved")?,
            ) {
                (None, None) => None,
                (None, Some(_)) => {
                    return Err(
                        "rope_parameters.mrope_interleaved is set without mrope_section".into(),
                    )
                }
                (Some(sec), inter) => {
                    let section = match sec {
                        JsonValue::Array(a) => a
                            .iter()
                            .map(|v| {
                                let n = uint_of(v, "rope_parameters.mrope_section[]")?;
                                u32::try_from(n)
                                    .ok()
                                    .filter(|&n| n > 0)
                                    .ok_or_else(|| {
                                        format!(
                                            "rope_parameters.mrope_section entry {n} must be in 1..=u32::MAX"
                                        )
                                    })
                            })
                            .collect::<Result<Vec<u32>, String>>()?,
                        v => {
                            return Err(format!(
                                "rope_parameters.mrope_section is {}, not an array",
                                shown(v)
                            ))
                        }
                    };
                    let interleaved = match inter {
                        None => None,
                        Some(JsonValue::Bool(b)) => Some(*b),
                        Some(v) => {
                            return Err(format!(
                                "rope_parameters.mrope_interleaved is {}, not a bool",
                                shown(v)
                            ))
                        }
                    };
                    Some(QwenMrope {
                        section,
                        interleaved,
                    })
                }
            };
            (theta, factor, mrope)
        }
        None => {
            let theta = float_of(
                member(tc, "rope_theta")?
                    .ok_or_else(|| "text_config.rope_theta is missing".to_string())?,
                "text_config.rope_theta",
            )?;
            let factor = match member(tc, "partial_rotary_factor")? {
                Some(v) => float_of(v, "text_config.partial_rotary_factor")?,
                None => 1.0,
            };
            check_rope_type(member(tc, "rope_type")?, "text_config.rope_type")?;
            (theta, factor, None)
        }
    };
    if !(theta.is_finite() && theta > 1.0) {
        return Err(format!("rope_theta {theta} must be finite and above 1"));
    }
    let rotary = f64::from(head_dim) * factor;
    if !(factor > 0.0 && factor <= 1.0)
        || rotary.fract() != 0.0
        || !(rotary as u32).is_multiple_of(2)
    {
        return Err(format!(
            "head_dim {head_dim} x partial_rotary_factor {factor} = {rotary} is not an even whole number of rotated dims"
        ));
    }
    let rotary_dim = rotary as usize;

    let eps = float_of(
        member(tc, "rms_norm_eps")?
            .ok_or_else(|| "text_config.rms_norm_eps is missing".to_string())?,
        "text_config.rms_norm_eps",
    )?;
    if !(eps.is_finite() && eps > 0.0) {
        return Err(format!(
            "text_config.rms_norm_eps {eps} must be finite and positive"
        ));
    }
    let eps_f32 = eps as f32;
    if !(eps_f32.is_finite() && eps_f32 > 0.0_f32) {
        return Err(format!(
            "text_config.rms_norm_eps {eps} must be finite and positive as f32 (got {eps_f32})"
        ));
    }

    let max_positions =
        match member(tc, "max_position_embeddings")? {
            None => None,
            Some(v) => {
                let n = uint_of(v, "text_config.max_position_embeddings")?;
                Some(usize::try_from(n).map_err(|_| {
                    format!("text_config.max_position_embeddings = {n} exceeds usize")
                })?)
            }
        };

    let spec = Qwen35Spec {
        vocab: vocab as usize,
        hidden: hidden as usize,
        intermediate: intermediate as usize,
        layers,
        q_heads: q_heads as usize,
        kv_heads: kv_heads as usize,
        head_dim: head_dim as usize,
        rotary_dim,
        rope_theta: theta,
        gdn_heads: gdn_key_heads,
        gdn_key_dim,
        gdn_value_dim,
        conv_width: conv_kernel,
        eps: eps_f32,
        max_positions,
        reserved_token_ids: reserved_pairs.iter().map(|(_, id)| *id).collect(),
        attn_output_gate,
        tie_word_embeddings,
        zero_centered_rmsnorm,
    };
    spec.validate().map_err(|e| e.to_string())?;

    Ok(ParsedQwenConfig {
        model_type,
        tower_prefix,
        spec,
        rms_norm_eps: eps,
        gdn_value_heads,
        mrope,
        reserved_token_pairs: reserved_pairs,
    })
}
