//! Model shape, its `ojas.spec` JSON (`ojas-spec-v1`, `ojas-spec-v2`,
//! `ojas-spec-v3`), and Hugging Face `config.json` import.
//!
//! Field names and the JSON schema are the ones `ojas-oracle/README.md`
//! defines ("The `ojas.spec` JSON"), which follow `ojas-infer`'s
//! `GptConfig`. The JSON is one flat object with exactly these keys:
//! `format` (`"ojas-spec-v1"`), `arch` (`"nanolab-gpt"`), `vocab`,
//! `n_embd`, `n_layer`, `n_head`, `n_kv_head`, `head_dim`, `hidden`,
//! `max_seq` (integers), `rope_base`, `rms_eps` (numbers),
//! `tie_embeddings`, `qk_norm`, `gated_attention`, `value_residual`
//! (booleans). `ojas-spec-v2` is the same object with one more integer key,
//! `window` (sliding-window attention); a `nanolab-gpt` spec without a window
//! is written as v1, so every existing file and reader is unchanged.
//! `ojas-spec-v3` generalizes `arch` (`"nanolab-gpt"`, `"llama"`, `"qwen2"`,
//! `"mistral"`), permits arbitrary boolean values for `qk_norm`,
//! `gated_attention`, `value_residual`, and adds `qkv_bias` (plus optional
//! `window`). A missing key, an unknown key, a duplicate key, a value of the
//! wrong type, or trailing text is refused; nothing is defaulted.

use ojas_core::backend_contract::RMS_NORM_EPS;
use ojas_core::OjasError;
use ojas_io::{parse_json_with, IoError, JsonLimits, JsonValue};

use crate::json::flat_object;

/// The safetensors `__metadata__` key that holds the spec JSON.
pub const SPEC_METADATA_KEY: &str = "ojas.spec";
/// The `format` value of a `nanolab-gpt` spec without a sliding window.
pub const SPEC_FORMAT: &str = "ojas-spec-v1";
/// The `format` value of a `nanolab-gpt` spec with a sliding window: v1 plus `window`.
pub const SPEC_FORMAT_V2: &str = "ojas-spec-v2";
/// The `format` value of a generalized dense transformer spec (supports
/// `nanolab-gpt`, `llama`, `qwen2`, `mistral`, toggleable block flags,
/// `qkv_bias`, and optional `window`).
pub const SPEC_FORMAT_V3: &str = "ojas-spec-v3";
/// The default `arch` value for `nanolab-gpt` checkpoints.
pub const SPEC_ARCH: &str = "nanolab-gpt";
/// Longest spec or config JSON accepted.
pub(crate) const MAX_SPEC_BYTES: usize = 64 << 10;

/// Most transformer blocks a spec may declare. `param_table` builds up to
/// 17 named rows per block before any budget is consulted, so a spec read
/// from a file or the wire must not set the size of that table freely. 4096
/// is far above any trained transformer (GPT-3 has 96 blocks).
pub const MAX_LAYERS: usize = 4096;

/// Dense transformer architecture family.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ModelArch {
    /// Nanolab GPT (custom QK-norm, per-head sigmoid gate, value residual).
    #[default]
    NanolabGpt,
    /// Standard Llama dense transformer (GQA, RoPE, RMSNorm, SwiGLU).
    Llama,
    /// Standard Qwen2 dense transformer (Llama + QKV projection biases).
    Qwen2,
    /// Standard Mistral dense transformer (Llama + optional sliding window).
    Mistral,
}

impl ModelArch {
    /// Canonical string identifier used in `ojas.spec` JSON and Hugging Face
    /// `config.json` (`model_type`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NanolabGpt => "nanolab-gpt",
            Self::Llama => "llama",
            Self::Qwen2 => "qwen2",
            Self::Mistral => "mistral",
        }
    }

    /// Parse an architecture name (`"nanolab-gpt"`, `"llama"`, `"qwen2"`,
    /// `"mistral"`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "nanolab-gpt" => Some(Self::NanolabGpt),
            "llama" => Some(Self::Llama),
            "qwen2" => Some(Self::Qwen2),
            "mistral" => Some(Self::Mistral),
            _ => None,
        }
    }

    /// Whether this architecture uses Hugging Face `model.*` parameter names
    /// rather than `nanolab-gpt` `blocks.*` names.
    pub const fn is_hf(self) -> bool {
        matches!(self, Self::Llama | Self::Qwen2 | Self::Mistral)
    }
}

/// Shape and architectural toggles of a dense transformer (`nanolab-gpt`,
/// `llama`, `qwen2`, or `mistral`).
///
/// `head_dim` is its own field: `n_head * head_dim` need not equal `n_embd`.
/// `n_kv_head == n_head` is plain multi-head attention.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelSpec {
    /// Architecture family (`nanolab-gpt`, `llama`, `qwen2`, `mistral`).
    pub arch: ModelArch,
    /// `vocab_size`.
    pub vocab: usize,
    /// `d_model` / `hidden_size`.
    pub n_embd: usize,
    /// N layer (`n_layer` / `num_hidden_layers`).
    pub n_layer: usize,
    /// N head (`n_head` / `num_attention_heads`).
    pub n_head: usize,
    /// N kv head (`n_kv_head` / `num_key_value_heads`).
    pub n_kv_head: usize,
    /// Head dim (`head_dim`).
    pub head_dim: usize,
    /// SwiGLU width (`hidden` / `intermediate_size`).
    pub hidden: usize,
    /// `block_size` / `max_position_embeddings`: the longest sequence the model is run on.
    pub max_seq: usize,
    /// Rope base (`rope_base` / `rope_theta`).
    pub rope_base: f64,
    /// RMSNorm epsilon of every norm. The kernels take it as `f32` ([`Self::eps`]).
    pub rms_eps: f64,
    /// `tie_embeddings` / `tie_word_embeddings`: the head is the embedding weight.
    pub tie_embeddings: bool,
    /// Per-head RMS QK-norm before RoPE (`true` for `nanolab-gpt`, `false` for
    /// standard `llama`/`qwen2`/`mistral`).
    pub qk_norm: bool,
    /// Per-head sigmoid attention output gate (`true` for `nanolab-gpt`, `false`
    /// for standard `llama`/`qwen2`/`mistral`).
    pub gated_attention: bool,
    /// Cross-layer value residual blending with layer 0's raw `v` (`true` for
    /// `nanolab-gpt`, `false` for standard `llama`/`qwen2`/`mistral`).
    pub value_residual: bool,
    /// Additive biases on `q_proj`, `k_proj`, and `v_proj` (`true` for `qwen2`,
    /// `false` for `nanolab-gpt`/`llama`/`mistral`).
    pub qkv_bias: bool,
    /// Sliding-window attention on every layer: the query at position `t`
    /// attends to keys `t - W < j <= t` (`ojas_core::BackendModule::causal_sdpa_forward`'s
    /// `window`). `None` is full causal attention, and so is a window of at least
    /// the sequence length. Decoders keep a ring of keys and values for it
    /// rather than every position.
    pub window: Option<usize>,
}

impl ModelSpec {
    /// nanolab's defaults: 12 layers, d 768, 12 x 64 heads, SwiGLU 2048,
    /// vocab 50304, block 1024, RoPE base 10000, eps 1e-6, tied embedding.
    pub fn nanolab_124m() -> Self {
        Self {
            arch: ModelArch::NanolabGpt,
            vocab: 50304,
            n_embd: 768,
            n_layer: 12,
            n_head: 12,
            n_kv_head: 12,
            head_dim: 64,
            hidden: swiglu_hidden(768),
            max_seq: 1024,
            rope_base: 10000.0,
            rms_eps: 1e-6,
            tie_embeddings: true,
            qk_norm: true,
            gated_attention: true,
            value_residual: true,
            qkv_bias: false,
            window: None,
        }
    }

    /// The CI spec of `docs/framework-design.md` §10 and of the
    /// `ojas-oracle` tiny fixtures: 2 layers, d 64, 4 x 16 heads, SwiGLU
    /// 192, vocab 256, block 32.
    pub fn tiny() -> Self {
        Self {
            arch: ModelArch::NanolabGpt,
            vocab: 256,
            n_embd: 64,
            n_layer: 2,
            n_head: 4,
            n_kv_head: 4,
            head_dim: 16,
            hidden: swiglu_hidden(64),
            max_seq: 32,
            rope_base: 10000.0,
            rms_eps: 1e-6,
            tie_embeddings: true,
            qk_norm: true,
            gated_attention: true,
            value_residual: true,
            qkv_bias: false,
            window: None,
        }
    }

    /// A tiny standard Llama spec for tests and fixtures: 2 layers, d 32,
    /// 4 query heads / 2 KV heads (GQA), head_dim 8, SwiGLU 64, vocab 128,
    /// max_seq 32, untied head.
    pub fn llama_tiny() -> Self {
        Self {
            arch: ModelArch::Llama,
            vocab: 128,
            n_embd: 32,
            n_layer: 2,
            n_head: 4,
            n_kv_head: 2,
            head_dim: 8,
            hidden: 64,
            max_seq: 32,
            rope_base: 500_000.0,
            rms_eps: 1e-5,
            tie_embeddings: false,
            qk_norm: false,
            gated_attention: false,
            value_residual: false,
            qkv_bias: false,
            window: None,
        }
    }

    /// A tiny standard Qwen2 spec for tests and fixtures: Llama-like GQA
    /// with QKV biases enabled and `rms_eps = 1e-6`.
    pub fn qwen2_tiny() -> Self {
        Self {
            arch: ModelArch::Qwen2,
            rope_base: 1_000_000.0,
            rms_eps: 1e-6,
            qkv_bias: true,
            ..Self::llama_tiny()
        }
    }

    /// A tiny standard Mistral spec for tests and fixtures: Llama-like GQA
    /// with a sliding window of 8 tokens.
    pub fn mistral_tiny() -> Self {
        Self {
            arch: ModelArch::Mistral,
            rope_base: 10_000.0,
            rms_eps: 1e-5,
            window: Some(8),
            ..Self::llama_tiny()
        }
    }

    /// True when this spec matches the legacy `ojas-spec-v1` / `ojas-spec-v2`
    /// `nanolab-gpt` schema (all three custom nanolab toggles on, no QKV bias).
    fn is_legacy_nanolab(&self) -> bool {
        self.arch == ModelArch::NanolabGpt
            && self.qk_norm
            && self.gated_attention
            && self.value_residual
            && !self.qkv_bias
    }

    /// The RMSNorm epsilon as the kernels take it. For `rms_eps = 1e-6`
    /// this is `ojas_core::backend_contract::RMS_NORM_EPS`.
    pub fn eps(&self) -> f32 {
        self.rms_eps as f32
    }

    /// `n_head * head_dim`, the width of `q_proj`'s output. Call on a spec
    /// that passed [`Self::validate`], which checks the product fits.
    pub fn q_width(&self) -> usize {
        self.n_head * self.head_dim
    }

    /// The window attention runs under: [`Self::window`], or `None` when it
    /// is at least `max_seq` and so covers every key any query can see.
    /// Training and decoding both read this, so they agree on full causal.
    pub fn attention_window(&self) -> Option<usize> {
        self.window.filter(|&w| w < self.max_seq)
    }

    /// `n_kv_head * head_dim`, the width of `k_proj` and `v_proj`.
    pub fn kv_width(&self) -> usize {
        self.n_kv_head * self.head_dim
    }

    /// Refuse a spec no executor here can run.
    ///
    /// Every size must be non-zero, `n_layer` at most [`MAX_LAYERS`],
    /// `head_dim` even (half-split RoPE),
    /// `n_head` a multiple of `n_kv_head`, products must fit `usize`, vocab
    /// and `head_dim` must fit `u32`, `rope_base` and `rms_eps` must be
    /// positive and finite (`rms_eps` also as `f32`). An untied head is
    /// [`OjasError::Unsupported`]: the names table has no `lm_head.weight`.
    pub fn validate(&self) -> Result<(), OjasError> {
        const OP: &str = "ModelSpec::validate";
        let sizes = [
            ("vocab", self.vocab),
            ("n_embd", self.n_embd),
            ("n_layer", self.n_layer),
            ("n_head", self.n_head),
            ("n_kv_head", self.n_kv_head),
            ("head_dim", self.head_dim),
            ("hidden", self.hidden),
            ("max_seq", self.max_seq),
        ];
        for (name, value) in sizes {
            if value == 0 {
                return Err(OjasError::OutOfRange {
                    op: OP,
                    detail: format!("{name} is 0"),
                });
            }
        }
        if self.n_layer > MAX_LAYERS {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("n_layer {} exceeds {MAX_LAYERS}", self.n_layer),
            });
        }
        if !self.head_dim.is_multiple_of(2) {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "half-split RoPE needs an even head_dim, got {}",
                    self.head_dim
                ),
            });
        }
        if !self.n_head.is_multiple_of(self.n_kv_head) {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "n_head {} is not a multiple of n_kv_head {}",
                    self.n_head, self.n_kv_head
                ),
            });
        }
        if u32::try_from(self.vocab).is_err() || u32::try_from(self.head_dim).is_err() {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "vocab and head_dim must fit u32".to_string(),
            });
        }
        let overflow = || OjasError::OutOfRange {
            op: OP,
            detail: "a parameter size overflows usize".to_string(),
        };
        let q_width = self
            .n_head
            .checked_mul(self.head_dim)
            .ok_or_else(overflow)?;
        for rows in [q_width, self.vocab, self.hidden] {
            rows.checked_mul(self.n_embd)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(overflow)?;
        }
        if !(self.rope_base.is_finite() && self.rope_base > 0.0) {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("rope_base {} is not positive and finite", self.rope_base),
            });
        }
        let eps = self.eps();
        if !(self.rms_eps.is_finite() && self.rms_eps > 0.0 && eps.is_finite() && eps > 0.0) {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("rms_eps {} is not positive and finite in f32", self.rms_eps),
            });
        }
        if self.window == Some(0) {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "window is 0; a query sees at least its own key".to_string(),
            });
        }
        Ok(())
    }

    /// [`Self::validate`]. Training and eval share one spec: grouped-query
    /// attention is causal SDPA with fewer KV heads, and the tape
    /// differentiates it. The name stays because the tape and the trainer
    /// call it.
    pub fn validate_for_training(&self) -> Result<(), OjasError> {
        self.validate()
    }

    /// The JSON of a valid spec: `ojas-spec-v1` or `ojas-spec-v2` for legacy
    /// `nanolab-gpt` specs, or `ojas-spec-v3` for generalized dense architectures
    /// (`llama`, `qwen2`, `mistral`, or non-default block flags).
    pub fn to_json(&self) -> Result<String, OjasError> {
        self.validate()?;
        if self.is_legacy_nanolab() {
            let (format, window) = match self.window {
                None => (SPEC_FORMAT, String::new()),
                Some(w) => (SPEC_FORMAT_V2, format!(",\"window\":{w}")),
            };
            return Ok(format!(
                "{{\"format\":\"{format}\",\"arch\":\"{SPEC_ARCH}\",\"vocab\":{},\"n_embd\":{},\
                 \"n_layer\":{},\"n_head\":{},\"n_kv_head\":{},\"head_dim\":{},\"hidden\":{},\
                 \"max_seq\":{},\"rope_base\":{:?},\"rms_eps\":{:?},\"tie_embeddings\":{},\
                 \"qk_norm\":true,\"gated_attention\":true,\"value_residual\":true{window}}}",
                self.vocab,
                self.n_embd,
                self.n_layer,
                self.n_head,
                self.n_kv_head,
                self.head_dim,
                self.hidden,
                self.max_seq,
                self.rope_base,
                self.rms_eps,
                self.tie_embeddings,
            ));
        }
        let window = match self.window {
            None => String::new(),
            Some(w) => format!(",\"window\":{w}"),
        };
        Ok(format!(
            "{{\"format\":\"{SPEC_FORMAT_V3}\",\"arch\":\"{}\",\"vocab\":{},\"n_embd\":{},\
             \"n_layer\":{},\"n_head\":{},\"n_kv_head\":{},\"head_dim\":{},\"hidden\":{},\
             \"max_seq\":{},\"rope_base\":{:?},\"rms_eps\":{:?},\"tie_embeddings\":{},\
             \"qk_norm\":{},\"gated_attention\":{},\"value_residual\":{},\"qkv_bias\":{}{window}}}",
            self.arch.as_str(),
            self.vocab,
            self.n_embd,
            self.n_layer,
            self.n_head,
            self.n_kv_head,
            self.head_dim,
            self.hidden,
            self.max_seq,
            self.rope_base,
            self.rms_eps,
            self.tie_embeddings,
            self.qk_norm,
            self.gated_attention,
            self.value_residual,
            self.qkv_bias,
        ))
    }

    /// Parse and validate `ojas-spec-v1`, `ojas-spec-v2`, or `ojas-spec-v3` JSON.
    ///
    /// - `ojas-spec-v1`: `nanolab-gpt` with `qk_norm`, `gated_attention`,
    ///   `value_residual` all `true`; `window` and `qkv_bias` refused.
    /// - `ojas-spec-v2`: `ojas-spec-v1` plus required `window`; `qkv_bias` refused.
    /// - `ojas-spec-v3`: supports `arch` in `{"nanolab-gpt", "llama", "qwen2", "mistral"}`,
    ///   arbitrary booleans for `qk_norm`, `gated_attention`, `value_residual`,
    ///   required `qkv_bias`, and optional `window`.
    pub fn from_json(text: &str) -> Result<Self, OjasError> {
        const KEYS: [&str; 18] = [
            "format",
            "arch",
            "vocab",
            "n_embd",
            "n_layer",
            "n_head",
            "n_kv_head",
            "head_dim",
            "hidden",
            "max_seq",
            "rope_base",
            "rms_eps",
            "tie_embeddings",
            "qk_norm",
            "gated_attention",
            "value_residual",
            "qkv_bias",
            "window",
        ];
        let io = |e: IoError| spec_error(e.detail().to_string());
        let root = flat_object(text, MAX_SPEC_BYTES, &KEYS).map_err(io)?;
        let count = |key: &str| {
            let n = root.get_u64(key).map_err(io)?;
            usize::try_from(n).map_err(|_| spec_error(format!("{key} {n} does not fit usize")))
        };
        let real = |key: &str| root.get_f64(key).map_err(io);
        let flag = |key: &str| root.get_bool(key).map_err(io);
        let format = root.get_str("format").map_err(io)?;
        let (is_v3, window) = match format {
            SPEC_FORMAT => {
                if root.field_opt("window").map_err(io)?.is_some() {
                    return Err(spec_error(format!("window is not a {SPEC_FORMAT} key")));
                }
                if root.field_opt("qkv_bias").map_err(io)?.is_some() {
                    return Err(spec_error(format!("qkv_bias is not a {SPEC_FORMAT} key")));
                }
                (false, None)
            }
            SPEC_FORMAT_V2 => {
                if root.field_opt("qkv_bias").map_err(io)?.is_some() {
                    return Err(spec_error(format!("qkv_bias is not a {SPEC_FORMAT_V2} key")));
                }
                (false, Some(count("window")?))
            }
            SPEC_FORMAT_V3 => {
                let w = if root.field_opt("window").map_err(io)?.is_some() {
                    Some(count("window")?)
                } else {
                    None
                };
                (true, w)
            }
            s => {
                return Err(spec_error(format!(
                    "format is {s:?}, expected {SPEC_FORMAT:?}, {SPEC_FORMAT_V2:?}, or {SPEC_FORMAT_V3:?}"
                )))
            }
        };
        let arch_str = root.get_str("arch").map_err(io)?;
        let (arch, qk_norm, gated_attention, value_residual, qkv_bias) = if is_v3 {
            let arch = ModelArch::from_name(arch_str).ok_or_else(|| OjasError::Unsupported {
                op: "ModelSpec::from_json",
                detail: format!("unsupported arch {arch_str:?}"),
            })?;
            (
                arch,
                flag("qk_norm")?,
                flag("gated_attention")?,
                flag("value_residual")?,
                flag("qkv_bias")?,
            )
        } else {
            if arch_str != SPEC_ARCH {
                return Err(spec_error(format!(
                    "arch is {arch_str:?}, expected {SPEC_ARCH:?}"
                )));
            }
            for key in ["qk_norm", "gated_attention", "value_residual"] {
                if !flag(key)? {
                    return Err(OjasError::Unsupported {
                        op: "ModelSpec::from_json",
                        detail: format!("{key} false requires {SPEC_FORMAT_V3}"),
                    });
                }
            }
            (ModelArch::NanolabGpt, true, true, true, false)
        };
        let spec = Self {
            arch,
            vocab: count("vocab")?,
            n_embd: count("n_embd")?,
            n_layer: count("n_layer")?,
            n_head: count("n_head")?,
            n_kv_head: count("n_kv_head")?,
            head_dim: count("head_dim")?,
            hidden: count("hidden")?,
            max_seq: count("max_seq")?,
            rope_base: real("rope_base")?,
            rms_eps: real("rms_eps")?,
            tie_embeddings: flag("tie_embeddings")?,
            qk_norm,
            gated_attention,
            value_residual,
            qkv_bias,
            window,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Parse a Hugging Face `config.json` for standard dense architectures
    /// (`"llama"`, `"qwen2"`, `"mistral"`).
    ///
    /// Unsupported `model_type` values (such as MoE, multimodal, or unknown
    /// architectures), unsupported architectural flags (`mlp_bias: true`,
    /// non-`silu` `hidden_act`, non-default `rope_scaling`, partial sliding
    /// window layers), and unrecognized keys are refused fail-closed with
    /// [`OjasError::Unsupported`].
    pub fn from_hf_config_json(text: &str) -> Result<Self, OjasError> {
        const OP: &str = "ModelSpec::from_hf_config_json";
        // Allowlist of mapped architectural keys, guarded feature keys, and
        // benign Hugging Face metadata keys. Any key outside this set is
        // refused fail-closed.
        const ALLOWED_KEYS: [&str; 39] = [
            // Mapped architectural keys
            "model_type",
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "intermediate_size",
            "max_position_embeddings",
            "rope_theta",
            "rms_norm_eps",
            "tie_word_embeddings",
            "sliding_window",
            "use_sliding_window",
            "max_window_layers",
            // Guarded architectural feature keys
            "hidden_act",
            "attention_bias",
            "mlp_bias",
            "rope_scaling",
            // Benign HF metadata keys
            "architectures",
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
            "torch_dtype",
            "dtype",
            "transformers_version",
            "use_cache",
            "initializer_range",
            "attention_dropout",
            "pretraining_tp",
            "_name_or_path",
            "output_attentions",
            "output_hidden_states",
            "return_dict",
            "model_max_length",
            "layer_types",
            "num_labels",
            "id2label",
            "label2id",
        ];
        let limits = JsonLimits {
            max_input_bytes: MAX_SPEC_BYTES,
            ..JsonLimits::DEFAULT
        };
        let root = parse_json_with(text, &limits).map_err(|e| OjasError::Shape {
            op: OP,
            detail: e.detail().to_string(),
        })?;
        let obj = root.as_object().map_err(|e| OjasError::Shape {
            op: OP,
            detail: e.detail().to_string(),
        })?;

        // Check model_type first so unsupported architectures (e.g. mixtral,
        // qwen2_moe, qwen3_5) get a clear Unsupported error before key checks.
        let model_type = root
            .get_str("model_type")
            .map_err(|e| OjasError::Unsupported {
                op: OP,
                detail: format!("missing or invalid model_type: {}", e.detail()),
            })?;
        let arch = match model_type {
            "llama" => ModelArch::Llama,
            "qwen2" => ModelArch::Qwen2,
            "mistral" => ModelArch::Mistral,
            other => {
                return Err(OjasError::Unsupported {
                    op: OP,
                    detail: format!(
                        "unsupported Hugging Face model_type {other:?}; expected \"llama\", \"qwen2\", or \"mistral\""
                    ),
                });
            }
        };

        for (key, _) in obj {
            if !ALLOWED_KEYS.contains(&key.as_str()) {
                return Err(OjasError::Unsupported {
                    op: OP,
                    detail: format!("unsupported Hugging Face config field {key:?}"),
                });
            }
        }

        let shape_err = |e: IoError| OjasError::Shape {
            op: OP,
            detail: e.detail().to_string(),
        };
        let count = |key: &str| -> Result<usize, OjasError> {
            let n = root.get_u64(key).map_err(shape_err)?;
            usize::try_from(n).map_err(|_| OjasError::OutOfRange {
                op: OP,
                detail: format!("{key} {n} does not fit usize"),
            })
        };
        let opt_count = |key: &str| -> Result<Option<usize>, OjasError> {
            match root.field_opt(key).map_err(shape_err)? {
                None | Some(JsonValue::Null) => Ok(None),
                Some(_) => Ok(Some(count(key)?)),
            }
        };
        let opt_bool = |key: &str| -> Result<Option<bool>, OjasError> {
            match root.field_opt(key).map_err(shape_err)? {
                None | Some(JsonValue::Null) => Ok(None),
                Some(_) => Ok(Some(root.get_bool(key).map_err(shape_err)?)),
            }
        };

        // Guard hidden_act: only SiLU (SwiGLU) is implemented.
        if let Some(val) = root.field_opt("hidden_act").map_err(shape_err)? {
            if !matches!(val, JsonValue::Null) {
                let act = root.get_str("hidden_act").map_err(shape_err)?;
                if act != "silu" {
                    return Err(OjasError::Unsupported {
                        op: OP,
                        detail: format!(
                            "unsupported hidden_act {act:?}; only \"silu\" is supported"
                        ),
                    });
                }
            }
        }

        // Guard mlp_bias: only bias-free SwiGLU MLP is implemented.
        if opt_bool("mlp_bias")? == Some(true) {
            return Err(OjasError::Unsupported {
                op: OP,
                detail: "mlp_bias=true is not supported".to_string(),
            });
        }

        // Guard attention_bias: Qwen2 uses QKV biases (without o_proj bias);
        // Llama/Mistral attention_bias=true also adds o_proj bias which is unsupported.
        let qkv_bias = match arch {
            ModelArch::Qwen2 => {
                if opt_bool("attention_bias")? == Some(false) {
                    return Err(OjasError::Unsupported {
                        op: OP,
                        detail: "qwen2 with attention_bias=false is not supported".to_string(),
                    });
                }
                true
            }
            ModelArch::Llama | ModelArch::Mistral => {
                if opt_bool("attention_bias")? == Some(true) {
                    return Err(OjasError::Unsupported {
                        op: OP,
                        detail: format!(
                            "{} with attention_bias=true is not supported",
                            arch.as_str()
                        ),
                    });
                }
                false
            }
            ModelArch::NanolabGpt => unreachable!(),
        };

        // Guard rope_scaling: only null or {"rope_type": "default"} / {"type": "default"}.
        if let Some(rs) = root.field_opt("rope_scaling").map_err(shape_err)? {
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
                        return Err(OjasError::Unsupported {
                            op: OP,
                            detail: format!("unsupported rope_scaling: {kind:?}"),
                        });
                    }
                }
                _ => {
                    return Err(OjasError::Unsupported {
                        op: OP,
                        detail: "unsupported rope_scaling value".to_string(),
                    });
                }
            }
        }

        let vocab = count("vocab_size")?;
        let n_embd = count("hidden_size")?;
        let n_layer = count("num_hidden_layers")?;
        let n_head = count("num_attention_heads")?;
        let n_kv_head = opt_count("num_key_value_heads")?.unwrap_or(n_head);
        let head_dim = match opt_count("head_dim")? {
            Some(hd) => hd,
            None => {
                if n_head == 0 || !n_embd.is_multiple_of(n_head) {
                    return Err(OjasError::Shape {
                        op: OP,
                        detail: format!(
                            "hidden_size {n_embd} is not divisible by num_attention_heads {n_head}"
                        ),
                    });
                }
                n_embd / n_head
            }
        };
        let hidden = count("intermediate_size")?;
        let max_seq = count("max_position_embeddings")?;
        let rope_base = match root.field_opt("rope_theta").map_err(shape_err)? {
            None | Some(JsonValue::Null) => 10_000.0,
            Some(_) => root.get_f64("rope_theta").map_err(shape_err)?,
        };
        let rms_eps = match root.field_opt("rms_norm_eps").map_err(shape_err)? {
            None | Some(JsonValue::Null) => match arch {
                ModelArch::Qwen2 => 1e-6,
                _ => 1e-5,
            },
            Some(_) => root.get_f64("rms_norm_eps").map_err(shape_err)?,
        };
        let tie_embeddings = opt_bool("tie_word_embeddings")?.unwrap_or(false);

        let use_swa = opt_bool("use_sliding_window")?;
        let raw_window = opt_count("sliding_window")?;
        let window = match use_swa {
            Some(false) => None,
            Some(true) => {
                if let Some(mwl) = opt_count("max_window_layers")? {
                    if mwl < n_layer {
                        return Err(OjasError::Unsupported {
                            op: OP,
                            detail: format!(
                                "partial sliding window (max_window_layers {mwl} < num_hidden_layers {n_layer}) is not supported"
                            ),
                        });
                    }
                }
                raw_window
            }
            None => raw_window,
        };

        let spec = Self {
            arch,
            vocab,
            n_embd,
            n_layer,
            n_head,
            n_kv_head,
            head_dim,
            hidden,
            max_seq,
            rope_base,
            rms_eps,
            tie_embeddings,
            qk_norm: false,
            gated_attention: false,
            value_residual: false,
            qkv_bias,
            window,
        };
        spec.validate()?;
        Ok(spec)
    }
}

/// nanolab `_swiglu_hidden`: `int(2/3 * 4 * d)` rounded up to a multiple of 64.
pub fn swiglu_hidden(n_embd: usize) -> usize {
    let h = (2.0f64 / 3.0 * 4.0 * n_embd as f64) as usize;
    h.div_ceil(64) * 64
}

/// `ojas_core::backend_contract::RMS_NORM_EPS` is the nanolab default this module's presets use.
const _: () = assert!(RMS_NORM_EPS == 1e-6f32);

fn spec_error(detail: String) -> OjasError {
    OjasError::Shape {
        op: "ModelSpec::from_json",
        detail,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_match_nanolab_and_the_ci_spec() {
        let big = ModelSpec::nanolab_124m();
        assert_eq!(big.hidden, 2048);
        assert_eq!(big.q_width(), 768);
        assert_eq!(big.eps(), RMS_NORM_EPS);
        assert!(big.validate_for_training().is_ok());
        let tiny = ModelSpec::tiny();
        assert_eq!(tiny.hidden, 192);
        assert_eq!((tiny.n_head, tiny.head_dim, tiny.vocab), (4, 16, 256));
        assert!(tiny.validate_for_training().is_ok());
    }

    #[test]
    fn validation_refuses_each_bad_field() {
        let base = ModelSpec::tiny();
        let cases: Vec<(ModelSpec, &str)> = vec![
            (ModelSpec { n_layer: 0, ..base }, "n_layer"),
            (ModelSpec { vocab: 0, ..base }, "vocab"),
            (ModelSpec { max_seq: 0, ..base }, "max_seq"),
            (
                ModelSpec {
                    head_dim: 15,
                    ..base
                },
                "odd head_dim",
            ),
            (
                ModelSpec {
                    n_kv_head: 3,
                    ..base
                },
                "kv not dividing heads",
            ),
            (
                ModelSpec {
                    rope_base: f64::NAN,
                    ..base
                },
                "rope_base",
            ),
            (
                ModelSpec {
                    rms_eps: 0.0,
                    ..base
                },
                "eps",
            ),
            (
                ModelSpec {
                    rms_eps: 1e-60,
                    ..base
                },
                "eps underflows f32",
            ),
            (
                ModelSpec {
                    rms_eps: f64::INFINITY,
                    ..base
                },
                "eps inf",
            ),
            (
                ModelSpec {
                    vocab: usize::MAX,
                    ..base
                },
                "vocab overflow",
            ),
        ];
        for (spec, what) in cases {
            assert!(spec.validate().is_err(), "{what} accepted");
        }
        let untied = ModelSpec {
            tie_embeddings: false,
            ..base
        };
        assert!(untied.validate().is_ok());
        assert_eq!(
            ModelSpec::from_json(&untied.to_json().unwrap()).unwrap(),
            untied
        );
    }

    #[test]
    fn training_accepts_grouped_query_attention() {
        let gqa = ModelSpec {
            n_kv_head: 2,
            ..ModelSpec::tiny()
        };
        assert!(gqa.validate().is_ok());
        assert!(gqa.validate_for_training().is_ok());
        let not_a_divisor = ModelSpec {
            n_kv_head: 3,
            ..ModelSpec::tiny()
        };
        assert!(not_a_divisor.validate().is_err());
        assert!(not_a_divisor.validate_for_training().is_err());
    }

    /// What `ojas-oracle/python/export_init.py` writes (Python `json.dumps`).
    const ORACLE_STYLE: &str = r#"{"format": "ojas-spec-v1", "arch": "nanolab-gpt", "vocab": 256, "n_embd": 64, "n_layer": 2, "n_head": 4, "n_kv_head": 4, "head_dim": 16, "hidden": 192, "max_seq": 32, "rope_base": 10000.0, "rms_eps": 1e-06, "tie_embeddings": true, "qk_norm": true, "gated_attention": true, "value_residual": true}"#;

    #[test]
    fn json_round_trips_and_reads_the_oracle_style() {
        for spec in [ModelSpec::tiny(), ModelSpec::nanolab_124m()] {
            let text = spec.to_json().unwrap();
            assert_eq!(ModelSpec::from_json(&text).unwrap(), spec);
        }
        assert_eq!(
            ModelSpec::from_json(ORACLE_STYLE).unwrap(),
            ModelSpec::tiny()
        );
    }

    /// A window is written as `ojas-spec-v2` (v1 plus `window`) and read
    /// back; v1 refuses the key and v2 requires it.
    #[test]
    fn a_window_rides_in_spec_v2_and_v1_stays_byte_identical() {
        let v1 = ModelSpec::tiny().to_json().unwrap();
        assert!(v1.starts_with("{\"format\":\"ojas-spec-v1\""));
        assert!(!v1.contains("window"));
        let windowed = ModelSpec {
            window: Some(8),
            ..ModelSpec::tiny()
        };
        let v2 = windowed.to_json().unwrap();
        assert!(v2.starts_with("{\"format\":\"ojas-spec-v2\""), "{v2}");
        assert!(v2.ends_with(",\"window\":8}"), "{v2}");
        assert_eq!(ModelSpec::from_json(&v2).unwrap(), windowed);
        let v2_style = ORACLE_STYLE
            .replacen("ojas-spec-v1", "ojas-spec-v2", 1)
            .replacen("true}", "true, \"window\": 8}", 1);
        assert_eq!(ModelSpec::from_json(&v2_style).unwrap(), windowed);
        for (what, text) in [
            (
                "window in v1",
                ORACLE_STYLE.replacen("true}", "true, \"window\": 8}", 1),
            ),
            (
                "v2 without window",
                ORACLE_STYLE.replacen("ojas-spec-v1", "ojas-spec-v2", 1),
            ),
            (
                "window 0",
                v2_style.replacen("\"window\": 8", "\"window\": 0", 1),
            ),
            (
                "window float",
                v2_style.replacen("\"window\": 8", "\"window\": 8.0", 1),
            ),
            (
                "unknown format",
                ORACLE_STYLE.replacen("ojas-spec-v1", "ojas-spec-v3", 1),
            ),
        ] {
            assert!(ModelSpec::from_json(&text).is_err(), "{what} accepted");
        }
        let zero = ModelSpec {
            window: Some(0),
            ..ModelSpec::tiny()
        };
        assert!(zero.validate().is_err());
        assert!(zero.to_json().is_err());
        // A window of at least max_seq is full causal.
        let wide = ModelSpec {
            window: Some(32),
            ..ModelSpec::tiny()
        };
        assert_eq!(wide.attention_window(), None);
        assert_eq!(windowed.attention_window(), Some(8));
    }

    #[test]
    fn json_refuses_anything_off_schema() {
        let edits: &[(&str, &str, &str)] = &[
            (
                "unknown key",
                "\"vocab\": 256",
                "\"vocab\": 256, \"dropout\": 0.0",
            ),
            ("missing key", "\"max_seq\": 32, ", ""),
            (
                "duplicate key",
                "\"vocab\": 256",
                "\"vocab\": 256, \"vocab\": 256",
            ),
            ("format", "ojas-spec-v1", "ojas-spec-v9"),
            ("arch", "nanolab-gpt", "llama"),
            ("float count", "\"vocab\": 256", "\"vocab\": 256.0"),
            ("negative count", "\"n_layer\": 2", "\"n_layer\": -2"),
            ("string count", "\"n_layer\": 2", "\"n_layer\": \"2\""),
            ("null", "\"hidden\": 192", "\"hidden\": null"),
            ("nested", "\"hidden\": 192", "\"hidden\": [192]"),
            ("bool as int", "\"qk_norm\": true", "\"qk_norm\": 1"),
            ("no qk norm", "\"qk_norm\": true", "\"qk_norm\": false"),
            (
                "no gate",
                "\"gated_attention\": true",
                "\"gated_attention\": false",
            ),
            (
                "no value residual",
                "\"value_residual\": true",
                "\"value_residual\": false",
            ),
            ("zero eps", "1e-06", "0"),
            ("malformed number", "1e-06", "1e-"),
            ("leading zero", "\"vocab\": 256", "\"vocab\": 0256"),
            ("odd head_dim", "\"head_dim\": 16", "\"head_dim\": 15"),
            ("trailing text", "true}", "true} x"),
        ];
        for (what, from, to) in edits {
            let text = ORACLE_STYLE.replacen(from, to, 1);
            assert_ne!(text, ORACLE_STYLE, "{what}: edit did not apply");
            assert!(ModelSpec::from_json(&text).is_err(), "{what} accepted");
        }
        assert!(ModelSpec::from_json(&" ".repeat(MAX_SPEC_BYTES + 1)).is_err());
    }

    #[test]
    fn spec_v3_round_trips_for_standard_dense_architectures() {
        for spec in [
            ModelSpec::llama_tiny(),
            ModelSpec::qwen2_tiny(),
            ModelSpec::mistral_tiny(),
            ModelSpec {
                qk_norm: false,
                ..ModelSpec::tiny()
            },
        ] {
            let json = spec.to_json().unwrap();
            assert!(json.contains("\"format\":\"ojas-spec-v3\""), "{json}");
            assert_eq!(ModelSpec::from_json(&json).unwrap(), spec);
        }
    }

    #[test]
    fn hf_config_parses_llama_qwen2_and_mistral() {
        let llama_json = r#"{
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "vocab_size": 32000,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "hidden_act": "silu",
            "tie_word_embeddings": false,
            "attention_bias": false,
            "mlp_bias": false,
            "rope_scaling": null
        }"#;
        let llama = ModelSpec::from_hf_config_json(llama_json).unwrap();
        assert_eq!(llama.arch, ModelArch::Llama);
        assert_eq!(llama.head_dim, 16);
        assert!(!llama.qk_norm && !llama.gated_attention && !llama.value_residual);
        assert!(!llama.qkv_bias);
        assert!(!llama.tie_embeddings);
        assert_eq!(llama.window, None);

        let qwen2_json = r#"{
            "model_type": "qwen2",
            "vocab_size": 151936,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 1024,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "hidden_act": "silu",
            "tie_word_embeddings": true,
            "use_sliding_window": false
        }"#;
        let qwen2 = ModelSpec::from_hf_config_json(qwen2_json).unwrap();
        assert_eq!(qwen2.arch, ModelArch::Qwen2);
        assert!(qwen2.qkv_bias);
        assert!(qwen2.tie_embeddings);
        assert_eq!(qwen2.window, None);

        let mistral_json = r#"{
            "model_type": "mistral",
            "vocab_size": 32000,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "max_position_embeddings": 256,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "hidden_act": "silu",
            "tie_word_embeddings": false,
            "sliding_window": 32
        }"#;
        let mistral = ModelSpec::from_hf_config_json(mistral_json).unwrap();
        assert_eq!(mistral.arch, ModelArch::Mistral);
        assert!(!mistral.qkv_bias);
        assert_eq!(mistral.window, Some(32));
    }

    #[test]
    fn hf_config_fails_closed_on_unsupported_models_and_fields() {
        let base = r#"{
            "model_type": "llama",
            "vocab_size": 256,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0
        }"#;
        let cases: &[(&str, &str, &str)] = &[
            ("mixtral moe", "\"llama\"", "\"mixtral\""),
            ("qwen2_moe", "\"llama\"", "\"qwen2_moe\""),
            ("gpt2", "\"llama\"", "\"gpt2\""),
            (
                "gelu act",
                "\"rope_theta\": 10000.0",
                "\"rope_theta\": 10000.0, \"hidden_act\": \"gelu\"",
            ),
            (
                "mlp_bias true",
                "\"rope_theta\": 10000.0",
                "\"rope_theta\": 10000.0, \"mlp_bias\": true",
            ),
            (
                "llama attention_bias true",
                "\"rope_theta\": 10000.0",
                "\"rope_theta\": 10000.0, \"attention_bias\": true",
            ),
            (
                "yarn rope_scaling",
                "\"rope_theta\": 10000.0",
                "\"rope_theta\": 10000.0, \"rope_scaling\": {\"rope_type\": \"yarn\", \"factor\": 2.0}",
            ),
            (
                "unknown key",
                "\"rope_theta\": 10000.0",
                "\"rope_theta\": 10000.0, \"num_local_experts\": 8",
            ),
        ];
        for (what, from, to) in cases {
            let text = base.replacen(from, to, 1);
            let err = ModelSpec::from_hf_config_json(&text).unwrap_err();
            assert!(
                matches!(err, OjasError::Unsupported { .. }),
                "{what}: expected Unsupported, got {err:?}"
            );
        }
    }
}
