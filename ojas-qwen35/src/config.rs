//! `config.json` → the Qwen3.5 text tower this provider trains, or a refusal
//! that names the field.
//!
//! Two parsers read the same text, on purpose. tessl's
//! `Qwen35Config::from_config_json` stays the canonical constructor of the
//! model's shape (and keeps its own refusals); this module adds what a
//! training provider must refuse that tessl does not, or refuses only later:
//!
//! - **every key is known.** A key outside the tables below is refused by
//!   name. The tables say which keys are read, which must hold one value, and
//!   which do not touch the text tower's training step (and why);
//! - GDN value heads equal to key heads. tessl's own step does repeat key
//!   heads over value heads (its `qwen35_train` scope note), so the refusal
//!   is not tessl's: it is ojas's `Qwen35Spec` (one `gdn_heads` count), the
//!   Tape GDN path with no repeat, and the missing grouped torch golden;
//! - query heads a non-zero multiple of KV heads (tessl checks only inside
//!   `AttnTrainDims::validate`);
//! - `head_dim` and the GDN key dim the training kernels are compiled for,
//!   and a GDN value dim their tile divides;
//! - `attention_dropout` 0 (a training step with dropout is another step);
//! - `mamba_ssm_dtype` `float32` (tessl's GDN state is f32);
//! - the conv width tessl's `conv1d_silu` accepts (2..=8, `qwen35.rs`);
//! - `rope_parameters`: `rope_type` `default`, and the MRoPE fields tessl
//!   neither reads nor refuses. `mrope_section` is accepted only when its
//!   entries are positive and sum to `rotary_dim / 2`: then, on text-only
//!   input (one position stream copied to t, h and w), every rotary
//!   frequency's angle is `position * inv_freq` whichever stream the section
//!   assigns it to, interleaved or not, which is the plain partial RoPE tessl
//!   computes. Text-only is enforced per sequence by the Tape provider, which
//!   refuses a token id in [`Qwen35TextConfig::reserved_token_ids`] and a
//!   sequence longer than [`Qwen35TextConfig::max_position_embeddings`] before
//!   any work: [`Qwen35TextConfig::tape_spec`] carries both into
//!   `Qwen35Spec`, and `TapeStepProvider` reads them from there.
//!
//! Then both parsers' shapes are compared field by field; any disagreement is
//! refused.

use ojas_io::JsonLimits;

use crate::error::{Qwen35Error, Result};
use ojas_model::qwen35::{parse_hf_qwen_config, Qwen35Mixer, Qwen35Spec, QWEN_MAX_HIDDEN_LAYERS};

/// Which mixer a layer runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// The gated delta net (`"linear_attention"`).
    LinearAttention,
    /// Gated softmax attention (`"full_attention"`).
    FullAttention,
}

/// The MRoPE fields, as read. See the module docs for when they are accepted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mrope {
    /// `mrope_section`: rotary dims per position axis (text, height, width).
    pub section: Vec<u32>,
    /// `mrope_interleaved`, when the config sets it.
    pub interleaved: Option<bool>,
}

/// The text tower's shape and capability flags, validated against what the
/// training kernels implement. Built only by [`Qwen35TextConfig::from_json`].
#[derive(Clone, Debug)]
pub struct Qwen35TextConfig {
    /// Normalized model type (`"qwen3"` or `"qwen3_5_text"`).
    pub model_type: String,
    /// Model width (`hidden_size`).
    pub hidden: u32,
    /// MLP inner width (`intermediate_size`).
    pub intermediate: u32,
    /// Vocabulary size.
    pub vocab: u32,
    /// Mixer of each layer, in order.
    pub layers: Vec<LayerKind>,
    /// Whether attention layers use an interleaved output gate (`q_proj` is `2 * q_heads * head_dim`).
    pub attn_output_gate: bool,
    /// Whether `lm_head` is tied to `embed_tokens`.
    pub tie_word_embeddings: bool,
    /// Whether RMSNorm weights are zero-centered (`1 + w`, Qwen 3.5) or plain `w` (Qwen 3 dense).
    pub zero_centered_rmsnorm: bool,
    /// Gated delta net key heads (0 for pure dense models).
    pub gdn_key_heads: u32,
    /// Gated delta net value heads (0 for pure dense models).
    pub gdn_value_heads: u32,
    /// Gated delta net per-head key width (0 for pure dense models).
    pub gdn_key_dim: u32,
    /// Gated delta net per-head value width (0 for pure dense models).
    pub gdn_value_dim: u32,
    /// Causal conv kernel width of the gated delta net (0 for pure dense models).
    pub conv_kernel: u32,
    /// Full-attention query heads.
    pub q_heads: u32,
    /// Full-attention key/value heads.
    pub kv_heads: u32,
    /// Full-attention per-head width.
    pub head_dim: u32,
    /// `head_dim * partial_rotary_factor`.
    pub rotary_dim: u32,
    /// RoPE base frequency.
    pub rope_theta: f64,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f64,
    /// MRoPE settings, when the config has them.
    pub mrope: Option<Mrope>,
    /// Longest sequence the config declares; longer ones are refused.
    pub max_position_embeddings: Option<u64>,
    /// Where the tower's tensors live in the checkpoint:
    /// `"model.language_model."` under a `text_config`, `"model."` for a
    /// text-only config.
    pub tower_prefix: String,
    /// Vision special tokens the root config declares (`image_token_id`, ...).
    /// They switch transformers to multimodal positions, so a sequence
    /// holding one is refused.
    pub reserved_token_ids: Vec<(String, u32)>,
    #[cfg(target_os = "macos")]
    pub(crate) tessl: Option<tessl::qwen35_model::Qwen35Config>,
}

/// tessl's `conv1d_silu` refuses widths outside this range
/// (`tessl/src/qwen35.rs`, the `kernel_width must be 2..=8` check).
const CONV_KERNEL_RANGE: std::ops::RangeInclusive<u32> = 2..=8;

/// Upper bound on `num_hidden_layers` to prevent unbounded `layers` allocation
/// when `layer_types` is omitted in an untrusted config.
pub const MAX_HIDDEN_LAYERS: u32 = QWEN_MAX_HIDDEN_LAYERS;

/// GDN per-head key width the training kernels are compiled for.
const GDN_TRAIN_DK: u32 = 128;

/// GDN training tile width that `linear_value_head_dim` must divide.
const GDN_TRAIN_BV: u32 = 16;

/// Full-attention head width the training kernels are compiled for.
const ATTN_TRAIN_HEAD_DIM: u32 = 256;

#[cfg(target_os = "macos")]
const _: () = {
    assert!(GDN_TRAIN_DK == tessl::gdn_train::GDN_TRAIN_DK);
    assert!(GDN_TRAIN_DK == tessl::qwen35::GDN_KEY_DIM);
    assert!(GDN_TRAIN_BV == tessl::gdn_train::GDN_TRAIN_BV);
    assert!(ATTN_TRAIN_HEAD_DIM == tessl::attn_train::ATTN_TRAIN_HEAD_DIM);
};

fn cfg_err(detail: impl Into<String>) -> Qwen35Error {
    Qwen35Error::Config(detail.into())
}

/// Limits for the two Hugging Face JSON files this crate reads: `config.json`
/// nests three levels, and the 2B's `model.safetensors.index.json` is 64 KB.
const HF_JSON_LIMITS: JsonLimits = JsonLimits {
    max_depth: 32,
    max_input_bytes: 16 << 20,
    ..JsonLimits::DEFAULT
};

impl Qwen35TextConfig {
    /// Read `path` (a snapshot's `config.json`). A file over the 16 MiB JSON
    /// cap, a directory or a FIFO is refused before it is read.
    pub fn from_file(path: &std::path::Path) -> Result<Self> {
        // Bounded before it is a String: the HF byte cap is judged on the
        // file's length, not on text already resident (a refusal names the
        // path, both numbers and the cap).
        let text = ojas_io::read_regular_text(
            path,
            HF_JSON_LIMITS.max_input_bytes as u64,
            "JSON input limit",
        )
        .map_err(|e| {
            // A cap or UTF-8 refusal is a config refusal; a file that could not
            // be opened or read stays `Io`, which callers match on.
            if e.is_refusal() {
                Qwen35Error::Config(e.detail().to_string())
            } else {
                Qwen35Error::Io(e.detail().to_string())
            }
        })?;
        Self::from_json(&text).map_err(|e| match e {
            Qwen35Error::Config(d) => Qwen35Error::Config(format!("{}: {d}", path.display())),
            other => other,
        })
    }

    /// Parse and validate. Supports a `Qwen3_5ForConditionalGeneration`
    /// wrapper config (with `text_config`), a text-only `qwen3_5_text` config,
    /// or a pure dense `qwen3` (`Qwen3ForCausalLM`) config. Delegates allowlist
    /// and capability parsing to `ojas_model::qwen35::parse_hf_qwen_config`.
    pub fn from_json(text: &str) -> Result<Self> {
        let parsed = parse_hf_qwen_config(text, true).map_err(cfg_err)?;
        let spec = &parsed.spec;
        let has_gdn = spec.has_gdn();
        let is_qwen3_dense = parsed.model_type == "qwen3";

        let layers: Vec<LayerKind> = spec
            .layers
            .iter()
            .map(|m| match m {
                Qwen35Mixer::GatedDeltaNet => LayerKind::LinearAttention,
                Qwen35Mixer::Attention => LayerKind::FullAttention,
            })
            .collect();

        // Kernel-level constraints for Qwen 3.5 hybrid GDN + gated attention.
        if has_gdn {
            let gdn_key_dim = spec.gdn_key_dim as u32;
            if gdn_key_dim != GDN_TRAIN_DK {
                return Err(cfg_err(format!(
                    "text_config.linear_key_head_dim {gdn_key_dim} is not supported: the GDN kernels are compiled for {GDN_TRAIN_DK}"
                )));
            }
            let gdn_key_heads = spec.gdn_heads as u32;
            let gdn_value_heads = parsed.gdn_value_heads as u32;
            if gdn_value_heads != gdn_key_heads {
                return Err(cfg_err(format!(
                    "text_config.linear_num_value_heads {gdn_value_heads} != linear_num_key_heads {gdn_key_heads}: \
                     tessl's step can group GDN heads, but ojas's Qwen35Spec has a single GDN head count, \
                     its Tape GDN path does not repeat key heads over value heads, and no grouped torch golden \
                     exists, so value heads must equal key heads"
                )));
            }
            let gdn_value_dim = spec.gdn_value_dim as u32;
            if !gdn_value_dim.is_multiple_of(GDN_TRAIN_BV) {
                return Err(cfg_err(format!(
                    "text_config.linear_value_head_dim {gdn_value_dim} is not a multiple of {GDN_TRAIN_BV}, the GDN training tile"
                )));
            }
            let conv_kernel = spec.conv_width as u32;
            if !CONV_KERNEL_RANGE.contains(&conv_kernel) {
                return Err(cfg_err(format!(
                    "text_config.linear_conv_kernel_dim {conv_kernel} is outside {CONV_KERNEL_RANGE:?}, the widths conv1d_silu runs"
                )));
            }
        }

        let head_dim = spec.head_dim as u32;
        if !is_qwen3_dense && head_dim != ATTN_TRAIN_HEAD_DIM {
            return Err(cfg_err(format!(
                "text_config.head_dim {head_dim} is not supported: the Qwen 3.5 attention training kernels are compiled for {ATTN_TRAIN_HEAD_DIM}"
            )));
        }

        let mrope = parsed.mrope.map(|m| Mrope {
            section: m.section,
            interleaved: m.interleaved,
        });
        let rotary_dim = spec.rotary_dim as u32;
        if let Some(m) = &mrope {
            let sum: u64 = m.section.iter().map(|&n| u64::from(n)).sum();
            if sum != u64::from(rotary_dim / 2) {
                return Err(Qwen35Error::Unsupported {
                    what: format!(
                        "rope_parameters.mrope_section {:?} sums to {sum}, not rotary_dim / 2 = {}",
                        m.section,
                        rotary_dim / 2
                    ),
                    needs: "an MRoPE whose sections cover the rotary frequencies exactly; only then does \
                            text-only MRoPE equal the plain partial RoPE tessl computes"
                        .into(),
                });
            }
        }

        #[cfg(target_os = "macos")]
        let tessl_cfg = if !is_qwen3_dense {
            Some(
                tessl::qwen35_model::Qwen35Config::from_config_json(text)
                    .map_err(|e| cfg_err(format!("tessl: {e}")))?,
            )
        } else {
            None
        };

        let cfg = Self {
            model_type: parsed.model_type,
            hidden: spec.hidden as u32,
            intermediate: spec.intermediate as u32,
            vocab: spec.vocab as u32,
            layers,
            attn_output_gate: spec.attn_output_gate,
            tie_word_embeddings: spec.tie_word_embeddings,
            zero_centered_rmsnorm: spec.zero_centered_rmsnorm,
            gdn_key_heads: spec.gdn_heads as u32,
            gdn_value_heads: parsed.gdn_value_heads as u32,
            gdn_key_dim: spec.gdn_key_dim as u32,
            gdn_value_dim: spec.gdn_value_dim as u32,
            conv_kernel: spec.conv_width as u32,
            q_heads: spec.q_heads as u32,
            kv_heads: spec.kv_heads as u32,
            head_dim,
            rotary_dim,
            rope_theta: spec.rope_theta,
            rms_norm_eps: parsed.rms_norm_eps,
            mrope,
            max_position_embeddings: spec.max_positions.map(|n| n as u64),
            tower_prefix: parsed.tower_prefix,
            reserved_token_ids: parsed.reserved_token_pairs,
            #[cfg(target_os = "macos")]
            tessl: tessl_cfg,
        };
        #[cfg(target_os = "macos")]
        cfg.cross_check()?;
        Ok(cfg)
    }

    /// Every field tessl's parser also reads must be the same value.
    #[cfg(target_os = "macos")]
    fn cross_check(&self) -> Result<()> {
        let Some(t) = &self.tessl else {
            return Ok(());
        };
        let kinds: Vec<LayerKind> = t
            .layers
            .iter()
            .map(|k| match k {
                tessl::qwen35_model::LayerKind::LinearAttention => LayerKind::LinearAttention,
                tessl::qwen35_model::LayerKind::FullAttention => LayerKind::FullAttention,
            })
            .collect();
        let pairs: [(&str, String, String); 14] = [
            ("hidden_size", t.hidden.to_string(), self.hidden.to_string()),
            (
                "intermediate_size",
                t.intermediate.to_string(),
                self.intermediate.to_string(),
            ),
            ("vocab_size", t.vocab.to_string(), self.vocab.to_string()),
            (
                "layer_types",
                format!("{kinds:?}"),
                format!("{:?}", self.layers),
            ),
            (
                "linear_num_key_heads",
                t.gdn.k_heads().to_string(),
                self.gdn_key_heads.to_string(),
            ),
            (
                "linear_num_value_heads",
                t.gdn.v_heads().to_string(),
                self.gdn_value_heads.to_string(),
            ),
            (
                "linear_value_head_dim",
                t.gdn.v_dim().to_string(),
                self.gdn_value_dim.to_string(),
            ),
            (
                "linear_conv_kernel_dim",
                t.conv_kernel.to_string(),
                self.conv_kernel.to_string(),
            ),
            (
                "num_attention_heads",
                t.attn.q_heads().to_string(),
                self.q_heads.to_string(),
            ),
            (
                "num_key_value_heads",
                t.attn.kv_heads().to_string(),
                self.kv_heads.to_string(),
            ),
            (
                "head_dim",
                t.attn.head_dim().to_string(),
                self.head_dim.to_string(),
            ),
            (
                "rotary_dim",
                t.rotary_dim.to_string(),
                self.rotary_dim.to_string(),
            ),
            (
                "rope_theta (f32)",
                t.rope_theta.to_string(),
                (self.rope_theta as f32).to_string(),
            ),
            (
                "rms_norm_eps (f32)",
                t.rms_norm_eps.to_string(),
                (self.rms_norm_eps as f32).to_string(),
            ),
        ];
        for (name, theirs, ours) in pairs {
            if theirs != ours {
                return Err(cfg_err(format!(
                    "{name}: tessl reads {theirs}, ojas-qwen35 reads {ours}; refusing a config the two parsers disagree on"
                )));
            }
        }
        Ok(())
    }

    /// Parameters (elements) of the text tower: what f32 masters, a gradient
    /// bank and each AdamW moment hold.
    pub fn parameter_count(&self) -> u64 {
        crate::names::tower_tensors(self)
            .iter()
            .map(|t| t.numel() as u64)
            .sum()
    }

    /// The same tower as ojas-model's [`Qwen35Spec`], for the hybrid graph
    /// on `ojas_autograd::Tape` (`ojas_model::qwen35`). This parser stays
    /// the one reader of `config.json`; the spec is built from what it
    /// validated (GDN value heads equal key heads; query heads a multiple of
    /// KV heads; text-only MRoPE, which is plain partial RoPE).
    pub fn tape_spec(&self) -> Qwen35Spec {
        let n = |v: u32| v as usize;
        Qwen35Spec {
            vocab: n(self.vocab),
            hidden: n(self.hidden),
            intermediate: n(self.intermediate),
            layers: self
                .layers
                .iter()
                .map(|k| match k {
                    LayerKind::LinearAttention => Qwen35Mixer::GatedDeltaNet,
                    LayerKind::FullAttention => Qwen35Mixer::Attention,
                })
                .collect(),
            q_heads: n(self.q_heads),
            kv_heads: n(self.kv_heads),
            head_dim: n(self.head_dim),
            rotary_dim: n(self.rotary_dim),
            rope_theta: self.rope_theta,
            gdn_heads: n(self.gdn_key_heads),
            gdn_key_dim: n(self.gdn_key_dim),
            gdn_value_dim: n(self.gdn_value_dim),
            conv_width: n(self.conv_kernel),
            eps: self.rms_norm_eps as f32,
            max_positions: self
                .max_position_embeddings
                .map(|n| usize::try_from(n).unwrap_or(usize::MAX)),
            reserved_token_ids: self.reserved_token_ids.iter().map(|(_, id)| *id).collect(),
            attn_output_gate: self.attn_output_gate,
            tie_word_embeddings: self.tie_word_embeddings,
            zero_centered_rmsnorm: self.zero_centered_rmsnorm,
        }
    }

    /// An exact, readable one-line statement of the shape, stored in every
    /// state file so a checkpoint is never loaded into another shape.
    pub fn canonical_summary(&self) -> String {
        let layers: String = self
            .layers
            .iter()
            .map(|k| match k {
                LayerKind::LinearAttention => 'L',
                LayerKind::FullAttention => 'F',
            })
            .collect();
        format!(
            "{};hidden={};intermediate={};vocab={};layers={layers};gdn={}k/{}v/{}kd/{}vd/conv{};\
             attn={}q/{}kv/{}d;rotary={};theta={};eps={};mrope={:?};prefix={}",
            self.model_type,
            self.hidden,
            self.intermediate,
            self.vocab,
            self.gdn_key_heads,
            self.gdn_value_heads,
            self.gdn_key_dim,
            self.gdn_value_dim,
            self.conv_kernel,
            self.q_heads,
            self.kv_heads,
            self.head_dim,
            self.rotary_dim,
            self.rope_theta,
            self.rms_norm_eps,
            self.mrope,
            self.tower_prefix
        )
    }
}
