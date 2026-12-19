//! Native Metal 4 GPU Whisper inference & word-level timestamp engine.
//!
//! Runs the full Whisper pipeline on Apple Silicon GPU with zero Python:
//!
//! 1. **GPU Log-Mel Spectrogram** (`whisper_kernels::log_mel_spectrogram_f32`):
//!    400-pt periodic Hann DFT power spectrum + Slaney filterbank (80 or 128 bins)
//!    + dynamic-range log10 normalization.
//! 2. **GPU Audio Encoder** (inside `GpuRuntime::async_scope` for zero mid-step host wait):
//!    `Conv1d(k=3, s=1, p=1) + erf GELU -> Conv1d(k=3, s=2, p=1) + erf GELU -> +pos`
//!    -> `encoder_layers` pre-norm Transformer blocks (`LayerNorm -> Q/K/V -> FlashAttention-2 -> Out -> FFN`)
//!    -> final `LayerNorm` -> precomputed per-layer cross-attention `K_cross / V_cross` cache.
//! 3. **GPU Autoregressive Decoder**:
//!    `Token + Learned Pos Embedding` -> `decoder_layers` pre-norm Transformer blocks
//!    (causal self-attention with GPU KV cache via `nn::kv_store_timestep_pair` +
//!    `nn::flash_attn_rows` for prefill / `nn::flash_attn_decode_values` for decode;
//!    cross-attention via `whisper_kernels::cross_attn_h64_*` against precomputed `K_cross/V_cross`;
//!    FFN with exact erf GELU) -> final `LayerNorm` -> tied LM head.
//! 4. **Word-Level Timestamps**:
//!    Single batched teacher-forced pass over decoded text tokens extracting only the
//!    configured alignment heads in-pass via `CrossAttnAlign`, followed by GPU
//!    z-score + 1D median filter + head mean (`whisper_kernels::align_zscore_median_mean_f32`),
//!    exact DTW (`whisper_align::dtw`), and punctuation/anomaly alignment
//!    (`whisper_align::align_words`).
//!
//! Supports four linear precision modes (`F32`, `Bf16`, `F16`, `Int8`), loading
//! HuggingFace `F32`, `F16`, or `BF16` single-file or sharded `.safetensors`
//! checkpoints directly onto GPU with zero weight permutation.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::io::json::{JsonNumber, JsonValue};

use crate::bert;
use crate::config_json;
use crate::embedgemma2::{encoder_attn, encoder_attn_bf16_out, EncoderAttnDims};
use crate::gemm::{
    cast_f32_to_bf16_into, cast_f32_to_f16_into, gemm_nt_bf16, gemm_nt_bf16_bias, gemm_nt_f16, gemm_nt_f16_bias,
    gemm_nt_f32, GemmBackend,
};
use crate::nn::{self, AttnDims, DecodeScratch};
use crate::runtime::GpuRuntime;
use crate::safetensors::{CheckpointView, TensorSource};
use crate::tensor::{f32_to_bf16_bits, f32_to_f16_bits, DType, GpuBuffer, HostMapping, Tensor};
use crate::whisper_align::{
    self, align_words, resolve_alignment_heads, AlignOptions, TranscriptSegment, WordTimestamp, DEFAULT_MEDFILT_WIDTH,
};
use crate::whisper_kernels::{
    self, align_zscore_median_mean_f32, bias_gelu_erf_cast_bf16, bias_gelu_erf_cast_f16, bias_gelu_erf_f32,
    conv1d_im2col_k3_bf16, conv1d_im2col_k3_f16, conv1d_im2col_k3_f32, conv1d_k3_out_len, cross_attn_h64_bf16,
    cross_attn_h64_f16, cross_attn_h64_f32, embed_token_pos_f32, layer_norm_cast_bf16, layer_norm_cast_f16,
    layer_norm_f32, log_mel_spectrogram_f32, residual_add_f32, Conv1dInputLayout, CrossAttnAlign,
    WHISPER_ALIGN_SKIP_HEAD, WHISPER_HEAD_DIM, WHISPER_MAX_MEDFILT_WIDTH,
};
use crate::whisper_mel::{
    self, load_audio_16k, periodic_hann_window_f32, prepare_chunk_padded_30s, slaney_mel_filterbank_f32,
    validate_pcm_finite, CHUNK_SAMPLES, HOP_LENGTH, N_FFT, N_FRAMES, SAMPLE_RATE,
};
use crate::whisper_tok::WhisperTokenizer;

const BACKEND: GemmBackend = GemmBackend::TensorOps;

/// Maximum encoder or decoder layers accepted by [`WhisperConfig::validate`].
pub const MAX_LAYERS: u32 = 256;
/// Maximum `max_source_positions` accepted by [`WhisperConfig::validate`].
pub const MAX_SOURCE_POSITIONS: u32 = 8192;
/// Maximum `max_target_positions` accepted by [`WhisperConfig::validate`].
pub const MAX_TARGET_POSITIONS: u32 = 4096;
/// Standard Whisper LayerNorm epsilon (PyTorch `nn.LayerNorm` default).
pub const DEFAULT_LAYER_NORM_EPS: f32 = 1e-5;

// ---------------------------------------------------------------------------
// Precision
// ---------------------------------------------------------------------------

/// Linear-layer precision for [`WhisperModel`].
///
/// LayerNorm, residual stream, softmax/attention accumulation, and log-mel
/// preprocessing stay in f32 in every mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WhisperPrecision {
    /// Exact f32 weights and GEMMs (reference oracle).
    F32,
    /// BFloat16 weights and MPP TensorOps bf16 GEMMs (f32 accumulation) + bf16 attention.
    Bf16,
    /// IEEE float16 weights and MPP TensorOps f16 GEMMs (f32 accumulation) + f16 cross-attention.
    F16,
    /// W8A8 per-column quantized int8 weights and per-row dynamic int8 activations via `i8_pipeline`.
    Int8,
}

impl WhisperPrecision {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" | "float32" => Ok(Self::F32),
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "f16" | "fp16" | "float16" => Ok(Self::F16),
            "i8" | "int8" | "w8a8" => Ok(Self::Int8),
            other => Err(format!(
                "unknown Whisper precision {other:?}; expected one of f32, bf16, f16, i8"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::Int8 => "i8",
        }
    }
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Whisper architecture and generation parameters parsed from HuggingFace
/// `config.json` (and optional `generation_config.json`).
#[derive(Clone, Debug, PartialEq)]
pub struct WhisperConfig {
    pub d_model: u32,
    pub encoder_layers: u32,
    pub decoder_layers: u32,
    pub encoder_attention_heads: u32,
    pub decoder_attention_heads: u32,
    pub encoder_ffn_dim: u32,
    pub decoder_ffn_dim: u32,
    pub num_mel_bins: u32,
    pub max_source_positions: u32,
    pub max_target_positions: u32,
    pub vocab_size: u32,
    pub layer_norm_eps: f32,
    /// Decoder `(layer_idx, head_idx)` pairs used for word-level timestamp DTW alignment.
    pub alignment_heads: Vec<(usize, usize)>,
    /// Token IDs suppressed at every decoding step (from `generation_config.json`, if present).
    pub suppress_tokens: Vec<u32>,
    /// Token IDs suppressed on the first generated token (`begin_suppress_tokens`).
    pub begin_suppress_tokens: Vec<u32>,
    /// Language code -> token ID overrides from `generation_config.json`, if present.
    pub lang_to_id: BTreeMap<String, u32>,
    pub decoder_start_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub no_timestamps_token_id: Option<u32>,
    pub max_initial_timestamp_index: u32,
}

impl WhisperConfig {
    /// Preset matching `openai/whisper-tiny` (multilingual, 80 mel bins).
    pub fn tiny() -> Self {
        let mut cfg = Self {
            d_model: 384,
            encoder_layers: 4,
            decoder_layers: 4,
            encoder_attention_heads: 6,
            decoder_attention_heads: 6,
            encoder_ffn_dim: 1536,
            decoder_ffn_dim: 1536,
            num_mel_bins: 80,
            max_source_positions: 1500,
            max_target_positions: 448,
            vocab_size: 51865,
            layer_norm_eps: DEFAULT_LAYER_NORM_EPS,
            alignment_heads: Vec::new(),
            suppress_tokens: Vec::new(),
            begin_suppress_tokens: vec![220, 50257],
            lang_to_id: BTreeMap::new(),
            decoder_start_token_id: Some(50258),
            eos_token_id: Some(50257),
            no_timestamps_token_id: Some(50363),
            max_initial_timestamp_index: 50,
        };
        cfg.alignment_heads = whisper_align::alignment_heads_for_dims(
            cfg.decoder_layers as usize,
            cfg.decoder_attention_heads as usize,
            cfg.d_model as usize,
            cfg.vocab_size as usize,
        );
        cfg
    }

    /// Preset matching `openai/whisper-small` (multilingual, 80 mel bins).
    pub fn small() -> Self {
        let mut cfg = Self {
            d_model: 768,
            encoder_layers: 12,
            decoder_layers: 12,
            encoder_attention_heads: 12,
            decoder_attention_heads: 12,
            encoder_ffn_dim: 3072,
            decoder_ffn_dim: 3072,
            num_mel_bins: 80,
            max_source_positions: 1500,
            max_target_positions: 448,
            vocab_size: 51865,
            layer_norm_eps: DEFAULT_LAYER_NORM_EPS,
            alignment_heads: Vec::new(),
            suppress_tokens: Vec::new(),
            begin_suppress_tokens: vec![220, 50257],
            lang_to_id: BTreeMap::new(),
            decoder_start_token_id: Some(50258),
            eos_token_id: Some(50257),
            no_timestamps_token_id: Some(50363),
            max_initial_timestamp_index: 50,
        };
        cfg.alignment_heads = whisper_align::alignment_heads_for_dims(
            cfg.decoder_layers as usize,
            cfg.decoder_attention_heads as usize,
            cfg.d_model as usize,
            cfg.vocab_size as usize,
        );
        cfg
    }

    /// Preset matching `openai/whisper-large-v3-turbo` (128 mel bins, 32 enc / 4 dec layers).
    pub fn large_v3_turbo() -> Self {
        let mut cfg = Self {
            d_model: 1280,
            encoder_layers: 32,
            decoder_layers: 4,
            encoder_attention_heads: 20,
            decoder_attention_heads: 20,
            encoder_ffn_dim: 5120,
            decoder_ffn_dim: 5120,
            num_mel_bins: 128,
            max_source_positions: 1500,
            max_target_positions: 448,
            vocab_size: 51866,
            layer_norm_eps: DEFAULT_LAYER_NORM_EPS,
            alignment_heads: Vec::new(),
            suppress_tokens: Vec::new(),
            begin_suppress_tokens: vec![220, 50257],
            lang_to_id: BTreeMap::new(),
            decoder_start_token_id: Some(50258),
            eos_token_id: Some(50257),
            no_timestamps_token_id: Some(50364),
            max_initial_timestamp_index: 50,
        };
        cfg.alignment_heads = whisper_align::alignment_heads_for_dims(
            cfg.decoder_layers as usize,
            cfg.decoder_attention_heads as usize,
            cfg.d_model as usize,
            cfg.vocab_size as usize,
        );
        cfg
    }

    pub fn head_dim(&self) -> u32 {
        self.d_model.checked_div(self.encoder_attention_heads).unwrap_or(0)
    }

    /// Parse HuggingFace `config.json` (and optionally merge `generation_config.json`).
    pub fn from_config_json(config_text: &str, generation_config_text: Option<&str>) -> Result<Self, String> {
        let c = config_json::parse_object(config_text)?;
        if let Some(mt) = config_json::string(&c, "model_type")? {
            if mt != "whisper" {
                return Err(format!("config.json: model_type must be \"whisper\", got {mt:?}"));
            }
        }
        if let Some(act) = config_json::string(&c, "activation_function")? {
            if act != "gelu" {
                return Err(format!(
                    "config.json: activation_function must be \"gelu\", got {act:?}"
                ));
            }
        }
        if config_json::flag(&c, "scale_embedding")? == Some(true) {
            return Err("config.json: scale_embedding=true is not supported".into());
        }
        if config_json::flag(&c, "apply_spec_augment")? == Some(true) {
            // Training-only flag; harmless at inference, no-op.
        }
        let uint = |k: &str| config_json::uint(&c, k);
        let d_model = uint("d_model")?;
        let encoder_layers = uint("encoder_layers")?;
        let decoder_layers = uint("decoder_layers")?;
        let encoder_attention_heads = uint("encoder_attention_heads")?;
        let decoder_attention_heads = uint("decoder_attention_heads")?;
        let encoder_ffn_dim = uint("encoder_ffn_dim")?;
        let decoder_ffn_dim = uint("decoder_ffn_dim")?;
        let num_mel_bins = match c.get("num_mel_bins") {
            Some(_) => uint("num_mel_bins")?,
            None => 80,
        };
        let max_source_positions = match c.get("max_source_positions") {
            Some(_) => uint("max_source_positions")?,
            None => 1500,
        };
        let max_target_positions = match c.get("max_target_positions") {
            Some(_) => uint("max_target_positions")?,
            None => 448,
        };
        let vocab_size = uint("vocab_size")?;
        let layer_norm_eps = match c.get("layer_norm_eps") {
            Some(v) => config_json::f32_field(v, "layer_norm_eps")?,
            None => DEFAULT_LAYER_NORM_EPS,
        };
        let decoder_start_token_id = opt_uint(&c, "decoder_start_token_id", "config.json")?;
        let eos_token_id = opt_uint(&c, "eos_token_id", "config.json")?;
        let mut suppress_tokens = opt_uint_array(&c, "suppress_tokens", "config.json")?.unwrap_or_default();
        let mut begin_suppress_tokens = opt_uint_array(&c, "begin_suppress_tokens", "config.json")?.unwrap_or_default();
        let mut lang_to_id = BTreeMap::new();
        let mut no_timestamps_token_id = None;
        let mut max_initial_timestamp_index = 50u32;

        if let Some(gen_text) = generation_config_text {
            let g = config_json::parse_object(gen_text)
                .map_err(|e| format!("generation_config.json: {}", e.trim_start_matches("config.json: ")))?;
            if let Some(st) = opt_uint_array(&g, "suppress_tokens", "generation_config.json")? {
                suppress_tokens = st;
            }
            if let Some(bst) = opt_uint_array(&g, "begin_suppress_tokens", "generation_config.json")? {
                begin_suppress_tokens = bst;
            }
            if let Some(nt) = opt_uint(&g, "no_timestamps_token_id", "generation_config.json")? {
                no_timestamps_token_id = Some(nt);
            }
            if let Some(mi) = opt_uint(&g, "max_initial_timestamp_index", "generation_config.json")? {
                max_initial_timestamp_index = mi;
            }
            if let Some(JsonValue::Object(map)) = g.get("lang_to_id") {
                for (k, v) in map {
                    let JsonValue::Number(JsonNumber::U64(id)) = v else {
                        return Err(format!(
                            "generation_config.json: lang_to_id[{k:?}] must be a non-negative integer"
                        ));
                    };
                    let id = u32::try_from(*id)
                        .map_err(|_| format!("generation_config.json: lang_to_id[{k:?}] = {id} exceeds u32"))?;
                    lang_to_id.insert(k.clone(), id);
                }
            } else if let Some(v) = g.get("lang_to_id") {
                if !matches!(v, JsonValue::Null) {
                    return Err(format!(
                        "generation_config.json: lang_to_id must be an object, got {v:?}"
                    ));
                }
            }
        }

        let alignment_heads = resolve_alignment_heads(
            None,
            generation_config_text,
            decoder_layers as usize,
            decoder_attention_heads as usize,
            d_model as usize,
            vocab_size as usize,
        )?;

        let cfg = Self {
            d_model,
            encoder_layers,
            decoder_layers,
            encoder_attention_heads,
            decoder_attention_heads,
            encoder_ffn_dim,
            decoder_ffn_dim,
            num_mel_bins,
            max_source_positions,
            max_target_positions,
            vocab_size,
            layer_norm_eps,
            alignment_heads,
            suppress_tokens,
            begin_suppress_tokens,
            lang_to_id,
            decoder_start_token_id,
            eos_token_id,
            no_timestamps_token_id,
            max_initial_timestamp_index,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Read `config.json` (and optional `generation_config.json`) from a HuggingFace model directory.
    pub fn from_dir(model_dir: &Path) -> Result<Self, String> {
        let cfg_path = model_dir.join("config.json");
        let cfg_text = config_json::read_file(&cfg_path)?;
        let gen_path = model_dir.join("generation_config.json");
        let gen_text = match std::fs::symlink_metadata(&gen_path) {
            Ok(_) => Some(config_json::read_file(&gen_path)?),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(format!("{}: {e}", gen_path.display())),
        };
        Self::from_config_json(&cfg_text, gen_text.as_deref()).map_err(|e| format!("{}: {e}", model_dir.display()))
    }

    /// Fail-closed validation of every dimension, head dim, epsilon, and alignment head.
    pub fn validate(&self) -> Result<(), String> {
        for (k, v) in [
            ("d_model", self.d_model),
            ("encoder_layers", self.encoder_layers),
            ("decoder_layers", self.decoder_layers),
            ("encoder_attention_heads", self.encoder_attention_heads),
            ("decoder_attention_heads", self.decoder_attention_heads),
            ("encoder_ffn_dim", self.encoder_ffn_dim),
            ("decoder_ffn_dim", self.decoder_ffn_dim),
            ("num_mel_bins", self.num_mel_bins),
            ("max_source_positions", self.max_source_positions),
            ("max_target_positions", self.max_target_positions),
            ("vocab_size", self.vocab_size),
        ] {
            if v == 0 {
                return Err(format!("WhisperConfig: {k} must be non-zero"));
            }
        }
        if self.encoder_layers > MAX_LAYERS {
            return Err(format!(
                "WhisperConfig: encoder_layers {} exceeds cap {MAX_LAYERS}",
                self.encoder_layers
            ));
        }
        if self.decoder_layers > MAX_LAYERS {
            return Err(format!(
                "WhisperConfig: decoder_layers {} exceeds cap {MAX_LAYERS}",
                self.decoder_layers
            ));
        }
        if self.max_source_positions > MAX_SOURCE_POSITIONS {
            return Err(format!(
                "WhisperConfig: max_source_positions {} exceeds cap {MAX_SOURCE_POSITIONS}",
                self.max_source_positions
            ));
        }
        if self.max_target_positions > MAX_TARGET_POSITIONS {
            return Err(format!(
                "WhisperConfig: max_target_positions {} exceeds cap {MAX_TARGET_POSITIONS}",
                self.max_target_positions
            ));
        }
        if !self.d_model.is_multiple_of(self.encoder_attention_heads)
            || self.d_model / self.encoder_attention_heads != WHISPER_HEAD_DIM
        {
            return Err(format!(
                "WhisperConfig: encoder head_dim must be {WHISPER_HEAD_DIM} (got d_model={}, heads={})",
                self.d_model, self.encoder_attention_heads
            ));
        }
        if !self.d_model.is_multiple_of(self.decoder_attention_heads)
            || self.d_model / self.decoder_attention_heads != WHISPER_HEAD_DIM
        {
            return Err(format!(
                "WhisperConfig: decoder head_dim must be {WHISPER_HEAD_DIM} (got d_model={}, heads={})",
                self.d_model, self.decoder_attention_heads
            ));
        }
        if !(self.layer_norm_eps.is_finite() && self.layer_norm_eps > 0.0) {
            return Err(format!(
                "WhisperConfig: layer_norm_eps must be finite and positive, got {}",
                self.layer_norm_eps
            ));
        }
        if self.num_mel_bins.checked_mul(3).is_none() || self.d_model.checked_mul(3).is_none() {
            return Err("WhisperConfig: conv1d im2col column width overflows u32".into());
        }
        let mut seen = BTreeSet::new();
        for &(layer, head) in &self.alignment_heads {
            if layer >= self.decoder_layers as usize || head >= self.decoder_attention_heads as usize {
                return Err(format!(
                    "WhisperConfig: alignment head ({layer}, {head}) out of bounds for {} layers x {} heads",
                    self.decoder_layers, self.decoder_attention_heads
                ));
            }
            if !seen.insert((layer, head)) {
                return Err(format!("WhisperConfig: duplicate alignment head ({layer}, {head})"));
            }
        }
        Ok(())
    }
}

fn opt_uint(c: &JsonValue, k: &str, file: &str) -> Result<Option<u32>, String> {
    match c.get(k) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Number(JsonNumber::U64(n))) => u32::try_from(*n)
            .map(Some)
            .map_err(|_| format!("{file}: {k} = {n} exceeds u32")),
        Some(v) => Err(format!("{file}: {k} must be a non-negative integer, got {v:?}")),
    }
}

fn opt_uint_array(c: &JsonValue, k: &str, file: &str) -> Result<Option<Vec<u32>>, String> {
    match c.get(k) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for (i, item) in arr.iter().enumerate() {
                match item {
                    JsonValue::Number(JsonNumber::U64(n)) => {
                        let id = u32::try_from(*n).map_err(|_| format!("{file}: {k}[{i}] = {n} exceeds u32"))?;
                        out.push(id);
                    }
                    other => {
                        return Err(format!(
                            "{file}: {k}[{i}] must be a non-negative integer, got {other:?}"
                        ))
                    }
                }
            }
            Ok(Some(out))
        }
        Some(v) => Err(format!("{file}: {k} must be an array, got {v:?}")),
    }
}

// ---------------------------------------------------------------------------
// Host weight structs (for synthetic tests, benchmarks, and from_weights)
// ---------------------------------------------------------------------------

/// Host-side LayerNorm parameters (`[d_model]` each).
#[derive(Clone, Debug)]
pub struct LayerNormWeights {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

/// Host-side linear projection (`weight: [out_features, in_features]`, optional `bias: [out_features]`).
#[derive(Clone, Debug)]
pub struct LinearHostWeights {
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

/// Host-side Whisper encoder block weights.
#[derive(Clone, Debug)]
pub struct WhisperEncoderLayerWeights {
    pub self_attn_ln: LayerNormWeights,
    pub q_proj: LinearHostWeights,
    pub k_proj: LinearHostWeights,
    pub v_proj: LinearHostWeights,
    pub out_proj: LinearHostWeights,
    pub final_ln: LayerNormWeights,
    pub fc1: LinearHostWeights,
    pub fc2: LinearHostWeights,
}

/// Host-side Whisper decoder block weights.
#[derive(Clone, Debug)]
pub struct WhisperDecoderLayerWeights {
    pub self_attn_ln: LayerNormWeights,
    pub self_q_proj: LinearHostWeights,
    pub self_k_proj: LinearHostWeights,
    pub self_v_proj: LinearHostWeights,
    pub self_out_proj: LinearHostWeights,
    pub cross_attn_ln: LayerNormWeights,
    pub cross_q_proj: LinearHostWeights,
    pub cross_k_proj: LinearHostWeights,
    pub cross_v_proj: LinearHostWeights,
    pub cross_out_proj: LinearHostWeights,
    pub final_ln: LayerNormWeights,
    pub fc1: LinearHostWeights,
    pub fc2: LinearHostWeights,
}

/// Complete host-side Whisper weights for [`WhisperModel::from_weights`].
#[derive(Clone, Debug)]
pub struct WhisperHostWeights {
    /// `[d_model, num_mel_bins * 3]` (PyTorch `[C_out, C_in, 3]` flattened) + `[d_model]` bias.
    pub conv1: LinearHostWeights,
    /// `[d_model, d_model * 3]` (PyTorch `[C_out, C_in, 3]` flattened) + `[d_model]` bias.
    pub conv2: LinearHostWeights,
    /// `[max_source_positions, d_model]`.
    pub enc_embed_positions: Vec<f32>,
    pub enc_layers: Vec<WhisperEncoderLayerWeights>,
    pub enc_ln: LayerNormWeights,
    /// `[vocab_size, d_model]`.
    pub dec_embed_tokens: Vec<f32>,
    /// `[max_target_positions, d_model]`.
    pub dec_embed_positions: Vec<f32>,
    pub dec_layers: Vec<WhisperDecoderLayerWeights>,
    pub dec_ln: LayerNormWeights,
    /// Optional untied LM head `[vocab_size, d_model]`; `None` ties to `dec_embed_tokens`.
    pub proj_out: Option<Vec<f32>>,
}

impl WhisperHostWeights {
    /// Generate a deterministic, well-scaled synthetic Whisper checkpoint from `seed`.
    pub fn synthetic(cfg: &WhisperConfig, seed: u64) -> Result<Self, String> {
        cfg.validate()?;
        struct SynthRng(u64);
        impl SynthRng {
            fn next_unit(&mut self) -> f32 {
                self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^= z >> 31;
                ((z >> 40) as f32) / 8_388_608.0 - 1.0
            }
            fn fill_scaled(&mut self, n: usize, scale: f32) -> Vec<f32> {
                (0..n).map(|_| self.next_unit() * scale).collect()
            }
            fn make_ln(&mut self, d: usize) -> LayerNormWeights {
                LayerNormWeights {
                    weight: (0..d).map(|_| 1.0 + self.next_unit() * 0.05).collect(),
                    bias: self.fill_scaled(d, 0.02),
                }
            }
            fn make_lin(&mut self, out_f: usize, in_f: usize, with_bias: bool) -> LinearHostWeights {
                let scale = 0.5 / (in_f as f32).sqrt();
                LinearHostWeights {
                    weight: self.fill_scaled(out_f * in_f, scale),
                    bias: if with_bias {
                        Some(self.fill_scaled(out_f, 0.02))
                    } else {
                        None
                    },
                }
            }
        }
        let mut rng = SynthRng(seed ^ 0x9e37_79b9_7f4a_7c15);

        let d = cfg.d_model as usize;
        let mels = cfg.num_mel_bins as usize;
        let enc_ffn = cfg.encoder_ffn_dim as usize;
        let dec_ffn = cfg.decoder_ffn_dim as usize;
        let src_pos = cfg.max_source_positions as usize;
        let tgt_pos = cfg.max_target_positions as usize;
        let vocab = cfg.vocab_size as usize;

        let conv1 = rng.make_lin(d, mels * 3, true);
        let conv2 = rng.make_lin(d, d * 3, true);
        let enc_embed_positions = rng.fill_scaled(src_pos * d, 0.05);
        let mut enc_layers = Vec::with_capacity(cfg.encoder_layers as usize);
        for _ in 0..cfg.encoder_layers {
            enc_layers.push(WhisperEncoderLayerWeights {
                self_attn_ln: rng.make_ln(d),
                q_proj: rng.make_lin(d, d, true),
                k_proj: rng.make_lin(d, d, false),
                v_proj: rng.make_lin(d, d, true),
                out_proj: rng.make_lin(d, d, true),
                final_ln: rng.make_ln(d),
                fc1: rng.make_lin(enc_ffn, d, true),
                fc2: rng.make_lin(d, enc_ffn, true),
            });
        }
        let enc_ln = rng.make_ln(d);

        let dec_embed_tokens = rng.fill_scaled(vocab * d, 0.08);
        let dec_embed_positions = rng.fill_scaled(tgt_pos * d, 0.05);
        let mut dec_layers = Vec::with_capacity(cfg.decoder_layers as usize);
        for _ in 0..cfg.decoder_layers {
            dec_layers.push(WhisperDecoderLayerWeights {
                self_attn_ln: rng.make_ln(d),
                self_q_proj: rng.make_lin(d, d, true),
                self_k_proj: rng.make_lin(d, d, false),
                self_v_proj: rng.make_lin(d, d, true),
                self_out_proj: rng.make_lin(d, d, true),
                cross_attn_ln: rng.make_ln(d),
                cross_q_proj: rng.make_lin(d, d, true),
                cross_k_proj: rng.make_lin(d, d, false),
                cross_v_proj: rng.make_lin(d, d, true),
                cross_out_proj: rng.make_lin(d, d, true),
                final_ln: rng.make_ln(d),
                fc1: rng.make_lin(dec_ffn, d, true),
                fc2: rng.make_lin(d, dec_ffn, true),
            });
        }
        let dec_ln = rng.make_ln(d);

        Ok(Self {
            conv1,
            conv2,
            enc_embed_positions,
            enc_layers,
            enc_ln,
            dec_embed_tokens,
            dec_embed_positions,
            dec_layers,
            dec_ln,
            proj_out: None,
        })
    }
}

// ---------------------------------------------------------------------------
// Device weights & linear projection dispatch
// ---------------------------------------------------------------------------

struct DeviceNorm {
    w: GpuBuffer,
    b: GpuBuffer,
}

enum WeightMatrix {
    F32(Tensor),
    Bf16(Tensor),
    F16(Tensor),
    Int8 {
        q: GpuBuffer,
        scales: GpuBuffer,
        n: u32,
        k: u32,
    },
}

struct DeviceLinear {
    mat: WeightMatrix,
    bias: Option<Tensor>,
    out_features: u32,
    in_features: u32,
}

struct DeviceEncoderLayer {
    self_attn_ln: DeviceNorm,
    q_proj: DeviceLinear,
    k_proj: DeviceLinear,
    v_proj: DeviceLinear,
    out_proj: DeviceLinear,
    final_ln: DeviceNorm,
    fc1: DeviceLinear,
    fc2: DeviceLinear,
}

struct DeviceDecoderLayer {
    self_attn_ln: DeviceNorm,
    self_q: DeviceLinear,
    self_k: DeviceLinear,
    self_v: DeviceLinear,
    self_out: DeviceLinear,
    cross_attn_ln: DeviceNorm,
    cross_q: DeviceLinear,
    cross_k: DeviceLinear,
    cross_v: DeviceLinear,
    cross_out: DeviceLinear,
    final_ln: DeviceNorm,
    fc1: DeviceLinear,
    fc2: DeviceLinear,
    /// `[decoder_attention_heads]` u32 buffer mapping alignment heads -> slot `0..n_align`
    /// or `WHISPER_ALIGN_SKIP_HEAD`; `None` if this layer has no alignment heads.
    align_head_slots: Option<GpuBuffer>,
}

fn check_finite_slice(data: &[f32], what: &str) -> Result<(), String> {
    if let Some(i) = data.iter().position(|v| !v.is_finite()) {
        return Err(format!("{what}: element {i} is {}, not finite", data[i]));
    }
    Ok(())
}

fn upload_f32_hot(rt: &Arc<GpuRuntime>, data: &[f32], what: &str) -> Result<(GpuBuffer, usize), String> {
    check_finite_slice(data, what)?;
    let nbytes = data
        .len()
        .max(1)
        .checked_mul(4)
        .ok_or_else(|| format!("{what}: byte size overflows"))?;
    let buf = rt.alloc_buffer_hot(nbytes)?;
    buf.try_write_f32(data).map_err(|e| format!("{what}: {e}"))?;
    Ok((buf, nbytes))
}

fn upload_tensor_f32_hot(
    rt: &Arc<GpuRuntime>,
    shape: &[usize],
    data: &[f32],
    what: &str,
) -> Result<(Tensor, usize), String> {
    check_finite_slice(data, what)?;
    let t = rt.alloc_tensor_f32_hot(shape)?;
    t.buffer.try_write_f32(data).map_err(|e| format!("{what}: {e}"))?;
    let nbytes = t.buffer.nbytes();
    Ok((t, nbytes))
}

fn upload_norm(
    rt: &Arc<GpuRuntime>,
    w: &[f32],
    b: &[f32],
    dim: u32,
    what: &str,
) -> Result<(DeviceNorm, usize), String> {
    if w.len() != dim as usize || b.len() != dim as usize {
        return Err(format!(
            "{what}: norm weight/bias len ({}, {}) != dim {dim}",
            w.len(),
            b.len()
        ));
    }
    let (wb, wn) = upload_f32_hot(rt, w, &format!("{what}.weight"))?;
    let (bb, bn) = upload_f32_hot(rt, b, &format!("{what}.bias"))?;
    Ok((DeviceNorm { w: wb, b: bb }, wn + bn))
}

fn upload_linear(
    rt: &Arc<GpuRuntime>,
    w: &[f32],
    b: Option<&[f32]>,
    out_features: u32,
    in_features: u32,
    precision: WhisperPrecision,
    what: &str,
) -> Result<(DeviceLinear, usize), String> {
    let want = (out_features as usize)
        .checked_mul(in_features as usize)
        .ok_or_else(|| format!("{what}: shape [{out_features}, {in_features}] overflows"))?;
    if w.len() != want {
        return Err(format!("{what}: weight len {} != expected {want}", w.len()));
    }
    check_finite_slice(w, &format!("{what}.weight"))?;
    let mut total_bytes = 0usize;
    let bias = match b {
        Some(bv) => {
            if bv.len() != out_features as usize {
                return Err(format!("{what}.bias: len {} != out_features {out_features}", bv.len()));
            }
            let (bt, bn) = upload_tensor_f32_hot(rt, &[out_features as usize], bv, &format!("{what}.bias"))?;
            total_bytes += bn;
            Some(bt)
        }
        None => None,
    };

    let mat = match precision {
        WhisperPrecision::F32 => {
            let (t, n) = upload_tensor_f32_hot(
                rt,
                &[out_features as usize, in_features as usize],
                w,
                &format!("{what}.weight"),
            )?;
            total_bytes += n;
            WeightMatrix::F32(t)
        }
        WhisperPrecision::Bf16 => {
            let bits: Vec<u16> = w.iter().map(|&v| f32_to_bf16_bits(v)).collect();
            let t = rt.alloc_tensor_bf16_hot(&[out_features as usize, in_features as usize])?;
            t.buffer
                .try_write_bf16_bits(&bits)
                .map_err(|e| format!("{what}.weight (bf16): {e}"))?;
            total_bytes += t.buffer.nbytes();
            WeightMatrix::Bf16(t)
        }
        WhisperPrecision::F16 => {
            let mut bits = Vec::with_capacity(w.len());
            for (i, &v) in w.iter().enumerate() {
                let h = f32_to_f16_bits(v);
                if (h & 0x7c00) == 0x7c00 {
                    return Err(format!("{what}.weight: element {i} ({v}) overflows IEEE float16"));
                }
                bits.push(h);
            }
            let t = rt.alloc_tensor_f16_hot(&[out_features as usize, in_features as usize])?;
            {
                let mut dst = t
                    .buffer
                    .try_contents_u16()
                    .map_err(|e| format!("{what}.weight (f16): {e}"))?;
                dst.copy_from_slice(&bits);
            }
            total_bytes += t.buffer.nbytes();
            WeightMatrix::F16(t)
        }
        WhisperPrecision::Int8 => {
            let n = out_features as usize;
            let k = in_features as usize;
            let mut q_bytes = vec![0u8; n * k];
            let mut scales = vec![1.0f32; n];
            for r in 0..n {
                let row = &w[r * k..(r + 1) * k];
                let absmax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                if absmax > 0.0 {
                    let scale = absmax / 127.0;
                    if !scale.is_finite() || scale == 0.0 {
                        scales[r] = 1.0;
                    } else {
                        scales[r] = scale;
                        let inv = 1.0 / scale;
                        let dst = &mut q_bytes[r * k..(r + 1) * k];
                        for (c, &v) in row.iter().enumerate() {
                            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                            dst[c] = q as u8;
                        }
                    }
                }
            }
            let qb = rt.alloc_buffer_hot(q_bytes.len().max(1))?;
            qb.try_write_bytes(&q_bytes)
                .map_err(|e| format!("{what}.weight (i8): {e}"))?;
            let sb = rt.alloc_buffer_hot(scales.len().max(1) * 4)?;
            sb.try_write_f32(&scales)
                .map_err(|e| format!("{what}.scales (i8): {e}"))?;
            total_bytes += qb.nbytes() + sb.nbytes();
            WeightMatrix::Int8 {
                q: qb,
                scales: sb,
                n: out_features,
                k: in_features,
            }
        }
    };

    Ok((
        DeviceLinear {
            mat,
            bias,
            out_features,
            in_features,
        },
        total_bytes,
    ))
}

/// Pre-staged linear input so shared inputs (e.g. LN output feeding Q, K, V) are
/// cast or quantized once rather than three times.
enum LinearInput<'a> {
    F32(&'a Tensor),
    Bf16(&'a Tensor),
    F16(&'a Tensor),
    Int8 {
        q: &'a GpuBuffer,
        scales: &'a GpuBuffer,
        m: u32,
        k: u32,
    },
}

/// Execute `out = input @ W^T (+ bias if apply_bias)` into f32 `out [M, N]`.
fn run_linear(
    rt: &Arc<GpuRuntime>,
    input: LinearInput<'_>,
    w: &DeviceLinear,
    out: &Tensor,
    apply_bias: bool,
) -> Result<(), String> {
    match (&w.mat, input) {
        (WeightMatrix::F32(wt), LinearInput::F32(x)) => {
            if x.shape.len() != 2 || x.shape[1] != w.in_features as usize {
                return Err(format!(
                    "whisper::run_linear (f32): input shape {:?} incompatible with in_features {}",
                    x.shape, w.in_features
                ));
            }
            gemm_nt_f32(x, wt, out, BACKEND)?;
            if apply_bias {
                if let Some(b) = &w.bias {
                    bert::bias_add(rt, &out.buffer, &b.buffer, x.shape[0] as u32, w.out_features)?;
                }
            }
            Ok(())
        }
        (WeightMatrix::Bf16(wt), LinearInput::Bf16(x)) => {
            if x.shape.len() != 2 || x.shape[1] != w.in_features as usize {
                return Err(format!(
                    "whisper::run_linear (bf16): input shape {:?} incompatible with in_features {}",
                    x.shape, w.in_features
                ));
            }
            if apply_bias {
                if let Some(b) = &w.bias {
                    return gemm_nt_bf16_bias(x, wt, out, b, false);
                }
            }
            gemm_nt_bf16(x, wt, out)
        }
        (WeightMatrix::F16(wt), LinearInput::F16(x)) => {
            if x.shape.len() != 2 || x.shape[1] != w.in_features as usize {
                return Err(format!(
                    "whisper::run_linear (f16): input shape {:?} incompatible with in_features {}",
                    x.shape, w.in_features
                ));
            }
            if apply_bias {
                if let Some(b) = &w.bias {
                    return gemm_nt_f16_bias(x, wt, out, b);
                }
            }
            gemm_nt_f16(x, wt, out)
        }
        (
            WeightMatrix::Int8 { q, scales, n, k },
            LinearInput::Int8 {
                q: aq,
                scales: a_sc,
                m,
                k: ak,
            },
        ) => {
            if ak != *k {
                return Err(format!("whisper::run_linear (i8): input K {ak} != weight K {k}"));
            }
            nn::gemm_i8(
                rt,
                nn::I8Gemm {
                    a: aq,
                    b: q,
                    c: &out.buffer,
                    m,
                    n: *n,
                    k: *k,
                    a_scale: nn::I8AScale::Rows(a_sc),
                    b_scale: nn::I8BScale::PerColumn(scales),
                    bias: if apply_bias {
                        w.bias.as_ref().map(|b| &b.buffer)
                    } else {
                        None
                    },
                    b_layout: nn::I8BLayout::TransposedNK,
                    out: nn::I8Out::F32,
                },
            )
        }
        _ => Err("whisper::run_linear: mismatched input and weight precision".into()),
    }
}

/// Stage an f32 activation tensor `[M, K]` into the precision's GEMM operand buffers.
struct StagedInput {
    low: Option<Tensor>,
    i8_q: Option<GpuBuffer>,
    i8_scales: Option<GpuBuffer>,
    m: u32,
    k: u32,
}

impl StagedInput {
    fn from_f32(rt: &Arc<GpuRuntime>, x: &Tensor, precision: WhisperPrecision) -> Result<Self, String> {
        let m = x.shape[0] as u32;
        let k = x.shape[1] as u32;
        match precision {
            WhisperPrecision::F32 => Ok(Self {
                low: None,
                i8_q: None,
                i8_scales: None,
                m,
                k,
            }),
            WhisperPrecision::Bf16 => {
                let dst = rt.alloc_tensor_unzeroed(&x.shape, DType::BF16)?;
                cast_f32_to_bf16_into(x, &dst)?;
                Ok(Self {
                    low: Some(dst),
                    i8_q: None,
                    i8_scales: None,
                    m,
                    k,
                })
            }
            WhisperPrecision::F16 => {
                let dst = rt.alloc_tensor_unzeroed(&x.shape, DType::F16)?;
                cast_f32_to_f16_into(x, &dst)?;
                Ok(Self {
                    low: Some(dst),
                    i8_q: None,
                    i8_scales: None,
                    m,
                    k,
                })
            }
            WhisperPrecision::Int8 => {
                let n = (m as usize)
                    .checked_mul(k as usize)
                    .ok_or("StagedInput: m*k overflows")?;
                let q = rt.alloc_buffer(n.max(1))?;
                let scales = rt.alloc_buffer((m as usize).max(1) * 4)?;
                nn::quantize_i8_rows(rt, &x.buffer, &q, &scales, m, k)?;
                Ok(Self {
                    low: None,
                    i8_q: Some(q),
                    i8_scales: Some(scales),
                    m,
                    k,
                })
            }
        }
    }

    fn as_input<'a>(&'a self, f32_src: &'a Tensor, precision: WhisperPrecision) -> LinearInput<'a> {
        match precision {
            WhisperPrecision::F32 => LinearInput::F32(f32_src),
            WhisperPrecision::Bf16 => LinearInput::Bf16(self.low.as_ref().expect("bf16 staged")),
            WhisperPrecision::F16 => LinearInput::F16(self.low.as_ref().expect("f16 staged")),
            WhisperPrecision::Int8 => LinearInput::Int8 {
                q: self.i8_q.as_ref().expect("i8 q staged"),
                scales: self.i8_scales.as_ref().expect("i8 scales staged"),
                m: self.m,
                k: self.k,
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Safetensors reader helper (strict, handles F32/F16/BF16, checks unread)
// ---------------------------------------------------------------------------

struct WhisperStReader<'a> {
    src: &'a dyn TensorSource,
    prefix: &'static str,
    read: BTreeSet<String>,
}

impl<'a> WhisperStReader<'a> {
    fn new(src: &'a dyn TensorSource) -> Result<Self, String> {
        let has_model_prefix = src.names().any(|n| n == "model.encoder.conv1.weight");
        let has_bare = src.names().any(|n| n == "encoder.conv1.weight");
        let prefix = if has_model_prefix {
            "model."
        } else if has_bare {
            ""
        } else {
            return Err(
                "Whisper safetensors: missing \"model.encoder.conv1.weight\" (or \"encoder.conv1.weight\")".into(),
            );
        };
        Ok(Self {
            src,
            prefix,
            read: BTreeSet::new(),
        })
    }

    fn has_root(&self, name: &str) -> bool {
        self.src.names().any(|n| n == name)
    }

    fn read_f32_exact(&mut self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>, String> {
        self.read.insert(name.to_string());
        let (shape, data) = TensorSource::read_f32(self.src, name).map_err(|e| format!("{name}: {e}"))?;
        if shape != expected_shape {
            return Err(format!("{name}: shape {shape:?}, expected {expected_shape:?}"));
        }
        check_finite_slice(&data, name)?;
        Ok(data)
    }

    fn read_prefixed(&mut self, rest: &str, expected_shape: &[usize]) -> Result<Vec<f32>, String> {
        let full = format!("{}{rest}", self.prefix);
        self.read_f32_exact(&full, expected_shape)
    }

    fn read_norm(&mut self, rest: &str, dim: usize) -> Result<LayerNormWeights, String> {
        Ok(LayerNormWeights {
            weight: self.read_prefixed(&format!("{rest}.weight"), &[dim])?,
            bias: self.read_prefixed(&format!("{rest}.bias"), &[dim])?,
        })
    }

    fn read_linear(
        &mut self,
        rest: &str,
        out_f: usize,
        in_f: usize,
        has_bias: bool,
    ) -> Result<LinearHostWeights, String> {
        let weight = self.read_prefixed(&format!("{rest}.weight"), &[out_f, in_f])?;
        let bias = if has_bias {
            Some(self.read_prefixed(&format!("{rest}.bias"), &[out_f])?)
        } else {
            None
        };
        Ok(LinearHostWeights { weight, bias })
    }

    fn refuse_unread(&self) -> Result<(), String> {
        let unread: Vec<&str> = self.src.names().filter(|n| !self.read.contains(*n)).collect();
        if !unread.is_empty() {
            return Err(format!(
                "Whisper checkpoint contains {} unread tensor(s) (first: {:?})",
                unread.len(),
                unread[0]
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// EncoderOutput & WhisperDecoderSession
// ---------------------------------------------------------------------------

/// Encoded audio hidden states and precomputed per-layer cross-attention K/V caches on GPU.
pub struct EncoderOutput {
    /// `[t_enc, d_model]` f32 encoder hidden states after final `layer_norm`.
    pub hidden: Tensor,
    /// Number of encoder time steps (`t_enc <= max_source_positions`, 1500 for 30s audio).
    pub t_enc: u32,
    /// Per decoder layer `(K_cross, V_cross)` stored in the precision's cross-attention dtype
    /// (`f32` for `F32`/`Int8`, `bf16` for `Bf16`, `f16` for `F16`), shape `[t_enc, H, 64]`.
    cross_kv: Vec<(GpuBuffer, GpuBuffer)>,
}

impl EncoderOutput {
    /// Read the encoder hidden states `[t_enc, d_model]` back to the host.
    pub fn read_hidden_f32(&self) -> Result<Vec<f32>, String> {
        let n = (self.t_enc as usize) * self.hidden.shape[1];
        let v = self.hidden.buffer.try_read_f32()?;
        Ok(v[..n].to_vec())
    }
}

/// Stateful autoregressive GPU decoder session holding per-layer self-attention KV caches.
pub struct WhisperDecoderSession {
    self_k: Vec<GpuBuffer>,
    self_v: Vec<GpuBuffer>,
    decode_scratch: DecodeScratch,
    kv_capacity: u32,
    pos: u32,
    // Reusable single-token decode scratch buffers to avoid per-step allocation churn.
    step_resid: Tensor,
    step_ln_f32: Tensor,
    step_ln_low: Option<Tensor>,
    step_q: Tensor,
    step_k: Tensor,
    step_v: Tensor,
    step_q_low: Option<Tensor>,
    step_attn: Tensor,
    step_attn_low: Option<Tensor>,
    step_y: Tensor,
    step_ffn: Tensor,
    step_ffn_low: Option<Tensor>,
    step_logits: Tensor,
    step_i8_q_d: Option<GpuBuffer>,
    step_i8_q_ffn: Option<GpuBuffer>,
    step_i8_s: Option<GpuBuffer>,
}

impl WhisperDecoderSession {
    pub fn position(&self) -> u32 {
        self.pos
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }
}

// ---------------------------------------------------------------------------
// WhisperModel
// ---------------------------------------------------------------------------

/// Loaded Whisper model on Metal 4 GPU.
pub struct WhisperModel {
    cfg: WhisperConfig,
    precision: WhisperPrecision,
    rt: Arc<GpuRuntime>,
    weight_bytes: usize,
    // Pre-uploaded log-mel GPU tables.
    hann_window: GpuBuffer,
    mel_filters: GpuBuffer,
    // Encoder weights.
    conv1: DeviceLinear,
    conv2: DeviceLinear,
    enc_embed_positions: GpuBuffer,
    enc_layers: Vec<DeviceEncoderLayer>,
    enc_ln: DeviceNorm,
    // Decoder weights.
    dec_embed_tokens_f32: GpuBuffer,
    dec_embed_positions: GpuBuffer,
    dec_layers: Vec<DeviceDecoderLayer>,
    dec_ln: DeviceNorm,
    lm_head: DeviceLinear,
    // Optional tokenizer loaded alongside the checkpoint.
    tokenizer: Option<WhisperTokenizer>,
}

impl WhisperModel {
    /// Load a HuggingFace Whisper model directory (`config.json`, optional
    /// `generation_config.json`, optional `tokenizer.json`, and `model.safetensors`
    /// or `model.safetensors.index.json`).
    pub fn load(rt: &Arc<GpuRuntime>, model_dir: &Path, precision: WhisperPrecision) -> Result<Self, String> {
        let cfg = WhisperConfig::from_dir(model_dir)?;
        let ckpt = CheckpointView::open(model_dir).map_err(|e| format!("{}: {e}", model_dir.display()))?;
        let mut model = Self::load_from_source(rt, &ckpt, cfg, precision)?;
        let tok_path = model_dir.join("tokenizer.json");
        if std::fs::symlink_metadata(&tok_path).is_ok() {
            let tok = WhisperTokenizer::from_file(&tok_path)?;
            model.tokenizer = Some(tok);
        }
        Ok(model)
    }

    /// Load a Whisper model from any [`TensorSource`] (single `SafeTensors` or sharded `CheckpointView`).
    pub fn load_from_source(
        rt: &Arc<GpuRuntime>,
        src: &dyn TensorSource,
        cfg: WhisperConfig,
        precision: WhisperPrecision,
    ) -> Result<Self, String> {
        cfg.validate()?;
        let mut r = WhisperStReader::new(src)?;
        let d = cfg.d_model as usize;
        let mels = cfg.num_mel_bins as usize;
        let enc_ffn = cfg.encoder_ffn_dim as usize;
        let dec_ffn = cfg.decoder_ffn_dim as usize;
        let src_pos = cfg.max_source_positions as usize;
        let tgt_pos = cfg.max_target_positions as usize;
        let vocab = cfg.vocab_size as usize;

        let conv1_w = r.read_prefixed("encoder.conv1.weight", &[d, mels, 3])?;
        let conv1_b = r.read_prefixed("encoder.conv1.bias", &[d])?;
        let conv2_w = r.read_prefixed("encoder.conv2.weight", &[d, d, 3])?;
        let conv2_b = r.read_prefixed("encoder.conv2.bias", &[d])?;
        let enc_embed_positions = r.read_prefixed("encoder.embed_positions.weight", &[src_pos, d])?;

        let mut enc_layers = Vec::with_capacity(cfg.encoder_layers as usize);
        for i in 0..cfg.encoder_layers {
            let p = |s: &str| format!("encoder.layers.{i}.{s}");
            enc_layers.push(WhisperEncoderLayerWeights {
                self_attn_ln: r.read_norm(&p("self_attn_layer_norm"), d)?,
                q_proj: r.read_linear(&p("self_attn.q_proj"), d, d, true)?,
                k_proj: r.read_linear(&p("self_attn.k_proj"), d, d, false)?,
                v_proj: r.read_linear(&p("self_attn.v_proj"), d, d, true)?,
                out_proj: r.read_linear(&p("self_attn.out_proj"), d, d, true)?,
                final_ln: r.read_norm(&p("final_layer_norm"), d)?,
                fc1: r.read_linear(&p("fc1"), enc_ffn, d, true)?,
                fc2: r.read_linear(&p("fc2"), d, enc_ffn, true)?,
            });
        }
        let enc_ln = r.read_norm("encoder.layer_norm", d)?;

        let dec_embed_tokens = r.read_prefixed("decoder.embed_tokens.weight", &[vocab, d])?;
        let dec_embed_positions = r.read_prefixed("decoder.embed_positions.weight", &[tgt_pos, d])?;
        let mut dec_layers = Vec::with_capacity(cfg.decoder_layers as usize);
        for i in 0..cfg.decoder_layers {
            let p = |s: &str| format!("decoder.layers.{i}.{s}");
            dec_layers.push(WhisperDecoderLayerWeights {
                self_attn_ln: r.read_norm(&p("self_attn_layer_norm"), d)?,
                self_q_proj: r.read_linear(&p("self_attn.q_proj"), d, d, true)?,
                self_k_proj: r.read_linear(&p("self_attn.k_proj"), d, d, false)?,
                self_v_proj: r.read_linear(&p("self_attn.v_proj"), d, d, true)?,
                self_out_proj: r.read_linear(&p("self_attn.out_proj"), d, d, true)?,
                cross_attn_ln: r.read_norm(&p("encoder_attn_layer_norm"), d)?,
                cross_q_proj: r.read_linear(&p("encoder_attn.q_proj"), d, d, true)?,
                cross_k_proj: r.read_linear(&p("encoder_attn.k_proj"), d, d, false)?,
                cross_v_proj: r.read_linear(&p("encoder_attn.v_proj"), d, d, true)?,
                cross_out_proj: r.read_linear(&p("encoder_attn.out_proj"), d, d, true)?,
                final_ln: r.read_norm(&p("final_layer_norm"), d)?,
                fc1: r.read_linear(&p("fc1"), dec_ffn, d, true)?,
                fc2: r.read_linear(&p("fc2"), d, dec_ffn, true)?,
            });
        }
        let dec_ln = r.read_norm("decoder.layer_norm", d)?;

        let proj_out = if r.has_root("proj_out.weight") {
            let po = r.read_f32_exact("proj_out.weight", &[vocab, d])?;
            if po == dec_embed_tokens {
                None
            } else {
                Some(po)
            }
        } else {
            None
        };
        r.refuse_unread()?;

        let host = WhisperHostWeights {
            conv1: LinearHostWeights {
                weight: conv1_w,
                bias: Some(conv1_b),
            },
            conv2: LinearHostWeights {
                weight: conv2_w,
                bias: Some(conv2_b),
            },
            enc_embed_positions,
            enc_layers,
            enc_ln,
            dec_embed_tokens,
            dec_embed_positions,
            dec_layers,
            dec_ln,
            proj_out,
        };
        Self::from_weights(rt, cfg, &host, precision)
    }

    /// Upload host-side weights onto Metal 4 GPU in `precision`.
    pub fn from_weights(
        rt: &Arc<GpuRuntime>,
        cfg: WhisperConfig,
        w: &WhisperHostWeights,
        precision: WhisperPrecision,
    ) -> Result<Self, String> {
        cfg.validate()?;
        if !rt.has_tensorops() && matches!(precision, WhisperPrecision::Bf16 | WhisperPrecision::F16) {
            return Err(format!(
                "WhisperModel::from_weights: precision {:?} requires MPP TensorOps on Apple Silicon",
                precision
            ));
        }
        if w.enc_layers.len() != cfg.encoder_layers as usize {
            return Err(format!(
                "WhisperHostWeights: enc_layers len {} != config {}",
                w.enc_layers.len(),
                cfg.encoder_layers
            ));
        }
        if w.dec_layers.len() != cfg.decoder_layers as usize {
            return Err(format!(
                "WhisperHostWeights: dec_layers len {} != config {}",
                w.dec_layers.len(),
                cfg.decoder_layers
            ));
        }

        let mut weight_bytes = 0usize;
        let d = cfg.d_model;
        let mels = cfg.num_mel_bins;
        let enc_ffn = cfg.encoder_ffn_dim;
        let dec_ffn = cfg.decoder_ffn_dim;

        // Pre-upload Hann window [400] and Slaney mel filterbank [n_mels, 201].
        let hann = periodic_hann_window_f32();
        let (hann_window, hn) = upload_f32_hot(rt, &hann, "whisper.hann_window")?;
        let filters = slaney_mel_filterbank_f32(mels as usize)?;
        let (mel_filters, mn) = upload_f32_hot(rt, &filters, "whisper.mel_filters")?;
        weight_bytes += hn + mn;

        let (conv1, n) = upload_linear(
            rt,
            &w.conv1.weight,
            w.conv1.bias.as_deref(),
            d,
            mels * 3,
            precision,
            "encoder.conv1",
        )?;
        weight_bytes += n;
        let (conv2, n) = upload_linear(
            rt,
            &w.conv2.weight,
            w.conv2.bias.as_deref(),
            d,
            d * 3,
            precision,
            "encoder.conv2",
        )?;
        weight_bytes += n;

        let want_enc_pos = (cfg.max_source_positions as usize) * (d as usize);
        if w.enc_embed_positions.len() != want_enc_pos {
            return Err(format!(
                "encoder.embed_positions: len {} != {want_enc_pos}",
                w.enc_embed_positions.len()
            ));
        }
        let (enc_embed_positions, n) = upload_f32_hot(rt, &w.enc_embed_positions, "encoder.embed_positions")?;
        weight_bytes += n;

        let mut enc_layers = Vec::with_capacity(cfg.encoder_layers as usize);
        for (i, l) in w.enc_layers.iter().enumerate() {
            let p = |s: &str| format!("encoder.layers.{i}.{s}");
            let (self_attn_ln, n0) =
                upload_norm(rt, &l.self_attn_ln.weight, &l.self_attn_ln.bias, d, &p("self_attn_ln"))?;
            let (q_proj, n1) = upload_linear(
                rt,
                &l.q_proj.weight,
                l.q_proj.bias.as_deref(),
                d,
                d,
                precision,
                &p("q_proj"),
            )?;
            let (k_proj, n2) = upload_linear(
                rt,
                &l.k_proj.weight,
                l.k_proj.bias.as_deref(),
                d,
                d,
                precision,
                &p("k_proj"),
            )?;
            let (v_proj, n3) = upload_linear(
                rt,
                &l.v_proj.weight,
                l.v_proj.bias.as_deref(),
                d,
                d,
                precision,
                &p("v_proj"),
            )?;
            let (out_proj, n4) = upload_linear(
                rt,
                &l.out_proj.weight,
                l.out_proj.bias.as_deref(),
                d,
                d,
                precision,
                &p("out_proj"),
            )?;
            let (final_ln, n5) = upload_norm(rt, &l.final_ln.weight, &l.final_ln.bias, d, &p("final_ln"))?;
            let (fc1, n6) = upload_linear(
                rt,
                &l.fc1.weight,
                l.fc1.bias.as_deref(),
                enc_ffn,
                d,
                precision,
                &p("fc1"),
            )?;
            let (fc2, n7) = upload_linear(
                rt,
                &l.fc2.weight,
                l.fc2.bias.as_deref(),
                d,
                enc_ffn,
                precision,
                &p("fc2"),
            )?;
            weight_bytes += n0 + n1 + n2 + n3 + n4 + n5 + n6 + n7;
            enc_layers.push(DeviceEncoderLayer {
                self_attn_ln,
                q_proj,
                k_proj,
                v_proj,
                out_proj,
                final_ln,
                fc1,
                fc2,
            });
        }
        let (enc_ln, n) = upload_norm(rt, &w.enc_ln.weight, &w.enc_ln.bias, d, "encoder.layer_norm")?;
        weight_bytes += n;

        let want_tok = (cfg.vocab_size as usize) * (d as usize);
        if w.dec_embed_tokens.len() != want_tok {
            return Err(format!(
                "decoder.embed_tokens: len {} != {want_tok}",
                w.dec_embed_tokens.len()
            ));
        }
        let (dec_embed_tokens_f32, n) = upload_f32_hot(rt, &w.dec_embed_tokens, "decoder.embed_tokens")?;
        weight_bytes += n;

        let want_dec_pos = (cfg.max_target_positions as usize) * (d as usize);
        if w.dec_embed_positions.len() != want_dec_pos {
            return Err(format!(
                "decoder.embed_positions: len {} != {want_dec_pos}",
                w.dec_embed_positions.len()
            ));
        }
        let (dec_embed_positions, n) = upload_f32_hot(rt, &w.dec_embed_positions, "decoder.embed_positions")?;
        weight_bytes += n;

        // Build per-layer alignment head slot lookup buffers (`[decoder_attention_heads]` u32).
        let mut layer_align_slots: Vec<Option<Vec<u32>>> = vec![None; cfg.decoder_layers as usize];
        for (slot, &(layer_idx, head_idx)) in cfg.alignment_heads.iter().enumerate() {
            let entry = layer_align_slots[layer_idx]
                .get_or_insert_with(|| vec![WHISPER_ALIGN_SKIP_HEAD; cfg.decoder_attention_heads as usize]);
            entry[head_idx] = slot as u32;
        }

        let mut dec_layers = Vec::with_capacity(cfg.decoder_layers as usize);
        for (i, l) in w.dec_layers.iter().enumerate() {
            let p = |s: &str| format!("decoder.layers.{i}.{s}");
            let (self_attn_ln, n0) =
                upload_norm(rt, &l.self_attn_ln.weight, &l.self_attn_ln.bias, d, &p("self_attn_ln"))?;
            let (self_q, n1) = upload_linear(
                rt,
                &l.self_q_proj.weight,
                l.self_q_proj.bias.as_deref(),
                d,
                d,
                precision,
                &p("self_q"),
            )?;
            let (self_k, n2) = upload_linear(
                rt,
                &l.self_k_proj.weight,
                l.self_k_proj.bias.as_deref(),
                d,
                d,
                precision,
                &p("self_k"),
            )?;
            let (self_v, n3) = upload_linear(
                rt,
                &l.self_v_proj.weight,
                l.self_v_proj.bias.as_deref(),
                d,
                d,
                precision,
                &p("self_v"),
            )?;
            let (self_out, n4) = upload_linear(
                rt,
                &l.self_out_proj.weight,
                l.self_out_proj.bias.as_deref(),
                d,
                d,
                precision,
                &p("self_out"),
            )?;
            let (cross_attn_ln, n5) = upload_norm(
                rt,
                &l.cross_attn_ln.weight,
                &l.cross_attn_ln.bias,
                d,
                &p("cross_attn_ln"),
            )?;
            let (cross_q, n6) = upload_linear(
                rt,
                &l.cross_q_proj.weight,
                l.cross_q_proj.bias.as_deref(),
                d,
                d,
                precision,
                &p("cross_q"),
            )?;
            let (cross_k, n7) = upload_linear(
                rt,
                &l.cross_k_proj.weight,
                l.cross_k_proj.bias.as_deref(),
                d,
                d,
                precision,
                &p("cross_k"),
            )?;
            let (cross_v, n8) = upload_linear(
                rt,
                &l.cross_v_proj.weight,
                l.cross_v_proj.bias.as_deref(),
                d,
                d,
                precision,
                &p("cross_v"),
            )?;
            let (cross_out, n9) = upload_linear(
                rt,
                &l.cross_out_proj.weight,
                l.cross_out_proj.bias.as_deref(),
                d,
                d,
                precision,
                &p("cross_out"),
            )?;
            let (final_ln, n10) = upload_norm(rt, &l.final_ln.weight, &l.final_ln.bias, d, &p("final_ln"))?;
            let (fc1, n11) = upload_linear(
                rt,
                &l.fc1.weight,
                l.fc1.bias.as_deref(),
                dec_ffn,
                d,
                precision,
                &p("fc1"),
            )?;
            let (fc2, n12) = upload_linear(
                rt,
                &l.fc2.weight,
                l.fc2.bias.as_deref(),
                d,
                dec_ffn,
                precision,
                &p("fc2"),
            )?;
            weight_bytes += n0 + n1 + n2 + n3 + n4 + n5 + n6 + n7 + n8 + n9 + n10 + n11 + n12;

            let align_head_slots = match &layer_align_slots[i] {
                Some(slots) => {
                    let buf = rt.alloc_buffer_hot(slots.len() * 4)?;
                    buf.try_write_u32(slots)
                        .map_err(|e| format!("{}: align_head_slots: {e}", p("cross_attn")))?;
                    weight_bytes += buf.nbytes();
                    Some(buf)
                }
                None => None,
            };

            dec_layers.push(DeviceDecoderLayer {
                self_attn_ln,
                self_q,
                self_k,
                self_v,
                self_out,
                cross_attn_ln,
                cross_q,
                cross_k,
                cross_v,
                cross_out,
                final_ln,
                fc1,
                fc2,
                align_head_slots,
            });
        }
        let (dec_ln, n) = upload_norm(rt, &w.dec_ln.weight, &w.dec_ln.bias, d, "decoder.layer_norm")?;
        weight_bytes += n;

        let lm_head_src = w.proj_out.as_deref().unwrap_or(&w.dec_embed_tokens);
        let (lm_head, n) = upload_linear(rt, lm_head_src, None, cfg.vocab_size, d, precision, "proj_out")?;
        weight_bytes += n;

        rt.synchronize()?;
        Ok(Self {
            cfg,
            precision,
            rt: Arc::clone(rt),
            weight_bytes,
            hann_window,
            mel_filters,
            conv1,
            conv2,
            enc_embed_positions,
            enc_layers,
            enc_ln,
            dec_embed_tokens_f32,
            dec_embed_positions,
            dec_layers,
            dec_ln,
            lm_head,
            tokenizer: None,
        })
    }

    pub fn config(&self) -> &WhisperConfig {
        &self.cfg
    }

    pub fn precision(&self) -> WhisperPrecision {
        self.precision
    }

    pub fn runtime(&self) -> &Arc<GpuRuntime> {
        &self.rt
    }

    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    pub fn tokenizer(&self) -> Option<&WhisperTokenizer> {
        self.tokenizer.as_ref()
    }

    pub fn with_tokenizer(mut self, tok: WhisperTokenizer) -> Self {
        self.tokenizer = Some(tok);
        self
    }

    /// Check exact-f32 runtime precondition before dispatching `F32` GEMMs.
    fn check_runtime_precision(&self, what: &str) -> Result<(), String> {
        if self.precision == WhisperPrecision::F32 && self.rt.f32_gemm_runs_relaxed() {
            return Err(format!(
                "{what}: WhisperPrecision::F32 requires exact-f32 GEMMs (disable runtime relaxed_precision)"
            ));
        }
        Ok(())
    }

    /// Compute the Whisper log-mel spectrogram `[num_mel_bins, n_frames]` on GPU
    /// from reflect-padded 16 kHz PCM (`padded_pcm.len() >= (n_frames - 1) * 160 + 400`).
    pub fn compute_log_mel_gpu(&self, padded_pcm: &[f32], n_frames: u32) -> Result<GpuBuffer, String> {
        const WHAT: &str = "WhisperModel::compute_log_mel_gpu";
        if n_frames == 0 {
            return Err(format!("{WHAT}: n_frames must be non-zero"));
        }
        validate_pcm_finite(padded_pcm)?;
        let need_samples = (n_frames as usize - 1)
            .checked_mul(HOP_LENGTH)
            .and_then(|v| v.checked_add(N_FFT))
            .ok_or_else(|| format!("{WHAT}: padded sample count overflows"))?;
        if padded_pcm.len() < need_samples {
            return Err(format!(
                "{WHAT}: padded_pcm has {} samples, need at least {need_samples} for {n_frames} frames",
                padded_pcm.len()
            ));
        }
        let padded_len = u32::try_from(padded_pcm.len())
            .map_err(|_| format!("{WHAT}: padded_pcm length {} exceeds u32", padded_pcm.len()))?;
        let pcm_buf = self.rt.alloc_buffer(padded_pcm.len() * 4)?;
        pcm_buf
            .try_write_f32(padded_pcm)
            .map_err(|e| format!("{WHAT}: upload pcm: {e}"))?;
        let out_elems = (self.cfg.num_mel_bins as usize)
            .checked_mul(n_frames as usize)
            .ok_or_else(|| format!("{WHAT}: mel size overflows"))?;
        let out_mel = self.rt.alloc_buffer(out_elems * 4)?;

        let scope = self.rt.async_scope();
        let ran = log_mel_spectrogram_f32(
            &self.rt,
            &pcm_buf,
            &self.hann_window,
            &self.mel_filters,
            &out_mel,
            padded_len,
            n_frames,
            self.cfg.num_mel_bins,
            HOP_LENGTH as u32,
        );
        let waited = self.rt.synchronize();
        drop(scope);
        ran?;
        waited?;
        Ok(out_mel)
    }

    /// Encode host log-mel spectrogram `[num_mel_bins, n_frames]` (row-major, channels-first)
    /// and precompute cross-attention K/V caches for every decoder layer on GPU.
    pub fn encode_mel(&self, mel: &[f32], n_frames: u32) -> Result<EncoderOutput, String> {
        const WHAT: &str = "WhisperModel::encode_mel";
        self.check_runtime_precision(WHAT)?;
        if n_frames == 0 {
            return Err(format!("{WHAT}: n_frames must be non-zero"));
        }
        let want = (self.cfg.num_mel_bins as usize)
            .checked_mul(n_frames as usize)
            .ok_or_else(|| format!("{WHAT}: mel size overflows"))?;
        if mel.len() != want {
            return Err(format!("{WHAT}: mel len {} != expected {want}", mel.len()));
        }
        check_finite_slice(mel, WHAT)?;
        let t_enc = conv1d_k3_out_len(n_frames, 2)?;
        if t_enc > self.cfg.max_source_positions {
            return Err(format!(
                "{WHAT}: conv2 output length {t_enc} exceeds max_source_positions {}",
                self.cfg.max_source_positions
            ));
        }
        let mel_buf = self.rt.alloc_buffer(want * 4)?;
        mel_buf
            .try_write_f32(mel)
            .map_err(|e| format!("{WHAT}: upload mel: {e}"))?;
        self.encode_mel_gpu(&mel_buf, n_frames)
    }

    /// Encode a device-resident log-mel spectrogram `[num_mel_bins, n_frames]` f32 on GPU.
    pub fn encode_mel_gpu(&self, mel: &GpuBuffer, n_frames: u32) -> Result<EncoderOutput, String> {
        const WHAT: &str = "WhisperModel::encode_mel_gpu";
        self.check_runtime_precision(WHAT)?;
        if n_frames == 0 {
            return Err(format!("{WHAT}: n_frames must be non-zero"));
        }
        if !mel.belongs_to(&self.rt) {
            return Err(format!("{WHAT}: mel buffer belongs to another runtime"));
        }
        let want_bytes = (self.cfg.num_mel_bins as usize)
            .checked_mul(n_frames as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| format!("{WHAT}: mel byte size overflows"))?;
        if mel.nbytes() < want_bytes {
            return Err(format!(
                "{WHAT}: mel buffer holds {} bytes, need {want_bytes}",
                mel.nbytes()
            ));
        }
        let t_enc = conv1d_k3_out_len(n_frames, 2)?;
        if t_enc > self.cfg.max_source_positions {
            return Err(format!(
                "{WHAT}: conv2 output length {t_enc} exceeds max_source_positions {}",
                self.cfg.max_source_positions
            ));
        }

        let scope = self.rt.async_scope();
        let ran = self.encode_mel_gpu_inner(mel, n_frames, t_enc);
        let waited = self.rt.synchronize();
        drop(scope);
        let out = ran?;
        waited?;
        Ok(out)
    }

    fn encode_mel_gpu_inner(&self, mel: &GpuBuffer, n_frames: u32, t_enc: u32) -> Result<EncoderOutput, String> {
        let rt = &self.rt;
        let cfg = &self.cfg;
        let d = cfg.d_model as usize;
        let mels = cfg.num_mel_bins as usize;
        let enc_ffn = cfg.encoder_ffn_dim as usize;
        let nf = n_frames as usize;
        let te = t_enc as usize;
        let eps = cfg.layer_norm_eps;

        // 1. Stem Conv1: [n_mels, n_frames] -> im2col [n_frames, 3 * n_mels] -> GEMM -> [n_frames, d_model] + bias + GELU.
        let conv1_out = rt.alloc_tensor_unzeroed(&[nf, d], DType::F32)?;
        match self.precision {
            WhisperPrecision::F32 => {
                let col1 = rt.alloc_tensor_unzeroed(&[nf, 3 * mels], DType::F32)?;
                conv1d_im2col_k3_f32(
                    rt,
                    mel,
                    &col1.buffer,
                    cfg.num_mel_bins,
                    n_frames,
                    1,
                    Conv1dInputLayout::ChannelsFirst,
                )?;
                run_linear(rt, LinearInput::F32(&col1), &self.conv1, &conv1_out, false)?;
                bias_gelu_erf_f32(
                    rt,
                    &conv1_out.buffer,
                    self.conv1.bias.as_ref().map(|b| &b.buffer),
                    n_frames,
                    cfg.d_model,
                )?;
            }
            WhisperPrecision::Bf16 => {
                let col1 = rt.alloc_tensor_unzeroed(&[nf, 3 * mels], DType::BF16)?;
                conv1d_im2col_k3_bf16(
                    rt,
                    mel,
                    &col1.buffer,
                    cfg.num_mel_bins,
                    n_frames,
                    1,
                    Conv1dInputLayout::ChannelsFirst,
                )?;
                run_linear(rt, LinearInput::Bf16(&col1), &self.conv1, &conv1_out, true)?;
                bias_gelu_erf_f32(rt, &conv1_out.buffer, None, n_frames, cfg.d_model)?;
            }
            WhisperPrecision::F16 => {
                let col1 = rt.alloc_tensor_unzeroed(&[nf, 3 * mels], DType::F16)?;
                conv1d_im2col_k3_f16(
                    rt,
                    mel,
                    &col1.buffer,
                    cfg.num_mel_bins,
                    n_frames,
                    1,
                    Conv1dInputLayout::ChannelsFirst,
                )?;
                run_linear(rt, LinearInput::F16(&col1), &self.conv1, &conv1_out, true)?;
                bias_gelu_erf_f32(rt, &conv1_out.buffer, None, n_frames, cfg.d_model)?;
            }
            WhisperPrecision::Int8 => {
                let col1 = rt.alloc_tensor_unzeroed(&[nf, 3 * mels], DType::F32)?;
                conv1d_im2col_k3_f32(
                    rt,
                    mel,
                    &col1.buffer,
                    cfg.num_mel_bins,
                    n_frames,
                    1,
                    Conv1dInputLayout::ChannelsFirst,
                )?;
                let staged = StagedInput::from_f32(rt, &col1, WhisperPrecision::Int8)?;
                run_linear(
                    rt,
                    staged.as_input(&col1, WhisperPrecision::Int8),
                    &self.conv1,
                    &conv1_out,
                    true,
                )?;
                bias_gelu_erf_f32(rt, &conv1_out.buffer, None, n_frames, cfg.d_model)?;
            }
        }

        // 2. Stem Conv2: [n_frames, d_model] -> im2col [t_enc, 3 * d_model] -> GEMM -> resid [t_enc, d_model] + bias + GELU.
        let resid = rt.alloc_tensor_unzeroed(&[te, d], DType::F32)?;
        match self.precision {
            WhisperPrecision::F32 => {
                let col2 = rt.alloc_tensor_unzeroed(&[te, 3 * d], DType::F32)?;
                conv1d_im2col_k3_f32(
                    rt,
                    &conv1_out.buffer,
                    &col2.buffer,
                    cfg.d_model,
                    n_frames,
                    2,
                    Conv1dInputLayout::TimeFirst,
                )?;
                run_linear(rt, LinearInput::F32(&col2), &self.conv2, &resid, false)?;
                bias_gelu_erf_f32(
                    rt,
                    &resid.buffer,
                    self.conv2.bias.as_ref().map(|b| &b.buffer),
                    t_enc,
                    cfg.d_model,
                )?;
            }
            WhisperPrecision::Bf16 => {
                let col2 = rt.alloc_tensor_unzeroed(&[te, 3 * d], DType::BF16)?;
                conv1d_im2col_k3_bf16(
                    rt,
                    &conv1_out.buffer,
                    &col2.buffer,
                    cfg.d_model,
                    n_frames,
                    2,
                    Conv1dInputLayout::TimeFirst,
                )?;
                run_linear(rt, LinearInput::Bf16(&col2), &self.conv2, &resid, true)?;
                bias_gelu_erf_f32(rt, &resid.buffer, None, t_enc, cfg.d_model)?;
            }
            WhisperPrecision::F16 => {
                let col2 = rt.alloc_tensor_unzeroed(&[te, 3 * d], DType::F16)?;
                conv1d_im2col_k3_f16(
                    rt,
                    &conv1_out.buffer,
                    &col2.buffer,
                    cfg.d_model,
                    n_frames,
                    2,
                    Conv1dInputLayout::TimeFirst,
                )?;
                run_linear(rt, LinearInput::F16(&col2), &self.conv2, &resid, true)?;
                bias_gelu_erf_f32(rt, &resid.buffer, None, t_enc, cfg.d_model)?;
            }
            WhisperPrecision::Int8 => {
                let col2 = rt.alloc_tensor_unzeroed(&[te, 3 * d], DType::F32)?;
                conv1d_im2col_k3_f32(
                    rt,
                    &conv1_out.buffer,
                    &col2.buffer,
                    cfg.d_model,
                    n_frames,
                    2,
                    Conv1dInputLayout::TimeFirst,
                )?;
                let staged = StagedInput::from_f32(rt, &col2, WhisperPrecision::Int8)?;
                run_linear(
                    rt,
                    staged.as_input(&col2, WhisperPrecision::Int8),
                    &self.conv2,
                    &resid,
                    true,
                )?;
                bias_gelu_erf_f32(rt, &resid.buffer, None, t_enc, cfg.d_model)?;
            }
        }
        drop(conv1_out);

        // 3. Add sinusoidal positional embeddings [t_enc, d_model].
        whisper_kernels::add_pos_f32(
            rt,
            &resid.buffer,
            &self.enc_embed_positions,
            t_enc,
            cfg.d_model,
            0,
            cfg.max_source_positions,
        )?;

        // 4. Encoder Transformer layers.
        let lens = rt.alloc_buffer_from_u32(&[t_enc])?;
        let attn_dims = EncoderAttnDims {
            batch: 1,
            seq: t_enc,
            heads: cfg.encoder_attention_heads,
            heads_kv: cfg.encoder_attention_heads,
            head_dim: WHISPER_HEAD_DIM,
            window: 0,
            scale: 1.0 / (WHISPER_HEAD_DIM as f32).sqrt(),
        };

        let ln_f32 = rt.alloc_tensor_unzeroed(&[te, d], DType::F32)?;
        let ln_low = match self.precision {
            WhisperPrecision::Bf16 => Some(rt.alloc_tensor_unzeroed(&[te, d], DType::BF16)?),
            WhisperPrecision::F16 => Some(rt.alloc_tensor_unzeroed(&[te, d], DType::F16)?),
            _ => None,
        };
        let q = rt.alloc_tensor_unzeroed(&[te, d], DType::F32)?;
        let k = rt.alloc_tensor_unzeroed(&[te, d], DType::F32)?;
        let v = rt.alloc_tensor_unzeroed(&[te, d], DType::F32)?;
        let (q_bf, k_bf, v_bf, attn_bf) = if self.precision == WhisperPrecision::Bf16 {
            (
                Some(rt.alloc_tensor_unzeroed(&[te, d], DType::BF16)?),
                Some(rt.alloc_tensor_unzeroed(&[te, d], DType::BF16)?),
                Some(rt.alloc_tensor_unzeroed(&[te, d], DType::BF16)?),
                Some(rt.alloc_tensor_unzeroed(&[te, d], DType::BF16)?),
            )
        } else {
            (None, None, None, None)
        };
        let attn_f32 = rt.alloc_tensor_unzeroed(&[te, d], DType::F32)?;
        let attn_f16 = if self.precision == WhisperPrecision::F16 {
            Some(rt.alloc_tensor_unzeroed(&[te, d], DType::F16)?)
        } else {
            None
        };
        let y = rt.alloc_tensor_unzeroed(&[te, d], DType::F32)?;
        let ffn_mid = rt.alloc_tensor_unzeroed(&[te, enc_ffn], DType::F32)?;
        let ffn_low = match self.precision {
            WhisperPrecision::Bf16 => Some(rt.alloc_tensor_unzeroed(&[te, enc_ffn], DType::BF16)?),
            WhisperPrecision::F16 => Some(rt.alloc_tensor_unzeroed(&[te, enc_ffn], DType::F16)?),
            _ => None,
        };
        let (i8_q_d, i8_q_ffn, i8_s) = if self.precision == WhisperPrecision::Int8 {
            (
                Some(rt.alloc_buffer((te * d).max(1))?),
                Some(rt.alloc_buffer((te * enc_ffn).max(1))?),
                Some(rt.alloc_buffer(te.max(1) * 4)?),
            )
        } else {
            (None, None, None)
        };

        for layer in &self.enc_layers {
            // Self-attention pre-norm + QKV projections.
            match self.precision {
                WhisperPrecision::F32 => {
                    layer_norm_f32(
                        rt,
                        &resid.buffer,
                        &layer.self_attn_ln.w,
                        &layer.self_attn_ln.b,
                        &ln_f32.buffer,
                        t_enc,
                        cfg.d_model,
                        eps,
                    )?;
                    run_linear(rt, LinearInput::F32(&ln_f32), &layer.q_proj, &q, true)?;
                    run_linear(rt, LinearInput::F32(&ln_f32), &layer.k_proj, &k, false)?;
                    run_linear(rt, LinearInput::F32(&ln_f32), &layer.v_proj, &v, true)?;
                }
                WhisperPrecision::Bf16 => {
                    let ll = ln_low.as_ref().expect("bf16 ln");
                    layer_norm_cast_bf16(
                        rt,
                        &resid.buffer,
                        &layer.self_attn_ln.w,
                        &layer.self_attn_ln.b,
                        &ll.buffer,
                        t_enc,
                        cfg.d_model,
                        eps,
                    )?;
                    run_linear(rt, LinearInput::Bf16(ll), &layer.q_proj, &q, true)?;
                    run_linear(rt, LinearInput::Bf16(ll), &layer.k_proj, &k, false)?;
                    run_linear(rt, LinearInput::Bf16(ll), &layer.v_proj, &v, true)?;
                }
                WhisperPrecision::F16 => {
                    let ll = ln_low.as_ref().expect("f16 ln");
                    layer_norm_cast_f16(
                        rt,
                        &resid.buffer,
                        &layer.self_attn_ln.w,
                        &layer.self_attn_ln.b,
                        &ll.buffer,
                        t_enc,
                        cfg.d_model,
                        eps,
                    )?;
                    run_linear(rt, LinearInput::F16(ll), &layer.q_proj, &q, true)?;
                    run_linear(rt, LinearInput::F16(ll), &layer.k_proj, &k, false)?;
                    run_linear(rt, LinearInput::F16(ll), &layer.v_proj, &v, true)?;
                }
                WhisperPrecision::Int8 => {
                    let (qa, sa) = (i8_q_d.as_ref().unwrap(), i8_s.as_ref().unwrap());
                    layer_norm_f32(
                        rt,
                        &resid.buffer,
                        &layer.self_attn_ln.w,
                        &layer.self_attn_ln.b,
                        &ln_f32.buffer,
                        t_enc,
                        cfg.d_model,
                        eps,
                    )?;
                    nn::quantize_i8_rows(rt, &ln_f32.buffer, qa, sa, t_enc, cfg.d_model)?;
                    let inp = LinearInput::Int8 {
                        q: qa,
                        scales: sa,
                        m: t_enc,
                        k: cfg.d_model,
                    };
                    run_linear(rt, inp, &layer.q_proj, &q, true)?;
                    let inp = LinearInput::Int8 {
                        q: qa,
                        scales: sa,
                        m: t_enc,
                        k: cfg.d_model,
                    };
                    run_linear(rt, inp, &layer.k_proj, &k, false)?;
                    let inp = LinearInput::Int8 {
                        q: qa,
                        scales: sa,
                        m: t_enc,
                        k: cfg.d_model,
                    };
                    run_linear(rt, inp, &layer.v_proj, &v, true)?;
                }
            }

            // Bidirectional FlashAttention-2 + out_proj + residual.
            match self.precision {
                WhisperPrecision::Bf16 => {
                    let (qb, kb, vb, ab) = (
                        q_bf.as_ref().unwrap(),
                        k_bf.as_ref().unwrap(),
                        v_bf.as_ref().unwrap(),
                        attn_bf.as_ref().unwrap(),
                    );
                    cast_f32_to_bf16_into(&q, qb)?;
                    cast_f32_to_bf16_into(&k, kb)?;
                    cast_f32_to_bf16_into(&v, vb)?;
                    encoder_attn_bf16_out(rt, &qb.buffer, &kb.buffer, &vb.buffer, &ab.buffer, &lens, attn_dims)?;
                    run_linear(rt, LinearInput::Bf16(ab), &layer.out_proj, &y, true)?;
                    residual_add_f32(rt, &resid.buffer, &y.buffer, None, t_enc, cfg.d_model)?;
                }
                WhisperPrecision::F16 => {
                    encoder_attn(rt, &q.buffer, &k.buffer, &v.buffer, &attn_f32.buffer, &lens, attn_dims)?;
                    let af = attn_f16.as_ref().unwrap();
                    cast_f32_to_f16_into(&attn_f32, af)?;
                    run_linear(rt, LinearInput::F16(af), &layer.out_proj, &y, true)?;
                    residual_add_f32(rt, &resid.buffer, &y.buffer, None, t_enc, cfg.d_model)?;
                }
                WhisperPrecision::F32 => {
                    encoder_attn(rt, &q.buffer, &k.buffer, &v.buffer, &attn_f32.buffer, &lens, attn_dims)?;
                    run_linear(rt, LinearInput::F32(&attn_f32), &layer.out_proj, &y, false)?;
                    residual_add_f32(
                        rt,
                        &resid.buffer,
                        &y.buffer,
                        layer.out_proj.bias.as_ref().map(|b| &b.buffer),
                        t_enc,
                        cfg.d_model,
                    )?;
                }
                WhisperPrecision::Int8 => {
                    encoder_attn(rt, &q.buffer, &k.buffer, &v.buffer, &attn_f32.buffer, &lens, attn_dims)?;
                    let (qa, sa) = (i8_q_d.as_ref().unwrap(), i8_s.as_ref().unwrap());
                    nn::quantize_i8_rows(rt, &attn_f32.buffer, qa, sa, t_enc, cfg.d_model)?;
                    let inp = LinearInput::Int8 {
                        q: qa,
                        scales: sa,
                        m: t_enc,
                        k: cfg.d_model,
                    };
                    run_linear(rt, inp, &layer.out_proj, &y, true)?;
                    residual_add_f32(rt, &resid.buffer, &y.buffer, None, t_enc, cfg.d_model)?;
                }
            }

            // FFN: final_ln -> fc1 + bias + erf GELU -> fc2 + bias + residual.
            match self.precision {
                WhisperPrecision::F32 => {
                    layer_norm_f32(
                        rt,
                        &resid.buffer,
                        &layer.final_ln.w,
                        &layer.final_ln.b,
                        &ln_f32.buffer,
                        t_enc,
                        cfg.d_model,
                        eps,
                    )?;
                    run_linear(rt, LinearInput::F32(&ln_f32), &layer.fc1, &ffn_mid, false)?;
                    bias_gelu_erf_f32(
                        rt,
                        &ffn_mid.buffer,
                        layer.fc1.bias.as_ref().map(|b| &b.buffer),
                        t_enc,
                        cfg.encoder_ffn_dim,
                    )?;
                    run_linear(rt, LinearInput::F32(&ffn_mid), &layer.fc2, &y, false)?;
                    residual_add_f32(
                        rt,
                        &resid.buffer,
                        &y.buffer,
                        layer.fc2.bias.as_ref().map(|b| &b.buffer),
                        t_enc,
                        cfg.d_model,
                    )?;
                }
                WhisperPrecision::Bf16 => {
                    let ll = ln_low.as_ref().unwrap();
                    let fl = ffn_low.as_ref().unwrap();
                    layer_norm_cast_bf16(
                        rt,
                        &resid.buffer,
                        &layer.final_ln.w,
                        &layer.final_ln.b,
                        &ll.buffer,
                        t_enc,
                        cfg.d_model,
                        eps,
                    )?;
                    run_linear(rt, LinearInput::Bf16(ll), &layer.fc1, &ffn_mid, false)?;
                    bias_gelu_erf_cast_bf16(
                        rt,
                        &ffn_mid.buffer,
                        layer.fc1.bias.as_ref().map(|b| &b.buffer),
                        &fl.buffer,
                        t_enc,
                        cfg.encoder_ffn_dim,
                    )?;
                    run_linear(rt, LinearInput::Bf16(fl), &layer.fc2, &y, true)?;
                    residual_add_f32(rt, &resid.buffer, &y.buffer, None, t_enc, cfg.d_model)?;
                }
                WhisperPrecision::F16 => {
                    let ll = ln_low.as_ref().unwrap();
                    let fl = ffn_low.as_ref().unwrap();
                    layer_norm_cast_f16(
                        rt,
                        &resid.buffer,
                        &layer.final_ln.w,
                        &layer.final_ln.b,
                        &ll.buffer,
                        t_enc,
                        cfg.d_model,
                        eps,
                    )?;
                    run_linear(rt, LinearInput::F16(ll), &layer.fc1, &ffn_mid, false)?;
                    bias_gelu_erf_cast_f16(
                        rt,
                        &ffn_mid.buffer,
                        layer.fc1.bias.as_ref().map(|b| &b.buffer),
                        &fl.buffer,
                        t_enc,
                        cfg.encoder_ffn_dim,
                    )?;
                    run_linear(rt, LinearInput::F16(fl), &layer.fc2, &y, true)?;
                    residual_add_f32(rt, &resid.buffer, &y.buffer, None, t_enc, cfg.d_model)?;
                }
                WhisperPrecision::Int8 => {
                    let (qa, qf, sa) = (
                        i8_q_d.as_ref().unwrap(),
                        i8_q_ffn.as_ref().unwrap(),
                        i8_s.as_ref().unwrap(),
                    );
                    layer_norm_f32(
                        rt,
                        &resid.buffer,
                        &layer.final_ln.w,
                        &layer.final_ln.b,
                        &ln_f32.buffer,
                        t_enc,
                        cfg.d_model,
                        eps,
                    )?;
                    nn::quantize_i8_rows(rt, &ln_f32.buffer, qa, sa, t_enc, cfg.d_model)?;
                    let inp = LinearInput::Int8 {
                        q: qa,
                        scales: sa,
                        m: t_enc,
                        k: cfg.d_model,
                    };
                    run_linear(rt, inp, &layer.fc1, &ffn_mid, true)?;
                    bias_gelu_erf_f32(rt, &ffn_mid.buffer, None, t_enc, cfg.encoder_ffn_dim)?;
                    nn::quantize_i8_rows(rt, &ffn_mid.buffer, qf, sa, t_enc, cfg.encoder_ffn_dim)?;
                    let inp = LinearInput::Int8 {
                        q: qf,
                        scales: sa,
                        m: t_enc,
                        k: cfg.encoder_ffn_dim,
                    };
                    run_linear(rt, inp, &layer.fc2, &y, true)?;
                    residual_add_f32(rt, &resid.buffer, &y.buffer, None, t_enc, cfg.d_model)?;
                }
            }
        }

        // 5. Final encoder LayerNorm.
        let hidden = rt.alloc_tensor_unzeroed(&[te, d], DType::F32)?;
        layer_norm_f32(
            rt,
            &resid.buffer,
            &self.enc_ln.w,
            &self.enc_ln.b,
            &hidden.buffer,
            t_enc,
            cfg.d_model,
            eps,
        )?;

        // 6. Precompute per-layer cross-attention K_cross and V_cross once on GPU.
        let staged_enc = StagedInput::from_f32(rt, &hidden, self.precision)?;
        let mut cross_kv = Vec::with_capacity(self.dec_layers.len());
        for dl in &self.dec_layers {
            let kf32 = rt.alloc_tensor_unzeroed(&[te, d], DType::F32)?;
            let vf32 = rt.alloc_tensor_unzeroed(&[te, d], DType::F32)?;
            run_linear(
                rt,
                staged_enc.as_input(&hidden, self.precision),
                &dl.cross_k,
                &kf32,
                false,
            )?;
            run_linear(
                rt,
                staged_enc.as_input(&hidden, self.precision),
                &dl.cross_v,
                &vf32,
                true,
            )?;
            match self.precision {
                WhisperPrecision::Bf16 => {
                    let kbf = rt.alloc_tensor_unzeroed(&[te, d], DType::BF16)?;
                    let vbf = rt.alloc_tensor_unzeroed(&[te, d], DType::BF16)?;
                    cast_f32_to_bf16_into(&kf32, &kbf)?;
                    cast_f32_to_bf16_into(&vf32, &vbf)?;
                    cross_kv.push((kbf.buffer, vbf.buffer));
                }
                WhisperPrecision::F16 => {
                    let kf16 = rt.alloc_tensor_unzeroed(&[te, d], DType::F16)?;
                    let vf16 = rt.alloc_tensor_unzeroed(&[te, d], DType::F16)?;
                    cast_f32_to_f16_into(&kf32, &kf16)?;
                    cast_f32_to_f16_into(&vf32, &vf16)?;
                    cross_kv.push((kf16.buffer, vf16.buffer));
                }
                WhisperPrecision::F32 | WhisperPrecision::Int8 => {
                    cross_kv.push((kf32.buffer, vf32.buffer));
                }
            }
        }

        Ok(EncoderOutput {
            hidden,
            t_enc,
            cross_kv,
        })
    }

    /// Allocate a fresh decoder session with GPU self-attention KV caches sized to `max_target_positions`.
    pub fn new_decoder_session(&self) -> Result<WhisperDecoderSession, String> {
        let rt = &self.rt;
        let cfg = &self.cfg;
        let d = cfg.d_model as usize;
        let ffn = cfg.decoder_ffn_dim as usize;
        let cap = cfg.max_target_positions as usize;
        let kv_bytes = cap
            .checked_mul(d)
            .and_then(|n| n.checked_mul(4))
            .ok_or("WhisperDecoderSession: KV cache byte size overflows")?;

        let mut self_k = Vec::with_capacity(cfg.decoder_layers as usize);
        let mut self_v = Vec::with_capacity(cfg.decoder_layers as usize);
        for _ in 0..cfg.decoder_layers {
            self_k.push(rt.alloc_buffer(kv_bytes)?);
            self_v.push(rt.alloc_buffer(kv_bytes)?);
        }
        let decode_scratch = DecodeScratch::new(rt, 1, cfg.decoder_attention_heads, cap, WHISPER_HEAD_DIM)?;

        let low_dt = match self.precision {
            WhisperPrecision::Bf16 => Some(DType::BF16),
            WhisperPrecision::F16 => Some(DType::F16),
            _ => None,
        };
        let alloc_low = |shape: &[usize]| -> Result<Option<Tensor>, String> {
            match low_dt {
                Some(dt) => Ok(Some(rt.alloc_tensor_unzeroed(shape, dt)?)),
                None => Ok(None),
            }
        };

        let (step_i8_q_d, step_i8_q_ffn, step_i8_s) = if self.precision == WhisperPrecision::Int8 {
            (
                Some(rt.alloc_buffer(d.max(1))?),
                Some(rt.alloc_buffer(ffn.max(1))?),
                Some(rt.alloc_buffer(4)?),
            )
        } else {
            (None, None, None)
        };

        Ok(WhisperDecoderSession {
            self_k,
            self_v,
            decode_scratch,
            kv_capacity: cfg.max_target_positions,
            pos: 0,
            step_resid: rt.alloc_tensor_unzeroed(&[1, d], DType::F32)?,
            step_ln_f32: rt.alloc_tensor_unzeroed(&[1, d], DType::F32)?,
            step_ln_low: alloc_low(&[1, d])?,
            step_q: rt.alloc_tensor_unzeroed(&[1, d], DType::F32)?,
            step_k: rt.alloc_tensor_unzeroed(&[1, d], DType::F32)?,
            step_v: rt.alloc_tensor_unzeroed(&[1, d], DType::F32)?,
            step_q_low: alloc_low(&[1, d])?,
            step_attn: rt.alloc_tensor_unzeroed(&[1, d], DType::F32)?,
            step_attn_low: alloc_low(&[1, d])?,
            step_y: rt.alloc_tensor_unzeroed(&[1, d], DType::F32)?,
            step_ffn: rt.alloc_tensor_unzeroed(&[1, ffn], DType::F32)?,
            step_ffn_low: alloc_low(&[1, ffn])?,
            step_logits: rt.alloc_tensor_unzeroed(&[1, cfg.vocab_size as usize], DType::F32)?,
            step_i8_q_d,
            step_i8_q_ffn,
            step_i8_s,
        })
    }

    fn validate_decoder_call(
        &self,
        what: &str,
        enc: &EncoderOutput,
        tokens: &[u32],
        pos: u32,
        kv_capacity: u32,
    ) -> Result<(), String> {
        self.check_runtime_precision(what)?;
        if !enc.hidden.buffer.belongs_to(&self.rt) || enc.cross_kv.len() != self.dec_layers.len() {
            return Err(format!("{what}: encoder output does not match this model/runtime"));
        }
        if tokens.is_empty() {
            return Err(format!("{what}: tokens must not be empty"));
        }
        let t_q = u32::try_from(tokens.len()).map_err(|_| format!("{what}: token count exceeds u32"))?;
        let end = pos
            .checked_add(t_q)
            .ok_or_else(|| format!("{what}: position + token count overflows u32"))?;
        if end > kv_capacity || end > self.cfg.max_target_positions {
            return Err(format!(
                "{what}: position {pos} + {t_q} tokens exceeds max_target_positions {}",
                self.cfg.max_target_positions
            ));
        }
        if let Some(&bad) = tokens.iter().find(|&&id| id >= self.cfg.vocab_size) {
            return Err(format!("{what}: token id {bad} >= vocab_size {}", self.cfg.vocab_size));
        }
        Ok(())
    }

    /// Advance `session` by `tokens` (prefill `len > 1` or single-step decode `len == 1`)
    /// and return the last token's `[vocab_size]` logits.
    pub fn decode_step(
        &self,
        session: &mut WhisperDecoderSession,
        enc: &EncoderOutput,
        tokens: &[u32],
    ) -> Result<Vec<f32>, String> {
        const WHAT: &str = "WhisperModel::decode_step";
        let v = self.cfg.vocab_size as usize;
        // An empty `tokens` is refused before the read runs.
        let last = tokens.len().saturating_sub(1) * v;
        self.decode_mapped(WHAT, session, enc, tokens, |logits| logits.copy_out(last..last + v))?
    }

    /// Like [`Self::decode_step`], returning logits for every token in `tokens` (`[tokens.len(), vocab_size]`).
    pub fn decode_step_all_logits(
        &self,
        session: &mut WhisperDecoderSession,
        enc: &EncoderOutput,
        tokens: &[u32],
    ) -> Result<Vec<f32>, String> {
        const WHAT: &str = "WhisperModel::decode_step_all_logits";
        let want = tokens.len() * (self.cfg.vocab_size as usize);
        self.decode_mapped(WHAT, session, enc, tokens, |logits| logits.copy_out(0..want))?
    }

    /// One single-token [`Self::decode_step`] without the copy: `f` gets the
    /// `[vocab_size]` logits in place, in the session's own StorageModeShared
    /// logits buffer, and its result is returned. Mutable, so a sampler can
    /// apply logit rules where the row lies ([`Self::transcribe_pcm`] does).
    /// The same bits `decode_step` returns and the same refusals, which come
    /// before `f` is called: a refused or failed step never calls it.
    ///
    /// `f` runs under the runtime's host-access lease (a
    /// [`GpuBuffer::try_contents_f32`] mapping), so no work can be encoded on
    /// the runtime until it returns. The session has advanced by then.
    pub fn decode_step_with<R>(
        &self,
        session: &mut WhisperDecoderSession,
        enc: &EncoderOutput,
        token: u32,
        f: impl FnOnce(&mut [f32]) -> R,
    ) -> Result<R, String> {
        const WHAT: &str = "WhisperModel::decode_step_with";
        let v = self.cfg.vocab_size as usize;
        self.decode_mapped(WHAT, session, enc, &[token], |logits| f(&mut logits[..v]))
    }

    /// One chunk's autoregressive decode with Whisper's timestamp logit rules
    /// ([`Self::transcribe_pcm`] step 3): run `sot_seq`, then sample up to
    /// `max_new` tokens, stopping at `eot`. The prompt's row is copied once
    /// (the batch pass's buffer is not the session's); every later token is
    /// decoded and sampled in place in the session's logits buffer
    /// ([`Self::decode_step_with`]), the rules applied where the row lies.
    /// Step `k > 0` decodes the token step `k - 1` chose, so nothing is
    /// decoded after the last step or after `eot`.
    fn decode_chunk(
        &self,
        session: &mut WhisperDecoderSession,
        enc: &EncoderOutput,
        sot_seq: &[u32],
        max_new: usize,
        temperature: f32,
        rules: ChunkRules<'_>,
    ) -> Result<ChunkTokens, String> {
        let tok = rules.tok;
        session.reset();
        let prompt_row = self.decode_step(session, enc, sot_seq)?;
        let no_speech_prob = tok
            .no_speech()
            .and_then(|ns_id| softmax_prob_at(&prompt_row, ns_id as usize))
            .unwrap_or(0.0);
        let mut prompt_row = Some(prompt_row);
        let mut prev_id = 0u32;
        let mut out = ChunkTokens {
            generated: Vec::new(),
            logprobs: Vec::new(),
            probs: Vec::new(),
            no_speech_prob,
        };
        let mut last_timestamp_id: Option<u32> = None;
        for step in 0..max_new {
            let generated = &out.generated;
            let pick = |logits: &mut [f32]| {
                apply_whisper_logit_rules(
                    logits,
                    step,
                    generated,
                    tok,
                    rules.always_suppress,
                    rules.begin_suppress,
                    self.cfg.max_initial_timestamp_index,
                    last_timestamp_id,
                );
                select_next_token(logits, temperature, step as u64)
            };
            let (next_id, logp, prob) = match prompt_row.take() {
                Some(mut row) => pick(&mut row)?,
                None => self.decode_step_with(session, enc, prev_id, pick)??,
            };
            if next_id == tok.eot() {
                break;
            }
            if tok.is_timestamp(next_id) {
                last_timestamp_id = Some(next_id);
            }
            out.generated.push(next_id);
            out.logprobs.push(logp);
            out.probs.push(prob);
            prev_id = next_id;
        }
        Ok(out)
    }

    /// Run `tokens` and hand `read` the host mapping of their
    /// `[tokens.len(), vocab_size]` logits: the session's own buffer for one
    /// token, the batch pass's for several. The position advances once the
    /// GPU work succeeded, before the read.
    fn decode_mapped<R>(
        &self,
        what: &str,
        session: &mut WhisperDecoderSession,
        enc: &EncoderOutput,
        tokens: &[u32],
        read: impl FnOnce(&mut HostMapping<'_, f32>) -> R,
    ) -> Result<R, String> {
        self.validate_decoder_call(what, enc, tokens, session.pos, session.kv_capacity)?;
        let scope = self.rt.async_scope();
        let ran = if tokens.len() == 1 {
            self.decode_single_inner(session, enc, tokens[0])
        } else {
            self.decode_batch_inner(session, enc, tokens, None)
        };
        let waited = self.rt.synchronize();
        drop(scope);
        let logits_buf = ran?;
        waited?;
        session.pos += tokens.len() as u32;
        let mut logits = logits_buf.try_contents_f32()?;
        Ok(read(&mut logits))
    }

    /// Single-token autoregressive decode step using `nn::flash_attn_decode_values` and
    /// pre-allocated session scratch buffers (zero per-step tensor allocations for F32/Bf16/F16).
    fn decode_single_inner(
        &self,
        s: &mut WhisperDecoderSession,
        enc: &EncoderOutput,
        token: u32,
    ) -> Result<GpuBuffer, String> {
        let rt = &self.rt;
        let cfg = &self.cfg;
        let pos = s.pos;
        let d = cfg.d_model;
        let eps = cfg.layer_norm_eps;
        let scale = 1.0 / (WHISPER_HEAD_DIM as f32).sqrt();

        let ids_buf = rt.alloc_buffer_from_u32(&[token])?;
        embed_token_pos_f32(
            rt,
            &ids_buf,
            &self.dec_embed_tokens_f32,
            &self.dec_embed_positions,
            &s.step_resid.buffer,
            1,
            d,
            cfg.vocab_size,
            pos,
            cfg.max_target_positions,
        )?;

        let kv_offset_buf = rt.alloc_buffer_from_u32(&[pos * d])?;
        let kv_cap_elems = s.kv_capacity * d;
        let self_attn_dims = AttnDims {
            batch: 1,
            tq: 1,
            heads: cfg.decoder_attention_heads,
            heads_kv: cfg.decoder_attention_heads,
            window: 0,
            scale,
        };

        for (layer_idx, layer) in self.dec_layers.iter().enumerate() {
            // 1. Causal self-attention.
            match self.precision {
                WhisperPrecision::F32 => {
                    layer_norm_f32(
                        rt,
                        &s.step_resid.buffer,
                        &layer.self_attn_ln.w,
                        &layer.self_attn_ln.b,
                        &s.step_ln_f32.buffer,
                        1,
                        d,
                        eps,
                    )?;
                    run_linear(rt, LinearInput::F32(&s.step_ln_f32), &layer.self_q, &s.step_q, true)?;
                    run_linear(rt, LinearInput::F32(&s.step_ln_f32), &layer.self_k, &s.step_k, false)?;
                    run_linear(rt, LinearInput::F32(&s.step_ln_f32), &layer.self_v, &s.step_v, true)?;
                }
                WhisperPrecision::Bf16 => {
                    let ll = s.step_ln_low.as_ref().unwrap();
                    layer_norm_cast_bf16(
                        rt,
                        &s.step_resid.buffer,
                        &layer.self_attn_ln.w,
                        &layer.self_attn_ln.b,
                        &ll.buffer,
                        1,
                        d,
                        eps,
                    )?;
                    run_linear(rt, LinearInput::Bf16(ll), &layer.self_q, &s.step_q, true)?;
                    run_linear(rt, LinearInput::Bf16(ll), &layer.self_k, &s.step_k, false)?;
                    run_linear(rt, LinearInput::Bf16(ll), &layer.self_v, &s.step_v, true)?;
                }
                WhisperPrecision::F16 => {
                    let ll = s.step_ln_low.as_ref().unwrap();
                    layer_norm_cast_f16(
                        rt,
                        &s.step_resid.buffer,
                        &layer.self_attn_ln.w,
                        &layer.self_attn_ln.b,
                        &ll.buffer,
                        1,
                        d,
                        eps,
                    )?;
                    run_linear(rt, LinearInput::F16(ll), &layer.self_q, &s.step_q, true)?;
                    run_linear(rt, LinearInput::F16(ll), &layer.self_k, &s.step_k, false)?;
                    run_linear(rt, LinearInput::F16(ll), &layer.self_v, &s.step_v, true)?;
                }
                WhisperPrecision::Int8 => {
                    let (qa, sa) = (s.step_i8_q_d.as_ref().unwrap(), s.step_i8_s.as_ref().unwrap());
                    layer_norm_f32(
                        rt,
                        &s.step_resid.buffer,
                        &layer.self_attn_ln.w,
                        &layer.self_attn_ln.b,
                        &s.step_ln_f32.buffer,
                        1,
                        d,
                        eps,
                    )?;
                    nn::quantize_i8_rows(rt, &s.step_ln_f32.buffer, qa, sa, 1, d)?;
                    run_linear(
                        rt,
                        LinearInput::Int8 {
                            q: qa,
                            scales: sa,
                            m: 1,
                            k: d,
                        },
                        &layer.self_q,
                        &s.step_q,
                        true,
                    )?;
                    run_linear(
                        rt,
                        LinearInput::Int8 {
                            q: qa,
                            scales: sa,
                            m: 1,
                            k: d,
                        },
                        &layer.self_k,
                        &s.step_k,
                        false,
                    )?;
                    run_linear(
                        rt,
                        LinearInput::Int8 {
                            q: qa,
                            scales: sa,
                            m: 1,
                            k: d,
                        },
                        &layer.self_v,
                        &s.step_v,
                        true,
                    )?;
                }
            }

            nn::kv_store_timestep_pair(
                rt,
                &s.step_k.buffer,
                &s.step_v.buffer,
                &s.self_k[layer_idx],
                &s.self_v[layer_idx],
                &kv_offset_buf,
                d,
                kv_cap_elems,
            )?;

            nn::flash_attn_decode_values(
                rt,
                &s.step_q.buffer,
                &s.self_k[layer_idx],
                &s.self_v[layer_idx],
                &s.step_attn.buffer,
                &s.decode_scratch,
                pos + 1,
                pos,
                0,
                self_attn_dims,
                WHISPER_HEAD_DIM,
                s.kv_capacity as usize,
                false,
            )?;

            self.run_proj_residual_step(
                &s.step_attn,
                s.step_attn_low.as_ref(),
                s.step_i8_q_d.as_ref(),
                s.step_i8_s.as_ref(),
                &layer.self_out,
                &s.step_y,
                &s.step_resid,
            )?;

            // 2. Cross-attention against precomputed K_cross / V_cross.
            match self.precision {
                WhisperPrecision::F32 => {
                    layer_norm_f32(
                        rt,
                        &s.step_resid.buffer,
                        &layer.cross_attn_ln.w,
                        &layer.cross_attn_ln.b,
                        &s.step_ln_f32.buffer,
                        1,
                        d,
                        eps,
                    )?;
                    run_linear(rt, LinearInput::F32(&s.step_ln_f32), &layer.cross_q, &s.step_q, true)?;
                    cross_attn_h64_f32(
                        rt,
                        &s.step_q.buffer,
                        &enc.cross_kv[layer_idx].0,
                        &enc.cross_kv[layer_idx].1,
                        &s.step_attn.buffer,
                        1,
                        enc.t_enc,
                        cfg.decoder_attention_heads,
                        scale,
                        None,
                    )?;
                }
                WhisperPrecision::Bf16 => {
                    let ll = s.step_ln_low.as_ref().unwrap();
                    let ql = s.step_q_low.as_ref().unwrap();
                    layer_norm_cast_bf16(
                        rt,
                        &s.step_resid.buffer,
                        &layer.cross_attn_ln.w,
                        &layer.cross_attn_ln.b,
                        &ll.buffer,
                        1,
                        d,
                        eps,
                    )?;
                    run_linear(rt, LinearInput::Bf16(ll), &layer.cross_q, &s.step_q, true)?;
                    cast_f32_to_bf16_into(&s.step_q, ql)?;
                    cross_attn_h64_bf16(
                        rt,
                        &ql.buffer,
                        &enc.cross_kv[layer_idx].0,
                        &enc.cross_kv[layer_idx].1,
                        &s.step_attn.buffer,
                        1,
                        enc.t_enc,
                        cfg.decoder_attention_heads,
                        scale,
                        None,
                    )?;
                }
                WhisperPrecision::F16 => {
                    let ll = s.step_ln_low.as_ref().unwrap();
                    let ql = s.step_q_low.as_ref().unwrap();
                    layer_norm_cast_f16(
                        rt,
                        &s.step_resid.buffer,
                        &layer.cross_attn_ln.w,
                        &layer.cross_attn_ln.b,
                        &ll.buffer,
                        1,
                        d,
                        eps,
                    )?;
                    run_linear(rt, LinearInput::F16(ll), &layer.cross_q, &s.step_q, true)?;
                    cast_f32_to_f16_into(&s.step_q, ql)?;
                    cross_attn_h64_f16(
                        rt,
                        &ql.buffer,
                        &enc.cross_kv[layer_idx].0,
                        &enc.cross_kv[layer_idx].1,
                        &s.step_attn.buffer,
                        1,
                        enc.t_enc,
                        cfg.decoder_attention_heads,
                        scale,
                        None,
                    )?;
                }
                WhisperPrecision::Int8 => {
                    let (qa, sa) = (s.step_i8_q_d.as_ref().unwrap(), s.step_i8_s.as_ref().unwrap());
                    layer_norm_f32(
                        rt,
                        &s.step_resid.buffer,
                        &layer.cross_attn_ln.w,
                        &layer.cross_attn_ln.b,
                        &s.step_ln_f32.buffer,
                        1,
                        d,
                        eps,
                    )?;
                    nn::quantize_i8_rows(rt, &s.step_ln_f32.buffer, qa, sa, 1, d)?;
                    run_linear(
                        rt,
                        LinearInput::Int8 {
                            q: qa,
                            scales: sa,
                            m: 1,
                            k: d,
                        },
                        &layer.cross_q,
                        &s.step_q,
                        true,
                    )?;
                    cross_attn_h64_f32(
                        rt,
                        &s.step_q.buffer,
                        &enc.cross_kv[layer_idx].0,
                        &enc.cross_kv[layer_idx].1,
                        &s.step_attn.buffer,
                        1,
                        enc.t_enc,
                        cfg.decoder_attention_heads,
                        scale,
                        None,
                    )?;
                }
            }

            self.run_proj_residual_step(
                &s.step_attn,
                s.step_attn_low.as_ref(),
                s.step_i8_q_d.as_ref(),
                s.step_i8_s.as_ref(),
                &layer.cross_out,
                &s.step_y,
                &s.step_resid,
            )?;

            // 3. FFN.
            match self.precision {
                WhisperPrecision::F32 => {
                    layer_norm_f32(
                        rt,
                        &s.step_resid.buffer,
                        &layer.final_ln.w,
                        &layer.final_ln.b,
                        &s.step_ln_f32.buffer,
                        1,
                        d,
                        eps,
                    )?;
                    run_linear(rt, LinearInput::F32(&s.step_ln_f32), &layer.fc1, &s.step_ffn, false)?;
                    bias_gelu_erf_f32(
                        rt,
                        &s.step_ffn.buffer,
                        layer.fc1.bias.as_ref().map(|b| &b.buffer),
                        1,
                        cfg.decoder_ffn_dim,
                    )?;
                    run_linear(rt, LinearInput::F32(&s.step_ffn), &layer.fc2, &s.step_y, false)?;
                    residual_add_f32(
                        rt,
                        &s.step_resid.buffer,
                        &s.step_y.buffer,
                        layer.fc2.bias.as_ref().map(|b| &b.buffer),
                        1,
                        d,
                    )?;
                }
                WhisperPrecision::Bf16 => {
                    let ll = s.step_ln_low.as_ref().unwrap();
                    let fl = s.step_ffn_low.as_ref().unwrap();
                    layer_norm_cast_bf16(
                        rt,
                        &s.step_resid.buffer,
                        &layer.final_ln.w,
                        &layer.final_ln.b,
                        &ll.buffer,
                        1,
                        d,
                        eps,
                    )?;
                    run_linear(rt, LinearInput::Bf16(ll), &layer.fc1, &s.step_ffn, false)?;
                    bias_gelu_erf_cast_bf16(
                        rt,
                        &s.step_ffn.buffer,
                        layer.fc1.bias.as_ref().map(|b| &b.buffer),
                        &fl.buffer,
                        1,
                        cfg.decoder_ffn_dim,
                    )?;
                    run_linear(rt, LinearInput::Bf16(fl), &layer.fc2, &s.step_y, true)?;
                    residual_add_f32(rt, &s.step_resid.buffer, &s.step_y.buffer, None, 1, d)?;
                }
                WhisperPrecision::F16 => {
                    let ll = s.step_ln_low.as_ref().unwrap();
                    let fl = s.step_ffn_low.as_ref().unwrap();
                    layer_norm_cast_f16(
                        rt,
                        &s.step_resid.buffer,
                        &layer.final_ln.w,
                        &layer.final_ln.b,
                        &ll.buffer,
                        1,
                        d,
                        eps,
                    )?;
                    run_linear(rt, LinearInput::F16(ll), &layer.fc1, &s.step_ffn, false)?;
                    bias_gelu_erf_cast_f16(
                        rt,
                        &s.step_ffn.buffer,
                        layer.fc1.bias.as_ref().map(|b| &b.buffer),
                        &fl.buffer,
                        1,
                        cfg.decoder_ffn_dim,
                    )?;
                    run_linear(rt, LinearInput::F16(fl), &layer.fc2, &s.step_y, true)?;
                    residual_add_f32(rt, &s.step_resid.buffer, &s.step_y.buffer, None, 1, d)?;
                }
                WhisperPrecision::Int8 => {
                    let (qa, qf, sa) = (
                        s.step_i8_q_d.as_ref().unwrap(),
                        s.step_i8_q_ffn.as_ref().unwrap(),
                        s.step_i8_s.as_ref().unwrap(),
                    );
                    layer_norm_f32(
                        rt,
                        &s.step_resid.buffer,
                        &layer.final_ln.w,
                        &layer.final_ln.b,
                        &s.step_ln_f32.buffer,
                        1,
                        d,
                        eps,
                    )?;
                    nn::quantize_i8_rows(rt, &s.step_ln_f32.buffer, qa, sa, 1, d)?;
                    run_linear(
                        rt,
                        LinearInput::Int8 {
                            q: qa,
                            scales: sa,
                            m: 1,
                            k: d,
                        },
                        &layer.fc1,
                        &s.step_ffn,
                        true,
                    )?;
                    bias_gelu_erf_f32(rt, &s.step_ffn.buffer, None, 1, cfg.decoder_ffn_dim)?;
                    nn::quantize_i8_rows(rt, &s.step_ffn.buffer, qf, sa, 1, cfg.decoder_ffn_dim)?;
                    run_linear(
                        rt,
                        LinearInput::Int8 {
                            q: qf,
                            scales: sa,
                            m: 1,
                            k: cfg.decoder_ffn_dim,
                        },
                        &layer.fc2,
                        &s.step_y,
                        true,
                    )?;
                    residual_add_f32(rt, &s.step_resid.buffer, &s.step_y.buffer, None, 1, d)?;
                }
            }
        }

        // Final decoder LayerNorm + LM head.
        match self.precision {
            WhisperPrecision::F32 => {
                layer_norm_f32(
                    rt,
                    &s.step_resid.buffer,
                    &self.dec_ln.w,
                    &self.dec_ln.b,
                    &s.step_ln_f32.buffer,
                    1,
                    d,
                    eps,
                )?;
                run_linear(
                    rt,
                    LinearInput::F32(&s.step_ln_f32),
                    &self.lm_head,
                    &s.step_logits,
                    false,
                )?;
            }
            WhisperPrecision::Bf16 => {
                let ll = s.step_ln_low.as_ref().unwrap();
                layer_norm_cast_bf16(
                    rt,
                    &s.step_resid.buffer,
                    &self.dec_ln.w,
                    &self.dec_ln.b,
                    &ll.buffer,
                    1,
                    d,
                    eps,
                )?;
                run_linear(rt, LinearInput::Bf16(ll), &self.lm_head, &s.step_logits, false)?;
            }
            WhisperPrecision::F16 => {
                let ll = s.step_ln_low.as_ref().unwrap();
                layer_norm_cast_f16(
                    rt,
                    &s.step_resid.buffer,
                    &self.dec_ln.w,
                    &self.dec_ln.b,
                    &ll.buffer,
                    1,
                    d,
                    eps,
                )?;
                run_linear(rt, LinearInput::F16(ll), &self.lm_head, &s.step_logits, false)?;
            }
            WhisperPrecision::Int8 => {
                let (qa, sa) = (s.step_i8_q_d.as_ref().unwrap(), s.step_i8_s.as_ref().unwrap());
                layer_norm_f32(
                    rt,
                    &s.step_resid.buffer,
                    &self.dec_ln.w,
                    &self.dec_ln.b,
                    &s.step_ln_f32.buffer,
                    1,
                    d,
                    eps,
                )?;
                nn::quantize_i8_rows(rt, &s.step_ln_f32.buffer, qa, sa, 1, d)?;
                run_linear(
                    rt,
                    LinearInput::Int8 {
                        q: qa,
                        scales: sa,
                        m: 1,
                        k: d,
                    },
                    &self.lm_head,
                    &s.step_logits,
                    false,
                )?;
            }
        }

        Ok(s.step_logits.buffer.clone())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_proj_residual_step(
        &self,
        attn_f32: &Tensor,
        attn_low: Option<&Tensor>,
        i8_q: Option<&GpuBuffer>,
        i8_s: Option<&GpuBuffer>,
        proj: &DeviceLinear,
        y: &Tensor,
        resid: &Tensor,
    ) -> Result<(), String> {
        let rt = &self.rt;
        let rows = attn_f32.shape[0] as u32;
        let d = self.cfg.d_model;
        match self.precision {
            WhisperPrecision::F32 => {
                run_linear(rt, LinearInput::F32(attn_f32), proj, y, false)?;
                residual_add_f32(
                    rt,
                    &resid.buffer,
                    &y.buffer,
                    proj.bias.as_ref().map(|b| &b.buffer),
                    rows,
                    d,
                )
            }
            WhisperPrecision::Bf16 => {
                let al = attn_low.expect("bf16 attn");
                cast_f32_to_bf16_into(attn_f32, al)?;
                run_linear(rt, LinearInput::Bf16(al), proj, y, true)?;
                residual_add_f32(rt, &resid.buffer, &y.buffer, None, rows, d)
            }
            WhisperPrecision::F16 => {
                let al = attn_low.expect("f16 attn");
                cast_f32_to_f16_into(attn_f32, al)?;
                run_linear(rt, LinearInput::F16(al), proj, y, true)?;
                residual_add_f32(rt, &resid.buffer, &y.buffer, None, rows, d)
            }
            WhisperPrecision::Int8 => {
                let (qa, sa) = (i8_q.expect("i8 q"), i8_s.expect("i8 s"));
                nn::quantize_i8_rows(rt, &attn_f32.buffer, qa, sa, rows, d)?;
                run_linear(
                    rt,
                    LinearInput::Int8 {
                        q: qa,
                        scales: sa,
                        m: rows,
                        k: d,
                    },
                    proj,
                    y,
                    true,
                )?;
                residual_add_f32(rt, &resid.buffer, &y.buffer, None, rows, d)
            }
        }
    }

    /// Batched decoder forward (`tokens.len() >= 1`, writes into `s`'s KV cache at `s.pos`,
    /// optionally extracts cross-attention alignment head probabilities into `align_out`).
    fn decode_batch_inner(
        &self,
        s: &mut WhisperDecoderSession,
        enc: &EncoderOutput,
        tokens: &[u32],
        align_out: Option<(&GpuBuffer, u32)>,
    ) -> Result<GpuBuffer, String> {
        let rt = &self.rt;
        let cfg = &self.cfg;
        let tq = tokens.len() as u32;
        let tq_us = tokens.len();
        let d = cfg.d_model;
        let d_us = d as usize;
        let ffn = cfg.decoder_ffn_dim;
        let ffn_us = ffn as usize;
        let pos = s.pos;
        let eps = cfg.layer_norm_eps;
        let scale = 1.0 / (WHISPER_HEAD_DIM as f32).sqrt();

        let ids_buf = rt.alloc_buffer_from_u32(tokens)?;
        let resid = rt.alloc_tensor_unzeroed(&[tq_us, d_us], DType::F32)?;
        embed_token_pos_f32(
            rt,
            &ids_buf,
            &self.dec_embed_tokens_f32,
            &self.dec_embed_positions,
            &resid.buffer,
            tq,
            d,
            cfg.vocab_size,
            pos,
            cfg.max_target_positions,
        )?;

        let ln_f32 = rt.alloc_tensor_unzeroed(&[tq_us, d_us], DType::F32)?;
        let low_dt = match self.precision {
            WhisperPrecision::Bf16 => Some(DType::BF16),
            WhisperPrecision::F16 => Some(DType::F16),
            _ => None,
        };
        let ln_low = match low_dt {
            Some(dt) => Some(rt.alloc_tensor_unzeroed(&[tq_us, d_us], dt)?),
            None => None,
        };
        let q = rt.alloc_tensor_unzeroed(&[tq_us, d_us], DType::F32)?;
        let k = rt.alloc_tensor_unzeroed(&[tq_us, d_us], DType::F32)?;
        let v = rt.alloc_tensor_unzeroed(&[tq_us, d_us], DType::F32)?;
        let q_low = match low_dt {
            Some(dt) => Some(rt.alloc_tensor_unzeroed(&[tq_us, d_us], dt)?),
            None => None,
        };
        let attn = rt.alloc_tensor_unzeroed(&[tq_us, d_us], DType::F32)?;
        let attn_low = match low_dt {
            Some(dt) => Some(rt.alloc_tensor_unzeroed(&[tq_us, d_us], dt)?),
            None => None,
        };
        let y = rt.alloc_tensor_unzeroed(&[tq_us, d_us], DType::F32)?;
        let ffn_mid = rt.alloc_tensor_unzeroed(&[tq_us, ffn_us], DType::F32)?;
        let ffn_low = match low_dt {
            Some(dt) => Some(rt.alloc_tensor_unzeroed(&[tq_us, ffn_us], dt)?),
            None => None,
        };
        let (i8_q_d, i8_q_ffn, i8_s) = if self.precision == WhisperPrecision::Int8 {
            (
                Some(rt.alloc_buffer((tq_us * d_us).max(1))?),
                Some(rt.alloc_buffer((tq_us * ffn_us).max(1))?),
                Some(rt.alloc_buffer(tq_us.max(1) * 4)?),
            )
        } else {
            (None, None, None)
        };

        let kv_offset_buf = rt.alloc_buffer_from_u32(&[pos * d])?;
        let kv_cap_elems = s.kv_capacity * d;
        let tkv_buf = rt.alloc_buffer_from_u32(&[pos + tq])?;
        let q_pos_buf = rt.alloc_buffer_from_u32(&[pos])?;
        let kv_pos_buf = rt.alloc_buffer_from_u32(&[0])?;
        let self_attn_dims = AttnDims {
            batch: 1,
            tq,
            heads: cfg.decoder_attention_heads,
            heads_kv: cfg.decoder_attention_heads,
            window: 0,
            scale,
        };

        for (layer_idx, layer) in self.dec_layers.iter().enumerate() {
            // 1. Causal self-attention.
            match self.precision {
                WhisperPrecision::F32 => {
                    layer_norm_f32(
                        rt,
                        &resid.buffer,
                        &layer.self_attn_ln.w,
                        &layer.self_attn_ln.b,
                        &ln_f32.buffer,
                        tq,
                        d,
                        eps,
                    )?;
                    run_linear(rt, LinearInput::F32(&ln_f32), &layer.self_q, &q, true)?;
                    run_linear(rt, LinearInput::F32(&ln_f32), &layer.self_k, &k, false)?;
                    run_linear(rt, LinearInput::F32(&ln_f32), &layer.self_v, &v, true)?;
                }
                WhisperPrecision::Bf16 => {
                    let ll = ln_low.as_ref().unwrap();
                    layer_norm_cast_bf16(
                        rt,
                        &resid.buffer,
                        &layer.self_attn_ln.w,
                        &layer.self_attn_ln.b,
                        &ll.buffer,
                        tq,
                        d,
                        eps,
                    )?;
                    run_linear(rt, LinearInput::Bf16(ll), &layer.self_q, &q, true)?;
                    run_linear(rt, LinearInput::Bf16(ll), &layer.self_k, &k, false)?;
                    run_linear(rt, LinearInput::Bf16(ll), &layer.self_v, &v, true)?;
                }
                WhisperPrecision::F16 => {
                    let ll = ln_low.as_ref().unwrap();
                    layer_norm_cast_f16(
                        rt,
                        &resid.buffer,
                        &layer.self_attn_ln.w,
                        &layer.self_attn_ln.b,
                        &ll.buffer,
                        tq,
                        d,
                        eps,
                    )?;
                    run_linear(rt, LinearInput::F16(ll), &layer.self_q, &q, true)?;
                    run_linear(rt, LinearInput::F16(ll), &layer.self_k, &k, false)?;
                    run_linear(rt, LinearInput::F16(ll), &layer.self_v, &v, true)?;
                }
                WhisperPrecision::Int8 => {
                    let (qa, sa) = (i8_q_d.as_ref().unwrap(), i8_s.as_ref().unwrap());
                    layer_norm_f32(
                        rt,
                        &resid.buffer,
                        &layer.self_attn_ln.w,
                        &layer.self_attn_ln.b,
                        &ln_f32.buffer,
                        tq,
                        d,
                        eps,
                    )?;
                    nn::quantize_i8_rows(rt, &ln_f32.buffer, qa, sa, tq, d)?;
                    run_linear(
                        rt,
                        LinearInput::Int8 {
                            q: qa,
                            scales: sa,
                            m: tq,
                            k: d,
                        },
                        &layer.self_q,
                        &q,
                        true,
                    )?;
                    run_linear(
                        rt,
                        LinearInput::Int8 {
                            q: qa,
                            scales: sa,
                            m: tq,
                            k: d,
                        },
                        &layer.self_k,
                        &k,
                        false,
                    )?;
                    run_linear(
                        rt,
                        LinearInput::Int8 {
                            q: qa,
                            scales: sa,
                            m: tq,
                            k: d,
                        },
                        &layer.self_v,
                        &v,
                        true,
                    )?;
                }
            }

            nn::kv_store_timestep_pair(
                rt,
                &k.buffer,
                &v.buffer,
                &s.self_k[layer_idx],
                &s.self_v[layer_idx],
                &kv_offset_buf,
                tq * d,
                kv_cap_elems,
            )?;

            if tq == 1 {
                nn::flash_attn_decode_values(
                    rt,
                    &q.buffer,
                    &s.self_k[layer_idx],
                    &s.self_v[layer_idx],
                    &attn.buffer,
                    &s.decode_scratch,
                    pos + 1,
                    pos,
                    0,
                    self_attn_dims,
                    WHISPER_HEAD_DIM,
                    s.kv_capacity as usize,
                    false,
                )?;
            } else {
                nn::flash_attn_rows(
                    rt,
                    &q.buffer,
                    &s.self_k[layer_idx],
                    &s.self_v[layer_idx],
                    &attn.buffer,
                    &tkv_buf,
                    &q_pos_buf,
                    &kv_pos_buf,
                    self_attn_dims,
                    WHISPER_HEAD_DIM,
                    false,
                )?;
            }

            self.run_proj_residual_step(
                &attn,
                attn_low.as_ref(),
                i8_q_d.as_ref(),
                i8_s.as_ref(),
                &layer.self_out,
                &y,
                &resid,
            )?;

            // 2. Cross-attention (optionally extracting alignment weights for this layer's alignment heads).
            let layer_align = match (align_out, &layer.align_head_slots) {
                (Some((out_buf, n_align)), Some(slots)) if n_align > 0 => Some(CrossAttnAlign {
                    head_slots: slots,
                    out: out_buf,
                    n_align,
                }),
                _ => None,
            };

            match self.precision {
                WhisperPrecision::F32 => {
                    layer_norm_f32(
                        rt,
                        &resid.buffer,
                        &layer.cross_attn_ln.w,
                        &layer.cross_attn_ln.b,
                        &ln_f32.buffer,
                        tq,
                        d,
                        eps,
                    )?;
                    run_linear(rt, LinearInput::F32(&ln_f32), &layer.cross_q, &q, true)?;
                    cross_attn_h64_f32(
                        rt,
                        &q.buffer,
                        &enc.cross_kv[layer_idx].0,
                        &enc.cross_kv[layer_idx].1,
                        &attn.buffer,
                        tq,
                        enc.t_enc,
                        cfg.decoder_attention_heads,
                        scale,
                        layer_align,
                    )?;
                }
                WhisperPrecision::Bf16 => {
                    let ll = ln_low.as_ref().unwrap();
                    let ql = q_low.as_ref().unwrap();
                    layer_norm_cast_bf16(
                        rt,
                        &resid.buffer,
                        &layer.cross_attn_ln.w,
                        &layer.cross_attn_ln.b,
                        &ll.buffer,
                        tq,
                        d,
                        eps,
                    )?;
                    run_linear(rt, LinearInput::Bf16(ll), &layer.cross_q, &q, true)?;
                    cast_f32_to_bf16_into(&q, ql)?;
                    cross_attn_h64_bf16(
                        rt,
                        &ql.buffer,
                        &enc.cross_kv[layer_idx].0,
                        &enc.cross_kv[layer_idx].1,
                        &attn.buffer,
                        tq,
                        enc.t_enc,
                        cfg.decoder_attention_heads,
                        scale,
                        layer_align,
                    )?;
                }
                WhisperPrecision::F16 => {
                    let ll = ln_low.as_ref().unwrap();
                    let ql = q_low.as_ref().unwrap();
                    layer_norm_cast_f16(
                        rt,
                        &resid.buffer,
                        &layer.cross_attn_ln.w,
                        &layer.cross_attn_ln.b,
                        &ll.buffer,
                        tq,
                        d,
                        eps,
                    )?;
                    run_linear(rt, LinearInput::F16(ll), &layer.cross_q, &q, true)?;
                    cast_f32_to_f16_into(&q, ql)?;
                    cross_attn_h64_f16(
                        rt,
                        &ql.buffer,
                        &enc.cross_kv[layer_idx].0,
                        &enc.cross_kv[layer_idx].1,
                        &attn.buffer,
                        tq,
                        enc.t_enc,
                        cfg.decoder_attention_heads,
                        scale,
                        layer_align,
                    )?;
                }
                WhisperPrecision::Int8 => {
                    let (qa, sa) = (i8_q_d.as_ref().unwrap(), i8_s.as_ref().unwrap());
                    layer_norm_f32(
                        rt,
                        &resid.buffer,
                        &layer.cross_attn_ln.w,
                        &layer.cross_attn_ln.b,
                        &ln_f32.buffer,
                        tq,
                        d,
                        eps,
                    )?;
                    nn::quantize_i8_rows(rt, &ln_f32.buffer, qa, sa, tq, d)?;
                    run_linear(
                        rt,
                        LinearInput::Int8 {
                            q: qa,
                            scales: sa,
                            m: tq,
                            k: d,
                        },
                        &layer.cross_q,
                        &q,
                        true,
                    )?;
                    cross_attn_h64_f32(
                        rt,
                        &q.buffer,
                        &enc.cross_kv[layer_idx].0,
                        &enc.cross_kv[layer_idx].1,
                        &attn.buffer,
                        tq,
                        enc.t_enc,
                        cfg.decoder_attention_heads,
                        scale,
                        layer_align,
                    )?;
                }
            }

            self.run_proj_residual_step(
                &attn,
                attn_low.as_ref(),
                i8_q_d.as_ref(),
                i8_s.as_ref(),
                &layer.cross_out,
                &y,
                &resid,
            )?;

            // 3. FFN.
            match self.precision {
                WhisperPrecision::F32 => {
                    layer_norm_f32(
                        rt,
                        &resid.buffer,
                        &layer.final_ln.w,
                        &layer.final_ln.b,
                        &ln_f32.buffer,
                        tq,
                        d,
                        eps,
                    )?;
                    run_linear(rt, LinearInput::F32(&ln_f32), &layer.fc1, &ffn_mid, false)?;
                    bias_gelu_erf_f32(rt, &ffn_mid.buffer, layer.fc1.bias.as_ref().map(|b| &b.buffer), tq, ffn)?;
                    run_linear(rt, LinearInput::F32(&ffn_mid), &layer.fc2, &y, false)?;
                    residual_add_f32(
                        rt,
                        &resid.buffer,
                        &y.buffer,
                        layer.fc2.bias.as_ref().map(|b| &b.buffer),
                        tq,
                        d,
                    )?;
                }
                WhisperPrecision::Bf16 => {
                    let ll = ln_low.as_ref().unwrap();
                    let fl = ffn_low.as_ref().unwrap();
                    layer_norm_cast_bf16(
                        rt,
                        &resid.buffer,
                        &layer.final_ln.w,
                        &layer.final_ln.b,
                        &ll.buffer,
                        tq,
                        d,
                        eps,
                    )?;
                    run_linear(rt, LinearInput::Bf16(ll), &layer.fc1, &ffn_mid, false)?;
                    bias_gelu_erf_cast_bf16(
                        rt,
                        &ffn_mid.buffer,
                        layer.fc1.bias.as_ref().map(|b| &b.buffer),
                        &fl.buffer,
                        tq,
                        ffn,
                    )?;
                    run_linear(rt, LinearInput::Bf16(fl), &layer.fc2, &y, true)?;
                    residual_add_f32(rt, &resid.buffer, &y.buffer, None, tq, d)?;
                }
                WhisperPrecision::F16 => {
                    let ll = ln_low.as_ref().unwrap();
                    let fl = ffn_low.as_ref().unwrap();
                    layer_norm_cast_f16(
                        rt,
                        &resid.buffer,
                        &layer.final_ln.w,
                        &layer.final_ln.b,
                        &ll.buffer,
                        tq,
                        d,
                        eps,
                    )?;
                    run_linear(rt, LinearInput::F16(ll), &layer.fc1, &ffn_mid, false)?;
                    bias_gelu_erf_cast_f16(
                        rt,
                        &ffn_mid.buffer,
                        layer.fc1.bias.as_ref().map(|b| &b.buffer),
                        &fl.buffer,
                        tq,
                        ffn,
                    )?;
                    run_linear(rt, LinearInput::F16(fl), &layer.fc2, &y, true)?;
                    residual_add_f32(rt, &resid.buffer, &y.buffer, None, tq, d)?;
                }
                WhisperPrecision::Int8 => {
                    let (qa, qf, sa) = (
                        i8_q_d.as_ref().unwrap(),
                        i8_q_ffn.as_ref().unwrap(),
                        i8_s.as_ref().unwrap(),
                    );
                    layer_norm_f32(
                        rt,
                        &resid.buffer,
                        &layer.final_ln.w,
                        &layer.final_ln.b,
                        &ln_f32.buffer,
                        tq,
                        d,
                        eps,
                    )?;
                    nn::quantize_i8_rows(rt, &ln_f32.buffer, qa, sa, tq, d)?;
                    run_linear(
                        rt,
                        LinearInput::Int8 {
                            q: qa,
                            scales: sa,
                            m: tq,
                            k: d,
                        },
                        &layer.fc1,
                        &ffn_mid,
                        true,
                    )?;
                    bias_gelu_erf_f32(rt, &ffn_mid.buffer, None, tq, ffn)?;
                    nn::quantize_i8_rows(rt, &ffn_mid.buffer, qf, sa, tq, ffn)?;
                    run_linear(
                        rt,
                        LinearInput::Int8 {
                            q: qf,
                            scales: sa,
                            m: tq,
                            k: ffn,
                        },
                        &layer.fc2,
                        &y,
                        true,
                    )?;
                    residual_add_f32(rt, &resid.buffer, &y.buffer, None, tq, d)?;
                }
            }
        }

        // Final decoder LayerNorm + LM head.
        let logits = rt.alloc_tensor_unzeroed(&[tq_us, cfg.vocab_size as usize], DType::F32)?;
        match self.precision {
            WhisperPrecision::F32 => {
                layer_norm_f32(
                    rt,
                    &resid.buffer,
                    &self.dec_ln.w,
                    &self.dec_ln.b,
                    &ln_f32.buffer,
                    tq,
                    d,
                    eps,
                )?;
                run_linear(rt, LinearInput::F32(&ln_f32), &self.lm_head, &logits, false)?;
            }
            WhisperPrecision::Bf16 => {
                let ll = ln_low.as_ref().unwrap();
                layer_norm_cast_bf16(
                    rt,
                    &resid.buffer,
                    &self.dec_ln.w,
                    &self.dec_ln.b,
                    &ll.buffer,
                    tq,
                    d,
                    eps,
                )?;
                run_linear(rt, LinearInput::Bf16(ll), &self.lm_head, &logits, false)?;
            }
            WhisperPrecision::F16 => {
                let ll = ln_low.as_ref().unwrap();
                layer_norm_cast_f16(
                    rt,
                    &resid.buffer,
                    &self.dec_ln.w,
                    &self.dec_ln.b,
                    &ll.buffer,
                    tq,
                    d,
                    eps,
                )?;
                run_linear(rt, LinearInput::F16(ll), &self.lm_head, &logits, false)?;
            }
            WhisperPrecision::Int8 => {
                let (qa, sa) = (i8_q_d.as_ref().unwrap(), i8_s.as_ref().unwrap());
                layer_norm_f32(
                    rt,
                    &resid.buffer,
                    &self.dec_ln.w,
                    &self.dec_ln.b,
                    &ln_f32.buffer,
                    tq,
                    d,
                    eps,
                )?;
                nn::quantize_i8_rows(rt, &ln_f32.buffer, qa, sa, tq, d)?;
                run_linear(
                    rt,
                    LinearInput::Int8 {
                        q: qa,
                        scales: sa,
                        m: tq,
                        k: d,
                    },
                    &self.lm_head,
                    &logits,
                    false,
                )?;
            }
        }
        Ok(logits.buffer)
    }

    /// Run one batched teacher-forced decoder pass over `tokens` (`[sot..., text...]`)
    /// and return `(logits [T_q, vocab], raw_align [n_align, T_q, T_enc])` extracted in-pass
    /// from the configured `alignment_heads`.
    pub fn extract_raw_alignment(&self, enc: &EncoderOutput, tokens: &[u32]) -> Result<(Vec<f32>, Vec<f32>), String> {
        const WHAT: &str = "WhisperModel::extract_raw_alignment";
        let mut session = self.new_decoder_session()?;
        self.validate_decoder_call(WHAT, enc, tokens, 0, session.kv_capacity)?;
        let n_align = u32::try_from(self.cfg.alignment_heads.len())
            .map_err(|_| format!("{WHAT}: alignment_heads count exceeds u32"))?;
        if n_align == 0 {
            return Err(format!("{WHAT}: WhisperConfig::alignment_heads is empty"));
        }
        let align_elems = (n_align as usize)
            .checked_mul(tokens.len())
            .and_then(|v| v.checked_mul(enc.t_enc as usize))
            .ok_or_else(|| format!("{WHAT}: alignment buffer size overflows"))?;
        let raw_align = self.rt.alloc_buffer(align_elems * 4)?;

        let scope = self.rt.async_scope();
        let ran = self.decode_batch_inner(&mut session, enc, tokens, Some((&raw_align, n_align)));
        let waited = self.rt.synchronize();
        drop(scope);
        let logits_buf = ran?;
        waited?;

        let logits_want = tokens.len() * (self.cfg.vocab_size as usize);
        let logits = logits_buf.try_read_f32()?[..logits_want].to_vec();
        let align = raw_align.try_read_f32()?[..align_elems].to_vec();
        Ok((logits, align))
    }

    /// Extract normalized, median-filtered, head-averaged alignment matrix
    /// `[text_tokens.len(), num_frames]` on GPU for `[sot_prefix..., text_tokens...]`.
    pub fn compute_alignment_matrix_gpu(
        &self,
        enc: &EncoderOutput,
        sot_prefix: &[u32],
        text_tokens: &[u32],
        num_frames: usize,
        medfilt_width: usize,
    ) -> Result<Vec<f32>, String> {
        const WHAT: &str = "WhisperModel::compute_alignment_matrix_gpu";
        if text_tokens.is_empty() {
            return Err(format!("{WHAT}: text_tokens must not be empty"));
        }
        if num_frames == 0 || num_frames > enc.t_enc as usize {
            return Err(format!("{WHAT}: num_frames {num_frames} must be in 1..={}", enc.t_enc));
        }
        if medfilt_width == 0 || medfilt_width.is_multiple_of(2) || medfilt_width > WHISPER_MAX_MEDFILT_WIDTH as usize {
            return Err(format!(
                "{WHAT}: medfilt_width {medfilt_width} must be odd in 1..={WHISPER_MAX_MEDFILT_WIDTH}"
            ));
        }
        let mut full_tokens = Vec::with_capacity(sot_prefix.len() + text_tokens.len());
        full_tokens.extend_from_slice(sot_prefix);
        full_tokens.extend_from_slice(text_tokens);
        let (_, raw_all) = self.extract_raw_alignment(enc, &full_tokens)?;

        let n_align = self.cfg.alignment_heads.len();
        let t_q = full_tokens.len();
        let t_enc = enc.t_enc as usize;
        let sot_len = sot_prefix.len();
        let n_tok = text_tokens.len();

        // Slice [n_align, sot_len..sot_len+n_tok, 0..num_frames] cleanly into compact GPU input.
        let mut compact = Vec::with_capacity(n_align * n_tok * num_frames);
        for h in 0..n_align {
            for t in 0..n_tok {
                let src_base = (h * t_q + (sot_len + t)) * t_enc;
                compact.extend_from_slice(&raw_all[src_base..src_base + num_frames]);
            }
        }
        let in_buf = self.rt.alloc_buffer(compact.len() * 4)?;
        in_buf
            .try_write_f32(&compact)
            .map_err(|e| format!("{WHAT}: upload compact alignment weights: {e}"))?;
        let out_elems = n_tok * num_frames;
        let out_buf = self.rt.alloc_buffer(out_elems * 4)?;

        let scope = self.rt.async_scope();
        let ran = align_zscore_median_mean_f32(
            &self.rt,
            &in_buf,
            &out_buf,
            n_align as u32,
            n_tok as u32,
            num_frames as u32,
            medfilt_width as u32,
        );
        let waited = self.rt.synchronize();
        drop(scope);
        ran?;
        waited?;

        let out = out_buf.try_read_f32()?;
        Ok(out[..out_elems].to_vec())
    }

    /// Transcribe an audio or video file (WAV, MP3, M4A, MP4, MOV, etc. via native
    /// macOS AudioToolbox / AVFoundation decoding to 16 kHz mono PCM).
    pub fn transcribe_file(&self, audio_path: &Path, opts: &TranscribeOptions) -> Result<TranscriptionResult, String> {
        let pcm = load_audio_16k(audio_path)?;
        self.transcribe_pcm(&pcm, opts)
    }

    /// Transcribe 16 kHz mono f32 PCM samples using a 30-second sliding seek window,
    /// Whisper timestamp decoding rules, and optional GPU+DTW word-level timestamps.
    pub fn transcribe_pcm(&self, pcm_16k: &[f32], opts: &TranscribeOptions) -> Result<TranscriptionResult, String> {
        const WHAT: &str = "WhisperModel::transcribe_pcm";
        self.check_runtime_precision(WHAT)?;
        opts.validate()?;
        validate_pcm_finite(pcm_16k)?;
        let tok = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| format!("{WHAT}: model has no WhisperTokenizer loaded (attach via with_tokenizer or load from dir with tokenizer.json)"))?;

        let total_t0 = Instant::now();
        let total_samples = pcm_16k.len();
        let duration = total_samples as f64 / (SAMPLE_RATE as f64);
        if total_samples == 0 {
            return Ok(TranscriptionResult {
                text: String::new(),
                language: opts.language.clone(),
                duration: 0.0,
                segments: Vec::new(),
                timing: TranscriptionTiming::default(),
            });
        }

        let mut timing = TranscriptionTiming::default();
        let mut session = self.new_decoder_session()?;
        let mut resolved_lang = opts.language.clone();

        // Build global suppression set once.
        let mut always_suppress: BTreeSet<u32> = BTreeSet::new();
        for &id in &self.cfg.suppress_tokens {
            if id < self.cfg.vocab_size {
                always_suppress.insert(id);
            }
        }
        for id in tok.non_speech_tokens() {
            if id < self.cfg.vocab_size {
                always_suppress.insert(id);
            }
        }
        always_suppress.insert(tok.sot());
        always_suppress.insert(tok.no_timestamps());
        for id in [
            tok.transcribe(),
            tok.translate(),
            tok.no_speech(),
            tok.start_of_lm(),
            tok.start_of_prev(),
        ]
        .into_iter()
        .flatten()
        {
            always_suppress.insert(id);
        }
        for (_, lang_id) in tok.all_language_tokens() {
            always_suppress.insert(lang_id);
        }
        // Never suppress EOT or timestamps in the always-suppress set.
        always_suppress.remove(&tok.eot());
        let ts_begin = tok.timestamp_begin();
        let ts_end = tok.timestamp_end();
        always_suppress.retain(|&id| !(id >= ts_begin && id <= ts_end));

        let mut begin_suppress: BTreeSet<u32> = self.cfg.begin_suppress_tokens.iter().copied().collect();
        begin_suppress.insert(tok.eot());
        if let Ok(space_ids) = tok.encode(" ") {
            for id in space_ids {
                begin_suppress.insert(id);
            }
        }

        let mut segments: Vec<TranscriptSegment> = Vec::new();
        let mut seek_sample = 0usize;

        while seek_sample < total_samples {
            timing.chunks += 1;
            let time_offset = seek_sample as f64 / (SAMPLE_RATE as f64);
            let remaining_samples = (total_samples - seek_sample).min(CHUNK_SAMPLES);
            let chunk_duration = remaining_samples as f64 / (SAMPLE_RATE as f64);
            let active_enc_frames = remaining_samples
                .div_ceil(HOP_LENGTH)
                .div_ceil(2)
                .clamp(1, self.cfg.max_source_positions as usize);

            // 1. GPU log-mel spectrogram for this 30s window.
            let t_mel = Instant::now();
            let padded = prepare_chunk_padded_30s(pcm_16k, seek_sample)?;
            let mel_gpu = self.compute_log_mel_gpu(&padded, N_FRAMES as u32)?;
            timing.mel_ms += t_mel.elapsed().as_secs_f64() * 1e3;

            // 2. GPU audio encoder + cross-KV cache.
            let t_enc = Instant::now();
            let enc = self.encode_mel_gpu(&mel_gpu, N_FRAMES as u32)?;
            timing.encode_ms += t_enc.elapsed().as_secs_f64() * 1e3;

            // Auto-detect language on the first chunk if multilingual and unspecified.
            if resolved_lang.is_none() && tok.is_multilingual() {
                session.reset();
                let best_lang = self.decode_step_with(&mut session, &enc, tok.sot(), |logits| {
                    let mut best_lang: Option<(String, f32)> = None;
                    for (code, id) in tok.all_language_tokens() {
                        if (id as usize) < logits.len() {
                            let v = logits[id as usize];
                            if best_lang.as_ref().is_none_or(|(_, bv)| v > *bv) {
                                best_lang = Some((code, v));
                            }
                        }
                    }
                    best_lang
                })?;
                resolved_lang = best_lang.map(|(code, _)| code);
            }

            let sot_seq = tok.sot_sequence(resolved_lang.as_deref(), opts.task == WhisperTask::Translate, true)?;
            let max_new = opts
                .max_tokens_per_chunk
                .min((self.cfg.max_target_positions as usize).saturating_sub(sot_seq.len()));
            if max_new == 0 {
                break;
            }

            // 3. GPU autoregressive decoding with Whisper timestamp logit rules.
            let t_dec = Instant::now();
            let sampled = self.decode_chunk(
                &mut session,
                &enc,
                &sot_seq,
                max_new,
                opts.temperature,
                ChunkRules {
                    tok,
                    always_suppress: &always_suppress,
                    begin_suppress: &begin_suppress,
                },
            )?;
            timing.tokens_generated += sampled.generated.len();
            timing.decode_ms += t_dec.elapsed().as_secs_f64() * 1e3;
            let ChunkTokens {
                generated,
                logprobs: gen_logprobs,
                probs: gen_probs,
                no_speech_prob,
            } = sampled;

            let avg_logprob = if gen_logprobs.is_empty() {
                0.0
            } else {
                gen_logprobs.iter().sum::<f64>() / (gen_logprobs.len() as f64)
            };

            let skip_no_speech = opts.no_speech_threshold.is_some_and(|ns_thr| {
                no_speech_prob > ns_thr && opts.logprob_threshold.is_none_or(|lp_thr| avg_logprob < lp_thr)
            });

            // Parse timestamp-delimited segments within this chunk.
            let mut last_ts_sec = 0.0f64;
            let raw_segs = split_chunk_segments(&generated, &gen_probs, tok, chunk_duration);

            if !skip_no_speech {
                for raw in raw_segs {
                    if let Some(end_rel) = raw.end_rel_sec {
                        last_ts_sec = last_ts_sec.max(end_rel);
                    }
                    if raw.text_tokens.is_empty() {
                        continue;
                    }
                    let seg_text = tok.decode(&raw.text_tokens, true);
                    if seg_text.trim().is_empty() {
                        continue;
                    }
                    let comp_ratio = byte_compression_ratio(seg_text.as_bytes());
                    let seg_start = time_offset + raw.start_rel_sec;
                    let seg_end = (time_offset + raw.end_rel_sec.unwrap_or(chunk_duration)).min(duration);

                    let words = if opts.word_timestamps && !self.cfg.alignment_heads.is_empty() {
                        let t_align = Instant::now();
                        let w = self.align_segment_words(
                            &enc,
                            tok,
                            &sot_seq,
                            &raw.text_tokens,
                            &raw.text_probs,
                            resolved_lang.as_deref(),
                            time_offset,
                            active_enc_frames,
                            opts,
                        )?;
                        timing.align_ms += t_align.elapsed().as_secs_f64() * 1e3;
                        w
                    } else {
                        Vec::new()
                    };

                    let (final_start, final_end) = if let (Some(first), Some(last)) = (words.first(), words.last()) {
                        (first.start, last.end.max(first.start))
                    } else {
                        (seg_start, seg_end.max(seg_start))
                    };

                    segments.push(TranscriptSegment {
                        id: segments.len(),
                        start: final_start,
                        end: final_end,
                        text: seg_text,
                        words,
                        avg_logprob,
                        no_speech_prob,
                        compression_ratio: comp_ratio,
                    });
                }
            }

            // Advance 30-second sliding seek pointer.
            if seek_sample + CHUNK_SAMPLES >= total_samples {
                break;
            }
            let advance_samples = if last_ts_sec > 0.0 && last_ts_sec < 29.9 {
                let raw_adv = (last_ts_sec * (SAMPLE_RATE as f64)).round() as usize;
                let aligned = (raw_adv / HOP_LENGTH) * HOP_LENGTH;
                aligned.max(SAMPLE_RATE as usize) // guarantee >= 1s forward progress
            } else {
                CHUNK_SAMPLES
            };
            seek_sample = seek_sample.saturating_add(advance_samples);
        }

        timing.total_ms = total_t0.elapsed().as_secs_f64() * 1e3;
        let full_text = segments
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join("")
            .trim()
            .to_string();

        Ok(TranscriptionResult {
            text: full_text,
            language: resolved_lang,
            duration,
            segments,
            timing,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn align_segment_words(
        &self,
        enc: &EncoderOutput,
        tok: &WhisperTokenizer,
        sot_seq: &[u32],
        text_tokens: &[u32],
        text_probs: &[f32],
        language: Option<&str>,
        time_offset: f64,
        active_enc_frames: usize,
        opts: &TranscribeOptions,
    ) -> Result<Vec<WordTimestamp>, String> {
        let max_text = (self.cfg.max_target_positions as usize).saturating_sub(sot_seq.len());
        let n_use = text_tokens.len().min(max_text);
        if n_use == 0 {
            return Ok(Vec::new());
        }
        let tokens_slice = &text_tokens[..n_use];
        let probs_slice = &text_probs[..n_use];
        let (words, word_tokens) = tok.split_to_word_tokens(tokens_slice, language);
        if words.is_empty() {
            return Ok(Vec::new());
        }
        let weights_mean =
            self.compute_alignment_matrix_gpu(enc, sot_seq, tokens_slice, active_enc_frames, opts.medfilt_width)?;
        align_words(
            &weights_mean,
            tokens_slice.len(),
            active_enc_frames,
            &words,
            &word_tokens,
            probs_slice,
            time_offset,
            Some(active_enc_frames),
            &opts.align_options,
        )
    }
}

// ---------------------------------------------------------------------------
// Transcription options, results, and decoding helpers
// ---------------------------------------------------------------------------

/// Whisper decoding task.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WhisperTask {
    Transcribe,
    Translate,
}

/// Options governing [`WhisperModel::transcribe_pcm`] and [`WhisperModel::transcribe_file`].
#[derive(Clone, Debug)]
pub struct TranscribeOptions {
    pub language: Option<String>,
    pub task: WhisperTask,
    pub word_timestamps: bool,
    pub temperature: f32,
    pub compression_ratio_threshold: Option<f64>,
    pub logprob_threshold: Option<f64>,
    pub no_speech_threshold: Option<f64>,
    pub max_tokens_per_chunk: usize,
    pub beam_size: usize,
    pub align_options: AlignOptions,
    pub medfilt_width: usize,
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        Self {
            language: None,
            task: WhisperTask::Transcribe,
            word_timestamps: false,
            temperature: 0.0,
            compression_ratio_threshold: Some(2.4),
            logprob_threshold: Some(-1.0),
            no_speech_threshold: Some(0.6),
            max_tokens_per_chunk: 224,
            beam_size: 1,
            align_options: AlignOptions::default(),
            medfilt_width: DEFAULT_MEDFILT_WIDTH,
        }
    }
}

impl TranscribeOptions {
    pub fn validate(&self) -> Result<(), String> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(format!(
                "TranscribeOptions: temperature must be finite and >= 0, got {}",
                self.temperature
            ));
        }
        if self.max_tokens_per_chunk == 0 {
            return Err("TranscribeOptions: max_tokens_per_chunk must be >= 1".into());
        }
        if self.beam_size == 0 {
            return Err("TranscribeOptions: beam_size must be >= 1".into());
        }
        if self.medfilt_width == 0
            || self.medfilt_width.is_multiple_of(2)
            || self.medfilt_width > WHISPER_MAX_MEDFILT_WIDTH as usize
        {
            return Err(format!(
                "TranscribeOptions: medfilt_width {} must be odd in 1..={WHISPER_MAX_MEDFILT_WIDTH}",
                self.medfilt_width
            ));
        }
        Ok(())
    }
}

/// Wall-clock breakdown of a [`WhisperModel::transcribe_pcm`] call.
#[derive(Clone, Copy, Debug, Default)]
pub struct TranscriptionTiming {
    pub mel_ms: f64,
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub align_ms: f64,
    pub total_ms: f64,
    pub chunks: usize,
    pub tokens_generated: usize,
}

/// Full output of [`WhisperModel::transcribe_pcm`] / [`WhisperModel::transcribe_file`].
#[derive(Clone, Debug)]
pub struct TranscriptionResult {
    pub text: String,
    pub language: Option<String>,
    pub duration: f64,
    pub segments: Vec<TranscriptSegment>,
    pub timing: TranscriptionTiming,
}

impl TranscriptionResult {
    /// Collect all word-level timestamps across all segments in order.
    pub fn all_words(&self) -> Vec<WordTimestamp> {
        self.segments.iter().flat_map(|s| s.words.iter().cloned()).collect()
    }
}

struct RawChunkSegment {
    start_rel_sec: f64,
    end_rel_sec: Option<f64>,
    text_tokens: Vec<u32>,
    text_probs: Vec<f32>,
}

fn split_chunk_segments(
    tokens: &[u32],
    probs: &[f32],
    tok: &WhisperTokenizer,
    chunk_duration: f64,
) -> Vec<RawChunkSegment> {
    let mut out = Vec::new();
    let mut cur_start = 0.0f64;
    let mut cur_tokens: Vec<u32> = Vec::new();
    let mut cur_probs: Vec<f32> = Vec::new();

    for (&id, &p) in tokens.iter().zip(probs.iter()) {
        if let Some(ts) = tok.timestamp_seconds(id) {
            let ts = ts.clamp(0.0, chunk_duration.max(0.0));
            if cur_tokens.is_empty() {
                cur_start = ts;
            } else {
                out.push(RawChunkSegment {
                    start_rel_sec: cur_start,
                    end_rel_sec: Some(ts.max(cur_start)),
                    text_tokens: std::mem::take(&mut cur_tokens),
                    text_probs: std::mem::take(&mut cur_probs),
                });
                cur_start = ts;
            }
        } else if !tok.is_special(id) {
            cur_tokens.push(id);
            cur_probs.push(p);
        }
    }
    if !cur_tokens.is_empty() {
        out.push(RawChunkSegment {
            start_rel_sec: cur_start,
            end_rel_sec: None,
            text_tokens: cur_tokens,
            text_probs: cur_probs,
        });
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn apply_whisper_logit_rules(
    logits: &mut [f32],
    step: usize,
    generated: &[u32],
    tok: &WhisperTokenizer,
    always_suppress: &BTreeSet<u32>,
    begin_suppress: &BTreeSet<u32>,
    max_initial_ts_idx: u32,
    last_timestamp_id: Option<u32>,
) {
    let vocab = logits.len();
    let ts_begin = (tok.timestamp_begin() as usize).min(vocab);
    let ts_end_excl = ((tok.timestamp_end() as usize) + 1).min(vocab);
    let eot = tok.eot() as usize;

    for &id in always_suppress {
        if (id as usize) < vocab {
            logits[id as usize] = f32::NEG_INFINITY;
        }
    }
    if step == 0 {
        for &id in begin_suppress {
            if (id as usize) < vocab {
                logits[id as usize] = f32::NEG_INFINITY;
            }
        }
        // Force initial timestamp <= max_initial_timestamp_index (default 1.00s).
        let max_ts = ts_begin
            .saturating_add(max_initial_ts_idx as usize + 1)
            .min(ts_end_excl);
        for slot in &mut logits[max_ts..ts_end_excl] {
            *slot = f32::NEG_INFINITY;
        }
        // First token in timestamp mode must be a timestamp.
        for (i, slot) in logits.iter_mut().enumerate() {
            if i < ts_begin || i >= ts_end_excl {
                *slot = f32::NEG_INFINITY;
            }
        }
        return;
    }

    let last_was_ts = generated.last().is_some_and(|&id| tok.is_timestamp(id));
    let penult_was_ts = generated.len() < 2 || tok.is_timestamp(generated[generated.len() - 2]);

    if last_was_ts {
        if penult_was_ts {
            // Two consecutive timestamps -> must emit text token now (suppress timestamps).
            for slot in &mut logits[ts_begin..ts_end_excl] {
                *slot = f32::NEG_INFINITY;
            }
        } else {
            // Single timestamp ending a segment -> must emit another timestamp or EOT.
            for (i, slot) in logits.iter_mut().enumerate() {
                if i != eot && (i < ts_begin || i >= ts_end_excl) {
                    *slot = f32::NEG_INFINITY;
                }
            }
        }
    }

    // Enforce monotonic non-decreasing timestamps.
    if let Some(last_ts) = last_timestamp_id {
        let min_allowed = if last_was_ts {
            last_ts as usize
        } else {
            (last_ts as usize).saturating_add(1)
        }
        .min(ts_end_excl);
        if min_allowed > ts_begin {
            for slot in &mut logits[ts_begin..min_allowed] {
                *slot = f32::NEG_INFINITY;
            }
        }
    }

    // OpenAI Whisper probability-mass rule: if sum of timestamp probs > max text prob, suppress text.
    if ts_begin < ts_end_excl {
        let max_all = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if max_all.is_finite() {
            let mut ts_sum = 0.0f64;
            for &v in &logits[ts_begin..ts_end_excl] {
                if v.is_finite() {
                    ts_sum += f64::from(v - max_all).exp();
                }
            }
            let ts_logp = if ts_sum > 0.0 { ts_sum.ln() } else { f64::NEG_INFINITY };
            let mut max_text = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if i < ts_begin || i >= ts_end_excl {
                    max_text = max_text.max(v);
                }
            }
            let max_text_logp = if max_text.is_finite() {
                f64::from(max_text - max_all)
            } else {
                f64::NEG_INFINITY
            };
            if ts_logp > max_text_logp {
                for (i, slot) in logits.iter_mut().enumerate() {
                    if i < ts_begin || i >= ts_end_excl {
                        *slot = f32::NEG_INFINITY;
                    }
                }
            }
        }
    }
}

/// The suppression rules one chunk's sampling applies
/// ([`WhisperModel::decode_chunk`]).
#[derive(Clone, Copy)]
struct ChunkRules<'a> {
    tok: &'a WhisperTokenizer,
    always_suppress: &'a BTreeSet<u32>,
    begin_suppress: &'a BTreeSet<u32>,
}

/// One chunk's sampled tokens (`eot` excluded), each one's log-probability
/// and probability, and the no-speech probability of the prompt's row.
struct ChunkTokens {
    generated: Vec<u32>,
    logprobs: Vec<f64>,
    probs: Vec<f32>,
    no_speech_prob: f64,
}

fn softmax_prob_at(logits: &[f32], index: usize) -> Option<f64> {
    let target = *logits.get(index)?;
    if !target.is_finite() {
        return None;
    }
    let max_v = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_v.is_finite() {
        return None;
    }
    let denom: f64 = logits
        .iter()
        .filter(|v| v.is_finite())
        .map(|&v| f64::from(v - max_v).exp())
        .sum();
    if denom <= 0.0 || !denom.is_finite() {
        return None;
    }
    Some(f64::from(target - max_v).exp() / denom)
}

fn select_next_token(logits: &[f32], temperature: f32, step_seed: u64) -> Result<(u32, f64, f32), String> {
    let mut max_v = f32::NEG_INFINITY;
    let mut best_i = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            return Err(format!("whisper decode: NaN logit at token {i}"));
        }
        if v > max_v {
            max_v = v;
            best_i = i;
        }
    }
    if !max_v.is_finite() {
        return Err("whisper decode: all logits are -inf".into());
    }

    let inv_t = if temperature > 0.0 {
        1.0 / f64::from(temperature)
    } else {
        1.0
    };
    let mut denom = 0.0f64;
    for &v in logits {
        if v.is_finite() {
            denom += (f64::from(v - max_v) * inv_t).exp();
        }
    }
    let log_denom = denom.ln();

    if temperature == 0.0 {
        let logp = -log_denom;
        let prob = (logp.exp() as f32).clamp(0.0, 1.0);
        return Ok((best_i as u32, logp, prob));
    }

    // Deterministic temperature sampling seeded by step index.
    let mut z = step_seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    let u = ((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64);
    let mut acc = 0.0f64;
    let mut chosen = best_i;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() {
            acc += (f64::from(v - max_v) * inv_t).exp() / denom;
            if acc >= u {
                chosen = i;
                break;
            }
        }
    }
    let logp = f64::from(logits[chosen] - max_v) * inv_t - log_denom;
    let prob = (logp.exp() as f32).clamp(0.0, 1.0);
    Ok((chosen as u32, logp, prob))
}

/// Zero-dependency LZ77-style byte compression ratio (`raw_len / compressed_estimate`),
/// used to detect repetitive decoder loops (threshold ~2.4, matching Whisper).
fn byte_compression_ratio(bytes: &[u8]) -> f64 {
    if bytes.is_empty() {
        return 1.0;
    }
    let mut compressed = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let start = i.saturating_sub(255);
        let mut best_len = 0usize;
        for j in start..i {
            let mut l = 0usize;
            while i + l < bytes.len() && l < 64 && bytes[j + l] == bytes[i + l] {
                l += 1;
            }
            if l > best_len {
                best_len = l;
            }
        }
        if best_len >= 3 {
            compressed += 2; // (offset, length) pair
            i += best_len;
        } else {
            compressed += 1; // literal byte
            i += 1;
        }
    }
    (bytes.len() as f64) / (compressed.max(1) as f64)
}

/// Re-export `whisper_mel::SAMPLE_RATE` for callers importing `tessl::whisper`.
pub const WHISPER_SAMPLE_RATE: u32 = whisper_mel::SAMPLE_RATE;

#[cfg(test)]
mod decode_chunk_tests {
    use super::*;

    /// The per-chunk loop as `transcribe_pcm` ran it before `decode_chunk`:
    /// every row through `decode_step`'s `Vec`, the rules applied to that
    /// copy, and the next token decoded at the end of the step.
    fn copying_chunk(
        m: &WhisperModel,
        session: &mut WhisperDecoderSession,
        enc: &EncoderOutput,
        sot_seq: &[u32],
        max_new: usize,
        temperature: f32,
        rules: ChunkRules<'_>,
    ) -> Result<ChunkTokens, String> {
        let tok = rules.tok;
        session.reset();
        let mut logits = m.decode_step(session, enc, sot_seq)?;
        let no_speech_prob = tok
            .no_speech()
            .and_then(|ns_id| softmax_prob_at(&logits, ns_id as usize))
            .unwrap_or(0.0);
        let (mut generated, mut logprobs, mut probs) = (Vec::new(), Vec::new(), Vec::new());
        let mut last_timestamp_id: Option<u32> = None;
        for step in 0..max_new {
            apply_whisper_logit_rules(
                &mut logits,
                step,
                &generated,
                tok,
                rules.always_suppress,
                rules.begin_suppress,
                m.cfg.max_initial_timestamp_index,
                last_timestamp_id,
            );
            let (next_id, logp, prob) = select_next_token(&logits, temperature, step as u64)?;
            if next_id == tok.eot() {
                break;
            }
            if tok.is_timestamp(next_id) {
                last_timestamp_id = Some(next_id);
            }
            generated.push(next_id);
            logprobs.push(logp);
            probs.push(prob);
            if step + 1 < max_new {
                logits = m.decode_step(session, enc, &[next_id])?;
            }
        }
        Ok(ChunkTokens {
            generated,
            logprobs,
            probs,
            no_speech_prob,
        })
    }

    /// A multilingual Whisper tokenizer over the 256 GPT-2 byte tokens (no
    /// merges): `eot`, `sot`, seven languages, translate/transcribe, the
    /// LM/prev/no-speech/no-timestamps specials and the 1501 timestamps.
    fn synthetic_tokenizer() -> WhisperTokenizer {
        let mut b2u = ['\0'; 256];
        let mut present = [false; 256];
        for b in (33u8..=126).chain(161..=172).chain(174..=255) {
            b2u[b as usize] = b as char;
            present[b as usize] = true;
        }
        let mut n = 0u32;
        for (b, &is_present) in present.iter().enumerate() {
            if !is_present {
                b2u[b] = char::from_u32(256 + n).unwrap();
                n += 1;
            }
        }
        let esc = |s: &str| -> String {
            let mut out = String::from("\"");
            for ch in s.chars() {
                match ch {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    c => out.push(c),
                }
            }
            out.push('"');
            out
        };
        let vocab: Vec<String> = b2u
            .iter()
            .enumerate()
            .map(|(id, ch)| format!("{}:{id}", esc(&ch.to_string())))
            .collect();
        let mut added = vec!["<|endoftext|>".to_string(), "<|startoftranscript|>".to_string()];
        added.extend(["en", "zh", "de", "es", "fr", "ja", "yue"].map(|l| format!("<|{l}|>")));
        added.extend(
            [
                "translate",
                "transcribe",
                "startoflm",
                "startofprev",
                "nospeech",
                "notimestamps",
            ]
            .map(|s| format!("<|{s}|>")),
        );
        added.extend((0..=1500u32).map(|step| format!("<|{:.2}|>", f64::from(step) * 0.02)));
        let added: Vec<String> = added
            .iter()
            .enumerate()
            .map(|(i, c)| format!("{{\"id\":{},\"content\":{},\"special\":true}}", 256 + i, esc(c)))
            .collect();
        let json = format!(
            "{{\"model\":{{\"type\":\"BPE\",\"vocab\":{{{}}},\"merges\":[]}},\"added_tokens\":[{}]}}",
            vocab.join(","),
            added.join(",")
        );
        WhisperTokenizer::from_json(&json).unwrap()
    }

    /// `decode_chunk` (sampling in place through `decode_step_with`) picks the
    /// same tokens, with bit-identical log-probabilities, probabilities and
    /// no-speech probability, as the copying loop it replaced, greedy and at
    /// temperature 0.8, in every precision. The vocabulary is mostly
    /// timestamp tokens, so the timestamp rules act on almost every step.
    #[test]
    fn decode_chunk_samples_what_the_copying_loop_sampled() {
        let rt = GpuRuntime::new().unwrap();
        let tok = synthetic_tokenizer();
        let cfg = WhisperConfig {
            d_model: 128,
            encoder_layers: 2,
            decoder_layers: 2,
            encoder_attention_heads: 2,
            decoder_attention_heads: 2,
            encoder_ffn_dim: 256,
            decoder_ffn_dim: 256,
            num_mel_bins: 80,
            max_source_positions: 64,
            max_target_positions: 40,
            vocab_size: u32::try_from(tok.vocab_size()).unwrap(),
            layer_norm_eps: DEFAULT_LAYER_NORM_EPS,
            alignment_heads: vec![(0, 1), (1, 0)],
            suppress_tokens: vec![],
            begin_suppress_tokens: vec![],
            lang_to_id: Default::default(),
            decoder_start_token_id: Some(tok.sot()),
            eos_token_id: Some(tok.eot()),
            no_timestamps_token_id: Some(tok.no_timestamps()),
            max_initial_timestamp_index: 50,
        };
        cfg.validate().unwrap();
        let weights = WhisperHostWeights::synthetic(&cfg, 11).unwrap();
        let mel: Vec<f32> = (0..80 * 128)
            .map(|i| ((i * 7919 % 1000) as f32 / 1000.0 - 0.5) * 0.5)
            .collect();
        let sot_seq = tok.sot_sequence(Some("en"), false, true).unwrap();
        let max_new = cfg.max_target_positions as usize - sot_seq.len();
        let always: BTreeSet<u32> = tok
            .non_speech_tokens()
            .into_iter()
            .filter(|&id| id < cfg.vocab_size)
            .collect();
        let begin: BTreeSet<u32> = [tok.eot()].into();
        let rules = ChunkRules {
            tok: &tok,
            always_suppress: &always,
            begin_suppress: &begin,
        };
        let mut sampled = 0;
        for prec in [
            WhisperPrecision::F32,
            WhisperPrecision::Bf16,
            WhisperPrecision::F16,
            WhisperPrecision::Int8,
        ] {
            let model = WhisperModel::from_weights(&rt, cfg.clone(), &weights, prec).unwrap();
            let enc = model.encode_mel(&mel, 128).unwrap();
            for temperature in [0.0f32, 0.8] {
                let (mut a, mut b) = (
                    model.new_decoder_session().unwrap(),
                    model.new_decoder_session().unwrap(),
                );
                let got = model
                    .decode_chunk(&mut a, &enc, &sot_seq, max_new, temperature, rules)
                    .unwrap();
                let want = copying_chunk(&model, &mut b, &enc, &sot_seq, max_new, temperature, rules).unwrap();
                let what = format!("{prec:?} t={temperature}");
                assert_eq!(got.generated, want.generated, "{what}: tokens");
                let f64_bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                let f32_bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(f64_bits(&got.logprobs), f64_bits(&want.logprobs), "{what}: logprobs");
                assert_eq!(f32_bits(&got.probs), f32_bits(&want.probs), "{what}: probs");
                assert_eq!(
                    got.no_speech_prob.to_bits(),
                    want.no_speech_prob.to_bits(),
                    "{what}: no-speech"
                );
                assert_eq!(a.position(), b.position(), "{what}: decoded positions");
                sampled += got.generated.len();
            }
        }
        assert!(
            sampled > 0,
            "every chunk stopped at once; the comparison checked nothing"
        );
    }
}
