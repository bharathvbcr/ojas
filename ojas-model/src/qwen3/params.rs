//! Qwen 3 dense parameters and Hugging Face SafeTensors loader (single-file
//! and multi-shard via [`TensorSource`] / [`CheckpointView`]).

use std::collections::BTreeMap;
use std::path::Path;

use ojas_core::{Budget, DType, OjasError, Tensor};
use ojas_data::CounterRng;
use ojas_io::{read_regular_text, CheckpointView, StDtype, TensorSource};

use crate::init::fnv1a;
use crate::qwen3::spec::Qwen3Spec;
use crate::spec::MAX_SPEC_BYTES;

/// Hugging Face tensor prefix for Qwen 3 dense text models (`Qwen3Model`).
pub const MODEL_PREFIX: &str = "model.";

/// Top-level output head tensor name when `tie_word_embeddings` is `false`.
pub const LM_HEAD_NAME: &str = "lm_head.weight";

/// Expected Hugging Face tensor name and shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HfTensor {
    /// Full Hugging Face tensor name (e.g. `model.layers.0.self_attn.q_proj.weight`).
    pub name: String,
    /// Expected tensor shape.
    pub shape: Vec<usize>,
}

/// Ungated full-attention weights for one Qwen 3 decoder layer.
#[derive(Clone, Debug)]
pub struct Qwen3AttnParams<V> {
    /// Query projection `[q_heads * head_dim, hidden]` (ungated).
    pub wq: V,
    /// Key projection `[kv_heads * head_dim, hidden]`.
    pub wk: V,
    /// Value projection `[kv_heads * head_dim, hidden]`.
    pub wv: V,
    /// Output projection `[hidden, q_heads * head_dim]`.
    pub wo: V,
    /// Per-head query RMSNorm weight `[head_dim]` (plain scale `w`).
    pub q_norm: V,
    /// Per-head key RMSNorm weight `[head_dim]` (plain scale `w`).
    pub k_norm: V,
}

/// Parameters for one Qwen 3 decoder layer.
#[derive(Clone, Debug)]
pub struct Qwen3LayerParams<V> {
    /// Pre-attention RMSNorm weight `[hidden]`.
    pub input_norm: V,
    /// Self-attention projections and QK norms.
    pub attn: Qwen3AttnParams<V>,
    /// Pre-MLP RMSNorm weight `[hidden]`.
    pub post_norm: V,
    /// SwiGLU gate projection `[intermediate, hidden]`.
    pub gate: V,
    /// SwiGLU up projection `[intermediate, hidden]`.
    pub up: V,
    /// SwiGLU down projection `[hidden, intermediate]`.
    pub down: V,
}

/// Complete Qwen 3 dense parameter set (`Qwen3ForCausalLM` / `Qwen3Model`).
#[derive(Clone, Debug)]
pub struct Qwen3Params<V> {
    /// Token embedding table `[vocab, hidden]`.
    pub embed: V,
    /// Decoder layers in order `0..num_layers`.
    pub layers: Vec<Qwen3LayerParams<V>>,
    /// Final RMSNorm weight `[hidden]`.
    pub norm: V,
    /// Untied output head `[vocab, hidden]`, present when
    /// `!spec.tie_word_embeddings`.
    pub lm_head: Option<V>,
}

fn refuse(detail: impl Into<String>) -> OjasError {
    OjasError::Shape {
        op: "qwen3::load_hf",
        detail: detail.into(),
    }
}

/// Every Hugging Face tensor expected for `spec` under `model.` (plus
/// `lm_head.weight` when `!spec.tie_word_embeddings`), in deterministic order.
pub fn hf_tensors(spec: &Qwen3Spec) -> Result<Vec<HfTensor>, OjasError> {
    spec.validate()?;
    let h = spec.hidden;
    let inter = spec.intermediate;
    let q_dim = spec.q_heads * spec.head_dim;
    let kv_dim = spec.kv_heads * spec.head_dim;
    let mut out =
        Vec::with_capacity(2 + spec.num_layers * 11 + usize::from(!spec.tie_word_embeddings));
    out.push(HfTensor {
        name: format!("{MODEL_PREFIX}embed_tokens.weight"),
        shape: vec![spec.vocab, h],
    });
    for i in 0..spec.num_layers {
        let p = format!("{MODEL_PREFIX}layers.{i}.");
        out.push(HfTensor {
            name: format!("{p}input_layernorm.weight"),
            shape: vec![h],
        });
        out.push(HfTensor {
            name: format!("{p}self_attn.q_proj.weight"),
            shape: vec![q_dim, h],
        });
        out.push(HfTensor {
            name: format!("{p}self_attn.k_proj.weight"),
            shape: vec![kv_dim, h],
        });
        out.push(HfTensor {
            name: format!("{p}self_attn.v_proj.weight"),
            shape: vec![kv_dim, h],
        });
        out.push(HfTensor {
            name: format!("{p}self_attn.o_proj.weight"),
            shape: vec![h, q_dim],
        });
        out.push(HfTensor {
            name: format!("{p}self_attn.q_norm.weight"),
            shape: vec![spec.head_dim],
        });
        out.push(HfTensor {
            name: format!("{p}self_attn.k_norm.weight"),
            shape: vec![spec.head_dim],
        });
        out.push(HfTensor {
            name: format!("{p}post_attention_layernorm.weight"),
            shape: vec![h],
        });
        out.push(HfTensor {
            name: format!("{p}mlp.gate_proj.weight"),
            shape: vec![inter, h],
        });
        out.push(HfTensor {
            name: format!("{p}mlp.up_proj.weight"),
            shape: vec![inter, h],
        });
        out.push(HfTensor {
            name: format!("{p}mlp.down_proj.weight"),
            shape: vec![h, inter],
        });
    }
    out.push(HfTensor {
        name: format!("{MODEL_PREFIX}norm.weight"),
        shape: vec![h],
    });
    if !spec.tie_word_embeddings {
        out.push(HfTensor {
            name: LM_HEAD_NAME.to_string(),
            shape: vec![spec.vocab, h],
        });
    }
    Ok(out)
}

/// Deterministically initialize Qwen 3 dense `F32` parameters for tests and
/// fixtures (RMSNorm weights near 1.0, linear/embedding weights small Gaussian).
pub fn init_params(
    spec: &Qwen3Spec,
    seed: u64,
    budget: &Budget,
) -> Result<Qwen3Params<Tensor>, OjasError> {
    spec.validate()?;
    let make = |name: &str, shape: &[usize], is_norm: bool| -> Result<Tensor, OjasError> {
        let n: usize = shape.iter().product();
        let mut rng = CounterRng::new(seed ^ fnv1a(name.as_bytes()));
        let mut vals = vec![0.0f32; n];
        for v in &mut vals {
            let u = ((rng.next_u64() >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            *v = if is_norm { 1.0 + 0.05 * u } else { 0.02 * u };
        }
        Tensor::from_f32(&vals, shape, budget)
    };
    let h = spec.hidden;
    let inter = spec.intermediate;
    let q_dim = spec.q_heads * spec.head_dim;
    let kv_dim = spec.kv_heads * spec.head_dim;

    let embed = make(
        &format!("{MODEL_PREFIX}embed_tokens.weight"),
        &[spec.vocab, h],
        false,
    )?;
    let mut layers = Vec::with_capacity(spec.num_layers);
    for i in 0..spec.num_layers {
        let p = format!("{MODEL_PREFIX}layers.{i}.");
        layers.push(Qwen3LayerParams {
            input_norm: make(&format!("{p}input_layernorm.weight"), &[h], true)?,
            attn: Qwen3AttnParams {
                wq: make(&format!("{p}self_attn.q_proj.weight"), &[q_dim, h], false)?,
                wk: make(&format!("{p}self_attn.k_proj.weight"), &[kv_dim, h], false)?,
                wv: make(&format!("{p}self_attn.v_proj.weight"), &[kv_dim, h], false)?,
                wo: make(&format!("{p}self_attn.o_proj.weight"), &[h, q_dim], false)?,
                q_norm: make(
                    &format!("{p}self_attn.q_norm.weight"),
                    &[spec.head_dim],
                    true,
                )?,
                k_norm: make(
                    &format!("{p}self_attn.k_norm.weight"),
                    &[spec.head_dim],
                    true,
                )?,
            },
            post_norm: make(&format!("{p}post_attention_layernorm.weight"), &[h], true)?,
            gate: make(&format!("{p}mlp.gate_proj.weight"), &[inter, h], false)?,
            up: make(&format!("{p}mlp.up_proj.weight"), &[inter, h], false)?,
            down: make(&format!("{p}mlp.down_proj.weight"), &[h, inter], false)?,
        });
    }
    let norm = make(&format!("{MODEL_PREFIX}norm.weight"), &[h], true)?;
    let lm_head = if spec.tie_word_embeddings {
        None
    } else {
        Some(make(LM_HEAD_NAME, &[spec.vocab, h], false)?)
    };
    Ok(Qwen3Params {
        embed,
        layers,
        norm,
        lm_head,
    })
}

/// Load Qwen 3 dense parameters as host `F32` tensors from a single
/// `SafeTensors` file or multi-shard [`CheckpointView`] via [`TensorSource`].
///
/// Enforces strict tensor bijection (no missing or extra tensors), validates
/// shapes and dtypes (`F32`, `BF16`, `F16` widened to `F32`), and checks total
/// budget before reading tensor payloads.
pub fn load_hf<S: TensorSource + ?Sized>(
    spec: &Qwen3Spec,
    source: &S,
    budget: &Budget,
) -> Result<Qwen3Params<Tensor>, OjasError> {
    let expected = hf_tensors(spec)?;
    let expected_map: BTreeMap<&str, &[usize]> = expected
        .iter()
        .map(|t| (t.name.as_str(), t.shape.as_slice()))
        .collect();

    let present: BTreeMap<&str, ()> = source.names().map(|n| (n, ())).collect();
    for name in present.keys() {
        if !expected_map.contains_key(name) {
            return Err(refuse(format!(
                "unexpected tensor {name:?} in Qwen 3 dense checkpoint"
            )));
        }
    }

    let mut total_bytes: u64 = 0;
    for t in &expected {
        if !present.contains_key(t.name.as_str()) {
            return Err(refuse(format!("missing tensor {:?}", t.name)));
        }
        let info = source
            .tensor_info(&t.name)
            .map_err(|e| refuse(format!("{}: {}", t.name, e.detail())))?;
        if !info
            .shape
            .iter()
            .map(|&d| d as usize)
            .eq(t.shape.iter().copied())
        {
            return Err(refuse(format!(
                "tensor {:?} has shape {:?}, expected {:?}",
                t.name, info.shape, t.shape
            )));
        }
        if !matches!(info.dtype, StDtype::F32 | StDtype::BF16 | StDtype::F16) {
            return Err(refuse(format!(
                "tensor {:?} has unsupported dtype {:?}",
                t.name, info.dtype
            )));
        }
        let n = t
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| refuse(format!("tensor {:?} element count overflows", t.name)))?;
        let bytes = (n as u64)
            .checked_mul(4)
            .ok_or_else(|| refuse(format!("tensor {:?} byte size overflows", t.name)))?;
        total_bytes = total_bytes
            .checked_add(bytes)
            .ok_or_else(|| refuse("total checkpoint byte size overflows"))?;
    }
    budget.check_room(total_bytes)?;

    let read = |name: &str, shape: &[usize]| -> Result<Tensor, OjasError> {
        let mut tensor = Tensor::zeros(shape, DType::F32, budget)?;
        let dst = tensor.f32_slice_mut()?;
        source
            .read_f32_into(name, shape, dst)
            .map_err(|e| refuse(format!("{name}: {}", e.detail())))?;
        Ok(tensor)
    };

    let h = spec.hidden;
    let inter = spec.intermediate;
    let q_dim = spec.q_heads * spec.head_dim;
    let kv_dim = spec.kv_heads * spec.head_dim;

    let embed = read(
        &format!("{MODEL_PREFIX}embed_tokens.weight"),
        &[spec.vocab, h],
    )?;
    let mut layers = Vec::with_capacity(spec.num_layers);
    for i in 0..spec.num_layers {
        let p = format!("{MODEL_PREFIX}layers.{i}.");
        layers.push(Qwen3LayerParams {
            input_norm: read(&format!("{p}input_layernorm.weight"), &[h])?,
            attn: Qwen3AttnParams {
                wq: read(&format!("{p}self_attn.q_proj.weight"), &[q_dim, h])?,
                wk: read(&format!("{p}self_attn.k_proj.weight"), &[kv_dim, h])?,
                wv: read(&format!("{p}self_attn.v_proj.weight"), &[kv_dim, h])?,
                wo: read(&format!("{p}self_attn.o_proj.weight"), &[h, q_dim])?,
                q_norm: read(&format!("{p}self_attn.q_norm.weight"), &[spec.head_dim])?,
                k_norm: read(&format!("{p}self_attn.k_norm.weight"), &[spec.head_dim])?,
            },
            post_norm: read(&format!("{p}post_attention_layernorm.weight"), &[h])?,
            gate: read(&format!("{p}mlp.gate_proj.weight"), &[inter, h])?,
            up: read(&format!("{p}mlp.up_proj.weight"), &[inter, h])?,
            down: read(&format!("{p}mlp.down_proj.weight"), &[h, inter])?,
        });
    }
    let norm = read(&format!("{MODEL_PREFIX}norm.weight"), &[h])?;
    let lm_head = if spec.tie_word_embeddings {
        None
    } else {
        Some(read(LM_HEAD_NAME, &[spec.vocab, h])?)
    };
    Ok(Qwen3Params {
        embed,
        layers,
        norm,
        lm_head,
    })
}

/// Load a Qwen 3 dense checkpoint from a snapshot directory, single
/// `.safetensors` file, or `model.safetensors.index.json`.
///
/// Reads and validates `config.json` fail-closed via
/// [`Qwen3Spec::from_hf_config_json`] before opening any weight shard.
pub fn load_hf_from_path(
    path: &Path,
    budget: &Budget,
) -> Result<(Qwen3Spec, Qwen3Params<Tensor>), OjasError> {
    let config_dir = if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or_else(|| Path::new("."))
    };
    let config_path = config_dir.join("config.json");
    let text = read_regular_text(&config_path, MAX_SPEC_BYTES as u64, "config.json")
        .map_err(|e| refuse(format!("{}: {}", config_path.display(), e.detail())))?;
    let spec = Qwen3Spec::from_hf_config_json(&text)?;
    let view = CheckpointView::open(path)
        .map_err(|e| refuse(format!("{}: {}", path.display(), e.detail())))?;
    let params = load_hf(&spec, &view, budget)?;
    Ok((spec, params))
}
