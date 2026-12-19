//! The text tower's tensors as transformers names and shapes them, and the
//! header pre-flight a snapshot passes before a byte of it is read.
//!
//! Checkpoints are opened through `ojas_io::CheckpointView`: ojas owns
//! safetensors IO (owner, 2026-11-01), and this crate reaches the reader
//! directly rather than through tessl's adapter over it.
//!
//! [`tower_tensors`] is written in the order of tessl's
//! `Qwen35Model::parameter_table` (`tessl/src/qwen35_params.rs`, `slots`).
//! That order is only a pre-flight convenience: tessl's live table is the
//! authority for a tessl model, and the Tape tower reads tensors by name.

use std::collections::BTreeMap;
use std::path::Path;

use ojas_io::{CheckpointView, StDtype, INDEX_FILE_NAME};

use crate::config::{LayerKind, Qwen35TextConfig};
use crate::error::{Qwen35Error, Result};

/// One parameter: transformers' name below the tower prefix
/// (`layers.3.mlp.gate_proj.weight`) and transformers' shape (`[out, in]`
/// for a linear layer).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    /// Name below the tower prefix.
    pub name: String,
    /// Shape as transformers stores it.
    pub shape: Vec<usize>,
}

impl TensorSpec {
    /// Element count (product of `shape`).
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// The layer index, for a `layers.{l}.` tensor.
    pub fn layer(&self) -> Option<u32> {
        let rest = self.name.strip_prefix("layers.")?;
        rest.split('.').next()?.parse().ok()
    }
}

fn spec(name: String, shape: &[usize]) -> TensorSpec {
    TensorSpec {
        name,
        shape: shape.to_vec(),
    }
}

/// Every text-tower parameter, in tessl's parameter-table order.
pub fn tower_tensors(cfg: &Qwen35TextConfig) -> Vec<TensorSpec> {
    let (h, inter, vocab) = (
        cfg.hidden as usize,
        cfg.intermediate as usize,
        cfg.vocab as usize,
    );
    let key_dim = (cfg.gdn_key_heads * cfg.gdn_key_dim) as usize;
    let value_dim = (cfg.gdn_value_heads * cfg.gdn_value_dim) as usize;
    let conv_dim = 2 * key_dim + value_dim;
    let vh = cfg.gdn_value_heads as usize;
    let d = cfg.head_dim as usize;
    let (q, kv) = (cfg.q_heads as usize, cfg.kv_heads as usize);

    let mut out = vec![spec("embed_tokens.weight".into(), &[vocab, h])];
    for (l, kind) in cfg.layers.iter().enumerate() {
        let p = |s: &str| format!("layers.{l}.{s}");
        match kind {
            LayerKind::LinearAttention => {
                out.push(spec(p("linear_attn.in_proj_qkv.weight"), &[conv_dim, h]));
                out.push(spec(p("linear_attn.in_proj_z.weight"), &[value_dim, h]));
                out.push(spec(p("linear_attn.in_proj_b.weight"), &[vh, h]));
                out.push(spec(p("linear_attn.in_proj_a.weight"), &[vh, h]));
                out.push(spec(p("linear_attn.out_proj.weight"), &[h, value_dim]));
                out.push(spec(
                    p("linear_attn.conv1d.weight"),
                    &[conv_dim, 1, cfg.conv_kernel as usize],
                ));
                out.push(spec(p("linear_attn.A_log"), &[vh]));
                out.push(spec(p("linear_attn.dt_bias"), &[vh]));
                out.push(spec(
                    p("linear_attn.norm.weight"),
                    &[cfg.gdn_value_dim as usize],
                ));
            }
            LayerKind::FullAttention => {
                // q_proj holds the query and its output gate per head when gated.
                let q_rows = if cfg.attn_output_gate {
                    2 * q * d
                } else {
                    q * d
                };
                out.push(spec(p("self_attn.q_proj.weight"), &[q_rows, h]));
                out.push(spec(p("self_attn.k_proj.weight"), &[kv * d, h]));
                out.push(spec(p("self_attn.v_proj.weight"), &[kv * d, h]));
                out.push(spec(p("self_attn.o_proj.weight"), &[h, q * d]));
                out.push(spec(p("self_attn.q_norm.weight"), &[d]));
                out.push(spec(p("self_attn.k_norm.weight"), &[d]));
            }
        }
        out.push(spec(p("mlp.gate_proj.weight"), &[inter, h]));
        out.push(spec(p("mlp.up_proj.weight"), &[inter, h]));
        out.push(spec(p("mlp.down_proj.weight"), &[h, inter]));
        out.push(spec(p("input_layernorm.weight"), &[h]));
        out.push(spec(p("post_attention_layernorm.weight"), &[h]));
    }
    out.push(spec("norm.weight".into(), &[h]));
    out
}

/// What a weights file holds besides the tower.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeaderReport {
    /// Tower tensors found, each with its expected shape and a float dtype.
    pub tower_tensors: usize,
    /// Tensors outside the tower prefix, by their first two name segments
    /// (`model.visual`, `mtp.layers`), with counts. Not loaded.
    pub not_loaded: BTreeMap<String, usize>,
}

/// Check `names` (with each tensor's dtype and shape, from a header) against
/// the tower `cfg` describes. Every tower tensor must be present under
/// `cfg.tower_prefix` with its shape and a float dtype (F32, BF16 or F16:
/// tessl widens each to f32 exactly). A name under the prefix that is not a
/// tower tensor is refused (it would be a parameter the step silently does
/// not train), and so is an `lm_head.weight` anywhere (the config ties it).
pub fn check_header<'a>(
    cfg: &Qwen35TextConfig,
    entries: impl IntoIterator<Item = (&'a str, StDtype, &'a [u64])>,
    what: &str,
) -> Result<HeaderReport> {
    check_entries(
        cfg,
        entries,
        |d| matches!(d, StDtype::F32 | StDtype::BF16 | StDtype::F16),
        what,
    )
}

/// [`check_header`]'s body: `is_float` says which dtypes the loader widens to
/// f32.
///
/// This used to be generic over the dtype type, because the header a caller
/// handed in was described by ojas-io's [`StDtype`] while the one read from a
/// checkpoint came back as tessl's `Dtype`, and neither has every variant of
/// the other. Both now come from ojas-io, which owns safetensors IO, so there
/// is one dtype type and the generic had one instantiation left.
fn check_entries<'a>(
    cfg: &Qwen35TextConfig,
    entries: impl IntoIterator<Item = (&'a str, StDtype, &'a [u64])>,
    is_float: impl Fn(StDtype) -> bool,
    what: &str,
) -> Result<HeaderReport> {
    let mut expected: BTreeMap<String, Vec<usize>> = tower_tensors(cfg)
        .into_iter()
        .map(|t| (format!("{}{}", cfg.tower_prefix, t.name), t.shape))
        .collect();
    if !cfg.tie_word_embeddings {
        expected.insert(
            "lm_head.weight".to_string(),
            vec![cfg.vocab as usize, cfg.hidden as usize],
        );
    }
    let mut found = 0usize;
    let mut not_loaded: BTreeMap<String, usize> = BTreeMap::new();
    let mut seen = std::collections::BTreeSet::new();
    for (name, dtype, shape) in entries {
        if cfg.tie_word_embeddings
            && (name == "lm_head.weight" || name.ends_with(".lm_head.weight"))
        {
            return Err(Qwen35Error::Config(format!(
                "{what}: {name} is present, but the config ties the LM head to the embedding"
            )));
        }
        match expected.get(name) {
            Some(want) => {
                let got: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
                if &got != want {
                    return Err(Qwen35Error::Config(format!(
                        "{what}: {name} has shape {got:?}, the config says {want:?}"
                    )));
                }
                if !is_float(dtype) {
                    return Err(Qwen35Error::Config(format!(
                        "{what}: {name} is {dtype:?}, not a float the loader widens to f32"
                    )));
                }
                seen.insert(name.to_string());
                found += 1;
            }
            None if name.starts_with(&cfg.tower_prefix) => {
                return Err(Qwen35Error::Config(format!(
                    "{what}: {name} is under the tower prefix {:?} but is not a parameter of the tower \
                     the config describes; refusing a tensor the step would silently not train",
                    cfg.tower_prefix
                )));
            }
            None => {
                let group: Vec<&str> = name.splitn(3, '.').take(2).collect();
                *not_loaded.entry(group.join(".")).or_insert(0) += 1;
            }
        }
    }
    let missing: Vec<&String> = expected.keys().filter(|k| !seen.contains(*k)).collect();
    if !missing.is_empty() {
        return Err(Qwen35Error::Config(format!(
            "{what}: {} tower tensors are missing, first {:?}",
            missing.len(),
            missing.iter().take(5).collect::<Vec<_>>()
        )));
    }
    Ok(HeaderReport {
        tower_tensors: found,
        not_loaded,
    })
}

/// [`check_header`] on a checkpoint: a `.safetensors` file, a
/// `model.safetensors.index.json`, or a checkpoint directory.
///
/// `ojas_io::CheckpointView::open` is the one validator of what a checkpoint
/// may be (the index's fields and byte cap, every shard's name, containment
/// and format, and that the `weight_map` and the shards agree name for name),
/// and it is the same call the loader makes, so nothing is accepted here that
/// loading would refuse. The dtype and shape of each tensor come from the same
/// view (`CheckpointView::tensor_info`), so there is no second read of the
/// shards' headers to drift from the first.
///
/// This validator was tessl's until 2026-11-01, when the owner put IO in ojas.
/// ojas-io's reader is canonical now and tessl's is an adapter over it, so this
/// is the same validation either way; it just no longer reaches it through the
/// Metal extension.
pub fn check_weights_file(cfg: &Qwen35TextConfig, path: &Path) -> Result<HeaderReport> {
    let what = path.display().to_string();
    let view = CheckpointView::open(path).map_err(|e| Qwen35Error::Config(e.to_string()))?;
    let mut infos: Vec<(&str, StDtype, Vec<u64>)> = Vec::new();
    for name in view.names() {
        let info = view.tensor_info(name).ok_or_else(|| {
            Qwen35Error::Io(format!(
                "{what}: the view lists {name:?} but has no header entry for it"
            ))
        })?;
        infos.push((name, info.dtype, info.shape.clone()));
    }
    check_entries(
        cfg,
        infos.iter().map(|(n, d, s)| (*n, *d, s.as_slice())),
        |d| matches!(d, StDtype::F32 | StDtype::BF16 | StDtype::F16),
        &what,
    )
}

/// A snapshot resolved to the config and the checkpoint the provider loads,
/// validated on the CPU: the config parsed and refused where it must be, and
/// every shard's header matched against the tower. Nothing here touches the
/// GPU.
#[derive(Clone, Debug)]
pub struct Snapshot {
    /// The snapshot's `config.json`.
    pub config_path: std::path::PathBuf,
    /// What `ojas_io::CheckpointView::open` takes: a single `.safetensors`
    /// file, or a snapshot's `model.safetensors.index.json`.
    pub weights_path: std::path::PathBuf,
    /// The validated text-tower config.
    pub config: Qwen35TextConfig,
    /// The checkpoint headers matched against the tower.
    pub header: HeaderReport,
}

impl Snapshot {
    /// A Hugging Face snapshot directory: `config.json`, and either
    /// `model.safetensors.index.json` (any number of shards, symlinked ones
    /// included) or `model.safetensors`.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let config_path = dir.join("config.json");
        let config = Qwen35TextConfig::from_file(&config_path)?;
        // The reader's rule for a checkpoint directory: an index if one is
        // there in any form (a dangling link included, which then fails to
        // open), else `model.safetensors`.
        let index = dir.join(INDEX_FILE_NAME);
        let weights_path = if std::fs::symlink_metadata(&index).is_ok() {
            index
        } else {
            dir.join("model.safetensors")
        };
        Self::from_parts(config_path, weights_path, config)
    }

    /// An explicit config and a weights file (a `.safetensors` file or an index).
    pub fn from_files(config_json: &Path, weights: &Path) -> Result<Self> {
        let config = Qwen35TextConfig::from_file(config_json)?;
        Self::from_parts(config_json.to_path_buf(), weights.to_path_buf(), config)
    }

    fn from_parts(
        config_path: std::path::PathBuf,
        weights_path: std::path::PathBuf,
        config: Qwen35TextConfig,
    ) -> Result<Self> {
        let header = check_weights_file(&config, &weights_path)?;
        Ok(Self {
            config_path,
            weights_path,
            config,
            header,
        })
    }
}
