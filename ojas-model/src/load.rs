//! Parameters from a single-file or sharded safetensors checkpoint with
//! nanolab `state_dict` names.
//!
//! Rules (`docs/framework-design.md` §2):
//! - A leading `_orig_mod.` (from `torch.compile`) is stripped.
//! - Every name of [`param_table`] must be present exactly once, stored as
//!   `F32`, `BF16`, or `F16` (widened exactly to `F32` via
//!   [`SafeTensors::read_f32_widened`]), with exactly the table's shape.
//! - When `spec.tie_embeddings` is `true`, `lm_head.weight` is optional and
//!   accepted only when its widened `F32` bits equal `tok_emb.weight`.
//! - When `spec.tie_embeddings` is `false`, `lm_head.weight` is a required
//!   parameter in [`param_table`].
//! - Any other extra tensor is refused.
//!
//! Every name, dtype and shape, and the total bytes against the budget, are
//! checked from the header before any tensor data is read. The whole load is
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
use ojas_io::{
    parse_json, CheckpointView, IoError, JsonValue, SafeTensors, StDtype, TensorInfo, TensorSource,
};

use crate::names::{param_table, ModelParams};
use crate::spec::{ModelSpec, SPEC_METADATA_KEY};

/// The `torch.compile` wrapper prefix nanolab checkpoints may carry.
pub const COMPILED_PREFIX: &str = "_orig_mod.";

/// The output head name: required when `!spec.tie_embeddings`, or accepted
/// when `spec.tie_embeddings` only as a bit-equal copy of the embedding.
pub const LM_HEAD: &str = "lm_head.weight";

/// f32 values of `lm_head.weight` compared per read (256 KiB).
const LM_HEAD_CHUNK_VALUES: usize = 64 << 10;

fn refuse(detail: String) -> OjasError {
    OjasError::Shape {
        op: "load_params",
        detail,
    }
}

/// Unified read surface over a single [`SafeTensors`] file or a sharded
/// [`CheckpointView`].
trait ParamSource {
    fn tensor_names(&self) -> Vec<String>;
    fn tensor_info(&self, name: &str) -> Result<TensorInfo, IoError>;
    fn read_into(&self, name: &str, offset: u64, dst: &mut [u8]) -> Result<(), IoError>;
    fn read_f32_widened(&self, name: &str) -> Result<(Vec<u64>, Vec<f32>), IoError>;
}

impl ParamSource for SafeTensors<'_> {
    fn tensor_names(&self) -> Vec<String> {
        self.names().map(str::to_string).collect()
    }
    fn tensor_info(&self, name: &str) -> Result<TensorInfo, IoError> {
        self.info(name).cloned()
    }
    fn read_into(&self, name: &str, offset: u64, dst: &mut [u8]) -> Result<(), IoError> {
        SafeTensors::read_into(self, name, offset, dst)
    }
    fn read_f32_widened(&self, name: &str) -> Result<(Vec<u64>, Vec<f32>), IoError> {
        SafeTensors::read_f32_widened(self, name)
    }
}

impl ParamSource for CheckpointView {
    fn tensor_names(&self) -> Vec<String> {
        TensorSource::names(self).map(str::to_string).collect()
    }
    fn tensor_info(&self, name: &str) -> Result<TensorInfo, IoError> {
        self.shard(name)?.info(name).cloned()
    }
    fn read_into(&self, name: &str, offset: u64, dst: &mut [u8]) -> Result<(), IoError> {
        self.shard(name)?.read_into(name, offset, dst)
    }
    fn read_f32_widened(&self, name: &str) -> Result<(Vec<u64>, Vec<f32>), IoError> {
        CheckpointView::read_f32_widened(self, name)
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

/// Read a [`ModelSpec`] from a checkpoint path (a `.safetensors` file, an
/// `.index.json`, or a directory): checks `__metadata__["ojas.spec"]` on the
/// first shard, and falls back to `config.json` in the checkpoint directory.
pub fn load_spec_from_path(path: &Path) -> Result<ModelSpec, OjasError> {
    let view = CheckpointView::open(path)
        .map_err(|e| refuse(format!("{}: {}", path.display(), e.detail())))?;
    load_spec_from_view_and_path(&view, path)
}

fn load_spec_from_view_and_path(
    view: &CheckpointView,
    path: &Path,
) -> Result<ModelSpec, OjasError> {
    if let Some(meta) = view.metadata() {
        if let Some(text) = meta.get(SPEC_METADATA_KEY) {
            return ModelSpec::from_json(text);
        }
    }
    let config_dir = if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or_else(|| Path::new("."))
    };
    let config_path = config_dir.join("config.json");
    let text = std::fs::read_to_string(&config_path).map_err(|e| {
        refuse(format!(
            "no {SPEC_METADATA_KEY:?} metadata and cannot read {}: {e}",
            config_path.display()
        ))
    })?;
    parse_spec_json_or_hf(&text)
}

/// Parse either an `ojas-spec-v1`/`v2` JSON or a HuggingFace-style GPT
/// `config.json` into a validated [`ModelSpec`].
fn parse_spec_json_or_hf(text: &str) -> Result<ModelSpec, OjasError> {
    if let Ok(spec) = ModelSpec::from_json(text) {
        return Ok(spec);
    }
    let val = parse_json(text).map_err(|e| refuse(format!("config.json: {}", e.detail())))?;
    let obj = val
        .as_object()
        .map_err(|e| refuse(format!("config.json: {}", e.detail())))?;
    let lookup = |key: &str| obj.iter().find(|(k, _)| k == key).map(|(_, v)| v);
    let get_usize = |keys: &[&str]| -> Result<usize, OjasError> {
        for &k in keys {
            if let Some(v) = lookup(k) {
                let n = v
                    .as_u64()
                    .map_err(|_| refuse(format!("config.json: {k} must be an integer")))?;
                return usize::try_from(n)
                    .map_err(|_| refuse(format!("config.json: {k} {n} does not fit usize")));
            }
        }
        Err(refuse(format!(
            "config.json: missing key {:?}",
            keys.first().copied().unwrap_or("")
        )))
    };
    let get_f64 = |keys: &[&str], default: Option<f64>| -> Result<f64, OjasError> {
        for &k in keys {
            if let Some(v) = lookup(k) {
                return v
                    .as_f64()
                    .map_err(|_| refuse(format!("config.json: {k} must be a number")));
            }
        }
        default.ok_or_else(|| {
            refuse(format!(
                "config.json: missing key {:?}",
                keys.first().copied().unwrap_or("")
            ))
        })
    };
    let vocab = get_usize(&["vocab_size", "vocab"])?;
    let n_embd = get_usize(&["hidden_size", "n_embd"])?;
    let n_layer = get_usize(&["num_hidden_layers", "n_layer"])?;
    let n_head = get_usize(&["num_attention_heads", "n_head"])?;
    let n_kv_head = get_usize(&["num_key_value_heads", "n_kv_head"]).unwrap_or(n_head);
    let head_dim = get_usize(&["head_dim"]).unwrap_or_else(|_| n_embd / n_head.max(1));
    let hidden = get_usize(&["intermediate_size", "hidden"])?;
    let max_seq = get_usize(&["max_position_embeddings", "max_seq"])?;
    let rope_base = get_f64(&["rope_theta", "rope_base"], Some(10000.0))?;
    let rms_eps = get_f64(&["rms_norm_eps", "rms_eps"], Some(1e-6))?;
    let tie_embeddings = match lookup("tie_word_embeddings").or_else(|| lookup("tie_embeddings")) {
        Some(v) => v
            .as_bool()
            .map_err(|_| refuse("config.json: tie_word_embeddings must be a bool".to_string()))?,
        None => true,
    };
    let window = match lookup("sliding_window").or_else(|| lookup("window")) {
        None | Some(JsonValue::Null) => None,
        Some(v) => {
            let w = v
                .as_u64()
                .map_err(|_| refuse("config.json: sliding_window must be an integer".into()))?;
            Some(
                usize::try_from(w)
                    .map_err(|_| refuse(format!("config.json: sliding_window {w} overflows")))?,
            )
        }
    };
    let spec = ModelSpec {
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
        window,
    };
    spec.validate()?;
    Ok(spec)
}

/// Load a GPT checkpoint (single-file `.safetensors`, `.index.json`, or
/// directory) into `(ModelSpec, ModelParams<Tensor>)`, supporting sharded
/// checkpoints, BF16/F16 widening, and tied or untied `lm_head.weight`.
pub fn load_checkpoint(
    path: &Path,
    budget: &Budget,
) -> Result<(ModelSpec, ModelParams<Tensor>), OjasError> {
    let view = CheckpointView::open(path)
        .map_err(|e| refuse(format!("{}: {}", path.display(), e.detail())))?;
    let spec = load_spec_from_view_and_path(&view, path)?;
    let flat = load_params_view(&spec, &view, budget)?;
    let params = ModelParams::from_flat(&spec, flat)?;
    Ok((spec, params))
}

/// Every parameter of `spec` from `file`, in [`param_table`] order, as host
/// `F32` tensors charged to `budget`. Supports `F32`, `BF16`, and `F16`
/// (widened exactly to `F32`), and tied or untied `lm_head.weight`.
pub fn load_params(
    spec: &ModelSpec,
    file: &SafeTensors<'_>,
    budget: &Budget,
) -> Result<Vec<Tensor>, OjasError> {
    load_params_source(spec, file, budget)
}

/// [`load_params`] over a single-file or sharded [`CheckpointView`].
pub fn load_params_view(
    spec: &ModelSpec,
    view: &CheckpointView,
    budget: &Budget,
) -> Result<Vec<Tensor>, OjasError> {
    load_params_source(spec, view, budget)
}

fn load_params_source<S: ParamSource>(
    spec: &ModelSpec,
    source: &S,
    budget: &Budget,
) -> Result<Vec<Tensor>, OjasError> {
    let table = param_table(spec)?;
    let raw_names = source.tensor_names();
    // Stored name for each stripped name; a collision is refused.
    let mut stored: BTreeMap<&str, &str> = BTreeMap::new();
    for raw in &raw_names {
        let name = raw.trim_prefix(COMPILED_PREFIX);
        if let Some(prev) = stored.insert(name, raw.as_str()) {
            return Err(refuse(format!(
                "{prev:?} and {raw:?} name the same parameter"
            )));
        }
    }
    // The header alone: every name, dtype and shape, and the total bytes
    // against the budget, before one byte of tensor data is read.
    let header = |name: &str, shape: &[usize]| -> Result<(&str, StDtype), OjasError> {
        let raw = *stored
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
        Ok((raw, info.dtype))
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
        if *name == LM_HEAD && spec.tie_embeddings {
            // A head of another dtype or shape cannot be the tie.
            tied_head = Some(header(LM_HEAD, &table[0].shape).map_err(|_| untied())?);
        } else if !table.iter().any(|info| info.name == *name) {
            return Err(refuse(format!("unexpected tensor {name:?}")));
        }
    }
    budget.check_room(total)?;
    // Each tensor is decoded into charged F32 storage. F32 streams in bounded
    // chunks; BF16/F16 widens exactly via `read_f32_widened`.
    let mut values = Vec::with_capacity(table.len());
    for (info, (raw, dtype)) in table.iter().zip(raws) {
        let tensor = match dtype {
            StDtype::F32 => {
                Tensor::from_le_reader(&info.shape, DType::F32, budget, |offset, chunk| {
                    source
                        .read_into(raw, offset, chunk)
                        .map_err(|e| refuse(format!("{}: {}", info.name, e.detail())))
                })?
            }
            StDtype::BF16 | StDtype::F16 => {
                let (_, widened) = source
                    .read_f32_widened(raw)
                    .map_err(|e| refuse(format!("{}: {}", info.name, e.detail())))?;
                Tensor::from_f32(&widened, &info.shape, budget)?
            }
            _ => unreachable!("checked in header"),
        };
        values.push(tensor);
    }
    if let Some((raw, dtype)) = tied_head {
        same_bits_as(source, raw, dtype, &values[0])?;
    }
    Ok(values)
}

fn untied() -> OjasError {
    refuse(format!(
        "{LM_HEAD} is not bit-equal to tok_emb.weight; set tie_embeddings=false for an untied head"
    ))
}

/// `raw` in `source` holds exactly `emb`'s widened f32 bits.
fn same_bits_as<S: ParamSource>(
    source: &S,
    raw: &str,
    dtype: StDtype,
    emb: &Tensor,
) -> Result<(), OjasError> {
    let emb = emb.f32_slice()?;
    match dtype {
        StDtype::F32 => {
            let mut buf = vec![0u8; LM_HEAD_CHUNK_VALUES * 4];
            for (index, piece) in emb.chunks(LM_HEAD_CHUNK_VALUES).enumerate() {
                let bytes = &mut buf[..piece.len() * 4];
                let offset = (index * LM_HEAD_CHUNK_VALUES * 4) as u64;
                source
                    .read_into(raw, offset, bytes)
                    .map_err(|e| refuse(format!("{LM_HEAD}: {}", e.detail())))?;
                let equal = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(piece)
                    .all(|(b, v)| u32::from_le_bytes(*b) == v.to_bits());
                if !equal {
                    return Err(untied());
                }
            }
        }
        StDtype::BF16 | StDtype::F16 => {
            let (_, widened) = source
                .read_f32_widened(raw)
                .map_err(|e| refuse(format!("{LM_HEAD}: {}", e.detail())))?;
            if widened.len() != emb.len()
                || !widened
                    .iter()
                    .zip(emb)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            {
                return Err(untied());
            }
        }
        _ => return Err(untied()),
    }
    Ok(())
}
