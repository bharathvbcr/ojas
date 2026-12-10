//! Parameters from a safetensors file with nanolab `state_dict` names.
//!
//! Rules (`docs/framework-design.md` §2):
//! - A leading `_orig_mod.` (from `torch.compile`) is stripped.
//! - Every name of [`param_table`] must be present exactly once, `F32`,
//!   with exactly the table's shape.
//! - `lm_head.weight` is accepted only when it is bit-equal to
//!   `tok_emb.weight` (the tie); any other extra tensor is refused.
//!
//!
//! Every name, dtype and shape, and the total bytes against the budget, are
//! checked from the header before any tensor data is read. Each tensor is
//! then decoded into charged storage in bounded chunks. The whole load is
//! checked before a tensor is returned, so a refusal hands back nothing.
//!
//! Values are not scanned: a non-finite weight is refused by the first op
//! that reads it (every backend checks its inputs), and the engine's tests
//! load such files on purpose to drive the deferred-fault paths.
//! `Trainer::resume_from` is the one reader that does scan: it refuses a
//! non-finite weight or moment with `OjasError::NonFinite` (ft-9c13f472 D9).

use std::collections::BTreeMap;

use ojas_core::{Budget, DType, OjasError, Tensor};
use ojas_io::{SafeTensors, StDtype};

use crate::names::param_table;
use crate::spec::{ModelSpec, SPEC_METADATA_KEY};

/// The `torch.compile` wrapper prefix nanolab checkpoints may carry.
pub const COMPILED_PREFIX: &str = "_orig_mod.";

/// The untied head name. Accepted only as a bit-equal copy of the embedding.
pub const LM_HEAD: &str = "lm_head.weight";

/// f32 values of `lm_head.weight` compared per read (256 KiB).
const LM_HEAD_CHUNK_VALUES: usize = 64 << 10;

fn refuse(detail: String) -> OjasError {
    OjasError::Shape {
        op: "load_params",
        detail,
    }
}

/// Options governing [`load_params_with_options`] and [`load_model_with_spec`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoadOptions {
    /// When `true`, accept an `lm_head.weight` whose values differ from
    /// `tok_emb.weight` (an untied head) and return it in [`LoadedParams::lm_head`].
    /// When `false` (the default), `lm_head.weight` is accepted only when its
    /// decoded `F32` bits equal `tok_emb.weight`.
    pub allow_untied_head: bool,
}

/// Parameters returned by [`load_params_with_options`] and [`load_model_with_spec`].
#[derive(Clone, Debug)]
pub struct LoadedParams {
    /// Every parameter of [`param_table`] in canonical order, widened to host `F32`.
    pub params: Vec<Tensor>,
    /// The untied `lm_head.weight` tensor (shape `[vocab, n_embd]`, `F32`), populated
    /// only when [`LoadOptions::allow_untied_head`] is `true` and `lm_head.weight` is
    /// present in the file.
    pub lm_head: Option<Tensor>,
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

/// Read `__metadata__["ojas.spec"]` if present, or validate and return the
/// caller-supplied `fallback` spec when that metadata key is absent.
///
/// If `__metadata__["ojas.spec"]` is present but malformed, it is still refused.
pub fn load_spec_or(file: &SafeTensors<'_>, fallback: &ModelSpec) -> Result<ModelSpec, OjasError> {
    if let Some(text) = file.metadata().get(SPEC_METADATA_KEY) {
        ModelSpec::from_json(text)
    } else {
        fallback.validate()?;
        Ok(*fallback)
    }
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

/// Resolve the spec with [`load_spec_or`], then load every parameter with
/// [`load_params_with_options`]. Supports checkpoints that omit
/// `__metadata__["ojas.spec"]`, store `BF16` or `F16` weights, or carry an
/// untied `lm_head.weight` when configured via `options`.
pub fn load_model_with_spec(
    file: &SafeTensors<'_>,
    fallback_spec: &ModelSpec,
    options: LoadOptions,
    budget: &Budget,
) -> Result<(ModelSpec, LoadedParams), OjasError> {
    let spec = load_spec_or(file, fallback_spec)?;
    let loaded = load_params_with_options(&spec, file, options, budget)?;
    Ok((spec, loaded))
}

/// Every parameter of `spec` from `file`, in [`param_table`] order, as host
/// `F32` tensors charged to `budget`. `BF16` and `F16` tensors are widened
/// exactly to `F32` through [`SafeTensors::read_f32_widened`].
pub fn load_params(
    spec: &ModelSpec,
    file: &SafeTensors<'_>,
    budget: &Budget,
) -> Result<Vec<Tensor>, OjasError> {
    load_params_with_options(spec, file, LoadOptions::default(), budget).map(|l| l.params)
}

/// Every parameter of `spec` from `file`, in [`param_table`] order, as host
/// `F32` tensors charged to `budget`, with configurable handling of untied
/// `lm_head.weight` ([`LoadOptions`]). `BF16` and `F16` tensors are widened
/// exactly to `F32` through [`SafeTensors::read_f32_widened`].
pub fn load_params_with_options(
    spec: &ModelSpec,
    file: &SafeTensors<'_>,
    options: LoadOptions,
    budget: &Budget,
) -> Result<LoadedParams, OjasError> {
    let table = param_table(spec)?;
    // Stored name for each stripped name; a collision is refused.
    let mut stored: BTreeMap<&str, &str> = BTreeMap::new();
    for raw in file.names() {
        let name = raw.trim_prefix(COMPILED_PREFIX);
        if let Some(prev) = stored.insert(name, raw) {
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
        let info = file
            .info(raw)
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
    let mut head = None;
    for name in stored.keys() {
        if *name == LM_HEAD {
            let checked = header(LM_HEAD, &table[0].shape);
            head = Some(if options.allow_untied_head {
                checked?
            } else {
                // A head of another dtype or shape cannot be the tie.
                checked.map_err(|_| untied())?
            });
        } else if !table.iter().any(|info| info.name == *name) {
            return Err(refuse(format!("unexpected tensor {name:?}")));
        }
    }
    if options.allow_untied_head && head.is_some() {
        let head_bytes = (ojas_core::shape_product(&table[0].shape)? as u64)
            .checked_mul(4)
            .ok_or_else(|| refuse(format!("{LM_HEAD}: byte size overflows")))?;
        total = total
            .checked_add(head_bytes)
            .ok_or_else(|| refuse("total parameter bytes overflow".to_string()))?;
    }
    budget.check_room(total)?;
    let read_tensor =
        |name: &str, raw: &str, dtype: StDtype, shape: &[usize]| -> Result<Tensor, OjasError> {
            match dtype {
                StDtype::F32 => {
                    Tensor::from_le_reader(shape, DType::F32, budget, |offset, chunk| {
                        file.read_into(raw, offset, chunk)
                            .map_err(|e| refuse(format!("{name}: {}", e.detail())))
                    })
                }
                StDtype::BF16 | StDtype::F16 => {
                    let (_, vals) = file
                        .read_f32_widened(raw)
                        .map_err(|e| refuse(format!("{name}: {}", e.detail())))?;
                    Tensor::from_f32(&vals, shape, budget)
                }
                other => Err(refuse(format!(
                    "{name}: {other:?}, expected F32, BF16, or F16"
                ))),
            }
        };
    // Each tensor is decoded straight into charged storage. Values are not
    // scanned for finiteness here (see the module doc).
    let mut values = Vec::with_capacity(table.len());
    for (info, (raw, dtype)) in table.iter().zip(raws) {
        values.push(read_tensor(&info.name, raw, dtype, &info.shape)?);
    }
    let lm_head = match head {
        Some((raw, dtype)) if options.allow_untied_head => {
            Some(read_tensor(LM_HEAD, raw, dtype, &table[0].shape)?)
        }
        Some((raw, dtype)) => {
            same_bits_as(file, raw, dtype, &values[0])?;
            None
        }
        None => None,
    };
    Ok(LoadedParams {
        params: values,
        lm_head,
    })
}

fn untied() -> OjasError {
    refuse(format!(
        "{LM_HEAD} is not bit-equal to tok_emb.weight; an untied head is not supported"
    ))
}

/// `raw` in `file` (widened to `F32` if `BF16` or `F16`) holds exactly `emb`'s
/// bits. F32 is compared in bounded chunks.
fn same_bits_as(
    file: &SafeTensors<'_>,
    raw: &str,
    dtype: StDtype,
    emb: &Tensor,
) -> Result<(), OjasError> {
    let emb = emb.f32_slice()?;
    if dtype == StDtype::F32 {
        let mut buf = vec![0u8; LM_HEAD_CHUNK_VALUES * 4];
        for (index, piece) in emb.chunks(LM_HEAD_CHUNK_VALUES).enumerate() {
            let bytes = &mut buf[..piece.len() * 4];
            let offset = (index * LM_HEAD_CHUNK_VALUES * 4) as u64;
            file.read_into(raw, offset, bytes)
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
        return Ok(());
    }
    let (_, vals) = file
        .read_f32_widened(raw)
        .map_err(|e| refuse(format!("{LM_HEAD}: {}", e.detail())))?;
    if vals.len() != emb.len()
        || !vals
            .iter()
            .zip(emb)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    {
        return Err(untied());
    }
    Ok(())
}
