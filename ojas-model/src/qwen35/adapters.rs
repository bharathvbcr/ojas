//! The adapter checkpoint of the Qwen3.5 Tape LoRA track: the trainable
//! entries by name, their AdamW moments, and what a resume needs to
//! continue the same run or refuse. `docs/adapter-checkpoint.md` is the
//! layout contract Lappi's converter reads; this module is its writer and
//! reader and the two must agree (the doc is the contract, the tests pin it).
//!
//! A checkpoint is a directory of two safetensors files, written to a
//! staging sibling and swapped in whole with [`ojas_io::replace_dir_with_if`]
//! (an existing target is replaced only if it is empty or an earlier adapter
//! checkpoint), so a kill at any instant leaves the old directory or the new
//! one, never a mix:
//!
//! - [`ADAPTERS_FILE`]: one `F32` tensor per entry under its own name, and
//!   every scalar of the checkpoint as safetensors metadata.
//! - [`MOMENTS_FILE`]: `adam_m.<name>` and `adam_v.<name>` per entry (the
//!   names `crate::checkpoint` uses for the nanolab optimiser file).
//!
//! # Names
//!
//! A LoRA entry is `<module path>.lora_A.weight` (`A`, `[r, in]`) and
//! `<module path>.lora_B.weight` (`B`, `[out, r]`), the PEFT convention
//! (`crate::lora` follows PEFT's init and shapes). The module path is the
//! Hugging Face tensor name without `.weight`
//! ([`super::LoraTarget::module`]), e.g.
//! `model.language_model.layers.3.self_attn.q_proj.lora_A.weight`; a fused
//! tensor's `B` is stored fused ([`super::LoraTarget::fuse_b`]), as PEFT
//! shapes it, not as the model's parts. The host entries (D17, the span
//! head) have the fixed names [`HOST_ENTRY_NAMES`], Lappi's own; any other
//! name is refused on save and on read. [`lora_a_name`] and [`lora_b_name`]
//! build the two LoRA names. The base is named by one file's name and
//! sha256 ([`BaseIdentity`]); a sharded base is refused.
//!
//! # Refusals
//!
//! Save refuses a LoRA dropout other than 0 ([`AdapterError::Dropout`]):
//! no dropout key is stored, so a resume could not reproduce a dropout
//! stream. It also refuses duplicate names, a shape that disagrees with its
//! values or moments, non-finite values or moments, a negative second
//! moment, and malformed identity fields.
//!
//! Read refuses, in this order, each with its own [`AdapterError`]: an
//! unreadable or truncated file, a layout version that is not
//! [`ADAPTER_LAYOUT_VERSION`], missing or malformed metadata, a different
//! frozen base (a resident packed base against a fake-quant or dense one, in either direction,
//! before the sha256; then sha256 or quantizer record), a different LoRA rank or alpha,
//! moments that disagree with the adapters' step, a missing or extra entry
//! in either file, a dtype or shape that is not the expected one, any
//! non-finite value, a payload whose FNV-1a does not match the one recorded,
//! and a negative second moment.
//! The payload hash is an integrity check against truncation and bit rot,
//! not an authenticity one.

use std::cell::RefCell;
use std::fmt;
use std::fs::OpenOptions;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use ojas_core::{Budget, OjasError, Tensor};
use ojas_io::sha256::{open_sha256_hex, sha256_hex, to_hex, HashedFile, Sha256};
use ojas_io::{
    open_regular_file, parse_json, recover_replaced_dir, replace_dir_with_if, AffineLoadError,
    CheckpointView, IoError, JsonObj, JsonValue, SafeTensors, SafeTensorsWriter, StDtype,
    TensorSpec, INDEX_FILE_NAME,
};

use crate::checkpoint::check_target_dir;
use crate::init::{fnv1a, fnv1a_extend};
use crate::lora::LoraConfig;

/// The layout version this module writes and the only one it reads.
pub const ADAPTER_LAYOUT_VERSION: u32 = 1;
/// Entries by name, plus the checkpoint's scalars as metadata.
pub const ADAPTERS_FILE: &str = "adapters.safetensors";
/// `adam_m.<name>` and `adam_v.<name>` per entry.
pub const MOMENTS_FILE: &str = "moments.safetensors";

/// Layout version, decimal. Both files.
pub const KEY_LAYOUT: &str = "ojas.adapter.layout";
/// Completed optimiser steps, decimal: the schedule step, and the `step`
/// argument of the next `adamw_step`. Both files.
pub const KEY_STEP: &str = "ojas.adapter.step";
/// FNV-1a 64 of the file's tensor bytes, 16 lowercase hex digits. Both files.
pub const KEY_PAYLOAD: &str = "ojas.adapter.payload_fnv1a64";
/// `moments.safetensors` only: the adapters file's [`KEY_PAYLOAD`], binding
/// the two files together.
pub const KEY_PAIR: &str = "ojas.adapter.pair";
/// Data-order RNG state, lowercase hex of the caller's bytes.
pub const KEY_RNG: &str = "ojas.adapter.rng_state";
/// Consumed-data digest, the caller's lowercase hex string.
pub const KEY_DIGEST: &str = "ojas.adapter.consumed_digest";
/// sha256 of the frozen base file (or index file for a sharded base), 64 lowercase hex digits.
pub const KEY_BASE: &str = "ojas.adapter.base_sha256";
/// Name of the base file (or `model.safetensors.index.json` for a sharded base).
pub const KEY_BASE_FILE: &str = "ojas.adapter.base_file";
/// Ordered shard manifest for a sharded base checkpoint (JSON array of
/// `{"file_name":...,"sha256":...}` sorted by `file_name`). Written only when
/// [`BaseIdentity::shards`] is non-empty, keeping single-file checkpoints
/// byte-identical to layout v1.
pub const KEY_BASE_SHARDS: &str = "ojas.adapter.base_shards";
/// LoRA rank, decimal.
pub const KEY_RANK: &str = "ojas.adapter.lora_rank";
/// LoRA alpha, Rust's shortest round-trip decimal for the f32.
pub const KEY_ALPHA: &str = "ojas.adapter.lora_alpha";
/// Quantizer record: the three keys are all present or all absent.
pub const KEY_QUANT_FORMAT: &str = "ojas.adapter.quant.format";
/// Constant `KEY_QUANT_GROUP`.
pub const KEY_QUANT_GROUP: &str = "ojas.adapter.quant.group_size";
/// Constant `KEY_QUANT_MLX`.
pub const KEY_QUANT_MLX: &str = "ojas.adapter.quant.mlx_version";
/// How the quantised base is held: written only for [`QuantStorage::ResidentPacked`], value
/// [`QuantStorage::RESIDENT_PACKED`]. Absent means a fake-quant bf16 base (every checkpoint
/// written before the resident base existed). Present with or without [`KEY_QUANT_BITS`] and the
/// three keys above is the layout's first optional extension. Provisional key and value names:
/// the owner or Lappi confirms them at merge.
pub const KEY_QUANT_STORAGE: &str = "ojas.adapter.quant.storage";
/// Code width of a resident packed base, decimal (`8`). Written and read with
/// [`KEY_QUANT_STORAGE`], never alone.
pub const KEY_QUANT_BITS: &str = "ojas.adapter.quant.bits";

const M_PREFIX: &str = "adam_m.";
const V_PREFIX: &str = "adam_v.";
/// Longest entry name, field string or hex digest accepted, in bytes.
const MAX_FIELD_BYTES: usize = 4096;
/// Longest RNG state accepted, in bytes.
const MAX_RNG_BYTES: usize = 4096;
/// Values written per `write` call.
const WRITE_PIECE: usize = 16 * 1024;
/// `BufWriter` capacity for writing adapter and moment safetensors files (256 KiB).
const WRITE_BUF_BYTES: usize = 256 * 1024;

/// A `Write` wrapper that feeds every written byte into a streaming SHA-256
/// hasher while forwarding writes to the inner writer.
struct HashingWriter<W> {
    inner: W,
    hasher: Sha256,
}

impl<W> HashingWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
        }
    }

    fn finish_hex(self) -> String {
        to_hex(&self.hasher.finalize())
    }
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// The host entries layout 1 may hold, by their names in Lappi's own
/// checkpoint (read from Lappi: `qd-export/src/layout.rs` `D17_PREFIX` +
/// `D17_TENSOR` = `AnswerRowDelta.delta`, and `SPAN_PREFIX` + the torch
/// state-dict keys of `qd-train/src/span_head.rs` `PARAMETER_NAMES`). Any
/// other name that is not a LoRA `A` or `B` is refused on save and read.
pub const HOST_ENTRY_NAMES: [&str; 5] = [
    "d17.delta",
    "span_head.start_proj.weight",
    "span_head.end_proj.weight",
    "span_head.abstain_start",
    "span_head.abstain_end",
];

/// `<module>.lora_A.weight`.
pub fn lora_a_name(module: &str) -> String {
    format!("{module}.lora_A.weight")
}

/// `<module>.lora_B.weight`.
pub fn lora_b_name(module: &str) -> String {
    format!("{module}.lora_B.weight")
}

/// Why a save or a resume was refused.
#[derive(Debug)]
pub enum AdapterError {
    /// Save: the LoRA dropout is not 0.
    Dropout(f32),
    /// An entry that cannot be written or was read inconsistently.
    InvalidEntry {
        /// Name (`name`).
        name: String,
        /// Detail (`detail`).
        detail: String,
    },
    /// An identity or state field that is malformed.
    InvalidField {
        /// Field (`field`).
        field: &'static str,
        /// Detail (`detail`).
        detail: String,
    },
    /// Save: the target exists and is not an earlier adapter checkpoint.
    TargetRefused(String),
    /// A filesystem or safetensors failure, including a missing or
    /// truncated file.
    Unreadable {
        /// File (`file`).
        file: String,
        /// Detail (`detail`).
        detail: String,
    },
    /// The layout version is not [`ADAPTER_LAYOUT_VERSION`].
    UnknownVersion {
        /// Found (`found`).
        found: String,
        /// Supported (`supported`).
        supported: u32,
    },
    /// Metadata that is missing or does not parse, or a payload that does
    /// not match its recorded hash.
    Corrupt {
        /// File (`file`).
        file: String,
        /// Detail (`detail`).
        detail: String,
    },
    /// The frozen base's sha256 differs.
    BaseMismatch {
        /// Expected (`expected`).
        expected: String,
        /// Found (`found`).
        found: String,
    },
    /// The base file's recorded name differs.
    BaseFileMismatch {
        /// Expected (`expected`).
        expected: String,
        /// Found (`found`).
        found: String,
    },
    /// The base is one shard (or the index) of a multi-file checkpoint,
    /// which layout 1 does not cover.
    ShardedBase {
        /// File name (`file_name`).
        file_name: String,
    },
    /// An entry name that is neither a LoRA `A`/`B` nor one of
    /// [`HOST_ENTRY_NAMES`].
    UnknownEntryName(String),
    /// The quantizer record differs, or is present on one side only. Boxed so
    /// the error stays small (clippy `result_large_err`): every
    /// `Result<_, AdapterError>` would otherwise carry two inline records.
    QuantizerMismatch {
        /// Expected (`expected`).
        expected: Option<Box<QuantizerRecord>>,
        /// Found (`found`).
        found: Option<Box<QuantizerRecord>>,
    },
    /// The run's base is held resident and packed, and the checkpoint was trained over a base
    /// that is not: a fake-quant bf16 base (`Some(FakeQuantBf16)`) or a dense one, which has no
    /// quantizer record (`None`). Its adapters were trained against `dequant(Q)` held dense, and
    /// no opt-in accepts them here. Checked before the base's sha256, which would otherwise
    /// refuse them on the file difference alone.
    FakeQuantOnResidentBase {
        /// Found (`found`).
        found: Option<QuantStorage>,
    },
    /// The reverse: the checkpoint was trained over a resident packed base and the run's base is
    /// not (`expected` is its storage, or `None` for a dense base).
    ResidentOnFakeQuantBase {
        /// Expected (`expected`).
        expected: Option<QuantStorage>,
    },
    /// A resident base was asked for with a quantizer record that is absent
    /// (`None`) or does not say [`QuantStorage::ResidentPacked`].
    NotResidentRecord {
        /// Found (`found`).
        found: Option<QuantStorage>,
    },
    /// The quantizer record and the base's own `config.json` disagree on `field` (`bits`,
    /// `group_size`, or `quantization` when the config names no quantisation).
    ResidentQuantizerDisagrees {
        /// Field (`field`).
        field: &'static str,
        /// Record (`record`).
        record: String,
        /// Config (`config`).
        config: String,
    },
    /// A resident base of this width is not accepted by the loader asked: `load_hf_q8_pinned`
    /// takes 8 bits only, and a 4-bit base is opted into with `load_hf_affine_pinned`.
    UnsupportedResidentBits {
        /// Bits (`bits`).
        bits: u32,
    },
    /// A quantised tensor the tower does not wrap (`in_proj_a`, `in_proj_b`, the tied table or
    /// any other). Only the ten adapted kinds are packed; `name` is the tensor.
    UnexpectedQuantised {
        /// Name (`name`).
        name: String,
    },
    /// A packed linear of the base could not be read. Boxed to keep the error small.
    Affine(Box<AffineLoadError>),
    /// The LoRA rank or alpha differs.
    LoraMismatch {
        /// Detail (`detail`).
        detail: String,
    },
    /// An expected entry the checkpoint does not hold.
    MissingEntry(String),
    /// An entry the checkpoint holds that nothing expected.
    ExtraEntry(String),
    /// An entry's dtype or shape is not the expected one.
    LayoutMismatch {
        /// Name (`name`).
        name: String,
        /// Detail (`detail`).
        detail: String,
    },
    /// The two files were written at different steps.
    StepMismatch {
        /// Adapters (`adapters`).
        adapters: u64,
        /// Moments (`moments`).
        moments: u64,
    },
    /// The moments file was written beside a different adapters file than
    /// this one (another run, or another save at the same step).
    PairMismatch {
        /// Adapters (`adapters`).
        adapters: String,
        /// Moments pair (`moments_pair`).
        moments_pair: String,
    },
    /// A tensor layer failure while moving values to or from host.
    Core(OjasError),
}

impl fmt::Display for AdapterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dropout(p) => write!(
                f,
                "adapter checkpoint: LoRA dropout {p} is not 0; no dropout key is stored, \
                 so the run could not resume"
            ),
            Self::InvalidEntry { name, detail } => {
                write!(f, "adapter checkpoint: entry {name:?}: {detail}")
            }
            Self::InvalidField { field, detail } => {
                write!(f, "adapter checkpoint: {field}: {detail}")
            }
            Self::TargetRefused(detail) => f.write_str(detail),
            Self::Unreadable { file, detail } => {
                write!(f, "adapter checkpoint: {file}: {detail}")
            }
            Self::UnknownVersion { found, supported } => write!(
                f,
                "adapter checkpoint: layout version {found:?}, this reader supports {supported}"
            ),
            Self::Corrupt { file, detail } => {
                write!(f, "adapter checkpoint: {file} is corrupt: {detail}")
            }
            Self::BaseMismatch { expected, found } => write!(
                f,
                "adapter checkpoint: frozen base sha256 {found}, the run's base is {expected}"
            ),
            Self::QuantizerMismatch { expected, found } => write!(
                f,
                "adapter checkpoint: quantizer record {found:?}, the run's is {expected:?}"
            ),
            Self::FakeQuantOnResidentBase { found } => write!(
                f,
                "adapter checkpoint: trained over {}, this run's base is resident packed; a \
                 non-resident checkpoint is not resumed on it",
                found.map_or(
                    "a dense base (no quantizer record)".to_string(),
                    |f| format!("a base with storage {f:?}")
                )
            ),
            Self::ResidentOnFakeQuantBase { expected } => write!(
                f,
                "adapter checkpoint: trained over a resident packed base, this run's base is {}",
                expected.map_or("dense (no quantizer record)".to_string(), |e| format!(
                    "not resident (storage {e:?})"
                ))
            ),
            Self::NotResidentRecord { found } => write!(
                f,
                "resident base: the quantizer record's storage is {found:?}, not resident packed"
            ),
            Self::ResidentQuantizerDisagrees {
                field,
                record,
                config,
            } => write!(
                f,
                "resident base: quantizer record {field} is {record:?}, the base's config says \
                 {config:?}"
            ),
            Self::UnsupportedResidentBits { bits } => write!(
                f,
                "resident base: {bits}-bit weights are not accepted here (8 only; a 4-bit base \
                 needs load_hf_affine_pinned)"
            ),
            Self::UnexpectedQuantised { name } => write!(
                f,
                "resident base: {name:?} is quantised, but only the ten adapted linears are packed"
            ),
            Self::Affine(e) => write!(f, "resident base: {e}"),
            Self::LoraMismatch { detail } => write!(f, "adapter checkpoint: LoRA {detail}"),
            Self::MissingEntry(n) => write!(f, "adapter checkpoint: entry {n:?} is missing"),
            Self::ExtraEntry(n) => write!(f, "adapter checkpoint: unexpected entry {n:?}"),
            Self::LayoutMismatch { name, detail } => {
                write!(f, "adapter checkpoint: entry {name:?}: {detail}")
            }
            Self::BaseFileMismatch { expected, found } => write!(
                f,
                "adapter checkpoint: frozen base file {found:?}, the run's base is {expected:?}"
            ),
            Self::ShardedBase { file_name } => write!(
                f,
                "adapter checkpoint: base {file_name:?} is part of a sharded checkpoint; \
                 layout 1 names a single base file"
            ),
            Self::UnknownEntryName(n) => write!(
                f,
                "adapter checkpoint: entry name {n:?} is not a LoRA lora_A/lora_B weight or \
                 one of the fixed host entries"
            ),
            Self::PairMismatch {
                adapters,
                moments_pair,
            } => write!(
                f,
                "adapter checkpoint: {MOMENTS_FILE} was written beside adapters file \
                 {moments_pair}, but {ADAPTERS_FILE} is {adapters}"
            ),
            Self::StepMismatch { adapters, moments } => write!(
                f,
                "adapter checkpoint: {ADAPTERS_FILE} is at step {adapters}, \
                 {MOMENTS_FILE} at step {moments}"
            ),
            Self::Core(e) => write!(f, "adapter checkpoint: {e}"),
        }
    }
}

impl std::error::Error for AdapterError {}

impl From<OjasError> for AdapterError {
    fn from(e: OjasError) -> Self {
        Self::Core(e)
    }
}

impl From<AffineLoadError> for AdapterError {
    fn from(e: AffineLoadError) -> Self {
        Self::Affine(Box::new(e))
    }
}

/// How a quantised base is held. The record's [`QuantizerRecord::storage`]: a checkpoint trained
/// over one is not resumed over the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantStorage {
    /// `dequant(Q(W))` held dense in bf16 (the fake-quant arm): the default, and what every
    /// checkpoint without a storage key is.
    FakeQuantBf16,
    /// The packed codes, scales and biases held resident and dequantised per use
    /// ([`crate::qwen35::FrozenWeight::Quant`]).
    ResidentPacked,
}

impl QuantStorage {
    /// The value of [`KEY_QUANT_STORAGE`] for [`QuantStorage::ResidentPacked`].
    pub const RESIDENT_PACKED: &'static str = "resident_packed";
}

/// The quantizer that produced a quantised base file, copied by the
/// caller from the arm's pre-registration. Strings, compared exactly.
///
/// `storage` and `bits` are the optional extension of the layout: they are written only for
/// [`QuantStorage::ResidentPacked`] (with `bits` set), and a checkpoint without them reads as
/// [`QuantStorage::FakeQuantBf16`] with no `bits`, so every checkpoint written before they
/// existed is byte-identical to what this writer produces for the same fake-quant record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantizerRecord {
    /// Format (`format`).
    pub format: String,
    /// Group size (`group_size`).
    pub group_size: String,
    /// Mlx version (`mlx_version`).
    pub mlx_version: String,
    /// Storage (`storage`).
    pub storage: QuantStorage,
    /// Code width of a resident packed base; `None` for [`QuantStorage::FakeQuantBf16`].
    pub bits: Option<u32>,
}

/// One shard in a sharded Hugging Face base checkpoint: its plain file name
/// and its sha256 (64 lowercase hex digits).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardDigest {
    /// File name (`file_name`).
    pub file_name: String,
    /// Sha256 (`sha256`).
    pub sha256: String,
}

/// The frozen base the adapters were trained against: either a single file's
/// name and sha256 (`shards` empty), or a `model.safetensors.index.json`
/// file's name and sha256 together with an ordered manifest of every shard's
/// file name and sha256 (`shards` non-empty, sorted by `file_name`), plus the
/// optional quantizer record.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BaseIdentity {
    /// The base file's own name (no directory), recorded beside its hash.
    /// For a single-file base (`shards` empty), a shard name
    /// (`...-00001-of-00004.safetensors`) or an index
    /// (`...safetensors.index.json`) without a shard manifest is refused with
    /// [`AdapterError::ShardedBase`]. For a sharded base (`shards` non-empty),
    /// this must be the `.index.json` file name.
    pub file_name: String,
    /// Sha256 (`sha256`).
    pub sha256: String,
    /// Ordered shard manifest for a sharded base (`model.safetensors.index.json`),
    /// sorted strictly by `file_name`. Empty for a single-file base.
    pub shards: Vec<ShardDigest>,
    /// Quantizer (`quantizer`).
    pub quantizer: Option<QuantizerRecord>,
}

impl BaseIdentity {
    /// Convenience constructor for a single-file base checkpoint.
    pub fn single(
        file_name: impl Into<String>,
        sha256: impl Into<String>,
        quantizer: Option<QuantizerRecord>,
    ) -> Self {
        Self {
            file_name: file_name.into(),
            sha256: sha256.into(),
            shards: Vec::new(),
            quantizer,
        }
    }

    /// Convenience constructor for a sharded base checkpoint (`model.safetensors.index.json`
    /// plus its ordered shard manifest).
    pub fn sharded(
        file_name: impl Into<String>,
        sha256: impl Into<String>,
        shards: Vec<ShardDigest>,
        quantizer: Option<QuantizerRecord>,
    ) -> Self {
        Self {
            file_name: file_name.into(),
            sha256: sha256.into(),
            shards,
            quantizer,
        }
    }

    /// Replace the shard manifest (`shards`).
    pub fn with_shards(mut self, shards: Vec<ShardDigest>) -> Self {
        self.shards = shards;
        self
    }

    /// Set or clear the optional quantizer record (`quantizer`).
    pub fn with_quantizer(mut self, quantizer: Option<QuantizerRecord>) -> Self {
        self.quantizer = quantizer;
        self
    }

    /// Compute the [`BaseIdentity`] of a single `.safetensors` file, a
    /// `model.safetensors.index.json`, or a snapshot directory containing
    /// either.
    pub fn from_path(
        path: &Path,
        quantizer: Option<QuantizerRecord>,
    ) -> Result<Self, AdapterError> {
        let target = if path.is_dir() {
            let idx = path.join(INDEX_FILE_NAME);
            if idx.is_file() {
                idx
            } else {
                let single = path.join("model.safetensors");
                if single.is_file() {
                    single
                } else {
                    let mut st_files: Vec<_> = std::fs::read_dir(path)
                        .map_err(|e| AdapterError::Unreadable {
                            file: path.display().to_string(),
                            detail: e.to_string(),
                        })?
                        .filter_map(Result::ok)
                        .map(|d| d.path())
                        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
                        .collect();
                    st_files.sort();
                    if st_files.len() == 1 {
                        st_files.remove(0)
                    } else {
                        return Err(AdapterError::Unreadable {
                            file: path.display().to_string(),
                            detail: format!(
                                "no {INDEX_FILE_NAME} and {} .safetensors files in directory",
                                st_files.len()
                            ),
                        });
                    }
                }
            }
        } else {
            path.to_path_buf()
        };
        let file_name = target
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| invalid_field("base path", "has no UTF-8 file name"))?
            .to_string();
        if file_name.ends_with(".index.json") {
            let (idx_file, sha256) =
                open_sha256_hex(&target).map_err(|e| AdapterError::Unreadable {
                    file: file_name.clone(),
                    detail: e.detail().to_string(),
                })?;
            let idx_len = idx_file
                .metadata()
                .map_err(|e| AdapterError::Unreadable {
                    file: file_name.clone(),
                    detail: e.to_string(),
                })?
                .len();
            if idx_len > MAX_BASE_INDEX_BYTES {
                return Err(AdapterError::Unreadable {
                    file: file_name.clone(),
                    detail: format!(
                        "the index is {idx_len} bytes, above the {MAX_BASE_INDEX_BYTES}-byte cap"
                    ),
                });
            }
            let mut text = String::with_capacity(usize::try_from(idx_len).unwrap_or(0));
            idx_file
                .take(MAX_BASE_INDEX_BYTES + 1)
                .read_to_string(&mut text)
                .map_err(|e| AdapterError::Unreadable {
                    file: file_name.clone(),
                    detail: e.to_string(),
                })?;
            if text.len() as u64 > MAX_BASE_INDEX_BYTES {
                return Err(AdapterError::Unreadable {
                    file: file_name.clone(),
                    detail: format!("the index is above the {MAX_BASE_INDEX_BYTES}-byte cap"),
                });
            }
            let shard_names =
                CheckpointView::index_shard_names(&text).map_err(|e| AdapterError::Unreadable {
                    file: file_name.clone(),
                    detail: e.detail().to_string(),
                })?;
            let dir = target.parent().unwrap_or_else(|| Path::new("."));
            let mut shards = Vec::with_capacity(shard_names.len());
            for sname in shard_names {
                check_plain_name("base shard file_name", &sname)?;
                let (_, shard_sha) =
                    open_sha256_hex(&dir.join(&sname)).map_err(|e| AdapterError::Unreadable {
                        file: sname.clone(),
                        detail: e.detail().to_string(),
                    })?;
                shards.push(ShardDigest {
                    file_name: sname,
                    sha256: shard_sha,
                });
            }
            let id = Self {
                file_name,
                sha256,
                shards,
                quantizer,
            };
            check_base(&id)?;
            Ok(id)
        } else {
            let (_, sha256) = open_sha256_hex(&target).map_err(|e| AdapterError::Unreadable {
                file: file_name.clone(),
                detail: e.detail().to_string(),
            })?;
            let id = Self {
                file_name,
                sha256,
                shards: Vec::new(),
                quantizer,
            };
            check_base(&id)?;
            Ok(id)
        }
    }
}

/// The data order's state: the caller's RNG bytes and consumed-data digest
/// (lowercase hex). Neither is interpreted here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataState {
    /// Rng state (`rng_state`).
    pub rng_state: Vec<u8>,
    /// Consumed digest (`consumed_digest`).
    pub consumed_digest: String,
}

/// One trainable entry on the host: values and both AdamW moments, f32,
/// row-major, all of `shape`'s element count.
#[derive(Clone, Debug, PartialEq)]
pub struct AdapterEntry {
    /// Name (`name`).
    pub name: String,
    /// Shape (`shape`).
    pub shape: Vec<usize>,
    /// Values (`values`).
    pub values: Vec<f32>,
    /// Moment1 (`moment1`).
    pub moment1: Vec<f32>,
    /// Moment2 (`moment2`).
    pub moment2: Vec<f32>,
}

impl AdapterEntry {
    /// An entry read back from `param` and its moments (any placement; a
    /// device tensor is downloaded, charged to `budget`, one at a time).
    pub fn from_tensors(
        name: &str,
        param: &Tensor,
        moment1: &Tensor,
        moment2: &Tensor,
        budget: &Budget,
    ) -> Result<Self, AdapterError> {
        let host = |t: &Tensor| -> Result<Vec<f32>, AdapterError> {
            if t.shape() != param.shape() {
                return Err(AdapterError::InvalidEntry {
                    name: name.to_string(),
                    detail: format!(
                        "shape {:?} differs from the parameter's {:?}",
                        t.shape(),
                        param.shape()
                    ),
                });
            }
            // Raw read: a non-finite value is caught by the finite check when the entry is written.
            Ok(t.to_host(budget)?.to_f32_vec()?)
        };
        Ok(Self {
            name: name.to_string(),
            shape: param.shape().to_vec(),
            values: host(param)?,
            moment1: host(moment1)?,
            moment2: host(moment2)?,
        })
    }

    /// Host tensors of the values and the two moments, charged to `budget`.
    pub fn to_tensors(&self, budget: &Budget) -> Result<(Tensor, Tensor, Tensor), AdapterError> {
        Ok((
            Tensor::from_f32(&self.values, &self.shape, budget)?,
            Tensor::from_f32(&self.moment1, &self.shape, budget)?,
            Tensor::from_f32(&self.moment2, &self.shape, budget)?,
        ))
    }
}

/// A whole adapter checkpoint in memory.
#[derive(Clone, Debug, PartialEq)]
pub struct AdapterCheckpoint {
    /// Rank and alpha are stored; the dropout is never stored and must be 0
    /// to save. A read returns it as 0.
    pub lora: LoraConfig,
    /// Completed optimiser steps: the schedule step and the next
    /// `adamw_step`'s `step` argument.
    pub step: u64,
    /// Data (`data`).
    pub data: DataState,
    /// Base (`base`).
    pub base: BaseIdentity,
    /// Entries (`entries`).
    pub entries: Vec<AdapterEntry>,
}

/// One entry a resume expects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpectedEntry {
    /// Name (`name`).
    pub name: String,
    /// Shape (`shape`).
    pub shape: Vec<usize>,
}

/// What a resume demands of the checkpoint before it reads a value.
#[derive(Clone, Debug)]
pub struct Expected {
    /// Base (`base`).
    pub base: BaseIdentity,
    /// Rank and alpha must equal the saved ones; the dropout is not
    /// compared (it is never stored).
    pub lora: LoraConfig,
    /// Entries (`entries`).
    pub entries: Vec<ExpectedEntry>,
}

fn invalid_field(field: &'static str, detail: impl Into<String>) -> AdapterError {
    AdapterError::InvalidField {
        field,
        detail: detail.into(),
    }
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(char::from(DIGITS[usize::from(b >> 4)]));
        s.push(char::from(DIGITS[usize::from(b & 15)]));
    }
    s
}

fn is_lower_hex(s: &str) -> bool {
    s.bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn unhex(s: &str) -> Option<Vec<u8>> {
    if !s.len().is_multiple_of(2) || !is_lower_hex(s) {
        return None;
    }
    let nibble = |b: u8| {
        if b.is_ascii_digit() {
            b - b'0'
        } else {
            b - b'a' + 10
        }
    };
    Some(
        s.as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|[hi, lo]| nibble(*hi) << 4 | nibble(*lo))
            .collect(),
    )
}

fn check_string(field: &'static str, s: &str) -> Result<(), AdapterError> {
    if s.is_empty() || s.len() > MAX_FIELD_BYTES {
        return Err(invalid_field(
            field,
            format!("{} bytes, must be 1..={MAX_FIELD_BYTES}", s.len()),
        ));
    }
    Ok(())
}

/// Whether `name` is a shard of a multi-file Hugging Face checkpoint
/// (`model-00001-of-00004.safetensors`) or its index
/// (`model.safetensors.index.json`).
fn is_sharded(name: &str) -> bool {
    if name.ends_with(".index.json") {
        return true;
    }
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    // `-00001-of-00001` is the whole checkpoint in one file (how the local
    // Qwen3.5 2B-Base and 0.8B-Base snapshots are named), so one sha256 names
    // it; every other `-N-of-M` is one shard of several.
    let one = |s: &str| s.trim_start_matches('0') == "1";
    name.match_indices("-of-").any(|(at, _)| {
        let left = name[..at].rsplit('-').next().unwrap_or("");
        let right = name[at + 4..].split('.').next().unwrap_or("");
        digits(left) && digits(right) && !(one(left) && one(right))
    })
}

/// Whether `name` is an entry layout 1 may hold: a LoRA `A` or `B` of some
/// module, or one of [`HOST_ENTRY_NAMES`].
fn is_known_entry_name(name: &str) -> bool {
    HOST_ENTRY_NAMES.contains(&name)
        || [".lora_A.weight", ".lora_B.weight"]
            .iter()
            .any(|suffix| name.strip_suffix(suffix).is_some_and(|m| !m.is_empty()))
}

fn check_plain_name(field: &'static str, file: &str) -> Result<(), AdapterError> {
    if file.is_empty()
        || file.len() > 255
        || file == "."
        || file == ".."
        || file.contains(['/', '\\', '\0'])
    {
        return Err(invalid_field(
            field,
            "must be one plain file name of 1 to 255 bytes",
        ));
    }
    Ok(())
}

fn check_base(base: &BaseIdentity) -> Result<(), AdapterError> {
    check_plain_name("base file_name", &base.file_name)?;
    if base.shards.is_empty() {
        if is_sharded(&base.file_name) {
            return Err(AdapterError::ShardedBase {
                file_name: base.file_name.clone(),
            });
        }
    } else {
        if !base.file_name.ends_with(".index.json") {
            return Err(invalid_field(
                "base file_name",
                "a sharded base with a shard manifest must name an .index.json file",
            ));
        }
        let mut prev: Option<&str> = None;
        for shard in &base.shards {
            check_plain_name("base shard file_name", &shard.file_name)?;
            if shard.sha256.len() != 64 || !is_lower_hex(&shard.sha256) {
                return Err(invalid_field(
                    "base shard sha256",
                    "must be 64 lowercase hex digits",
                ));
            }
            if let Some(p) = prev {
                if shard.file_name.as_str() <= p {
                    return Err(invalid_field(
                        "base shards",
                        "shard manifest must be strictly sorted by file_name without duplicates",
                    ));
                }
            }
            prev = Some(&shard.file_name);
        }
    }
    if base.sha256.len() != 64 || !is_lower_hex(&base.sha256) {
        return Err(invalid_field(
            "base sha256",
            "must be 64 lowercase hex digits",
        ));
    }
    if let Some(q) = &base.quantizer {
        check_string("quantizer format", &q.format)?;
        check_string("quantizer group_size", &q.group_size)?;
        check_string("quantizer mlx_version", &q.mlx_version)?;
        // Only a resident record writes its storage and bits, so a fake-quant record with
        // bits would not read back as itself.
        match (q.storage, q.bits) {
            (QuantStorage::FakeQuantBf16, None) => {}
            (QuantStorage::FakeQuantBf16, Some(_)) => return Err(invalid_field(
                "quantizer bits",
                "a fake-quant record carries no bits: they are written for a resident base only",
            )),
            (QuantStorage::ResidentPacked, Some(4 | 8)) => {}
            (QuantStorage::ResidentPacked, other) => {
                return Err(invalid_field(
                    "quantizer bits",
                    format!("a resident base needs 4 or 8 bits, got {other:?}"),
                ))
            }
        }
    }
    Ok(())
}

fn encode_shards(shards: &[ShardDigest]) -> String {
    let arr: Vec<JsonValue> = shards
        .iter()
        .map(|s| {
            JsonValue::from(
                JsonObj::new()
                    .with("file_name", s.file_name.as_str())
                    .with("sha256", s.sha256.as_str()),
            )
        })
        .collect();
    JsonValue::Array(arr).render()
}

fn decode_shards(text: &str) -> Result<Vec<ShardDigest>, String> {
    let val = parse_json(text).map_err(|e| format!("{KEY_BASE_SHARDS}: {}", e.detail()))?;
    let JsonValue::Array(items) = val else {
        return Err(format!("{KEY_BASE_SHARDS}: expected JSON array"));
    };
    if items.is_empty() {
        return Err(format!("{KEY_BASE_SHARDS}: shard manifest is empty"));
    }
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let file_name = item
            .get_str("file_name")
            .map_err(|e| format!("{KEY_BASE_SHARDS}: {}", e.detail()))?
            .to_string();
        let sha256 = item
            .get_str("sha256")
            .map_err(|e| format!("{KEY_BASE_SHARDS}: {}", e.detail()))?
            .to_string();
        out.push(ShardDigest { file_name, sha256 });
    }
    Ok(out)
}

/// Opens the base file at `path` and returns the handle only if it is
/// `expected`: the same file name as `expected.file_name` (the path's own
/// last component, so a Hugging Face snapshot link is judged by the link's
/// name, not its blob's) and the sha256 `expected.sha256`.
///
/// `expected` is first held to the layout's own rules (`check_base`): a
/// shard or index name is [`AdapterError::ShardedBase`], so a pin never names
/// more than one file, and one-of-one (`-00001-of-00001`) is fine. The name is
/// compared before any byte is read. The file is then read once, start to
/// end, in bounded chunks into memory, hashing each chunk as it is kept, so
/// the caller parses the bytes that were hashed. At the bench's SHA-256
/// throughput a 2B base (about 4.5 GB) is on the order of 10 to 20 s
/// (inferred, not measured here).
///
/// The quantizer record is checked for shape only (non-empty, bounded
/// strings). The base file carries no quantizer record to compare it with;
/// the sha256 is what binds the record to the bytes.
///
/// The file is read once, into memory, as it is hashed ([`HashedFile::open`]);
/// the reader returned parses that buffer, so the bytes read from it are
/// the bytes whose digest was compared with the pin, and nothing the file does
/// after that read can change them. The cost is the file's size in memory
/// until the reader is dropped.
pub fn verify_base_file(
    path: &Path,
    expected: &BaseIdentity,
) -> Result<SafeTensors<'static>, AdapterError> {
    let found_name = check_base_name(path, expected)?;
    let hashed = HashedFile::open(path).map_err(|e| AdapterError::Unreadable {
        file: found_name.to_string(),
        detail: e.detail().to_string(),
    })?;
    verify_hashed_base(&hashed, expected)
}

/// [`verify_base_file`] of a file the caller has already read and hashed
/// ([`HashedFile::open`]): the same name and sha256 checks, against the path
/// the handle was opened from and the digest taken then, with no second read.
/// The reader returned parses the handle's own buffer, so the bytes it reads
/// are the bytes that were hashed ([`AdapterError::Unreadable`] when the handle
/// was released or the buffer is not a valid safetensors file).
pub fn verify_hashed_base(
    base: &HashedFile,
    expected: &BaseIdentity,
) -> Result<SafeTensors<'static>, AdapterError> {
    let found_name = check_base_name(base.path(), expected)?;
    check_base_digest(base, expected)?;
    base.safetensors().map_err(|e| AdapterError::Unreadable {
        file: found_name.to_string(),
        detail: e.detail().to_string(),
    })
}

/// `expected` held to the layout's rules (`check_base`), then the last
/// component of `path` compared with `expected.file_name`; the name found.
fn check_base_name<'p>(path: &'p Path, expected: &BaseIdentity) -> Result<&'p str, AdapterError> {
    check_base(expected)?;
    // A single-file read of a sharded identity would hash its index as the base: refused here,
    // the sharded form is read by `verify_base_checkpoint`.
    if !expected.shards.is_empty() {
        return Err(AdapterError::ShardedBase {
            file_name: expected.file_name.clone(),
        });
    }
    let found_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| invalid_field("base path", "has no UTF-8 file name"))?;
    if found_name != expected.file_name {
        return Err(AdapterError::BaseFileMismatch {
            expected: expected.file_name.clone(),
            found: found_name.to_string(),
        });
    }
    Ok(found_name)
}

fn check_base_digest(base: &HashedFile, expected: &BaseIdentity) -> Result<(), AdapterError> {
    if base.sha256() != expected.sha256 {
        return Err(AdapterError::BaseMismatch {
            expected: expected.sha256.clone(),
            found: base.sha256().to_string(),
        });
    }
    Ok(())
}

/// Opens the base checkpoint at `path` (a single `.safetensors` file, a
/// `model.safetensors.index.json`, or a directory containing either) and
/// returns a [`CheckpointView`] only if every file matches `expected`'s name
/// and sha256 (for a sharded base, the index file and every shard in
/// `expected.shards`). Each file is parsed from the exact handle that was
/// hashed.
/// The most bytes a sharded base's index is read to (the cap `CheckpointView` reads an index to).
const MAX_BASE_INDEX_BYTES: u64 = 16 << 20;

/// Executes or returns verify base checkpoint.
pub fn verify_base_checkpoint(
    path: &Path,
    expected: &BaseIdentity,
) -> Result<CheckpointView, AdapterError> {
    check_base(expected)?;
    if expected.shards.is_empty() {
        let target = if path.is_dir() {
            path.join(&expected.file_name)
        } else {
            path.to_path_buf()
        };
        let st = verify_base_file(&target, expected)?;
        return Ok(CheckpointView::from_single(expected.file_name.clone(), st));
    }
    let index_path = if path.is_dir() {
        path.join(&expected.file_name)
    } else {
        path.to_path_buf()
    };
    let found_name = index_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| invalid_field("base path", "has no UTF-8 file name"))?;
    if found_name != expected.file_name {
        return Err(AdapterError::BaseFileMismatch {
            expected: expected.file_name.clone(),
            found: found_name.to_string(),
        });
    }
    // The index is read once, within a cap, and the bytes hashed are the bytes parsed.
    let unreadable = |detail: String| AdapterError::Unreadable {
        file: found_name.to_string(),
        detail,
    };
    let (index_file, index_len) =
        open_regular_file(&index_path).map_err(|e| unreadable(e.detail().to_string()))?;
    if index_len > MAX_BASE_INDEX_BYTES {
        return Err(unreadable(format!(
            "the index is {index_len} bytes, above the {MAX_BASE_INDEX_BYTES}-byte cap"
        )));
    }
    let mut index_bytes = Vec::with_capacity(usize::try_from(index_len).unwrap_or(0));
    index_file
        .take(MAX_BASE_INDEX_BYTES + 1)
        .read_to_end(&mut index_bytes)
        .map_err(|e| unreadable(e.to_string()))?;
    if index_bytes.len() as u64 > MAX_BASE_INDEX_BYTES {
        return Err(unreadable(format!(
            "the index is above the {MAX_BASE_INDEX_BYTES}-byte cap"
        )));
    }
    let found_idx_sha = sha256_hex(&index_bytes);
    if found_idx_sha != expected.sha256 {
        return Err(AdapterError::BaseMismatch {
            expected: expected.sha256.clone(),
            found: found_idx_sha,
        });
    }
    let index_text =
        String::from_utf8(index_bytes).map_err(|e| unreadable(format!("index: {e}")))?;
    let index_shards =
        CheckpointView::index_shard_names(&index_text).map_err(|e| AdapterError::Unreadable {
            file: found_name.to_string(),
            detail: e.detail().to_string(),
        })?;
    let expected_names: Vec<&str> = expected
        .shards
        .iter()
        .map(|s| s.file_name.as_str())
        .collect();
    if index_shards.iter().map(String::as_str).collect::<Vec<_>>() != expected_names {
        return Err(AdapterError::BaseFileMismatch {
            expected: expected_names.join(","),
            found: index_shards.join(","),
        });
    }
    let dir = index_path.parent().unwrap_or_else(|| Path::new("."));
    let mut verified_shards = Vec::with_capacity(expected.shards.len());
    for shard in &expected.shards {
        let shard_path = dir.join(&shard.file_name);
        // Each shard is read once as it is hashed, and parsed from that same buffer.
        let hashed = HashedFile::open(&shard_path).map_err(|e| AdapterError::Unreadable {
            file: shard.file_name.clone(),
            detail: e.detail().to_string(),
        })?;
        if hashed.sha256() != shard.sha256 {
            return Err(AdapterError::BaseMismatch {
                expected: shard.sha256.clone(),
                found: hashed.sha256().to_string(),
            });
        }
        let st = hashed.safetensors().map_err(|e| AdapterError::Unreadable {
            file: shard.file_name.clone(),
            detail: e.detail().to_string(),
        })?;
        verified_shards.push((shard.file_name.clone(), st));
    }
    CheckpointView::from_verified_index(expected.file_name.clone(), &index_text, verified_shards)
        .map_err(|e| AdapterError::Unreadable {
            file: expected.file_name.clone(),
            detail: e.detail().to_string(),
        })
}

fn numel(name: &str, shape: &[usize]) -> Result<usize, AdapterError> {
    let n = shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .filter(|&n| n > 0)
        .ok_or_else(|| AdapterError::InvalidEntry {
            name: name.to_string(),
            detail: format!("shape {shape:?} is empty or overflows"),
        })?;
    Ok(n)
}

fn check_entry(e: &AdapterEntry) -> Result<(), AdapterError> {
    let bad = |detail: String| AdapterError::InvalidEntry {
        name: e.name.clone(),
        detail,
    };
    if e.name.is_empty() || e.name.len() > MAX_FIELD_BYTES {
        return Err(bad(format!(
            "name of {} bytes, must be 1..={MAX_FIELD_BYTES}",
            e.name.len()
        )));
    }
    if e.name == "__metadata__" {
        return Err(bad("reserved name".to_string()));
    }
    if !is_known_entry_name(&e.name) {
        return Err(AdapterError::UnknownEntryName(e.name.clone()));
    }
    let n = numel(&e.name, &e.shape)?;
    for (what, v) in [
        ("values", &e.values),
        ("first moment", &e.moment1),
        ("second moment", &e.moment2),
    ] {
        if v.len() != n {
            return Err(bad(format!(
                "{what} hold {} elements, shape {:?} has {n}",
                v.len(),
                e.shape
            )));
        }
        if let Some(i) = v.iter().position(|x| !x.is_finite()) {
            return Err(bad(format!("{what}[{i}] is {}", v[i])));
        }
    }
    if let Some(i) = e.moment2.iter().position(|x| *x < 0.0) {
        return Err(bad(format!("second moment[{i}] is negative")));
    }
    Ok(())
}

/// The file's integrity hash: FNV-1a 64 over the little-endian bytes of
/// `tensors` in the order given, then over every metadata pair except
/// [`KEY_PAYLOAD`] itself, sorted by key, each as `len(key)` (u64 LE), key,
/// `len(value)` (u64 LE), value. A flipped rng state or digest that is
/// still valid hex changes it.
fn integrity_hash<'a>(
    tensors: impl Iterator<Item = &'a [f32]>,
    metadata: impl Iterator<Item = (&'a str, &'a str)>,
) -> u64 {
    let mut h = fnv1a(&[]);
    for t in tensors {
        for x in t {
            h = fnv1a_extend(h, &x.to_le_bytes());
        }
    }
    let mut pairs: Vec<(&str, &str)> = metadata.filter(|(k, _)| *k != KEY_PAYLOAD).collect();
    pairs.sort_unstable();
    for (k, v) in pairs {
        for s in [k, v] {
            h = fnv1a_extend(h, &(s.len() as u64).to_le_bytes());
            h = fnv1a_extend(h, s.as_bytes());
        }
    }
    h
}

fn shape_u64(shape: &[usize]) -> Vec<u64> {
    shape.iter().map(|&d| d as u64).collect()
}

/// One file's tensors, sorted by name, ready to write.
struct Staged<'a> {
    name: String,
    shape: Vec<u64>,
    values: &'a [f32],
}

fn write_file(
    path: &Path,
    mut tensors: Vec<Staged<'_>>,
    metadata: &mut Vec<(String, String)>,
) -> Result<(String, String), IoError> {
    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    let hash = format!(
        "{:016x}",
        integrity_hash(
            tensors.iter().map(|t| t.values),
            metadata.iter().map(|(k, v)| (k.as_str(), v.as_str()))
        )
    );
    metadata.push((KEY_PAYLOAD.to_string(), hash.clone()));
    let meta: Vec<(&str, &str)> = metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let specs: Vec<TensorSpec<'_>> = tensors
        .iter()
        .map(|t| TensorSpec {
            name: &t.name,
            dtype: StDtype::F32,
            shape: &t.shape,
        })
        .collect();
    let what = path.display();
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| IoError::new(format!("{what}: {e}")))?;
    let buffered = BufWriter::with_capacity(WRITE_BUF_BYTES, HashingWriter::new(file));
    let mut writer = SafeTensorsWriter::new(buffered, &specs, &meta)
        .map_err(|e| IoError::new(format!("{what}: {}", e.detail())))?;
    let mut le = Vec::with_capacity(WRITE_PIECE * 4);
    for t in &tensors {
        for piece in t.values.chunks(WRITE_PIECE) {
            le.clear();
            for x in piece {
                le.extend_from_slice(&x.to_le_bytes());
            }
            writer
                .write(&t.name, &le)
                .map_err(|e| IoError::new(format!("{what}: {}", e.detail())))?;
        }
    }
    let buffered = writer
        .finish()
        .map_err(|e| IoError::new(format!("{what}: {}", e.detail())))?;
    let hashing = buffered
        .into_inner()
        .map_err(|e| IoError::new(format!("{what}: {}", e.error())))?;
    Ok((hash, hashing.finish_hex()))
}

/// Write `ckpt` to the directory `dir`, replacing an earlier adapter
/// checkpoint (or an empty directory, or nothing) whole. Every refusal in
/// the module docs happens before the directory is touched except a
/// filesystem failure, which leaves the old directory in place.
pub fn write_adapter_checkpoint(dir: &Path, ckpt: &AdapterCheckpoint) -> Result<(), AdapterError> {
    write_adapter_checkpoint_with_digests(dir, ckpt).map(drop)
}

/// [`write_adapter_checkpoint`], also returning `(path, sha256_hex)` for each
/// written safetensors file computed during the single write pass.
pub fn write_adapter_checkpoint_with_digests(
    dir: &Path,
    ckpt: &AdapterCheckpoint,
) -> Result<Vec<(PathBuf, String)>, AdapterError> {
    if ckpt.lora.dropout() != 0.0 {
        return Err(AdapterError::Dropout(ckpt.lora.dropout()));
    }
    check_base(&ckpt.base)?;
    if ckpt.data.rng_state.is_empty() || ckpt.data.rng_state.len() > MAX_RNG_BYTES {
        return Err(invalid_field(
            "rng_state",
            format!(
                "{} bytes, must be 1..={MAX_RNG_BYTES}",
                ckpt.data.rng_state.len()
            ),
        ));
    }
    let digest = &ckpt.data.consumed_digest;
    if digest.is_empty()
        || digest.len() > MAX_FIELD_BYTES
        || !digest.len().is_multiple_of(2)
        || !is_lower_hex(digest)
    {
        return Err(invalid_field(
            "consumed_digest",
            "must be non-empty lowercase hex of even length",
        ));
    }
    if ckpt.entries.is_empty() {
        return Err(invalid_field("entries", "a checkpoint with no entries"));
    }
    let mut seen = std::collections::BTreeSet::new();
    for e in &ckpt.entries {
        check_entry(e)?;
        if !seen.insert(e.name.as_str()) {
            return Err(AdapterError::InvalidEntry {
                name: e.name.clone(),
                detail: "duplicate name".to_string(),
            });
        }
    }

    let step = ckpt.step.to_string();
    let common = |extra: &[(&str, String)]| -> Vec<(String, String)> {
        let mut m = vec![
            (KEY_LAYOUT.to_string(), ADAPTER_LAYOUT_VERSION.to_string()),
            (KEY_STEP.to_string(), step.clone()),
        ];
        m.extend(extra.iter().map(|(k, v)| (k.to_string(), v.clone())));
        m
    };
    let mut adapter_meta = vec![
        (KEY_RNG, hex(&ckpt.data.rng_state)),
        (KEY_DIGEST, ckpt.data.consumed_digest.clone()),
        (KEY_BASE, ckpt.base.sha256.clone()),
        (KEY_BASE_FILE, ckpt.base.file_name.clone()),
        (KEY_RANK, ckpt.lora.rank().to_string()),
        (KEY_ALPHA, ckpt.lora.alpha().to_string()),
    ];
    if !ckpt.base.shards.is_empty() {
        adapter_meta.push((KEY_BASE_SHARDS, encode_shards(&ckpt.base.shards)));
    }
    if let Some(q) = &ckpt.base.quantizer {
        adapter_meta.push((KEY_QUANT_FORMAT, q.format.clone()));
        adapter_meta.push((KEY_QUANT_GROUP, q.group_size.clone()));
        adapter_meta.push((KEY_QUANT_MLX, q.mlx_version.clone()));
        // Only a resident base adds keys; a fake-quant record writes the three above and
        // nothing else, byte for byte what the layout always wrote.
        if let (QuantStorage::ResidentPacked, Some(bits)) = (q.storage, q.bits) {
            adapter_meta.push((KEY_QUANT_STORAGE, QuantStorage::RESIDENT_PACKED.to_string()));
            adapter_meta.push((KEY_QUANT_BITS, bits.to_string()));
        }
    }
    let mut adapter_meta = common(&adapter_meta);
    let mut moment_meta = common(&[]);

    let adapters: Vec<Staged<'_>> = ckpt
        .entries
        .iter()
        .map(|e| Staged {
            name: e.name.clone(),
            shape: shape_u64(&e.shape),
            values: &e.values,
        })
        .collect();
    let mut moments: Vec<Staged<'_>> = Vec::with_capacity(ckpt.entries.len() * 2);
    for e in &ckpt.entries {
        moments.push(Staged {
            name: format!("{M_PREFIX}{}", e.name),
            shape: shape_u64(&e.shape),
            values: &e.moment1,
        });
        moments.push(Staged {
            name: format!("{V_PREFIX}{}", e.name),
            shape: shape_u64(&e.shape),
            values: &e.moment2,
        });
    }

    let refused: RefCell<Option<String>> = RefCell::new(None);
    let digests: RefCell<Option<(String, String)>> = RefCell::new(None);
    let swapped = replace_dir_with_if(
        dir,
        |existing| {
            check_target_dir(existing, &[ADAPTERS_FILE, MOMENTS_FILE], ADAPTERS_FILE).map_err(|d| {
                *refused.borrow_mut() = Some(d.clone());
                IoError::new(d)
            })
        },
        |stage| {
            let (pair, adapters_sha) =
                write_file(&stage.join(ADAPTERS_FILE), adapters, &mut adapter_meta)?;
            moment_meta.push((KEY_PAIR.to_string(), pair));
            let (_, moments_sha) =
                write_file(&stage.join(MOMENTS_FILE), moments, &mut moment_meta)?;
            *digests.borrow_mut() = Some((adapters_sha, moments_sha));
            Ok(())
        },
    );
    match (swapped, refused.into_inner()) {
        (Ok(()), _) => {
            let (adapters_sha, moments_sha) =
                digests
                    .into_inner()
                    .ok_or_else(|| AdapterError::Unreadable {
                        file: dir.display().to_string(),
                        detail: "adapter checkpoint completed without computing digests"
                            .to_string(),
                    })?;
            Ok(vec![
                (dir.join(ADAPTERS_FILE), adapters_sha),
                (dir.join(MOMENTS_FILE), moments_sha),
            ])
        }
        (Err(_), Some(detail)) => Err(AdapterError::TargetRefused(detail)),
        (Err(e), None) => Err(AdapterError::Unreadable {
            file: dir.display().to_string(),
            detail: e.detail().to_string(),
        }),
    }
}

/// An opened file with its metadata reader.
struct Opened {
    file: &'static str,
    st: SafeTensors<'static>,
}

impl Opened {
    fn open(dir: &Path, file: &'static str) -> Result<Self, AdapterError> {
        let st = SafeTensors::open(&dir.join(file)).map_err(|e| AdapterError::Unreadable {
            file: file.to_string(),
            detail: e.detail().to_string(),
        })?;
        Ok(Self { file, st })
    }

    fn corrupt(&self, detail: impl Into<String>) -> AdapterError {
        AdapterError::Corrupt {
            file: self.file.to_string(),
            detail: detail.into(),
        }
    }

    fn meta(&self, key: &str) -> Result<&str, AdapterError> {
        self.st
            .metadata()
            .get(key)
            .map(String::as_str)
            .ok_or_else(|| self.corrupt(format!("metadata key {key} is missing")))
    }

    fn optional(&self, key: &str) -> Option<&str> {
        self.st.metadata().get(key).map(String::as_str)
    }

    /// Layout version (checked first) and step.
    fn version_and_step(&self) -> Result<u64, AdapterError> {
        let found = self.meta(KEY_LAYOUT)?;
        if found != ADAPTER_LAYOUT_VERSION.to_string() {
            return Err(AdapterError::UnknownVersion {
                found: found.to_string(),
                supported: ADAPTER_LAYOUT_VERSION,
            });
        }
        self.canonical_u64(KEY_STEP)
    }

    /// `key` as a decimal u64 in the one spelling the writer produces: no
    /// sign, no leading zeros, no whitespace.
    fn canonical_u64(&self, key: &str) -> Result<u64, AdapterError> {
        let text = self.meta(key)?;
        let n = text
            .parse::<u64>()
            .map_err(|e| self.corrupt(format!("{key}: {e}")))?;
        if n.to_string() != text {
            return Err(self.corrupt(format!("{key}: {text:?} is not canonical decimal")));
        }
        Ok(n)
    }

    /// Every tensor in name order, validated against `want` (name, shape),
    /// finite, with the payload hash checked. Returns values in `want` order.
    fn read_all(&self, want: &[(String, Vec<usize>)]) -> Result<Vec<Vec<f32>>, AdapterError> {
        let wanted: std::collections::BTreeMap<&str, &[usize]> = want
            .iter()
            .map(|(n, s)| (n.as_str(), s.as_slice()))
            .collect();
        for (name, _) in want {
            if self.st.info(name).is_err() {
                return Err(AdapterError::MissingEntry(name.clone()));
            }
        }
        for name in self.st.names() {
            if !wanted.contains_key(name) {
                return Err(AdapterError::ExtraEntry(name.to_string()));
            }
        }
        for (name, shape) in want {
            let info = self
                .st
                .info(name)
                .map_err(|_| AdapterError::MissingEntry(name.clone()))?;
            if info.dtype != StDtype::F32 {
                return Err(AdapterError::LayoutMismatch {
                    name: name.clone(),
                    detail: format!("dtype {:?}, expected F32", info.dtype),
                });
            }
            if info.shape != shape_u64(shape) {
                return Err(AdapterError::LayoutMismatch {
                    name: name.clone(),
                    detail: format!("shape {:?}, expected {shape:?}", info.shape),
                });
            }
        }
        let mut by_name = std::collections::BTreeMap::new();
        for name in self.st.names() {
            let (_, values) = self
                .st
                .read_f32(name)
                .map_err(|e| self.corrupt(format!("{name}: {}", e.detail())))?;
            if let Some(i) = values.iter().position(|x| !x.is_finite()) {
                return Err(self.corrupt(format!("{name}[{i}] is {}", values[i])));
            }
            by_name.insert(name.to_string(), values);
        }
        let hash = integrity_hash(
            by_name.values().map(|v| v.as_slice()),
            self.st
                .metadata()
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_str())),
        );
        let recorded = self.meta(KEY_PAYLOAD)?;
        let actual = format!("{hash:016x}");
        if recorded != actual {
            return Err(self.corrupt(format!(
                "payload hash {actual} differs from the recorded {recorded}"
            )));
        }
        want.iter()
            .map(|(n, _)| {
                by_name
                    .remove(n)
                    .ok_or_else(|| AdapterError::MissingEntry(n.clone()))
            })
            .collect()
    }
}

/// Read the checkpoint in `dir` for a resume under `expected`. Every check
/// in the module docs runs before a value is returned; the result holds the
/// entries in `expected.entries` order.
pub fn read_adapter_checkpoint(
    dir: &Path,
    expected: &Expected,
) -> Result<AdapterCheckpoint, AdapterError> {
    check_base(&expected.base)?;
    recover_replaced_dir(dir).map_err(|e| AdapterError::Unreadable {
        file: dir.display().to_string(),
        detail: e.detail().to_string(),
    })?;
    let adapters = Opened::open(dir, ADAPTERS_FILE)?;
    let step = adapters.version_and_step()?;
    // The version of both files is judged before anything else is
    // interpreted (the document's order).
    let moments = Opened::open(dir, MOMENTS_FILE)?;
    let moment_step = moments.version_and_step()?;

    let sha256 = adapters.meta(KEY_BASE)?.to_string();
    let base_file = adapters.meta(KEY_BASE_FILE)?.to_string();
    let base_shards = match adapters.optional(KEY_BASE_SHARDS) {
        None => Vec::new(),
        Some(text) => decode_shards(text).map_err(|d| adapters.corrupt(d))?,
    };
    let (storage, bits) = match (
        adapters.optional(KEY_QUANT_STORAGE),
        adapters.optional(KEY_QUANT_BITS),
    ) {
        // Absent is a fake-quant base: every checkpoint written before the keys existed.
        (None, None) => (QuantStorage::FakeQuantBf16, None),
        (Some(QuantStorage::RESIDENT_PACKED), Some(bits)) => {
            let bits = bits
                .parse::<u32>()
                .ok()
                .filter(|b| matches!(*b, 4 | 8) && b.to_string() == bits)
                .ok_or_else(|| adapters.corrupt(format!("{KEY_QUANT_BITS} is not 4 or 8")))?;
            (QuantStorage::ResidentPacked, Some(bits))
        }
        (Some(other), Some(_)) => {
            return Err(adapters.corrupt(format!(
                "{KEY_QUANT_STORAGE} is {other:?}, not {:?}",
                QuantStorage::RESIDENT_PACKED
            )))
        }
        _ => {
            return Err(adapters.corrupt(format!(
                "{KEY_QUANT_STORAGE} and {KEY_QUANT_BITS} are partly present"
            )))
        }
    };
    let quantizer = match (
        adapters.optional(KEY_QUANT_FORMAT),
        adapters.optional(KEY_QUANT_GROUP),
        adapters.optional(KEY_QUANT_MLX),
    ) {
        (None, None, None) => {
            if storage == QuantStorage::ResidentPacked {
                return Err(adapters.corrupt("a resident storage key without a quantizer record"));
            }
            None
        }
        (Some(format), Some(group_size), Some(mlx_version)) => Some(QuantizerRecord {
            format: format.to_string(),
            group_size: group_size.to_string(),
            mlx_version: mlx_version.to_string(),
            storage,
            bits,
        }),
        _ => return Err(adapters.corrupt("the quantizer record is partly present")),
    };
    // Resident against not resident is refused as that, before the sha256: the two bases are
    // different files, so the hash would refuse a mixed resume on the file difference alone.
    let held = |q: &Option<QuantizerRecord>| q.as_ref().map(|r| r.storage);
    match (held(&expected.base.quantizer), held(&quantizer)) {
        (
            Some(QuantStorage::ResidentPacked),
            found @ (None | Some(QuantStorage::FakeQuantBf16)),
        ) => return Err(AdapterError::FakeQuantOnResidentBase { found }),
        (
            held_here @ (None | Some(QuantStorage::FakeQuantBf16)),
            Some(QuantStorage::ResidentPacked),
        ) => {
            return Err(AdapterError::ResidentOnFakeQuantBase {
                expected: held_here,
            })
        }
        _ => {}
    }
    if sha256 != expected.base.sha256 {
        return Err(AdapterError::BaseMismatch {
            expected: expected.base.sha256.clone(),
            found: sha256,
        });
    }
    if base_file != expected.base.file_name {
        return Err(AdapterError::BaseFileMismatch {
            expected: expected.base.file_name.clone(),
            found: base_file,
        });
    }
    if base_shards != expected.base.shards {
        if base_shards.len() != expected.base.shards.len()
            || base_shards
                .iter()
                .zip(&expected.base.shards)
                .any(|(a, b)| a.file_name != b.file_name)
        {
            return Err(AdapterError::BaseFileMismatch {
                expected: expected
                    .base
                    .shards
                    .iter()
                    .map(|s| s.file_name.as_str())
                    .collect::<Vec<_>>()
                    .join(","),
                found: base_shards
                    .iter()
                    .map(|s| s.file_name.as_str())
                    .collect::<Vec<_>>()
                    .join(","),
            });
        }
        for (found_s, exp_s) in base_shards.iter().zip(&expected.base.shards) {
            if found_s.sha256 != exp_s.sha256 {
                return Err(AdapterError::BaseMismatch {
                    expected: exp_s.sha256.clone(),
                    found: found_s.sha256.clone(),
                });
            }
        }
    }
    if quantizer != expected.base.quantizer {
        return Err(AdapterError::QuantizerMismatch {
            expected: expected.base.quantizer.clone().map(Box::new),
            found: quantizer.map(Box::new),
        });
    }
    let rank = usize::try_from(adapters.canonical_u64(KEY_RANK)?)
        .map_err(|e| adapters.corrupt(format!("{KEY_RANK}: {e}")))?;
    let alpha = adapters
        .meta(KEY_ALPHA)?
        .parse::<f32>()
        .map_err(|e| adapters.corrupt(format!("{KEY_ALPHA}: {e}")))?;
    if rank != expected.lora.rank() || alpha.to_bits() != expected.lora.alpha().to_bits() {
        return Err(AdapterError::LoraMismatch {
            detail: format!(
                "rank {rank} alpha {alpha}, the run's are rank {} alpha {}",
                expected.lora.rank(),
                expected.lora.alpha()
            ),
        });
    }
    let lora = LoraConfig::new(rank, alpha, 0.0)
        .map_err(|e| adapters.corrupt(format!("lora config: {e}")))?;
    let rng_hex = adapters.meta(KEY_RNG)?;
    let rng_state = unhex(rng_hex)
        .filter(|b| !b.is_empty() && b.len() <= MAX_RNG_BYTES)
        .ok_or_else(|| adapters.corrupt(format!("{KEY_RNG} is not lowercase hex")))?;
    let consumed_digest = adapters.meta(KEY_DIGEST)?.to_string();
    if consumed_digest.is_empty()
        || consumed_digest.len() > MAX_FIELD_BYTES
        || consumed_digest.len() % 2 != 0
        || !is_lower_hex(&consumed_digest)
    {
        return Err(adapters.corrupt(format!("{KEY_DIGEST} is not lowercase hex")));
    }

    if moment_step != step {
        return Err(AdapterError::StepMismatch {
            adapters: step,
            moments: moment_step,
        });
    }

    if expected.entries.is_empty() {
        return Err(invalid_field("entries", "a resume that expects no entries"));
    }
    let mut seen = std::collections::BTreeSet::new();
    for e in &expected.entries {
        if !seen.insert(e.name.as_str()) {
            return Err(AdapterError::InvalidEntry {
                name: e.name.clone(),
                detail: "duplicate expected name".to_string(),
            });
        }
        if !is_known_entry_name(&e.name) {
            return Err(AdapterError::UnknownEntryName(e.name.clone()));
        }
        numel(&e.name, &e.shape)?;
    }
    let want: Vec<(String, Vec<usize>)> = expected
        .entries
        .iter()
        .map(|e| (e.name.clone(), e.shape.clone()))
        .collect();
    let want_moments: Vec<(String, Vec<usize>)> = want
        .iter()
        .flat_map(|(n, s)| {
            [
                (format!("{M_PREFIX}{n}"), s.clone()),
                (format!("{V_PREFIX}{n}"), s.clone()),
            ]
        })
        .collect();
    let values = adapters.read_all(&want)?;
    let mut moment_values = moments.read_all(&want_moments)?.into_iter();
    // Both files verified against their own hash; now that they belong to
    // each other: the moments name the adapters file they were written with.
    let (adapters_hash, paired_with) = (adapters.meta(KEY_PAYLOAD)?, moments.meta(KEY_PAIR)?);
    if adapters_hash != paired_with {
        return Err(AdapterError::PairMismatch {
            adapters: adapters_hash.to_string(),
            moments_pair: paired_with.to_string(),
        });
    }
    let mut entries = Vec::with_capacity(want.len());
    for ((name, shape), values) in want.into_iter().zip(values) {
        let (Some(moment1), Some(moment2)) = (moment_values.next(), moment_values.next()) else {
            return Err(AdapterError::MissingEntry(format!("{M_PREFIX}{name}")));
        };
        if let Some(i) = moment2.iter().position(|x| *x < 0.0) {
            return Err(moments.corrupt(format!("{V_PREFIX}{name}[{i}] is negative")));
        }
        entries.push(AdapterEntry {
            name,
            shape,
            values,
            moment1,
            moment2,
        });
    }
    Ok(AdapterCheckpoint {
        lora,
        step,
        data: DataState {
            rng_state,
            consumed_digest,
        },
        base: expected.base.clone(),
        entries,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_round_trips_and_refuses_the_rest() {
        let bytes = [0u8, 1, 0x7f, 0x80, 0xff];
        assert_eq!(hex(&bytes), "00017f80ff");
        assert_eq!(unhex("00017f80ff").as_deref(), Some(&bytes[..]));
        assert_eq!(unhex("0"), None);
        assert_eq!(unhex("0G"), None);
        assert_eq!(unhex("0A"), None);
        assert_eq!(unhex(""), Some(Vec::new()));
    }

    #[test]
    fn names_follow_peft() {
        assert_eq!(
            lora_a_name("model.layers.0.self_attn.q_proj"),
            "model.layers.0.self_attn.q_proj.lora_A.weight"
        );
        assert_eq!(lora_b_name("m"), "m.lora_B.weight");
    }

    #[test]
    fn sharded_base_identity_round_trips_and_refuses_tampered_shard() {
        use ojas_io::{encode_f32_as, write_safetensors, StDtype, TensorOut, TensorSource};
        use std::sync::atomic::{AtomicU64, Ordering};

        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ojas-adapter-sharded-test-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let shard1 = "model-00001-of-00002.safetensors";
        let shard2 = "model-00002-of-00002.safetensors";
        let d1 = encode_f32_as(StDtype::F32, &[1.0, 2.0, 3.0, 4.0]).unwrap();
        let d2 = encode_f32_as(StDtype::F32, &[5.0, 6.0, 7.0, 8.0]).unwrap();
        write_safetensors(
            &dir.join(shard1),
            &[TensorOut {
                name: "w1",
                dtype: StDtype::F32,
                shape: &[2, 2],
                data: &d1,
            }],
            &[],
        )
        .unwrap();
        write_safetensors(
            &dir.join(shard2),
            &[TensorOut {
                name: "w2",
                dtype: StDtype::F32,
                shape: &[2, 2],
                data: &d2,
            }],
            &[],
        )
        .unwrap();
        let index_path = dir.join("model.safetensors.index.json");
        std::fs::write(
            &index_path,
            format!(
                "{{\"metadata\":{{}},\"weight_map\":{{\"w1\":\"{shard1}\",\"w2\":\"{shard2}\"}}}}"
            ),
        )
        .unwrap();

        let base_id = BaseIdentity::from_path(&index_path, None).unwrap();
        assert_eq!(base_id.file_name, "model.safetensors.index.json");
        assert_eq!(base_id.shards.len(), 2);
        assert_eq!(base_id.shards[0].file_name, shard1);
        assert_eq!(base_id.shards[1].file_name, shard2);

        // verify_base_checkpoint opens all shards cleanly.
        let view = verify_base_checkpoint(&index_path, &base_id).unwrap();
        assert_eq!(view.shard_count(), 2);
        assert_eq!(view.read_f32("w1").unwrap().1, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(view.read_f32("w2").unwrap().1, vec![5.0, 6.0, 7.0, 8.0]);

        // Adapter checkpoint round-trips with sharded BaseIdentity.
        let ckpt_dir = dir.join("ckpt");
        let ckpt = AdapterCheckpoint {
            lora: LoraConfig::new(2, 4.0, 0.0).unwrap(),
            step: 3,
            data: DataState {
                rng_state: vec![1, 2, 3, 4],
                consumed_digest: "aa".repeat(16),
            },
            base: base_id.clone(),
            entries: vec![
                AdapterEntry {
                    name: lora_a_name("m"),
                    shape: vec![2, 2],
                    values: vec![0.1, 0.2, 0.3, 0.4],
                    moment1: vec![0.0; 4],
                    moment2: vec![0.0; 4],
                },
                AdapterEntry {
                    name: lora_b_name("m"),
                    shape: vec![2, 2],
                    values: vec![0.0; 4],
                    moment1: vec![0.0; 4],
                    moment2: vec![0.0; 4],
                },
            ],
        };
        write_adapter_checkpoint(&ckpt_dir, &ckpt).unwrap();

        let expected = Expected {
            base: base_id.clone(),
            lora: ckpt.lora,
            entries: ckpt
                .entries
                .iter()
                .map(|e| ExpectedEntry {
                    name: e.name.clone(),
                    shape: e.shape.clone(),
                })
                .collect(),
        };
        let back = read_adapter_checkpoint(&ckpt_dir, &expected).unwrap();
        assert_eq!(back.base, base_id);

        // Index without shard manifest is still refused as ShardedBase.
        let no_manifest = base_id.clone().with_shards(Vec::new());
        assert!(matches!(
            verify_base_checkpoint(&index_path, &no_manifest),
            Err(AdapterError::ShardedBase { .. })
        ));

        // Tampering with shard 2 causes BaseMismatch.
        let d2_bad = encode_f32_as(StDtype::F32, &[9.0, 6.0, 7.0, 8.0]).unwrap();
        write_safetensors(
            &dir.join(shard2),
            &[TensorOut {
                name: "w2",
                dtype: StDtype::F32,
                shape: &[2, 2],
                data: &d2_bad,
            }],
            &[],
        )
        .unwrap();
        assert!(matches!(
            verify_base_checkpoint(&index_path, &base_id),
            Err(AdapterError::BaseMismatch { .. })
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn dummy_sharded_expected() -> BaseIdentity {
        BaseIdentity {
            file_name: INDEX_FILE_NAME.to_string(),
            sha256: "00".repeat(32),
            shards: vec![ShardDigest {
                file_name: "model-00001-of-00001.safetensors".to_string(),
                sha256: "11".repeat(32),
            }],
            quantizer: None,
        }
    }

    #[test]
    fn sharded_index_oversized_is_refused() {
        use std::sync::atomic::{AtomicU64, Ordering};

        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ojas-adapter-oversized-index-test-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let index_path = dir.join(INDEX_FILE_NAME);
        let f = std::fs::File::create(&index_path).unwrap();
        f.set_len(MAX_BASE_INDEX_BYTES + 1).unwrap();
        drop(f);

        let expected = dummy_sharded_expected();
        let err = verify_base_checkpoint(&index_path, &expected).unwrap_err();
        assert!(
            matches!(&err, AdapterError::Unreadable { detail, .. } if detail.contains("cap")),
            "expected Unreadable cap refusal from verify_base_checkpoint, got {err:?}"
        );

        let err = BaseIdentity::from_path(&index_path, None).unwrap_err();
        assert!(
            matches!(&err, AdapterError::Unreadable { detail, .. } if detail.contains("cap")),
            "expected Unreadable cap refusal from BaseIdentity::from_path, got {err:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn sharded_index_fifo_refuses_without_blocking() {
        use std::sync::atomic::{AtomicU64, Ordering};

        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ojas-adapter-fifo-index-test-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let index_fifo = dir.join(INDEX_FILE_NAME);
        let made = std::process::Command::new("/usr/bin/mkfifo")
            .arg(&index_fifo)
            .status()
            .unwrap();
        assert!(made.success());

        let expected = dummy_sharded_expected();
        let (tx, rx) = std::sync::mpsc::channel();
        let fifo = index_fifo.clone();
        std::thread::spawn(move || {
            let _ = tx.send(verify_base_checkpoint(&fifo, &expected));
        });
        let got = rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("FIFO index blocked verify_base_checkpoint");
        let err = got.unwrap_err();
        assert!(
            matches!(&err, AdapterError::Unreadable { detail, .. } if detail.contains("not a regular file")),
            "expected Unreadable non-regular-file refusal from verify_base_checkpoint, got {err:?}"
        );

        let (tx, rx) = std::sync::mpsc::channel();
        let fifo = index_fifo.clone();
        std::thread::spawn(move || {
            let _ = tx.send(BaseIdentity::from_path(&fifo, None));
        });
        let got = rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("FIFO index blocked BaseIdentity::from_path");
        let err = got.unwrap_err();
        assert!(
            matches!(&err, AdapterError::Unreadable { detail, .. } if detail.contains("not a regular file")),
            "expected Unreadable non-regular-file refusal from BaseIdentity::from_path, got {err:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sharded_index_traversal_and_absolute_shard_names_are_refused_pre_open() {
        use std::sync::atomic::{AtomicU64, Ordering};

        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "ojas-adapter-shard-traversal-test-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let ckpt_dir = root.join("ckpt");
        std::fs::create_dir_all(&ckpt_dir).unwrap();

        let outside = root.join("outside_canary.safetensors");
        std::fs::write(&outside, b"outside canary bytes").unwrap();

        // Both existing and missing outside files must fail with the same pre-open validation error.
        let rel_existing = ckpt_dir.join("rel_existing.index.json");
        std::fs::write(
            &rel_existing,
            r#"{"weight_map":{"w":"../outside_canary.safetensors"}}"#,
        )
        .unwrap();
        let rel_missing = ckpt_dir.join("rel_missing.index.json");
        std::fs::write(
            &rel_missing,
            r#"{"weight_map":{"w":"../missing_canary.safetensors"}}"#,
        )
        .unwrap();

        let res_existing = BaseIdentity::from_path(&rel_existing, None);
        let res_missing = BaseIdentity::from_path(&rel_missing, None);
        assert!(res_existing.is_err() && res_missing.is_err());
        assert_eq!(
            std::mem::discriminant(res_existing.as_ref().unwrap_err()),
            std::mem::discriminant(res_missing.as_ref().unwrap_err()),
        );
        assert!(
            matches!(
                res_existing.as_ref().unwrap_err(),
                AdapterError::Unreadable { detail, .. } if detail.contains("not a bare file name")
            ),
            "unexpected error for existing outside shard: {:?}",
            res_existing.unwrap_err()
        );

        let abs_existing = outside.to_str().unwrap().replace('\\', "\\\\");
        let cases = [
            format!(r#"{{"weight_map":{{"w":"{abs_existing}"}}}}"#),
            r#"{"weight_map":{"w":"/tmp/abs_canary.safetensors"}}"#.to_string(),
            r#"{"weight_map":{"w":"sub/file.safetensors"}}"#.to_string(),
            r#"{"weight_map":{"w":"sub\\file.safetensors"}}"#.to_string(),
            r#"{"weight_map":{"w":"shard\u0000.safetensors"}}"#.to_string(),
            r#"{"weight_map":{"w":"."}}"#.to_string(),
            r#"{"weight_map":{"w":".."}}"#.to_string(),
            r#"{"weight_map":{"w":""}}"#.to_string(),
        ];
        for (i, json) in cases.iter().enumerate() {
            let idx = ckpt_dir.join(format!("bad_{i}.index.json"));
            std::fs::write(&idx, json).unwrap();
            let err = BaseIdentity::from_path(&idx, None).unwrap_err();
            assert!(
                matches!(&err, AdapterError::Unreadable { detail, .. } if detail.contains("not a bare file name")),
                "expected pre-open bare-name refusal for {json}, got {err:?}"
            );
        }

        let _ = std::fs::remove_dir_all(&root);
    }
}
