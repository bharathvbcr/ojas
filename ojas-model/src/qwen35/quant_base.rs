//! Pack and twin: the one owner of a quantised base's files.
//!
//! [`make_quant_base`] reads a single-file bf16 Qwen3.5 base and writes, in one pass over its
//! tensors and in the source file's order:
//!
//! - `packed/model.safetensors`: every wrapped linear (the ten adapted kinds,
//!   `{prefix}layers.<i>.<kind>.weight`) as mlx_lm's quantised linear, `<p>.weight` U32
//!   `[out, in*bits/32]`, then `<p>.scales` and `<p>.biases` BF16 `[out, in/64]`, at the position
//!   of the original; every other tensor a byte copy (the table, `in_proj_a`/`in_proj_b`, norms,
//!   and any vision or mtp tensor);
//! - `packed/config.json`: the source config plus `"quantization": {"group_size": 64, "bits": B}`;
//! - `twin/model.safetensors`: the same names, dtypes and shapes as the source, each wrapped weight
//!   replaced by `dequantize_affine_bf16(quantize_affine(W))`, everything else a byte copy, so its
//!   dtype map is the source's and only its sha separates it from the real base;
//! - `twin/config.json`: a byte copy of the source config;
//! - `quant-base.json`: the [`QuantBaseManifest`] (schema `ojas-quant-base.v1`).
//!
//! Every output is a pure function of the source bytes, the spec and
//! [`ojas_core::AFFINE_QUANTISER_ID`]: tensors in source order, a fixed header layout, no
//! timestamp, no path (file names only, in the manifest), one thread. The directory is written to
//! a stage and swapped in whole ([`ojas_io::replace_dir_with_if`]).
//!
//! [`verify_quant_base`] re-derives the packed and twin bytes from the source into hash sinks (no
//! disk), and fails closed on the first difference from the manifest or the files on disk.
//! [`content_digest`] is the header-order-independent digest of a safetensors file (its
//! definition is on the function).
//!
//! Host memory is bounded by the largest wrapped weight (read, quantised and dequantised once) and
//! a fixed copy chunk: the dense tensors, the table included, stream through
//! [`SafeTensors::read_into`] in [`COPY_CHUNK`] pieces into [`SafeTensorsWriter`].

use std::fmt;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use ojas_core::{
    bf16_to_f32, dequantize_affine_bf16, quantize_affine, AffineSpec, Budget, OjasError, Tensor,
    AFFINE_GROUP_SIZE, AFFINE_ORACLE_MLX_VERSION, AFFINE_QUANTISER_ID,
};
use ojas_io::sha256::{file_sha256_hex, open_sha256_hex, sha256_hex, to_hex, Sha256};
use ojas_io::{
    parse_json, quote, replace_dir_with_if, IoError, JsonValue, SafeTensors, SafeTensorsWriter,
    StDtype, TensorSpec, INDEX_FILE_NAME,
};

use super::params::LORA_KINDS;

/// The manifest's schema tag.
pub const QUANT_BASE_SCHEMA: &str = "ojas-quant-base.v1";
/// The manifest's file name in the output directory.
pub const QUANT_BASE_MANIFEST: &str = "quant-base.json";
/// The packed base's directory in the output directory.
pub const PACKED_DIR: &str = "packed";
/// The twin's directory in the output directory.
pub const TWIN_DIR: &str = "twin";
/// The model file's name in `packed/` and `twin/`.
pub const MODEL_FILE: &str = "model.safetensors";
/// The config's name in `packed/`, `twin/` and beside the source.
pub const CONFIG_FILE: &str = "config.json";
/// What the manifest's `semantics` names: mlx's GPU kernels (subnormal flush, one rounding).
pub const QUANT_BASE_SEMANTICS: &str = "mlx-gpu";
/// What the manifest's `format` names.
pub const QUANT_BASE_FORMAT: &str = "mlx-affine";
/// Bytes of a dense tensor copied (or hashed) per read: bounds the host memory of a copy.
pub const COPY_CHUNK: usize = 64 << 20;
/// Largest config.json read.
const CONFIG_MAX_BYTES: u64 = 4 << 20;
/// Largest manifest read.
const MANIFEST_MAX_BYTES: u64 = 64 << 20;

/// What [`make_quant_base`] packs.
#[derive(Clone, Copy, Debug)]
pub struct PackRequest<'a> {
    /// The single-file bf16 base.
    pub source: &'a Path,
    /// Its expected sha256, lowercase hex; a file that differs is refused.
    pub source_sha256: &'a str,
    /// Its config.json.
    pub source_config: &'a Path,
    /// `AffineSpec::q8()` or `AffineSpec::q4()` (group 64 only).
    pub spec: AffineSpec,
    /// The tower's Hugging Face prefix (`"model."`, `"model.language_model."`).
    pub prefix: &'a str,
    /// The output directory: must not exist, or be empty.
    pub out_dir: &'a Path,
}

/// The source of a quantised base, as the manifest records it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceRecord {
    /// File name (`file_name`).
    pub file_name: String,
    /// Sha256 (`sha256`).
    pub sha256: String,
    /// Config sha256 (`config_sha256`).
    pub config_sha256: String,
}

/// The packed file, as the manifest records it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedRecord {
    /// File name (`file_name`).
    pub file_name: String,
    /// Sha256 (`sha256`).
    pub sha256: String,
    /// Content digest (`content_digest`).
    pub content_digest: String,
    /// Config sha256 (`config_sha256`).
    pub config_sha256: String,
}

/// The twin file, as the manifest records it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TwinRecord {
    /// File name (`file_name`).
    pub file_name: String,
    /// Sha256 (`sha256`).
    pub sha256: String,
    /// Content digest (`content_digest`).
    pub content_digest: String,
}

/// `quant-base.json`, schema [`QUANT_BASE_SCHEMA`]. `schema`, `semantics` and `format` are
/// constants of the schema: checked on parse, not stored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantBaseManifest {
    /// Quantiser id (`quantiser_id`).
    pub quantiser_id: String,
    /// Oracle mlx version (`oracle_mlx_version`).
    pub oracle_mlx_version: String,
    /// Bits (`bits`).
    pub bits: u32,
    /// Group size (`group_size`).
    pub group_size: usize,
    /// Source (`source`).
    pub source: SourceRecord,
    /// Packed (`packed`).
    pub packed: PackedRecord,
    /// Twin (`twin`).
    pub twin: TwinRecord,
    /// The quantised tensors' Hugging Face names, sorted.
    pub wrapped: Vec<String>,
    /// How many tensors were byte-copied into each file.
    pub dense_copied: u64,
}

/// Why a quantised base was not made, or did not verify.
#[derive(Debug)]
#[non_exhaustive]
pub enum QuantBaseError {
    /// The source file's sha256 is not the expected one.
    SourceSha {
        /// File (`file`).
        file: String,
        /// Expected (`expected`).
        expected: String,
        /// Found (`found`).
        found: String,
    },
    /// The source is an index or one shard of several; only a single-file base is packed.
    ShardedSource {
        /// File (`file`).
        file: String,
    },
    /// The source is already quantised: its config has a quantization block, or it stores a
    /// `.scales` / `.biases` tensor, or a wrapped weight is `U32`.
    AlreadyQuantised {
        /// Detail (`detail`).
        detail: String,
    },
    /// No tensor is a wrapped linear under the prefix: a wrong prefix would otherwise make a pure
    /// copy.
    NoWrapped {
        /// Prefix (`prefix`).
        prefix: String,
    },
    /// A wrapped weight that is not BF16, or not `[out, in]` with `in % 64 == 0`.
    BadWrapped {
        /// Name (`name`).
        name: String,
        /// Detail (`detail`).
        detail: String,
    },
    /// A non-finite weight, a group with no finite scale, or a group whose twin values could
    /// exceed `bf16::MAX` (`|s|·qmax + |b| > bf16::MAX`).
    NonFinite {
        /// Name (`name`).
        name: String,
        /// Detail (`detail`).
        detail: String,
    },
    /// The output directory exists and is not empty.
    OutDirNotEmpty {
        /// Path (`path`).
        path: PathBuf,
    },
    /// The spec is not one this writer packs (a group size other than 64).
    Spec {
        /// Detail (`detail`).
        detail: String,
    },
    /// The source config is unreadable or not a JSON object with members.
    Config {
        /// Detail (`detail`).
        detail: String,
    },
    /// The manifest is unreadable, malformed, or of another schema.
    Manifest {
        /// Detail (`detail`).
        detail: String,
    },
    /// Verify: `field` differs between what the source re-derives (or the code's constant) and
    /// what the manifest or the file on disk holds.
    Mismatch {
        /// Field (`field`).
        field: String,
        /// Expected (`expected`).
        expected: String,
        /// Found (`found`).
        found: String,
    },
    /// A file-system or format failure.
    Io(IoError),
    /// A core failure other than the quantiser's refusals (a budget charge, a tensor constructor).
    Core(OjasError),
}

impl fmt::Display for QuantBaseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SourceSha {
                file,
                expected,
                found,
            } => write!(f, "source {file}: sha256 {found}, expected {expected}"),
            Self::ShardedSource { file } => write!(
                f,
                "source {file}: an index or one shard of several; pack a single-file base"
            ),
            Self::AlreadyQuantised { detail } => write!(f, "source is already quantised: {detail}"),
            Self::NoWrapped { prefix } => write!(f, "no wrapped linear under prefix {prefix:?}"),
            Self::BadWrapped { name, detail } => write!(f, "wrapped weight {name}: {detail}"),
            Self::NonFinite { name, detail } => write!(f, "{name}: {detail}"),
            Self::OutDirNotEmpty { path } => {
                write!(f, "output directory {} is not empty", path.display())
            }
            Self::Spec { detail } => write!(f, "spec: {detail}"),
            Self::Config { detail } => write!(f, "config.json: {detail}"),
            Self::Manifest { detail } => write!(f, "{QUANT_BASE_MANIFEST}: {detail}"),
            Self::Mismatch {
                field,
                expected,
                found,
            } => write!(f, "{field}: found {found}, expected {expected}"),
            Self::Io(e) => write!(f, "{e}"),
            Self::Core(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for QuantBaseError {}

impl From<IoError> for QuantBaseError {
    fn from(e: IoError) -> Self {
        Self::Io(e)
    }
}

impl From<OjasError> for QuantBaseError {
    fn from(e: OjasError) -> Self {
        Self::Core(e)
    }
}

/// One tensor of the source, in file order, and what the writer does with it.
#[derive(Clone, Debug)]
enum Entry {
    /// Byte-copied into both files.
    Copy {
        name: String,
        dtype: StDtype,
        shape: Vec<u64>,
    },
    /// Quantised into the packed file, its dequantisation into the twin.
    Wrap {
        name: String,
        rows: usize,
        cols: usize,
    },
}

/// The source's tensors in file order, each classified, after every refusal the header alone
/// can make.
fn plan(
    st: &SafeTensors<'_>,
    prefix: &str,
    spec: AffineSpec,
) -> Result<Vec<Entry>, QuantBaseError> {
    let mut named: Vec<(u64, &str)> = Vec::new();
    for name in st.names() {
        if name.ends_with(".scales") || name.ends_with(".biases") {
            return Err(QuantBaseError::AlreadyQuantised {
                detail: format!("the source stores {name}"),
            });
        }
        named.push((st.info(name)?.begin, name));
    }
    // File order; names break ties between zero-length tensors at one offset.
    named.sort_unstable();
    let mut entries = Vec::with_capacity(named.len());
    for (_, name) in named {
        let info = st.info(name)?;
        if !is_wrapped_name(name, prefix) {
            entries.push(Entry::Copy {
                name: name.to_string(),
                dtype: info.dtype,
                shape: info.shape.clone(),
            });
            continue;
        }
        let bad = |detail: String| QuantBaseError::BadWrapped {
            name: name.to_string(),
            detail,
        };
        match info.dtype {
            StDtype::BF16 => {}
            StDtype::U32 => {
                return Err(QuantBaseError::AlreadyQuantised {
                    detail: format!("{name} is stored U32"),
                })
            }
            other => return Err(bad(format!("stored {other:?}, expected BF16"))),
        }
        let &[rows, cols] = info.shape.as_slice() else {
            return Err(bad(format!("shape {:?} is not [out, in]", info.shape)));
        };
        let rows = usize::try_from(rows).map_err(|_| bad(format!("{rows} rows exceed usize")))?;
        let cols = usize::try_from(cols).map_err(|_| bad(format!("{cols} cols exceed usize")))?;
        spec.geometry("make_quant_base", rows, cols)
            .map_err(|e| bad(e.to_string()))?;
        entries.push(Entry::Wrap {
            name: name.to_string(),
            rows,
            cols,
        });
    }
    if !entries.iter().any(|e| matches!(e, Entry::Wrap { .. })) {
        return Err(QuantBaseError::NoWrapped {
            prefix: prefix.to_string(),
        });
    }
    Ok(entries)
}

/// Whether `name` is `{prefix}layers.<decimal>.<kind>.weight` for one of the ten adapted kinds:
/// the tower's wrapped linears and nothing else (an mtp or vision tensor with the same suffix is
/// not under the prefix's `layers.`).
fn is_wrapped_name(name: &str, prefix: &str) -> bool {
    let Some(rest) = name
        .strip_prefix(prefix)
        .and_then(|r| r.strip_prefix("layers."))
    else {
        return false;
    };
    let Some((index, kind)) = rest.split_once('.') else {
        return false;
    };
    if index.is_empty() || !index.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    LORA_KINDS
        .iter()
        .any(|k| kind.strip_suffix(".weight") == Some(k.suffix()))
}

/// The tower prefix a wrapped name was made under, or `None` when it is not one.
fn prefix_of(name: &str) -> Option<&str> {
    let mut from = 0;
    while let Some(at) = name[from..].find("layers.") {
        let prefix = &name[..from + at];
        if is_wrapped_name(name, prefix) {
            return Some(prefix);
        }
        from += at + 1;
    }
    None
}

/// Refuse an index file and one shard of several (`…-0000k-of-0000n.safetensors`, `n != 1`).
fn refuse_sharded(file_name: &str) -> Result<(), QuantBaseError> {
    let sharded = || QuantBaseError::ShardedSource {
        file: file_name.to_string(),
    };
    if file_name == INDEX_FILE_NAME || file_name.ends_with(".index.json") {
        return Err(sharded());
    }
    let stem = file_name.strip_suffix(".safetensors").unwrap_or(file_name);
    if let Some((_, total)) = stem.rsplit_once("-of-") {
        if !total.is_empty()
            && total.bytes().all(|b| b.is_ascii_digit())
            && total.trim_start_matches('0') != "1"
        {
            return Err(sharded());
        }
    }
    Ok(())
}

/// The packed config: the source text with mlx_lm's quantization block appended as the last
/// member, so every source byte before the closing brace is kept. Refuses a config that is not
/// a JSON object with at least one member, or that already carries a quantization block.
fn packed_config(source_text: &str, spec: AffineSpec) -> Result<String, QuantBaseError> {
    let config = |detail: String| QuantBaseError::Config { detail };
    let root = parse_json(source_text).map_err(|e| config(e.detail().to_string()))?;
    let members = root
        .as_object()
        .map_err(|_| config("not a JSON object".to_string()))?;
    if members.is_empty() {
        return Err(config("an empty object".to_string()));
    }
    for key in ["quantization", "quantization_config"] {
        let nested = root
            .get("text_config")
            .is_some_and(|tc| tc.get(key).is_some());
        if root.get(key).is_some() || nested {
            return Err(QuantBaseError::AlreadyQuantised {
                detail: format!("config.json has {key:?}"),
            });
        }
    }
    let body = source_text
        .trim_end()
        .strip_suffix('}')
        .ok_or_else(|| config("does not end with '}'".to_string()))?
        .trim_end();
    let text = format!(
        "{body},\n \"quantization\": {{\n  \"group_size\": {},\n  \"bits\": {}\n }}\n}}",
        spec.group_size(),
        spec.bits().bits()
    );
    // The written text must read back as the spec it names.
    let back = parse_json(&text)
        .map_err(|e| config(format!("the packed config does not parse: {}", e.detail())))?;
    let read = ojas_io::affine_spec_from_config(&back)
        .map_err(|e| config(format!("the packed config's quantization block: {e}")))?;
    if read != Some(spec) {
        return Err(config(format!(
            "the packed config reads back as {read:?}, not {spec:?}"
        )));
    }
    Ok(text)
}

/// What one emit wrote besides the bytes.
struct Emitted {
    wrapped: Vec<String>,
    dense_copied: u64,
}

/// One header entry, owned.
type OwnedSpec = (String, StDtype, Vec<u64>);

/// The writer's view of owned header entries.
fn as_specs(v: &[OwnedSpec]) -> Vec<TensorSpec<'_>> {
    v.iter()
        .map(|(name, dtype, shape)| TensorSpec {
            name,
            dtype: *dtype,
            shape,
        })
        .collect()
}

/// The one producer: stream the packed and twin files from the source into two writers.
fn emit<P: Write, T: Write>(
    st: &SafeTensors<'_>,
    entries: &[Entry],
    spec: AffineSpec,
    budget: &Budget,
    packed: P,
    twin: T,
) -> Result<(P, T, Emitted), QuantBaseError> {
    let mut packed_specs: Vec<OwnedSpec> = Vec::new();
    let mut twin_specs: Vec<OwnedSpec> = Vec::new();
    for e in entries {
        match e {
            Entry::Copy { name, dtype, shape } => {
                packed_specs.push((name.clone(), *dtype, shape.clone()));
                twin_specs.push((name.clone(), *dtype, shape.clone()));
            }
            Entry::Wrap { name, rows, cols } => {
                let g = spec.geometry("make_quant_base", *rows, *cols)?;
                let stem = stem_of(name);
                let (r, w, gr) = (*rows as u64, g.words as u64, g.groups as u64);
                packed_specs.push((name.clone(), StDtype::U32, vec![r, w]));
                packed_specs.push((format!("{stem}.scales"), StDtype::BF16, vec![r, gr]));
                packed_specs.push((format!("{stem}.biases"), StDtype::BF16, vec![r, gr]));
                twin_specs.push((name.clone(), StDtype::BF16, vec![r, *cols as u64]));
            }
        }
    }
    let metadata: Vec<(&str, &str)> = st
        .metadata()
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let mut pw = SafeTensorsWriter::new(packed, &as_specs(&packed_specs), &metadata)?;
    let mut tw = SafeTensorsWriter::new(twin, &as_specs(&twin_specs), &metadata)?;
    let mut chunk = Vec::new();
    let mut wrapped = Vec::new();
    let mut dense_copied = 0u64;
    for e in entries {
        match e {
            Entry::Copy { name, .. } => {
                let info = st.info(name)?;
                let len = info.end - info.begin;
                let mut at = 0u64;
                while at < len {
                    let n = chunk_len(name, len - at)?;
                    chunk.resize(n, 0);
                    st.read_into(name, at, &mut chunk)?;
                    pw.write(name, &chunk)?;
                    tw.write(name, &chunk)?;
                    at += n as u64;
                }
                dense_copied += 1;
            }
            Entry::Wrap { name, rows, cols } => {
                let one = pack_one(st, name, *rows, *cols, spec, budget)?;
                let stem = stem_of(name);
                pw.write(name, &one.packed)?;
                pw.write(&format!("{stem}.scales"), &one.scales)?;
                pw.write(&format!("{stem}.biases"), &one.biases)?;
                tw.write(name, &one.twin)?;
                wrapped.push(name.clone());
            }
        }
    }
    let packed = pw.finish()?;
    let twin = tw.finish()?;
    wrapped.sort_unstable();
    Ok((
        packed,
        twin,
        Emitted {
            wrapped,
            dense_copied,
        },
    ))
}

/// The next read's length: at most [`COPY_CHUNK`] of the `left` bytes.
fn chunk_len(name: &str, left: u64) -> Result<usize, IoError> {
    usize::try_from(left.min(COPY_CHUNK as u64))
        .map_err(|_| IoError::new(format!("{name}: chunk exceeds usize")))
}

/// `<p>` of `<p>.weight` (wrapped names always end in `.weight`).
fn stem_of(name: &str) -> &str {
    name.strip_suffix(".weight").unwrap_or(name)
}

/// One wrapped weight's output, little-endian bytes.
struct PackedOne {
    packed: Vec<u8>,
    scales: Vec<u8>,
    biases: Vec<u8>,
    twin: Vec<u8>,
}

/// Quantise one wrapped weight and dequantise its twin.
fn pack_one(
    st: &SafeTensors<'_>,
    name: &str,
    rows: usize,
    cols: usize,
    spec: AffineSpec,
    budget: &Budget,
) -> Result<PackedOne, QuantBaseError> {
    let refused = |e: OjasError| match e {
        OjasError::NonFinite { .. } | OjasError::OutOfRange { .. } => QuantBaseError::NonFinite {
            name: name.to_string(),
            detail: e.to_string(),
        },
        other => QuantBaseError::Core(other),
    };
    let (_, bits) = st.read_bf16_bits(name)?;
    let weight = Tensor::from_bf16_bits(&bits, &[rows, cols], budget)?;
    drop(bits);
    let q = quantize_affine(&weight, spec, budget).map_err(refused)?;
    drop(weight);
    let scales = q.scales().bf16_slice()?;
    let biases = q.biases().bf16_slice()?;
    let groups = cols / spec.group_size();
    let qmax = f64::from(spec.bits().max_code());
    for (g, (&s, &b)) in scales.iter().zip(biases).enumerate() {
        if !twin_bounded(s, b, qmax) {
            return Err(QuantBaseError::NonFinite {
                name: name.to_string(),
                detail: format!(
                    "row {}, group {}: |scale|·{qmax} + |bias| exceeds bf16::MAX, so its twin \
                     values could be infinite",
                    g / groups,
                    g % groups
                ),
            });
        }
    }
    let twin = dequantize_affine_bf16(&q, budget).map_err(refused)?;
    let le16 = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let packed = q
        .packed()
        .u32_slice()?
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    Ok(PackedOne {
        packed,
        scales: le16(scales),
        biases: le16(biases),
        twin: le16(twin.bf16_slice()?),
    })
}

/// The static bound of one group: every dequantised value `s·q + b`, `0 <= q <= qmax`, is at most
/// `|s|·qmax + |b|` in magnitude, so a group within `bf16::MAX` never dequantises to an infinity.
/// A non-finite scale or bias fails it.
fn twin_bounded(scale_bits: u16, bias_bits: u16, qmax: f64) -> bool {
    const BF16_MAX: f64 = 3.389_531_389_251_535_5e38;
    let s = f64::from(bf16_to_f32(scale_bits));
    let b = f64::from(bf16_to_f32(bias_bits));
    s.abs() * qmax + b.abs() <= BF16_MAX
}

/// A [`Write`] that only hashes.
struct HashSink(Sha256);

impl Write for HashSink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The opened, sha-checked source and everything derived from its header and config.
struct Source {
    st: SafeTensors<'static>,
    file_name: String,
    sha256: String,
    config_text: String,
    config_sha256: String,
    entries: Vec<Entry>,
}

fn open_source(
    source: &Path,
    expected_sha256: &str,
    config: &Path,
    spec: AffineSpec,
    prefix: &str,
) -> Result<Source, QuantBaseError> {
    if spec.group_size() != AFFINE_GROUP_SIZE {
        return Err(QuantBaseError::Spec {
            detail: format!(
                "group size {} (only {AFFINE_GROUP_SIZE})",
                spec.group_size()
            ),
        });
    }
    let file_name = source
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| QuantBaseError::Config {
            detail: format!("source {} has no UTF-8 file name", source.display()),
        })?
        .to_string();
    refuse_sharded(&file_name)?;
    // Hash and parse the one handle, as the pinned loaders do.
    let (file, sha256) = open_sha256_hex(source)?;
    if sha256 != expected_sha256 {
        return Err(QuantBaseError::SourceSha {
            file: file_name,
            expected: expected_sha256.to_string(),
            found: sha256,
        });
    }
    let st = SafeTensors::from_file(file)?;
    let config_text = ojas_io::read_regular_text(config, CONFIG_MAX_BYTES, "config.json")?;
    let config_sha256 = sha256_hex(config_text.as_bytes());
    // A quantised config is refused before the header, so the message names the config.
    packed_config(&config_text, spec)?;
    let entries = plan(&st, prefix, spec)?;
    Ok(Source {
        st,
        file_name,
        sha256,
        config_text,
        config_sha256,
        entries,
    })
}

/// Pack `req.source` and write its twin and manifest into `req.out_dir` (module docs).
///
/// Refused before anything is written, each with its [`QuantBaseError`]: a group size other than
/// 64, an index or sharded source, a source sha other than `req.source_sha256`, a quantised
/// source (config block, `.scales`/`.biases` tensors, a `U32` wrapped weight), no wrapped linear
/// under the prefix, a wrapped weight that is not BF16 `[out, in]` with `in % 64 == 0`, a
/// non-empty `out_dir`. Found while packing, with the stage removed and `out_dir` as it was: a
/// non-finite weight, a group with no finite scale, a group whose twin could exceed
/// `bf16::MAX`, a budget charge that does not fit.
pub fn make_quant_base(
    req: &PackRequest<'_>,
    budget: &Budget,
) -> Result<QuantBaseManifest, QuantBaseError> {
    let src = open_source(
        req.source,
        req.source_sha256,
        req.source_config,
        req.spec,
        req.prefix,
    )?;
    let packed_config_text = packed_config(&src.config_text, req.spec)?;
    let typed: std::cell::RefCell<Option<QuantBaseError>> = std::cell::RefCell::new(None);
    let mut made: Option<QuantBaseManifest> = None;
    let replaced = replace_dir_with_if(
        req.out_dir,
        |target| {
            let mut listing = fs::read_dir(target)
                .map_err(|e| IoError::io(format!("{}: {e}", target.display()), e))?;
            if listing.next().is_some() {
                *typed.borrow_mut() = Some(QuantBaseError::OutDirNotEmpty {
                    path: target.to_path_buf(),
                });
                return Err(IoError::new("the output directory is not empty"));
            }
            Ok(())
        },
        |stage| match fill_stage(stage, &src, &packed_config_text, req.spec, budget) {
            Ok(m) => {
                made = Some(m);
                Ok(())
            }
            Err(e) => {
                let detail = e.to_string();
                *typed.borrow_mut() = Some(e);
                Err(IoError::new(detail))
            }
        },
    );
    if let Some(e) = typed.into_inner() {
        return Err(e);
    }
    replaced?;
    made.ok_or_else(|| {
        QuantBaseError::Io(IoError::new("the stage was swapped in without a manifest"))
    })
}

/// Write every output into `stage` and return the manifest written there.
fn fill_stage(
    stage: &Path,
    src: &Source,
    packed_config_text: &str,
    spec: AffineSpec,
    budget: &Budget,
) -> Result<QuantBaseManifest, QuantBaseError> {
    let io = |what: &Path, e: std::io::Error| {
        QuantBaseError::Io(IoError::io(format!("{}: {e}", what.display()), e))
    };
    let (packed_dir, twin_dir) = (stage.join(PACKED_DIR), stage.join(TWIN_DIR));
    fs::create_dir(&packed_dir).map_err(|e| io(&packed_dir, e))?;
    fs::create_dir(&twin_dir).map_err(|e| io(&twin_dir, e))?;
    let (packed_path, twin_path) = (packed_dir.join(MODEL_FILE), twin_dir.join(MODEL_FILE));
    let create = |p: &Path| {
        fs::File::create_new(p)
            .map(BufWriter::new)
            .map_err(|e| io(p, e))
    };
    let (pw, tw, emitted) = emit(
        &src.st,
        &src.entries,
        spec,
        budget,
        create(&packed_path)?,
        create(&twin_path)?,
    )?;
    for (w, p) in [(pw, &packed_path), (tw, &twin_path)] {
        let file = w.into_inner().map_err(|e| io(p, e.into_error()))?;
        file.sync_all().map_err(|e| io(p, e))?;
    }
    let packed_config_path = packed_dir.join(CONFIG_FILE);
    fs::write(&packed_config_path, packed_config_text).map_err(|e| io(&packed_config_path, e))?;
    let twin_config_path = twin_dir.join(CONFIG_FILE);
    fs::write(&twin_config_path, &src.config_text).map_err(|e| io(&twin_config_path, e))?;
    let manifest = QuantBaseManifest {
        quantiser_id: AFFINE_QUANTISER_ID.to_string(),
        oracle_mlx_version: AFFINE_ORACLE_MLX_VERSION.to_string(),
        bits: spec.bits().bits(),
        group_size: spec.group_size(),
        source: SourceRecord {
            file_name: src.file_name.clone(),
            sha256: src.sha256.clone(),
            config_sha256: src.config_sha256.clone(),
        },
        packed: PackedRecord {
            file_name: MODEL_FILE.to_string(),
            sha256: file_sha256_hex(&packed_path)?,
            content_digest: content_digest(&packed_path)?,
            config_sha256: sha256_hex(packed_config_text.as_bytes()),
        },
        twin: TwinRecord {
            file_name: MODEL_FILE.to_string(),
            sha256: file_sha256_hex(&twin_path)?,
            content_digest: content_digest(&twin_path)?,
        },
        wrapped: emitted.wrapped,
        dense_copied: emitted.dense_copied,
    };
    let manifest_path = stage.join(QUANT_BASE_MANIFEST);
    fs::write(&manifest_path, manifest.to_json()).map_err(|e| io(&manifest_path, e))?;
    Ok(manifest)
}

/// Check the quantised base `manifest_path` names against `source` (its config is the
/// `config.json` beside it), failing closed on the first difference:
///
/// 1. the manifest parses, is schema `ojas-quant-base.v1`, and names this build's quantiser id,
///    oracle version and a supported spec;
/// 2. the source's file name, sha256 and config sha256 are the manifest's;
/// 3. the source re-derives (in memory, into hash sinks) packed and twin files whose sha256 are
///    the manifest's, with the same wrapped list and copy count;
/// 4. the files on disk have those sha256 and the manifest's content digests;
/// 5. `packed/config.json` is the re-derived text and `twin/config.json` the source's bytes.
pub fn verify_quant_base(
    manifest_path: &Path,
    source: &Path,
    budget: &Budget,
) -> Result<QuantBaseManifest, QuantBaseError> {
    let text = ojas_io::read_regular_text(manifest_path, MANIFEST_MAX_BYTES, QUANT_BASE_MANIFEST)
        .map_err(|e| QuantBaseError::Manifest {
        detail: e.detail().to_string(),
    })?;
    let m = QuantBaseManifest::parse(&text)?;
    let same = |field: &str, expected: &str, found: &str| -> Result<(), QuantBaseError> {
        if expected == found {
            return Ok(());
        }
        Err(QuantBaseError::Mismatch {
            field: field.to_string(),
            expected: expected.to_string(),
            found: found.to_string(),
        })
    };
    same("quantiser_id", AFFINE_QUANTISER_ID, &m.quantiser_id)?;
    same(
        "oracle_mlx_version",
        AFFINE_ORACLE_MLX_VERSION,
        &m.oracle_mlx_version,
    )?;
    let spec = AffineSpec::new(m.bits, m.group_size).map_err(|e| QuantBaseError::Manifest {
        detail: format!("bits {} / group_size {}: {e}", m.bits, m.group_size),
    })?;
    same("packed.file_name", MODEL_FILE, &m.packed.file_name)?;
    same("twin.file_name", MODEL_FILE, &m.twin.file_name)?;
    let found_name = source.file_name().and_then(|n| n.to_str()).unwrap_or("");
    same("source.file_name", &m.source.file_name, found_name)?;
    let prefix = manifest_prefix(&m.wrapped)?;
    let config = source.with_file_name(CONFIG_FILE);
    let src = open_source(source, &m.source.sha256, &config, spec, &prefix)?;
    same(
        "source.config_sha256",
        &src.config_sha256,
        &m.source.config_sha256,
    )?;

    let (ps, ts, emitted) = emit(
        &src.st,
        &src.entries,
        spec,
        budget,
        HashSink(Sha256::new()),
        HashSink(Sha256::new()),
    )?;
    let packed_sha = to_hex(&ps.0.finalize());
    let twin_sha = to_hex(&ts.0.finalize());
    same("wrapped", &emitted.wrapped.join(","), &m.wrapped.join(","))?;
    same(
        "dense_copied",
        &emitted.dense_copied.to_string(),
        &m.dense_copied.to_string(),
    )?;
    same("packed.sha256", &packed_sha, &m.packed.sha256)?;
    same("twin.sha256", &twin_sha, &m.twin.sha256)?;

    let root = manifest_path.parent().unwrap_or(Path::new("."));
    let packed_path = root.join(PACKED_DIR).join(MODEL_FILE);
    let twin_path = root.join(TWIN_DIR).join(MODEL_FILE);
    same(
        "packed file sha256",
        &m.packed.sha256,
        &file_sha256_hex(&packed_path)?,
    )?;
    same(
        "twin file sha256",
        &m.twin.sha256,
        &file_sha256_hex(&twin_path)?,
    )?;
    same(
        "packed.content_digest",
        &content_digest(&packed_path)?,
        &m.packed.content_digest,
    )?;
    same(
        "twin.content_digest",
        &content_digest(&twin_path)?,
        &m.twin.content_digest,
    )?;

    let packed_config_text = packed_config(&src.config_text, spec)?;
    let packed_config_sha = sha256_hex(packed_config_text.as_bytes());
    same(
        "packed.config_sha256",
        &packed_config_sha,
        &m.packed.config_sha256,
    )?;
    let on_disk = file_sha256_hex(&root.join(PACKED_DIR).join(CONFIG_FILE))?;
    same("packed config file sha256", &packed_config_sha, &on_disk)?;
    let twin_config = file_sha256_hex(&root.join(TWIN_DIR).join(CONFIG_FILE))?;
    same("twin config file sha256", &src.config_sha256, &twin_config)?;
    Ok(m)
}

/// The one prefix every wrapped name of a manifest was made under.
fn manifest_prefix(wrapped: &[String]) -> Result<String, QuantBaseError> {
    let bad = |detail: String| QuantBaseError::Manifest { detail };
    let first = wrapped
        .first()
        .ok_or_else(|| bad("wrapped is empty".to_string()))?;
    let prefix = prefix_of(first)
        .ok_or_else(|| bad(format!("wrapped name {first:?} is not a wrapped linear")))?;
    if let Some(other) = wrapped.iter().find(|n| !is_wrapped_name(n, prefix)) {
        return Err(bad(format!(
            "wrapped name {other:?} is not under the prefix {prefix:?} of {first:?}"
        )));
    }
    Ok(prefix.to_string())
}

/// The content digest of a safetensors file: sha256 over its tensors
/// sorted by name (bytewise), each contributing
/// `u64le(len(name)) ‖ name ‖ u64le(len(dtype)) ‖ dtype ‖ u64le(rank) ‖ u64le(dim)… ‖
/// u64le(len(bytes)) ‖ bytes`, the dtype in its safetensors spelling (`"BF16"`, `"U32"`). The
/// `__metadata__` is not included, and neither is the header's order or padding. Lowercase hex.
pub fn content_digest(file: &Path) -> Result<String, QuantBaseError> {
    let st = SafeTensors::open(file)?;
    let mut names: Vec<&str> = st.names().collect();
    names.sort_unstable();
    let mut h = Sha256::new();
    let u64le = |h: &mut Sha256, n: u64| h.update(&n.to_le_bytes());
    let mut chunk = Vec::new();
    for name in names {
        let info = st.info(name)?;
        u64le(&mut h, name.len() as u64);
        h.update(name.as_bytes());
        let dtype = info.dtype.as_str();
        u64le(&mut h, dtype.len() as u64);
        h.update(dtype.as_bytes());
        u64le(&mut h, info.shape.len() as u64);
        for &d in &info.shape {
            u64le(&mut h, d);
        }
        let len = info.end - info.begin;
        u64le(&mut h, len);
        let mut at = 0u64;
        while at < len {
            let n = chunk_len(name, len - at)?;
            chunk.resize(n, 0);
            st.read_into(name, at, &mut chunk)?;
            h.update(&chunk);
            at += n as u64;
        }
    }
    Ok(to_hex(&h.finalize()))
}

impl QuantBaseManifest {
    /// The manifest's text: fixed member order, one-space indent, a trailing newline. A function
    /// of the fields only.
    pub fn to_json(&self) -> String {
        let q = quote;
        let wrapped = if self.wrapped.is_empty() {
            "[]".to_string()
        } else {
            let items: Vec<String> = self.wrapped.iter().map(|n| format!("  {}", q(n))).collect();
            format!("[\n{}\n ]", items.join(",\n"))
        };
        let lines = [
            format!("\"schema\": {}", q(QUANT_BASE_SCHEMA)),
            format!("\"quantiser_id\": {}", q(&self.quantiser_id)),
            format!("\"oracle_mlx_version\": {}", q(&self.oracle_mlx_version)),
            format!("\"semantics\": {}", q(QUANT_BASE_SEMANTICS)),
            format!("\"format\": {}", q(QUANT_BASE_FORMAT)),
            format!("\"bits\": {}", self.bits),
            format!("\"group_size\": {}", self.group_size),
            format!(
                "\"source\": {{\"file_name\": {}, \"sha256\": {}, \"config_sha256\": {}}}",
                q(&self.source.file_name),
                q(&self.source.sha256),
                q(&self.source.config_sha256)
            ),
            format!(
                "\"packed\": {{\"file_name\": {}, \"sha256\": {}, \"content_digest\": {}, \
                 \"config_sha256\": {}}}",
                q(&self.packed.file_name),
                q(&self.packed.sha256),
                q(&self.packed.content_digest),
                q(&self.packed.config_sha256)
            ),
            format!(
                "\"twin\": {{\"file_name\": {}, \"sha256\": {}, \"content_digest\": {}}}",
                q(&self.twin.file_name),
                q(&self.twin.sha256),
                q(&self.twin.content_digest)
            ),
            format!("\"wrapped\": {wrapped}"),
            format!("\"dense_copied\": {}", self.dense_copied),
        ];
        format!("{{\n {}\n}}\n", lines.join(",\n "))
    }

    /// Parse a manifest. Refused as [`QuantBaseError::Manifest`]: malformed JSON, an unknown or
    /// missing key, a schema, semantics or format other than this module's constants, a hash that
    /// is not 64 lowercase hex digits, a wrapped list that is not sorted and unique.
    pub fn parse(text: &str) -> Result<Self, QuantBaseError> {
        let bad = |detail: String| QuantBaseError::Manifest { detail };
        let io = |e: IoError| QuantBaseError::Manifest {
            detail: e.detail().to_string(),
        };
        let root = parse_json(text).map_err(io)?;
        root.deny_unknown_keys(&[
            "schema",
            "quantiser_id",
            "oracle_mlx_version",
            "semantics",
            "format",
            "bits",
            "group_size",
            "source",
            "packed",
            "twin",
            "wrapped",
            "dense_copied",
        ])
        .map_err(io)?;
        for (key, want) in [
            ("schema", QUANT_BASE_SCHEMA),
            ("semantics", QUANT_BASE_SEMANTICS),
            ("format", QUANT_BASE_FORMAT),
        ] {
            let got = root.get_str(key).map_err(io)?;
            if got != want {
                return Err(bad(format!("{key} is {got:?}, expected {want:?}")));
            }
        }
        let hash = |v: &JsonValue, path: &str, key: &str| -> Result<String, QuantBaseError> {
            let s = v.get_str(key).map_err(io)?;
            if s.len() != 64 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
                return Err(bad(format!("{path}.{key} is not 64 lowercase hex digits")));
            }
            Ok(s.to_string())
        };
        let source = root.field("source").map_err(io)?;
        source
            .deny_unknown_keys_at("source", &["file_name", "sha256", "config_sha256"])
            .map_err(io)?;
        let packed = root.field("packed").map_err(io)?;
        packed
            .deny_unknown_keys_at(
                "packed",
                &["file_name", "sha256", "content_digest", "config_sha256"],
            )
            .map_err(io)?;
        let twin = root.field("twin").map_err(io)?;
        twin.deny_unknown_keys_at("twin", &["file_name", "sha256", "content_digest"])
            .map_err(io)?;
        let wrapped = root
            .get_array("wrapped")
            .map_err(io)?
            .iter()
            .map(|v| v.as_str().map(str::to_string).map_err(io))
            .collect::<Result<Vec<String>, QuantBaseError>>()?;
        if wrapped.windows(2).any(|w| w[0] >= w[1]) {
            return Err(bad("wrapped is not sorted and unique".to_string()));
        }
        let bits = root.get_u64("bits").map_err(io)?;
        let group_size = root.get_u64("group_size").map_err(io)?;
        Ok(Self {
            quantiser_id: root.get_str("quantiser_id").map_err(io)?.to_string(),
            oracle_mlx_version: root.get_str("oracle_mlx_version").map_err(io)?.to_string(),
            bits: u32::try_from(bits).map_err(|_| bad(format!("bits {bits} exceeds u32")))?,
            group_size: usize::try_from(group_size)
                .map_err(|_| bad(format!("group_size {group_size} exceeds usize")))?,
            source: SourceRecord {
                file_name: source.get_str("file_name").map_err(io)?.to_string(),
                sha256: hash(source, "source", "sha256")?,
                config_sha256: hash(source, "source", "config_sha256")?,
            },
            packed: PackedRecord {
                file_name: packed.get_str("file_name").map_err(io)?.to_string(),
                sha256: hash(packed, "packed", "sha256")?,
                content_digest: hash(packed, "packed", "content_digest")?,
                config_sha256: hash(packed, "packed", "config_sha256")?,
            },
            twin: TwinRecord {
                file_name: twin.get_str("file_name").map_err(io)?.to_string(),
                sha256: hash(twin, "twin", "sha256")?,
                content_digest: hash(twin, "twin", "content_digest")?,
            },
            wrapped,
            dense_copied: root.get_u64("dense_copied").map_err(io)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrapped_names_are_the_ten_kinds_under_the_prefix_and_nothing_else() {
        for name in [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.12.linear_attn.in_proj_qkv.weight",
            "model.layers.3.mlp.down_proj.weight",
        ] {
            assert!(is_wrapped_name(name, "model."), "{name}");
            assert_eq!(prefix_of(name), Some("model."), "{name}");
        }
        let vl = "model.language_model.layers.0.linear_attn.out_proj.weight";
        assert!(is_wrapped_name(vl, "model.language_model."));
        assert_eq!(prefix_of(vl), Some("model.language_model."));
        for name in [
            "mtp.layers.0.self_attn.q_proj.weight",
            "model.visual.blocks.0.mlp.gate_proj.weight",
            "model.layers.0.linear_attn.in_proj_a.weight",
            "model.layers.0.linear_attn.in_proj_b.weight",
            "model.embed_tokens.weight",
            "model.layers.x.self_attn.q_proj.weight",
            "model.layers..self_attn.q_proj.weight",
            "model.layers.0.self_attn.q_proj.bias",
            "model.layers.0.self_attn.q_proj.weight.extra",
        ] {
            assert!(!is_wrapped_name(name, "model."), "{name}");
        }
        assert!(!is_wrapped_name(
            "mtp.layers.0.self_attn.q_proj.weight",
            "model.language_model."
        ));
    }

    #[test]
    fn sharded_and_index_sources_are_refused_and_a_single_shard_is_not() {
        for name in [
            "model.safetensors.index.json",
            "model-00001-of-00002.safetensors",
            "model.safetensors-00002-of-00004.safetensors",
        ] {
            assert!(
                matches!(
                    refuse_sharded(name),
                    Err(QuantBaseError::ShardedSource { .. })
                ),
                "{name}"
            );
        }
        for name in [
            "model.safetensors",
            "model.safetensors-00001-of-00001.safetensors",
            "model-00001-of-00001.safetensors",
        ] {
            assert!(refuse_sharded(name).is_ok(), "{name}");
        }
    }

    #[test]
    fn the_static_bound_refuses_a_group_whose_twin_could_overflow() {
        let max = ojas_core::f32_to_bf16(3.389_531_4e38);
        let one = ojas_core::f32_to_bf16(1.0);
        assert!(twin_bounded(one, one, 255.0));
        assert!(!twin_bounded(max, max, 255.0));
        assert!(twin_bounded(max, 0, 1.0), "bf16::MAX·1 is bf16::MAX");
        assert!(
            !twin_bounded(max, one, 2.0),
            "bf16::MAX·2 exceeds bf16::MAX"
        );
        assert!(!twin_bounded(0x7F80, 0, 15.0), "an infinite scale");
        assert!(!twin_bounded(0x7FC0, 0, 15.0), "a NaN scale");
        assert!(
            twin_bounded(0, max, 255.0),
            "a zero scale with bias bf16::MAX"
        );
    }

    #[test]
    fn the_packed_config_appends_the_block_and_keeps_the_source_bytes() {
        let src = "{\n \"a\": 1,\n \"b\": [\n  2\n ]\n}";
        let out = packed_config(src, AffineSpec::q4()).unwrap();
        assert_eq!(
            out,
            "{\n \"a\": 1,\n \"b\": [\n  2\n ],\n \"quantization\": {\n  \"group_size\": 64,\n  \"bits\": 4\n }\n}"
        );
        for refused in [
            "{\"quantization\": {\"group_size\": 64, \"bits\": 8}}",
            "{\"quantization_config\": {}}",
            "{\"text_config\": {\"quantization\": {}}}",
        ] {
            assert!(
                matches!(
                    packed_config(refused, AffineSpec::q8()),
                    Err(QuantBaseError::AlreadyQuantised { .. })
                ),
                "{refused}"
            );
        }
        for refused in ["{}", "[1]", "{\"a\": 1"] {
            assert!(
                matches!(
                    packed_config(refused, AffineSpec::q8()),
                    Err(QuantBaseError::Config { .. })
                ),
                "{refused}"
            );
        }
    }
}
