//! Safe-Rust GGUF v2/v3 parser, validator, and tensor loader (`#![forbid(unsafe_code)]`).
//!
//! Validates the GGUF header, metadata KV pairs, tensor dimensions, alignment,
//! and data slice bounds before allocating any tensor memory. Supports loading
//! `F32`, `F16`, `BF16`, `Q4_K`, `Q6_K`, and `Q8_0` tensors into `ojas_core::Tensor`
//! and `ojas_core::QuantizedWeight`.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use ojas_core::{
    f16_bits_to_f32, Budget, OjasError, QuantScheme, QuantizedWeight, Tensor, Q4_K_BLOCK_BYTES,
    Q6_K_BLOCK_BYTES, QK_K,
};

use crate::half::{bf16_to_f32, f16_to_f32};
use crate::open::open_regular_file;

/// GGUF magic bytes (`"GGUF"` in little-endian: `0x46554747`).
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
/// Default tensor data alignment in bytes.
pub const GGUF_DEFAULT_ALIGNMENT: usize = 32;
/// Safety cap on metadata KV count or tensor count in a single GGUF file.
pub const GGUF_MAX_ENTRIES: u64 = 1_000_000;
/// Safety cap on string / array lengths in GGUF metadata.
pub const GGUF_MAX_STRING_BYTES: u64 = 16 * 1024 * 1024;
/// Number of elements per Q8_0 block.
pub const Q8_0_BLOCK_ELEMS: usize = 32;
/// Byte size of one Q8_0 block (f16 scale + 32 i8 values = 34 bytes).
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// Errors returned by GGUF parsing and tensor loading.
#[derive(Debug)]
pub enum GgufError {
    /// Underlying filesystem I/O error.
    Io(std::io::Error),
    /// Malformed GGUF header, metadata, or payload.
    Malformed(String),
    /// Tensor uses an unsupported GGML quantization or element type.
    UnsupportedType {
        /// Tensor name in the GGUF directory.
        tensor: String,
        /// Raw GGML type code from the file.
        raw_type: u32,
    },
    /// Requested tensor name was not present in the GGUF file.
    MissingTensor(String),
    /// Invalid or overflowing tensor shape.
    Shape(String),
    /// Error from `ojas_core` while constructing a tensor or quantized weight.
    Core(OjasError),
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "gguf io error: {e}"),
            Self::Malformed(msg) => write!(f, "malformed gguf: {msg}"),
            Self::UnsupportedType { tensor, raw_type } => {
                write!(
                    f,
                    "gguf tensor '{tensor}' has unsupported ggml type {raw_type}"
                )
            }
            Self::MissingTensor(name) => write!(f, "gguf tensor '{name}' not found"),
            Self::Shape(msg) => write!(f, "gguf shape error: {msg}"),
            Self::Core(e) => write!(f, "gguf core error: {e}"),
        }
    }
}

impl std::error::Error for GgufError {}

impl From<std::io::Error> for GgufError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<OjasError> for GgufError {
    fn from(e: OjasError) -> Self {
        Self::Core(e)
    }
}

/// Supported GGML tensor element / block types in GGUF.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufType {
    /// 32-bit IEEE 754 float.
    F32 = 0,
    /// 16-bit IEEE 754 half-precision float.
    F16 = 1,
    /// 8-bit block quantization (32 elements per 34-byte block).
    Q8_0 = 8,
    /// 4-bit K-quant super-block (256 elements per 144-byte block).
    Q4K = 12,
    /// 6-bit K-quant super-block (256 elements per 210-byte block).
    Q6K = 14,
    /// 16-bit brain float.
    Bf16 = 30,
}

impl GgufType {
    /// Decode a raw GGML type discriminant into a supported [`GgufType`].
    pub fn from_u32(raw: u32, tensor: &str) -> Result<Self, GgufError> {
        match raw {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            8 => Ok(Self::Q8_0),
            12 => Ok(Self::Q4K),
            14 => Ok(Self::Q6K),
            30 => Ok(Self::Bf16),
            _ => Err(GgufError::UnsupportedType {
                tensor: tensor.to_string(),
                raw_type: raw,
            }),
        }
    }

    /// Compute the exact payload byte length for a tensor with `shape`.
    pub fn byte_len(self, shape: &[usize]) -> Result<usize, GgufError> {
        if shape.is_empty() || shape.contains(&0) {
            return Err(GgufError::Shape(format!(
                "empty or zero dim in shape {shape:?}"
            )));
        }
        let nelems = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| GgufError::Shape(format!("shape {shape:?} overflows usize")))?;
        match self {
            Self::F32 => nelems
                .checked_mul(4)
                .ok_or_else(|| GgufError::Shape("F32 byte length overflow".into())),
            Self::F16 | Self::Bf16 => nelems
                .checked_mul(2)
                .ok_or_else(|| GgufError::Shape("F16/BF16 byte length overflow".into())),
            Self::Q8_0 => {
                if !nelems.is_multiple_of(Q8_0_BLOCK_ELEMS) {
                    return Err(GgufError::Shape(format!(
                        "Q8_0 elements {nelems} not divisible by {Q8_0_BLOCK_ELEMS}"
                    )));
                }
                (nelems / Q8_0_BLOCK_ELEMS)
                    .checked_mul(Q8_0_BLOCK_BYTES)
                    .ok_or_else(|| GgufError::Shape("Q8_0 byte length overflow".into()))
            }
            Self::Q4K => {
                if !nelems.is_multiple_of(QK_K) {
                    return Err(GgufError::Shape(format!(
                        "Q4_K elements {nelems} not divisible by {QK_K}"
                    )));
                }
                (nelems / QK_K)
                    .checked_mul(Q4_K_BLOCK_BYTES)
                    .ok_or_else(|| GgufError::Shape("Q4_K byte length overflow".into()))
            }
            Self::Q6K => {
                if !nelems.is_multiple_of(QK_K) {
                    return Err(GgufError::Shape(format!(
                        "Q6_K elements {nelems} not divisible by {QK_K}"
                    )));
                }
                (nelems / QK_K)
                    .checked_mul(Q6_K_BLOCK_BYTES)
                    .ok_or_else(|| GgufError::Shape("Q6_K byte length overflow".into()))
            }
        }
    }
}

/// Typed GGUF metadata value.
#[derive(Clone, Debug, PartialEq)]
pub enum GgufValue {
    /// Unsigned 8-bit integer.
    U8(u8),
    /// Signed 8-bit integer.
    I8(i8),
    /// Unsigned 16-bit integer.
    U16(u16),
    /// Signed 16-bit integer.
    I16(i16),
    /// Unsigned 32-bit integer.
    U32(u32),
    /// Signed 32-bit integer.
    I32(i32),
    /// 32-bit floating-point number.
    F32(f32),
    /// Boolean value.
    Bool(bool),
    /// UTF-8 string value.
    String(String),
    /// Homogeneous array of metadata values.
    Array(Vec<GgufValue>),
    /// Unsigned 64-bit integer.
    U64(u64),
    /// Signed 64-bit integer.
    I64(i64),
    /// 64-bit floating-point number.
    F64(f64),
}

impl GgufValue {
    /// Extract an unsigned 32-bit integer if representable.
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::U64(v) => u32::try_from(v).ok(),
            Self::I32(v) => u32::try_from(v).ok(),
            _ => None,
        }
    }

    /// Extract a `usize` if representable.
    pub fn as_usize(&self) -> Option<usize> {
        match *self {
            Self::U32(v) => Some(v as usize),
            Self::U64(v) => usize::try_from(v).ok(),
            Self::I32(v) => usize::try_from(v).ok(),
            Self::I64(v) => usize::try_from(v).ok(),
            _ => None,
        }
    }

    /// Extract a 32-bit floating-point value.
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    /// Extract a string slice if this value is [`GgufValue::String`].
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// Validated tensor directory entry in a [`GgufFile`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufTensorInfo {
    /// Tensor name.
    pub name: String,
    /// Shape in row-major `[outer, ..., inner]` order (GGUF stores dims reversed).
    pub shape: Vec<usize>,
    /// GGML element or block quantization type.
    pub ggml_type: GgufType,
    /// Byte offset relative to `data_offset`.
    pub rel_offset: usize,
    /// Exact validated byte length of this tensor's payload.
    pub byte_len: usize,
}

/// Parsed and bounds-validated GGUF v2/v3 file.
pub struct GgufFile {
    version: u32,
    alignment: usize,
    data_offset: usize,
    metadata: BTreeMap<String, GgufValue>,
    tensors: BTreeMap<String, GgufTensorInfo>,
    raw: Vec<u8>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], GgufError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| GgufError::Malformed("cursor offset overflow".into()))?;
        if end > self.buf.len() {
            return Err(GgufError::Malformed(format!(
                "unexpected EOF at offset {} (need {n} bytes, have {})",
                self.pos,
                self.buf.len().saturating_sub(self.pos)
            )));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8, GgufError> {
        Ok(self.read_bytes(1)?[0] as i8)
    }

    fn read_u16(&mut self) -> Result<u16, GgufError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self) -> Result<i16, GgufError> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, GgufError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32, GgufError> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, GgufError> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_i64(&mut self) -> Result<i64, GgufError> {
        let b = self.read_bytes(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f32(&mut self) -> Result<f32, GgufError> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    fn read_f64(&mut self) -> Result<f64, GgufError> {
        Ok(f64::from_bits(self.read_u64()?))
    }

    fn read_string(&mut self) -> Result<String, GgufError> {
        let len = self.read_u64()?;
        if len > GGUF_MAX_STRING_BYTES {
            return Err(GgufError::Malformed(format!(
                "string length {len} exceeds cap {GGUF_MAX_STRING_BYTES}"
            )));
        }
        let bytes = self.read_bytes(len as usize)?;
        String::from_utf8(bytes.to_vec())
            .map_err(|e| GgufError::Malformed(format!("invalid UTF-8 in GGUF string: {e}")))
    }

    fn read_value(&mut self, vtype: u32, depth: usize) -> Result<GgufValue, GgufError> {
        if depth > 4 {
            return Err(GgufError::Malformed("nested GGUF array depth > 4".into()));
        }
        match vtype {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_i8()?)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_i16()?)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_i32()?)),
            6 => Ok(GgufValue::F32(self.read_f32()?)),
            7 => {
                let b = self.read_u8()?;
                if b > 1 {
                    return Err(GgufError::Malformed(format!("invalid GGUF bool byte {b}")));
                }
                Ok(GgufValue::Bool(b == 1))
            }
            8 => Ok(GgufValue::String(self.read_string()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let count = self.read_u64()?;
                if count > GGUF_MAX_ENTRIES {
                    return Err(GgufError::Malformed(format!(
                        "GGUF array length {count} exceeds cap"
                    )));
                }
                let mut out = Vec::with_capacity((count as usize).min(1024));
                for _ in 0..count {
                    out.push(self.read_value(elem_type, depth + 1)?);
                }
                Ok(GgufValue::Array(out))
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_i64()?)),
            12 => Ok(GgufValue::F64(self.read_f64()?)),
            other => Err(GgufError::Malformed(format!(
                "unknown GGUF metadata value type {other}"
            ))),
        }
    }
}

impl GgufFile {
    /// Parse and validate a GGUF v2/v3 byte buffer.
    pub fn parse(raw: Vec<u8>) -> Result<Self, GgufError> {
        let mut cur = Cursor::new(&raw);
        let magic = cur.read_bytes(4)?;
        if magic != GGUF_MAGIC {
            return Err(GgufError::Malformed(format!(
                "invalid GGUF magic {magic:?}"
            )));
        }
        let version = cur.read_u32()?;
        if version != 2 && version != 3 {
            return Err(GgufError::Malformed(format!(
                "unsupported GGUF version {version} (expected 2 or 3)"
            )));
        }
        let tensor_count = cur.read_u64()?;
        let kv_count = cur.read_u64()?;
        if tensor_count > GGUF_MAX_ENTRIES || kv_count > GGUF_MAX_ENTRIES {
            return Err(GgufError::Malformed(format!(
                "GGUF counts ({tensor_count} tensors, {kv_count} kv) exceed cap"
            )));
        }

        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count {
            let key = cur.read_string()?;
            let vtype = cur.read_u32()?;
            let val = cur.read_value(vtype, 0)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufValue::as_usize)
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT);
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(GgufError::Malformed(format!(
                "invalid general.alignment {alignment}"
            )));
        }

        let mut tensor_entries = Vec::with_capacity((tensor_count as usize).min(1024));
        for _ in 0..tensor_count {
            let name = cur.read_string()?;
            let n_dims = cur.read_u32()?;
            if n_dims == 0 || n_dims > 8 {
                return Err(GgufError::Malformed(format!(
                    "tensor '{name}' has invalid n_dims {n_dims}"
                )));
            }
            let mut ggml_dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                let d = cur.read_u64()?;
                let d_usize = usize::try_from(d).map_err(|_| {
                    GgufError::Shape(format!("tensor '{name}' dim {d} overflows usize"))
                })?;
                if d_usize == 0 {
                    return Err(GgufError::Shape(format!(
                        "tensor '{name}' has zero dimension"
                    )));
                }
                ggml_dims.push(d_usize);
            }
            // GGUF stores dimensions fastest-varying first; reverse to row-major [outer, ..., inner].
            ggml_dims.reverse();
            let raw_type = cur.read_u32()?;
            let ggml_type = GgufType::from_u32(raw_type, &name)?;
            let rel_offset_u64 = cur.read_u64()?;
            let rel_offset = usize::try_from(rel_offset_u64).map_err(|_| {
                GgufError::Malformed(format!("tensor '{name}' offset overflows usize"))
            })?;
            let byte_len = ggml_type.byte_len(&ggml_dims)?;
            tensor_entries.push(GgufTensorInfo {
                name,
                shape: ggml_dims,
                ggml_type,
                rel_offset,
                byte_len,
            });
        }

        let rem = cur.pos % alignment;
        let data_offset = if rem == 0 {
            cur.pos
        } else {
            cur.pos
                .checked_add(alignment - rem)
                .ok_or_else(|| GgufError::Malformed("data_offset overflow".into()))?
        };
        if data_offset > raw.len() {
            return Err(GgufError::Malformed(format!(
                "data_offset {data_offset} exceeds file length {}",
                raw.len()
            )));
        }

        // Validate every tensor's byte range lies strictly within `data_offset..raw.len()`.
        let mut tensors = BTreeMap::new();
        for info in tensor_entries {
            let start = data_offset.checked_add(info.rel_offset).ok_or_else(|| {
                GgufError::Malformed(format!("tensor '{}' start overflow", info.name))
            })?;
            let end = start.checked_add(info.byte_len).ok_or_else(|| {
                GgufError::Malformed(format!("tensor '{}' end overflow", info.name))
            })?;
            if end > raw.len() {
                return Err(GgufError::Malformed(format!(
                    "tensor '{}' range {start}..{end} exceeds file length {}",
                    info.name,
                    raw.len()
                )));
            }
            if tensors.insert(info.name.clone(), info).is_some() {
                return Err(GgufError::Malformed("duplicate tensor name in GGUF".into()));
            }
        }

        Ok(Self {
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
            raw,
        })
    }

    /// Open a regular file (refusing symlinks) and parse it as GGUF v2/v3.
    pub fn from_file(path: &Path) -> Result<Self, GgufError> {
        let (mut f, _): (File, u64) =
            open_regular_file(path).map_err(|e| GgufError::Malformed(e.to_string()))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)?;
        Self::parse(buf)
    }

    /// GGUF format version (2 or 3).
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Data section alignment in bytes.
    pub fn alignment(&self) -> usize {
        self.alignment
    }

    /// Parsed key-value metadata map.
    pub fn metadata(&self) -> &BTreeMap<String, GgufValue> {
        &self.metadata
    }

    /// Validated tensor directory keyed by tensor name.
    pub fn tensors(&self) -> &BTreeMap<String, GgufTensorInfo> {
        &self.tensors
    }

    /// Look up validated metadata for `name`.
    pub fn tensor_info(&self, name: &str) -> Result<&GgufTensorInfo, GgufError> {
        self.tensors
            .get(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_string()))
    }

    /// Return the raw validated payload slice for `name`.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], GgufError> {
        let info = self.tensor_info(name)?;
        let start = self.data_offset + info.rel_offset;
        Ok(&self.raw[start..start + info.byte_len])
    }

    /// Load an `F32`, `F16`, `BF16`, or `Q8_0` tensor as an `ojas_core::Tensor` (`DType::F32`).
    pub fn read_tensor_f32(&self, name: &str, budget: &Budget) -> Result<Tensor, GgufError> {
        let info = self.tensor_info(name)?;
        let bytes = self.tensor_bytes(name)?;
        let nelems: usize = info.shape.iter().product();
        let mut out = Vec::with_capacity(nelems);
        match info.ggml_type {
            GgufType::F32 => {
                for &chunk in bytes.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(chunk));
                }
            }
            GgufType::F16 => {
                for &chunk in bytes.as_chunks::<2>().0 {
                    out.push(f16_to_f32(u16::from_le_bytes(chunk)));
                }
            }
            GgufType::Bf16 => {
                for &chunk in bytes.as_chunks::<2>().0 {
                    out.push(bf16_to_f32(u16::from_le_bytes(chunk)));
                }
            }
            GgufType::Q8_0 => {
                for blk in bytes.as_chunks::<Q8_0_BLOCK_BYTES>().0 {
                    let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    for &q in &blk[2..34] {
                        out.push(d * f32::from(q as i8));
                    }
                }
            }
            other => {
                return Err(GgufError::Shape(format!(
                    "tensor '{name}' is quantized ({other:?}); use read_quantized_weight"
                )));
            }
        }
        Ok(Tensor::from_f32(&out, &info.shape, budget)?)
    }

    /// Load a 2D `Q4_K`, `Q6_K`, or `Q8_0` tensor directly into an `ojas_core::QuantizedWeight`.
    pub fn read_quantized_weight(
        &self,
        name: &str,
        budget: &Budget,
    ) -> Result<QuantizedWeight, GgufError> {
        let info = self.tensor_info(name)?;
        if info.shape.len() != 2 {
            return Err(GgufError::Shape(format!(
                "quantized weight '{name}' must be 2D, got {:?}",
                info.shape
            )));
        }
        let (rows, cols) = (info.shape[0], info.shape[1]);
        let bytes = self.tensor_bytes(name)?;

        match info.ggml_type {
            GgufType::Q4K => {
                if !cols.is_multiple_of(QK_K) {
                    return Err(GgufError::Shape(format!(
                        "Q4_K weight '{name}' cols {cols} not divisible by {QK_K}"
                    )));
                }
                let blocks_per_row = cols / QK_K;
                let row_bytes = blocks_per_row * Q4_K_BLOCK_BYTES;
                let words_per_row = row_bytes / 4;
                let mut words = Vec::with_capacity(rows * words_per_row);
                for &chunk in bytes.as_chunks::<4>().0 {
                    words.push(u32::from_le_bytes(chunk));
                }
                let packed = Tensor::from_u32(&words, &[rows, words_per_row], budget)?;
                Ok(QuantizedWeight::from_parts(
                    QuantScheme::GgufQ4K,
                    rows,
                    cols,
                    packed,
                    None,
                    None,
                )?)
            }
            GgufType::Q6K => {
                if !cols.is_multiple_of(QK_K) {
                    return Err(GgufError::Shape(format!(
                        "Q6_K weight '{name}' cols {cols} not divisible by {QK_K}"
                    )));
                }
                let blocks_per_row = cols / QK_K;
                let row_bytes = blocks_per_row * Q6_K_BLOCK_BYTES;
                let words_per_row = row_bytes.div_ceil(4);
                let mut words = vec![0u32; rows * words_per_row];
                for r in 0..rows {
                    let row_slice = &bytes[r * row_bytes..(r + 1) * row_bytes];
                    let dst_row = &mut words[r * words_per_row..(r + 1) * words_per_row];
                    for (bi, &b) in row_slice.iter().enumerate() {
                        dst_row[bi / 4] |= u32::from(b) << ((bi % 4) * 8);
                    }
                }
                let packed = Tensor::from_u32(&words, &[rows, words_per_row], budget)?;
                Ok(QuantizedWeight::from_parts(
                    QuantScheme::GgufQ6K,
                    rows,
                    cols,
                    packed,
                    None,
                    None,
                )?)
            }
            GgufType::Q8_0 => {
                let dense = self.read_tensor_f32(name, budget)?;
                Ok(QuantizedWeight::quantize(
                    &dense,
                    QuantScheme::Int8PerChannel,
                    budget,
                )?)
            }
            other => Err(GgufError::Shape(format!(
                "tensor '{name}' type {other:?} is not a quantized GGUF weight"
            ))),
        }
    }
}

/// Descriptor for encoding a tensor into a GGUF v3 byte stream (for tests/export).
pub struct GgufTensorOut<'a> {
    /// Tensor name.
    pub name: &'a str,
    /// Row-major `[outer, ..., inner]` shape.
    pub shape: &'a [usize],
    /// GGML element or block quantization type.
    pub ggml_type: GgufType,
    /// Raw little-endian tensor payload bytes.
    pub data: &'a [u8],
}

fn write_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_gguf_value(out: &mut Vec<u8>, v: &GgufValue) {
    match v {
        GgufValue::U8(x) => {
            out.extend_from_slice(&0u32.to_le_bytes());
            out.push(*x);
        }
        GgufValue::I8(x) => {
            out.extend_from_slice(&1u32.to_le_bytes());
            out.push(*x as u8);
        }
        GgufValue::U16(x) => {
            out.extend_from_slice(&2u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::I16(x) => {
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::U32(x) => {
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::I32(x) => {
            out.extend_from_slice(&5u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::F32(x) => {
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&x.to_bits().to_le_bytes());
        }
        GgufValue::Bool(x) => {
            out.extend_from_slice(&7u32.to_le_bytes());
            out.push(u8::from(*x));
        }
        GgufValue::String(s) => {
            out.extend_from_slice(&8u32.to_le_bytes());
            write_gguf_str(out, s);
        }
        GgufValue::U64(x) => {
            out.extend_from_slice(&10u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::I64(x) => {
            out.extend_from_slice(&11u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::F64(x) => {
            out.extend_from_slice(&12u32.to_le_bytes());
            out.extend_from_slice(&x.to_bits().to_le_bytes());
        }
        GgufValue::Array(arr) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            // Encode array of U32 or String (extend as needed).
            let elem_type: u32 = match arr.first() {
                Some(GgufValue::String(_)) => 8,
                Some(GgufValue::F32(_)) => 6,
                _ => 4,
            };
            out.extend_from_slice(&elem_type.to_le_bytes());
            out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
            for item in arr {
                match item {
                    GgufValue::String(s) => write_gguf_str(out, s),
                    GgufValue::F32(x) => out.extend_from_slice(&x.to_bits().to_le_bytes()),
                    GgufValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
                    _ => {}
                }
            }
        }
    }
}

/// Encode metadata and tensors into a valid GGUF v3 byte buffer.
pub fn encode_gguf(
    metadata: &[(&str, GgufValue)],
    tensors: &[GgufTensorOut<'_>],
) -> Result<Vec<u8>, GgufError> {
    let mut out = Vec::new();
    out.extend_from_slice(&GGUF_MAGIC);
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (k, v) in metadata {
        write_gguf_str(&mut out, k);
        write_gguf_value(&mut out, v);
    }

    let align = GGUF_DEFAULT_ALIGNMENT;
    let mut rel_offset = 0usize;
    let mut offsets = Vec::with_capacity(tensors.len());
    for t in tensors {
        let want_bytes = t.ggml_type.byte_len(t.shape)?;
        if t.data.len() != want_bytes {
            return Err(GgufError::Shape(format!(
                "tensor '{}' data len {} != expected {}",
                t.name,
                t.data.len(),
                want_bytes
            )));
        }
        offsets.push(rel_offset);
        write_gguf_str(&mut out, t.name);
        out.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
        // GGUF stores dims reversed (innermost first).
        for &d in t.shape.iter().rev() {
            out.extend_from_slice(&(d as u64).to_le_bytes());
        }
        out.extend_from_slice(&(t.ggml_type as u32).to_le_bytes());
        out.extend_from_slice(&(rel_offset as u64).to_le_bytes());
        rel_offset += want_bytes;
        let rem = rel_offset % align;
        if rem != 0 {
            rel_offset += align - rem;
        }
    }

    let rem = out.len() % align;
    if rem != 0 {
        out.resize(out.len() + (align - rem), 0);
    }
    let data_start = out.len();
    for (t, off) in tensors.iter().zip(offsets.iter()) {
        let target = data_start + *off;
        if out.len() < target {
            out.resize(target, 0);
        }
        out.extend_from_slice(t.data);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_core::{quantize_q4_k_block, quantize_q6_k_block};

    #[test]
    fn gguf_round_trip_f32_q4k_q6k_and_malformed_refusal() {
        let budget = Budget::new(16 << 20);
        let f32_vals = [1.0f32, -2.5, 0.25, 3.75];
        let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

        let src_row: [f32; QK_K] = std::array::from_fn(|i| ((i as f32) - 128.0) * 0.01);
        let q4_block = quantize_q4_k_block(&src_row).unwrap();
        let q6_block = quantize_q6_k_block(&src_row).unwrap();

        let encoded = encode_gguf(
            &[
                ("general.architecture", GgufValue::String("llama".into())),
                ("llama.embedding_length", GgufValue::U32(256)),
            ],
            &[
                GgufTensorOut {
                    name: "norm.weight",
                    shape: &[4],
                    ggml_type: GgufType::F32,
                    data: &f32_bytes,
                },
                GgufTensorOut {
                    name: "blk.0.wq.weight",
                    shape: &[1, 256],
                    ggml_type: GgufType::Q4K,
                    data: &q4_block,
                },
                GgufTensorOut {
                    name: "blk.0.wk.weight",
                    shape: &[1, 256],
                    ggml_type: GgufType::Q6K,
                    data: &q6_block,
                },
            ],
        )
        .unwrap();

        let gf = GgufFile::parse(encoded.clone()).unwrap();
        assert_eq!(gf.version(), 3);
        assert_eq!(
            gf.metadata()
                .get("general.architecture")
                .and_then(GgufValue::as_str),
            Some("llama")
        );
        let norm = gf.read_tensor_f32("norm.weight", &budget).unwrap();
        assert_eq!(norm.f32_slice().unwrap(), &f32_vals);

        let wq = gf
            .read_quantized_weight("blk.0.wq.weight", &budget)
            .unwrap();
        assert_eq!(wq.scheme(), QuantScheme::GgufQ4K);
        assert_eq!(wq.rows(), 1);
        assert_eq!(wq.cols(), 256);

        let wk = gf
            .read_quantized_weight("blk.0.wk.weight", &budget)
            .unwrap();
        assert_eq!(wk.scheme(), QuantScheme::GgufQ6K);
        assert_eq!(wk.rows(), 1);
        assert_eq!(wk.cols(), 256);

        // Truncated GGUF must fail closed with Malformed.
        assert!(matches!(
            GgufFile::parse(encoded[..encoded.len() - 10].to_vec()),
            Err(GgufError::Malformed(_))
        ));
    }
}
