//! Safe-Rust GGUF (v2/v3) model reader and fixture writer.
//!
//! Strictly bounds-checked header, metadata, and tensor table parsing with
//! hard caps against malformed counts, oversized strings/arrays, and
//! overlapping or out-of-bounds tensor payloads. Tensor allocations are
//! charged to [`ojas_core::Budget`].

use std::collections::BTreeMap;
use std::path::Path;

use ojas_core::{bf16_to_f32, fp8_e4m3_to_f32, Budget, DType, Tensor};

use crate::error::IoError;
use crate::half::f16_to_f32;
use crate::open::open_regular_file;

/// GGUF 4-byte magic (`"GGUF"`).
pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
/// Default tensor data alignment in bytes.
pub const DEFAULT_GGUF_ALIGNMENT: usize = 32;
/// Hard cap on tensor entries in a single GGUF file.
pub const MAX_GGUF_TENSORS: u64 = 65_536;
/// Hard cap on metadata key-value entries in a single GGUF file.
pub const MAX_GGUF_METADATA: u64 = 65_536;
/// Hard cap on any single GGUF string length in bytes.
pub const MAX_GGUF_STRING_BYTES: u64 = 16 * 1024 * 1024;
/// Hard cap on any single GGUF metadata array length.
pub const MAX_GGUF_ARRAY_LEN: u64 = 1_048_576;
/// Hard cap on tensor rank.
pub const MAX_GGUF_DIMS: u32 = 8;
/// Hard cap on metadata array nesting depth.
const MAX_GGUF_DEPTH: usize = 4;

/// Supported GGUF tensor element types (`ggml_type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GgufDtype {
    /// 32-bit IEEE 754 float (`ggml_type = 0`).
    F32,
    /// 16-bit IEEE 754 float (`ggml_type = 1`).
    F16,
    /// 4-bit block-quantized format (`ggml_type = 2`).
    Q4_0,
    /// 8-bit block-quantized format (`ggml_type = 8`).
    Q8_0,
    /// 16-bit bfloat16 (`ggml_type = 30`).
    Bf16,
    /// 8-bit OCP FP8 E4M3FN (`ggml_type = 39`).
    F8E4m3,
}

impl GgufDtype {
    /// Decode a `ggml_type` u32 discriminant.
    pub fn from_u32(v: u32) -> Result<Self, IoError> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            8 => Ok(Self::Q8_0),
            30 => Ok(Self::Bf16),
            39 => Ok(Self::F8E4m3),
            other => Err(IoError::new(format!(
                "gguf: unsupported ggml_type discriminant {other}"
            ))),
        }
    }

    /// Encode as `ggml_type` u32 discriminant.
    pub const fn to_u32(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q8_0 => 8,
            Self::Bf16 => 30,
            Self::F8E4m3 => 39,
        }
    }

    /// Block size in elements (`1` for unquantized types, `32` for `Q4_0` / `Q8_0`).
    pub const fn block_elements(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 | Self::F8E4m3 => 1,
            Self::Q4_0 | Self::Q8_0 => 32,
        }
    }

    /// Bytes per block (`4`, `2`, `1`, `18` for `Q4_0`, `34` for `Q8_0`).
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::F8E4m3 => 1,
            Self::Q4_0 => 18, // 2-byte f16 scale + 16 bytes (32 x 4-bit)
            Self::Q8_0 => 34, // 2-byte f16 scale + 32 bytes (32 x i8)
        }
    }

    /// Compute exact byte length for `num_elements`, checking block divisibility.
    pub fn byte_len(self, num_elements: usize) -> Result<usize, IoError> {
        let be = self.block_elements();
        if !num_elements.is_multiple_of(be) {
            return Err(IoError::new(format!(
                "gguf: element count {num_elements} is not a multiple of {self:?} block size {be}"
            )));
        }
        (num_elements / be)
            .checked_mul(self.block_bytes())
            .ok_or_else(|| IoError::new("gguf: tensor byte length overflows usize"))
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
    /// 32-bit float.
    F32(f32),
    /// Boolean value.
    Bool(bool),
    /// UTF-8 string.
    String(String),
    /// Homogeneous array of metadata values.
    Array(Vec<GgufValue>),
    /// Unsigned 64-bit integer.
    U64(u64),
    /// Signed 64-bit integer.
    I64(i64),
    /// 64-bit float.
    F64(f64),
}

impl GgufValue {
    fn type_id(&self) -> u32 {
        match self {
            Self::U8(_) => 0,
            Self::I8(_) => 1,
            Self::U16(_) => 2,
            Self::I16(_) => 3,
            Self::U32(_) => 4,
            Self::I32(_) => 5,
            Self::F32(_) => 6,
            Self::Bool(_) => 7,
            Self::String(_) => 8,
            Self::Array(_) => 9,
            Self::U64(_) => 10,
            Self::I64(_) => 11,
            Self::F64(_) => 12,
        }
    }

    /// Read as `u32` if `U32` or `U64` fitting in `u32`.
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::U64(v) => u32::try_from(v).ok(),
            _ => None,
        }
    }

    /// Read as `&str` if `String`.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }
}

/// Metadata for one tensor in a parsed [`GgufFile`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufTensorInfo {
    /// Tensor name.
    pub name: String,
    /// Row-major shape (`[outer, ..., inner]`), converted from GGUF's inner-first `ne`.
    pub shape: Vec<usize>,
    /// Stored GGUF element type.
    pub dtype: GgufDtype,
    /// Byte offset relative to the start of the tensor data section.
    pub offset: u64,
    /// Exact payload length in bytes.
    pub byte_len: usize,
}

/// A parsed, bounds-checked GGUF v2/v3 file.
pub struct GgufFile {
    version: u32,
    alignment: usize,
    metadata: BTreeMap<String, GgufValue>,
    tensors: Vec<GgufTensorInfo>,
    index: BTreeMap<String, usize>,
    data_start: usize,
    raw: Vec<u8>,
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], IoError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| IoError::new("gguf: cursor offset overflow"))?;
        if end > self.bytes.len() {
            return Err(IoError::new(format!(
                "gguf: unexpected EOF at byte {} (needed {n} bytes, len {})",
                self.pos,
                self.bytes.len()
            )));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, IoError> {
        Ok(self.take(1)?[0])
    }

    fn i8(&mut self) -> Result<i8, IoError> {
        Ok(self.take(1)?[0] as i8)
    }

    fn u16(&mut self) -> Result<u16, IoError> {
        let b: [u8; 2] = self.take(2)?.try_into().unwrap();
        Ok(u16::from_le_bytes(b))
    }

    fn i16(&mut self) -> Result<i16, IoError> {
        let b: [u8; 2] = self.take(2)?.try_into().unwrap();
        Ok(i16::from_le_bytes(b))
    }

    fn u32(&mut self) -> Result<u32, IoError> {
        let b: [u8; 4] = self.take(4)?.try_into().unwrap();
        Ok(u32::from_le_bytes(b))
    }

    fn i32(&mut self) -> Result<i32, IoError> {
        let b: [u8; 4] = self.take(4)?.try_into().unwrap();
        Ok(i32::from_le_bytes(b))
    }

    fn u64(&mut self) -> Result<u64, IoError> {
        let b: [u8; 8] = self.take(8)?.try_into().unwrap();
        Ok(u64::from_le_bytes(b))
    }

    fn i64(&mut self) -> Result<i64, IoError> {
        let b: [u8; 8] = self.take(8)?.try_into().unwrap();
        Ok(i64::from_le_bytes(b))
    }

    fn f32(&mut self) -> Result<f32, IoError> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn f64(&mut self) -> Result<f64, IoError> {
        Ok(f64::from_bits(self.u64()?))
    }

    fn string(&mut self) -> Result<String, IoError> {
        let len = self.u64()?;
        if len > MAX_GGUF_STRING_BYTES {
            return Err(IoError::refusal(format!(
                "gguf: string length {len} exceeds cap {MAX_GGUF_STRING_BYTES}"
            )));
        }
        let n = usize::try_from(len)
            .map_err(|_| IoError::new("gguf: string length overflows usize"))?;
        let raw = self.take(n)?;
        std::str::from_utf8(raw)
            .map(str::to_owned)
            .map_err(|e| IoError::new(format!("gguf: invalid UTF-8 string: {e}")))
    }

    fn value(&mut self, ty: u32, depth: usize) -> Result<GgufValue, IoError> {
        if depth > MAX_GGUF_DEPTH {
            return Err(IoError::refusal(format!(
                "gguf: metadata array nesting exceeds depth cap {MAX_GGUF_DEPTH}"
            )));
        }
        match ty {
            0 => Ok(GgufValue::U8(self.u8()?)),
            1 => Ok(GgufValue::I8(self.i8()?)),
            2 => Ok(GgufValue::U16(self.u16()?)),
            3 => Ok(GgufValue::I16(self.i16()?)),
            4 => Ok(GgufValue::U32(self.u32()?)),
            5 => Ok(GgufValue::I32(self.i32()?)),
            6 => Ok(GgufValue::F32(self.f32()?)),
            7 => match self.u8()? {
                0 => Ok(GgufValue::Bool(false)),
                1 => Ok(GgufValue::Bool(true)),
                other => Err(IoError::new(format!("gguf: invalid bool byte {other}"))),
            },
            8 => Ok(GgufValue::String(self.string()?)),
            9 => {
                let elem_ty = self.u32()?;
                let len = self.u64()?;
                if len > MAX_GGUF_ARRAY_LEN {
                    return Err(IoError::refusal(format!(
                        "gguf: array length {len} exceeds cap {MAX_GGUF_ARRAY_LEN}"
                    )));
                }
                let n = usize::try_from(len)
                    .map_err(|_| IoError::new("gguf: array length overflows usize"))?;
                let mut out = Vec::with_capacity(n.min(1024));
                for _ in 0..n {
                    out.push(self.value(elem_ty, depth + 1)?);
                }
                Ok(GgufValue::Array(out))
            }
            10 => Ok(GgufValue::U64(self.u64()?)),
            11 => Ok(GgufValue::I64(self.i64()?)),
            12 => Ok(GgufValue::F64(self.f64()?)),
            other => Err(IoError::new(format!(
                "gguf: unsupported metadata value type {other}"
            ))),
        }
    }
}

fn align_up(offset: usize, alignment: usize) -> Result<usize, IoError> {
    let rem = offset % alignment;
    if rem == 0 {
        Ok(offset)
    } else {
        offset
            .checked_add(alignment - rem)
            .ok_or_else(|| IoError::new("gguf: aligned offset overflows usize"))
    }
}

impl GgufFile {
    /// Parse a GGUF v2/v3 byte buffer, validating header, metadata, and every
    /// tensor's byte range before returning.
    pub fn parse(bytes: Vec<u8>) -> Result<Self, IoError> {
        let mut cur = Cursor::new(&bytes);
        let magic = cur.take(4)?;
        if magic != GGUF_MAGIC {
            return Err(IoError::new(format!(
                "gguf: invalid magic {:?} (expected {:?})",
                magic, GGUF_MAGIC
            )));
        }
        let version = cur.u32()?;
        if !matches!(version, 2 | 3) {
            return Err(IoError::new(format!(
                "gguf: unsupported version {version} (expected 2 or 3)"
            )));
        }
        let tensor_count = cur.u64()?;
        if tensor_count > MAX_GGUF_TENSORS {
            return Err(IoError::refusal(format!(
                "gguf: tensor_count {tensor_count} exceeds cap {MAX_GGUF_TENSORS}"
            )));
        }
        let kv_count = cur.u64()?;
        if kv_count > MAX_GGUF_METADATA {
            return Err(IoError::refusal(format!(
                "gguf: metadata_kv_count {kv_count} exceeds cap {MAX_GGUF_METADATA}"
            )));
        }

        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count {
            let key = cur.string()?;
            let ty = cur.u32()?;
            let val = cur.value(ty, 0)?;
            if metadata.insert(key.clone(), val).is_some() {
                return Err(IoError::new(format!(
                    "gguf: duplicate metadata key `{key}`"
                )));
            }
        }

        let alignment = match metadata.get("general.alignment") {
            Some(v) => {
                let a = v
                    .as_u32()
                    .ok_or_else(|| IoError::new("gguf: general.alignment is not a u32"))?
                    as usize;
                if a == 0 || !a.is_power_of_two() || a > 65_536 {
                    return Err(IoError::new(format!(
                        "gguf: invalid general.alignment {a} (must be power of two in 1..=65536)"
                    )));
                }
                a
            }
            None => DEFAULT_GGUF_ALIGNMENT,
        };

        let mut tensors = Vec::with_capacity((tensor_count as usize).min(1024));
        let mut index = BTreeMap::new();
        for i in 0..(tensor_count as usize) {
            let name = cur.string()?;
            if name.is_empty() {
                return Err(IoError::new("gguf: empty tensor name"));
            }
            let n_dims = cur.u32()?;
            if n_dims == 0 || n_dims > MAX_GGUF_DIMS {
                return Err(IoError::new(format!(
                    "gguf: tensor `{name}` rank {n_dims} outside 1..={MAX_GGUF_DIMS}"
                )));
            }
            let mut ne = Vec::with_capacity(n_dims as usize);
            let mut num_elements = 1usize;
            for _ in 0..n_dims {
                let d_u64 = cur.u64()?;
                let d = usize::try_from(d_u64).map_err(|_| {
                    IoError::new(format!("gguf: tensor `{name}` dim {d_u64} overflows usize"))
                })?;
                if d == 0 {
                    return Err(IoError::new(format!(
                        "gguf: tensor `{name}` has zero-length dimension"
                    )));
                }
                num_elements = num_elements.checked_mul(d).ok_or_else(|| {
                    IoError::new(format!("gguf: tensor `{name}` element count overflows"))
                })?;
                ne.push(d);
            }
            // GGUF stores dimensions inner-first (`ne[0]` is fastest-varying); reverse to row-major.
            ne.reverse();
            let dtype = GgufDtype::from_u32(cur.u32()?)?;
            let offset = cur.u64()?;
            if !offset.is_multiple_of(alignment as u64) {
                return Err(IoError::new(format!(
                    "gguf: tensor `{name}` offset {offset} is not aligned to {alignment}"
                )));
            }
            let byte_len = dtype.byte_len(num_elements)?;
            if index.insert(name.clone(), i).is_some() {
                return Err(IoError::new(format!(
                    "gguf: duplicate tensor name `{name}`"
                )));
            }
            tensors.push(GgufTensorInfo {
                name,
                shape: ne,
                dtype,
                offset,
                byte_len,
            });
        }

        let data_start = align_up(cur.pos, alignment)?;
        if data_start > bytes.len() {
            return Err(IoError::new(format!(
                "gguf: padded data_start {data_start} exceeds file length {}",
                bytes.len()
            )));
        }
        let data_len = bytes.len() - data_start;
        for info in &tensors {
            let start = usize::try_from(info.offset).map_err(|_| {
                IoError::new(format!("gguf: tensor `{}` offset overflows", info.name))
            })?;
            let end = start.checked_add(info.byte_len).ok_or_else(|| {
                IoError::new(format!("gguf: tensor `{}` end offset overflows", info.name))
            })?;
            if end > data_len {
                return Err(IoError::new(format!(
                    "gguf: tensor `{}` range {start}..{end} exceeds data section length {data_len}",
                    info.name
                )));
            }
        }

        Ok(Self {
            version,
            alignment,
            metadata,
            tensors,
            index,
            data_start,
            raw: bytes,
        })
    }

    /// Open a regular GGUF file (refusing symlinks) and parse it.
    pub fn open(path: &Path) -> Result<Self, IoError> {
        use std::io::Read;
        let (mut file, _len) = open_regular_file(path)?;
        let mut buf = Vec::new();
        file.read_to_end(&mut buf)
            .map_err(|e| IoError::io(format!("reading GGUF {}: {e}", path.display()), e))?;
        Self::parse(buf)
    }

    /// GGUF format version (2 or 3).
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Tensor data alignment in bytes.
    pub fn alignment(&self) -> usize {
        self.alignment
    }

    /// Parsed key-value metadata map.
    pub fn metadata(&self) -> &BTreeMap<String, GgufValue> {
        &self.metadata
    }

    /// All tensor descriptors in file order.
    pub fn tensors(&self) -> &[GgufTensorInfo] {
        &self.tensors
    }

    /// Look up one tensor descriptor by name.
    pub fn tensor_info(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    fn tensor_bytes(&self, info: &GgufTensorInfo) -> &[u8] {
        let start = self.data_start + info.offset as usize;
        &self.raw[start..start + info.byte_len]
    }

    /// Decode tensor `name` into a `Budget`-charged `DType::F32` [`Tensor`].
    /// Supports `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, and `F8E4m3`.
    pub fn read_tensor_f32(&self, name: &str, budget: &Budget) -> Result<Tensor, IoError> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| IoError::new(format!("gguf: missing tensor `{name}`")))?;
        let raw = self.tensor_bytes(info);
        let n: usize = info.shape.iter().product();
        let mut out = Vec::with_capacity(n);
        match info.dtype {
            GgufDtype::F32 => {
                for &chunk in raw.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(chunk));
                }
            }
            GgufDtype::F16 => {
                for &chunk in raw.as_chunks::<2>().0 {
                    out.push(f16_to_f32(u16::from_le_bytes(chunk)));
                }
            }
            GgufDtype::Bf16 => {
                for &chunk in raw.as_chunks::<2>().0 {
                    out.push(bf16_to_f32(u16::from_le_bytes(chunk)));
                }
            }
            GgufDtype::F8E4m3 => {
                for &b in raw {
                    out.push(fp8_e4m3_to_f32(b));
                }
            }
            GgufDtype::Q4_0 => {
                // Each 18-byte block: f16 scale d, followed by 16 bytes of 4-bit nibbles.
                // GGML Q4_0 layout: first 16 elements are low nibbles - 8, next 16 are high nibbles - 8.
                for blk in raw.as_chunks::<18>().0 {
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let qs = &blk[2..18];
                    for &byte in qs {
                        let lo = (byte & 0x0F) as i32 - 8;
                        out.push((lo as f32) * d);
                    }
                    for &byte in qs {
                        let hi = ((byte >> 4) & 0x0F) as i32 - 8;
                        out.push((hi as f32) * d);
                    }
                }
            }
            GgufDtype::Q8_0 => {
                // Each 34-byte block: f16 scale d, followed by 32 signed i8 values.
                for blk in raw.as_chunks::<34>().0 {
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    for &q in &blk[2..34] {
                        out.push((q as i8 as f32) * d);
                    }
                }
            }
        }
        Tensor::from_f32(&out, &info.shape, budget)
            .map_err(|e| IoError::core(format!("gguf: allocating tensor `{name}`"), e))
    }

    /// Load tensor `name` in its native `DType` (`F32`, `Bf16`, or `Fp8E4m3`),
    /// charged to `budget`.
    pub fn read_tensor_native(&self, name: &str, budget: &Budget) -> Result<Tensor, IoError> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| IoError::new(format!("gguf: missing tensor `{name}`")))?;
        let raw = self.tensor_bytes(info);
        match info.dtype {
            GgufDtype::F32 => self.read_tensor_f32(name, budget),
            GgufDtype::Bf16 => {
                let bits: Vec<u16> = raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| u16::from_le_bytes(c))
                    .collect();
                Tensor::from_bf16_bits(&bits, &info.shape, budget)
                    .map_err(|e| IoError::core(format!("gguf: allocating bf16 `{name}`"), e))
            }
            GgufDtype::F8E4m3 => Tensor::from_fp8_bits(raw, &info.shape, budget)
                .map_err(|e| IoError::core(format!("gguf: allocating fp8 `{name}`"), e)),
            other => Err(IoError::new(format!(
                "gguf: tensor `{name}` dtype {other:?} has no native ojas DType; use read_tensor_f32"
            ))),
        }
    }

    /// Load every tensor in the file as `F32`, charged to `budget`.
    pub fn read_all_f32(&self, budget: &Budget) -> Result<BTreeMap<String, Tensor>, IoError> {
        let mut out = BTreeMap::new();
        for info in &self.tensors {
            let t = self.read_tensor_f32(&info.name, budget)?;
            debug_assert_eq!(t.dtype(), DType::F32);
            out.insert(info.name.clone(), t);
        }
        Ok(out)
    }
}

/// One tensor entry for [`encode_gguf`].
pub struct GgufTensorOut<'a> {
    /// Tensor name.
    pub name: &'a str,
    /// Row-major shape (`[outer, ..., inner]`).
    pub shape: &'a [usize],
    /// GGUF element type.
    pub dtype: GgufDtype,
    /// Raw little-endian tensor payload bytes.
    pub data: &'a [u8],
}

fn write_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_gguf_val(out: &mut Vec<u8>, v: &GgufValue) -> Result<(), IoError> {
    match v {
        GgufValue::U8(x) => out.push(*x),
        GgufValue::I8(x) => out.push(*x as u8),
        GgufValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F32(x) => out.extend_from_slice(&x.to_bits().to_le_bytes()),
        GgufValue::Bool(x) => out.push(u8::from(*x)),
        GgufValue::String(s) => write_gguf_str(out, s),
        GgufValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F64(x) => out.extend_from_slice(&x.to_bits().to_le_bytes()),
        GgufValue::Array(items) => {
            let elem_ty = items.first().map_or(4u32, GgufValue::type_id);
            out.extend_from_slice(&elem_ty.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                if item.type_id() != elem_ty {
                    return Err(IoError::new("gguf: heterogeneous array in encode_gguf"));
                }
                write_gguf_val(out, item)?;
            }
        }
    }
    Ok(())
}

/// Encode a valid GGUF v2 or v3 byte buffer with 32-byte aligned tensor payloads.
pub fn encode_gguf(
    version: u32,
    metadata: &[(&str, GgufValue)],
    tensors: &[GgufTensorOut<'_>],
) -> Result<Vec<u8>, IoError> {
    if !matches!(version, 2 | 3) {
        return Err(IoError::new(format!(
            "gguf: encode_gguf only supports versions 2 and 3, got {version}"
        )));
    }
    let alignment = DEFAULT_GGUF_ALIGNMENT;
    let mut out = Vec::new();
    out.extend_from_slice(GGUF_MAGIC);
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(metadata.len() as u64).to_le_bytes());

    for (k, v) in metadata {
        write_gguf_str(&mut out, k);
        out.extend_from_slice(&v.type_id().to_le_bytes());
        write_gguf_val(&mut out, v)?;
    }

    // Compute aligned relative offsets and validate payload lengths.
    let mut rel_offsets = Vec::with_capacity(tensors.len());
    let mut cur_rel = 0usize;
    for t in tensors {
        if t.shape.is_empty() || t.shape.contains(&0) {
            return Err(IoError::new(format!(
                "gguf: tensor `{}` has invalid shape {:?}",
                t.name, t.shape
            )));
        }
        let n: usize = t.shape.iter().product();
        let expected_bytes = t.dtype.byte_len(n)?;
        if t.data.len() != expected_bytes {
            return Err(IoError::new(format!(
                "gguf: tensor `{}` data length {} != expected {expected_bytes}",
                t.name,
                t.data.len()
            )));
        }
        rel_offsets.push(cur_rel);
        cur_rel = align_up(cur_rel + expected_bytes, alignment)?;
    }

    for (t, &rel) in tensors.iter().zip(&rel_offsets) {
        write_gguf_str(&mut out, t.name);
        out.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
        // Write inner-first (`ne[0]` fastest-varying).
        for &d in t.shape.iter().rev() {
            out.extend_from_slice(&(d as u64).to_le_bytes());
        }
        out.extend_from_slice(&t.dtype.to_u32().to_le_bytes());
        out.extend_from_slice(&(rel as u64).to_le_bytes());
    }

    let data_start = align_up(out.len(), alignment)?;
    out.resize(data_start, 0);
    for (t, &rel) in tensors.iter().zip(&rel_offsets) {
        let target = data_start + rel;
        if out.len() < target {
            out.resize(target, 0);
        }
        out.extend_from_slice(t.data);
    }
    Ok(out)
}
