//! Pure-Rust ONNX protobuf wire-format model reader and fixture writer.
//!
//! Parses `ModelProto` -> `GraphProto` -> `TensorProto` initializers with zero
//! external dependencies and `#![forbid(unsafe_code)]`, enforcing strict wire
//! bounds, recursion limits, and [`ojas_core::Budget`] accounting.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

use ojas_core::{bf16_to_f32, fp8_e4m3_to_f32, Budget, DType, Scratch, Tensor};

use crate::error::IoError;
use crate::half::f16_to_f32;
use crate::open::open_nofollow;
use crate::posread::{read_at, read_exact_at};

/// Hard cap on total ONNX descriptor/header bytes retained in memory while
/// scanning `ModelProto` / `GraphProto` / `TensorProto` metadata.
pub const MAX_ONNX_HEADER_BYTES: u64 = 64 * 1024 * 1024;
/// Hard cap on initializer tensors in one ONNX graph.
pub const MAX_ONNX_INITIALIZERS: usize = 65_536;
/// Hard cap on tensor rank.
pub const MAX_ONNX_DIMS: usize = 8;
/// Hard cap on protobuf message nesting depth.
const MAX_PROTO_DEPTH: usize = 16;
/// Stack buffer size for streaming protobuf scans and tensor reads.
const ONNX_STREAM_BUF_BYTES: usize = 8 * 1024;

/// Supported ONNX `TensorProto.DataType` values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OnnxDtype {
    /// `FLOAT = 1`
    F32,
    /// `INT32 = 6`
    I32,
    /// `INT64 = 7`
    I64,
    /// `FLOAT16 = 10`
    F16,
    /// `UINT32 = 12`
    U32,
    /// `BFLOAT16 = 16`
    Bf16,
    /// `FLOAT8E4M3FN = 17`
    Fp8E4m3,
}

impl OnnxDtype {
    /// Decode an ONNX `TensorProto.DataType` discriminant.
    pub fn from_i32(v: i32) -> Result<Self, IoError> {
        match v {
            1 => Ok(Self::F32),
            6 => Ok(Self::I32),
            7 => Ok(Self::I64),
            10 => Ok(Self::F16),
            12 => Ok(Self::U32),
            16 => Ok(Self::Bf16),
            17 => Ok(Self::Fp8E4m3),
            other => Err(IoError::new(format!(
                "onnx: unsupported TensorProto data_type {other}"
            ))),
        }
    }

    /// Encode as an ONNX `TensorProto.DataType` discriminant.
    pub const fn to_i32(self) -> i32 {
        match self {
            Self::F32 => 1,
            Self::I32 => 6,
            Self::I64 => 7,
            Self::F16 => 10,
            Self::U32 => 12,
            Self::Bf16 => 16,
            Self::Fp8E4m3 => 17,
        }
    }

    /// Size of one element in bytes.
    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::I64 => 8,
            Self::F16 | Self::Bf16 => 2,
            Self::Fp8E4m3 => 1,
        }
    }
}

/// Summary metadata for one initializer in an [`OnnxModel`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnnxTensorInfo {
    /// Initializer name.
    pub name: String,
    /// Tensor shape dimensions.
    pub shape: Vec<usize>,
    /// ONNX element dtype.
    pub dtype: OnnxDtype,
}

enum OnnxSource {
    Memory(Vec<u8>),
    File(File),
}

impl OnnxSource {
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), IoError> {
        match self {
            Self::Memory(bytes) => {
                let start = usize::try_from(offset)
                    .map_err(|_| IoError::new("onnx: payload offset overflows usize"))?;
                let end = start
                    .checked_add(dst.len())
                    .ok_or_else(|| IoError::new("onnx: payload range overflows usize"))?;
                if end > bytes.len() {
                    return Err(IoError::new(format!(
                        "onnx: payload range {start}..{end} exceeds buffer length {}",
                        bytes.len()
                    )));
                }
                dst.copy_from_slice(&bytes[start..end]);
                Ok(())
            }
            Self::File(file) => read_exact_at(file, dst, offset).map_err(|e| {
                IoError::io(
                    format!("onnx: reading tensor bytes at offset {offset}: {e}"),
                    e,
                )
            }),
        }
    }

    fn stream_slice(&self, offset: u64, len: u64) -> Result<Option<&[u8]>, IoError> {
        match self {
            Self::Memory(bytes) => {
                let start = usize::try_from(offset)
                    .map_err(|_| IoError::new("onnx: payload offset overflows usize"))?;
                let n = usize::try_from(len)
                    .map_err(|_| IoError::new("onnx: payload length overflows usize"))?;
                let end = start
                    .checked_add(n)
                    .ok_or_else(|| IoError::new("onnx: payload range overflows usize"))?;
                if end > bytes.len() {
                    return Err(IoError::new(format!(
                        "onnx: payload range {start}..{end} exceeds buffer length {}",
                        bytes.len()
                    )));
                }
                Ok(Some(&bytes[start..end]))
            }
            Self::File(_) => Ok(None),
        }
    }
}

enum PayloadRef {
    /// Raw little-endian bytes at `(offset, len)` in `OnnxSource`.
    RawRange { offset: u64, len: u64 },
    /// One or more spans of raw little-endian `f32` bytes (field 4).
    FloatSpans(Vec<(u64, u64)>),
    /// One or more spans of varint-encoded `i32` values (field 5).
    Int32VarintSpans(Vec<(u64, u64)>),
    /// Varint-encoded `i64` values (field 7); validated at parse time.
    Int64Varint,
}

struct StoredInitializer {
    info: OnnxTensorInfo,
    payload: PayloadRef,
}

/// A parsed, bounds-checked ONNX model containing its graph metadata and
/// initializer weight descriptors.
pub struct OnnxModel {
    ir_version: i64,
    producer_name: String,
    graph_name: String,
    opset_imports: Vec<(String, i64)>,
    initializers: Vec<StoredInitializer>,
    index: BTreeMap<String, usize>,
    source: OnnxSource,
}

enum StreamBacking<'a> {
    Slice(&'a [u8]),
    File {
        file: &'a File,
        buf: Box<[u8; ONNX_STREAM_BUF_BYTES]>,
        buf_start: u64,
        buf_len: usize,
    },
}

struct ProtoStream<'a> {
    backing: StreamBacking<'a>,
    pos: u64,
    limit: u64,
    header_bytes: u64,
    max_header_bytes: u64,
}

impl<'a> ProtoStream<'a> {
    fn from_slice(buf: &'a [u8], max_header_bytes: u64) -> Self {
        Self {
            backing: StreamBacking::Slice(buf),
            pos: 0,
            limit: buf.len() as u64,
            header_bytes: 0,
            max_header_bytes,
        }
    }

    fn from_file(file: &'a File, len: u64, max_header_bytes: u64) -> Self {
        Self {
            backing: StreamBacking::File {
                file,
                buf: Box::new([0u8; ONNX_STREAM_BUF_BYTES]),
                buf_start: 0,
                buf_len: 0,
            },
            pos: 0,
            limit: len,
            header_bytes: 0,
            max_header_bytes,
        }
    }

    fn from_source(source: &'a OnnxSource) -> Self {
        match source {
            OnnxSource::Memory(bytes) => Self::from_slice(bytes, u64::MAX),
            OnnxSource::File(file) => Self::from_file(file, u64::MAX, u64::MAX),
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.limit
    }

    fn charge_header(&mut self, bytes: u64) -> Result<(), IoError> {
        let next = self
            .header_bytes
            .checked_add(bytes)
            .ok_or_else(|| IoError::refusal("onnx: header byte count overflows u64"))?;
        if next > self.max_header_bytes {
            return Err(IoError::refusal(format!(
                "onnx: header size {next} exceeds cap {}",
                self.max_header_bytes
            )));
        }
        self.header_bytes = next;
        Ok(())
    }

    fn read_byte(&mut self) -> Result<u8, IoError> {
        if self.pos >= self.limit {
            return Err(IoError::new(format!(
                "onnx: truncated protobuf payload at byte {} (needed 1, len {})",
                self.pos, self.limit
            )));
        }
        let b = match &mut self.backing {
            StreamBacking::Slice(s) => s[self.pos as usize],
            StreamBacking::File {
                file,
                buf,
                buf_start,
                buf_len,
            } => {
                let buf_end = buf_start.saturating_add(*buf_len as u64);
                if self.pos < *buf_start || self.pos >= buf_end {
                    let max_read = (self.limit - self.pos).min(buf.len() as u64) as usize;
                    let n = read_at(file, &mut buf[..max_read], self.pos).map_err(|e| {
                        IoError::io(format!("onnx: reading byte at {}: {e}", self.pos), e)
                    })?;
                    if n == 0 {
                        return Err(IoError::new(format!(
                            "onnx: truncated protobuf payload at byte {} (needed 1, len {})",
                            self.pos, self.limit
                        )));
                    }
                    *buf_start = self.pos;
                    *buf_len = n;
                }
                buf[(self.pos - *buf_start) as usize]
            }
        };
        self.pos += 1;
        Ok(b)
    }

    fn skip_bytes(&mut self, n: u64) -> Result<u64, IoError> {
        let start = self.pos;
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| IoError::new("onnx: protobuf offset overflow"))?;
        if end > self.limit {
            return Err(IoError::new(format!(
                "onnx: truncated protobuf payload at byte {} (needed {n}, len {})",
                self.pos, self.limit
            )));
        }
        self.pos = end;
        Ok(start)
    }

    fn read_exact_bytes(&mut self, dst: &mut [u8]) -> Result<(), IoError> {
        let n = u64::try_from(dst.len())
            .map_err(|_| IoError::new("onnx: read length overflows u64"))?;
        let start = self.skip_bytes(n)?;
        match &self.backing {
            StreamBacking::Slice(s) => {
                let s_idx = start as usize;
                dst.copy_from_slice(&s[s_idx..s_idx + dst.len()]);
                Ok(())
            }
            StreamBacking::File { file, .. } => read_exact_at(file, dst, start).map_err(|e| {
                if e.kind() == std::io::ErrorKind::UnexpectedEof {
                    IoError::new(format!(
                        "onnx: truncated protobuf payload at byte {start} (needed {n}, len {})",
                        self.limit
                    ))
                } else {
                    IoError::io(format!("onnx: reading bytes at {start}: {e}"), e)
                }
            }),
        }
    }

    fn varint(&mut self) -> Result<u64, IoError> {
        let mut out = 0u64;
        let mut shift = 0u32;
        for _ in 0..10 {
            let b = self.read_byte()?;
            let low = u64::from(b & 0x7F);
            if shift == 63 && low > 1 {
                return Err(IoError::new("onnx: varint overflows u64"));
            }
            out |= low << shift;
            if (b & 0x80) == 0 {
                return Ok(out);
            }
            shift += 7;
        }
        Err(IoError::new("onnx: varint exceeds 10 bytes"))
    }

    fn tag(&mut self) -> Result<(u32, u8), IoError> {
        let v = self.varint()?;
        let wire = (v & 7) as u8;
        let field = u32::try_from(v >> 3)
            .map_err(|_| IoError::new("onnx: protobuf field number overflows u32"))?;
        if field == 0 {
            return Err(IoError::new("onnx: invalid protobuf field number 0"));
        }
        Ok((field, wire))
    }

    /// Read a length-delimited field's `(offset, len)` and advance `pos` past it
    /// without reading or copying its payload bytes.
    fn bytes_span(&mut self) -> Result<(u64, u64), IoError> {
        let len = self.varint()?;
        let start = self.skip_bytes(len)?;
        Ok((start, len))
    }

    /// Read a length-delimited UTF-8 string, checking the header cap and message
    /// bounds BEFORE allocating.
    fn string(&mut self) -> Result<String, IoError> {
        let len = self.varint()?;
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| IoError::new("onnx: protobuf offset overflow"))?;
        if end > self.limit {
            return Err(IoError::new(format!(
                "onnx: truncated protobuf payload at byte {} (needed {len}, len {})",
                self.pos, self.limit
            )));
        }
        self.charge_header(len)?;
        let n = usize::try_from(len)
            .map_err(|_| IoError::new("onnx: length-delimited field overflows usize"))?;
        let mut raw = Vec::new();
        raw.try_reserve_exact(n)
            .map_err(|_| IoError::new(format!("onnx: string allocation of {n} bytes refused")))?;
        raw.resize(n, 0);
        self.read_exact_bytes(&mut raw)?;
        String::from_utf8(raw).map_err(|e| IoError::new(format!("onnx: invalid UTF-8 string: {e}")))
    }

    fn skip(&mut self, wire: u8) -> Result<(), IoError> {
        match wire {
            0 => {
                let _ = self.varint()?;
                Ok(())
            }
            1 => {
                let _ = self.skip_bytes(8)?;
                Ok(())
            }
            2 => {
                let _ = self.bytes_span()?;
                Ok(())
            }
            5 => {
                let _ = self.skip_bytes(4)?;
                Ok(())
            }
            other => Err(IoError::new(format!(
                "onnx: unsupported protobuf wire type {other}"
            ))),
        }
    }

    /// Run `f` scoped to the next length-delimited sub-message without copying.
    fn with_submessage<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, IoError>,
    ) -> Result<T, IoError> {
        let len = self.varint()?;
        let sub_end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| IoError::new("onnx: protobuf offset overflow"))?;
        if sub_end > self.limit {
            return Err(IoError::new(format!(
                "onnx: truncated protobuf payload at byte {} (needed {len}, len {})",
                self.pos, self.limit
            )));
        }
        let saved_limit = self.limit;
        self.limit = sub_end;
        let res = f(self);
        self.limit = saved_limit;
        let out = res?;
        self.pos = sub_end;
        Ok(out)
    }
}

fn parse_opset(r: &mut ProtoStream<'_>) -> Result<(String, i64), IoError> {
    let mut domain = String::new();
    let mut version = 0i64;
    while !r.is_eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 2) => domain = r.string()?,
            (2, 0) => version = r.varint()? as i64,
            (_, w) => r.skip(w)?,
        }
    }
    r.charge_header(16)?;
    Ok((domain, version))
}

fn parse_tensor_proto(r: &mut ProtoStream<'_>) -> Result<StoredInitializer, IoError> {
    let mut dims: Vec<usize> = Vec::new();
    let mut data_type: Option<i32> = None;
    let mut name = String::new();
    let mut raw_data: Option<(u64, u64)> = None;
    let mut float_spans: Vec<(u64, u64)> = Vec::new();
    let mut float_count: usize = 0;
    let mut int32_spans: Vec<(u64, u64)> = Vec::new();
    let mut int32_count: usize = 0;
    let mut int64_count: usize = 0;
    let mut data_location: i64 = 0;

    while !r.is_eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            // dims: repeated int64 (packed or unpacked)
            (1, 0) => {
                if dims.len() >= MAX_ONNX_DIMS {
                    return Err(IoError::new(format!(
                        "onnx: TensorProto rank exceeds cap {MAX_ONNX_DIMS}"
                    )));
                }
                let d = r.varint()? as i64;
                if d <= 0 {
                    return Err(IoError::new(format!(
                        "onnx: TensorProto dim {d} must be positive"
                    )));
                }
                r.charge_header(8)?;
                dims.push(usize::try_from(d).map_err(|_| IoError::new("onnx: dim overflow"))?);
            }
            (1, 2) => {
                r.with_submessage(|pr| {
                    while !pr.is_eof() {
                        if dims.len() >= MAX_ONNX_DIMS {
                            return Err(IoError::new(format!(
                                "onnx: TensorProto rank exceeds cap {MAX_ONNX_DIMS}"
                            )));
                        }
                        let d = pr.varint()? as i64;
                        if d <= 0 {
                            return Err(IoError::new(format!(
                                "onnx: TensorProto packed dim {d} must be positive"
                            )));
                        }
                        pr.charge_header(8)?;
                        dims.push(
                            usize::try_from(d).map_err(|_| IoError::new("onnx: dim overflow"))?,
                        );
                    }
                    Ok(())
                })?;
            }
            (2, 0) => data_type = Some(r.varint()? as i32),
            // float_data (field 4): fixed32 or packed fixed32 — record spans without copying.
            (4, 5) => {
                let start = r.skip_bytes(4)?;
                r.charge_header(16)?;
                float_spans.push((start, 4));
                float_count = float_count
                    .checked_add(1)
                    .ok_or_else(|| IoError::new("onnx: float_data count overflow"))?;
            }
            (4, 2) => {
                let (start, len) = r.bytes_span()?;
                if !len.is_multiple_of(4) {
                    return Err(IoError::new("onnx: packed float_data not 4-byte aligned"));
                }
                let elems = usize::try_from(len / 4)
                    .map_err(|_| IoError::new("onnx: float_data count overflow"))?;
                r.charge_header(16)?;
                float_spans.push((start, len));
                float_count = float_count
                    .checked_add(elems)
                    .ok_or_else(|| IoError::new("onnx: float_data count overflow"))?;
            }
            // int32_data (field 5): varint or packed varint — scan count without storing values.
            (5, 0) => {
                let start = r.pos;
                let _ = r.varint()?;
                let len = r.pos - start;
                r.charge_header(16)?;
                int32_spans.push((start, len));
                int32_count = int32_count
                    .checked_add(1)
                    .ok_or_else(|| IoError::new("onnx: int32_data count overflow"))?;
            }
            (5, 2) => {
                let mut span = (0u64, 0u64);
                let mut count = 0usize;
                r.with_submessage(|pr| {
                    span = (pr.pos, pr.limit - pr.pos);
                    while !pr.is_eof() {
                        let _ = pr.varint()?;
                        count = count
                            .checked_add(1)
                            .ok_or_else(|| IoError::new("onnx: int32_data count overflow"))?;
                    }
                    Ok(())
                })?;
                r.charge_header(16)?;
                int32_spans.push(span);
                int32_count = int32_count
                    .checked_add(count)
                    .ok_or_else(|| IoError::new("onnx: int32_data count overflow"))?;
            }
            // int64_data (field 7): varint or packed varint — scan count without storing values.
            (7, 0) => {
                let _ = r.varint()?;
                int64_count = int64_count
                    .checked_add(1)
                    .ok_or_else(|| IoError::new("onnx: int64_data count overflow"))?;
            }
            (7, 2) => {
                let mut count = 0usize;
                r.with_submessage(|pr| {
                    while !pr.is_eof() {
                        let _ = pr.varint()?;
                        count = count
                            .checked_add(1)
                            .ok_or_else(|| IoError::new("onnx: int64_data count overflow"))?;
                    }
                    Ok(())
                })?;
                int64_count = int64_count
                    .checked_add(count)
                    .ok_or_else(|| IoError::new("onnx: int64_data count overflow"))?;
            }
            (8, 2) => name = r.string()?,
            // raw_data (field 9): record file/buffer range without copying payload into RAM.
            (9, 2) => raw_data = Some(r.bytes_span()?),
            (13, 0) => data_location = r.varint()? as i64,
            (_, w) => r.skip(w)?,
        }
    }

    if name.is_empty() {
        return Err(IoError::new("onnx: TensorProto initializer has empty name"));
    }
    if data_location != 0 {
        return Err(IoError::new(format!(
            "onnx: initializer `{name}` uses unsupported external data_location {data_location}"
        )));
    }
    if dims.is_empty() || dims.len() > MAX_ONNX_DIMS {
        return Err(IoError::new(format!(
            "onnx: initializer `{name}` rank {} outside 1..={MAX_ONNX_DIMS}",
            dims.len()
        )));
    }
    let dt_raw = data_type
        .ok_or_else(|| IoError::new(format!("onnx: initializer `{name}` missing data_type")))?;
    let dtype = OnnxDtype::from_i32(dt_raw)?;
    let num_elems = dims
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| IoError::new(format!("onnx: initializer `{name}` shape overflows")))?;
    let expected_bytes = num_elems
        .checked_mul(dtype.elem_bytes())
        .ok_or_else(|| IoError::new(format!("onnx: initializer `{name}` byte length overflows")))?;
    let expected_bytes_u64 = u64::try_from(expected_bytes)
        .map_err(|_| IoError::new(format!("onnx: initializer `{name}` byte length overflows")))?;

    let payload = if let Some((offset, len)) = raw_data {
        if len != expected_bytes_u64 {
            return Err(IoError::new(format!(
                "onnx: initializer `{name}` raw_data len {len} != expected {expected_bytes}"
            )));
        }
        PayloadRef::RawRange { offset, len }
    } else if float_count > 0 && dtype == OnnxDtype::F32 {
        if float_count != num_elems {
            return Err(IoError::new(format!(
                "onnx: initializer `{name}` float_data len {float_count} != {num_elems}"
            )));
        }
        PayloadRef::FloatSpans(float_spans)
    } else if int32_count > 0 && matches!(dtype, OnnxDtype::I32 | OnnxDtype::Bf16 | OnnxDtype::F16)
    {
        if int32_count != num_elems {
            return Err(IoError::new(format!(
                "onnx: initializer `{name}` int32_data len {int32_count} != {num_elems}"
            )));
        }
        PayloadRef::Int32VarintSpans(int32_spans)
    } else if int64_count > 0 && dtype == OnnxDtype::I64 {
        if int64_count != num_elems {
            return Err(IoError::new(format!(
                "onnx: initializer `{name}` int64_data len {int64_count} != {num_elems}"
            )));
        }
        PayloadRef::Int64Varint
    } else {
        return Err(IoError::new(format!(
            "onnx: initializer `{name}` has no matching payload for {dtype:?}"
        )));
    };

    r.charge_header(64)?;
    Ok(StoredInitializer {
        info: OnnxTensorInfo {
            name,
            shape: dims,
            dtype,
        },
        payload,
    })
}

type ParsedGraph = (String, Vec<StoredInitializer>, BTreeMap<String, usize>);

fn parse_graph_proto(r: &mut ProtoStream<'_>, depth: usize) -> Result<ParsedGraph, IoError> {
    if depth > MAX_PROTO_DEPTH {
        return Err(IoError::refusal("onnx: protobuf nesting depth exceeded"));
    }
    let mut graph_name = String::new();
    let mut initializers = Vec::new();
    let mut index = BTreeMap::new();
    while !r.is_eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (2, 2) => graph_name = r.string()?,
            (5, 2) => {
                if initializers.len() >= MAX_ONNX_INITIALIZERS {
                    return Err(IoError::refusal(format!(
                        "onnx: initializer count exceeds cap {MAX_ONNX_INITIALIZERS}"
                    )));
                }
                let init = r.with_submessage(parse_tensor_proto)?;
                let idx = initializers.len();
                if index.insert(init.info.name.clone(), idx).is_some() {
                    return Err(IoError::new(format!(
                        "onnx: duplicate initializer `{}`",
                        init.info.name
                    )));
                }
                initializers.push(init);
            }
            (_, w) => r.skip(w)?,
        }
    }
    Ok((graph_name, initializers, index))
}

struct ParsedModelMeta {
    ir_version: i64,
    producer_name: String,
    graph_name: String,
    opset_imports: Vec<(String, i64)>,
    initializers: Vec<StoredInitializer>,
    index: BTreeMap<String, usize>,
}

fn parse_model_proto(r: &mut ProtoStream<'_>) -> Result<ParsedModelMeta, IoError> {
    if r.is_eof() {
        return Err(IoError::new("onnx: empty input buffer"));
    }
    let mut ir_version: Option<i64> = None;
    let mut producer_name = String::new();
    let mut opset_imports = Vec::new();
    let mut graph: Option<ParsedGraph> = None;

    while !r.is_eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 0) => ir_version = Some(r.varint()? as i64),
            (2, 2) => producer_name = r.string()?,
            (7, 2) => {
                graph = Some(r.with_submessage(|gr| parse_graph_proto(gr, 1))?);
            }
            (8, 2) => {
                opset_imports.push(r.with_submessage(parse_opset)?);
            }
            (_, w) => r.skip(w)?,
        }
    }

    let ir_version =
        ir_version.ok_or_else(|| IoError::new("onnx: ModelProto missing ir_version"))?;
    if ir_version <= 0 || ir_version > 100 {
        return Err(IoError::new(format!(
            "onnx: unsupported ir_version {ir_version}"
        )));
    }
    let (graph_name, initializers, index) =
        graph.ok_or_else(|| IoError::new("onnx: ModelProto missing GraphProto"))?;

    Ok(ParsedModelMeta {
        ir_version,
        producer_name,
        graph_name,
        opset_imports,
        initializers,
        index,
    })
}

fn decode_onnx_f32_raw_chunk(dtype: OnnxDtype, raw: &[u8], dst: &mut [f32], out_idx: &mut usize) {
    match dtype {
        OnnxDtype::F32 => {
            for &chunk in raw.as_chunks::<4>().0 {
                dst[*out_idx] = f32::from_le_bytes(chunk);
                *out_idx += 1;
            }
        }
        OnnxDtype::Bf16 => {
            for &chunk in raw.as_chunks::<2>().0 {
                dst[*out_idx] = bf16_to_f32(u16::from_le_bytes(chunk));
                *out_idx += 1;
            }
        }
        OnnxDtype::F16 => {
            for &chunk in raw.as_chunks::<2>().0 {
                dst[*out_idx] = f16_to_f32(u16::from_le_bytes(chunk));
                *out_idx += 1;
            }
        }
        OnnxDtype::Fp8E4m3 => {
            for &b in raw {
                dst[*out_idx] = fp8_e4m3_to_f32(b);
                *out_idx += 1;
            }
        }
        OnnxDtype::I32 | OnnxDtype::I64 | OnnxDtype::U32 => unreachable!(),
    }
}

fn stream_raw_span_f32(
    source: &OnnxSource,
    dtype: OnnxDtype,
    offset: u64,
    len: u64,
    dst: &mut [f32],
    out_idx: &mut usize,
) -> Result<(), IoError> {
    if let Some(slice) = source.stream_slice(offset, len)? {
        decode_onnx_f32_raw_chunk(dtype, slice, dst, out_idx);
        return Ok(());
    }
    let elem_bytes = dtype.elem_bytes();
    let chunk_bytes = (ONNX_STREAM_BUF_BYTES / elem_bytes).max(1) * elem_bytes;
    let mut stack_buf = [0u8; ONNX_STREAM_BUF_BYTES];
    let mut remaining = len;
    let mut file_off = offset;
    while remaining > 0 {
        let take = remaining.min(chunk_bytes as u64) as usize;
        let slice = &mut stack_buf[..take];
        source.read_exact_at(file_off, slice)?;
        decode_onnx_f32_raw_chunk(dtype, slice, dst, out_idx);
        file_off = file_off
            .checked_add(take as u64)
            .ok_or_else(|| IoError::new("onnx: tensor read offset overflows"))?;
        remaining -= take as u64;
    }
    Ok(())
}

/// Decode the `int32_data` varints recorded in `spans` as 16-bit patterns,
/// handing each to `put` with its index, and return how many there were.
///
/// The count was checked against the shape when the model was opened, but a
/// file-backed model reads the varints again here. If the file changed since,
/// the count can differ, so a value past `dst_len` or a short count is refused
/// rather than written out of bounds or returned as a partly filled tensor.
fn decode_int32_varint_bits(
    source: &OnnxSource,
    spans: &[(u64, u64)],
    name: &str,
    dst_len: usize,
    mut put: impl FnMut(usize, u16),
) -> Result<usize, IoError> {
    let mut stream = ProtoStream::from_source(source);
    let mut n = 0usize;
    for &(offset, len) in spans {
        stream.pos = offset;
        stream.limit = offset
            .checked_add(len)
            .ok_or_else(|| IoError::new("onnx: varint span offset overflows"))?;
        while !stream.is_eof() {
            if n == dst_len {
                return Err(IoError::new(format!(
                    "onnx: initializer `{name}` int32_data now holds more than {dst_len} values; \
                     the file changed after it was opened"
                )));
            }
            put(n, (stream.varint()? as i32) as u16);
            n += 1;
        }
    }
    if n != dst_len {
        return Err(IoError::new(format!(
            "onnx: initializer `{name}` int32_data now holds {n} values, not {dst_len}; \
             the file changed after it was opened"
        )));
    }
    Ok(n)
}

impl OnnxModel {
    /// Parse an ONNX `ModelProto` from protobuf bytes.
    pub fn parse(bytes: &[u8]) -> Result<Self, IoError> {
        Self::parse_with_header_cap(bytes, MAX_ONNX_HEADER_BYTES)
    }

    fn parse_with_header_cap(bytes: &[u8], max_header_bytes: u64) -> Result<Self, IoError> {
        let mut stream = ProtoStream::from_slice(bytes, max_header_bytes);
        let meta = parse_model_proto(&mut stream)?;
        Ok(Self {
            ir_version: meta.ir_version,
            producer_name: meta.producer_name,
            graph_name: meta.graph_name,
            opset_imports: meta.opset_imports,
            initializers: meta.initializers,
            index: meta.index,
            source: OnnxSource::Memory(bytes.to_vec()),
        })
    }

    /// Open a regular `.onnx` file (refusing final-component symlinks via
    /// [`crate::open_nofollow`]) and stream-scan its descriptors without
    /// buffering the file or copying tensor payloads into RAM.
    pub fn open(path: &Path) -> Result<Self, IoError> {
        Self::open_with_header_cap(path, MAX_ONNX_HEADER_BYTES)
    }

    fn open_with_header_cap(path: &Path, max_header_bytes: u64) -> Result<Self, IoError> {
        let file = open_nofollow(path)?;
        let file_meta = file
            .metadata()
            .map_err(|e| IoError::io(format!("stat ONNX {}: {e}", path.display()), e))?;
        if !file_meta.is_file() {
            return Err(IoError::new(format!(
                "{}: not a regular file",
                path.display()
            )));
        }
        let file_len = file_meta.len();
        let mut stream = ProtoStream::from_file(&file, file_len, max_header_bytes);
        let meta = parse_model_proto(&mut stream)?;
        Ok(Self {
            ir_version: meta.ir_version,
            producer_name: meta.producer_name,
            graph_name: meta.graph_name,
            opset_imports: meta.opset_imports,
            initializers: meta.initializers,
            index: meta.index,
            source: OnnxSource::File(file),
        })
    }

    /// ONNX IR version declared in the model header.
    pub fn ir_version(&self) -> i64 {
        self.ir_version
    }

    /// Producer name string declared in the model header.
    pub fn producer_name(&self) -> &str {
        &self.producer_name
    }

    /// Name of the ONNX graph.
    pub fn graph_name(&self) -> &str {
        &self.graph_name
    }

    /// Declared `(domain, version)` opset imports.
    pub fn opset_imports(&self) -> &[(String, i64)] {
        &self.opset_imports
    }

    /// Metadata descriptors for all initializers in the graph.
    pub fn initializers(&self) -> Vec<&OnnxTensorInfo> {
        self.initializers.iter().map(|s| &s.info).collect()
    }

    /// Look up one initializer descriptor by name.
    pub fn initializer_info(&self, name: &str) -> Option<&OnnxTensorInfo> {
        self.index.get(name).map(|&i| &self.initializers[i].info)
    }

    /// Decode floating-point initializer `name` (`F32`, `Bf16`, `F16`, or `Fp8E4m3`)
    /// into a `Budget`-charged `F32` [`Tensor`].
    ///
    /// Reserves the exact output byte count from `budget` before allocating any
    /// decode buffer, then streams payload bytes directly into the `Budget`-backed
    /// tensor storage.
    pub fn read_tensor_f32(&self, name: &str, budget: &Budget) -> Result<Tensor, IoError> {
        let &idx = self
            .index
            .get(name)
            .ok_or_else(|| IoError::new(format!("onnx: missing initializer `{name}`")))?;
        let item = &self.initializers[idx];
        if !matches!(
            item.info.dtype,
            OnnxDtype::F32 | OnnxDtype::Bf16 | OnnxDtype::F16 | OnnxDtype::Fp8E4m3
        ) {
            return Err(IoError::new(format!(
                "onnx: initializer `{name}` has integer dtype {:?}; cannot decode as F32",
                item.info.dtype
            )));
        }
        let mut tensor = Tensor::zeros(&item.info.shape, DType::F32, budget)
            .map_err(|e| IoError::core(format!("onnx: allocating tensor `{name}`"), e))?;
        let dst = tensor
            .f32_slice_mut()
            .map_err(|e| IoError::core(format!("onnx: accessing tensor `{name}`"), e))?;
        let mut out_idx = 0usize;
        match &item.payload {
            PayloadRef::RawRange { offset, len } => {
                stream_raw_span_f32(
                    &self.source,
                    item.info.dtype,
                    *offset,
                    *len,
                    dst,
                    &mut out_idx,
                )?;
            }
            PayloadRef::FloatSpans(spans) => {
                for &(offset, len) in spans {
                    stream_raw_span_f32(
                        &self.source,
                        OnnxDtype::F32,
                        offset,
                        len,
                        dst,
                        &mut out_idx,
                    )?;
                }
            }
            PayloadRef::Int32VarintSpans(spans) => {
                let dtype = item.info.dtype;
                out_idx =
                    decode_int32_varint_bits(&self.source, spans, name, dst.len(), |i, bits| {
                        dst[i] = match dtype {
                            OnnxDtype::Bf16 => bf16_to_f32(bits),
                            OnnxDtype::F16 => f16_to_f32(bits),
                            _ => unreachable!(),
                        };
                    })?;
            }
            PayloadRef::Int64Varint => unreachable!(),
        }
        debug_assert_eq!(out_idx, dst.len());
        Ok(tensor)
    }

    /// Load initializer `name` in its native `DType` (`F32`, `Bf16`, `Fp8E4m3`, or `U32`),
    /// charged to `budget`.
    ///
    /// Reserves the exact output byte count from `budget` before allocating any
    /// decode buffer.
    pub fn read_tensor_native(&self, name: &str, budget: &Budget) -> Result<Tensor, IoError> {
        let &idx = self
            .index
            .get(name)
            .ok_or_else(|| IoError::new(format!("onnx: missing initializer `{name}`")))?;
        let item = &self.initializers[idx];
        match item.info.dtype {
            OnnxDtype::F32 => self.read_tensor_f32(name, budget),
            OnnxDtype::Bf16 => {
                let mut tensor = Tensor::zeros(&item.info.shape, DType::Bf16, budget)
                    .map_err(|e| IoError::core(format!("onnx: allocating bf16 `{name}`"), e))?;
                let dst = tensor
                    .bf16_slice_mut()
                    .map_err(|e| IoError::core(format!("onnx: accessing bf16 `{name}`"), e))?;
                let mut out_idx = 0usize;
                match &item.payload {
                    PayloadRef::RawRange { offset, len } => {
                        if let Some(slice) = self.source.stream_slice(*offset, *len)? {
                            for &chunk in slice.as_chunks::<2>().0 {
                                dst[out_idx] = u16::from_le_bytes(chunk);
                                out_idx += 1;
                            }
                        } else {
                            let chunk_bytes = (ONNX_STREAM_BUF_BYTES / 2) * 2;
                            let mut stack_buf = [0u8; ONNX_STREAM_BUF_BYTES];
                            let mut remaining = *len;
                            let mut file_off = *offset;
                            while remaining > 0 {
                                let take = remaining.min(chunk_bytes as u64) as usize;
                                let slice = &mut stack_buf[..take];
                                self.source.read_exact_at(file_off, slice)?;
                                for &chunk in slice.as_chunks::<2>().0 {
                                    dst[out_idx] = u16::from_le_bytes(chunk);
                                    out_idx += 1;
                                }
                                file_off = file_off.checked_add(take as u64).ok_or_else(|| {
                                    IoError::new("onnx: tensor read offset overflows")
                                })?;
                                remaining -= take as u64;
                            }
                        }
                    }
                    PayloadRef::Int32VarintSpans(spans) => {
                        out_idx = decode_int32_varint_bits(
                            &self.source,
                            spans,
                            name,
                            dst.len(),
                            |i, bits| {
                                dst[i] = bits;
                            },
                        )?;
                    }
                    _ => unreachable!(),
                }
                debug_assert_eq!(out_idx, dst.len());
                Ok(tensor)
            }
            OnnxDtype::Fp8E4m3 => {
                let mut tensor = Tensor::zeros(&item.info.shape, DType::Fp8E4M3, budget)
                    .map_err(|e| IoError::core(format!("onnx: allocating fp8 `{name}`"), e))?;
                let dst = tensor
                    .fp8_slice_mut()
                    .map_err(|e| IoError::core(format!("onnx: accessing fp8 `{name}`"), e))?;
                match &item.payload {
                    PayloadRef::RawRange { offset, .. } => {
                        self.source.read_exact_at(*offset, dst)?;
                    }
                    _ => unreachable!(),
                }
                Ok(tensor)
            }
            OnnxDtype::U32 => {
                let n: usize = item.info.shape.iter().product();
                let mut scratch = Scratch::<u32>::try_alloc(n, budget)
                    .map_err(|e| IoError::core(format!("onnx: allocating u32 `{name}`"), e))?;
                let dst = scratch.as_mut_slice();
                let mut out_idx = 0usize;
                match &item.payload {
                    PayloadRef::RawRange { offset, len } => {
                        if let Some(slice) = self.source.stream_slice(*offset, *len)? {
                            for &chunk in slice.as_chunks::<4>().0 {
                                dst[out_idx] = u32::from_le_bytes(chunk);
                                out_idx += 1;
                            }
                        } else {
                            let chunk_bytes = (ONNX_STREAM_BUF_BYTES / 4) * 4;
                            let mut stack_buf = [0u8; ONNX_STREAM_BUF_BYTES];
                            let mut remaining = *len;
                            let mut file_off = *offset;
                            while remaining > 0 {
                                let take = remaining.min(chunk_bytes as u64) as usize;
                                let slice = &mut stack_buf[..take];
                                self.source.read_exact_at(file_off, slice)?;
                                for &chunk in slice.as_chunks::<4>().0 {
                                    dst[out_idx] = u32::from_le_bytes(chunk);
                                    out_idx += 1;
                                }
                                file_off = file_off.checked_add(take as u64).ok_or_else(|| {
                                    IoError::new("onnx: tensor read offset overflows")
                                })?;
                                remaining -= take as u64;
                            }
                        }
                    }
                    _ => unreachable!(),
                }
                debug_assert_eq!(out_idx, dst.len());
                Tensor::from_scratch(scratch, &item.info.shape)
                    .map_err(|e| IoError::core(format!("onnx: allocating u32 `{name}`"), e))
            }
            other => Err(IoError::new(format!(
                "onnx: initializer `{name}` dtype {other:?} has no native ojas DType"
            ))),
        }
    }

    /// Decode all floating-point initializers into a `Budget`-charged map of `F32` tensors.
    pub fn read_all_f32(&self, budget: &Budget) -> Result<BTreeMap<String, Tensor>, IoError> {
        let mut out = BTreeMap::new();
        for item in &self.initializers {
            let t = self.read_tensor_f32(&item.info.name, budget)?;
            out.insert(item.info.name.clone(), t);
        }
        Ok(out)
    }
}

/// One initializer entry for [`encode_onnx_model`].
pub struct OnnxTensorOut<'a> {
    /// Initializer name.
    pub name: &'a str,
    /// Tensor shape dimensions.
    pub shape: &'a [usize],
    /// ONNX element dtype.
    pub dtype: OnnxDtype,
    /// Raw little-endian tensor payload bytes.
    pub data: &'a [u8],
}

fn push_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

fn push_tag(out: &mut Vec<u8>, field: u32, wire: u8) {
    push_varint(out, ((field as u64) << 3) | (wire as u64));
}

fn push_bytes_field(out: &mut Vec<u8>, field: u32, data: &[u8]) {
    push_tag(out, field, 2);
    push_varint(out, data.len() as u64);
    out.extend_from_slice(data);
}

/// Encode a valid ONNX `ModelProto` protobuf message containing the supplied
/// initializers.
pub fn encode_onnx_model(
    ir_version: i64,
    producer_name: &str,
    graph_name: &str,
    opset_version: i64,
    initializers: &[OnnxTensorOut<'_>],
) -> Result<Vec<u8>, IoError> {
    if ir_version <= 0 {
        return Err(IoError::new("onnx: ir_version must be positive"));
    }
    let mut graph_buf = Vec::new();
    if !graph_name.is_empty() {
        push_bytes_field(&mut graph_buf, 2, graph_name.as_bytes());
    }
    for t in initializers {
        if t.shape.is_empty() || t.shape.contains(&0) {
            return Err(IoError::new(format!(
                "onnx: initializer `{}` has invalid shape {:?}",
                t.name, t.shape
            )));
        }
        let n: usize = t.shape.iter().product();
        let expected = n * t.dtype.elem_bytes();
        if t.data.len() != expected {
            return Err(IoError::new(format!(
                "onnx: initializer `{}` data len {} != expected {expected}",
                t.name,
                t.data.len()
            )));
        }
        let mut tp = Vec::new();
        for &d in t.shape {
            push_tag(&mut tp, 1, 0);
            push_varint(&mut tp, d as u64);
        }
        push_tag(&mut tp, 2, 0);
        push_varint(&mut tp, t.dtype.to_i32() as u64);
        push_bytes_field(&mut tp, 8, t.name.as_bytes());
        push_bytes_field(&mut tp, 9, t.data);
        push_bytes_field(&mut graph_buf, 5, &tp);
    }

    let mut opset_buf = Vec::new();
    push_tag(&mut opset_buf, 2, 0);
    push_varint(&mut opset_buf, opset_version as u64);

    let mut model_buf = Vec::new();
    push_tag(&mut model_buf, 1, 0);
    push_varint(&mut model_buf, ir_version as u64);
    if !producer_name.is_empty() {
        push_bytes_field(&mut model_buf, 2, producer_name.as_bytes());
    }
    push_bytes_field(&mut model_buf, 7, &graph_buf);
    push_bytes_field(&mut model_buf, 8, &opset_buf);
    Ok(model_buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::tmp_dir;

    #[test]
    fn onnx_header_cap_refuses_oversized_descriptor_in_parse_and_open() {
        let raw = [0u8; 16];
        let bytes = encode_onnx_model(
            9,
            "producer-name-exceeds-tiny-cap",
            "graph",
            19,
            &[OnnxTensorOut {
                name: "w",
                shape: &[4],
                dtype: OnnxDtype::F32,
                data: &raw,
            }],
        )
        .unwrap();

        let err = OnnxModel::parse_with_header_cap(&bytes, 16)
            .err()
            .expect("must refuse oversized header");
        assert!(err.is_refusal(), "expected refusal, got: {err}");
        assert!(err.detail().contains("exceeds cap"), "{err}");

        let dir = tmp_dir("onnx-hcap");
        let path = dir.0.join("m.onnx");
        std::fs::write(&path, &bytes).unwrap();
        let err = OnnxModel::open_with_header_cap(&path, 16)
            .err()
            .expect("must refuse oversized header");
        assert!(err.is_refusal(), "expected refusal, got: {err}");
        assert!(err.detail().contains("exceeds cap"), "{err}");

        assert!(OnnxModel::open_with_header_cap(&path, 1024).is_ok());
    }
}
