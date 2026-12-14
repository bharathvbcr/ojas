//! Pure-Rust ONNX protobuf wire-format model reader and fixture writer.
//!
//! Parses `ModelProto` -> `GraphProto` -> `TensorProto` initializers with zero
//! external dependencies and `#![forbid(unsafe_code)]`, enforcing strict wire
//! bounds, recursion limits, and [`ojas_core::Budget`] accounting.

use std::collections::BTreeMap;
use std::path::Path;

use ojas_core::{bf16_to_f32, fp8_e4m3_to_f32, Budget, Tensor};

use crate::error::IoError;
use crate::half::f16_to_f32;
use crate::open::open_regular_file;

/// Hard cap on initializer tensors in one ONNX graph.
pub const MAX_ONNX_INITIALIZERS: usize = 65_536;
/// Hard cap on tensor rank.
pub const MAX_ONNX_DIMS: usize = 8;
/// Hard cap on protobuf message nesting depth.
const MAX_PROTO_DEPTH: usize = 16;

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

struct StoredInitializer {
    info: OnnxTensorInfo,
    raw_bytes: Vec<u8>,
}

/// A parsed, bounds-checked ONNX model containing its graph metadata and
/// initializer weights.
pub struct OnnxModel {
    ir_version: i64,
    producer_name: String,
    graph_name: String,
    opset_imports: Vec<(String, i64)>,
    initializers: Vec<StoredInitializer>,
    index: BTreeMap<String, usize>,
}

struct ProtoReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ProtoReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], IoError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| IoError::new("onnx: protobuf offset overflow"))?;
        if end > self.buf.len() {
            return Err(IoError::new(format!(
                "onnx: truncated protobuf payload at byte {} (needed {n}, len {})",
                self.pos,
                self.buf.len()
            )));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn varint(&mut self) -> Result<u64, IoError> {
        let mut out = 0u64;
        let mut shift = 0u32;
        for _ in 0..10 {
            let b = self.take(1)?[0];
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

    fn bytes(&mut self) -> Result<&'a [u8], IoError> {
        let len_u64 = self.varint()?;
        let len = usize::try_from(len_u64)
            .map_err(|_| IoError::new("onnx: length-delimited field overflows usize"))?;
        self.take(len)
    }

    fn string(&mut self) -> Result<String, IoError> {
        let raw = self.bytes()?;
        std::str::from_utf8(raw)
            .map(str::to_owned)
            .map_err(|e| IoError::new(format!("onnx: invalid UTF-8 string: {e}")))
    }

    fn skip(&mut self, wire: u8) -> Result<(), IoError> {
        match wire {
            0 => {
                let _ = self.varint()?;
                Ok(())
            }
            1 => {
                let _ = self.take(8)?;
                Ok(())
            }
            2 => {
                let _ = self.bytes()?;
                Ok(())
            }
            5 => {
                let _ = self.take(4)?;
                Ok(())
            }
            other => Err(IoError::new(format!(
                "onnx: unsupported protobuf wire type {other}"
            ))),
        }
    }
}

fn parse_opset(buf: &[u8]) -> Result<(String, i64), IoError> {
    let mut r = ProtoReader::new(buf);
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
    Ok((domain, version))
}

fn parse_tensor_proto(buf: &[u8]) -> Result<StoredInitializer, IoError> {
    let mut r = ProtoReader::new(buf);
    let mut dims: Vec<usize> = Vec::new();
    let mut data_type: Option<i32> = None;
    let mut name = String::new();
    let mut raw_data: Option<Vec<u8>> = None;
    let mut float_data: Vec<f32> = Vec::new();
    let mut int32_data: Vec<i32> = Vec::new();
    let mut int64_data: Vec<i64> = Vec::new();
    let mut data_location: i64 = 0;

    while !r.is_eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            // dims: repeated int64 (packed or unpacked)
            (1, 0) => {
                let d = r.varint()? as i64;
                if d <= 0 {
                    return Err(IoError::new(format!(
                        "onnx: TensorProto dim {d} must be positive"
                    )));
                }
                dims.push(usize::try_from(d).map_err(|_| IoError::new("onnx: dim overflow"))?);
            }
            (1, 2) => {
                let mut pr = ProtoReader::new(r.bytes()?);
                while !pr.is_eof() {
                    let d = pr.varint()? as i64;
                    if d <= 0 {
                        return Err(IoError::new(format!(
                            "onnx: TensorProto packed dim {d} must be positive"
                        )));
                    }
                    dims.push(usize::try_from(d).map_err(|_| IoError::new("onnx: dim overflow"))?);
                }
            }
            (2, 0) => data_type = Some(r.varint()? as i32),
            // float_data (field 4): fixed32 or packed fixed32
            (4, 5) => {
                let b: [u8; 4] = r.take(4)?.try_into().unwrap();
                float_data.push(f32::from_le_bytes(b));
            }
            (4, 2) => {
                let b = r.bytes()?;
                if !b.len().is_multiple_of(4) {
                    return Err(IoError::new("onnx: packed float_data not 4-byte aligned"));
                }
                for &chunk in b.as_chunks::<4>().0 {
                    float_data.push(f32::from_le_bytes(chunk));
                }
            }
            // int32_data (field 5)
            (5, 0) => int32_data.push(r.varint()? as i32),
            (5, 2) => {
                let mut pr = ProtoReader::new(r.bytes()?);
                while !pr.is_eof() {
                    int32_data.push(pr.varint()? as i32);
                }
            }
            // int64_data (field 7)
            (7, 0) => int64_data.push(r.varint()? as i64),
            (7, 2) => {
                let mut pr = ProtoReader::new(r.bytes()?);
                while !pr.is_eof() {
                    int64_data.push(pr.varint()? as i64);
                }
            }
            (8, 2) => name = r.string()?,
            (9, 2) => raw_data = Some(r.bytes()?.to_vec()),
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

    let raw_bytes = if let Some(raw) = raw_data {
        if raw.len() != expected_bytes {
            return Err(IoError::new(format!(
                "onnx: initializer `{name}` raw_data len {} != expected {expected_bytes}",
                raw.len()
            )));
        }
        raw
    } else if !float_data.is_empty() && dtype == OnnxDtype::F32 {
        if float_data.len() != num_elems {
            return Err(IoError::new(format!(
                "onnx: initializer `{name}` float_data len {} != {num_elems}",
                float_data.len()
            )));
        }
        let mut b = Vec::with_capacity(expected_bytes);
        for v in float_data {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    } else if !int32_data.is_empty()
        && matches!(dtype, OnnxDtype::I32 | OnnxDtype::Bf16 | OnnxDtype::F16)
    {
        if int32_data.len() != num_elems {
            return Err(IoError::new(format!(
                "onnx: initializer `{name}` int32_data len {} != {num_elems}",
                int32_data.len()
            )));
        }
        let mut b = Vec::with_capacity(expected_bytes);
        for v in int32_data {
            match dtype {
                OnnxDtype::I32 => b.extend_from_slice(&v.to_le_bytes()),
                OnnxDtype::Bf16 | OnnxDtype::F16 => b.extend_from_slice(&(v as u16).to_le_bytes()),
                _ => unreachable!(),
            }
        }
        b
    } else if !int64_data.is_empty() && dtype == OnnxDtype::I64 {
        if int64_data.len() != num_elems {
            return Err(IoError::new(format!(
                "onnx: initializer `{name}` int64_data len {} != {num_elems}",
                int64_data.len()
            )));
        }
        let mut b = Vec::with_capacity(expected_bytes);
        for v in int64_data {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    } else {
        return Err(IoError::new(format!(
            "onnx: initializer `{name}` has no matching payload for {dtype:?}"
        )));
    };

    Ok(StoredInitializer {
        info: OnnxTensorInfo {
            name,
            shape: dims,
            dtype,
        },
        raw_bytes,
    })
}

type ParsedGraph = (String, Vec<StoredInitializer>, BTreeMap<String, usize>);

fn parse_graph_proto(buf: &[u8], depth: usize) -> Result<ParsedGraph, IoError> {
    if depth > MAX_PROTO_DEPTH {
        return Err(IoError::refusal("onnx: protobuf nesting depth exceeded"));
    }
    let mut r = ProtoReader::new(buf);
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
                let tensor_buf = r.bytes()?;
                let init = parse_tensor_proto(tensor_buf)?;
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

impl OnnxModel {
    /// Parse an ONNX `ModelProto` from protobuf bytes.
    pub fn parse(bytes: &[u8]) -> Result<Self, IoError> {
        if bytes.is_empty() {
            return Err(IoError::new("onnx: empty input buffer"));
        }
        let mut r = ProtoReader::new(bytes);
        let mut ir_version: Option<i64> = None;
        let mut producer_name = String::new();
        let mut opset_imports = Vec::new();
        let mut graph: Option<(String, Vec<StoredInitializer>, BTreeMap<String, usize>)> = None;

        while !r.is_eof() {
            let (field, wire) = r.tag()?;
            match (field, wire) {
                (1, 0) => ir_version = Some(r.varint()? as i64),
                (2, 2) => producer_name = r.string()?,
                (7, 2) => {
                    let gbuf = r.bytes()?;
                    graph = Some(parse_graph_proto(gbuf, 1)?);
                }
                (8, 2) => {
                    let obuf = r.bytes()?;
                    opset_imports.push(parse_opset(obuf)?);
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

        Ok(Self {
            ir_version,
            producer_name,
            graph_name,
            opset_imports,
            initializers,
            index,
        })
    }

    /// Open a regular `.onnx` file (refusing symlinks) and parse it.
    pub fn open(path: &Path) -> Result<Self, IoError> {
        use std::io::Read;
        let (mut file, _len) = open_regular_file(path)?;
        let mut buf = Vec::new();
        file.read_to_end(&mut buf)
            .map_err(|e| IoError::io(format!("reading ONNX {}: {e}", path.display()), e))?;
        Self::parse(&buf)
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
    pub fn read_tensor_f32(&self, name: &str, budget: &Budget) -> Result<Tensor, IoError> {
        let &idx = self
            .index
            .get(name)
            .ok_or_else(|| IoError::new(format!("onnx: missing initializer `{name}`")))?;
        let item = &self.initializers[idx];
        let n: usize = item.info.shape.iter().product();
        let mut out = Vec::with_capacity(n);
        match item.info.dtype {
            OnnxDtype::F32 => {
                for &chunk in item.raw_bytes.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(chunk));
                }
            }
            OnnxDtype::Bf16 => {
                for &chunk in item.raw_bytes.as_chunks::<2>().0 {
                    out.push(bf16_to_f32(u16::from_le_bytes(chunk)));
                }
            }
            OnnxDtype::F16 => {
                for &chunk in item.raw_bytes.as_chunks::<2>().0 {
                    out.push(f16_to_f32(u16::from_le_bytes(chunk)));
                }
            }
            OnnxDtype::Fp8E4m3 => {
                for &b in &item.raw_bytes {
                    out.push(fp8_e4m3_to_f32(b));
                }
            }
            other => {
                return Err(IoError::new(format!(
                    "onnx: initializer `{name}` has integer dtype {other:?}; cannot decode as F32"
                )));
            }
        }
        Tensor::from_f32(&out, &item.info.shape, budget)
            .map_err(|e| IoError::core(format!("onnx: allocating tensor `{name}`"), e))
    }

    /// Load initializer `name` in its native `DType` (`F32`, `Bf16`, `Fp8E4m3`, or `U32`),
    /// charged to `budget`.
    pub fn read_tensor_native(&self, name: &str, budget: &Budget) -> Result<Tensor, IoError> {
        let &idx = self
            .index
            .get(name)
            .ok_or_else(|| IoError::new(format!("onnx: missing initializer `{name}`")))?;
        let item = &self.initializers[idx];
        match item.info.dtype {
            OnnxDtype::F32 => self.read_tensor_f32(name, budget),
            OnnxDtype::Bf16 => {
                let bits: Vec<u16> = item
                    .raw_bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| u16::from_le_bytes(c))
                    .collect();
                Tensor::from_bf16_bits(&bits, &item.info.shape, budget)
                    .map_err(|e| IoError::core(format!("onnx: allocating bf16 `{name}`"), e))
            }
            OnnxDtype::Fp8E4m3 => Tensor::from_fp8_bits(&item.raw_bytes, &item.info.shape, budget)
                .map_err(|e| IoError::core(format!("onnx: allocating fp8 `{name}`"), e)),
            OnnxDtype::U32 => {
                let vals: Vec<u32> = item
                    .raw_bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| u32::from_le_bytes(c))
                    .collect();
                Tensor::from_u32(&vals, &item.info.shape, budget)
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
