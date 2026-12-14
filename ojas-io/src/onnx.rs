//! Safe-Rust ONNX protobuf parser and graph validator (`#![forbid(unsafe_code)]`).
//!
//! Decodes ONNX `ModelProto` / `GraphProto` / `NodeProto` / `TensorProto` /
//! `ValueInfoProto` / `AttributeProto` directly from wire format with zero
//! external dependencies. Validates shapes, dtypes, missing inputs, and
//! acyclicity (via Kahn's topological sort) before any device memory is
//! allocated.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::io::Read;
use std::path::Path;

use crate::open::open_regular_file;

/// ONNX `TensorProto.DataType` values supported by `ojas`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnnxDType {
    /// 32-bit IEEE 754 float.
    Float = 1,
    /// Unsigned 8-bit integer.
    Uint8 = 2,
    /// Signed 8-bit integer.
    Int8 = 3,
    /// Signed 32-bit integer.
    Int32 = 6,
    /// Signed 64-bit integer.
    Int64 = 7,
    /// 16-bit brain float.
    BFloat16 = 16,
}

impl OnnxDType {
    /// Decode a raw ONNX `TensorProto.DataType` integer code.
    pub fn from_i32(raw: i32) -> Result<Self, OnnxError> {
        match raw {
            1 => Ok(Self::Float),
            2 => Ok(Self::Uint8),
            3 => Ok(Self::Int8),
            6 => Ok(Self::Int32),
            7 => Ok(Self::Int64),
            16 => Ok(Self::BFloat16),
            other => Err(OnnxError::UnsupportedDType(other)),
        }
    }

    /// Byte width of one element of this dtype.
    pub fn elem_bytes(self) -> usize {
        match self {
            Self::Float | Self::Int32 => 4,
            Self::Int64 => 8,
            Self::BFloat16 => 2,
            Self::Uint8 | Self::Int8 => 1,
        }
    }
}

/// Typed ONNX node attribute.
#[derive(Clone, Debug, PartialEq)]
pub enum OnnxAttr {
    /// Single 32-bit float attribute.
    Float(f32),
    /// Single 64-bit integer attribute.
    Int(i64),
    /// UTF-8 string attribute.
    String(String),
    /// List of 64-bit integer attributes.
    Ints(Vec<i64>),
    /// List of 32-bit float attributes.
    Floats(Vec<f32>),
}

/// Validated ONNX value descriptor (graph input or output).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnnxValueInfo {
    /// Value name in the ONNX graph.
    pub name: String,
    /// Element data type.
    pub dtype: OnnxDType,
    /// Static tensor shape.
    pub shape: Vec<usize>,
}

/// Validated ONNX initializer tensor.
#[derive(Clone, Debug, PartialEq)]
pub struct OnnxTensor {
    /// Initializer tensor name.
    pub name: String,
    /// Element data type.
    pub dtype: OnnxDType,
    /// Tensor shape.
    pub shape: Vec<usize>,
    /// Little-endian raw tensor bytes (exact length `product(shape) * dtype.elem_bytes()`).
    pub raw_data: Vec<u8>,
}

impl OnnxTensor {
    /// Build an `OnnxDType::Float` initializer tensor from an `f32` slice.
    pub fn from_f32(name: impl Into<String>, shape: Vec<usize>, data: &[f32]) -> Self {
        let mut raw_data = Vec::with_capacity(data.len() * 4);
        for &v in data {
            raw_data.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            name: name.into(),
            dtype: OnnxDType::Float,
            shape,
            raw_data,
        }
    }

    /// Decode an `OnnxDType::Float` initializer's bytes into a `Vec<f32>`.
    pub fn to_f32_vec(&self) -> Result<Vec<f32>, OnnxError> {
        if self.dtype != OnnxDType::Float {
            return Err(OnnxError::Malformed(format!(
                "initializer '{}' has dtype {:?}, expected Float",
                self.name, self.dtype
            )));
        }
        let mut out = Vec::with_capacity(self.raw_data.len() / 4);
        for &c in self.raw_data.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(c));
        }
        Ok(out)
    }
}

/// Validated ONNX computation node.
#[derive(Clone, Debug, PartialEq)]
pub struct OnnxNode {
    /// Node name.
    pub name: String,
    /// ONNX operator type string (e.g., `"Gemm"`, `"Relu"`).
    pub op_type: String,
    /// Ordered input tensor names.
    pub inputs: Vec<String>,
    /// Ordered output tensor names.
    pub outputs: Vec<String>,
    /// Node attribute map keyed by attribute name.
    pub attrs: BTreeMap<String, OnnxAttr>,
}

/// Validated, acyclic ONNX graph (topologically ordered).
#[derive(Clone, Debug, PartialEq)]
pub struct OnnxGraph {
    /// Graph name.
    pub name: String,
    /// Declared graph inputs.
    pub inputs: Vec<OnnxValueInfo>,
    /// Declared graph outputs.
    pub outputs: Vec<OnnxValueInfo>,
    /// Constant initializer tensors keyed by name.
    pub initializers: BTreeMap<String, OnnxTensor>,
    /// Nodes in validated topological order.
    pub nodes: Vec<OnnxNode>,
}

/// Parsed ONNX model.
#[derive(Clone, Debug, PartialEq)]
pub struct OnnxModel {
    /// ONNX IR version number.
    pub ir_version: i64,
    /// Default opset version number.
    pub opset_version: i64,
    /// Validated computation graph.
    pub graph: OnnxGraph,
}

/// Errors returned by ONNX parsing and graph validation.
#[derive(Debug, PartialEq, Eq)]
pub enum OnnxError {
    /// Malformed protobuf wire payload or missing required field.
    Malformed(String),
    /// Encountered an unsupported ONNX `TensorProto.DataType` code.
    UnsupportedDType(i32),
    /// Graph contains a dependency cycle.
    CyclicGraph(String),
    /// A node references an input tensor not defined by inputs, initializers, or prior nodes.
    MissingInput {
        /// Name of the node with the unresolved input.
        node: String,
        /// Missing input tensor name.
        input: String,
    },
    /// Two nodes or initializers define the same output tensor name.
    DuplicateOutput(String),
    /// Invalid, negative, dynamic, or overflowing tensor shape.
    InvalidShape(String),
}

impl fmt::Display for OnnxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed(m) => write!(f, "malformed onnx: {m}"),
            Self::UnsupportedDType(d) => write!(f, "unsupported onnx dtype {d}"),
            Self::CyclicGraph(m) => write!(f, "cyclic onnx graph: {m}"),
            Self::MissingInput { node, input } => {
                write!(f, "onnx node '{node}' references unknown input '{input}'")
            }
            Self::DuplicateOutput(o) => write!(f, "duplicate onnx tensor output '{o}'"),
            Self::InvalidShape(m) => write!(f, "invalid onnx shape: {m}"),
        }
    }
}

impl std::error::Error for OnnxError {}

// ---------------------------------------------------------------------------
// Minimal safe protobuf wire decoder
// ---------------------------------------------------------------------------

struct PbReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> PbReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn read_varint(&mut self) -> Result<u64, OnnxError> {
        let mut val = 0u64;
        let mut shift = 0u32;
        for _ in 0..10 {
            if self.pos >= self.buf.len() {
                return Err(OnnxError::Malformed("truncated varint".into()));
            }
            let b = self.buf[self.pos];
            self.pos += 1;
            val |= u64::from(b & 0x7f) << shift;
            if (b & 0x80) == 0 {
                return Ok(val);
            }
            shift += 7;
        }
        Err(OnnxError::Malformed("varint exceeds 10 bytes".into()))
    }

    fn read_fixed32(&mut self) -> Result<u32, OnnxError> {
        let s = self.read_exact(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], OnnxError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| OnnxError::Malformed("protobuf offset overflow".into()))?;
        if end > self.buf.len() {
            return Err(OnnxError::Malformed("unexpected EOF in protobuf".into()));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_len_delimited(&mut self) -> Result<&'a [u8], OnnxError> {
        let len = usize::try_from(self.read_varint()?)
            .map_err(|_| OnnxError::Malformed("length overflows usize".into()))?;
        self.read_exact(len)
    }

    fn read_string(&mut self) -> Result<String, OnnxError> {
        let b = self.read_len_delimited()?;
        String::from_utf8(b.to_vec())
            .map_err(|e| OnnxError::Malformed(format!("invalid UTF-8: {e}")))
    }

    fn skip_field(&mut self, wire_type: u64) -> Result<(), OnnxError> {
        match wire_type {
            0 => {
                self.read_varint()?;
                Ok(())
            }
            1 => {
                self.read_exact(8)?;
                Ok(())
            }
            2 => {
                self.read_len_delimited()?;
                Ok(())
            }
            5 => {
                self.read_exact(4)?;
                Ok(())
            }
            other => Err(OnnxError::Malformed(format!(
                "unsupported protobuf wire type {other}"
            ))),
        }
    }
}

fn decode_value_info(bytes: &[u8]) -> Result<OnnxValueInfo, OnnxError> {
    let mut r = PbReader::new(bytes);
    let mut name = String::new();
    let mut dtype: Option<OnnxDType> = None;
    let mut shape: Vec<usize> = Vec::new();
    while !r.is_eof() {
        let tag = r.read_varint()?;
        let (field, wt) = (tag >> 3, tag & 7);
        match (field, wt) {
            (1, 2) => name = r.read_string()?,
            (2, 2) => {
                // TypeProto { tensor_type = 1 }
                let mut tr = PbReader::new(r.read_len_delimited()?);
                while !tr.is_eof() {
                    let ttag = tr.read_varint()?;
                    match (ttag >> 3, ttag & 7) {
                        (1, 2) => {
                            // TypeProto.Tensor { elem_type = 1, shape = 2 }
                            let mut ttr = PbReader::new(tr.read_len_delimited()?);
                            while !ttr.is_eof() {
                                let tttag = ttr.read_varint()?;
                                match (tttag >> 3, tttag & 7) {
                                    (1, 0) => {
                                        dtype =
                                            Some(OnnxDType::from_i32(ttr.read_varint()? as i32)?);
                                    }
                                    (2, 2) => {
                                        // TensorShapeProto { repeated Dimension dim = 1 }
                                        let mut sr = PbReader::new(ttr.read_len_delimited()?);
                                        while !sr.is_eof() {
                                            let stag = sr.read_varint()?;
                                            if (stag >> 3, stag & 7) == (1, 2) {
                                                let mut dr =
                                                    PbReader::new(sr.read_len_delimited()?);
                                                let mut dim_val: Option<i64> = None;
                                                while !dr.is_eof() {
                                                    let dtag = dr.read_varint()?;
                                                    match (dtag >> 3, dtag & 7) {
                                                        (1, 0) => {
                                                            dim_val = Some(dr.read_varint()? as i64)
                                                        }
                                                        _ => dr.skip_field(dtag & 7)?,
                                                    }
                                                }
                                                let dv = dim_val.ok_or_else(|| {
                                                    OnnxError::InvalidShape(format!(
                                                        "dynamic or missing dim in value '{name}'"
                                                    ))
                                                })?;
                                                if dv <= 0 {
                                                    return Err(OnnxError::InvalidShape(format!(
                                                        "non-positive dim {dv} in value '{name}'"
                                                    )));
                                                }
                                                shape.push(dv as usize);
                                            } else {
                                                sr.skip_field(stag & 7)?;
                                            }
                                        }
                                    }
                                    _ => ttr.skip_field(tttag & 7)?,
                                }
                            }
                        }
                        _ => tr.skip_field(ttag & 7)?,
                    }
                }
            }
            _ => r.skip_field(wt)?,
        }
    }
    if name.is_empty() {
        return Err(OnnxError::Malformed("ValueInfoProto missing name".into()));
    }
    let dtype = dtype.ok_or_else(|| {
        OnnxError::Malformed(format!("ValueInfoProto '{name}' missing tensor elem_type"))
    })?;
    if shape.is_empty() {
        return Err(OnnxError::InvalidShape(format!(
            "ValueInfoProto '{name}' has empty shape"
        )));
    }
    Ok(OnnxValueInfo { name, dtype, shape })
}

fn decode_tensor_proto(bytes: &[u8]) -> Result<OnnxTensor, OnnxError> {
    let mut r = PbReader::new(bytes);
    let mut dims: Vec<usize> = Vec::new();
    let mut dtype: Option<OnnxDType> = None;
    let mut name = String::new();
    let mut float_data: Vec<f32> = Vec::new();
    let mut raw_data: Option<Vec<u8>> = None;

    while !r.is_eof() {
        let tag = r.read_varint()?;
        let (field, wt) = (tag >> 3, tag & 7);
        match (field, wt) {
            (1, 0) => {
                let d = r.read_varint()? as i64;
                if d <= 0 {
                    return Err(OnnxError::InvalidShape(format!(
                        "non-positive initializer dim {d}"
                    )));
                }
                dims.push(d as usize);
            }
            (1, 2) => {
                let mut pr = PbReader::new(r.read_len_delimited()?);
                while !pr.is_eof() {
                    let d = pr.read_varint()? as i64;
                    if d <= 0 {
                        return Err(OnnxError::InvalidShape(format!(
                            "non-positive packed initializer dim {d}"
                        )));
                    }
                    dims.push(d as usize);
                }
            }
            (2, 0) => dtype = Some(OnnxDType::from_i32(r.read_varint()? as i32)?),
            (4, 5) => float_data.push(f32::from_bits(r.read_fixed32()?)),
            (4, 2) => {
                let slice = r.read_len_delimited()?;
                if !slice.len().is_multiple_of(4) {
                    return Err(OnnxError::Malformed(
                        "packed float_data not multiple of 4".into(),
                    ));
                }
                for &c in slice.as_chunks::<4>().0 {
                    float_data.push(f32::from_le_bytes(c));
                }
            }
            (8, 2) => name = r.read_string()?,
            (9, 2) => raw_data = Some(r.read_len_delimited()?.to_vec()),
            _ => r.skip_field(wt)?,
        }
    }
    if name.is_empty() {
        return Err(OnnxError::Malformed("TensorProto missing name".into()));
    }
    let dtype = dtype
        .ok_or_else(|| OnnxError::Malformed(format!("TensorProto '{name}' missing data_type")))?;
    if dims.is_empty() {
        return Err(OnnxError::InvalidShape(format!(
            "TensorProto '{name}' has empty dims"
        )));
    }
    let nelems = dims
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or_else(|| OnnxError::InvalidShape(format!("TensorProto '{name}' dims overflow")))?;
    let expected_bytes = nelems
        .checked_mul(dtype.elem_bytes())
        .ok_or_else(|| OnnxError::InvalidShape(format!("TensorProto '{name}' bytes overflow")))?;
    let data = match raw_data {
        Some(raw) => raw,
        None if dtype == OnnxDType::Float && !float_data.is_empty() => {
            float_data.iter().flat_map(|v| v.to_le_bytes()).collect()
        }
        None => {
            return Err(OnnxError::Malformed(format!(
                "TensorProto '{name}' has no raw_data or float_data"
            )));
        }
    };
    if data.len() != expected_bytes {
        return Err(OnnxError::InvalidShape(format!(
            "TensorProto '{name}' data length {} != expected {expected_bytes}",
            data.len()
        )));
    }
    Ok(OnnxTensor {
        name,
        dtype,
        shape: dims,
        raw_data: data,
    })
}

fn decode_attr(bytes: &[u8]) -> Result<(String, OnnxAttr), OnnxError> {
    let mut r = PbReader::new(bytes);
    let mut name = String::new();
    let mut attr_type = 0i64;
    let mut f_val = 0.0f32;
    let mut i_val = 0i64;
    let mut s_val = String::new();
    let mut ints = Vec::new();
    let mut floats = Vec::new();
    while !r.is_eof() {
        let tag = r.read_varint()?;
        let (field, wt) = (tag >> 3, tag & 7);
        match (field, wt) {
            (1, 2) => name = r.read_string()?,
            (2, 5) => f_val = f32::from_bits(r.read_fixed32()?),
            (3, 0) => i_val = r.read_varint()? as i64,
            (4, 2) => s_val = r.read_string()?,
            (6, 5) => floats.push(f32::from_bits(r.read_fixed32()?)),
            (7, 0) => ints.push(r.read_varint()? as i64),
            (7, 2) => {
                let mut pr = PbReader::new(r.read_len_delimited()?);
                while !pr.is_eof() {
                    ints.push(pr.read_varint()? as i64);
                }
            }
            (20, 0) => attr_type = r.read_varint()? as i64,
            _ => r.skip_field(wt)?,
        }
    }
    let attr = match attr_type {
        1 => OnnxAttr::Float(f_val),
        2 => OnnxAttr::Int(i_val),
        3 => OnnxAttr::String(s_val),
        6 => OnnxAttr::Floats(floats),
        7 => OnnxAttr::Ints(ints),
        other => {
            return Err(OnnxError::Malformed(format!(
                "unsupported AttributeProto type {other} for '{name}'"
            )));
        }
    };
    Ok((name, attr))
}

fn decode_node(bytes: &[u8]) -> Result<OnnxNode, OnnxError> {
    let mut r = PbReader::new(bytes);
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut name = String::new();
    let mut op_type = String::new();
    let mut attrs = BTreeMap::new();
    while !r.is_eof() {
        let tag = r.read_varint()?;
        let (field, wt) = (tag >> 3, tag & 7);
        match (field, wt) {
            (1, 2) => inputs.push(r.read_string()?),
            (2, 2) => outputs.push(r.read_string()?),
            (3, 2) => name = r.read_string()?,
            (4, 2) => op_type = r.read_string()?,
            (5, 2) => {
                let (k, v) = decode_attr(r.read_len_delimited()?)?;
                attrs.insert(k, v);
            }
            _ => r.skip_field(wt)?,
        }
    }
    if op_type.is_empty() {
        return Err(OnnxError::Malformed("NodeProto missing op_type".into()));
    }
    Ok(OnnxNode {
        name,
        op_type,
        inputs,
        outputs,
        attrs,
    })
}

fn decode_graph(bytes: &[u8]) -> Result<OnnxGraph, OnnxError> {
    let mut r = PbReader::new(bytes);
    let mut name = String::new();
    let mut raw_nodes = Vec::new();
    let mut initializers = BTreeMap::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();

    while !r.is_eof() {
        let tag = r.read_varint()?;
        let (field, wt) = (tag >> 3, tag & 7);
        match (field, wt) {
            (1, 2) => raw_nodes.push(decode_node(r.read_len_delimited()?)?),
            (2, 2) => name = r.read_string()?,
            (5, 2) => {
                let t = decode_tensor_proto(r.read_len_delimited()?)?;
                initializers.insert(t.name.clone(), t);
            }
            (11, 2) => inputs.push(decode_value_info(r.read_len_delimited()?)?),
            (12, 2) => outputs.push(decode_value_info(r.read_len_delimited()?)?),
            _ => r.skip_field(wt)?,
        }
    }

    // Validate unique outputs, producer coverage, and acyclicity via Kahn's topological sort.
    let mut known_sources: BTreeSet<String> = BTreeSet::new();
    for inp in &inputs {
        known_sources.insert(inp.name.clone());
    }
    for init_name in initializers.keys() {
        known_sources.insert(init_name.clone());
    }

    let mut producer: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, node) in raw_nodes.iter().enumerate() {
        for out in &node.outputs {
            if out.is_empty() {
                continue;
            }
            if producer.insert(out.clone(), idx).is_some() {
                return Err(OnnxError::DuplicateOutput(out.clone()));
            }
        }
    }

    let n = raw_nodes.len();
    let mut in_degree = vec![0usize; n];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];

    for (idx, node) in raw_nodes.iter().enumerate() {
        for inp in &node.inputs {
            if inp.is_empty() {
                continue;
            }
            if let Some(&src_idx) = producer.get(inp) {
                adj[src_idx].push(idx);
                in_degree[idx] += 1;
            } else if !known_sources.contains(inp) {
                return Err(OnnxError::MissingInput {
                    node: if node.name.is_empty() {
                        format!("{}#{idx}", node.op_type)
                    } else {
                        node.name.clone()
                    },
                    input: inp.clone(),
                });
            }
        }
    }

    let mut queue = VecDeque::new();
    for (idx, &deg) in in_degree.iter().enumerate() {
        if deg == 0 {
            queue.push_back(idx);
        }
    }
    let mut order = Vec::with_capacity(n);
    while let Some(u) = queue.pop_front() {
        order.push(u);
        for &v in &adj[u] {
            in_degree[v] -= 1;
            if in_degree[v] == 0 {
                queue.push_back(v);
            }
        }
    }
    if order.len() != n {
        return Err(OnnxError::CyclicGraph(format!(
            "graph '{}' contains a cycle ({} of {n} nodes unresolvable)",
            name,
            n - order.len()
        )));
    }

    // Verify all declared graph outputs are produced by an input, initializer, or node.
    for out in &outputs {
        if !known_sources.contains(&out.name) && !producer.contains_key(&out.name) {
            return Err(OnnxError::MissingInput {
                node: "<graph_output>".into(),
                input: out.name.clone(),
            });
        }
    }

    let mut opt_nodes: Vec<Option<OnnxNode>> = raw_nodes.into_iter().map(Some).collect();
    let sorted_nodes: Vec<OnnxNode> = order
        .into_iter()
        .map(|i| opt_nodes[i].take().expect("unique topo index"))
        .collect();

    Ok(OnnxGraph {
        name,
        inputs,
        outputs,
        initializers,
        nodes: sorted_nodes,
    })
}

impl OnnxModel {
    /// Parse and validate an ONNX protobuf byte slice.
    pub fn parse(bytes: &[u8]) -> Result<Self, OnnxError> {
        let mut r = PbReader::new(bytes);
        let mut ir_version = 0i64;
        let mut opset_version = 0i64;
        let mut graph: Option<OnnxGraph> = None;

        while !r.is_eof() {
            let tag = r.read_varint()?;
            let (field, wt) = (tag >> 3, tag & 7);
            match (field, wt) {
                (1, 0) => ir_version = r.read_varint()? as i64,
                (7, 2) => graph = Some(decode_graph(r.read_len_delimited()?)?),
                (8, 2) => {
                    // OperatorSetIdProto { domain = 1, version = 2 }
                    let mut or = PbReader::new(r.read_len_delimited()?);
                    let mut domain = String::new();
                    let mut ver = 0i64;
                    while !or.is_eof() {
                        let otag = or.read_varint()?;
                        match (otag >> 3, otag & 7) {
                            (1, 2) => domain = or.read_string()?,
                            (2, 0) => ver = or.read_varint()? as i64,
                            _ => or.skip_field(otag & 7)?,
                        }
                    }
                    if domain.is_empty() {
                        opset_version = ver;
                    }
                }
                _ => r.skip_field(wt)?,
            }
        }
        let graph = graph.ok_or_else(|| OnnxError::Malformed("ModelProto missing graph".into()))?;
        Ok(Self {
            ir_version,
            opset_version,
            graph,
        })
    }

    /// Open a regular file (refusing symlinks) and parse it as an ONNX model.
    pub fn from_file(path: &Path) -> Result<Self, OnnxError> {
        let (mut f, _) =
            open_regular_file(path).map_err(|e| OnnxError::Malformed(e.to_string()))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)
            .map_err(|e| OnnxError::Malformed(e.to_string()))?;
        Self::parse(&buf)
    }
}

// ---------------------------------------------------------------------------
// Minimal safe protobuf wire encoder (for deterministic tests & export)
// ---------------------------------------------------------------------------

fn pb_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
            out.push(b);
        } else {
            out.push(b);
            break;
        }
    }
}

fn pb_tag(out: &mut Vec<u8>, field: u64, wt: u64) {
    pb_varint(out, (field << 3) | wt);
}

fn pb_bytes(out: &mut Vec<u8>, field: u64, data: &[u8]) {
    pb_tag(out, field, 2);
    pb_varint(out, data.len() as u64);
    out.extend_from_slice(data);
}

fn pb_string(out: &mut Vec<u8>, field: u64, s: &str) {
    pb_bytes(out, field, s.as_bytes());
}

fn encode_value_info(vi: &OnnxValueInfo) -> Vec<u8> {
    let mut shape_buf = Vec::new();
    for &d in &vi.shape {
        let mut dim_buf = Vec::new();
        pb_tag(&mut dim_buf, 1, 0);
        pb_varint(&mut dim_buf, d as u64);
        pb_bytes(&mut shape_buf, 1, &dim_buf);
    }
    let mut tt_buf = Vec::new();
    pb_tag(&mut tt_buf, 1, 0);
    pb_varint(&mut tt_buf, vi.dtype as u64);
    pb_bytes(&mut tt_buf, 2, &shape_buf);

    let mut type_buf = Vec::new();
    pb_bytes(&mut type_buf, 1, &tt_buf);

    let mut out = Vec::new();
    pb_string(&mut out, 1, &vi.name);
    pb_bytes(&mut out, 2, &type_buf);
    out
}

fn encode_tensor_proto(t: &OnnxTensor) -> Vec<u8> {
    let mut out = Vec::new();
    for &d in &t.shape {
        pb_tag(&mut out, 1, 0);
        pb_varint(&mut out, d as u64);
    }
    pb_tag(&mut out, 2, 0);
    pb_varint(&mut out, t.dtype as u64);
    pb_string(&mut out, 8, &t.name);
    pb_bytes(&mut out, 9, &t.raw_data);
    out
}

fn encode_attr(name: &str, attr: &OnnxAttr) -> Vec<u8> {
    let mut out = Vec::new();
    pb_string(&mut out, 1, name);
    match attr {
        OnnxAttr::Float(v) => {
            pb_tag(&mut out, 2, 5);
            out.extend_from_slice(&v.to_bits().to_le_bytes());
            pb_tag(&mut out, 20, 0);
            pb_varint(&mut out, 1);
        }
        OnnxAttr::Int(v) => {
            pb_tag(&mut out, 3, 0);
            pb_varint(&mut out, *v as u64);
            pb_tag(&mut out, 20, 0);
            pb_varint(&mut out, 2);
        }
        OnnxAttr::String(s) => {
            pb_string(&mut out, 4, s);
            pb_tag(&mut out, 20, 0);
            pb_varint(&mut out, 3);
        }
        OnnxAttr::Floats(vs) => {
            for v in vs {
                pb_tag(&mut out, 6, 5);
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            pb_tag(&mut out, 20, 0);
            pb_varint(&mut out, 6);
        }
        OnnxAttr::Ints(vs) => {
            for v in vs {
                pb_tag(&mut out, 7, 0);
                pb_varint(&mut out, *v as u64);
            }
            pb_tag(&mut out, 20, 0);
            pb_varint(&mut out, 7);
        }
    }
    out
}

fn encode_node(node: &OnnxNode) -> Vec<u8> {
    let mut out = Vec::new();
    for i in &node.inputs {
        pb_string(&mut out, 1, i);
    }
    for o in &node.outputs {
        pb_string(&mut out, 2, o);
    }
    if !node.name.is_empty() {
        pb_string(&mut out, 3, &node.name);
    }
    pb_string(&mut out, 4, &node.op_type);
    for (k, v) in &node.attrs {
        pb_bytes(&mut out, 5, &encode_attr(k, v));
    }
    out
}

/// Encode an [`OnnxModel`] into standard ONNX protobuf wire format.
pub fn encode_onnx(model: &OnnxModel) -> Vec<u8> {
    let mut gbuf = Vec::new();
    for n in &model.graph.nodes {
        pb_bytes(&mut gbuf, 1, &encode_node(n));
    }
    pb_string(&mut gbuf, 2, &model.graph.name);
    for init in model.graph.initializers.values() {
        pb_bytes(&mut gbuf, 5, &encode_tensor_proto(init));
    }
    for inp in &model.graph.inputs {
        pb_bytes(&mut gbuf, 11, &encode_value_info(inp));
    }
    for out_vi in &model.graph.outputs {
        pb_bytes(&mut gbuf, 12, &encode_value_info(out_vi));
    }

    let mut opset = Vec::new();
    pb_tag(&mut opset, 2, 0);
    pb_varint(&mut opset, model.opset_version as u64);

    let mut mbuf = Vec::new();
    pb_tag(&mut mbuf, 1, 0);
    pb_varint(&mut mbuf, model.ir_version as u64);
    pb_bytes(&mut mbuf, 7, &gbuf);
    pb_bytes(&mut mbuf, 8, &opset);
    mbuf
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn onnx_round_trip_and_cycle_detection() {
        let mut initializers = BTreeMap::new();
        initializers.insert(
            "W".into(),
            OnnxTensor::from_f32("W", vec![4, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        );
        let model = OnnxModel {
            ir_version: 9,
            opset_version: 17,
            graph: OnnxGraph {
                name: "tiny".into(),
                inputs: vec![OnnxValueInfo {
                    name: "X".into(),
                    dtype: OnnxDType::Float,
                    shape: vec![1, 4],
                }],
                outputs: vec![OnnxValueInfo {
                    name: "Y".into(),
                    dtype: OnnxDType::Float,
                    shape: vec![1, 2],
                }],
                initializers,
                nodes: vec![
                    OnnxNode {
                        name: "mm".into(),
                        op_type: "MatMul".into(),
                        inputs: vec!["X".into(), "W".into()],
                        outputs: vec!["H".into()],
                        attrs: BTreeMap::new(),
                    },
                    OnnxNode {
                        name: "act".into(),
                        op_type: "Relu".into(),
                        inputs: vec!["H".into()],
                        outputs: vec!["Y".into()],
                        attrs: BTreeMap::new(),
                    },
                ],
            },
        };

        let bytes = encode_onnx(&model);
        let parsed = OnnxModel::parse(&bytes).unwrap();
        assert_eq!(parsed, model);

        // Cyclic graph: node A -> B -> A must be rejected with CyclicGraph.
        let cyclic = OnnxModel {
            ir_version: 9,
            opset_version: 17,
            graph: OnnxGraph {
                name: "cyclic".into(),
                inputs: vec![OnnxValueInfo {
                    name: "X".into(),
                    dtype: OnnxDType::Float,
                    shape: vec![1, 4],
                }],
                outputs: vec![OnnxValueInfo {
                    name: "A".into(),
                    dtype: OnnxDType::Float,
                    shape: vec![1, 4],
                }],
                initializers: BTreeMap::new(),
                nodes: vec![
                    OnnxNode {
                        name: "n1".into(),
                        op_type: "Add".into(),
                        inputs: vec!["X".into(), "B".into()],
                        outputs: vec!["A".into()],
                        attrs: BTreeMap::new(),
                    },
                    OnnxNode {
                        name: "n2".into(),
                        op_type: "Relu".into(),
                        inputs: vec!["A".into()],
                        outputs: vec!["B".into()],
                        attrs: BTreeMap::new(),
                    },
                ],
            },
        };
        let cyc_bytes = encode_onnx(&cyclic);
        assert!(matches!(
            OnnxModel::parse(&cyc_bytes),
            Err(OnnxError::CyclicGraph(_))
        ));
    }
}
