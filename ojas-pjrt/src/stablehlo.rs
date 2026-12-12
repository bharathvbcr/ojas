//! StableHLO MLIR builder and shape-keyed PJRT executable cache.
//!
//! Every single-op dispatch in [`crate::PjrtBackend`] and every whole-model
//! lowering in [`crate::StableHloGraph`] constructs a typed StableHLO MLIR
//! module (`format = "mlir"`) and compiles it once per `(program, shapes, dtypes)`
//! through `PJRT_Client_Compile`, caching the resulting `PJRT_LoadedExecutable`.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ojas_core::{DType, OjasError};

use crate::ffi::{PjrtClientHandle, RawPjrtExecutable};

/// Format a shape + dtype as a StableHLO MLIR tensor type, e.g. `tensor<2x4xf32>`.
pub fn mlir_tensor_type(shape: &[usize], dtype: DType) -> String {
    let elem = match dtype {
        DType::F32 => "f32",
        DType::Bf16 => "bf16",
        DType::F16 => "f16",
        DType::U32 => "ui32",
    };
    if shape.is_empty() {
        format!("tensor<{elem}>")
    } else {
        let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        format!("tensor<{}x{elem}>", dims.join("x"))
    }
}

/// A single SSA operation inside a [`StableHloModule`].
#[derive(Clone, Debug)]
pub struct StableHloOp {
    /// Canonical ojas op name (also emitted in `stablehlo.custom_call @ojas.<name>` or native op).
    pub name: String,
    /// StableHLO MLIR instruction mnemonic (e.g. `stablehlo.add`, `stablehlo.dot_general`).
    pub mlir_op: String,
    /// Input SSA value ids.
    pub inputs: Vec<usize>,
    /// Output SSA value ids (1 or more).
    pub outputs: Vec<usize>,
    /// Output shapes and dtypes corresponding to `outputs`.
    pub out_types: Vec<(Vec<usize>, DType)>,
    /// Key-value attributes (encoded as MLIR attributes and parsed by the mock executor).
    pub attrs: Vec<(String, String)>,
}

/// Typed StableHLO MLIR module builder.
#[derive(Clone, Debug)]
pub struct StableHloModule {
    pub module_name: String,
    pub arg_types: Vec<(usize, Vec<usize>, DType)>,
    pub value_types: Vec<(Vec<usize>, DType)>,
    pub ops: Vec<StableHloOp>,
}

impl StableHloModule {
    pub fn new(module_name: impl Into<String>) -> Self {
        Self {
            module_name: module_name.into(),
            arg_types: Vec::new(),
            value_types: Vec::new(),
            ops: Vec::new(),
        }
    }

    /// Add a function argument `%vN` and return its SSA value id.
    pub fn add_arg(&mut self, shape: Vec<usize>, dtype: DType) -> usize {
        let id = self.value_types.len();
        self.arg_types.push((id, shape.clone(), dtype));
        self.value_types.push((shape, dtype));
        id
    }

    /// Append an operation with one or more outputs and return the output SSA value ids.
    pub fn push_op(
        &mut self,
        name: impl Into<String>,
        mlir_op: impl Into<String>,
        inputs: Vec<usize>,
        out_types: Vec<(Vec<usize>, DType)>,
        attrs: Vec<(String, String)>,
    ) -> Vec<usize> {
        let mut outputs = Vec::with_capacity(out_types.len());
        for (shape, dtype) in &out_types {
            let id = self.value_types.len();
            self.value_types.push((shape.clone(), *dtype));
            outputs.push(id);
        }
        self.ops.push(StableHloOp {
            name: name.into(),
            mlir_op: mlir_op.into(),
            inputs,
            outputs: outputs.clone(),
            out_types,
            attrs,
        });
        outputs
    }

    /// Emit valid StableHLO MLIR text returning the specified output SSA value ids.
    pub fn emit_mlir(&self, results: &[usize]) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "module @{} {{", self.module_name);
        let args_str: Vec<String> = self
            .arg_types
            .iter()
            .map(|(id, s, d)| format!("%v{id}: {}", mlir_tensor_type(s, *d)))
            .collect();
        let res_types: Vec<String> = results
            .iter()
            .map(|&id| {
                let (ref s, d) = self.value_types[id];
                mlir_tensor_type(s, d)
            })
            .collect();
        let ret_sig = if res_types.len() == 1 {
            res_types[0].clone()
        } else {
            format!("({})", res_types.join(", "))
        };
        let _ = writeln!(
            out,
            "  func.func @main({}) -> {} {{",
            args_str.join(", "),
            ret_sig
        );

        for op in &self.ops {
            let lhs = if op.outputs.len() == 1 {
                format!("%v{}", op.outputs[0])
            } else {
                let names: Vec<String> = op.outputs.iter().map(|id| format!("%v{id}")).collect();
                names.join(", ")
            };
            let ins: Vec<String> = op.inputs.iter().map(|id| format!("%v{id}")).collect();
            let in_tys: Vec<String> = op
                .inputs
                .iter()
                .map(|&id| {
                    let (ref s, d) = self.value_types[id];
                    mlir_tensor_type(s, d)
                })
                .collect();
            let out_tys: Vec<String> = op
                .out_types
                .iter()
                .map(|(s, d)| mlir_tensor_type(s, *d))
                .collect();
            let out_ty_str = if out_tys.len() == 1 {
                out_tys[0].clone()
            } else {
                format!("({})", out_tys.join(", "))
            };
            let attrs_str = if op.attrs.is_empty() {
                String::new()
            } else {
                let kv: Vec<String> = op
                    .attrs
                    .iter()
                    .map(|(k, v)| format!("{k} = \"{v}\""))
                    .collect();
                format!(" {{{}}}", kv.join(", "))
            };
            let _ = writeln!(
                out,
                "    {lhs} = \"{}\"({}) {{ojas_op = \"{}\"{}}} : ({}) -> {}",
                op.mlir_op,
                ins.join(", "),
                op.name,
                if attrs_str.is_empty() {
                    String::new()
                } else {
                    format!(", {}", &attrs_str[2..attrs_str.len() - 1])
                },
                in_tys.join(", "),
                out_ty_str
            );
        }

        let ret_vals: Vec<String> = results.iter().map(|id| format!("%v{id}")).collect();
        let _ = writeln!(
            out,
            "    return {} : {}",
            ret_vals.join(", "),
            res_types.join(", ")
        );
        out.push_str("  }\n}\n");
        out
    }

    /// Convenience helper for building a single-op StableHLO module.
    pub fn single_op(
        name: &str,
        mlir_op: &str,
        inputs: &[(&[usize], DType)],
        outputs: &[(&[usize], DType)],
        attrs: Vec<(String, String)>,
    ) -> String {
        let mut m = Self::new(format!("ojas_{name}"));
        let mut in_ids = Vec::with_capacity(inputs.len());
        for &(shape, dtype) in inputs {
            in_ids.push(m.add_arg(shape.to_vec(), dtype));
        }
        let out_specs: Vec<(Vec<usize>, DType)> =
            outputs.iter().map(|&(s, d)| (s.to_vec(), d)).collect();
        let out_ids = m.push_op(name, mlir_op, in_ids, out_specs, attrs);
        m.emit_mlir(&out_ids)
    }
}

/// Shape-keyed cache of compiled `PJRT_LoadedExecutable`s.
///
/// Keyed by the canonical StableHLO MLIR string (which encodes the exact op
/// sequence, input/output shapes, dtypes, and attributes), ensuring each
/// graph or op shape is compiled once per session.
pub struct ExecutableCache {
    entries: Mutex<HashMap<String, Arc<RawPjrtExecutable>>>,
    compile_count: AtomicU64,
    cache_hits: AtomicU64,
}

impl ExecutableCache {
    pub fn new() -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
            compile_count: AtomicU64::new(0),
            cache_hits: AtomicU64::new(0),
        }
    }

    /// Return a cached executable for `mlir`, compiling it via `PJRT_Client_Compile` on miss.
    pub(crate) fn get_or_compile(
        &self,
        client: &Arc<PjrtClientHandle>,
        mlir: &str,
    ) -> Result<Arc<RawPjrtExecutable>, OjasError> {
        {
            let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(exec) = guard.get(mlir) {
                self.cache_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(Arc::clone(exec));
            }
        }
        let compiled = client.compile_stablehlo(mlir)?;
        self.compile_count.fetch_add(1, Ordering::Relaxed);
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let entry = guard
            .entry(mlir.to_string())
            .or_insert_with(|| Arc::clone(&compiled));
        Ok(Arc::clone(entry))
    }

    /// Number of `PJRT_Client_Compile` invocations performed by this cache.
    pub fn compile_count(&self) -> u64 {
        self.compile_count.load(Ordering::Relaxed)
    }

    /// Number of cache hits served without recompiling.
    pub fn cache_hits(&self) -> u64 {
        self.cache_hits.load(Ordering::Relaxed)
    }
}

impl Default for ExecutableCache {
    fn default() -> Self {
        Self::new()
    }
}
