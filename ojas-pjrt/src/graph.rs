//! Whole-graph StableHLO lowering executor implementing [`ojas_model::Graph`].
//!
//! [`StableHloGraph`] records a full nanolab GPT forward/inference (or loss)
//! computation into a single [`StableHloModule`], compiles it once per shape
//! via `PJRT_Client_Compile` into [`PjrtBackend::executable_cache`], and
//! executes the compiled program in a single `PJRT_LoadedExecutable_Execute`
//! call on TPU or Trainium.

use std::any::Any;
use std::sync::Arc;

use ojas_core::{
    sdpa_scale, shape_product, BackendCore, BackendId, Budget, CeChunk, DType, DeviceBuffer,
    OjasError, PlacedAffine, Tensor,
};
use ojas_model::{Graph, ModelSpec};

use crate::backend::PjrtBackend;
use crate::stablehlo::StableHloModule;

/// Zero-allocation metadata buffer so `Graph::tensor` can inspect exact shapes
/// and dtypes of traced SSA nodes without charging the user's [`Budget`] or
/// allocating host/device memory before whole-graph compilation.
#[derive(Debug)]
struct ShapeMetaBuffer {
    backend_id: BackendId,
    byte_len: usize,
}

impl DeviceBuffer for ShapeMetaBuffer {
    fn backend(&self) -> BackendId {
        self.backend_id
    }

    fn byte_len(&self) -> usize {
        self.byte_len
    }

    fn read_bytes(&self, _offset: usize, _len: usize) -> Result<Vec<u8>, OjasError> {
        Err(OjasError::Unsupported {
            op: "ShapeMetaBuffer::read_bytes",
            detail:
                "symbolic StableHloGraph intermediate has not been executed yet; call execute()"
                    .to_string(),
        })
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        Some(self)
    }
}

/// An SSA value inside a [`StableHloGraph`].
#[derive(Clone, Debug)]
pub struct GraphVal {
    pub ssa_id: usize,
    pub shape: Vec<usize>,
    pub dtype: DType,
}

/// Whole-graph StableHLO lowering executor for [`PjrtBackend`].
///
/// Implements [`ojas_model::Graph`] so `ojas_model::forward_logits`,
/// `ojas_model::forward_loss`, and custom model graphs lower directly to a
/// single StableHLO MLIR module that compiles once per shape.
pub struct StableHloGraph<'a> {
    backend: &'a PjrtBackend,
    module: StableHloModule,
    arg_tensors: Vec<Tensor>,
    meta_tensors: Vec<Tensor>,
    meta_budget: Budget,
}

impl<'a> StableHloGraph<'a> {
    /// Start recording a new StableHLO graph targeting `backend`.
    pub fn new(backend: &'a PjrtBackend) -> Self {
        Self {
            backend,
            module: StableHloModule::new("ojas_graph"),
            arg_tensors: Vec::new(),
            meta_tensors: Vec::new(),
            meta_budget: Budget::new(u64::MAX / 2),
        }
    }

    /// Emit the StableHLO MLIR text for the recorded graph returning `outputs`.
    pub fn emit_mlir(&self, outputs: &[&GraphVal]) -> String {
        let ids: Vec<usize> = outputs.iter().map(|v| v.ssa_id).collect();
        self.module.emit_mlir(&ids)
    }

    /// Compile (once per shape, via [`PjrtBackend::executable_cache`]) and
    /// execute the entire lowered StableHLO graph in a single PJRT launch.
    pub fn execute(&self, outputs: &[&GraphVal]) -> Result<Vec<Tensor>, OjasError> {
        let mlir = self.emit_mlir(outputs);
        let in_refs: Vec<&Tensor> = self.arg_tensors.iter().collect();
        let out_specs: Vec<(&[usize], DType)> = outputs
            .iter()
            .map(|v| (v.shape.as_slice(), v.dtype))
            .collect();
        self.backend
            .run_mlir_program(&mlir, &in_refs, &out_specs, "stablehlo_graph_execute")
    }

    /// Convenience helper for graphs with a single output value.
    pub fn execute_one(&self, output: &GraphVal) -> Result<Tensor, OjasError> {
        let mut res = self.execute(&[output])?;
        Ok(res.remove(0))
    }

    /// Number of lowered StableHLO operations recorded in this graph.
    pub fn op_count(&self) -> usize {
        self.module.ops.len()
    }

    fn make_meta(&self, shape: &[usize], dtype: DType) -> Result<Tensor, OjasError> {
        let elems = shape_product(shape)?;
        let byte_len = elems.saturating_mul(dtype.size());
        let res = self.meta_budget.try_reserve(byte_len as u64)?;
        let buf = Arc::new(ShapeMetaBuffer {
            backend_id: self.backend.id(),
            byte_len,
        });
        Tensor::from_device_reserved(buf, shape, dtype, res)
    }

    fn bind_input(&mut self, value: &Tensor) -> Result<GraphVal, OjasError> {
        let dev = self.backend.upload(value)?;
        let shape = dev.shape().to_vec();
        let dtype = dev.dtype();
        let ssa_id = self.module.add_arg(shape.clone(), dtype);
        self.arg_tensors.push(dev.clone());
        self.meta_tensors.push(dev);
        Ok(GraphVal {
            ssa_id,
            shape,
            dtype,
        })
    }

    fn push_single(
        &mut self,
        name: &str,
        mlir_op: &str,
        inputs: Vec<usize>,
        out_shape: Vec<usize>,
        out_dtype: DType,
        attrs: Vec<(String, String)>,
    ) -> Result<GraphVal, OjasError> {
        let ids = self.module.push_op(
            name,
            mlir_op,
            inputs,
            vec![(out_shape.clone(), out_dtype)],
            attrs,
        );
        let meta = self.make_meta(&out_shape, out_dtype)?;
        self.meta_tensors.push(meta);
        Ok(GraphVal {
            ssa_id: ids[0],
            shape: out_shape,
            dtype: out_dtype,
        })
    }
}

impl Graph for StableHloGraph<'_> {
    type V = GraphVal;

    fn backend_id(&self) -> BackendId {
        self.backend.id()
    }

    fn check_spec(&self, spec: &ModelSpec) -> Result<(), OjasError> {
        spec.validate()
    }

    fn param(&mut self, value: &Tensor) -> Result<Self::V, OjasError> {
        self.bind_input(value)
    }

    fn frozen(&mut self, value: &Tensor) -> Result<Self::V, OjasError> {
        self.bind_input(value)
    }

    fn tensor<'a>(&'a self, v: &'a Self::V) -> Result<&'a Tensor, OjasError> {
        self.meta_tensors
            .get(v.ssa_id)
            .ok_or_else(|| OjasError::OutOfRange {
                op: "StableHloGraph::tensor",
                detail: format!("unknown SSA id {}", v.ssa_id),
            })
    }

    fn embedding(&mut self, table: &Self::V, ids: &Tensor) -> Result<Self::V, OjasError> {
        let ids_v = self.bind_input(ids)?;
        let vocab = *table.shape.first().unwrap_or(&0);
        let dim = *table.shape.get(1).unwrap_or(&0);
        let mut out_shape = ids_v.shape.clone();
        out_shape.push(dim);
        self.push_single(
            "embedding_forward",
            "stablehlo.gather",
            vec![table.ssa_id, ids_v.ssa_id],
            out_shape,
            DType::F32,
            vec![
                ("vocab".to_string(), vocab.to_string()),
                ("dim".to_string(), dim.to_string()),
            ],
        )
    }

    fn linear(&mut self, x: &Self::V, w: &Self::V) -> Result<Self::V, OjasError> {
        let out_features = w.shape[0];
        let in_features = w.shape[1];
        let mut out_shape = x.shape.clone();
        if let Some(last) = out_shape.last_mut() {
            *last = out_features;
        }
        let rows: usize = x.shape[..x.shape.len().saturating_sub(1)].iter().product();
        self.push_single(
            "linear_forward",
            "stablehlo.dot_general",
            vec![x.ssa_id, w.ssa_id],
            out_shape,
            DType::F32,
            vec![
                ("rows".to_string(), rows.to_string()),
                ("in_features".to_string(), in_features.to_string()),
                ("out_features".to_string(), out_features.to_string()),
            ],
        )
    }

    fn linear_q(&mut self, _x: &Self::V, _q: &PlacedAffine) -> Result<Self::V, OjasError> {
        Err(OjasError::Unsupported {
            op: "linear_q",
            detail: "PJRT StableHloGraph does not yet lower affine-quantised weights".to_string(),
        })
    }

    fn rms_norm(&mut self, x: &Self::V, w: &Self::V, eps: f32) -> Result<Self::V, OjasError> {
        let dim = *x.shape.last().unwrap_or(&0);
        let rows: usize = x.shape[..x.shape.len().saturating_sub(1)].iter().product();
        self.push_single(
            "rms_norm_forward",
            "stablehlo.custom_call",
            vec![x.ssa_id, w.ssa_id],
            x.shape.clone(),
            DType::F32,
            vec![
                ("rows".to_string(), rows.to_string()),
                ("dim".to_string(), dim.to_string()),
                ("eps".to_string(), format!("{:.9e}", eps)),
            ],
        )
    }

    fn rope(&mut self, x: &Self::V, cos: &Tensor, sin: &Tensor) -> Result<Self::V, OjasError> {
        let cos_v = self.bind_input(cos)?;
        let sin_v = self.bind_input(sin)?;
        let (batch, seq, heads, head_dim) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
        self.push_single(
            "rope_half_split_forward",
            "stablehlo.custom_call",
            vec![x.ssa_id, cos_v.ssa_id, sin_v.ssa_id],
            x.shape.clone(),
            DType::F32,
            vec![
                ("batch".to_string(), batch.to_string()),
                ("seq".to_string(), seq.to_string()),
                ("heads".to_string(), heads.to_string()),
                ("head_dim".to_string(), head_dim.to_string()),
            ],
        )
    }

    fn permute(&mut self, x: &Self::V, dims: &[usize]) -> Result<Self::V, OjasError> {
        let out_shape: Vec<usize> = dims.iter().map(|&d| x.shape[d]).collect();
        let perm_attr = dims
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        self.push_single(
            "permute",
            "stablehlo.transpose",
            vec![x.ssa_id],
            out_shape,
            x.dtype,
            vec![("permutation".to_string(), perm_attr)],
        )
    }

    fn sdpa(
        &mut self,
        q: &Self::V,
        k: &Self::V,
        v: &Self::V,
        window: Option<usize>,
    ) -> Result<Self::V, OjasError> {
        let (batch, heads, seq, head_dim) = (q.shape[0], q.shape[1], q.shape[2], q.shape[3]);
        let kv_heads = k.shape[1];
        let scale = sdpa_scale(head_dim as u32)?;
        let ids = self.module.push_op(
            "causal_sdpa_forward",
            "stablehlo.custom_call",
            vec![q.ssa_id, k.ssa_id, v.ssa_id],
            vec![
                (q.shape.clone(), DType::F32),
                (vec![batch, heads, seq], DType::F32),
            ],
            vec![
                ("batch".to_string(), batch.to_string()),
                ("heads".to_string(), heads.to_string()),
                ("kv_heads".to_string(), kv_heads.to_string()),
                ("seq".to_string(), seq.to_string()),
                ("head_dim".to_string(), head_dim.to_string()),
                ("window".to_string(), window.unwrap_or(0).to_string()),
                ("scale".to_string(), format!("{:.9e}", scale)),
            ],
        );
        self.meta_tensors
            .push(self.make_meta(&q.shape, DType::F32)?);
        self.meta_tensors
            .push(self.make_meta(&[batch, heads, seq], DType::F32)?);
        Ok(GraphVal {
            ssa_id: ids[0],
            shape: q.shape.clone(),
            dtype: DType::F32,
        })
    }

    fn cached_attn(
        &mut self,
        q: &Self::V,
        k_cache: &Self::V,
        v_cache: &Self::V,
        kv_len: usize,
        window: Option<usize>,
    ) -> Result<Self::V, OjasError> {
        let (batch, tq, heads, head_dim) = (q.shape[0], q.shape[1], q.shape[2], q.shape[3]);
        let tcap = k_cache.shape[1];
        let kv_heads = k_cache.shape[2];
        let scale = sdpa_scale(head_dim as u32)?;
        self.push_single(
            "cached_attention_forward",
            "stablehlo.custom_call",
            vec![q.ssa_id, k_cache.ssa_id, v_cache.ssa_id],
            q.shape.clone(),
            DType::F32,
            vec![
                ("batch".to_string(), batch.to_string()),
                ("tq".to_string(), tq.to_string()),
                ("tcap".to_string(), tcap.to_string()),
                ("heads".to_string(), heads.to_string()),
                ("kv_heads".to_string(), kv_heads.to_string()),
                ("head_dim".to_string(), head_dim.to_string()),
                ("kv_len".to_string(), kv_len.to_string()),
                ("window".to_string(), window.unwrap_or(0).to_string()),
                ("scale".to_string(), format!("{:.9e}", scale)),
            ],
        )
    }

    fn gate(
        &mut self,
        x: &Self::V,
        w: &Self::V,
        b: &Self::V,
        attn: &Self::V,
    ) -> Result<Self::V, OjasError> {
        let heads = w.shape[0];
        let d_model = w.shape[1];
        let head_dim = *attn.shape.last().unwrap_or(&0);
        let rows: usize = x.shape[..x.shape.len().saturating_sub(1)].iter().product();
        self.push_single(
            "per_head_sigmoid_gate_forward",
            "stablehlo.custom_call",
            vec![x.ssa_id, w.ssa_id, b.ssa_id, attn.ssa_id],
            attn.shape.clone(),
            DType::F32,
            vec![
                ("rows".to_string(), rows.to_string()),
                ("heads".to_string(), heads.to_string()),
                ("d_model".to_string(), d_model.to_string()),
                ("head_dim".to_string(), head_dim.to_string()),
            ],
        )
    }

    fn vres(&mut self, v: &Self::V, v0: &Self::V, lambda: &Self::V) -> Result<Self::V, OjasError> {
        self.push_single(
            "value_residual_blend_forward",
            "stablehlo.custom_call",
            vec![v.ssa_id, v0.ssa_id, lambda.ssa_id],
            v.shape.clone(),
            DType::F32,
            vec![],
        )
    }

    fn silu(&mut self, x: &Self::V) -> Result<Self::V, OjasError> {
        self.push_single(
            "silu_forward",
            "stablehlo.custom_call",
            vec![x.ssa_id],
            x.shape.clone(),
            DType::F32,
            vec![],
        )
    }

    fn sigmoid(&mut self, x: &Self::V) -> Result<Self::V, OjasError> {
        self.push_single(
            "sigmoid_forward",
            "stablehlo.logistic",
            vec![x.ssa_id],
            x.shape.clone(),
            DType::F32,
            vec![],
        )
    }

    fn tanh(&mut self, _x: &Self::V) -> Result<Self::V, OjasError> {
        Err(OjasError::Unsupported {
            op: "tanh_forward",
            detail: "tanh_forward not yet lowered in StableHloGraph".to_string(),
        })
    }

    fn reduce_sum(&mut self, _x: &Self::V, _axis: usize) -> Result<Self::V, OjasError> {
        Err(OjasError::Unsupported {
            op: "reduce_sum",
            detail: "reduce_sum not yet lowered in StableHloGraph".to_string(),
        })
    }

    fn reduce_mean(&mut self, _x: &Self::V, _axis: usize) -> Result<Self::V, OjasError> {
        Err(OjasError::Unsupported {
            op: "reduce_mean",
            detail: "reduce_mean not yet lowered in StableHloGraph".to_string(),
        })
    }

    fn avg_pool2d(
        &mut self,
        _x: &Self::V,
        _kernel: [usize; 2],
        _stride: [usize; 2],
    ) -> Result<Self::V, OjasError> {
        Err(OjasError::Unsupported {
            op: "avg_pool2d",
            detail: "avg_pool2d not yet lowered in StableHloGraph".to_string(),
        })
    }

    fn batch_norm2d_eval(
        &mut self,
        _x: &Self::V,
        _w: &Self::V,
        _b: &Self::V,
        _running_mean: &Tensor,
        _running_var: &Tensor,
        _eps: f32,
    ) -> Result<Self::V, OjasError> {
        Err(OjasError::Unsupported {
            op: "batch_norm2d_eval",
            detail: "batch_norm2d_eval not yet lowered in StableHloGraph".to_string(),
        })
    }

    fn gdn_log_decay(
        &mut self,
        _a: &Self::V,
        _a_log: &Self::V,
        _dt_bias: &Self::V,
    ) -> Result<Self::V, OjasError> {
        Err(OjasError::Unsupported {
            op: "gdn_log_decay",
            detail: "gdn_log_decay not yet lowered in StableHloGraph".to_string(),
        })
    }

    fn conv1d_silu(&mut self, _x: &Self::V, _w: &Self::V) -> Result<Self::V, OjasError> {
        Err(OjasError::Unsupported {
            op: "conv1d_silu",
            detail: "conv1d_silu not yet lowered in StableHloGraph".to_string(),
        })
    }

    fn gdn(
        &mut self,
        _q: &Self::V,
        _k: &Self::V,
        _v: &Self::V,
        _g: &Self::V,
        _beta: &Self::V,
    ) -> Result<Self::V, OjasError> {
        Err(OjasError::Unsupported {
            op: "gdn",
            detail: "gdn not yet lowered in StableHloGraph".to_string(),
        })
    }

    fn gated_rms_norm(
        &mut self,
        _x: &Self::V,
        _z: &Self::V,
        _w: &Self::V,
        _eps: f32,
    ) -> Result<Self::V, OjasError> {
        Err(OjasError::Unsupported {
            op: "gated_rms_norm",
            detail: "gated_rms_norm not yet lowered in StableHloGraph".to_string(),
        })
    }

    fn rope_partial(
        &mut self,
        _x: &Self::V,
        _cos: &Tensor,
        _sin: &Tensor,
    ) -> Result<Self::V, OjasError> {
        Err(OjasError::Unsupported {
            op: "rope_partial",
            detail: "rope_partial not yet lowered in StableHloGraph".to_string(),
        })
    }

    fn mul(&mut self, a: &Self::V, b: &Self::V) -> Result<Self::V, OjasError> {
        self.push_single(
            "mul_forward",
            "stablehlo.multiply",
            vec![a.ssa_id, b.ssa_id],
            a.shape.clone(),
            DType::F32,
            vec![],
        )
    }

    fn add(&mut self, x: &Self::V, y: &Self::V) -> Result<Self::V, OjasError> {
        self.push_single(
            "add_forward",
            "stablehlo.add",
            vec![x.ssa_id, y.ssa_id],
            x.shape.clone(),
            DType::F32,
            vec![],
        )
    }

    fn linear_acc(
        &mut self,
        base: Self::V,
        x: &Self::V,
        w: &Self::V,
    ) -> Result<Self::V, OjasError> {
        let out_features = w.shape[0];
        let in_features = w.shape[1];
        let rows: usize = x.shape[..x.shape.len().saturating_sub(1)].iter().product();
        self.push_single(
            "linear_accumulate",
            "stablehlo.dot_general",
            vec![base.ssa_id, x.ssa_id, w.ssa_id],
            base.shape.clone(),
            DType::F32,
            vec![
                ("rows".to_string(), rows.to_string()),
                ("in_features".to_string(), in_features.to_string()),
                ("out_features".to_string(), out_features.to_string()),
            ],
        )
    }

    fn reshape(&mut self, x: &Self::V, shape: &[usize]) -> Result<Self::V, OjasError> {
        let want = shape_product(shape)?;
        let have = shape_product(&x.shape)?;
        if want != have {
            return Err(OjasError::Shape {
                op: "reshape",
                detail: format!(
                    "cannot reshape {:?} ({have} elems) to {shape:?} ({want} elems)",
                    x.shape
                ),
            });
        }
        let shape_attr = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        self.push_single(
            "reshape",
            "stablehlo.reshape",
            vec![x.ssa_id],
            shape.to_vec(),
            x.dtype,
            vec![("shape".to_string(), shape_attr)],
        )
    }

    fn lin_ce(
        &mut self,
        x: &Self::V,
        w: &Self::V,
        targets: &Tensor,
        ignore: Option<u32>,
        _chunk: CeChunk,
    ) -> Result<Self::V, OjasError> {
        let logits = self.linear(x, w)?;
        let targets_v = self.bind_input(targets)?;
        let rows = x.shape[0];
        let vocab = w.shape[0];
        let mut attrs = vec![
            ("rows".to_string(), rows.to_string()),
            ("vocab".to_string(), vocab.to_string()),
        ];
        if let Some(ig) = ignore {
            attrs.push(("ignore_index".to_string(), ig.to_string()));
        }
        self.push_single(
            "cross_entropy_mean_forward",
            "stablehlo.custom_call",
            vec![logits.ssa_id, targets_v.ssa_id],
            vec![],
            DType::F32,
            attrs,
        )
    }

    fn checkpoint<F>(&mut self, body: F) -> Result<Vec<Self::V>, OjasError>
    where
        Self: Sized,
        F: FnOnce(&mut Self) -> Result<Vec<Self::V>, OjasError>,
    {
        body(self)
    }
}
