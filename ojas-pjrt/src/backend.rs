//! Native PJRT StableHLO backend for Google TPU and AWS Trainium.
//!
//! [`PjrtBackend`] implements [`ojas_core::Backend`] (via [`BackendCore`],
//! [`BackendFloat`], [`BackendInt`], and [`BackendModule`]) over the OpenXLA
//! PJRT C API for both [`ojas_device::Device::Tpu`] and
//! [`ojas_device::Device::Trainium`].
//!
//! Every op lowers to a typed StableHLO MLIR module compiled once per shape
//! into [`ExecutableCache`] and executed via `PJRT_LoadedExecutable_Execute`.
//! Device memory allocations reserve against [`ojas_core::Budget`] first, and
//! [`BackendInt::argmax_rows`] / [`BackendInt::topk_rows`] execute natively on
//! device without host-download fallback.

use std::sync::Arc;

use ojas_core::{
    accumulate_grad_dims, adamw_step_dims, argmax_rows_dims, cached_attention_dims,
    causal_sdpa_backward_dims, causal_sdpa_forward_dims, check_adamw, clip_grad_norm_dims,
    clip_scale, cross_entropy_mean_backward_dims, cross_entropy_mean_forward_dims,
    embedding_backward_dims, embedding_forward_dims, kv_cache_write_dims, linear_accumulate_dims,
    linear_backward_dims, linear_backward_weight_dims, linear_ce_dims, linear_forward_dims,
    mul_backward_dims, mul_forward_dims, muon_ns5_step_dims, per_head_sigmoid_gate_backward_dims,
    per_head_sigmoid_gate_forward_dims, permute_dims, refuse_bf16_operands, require_ns5,
    residual_add_backward_dims, residual_add_forward_dims, rms_norm_backward_dims,
    rms_norm_forward_dims, rope_half_split_backward_dims, rope_half_split_forward_dims,
    scale_forward_dims, sdpa_scale, shape_product, sigmoid_backward_dims, sigmoid_forward_dims,
    silu_backward_dims, silu_forward_dims, topk_rows_dims, value_residual_blend_backward_dims,
    value_residual_blend_forward_dims, AdamWConfig, AdamWScalars, BackendCapabilities, BackendCore,
    BackendFloat, BackendId, BackendInt, BackendModule, Budget, CeChunk, CeGrads, DType, LinearCe,
    MuonNs5Config, Numerics, OjasError, OptimizerKind, PerHeadGateGrad, Tensor, ValueResidualGrad,
    MUON_NS5_A, MUON_NS5_B, MUON_NS5_C, MUON_NS_EPS,
};
use ojas_device::DeviceError;

use crate::buffer::PjrtBuffer;
use crate::ffi::{PjrtBuffer as RawPjrtBuf, PjrtClientHandle, PjrtTarget};
use crate::memory::PjrtMemory;
use crate::stablehlo::{ExecutableCache, StableHloModule};

/// Maximum `k` supported by on-device PJRT `topk_rows`.
pub const PJRT_TOPK_MAX_K: usize = 1024;

/// Canonical list of ops supported by [`PjrtBackend`].
pub const PJRT_SUPPORTED_OPS: &[&str] = &[
    "silu_forward",
    "silu_backward",
    "sigmoid_forward",
    "sigmoid_backward",
    "mul_forward",
    "mul_backward",
    "add_forward",
    "add_backward",
    "scale_forward",
    "scale_grad",
    "clip_grad_norm",
    "accumulate_grad",
    "linear_accumulate",
    "embedding_forward",
    "embedding_backward",
    "linear_forward",
    "linear_backward",
    "linear_backward_input",
    "linear_backward_weight",
    "rms_norm_forward",
    "rms_norm_backward",
    "rope_half_split_forward",
    "rope_half_split_backward",
    "causal_sdpa_forward",
    "causal_sdpa_backward",
    "per_head_sigmoid_gate_forward",
    "per_head_sigmoid_gate_backward",
    "value_residual_blend_forward",
    "value_residual_blend_backward",
    "cross_entropy_mean_forward",
    "cross_entropy_mean_backward",
    "adamw_step",
    "muon_ns5_step",
    "linear_cross_entropy_mean",
    "cached_attention_forward",
    "kv_cache_write",
    "permute",
    "argmax_rows",
    "topk_rows",
];

/// PJRT StableHLO backend for Google TPU (`Device::Tpu`) and AWS Trainium (`Device::Trainium`).
#[derive(Clone)]
pub struct PjrtBackend {
    client: Arc<PjrtClientHandle>,
    cache: Arc<ExecutableCache>,
    budget: Budget,
    numerics: Numerics,
}

impl PjrtBackend {
    /// Open a PJRT backend for `target` (`Tpu` or `Trainium`) at `ordinal`.
    ///
    /// Fails closed with [`DeviceError::NoDevice`] if the vendor PJRT plugin
    /// (`libtpu.so` or `libneuronpjrt.so`) or an addressable device is absent.
    pub fn open(target: PjrtTarget, ordinal: usize, budget: Budget) -> Result<Self, DeviceError> {
        let client = PjrtClientHandle::open_dynamic(target, ordinal)?;
        Ok(Self {
            client,
            cache: Arc::new(ExecutableCache::new()),
            budget,
            numerics: Numerics::Fast,
        })
    }

    /// Open a Google TPU PJRT backend (`libtpu.so`).
    pub fn open_tpu(ordinal: usize, budget: Budget) -> Result<Self, DeviceError> {
        Self::open(PjrtTarget::Tpu, ordinal, budget)
    }

    /// Open an AWS Trainium PJRT backend (`libneuronpjrt.so`).
    pub fn open_trainium(ordinal: usize, budget: Budget) -> Result<Self, DeviceError> {
        Self::open(PjrtTarget::Trainium, ordinal, budget)
    }

    #[cfg(test)]
    pub(crate) fn from_client(client: Arc<PjrtClientHandle>, budget: Budget) -> Self {
        Self {
            client,
            cache: Arc::new(ExecutableCache::new()),
            budget,
            numerics: Numerics::Fast,
        }
    }

    /// Hardware target (`Tpu` or `Trainium`).
    pub fn target(&self) -> PjrtTarget {
        self.client.target()
    }

    /// Device ordinal.
    pub fn ordinal(&self) -> usize {
        self.client.ordinal()
    }

    /// Memory probe for this PJRT device.
    pub fn memory(&self) -> PjrtMemory {
        PjrtMemory::from_client(Arc::clone(&self.client))
    }

    /// Executable cache shared by eager ops and [`crate::StableHloGraph`].
    pub fn executable_cache(&self) -> &ExecutableCache {
        &self.cache
    }

    /// Set the arithmetic contract (`Fast` or `Exact`).
    pub fn with_numerics(mut self, numerics: Numerics) -> Self {
        self.numerics = numerics;
        self
    }

    /// Return a handle sharing the same PJRT client and executable cache but charging `budget`.
    pub fn with_budget(&self, budget: Budget) -> Self {
        Self {
            client: Arc::clone(&self.client),
            cache: Arc::clone(&self.cache),
            budget,
            numerics: self.numerics,
        }
    }

    /// Record a deferred device fault to be surfaced at the next `sync` boundary.
    pub fn record_deferred_fault(&self, err: OjasError) {
        self.client.record_fault(err);
    }

    pub(crate) fn require_pjrt_ptr(
        &self,
        t: &Tensor,
        op: &'static str,
    ) -> Result<*mut RawPjrtBuf, OjasError> {
        let expected = self.client.target().backend_id();
        let buf = t.device_buffer().ok_or(OjasError::Placement {
            op,
            expected: Some(expected),
            found: None,
        })?;
        if buf.backend() != expected {
            return Err(OjasError::Placement {
                op,
                expected: Some(expected),
                found: Some(buf.backend()),
            });
        }
        let pjrt = buf
            .as_any()
            .downcast_ref::<PjrtBuffer>()
            .ok_or_else(|| OjasError::Backend {
                id: expected,
                detail: format!("{op}: device buffer is not a PjrtBuffer"),
            })?;
        Ok(pjrt.raw_ptr())
    }

    /// Compile (or reuse cached) StableHLO MLIR module and execute it on device,
    /// reserving budget for every output buffer before wrapping in [`Tensor`].
    pub(crate) fn run_mlir_program(
        &self,
        mlir: &str,
        inputs: &[&Tensor],
        output_specs: &[(&[usize], DType)],
        op: &'static str,
    ) -> Result<Vec<Tensor>, OjasError> {
        let mut in_ptrs = Vec::with_capacity(inputs.len());
        for t in inputs {
            in_ptrs.push(self.require_pjrt_ptr(t, op)?);
        }

        // Reserve budget for all outputs up front so capacity limits are enforced
        // before launching on the accelerator.
        let mut reservations = Vec::with_capacity(output_specs.len());
        let mut byte_lens = Vec::with_capacity(output_specs.len());
        for &(shape, dtype) in output_specs {
            let elems = shape_product(shape)?;
            let bytes = elems
                .checked_mul(dtype.size())
                .ok_or_else(|| OjasError::OutOfRange {
                    op,
                    detail: format!("byte length for shape {shape:?} overflows usize"),
                })?;
            reservations.push(self.budget.try_reserve(bytes as u64)?);
            byte_lens.push(bytes);
        }

        let exec = self.cache.get_or_compile(&self.client, mlir)?;
        let raw_outputs = self
            .client
            .execute_loaded(&exec, &in_ptrs, output_specs.len())?;

        let mut tensors = Vec::with_capacity(output_specs.len());
        for ((raw, (shape, dtype)), (res, byte_len)) in raw_outputs
            .into_iter()
            .zip(output_specs.iter().copied())
            .zip(reservations.into_iter().zip(byte_lens))
        {
            let buf = Arc::new(PjrtBuffer::new(Arc::clone(&self.client), raw, byte_len));
            let t = Tensor::from_device_reserved(buf, shape, dtype, res)?;
            tensors.push(t);
        }
        Ok(tensors)
    }

    fn run_single(
        &self,
        name: &'static str,
        mlir_op: &str,
        inputs: &[&Tensor],
        outputs: &[(&[usize], DType)],
        attrs: Vec<(String, String)>,
    ) -> Result<Vec<Tensor>, OjasError> {
        let in_specs: Vec<(&[usize], DType)> =
            inputs.iter().map(|t| (t.shape(), t.dtype())).collect();
        let mlir = StableHloModule::single_op(name, mlir_op, &in_specs, outputs, attrs);
        self.run_mlir_program(&mlir, inputs, outputs, name)
    }

    fn copy_into_mut(&self, dst: &mut Tensor, src: Tensor) -> Result<(), OjasError> {
        *dst = src;
        Ok(())
    }
}

impl BackendCore for PjrtBackend {
    fn id(&self) -> BackendId {
        self.client.target().backend_id()
    }

    fn budget(&self) -> &Budget {
        &self.budget
    }

    fn numerics(&self) -> Numerics {
        self.numerics
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            supported_ops: PJRT_SUPPORTED_OPS,
            exact_ops: if self.numerics == Numerics::Exact {
                PJRT_SUPPORTED_OPS
            } else {
                &[]
            },
        }
    }

    fn upload(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "upload";
        if let Some(dev) = tensor.device() {
            if dev == self.id() {
                return Ok(tensor.clone());
            }
            return Err(OjasError::Placement {
                op: OP,
                expected: None,
                found: Some(dev),
            });
        }
        let bytes = match tensor.dtype() {
            DType::F32 => {
                let vals = tensor.to_f32_vec()?;
                let mut out = Vec::with_capacity(vals.len() * 4);
                for v in vals {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                out
            }
            DType::U32 => {
                let vals = tensor.to_u32_vec()?;
                let mut out = Vec::with_capacity(vals.len() * 4);
                for v in vals {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                out
            }
            other => {
                return Err(OjasError::Dtype {
                    op: OP,
                    expected: DType::F32,
                    got: other,
                });
            }
        };
        let byte_len = bytes.len();
        let res = self.budget.try_reserve(byte_len as u64)?;
        let raw_buf = self
            .client
            .buffer_from_host(&bytes, tensor.shape(), tensor.dtype())?;
        let buf = Arc::new(PjrtBuffer::new(Arc::clone(&self.client), raw_buf, byte_len));
        Tensor::from_device_reserved(buf, tensor.shape(), tensor.dtype(), res)
    }

    fn download(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "download";
        if tensor.device() != Some(self.id()) {
            return Err(OjasError::Placement {
                op: OP,
                expected: Some(self.id()),
                found: tensor.device(),
            });
        }
        self.sync()?;
        tensor.to_host(&self.budget)
    }

    fn optimizer_scratch_bytes(
        &self,
        kind: OptimizerKind,
        rows: usize,
        cols: usize,
    ) -> Result<Option<u64>, OjasError> {
        match kind {
            OptimizerKind::AdamW => Ok(Some(0)),
            OptimizerKind::MuonNs5 => {
                let m = rows.min(cols);
                let n = rows.max(cols);
                let elems = m
                    .checked_mul(n)
                    .and_then(|mn| mn.checked_mul(3))
                    .and_then(|v| v.checked_add(m.checked_mul(m)?.checked_mul(2)?))
                    .ok_or_else(|| OjasError::OutOfRange {
                        op: "optimizer_scratch_bytes",
                        detail: format!("Muon scratch overflows for [{rows}, {cols}]"),
                    })?;
                Ok(Some((elems as u64).saturating_mul(4)))
            }
        }
    }

    fn sync(&self) -> Result<(), OjasError> {
        self.client.sync()
    }

    fn bf16_operands(&self) -> bool {
        false
    }
}

impl BackendFloat for PjrtBackend {
    fn silu_forward(&self, x: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "silu_forward";
        let _ = silu_forward_dims(x)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.custom_call",
            &[x],
            &[(x.shape(), DType::F32)],
            vec![],
        )?;
        Ok(out.remove(0))
    }

    fn silu_backward(&self, x: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "silu_backward";
        let _ = silu_backward_dims(x, grad_output)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.custom_call",
            &[x, grad_output],
            &[(x.shape(), DType::F32)],
            vec![],
        )?;
        Ok(out.remove(0))
    }

    fn sigmoid_forward(&self, x: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "sigmoid_forward";
        let _ = sigmoid_forward_dims(x)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.logistic",
            &[x],
            &[(x.shape(), DType::F32)],
            vec![],
        )?;
        Ok(out.remove(0))
    }

    fn sigmoid_backward(&self, x: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "sigmoid_backward";
        let _ = sigmoid_backward_dims(x, grad_output)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.custom_call",
            &[x, grad_output],
            &[(x.shape(), DType::F32)],
            vec![],
        )?;
        Ok(out.remove(0))
    }

    fn mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "mul_forward";
        let _ = mul_forward_dims(a, b)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.multiply",
            &[a, b],
            &[(a.shape(), DType::F32)],
            vec![],
        )?;
        Ok(out.remove(0))
    }

    fn mul_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "mul_backward";
        let _ = mul_backward_dims(a, b, grad_output)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.custom_call",
            &[a, b, grad_output],
            &[(a.shape(), DType::F32), (b.shape(), DType::F32)],
            vec![],
        )?;
        let db = out.remove(1);
        let da = out.remove(0);
        Ok((da, db))
    }

    fn residual_add_forward(&self, x: &Tensor, y: &Tensor) -> Result<Tensor, OjasError> {
        let _ = residual_add_forward_dims(x, y)?;
        let mut out = self.run_single(
            "add_forward",
            "stablehlo.add",
            &[x, y],
            &[(x.shape(), DType::F32)],
            vec![],
        )?;
        Ok(out.remove(0))
    }

    fn residual_add_backward(
        &self,
        x: &Tensor,
        y: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "residual_add_backward";
        let _ = residual_add_backward_dims(x, y, grad_output)?;
        let _ = self.require_pjrt_ptr(x, OP)?;
        let _ = self.require_pjrt_ptr(y, OP)?;
        let mut out = self.run_single(
            "add_backward",
            "stablehlo.custom_call",
            &[grad_output],
            &[
                (grad_output.shape(), DType::F32),
                (grad_output.shape(), DType::F32),
            ],
            vec![],
        )?;
        let dy = out.remove(1);
        let dx = out.remove(0);
        Ok((dx, dy))
    }

    fn scale_forward(&self, x: &Tensor, factor: f32) -> Result<Tensor, OjasError> {
        const OP: &str = "scale_forward";
        let _ = scale_forward_dims(x, factor)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.multiply",
            &[x],
            &[(x.shape(), DType::F32)],
            vec![("scale".to_string(), format!("{:.9e}", factor))],
        )?;
        Ok(out.remove(0))
    }

    fn clip_grad_norm(&self, grads: &mut [Tensor], max_norm: f32) -> Result<f32, OjasError> {
        const OP: &str = "clip_grad_norm";
        let _ = clip_grad_norm_dims(grads)?;
        if !max_norm.is_finite() || max_norm < 0.0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("max_norm must be finite and non-negative, got {max_norm}"),
            });
        }
        let mut total_sq = 0.0f64;
        for g in grads.iter() {
            let mut out = self.run_single(
                "sum_sq_norm",
                "stablehlo.reduce",
                &[g],
                &[(&[], DType::F32)],
                vec![],
            )?;
            let sq_host = self.download(&out.remove(0))?;
            let sq = sq_host.to_f32_vec()?[0] as f64;
            total_sq += sq;
        }
        let total_norm = total_sq.sqrt();
        if !total_norm.is_finite() {
            return Err(OjasError::NonFinite { op: OP });
        }
        let scale = clip_scale(max_norm, total_norm as f32)?;
        if scale < 1.0 {
            for g in grads.iter_mut() {
                let scaled = self.scale_forward(g, scale)?;
                self.copy_into_mut(g, scaled)?;
            }
        }
        Ok(total_norm as f32)
    }

    fn accumulate_grad(&self, acc: &mut Tensor, grad: &Tensor) -> Result<(), OjasError> {
        const OP: &str = "accumulate_grad";
        let _ = accumulate_grad_dims(acc, grad)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.add",
            &[acc, grad],
            &[(acc.shape(), DType::F32)],
            vec![],
        )?;
        self.copy_into_mut(acc, out.remove(0))
    }

    fn linear_accumulate(
        &self,
        acc: &mut Tensor,
        input: &Tensor,
        weight: &Tensor,
    ) -> Result<(), OjasError> {
        const OP: &str = "linear_accumulate";
        let _ = linear_accumulate_dims(acc, input, weight)?;
        refuse_bf16_operands(OP, self.id(), &[input, weight])?;
        let mut out = self.run_single(
            OP,
            "stablehlo.dot_general",
            &[acc, input, weight],
            &[(acc.shape(), DType::F32)],
            vec![],
        )?;
        self.copy_into_mut(acc, out.remove(0))
    }

    fn permute(&self, x: &Tensor, dims: &[usize]) -> Result<Tensor, OjasError> {
        const OP: &str = "permute";
        let out_shape = permute_dims(x, dims)?;
        let perm_attr = dims
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let mut out = self.run_single(
            OP,
            "stablehlo.transpose",
            &[x],
            &[(&out_shape, x.dtype())],
            vec![("permutation".to_string(), perm_attr)],
        )?;
        Ok(out.remove(0))
    }
}

impl BackendInt for PjrtBackend {
    /// On-device PJRT StableHLO `argmax_rows` (never falls back to host download).
    fn argmax_rows(&self, x: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "argmax_rows";
        let (rows, cols) = argmax_rows_dims(x)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.reduce",
            &[x],
            &[(&[rows], DType::U32)],
            vec![
                ("rows".to_string(), rows.to_string()),
                ("cols".to_string(), cols.to_string()),
            ],
        )?;
        Ok(out.remove(0))
    }

    /// On-device PJRT StableHLO `topk_rows` (never falls back to host download).
    fn topk_rows(&self, x: &Tensor, k: usize) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "topk_rows";
        let (rows, cols) = topk_rows_dims(x, k)?;
        if k > PJRT_TOPK_MAX_K {
            return Err(OjasError::Unsupported {
                op: OP,
                detail: format!("PJRT topk_rows supports k <= {PJRT_TOPK_MAX_K}, got {k}"),
            });
        }
        let mut out = self.run_single(
            OP,
            "chlo.top_k",
            &[x],
            &[(&[rows, k], DType::F32), (&[rows, k], DType::U32)],
            vec![
                ("rows".to_string(), rows.to_string()),
                ("cols".to_string(), cols.to_string()),
                ("k".to_string(), k.to_string()),
            ],
        )?;
        let ids = out.remove(1);
        let vals = out.remove(0);
        Ok((vals, ids))
    }
}

impl BackendModule for PjrtBackend {
    fn embedding_forward(&self, table: &Tensor, ids: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "embedding_forward";
        let d = embedding_forward_dims(table, ids)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.gather",
            &[table, ids],
            &[(&d.out_shape, DType::F32)],
            vec![
                ("vocab".to_string(), d.vocab.to_string()),
                ("dim".to_string(), d.dim.to_string()),
            ],
        )?;
        Ok(out.remove(0))
    }

    fn embedding_backward(
        &self,
        table: &Tensor,
        ids: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "embedding_backward";
        let d = embedding_backward_dims(table, ids, grad_output)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.scatter",
            &[table, ids, grad_output],
            &[(&[d.vocab, d.dim], DType::F32)],
            vec![
                ("vocab".to_string(), d.vocab.to_string()),
                ("dim".to_string(), d.dim.to_string()),
            ],
        )?;
        Ok(out.remove(0))
    }

    fn linear_forward(&self, input: &Tensor, weight: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_forward";
        let d = linear_forward_dims(input, weight)?;
        refuse_bf16_operands(OP, self.id(), &[input, weight])?;
        let mut out = self.run_single(
            OP,
            "stablehlo.dot_general",
            &[input, weight],
            &[(&d.out_shape, DType::F32)],
            vec![
                ("rows".to_string(), d.rows.to_string()),
                ("in_features".to_string(), d.in_features.to_string()),
                ("out_features".to_string(), d.out_features.to_string()),
            ],
        )?;
        Ok(out.remove(0))
    }

    fn linear_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "linear_backward";
        let d = linear_backward_dims(input, weight, grad_output)?;
        refuse_bf16_operands(OP, self.id(), &[input, weight])?;
        let mut out = self.run_single(
            OP,
            "stablehlo.dot_general",
            &[input, weight, grad_output],
            &[(input.shape(), DType::F32), (weight.shape(), DType::F32)],
            vec![
                ("rows".to_string(), d.rows.to_string()),
                ("in_features".to_string(), d.in_features.to_string()),
                ("out_features".to_string(), d.out_features.to_string()),
            ],
        )?;
        let dw = out.remove(1);
        let dx = out.remove(0);
        Ok((dx, dw))
    }

    fn linear_backward_input(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_backward_input";
        let d = linear_backward_dims(input, weight, grad_output)?;
        refuse_bf16_operands(OP, self.id(), &[input, weight])?;
        let mut out = self.run_single(
            OP,
            "stablehlo.dot_general",
            &[input, weight, grad_output],
            &[(input.shape(), DType::F32)],
            vec![
                ("rows".to_string(), d.rows.to_string()),
                ("in_features".to_string(), d.in_features.to_string()),
                ("out_features".to_string(), d.out_features.to_string()),
            ],
        )?;
        Ok(out.remove(0))
    }

    fn linear_backward_weight(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_backward_weight";
        let d = linear_backward_weight_dims(input, weight, grad_output)?;
        refuse_bf16_operands(OP, self.id(), &[input, weight])?;
        let mut out = self.run_single(
            OP,
            "stablehlo.dot_general",
            &[input, weight, grad_output],
            &[(weight.shape(), DType::F32)],
            vec![
                ("rows".to_string(), d.rows.to_string()),
                ("in_features".to_string(), d.in_features.to_string()),
                ("out_features".to_string(), d.out_features.to_string()),
            ],
        )?;
        Ok(out.remove(0))
    }

    fn rms_norm_forward(&self, x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor, OjasError> {
        const OP: &str = "rms_norm_forward";
        let d = rms_norm_forward_dims(x, weight, eps)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.custom_call",
            &[x, weight],
            &[(x.shape(), DType::F32)],
            vec![
                ("rows".to_string(), d.rows.to_string()),
                ("dim".to_string(), d.dim.to_string()),
                ("eps".to_string(), format!("{:.9e}", eps)),
            ],
        )?;
        Ok(out.remove(0))
    }

    fn rms_norm_backward(
        &self,
        x: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "rms_norm_backward";
        let d = rms_norm_backward_dims(x, weight, grad_output, eps)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.custom_call",
            &[x, weight, grad_output],
            &[(x.shape(), DType::F32), (weight.shape(), DType::F32)],
            vec![
                ("rows".to_string(), d.rows.to_string()),
                ("dim".to_string(), d.dim.to_string()),
                ("eps".to_string(), format!("{:.9e}", eps)),
            ],
        )?;
        let dw = out.remove(1);
        let dx = out.remove(0);
        Ok((dx, dw))
    }

    fn rms_qk_norm_forward(
        &self,
        q: &Tensor,
        qw: &Tensor,
        k: &Tensor,
        kw: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let qn = self.rms_norm_forward(q, qw, eps)?;
        let kn = self.rms_norm_forward(k, kw, eps)?;
        Ok((qn, kn))
    }

    fn rms_qk_norm_backward(
        &self,
        q: &Tensor,
        qw: &Tensor,
        k: &Tensor,
        kw: &Tensor,
        grad_q: &Tensor,
        grad_k: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor), OjasError> {
        let (dq, dqw) = self.rms_norm_backward(q, qw, grad_q, eps)?;
        let (dk, dkw) = self.rms_norm_backward(k, kw, grad_k, eps)?;
        Ok((dq, dqw, dk, dkw))
    }

    fn rope_half_split_forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "rope_half_split_forward";
        let d = rope_half_split_forward_dims(x, cos, sin)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.custom_call",
            &[x, cos, sin],
            &[(x.shape(), DType::F32)],
            vec![
                ("rows".to_string(), d.rows.to_string()),
                ("dim".to_string(), d.dim.to_string()),
            ],
        )?;
        Ok(out.remove(0))
    }

    fn rope_half_split_backward(
        &self,
        grad_output: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "rope_half_split_backward";
        let d = rope_half_split_backward_dims(grad_output, cos, sin)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.custom_call",
            &[grad_output, cos, sin],
            &[(grad_output.shape(), DType::F32)],
            vec![
                ("rows".to_string(), d.rows.to_string()),
                ("dim".to_string(), d.dim.to_string()),
            ],
        )?;
        Ok(out.remove(0))
    }

    fn causal_sdpa_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        window: Option<usize>,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "causal_sdpa_forward";
        let d = causal_sdpa_forward_dims(q, k, v, window)?;
        refuse_bf16_operands(OP, self.id(), &[q, k, v])?;
        let scale = sdpa_scale(d.head_dim as u32)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.custom_call",
            &[q, k, v],
            &[
                (q.shape(), DType::F32),
                (&[d.batch, d.heads, d.seq], DType::F32),
            ],
            vec![
                ("batch".to_string(), d.batch.to_string()),
                ("heads".to_string(), d.heads.to_string()),
                ("kv_heads".to_string(), d.kv_heads.to_string()),
                ("seq".to_string(), d.seq.to_string()),
                ("head_dim".to_string(), d.head_dim.to_string()),
                ("window".to_string(), window.unwrap_or(0).to_string()),
                ("scale".to_string(), format!("{:.9e}", scale)),
            ],
        )?;
        let lse = out.remove(1);
        let y = out.remove(0);
        Ok((y, lse))
    }

    fn causal_sdpa_backward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        output: &Tensor,
        lse: &Tensor,
        grad_output: &Tensor,
        window: Option<usize>,
    ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
        const OP: &str = "causal_sdpa_backward";
        let d = causal_sdpa_backward_dims(q, k, v, output, lse, grad_output, window)?;
        refuse_bf16_operands(OP, self.id(), &[q, k, v])?;
        let scale = sdpa_scale(d.head_dim as u32)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.custom_call",
            &[q, k, v, output, lse, grad_output],
            &[
                (q.shape(), DType::F32),
                (k.shape(), DType::F32),
                (v.shape(), DType::F32),
            ],
            vec![
                ("batch".to_string(), d.batch.to_string()),
                ("heads".to_string(), d.heads.to_string()),
                ("kv_heads".to_string(), d.kv_heads.to_string()),
                ("seq".to_string(), d.seq.to_string()),
                ("head_dim".to_string(), d.head_dim.to_string()),
                ("window".to_string(), window.unwrap_or(0).to_string()),
                ("scale".to_string(), format!("{:.9e}", scale)),
            ],
        )?;
        let dv = out.remove(2);
        let dk = out.remove(1);
        let dq = out.remove(0);
        Ok((dq, dk, dv))
    }

    fn per_head_sigmoid_gate_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "per_head_sigmoid_gate_forward";
        let d = per_head_sigmoid_gate_forward_dims(input, weight, bias, attn_out)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.custom_call",
            &[input, weight, bias, attn_out],
            &[(attn_out.shape(), DType::F32)],
            vec![
                ("rows".to_string(), d.rows.to_string()),
                ("heads".to_string(), d.heads.to_string()),
                ("d_model".to_string(), d.d_model.to_string()),
                ("head_dim".to_string(), d.head_dim.to_string()),
            ],
        )?;
        Ok(out.remove(0))
    }

    fn per_head_sigmoid_gate_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
        grad_output: &Tensor,
    ) -> Result<PerHeadGateGrad, OjasError> {
        const OP: &str = "per_head_sigmoid_gate_backward";
        let d = per_head_sigmoid_gate_backward_dims(input, weight, bias, attn_out, grad_output)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.custom_call",
            &[input, weight, bias, attn_out, grad_output],
            &[
                (input.shape(), DType::F32),
                (weight.shape(), DType::F32),
                (bias.shape(), DType::F32),
                (attn_out.shape(), DType::F32),
            ],
            vec![
                ("rows".to_string(), d.rows.to_string()),
                ("heads".to_string(), d.heads.to_string()),
                ("d_model".to_string(), d.d_model.to_string()),
                ("head_dim".to_string(), d.head_dim.to_string()),
            ],
        )?;
        let dattn = out.remove(3);
        let db = out.remove(2);
        let dw = out.remove(1);
        let dx = out.remove(0);
        Ok(PerHeadGateGrad {
            input: dx,
            weight: dw,
            bias: db,
            attn_out: dattn,
        })
    }

    fn value_residual_blend_forward(
        &self,
        value: &Tensor,
        value0: &Tensor,
        lambda: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "value_residual_blend_forward";
        let _ = value_residual_blend_forward_dims(value, value0, lambda)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.custom_call",
            &[value, value0, lambda],
            &[(value.shape(), DType::F32)],
            vec![],
        )?;
        Ok(out.remove(0))
    }

    fn value_residual_blend_backward(
        &self,
        value: &Tensor,
        value0: &Tensor,
        lambda: &Tensor,
        grad_output: &Tensor,
    ) -> Result<ValueResidualGrad, OjasError> {
        const OP: &str = "value_residual_blend_backward";
        let _ = value_residual_blend_backward_dims(value, value0, lambda, grad_output)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.custom_call",
            &[value, value0, lambda, grad_output],
            &[
                (value.shape(), DType::F32),
                (value0.shape(), DType::F32),
                (lambda.shape(), DType::F32),
            ],
            vec![],
        )?;
        let dlam = out.remove(2);
        let dv0 = out.remove(1);
        let dv = out.remove(0);
        Ok(ValueResidualGrad {
            value: dv,
            value0: dv0,
            lambda: dlam,
        })
    }

    fn cross_entropy_mean_forward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "cross_entropy_mean_forward";
        let d = cross_entropy_mean_forward_dims(logits, targets)?;
        let mut attrs = vec![
            ("rows".to_string(), d.rows.to_string()),
            ("vocab".to_string(), d.vocab.to_string()),
        ];
        if let Some(ig) = ignore_index {
            attrs.push(("ignore_index".to_string(), ig.to_string()));
        }
        let mut out = self.run_single(
            OP,
            "stablehlo.custom_call",
            &[logits, targets],
            &[(&[], DType::F32)],
            attrs,
        )?;
        Ok(out.remove(0))
    }

    fn cross_entropy_mean_backward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "cross_entropy_mean_backward";
        let d = cross_entropy_mean_backward_dims(logits, targets)?;
        let mut attrs = vec![
            ("rows".to_string(), d.rows.to_string()),
            ("vocab".to_string(), d.vocab.to_string()),
        ];
        if let Some(ig) = ignore_index {
            attrs.push(("ignore_index".to_string(), ig.to_string()));
        }
        let mut out = self.run_single(
            OP,
            "stablehlo.custom_call",
            &[logits, targets],
            &[(logits.shape(), DType::F32)],
            attrs,
        )?;
        Ok(out.remove(0))
    }

    fn adamw_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        moment1: &mut Tensor,
        moment2: &mut Tensor,
        step: u64,
        config: AdamWConfig,
    ) -> Result<(), OjasError> {
        const OP: &str = "adamw_step";
        let _ = adamw_step_dims(param, grad, moment1, moment2)?;
        check_adamw(config, step)?;
        let scalars = AdamWScalars::new(config, step)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.custom_call",
            &[param, grad, moment1, moment2],
            &[
                (param.shape(), DType::F32),
                (moment1.shape(), DType::F32),
                (moment2.shape(), DType::F32),
            ],
            vec![
                ("lr".to_string(), format!("{:.9e}", config.lr)),
                ("wd".to_string(), format!("{:.9e}", config.weight_decay)),
                ("b1".to_string(), format!("{:.9e}", config.beta1)),
                ("b2".to_string(), format!("{:.9e}", config.beta2)),
                ("eps".to_string(), format!("{:.9e}", config.eps)),
                ("bc1".to_string(), format!("{:.9e}", scalars.bc1)),
                ("bc2".to_string(), format!("{:.9e}", scalars.bc2)),
            ],
        )?;
        let new_v = out.remove(2);
        let new_m = out.remove(1);
        let new_p = out.remove(0);
        self.copy_into_mut(param, new_p)?;
        self.copy_into_mut(moment1, new_m)?;
        self.copy_into_mut(moment2, new_v)?;
        Ok(())
    }

    fn muon_ns5_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        momentum: &mut Tensor,
        config: MuonNs5Config,
    ) -> Result<(), OjasError> {
        const OP: &str = "muon_ns5_step";
        let d = muon_ns5_step_dims(param, grad, momentum)?;
        require_ns5(5)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.custom_call",
            &[param, grad, momentum],
            &[(param.shape(), DType::F32), (momentum.shape(), DType::F32)],
            vec![
                ("rows".to_string(), d.rows.to_string()),
                ("cols".to_string(), d.cols.to_string()),
                ("lr".to_string(), format!("{:.9e}", config.lr)),
                ("momentum".to_string(), format!("{:.9e}", config.momentum)),
                ("wd".to_string(), format!("{:.9e}", config.weight_decay)),
                ("nesterov".to_string(), config.nesterov.to_string()),
                ("ns_a".to_string(), format!("{:.9e}", MUON_NS5_A)),
                ("ns_b".to_string(), format!("{:.9e}", MUON_NS5_B)),
                ("ns_c".to_string(), format!("{:.9e}", MUON_NS5_C)),
                ("ns_eps".to_string(), format!("{:.9e}", MUON_NS_EPS)),
            ],
        )?;
        let new_m = out.remove(1);
        let new_p = out.remove(0);
        self.copy_into_mut(param, new_p)?;
        self.copy_into_mut(momentum, new_m)?;
        Ok(())
    }

    fn linear_cross_entropy_mean(
        &self,
        input: &Tensor,
        weight: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
        chunk: CeChunk,
        grads: CeGrads,
    ) -> Result<LinearCe, OjasError> {
        const OP: &str = "linear_cross_entropy_mean";
        let _ = linear_ce_dims(input, weight, targets, chunk)?;
        refuse_bf16_operands(OP, self.id(), &[input, weight])?;
        let logits = self.linear_forward(input, weight)?;
        let loss = self.cross_entropy_mean_forward(&logits, targets, ignore_index)?;
        let (grad_input, grad_weight) = if grads.input || grads.weight {
            let dlogits = self.cross_entropy_mean_backward(&logits, targets, ignore_index)?;
            match (grads.input, grads.weight) {
                (true, true) => {
                    let (dx, dw) = self.linear_backward(input, weight, &dlogits)?;
                    (Some(dx), Some(dw))
                }
                (true, false) => {
                    let dx = self.linear_backward_input(input, weight, &dlogits)?;
                    (Some(dx), None)
                }
                (false, true) => {
                    let dw = self.linear_backward_weight(input, weight, &dlogits)?;
                    (None, Some(dw))
                }
                (false, false) => (None, None),
            }
        } else {
            (None, None)
        };
        Ok(LinearCe {
            loss,
            grad_input,
            grad_weight,
        })
    }

    fn cached_attention_forward(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        kv_len: usize,
        window: Option<usize>,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "cached_attention_forward";
        let d = cached_attention_dims(q, k_cache, v_cache, kv_len, window)?;
        let scale = sdpa_scale(d.head_dim as u32)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.custom_call",
            &[q, k_cache, v_cache],
            &[(q.shape(), DType::F32)],
            vec![
                ("batch".to_string(), d.batch.to_string()),
                ("tq".to_string(), d.new.to_string()),
                ("tcap".to_string(), d.capacity.to_string()),
                ("heads".to_string(), d.heads.to_string()),
                ("kv_heads".to_string(), d.kv_heads.to_string()),
                ("head_dim".to_string(), d.head_dim.to_string()),
                ("kv_len".to_string(), kv_len.to_string()),
                ("window".to_string(), d.window.unwrap_or(0).to_string()),
                ("scale".to_string(), format!("{:.9e}", scale)),
            ],
        )?;
        Ok(out.remove(0))
    }

    fn kv_cache_write(&self, cache: &mut Tensor, src: &Tensor, at: usize) -> Result<(), OjasError> {
        const OP: &str = "kv_cache_write";
        let d = kv_cache_write_dims(cache, src, at)?;
        let mut out = self.run_single(
            OP,
            "stablehlo.dynamic_update_slice",
            &[cache, src],
            &[(cache.shape(), DType::F32)],
            vec![
                ("batch".to_string(), d.batch.to_string()),
                ("tcap".to_string(), d.capacity.to_string()),
                ("tsrc".to_string(), d.new.to_string()),
                ("kv_heads".to_string(), d.kv_heads.to_string()),
                ("head_dim".to_string(), d.head_dim.to_string()),
                ("at".to_string(), at.to_string()),
            ],
        )?;
        self.copy_into_mut(cache, out.remove(0))
    }
}
