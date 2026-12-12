//! Native AMD ROCm HIP implementation of [`ojas_core::Backend`].

use std::sync::Arc;

use ojas_core::{
    accumulate_grad_dims, adamw_step_dims, argmax_rows_dims, cached_attention_dims,
    causal_sdpa_backward_dims, causal_sdpa_forward_dims, check_adamw, clip_grad_norm_dims,
    clip_scale, cross_entropy_mean_backward_dims, cross_entropy_mean_forward_dims,
    embedding_backward_dims, embedding_forward_dims, kv_cache_write_dims, linear_accumulate_dims,
    linear_backward_dims, linear_backward_weight_dims, linear_ce_dims, linear_forward_dims,
    mul_backward_dims, mul_forward_dims, muon_ns5_step_dims, per_head_sigmoid_gate_backward_dims,
    per_head_sigmoid_gate_forward_dims, permute_dims, refuse_bf16_operands, refuse_bf16_table,
    require_ns5, residual_add_backward_dims, residual_add_forward_dims, rms_norm_backward_dims,
    rms_norm_forward_dims, rms_qk_norm_backward_dims, rms_qk_norm_forward_dims,
    rope_half_split_backward_dims, rope_half_split_forward_dims, scale_forward_dims,
    scale_grad_dims, sdpa_scale, shape_product, sigmoid_backward_dims, sigmoid_forward_dims,
    silu_backward_dims, silu_forward_dims, topk_rows_dims, value_residual_blend_backward_dims,
    value_residual_blend_forward_dims, AdamWConfig, AdamWScalars, BackendCapabilities, BackendCore,
    BackendFloat, BackendId, BackendInt, BackendModule, Budget, CeChunk, CeGrads, DType, LinearCe,
    MuonNs5Config, Numerics, OjasError, OptimizerKind, PerHeadGateGrad, RopeLayout, Tensor,
    ValueResidualGrad, MUON_NS5_A, MUON_NS5_B, MUON_NS5_C, MUON_NS_EPS,
};
use ojas_device::DeviceError;

use crate::buffer::HipBuffer;
use crate::driver::{HipDriver, HipOp};
use crate::kernels::HIP_TOPK_MAX_K;
use crate::memory::HipMemory;

/// Pool cache cap reported by [`HipMemory`].
pub const HIP_POOL_CACHE_BYTES: u64 = 0;

/// Trait `op` methods supported by [`HipBackend`].
pub const HIP_SUPPORTED_OPS: &[&str] = &[
    "upload",
    "download",
    "sync",
    "permute",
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
    "rms_qk_norm_forward",
    "rms_qk_norm_backward",
    "causal_sdpa_forward",
    "causal_sdpa_backward",
    "per_head_sigmoid_gate_forward",
    "per_head_sigmoid_gate_backward",
    "value_residual_blend_forward",
    "value_residual_blend_backward",
    "sigmoid_forward",
    "sigmoid_backward",
    "silu_forward",
    "silu_backward",
    "mul_forward",
    "mul_backward",
    "residual_add_forward",
    "residual_add_backward",
    "scale_forward",
    "cross_entropy_mean_forward",
    "cross_entropy_mean_backward",
    "clip_grad_norm",
    "adamw_step",
    "muon_ns5_step",
    "accumulate_grad",
    "linear_accumulate",
    "scale_grad",
    "linear_cross_entropy_mean",
    "cached_attention_forward",
    "kv_cache_write",
    "argmax_rows",
    "topk_rows",
];

/// Device-resident AMD ROCm HIP backend.
#[derive(Clone, Debug)]
pub struct HipBackend {
    driver: Arc<dyn HipDriver>,
    budget: Budget,
}

impl HipBackend {
    /// Open HIP device 0 charging `budget`.
    ///
    /// Fails closed with [`DeviceError::NotCompiled`] when the `hip` feature
    /// is disabled, or [`DeviceError::NoDevice`] when `libamdhip64.so` or an
    /// AMD ROCm GPU is absent. Never falls back to CPU.
    pub fn open(budget: Budget) -> Result<Self, DeviceError> {
        Self::open_ordinal(0, budget)
    }

    /// Open HIP device `ordinal` charging `budget`.
    pub fn open_ordinal(ordinal: i32, budget: Budget) -> Result<Self, DeviceError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (ordinal, budget);
            Err(DeviceError::NotCompiled {
                kind: ojas_device::Device::Hip,
            })
        }
        #[cfg(feature = "hip")]
        {
            let driver = crate::driver::dyn_hip::DynHipDriver::open(ordinal)?;
            Ok(Self {
                driver: Arc::new(driver),
                budget,
            })
        }
    }

    /// Construct a `HipBackend` backed by a custom driver (used in unit tests).
    #[cfg(test)]
    pub(crate) fn from_driver(driver: Arc<dyn HipDriver>, budget: Budget) -> Self {
        Self { driver, budget }
    }

    /// Return a handle sharing the same HIP device context but charging `budget`.
    pub fn with_budget(&self, budget: Budget) -> Self {
        Self {
            driver: Arc::clone(&self.driver),
            budget,
        }
    }

    /// Snapshot device memory statistics for [`ojas_device::ResourcePlan`].
    pub fn memory(&self) -> HipMemory {
        let (total_bytes, free_bytes) = self.driver.mem_info();
        HipMemory {
            total_bytes,
            free_bytes,
            resident_bytes: self.driver.resident_bytes(),
            pool_cache_cap: HIP_POOL_CACHE_BYTES,
        }
    }

    /// Device ordinal this backend is bound to.
    pub fn ordinal(&self) -> i32 {
        self.driver.ordinal()
    }

    /// Number of HIP devices reported at open.
    pub fn device_count(&self) -> i32 {
        self.driver.device_count()
    }

    fn require_device(&self, t: &Tensor, op: &'static str) -> Result<(u64, usize), OjasError> {
        if t.device() != Some(BackendId::Hip) {
            return Err(OjasError::Placement {
                op,
                expected: Some(BackendId::Hip),
                found: t.device(),
            });
        }
        let buf = t.device_buffer().ok_or(OjasError::Placement {
            op,
            expected: Some(BackendId::Hip),
            found: t.device(),
        })?;
        let hip = buf
            .as_any()
            .downcast_ref::<HipBuffer>()
            .ok_or(OjasError::Placement {
                op,
                expected: Some(BackendId::Hip),
                found: t.device(),
            })?;
        Ok((hip.ptr, t.byte_offset()))
    }

    fn require_device_mut(
        &self,
        t: &mut Tensor,
        op: &'static str,
    ) -> Result<(u64, usize), OjasError> {
        if t.device() != Some(BackendId::Hip) {
            return Err(OjasError::Placement {
                op,
                expected: Some(BackendId::Hip),
                found: t.device(),
            });
        }
        let offset = t.byte_offset();
        let buf = t.device_buffer_mut()?;
        let hip = buf
            .as_any()
            .downcast_ref::<HipBuffer>()
            .ok_or(OjasError::Placement {
                op,
                expected: Some(BackendId::Hip),
                found: Some(BackendId::Hip),
            })?;
        Ok((hip.ptr, offset))
    }

    fn alloc_tensor(
        &self,
        shape: &[usize],
        dtype: DType,
        zeroed: bool,
        op: &'static str,
    ) -> Result<Tensor, OjasError> {
        let elems = shape_product(shape)?;
        let byte_len = elems
            .checked_mul(dtype.size())
            .ok_or_else(|| OjasError::OutOfRange {
                op,
                detail: format!("byte length for shape {shape:?} overflows usize"),
            })?;
        let reservation = self.budget.try_reserve(byte_len as u64)?;
        let ptr = self.driver.alloc(byte_len)?;
        if zeroed && byte_len > 0 {
            if let Err(err) = self.driver.zero_fill(ptr, 0, byte_len) {
                self.driver.free(ptr, byte_len);
                return Err(err);
            }
        }
        let buf = Arc::new(HipBuffer {
            driver: Arc::clone(&self.driver),
            ptr,
            byte_len,
        });
        Tensor::from_device_reserved(buf, shape, dtype, reservation)
    }

    fn upload_bytes(
        &self,
        bytes: &[u8],
        shape: &[usize],
        dtype: DType,
        op: &'static str,
    ) -> Result<Tensor, OjasError> {
        let t = self.alloc_tensor(shape, dtype, false, op)?;
        let (ptr, off) = self.require_device(&t, op)?;
        if !bytes.is_empty() {
            self.driver.copy_h2d(ptr, off, bytes)?;
        }
        Ok(t)
    }

    fn rms_norm_single_fwd(
        &self,
        x: &Tensor,
        w: &Tensor,
        rows: usize,
        dim: usize,
        eps: f32,
        op: &'static str,
    ) -> Result<Tensor, OjasError> {
        let xp = self.require_device(x, op)?;
        let wp = self.require_device(w, op)?;
        let out = self.alloc_tensor(x.shape(), DType::F32, false, op)?;
        let yp = self.require_device(&out, op)?;
        self.driver.dispatch(HipOp::RmsNormFwd {
            x: xp,
            w: wp,
            y: yp,
            rows,
            dim,
            eps,
        })?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn rms_norm_single_bwd(
        &self,
        x: &Tensor,
        w: &Tensor,
        dy: &Tensor,
        rows: usize,
        dim: usize,
        eps: f32,
        op: &'static str,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let xp = self.require_device(x, op)?;
        let wp = self.require_device(w, op)?;
        let dyp = self.require_device(dy, op)?;
        let dx = self.alloc_tensor(x.shape(), DType::F32, false, op)?;
        let dw = self.alloc_tensor(w.shape(), DType::F32, true, op)?;
        let dxp = self.require_device(&dx, op)?;
        let dwp = self.require_device(&dw, op)?;
        self.driver.dispatch(HipOp::RmsNormBwd {
            x: xp,
            w: wp,
            dy: dyp,
            dx: dxp,
            dw: dwp,
            rows,
            dim,
            eps,
        })?;
        Ok((dx, dw))
    }
}

impl BackendCore for HipBackend {
    fn id(&self) -> BackendId {
        BackendId::Hip
    }

    fn budget(&self) -> &Budget {
        &self.budget
    }

    fn numerics(&self) -> Numerics {
        Numerics::Fast
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            supported_ops: HIP_SUPPORTED_OPS,
            exact_ops: &[],
        }
    }

    fn upload(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "upload";
        if let Some(dev) = tensor.device() {
            if dev == BackendId::Hip {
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
        self.upload_bytes(&bytes, tensor.shape(), tensor.dtype(), OP)
    }

    fn download(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "download";
        if tensor.device() != Some(BackendId::Hip) {
            return Err(OjasError::Placement {
                op: OP,
                expected: Some(BackendId::Hip),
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
        self.driver.sync()
    }

    fn bf16_operands(&self) -> bool {
        false
    }
}

impl BackendFloat for HipBackend {
    fn permute(&self, input: &Tensor, dims: &[usize]) -> Result<Tensor, OjasError> {
        const OP: &str = "permute";
        let out_shape = permute_dims(input, dims)?;
        let xp = self.require_device(input, OP)?;
        let out = self.alloc_tensor(&out_shape, input.dtype(), false, OP)?;
        let yp = self.require_device(&out, OP)?;
        let n = shape_product(&out_shape).unwrap_or(0);
        if n > 0 {
            let rank = out_shape.len();
            let mut in_strides = vec![1usize; rank];
            for i in (0..rank.saturating_sub(1)).rev() {
                in_strides[i] = in_strides[i + 1] * input.shape()[i + 1];
            }
            let mut out_strides = vec![1usize; rank];
            for i in (0..rank.saturating_sub(1)).rev() {
                out_strides[i] = out_strides[i + 1] * out_shape[i + 1];
            }
            let in_strides_perm: Vec<usize> = dims.iter().map(|&d| in_strides[d]).collect();
            self.driver.dispatch(HipOp::Permute {
                x: xp,
                y: yp,
                n,
                out_strides,
                in_strides_perm,
            })?;
        }
        Ok(out)
    }

    fn sigmoid_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "sigmoid_forward";
        let n = sigmoid_forward_dims(input)?;
        let xp = self.require_device(input, OP)?;
        let out = self.alloc_tensor(input.shape(), DType::F32, false, OP)?;
        let yp = self.require_device(&out, OP)?;
        if n > 0 {
            self.driver
                .dispatch(HipOp::SigmoidFwd { x: xp, y: yp, n })?;
        }
        Ok(out)
    }

    fn sigmoid_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "sigmoid_backward";
        let n = sigmoid_backward_dims(input, grad_output)?;
        let xp = self.require_device(input, OP)?;
        let dyp = self.require_device(grad_output, OP)?;
        let dx = self.alloc_tensor(input.shape(), DType::F32, false, OP)?;
        let dxp = self.require_device(&dx, OP)?;
        if n > 0 {
            self.driver.dispatch(HipOp::SigmoidBwd {
                x: xp,
                dy: dyp,
                dx: dxp,
                n,
            })?;
        }
        Ok(dx)
    }

    fn silu_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "silu_forward";
        let n = silu_forward_dims(input)?;
        let xp = self.require_device(input, OP)?;
        let out = self.alloc_tensor(input.shape(), DType::F32, false, OP)?;
        let yp = self.require_device(&out, OP)?;
        if n > 0 {
            self.driver.dispatch(HipOp::SiluFwd { x: xp, y: yp, n })?;
        }
        Ok(out)
    }

    fn silu_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "silu_backward";
        let n = silu_backward_dims(input, grad_output)?;
        let xp = self.require_device(input, OP)?;
        let dyp = self.require_device(grad_output, OP)?;
        let dx = self.alloc_tensor(input.shape(), DType::F32, false, OP)?;
        let dxp = self.require_device(&dx, OP)?;
        if n > 0 {
            self.driver.dispatch(HipOp::SiluBwd {
                x: xp,
                dy: dyp,
                dx: dxp,
                n,
            })?;
        }
        Ok(dx)
    }

    fn mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "mul_forward";
        let n = mul_forward_dims(a, b)?;
        let ap = self.require_device(a, OP)?;
        let bp = self.require_device(b, OP)?;
        let out = self.alloc_tensor(a.shape(), DType::F32, false, OP)?;
        let yp = self.require_device(&out, OP)?;
        if n > 0 {
            self.driver.dispatch(HipOp::MulFwd {
                a: ap,
                b: bp,
                y: yp,
                n,
            })?;
        }
        Ok(out)
    }

    fn mul_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "mul_backward";
        let n = mul_backward_dims(a, b, grad_output)?;
        let ap = self.require_device(a, OP)?;
        let bp = self.require_device(b, OP)?;
        let dyp = self.require_device(grad_output, OP)?;
        let da = self.alloc_tensor(a.shape(), DType::F32, false, OP)?;
        let db = self.alloc_tensor(b.shape(), DType::F32, false, OP)?;
        let dap = self.require_device(&da, OP)?;
        let dbp = self.require_device(&db, OP)?;
        if n > 0 {
            self.driver.dispatch(HipOp::MulBwd {
                a: ap,
                b: bp,
                dy: dyp,
                da: dap,
                db: dbp,
                n,
            })?;
        }
        Ok((da, db))
    }

    fn residual_add_forward(&self, x: &Tensor, y: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "residual_add_forward";
        let n = residual_add_forward_dims(x, y)?;
        let xp = self.require_device(x, OP)?;
        let yp = self.require_device(y, OP)?;
        let out = self.alloc_tensor(x.shape(), DType::F32, false, OP)?;
        let op_ptr = self.require_device(&out, OP)?;
        if n > 0 {
            self.driver.dispatch(HipOp::AddFwd {
                a: xp,
                b: yp,
                y: op_ptr,
                n,
            })?;
        }
        Ok(out)
    }

    fn residual_add_backward(
        &self,
        x: &Tensor,
        y: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "residual_add_backward";
        let n = residual_add_backward_dims(x, y, grad_output)?;
        let _ = self.require_device(x, OP)?;
        let _ = self.require_device(y, OP)?;
        let dyp = self.require_device(grad_output, OP)?;
        let dx = self.alloc_tensor(x.shape(), DType::F32, false, OP)?;
        let dy = self.alloc_tensor(y.shape(), DType::F32, false, OP)?;
        let dxp = self.require_device(&dx, OP)?;
        let dyp_out = self.require_device(&dy, OP)?;
        if n > 0 {
            self.driver.copy_d2d(dxp.0, dxp.1, dyp.0, dyp.1, n * 4)?;
            self.driver
                .copy_d2d(dyp_out.0, dyp_out.1, dyp.0, dyp.1, n * 4)?;
        }
        Ok((dx, dy))
    }

    fn scale_forward(&self, input: &Tensor, scale: f32) -> Result<Tensor, OjasError> {
        const OP: &str = "scale_forward";
        let n = scale_forward_dims(input, scale)?;
        let xp = self.require_device(input, OP)?;
        let out = self.alloc_tensor(input.shape(), DType::F32, false, OP)?;
        let yp = self.require_device(&out, OP)?;
        if n > 0 {
            self.driver.dispatch(HipOp::ScaleFwd {
                x: xp,
                scale,
                y: yp,
                n,
            })?;
        }
        Ok(out)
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
            let gp = self.require_device(g, OP)?;
            let n = shape_product(g.shape()).unwrap_or(0);
            if n > 0 {
                total_sq += self.driver.dispatch(HipOp::SumSqNorm { x: gp, n })?;
            }
        }
        self.driver.take_fault()?;
        let total_norm = total_sq.sqrt();
        if !total_norm.is_finite() {
            return Err(OjasError::NonFinite { op: OP });
        }
        let scale = clip_scale(max_norm, total_norm as f32)?;
        if scale < 1.0 {
            for g in grads.iter_mut() {
                let n = shape_product(g.shape()).unwrap_or(0);
                if n > 0 {
                    let gp = self.require_device_mut(g, OP)?;
                    self.driver.dispatch(HipOp::ScaleGrad { g: gp, scale, n })?;
                }
            }
        }
        Ok(total_norm as f32)
    }

    fn accumulate_grad(&self, acc: &mut Tensor, grad: &Tensor) -> Result<(), OjasError> {
        const OP: &str = "accumulate_grad";
        let n = accumulate_grad_dims(acc, grad)?;
        let gp = self.require_device(grad, OP)?;
        let ap = self.require_device_mut(acc, OP)?;
        if n > 0 {
            self.driver
                .dispatch(HipOp::AccumulateGrad { acc: ap, g: gp, n })?;
        }
        Ok(())
    }

    fn linear_accumulate(
        &self,
        acc: &mut Tensor,
        input: &Tensor,
        weight: &Tensor,
    ) -> Result<(), OjasError> {
        const OP: &str = "linear_accumulate";
        let d = linear_accumulate_dims(acc, input, weight)?;
        refuse_bf16_operands(OP, BackendId::Hip, &[input, weight])?;
        let xp = self.require_device(input, OP)?;
        let wp = self.require_device(weight, OP)?;
        let cp = self.require_device_mut(acc, OP)?;
        if d.rows > 0 && d.out_features > 0 && d.in_features > 0 {
            self.driver.sgemm(
                false,
                true,
                d.rows,
                d.out_features,
                d.in_features,
                1.0,
                xp,
                d.in_features,
                wp,
                d.in_features,
                1.0,
                cp,
                d.out_features,
            )?;
        }
        Ok(())
    }

    fn scale_grad(&self, grad: &mut Tensor, scale: f32) -> Result<(), OjasError> {
        const OP: &str = "scale_grad";
        let n = scale_grad_dims(grad)?;
        if !scale.is_finite() {
            return Err(OjasError::NonFinite { op: OP });
        }
        let gp = self.require_device_mut(grad, OP)?;
        if n > 0 {
            self.driver.dispatch(HipOp::ScaleGrad { g: gp, scale, n })?;
        }
        Ok(())
    }
}

impl BackendInt for HipBackend {
    fn argmax_rows(&self, x: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "argmax_rows";
        let (rows, cols) = argmax_rows_dims(x)?;
        let xp = self.require_device(x, OP)?;
        let out = self.alloc_tensor(&[rows], DType::U32, false, OP)?;
        let op = self.require_device(&out, OP)?;
        if rows > 0 && cols > 0 {
            self.driver.dispatch(HipOp::ArgmaxRows {
                x: xp,
                out: op,
                rows,
                cols,
            })?;
        }
        Ok(out)
    }

    fn topk_rows(&self, x: &Tensor, k: usize) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "topk_rows";
        let (rows, cols) = topk_rows_dims(x, k)?;
        if k > HIP_TOPK_MAX_K {
            return Err(OjasError::Unsupported {
                op: OP,
                detail: format!("HipBackend topk_rows supports k <= {HIP_TOPK_MAX_K}, got {k}"),
            });
        }
        let xp = self.require_device(x, OP)?;
        let vals = self.alloc_tensor(&[rows, k], DType::F32, false, OP)?;
        let ids = self.alloc_tensor(&[rows, k], DType::U32, false, OP)?;
        let vp = self.require_device(&vals, OP)?;
        let ip = self.require_device(&ids, OP)?;
        if rows > 0 && cols > 0 {
            self.driver.dispatch(HipOp::TopkRows {
                x: xp,
                out_vals: vp,
                out_ids: ip,
                rows,
                cols,
                k,
            })?;
        }
        Ok((vals, ids))
    }
}

impl BackendModule for HipBackend {
    fn embedding_forward(&self, table: &Tensor, token_ids: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "embedding_forward";
        let d = embedding_forward_dims(table, token_ids)?;
        refuse_bf16_table(OP, table)?;
        let tp = self.require_device(table, OP)?;
        let ip = self.require_device(token_ids, OP)?;
        let out = self.alloc_tensor(&d.out_shape, DType::F32, false, OP)?;
        let op = self.require_device(&out, OP)?;
        if d.tokens > 0 && d.dim > 0 {
            self.driver.dispatch(HipOp::EmbeddingFwd {
                table: tp,
                ids: ip,
                out: op,
                num_ids: d.tokens,
                dim: d.dim,
                vocab: d.vocab,
            })?;
        }
        Ok(out)
    }

    fn embedding_backward(
        &self,
        table: &Tensor,
        token_ids: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "embedding_backward";
        let d = embedding_backward_dims(table, token_ids, grad_output)?;
        refuse_bf16_table(OP, table)?;
        let _ = self.require_device(table, OP)?;
        let ip = self.require_device(token_ids, OP)?;
        let dyp = self.require_device(grad_output, OP)?;
        let dtable = self.alloc_tensor(&d.out_shape, DType::F32, true, OP)?;
        let dtp = self.require_device(&dtable, OP)?;
        if d.tokens > 0 && d.dim > 0 {
            self.driver.dispatch(HipOp::EmbeddingBwd {
                ids: ip,
                dy: dyp,
                dtable: dtp,
                num_ids: d.tokens,
                dim: d.dim,
                vocab: d.vocab,
            })?;
        }
        Ok(dtable)
    }

    fn linear_forward(&self, input: &Tensor, weight: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_forward";
        let d = linear_forward_dims(input, weight)?;
        refuse_bf16_operands(OP, BackendId::Hip, &[input, weight])?;
        let xp = self.require_device(input, OP)?;
        let wp = self.require_device(weight, OP)?;
        let out = self.alloc_tensor(&d.out_shape, DType::F32, true, OP)?;
        let op = self.require_device(&out, OP)?;
        if d.rows > 0 && d.out_features > 0 && d.in_features > 0 {
            self.driver.sgemm(
                false,
                true,
                d.rows,
                d.out_features,
                d.in_features,
                1.0,
                xp,
                d.in_features,
                wp,
                d.in_features,
                0.0,
                op,
                d.out_features,
            )?;
        }
        Ok(out)
    }

    fn linear_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "linear_backward";
        let d = linear_backward_dims(input, weight, grad_output)?;
        refuse_bf16_operands(OP, BackendId::Hip, &[input, weight])?;
        let xp = self.require_device(input, OP)?;
        let wp = self.require_device(weight, OP)?;
        let dyp = self.require_device(grad_output, OP)?;
        let dx = self.alloc_tensor(input.shape(), DType::F32, true, OP)?;
        let dw = self.alloc_tensor(weight.shape(), DType::F32, true, OP)?;
        let dxp = self.require_device(&dx, OP)?;
        let dwp = self.require_device(&dw, OP)?;
        if d.rows > 0 && d.out_features > 0 && d.in_features > 0 {
            // dX[rows, in] = dY[rows, out] @ W[out, in]
            self.driver.sgemm(
                false,
                false,
                d.rows,
                d.in_features,
                d.out_features,
                1.0,
                dyp,
                d.out_features,
                wp,
                d.in_features,
                0.0,
                dxp,
                d.in_features,
            )?;
            // dW[out, in] = dY^T[out, rows] @ X[rows, in]
            self.driver.sgemm(
                true,
                false,
                d.out_features,
                d.in_features,
                d.rows,
                1.0,
                dyp,
                d.out_features,
                xp,
                d.in_features,
                0.0,
                dwp,
                d.in_features,
            )?;
        }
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
        refuse_bf16_operands(OP, BackendId::Hip, &[input, weight])?;
        let _ = self.require_device(input, OP)?;
        let wp = self.require_device(weight, OP)?;
        let dyp = self.require_device(grad_output, OP)?;
        let dx = self.alloc_tensor(input.shape(), DType::F32, true, OP)?;
        let dxp = self.require_device(&dx, OP)?;
        if d.rows > 0 && d.out_features > 0 && d.in_features > 0 {
            self.driver.sgemm(
                false,
                false,
                d.rows,
                d.in_features,
                d.out_features,
                1.0,
                dyp,
                d.out_features,
                wp,
                d.in_features,
                0.0,
                dxp,
                d.in_features,
            )?;
        }
        Ok(dx)
    }

    fn linear_backward_weight(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_backward_weight";
        let d = linear_backward_weight_dims(input, weight, grad_output)?;
        refuse_bf16_operands(OP, BackendId::Hip, &[input, weight])?;
        let xp = self.require_device(input, OP)?;
        let _ = self.require_device(weight, OP)?;
        let dyp = self.require_device(grad_output, OP)?;
        let dw = self.alloc_tensor(weight.shape(), DType::F32, true, OP)?;
        let dwp = self.require_device(&dw, OP)?;
        if d.rows > 0 && d.out_features > 0 && d.in_features > 0 {
            self.driver.sgemm(
                true,
                false,
                d.out_features,
                d.in_features,
                d.rows,
                1.0,
                dyp,
                d.out_features,
                xp,
                d.in_features,
                0.0,
                dwp,
                d.in_features,
            )?;
        }
        Ok(dw)
    }

    fn rms_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "rms_norm_forward";
        let d = rms_norm_forward_dims(input, weight, eps)?;
        self.rms_norm_single_fwd(input, weight, d.rows, d.dim, eps, OP)
    }

    fn rms_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "rms_norm_backward";
        let d = rms_norm_backward_dims(input, weight, grad_output, eps)?;
        self.rms_norm_single_bwd(input, weight, grad_output, d.rows, d.dim, eps, OP)
    }

    fn rope_half_split_forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "rope_half_split_forward";
        let d = rope_half_split_forward_dims(x, cos, sin)?;
        let xp = self.require_device(x, OP)?;
        let cp = self.require_device(cos, OP)?;
        let sp = self.require_device(sin, OP)?;
        let out = self.alloc_tensor(x.shape(), DType::F32, false, OP)?;
        let yp = self.require_device(&out, OP)?;
        let (b, t, h) = match d.layout {
            RopeLayout::TimeDim { time, heads } => (d.rows / (time * heads).max(1), time, heads),
            RopeLayout::Same => (1, d.rows, 1),
        };
        if d.rows > 0 && d.dim > 0 {
            self.driver.dispatch(HipOp::RopeHalfSplitFwd {
                x: xp,
                cos: cp,
                sin: sp,
                y: yp,
                b,
                t,
                h,
                d: d.dim,
            })?;
        }
        Ok(out)
    }

    fn rope_half_split_backward(
        &self,
        grad_output: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "rope_half_split_backward";
        let d = rope_half_split_backward_dims(grad_output, cos, sin)?;
        let dyp = self.require_device(grad_output, OP)?;
        let cp = self.require_device(cos, OP)?;
        let sp = self.require_device(sin, OP)?;
        let dx = self.alloc_tensor(grad_output.shape(), DType::F32, false, OP)?;
        let dxp = self.require_device(&dx, OP)?;
        let (b, t, h) = match d.layout {
            RopeLayout::TimeDim { time, heads } => (d.rows / (time * heads).max(1), time, heads),
            RopeLayout::Same => (1, d.rows, 1),
        };
        if d.rows > 0 && d.dim > 0 {
            self.driver.dispatch(HipOp::RopeHalfSplitBwd {
                dy: dyp,
                cos: cp,
                sin: sp,
                dx: dxp,
                b,
                t,
                h,
                d: d.dim,
            })?;
        }
        Ok(dx)
    }

    fn rms_qk_norm_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "rms_qk_norm_forward";
        let (qd, kd) = rms_qk_norm_forward_dims(q, k, q_weight, k_weight, eps)?;
        let q_out = self.rms_norm_single_fwd(q, q_weight, qd.rows, qd.dim, eps, OP)?;
        let k_out = self.rms_norm_single_fwd(k, k_weight, kd.rows, kd.dim, eps, OP)?;
        Ok((q_out, k_out))
    }

    fn rms_qk_norm_backward(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        grad_q: &Tensor,
        grad_k: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor), OjasError> {
        const OP: &str = "rms_qk_norm_backward";
        let (qd, kd) = rms_qk_norm_backward_dims(q, k, q_weight, k_weight, grad_q, grad_k, eps)?;
        let (dq, dqw) = self.rms_norm_single_bwd(q, q_weight, grad_q, qd.rows, qd.dim, eps, OP)?;
        let (dk, dkw) = self.rms_norm_single_bwd(k, k_weight, grad_k, kd.rows, kd.dim, eps, OP)?;
        Ok((dq, dk, dqw, dkw))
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
        refuse_bf16_operands(OP, BackendId::Hip, &[q, k, v])?;
        let qp = self.require_device(q, OP)?;
        let kp = self.require_device(k, OP)?;
        let vp = self.require_device(v, OP)?;
        let out = self.alloc_tensor(q.shape(), DType::F32, true, OP)?;
        let lse = self.alloc_tensor(&[d.batch, d.heads, d.seq], DType::F32, true, OP)?;
        let op = self.require_device(&out, OP)?;
        let lp = self.require_device(&lse, OP)?;
        if d.batch > 0 && d.heads > 0 && d.seq > 0 && d.head_dim > 0 {
            self.driver.dispatch(HipOp::CausalSdpaFwd {
                q: qp,
                k: kp,
                v: vp,
                out: op,
                lse: lp,
                b: d.batch,
                h: d.heads,
                hkv: d.kv_heads,
                t: d.seq,
                d: d.head_dim,
                window: window.unwrap_or(0),
                scale: sdpa_scale(d.head_dim as u32)?,
            })?;
        }
        Ok((out, lse))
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
        refuse_bf16_operands(OP, BackendId::Hip, &[q, k, v])?;
        let qp = self.require_device(q, OP)?;
        let kp = self.require_device(k, OP)?;
        let vp = self.require_device(v, OP)?;
        let op = self.require_device(output, OP)?;
        let lp = self.require_device(lse, OP)?;
        let dop = self.require_device(grad_output, OP)?;
        let dq = self.alloc_tensor(q.shape(), DType::F32, true, OP)?;
        let dk = self.alloc_tensor(k.shape(), DType::F32, true, OP)?;
        let dv = self.alloc_tensor(v.shape(), DType::F32, true, OP)?;
        let dqp = self.require_device(&dq, OP)?;
        let dkp = self.require_device(&dk, OP)?;
        let dvp = self.require_device(&dv, OP)?;
        if d.batch > 0 && d.heads > 0 && d.seq > 0 && d.head_dim > 0 {
            self.driver.dispatch(HipOp::CausalSdpaBwd {
                q: qp,
                k: kp,
                v: vp,
                out: op,
                lse: lp,
                dout: dop,
                dq: dqp,
                dk: dkp,
                dv: dvp,
                b: d.batch,
                h: d.heads,
                hkv: d.kv_heads,
                t: d.seq,
                d: d.head_dim,
                window: window.unwrap_or(0),
                scale: sdpa_scale(d.head_dim as u32)?,
            })?;
        }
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
        let xp = self.require_device(input, OP)?;
        let wp = self.require_device(weight, OP)?;
        let bp = self.require_device(bias, OP)?;
        let ap = self.require_device(attn_out, OP)?;
        let out = self.alloc_tensor(attn_out.shape(), DType::F32, false, OP)?;
        let op = self.require_device(&out, OP)?;
        if d.rows > 0 && d.heads > 0 && d.head_dim > 0 {
            self.driver.dispatch(HipOp::PerHeadGateFwd {
                x: xp,
                w: wp,
                b_vec: bp,
                attn: ap,
                out: op,
                rows: d.rows,
                h: d.heads,
                d_in: d.d_model,
                d_head: d.head_dim,
            })?;
        }
        Ok(out)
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
        let xp = self.require_device(input, OP)?;
        let wp = self.require_device(weight, OP)?;
        let bp = self.require_device(bias, OP)?;
        let ap = self.require_device(attn_out, OP)?;
        let dop = self.require_device(grad_output, OP)?;
        let dx = self.alloc_tensor(input.shape(), DType::F32, true, OP)?;
        let dw = self.alloc_tensor(weight.shape(), DType::F32, true, OP)?;
        let db = self.alloc_tensor(bias.shape(), DType::F32, true, OP)?;
        let dattn = self.alloc_tensor(attn_out.shape(), DType::F32, true, OP)?;
        let dxp = self.require_device(&dx, OP)?;
        let dwp = self.require_device(&dw, OP)?;
        let dbp = self.require_device(&db, OP)?;
        let dap = self.require_device(&dattn, OP)?;
        if d.rows > 0 && d.heads > 0 && d.head_dim > 0 {
            self.driver.dispatch(HipOp::PerHeadGateBwd {
                x: xp,
                w: wp,
                b_vec: bp,
                attn: ap,
                dout: dop,
                dx: dxp,
                dw: dwp,
                db: dbp,
                dattn: dap,
                rows: d.rows,
                h: d.heads,
                d_in: d.d_model,
                d_head: d.head_dim,
            })?;
        }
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
        let n = value_residual_blend_forward_dims(value, value0, lambda)?;
        let vp = self.require_device(value, OP)?;
        let v0p = self.require_device(value0, OP)?;
        let lp = self.require_device(lambda, OP)?;
        let out = self.alloc_tensor(value.shape(), DType::F32, false, OP)?;
        let op = self.require_device(&out, OP)?;
        if n > 0 {
            self.driver.dispatch(HipOp::VresBlendFwd {
                v: vp,
                v0: v0p,
                lam: lp,
                out: op,
                n,
            })?;
        }
        Ok(out)
    }

    fn value_residual_blend_backward(
        &self,
        value: &Tensor,
        value0: &Tensor,
        lambda: &Tensor,
        grad_output: &Tensor,
    ) -> Result<ValueResidualGrad, OjasError> {
        const OP: &str = "value_residual_blend_backward";
        let n = value_residual_blend_backward_dims(value, value0, lambda, grad_output)?;
        let vp = self.require_device(value, OP)?;
        let v0p = self.require_device(value0, OP)?;
        let lp = self.require_device(lambda, OP)?;
        let dop = self.require_device(grad_output, OP)?;
        let dv = self.alloc_tensor(value.shape(), DType::F32, false, OP)?;
        let dv0 = self.alloc_tensor(value0.shape(), DType::F32, false, OP)?;
        let dlam = self.alloc_tensor(lambda.shape(), DType::F32, true, OP)?;
        let dvp = self.require_device(&dv, OP)?;
        let dv0p = self.require_device(&dv0, OP)?;
        let dlp = self.require_device(&dlam, OP)?;
        if n > 0 {
            self.driver.dispatch(HipOp::VresBlendBwd {
                v: vp,
                v0: v0p,
                lam: lp,
                dout: dop,
                dv: dvp,
                dv0: dv0p,
                dlam: dlp,
                n,
            })?;
        }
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
        let lp = self.require_device(logits, OP)?;
        let tp = self.require_device(targets, OP)?;
        let loss = self.alloc_tensor(&[], DType::F32, true, OP)?;
        let op = self.require_device(&loss, OP)?;
        self.driver.dispatch(HipOp::CeMeanFwd {
            logits: lp,
            targets: tp,
            loss_out: op,
            rows: d.rows,
            vocab: d.vocab,
            ignore_index,
        })?;
        Ok(loss)
    }

    fn cross_entropy_mean_backward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "cross_entropy_mean_backward";
        let d = cross_entropy_mean_backward_dims(logits, targets)?;
        let lp = self.require_device(logits, OP)?;
        let tp = self.require_device(targets, OP)?;
        let dlogits = self.alloc_tensor(logits.shape(), DType::F32, true, OP)?;
        let dlp = self.require_device(&dlogits, OP)?;
        self.driver.dispatch(HipOp::CeMeanBwd {
            logits: lp,
            targets: tp,
            dlogits: dlp,
            rows: d.rows,
            vocab: d.vocab,
            ignore_index,
        })?;
        Ok(dlogits)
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
        let n = adamw_step_dims(param, grad, moment1, moment2)?;
        check_adamw(config, step)?;
        let scalars = AdamWScalars::new(config, step)?;
        let gp = self.require_device(grad, OP)?;
        let pp = self.require_device_mut(param, OP)?;
        let mp = self.require_device_mut(moment1, OP)?;
        let vp = self.require_device_mut(moment2, OP)?;
        if n > 0 {
            self.driver.dispatch(HipOp::AdamwStep {
                p: pp,
                g: gp,
                m: mp,
                v: vp,
                n,
                lr: config.lr as f32,
                wd: config.weight_decay as f32,
                b1: config.beta1 as f32,
                b2: config.beta2 as f32,
                eps: config.eps as f32,
                bc1: scalars.bc1 as f32,
                bc2: scalars.bc2 as f32,
            })?;
        }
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
        let gp = self.require_device(grad, OP)?;
        let pp = self.require_device_mut(param, OP)?;
        let mp = self.require_device_mut(momentum, OP)?;
        let n = d.rows * d.cols;
        if n == 0 {
            return Ok(());
        }

        // 1. Update momentum buffer: m = beta * m + g
        let beta = config.momentum as f32;
        self.driver.dispatch(HipOp::ScaleGrad {
            g: mp,
            scale: beta,
            n,
        })?;
        self.driver
            .dispatch(HipOp::AccumulateGrad { acc: mp, g: gp, n })?;

        // Build orthogonalization input X: Nesterov g + beta * m, or m.
        let mut x_buf = self.alloc_tensor(&[d.rows, d.cols], DType::F32, false, OP)?;
        let xp = self.require_device(&x_buf, OP)?;
        if config.nesterov {
            self.driver.dispatch(HipOp::ScaleFwd {
                x: mp,
                scale: beta,
                y: xp,
                n,
            })?;
            let xpm = self.require_device_mut(&mut x_buf, OP)?;
            self.driver
                .dispatch(HipOp::AccumulateGrad { acc: xpm, g: gp, n })?;
        } else {
            self.driver.copy_d2d(xp.0, xp.1, mp.0, mp.1, n * 4)?;
        }

        // Normalize X by Frobenius norm + eps.
        let sq = self.driver.dispatch(HipOp::SumSqNorm { x: xp, n })?;
        let norm = (sq.sqrt() + MUON_NS_EPS) as f32;
        if !norm.is_finite() {
            return Err(OjasError::NonFinite { op: OP });
        }
        {
            let xpm = self.require_device_mut(&mut x_buf, OP)?;
            self.driver.dispatch(HipOp::ScaleGrad {
                g: xpm,
                scale: 1.0 / norm,
                n,
            })?;
        }

        // Transpose if rows > cols so we always operate on tall/square A = X @ X^T.
        let tall = d.rows > d.cols;
        let (r, c) = if tall {
            (d.cols, d.rows)
        } else {
            (d.rows, d.cols)
        };
        let mut x_work = if tall {
            self.permute(&x_buf, &[1, 0])?
        } else {
            x_buf
        };

        let a_mat = self.alloc_tensor(&[r, r], DType::F32, true, OP)?;
        let a2_mat = self.alloc_tensor(&[r, r], DType::F32, true, OP)?;
        let b_mat = self.alloc_tensor(&[r, r], DType::F32, true, OP)?;
        let x_next = self.alloc_tensor(&[r, c], DType::F32, true, OP)?;

        let ap = self.require_device(&a_mat, OP)?;
        let a2p = self.require_device(&a2_mat, OP)?;
        let bp = self.require_device(&b_mat, OP)?;
        let xnp = self.require_device(&x_next, OP)?;

        // 5 Newton-Schulz iterations using rocBLAS sgemm:
        // A = X @ X^T, B = b * A + c * (A @ A), X = a * X + B @ X.
        for _ in 0..5 {
            let xwp = self.require_device(&x_work, OP)?;
            self.driver
                .sgemm(false, true, r, r, c, 1.0, xwp, c, xwp, c, 0.0, ap, r)?;
            self.driver
                .sgemm(false, false, r, r, r, 1.0, ap, r, ap, r, 0.0, a2p, r)?;
            // B = MUON_NS5_B * A + MUON_NS5_C * A^2
            self.driver.dispatch(HipOp::ScaleFwd {
                x: ap,
                scale: MUON_NS5_B as f32,
                y: bp,
                n: r * r,
            })?;
            let tmp_c = self.alloc_tensor(&[r, r], DType::F32, false, OP)?;
            let tcp = self.require_device(&tmp_c, OP)?;
            self.driver.dispatch(HipOp::ScaleFwd {
                x: a2p,
                scale: MUON_NS5_C as f32,
                y: tcp,
                n: r * r,
            })?;
            self.driver.dispatch(HipOp::AccumulateGrad {
                acc: bp,
                g: tcp,
                n: r * r,
            })?;
            // X_next = MUON_NS5_A * X + B @ X
            self.driver.dispatch(HipOp::ScaleFwd {
                x: xwp,
                scale: MUON_NS5_A as f32,
                y: xnp,
                n: r * c,
            })?;
            self.driver
                .sgemm(false, false, r, c, r, 1.0, bp, r, xwp, c, 1.0, xnp, c)?;
            let xwpm = self.require_device_mut(&mut x_work, OP)?;
            self.driver
                .copy_d2d(xwpm.0, xwpm.1, xnp.0, xnp.1, r * c * 4)?;
        }

        let ortho = if tall {
            self.permute(&x_work, &[1, 0])?
        } else {
            x_work
        };
        let op_ptr = self.require_device(&ortho, OP)?;

        // Decoupled weight decay + Muon update: p = p * (1 - lr * wd) - lr * aspect * ortho.
        let aspect = ((d.rows as f64) / (d.cols as f64)).max(1.0).sqrt();
        let decay = (1.0 - config.lr * config.weight_decay) as f32;
        self.driver.dispatch(HipOp::ScaleGrad {
            g: pp,
            scale: decay,
            n,
        })?;
        let scaled_update = self.alloc_tensor(&[d.rows, d.cols], DType::F32, false, OP)?;
        let sup = self.require_device(&scaled_update, OP)?;
        self.driver.dispatch(HipOp::ScaleFwd {
            x: op_ptr,
            scale: (-config.lr * aspect) as f32,
            y: sup,
            n,
        })?;
        self.driver
            .dispatch(HipOp::AccumulateGrad { acc: pp, g: sup, n })?;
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
        refuse_bf16_operands(OP, BackendId::Hip, &[input, weight])?;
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
        let qp = self.require_device(q, OP)?;
        let kcp = self.require_device(k_cache, OP)?;
        let vcp = self.require_device(v_cache, OP)?;
        let out = self.alloc_tensor(q.shape(), DType::F32, true, OP)?;
        let op = self.require_device(&out, OP)?;
        self.driver.dispatch(HipOp::CachedAttnFwd {
            q: qp,
            kc: kcp,
            vc: vcp,
            out: op,
            b: d.batch,
            tq: d.new,
            tcap: d.capacity,
            h: d.heads,
            hkv: d.kv_heads,
            d: d.head_dim,
            kv_len,
            window: d.window.unwrap_or(0),
            scale: sdpa_scale(d.head_dim as u32)?,
        })?;
        Ok(out)
    }

    fn kv_cache_write(&self, cache: &mut Tensor, src: &Tensor, at: usize) -> Result<(), OjasError> {
        const OP: &str = "kv_cache_write";
        let d = kv_cache_write_dims(cache, src, at)?;
        let sp = self.require_device(src, OP)?;
        let cp = self.require_device_mut(cache, OP)?;
        self.driver.dispatch(HipOp::KvCacheWrite {
            cache: cp,
            src: sp,
            b: d.batch,
            tcap: d.capacity,
            tsrc: d.new,
            hkv: d.kv_heads,
            d: d.head_dim,
            at,
        })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::mock_driver::MockHipDriver;
    use ojas_core::Numerics;
    use ojas_cpu::{CosineSchedule, CpuBackend, LrSchedule};
    use ojas_data::TokenBin;
    use ojas_device::Device;
    use ojas_model::{init_params, ModelSpec, TrainConfig, Trainer};

    fn mock_hip(budget_bytes: u64) -> (HipBackend, Arc<MockHipDriver>) {
        let driver = Arc::new(MockHipDriver::new(budget_bytes));
        let backend = HipBackend::from_driver(driver.clone(), Budget::new(budget_bytes));
        (backend, driver)
    }

    fn assert_close(a: &[f32], b: &[f32], tol: f32, label: &str) {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
            let diff = (x - y).abs();
            let scale = x.abs().max(y.abs()).max(1.0);
            assert!(
                diff <= tol * scale,
                "{label}[{i}]: hip={x} cpu={y} diff={diff}"
            );
        }
    }

    #[test]
    fn hip_backend_open_fails_closed_without_hardware() {
        let err = HipBackend::open(Budget::new(1 << 20)).unwrap_err();
        #[cfg(not(feature = "hip"))]
        assert!(
            matches!(err, DeviceError::NotCompiled { kind: Device::Hip }),
            "expected NotCompiled, got {err:?}"
        );
        #[cfg(feature = "hip")]
        assert!(
            matches!(
                err,
                DeviceError::NoDevice {
                    kind: Device::Hip,
                    ..
                }
            ),
            "expected NoDevice without ROCm, got {err:?}"
        );
    }

    #[test]
    fn hip_backend_enforces_budget_and_placement() {
        let (hip, _) = mock_hip(16);
        let host = Tensor::from_f32(&[1.0; 8], &[2, 4], &Budget::new(1 << 10)).unwrap();
        let err = hip.upload(&host).unwrap_err();
        assert!(
            matches!(err, OjasError::CapacityExceeded { .. }),
            "expected CapacityExceeded, got {err:?}"
        );

        let (hip_big, _) = mock_hip(1 << 20);
        let err = hip_big.silu_forward(&host).unwrap_err();
        assert!(
            matches!(
                err,
                OjasError::Placement {
                    expected: Some(BackendId::Hip),
                    found: None,
                    ..
                }
            ),
            "expected Placement refusal for host tensor, got {err:?}"
        );
    }

    #[test]
    fn hip_backend_argmax_and_topk_stay_on_device_and_match_cpu() {
        let (hip, _) = mock_hip(1 << 20);
        let cpu = CpuBackend::new(Budget::new(1 << 20)).with_numerics(Numerics::Exact);

        let logits_h = Tensor::from_f32(
            &[0.1, 2.5, -1.0, 2.5, -3.0, 0.5, 4.0, 1.0],
            &[2, 4],
            cpu.budget(),
        )
        .unwrap();
        let logits_d = hip.upload(&logits_h).unwrap();

        let hip_argmax = hip.argmax_rows(&logits_d).unwrap();
        // Crucial guardrail: result MUST remain on BackendId::Hip (not CPU fallback).
        assert_eq!(hip_argmax.device(), Some(BackendId::Hip));
        let cpu_argmax = cpu.argmax_rows(&logits_h).unwrap();
        assert_eq!(
            hip.download(&hip_argmax).unwrap().to_u32_vec().unwrap(),
            cpu_argmax.to_u32_vec().unwrap()
        );

        let (hip_vals, hip_ids) = hip.topk_rows(&logits_d, 2).unwrap();
        assert_eq!(hip_vals.device(), Some(BackendId::Hip));
        assert_eq!(hip_ids.device(), Some(BackendId::Hip));
        let (cpu_vals, cpu_ids) = cpu.topk_rows(&logits_h, 2).unwrap();
        assert_eq!(
            hip.download(&hip_ids).unwrap().to_u32_vec().unwrap(),
            cpu_ids.to_u32_vec().unwrap()
        );
        assert_close(
            &hip.download(&hip_vals).unwrap().to_f32_vec().unwrap(),
            &cpu_vals.to_f32_vec().unwrap(),
            1e-6,
            "topk_vals",
        );
    }

    #[test]
    fn hip_backend_reports_deferred_faults_at_sync() {
        let (hip, driver) = mock_hip(1 << 20);
        let nan = Tensor::from_f32(&[1.0, f32::NAN], &[2], &Budget::new(1 << 10)).unwrap();
        let d = hip.upload(&nan).unwrap();
        let _ = hip.silu_forward(&d).unwrap();
        let err = hip.sync().unwrap_err();
        assert!(matches!(err, OjasError::NonFinite { .. }), "got {err:?}");

        driver.inject_sync_error(OjasError::DeviceLost {
            backend: BackendId::Hip,
            detail: "gpu reset".to_string(),
        });
        assert!(matches!(
            hip.sync().unwrap_err(),
            OjasError::DeviceLost {
                backend: BackendId::Hip,
                ..
            }
        ));

        driver.inject_sync_error(OjasError::wait_timeout(BackendId::Hip, 5000, "timeout"));
        assert!(matches!(
            hip.sync().unwrap_err(),
            OjasError::WaitTimeout {
                backend: BackendId::Hip,
                ..
            }
        ));
    }

    #[test]
    fn hip_backend_nanolab_gpt_trainer_matches_cpu() {
        let spec = ModelSpec::tiny();
        let params = init_params(&spec, 42, &Budget::new(64 << 20)).unwrap();

        let mut bytes = Vec::with_capacity(256 * 2);
        for i in 0..256u16 {
            bytes.extend_from_slice(&((i * 7 + 3) % (spec.vocab as u16)).to_le_bytes());
        }
        let path = std::env::temp_dir().join(format!("ojas-hip-parity-{}.bin", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();

        let schedule = LrSchedule::Cosine(CosineSchedule::new(2, 20).unwrap());
        let cfg = TrainConfig::nanolab(1, 8, 1, 1337, schedule);

        let cpu = CpuBackend::new(Budget::new(64 << 20)).with_numerics(Numerics::Exact);
        let mut cpu_trainer = Trainer::new(
            cpu,
            spec,
            &params,
            TokenBin::open_headerless(&path).unwrap(),
            cfg,
        )
        .unwrap();

        let (hip, _) = mock_hip(64 << 20);
        let mut hip_trainer = Trainer::new(
            hip,
            spec,
            &params,
            TokenBin::open_headerless(&path).unwrap(),
            cfg,
        )
        .unwrap();

        for step in 0..2 {
            let r_cpu = cpu_trainer.step().unwrap();
            let r_hip = hip_trainer.step().unwrap();
            assert!(r_hip.loss.is_finite(), "step {step} loss non-finite");
            let diff = (r_hip.loss - r_cpu.loss).abs();
            assert!(
                diff <= 5e-3 * r_cpu.loss.abs().max(1.0),
                "step {step} loss mismatch: hip={} cpu={} diff={diff}",
                r_hip.loss,
                r_cpu.loss
            );
        }

        let _ = std::fs::remove_file(&path);
    }
}
