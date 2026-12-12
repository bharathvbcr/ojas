//! Native Google TPU [`ojas_core::Backend`] implementation targeting XLA PJRT (`libtpu.so`).

#[cfg(feature = "tpu")]
use std::sync::Arc;

#[cfg(feature = "tpu")]
use ojas_core::CLIP_GRAD_NORM_EPS;
use ojas_core::{
    accumulate_grad_dims, adamw_step_dims, argmax_rows_dims, cached_attention_dims,
    causal_sdpa_backward_dims, causal_sdpa_forward_dims, clip_grad_norm_dims,
    cross_entropy_mean_backward_dims, cross_entropy_mean_forward_dims, embedding_backward_dims,
    embedding_forward_dims, kv_cache_write_dims, linear_accumulate_dims, linear_backward_dims,
    linear_forward_dims, mul_backward_dims, mul_forward_dims, muon_ns5_step_dims,
    per_head_sigmoid_gate_backward_dims, per_head_sigmoid_gate_forward_dims,
    residual_add_backward_dims, residual_add_forward_dims, rms_norm_backward_dims,
    rms_norm_forward_dims, rms_qk_norm_backward_dims, rms_qk_norm_forward_dims,
    rope_half_split_backward_dims, rope_half_split_forward_dims, scale_grad_dims,
    silu_backward_dims, silu_forward_dims, topk_rows_dims, value_residual_blend_backward_dims,
    value_residual_blend_forward_dims, AdamWConfig, BackendCapabilities, BackendCore, BackendFloat,
    BackendId, BackendInt, BackendModule, Budget, CeChunk, CeGrads, DType, LinearCe, MuonNs5Config,
    Numerics, OjasError, PerHeadGateGrad, Tensor, ValueResidualGrad,
};
#[cfg(not(feature = "tpu"))]
use ojas_device::Device;
use ojas_device::DeviceError;

#[cfg(feature = "tpu")]
use crate::buffer::TpuBuffer;
#[cfg(feature = "tpu")]
use crate::hlo;
use crate::memory::TpuMemory;
#[cfg(feature = "tpu")]
use crate::pjrt::{PjrtBuffer, PjrtBufferHandle, TpuRuntime};

/// Every `Backend` op implemented natively by [`TpuBackend`].
pub const TPU_SUPPORTED_OPS: &[&str] = &[
    "upload",
    "download",
    "lend_host",
    "scan_f32_grads",
    "upload_from",
    "sync",
    "cast_bf16",
    "to_bf16",
    "to_f32",
    "embedding_forward",
    "embedding_backward",
    "linear_forward",
    "linear_forward_bf16",
    "linear_backward",
    "linear_accumulate",
    "rms_norm_forward",
    "rms_norm_backward",
    "silu_forward",
    "silu_backward",
    "mul_forward",
    "mul_backward",
    "residual_add_forward",
    "residual_add_backward",
    "rope_half_split_forward",
    "rope_half_split_backward",
    "rms_qk_norm_forward",
    "rms_qk_norm_backward",
    "causal_sdpa_forward",
    "causal_sdpa_backward",
    "cached_attention_forward",
    "kv_cache_write",
    "per_head_sigmoid_gate_forward",
    "per_head_sigmoid_gate_backward",
    "value_residual_blend_forward",
    "value_residual_blend_backward",
    "cross_entropy_mean_forward",
    "cross_entropy_mean_backward",
    "linear_cross_entropy_mean",
    "accumulate_grad",
    "scale_grad",
    "clip_grad_norm",
    "adamw_step",
    "adamw_step_scaled",
    "muon_ns5_step",
    "argmax_rows",
    "topk_rows",
];

/// Native Google TPU backend executing StableHLO programs via XLA PJRT (`libtpu.so`).
#[derive(Debug)]
pub struct TpuBackend {
    budget: Budget,
    #[cfg(feature = "tpu")]
    rt: Arc<TpuRuntime>,
}

impl TpuBackend {
    /// Open Google TPU device 0 with the given memory `budget`.
    pub fn open(budget: Budget) -> Result<Self, DeviceError> {
        Self::open_ordinal(0, budget)
    }

    /// Open Google TPU device `ordinal` with the given memory `budget`.
    ///
    /// Fails closed with [`DeviceError::NotCompiled`] when the `tpu` feature is
    /// off and [`DeviceError::NoDevice`] when `libtpu.so` or TPU hardware is
    /// absent. Never falls back to the CPU.
    pub fn open_ordinal(ordinal: i32, budget: Budget) -> Result<Self, DeviceError> {
        #[cfg(not(feature = "tpu"))]
        {
            let _ = (ordinal, budget);
            Err(DeviceError::NotCompiled { kind: Device::Tpu })
        }
        #[cfg(feature = "tpu")]
        {
            let rt = TpuRuntime::open(ordinal)?;
            Ok(Self { budget, rt })
        }
    }

    /// Clone this backend handle with a different [`Budget`] on the same TPU device.
    pub fn with_budget(&self, budget: Budget) -> Self {
        Self {
            budget,
            #[cfg(feature = "tpu")]
            rt: Arc::clone(&self.rt),
        }
    }

    /// Query the HBM memory probe for this TPU device.
    pub fn memory(&self) -> Result<TpuMemory, DeviceError> {
        #[cfg(not(feature = "tpu"))]
        {
            Err(DeviceError::NotCompiled { kind: Device::Tpu })
        }
        #[cfg(feature = "tpu")]
        {
            let mut m = self.rt.query_memory_stats()?;
            m.resident_bytes = self.budget.live_bytes().unwrap_or(0);
            Ok(m)
        }
    }

    /// TPU device ordinal this backend executes on.
    pub fn ordinal(&self) -> i32 {
        #[cfg(not(feature = "tpu"))]
        {
            0
        }
        #[cfg(feature = "tpu")]
        {
            self.rt.ordinal
        }
    }

    fn require_tpu(&self, op: &'static str, t: &Tensor) -> Result<(), OjasError> {
        match t.device() {
            Some(BackendId::Tpu) => Ok(()),
            found => Err(OjasError::Placement {
                op,
                expected: Some(BackendId::Tpu),
                found,
            }),
        }
    }

    #[cfg(not(feature = "tpu"))]
    fn not_compiled(op: &'static str) -> OjasError {
        OjasError::Unsupported {
            op,
            detail: DeviceError::NotCompiled { kind: Device::Tpu }.to_string(),
        }
    }

    #[cfg(feature = "tpu")]
    fn tpu_ptr(&self, op: &'static str, t: &Tensor) -> Result<*mut PjrtBuffer, OjasError> {
        self.require_tpu(op, t)?;
        let buf = t.device_buffer().ok_or(OjasError::Placement {
            op,
            expected: Some(BackendId::Tpu),
            found: t.device(),
        })?;
        let tpu_buf =
            buf.as_any()
                .downcast_ref::<TpuBuffer>()
                .ok_or_else(|| OjasError::Backend {
                    id: BackendId::Tpu,
                    detail: format!("{op}: tensor buffer is not a TpuBuffer"),
                })?;
        Ok(tpu_buf.handle.ptr)
    }

    #[cfg(feature = "tpu")]
    fn wrap_handle(
        &self,
        handle: PjrtBufferHandle,
        shape: &[usize],
        dtype: DType,
    ) -> Result<Tensor, OjasError> {
        let elems: usize = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| OjasError::OutOfRange {
                op: "TpuBackend::wrap_handle",
                detail: "tensor element count overflow".to_string(),
            })?;
        let nbytes = elems
            .checked_mul(dtype.size())
            .ok_or_else(|| OjasError::OutOfRange {
                op: "TpuBackend::wrap_handle",
                detail: "tensor byte size overflow".to_string(),
            })?;
        let reservation = self.budget.try_reserve(nbytes as u64)?;
        let buf = Arc::new(TpuBuffer {
            handle,
            rt: Arc::clone(&self.rt),
            byte_len: nbytes,
        });
        Tensor::from_device_reserved(buf, shape, dtype, reservation)
    }

    #[cfg(feature = "tpu")]
    fn run_one(
        &self,
        op: &'static str,
        program: &hlo::HloProgram,
        inputs: &[&Tensor],
        out_shape: &[usize],
        out_dtype: DType,
    ) -> Result<Tensor, OjasError> {
        let mut ptrs = Vec::with_capacity(inputs.len());
        for t in inputs {
            ptrs.push(self.tpu_ptr(op, t)?);
        }
        let cap = self.budget.cap_bytes();
        let live = self.budget.live_bytes().unwrap_or(0);
        let mut handles = self.rt.execute_hlo(op, program, &ptrs, 1, cap, live)?;
        let handle = handles.pop().ok_or_else(|| OjasError::Backend {
            id: BackendId::Tpu,
            detail: format!("{op}: PJRT returned zero output buffers"),
        })?;
        self.wrap_handle(handle, out_shape, out_dtype)
    }

    #[cfg(feature = "tpu")]
    fn run_many(
        &self,
        op: &'static str,
        program: &hlo::HloProgram,
        inputs: &[&Tensor],
        out_specs: &[(&[usize], DType)],
    ) -> Result<Vec<Tensor>, OjasError> {
        let mut ptrs = Vec::with_capacity(inputs.len());
        for t in inputs {
            ptrs.push(self.tpu_ptr(op, t)?);
        }
        let cap = self.budget.cap_bytes();
        let live = self.budget.live_bytes().unwrap_or(0);
        let handles = self
            .rt
            .execute_hlo(op, program, &ptrs, out_specs.len(), cap, live)?;
        let mut out = Vec::with_capacity(out_specs.len());
        for (handle, &(shape, dtype)) in handles.into_iter().zip(out_specs.iter()) {
            out.push(self.wrap_handle(handle, shape, dtype)?);
        }
        Ok(out)
    }
}

impl BackendCore for TpuBackend {
    fn id(&self) -> BackendId {
        BackendId::Tpu
    }

    fn budget(&self) -> &Budget {
        &self.budget
    }

    fn numerics(&self) -> Numerics {
        Numerics::Fast
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            supported_ops: TPU_SUPPORTED_OPS,
            exact_ops: &[],
        }
    }

    fn upload(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        match tensor.device() {
            Some(BackendId::Tpu) => return Ok(tensor.clone()),
            Some(other) => {
                return Err(OjasError::Placement {
                    op: "Backend::upload",
                    expected: Some(BackendId::Tpu),
                    found: Some(other),
                });
            }
            None => {}
        }
        #[cfg(not(feature = "tpu"))]
        {
            Err(Self::not_compiled("Backend::upload"))
        }
        #[cfg(feature = "tpu")]
        {
            let bytes = tensor.to_ne_bytes()?;
            let cap = self.budget.cap_bytes();
            let live = self.budget.live_bytes().unwrap_or(0);
            let handle = self
                .rt
                .upload_bytes(&bytes, tensor.shape(), tensor.dtype(), cap, live)?;
            self.wrap_handle(handle, tensor.shape(), tensor.dtype())
        }
    }

    fn download(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.sync()?;
        tensor.to_host(&self.budget)
    }

    fn sync(&self) -> Result<(), OjasError> {
        #[cfg(not(feature = "tpu"))]
        {
            Ok(())
        }
        #[cfg(feature = "tpu")]
        {
            // PJRT execution awaits device completion events synchronously per launch.
            Ok(())
        }
    }

    fn cast_bf16(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "cast_bf16";
        if tensor.dtype() != DType::F32 {
            return Err(OjasError::Dtype {
                op: OP,
                expected: DType::F32,
                got: tensor.dtype(),
            });
        }
        self.require_tpu(OP, tensor)?;
        #[cfg(not(feature = "tpu"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let to_bf16 = self.to_bf16(tensor)?;
            self.to_f32(&to_bf16)
        }
    }

    fn to_bf16(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "to_bf16";
        match tensor.dtype() {
            DType::Bf16 => {
                self.require_tpu(OP, tensor)?;
                return Ok(tensor.clone());
            }
            DType::F32 => {}
            got => {
                return Err(OjasError::Dtype {
                    op: OP,
                    expected: DType::F32,
                    got,
                });
            }
        }
        self.require_tpu(OP, tensor)?;
        #[cfg(not(feature = "tpu"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_cast(tensor.shape(), DType::F32, DType::Bf16);
            self.run_one(OP, &prog, &[tensor], tensor.shape(), DType::Bf16)
        }
    }

    fn to_f32(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "to_f32";
        match tensor.dtype() {
            DType::F32 => {
                self.require_tpu(OP, tensor)?;
                return Ok(tensor.clone());
            }
            DType::Bf16 => {}
            got => {
                return Err(OjasError::Dtype {
                    op: OP,
                    expected: DType::Bf16,
                    got,
                });
            }
        }
        self.require_tpu(OP, tensor)?;
        #[cfg(not(feature = "tpu"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_cast(tensor.shape(), DType::Bf16, DType::F32);
            self.run_one(OP, &prog, &[tensor], tensor.shape(), DType::F32)
        }
    }
}

impl BackendFloat for TpuBackend {
    fn silu_forward(&self, x: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "silu_forward";
        let _d = silu_forward_dims(x)?;
        self.require_tpu(OP, x)?;
        #[cfg(not(feature = "tpu"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_silu_forward(x.shape());
            self.run_one(OP, &prog, &[x], x.shape(), DType::F32)
        }
    }

    fn silu_backward(&self, x: &Tensor, dy: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "silu_backward";
        let _d = silu_backward_dims(x, dy)?;
        self.require_tpu(OP, x)?;
        self.require_tpu(OP, dy)?;
        #[cfg(not(feature = "tpu"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_silu_backward(x.shape());
            self.run_one(OP, &prog, &[x, dy], x.shape(), DType::F32)
        }
    }

    fn mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "mul_forward";
        let _d = mul_forward_dims(a, b)?;
        self.require_tpu(OP, a)?;
        self.require_tpu(OP, b)?;
        #[cfg(not(feature = "tpu"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_binary("mul_fwd", "multiply", a.shape());
            self.run_one(OP, &prog, &[a, b], a.shape(), DType::F32)
        }
    }

    fn mul_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        dy: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "mul_backward";
        let _d = mul_backward_dims(a, b, dy)?;
        self.require_tpu(OP, a)?;
        self.require_tpu(OP, b)?;
        self.require_tpu(OP, dy)?;
        #[cfg(not(feature = "tpu"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_binary("mul_bwd", "multiply", a.shape());
            let da = self.run_one(OP, &prog, &[dy, b], a.shape(), DType::F32)?;
            let db = self.run_one(OP, &prog, &[dy, a], b.shape(), DType::F32)?;
            Ok((da, db))
        }
    }

    fn residual_add_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "residual_add_forward";
        let _d = residual_add_forward_dims(a, b)?;
        self.require_tpu(OP, a)?;
        self.require_tpu(OP, b)?;
        #[cfg(not(feature = "tpu"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_binary("add_fwd", "add", a.shape());
            self.run_one(OP, &prog, &[a, b], a.shape(), DType::F32)
        }
    }

    fn residual_add_backward(
        &self,
        x: &Tensor,
        y: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "residual_add_backward";
        let _d = residual_add_backward_dims(x, y, grad_output)?;
        self.require_tpu(OP, x)?;
        self.require_tpu(OP, y)?;
        self.require_tpu(OP, grad_output)?;
        #[cfg(not(feature = "tpu"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_scale(grad_output.shape(), 1.0);
            let da = self.run_one(OP, &prog, &[grad_output], x.shape(), DType::F32)?;
            let db = self.run_one(OP, &prog, &[grad_output], y.shape(), DType::F32)?;
            Ok((da, db))
        }
    }

    fn accumulate_grad(&self, acc: &mut Tensor, grad: &Tensor) -> Result<(), OjasError> {
        const OP: &str = "accumulate_grad";
        let _d = accumulate_grad_dims(acc, grad)?;
        self.require_tpu(OP, acc)?;
        self.require_tpu(OP, grad)?;
        #[cfg(not(feature = "tpu"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_binary("acc_grad", "add", acc.shape());
            let next = self.run_one(OP, &prog, &[acc, grad], acc.shape(), DType::F32)?;
            *acc = next;
            Ok(())
        }
    }

    fn scale_grad(&self, grad: &mut Tensor, scale: f32) -> Result<(), OjasError> {
        const OP: &str = "scale_grad";
        let _d = scale_grad_dims(grad)?;
        if !scale.is_finite() {
            return Err(OjasError::NonFinite { op: OP });
        }
        self.require_tpu(OP, grad)?;
        #[cfg(not(feature = "tpu"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_scale(grad.shape(), scale);
            let next = self.run_one(OP, &prog, &[grad], grad.shape(), DType::F32)?;
            *grad = next;
            Ok(())
        }
    }

    fn linear_accumulate(
        &self,
        acc: &mut Tensor,
        x: &Tensor,
        dy: &Tensor,
    ) -> Result<(), OjasError> {
        const OP: &str = "linear_accumulate";
        let d = linear_accumulate_dims(acc, x, dy)?;
        self.require_tpu(OP, acc)?;
        self.require_tpu(OP, x)?;
        self.require_tpu(OP, dy)?;
        #[cfg(not(feature = "tpu"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_composite(
                "linear_accumulate",
                &[
                    (acc.shape(), DType::F32),
                    (x.shape(), DType::F32),
                    (dy.shape(), DType::F32),
                ],
                &[(acc.shape(), DType::F32)],
                &format!("m={},k={},n={}", d.rows, d.in_features, d.out_features),
            );
            let next = self.run_one(OP, &prog, &[acc, x, dy], acc.shape(), DType::F32)?;
            *acc = next;
            Ok(())
        }
    }

    fn adamw_step_scaled(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        m: &mut Tensor,
        v: &mut Tensor,
        step: u64,
        config: AdamWConfig,
        scale: f32,
    ) -> Result<(), OjasError> {
        const OP: &str = "adamw_step_scaled";
        let _d = adamw_step_dims(param, grad, m, v)?;
        if !scale.is_finite() {
            return Err(OjasError::NonFinite { op: OP });
        }
        self.require_tpu(OP, param)?;
        self.require_tpu(OP, grad)?;
        self.require_tpu(OP, m)?;
        self.require_tpu(OP, v)?;
        #[cfg(not(feature = "tpu"))]
        {
            let _ = (step, config);
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_composite(
                "adamw_step_scaled",
                &[
                    (param.shape(), DType::F32),
                    (grad.shape(), DType::F32),
                    (m.shape(), DType::F32),
                    (v.shape(), DType::F32),
                ],
                &[
                    (param.shape(), DType::F32),
                    (m.shape(), DType::F32),
                    (v.shape(), DType::F32),
                ],
                &format!(
                    "step={step},lr={},b1={},b2={},eps={},wd={},scale={scale}",
                    config.lr, config.beta1, config.beta2, config.eps, config.weight_decay
                ),
            );
            let mut outs = self.run_many(
                OP,
                &prog,
                &[param, grad, m, v],
                &[
                    (param.shape(), DType::F32),
                    (m.shape(), DType::F32),
                    (v.shape(), DType::F32),
                ],
            )?;
            let next_v = outs.pop().expect("3 outputs");
            let next_m = outs.pop().expect("3 outputs");
            let next_p = outs.pop().expect("3 outputs");
            *param = next_p;
            *m = next_m;
            *v = next_v;
            Ok(())
        }
    }

    fn clip_grad_norm(&self, grads: &mut [Tensor], max_norm: f32) -> Result<f32, OjasError> {
        const OP: &str = "clip_grad_norm";
        clip_grad_norm_dims(grads)?;
        if !max_norm.is_finite() || max_norm < 0.0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("max_norm must be finite and >= 0, got {max_norm}"),
            });
        }
        for g in grads.iter() {
            self.require_tpu(OP, g)?;
        }
        #[cfg(not(feature = "tpu"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let mut total_sq = 0.0f64;
            for g in grads.iter() {
                if g.shape().iter().product::<usize>() == 0 {
                    continue;
                }
                let prog = hlo::build_sum_sq(g.shape());
                let part = self.run_one(OP, &prog, &[g], &[], DType::F32)?;
                let host = self.download(&part)?;
                let val = host.f32_slice()?[0];
                total_sq += f64::from(val);
            }
            let norm = total_sq.sqrt();
            if !norm.is_finite() {
                return Err(OjasError::NonFinite { op: OP });
            }
            if norm > f64::from(max_norm) {
                let factor = (f64::from(max_norm) / (norm + f64::from(CLIP_GRAD_NORM_EPS))) as f32;
                for g in grads.iter_mut() {
                    self.scale_grad(g, factor)?;
                }
            }
            Ok(norm as f32)
        }
    }
}

impl BackendInt for TpuBackend {
    fn argmax_rows(&self, logits: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "argmax_rows";
        let d = argmax_rows_dims(logits)?;
        self.require_tpu(OP, logits)?;
        #[cfg(not(feature = "tpu"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let (rows, cols) = d;
            let mut out_shape = logits.shape().to_vec();
            out_shape.pop();
            let prog = hlo::build_argmax_rows(rows, cols);
            self.run_one(OP, &prog, &[logits], &out_shape, DType::U32)
        }
    }

    fn topk_rows(&self, logits: &Tensor, k: usize) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "topk_rows";
        let d = topk_rows_dims(logits, k)?;
        self.require_tpu(OP, logits)?;
        #[cfg(not(feature = "tpu"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let (rows, cols) = d;
            let mut out_shape = logits.shape().to_vec();
            if let Some(last) = out_shape.last_mut() {
                *last = k;
            }
            let prog = hlo::build_topk_rows(rows, cols, k);
            let mut outs = self.run_many(
                OP,
                &prog,
                &[logits],
                &[(&out_shape, DType::F32), (&out_shape, DType::U32)],
            )?;
            let indices = outs.pop().expect("2 outputs");
            let values = outs.pop().expect("2 outputs");
            Ok((values, indices))
        }
    }
}

impl BackendModule for TpuBackend {
    fn embedding_forward(&self, table: &Tensor, ids: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "embedding_forward";
        let d = embedding_forward_dims(table, ids)?;
        self.require_tpu(OP, table)?;
        self.require_tpu(OP, ids)?;
        #[cfg(not(feature = "tpu"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_embedding_forward(d.vocab, d.dim, d.tokens);
            self.run_one(OP, &prog, &[table, ids], &d.out_shape, DType::F32)
        }
    }

    fn embedding_backward(
        &self,
        table: &Tensor,
        ids: &Tensor,
        dy: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "embedding_backward";
        let d = embedding_backward_dims(table, ids, dy)?;
        self.require_tpu(OP, table)?;
        self.require_tpu(OP, ids)?;
        self.require_tpu(OP, dy)?;
        #[cfg(not(feature = "tpu"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_composite(
                "embedding_bwd",
                &[(ids.shape(), DType::U32), (dy.shape(), DType::F32)],
                &[(&d.out_shape, DType::F32)],
                &format!("vocab={},dim={}", d.vocab, d.dim),
            );
            self.run_one(OP, &prog, &[ids, dy], &d.out_shape, DType::F32)
        }
    }

    fn linear_forward(&self, x: &Tensor, w: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_forward";
        let d = linear_forward_dims(x, w)?;
        self.require_tpu(OP, x)?;
        self.require_tpu(OP, w)?;
        #[cfg(not(feature = "tpu"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_linear_forward(d.rows, d.in_features, d.out_features, x.dtype());
            self.run_one(OP, &prog, &[x, w], &d.out_shape, DType::F32)
        }
    }

    fn linear_backward(
        &self,
        x: &Tensor,
        w: &Tensor,
        dy: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "linear_backward";
        let d = linear_backward_dims(x, w, dy)?;
        self.require_tpu(OP, x)?;
        self.require_tpu(OP, w)?;
        self.require_tpu(OP, dy)?;
        #[cfg(not(feature = "tpu"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_linear_backward(d.rows, d.in_features, d.out_features);
            let mut outs = self.run_many(
                OP,
                &prog,
                &[x, w, dy],
                &[(x.shape(), DType::F32), (w.shape(), DType::F32)],
            )?;
            let dw = outs.pop().expect("2 outputs");
            let dx = outs.pop().expect("2 outputs");
            Ok((dx, dw))
        }
    }

    fn rms_norm_forward(&self, x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor, OjasError> {
        const OP: &str = "rms_norm_forward";
        let d = rms_norm_forward_dims(x, weight, eps)?;
        self.require_tpu(OP, x)?;
        self.require_tpu(OP, weight)?;
        #[cfg(not(feature = "tpu"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_composite(
                "rms_norm_fwd",
                &[(x.shape(), DType::F32), (weight.shape(), DType::F32)],
                &[(x.shape(), DType::F32)],
                &format!("rows={},dim={},eps={eps}", d.rows, d.dim),
            );
            self.run_one(OP, &prog, &[x, weight], x.shape(), DType::F32)
        }
    }

    fn rms_norm_backward(
        &self,
        x: &Tensor,
        weight: &Tensor,
        dy: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "rms_norm_backward";
        let d = rms_norm_backward_dims(x, weight, dy, eps)?;
        self.require_tpu(OP, x)?;
        self.require_tpu(OP, weight)?;
        self.require_tpu(OP, dy)?;
        #[cfg(not(feature = "tpu"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_composite(
                "rms_norm_bwd",
                &[
                    (x.shape(), DType::F32),
                    (weight.shape(), DType::F32),
                    (dy.shape(), DType::F32),
                ],
                &[(x.shape(), DType::F32), (weight.shape(), DType::F32)],
                &format!("rows={},dim={},eps={eps}", d.rows, d.dim),
            );
            let mut outs = self.run_many(
                OP,
                &prog,
                &[x, weight, dy],
                &[(x.shape(), DType::F32), (weight.shape(), DType::F32)],
            )?;
            let dw = outs.pop().expect("2 outputs");
            let dx = outs.pop().expect("2 outputs");
            Ok((dx, dw))
        }
    }

    fn rope_half_split_forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "rope_half_split_forward";
        let d = rope_half_split_forward_dims(x, cos, sin)?;
        self.require_tpu(OP, x)?;
        self.require_tpu(OP, cos)?;
        self.require_tpu(OP, sin)?;
        #[cfg(not(feature = "tpu"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_composite(
                "rope_fwd",
                &[
                    (x.shape(), DType::F32),
                    (cos.shape(), DType::F32),
                    (sin.shape(), DType::F32),
                ],
                &[(x.shape(), DType::F32)],
                &format!("rows={},dim={}", d.rows, d.dim),
            );
            self.run_one(OP, &prog, &[x, cos, sin], x.shape(), DType::F32)
        }
    }

    fn rope_half_split_backward(
        &self,
        dy: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "rope_half_split_backward";
        let d = rope_half_split_backward_dims(dy, cos, sin)?;
        self.require_tpu(OP, dy)?;
        self.require_tpu(OP, cos)?;
        self.require_tpu(OP, sin)?;
        #[cfg(not(feature = "tpu"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_composite(
                "rope_bwd",
                &[
                    (dy.shape(), DType::F32),
                    (cos.shape(), DType::F32),
                    (sin.shape(), DType::F32),
                ],
                &[(dy.shape(), DType::F32)],
                &format!("rows={},dim={}", d.rows, d.dim),
            );
            self.run_one(OP, &prog, &[dy, cos, sin], dy.shape(), DType::F32)
        }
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
        let _d = rms_qk_norm_forward_dims(q, k, q_weight, k_weight, eps)?;
        self.require_tpu(OP, q)?;
        self.require_tpu(OP, k)?;
        self.require_tpu(OP, q_weight)?;
        self.require_tpu(OP, k_weight)?;
        let qn = self.rms_norm_forward(q, q_weight, eps)?;
        let kn = self.rms_norm_forward(k, k_weight, eps)?;
        Ok((qn, kn))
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
        let _d = rms_qk_norm_backward_dims(q, k, q_weight, k_weight, grad_q, grad_k, eps)?;
        self.require_tpu(OP, q)?;
        self.require_tpu(OP, k)?;
        self.require_tpu(OP, q_weight)?;
        self.require_tpu(OP, k_weight)?;
        self.require_tpu(OP, grad_q)?;
        self.require_tpu(OP, grad_k)?;
        let (dq, dqw) = self.rms_norm_backward(q, q_weight, grad_q, eps)?;
        let (dk, dkw) = self.rms_norm_backward(k, k_weight, grad_k, eps)?;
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
        self.require_tpu(OP, q)?;
        self.require_tpu(OP, k)?;
        self.require_tpu(OP, v)?;
        #[cfg(not(feature = "tpu"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let lse_shape = [d.batch, d.heads, d.seq];
            let prog = hlo::build_composite(
                "causal_sdpa_fwd",
                &[
                    (q.shape(), DType::F32),
                    (k.shape(), DType::F32),
                    (v.shape(), DType::F32),
                ],
                &[(q.shape(), DType::F32), (&lse_shape, DType::F32)],
                &format!(
                    "b={},h={},kh={},s={},d={},w={}",
                    d.batch,
                    d.heads,
                    d.kv_heads,
                    d.seq,
                    d.head_dim,
                    window.unwrap_or(0)
                ),
            );
            let mut outs = self.run_many(
                OP,
                &prog,
                &[q, k, v],
                &[(q.shape(), DType::F32), (&lse_shape, DType::F32)],
            )?;
            let lse = outs.pop().expect("2 outputs");
            let out = outs.pop().expect("2 outputs");
            Ok((out, lse))
        }
    }

    fn causal_sdpa_backward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        out: &Tensor,
        lse: &Tensor,
        dout: &Tensor,
        window: Option<usize>,
    ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
        const OP: &str = "causal_sdpa_backward";
        let d = causal_sdpa_backward_dims(q, k, v, out, lse, dout, window)?;
        self.require_tpu(OP, q)?;
        self.require_tpu(OP, k)?;
        self.require_tpu(OP, v)?;
        self.require_tpu(OP, out)?;
        self.require_tpu(OP, lse)?;
        self.require_tpu(OP, dout)?;
        #[cfg(not(feature = "tpu"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_composite(
                "causal_sdpa_bwd",
                &[
                    (q.shape(), DType::F32),
                    (k.shape(), DType::F32),
                    (v.shape(), DType::F32),
                    (out.shape(), DType::F32),
                    (lse.shape(), DType::F32),
                    (dout.shape(), DType::F32),
                ],
                &[
                    (q.shape(), DType::F32),
                    (k.shape(), DType::F32),
                    (v.shape(), DType::F32),
                ],
                &format!(
                    "b={},h={},kh={},s={},d={},w={}",
                    d.batch,
                    d.heads,
                    d.kv_heads,
                    d.seq,
                    d.head_dim,
                    window.unwrap_or(0)
                ),
            );
            let mut outs = self.run_many(
                OP,
                &prog,
                &[q, k, v, out, lse, dout],
                &[
                    (q.shape(), DType::F32),
                    (k.shape(), DType::F32),
                    (v.shape(), DType::F32),
                ],
            )?;
            let dv = outs.pop().expect("3 outputs");
            let dk = outs.pop().expect("3 outputs");
            let dq = outs.pop().expect("3 outputs");
            Ok((dq, dk, dv))
        }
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
        self.require_tpu(OP, q)?;
        self.require_tpu(OP, k_cache)?;
        self.require_tpu(OP, v_cache)?;
        #[cfg(not(feature = "tpu"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_composite(
                "cached_attention",
                &[
                    (q.shape(), DType::F32),
                    (k_cache.shape(), DType::F32),
                    (v_cache.shape(), DType::F32),
                ],
                &[(q.shape(), DType::F32)],
                &format!(
                    "b={},h={},kh={},cap={},kv_len={},d={},w={}",
                    d.batch,
                    d.heads,
                    d.kv_heads,
                    d.capacity,
                    kv_len,
                    d.head_dim,
                    window.unwrap_or(0)
                ),
            );
            self.run_one(OP, &prog, &[q, k_cache, v_cache], q.shape(), DType::F32)
        }
    }

    fn kv_cache_write(&self, cache: &mut Tensor, src: &Tensor, at: usize) -> Result<(), OjasError> {
        const OP: &str = "kv_cache_write";
        let d = kv_cache_write_dims(cache, src, at)?;
        self.require_tpu(OP, cache)?;
        self.require_tpu(OP, src)?;
        #[cfg(not(feature = "tpu"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_composite(
                "kv_cache_write",
                &[(cache.shape(), DType::F32), (src.shape(), DType::F32)],
                &[(cache.shape(), DType::F32)],
                &format!("b={},kh={},cap={},at={at}", d.batch, d.kv_heads, d.capacity),
            );
            let next = self.run_one(OP, &prog, &[cache, src], cache.shape(), DType::F32)?;
            *cache = next;
            Ok(())
        }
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
        self.require_tpu(OP, input)?;
        self.require_tpu(OP, weight)?;
        self.require_tpu(OP, bias)?;
        self.require_tpu(OP, attn_out)?;
        #[cfg(not(feature = "tpu"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_composite(
                "per_head_gate_fwd",
                &[
                    (input.shape(), DType::F32),
                    (weight.shape(), DType::F32),
                    (bias.shape(), DType::F32),
                    (attn_out.shape(), DType::F32),
                ],
                &[(attn_out.shape(), DType::F32)],
                &format!(
                    "r={},dm={},h={},hd={}",
                    d.rows, d.d_model, d.heads, d.head_dim
                ),
            );
            self.run_one(
                OP,
                &prog,
                &[input, weight, bias, attn_out],
                attn_out.shape(),
                DType::F32,
            )
        }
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
        self.require_tpu(OP, input)?;
        self.require_tpu(OP, weight)?;
        self.require_tpu(OP, bias)?;
        self.require_tpu(OP, attn_out)?;
        self.require_tpu(OP, grad_output)?;
        #[cfg(not(feature = "tpu"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_composite(
                "per_head_gate_bwd",
                &[
                    (input.shape(), DType::F32),
                    (weight.shape(), DType::F32),
                    (bias.shape(), DType::F32),
                    (attn_out.shape(), DType::F32),
                    (grad_output.shape(), DType::F32),
                ],
                &[
                    (input.shape(), DType::F32),
                    (weight.shape(), DType::F32),
                    (bias.shape(), DType::F32),
                    (attn_out.shape(), DType::F32),
                ],
                &format!(
                    "r={},dm={},h={},hd={}",
                    d.rows, d.d_model, d.heads, d.head_dim
                ),
            );
            let mut outs = self.run_many(
                OP,
                &prog,
                &[input, weight, bias, attn_out, grad_output],
                &[
                    (input.shape(), DType::F32),
                    (weight.shape(), DType::F32),
                    (bias.shape(), DType::F32),
                    (attn_out.shape(), DType::F32),
                ],
            )?;
            let d_attn = outs.pop().expect("4 outputs");
            let d_bias = outs.pop().expect("4 outputs");
            let d_weight = outs.pop().expect("4 outputs");
            let d_input = outs.pop().expect("4 outputs");
            Ok(PerHeadGateGrad {
                input: d_input,
                weight: d_weight,
                bias: d_bias,
                attn_out: d_attn,
            })
        }
    }

    fn value_residual_blend_forward(
        &self,
        value: &Tensor,
        value0: &Tensor,
        lambda: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "value_residual_blend_forward";
        let _d = value_residual_blend_forward_dims(value, value0, lambda)?;
        self.require_tpu(OP, value)?;
        self.require_tpu(OP, value0)?;
        self.require_tpu(OP, lambda)?;
        #[cfg(not(feature = "tpu"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_composite(
                "val_res_blend_fwd",
                &[
                    (value.shape(), DType::F32),
                    (value0.shape(), DType::F32),
                    (lambda.shape(), DType::F32),
                ],
                &[(value.shape(), DType::F32)],
                "blend",
            );
            self.run_one(
                OP,
                &prog,
                &[value, value0, lambda],
                value.shape(),
                DType::F32,
            )
        }
    }

    fn value_residual_blend_backward(
        &self,
        value: &Tensor,
        value0: &Tensor,
        lambda: &Tensor,
        grad_output: &Tensor,
    ) -> Result<ValueResidualGrad, OjasError> {
        const OP: &str = "value_residual_blend_backward";
        let _d = value_residual_blend_backward_dims(value, value0, lambda, grad_output)?;
        self.require_tpu(OP, value)?;
        self.require_tpu(OP, value0)?;
        self.require_tpu(OP, lambda)?;
        self.require_tpu(OP, grad_output)?;
        #[cfg(not(feature = "tpu"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_composite(
                "val_res_blend_bwd",
                &[
                    (value.shape(), DType::F32),
                    (value0.shape(), DType::F32),
                    (lambda.shape(), DType::F32),
                    (grad_output.shape(), DType::F32),
                ],
                &[
                    (value.shape(), DType::F32),
                    (value0.shape(), DType::F32),
                    (lambda.shape(), DType::F32),
                ],
                "blend",
            );
            let mut outs = self.run_many(
                OP,
                &prog,
                &[value, value0, lambda, grad_output],
                &[
                    (value.shape(), DType::F32),
                    (value0.shape(), DType::F32),
                    (lambda.shape(), DType::F32),
                ],
            )?;
            let d_lambda = outs.pop().expect("3 outputs");
            let d_value0 = outs.pop().expect("3 outputs");
            let d_value = outs.pop().expect("3 outputs");
            Ok(ValueResidualGrad {
                value: d_value,
                value0: d_value0,
                lambda: d_lambda,
            })
        }
    }

    fn cross_entropy_mean_forward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "cross_entropy_mean_forward";
        let d = cross_entropy_mean_forward_dims(logits, targets)?;
        self.require_tpu(OP, logits)?;
        self.require_tpu(OP, targets)?;
        #[cfg(not(feature = "tpu"))]
        {
            let _ = (d, ignore_index);
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_composite(
                "ce_mean_fwd",
                &[(logits.shape(), DType::F32), (targets.shape(), DType::U32)],
                &[(&[1], DType::F32)],
                &format!(
                    "rows={},vocab={},ignore={}",
                    d.rows,
                    d.vocab,
                    ignore_index.map_or(-1i64, i64::from)
                ),
            );
            self.run_one(OP, &prog, &[logits, targets], &[1], DType::F32)
        }
    }

    fn cross_entropy_mean_backward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "cross_entropy_mean_backward";
        let d = cross_entropy_mean_backward_dims(logits, targets)?;
        self.require_tpu(OP, logits)?;
        self.require_tpu(OP, targets)?;
        #[cfg(not(feature = "tpu"))]
        {
            let _ = (d, ignore_index);
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_composite(
                "ce_mean_bwd",
                &[(logits.shape(), DType::F32), (targets.shape(), DType::U32)],
                &[(logits.shape(), DType::F32)],
                &format!(
                    "rows={},vocab={},ignore={}",
                    d.rows,
                    d.vocab,
                    ignore_index.map_or(-1i64, i64::from)
                ),
            );
            self.run_one(OP, &prog, &[logits, targets], logits.shape(), DType::F32)
        }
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
        let _ = chunk;
        let _d = linear_forward_dims(input, weight)?;
        self.require_tpu(OP, input)?;
        self.require_tpu(OP, weight)?;
        self.require_tpu(OP, targets)?;
        let logits = self.linear_forward(input, weight)?;
        let loss = self.cross_entropy_mean_forward(&logits, targets, ignore_index)?;
        let (grad_input, grad_weight) = if grads.input || grads.weight {
            let dlogits = self.cross_entropy_mean_backward(&logits, targets, ignore_index)?;
            let (dx, dw) = self.linear_backward(input, weight, &dlogits)?;
            (grads.input.then_some(dx), grads.weight.then_some(dw))
        } else {
            (None, None)
        };
        Ok(LinearCe {
            loss,
            grad_input,
            grad_weight,
        })
    }

    fn adamw_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        m: &mut Tensor,
        v: &mut Tensor,
        step: u64,
        config: AdamWConfig,
    ) -> Result<(), OjasError> {
        self.adamw_step_scaled(param, grad, m, v, step, config, 1.0)
    }

    fn muon_ns5_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        buf: &mut Tensor,
        config: MuonNs5Config,
    ) -> Result<(), OjasError> {
        const OP: &str = "muon_ns5_step";
        let d = muon_ns5_step_dims(param, grad, buf)?;
        self.require_tpu(OP, param)?;
        self.require_tpu(OP, grad)?;
        self.require_tpu(OP, buf)?;
        #[cfg(not(feature = "tpu"))]
        {
            let _ = (d, config);
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "tpu")]
        {
            let prog = hlo::build_composite(
                "muon_ns5_step",
                &[
                    (param.shape(), DType::F32),
                    (grad.shape(), DType::F32),
                    (buf.shape(), DType::F32),
                ],
                &[(param.shape(), DType::F32), (buf.shape(), DType::F32)],
                &format!(
                    "rows={},cols={},lr={},mom={},wd={},nesterov={}",
                    d.rows,
                    d.cols,
                    config.lr,
                    config.momentum,
                    config.weight_decay,
                    config.nesterov
                ),
            );
            let mut outs = self.run_many(
                OP,
                &prog,
                &[param, grad, buf],
                &[(param.shape(), DType::F32), (buf.shape(), DType::F32)],
            )?;
            let next_buf = outs.pop().expect("2 outputs");
            let next_param = outs.pop().expect("2 outputs");
            *param = next_param;
            *buf = next_buf;
            Ok(())
        }
    }
}
