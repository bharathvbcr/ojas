//! Native AWS Trainium [`ojas_core::Backend`] implementation targeting
//! AWS Neuron Runtime (`libnrt.so`) and NKI kernels.

#[cfg(feature = "trainium")]
use std::sync::Arc;

#[cfg(feature = "trainium")]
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
#[cfg(not(feature = "trainium"))]
use ojas_device::Device;
use ojas_device::DeviceError;

#[cfg(feature = "trainium")]
use crate::buffer::TrainiumBuffer;
use crate::memory::TrainiumMemory;
#[cfg(feature = "trainium")]
use crate::nki;
#[cfg(feature = "trainium")]
use crate::nrt::{NrtTensor, TrainiumRuntime};

/// Every `Backend` op implemented natively by [`TrainiumBackend`].
pub const TRAINIUM_SUPPORTED_OPS: &[&str] = &[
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

/// Native AWS Trainium backend executing NKI NEFF kernels via AWS Neuron Runtime (`libnrt.so`).
#[derive(Debug)]
pub struct TrainiumBackend {
    budget: Budget,
    #[cfg(feature = "trainium")]
    rt: Arc<TrainiumRuntime>,
}

impl TrainiumBackend {
    /// Open AWS Trainium NeuronCore 0 with the given memory `budget`.
    pub fn open(budget: Budget) -> Result<Self, DeviceError> {
        Self::open_ordinal(0, budget)
    }

    /// Open AWS Trainium NeuronCore `ordinal` with the given memory `budget`.
    ///
    /// Fails closed with [`DeviceError::NotCompiled`] when the `trainium`
    /// feature is off and [`DeviceError::NoDevice`] when `libnrt.so` or
    /// NeuronCore hardware is absent. Never falls back to the CPU.
    pub fn open_ordinal(ordinal: i32, budget: Budget) -> Result<Self, DeviceError> {
        #[cfg(not(feature = "trainium"))]
        {
            let _ = (ordinal, budget);
            Err(DeviceError::NotCompiled {
                kind: Device::Trainium,
            })
        }
        #[cfg(feature = "trainium")]
        {
            let rt = TrainiumRuntime::open(ordinal)?;
            Ok(Self { budget, rt })
        }
    }

    /// Clone this backend handle with a different [`Budget`] on the same NeuronCore.
    pub fn with_budget(&self, budget: Budget) -> Self {
        Self {
            budget,
            #[cfg(feature = "trainium")]
            rt: Arc::clone(&self.rt),
        }
    }

    /// Query the HBM memory probe for this NeuronCore.
    pub fn memory(&self) -> Result<TrainiumMemory, DeviceError> {
        #[cfg(not(feature = "trainium"))]
        {
            Err(DeviceError::NotCompiled {
                kind: Device::Trainium,
            })
        }
        #[cfg(feature = "trainium")]
        {
            let live = self.budget.live_bytes().unwrap_or(0);
            Ok(self.rt.query_memory_stats(live))
        }
    }

    /// NeuronCore ordinal this backend executes on.
    pub fn ordinal(&self) -> i32 {
        #[cfg(not(feature = "trainium"))]
        {
            0
        }
        #[cfg(feature = "trainium")]
        {
            self.rt.ordinal
        }
    }

    fn require_trainium(&self, op: &'static str, t: &Tensor) -> Result<(), OjasError> {
        match t.device() {
            Some(BackendId::Trainium) => Ok(()),
            found => Err(OjasError::Placement {
                op,
                expected: Some(BackendId::Trainium),
                found,
            }),
        }
    }

    #[cfg(not(feature = "trainium"))]
    fn not_compiled(op: &'static str) -> OjasError {
        OjasError::Unsupported {
            op,
            detail: DeviceError::NotCompiled {
                kind: Device::Trainium,
            }
            .to_string(),
        }
    }

    #[cfg(feature = "trainium")]
    fn nrt_ptr(&self, op: &'static str, t: &Tensor) -> Result<*mut NrtTensor, OjasError> {
        self.require_trainium(op, t)?;
        let buf = t.device_buffer().ok_or(OjasError::Placement {
            op,
            expected: Some(BackendId::Trainium),
            found: t.device(),
        })?;
        let tb = buf
            .as_any()
            .downcast_ref::<TrainiumBuffer>()
            .ok_or_else(|| OjasError::Backend {
                id: BackendId::Trainium,
                detail: format!("{op}: tensor buffer is not a TrainiumBuffer"),
            })?;
        Ok(tb.handle.ptr)
    }

    #[cfg(feature = "trainium")]
    fn alloc_tensor(
        &self,
        name: &str,
        shape: &[usize],
        dtype: DType,
    ) -> Result<(Tensor, *mut NrtTensor), OjasError> {
        let elems: usize = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| OjasError::OutOfRange {
                op: "TrainiumBackend::alloc_tensor",
                detail: "tensor element count overflow".to_string(),
            })?;
        let nbytes = elems
            .checked_mul(dtype.size())
            .ok_or_else(|| OjasError::OutOfRange {
                op: "TrainiumBackend::alloc_tensor",
                detail: "tensor byte size overflow".to_string(),
            })?;
        let reservation = self.budget.try_reserve(nbytes as u64)?;
        let cap = self.budget.cap_bytes();
        let live = self.budget.live_bytes().unwrap_or(0);
        let handle = self.rt.alloc_tensor(name, nbytes, cap, live)?;
        let raw_ptr = handle.ptr;
        let buf = Arc::new(TrainiumBuffer {
            handle,
            rt: Arc::clone(&self.rt),
            byte_len: nbytes,
        });
        let tensor = Tensor::from_device_reserved(buf, shape, dtype, reservation)?;
        Ok((tensor, raw_ptr))
    }

    #[cfg(feature = "trainium")]
    fn run_nki(
        &self,
        op: &'static str,
        spec: &nki::NkiKernelSpec,
        inputs: &[&Tensor],
        out_specs: &[(&str, &[usize], DType)],
    ) -> Result<Vec<Tensor>, OjasError> {
        let mut in_ptrs = Vec::with_capacity(inputs.len());
        for t in inputs {
            in_ptrs.push(self.nrt_ptr(op, t)?);
        }
        let mut out_tensors = Vec::with_capacity(out_specs.len());
        let mut out_ptrs = Vec::with_capacity(out_specs.len());
        for &(name, shape, dtype) in out_specs {
            let (t, ptr) = self.alloc_tensor(name, shape, dtype)?;
            out_tensors.push(t);
            out_ptrs.push(ptr);
        }
        let cap = self.budget.cap_bytes();
        let live = self.budget.live_bytes().unwrap_or(0);
        self.rt
            .execute_nki(op, spec, &in_ptrs, &out_ptrs, cap, live)?;
        Ok(out_tensors)
    }
}

impl BackendCore for TrainiumBackend {
    fn id(&self) -> BackendId {
        BackendId::Trainium
    }

    fn budget(&self) -> &Budget {
        &self.budget
    }

    fn numerics(&self) -> Numerics {
        Numerics::Fast
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            supported_ops: TRAINIUM_SUPPORTED_OPS,
            exact_ops: &[],
        }
    }

    fn upload(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        match tensor.device() {
            Some(BackendId::Trainium) => return Ok(tensor.clone()),
            Some(other) => {
                return Err(OjasError::Placement {
                    op: "Backend::upload",
                    expected: Some(BackendId::Trainium),
                    found: Some(other),
                });
            }
            None => {}
        }
        #[cfg(not(feature = "trainium"))]
        {
            Err(Self::not_compiled("Backend::upload"))
        }
        #[cfg(feature = "trainium")]
        {
            let bytes = tensor.to_ne_bytes()?;
            let (out, _) = self.alloc_tensor("upload", tensor.shape(), tensor.dtype())?;
            let buf = out.device_buffer().expect("trainium buffer");
            let tb = buf
                .as_any()
                .downcast_ref::<TrainiumBuffer>()
                .expect("TrainiumBuffer");
            let cap = self.budget.cap_bytes();
            let live = self.budget.live_bytes().unwrap_or(0);
            self.rt.write_tensor(&tb.handle, &bytes, cap, live)?;
            Ok(out)
        }
    }

    fn download(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.sync()?;
        tensor.to_host(&self.budget)
    }

    fn sync(&self) -> Result<(), OjasError> {
        // `nrt_execute` is synchronous on the target NeuronCore.
        Ok(())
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
        self.require_trainium(OP, tensor)?;
        #[cfg(not(feature = "trainium"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let bf = self.to_bf16(tensor)?;
            self.to_f32(&bf)
        }
    }

    fn to_bf16(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "to_bf16";
        match tensor.dtype() {
            DType::Bf16 => {
                self.require_trainium(OP, tensor)?;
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
        self.require_trainium(OP, tensor)?;
        #[cfg(not(feature = "trainium"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "to_bf16",
                &[("x", tensor.shape(), DType::F32)],
                &[("y", tensor.shape(), DType::Bf16)],
                "",
            );
            let mut outs =
                self.run_nki(OP, &spec, &[tensor], &[("y", tensor.shape(), DType::Bf16)])?;
            Ok(outs.pop().expect("1 output"))
        }
    }

    fn to_f32(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "to_f32";
        match tensor.dtype() {
            DType::F32 => {
                self.require_trainium(OP, tensor)?;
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
        self.require_trainium(OP, tensor)?;
        #[cfg(not(feature = "trainium"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "to_f32",
                &[("x", tensor.shape(), DType::Bf16)],
                &[("y", tensor.shape(), DType::F32)],
                "",
            );
            let mut outs =
                self.run_nki(OP, &spec, &[tensor], &[("y", tensor.shape(), DType::F32)])?;
            Ok(outs.pop().expect("1 output"))
        }
    }
}

impl BackendFloat for TrainiumBackend {
    fn silu_forward(&self, x: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "silu_forward";
        let _d = silu_forward_dims(x)?;
        self.require_trainium(OP, x)?;
        #[cfg(not(feature = "trainium"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "silu_fwd",
                &[("x", x.shape(), DType::F32)],
                &[("y", x.shape(), DType::F32)],
                "",
            );
            let mut outs = self.run_nki(OP, &spec, &[x], &[("y", x.shape(), DType::F32)])?;
            Ok(outs.pop().expect("1 output"))
        }
    }

    fn silu_backward(&self, x: &Tensor, dy: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "silu_backward";
        let _d = silu_backward_dims(x, dy)?;
        self.require_trainium(OP, x)?;
        self.require_trainium(OP, dy)?;
        #[cfg(not(feature = "trainium"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "silu_bwd",
                &[("x", x.shape(), DType::F32), ("dy", dy.shape(), DType::F32)],
                &[("dx", x.shape(), DType::F32)],
                "",
            );
            let mut outs = self.run_nki(OP, &spec, &[x, dy], &[("dx", x.shape(), DType::F32)])?;
            Ok(outs.pop().expect("1 output"))
        }
    }

    fn mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "mul_forward";
        let _d = mul_forward_dims(a, b)?;
        self.require_trainium(OP, a)?;
        self.require_trainium(OP, b)?;
        #[cfg(not(feature = "trainium"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "mul_fwd",
                &[("a", a.shape(), DType::F32), ("b", b.shape(), DType::F32)],
                &[("y", a.shape(), DType::F32)],
                "",
            );
            let mut outs = self.run_nki(OP, &spec, &[a, b], &[("y", a.shape(), DType::F32)])?;
            Ok(outs.pop().expect("1 output"))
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
        self.require_trainium(OP, a)?;
        self.require_trainium(OP, b)?;
        self.require_trainium(OP, dy)?;
        #[cfg(not(feature = "trainium"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "mul_bwd",
                &[
                    ("a", a.shape(), DType::F32),
                    ("b", b.shape(), DType::F32),
                    ("dy", dy.shape(), DType::F32),
                ],
                &[("da", a.shape(), DType::F32), ("db", b.shape(), DType::F32)],
                "",
            );
            let mut outs = self.run_nki(
                OP,
                &spec,
                &[a, b, dy],
                &[("da", a.shape(), DType::F32), ("db", b.shape(), DType::F32)],
            )?;
            let db = outs.pop().expect("2 outputs");
            let da = outs.pop().expect("2 outputs");
            Ok((da, db))
        }
    }

    fn residual_add_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "residual_add_forward";
        let _d = residual_add_forward_dims(a, b)?;
        self.require_trainium(OP, a)?;
        self.require_trainium(OP, b)?;
        #[cfg(not(feature = "trainium"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "add_fwd",
                &[("a", a.shape(), DType::F32), ("b", b.shape(), DType::F32)],
                &[("y", a.shape(), DType::F32)],
                "",
            );
            let mut outs = self.run_nki(OP, &spec, &[a, b], &[("y", a.shape(), DType::F32)])?;
            Ok(outs.pop().expect("1 output"))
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
        self.require_trainium(OP, x)?;
        self.require_trainium(OP, y)?;
        self.require_trainium(OP, grad_output)?;
        #[cfg(not(feature = "trainium"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "add_bwd",
                &[("dy", grad_output.shape(), DType::F32)],
                &[
                    ("dx", x.shape(), DType::F32),
                    ("dy_out", y.shape(), DType::F32),
                ],
                "",
            );
            let mut outs = self.run_nki(
                OP,
                &spec,
                &[grad_output],
                &[
                    ("dx", x.shape(), DType::F32),
                    ("dy_out", y.shape(), DType::F32),
                ],
            )?;
            let db = outs.pop().expect("2 outputs");
            let da = outs.pop().expect("2 outputs");
            Ok((da, db))
        }
    }

    fn accumulate_grad(&self, acc: &mut Tensor, grad: &Tensor) -> Result<(), OjasError> {
        const OP: &str = "accumulate_grad";
        let _d = accumulate_grad_dims(acc, grad)?;
        self.require_trainium(OP, acc)?;
        self.require_trainium(OP, grad)?;
        #[cfg(not(feature = "trainium"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let next = self.residual_add_forward(acc, grad)?;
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
        self.require_trainium(OP, grad)?;
        #[cfg(not(feature = "trainium"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "scale",
                &[("x", grad.shape(), DType::F32)],
                &[("y", grad.shape(), DType::F32)],
                &format!("s{:08x}", scale.to_bits()),
            );
            let mut outs = self.run_nki(OP, &spec, &[grad], &[("y", grad.shape(), DType::F32)])?;
            *grad = outs.pop().expect("1 output");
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
        self.require_trainium(OP, acc)?;
        self.require_trainium(OP, x)?;
        self.require_trainium(OP, dy)?;
        #[cfg(not(feature = "trainium"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "linear_acc",
                &[
                    ("acc", acc.shape(), DType::F32),
                    ("x", x.shape(), DType::F32),
                    ("dy", dy.shape(), DType::F32),
                ],
                &[("out", acc.shape(), DType::F32)],
                &format!("m{}_k{}_n{}", d.rows, d.in_features, d.out_features),
            );
            let mut outs = self.run_nki(
                OP,
                &spec,
                &[acc, x, dy],
                &[("out", acc.shape(), DType::F32)],
            )?;
            *acc = outs.pop().expect("1 output");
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
        self.require_trainium(OP, param)?;
        self.require_trainium(OP, grad)?;
        self.require_trainium(OP, m)?;
        self.require_trainium(OP, v)?;
        #[cfg(not(feature = "trainium"))]
        {
            let _ = (step, config);
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "adamw_step",
                &[
                    ("param", param.shape(), DType::F32),
                    ("grad", grad.shape(), DType::F32),
                    ("m", m.shape(), DType::F32),
                    ("v", v.shape(), DType::F32),
                ],
                &[
                    ("param_out", param.shape(), DType::F32),
                    ("m_out", m.shape(), DType::F32),
                    ("v_out", v.shape(), DType::F32),
                ],
                &format!(
                    "step{}_lr{}_b1{}_b2{}_wd{}_s{:08x}",
                    step,
                    config.lr,
                    config.beta1,
                    config.beta2,
                    config.weight_decay,
                    scale.to_bits()
                ),
            );
            let mut outs = self.run_nki(
                OP,
                &spec,
                &[param, grad, m, v],
                &[
                    ("param_out", param.shape(), DType::F32),
                    ("m_out", m.shape(), DType::F32),
                    ("v_out", v.shape(), DType::F32),
                ],
            )?;
            *v = outs.pop().expect("3 outputs");
            *m = outs.pop().expect("3 outputs");
            *param = outs.pop().expect("3 outputs");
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
            self.require_trainium(OP, g)?;
        }
        #[cfg(not(feature = "trainium"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let mut total_sq = 0.0f64;
            for g in grads.iter() {
                if g.shape().iter().product::<usize>() == 0 {
                    continue;
                }
                let spec = nki::kernel_spec(
                    "sum_sq",
                    &[("x", g.shape(), DType::F32)],
                    &[("sum", &[1], DType::F32)],
                    "",
                );
                let mut outs = self.run_nki(OP, &spec, &[g], &[("sum", &[1], DType::F32)])?;
                let part = outs.pop().expect("1 output");
                let host = self.download(&part)?;
                total_sq += f64::from(host.f32_slice()?[0]);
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

impl BackendInt for TrainiumBackend {
    fn argmax_rows(&self, logits: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "argmax_rows";
        let d = argmax_rows_dims(logits)?;
        self.require_trainium(OP, logits)?;
        #[cfg(not(feature = "trainium"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let (rows, cols) = d;
            let mut out_shape = logits.shape().to_vec();
            out_shape.pop();
            let spec = nki::kernel_spec(
                "argmax_rows",
                &[("logits", logits.shape(), DType::F32)],
                &[("indices", &out_shape, DType::U32)],
                &format!("r{rows}_c{cols}"),
            );
            let mut outs =
                self.run_nki(OP, &spec, &[logits], &[("indices", &out_shape, DType::U32)])?;
            Ok(outs.pop().expect("1 output"))
        }
    }

    fn topk_rows(&self, logits: &Tensor, k: usize) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "topk_rows";
        let d = topk_rows_dims(logits, k)?;
        self.require_trainium(OP, logits)?;
        #[cfg(not(feature = "trainium"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let (rows, cols) = d;
            let mut out_shape = logits.shape().to_vec();
            if let Some(last) = out_shape.last_mut() {
                *last = k;
            }
            let spec = nki::kernel_spec(
                "topk_rows",
                &[("logits", logits.shape(), DType::F32)],
                &[
                    ("values", &out_shape, DType::F32),
                    ("indices", &out_shape, DType::U32),
                ],
                &format!("r{rows}_c{cols}_k{k}"),
            );
            let mut outs = self.run_nki(
                OP,
                &spec,
                &[logits],
                &[
                    ("values", &out_shape, DType::F32),
                    ("indices", &out_shape, DType::U32),
                ],
            )?;
            let indices = outs.pop().expect("2 outputs");
            let values = outs.pop().expect("2 outputs");
            Ok((values, indices))
        }
    }
}

impl BackendModule for TrainiumBackend {
    fn embedding_forward(&self, table: &Tensor, ids: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "embedding_forward";
        let d = embedding_forward_dims(table, ids)?;
        self.require_trainium(OP, table)?;
        self.require_trainium(OP, ids)?;
        #[cfg(not(feature = "trainium"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "emb_fwd",
                &[
                    ("table", table.shape(), DType::F32),
                    ("ids", ids.shape(), DType::U32),
                ],
                &[("out", &d.out_shape, DType::F32)],
                &format!("v{}_d{}", d.vocab, d.dim),
            );
            let mut outs = self.run_nki(
                OP,
                &spec,
                &[table, ids],
                &[("out", &d.out_shape, DType::F32)],
            )?;
            Ok(outs.pop().expect("1 output"))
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
        self.require_trainium(OP, table)?;
        self.require_trainium(OP, ids)?;
        self.require_trainium(OP, dy)?;
        #[cfg(not(feature = "trainium"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "emb_bwd",
                &[
                    ("ids", ids.shape(), DType::U32),
                    ("dy", dy.shape(), DType::F32),
                ],
                &[("dtable", &d.out_shape, DType::F32)],
                &format!("v{}_d{}", d.vocab, d.dim),
            );
            let mut outs = self.run_nki(
                OP,
                &spec,
                &[ids, dy],
                &[("dtable", &d.out_shape, DType::F32)],
            )?;
            Ok(outs.pop().expect("1 output"))
        }
    }

    fn linear_forward(&self, x: &Tensor, w: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_forward";
        let d = linear_forward_dims(x, w)?;
        self.require_trainium(OP, x)?;
        self.require_trainium(OP, w)?;
        #[cfg(not(feature = "trainium"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "linear_fwd",
                &[("x", x.shape(), x.dtype()), ("w", w.shape(), w.dtype())],
                &[("y", &d.out_shape, DType::F32)],
                &format!("m{}_k{}_n{}", d.rows, d.in_features, d.out_features),
            );
            let mut outs = self.run_nki(OP, &spec, &[x, w], &[("y", &d.out_shape, DType::F32)])?;
            Ok(outs.pop().expect("1 output"))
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
        self.require_trainium(OP, x)?;
        self.require_trainium(OP, w)?;
        self.require_trainium(OP, dy)?;
        #[cfg(not(feature = "trainium"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "linear_bwd",
                &[
                    ("x", x.shape(), DType::F32),
                    ("w", w.shape(), DType::F32),
                    ("dy", dy.shape(), DType::F32),
                ],
                &[("dx", x.shape(), DType::F32), ("dw", w.shape(), DType::F32)],
                &format!("m{}_k{}_n{}", d.rows, d.in_features, d.out_features),
            );
            let mut outs = self.run_nki(
                OP,
                &spec,
                &[x, w, dy],
                &[("dx", x.shape(), DType::F32), ("dw", w.shape(), DType::F32)],
            )?;
            let dw = outs.pop().expect("2 outputs");
            let dx = outs.pop().expect("2 outputs");
            Ok((dx, dw))
        }
    }

    fn rms_norm_forward(&self, x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor, OjasError> {
        const OP: &str = "rms_norm_forward";
        let d = rms_norm_forward_dims(x, weight, eps)?;
        self.require_trainium(OP, x)?;
        self.require_trainium(OP, weight)?;
        #[cfg(not(feature = "trainium"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "rms_norm_fwd",
                &[
                    ("x", x.shape(), DType::F32),
                    ("w", weight.shape(), DType::F32),
                ],
                &[("y", x.shape(), DType::F32)],
                &format!("r{}_d{}_e{:08x}", d.rows, d.dim, eps.to_bits()),
            );
            let mut outs =
                self.run_nki(OP, &spec, &[x, weight], &[("y", x.shape(), DType::F32)])?;
            Ok(outs.pop().expect("1 output"))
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
        self.require_trainium(OP, x)?;
        self.require_trainium(OP, weight)?;
        self.require_trainium(OP, dy)?;
        #[cfg(not(feature = "trainium"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "rms_norm_bwd",
                &[
                    ("x", x.shape(), DType::F32),
                    ("w", weight.shape(), DType::F32),
                    ("dy", dy.shape(), DType::F32),
                ],
                &[
                    ("dx", x.shape(), DType::F32),
                    ("dw", weight.shape(), DType::F32),
                ],
                &format!("r{}_d{}_e{:08x}", d.rows, d.dim, eps.to_bits()),
            );
            let mut outs = self.run_nki(
                OP,
                &spec,
                &[x, weight, dy],
                &[
                    ("dx", x.shape(), DType::F32),
                    ("dw", weight.shape(), DType::F32),
                ],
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
        self.require_trainium(OP, x)?;
        self.require_trainium(OP, cos)?;
        self.require_trainium(OP, sin)?;
        #[cfg(not(feature = "trainium"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "rope_fwd",
                &[
                    ("x", x.shape(), DType::F32),
                    ("cos", cos.shape(), DType::F32),
                    ("sin", sin.shape(), DType::F32),
                ],
                &[("y", x.shape(), DType::F32)],
                &format!("r{}_d{}", d.rows, d.dim),
            );
            let mut outs =
                self.run_nki(OP, &spec, &[x, cos, sin], &[("y", x.shape(), DType::F32)])?;
            Ok(outs.pop().expect("1 output"))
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
        self.require_trainium(OP, dy)?;
        self.require_trainium(OP, cos)?;
        self.require_trainium(OP, sin)?;
        #[cfg(not(feature = "trainium"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "rope_bwd",
                &[
                    ("dy", dy.shape(), DType::F32),
                    ("cos", cos.shape(), DType::F32),
                    ("sin", sin.shape(), DType::F32),
                ],
                &[("dx", dy.shape(), DType::F32)],
                &format!("r{}_d{}", d.rows, d.dim),
            );
            let mut outs = self.run_nki(
                OP,
                &spec,
                &[dy, cos, sin],
                &[("dx", dy.shape(), DType::F32)],
            )?;
            Ok(outs.pop().expect("1 output"))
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
        self.require_trainium(OP, q)?;
        self.require_trainium(OP, k)?;
        self.require_trainium(OP, q_weight)?;
        self.require_trainium(OP, k_weight)?;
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
        self.require_trainium(OP, q)?;
        self.require_trainium(OP, k)?;
        self.require_trainium(OP, q_weight)?;
        self.require_trainium(OP, k_weight)?;
        self.require_trainium(OP, grad_q)?;
        self.require_trainium(OP, grad_k)?;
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
        self.require_trainium(OP, q)?;
        self.require_trainium(OP, k)?;
        self.require_trainium(OP, v)?;
        #[cfg(not(feature = "trainium"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let lse_shape = [d.batch, d.heads, d.seq];
            let spec = nki::kernel_spec(
                "causal_sdpa_fwd",
                &[
                    ("q", q.shape(), DType::F32),
                    ("k", k.shape(), DType::F32),
                    ("v", v.shape(), DType::F32),
                ],
                &[
                    ("out", q.shape(), DType::F32),
                    ("lse", &lse_shape, DType::F32),
                ],
                &format!("w{}", window.unwrap_or(0)),
            );
            let mut outs = self.run_nki(
                OP,
                &spec,
                &[q, k, v],
                &[
                    ("out", q.shape(), DType::F32),
                    ("lse", &lse_shape, DType::F32),
                ],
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
        self.require_trainium(OP, q)?;
        self.require_trainium(OP, k)?;
        self.require_trainium(OP, v)?;
        self.require_trainium(OP, out)?;
        self.require_trainium(OP, lse)?;
        self.require_trainium(OP, dout)?;
        #[cfg(not(feature = "trainium"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let _ = d;
            let spec = nki::kernel_spec(
                "causal_sdpa_bwd",
                &[
                    ("q", q.shape(), DType::F32),
                    ("k", k.shape(), DType::F32),
                    ("v", v.shape(), DType::F32),
                    ("out", out.shape(), DType::F32),
                    ("lse", lse.shape(), DType::F32),
                    ("dout", dout.shape(), DType::F32),
                ],
                &[
                    ("dq", q.shape(), DType::F32),
                    ("dk", k.shape(), DType::F32),
                    ("dv", v.shape(), DType::F32),
                ],
                &format!("w{}", window.unwrap_or(0)),
            );
            let mut outs = self.run_nki(
                OP,
                &spec,
                &[q, k, v, out, lse, dout],
                &[
                    ("dq", q.shape(), DType::F32),
                    ("dk", k.shape(), DType::F32),
                    ("dv", v.shape(), DType::F32),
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
        self.require_trainium(OP, q)?;
        self.require_trainium(OP, k_cache)?;
        self.require_trainium(OP, v_cache)?;
        #[cfg(not(feature = "trainium"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "cached_attn",
                &[
                    ("q", q.shape(), DType::F32),
                    ("kc", k_cache.shape(), DType::F32),
                    ("vc", v_cache.shape(), DType::F32),
                ],
                &[("out", q.shape(), DType::F32)],
                &format!("cap{}_kv{}_w{}", d.capacity, kv_len, window.unwrap_or(0)),
            );
            let mut outs = self.run_nki(
                OP,
                &spec,
                &[q, k_cache, v_cache],
                &[("out", q.shape(), DType::F32)],
            )?;
            Ok(outs.pop().expect("1 output"))
        }
    }

    fn kv_cache_write(&self, cache: &mut Tensor, src: &Tensor, at: usize) -> Result<(), OjasError> {
        const OP: &str = "kv_cache_write";
        let d = kv_cache_write_dims(cache, src, at)?;
        self.require_trainium(OP, cache)?;
        self.require_trainium(OP, src)?;
        #[cfg(not(feature = "trainium"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "kv_cache_write",
                &[
                    ("cache", cache.shape(), DType::F32),
                    ("src", src.shape(), DType::F32),
                ],
                &[("out", cache.shape(), DType::F32)],
                &format!("cap{}_at{at}", d.capacity),
            );
            let mut outs = self.run_nki(
                OP,
                &spec,
                &[cache, src],
                &[("out", cache.shape(), DType::F32)],
            )?;
            *cache = outs.pop().expect("1 output");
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
        self.require_trainium(OP, input)?;
        self.require_trainium(OP, weight)?;
        self.require_trainium(OP, bias)?;
        self.require_trainium(OP, attn_out)?;
        #[cfg(not(feature = "trainium"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let _ = d;
            let spec = nki::kernel_spec(
                "per_head_gate_fwd",
                &[
                    ("in", input.shape(), DType::F32),
                    ("w", weight.shape(), DType::F32),
                    ("b", bias.shape(), DType::F32),
                    ("attn", attn_out.shape(), DType::F32),
                ],
                &[("out", attn_out.shape(), DType::F32)],
                "",
            );
            let mut outs = self.run_nki(
                OP,
                &spec,
                &[input, weight, bias, attn_out],
                &[("out", attn_out.shape(), DType::F32)],
            )?;
            Ok(outs.pop().expect("1 output"))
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
        self.require_trainium(OP, input)?;
        self.require_trainium(OP, weight)?;
        self.require_trainium(OP, bias)?;
        self.require_trainium(OP, attn_out)?;
        self.require_trainium(OP, grad_output)?;
        #[cfg(not(feature = "trainium"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let _ = d;
            let spec = nki::kernel_spec(
                "per_head_gate_bwd",
                &[
                    ("in", input.shape(), DType::F32),
                    ("w", weight.shape(), DType::F32),
                    ("b", bias.shape(), DType::F32),
                    ("attn", attn_out.shape(), DType::F32),
                    ("dy", grad_output.shape(), DType::F32),
                ],
                &[
                    ("din", input.shape(), DType::F32),
                    ("dw", weight.shape(), DType::F32),
                    ("db", bias.shape(), DType::F32),
                    ("dattn", attn_out.shape(), DType::F32),
                ],
                "",
            );
            let mut outs = self.run_nki(
                OP,
                &spec,
                &[input, weight, bias, attn_out, grad_output],
                &[
                    ("din", input.shape(), DType::F32),
                    ("dw", weight.shape(), DType::F32),
                    ("db", bias.shape(), DType::F32),
                    ("dattn", attn_out.shape(), DType::F32),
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
        self.require_trainium(OP, value)?;
        self.require_trainium(OP, value0)?;
        self.require_trainium(OP, lambda)?;
        #[cfg(not(feature = "trainium"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "val_res_blend_fwd",
                &[
                    ("v", value.shape(), DType::F32),
                    ("v0", value0.shape(), DType::F32),
                    ("lam", lambda.shape(), DType::F32),
                ],
                &[("out", value.shape(), DType::F32)],
                "",
            );
            let mut outs = self.run_nki(
                OP,
                &spec,
                &[value, value0, lambda],
                &[("out", value.shape(), DType::F32)],
            )?;
            Ok(outs.pop().expect("1 output"))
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
        self.require_trainium(OP, value)?;
        self.require_trainium(OP, value0)?;
        self.require_trainium(OP, lambda)?;
        self.require_trainium(OP, grad_output)?;
        #[cfg(not(feature = "trainium"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "val_res_blend_bwd",
                &[
                    ("v", value.shape(), DType::F32),
                    ("v0", value0.shape(), DType::F32),
                    ("lam", lambda.shape(), DType::F32),
                    ("dy", grad_output.shape(), DType::F32),
                ],
                &[
                    ("dv", value.shape(), DType::F32),
                    ("dv0", value0.shape(), DType::F32),
                    ("dlam", lambda.shape(), DType::F32),
                ],
                "",
            );
            let mut outs = self.run_nki(
                OP,
                &spec,
                &[value, value0, lambda, grad_output],
                &[
                    ("dv", value.shape(), DType::F32),
                    ("dv0", value0.shape(), DType::F32),
                    ("dlam", lambda.shape(), DType::F32),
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
        self.require_trainium(OP, logits)?;
        self.require_trainium(OP, targets)?;
        #[cfg(not(feature = "trainium"))]
        {
            let _ = (d, ignore_index);
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "ce_mean_fwd",
                &[
                    ("logits", logits.shape(), DType::F32),
                    ("targets", targets.shape(), DType::U32),
                ],
                &[("loss", &[1], DType::F32)],
                &format!(
                    "r{}_v{}_ign{}",
                    d.rows,
                    d.vocab,
                    ignore_index.map_or(-1i64, i64::from)
                ),
            );
            let mut outs =
                self.run_nki(OP, &spec, &[logits, targets], &[("loss", &[1], DType::F32)])?;
            Ok(outs.pop().expect("1 output"))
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
        self.require_trainium(OP, logits)?;
        self.require_trainium(OP, targets)?;
        #[cfg(not(feature = "trainium"))]
        {
            let _ = (d, ignore_index);
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "ce_mean_bwd",
                &[
                    ("logits", logits.shape(), DType::F32),
                    ("targets", targets.shape(), DType::U32),
                ],
                &[("dlogits", logits.shape(), DType::F32)],
                &format!(
                    "r{}_v{}_ign{}",
                    d.rows,
                    d.vocab,
                    ignore_index.map_or(-1i64, i64::from)
                ),
            );
            let mut outs = self.run_nki(
                OP,
                &spec,
                &[logits, targets],
                &[("dlogits", logits.shape(), DType::F32)],
            )?;
            Ok(outs.pop().expect("1 output"))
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
        self.require_trainium(OP, input)?;
        self.require_trainium(OP, weight)?;
        self.require_trainium(OP, targets)?;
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
        self.require_trainium(OP, param)?;
        self.require_trainium(OP, grad)?;
        self.require_trainium(OP, buf)?;
        #[cfg(not(feature = "trainium"))]
        {
            let _ = (d, config);
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "trainium")]
        {
            let spec = nki::kernel_spec(
                "muon_ns5_step",
                &[
                    ("param", param.shape(), DType::F32),
                    ("grad", grad.shape(), DType::F32),
                    ("buf", buf.shape(), DType::F32),
                ],
                &[
                    ("param_out", param.shape(), DType::F32),
                    ("buf_out", buf.shape(), DType::F32),
                ],
                &format!(
                    "r{}_c{}_lr{}_m{}_wd{}_n{}",
                    d.rows,
                    d.cols,
                    config.lr,
                    config.momentum,
                    config.weight_decay,
                    config.nesterov
                ),
            );
            let mut outs = self.run_nki(
                OP,
                &spec,
                &[param, grad, buf],
                &[
                    ("param_out", param.shape(), DType::F32),
                    ("buf_out", buf.shape(), DType::F32),
                ],
            )?;
            *buf = outs.pop().expect("2 outputs");
            *param = outs.pop().expect("2 outputs");
            Ok(())
        }
    }
}
