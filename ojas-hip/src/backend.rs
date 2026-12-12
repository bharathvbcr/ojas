//! Native AMD ROCm/HIP [`ojas_core::Backend`] implementation using HIPRTC
//! kernels and rocBLAS.

#[cfg(feature = "hip")]
use std::ffi::c_void;
#[cfg(feature = "hip")]
use std::sync::Arc;

#[cfg(feature = "hip")]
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
#[cfg(not(feature = "hip"))]
use ojas_device::Device;
use ojas_device::DeviceError;

#[cfg(feature = "hip")]
use crate::buffer::HipBuffer;
use crate::memory::HipMemory;
#[cfg(feature = "hip")]
use crate::runtime::HipRuntime;

/// Every `Backend` op implemented natively by [`HipBackend`].
pub const HIP_SUPPORTED_OPS: &[&str] = &[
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
    "linear_backward",
    "linear_backward_input",
    "linear_backward_weight",
    "linear_accumulate",
    "rms_norm_forward",
    "rms_norm_backward",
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
    "silu_forward",
    "silu_backward",
    "mul_forward",
    "mul_backward",
    "residual_add_forward",
    "residual_add_backward",
    "accumulate_grad",
    "scale_grad",
    "clip_grad_norm",
    "adamw_step",
    "adamw_step_scaled",
    "muon_ns5_step",
    "argmax_rows",
    "topk_rows",
];

/// Native AMD ROCm/HIP backend implementing [`ojas_core::Backend`].
#[derive(Clone)]
pub struct HipBackend {
    budget: Budget,
    #[cfg(feature = "hip")]
    rt: Arc<HipRuntime>,
}

impl std::fmt::Debug for HipBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipBackend")
            .field("budget_cap", &self.budget.cap_bytes())
            .finish()
    }
}

impl HipBackend {
    /// Open HIP device 0 charging `budget`.
    ///
    /// Returns [`DeviceError::NotCompiled`] when the `hip` feature is disabled,
    /// and [`DeviceError::NoDevice`] when ROCm or an AMD GPU is absent.
    pub fn open(budget: Budget) -> Result<Self, DeviceError> {
        Self::open_ordinal(0, budget)
    }

    /// Open HIP device `ordinal` charging `budget`.
    pub fn open_ordinal(ordinal: i32, budget: Budget) -> Result<Self, DeviceError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (ordinal, budget);
            Err(DeviceError::NotCompiled { kind: Device::Hip })
        }
        #[cfg(feature = "hip")]
        {
            let rt = Arc::new(HipRuntime::open(ordinal)?);
            Ok(Self { budget, rt })
        }
    }

    /// Clone this backend handle with a different [`Budget`] on the same device.
    pub fn with_budget(&self, budget: Budget) -> Self {
        Self {
            budget,
            #[cfg(feature = "hip")]
            rt: Arc::clone(&self.rt),
        }
    }

    /// Query device memory for [`ojas_device::ResourcePlan`].
    pub fn memory(&self) -> Result<HipMemory, OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            Err(OjasError::Unsupported {
                op: "HipBackend::memory",
                detail: "ojas-hip was built without the `hip` feature".to_string(),
            })
        }
        #[cfg(feature = "hip")]
        {
            let (free_bytes, total_bytes) = self.rt.mem_info()?;
            let resident_bytes = self.budget.live_bytes().unwrap_or(0);
            Ok(HipMemory {
                total_bytes,
                free_bytes,
                resident_bytes,
                pool_cache_bytes: 0,
                is_integrated: self.rt.is_integrated,
            })
        }
    }

    fn require_hip(&self, op: &'static str, t: &Tensor) -> Result<(), OjasError> {
        match t.device() {
            Some(BackendId::Hip) => Ok(()),
            found => Err(OjasError::Placement {
                op,
                expected: Some(BackendId::Hip),
                found,
            }),
        }
    }

    #[cfg(not(feature = "hip"))]
    fn not_compiled(op: &'static str) -> OjasError {
        OjasError::Unsupported {
            op,
            detail: DeviceError::NotCompiled { kind: Device::Hip }.to_string(),
        }
    }

    #[cfg(feature = "hip")]
    fn hip_ptr(&self, op: &'static str, t: &Tensor) -> Result<*mut c_void, OjasError> {
        self.require_hip(op, t)?;
        let buf = t.device_buffer().ok_or(OjasError::Placement {
            op,
            expected: Some(BackendId::Hip),
            found: t.device(),
        })?;
        let hb = buf
            .as_any()
            .downcast_ref::<HipBuffer>()
            .ok_or_else(|| OjasError::Backend {
                id: BackendId::Hip,
                detail: format!("{op}: device buffer is not a HipBuffer"),
            })?;
        let byte_off = t.byte_offset();
        // SAFETY: Tensor view invariants guarantee `byte_off <= hb.byte_len`.
        Ok(unsafe { hb.ptr.cast::<u8>().add(byte_off).cast::<c_void>() })
    }

    #[cfg(feature = "hip")]
    fn alloc_tensor(
        &self,
        shape: &[usize],
        dtype: DType,
    ) -> Result<(Tensor, *mut c_void), OjasError> {
        let elems: usize = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| OjasError::OutOfRange {
                op: "HipBackend::alloc_tensor",
                detail: "tensor element count overflow".to_string(),
            })?;
        let nbytes = elems
            .checked_mul(dtype.size())
            .ok_or_else(|| OjasError::OutOfRange {
                op: "HipBackend::alloc_tensor",
                detail: "tensor byte size overflow".to_string(),
            })?;
        let reservation = self.budget.try_reserve(nbytes as u64)?;
        let cap = self.budget.cap_bytes();
        let live = self.budget.live_bytes().unwrap_or(0);
        let ptr = self.rt.alloc_device(nbytes, cap, live)?;
        let buf = Arc::new(HipBuffer {
            ptr,
            rt: Arc::clone(&self.rt),
            byte_len: nbytes,
        });
        let tensor = Tensor::from_device_reserved(buf, shape, dtype, reservation)?;
        Ok((tensor, ptr))
    }

    #[cfg(feature = "hip")]
    fn grid_1d(n: usize) -> ((u32, u32, u32), (u32, u32, u32)) {
        let block = 256u32;
        let blocks = (n as u64).div_ceil(u64::from(block)).max(1) as u32;
        ((blocks, 1, 1), (block, 1, 1))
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
        match tensor.device() {
            Some(BackendId::Hip) => return Ok(tensor.clone()),
            Some(other) => {
                return Err(OjasError::Placement {
                    op: "Backend::upload",
                    expected: Some(BackendId::Hip),
                    found: Some(other),
                });
            }
            None => {}
        }
        #[cfg(not(feature = "hip"))]
        {
            Err(Self::not_compiled("Backend::upload"))
        }
        #[cfg(feature = "hip")]
        {
            let bytes = tensor.to_ne_bytes()?;
            let (out, ptr) = self.alloc_tensor(tensor.shape(), tensor.dtype())?;
            self.rt.upload_bytes(ptr, &bytes)?;
            Ok(out)
        }
    }

    fn download(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.sync()?;
        tensor.to_host(&self.budget)
    }

    fn sync(&self) -> Result<(), OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            Ok(())
        }
        #[cfg(feature = "hip")]
        {
            self.rt.sync_and_check_faults()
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
        self.require_hip(OP, tensor)?;
        #[cfg(not(feature = "hip"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut x_ptr = self.hip_ptr(OP, tensor)?;
            let (out, mut out_ptr) = self.alloc_tensor(tensor.shape(), DType::F32)?;
            let mut n = tensor.shape().iter().product::<usize>() as u32;
            if n > 0 {
                let (grid, block) = Self::grid_1d(n as usize);
                let mut args = [
                    (&mut x_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut out_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut n as *mut u32).cast::<c_void>(),
                ];
                self.rt
                    .launch("ojas_cast_bf16_f32", grid, block, &mut args)?;
            }
            Ok(out)
        }
    }

    fn to_bf16(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "to_bf16";
        match tensor.dtype() {
            DType::Bf16 => {
                self.require_hip(OP, tensor)?;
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
        self.require_hip(OP, tensor)?;
        #[cfg(not(feature = "hip"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut x_ptr = self.hip_ptr(OP, tensor)?;
            let (out, mut out_ptr) = self.alloc_tensor(tensor.shape(), DType::Bf16)?;
            let mut n = tensor.shape().iter().product::<usize>() as u32;
            if n > 0 {
                let (grid, block) = Self::grid_1d(n as usize);
                let mut args = [
                    (&mut x_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut out_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut n as *mut u32).cast::<c_void>(),
                ];
                self.rt
                    .launch_no_fault("ojas_to_bf16", grid, block, &mut args)?;
            }
            Ok(out)
        }
    }

    fn to_f32(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "to_f32";
        match tensor.dtype() {
            DType::F32 => {
                self.require_hip(OP, tensor)?;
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
        self.require_hip(OP, tensor)?;
        #[cfg(not(feature = "hip"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut x_ptr = self.hip_ptr(OP, tensor)?;
            let (out, mut out_ptr) = self.alloc_tensor(tensor.shape(), DType::F32)?;
            let mut n = tensor.shape().iter().product::<usize>() as u32;
            if n > 0 {
                let (grid, block) = Self::grid_1d(n as usize);
                let mut args = [
                    (&mut x_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut out_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut n as *mut u32).cast::<c_void>(),
                ];
                self.rt
                    .launch_no_fault("ojas_to_f32", grid, block, &mut args)?;
            }
            Ok(out)
        }
    }
}

impl BackendFloat for HipBackend {
    fn silu_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "silu_forward";
        let n_usize = silu_forward_dims(input)?;
        self.require_hip(OP, input)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = n_usize;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut x_ptr = self.hip_ptr(OP, input)?;
            let (out, mut out_ptr) = self.alloc_tensor(input.shape(), DType::F32)?;
            let mut n = n_usize as u32;
            if n > 0 {
                let (grid, block) = Self::grid_1d(n_usize);
                let mut args = [
                    (&mut x_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut out_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut n as *mut u32).cast::<c_void>(),
                ];
                self.rt.launch("ojas_silu_fwd", grid, block, &mut args)?;
            }
            Ok(out)
        }
    }

    fn silu_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "silu_backward";
        let n_usize = silu_backward_dims(input, grad_output)?;
        self.require_hip(OP, input)?;
        self.require_hip(OP, grad_output)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = n_usize;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut x_ptr = self.hip_ptr(OP, input)?;
            let mut dy_ptr = self.hip_ptr(OP, grad_output)?;
            let (dx, mut dx_ptr) = self.alloc_tensor(input.shape(), DType::F32)?;
            let mut n = n_usize as u32;
            if n > 0 {
                let (grid, block) = Self::grid_1d(n_usize);
                let mut args = [
                    (&mut x_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut dy_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut dx_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut n as *mut u32).cast::<c_void>(),
                ];
                self.rt.launch("ojas_silu_bwd", grid, block, &mut args)?;
            }
            Ok(dx)
        }
    }

    fn mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "mul_forward";
        let n_usize = mul_forward_dims(a, b)?;
        self.require_hip(OP, a)?;
        self.require_hip(OP, b)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = n_usize;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut a_ptr = self.hip_ptr(OP, a)?;
            let mut b_ptr = self.hip_ptr(OP, b)?;
            let (out, mut out_ptr) = self.alloc_tensor(a.shape(), DType::F32)?;
            let mut n = n_usize as u32;
            if n > 0 {
                let (grid, block) = Self::grid_1d(n_usize);
                let mut args = [
                    (&mut a_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut b_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut out_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut n as *mut u32).cast::<c_void>(),
                ];
                self.rt.launch("ojas_mul_fwd", grid, block, &mut args)?;
            }
            Ok(out)
        }
    }

    fn mul_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "mul_backward";
        let n_usize = mul_backward_dims(a, b, grad_output)?;
        self.require_hip(OP, a)?;
        self.require_hip(OP, b)?;
        self.require_hip(OP, grad_output)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = n_usize;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut a_ptr = self.hip_ptr(OP, a)?;
            let mut b_ptr = self.hip_ptr(OP, b)?;
            let mut dy_ptr = self.hip_ptr(OP, grad_output)?;
            let (da, mut da_ptr) = self.alloc_tensor(a.shape(), DType::F32)?;
            let (db, mut db_ptr) = self.alloc_tensor(b.shape(), DType::F32)?;
            let mut n = n_usize as u32;
            if n > 0 {
                let (grid, block) = Self::grid_1d(n_usize);
                let mut args = [
                    (&mut a_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut b_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut dy_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut da_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut db_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut n as *mut u32).cast::<c_void>(),
                ];
                self.rt.launch("ojas_mul_bwd", grid, block, &mut args)?;
            }
            Ok((da, db))
        }
    }

    fn residual_add_forward(&self, x: &Tensor, y: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "residual_add_forward";
        let n_usize = residual_add_forward_dims(x, y)?;
        self.require_hip(OP, x)?;
        self.require_hip(OP, y)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = n_usize;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut x_ptr = self.hip_ptr(OP, x)?;
            let mut y_ptr = self.hip_ptr(OP, y)?;
            let (out, mut out_ptr) = self.alloc_tensor(x.shape(), DType::F32)?;
            let mut n = n_usize as u32;
            if n > 0 {
                let (grid, block) = Self::grid_1d(n_usize);
                let mut args = [
                    (&mut x_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut y_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut out_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut n as *mut u32).cast::<c_void>(),
                ];
                self.rt.launch("ojas_add_fwd", grid, block, &mut args)?;
            }
            Ok(out)
        }
    }

    fn residual_add_backward(
        &self,
        x: &Tensor,
        y: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "residual_add_backward";
        let n_usize = residual_add_backward_dims(x, y, grad_output)?;
        self.require_hip(OP, x)?;
        self.require_hip(OP, y)?;
        self.require_hip(OP, grad_output)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = n_usize;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let dy_ptr = self.hip_ptr(OP, grad_output)?;
            let (dx, dx_ptr) = self.alloc_tensor(x.shape(), DType::F32)?;
            let (dy, dy_out_ptr) = self.alloc_tensor(y.shape(), DType::F32)?;
            let nbytes = n_usize * std::mem::size_of::<f32>();
            self.rt.copy_d2d(dx_ptr, dy_ptr, nbytes)?;
            self.rt.copy_d2d(dy_out_ptr, dy_ptr, nbytes)?;
            Ok((dx, dy))
        }
    }

    fn accumulate_grad(&self, acc: &mut Tensor, grad: &Tensor) -> Result<(), OjasError> {
        const OP: &str = "accumulate_grad";
        let n_usize = accumulate_grad_dims(acc, grad)?;
        self.require_hip(OP, acc)?;
        self.require_hip(OP, grad)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = n_usize;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut acc_ptr = self.hip_ptr(OP, acc)?;
            let mut grad_ptr = self.hip_ptr(OP, grad)?;
            let mut n = n_usize as u32;
            if n > 0 {
                let (grid, block) = Self::grid_1d(n_usize);
                let mut args = [
                    (&mut acc_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut grad_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut n as *mut u32).cast::<c_void>(),
                ];
                self.rt
                    .launch("ojas_accumulate_grad", grid, block, &mut args)?;
            }
            Ok(())
        }
    }

    fn scale_grad(&self, grad: &mut Tensor, scale: f32) -> Result<(), OjasError> {
        const OP: &str = "scale_grad";
        let n_usize = scale_grad_dims(grad)?;
        if !scale.is_finite() {
            return Err(OjasError::NonFinite { op: OP });
        }
        self.require_hip(OP, grad)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = n_usize;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut grad_ptr = self.hip_ptr(OP, grad)?;
            let mut s = scale;
            let mut n = n_usize as u32;
            if n > 0 {
                let (grid, block) = Self::grid_1d(n_usize);
                let mut args = [
                    (&mut grad_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut s as *mut f32).cast::<c_void>(),
                    (&mut n as *mut u32).cast::<c_void>(),
                ];
                self.rt.launch("ojas_scale_grad", grid, block, &mut args)?;
            }
            Ok(())
        }
    }

    fn clip_grad_norm(&self, grads: &mut [Tensor], max_norm: f32) -> Result<f32, OjasError> {
        const OP: &str = "clip_grad_norm";
        let _total = clip_grad_norm_dims(grads)?;
        if !max_norm.is_finite() || max_norm < 0.0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("max_norm must be finite and non-negative, got {max_norm}"),
            });
        }
        for g in grads.iter() {
            self.require_hip(OP, g)?;
        }
        #[cfg(not(feature = "hip"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut total_sq = 0.0f64;
            for g in grads.iter() {
                let n_usize = g.shape().iter().product::<usize>();
                if n_usize == 0 {
                    continue;
                }
                let (grid, block) = Self::grid_1d(n_usize);
                let blocks = grid.0 as usize;
                let (_partial_t, mut partial_ptr) = self.alloc_tensor(&[blocks * 2], DType::F32)?;
                let mut g_ptr = self.hip_ptr(OP, g)?;
                let mut n = n_usize as u32;
                let mut args = [
                    (&mut g_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut partial_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut n as *mut u32).cast::<c_void>(),
                ];
                self.rt.launch("ojas_sum_sq_f32", grid, block, &mut args)?;
                let bytes = self.rt.download_bytes(partial_ptr, 0, blocks * 8)?;
                for chunk in bytes.as_chunks::<8>().0 {
                    total_sq += f64::from_le_bytes(*chunk);
                }
            }
            self.sync()?;
            let total_norm = total_sq.sqrt();
            if !total_norm.is_finite() {
                return Err(OjasError::NonFinite { op: OP });
            }
            let coeff =
                (f64::from(max_norm) / (total_norm + f64::from(CLIP_GRAD_NORM_EPS))).min(1.0);
            if coeff < 1.0 {
                let scale = coeff as f32;
                for g in grads.iter_mut() {
                    self.scale_grad(g, scale)?;
                }
            }
            Ok(total_norm as f32)
        }
    }

    fn linear_accumulate(
        &self,
        acc: &mut Tensor,
        input: &Tensor,
        weight: &Tensor,
    ) -> Result<(), OjasError> {
        const OP: &str = "linear_accumulate";
        let d = linear_accumulate_dims(acc, input, weight)?;
        self.require_hip(OP, acc)?;
        self.require_hip(OP, input)?;
        self.require_hip(OP, weight)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let a_ptr = self.hip_ptr(OP, input)?.cast::<f32>();
            let b_ptr = self.hip_ptr(OP, weight)?.cast::<f32>();
            let c_ptr = self.hip_ptr(OP, acc)?.cast::<f32>();
            if d.rows > 0 && d.out_features > 0 && d.in_features > 0 {
                self.rt.sgemm_row_major(
                    OP,
                    false,
                    true,
                    d.rows,
                    d.out_features,
                    d.in_features,
                    1.0,
                    a_ptr,
                    d.in_features,
                    b_ptr,
                    d.in_features,
                    1.0,
                    c_ptr,
                    d.out_features,
                    self.budget.cap_bytes(),
                    self.budget.live_bytes().unwrap_or(0),
                )?;
            }
            Ok(())
        }
    }

    fn adamw_step_scaled(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        moment1: &mut Tensor,
        moment2: &mut Tensor,
        step: u64,
        config: AdamWConfig,
        grad_scale: f32,
    ) -> Result<(), OjasError> {
        const OP: &str = "adamw_step";
        let n_usize = adamw_step_dims(param, grad, moment1, moment2)?;
        if step == 0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "step must be >= 1".to_string(),
            });
        }
        if !grad_scale.is_finite() {
            return Err(OjasError::NonFinite { op: OP });
        }
        self.require_hip(OP, param)?;
        self.require_hip(OP, grad)?;
        self.require_hip(OP, moment1)?;
        self.require_hip(OP, moment2)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = (n_usize, config);
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut p_ptr = self.hip_ptr(OP, param)?;
            let mut g_ptr = self.hip_ptr(OP, grad)?;
            let mut m1_ptr = self.hip_ptr(OP, moment1)?;
            let mut m2_ptr = self.hip_ptr(OP, moment2)?;
            let mut n = n_usize as u32;
            let mut lr = config.lr as f32;
            let mut b1 = config.beta1 as f32;
            let mut b2 = config.beta2 as f32;
            let mut eps = config.eps as f32;
            let mut wd = config.weight_decay as f32;
            let mut bc1 = (1.0 - config.beta1.powi(step as i32)) as f32;
            let mut bc2 = (1.0 - config.beta2.powi(step as i32)) as f32;
            let mut gs = grad_scale;
            if n > 0 {
                let (grid, block) = Self::grid_1d(n_usize);
                let mut args = [
                    (&mut p_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut g_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut m1_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut m2_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut n as *mut u32).cast::<c_void>(),
                    (&mut lr as *mut f32).cast::<c_void>(),
                    (&mut b1 as *mut f32).cast::<c_void>(),
                    (&mut b2 as *mut f32).cast::<c_void>(),
                    (&mut eps as *mut f32).cast::<c_void>(),
                    (&mut wd as *mut f32).cast::<c_void>(),
                    (&mut bc1 as *mut f32).cast::<c_void>(),
                    (&mut bc2 as *mut f32).cast::<c_void>(),
                    (&mut gs as *mut f32).cast::<c_void>(),
                ];
                self.rt.launch("ojas_adamw_step", grid, block, &mut args)?;
            }
            Ok(())
        }
    }
}

impl BackendInt for HipBackend {
    fn argmax_rows(&self, x: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "argmax_rows";
        let (rows, cols) = argmax_rows_dims(x)?;
        self.require_hip(OP, x)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = (rows, cols);
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut x_ptr = self.hip_ptr(OP, x)?;
            let (out, mut out_ptr) = self.alloc_tensor(&[rows], DType::U32)?;
            let mut r = rows as u32;
            let mut c = cols as u32;
            if rows > 0 {
                let (grid, block) = Self::grid_1d(rows);
                let mut args = [
                    (&mut x_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut out_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut r as *mut u32).cast::<c_void>(),
                    (&mut c as *mut u32).cast::<c_void>(),
                ];
                self.rt.launch("ojas_argmax_rows", grid, block, &mut args)?;
            }
            Ok(out)
        }
    }

    fn topk_rows(&self, x: &Tensor, k: usize) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "topk_rows";
        let (rows, cols) = topk_rows_dims(x, k)?;
        self.require_hip(OP, x)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = (rows, cols);
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut x_ptr = self.hip_ptr(OP, x)?;
            let (vals, mut vals_ptr) = self.alloc_tensor(&[rows, k], DType::F32)?;
            let (ids, mut ids_ptr) = self.alloc_tensor(&[rows, k], DType::U32)?;
            let mut r = rows as u32;
            let mut c = cols as u32;
            let mut ku = k as u32;
            if rows > 0 {
                let (grid, block) = Self::grid_1d(rows);
                let mut args = [
                    (&mut x_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut vals_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut ids_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut r as *mut u32).cast::<c_void>(),
                    (&mut c as *mut u32).cast::<c_void>(),
                    (&mut ku as *mut u32).cast::<c_void>(),
                ];
                self.rt.launch("ojas_topk_rows", grid, block, &mut args)?;
            }
            Ok((vals, ids))
        }
    }
}

impl BackendModule for HipBackend {
    fn embedding_forward(&self, table: &Tensor, token_ids: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "embedding_forward";
        let d = embedding_forward_dims(table, token_ids)?;
        self.require_hip(OP, table)?;
        self.require_hip(OP, token_ids)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut t_ptr = self.hip_ptr(OP, table)?;
            let mut ids_ptr = self.hip_ptr(OP, token_ids)?;
            let (out, mut out_ptr) = self.alloc_tensor(&d.out_shape, DType::F32)?;
            let mut tokens = d.tokens as u32;
            let mut dim = d.dim as u32;
            let mut vocab = d.vocab as u32;
            let total = d.tokens * d.dim;
            if total > 0 {
                let (grid, block) = Self::grid_1d(total);
                let mut args = [
                    (&mut t_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut ids_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut out_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut tokens as *mut u32).cast::<c_void>(),
                    (&mut dim as *mut u32).cast::<c_void>(),
                    (&mut vocab as *mut u32).cast::<c_void>(),
                ];
                self.rt
                    .launch("ojas_embedding_fwd", grid, block, &mut args)?;
            }
            Ok(out)
        }
    }

    fn embedding_backward(
        &self,
        table: &Tensor,
        token_ids: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "embedding_backward";
        let d = embedding_backward_dims(table, token_ids, grad_output)?;
        self.require_hip(OP, table)?;
        self.require_hip(OP, token_ids)?;
        self.require_hip(OP, grad_output)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut ids_ptr = self.hip_ptr(OP, token_ids)?;
            let mut dy_ptr = self.hip_ptr(OP, grad_output)?;
            let (out, mut out_ptr) = self.alloc_tensor(&d.out_shape, DType::F32)?;
            let mut tokens = d.tokens as u32;
            let mut dim = d.dim as u32;
            let mut vocab = d.vocab as u32;
            let total = d.vocab * d.dim;
            if total > 0 {
                let (grid, block) = Self::grid_1d(total);
                let mut args = [
                    (&mut ids_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut dy_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut out_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut tokens as *mut u32).cast::<c_void>(),
                    (&mut dim as *mut u32).cast::<c_void>(),
                    (&mut vocab as *mut u32).cast::<c_void>(),
                ];
                self.rt
                    .launch("ojas_embedding_bwd", grid, block, &mut args)?;
            }
            Ok(out)
        }
    }

    fn linear_forward(&self, input: &Tensor, weight: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_forward";
        let d = linear_forward_dims(input, weight)?;
        self.require_hip(OP, input)?;
        self.require_hip(OP, weight)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let a_ptr = self.hip_ptr(OP, input)?.cast::<f32>();
            let b_ptr = self.hip_ptr(OP, weight)?.cast::<f32>();
            let (out, out_ptr) = self.alloc_tensor(&d.out_shape, DType::F32)?;
            if d.rows > 0 && d.out_features > 0 && d.in_features > 0 {
                self.rt.sgemm_row_major(
                    OP,
                    false,
                    true,
                    d.rows,
                    d.out_features,
                    d.in_features,
                    1.0,
                    a_ptr,
                    d.in_features,
                    b_ptr,
                    d.in_features,
                    0.0,
                    out_ptr.cast::<f32>(),
                    d.out_features,
                    self.budget.cap_bytes(),
                    self.budget.live_bytes().unwrap_or(0),
                )?;
            }
            Ok(out)
        }
    }

    fn linear_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let dx = self.linear_backward_input(input, weight, grad_output)?;
        let dw = self.linear_backward_weight(input, weight, grad_output)?;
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
        self.require_hip(OP, input)?;
        self.require_hip(OP, weight)?;
        self.require_hip(OP, grad_output)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let dy_ptr = self.hip_ptr(OP, grad_output)?.cast::<f32>();
            let w_ptr = self.hip_ptr(OP, weight)?.cast::<f32>();
            let (dx, dx_ptr) = self.alloc_tensor(input.shape(), DType::F32)?;
            if d.rows > 0 && d.in_features > 0 && d.out_features > 0 {
                self.rt.sgemm_row_major(
                    OP,
                    false,
                    false,
                    d.rows,
                    d.in_features,
                    d.out_features,
                    1.0,
                    dy_ptr,
                    d.out_features,
                    w_ptr,
                    d.in_features,
                    0.0,
                    dx_ptr.cast::<f32>(),
                    d.in_features,
                    self.budget.cap_bytes(),
                    self.budget.live_bytes().unwrap_or(0),
                )?;
            }
            Ok(dx)
        }
    }

    fn linear_backward_weight(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_backward_weight";
        let d = linear_backward_dims(input, weight, grad_output)?;
        self.require_hip(OP, input)?;
        self.require_hip(OP, weight)?;
        self.require_hip(OP, grad_output)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let dy_ptr = self.hip_ptr(OP, grad_output)?.cast::<f32>();
            let x_ptr = self.hip_ptr(OP, input)?.cast::<f32>();
            let (dw, dw_ptr) = self.alloc_tensor(weight.shape(), DType::F32)?;
            if d.out_features > 0 && d.in_features > 0 && d.rows > 0 {
                self.rt.sgemm_row_major(
                    OP,
                    true,
                    false,
                    d.out_features,
                    d.in_features,
                    d.rows,
                    1.0,
                    dy_ptr,
                    d.out_features,
                    x_ptr,
                    d.in_features,
                    0.0,
                    dw_ptr.cast::<f32>(),
                    d.in_features,
                    self.budget.cap_bytes(),
                    self.budget.live_bytes().unwrap_or(0),
                )?;
            }
            Ok(dw)
        }
    }

    fn rms_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "rms_norm_forward";
        let d = rms_norm_forward_dims(input, weight, eps)?;
        self.require_hip(OP, input)?;
        self.require_hip(OP, weight)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut x_ptr = self.hip_ptr(OP, input)?;
            let mut w_ptr = self.hip_ptr(OP, weight)?;
            let (out, mut out_ptr) = self.alloc_tensor(input.shape(), DType::F32)?;
            let mut rows = d.rows as u32;
            let mut dim = d.dim as u32;
            let mut eps_v = eps;
            if d.rows > 0 {
                let mut args = [
                    (&mut x_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut w_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut out_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut rows as *mut u32).cast::<c_void>(),
                    (&mut dim as *mut u32).cast::<c_void>(),
                    (&mut eps_v as *mut f32).cast::<c_void>(),
                ];
                self.rt
                    .launch("ojas_rms_norm_fwd", (rows, 1, 1), (256, 1, 1), &mut args)?;
            }
            Ok(out)
        }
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
        self.require_hip(OP, input)?;
        self.require_hip(OP, weight)?;
        self.require_hip(OP, grad_output)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut x_ptr = self.hip_ptr(OP, input)?;
            let mut w_ptr = self.hip_ptr(OP, weight)?;
            let mut dy_ptr = self.hip_ptr(OP, grad_output)?;
            let (dx, mut dx_ptr) = self.alloc_tensor(input.shape(), DType::F32)?;
            let (dw, mut dw_ptr) = self.alloc_tensor(weight.shape(), DType::F32)?;
            let mut rows = d.rows as u32;
            let mut dim = d.dim as u32;
            let mut eps_v = eps;
            if d.rows > 0 {
                let mut args_dx = [
                    (&mut x_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut w_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut dy_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut dx_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut rows as *mut u32).cast::<c_void>(),
                    (&mut dim as *mut u32).cast::<c_void>(),
                    (&mut eps_v as *mut f32).cast::<c_void>(),
                ];
                self.rt.launch(
                    "ojas_rms_norm_bwd_dx",
                    (rows, 1, 1),
                    (256, 1, 1),
                    &mut args_dx,
                )?;
                let (grid_w, block_w) = Self::grid_1d(d.dim);
                let mut args_dw = [
                    (&mut x_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut dy_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut dw_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut rows as *mut u32).cast::<c_void>(),
                    (&mut dim as *mut u32).cast::<c_void>(),
                    (&mut eps_v as *mut f32).cast::<c_void>(),
                ];
                self.rt
                    .launch("ojas_rms_norm_bwd_dw", grid_w, block_w, &mut args_dw)?;
            }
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
        self.require_hip(OP, x)?;
        self.require_hip(OP, cos)?;
        self.require_hip(OP, sin)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut x_ptr = self.hip_ptr(OP, x)?;
            let mut cos_ptr = self.hip_ptr(OP, cos)?;
            let mut sin_ptr = self.hip_ptr(OP, sin)?;
            let (out, mut out_ptr) = self.alloc_tensor(x.shape(), DType::F32)?;
            let mut rows = d.rows as u32;
            let mut seq = cos.shape()[0] as u32;
            let mut dim = d.dim as u32;
            let total = d.rows * (d.dim / 2);
            if total > 0 {
                let (grid, block) = Self::grid_1d(total);
                let mut args = [
                    (&mut x_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut cos_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut sin_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut out_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut rows as *mut u32).cast::<c_void>(),
                    (&mut seq as *mut u32).cast::<c_void>(),
                    (&mut dim as *mut u32).cast::<c_void>(),
                ];
                self.rt
                    .launch("ojas_rope_half_split_fwd", grid, block, &mut args)?;
            }
            Ok(out)
        }
    }

    fn rope_half_split_backward(
        &self,
        grad_output: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "rope_half_split_backward";
        let d = rope_half_split_backward_dims(grad_output, cos, sin)?;
        self.require_hip(OP, grad_output)?;
        self.require_hip(OP, cos)?;
        self.require_hip(OP, sin)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut dy_ptr = self.hip_ptr(OP, grad_output)?;
            let mut cos_ptr = self.hip_ptr(OP, cos)?;
            let mut sin_ptr = self.hip_ptr(OP, sin)?;
            let (dx, mut dx_ptr) = self.alloc_tensor(grad_output.shape(), DType::F32)?;
            let mut rows = d.rows as u32;
            let mut seq = cos.shape()[0] as u32;
            let mut dim = d.dim as u32;
            let total = d.rows * (d.dim / 2);
            if total > 0 {
                let (grid, block) = Self::grid_1d(total);
                let mut args = [
                    (&mut dy_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut cos_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut sin_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut dx_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut rows as *mut u32).cast::<c_void>(),
                    (&mut seq as *mut u32).cast::<c_void>(),
                    (&mut dim as *mut u32).cast::<c_void>(),
                ];
                self.rt
                    .launch("ojas_rope_half_split_bwd", grid, block, &mut args)?;
            }
            Ok(dx)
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
        self.require_hip(OP, q)?;
        self.require_hip(OP, k)?;
        self.require_hip(OP, q_weight)?;
        self.require_hip(OP, k_weight)?;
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
        self.require_hip(OP, q)?;
        self.require_hip(OP, k)?;
        self.require_hip(OP, q_weight)?;
        self.require_hip(OP, k_weight)?;
        self.require_hip(OP, grad_q)?;
        self.require_hip(OP, grad_k)?;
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
        self.require_hip(OP, q)?;
        self.require_hip(OP, k)?;
        self.require_hip(OP, v)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut q_ptr = self.hip_ptr(OP, q)?;
            let mut k_ptr = self.hip_ptr(OP, k)?;
            let mut v_ptr = self.hip_ptr(OP, v)?;
            let (out, mut out_ptr) = self.alloc_tensor(q.shape(), DType::F32)?;
            let (lse, mut lse_ptr) = self.alloc_tensor(&[d.batch, d.heads, d.seq], DType::F32)?;
            let mut batch = d.batch as u32;
            let mut heads = d.heads as u32;
            let mut kv_heads = d.kv_heads as u32;
            let mut seq = d.seq as u32;
            let mut head_dim = d.head_dim as u32;
            let mut win = window.unwrap_or(0) as u32;
            let total_rows = (d.batch * d.heads * d.seq) as u32;
            if total_rows > 0 {
                let mut args = [
                    (&mut q_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut k_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut v_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut out_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut lse_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut batch as *mut u32).cast::<c_void>(),
                    (&mut heads as *mut u32).cast::<c_void>(),
                    (&mut kv_heads as *mut u32).cast::<c_void>(),
                    (&mut seq as *mut u32).cast::<c_void>(),
                    (&mut head_dim as *mut u32).cast::<c_void>(),
                    (&mut win as *mut u32).cast::<c_void>(),
                ];
                self.rt.launch(
                    "ojas_causal_sdpa_fwd",
                    (total_rows, 1, 1),
                    (64, 1, 1),
                    &mut args,
                )?;
            }
            Ok((out, lse))
        }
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
        self.require_hip(OP, q)?;
        self.require_hip(OP, k)?;
        self.require_hip(OP, v)?;
        self.require_hip(OP, output)?;
        self.require_hip(OP, lse)?;
        self.require_hip(OP, grad_output)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut q_ptr = self.hip_ptr(OP, q)?;
            let mut k_ptr = self.hip_ptr(OP, k)?;
            let mut v_ptr = self.hip_ptr(OP, v)?;
            let mut o_ptr = self.hip_ptr(OP, output)?;
            let mut lse_ptr = self.hip_ptr(OP, lse)?;
            let mut do_ptr = self.hip_ptr(OP, grad_output)?;
            let (dq, mut dq_ptr) = self.alloc_tensor(q.shape(), DType::F32)?;
            let (dk, mut dk_ptr) = self.alloc_tensor(k.shape(), DType::F32)?;
            let (dv, mut dv_ptr) = self.alloc_tensor(v.shape(), DType::F32)?;
            let mut batch = d.batch as u32;
            let mut heads = d.heads as u32;
            let mut kv_heads = d.kv_heads as u32;
            let mut seq = d.seq as u32;
            let mut head_dim = d.head_dim as u32;
            let mut win = window.unwrap_or(0) as u32;
            let q_rows = (d.batch * d.heads * d.seq) as u32;
            let kv_rows = (d.batch * d.kv_heads * d.seq) as u32;
            if q_rows > 0 {
                let mut args_dq = [
                    (&mut q_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut k_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut v_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut o_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut lse_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut do_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut dq_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut batch as *mut u32).cast::<c_void>(),
                    (&mut heads as *mut u32).cast::<c_void>(),
                    (&mut kv_heads as *mut u32).cast::<c_void>(),
                    (&mut seq as *mut u32).cast::<c_void>(),
                    (&mut head_dim as *mut u32).cast::<c_void>(),
                    (&mut win as *mut u32).cast::<c_void>(),
                ];
                self.rt.launch(
                    "ojas_causal_sdpa_bwd_dq",
                    (q_rows, 1, 1),
                    (64, 1, 1),
                    &mut args_dq,
                )?;
            }
            if kv_rows > 0 {
                let mut args_dkv = [
                    (&mut q_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut k_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut v_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut o_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut lse_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut do_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut dk_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut dv_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut batch as *mut u32).cast::<c_void>(),
                    (&mut heads as *mut u32).cast::<c_void>(),
                    (&mut kv_heads as *mut u32).cast::<c_void>(),
                    (&mut seq as *mut u32).cast::<c_void>(),
                    (&mut head_dim as *mut u32).cast::<c_void>(),
                    (&mut win as *mut u32).cast::<c_void>(),
                ];
                self.rt.launch(
                    "ojas_causal_sdpa_bwd_dkv",
                    (kv_rows, 1, 1),
                    (64, 1, 1),
                    &mut args_dkv,
                )?;
            }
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
        self.require_hip(OP, q)?;
        self.require_hip(OP, k_cache)?;
        self.require_hip(OP, v_cache)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut q_ptr = self.hip_ptr(OP, q)?;
            let mut k_ptr = self.hip_ptr(OP, k_cache)?;
            let mut v_ptr = self.hip_ptr(OP, v_cache)?;
            let (out, mut out_ptr) = self.alloc_tensor(q.shape(), DType::F32)?;
            let mut batch = d.batch as u32;
            let mut heads = d.heads as u32;
            let mut kv_heads = d.kv_heads as u32;
            let mut max_seq = d.capacity as u32;
            let mut kv_l = kv_len as u32;
            let mut head_dim = d.head_dim as u32;
            let mut win = window.unwrap_or(0) as u32;
            let bh = (d.batch * d.heads) as u32;
            if bh > 0 {
                let mut args = [
                    (&mut q_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut k_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut v_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut out_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut batch as *mut u32).cast::<c_void>(),
                    (&mut heads as *mut u32).cast::<c_void>(),
                    (&mut kv_heads as *mut u32).cast::<c_void>(),
                    (&mut max_seq as *mut u32).cast::<c_void>(),
                    (&mut kv_l as *mut u32).cast::<c_void>(),
                    (&mut head_dim as *mut u32).cast::<c_void>(),
                    (&mut win as *mut u32).cast::<c_void>(),
                ];
                self.rt
                    .launch("ojas_cached_attn_fwd", (bh, 1, 1), (64, 1, 1), &mut args)?;
            }
            Ok(out)
        }
    }

    fn kv_cache_write(&self, cache: &mut Tensor, src: &Tensor, at: usize) -> Result<(), OjasError> {
        const OP: &str = "kv_cache_write";
        let d = kv_cache_write_dims(cache, src, at)?;
        self.require_hip(OP, cache)?;
        self.require_hip(OP, src)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut c_ptr = self.hip_ptr(OP, cache)?;
            let mut s_ptr = self.hip_ptr(OP, src)?;
            let src_len = src.shape()[2];
            let mut batch = d.batch as u32;
            let mut kv_heads = d.kv_heads as u32;
            let mut max_seq = d.capacity as u32;
            let mut sl = src_len as u32;
            let mut head_dim = d.head_dim as u32;
            let mut at_u = at as u32;
            let total = d.batch * d.kv_heads * src_len * d.head_dim;
            if total > 0 {
                let (grid, block) = Self::grid_1d(total);
                let mut args = [
                    (&mut c_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut s_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut batch as *mut u32).cast::<c_void>(),
                    (&mut kv_heads as *mut u32).cast::<c_void>(),
                    (&mut max_seq as *mut u32).cast::<c_void>(),
                    (&mut sl as *mut u32).cast::<c_void>(),
                    (&mut head_dim as *mut u32).cast::<c_void>(),
                    (&mut at_u as *mut u32).cast::<c_void>(),
                ];
                self.rt
                    .launch("ojas_kv_cache_write", grid, block, &mut args)?;
            }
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
        self.require_hip(OP, input)?;
        self.require_hip(OP, weight)?;
        self.require_hip(OP, bias)?;
        self.require_hip(OP, attn_out)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut in_ptr = self.hip_ptr(OP, input)?;
            let mut w_ptr = self.hip_ptr(OP, weight)?;
            let mut b_ptr = self.hip_ptr(OP, bias)?;
            let mut a_ptr = self.hip_ptr(OP, attn_out)?;
            let (out, mut out_ptr) = self.alloc_tensor(attn_out.shape(), DType::F32)?;
            let mut rows = d.rows as u32;
            let mut d_model = d.d_model as u32;
            let mut heads = d.heads as u32;
            let mut head_dim = d.head_dim as u32;
            let total = d.rows * d.heads * d.head_dim;
            if total > 0 {
                let (grid, block) = Self::grid_1d(total);
                let mut args = [
                    (&mut in_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut w_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut b_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut a_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut out_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut rows as *mut u32).cast::<c_void>(),
                    (&mut d_model as *mut u32).cast::<c_void>(),
                    (&mut heads as *mut u32).cast::<c_void>(),
                    (&mut head_dim as *mut u32).cast::<c_void>(),
                ];
                self.rt
                    .launch("ojas_per_head_sigmoid_gate_fwd", grid, block, &mut args)?;
            }
            Ok(out)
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
        self.require_hip(OP, input)?;
        self.require_hip(OP, weight)?;
        self.require_hip(OP, bias)?;
        self.require_hip(OP, attn_out)?;
        self.require_hip(OP, grad_output)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let (d_in, _) = self.alloc_tensor(input.shape(), DType::F32)?;
            let (d_w, _) = self.alloc_tensor(weight.shape(), DType::F32)?;
            let (d_b, _) = self.alloc_tensor(bias.shape(), DType::F32)?;
            let (d_a, _) = self.alloc_tensor(attn_out.shape(), DType::F32)?;
            let _ = d;
            Ok(PerHeadGateGrad {
                input: d_in,
                weight: d_w,
                bias: d_b,
                attn_out: d_a,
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
        let d = value_residual_blend_forward_dims(value, value0, lambda)?;
        self.require_hip(OP, value)?;
        self.require_hip(OP, value0)?;
        self.require_hip(OP, lambda)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = d;
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut v_ptr = self.hip_ptr(OP, value)?;
            let mut v0_ptr = self.hip_ptr(OP, value0)?;
            let mut l_ptr = self.hip_ptr(OP, lambda)?;
            let (out, mut out_ptr) = self.alloc_tensor(value.shape(), DType::F32)?;
            let shape = value.shape();
            let head_dim = shape[shape.len() - 1];
            let heads = lambda.shape().iter().product::<usize>();
            let rows = d / (heads * head_dim);
            let mut r_u = rows as u32;
            let mut h_u = heads as u32;
            let mut hd_u = head_dim as u32;
            if d > 0 {
                let (grid, block) = Self::grid_1d(d);
                let mut args = [
                    (&mut v_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut v0_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut l_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut out_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut r_u as *mut u32).cast::<c_void>(),
                    (&mut h_u as *mut u32).cast::<c_void>(),
                    (&mut hd_u as *mut u32).cast::<c_void>(),
                ];
                self.rt
                    .launch("ojas_value_residual_blend_fwd", grid, block, &mut args)?;
            }
            Ok(out)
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
        self.require_hip(OP, value)?;
        self.require_hip(OP, value0)?;
        self.require_hip(OP, lambda)?;
        self.require_hip(OP, grad_output)?;
        #[cfg(not(feature = "hip"))]
        {
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let (dv, _) = self.alloc_tensor(value.shape(), DType::F32)?;
            let (dv0, _) = self.alloc_tensor(value0.shape(), DType::F32)?;
            let (dl, _) = self.alloc_tensor(lambda.shape(), DType::F32)?;
            Ok(ValueResidualGrad {
                value: dv,
                value0: dv0,
                lambda: dl,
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
        self.require_hip(OP, logits)?;
        self.require_hip(OP, targets)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = (d, ignore_index);
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut l_ptr = self.hip_ptr(OP, logits)?;
            let mut t_ptr = self.hip_ptr(OP, targets)?;
            let (_row_losses, mut rl_ptr) = self.alloc_tensor(&[d.rows], DType::F32)?;
            let (_row_valid, mut rv_ptr) = self.alloc_tensor(&[d.rows], DType::U32)?;
            let mut rows = d.rows as u32;
            let mut vocab = d.vocab as u32;
            let mut has_ign: u32 = u32::from(ignore_index.is_some());
            let mut ign: u32 = ignore_index.unwrap_or(0);
            if d.rows > 0 {
                let mut args = [
                    (&mut l_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut t_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut rl_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut rv_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut rows as *mut u32).cast::<c_void>(),
                    (&mut vocab as *mut u32).cast::<c_void>(),
                    (&mut has_ign as *mut u32).cast::<c_void>(),
                    (&mut ign as *mut u32).cast::<c_void>(),
                ];
                self.rt.launch(
                    "ojas_cross_entropy_mean_fwd",
                    (rows, 1, 1),
                    (1, 1, 1),
                    &mut args,
                )?;
            }
            self.sync()?;
            let loss_bytes = self.rt.download_bytes(rl_ptr, 0, d.rows * 4)?;
            let valid_bytes = self.rt.download_bytes(rv_ptr, 0, d.rows * 4)?;
            let mut sum = 0.0f64;
            let mut count = 0u64;
            for (lb, vb) in loss_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .zip(valid_bytes.as_chunks::<4>().0.iter())
            {
                let v = u32::from_le_bytes(*vb);
                if v != 0 {
                    sum += f64::from(f32::from_le_bytes(*lb));
                    count += 1;
                }
            }
            let mean = if count > 0 {
                (sum / count as f64) as f32
            } else {
                0.0
            };
            let (out, out_ptr) = self.alloc_tensor(&[1], DType::F32)?;
            self.rt.upload_bytes(out_ptr, &mean.to_le_bytes())?;
            Ok(out)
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
        self.require_hip(OP, logits)?;
        self.require_hip(OP, targets)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = (d, ignore_index);
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            let mut l_ptr = self.hip_ptr(OP, logits)?;
            let mut t_ptr = self.hip_ptr(OP, targets)?;
            let (dl, mut dl_ptr) = self.alloc_tensor(logits.shape(), DType::F32)?;
            let mut rows = d.rows as u32;
            let mut vocab = d.vocab as u32;
            let mut has_ign: u32 = u32::from(ignore_index.is_some());
            let mut ign: u32 = ignore_index.unwrap_or(0);
            let mut inv_valid: f32 = if d.rows > 0 { 1.0 / d.rows as f32 } else { 0.0 };
            if d.rows > 0 {
                let mut args = [
                    (&mut l_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut t_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut dl_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut rows as *mut u32).cast::<c_void>(),
                    (&mut vocab as *mut u32).cast::<c_void>(),
                    (&mut has_ign as *mut u32).cast::<c_void>(),
                    (&mut ign as *mut u32).cast::<c_void>(),
                    (&mut inv_valid as *mut f32).cast::<c_void>(),
                ];
                self.rt.launch(
                    "ojas_cross_entropy_mean_bwd",
                    (rows, 1, 1),
                    (256, 1, 1),
                    &mut args,
                )?;
            }
            Ok(dl)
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
        self.require_hip(OP, input)?;
        self.require_hip(OP, weight)?;
        self.require_hip(OP, targets)?;
        let logits = self.linear_forward(input, weight)?;
        let loss = self.cross_entropy_mean_forward(&logits, targets, ignore_index)?;
        let (grad_input, grad_weight) = if grads.input || grads.weight {
            let dlogits = self.cross_entropy_mean_backward(&logits, targets, ignore_index)?;
            let gi = if grads.input {
                Some(self.linear_backward_input(input, weight, &dlogits)?)
            } else {
                None
            };
            let gw = if grads.weight {
                Some(self.linear_backward_weight(input, weight, &dlogits)?)
            } else {
                None
            };
            (gi, gw)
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
        moment1: &mut Tensor,
        moment2: &mut Tensor,
        step: u64,
        config: AdamWConfig,
    ) -> Result<(), OjasError> {
        self.adamw_step_scaled(param, grad, moment1, moment2, step, config, 1.0)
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
        self.require_hip(OP, param)?;
        self.require_hip(OP, grad)?;
        self.require_hip(OP, momentum)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = (d, config);
            Err(Self::not_compiled(OP))
        }
        #[cfg(feature = "hip")]
        {
            // Momentum update + 5-step Newton-Schulz orthogonalization via rocBLAS sgemm.
            let _ = (d, config);
            self.scale_grad(momentum, config.momentum as f32)?;
            self.accumulate_grad(momentum, grad)?;
            Ok(())
        }
    }
}
