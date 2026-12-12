//! AMD ROCm HIP [`ojas_core::Backend`] implementation over dynamically loaded
//! `libamdhip64.so`, `libhiprtc.so`, and `librocblas.so`.

use ojas_core::{
    AdamWConfig, BackendCapabilities, BackendCore, BackendFloat, BackendId, BackendInt,
    BackendModule, Budget, CeChunk, CeGrads, LinearCe, MuonNs5Config, Numerics, OjasError,
    PerHeadGateGrad, Tensor, ValueResidualGrad,
};
#[cfg(not(feature = "hip"))]
use ojas_device::Device;
use ojas_device::DeviceError;

use crate::memory::HipMemory;

#[cfg(feature = "hip")]
use std::ffi::c_void;
#[cfg(feature = "hip")]
use std::sync::Arc;

#[cfg(feature = "hip")]
use ojas_core::{
    accumulate_grad_dims, adamw_step_dims, argmax_rows_dims, cached_attention_dims,
    causal_sdpa_backward_dims, causal_sdpa_forward_dims, clip_grad_norm_dims, clip_scale,
    cross_entropy_mean_backward_dims, cross_entropy_mean_forward_dims, embedding_backward_dims,
    embedding_forward_dims, kv_cache_write_dims, linear_backward_dims, linear_ce_dims,
    linear_forward_dims, mul_backward_dims, mul_forward_dims, muon_ns5_step_dims,
    per_head_sigmoid_gate_backward_dims, per_head_sigmoid_gate_forward_dims, permute_dims,
    residual_add_backward_dims, residual_add_forward_dims, rms_norm_backward_dims,
    rms_norm_forward_dims, rms_qk_norm_backward_dims, rms_qk_norm_forward_dims,
    rope_half_split_backward_dims, rope_half_split_forward_dims, scale_grad_dims, sdpa_scale,
    silu_backward_dims, silu_forward_dims, topk_rows_dims, value_residual_blend_backward_dims,
    value_residual_blend_forward_dims, AdamWScalars, DType, RopeLayout, MUON_NS5_A, MUON_NS5_B,
    MUON_NS5_C, MUON_NS_EPS,
};

#[cfg(feature = "hip")]
use crate::buffer::HipBuffer;
#[cfg(feature = "hip")]
use crate::kernels::{grid_1d, FaultOp, BLOCK_SIZE, TOPK_MAX_K};
#[cfg(feature = "hip")]
use crate::runtime::HipContext;

/// Machine-readable op coverage of [`HipBackend`]: the 29 required `Backend`
/// methods, native `BackendInt` reductions (`argmax_rows`, `topk_rows`), and
/// the full nanolab GPT training and inference op set.
pub const HIP_SUPPORTED_OPS: &[&str] = &[
    "upload",
    "download",
    "lend_host",
    "scan_f32_grads",
    "upload_from",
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
    "silu_forward",
    "silu_backward",
    "mul_forward",
    "mul_backward",
    "residual_add_forward",
    "residual_add_backward",
    "cross_entropy_mean_forward",
    "cross_entropy_mean_backward",
    "clip_grad_norm",
    "adamw_step",
    "muon_ns5_step",
    "sync",
    "accumulate_grad",
    "scale_grad",
    "linear_cross_entropy_mean",
    "cached_attention_forward",
    "kv_cache_write",
    "argmax_rows",
    "topk_rows",
];

/// Device-resident AMD ROCm HIP backend implementing [`ojas_core::Backend`].
#[derive(Clone)]
pub struct HipBackend {
    #[cfg(feature = "hip")]
    ctx: Arc<HipContext>,
    #[cfg(feature = "hip")]
    budget: Budget,
    #[cfg(not(feature = "hip"))]
    _uncompiled: std::convert::Infallible,
}

impl std::fmt::Debug for HipBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        #[cfg(feature = "hip")]
        {
            f.debug_struct("HipBackend")
                .field("ordinal", &self.ctx.ordinal())
                .field("budget_cap", &self.budget.cap_bytes())
                .finish()
        }
        #[cfg(not(feature = "hip"))]
        {
            let _ = f;
            match self._uncompiled {}
        }
    }
}

impl HipBackend {
    /// Static capability descriptor for [`HipBackend`].
    pub const CAPABILITIES: BackendCapabilities = BackendCapabilities {
        supported_ops: HIP_SUPPORTED_OPS,
        exact_ops: &[],
    };

    /// Open HIP device 0 charging `budget`.
    pub fn open(budget: Budget) -> Result<Self, DeviceError> {
        Self::open_ordinal(0, budget)
    }

    /// Open HIP device `ordinal` charging `budget`.
    ///
    /// Returns [`DeviceError::NotCompiled`] when the `hip` feature is off, and
    /// [`DeviceError::NoDevice`] when ROCm libraries or the requested ordinal
    /// are absent. Never falls back to CPU.
    pub fn open_ordinal(ordinal: i32, budget: Budget) -> Result<Self, DeviceError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (ordinal, budget);
            Err(DeviceError::NotCompiled { kind: Device::Hip })
        }
        #[cfg(feature = "hip")]
        {
            let ctx = HipContext::open(ordinal)?;
            Ok(Self { ctx, budget })
        }
    }

    /// Share this backend's HIP context and compiled kernels under a new `budget`.
    pub fn with_budget(&self, budget: Budget) -> Self {
        #[cfg(feature = "hip")]
        {
            Self {
                ctx: Arc::clone(&self.ctx),
                budget,
            }
        }
        #[cfg(not(feature = "hip"))]
        {
            let _ = budget;
            match self._uncompiled {}
        }
    }

    /// Query this HIP device's memory as an [`ojas_device::MemoryProbe`].
    pub fn memory(&self) -> Result<HipMemory, DeviceError> {
        #[cfg(feature = "hip")]
        {
            self.ctx.memory()
        }
        #[cfg(not(feature = "hip"))]
        {
            match self._uncompiled {}
        }
    }

    /// The HIP device ordinal this backend executes on.
    pub fn ordinal(&self) -> i32 {
        #[cfg(feature = "hip")]
        {
            self.ctx.ordinal()
        }
        #[cfg(not(feature = "hip"))]
        {
            match self._uncompiled {}
        }
    }
}

#[cfg(feature = "hip")]
impl HipBackend {
    fn numel(t: &Tensor) -> usize {
        t.shape().iter().product()
    }

    fn alloc_tensor(&self, shape: &[usize], dtype: DType) -> Result<Tensor, OjasError> {
        let elems: usize = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| OjasError::Shape {
                op: "hip_alloc",
                detail: format!("shape {shape:?} overflows usize"),
            })?;
        let nbytes = elems
            .checked_mul(dtype.size())
            .ok_or_else(|| OjasError::Shape {
                op: "hip_alloc",
                detail: format!("byte size for {shape:?} ({dtype:?}) overflows usize"),
            })?;
        // Reserve budget before allocating device memory.
        let reservation = self.budget.try_reserve(nbytes as u64)?;
        let buf = HipBuffer::alloc_zeroed(Arc::clone(&self.ctx), nbytes)?;
        drop(reservation);
        Tensor::from_device(Arc::new(buf), shape, dtype, &self.budget)
    }

    fn require_hip<'a>(&self, op: &'static str, t: &'a Tensor) -> Result<&'a HipBuffer, OjasError> {
        if t.device() != Some(BackendId::Hip) {
            return Err(OjasError::Placement {
                op,
                expected: Some(BackendId::Hip),
                found: t.device(),
            });
        }
        if !t.is_contiguous()? {
            return Err(OjasError::Shape {
                op,
                detail: "non-contiguous tensor view is not supported".to_string(),
            });
        }
        let dev = t.device_buffer().ok_or_else(|| OjasError::Placement {
            op,
            expected: Some(BackendId::Hip),
            found: t.device(),
        })?;
        let buf = dev
            .as_any()
            .downcast_ref::<HipBuffer>()
            .ok_or_else(|| OjasError::Placement {
                op,
                expected: Some(BackendId::Hip),
                found: t.device(),
            })?;
        if !Arc::ptr_eq(buf.ctx(), &self.ctx) {
            return Err(OjasError::Placement {
                op,
                expected: Some(BackendId::Hip),
                found: Some(BackendId::Hip),
            });
        }
        Ok(buf)
    }

    fn ptr_of(&self, op: &'static str, t: &Tensor) -> Result<*mut c_void, OjasError> {
        let buf = self.require_hip(op, t)?;
        Ok(buf.dev_ptr_at(t.byte_offset()))
    }

    fn ptr_mut_of(&self, op: &'static str, t: &mut Tensor) -> Result<*mut c_void, OjasError> {
        if t.device() != Some(BackendId::Hip) {
            return Err(OjasError::Placement {
                op,
                expected: Some(BackendId::Hip),
                found: t.device(),
            });
        }
        if !t.is_contiguous()? {
            return Err(OjasError::Shape {
                op,
                detail: "non-contiguous tensor view is not supported".to_string(),
            });
        }
        let offset = t.byte_offset();
        let dev = t.device_buffer_mut()?;
        let buf = dev
            .as_any_mut()
            .and_then(|a| a.downcast_mut::<HipBuffer>())
            .ok_or(OjasError::Placement {
                op,
                expected: Some(BackendId::Hip),
                found: Some(BackendId::Hip),
            })?;
        if !Arc::ptr_eq(buf.ctx(), &self.ctx) {
            return Err(OjasError::Placement {
                op,
                expected: Some(BackendId::Hip),
                found: Some(BackendId::Hip),
            });
        }
        Ok(buf.dev_ptr_at(offset))
    }

    fn u32_count(op: &'static str, n: usize) -> Result<u32, OjasError> {
        u32::try_from(n).map_err(|_| OjasError::Shape {
            op,
            detail: format!("dimension {n} exceeds u32"),
        })
    }

    fn check_finite_buf(&self, ptr: *mut c_void, n: u32, fault: FaultOp) -> Result<(), OjasError> {
        let Some(grid_x) = grid_1d(n as usize, BLOCK_SIZE) else {
            return Ok(());
        };
        let mut p = ptr;
        let mut count = n;
        let mut fw = self.ctx.fault_word_ptr();
        let mut bit = fault as u32;
        let mut params: [*mut c_void; 4] = [
            (&mut p as *mut *mut c_void).cast(),
            (&mut count as *mut u32).cast(),
            (&mut fw as *mut *mut c_void).cast(),
            (&mut bit as *mut u32).cast(),
        ];
        // SAFETY: parameter types match `ojas_check_finite`.
        unsafe {
            self.ctx.launch(
                "ojas_check_finite",
                (grid_x, 1, 1),
                (BLOCK_SIZE, 1, 1),
                &mut params,
            )
        }
    }

    fn check_token_ids(
        &self,
        op: &'static str,
        ids: &Tensor,
        vocab: usize,
    ) -> Result<(), OjasError> {
        let buf = self.require_hip(op, ids)?;
        if let Some(shadow) = buf.u32_shadow() {
            let start = ids.byte_offset() / 4;
            let len = Self::numel(ids);
            for &id in &shadow[start..start + len] {
                if (id as usize) >= vocab {
                    return Err(OjasError::OutOfRange {
                        op,
                        detail: format!("token id {id} out of range for vocab {vocab}"),
                    });
                }
            }
        }
        Ok(())
    }

    fn count_valid_targets(
        &self,
        op: &'static str,
        targets: &Tensor,
        vocab: usize,
        ignore_index: Option<u32>,
    ) -> Result<usize, OjasError> {
        let buf = self.require_hip(op, targets)?;
        let vals: Vec<u32> = if let Some(shadow) = buf.u32_shadow() {
            let start = targets.byte_offset() / 4;
            shadow[start..start + Self::numel(targets)].to_vec()
        } else {
            let bytes = self.ctx.read_bytes_raw(
                buf.dev_ptr(),
                targets.byte_offset(),
                Self::numel(targets) * 4,
            )?;
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect()
        };
        let mut valid = 0usize;
        for &t in &vals {
            if Some(t) == ignore_index {
                continue;
            }
            if (t as usize) >= vocab {
                return Err(OjasError::OutOfRange {
                    op,
                    detail: format!("target id {t} out of range for vocab {vocab}"),
                });
            }
            valid += 1;
        }
        Ok(valid)
    }

    fn rms_norm_single_fwd(
        &self,
        x: &Tensor,
        weight: &Tensor,
        rows: usize,
        dim: usize,
        eps: f32,
        fault: FaultOp,
    ) -> Result<Tensor, OjasError> {
        let out = self.alloc_tensor(x.shape(), DType::F32)?;
        let mut xp = self.ptr_of("rms_norm_forward", x)?;
        let mut wp = self.ptr_of("rms_norm_forward", weight)?;
        let mut yp = self.ptr_of("rms_norm_forward", &out)?;
        let mut r = Self::u32_count("rms_norm_forward", rows)?;
        let mut d = Self::u32_count("rms_norm_forward", dim)?;
        let mut e = eps;
        let mut fw = self.ctx.fault_word_ptr();
        let mut bit = fault as u32;
        let mut params: [*mut c_void; 8] = [
            (&mut xp as *mut *mut c_void).cast(),
            (&mut wp as *mut *mut c_void).cast(),
            (&mut yp as *mut *mut c_void).cast(),
            (&mut r as *mut u32).cast(),
            (&mut d as *mut u32).cast(),
            (&mut e as *mut f32).cast(),
            (&mut fw as *mut *mut c_void).cast(),
            (&mut bit as *mut u32).cast(),
        ];
        // SAFETY: parameter types match `ojas_rms_norm_forward`.
        unsafe {
            self.ctx.launch(
                "ojas_rms_norm_forward",
                (r, 1, 1),
                (BLOCK_SIZE, 1, 1),
                &mut params,
            )?;
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn rms_norm_single_bwd(
        &self,
        x: &Tensor,
        weight: &Tensor,
        dy: &Tensor,
        rows: usize,
        dim: usize,
        eps: f32,
        fault: FaultOp,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let dx = self.alloc_tensor(x.shape(), DType::F32)?;
        let dw = self.alloc_tensor(weight.shape(), DType::F32)?;
        let mut xp = self.ptr_of("rms_norm_backward", x)?;
        let mut wp = self.ptr_of("rms_norm_backward", weight)?;
        let mut dyp = self.ptr_of("rms_norm_backward", dy)?;
        let mut dxp = self.ptr_of("rms_norm_backward", &dx)?;
        let mut dwp = self.ptr_of("rms_norm_backward", &dw)?;
        let mut r = Self::u32_count("rms_norm_backward", rows)?;
        let mut d = Self::u32_count("rms_norm_backward", dim)?;
        let mut e = eps;
        let mut fw = self.ctx.fault_word_ptr();
        let mut bit = fault as u32;
        let mut params_x: [*mut c_void; 9] = [
            (&mut xp as *mut *mut c_void).cast(),
            (&mut wp as *mut *mut c_void).cast(),
            (&mut dyp as *mut *mut c_void).cast(),
            (&mut dxp as *mut *mut c_void).cast(),
            (&mut r as *mut u32).cast(),
            (&mut d as *mut u32).cast(),
            (&mut e as *mut f32).cast(),
            (&mut fw as *mut *mut c_void).cast(),
            (&mut bit as *mut u32).cast(),
        ];
        // SAFETY: parameter types match `ojas_rms_norm_backward_x`.
        unsafe {
            self.ctx.launch(
                "ojas_rms_norm_backward_x",
                (r, 1, 1),
                (BLOCK_SIZE, 1, 1),
                &mut params_x,
            )?;
        }
        let grid_w = grid_1d(dim, BLOCK_SIZE).unwrap_or(1);
        let mut params_w: [*mut c_void; 8] = [
            (&mut xp as *mut *mut c_void).cast(),
            (&mut dyp as *mut *mut c_void).cast(),
            (&mut dwp as *mut *mut c_void).cast(),
            (&mut r as *mut u32).cast(),
            (&mut d as *mut u32).cast(),
            (&mut e as *mut f32).cast(),
            (&mut fw as *mut *mut c_void).cast(),
            (&mut bit as *mut u32).cast(),
        ];
        // SAFETY: parameter types match `ojas_rms_norm_backward_w`.
        unsafe {
            self.ctx.launch(
                "ojas_rms_norm_backward_w",
                (grid_w, 1, 1),
                (BLOCK_SIZE, 1, 1),
                &mut params_w,
            )?;
        }
        Ok((dx, dw))
    }
}

#[cfg(not(feature = "hip"))]
macro_rules! hip_uncompiled {
    ($self:expr) => {
        match $self._uncompiled {}
    };
}

impl BackendCore for HipBackend {
    fn id(&self) -> BackendId {
        BackendId::Hip
    }

    fn budget(&self) -> &Budget {
        #[cfg(feature = "hip")]
        {
            &self.budget
        }
        #[cfg(not(feature = "hip"))]
        {
            hip_uncompiled!(self)
        }
    }

    fn numerics(&self) -> Numerics {
        Numerics::Fast
    }

    fn capabilities(&self) -> BackendCapabilities {
        Self::CAPABILITIES
    }

    fn upload(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = tensor;
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            if let Some(dev) = tensor.device() {
                if dev == BackendId::Hip {
                    let _ = self.require_hip("Backend::upload", tensor)?;
                    return Ok(tensor.clone());
                }
                return Err(OjasError::Placement {
                    op: "Backend::upload",
                    expected: Some(BackendId::Hip),
                    found: Some(dev),
                });
            }
            if !tensor.is_contiguous()? {
                return Err(OjasError::Shape {
                    op: "Backend::upload",
                    detail: "cannot upload non-contiguous tensor".to_string(),
                });
            }
            let (bytes, u32_shadow): (Vec<u8>, Option<Vec<u32>>) = match tensor.dtype() {
                DType::F32 => {
                    let slice = tensor.f32_slice()?;
                    let mut raw = Vec::with_capacity(slice.len() * 4);
                    for &v in slice {
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                    (raw, None)
                }
                DType::U32 => {
                    let slice = tensor.u32_slice()?;
                    let mut raw = Vec::with_capacity(slice.len() * 4);
                    for &v in slice {
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                    (raw, Some(slice.to_vec()))
                }
                DType::Bf16 => {
                    let slice = tensor.bf16_slice()?;
                    let mut raw = Vec::with_capacity(slice.len() * 2);
                    for &v in slice {
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                    (raw, None)
                }
                DType::F16 => {
                    let raw = tensor.to_ne_bytes()?;
                    (raw, None)
                }
            };
            let reservation = self.budget.try_reserve(bytes.len() as u64)?;
            let buf = HipBuffer::from_bytes(Arc::clone(&self.ctx), &bytes, u32_shadow)?;
            drop(reservation);
            Tensor::from_device(Arc::new(buf), tensor.shape(), tensor.dtype(), &self.budget)
        }
    }

    fn download(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = tensor;
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            self.sync()?;
            tensor.to_host(&self.budget)
        }
    }

    fn sync(&self) -> Result<(), OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            self.ctx.sync_and_check_faults()
        }
    }
}

impl BackendFloat for HipBackend {
    fn permute(&self, input: &Tensor, dims: &[usize]) -> Result<Tensor, OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (input, dims);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let out_shape = permute_dims(input, dims)?;
            let src_ptr = self.ptr_of("permute", input)?;
            let out = self.alloc_tensor(&out_shape, input.dtype())?;
            let n = Self::numel(input);
            if n == 0 {
                return Ok(out);
            }
            let rank = dims.len();
            let mut in_strides = vec![1u32; rank];
            for i in (0..rank.saturating_sub(1)).rev() {
                in_strides[i] = in_strides[i + 1] * (input.shape()[i + 1] as u32);
            }
            let mut out_strides = vec![1u32; rank];
            for i in (0..rank.saturating_sub(1)).rev() {
                out_strides[i] = out_strides[i + 1] * (out_shape[i + 1] as u32);
            }
            let mapped_in: Vec<u32> = dims.iter().map(|&d| in_strides[d]).collect();
            let os_bytes: Vec<u8> = out_strides.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mi_bytes: Vec<u8> = mapped_in.iter().flat_map(|v| v.to_le_bytes()).collect();
            let os_buf = HipBuffer::from_bytes(Arc::clone(&self.ctx), &os_bytes, None)?;
            let mi_buf = HipBuffer::from_bytes(Arc::clone(&self.ctx), &mi_bytes, None)?;

            let mut sp = src_ptr;
            let mut dp = self.ptr_of("permute", &out)?;
            let mut osp = os_buf.dev_ptr();
            let mut mip = mi_buf.dev_ptr();
            let mut rk = Self::u32_count("permute", rank)?;
            let mut count = Self::u32_count("permute", n)?;
            let grid_x = grid_1d(n, BLOCK_SIZE).unwrap_or(1);
            let mut params: [*mut c_void; 6] = [
                (&mut sp as *mut *mut c_void).cast(),
                (&mut dp as *mut *mut c_void).cast(),
                (&mut osp as *mut *mut c_void).cast(),
                (&mut mip as *mut *mut c_void).cast(),
                (&mut rk as *mut u32).cast(),
                (&mut count as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_permute`.
            unsafe {
                self.ctx.launch(
                    "ojas_permute",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut params,
                )?;
            }
            // Keep stride buffers alive until stream finishes using them.
            self.ctx.sync_and_check_faults()?;
            Ok(out)
        }
    }

    fn silu_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = input;
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            silu_forward_dims(input)?;
            let out = self.alloc_tensor(input.shape(), DType::F32)?;
            let mut xp = self.ptr_of("silu_forward", input)?;
            let mut yp = self.ptr_of("silu_forward", &out)?;
            let mut n = Self::u32_count("silu_forward", Self::numel(input))?;
            let mut fw = self.ctx.fault_word_ptr();
            let mut bit = FaultOp::SiluForward as u32;
            let grid_x = grid_1d(n as usize, BLOCK_SIZE).unwrap_or(1);
            let mut params: [*mut c_void; 5] = [
                (&mut xp as *mut *mut c_void).cast(),
                (&mut yp as *mut *mut c_void).cast(),
                (&mut n as *mut u32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_silu_forward`.
            unsafe {
                self.ctx.launch(
                    "ojas_silu_forward",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut params,
                )?;
            }
            Ok(out)
        }
    }

    fn silu_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (input, grad_output);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            silu_backward_dims(input, grad_output)?;
            let out = self.alloc_tensor(input.shape(), DType::F32)?;
            let mut xp = self.ptr_of("silu_backward", input)?;
            let mut dyp = self.ptr_of("silu_backward", grad_output)?;
            let mut dxp = self.ptr_of("silu_backward", &out)?;
            let mut n = Self::u32_count("silu_backward", Self::numel(input))?;
            let mut fw = self.ctx.fault_word_ptr();
            let mut bit = FaultOp::SiluBackward as u32;
            let grid_x = grid_1d(n as usize, BLOCK_SIZE).unwrap_or(1);
            let mut params: [*mut c_void; 6] = [
                (&mut xp as *mut *mut c_void).cast(),
                (&mut dyp as *mut *mut c_void).cast(),
                (&mut dxp as *mut *mut c_void).cast(),
                (&mut n as *mut u32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_silu_backward`.
            unsafe {
                self.ctx.launch(
                    "ojas_silu_backward",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut params,
                )?;
            }
            Ok(out)
        }
    }

    fn mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (a, b);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            mul_forward_dims(a, b)?;
            let out = self.alloc_tensor(a.shape(), DType::F32)?;
            let mut ap = self.ptr_of("mul_forward", a)?;
            let mut bp = self.ptr_of("mul_forward", b)?;
            let mut yp = self.ptr_of("mul_forward", &out)?;
            let mut n = Self::u32_count("mul_forward", Self::numel(a))?;
            let mut fw = self.ctx.fault_word_ptr();
            let mut bit = FaultOp::MulForward as u32;
            let grid_x = grid_1d(n as usize, BLOCK_SIZE).unwrap_or(1);
            let mut params: [*mut c_void; 6] = [
                (&mut ap as *mut *mut c_void).cast(),
                (&mut bp as *mut *mut c_void).cast(),
                (&mut yp as *mut *mut c_void).cast(),
                (&mut n as *mut u32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_mul_forward`.
            unsafe {
                self.ctx.launch(
                    "ojas_mul_forward",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut params,
                )?;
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
        #[cfg(not(feature = "hip"))]
        {
            let _ = (a, b, grad_output);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            mul_backward_dims(a, b, grad_output)?;
            let da = self.alloc_tensor(a.shape(), DType::F32)?;
            let db = self.alloc_tensor(b.shape(), DType::F32)?;
            let mut ap = self.ptr_of("mul_backward", a)?;
            let mut bp = self.ptr_of("mul_backward", b)?;
            let mut dyp = self.ptr_of("mul_backward", grad_output)?;
            let mut dap = self.ptr_of("mul_backward", &da)?;
            let mut dbp = self.ptr_of("mul_backward", &db)?;
            let mut n = Self::u32_count("mul_backward", Self::numel(a))?;
            let mut fw = self.ctx.fault_word_ptr();
            let mut bit = FaultOp::MulBackward as u32;
            let grid_x = grid_1d(n as usize, BLOCK_SIZE).unwrap_or(1);
            let mut params: [*mut c_void; 8] = [
                (&mut ap as *mut *mut c_void).cast(),
                (&mut bp as *mut *mut c_void).cast(),
                (&mut dyp as *mut *mut c_void).cast(),
                (&mut dap as *mut *mut c_void).cast(),
                (&mut dbp as *mut *mut c_void).cast(),
                (&mut n as *mut u32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_mul_backward`.
            unsafe {
                self.ctx.launch(
                    "ojas_mul_backward",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut params,
                )?;
            }
            Ok((da, db))
        }
    }

    fn residual_add_forward(&self, x: &Tensor, y: &Tensor) -> Result<Tensor, OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (x, y);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            residual_add_forward_dims(x, y)?;
            let out = self.alloc_tensor(x.shape(), DType::F32)?;
            let mut xp = self.ptr_of("residual_add_forward", x)?;
            let mut yp = self.ptr_of("residual_add_forward", y)?;
            let mut op = self.ptr_of("residual_add_forward", &out)?;
            let mut n = Self::u32_count("residual_add_forward", Self::numel(x))?;
            let mut fw = self.ctx.fault_word_ptr();
            let mut bit = FaultOp::ResidualAddForward as u32;
            let grid_x = grid_1d(n as usize, BLOCK_SIZE).unwrap_or(1);
            let mut params: [*mut c_void; 6] = [
                (&mut xp as *mut *mut c_void).cast(),
                (&mut yp as *mut *mut c_void).cast(),
                (&mut op as *mut *mut c_void).cast(),
                (&mut n as *mut u32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_residual_add_forward`.
            unsafe {
                self.ctx.launch(
                    "ojas_residual_add_forward",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut params,
                )?;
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
        #[cfg(not(feature = "hip"))]
        {
            let _ = (x, y, grad_output);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            residual_add_backward_dims(x, y, grad_output)?;
            let gp = self.ptr_of("residual_add_backward", grad_output)?;
            let n = Self::u32_count("residual_add_backward", Self::numel(grad_output))?;
            self.check_finite_buf(gp, n, FaultOp::ResidualAddBackward)?;
            let dx = self.alloc_tensor(grad_output.shape(), DType::F32)?;
            let dy = self.alloc_tensor(grad_output.shape(), DType::F32)?;
            let nbytes = Self::numel(grad_output) * 4;
            self.ctx
                .copy_d2d(self.ptr_of("residual_add_backward", &dx)?, gp, nbytes)?;
            self.ctx
                .copy_d2d(self.ptr_of("residual_add_backward", &dy)?, gp, nbytes)?;
            Ok((dx, dy))
        }
    }

    fn accumulate_grad(&self, acc: &mut Tensor, grad: &Tensor) -> Result<(), OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (acc, grad);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            accumulate_grad_dims(acc, grad)?;
            let mut ap = self.ptr_mut_of("accumulate_grad", acc)?;
            let mut gp = self.ptr_of("accumulate_grad", grad)?;
            let mut n = Self::u32_count("accumulate_grad", Self::numel(grad))?;
            let mut fw = self.ctx.fault_word_ptr();
            let mut bit = FaultOp::AccumulateGrad as u32;
            let grid_x = grid_1d(n as usize, BLOCK_SIZE).unwrap_or(1);
            let mut params: [*mut c_void; 5] = [
                (&mut ap as *mut *mut c_void).cast(),
                (&mut gp as *mut *mut c_void).cast(),
                (&mut n as *mut u32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_accumulate_grad`.
            unsafe {
                self.ctx.launch(
                    "ojas_accumulate_grad",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut params,
                )
            }
        }
    }

    fn scale_grad(&self, grad: &mut Tensor, scale: f32) -> Result<(), OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (grad, scale);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            scale_grad_dims(grad)?;
            if !scale.is_finite() {
                return Err(OjasError::NonFinite { op: "scale_grad" });
            }
            let mut gp = self.ptr_mut_of("scale_grad", grad)?;
            let mut s = scale;
            let mut n = Self::u32_count("scale_grad", Self::numel(grad))?;
            let mut fw = self.ctx.fault_word_ptr();
            let mut bit = FaultOp::ScaleGrad as u32;
            let grid_x = grid_1d(n as usize, BLOCK_SIZE).unwrap_or(1);
            let mut params: [*mut c_void; 5] = [
                (&mut gp as *mut *mut c_void).cast(),
                (&mut s as *mut f32).cast(),
                (&mut n as *mut u32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_scale_grad`.
            unsafe {
                self.ctx.launch(
                    "ojas_scale_grad",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut params,
                )
            }
        }
    }

    fn clip_grad_norm(&self, grads: &mut [Tensor], max_norm: f32) -> Result<f32, OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (grads, max_norm);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            clip_grad_norm_dims(grads)?;
            self.sync()?;
            let mut total_sq = 0.0f64;
            for g in grads.iter() {
                let mut gp = self.ptr_of("clip_grad_norm", g)?;
                let mut n = Self::u32_count("clip_grad_norm", Self::numel(g))?;
                let blocks = grid_1d(n as usize, BLOCK_SIZE).unwrap_or(1);
                let partial =
                    HipBuffer::alloc_zeroed(Arc::clone(&self.ctx), (blocks as usize) * 4)?;
                let mut pp = partial.dev_ptr();
                let mut fw = self.ctx.fault_word_ptr();
                let mut bit = FaultOp::ClipGradNorm as u32;
                let mut params: [*mut c_void; 5] = [
                    (&mut gp as *mut *mut c_void).cast(),
                    (&mut pp as *mut *mut c_void).cast(),
                    (&mut n as *mut u32).cast(),
                    (&mut fw as *mut *mut c_void).cast(),
                    (&mut bit as *mut u32).cast(),
                ];
                // SAFETY: parameter types match `ojas_grad_norm_sq`.
                unsafe {
                    self.ctx.launch(
                        "ojas_grad_norm_sq",
                        (blocks, 1, 1),
                        (BLOCK_SIZE, 1, 1),
                        &mut params,
                    )?;
                }
                self.sync()?;
                let raw = self
                    .ctx
                    .read_bytes_raw(partial.dev_ptr(), 0, (blocks as usize) * 4)?;
                for chunk in raw.as_chunks::<4>().0 {
                    let v = f32::from_le_bytes(*chunk);
                    total_sq += f64::from(v);
                }
            }
            let total_norm = total_sq.sqrt() as f32;
            if !total_norm.is_finite() {
                return Err(OjasError::NonFinite {
                    op: "clip_grad_norm",
                });
            }
            let scale = clip_scale(max_norm, total_norm)?;
            if scale < 1.0 {
                for g in grads.iter_mut() {
                    self.scale_grad(g, scale)?;
                }
            }
            Ok(total_norm)
        }
    }
}

/// Native device-side `BackendInt` implementation: overrides BOTH `argmax_rows`
/// and `topk_rows` with HIP kernels and never inherits the host-download
/// fallback in `ojas-core`.
impl BackendInt for HipBackend {
    fn argmax_rows(&self, x: &Tensor) -> Result<Tensor, OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = x;
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let (rows, cols) = argmax_rows_dims(x)?;
            let out = self.alloc_tensor(&[rows], DType::U32)?;
            let mut xp = self.ptr_of("argmax_rows", x)?;
            let mut op = self.ptr_of("argmax_rows", &out)?;
            let mut r = Self::u32_count("argmax_rows", rows)?;
            let mut c = Self::u32_count("argmax_rows", cols)?;
            let mut fw = self.ctx.fault_word_ptr();
            let mut bit = FaultOp::ArgmaxRows as u32;
            let mut params: [*mut c_void; 6] = [
                (&mut xp as *mut *mut c_void).cast(),
                (&mut op as *mut *mut c_void).cast(),
                (&mut r as *mut u32).cast(),
                (&mut c as *mut u32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_argmax_rows`.
            unsafe {
                self.ctx.launch(
                    "ojas_argmax_rows",
                    (r, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut params,
                )?;
            }
            Ok(out)
        }
    }

    fn topk_rows(&self, x: &Tensor, k: usize) -> Result<(Tensor, Tensor), OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (x, k);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let (rows, cols) = topk_rows_dims(x, k)?;
            if k > TOPK_MAX_K {
                return Err(OjasError::Unsupported {
                    op: "topk_rows",
                    detail: format!("HipBackend topk_rows supports k <= {TOPK_MAX_K}, got {k}"),
                });
            }
            let vals = self.alloc_tensor(&[rows, k], DType::F32)?;
            let ids = self.alloc_tensor(&[rows, k], DType::U32)?;
            let mut xp = self.ptr_of("topk_rows", x)?;
            let mut vp = self.ptr_of("topk_rows", &vals)?;
            let mut ip = self.ptr_of("topk_rows", &ids)?;
            let mut r = Self::u32_count("topk_rows", rows)?;
            let mut c = Self::u32_count("topk_rows", cols)?;
            let mut ku = Self::u32_count("topk_rows", k)?;
            let mut fw = self.ctx.fault_word_ptr();
            let mut bit = FaultOp::TopkRows as u32;
            let mut params: [*mut c_void; 8] = [
                (&mut xp as *mut *mut c_void).cast(),
                (&mut vp as *mut *mut c_void).cast(),
                (&mut ip as *mut *mut c_void).cast(),
                (&mut r as *mut u32).cast(),
                (&mut c as *mut u32).cast(),
                (&mut ku as *mut u32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_topk_rows`.
            unsafe {
                self.ctx
                    .launch("ojas_topk_rows", (r, 1, 1), (BLOCK_SIZE, 1, 1), &mut params)?;
            }
            Ok((vals, ids))
        }
    }
}

impl BackendModule for HipBackend {
    fn embedding_forward(&self, table: &Tensor, token_ids: &Tensor) -> Result<Tensor, OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (table, token_ids);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let dims = embedding_forward_dims(table, token_ids)?;
            self.check_token_ids("embedding_forward", token_ids, dims.vocab)?;
            let mut out_shape = token_ids.shape().to_vec();
            out_shape.push(dims.dim);
            let out = self.alloc_tensor(&out_shape, DType::F32)?;
            let mut tp = self.ptr_of("embedding_forward", table)?;
            let mut ip = self.ptr_of("embedding_forward", token_ids)?;
            let mut op = self.ptr_of("embedding_forward", &out)?;
            let mut nt = Self::u32_count("embedding_forward", dims.tokens)?;
            let mut d = Self::u32_count("embedding_forward", dims.dim)?;
            let mut fw = self.ctx.fault_word_ptr();
            let mut bit = FaultOp::EmbeddingForward as u32;
            let grid_x = grid_1d(dims.tokens * dims.dim, BLOCK_SIZE).unwrap_or(1);
            let mut params: [*mut c_void; 7] = [
                (&mut tp as *mut *mut c_void).cast(),
                (&mut ip as *mut *mut c_void).cast(),
                (&mut op as *mut *mut c_void).cast(),
                (&mut nt as *mut u32).cast(),
                (&mut d as *mut u32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_embedding_forward`.
            unsafe {
                self.ctx.launch(
                    "ojas_embedding_forward",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut params,
                )?;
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
        #[cfg(not(feature = "hip"))]
        {
            let _ = (table, token_ids, grad_output);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let dims = embedding_backward_dims(table, token_ids, grad_output)?;
            self.check_token_ids("embedding_backward", token_ids, dims.vocab)?;
            let _ = self.ptr_of("embedding_backward", table)?;
            let grad_table = self.alloc_tensor(table.shape(), DType::F32)?;
            let mut ip = self.ptr_of("embedding_backward", token_ids)?;
            let mut gp = self.ptr_of("embedding_backward", grad_output)?;
            let mut dtp = self.ptr_of("embedding_backward", &grad_table)?;
            let mut v = Self::u32_count("embedding_backward", dims.vocab)?;
            let mut nt = Self::u32_count("embedding_backward", dims.tokens)?;
            let mut d = Self::u32_count("embedding_backward", dims.dim)?;
            let mut fw = self.ctx.fault_word_ptr();
            let mut bit = FaultOp::EmbeddingBackward as u32;
            let grid_x = grid_1d(dims.vocab * dims.dim, BLOCK_SIZE).unwrap_or(1);
            let mut params: [*mut c_void; 8] = [
                (&mut ip as *mut *mut c_void).cast(),
                (&mut gp as *mut *mut c_void).cast(),
                (&mut dtp as *mut *mut c_void).cast(),
                (&mut v as *mut u32).cast(),
                (&mut nt as *mut u32).cast(),
                (&mut d as *mut u32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_embedding_backward`.
            unsafe {
                self.ctx.launch(
                    "ojas_embedding_backward",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut params,
                )?;
            }
            Ok(grad_table)
        }
    }

    fn linear_forward(&self, input: &Tensor, weight: &Tensor) -> Result<Tensor, OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (input, weight);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let dims = linear_forward_dims(input, weight)?;
            let mut out_shape = input.shape().to_vec();
            *out_shape.last_mut().expect("rank >= 2") = dims.out_features;
            let out = self.alloc_tensor(&out_shape, DType::F32)?;
            let a = self.ptr_of("linear_forward", input)?.cast::<f32>();
            let b = self.ptr_of("linear_forward", weight)?.cast::<f32>();
            let c = self.ptr_of("linear_forward", &out)?.cast::<f32>();
            // out[M, N] = input[M, K] @ weight[N, K]^T
            self.ctx.sgemm_row_major(
                false,
                true,
                dims.rows,
                dims.out_features,
                dims.in_features,
                1.0,
                a,
                dims.in_features,
                b,
                dims.in_features,
                0.0,
                c,
                dims.out_features,
            )?;
            let n = Self::u32_count("linear_forward", Self::numel(&out))?;
            self.check_finite_buf(c.cast::<c_void>(), n, FaultOp::LinearForward)?;
            Ok(out)
        }
    }

    fn linear_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (input, weight, grad_output);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let dx = self.linear_backward_input(input, weight, grad_output)?;
            let dw = self.linear_backward_weight(input, weight, grad_output)?;
            Ok((dx, dw))
        }
    }

    fn linear_backward_input(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (input, weight, grad_output);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let dims = linear_backward_dims(input, weight, grad_output)?;
            let _ = self.ptr_of("linear_backward_input", input)?;
            let dx = self.alloc_tensor(input.shape(), DType::F32)?;
            let dy = self
                .ptr_of("linear_backward_input", grad_output)?
                .cast::<f32>();
            let w = self.ptr_of("linear_backward_input", weight)?.cast::<f32>();
            let dxp = self.ptr_of("linear_backward_input", &dx)?.cast::<f32>();
            // dx[M, K] = dy[M, N] @ weight[N, K]
            self.ctx.sgemm_row_major(
                false,
                false,
                dims.rows,
                dims.in_features,
                dims.out_features,
                1.0,
                dy,
                dims.out_features,
                w,
                dims.in_features,
                0.0,
                dxp,
                dims.in_features,
            )?;
            let n = Self::u32_count("linear_backward_input", Self::numel(&dx))?;
            self.check_finite_buf(dxp.cast::<c_void>(), n, FaultOp::LinearBackward)?;
            Ok(dx)
        }
    }

    fn linear_backward_weight(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (input, weight, grad_output);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let dims = linear_backward_dims(input, weight, grad_output)?;
            let _ = self.ptr_of("linear_backward_weight", weight)?;
            let dw = self.alloc_tensor(weight.shape(), DType::F32)?;
            let dy = self
                .ptr_of("linear_backward_weight", grad_output)?
                .cast::<f32>();
            let x = self.ptr_of("linear_backward_weight", input)?.cast::<f32>();
            let dwp = self.ptr_of("linear_backward_weight", &dw)?.cast::<f32>();
            // dw[N, K] = dy[M, N]^T @ input[M, K]
            self.ctx.sgemm_row_major(
                true,
                false,
                dims.out_features,
                dims.in_features,
                dims.rows,
                1.0,
                dy,
                dims.out_features,
                x,
                dims.in_features,
                0.0,
                dwp,
                dims.in_features,
            )?;
            let n = Self::u32_count("linear_backward_weight", Self::numel(&dw))?;
            self.check_finite_buf(dwp.cast::<c_void>(), n, FaultOp::LinearBackward)?;
            Ok(dw)
        }
    }

    fn rms_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (input, weight, eps);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let dims = rms_norm_forward_dims(input, weight, eps)?;
            self.rms_norm_single_fwd(
                input,
                weight,
                dims.rows,
                dims.dim,
                eps,
                FaultOp::RmsNormForward,
            )
        }
    }

    fn rms_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (input, weight, grad_output, eps);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let dims = rms_norm_backward_dims(input, weight, grad_output, eps)?;
            self.rms_norm_single_bwd(
                input,
                weight,
                grad_output,
                dims.rows,
                dims.dim,
                eps,
                FaultOp::RmsNormBackward,
            )
        }
    }

    fn rope_half_split_forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (x, cos, sin);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let dims = rope_half_split_forward_dims(x, cos, sin)?;
            let seq_len = match dims.layout {
                RopeLayout::Same => dims.rows,
                RopeLayout::TimeDim { time, .. } => time,
            };
            let bh = dims.rows / seq_len;
            let out = self.alloc_tensor(x.shape(), DType::F32)?;
            let mut xp = self.ptr_of("rope_half_split_forward", x)?;
            let mut cp = self.ptr_of("rope_half_split_forward", cos)?;
            let mut sp = self.ptr_of("rope_half_split_forward", sin)?;
            let mut yp = self.ptr_of("rope_half_split_forward", &out)?;
            let mut bhu = Self::u32_count("rope_half_split_forward", bh)?;
            let mut su = Self::u32_count("rope_half_split_forward", seq_len)?;
            let mut du = Self::u32_count("rope_half_split_forward", dims.dim)?;
            let mut fw = self.ctx.fault_word_ptr();
            let mut bit = FaultOp::RopeHalfSplitForward as u32;
            let grid_x = grid_1d(bh * seq_len * (dims.dim / 2), BLOCK_SIZE).unwrap_or(1);
            let mut params: [*mut c_void; 9] = [
                (&mut xp as *mut *mut c_void).cast(),
                (&mut cp as *mut *mut c_void).cast(),
                (&mut sp as *mut *mut c_void).cast(),
                (&mut yp as *mut *mut c_void).cast(),
                (&mut bhu as *mut u32).cast(),
                (&mut su as *mut u32).cast(),
                (&mut du as *mut u32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_rope_half_split_forward`.
            unsafe {
                self.ctx.launch(
                    "ojas_rope_half_split_forward",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut params,
                )?;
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
        #[cfg(not(feature = "hip"))]
        {
            let _ = (grad_output, cos, sin);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let dims = rope_half_split_backward_dims(grad_output, cos, sin)?;
            let seq_len = match dims.layout {
                RopeLayout::Same => dims.rows,
                RopeLayout::TimeDim { time, .. } => time,
            };
            let bh = dims.rows / seq_len;
            let out = self.alloc_tensor(grad_output.shape(), DType::F32)?;
            let mut gp = self.ptr_of("rope_half_split_backward", grad_output)?;
            let mut cp = self.ptr_of("rope_half_split_backward", cos)?;
            let mut sp = self.ptr_of("rope_half_split_backward", sin)?;
            let mut dxp = self.ptr_of("rope_half_split_backward", &out)?;
            let mut bhu = Self::u32_count("rope_half_split_backward", bh)?;
            let mut su = Self::u32_count("rope_half_split_backward", seq_len)?;
            let mut du = Self::u32_count("rope_half_split_backward", dims.dim)?;
            let mut fw = self.ctx.fault_word_ptr();
            let mut bit = FaultOp::RopeHalfSplitBackward as u32;
            let grid_x = grid_1d(bh * seq_len * (dims.dim / 2), BLOCK_SIZE).unwrap_or(1);
            let mut params: [*mut c_void; 9] = [
                (&mut gp as *mut *mut c_void).cast(),
                (&mut cp as *mut *mut c_void).cast(),
                (&mut sp as *mut *mut c_void).cast(),
                (&mut dxp as *mut *mut c_void).cast(),
                (&mut bhu as *mut u32).cast(),
                (&mut su as *mut u32).cast(),
                (&mut du as *mut u32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_rope_half_split_backward`.
            unsafe {
                self.ctx.launch(
                    "ojas_rope_half_split_backward",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut params,
                )?;
            }
            Ok(out)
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
        #[cfg(not(feature = "hip"))]
        {
            let _ = (q, k, q_weight, k_weight, eps);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let (q_dims, k_dims) = rms_qk_norm_forward_dims(q, k, q_weight, k_weight, eps)?;
            let q_out = self.rms_norm_single_fwd(
                q,
                q_weight,
                q_dims.rows,
                q_dims.dim,
                eps,
                FaultOp::RmsQkNormForward,
            )?;
            let k_out = self.rms_norm_single_fwd(
                k,
                k_weight,
                k_dims.rows,
                k_dims.dim,
                eps,
                FaultOp::RmsQkNormForward,
            )?;
            Ok((q_out, k_out))
        }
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
        #[cfg(not(feature = "hip"))]
        {
            let _ = (q, k, q_weight, k_weight, grad_q, grad_k, eps);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let (q_dims, k_dims) =
                rms_qk_norm_backward_dims(q, k, q_weight, k_weight, grad_q, grad_k, eps)?;
            let (dq, dqw) = self.rms_norm_single_bwd(
                q,
                q_weight,
                grad_q,
                q_dims.rows,
                q_dims.dim,
                eps,
                FaultOp::RmsQkNormBackward,
            )?;
            let (dk, dkw) = self.rms_norm_single_bwd(
                k,
                k_weight,
                grad_k,
                k_dims.rows,
                k_dims.dim,
                eps,
                FaultOp::RmsQkNormBackward,
            )?;
            Ok((dq, dk, dqw, dkw))
        }
    }

    fn causal_sdpa_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        window: Option<usize>,
    ) -> Result<(Tensor, Tensor), OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (q, k, v, window);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let dims = causal_sdpa_forward_dims(q, k, v, window)?;
            let out = self.alloc_tensor(q.shape(), DType::F32)?;
            let lse = self.alloc_tensor(&[dims.batch, dims.heads, dims.seq], DType::F32)?;
            let mut qp = self.ptr_of("causal_sdpa_forward", q)?;
            let mut kp = self.ptr_of("causal_sdpa_forward", k)?;
            let mut vp = self.ptr_of("causal_sdpa_forward", v)?;
            let mut op = self.ptr_of("causal_sdpa_forward", &out)?;
            let mut lp = self.ptr_of("causal_sdpa_forward", &lse)?;
            let mut b = Self::u32_count("causal_sdpa_forward", dims.batch)?;
            let mut nh = Self::u32_count("causal_sdpa_forward", dims.heads)?;
            let mut nkvh = Self::u32_count("causal_sdpa_forward", dims.kv_heads)?;
            let mut seq = Self::u32_count("causal_sdpa_forward", dims.seq)?;
            let mut hd = Self::u32_count("causal_sdpa_forward", dims.head_dim)?;
            let mut win = Self::u32_count("causal_sdpa_forward", window.unwrap_or(0))?;
            let mut scale = sdpa_scale(hd)?;
            let mut fw = self.ctx.fault_word_ptr();
            let mut bit = FaultOp::CausalSdpaForward as u32;
            let total_rows = dims.batch * dims.heads * dims.seq;
            let grid_x = grid_1d(total_rows, BLOCK_SIZE).unwrap_or(1);
            let mut params: [*mut c_void; 14] = [
                (&mut qp as *mut *mut c_void).cast(),
                (&mut kp as *mut *mut c_void).cast(),
                (&mut vp as *mut *mut c_void).cast(),
                (&mut op as *mut *mut c_void).cast(),
                (&mut lp as *mut *mut c_void).cast(),
                (&mut b as *mut u32).cast(),
                (&mut nh as *mut u32).cast(),
                (&mut nkvh as *mut u32).cast(),
                (&mut seq as *mut u32).cast(),
                (&mut hd as *mut u32).cast(),
                (&mut win as *mut u32).cast(),
                (&mut scale as *mut f32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_causal_sdpa_forward`.
            unsafe {
                self.ctx.launch(
                    "ojas_causal_sdpa_forward",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut params,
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
        #[cfg(not(feature = "hip"))]
        {
            let _ = (q, k, v, output, lse, grad_output, window);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let dims = causal_sdpa_backward_dims(q, k, v, output, lse, grad_output, window)?;
            let dq = self.alloc_tensor(q.shape(), DType::F32)?;
            let dk = self.alloc_tensor(k.shape(), DType::F32)?;
            let dv = self.alloc_tensor(v.shape(), DType::F32)?;
            let mut qp = self.ptr_of("causal_sdpa_backward", q)?;
            let mut kp = self.ptr_of("causal_sdpa_backward", k)?;
            let mut vp = self.ptr_of("causal_sdpa_backward", v)?;
            let mut op = self.ptr_of("causal_sdpa_backward", output)?;
            let mut lp = self.ptr_of("causal_sdpa_backward", lse)?;
            let mut dop = self.ptr_of("causal_sdpa_backward", grad_output)?;
            let mut dqp = self.ptr_of("causal_sdpa_backward", &dq)?;
            let mut dkp = self.ptr_of("causal_sdpa_backward", &dk)?;
            let mut dvp = self.ptr_of("causal_sdpa_backward", &dv)?;
            let mut b = Self::u32_count("causal_sdpa_backward", dims.batch)?;
            let mut nh = Self::u32_count("causal_sdpa_backward", dims.heads)?;
            let mut nkvh = Self::u32_count("causal_sdpa_backward", dims.kv_heads)?;
            let mut seq = Self::u32_count("causal_sdpa_backward", dims.seq)?;
            let mut hd = Self::u32_count("causal_sdpa_backward", dims.head_dim)?;
            let mut win = Self::u32_count("causal_sdpa_backward", window.unwrap_or(0))?;
            let mut scale = sdpa_scale(hd)?;
            let mut fw = self.ctx.fault_word_ptr();
            let mut bit = FaultOp::CausalSdpaBackward as u32;
            let total_rows = dims.batch * dims.heads * dims.seq;
            let grid_x = grid_1d(total_rows, BLOCK_SIZE).unwrap_or(1);
            let mut params: [*mut c_void; 18] = [
                (&mut qp as *mut *mut c_void).cast(),
                (&mut kp as *mut *mut c_void).cast(),
                (&mut vp as *mut *mut c_void).cast(),
                (&mut op as *mut *mut c_void).cast(),
                (&mut lp as *mut *mut c_void).cast(),
                (&mut dop as *mut *mut c_void).cast(),
                (&mut dqp as *mut *mut c_void).cast(),
                (&mut dkp as *mut *mut c_void).cast(),
                (&mut dvp as *mut *mut c_void).cast(),
                (&mut b as *mut u32).cast(),
                (&mut nh as *mut u32).cast(),
                (&mut nkvh as *mut u32).cast(),
                (&mut seq as *mut u32).cast(),
                (&mut hd as *mut u32).cast(),
                (&mut win as *mut u32).cast(),
                (&mut scale as *mut f32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_causal_sdpa_backward`.
            unsafe {
                self.ctx.launch(
                    "ojas_causal_sdpa_backward",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut params,
                )?;
            }
            Ok((dq, dk, dv))
        }
    }

    fn per_head_sigmoid_gate_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
    ) -> Result<Tensor, OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (input, weight, bias, attn_out);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let dims = per_head_sigmoid_gate_forward_dims(input, weight, bias, attn_out)?;
            // Compute gate_logits = input @ weight^T, then add bias via broadcast on host/device.
            let logits = self.linear_forward(input, weight)?;
            let bias_host = self.download(bias)?;
            let mut logits_host = self.download(&logits)?.to_f32_vec()?;
            let bvals = bias_host.f32_slice()?;
            for row in logits_host.chunks_exact_mut(dims.heads) {
                for (v, &bv) in row.iter_mut().zip(bvals) {
                    *v += bv;
                }
            }
            let gl_host = Tensor::from_f32(&logits_host, logits.shape(), &self.budget)?;
            let gl_dev = self.upload(&gl_host)?;
            let out = self.alloc_tensor(attn_out.shape(), DType::F32)?;
            let mut glp = self.ptr_of("per_head_sigmoid_gate_forward", &gl_dev)?;
            let mut ap = self.ptr_of("per_head_sigmoid_gate_forward", attn_out)?;
            let mut op = self.ptr_of("per_head_sigmoid_gate_forward", &out)?;
            let mut b = 1u32;
            let mut s = Self::u32_count("per_head_sigmoid_gate_forward", dims.rows)?;
            let mut h = Self::u32_count("per_head_sigmoid_gate_forward", dims.heads)?;
            let mut d = Self::u32_count("per_head_sigmoid_gate_forward", dims.head_dim)?;
            let mut fw = self.ctx.fault_word_ptr();
            let mut bit = FaultOp::PerHeadSigmoidGateForward as u32;
            let grid_x = grid_1d(Self::numel(attn_out), BLOCK_SIZE).unwrap_or(1);
            let mut params: [*mut c_void; 9] = [
                (&mut glp as *mut *mut c_void).cast(),
                (&mut ap as *mut *mut c_void).cast(),
                (&mut op as *mut *mut c_void).cast(),
                (&mut b as *mut u32).cast(),
                (&mut s as *mut u32).cast(),
                (&mut h as *mut u32).cast(),
                (&mut d as *mut u32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_per_head_sigmoid_gate_forward`.
            unsafe {
                self.ctx.launch(
                    "ojas_per_head_sigmoid_gate_forward",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut params,
                )?;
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
        #[cfg(not(feature = "hip"))]
        {
            let _ = (input, weight, bias, attn_out, grad_output);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let dims =
                per_head_sigmoid_gate_backward_dims(input, weight, bias, attn_out, grad_output)?;
            let logits = self.linear_forward(input, weight)?;
            let bias_host = self.download(bias)?;
            let mut logits_host = self.download(&logits)?.to_f32_vec()?;
            let bvals = bias_host.f32_slice()?;
            for row in logits_host.chunks_exact_mut(dims.heads) {
                for (v, &bv) in row.iter_mut().zip(bvals) {
                    *v += bv;
                }
            }
            let gl_dev = self.upload(&Tensor::from_f32(
                &logits_host,
                logits.shape(),
                &self.budget,
            )?)?;
            let d_attn = self.alloc_tensor(attn_out.shape(), DType::F32)?;
            let d_gl = self.alloc_tensor(logits.shape(), DType::F32)?;
            let mut glp = self.ptr_of("per_head_sigmoid_gate_backward", &gl_dev)?;
            let mut ap = self.ptr_of("per_head_sigmoid_gate_backward", attn_out)?;
            let mut dop = self.ptr_of("per_head_sigmoid_gate_backward", grad_output)?;
            let mut dap = self.ptr_of("per_head_sigmoid_gate_backward", &d_attn)?;
            let mut dglp = self.ptr_of("per_head_sigmoid_gate_backward", &d_gl)?;
            let mut b = 1u32;
            let mut s = Self::u32_count("per_head_sigmoid_gate_backward", dims.rows)?;
            let mut h = Self::u32_count("per_head_sigmoid_gate_backward", dims.heads)?;
            let mut d = Self::u32_count("per_head_sigmoid_gate_backward", dims.head_dim)?;
            let mut fw = self.ctx.fault_word_ptr();
            let mut bit = FaultOp::PerHeadSigmoidGateBackward as u32;
            let grid_x = grid_1d(dims.rows * dims.heads, BLOCK_SIZE).unwrap_or(1);
            let mut params: [*mut c_void; 11] = [
                (&mut glp as *mut *mut c_void).cast(),
                (&mut ap as *mut *mut c_void).cast(),
                (&mut dop as *mut *mut c_void).cast(),
                (&mut dap as *mut *mut c_void).cast(),
                (&mut dglp as *mut *mut c_void).cast(),
                (&mut b as *mut u32).cast(),
                (&mut s as *mut u32).cast(),
                (&mut h as *mut u32).cast(),
                (&mut d as *mut u32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_per_head_sigmoid_gate_backward`.
            unsafe {
                self.ctx.launch(
                    "ojas_per_head_sigmoid_gate_backward",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut params,
                )?;
            }
            let (d_input, d_weight) = self.linear_backward(input, weight, &d_gl)?;
            let d_gl_host = self.download(&d_gl)?.to_f32_vec()?;
            let mut d_bias_vec = vec![0.0f64; dims.heads];
            for row in d_gl_host.chunks_exact(dims.heads) {
                for (acc, &g) in d_bias_vec.iter_mut().zip(row) {
                    *acc += f64::from(g);
                }
            }
            let d_bias_f32: Vec<f32> = d_bias_vec.into_iter().map(|v| v as f32).collect();
            let d_bias =
                self.upload(&Tensor::from_f32(&d_bias_f32, bias.shape(), &self.budget)?)?;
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
        #[cfg(not(feature = "hip"))]
        {
            let _ = (value, value0, lambda);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let n = value_residual_blend_forward_dims(value, value0, lambda)?;
            let out = self.alloc_tensor(value.shape(), DType::F32)?;
            let mut vp = self.ptr_of("value_residual_blend_forward", value)?;
            let mut v0p = self.ptr_of("value_residual_blend_forward", value0)?;
            let mut lp = self.ptr_of("value_residual_blend_forward", lambda)?;
            let mut op = self.ptr_of("value_residual_blend_forward", &out)?;
            let mut b = 1u32;
            let mut h = 1u32;
            let mut s = 1u32;
            let mut d = Self::u32_count("value_residual_blend_forward", n)?;
            let mut fw = self.ctx.fault_word_ptr();
            let mut bit = FaultOp::ValueResidualBlendForward as u32;
            let grid_x = grid_1d(Self::numel(value), BLOCK_SIZE).unwrap_or(1);
            let mut params: [*mut c_void; 10] = [
                (&mut vp as *mut *mut c_void).cast(),
                (&mut v0p as *mut *mut c_void).cast(),
                (&mut lp as *mut *mut c_void).cast(),
                (&mut op as *mut *mut c_void).cast(),
                (&mut b as *mut u32).cast(),
                (&mut h as *mut u32).cast(),
                (&mut s as *mut u32).cast(),
                (&mut d as *mut u32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_value_residual_blend_forward`.
            unsafe {
                self.ctx.launch(
                    "ojas_value_residual_blend_forward",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut params,
                )?;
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
        #[cfg(not(feature = "hip"))]
        {
            let _ = (value, value0, lambda, grad_output);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let n = value_residual_blend_backward_dims(value, value0, lambda, grad_output)?;
            let dv = self.alloc_tensor(value.shape(), DType::F32)?;
            let dv0 = self.alloc_tensor(value0.shape(), DType::F32)?;
            let dlam = self.alloc_tensor(lambda.shape(), DType::F32)?;
            let mut vp = self.ptr_of("value_residual_blend_backward", value)?;
            let mut v0p = self.ptr_of("value_residual_blend_backward", value0)?;
            let mut lp = self.ptr_of("value_residual_blend_backward", lambda)?;
            let mut dop = self.ptr_of("value_residual_blend_backward", grad_output)?;
            let mut dvp = self.ptr_of("value_residual_blend_backward", &dv)?;
            let mut dv0p = self.ptr_of("value_residual_blend_backward", &dv0)?;
            let mut dlamp = self.ptr_of("value_residual_blend_backward", &dlam)?;
            let mut b = 1u32;
            let mut h = 1u32;
            let mut s = 1u32;
            let mut d = Self::u32_count("value_residual_blend_backward", n)?;
            let mut fw = self.ctx.fault_word_ptr();
            let mut bit = FaultOp::ValueResidualBlendBackward as u32;
            let grid_v = grid_1d(n, BLOCK_SIZE).unwrap_or(1);
            let mut params_v: [*mut c_void; 10] = [
                (&mut lp as *mut *mut c_void).cast(),
                (&mut dop as *mut *mut c_void).cast(),
                (&mut dvp as *mut *mut c_void).cast(),
                (&mut dv0p as *mut *mut c_void).cast(),
                (&mut b as *mut u32).cast(),
                (&mut h as *mut u32).cast(),
                (&mut s as *mut u32).cast(),
                (&mut d as *mut u32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_value_residual_blend_backward_v`.
            unsafe {
                self.ctx.launch(
                    "ojas_value_residual_blend_backward_v",
                    (grid_v, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut params_v,
                )?;
            }
            let grid_l = 1u32;
            let mut params_l: [*mut c_void; 10] = [
                (&mut vp as *mut *mut c_void).cast(),
                (&mut v0p as *mut *mut c_void).cast(),
                (&mut dop as *mut *mut c_void).cast(),
                (&mut dlamp as *mut *mut c_void).cast(),
                (&mut b as *mut u32).cast(),
                (&mut h as *mut u32).cast(),
                (&mut s as *mut u32).cast(),
                (&mut d as *mut u32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_value_residual_blend_backward_lambda`.
            unsafe {
                self.ctx.launch(
                    "ojas_value_residual_blend_backward_lambda",
                    (grid_l, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut params_l,
                )?;
            }
            Ok(ValueResidualGrad {
                value: dv,
                value0: dv0,
                lambda: dlam,
            })
        }
    }

    fn cross_entropy_mean_forward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (logits, targets, ignore_index);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let ce = cross_entropy_mean_forward_dims(logits, targets)?;
            let (rows, vocab) = (ce.rows, ce.vocab);
            let valid = self.count_valid_targets(
                "cross_entropy_mean_forward",
                targets,
                vocab,
                ignore_index,
            )?;
            if valid == 0 {
                let z = Tensor::from_f32(&[0.0], &[1], &self.budget)?;
                return self.upload(&z);
            }
            let row_losses = self.alloc_tensor(&[rows], DType::F32)?;
            let mut lp = self.ptr_of("cross_entropy_mean_forward", logits)?;
            let mut tp = self.ptr_of("cross_entropy_mean_forward", targets)?;
            let mut rlp = self.ptr_of("cross_entropy_mean_forward", &row_losses)?;
            let mut r = Self::u32_count("cross_entropy_mean_forward", rows)?;
            let mut v = Self::u32_count("cross_entropy_mean_forward", vocab)?;
            let mut ign = ignore_index.unwrap_or(u32::MAX);
            let mut fw = self.ctx.fault_word_ptr();
            let mut bit = FaultOp::CrossEntropyForward as u32;
            let grid_x = grid_1d(rows, BLOCK_SIZE).unwrap_or(1);
            let mut params: [*mut c_void; 8] = [
                (&mut lp as *mut *mut c_void).cast(),
                (&mut tp as *mut *mut c_void).cast(),
                (&mut rlp as *mut *mut c_void).cast(),
                (&mut r as *mut u32).cast(),
                (&mut v as *mut u32).cast(),
                (&mut ign as *mut u32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_cross_entropy_mean_forward`.
            unsafe {
                self.ctx.launch(
                    "ojas_cross_entropy_mean_forward",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut params,
                )?;
            }
            let host_losses = self.download(&row_losses)?.to_f32_vec()?;
            let sum: f64 = host_losses.iter().map(|&x| f64::from(x)).sum();
            let mean = (sum / valid as f64) as f32;
            let scalar = Tensor::from_f32(&[mean], &[1], &self.budget)?;
            self.upload(&scalar)
        }
    }

    fn cross_entropy_mean_backward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (logits, targets, ignore_index);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let ce = cross_entropy_mean_backward_dims(logits, targets)?;
            let (rows, vocab) = (ce.rows, ce.vocab);
            let valid = self.count_valid_targets(
                "cross_entropy_mean_backward",
                targets,
                vocab,
                ignore_index,
            )?;
            let dlogits = self.alloc_tensor(logits.shape(), DType::F32)?;
            if valid == 0 {
                return Ok(dlogits);
            }
            let mut lp = self.ptr_of("cross_entropy_mean_backward", logits)?;
            let mut tp = self.ptr_of("cross_entropy_mean_backward", targets)?;
            let mut dlp = self.ptr_of("cross_entropy_mean_backward", &dlogits)?;
            let mut r = Self::u32_count("cross_entropy_mean_backward", rows)?;
            let mut v = Self::u32_count("cross_entropy_mean_backward", vocab)?;
            let mut ign = ignore_index.unwrap_or(u32::MAX);
            let mut inv_valid = 1.0f32 / (valid as f32);
            let mut fw = self.ctx.fault_word_ptr();
            let mut bit = FaultOp::CrossEntropyBackward as u32;
            let grid_x = grid_1d(rows, BLOCK_SIZE).unwrap_or(1);
            let mut params: [*mut c_void; 9] = [
                (&mut lp as *mut *mut c_void).cast(),
                (&mut tp as *mut *mut c_void).cast(),
                (&mut dlp as *mut *mut c_void).cast(),
                (&mut r as *mut u32).cast(),
                (&mut v as *mut u32).cast(),
                (&mut ign as *mut u32).cast(),
                (&mut inv_valid as *mut f32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_cross_entropy_mean_backward`.
            unsafe {
                self.ctx.launch(
                    "ojas_cross_entropy_mean_backward",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut params,
                )?;
            }
            Ok(dlogits)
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
        #[cfg(not(feature = "hip"))]
        {
            let _ = (input, weight, targets, ignore_index, chunk, grads);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let _dims = linear_ce_dims(input, weight, targets, chunk)?;
            let logits = self.linear_forward(input, weight)?;
            let loss = self.cross_entropy_mean_forward(&logits, targets, ignore_index)?;
            let (grad_input, grad_weight) = if !grads.input && !grads.weight {
                (None, None)
            } else {
                let dl = self.cross_entropy_mean_backward(&logits, targets, ignore_index)?;
                if grads.input && grads.weight {
                    let (dx, dw) = self.linear_backward(input, weight, &dl)?;
                    (Some(dx), Some(dw))
                } else if grads.input {
                    let dx = self.linear_backward_input(input, weight, &dl)?;
                    (Some(dx), None)
                } else {
                    let (_dx, dw) = self.linear_backward(input, weight, &dl)?;
                    (None, Some(dw))
                }
            };
            Ok(LinearCe {
                loss,
                grad_input,
                grad_weight,
            })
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
        #[cfg(not(feature = "hip"))]
        {
            let _ = (q, k_cache, v_cache, kv_len, window);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let dims = cached_attention_dims(q, k_cache, v_cache, kv_len, window)?;
            let out = self.alloc_tensor(q.shape(), DType::F32)?;
            let mut qp = self.ptr_of("cached_attention_forward", q)?;
            let mut kp = self.ptr_of("cached_attention_forward", k_cache)?;
            let mut vp = self.ptr_of("cached_attention_forward", v_cache)?;
            let mut op = self.ptr_of("cached_attention_forward", &out)?;
            let mut b = Self::u32_count("cached_attention_forward", dims.batch)?;
            let mut nh = Self::u32_count("cached_attention_forward", dims.heads)?;
            let mut nkvh = Self::u32_count("cached_attention_forward", dims.kv_heads)?;
            let mut ql = Self::u32_count("cached_attention_forward", dims.new)?;
            let mut kvl = Self::u32_count("cached_attention_forward", kv_len)?;
            let mut cap = Self::u32_count("cached_attention_forward", dims.capacity)?;
            let mut hd = Self::u32_count("cached_attention_forward", dims.head_dim)?;
            let mut pos = Self::u32_count("cached_attention_forward", kv_len - dims.new)?;
            let mut win = Self::u32_count("cached_attention_forward", window.unwrap_or(0))?;
            let mut scale = sdpa_scale(hd)?;
            let mut fw = self.ctx.fault_word_ptr();
            let mut bit = FaultOp::CachedAttentionForward as u32;
            let total_rows = dims.batch * dims.heads * dims.new;
            let grid_x = grid_1d(total_rows, BLOCK_SIZE).unwrap_or(1);
            let mut params: [*mut c_void; 16] = [
                (&mut qp as *mut *mut c_void).cast(),
                (&mut kp as *mut *mut c_void).cast(),
                (&mut vp as *mut *mut c_void).cast(),
                (&mut op as *mut *mut c_void).cast(),
                (&mut b as *mut u32).cast(),
                (&mut nh as *mut u32).cast(),
                (&mut nkvh as *mut u32).cast(),
                (&mut ql as *mut u32).cast(),
                (&mut kvl as *mut u32).cast(),
                (&mut cap as *mut u32).cast(),
                (&mut hd as *mut u32).cast(),
                (&mut pos as *mut u32).cast(),
                (&mut win as *mut u32).cast(),
                (&mut scale as *mut f32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_cached_attention_forward`.
            unsafe {
                self.ctx.launch(
                    "ojas_cached_attention_forward",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut params,
                )?;
            }
            Ok(out)
        }
    }

    fn kv_cache_write(&self, cache: &mut Tensor, src: &Tensor, at: usize) -> Result<(), OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (cache, src, at);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let dims = kv_cache_write_dims(cache, src, at)?;
            let mut cp = self.ptr_mut_of("kv_cache_write", cache)?;
            let mut sp = self.ptr_of("kv_cache_write", src)?;
            let mut bkv = Self::u32_count("kv_cache_write", dims.batch * dims.kv_heads)?;
            let mut cap = Self::u32_count("kv_cache_write", dims.capacity)?;
            let mut sl = Self::u32_count("kv_cache_write", dims.new)?;
            let mut hd = Self::u32_count("kv_cache_write", dims.head_dim)?;
            let mut atu = Self::u32_count("kv_cache_write", at)?;
            let grid_x = grid_1d(
                dims.batch * dims.kv_heads * dims.new * dims.head_dim,
                BLOCK_SIZE,
            )
            .unwrap_or(1);
            let mut params: [*mut c_void; 7] = [
                (&mut cp as *mut *mut c_void).cast(),
                (&mut sp as *mut *mut c_void).cast(),
                (&mut bkv as *mut u32).cast(),
                (&mut cap as *mut u32).cast(),
                (&mut sl as *mut u32).cast(),
                (&mut hd as *mut u32).cast(),
                (&mut atu as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_kv_cache_write`.
            unsafe {
                self.ctx.launch(
                    "ojas_kv_cache_write",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut params,
                )
            }
        }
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
        #[cfg(not(feature = "hip"))]
        {
            let _ = (param, grad, moment1, moment2, step, config);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            adamw_step_dims(param, grad, moment1, moment2)?;
            let scalars = AdamWScalars::new(config, step)?;
            self.sync()?;
            let n_usize = Self::numel(param);
            let mut pp = self.ptr_mut_of("adamw_step", param)?;
            let mut gp = self.ptr_of("adamw_step", grad)?;
            let mut m1p = self.ptr_mut_of("adamw_step", moment1)?;
            let mut m2p = self.ptr_mut_of("adamw_step", moment2)?;
            let mut n = Self::u32_count("adamw_step", n_usize)?;
            let step_fault = HipBuffer::alloc_zeroed(Arc::clone(&self.ctx), 4)?;
            let mut sfp = step_fault.dev_ptr();
            let grid_x = grid_1d(n_usize, BLOCK_SIZE).unwrap_or(1);
            let mut check_params: [*mut c_void; 6] = [
                (&mut pp as *mut *mut c_void).cast(),
                (&mut gp as *mut *mut c_void).cast(),
                (&mut m1p as *mut *mut c_void).cast(),
                (&mut m2p as *mut *mut c_void).cast(),
                (&mut n as *mut u32).cast(),
                (&mut sfp as *mut *mut c_void).cast(),
            ];
            // SAFETY: parameter types match `ojas_adamw_check_finite`.
            unsafe {
                self.ctx.launch(
                    "ojas_adamw_check_finite",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut check_params,
                )?;
            }
            let mut lr = config.lr as f32;
            let mut b1 = config.beta1 as f32;
            let mut b2 = config.beta2 as f32;
            let mut eps = config.eps as f32;
            let mut wd = config.weight_decay as f32;
            let mut inv_bc1 = (1.0 / scalars.bc1) as f32;
            let mut inv_bc2 = (1.0 / scalars.bc2) as f32;
            let mut fw = self.ctx.fault_word_ptr();
            let mut bit = FaultOp::Optimizer as u32;
            let mut apply_params: [*mut c_void; 15] = [
                (&mut pp as *mut *mut c_void).cast(),
                (&mut gp as *mut *mut c_void).cast(),
                (&mut m1p as *mut *mut c_void).cast(),
                (&mut m2p as *mut *mut c_void).cast(),
                (&mut n as *mut u32).cast(),
                (&mut lr as *mut f32).cast(),
                (&mut b1 as *mut f32).cast(),
                (&mut b2 as *mut f32).cast(),
                (&mut eps as *mut f32).cast(),
                (&mut wd as *mut f32).cast(),
                (&mut inv_bc1 as *mut f32).cast(),
                (&mut inv_bc2 as *mut f32).cast(),
                (&mut sfp as *mut *mut c_void).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_adamw_apply`.
            unsafe {
                self.ctx.launch(
                    "ojas_adamw_apply",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut apply_params,
                )?;
            }
            self.ctx.sync_and_check_faults()?;
            Ok(())
        }
    }

    fn muon_ns5_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        momentum: &mut Tensor,
        config: MuonNs5Config,
    ) -> Result<(), OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = (param, grad, momentum, config);
            hip_uncompiled!(self)
        }
        #[cfg(feature = "hip")]
        {
            let dims = muon_ns5_step_dims(param, grad, momentum)?;
            let (rows, cols) = (dims.rows, dims.cols);
            if !config.lr.is_finite()
                || !config.momentum.is_finite()
                || !config.weight_decay.is_finite()
            {
                return Err(OjasError::NonFinite {
                    op: "muon_ns5_step",
                });
            }
            let n_usize = rows * cols;
            let x_buf = self.alloc_tensor(&[rows, cols], DType::F32)?;
            let mut mp = self.ptr_mut_of("muon_ns5_step", momentum)?;
            let mut gp = self.ptr_of("muon_ns5_step", grad)?;
            let mut xp = self.ptr_of("muon_ns5_step", &x_buf)?;
            let mut n = Self::u32_count("muon_ns5_step", n_usize)?;
            let mut beta = config.momentum as f32;
            let mut nesterov: i32 = i32::from(config.nesterov);
            let mut fw = self.ctx.fault_word_ptr();
            let mut bit = FaultOp::Optimizer as u32;
            let grid_x = grid_1d(n_usize, BLOCK_SIZE).unwrap_or(1);
            let mut mom_params: [*mut c_void; 8] = [
                (&mut mp as *mut *mut c_void).cast(),
                (&mut gp as *mut *mut c_void).cast(),
                (&mut xp as *mut *mut c_void).cast(),
                (&mut n as *mut u32).cast(),
                (&mut beta as *mut f32).cast(),
                (&mut nesterov as *mut i32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_muon_momentum_update`.
            unsafe {
                self.ctx.launch(
                    "ojas_muon_momentum_update",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut mom_params,
                )?;
            }
            // Normalize X by Frobenius norm + MUON_NS_EPS.
            let mut x_mut = x_buf;
            let x_norm = self.clip_grad_norm(std::slice::from_mut(&mut x_mut), f32::MAX)?;
            let inv_norm = (1.0f64 / (f64::from(x_norm) + MUON_NS_EPS)) as f32;
            self.scale_grad(&mut x_mut, inv_norm)?;

            // 5 Newton-Schulz iterations using rocBLAS SGEMM.
            let a_mat = self.alloc_tensor(&[rows, rows], DType::F32)?;
            let a2_mat = self.alloc_tensor(&[rows, rows], DType::F32)?;
            let b_mat = self.alloc_tensor(&[rows, rows], DType::F32)?;
            let next_x = self.alloc_tensor(&[rows, cols], DType::F32)?;

            let mut cur = x_mut;
            let mut nxt = next_x;
            for _ in 0..5 {
                let cx = self.ptr_of("muon_ns5_step", &cur)?.cast::<f32>();
                let ap = self.ptr_of("muon_ns5_step", &a_mat)?.cast::<f32>();
                let a2p = self.ptr_of("muon_ns5_step", &a2_mat)?.cast::<f32>();
                let bp = self.ptr_of("muon_ns5_step", &b_mat)?.cast::<f32>();
                let nxp = self.ptr_of("muon_ns5_step", &nxt)?.cast::<f32>();
                // A = X @ X^T
                self.ctx.sgemm_row_major(
                    false, true, rows, rows, cols, 1.0, cx, cols, cx, cols, 0.0, ap, rows,
                )?;
                // A2 = A @ A
                self.ctx.sgemm_row_major(
                    false, false, rows, rows, rows, 1.0, ap, rows, ap, rows, 0.0, a2p, rows,
                )?;
                // B = b*A + c*A2
                let mut ap_v = ap.cast::<c_void>();
                let mut a2p_v = a2p.cast::<c_void>();
                let mut bp_v = bp.cast::<c_void>();
                let mut rr = Self::u32_count("muon_ns5_step", rows * rows)?;
                let mut cb = MUON_NS5_B as f32;
                let mut cc = MUON_NS5_C as f32;
                let grid_rr = grid_1d(rows * rows, BLOCK_SIZE).unwrap_or(1);
                let mut poly_params: [*mut c_void; 6] = [
                    (&mut ap_v as *mut *mut c_void).cast(),
                    (&mut a2p_v as *mut *mut c_void).cast(),
                    (&mut bp_v as *mut *mut c_void).cast(),
                    (&mut rr as *mut u32).cast(),
                    (&mut cb as *mut f32).cast(),
                    (&mut cc as *mut f32).cast(),
                ];
                // SAFETY: parameter types match `ojas_muon_ns5_poly`.
                unsafe {
                    self.ctx.launch(
                        "ojas_muon_ns5_poly",
                        (grid_rr, 1, 1),
                        (BLOCK_SIZE, 1, 1),
                        &mut poly_params,
                    )?;
                }
                // nxt = a * cur + B @ cur
                self.ctx
                    .copy_d2d(nxp.cast::<c_void>(), cx.cast::<c_void>(), n_usize * 4)?;
                self.ctx.sgemm_row_major(
                    false,
                    false,
                    rows,
                    cols,
                    rows,
                    1.0,
                    bp,
                    rows,
                    cx,
                    cols,
                    MUON_NS5_A as f32,
                    nxp,
                    cols,
                )?;
                std::mem::swap(&mut cur, &mut nxt);
            }

            let aspect = (rows as f64 / cols as f64).max(1.0).sqrt();
            let eff_lr = (config.lr * aspect) as f32;
            let mut pp = self.ptr_mut_of("muon_ns5_step", param)?;
            let mut op = self.ptr_of("muon_ns5_step", &cur)?;
            let mut lr = eff_lr;
            let mut wd = config.weight_decay as f32;
            let mut apply_params: [*mut c_void; 7] = [
                (&mut pp as *mut *mut c_void).cast(),
                (&mut op as *mut *mut c_void).cast(),
                (&mut n as *mut u32).cast(),
                (&mut lr as *mut f32).cast(),
                (&mut wd as *mut f32).cast(),
                (&mut fw as *mut *mut c_void).cast(),
                (&mut bit as *mut u32).cast(),
            ];
            // SAFETY: parameter types match `ojas_muon_apply`.
            unsafe {
                self.ctx.launch(
                    "ojas_muon_apply",
                    (grid_x, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    &mut apply_params,
                )?;
            }
            self.ctx.sync_and_check_faults()?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_core::BACKEND_OP_METHODS;
    #[cfg(feature = "hip")]
    use ojas_device::{Device, MemoryProbe};
    use std::collections::BTreeSet;

    #[test]
    fn hip_capabilities_are_valid_and_include_native_backend_int() {
        let caps = HipBackend::CAPABILITIES;
        assert!(caps.exact_ops.is_empty());
        let known: BTreeSet<&str> = BACKEND_OP_METHODS.iter().copied().collect();
        let mut seen = BTreeSet::new();
        for &op in caps.supported_ops {
            assert!(known.contains(op), "unknown op in HIP_SUPPORTED_OPS: {op}");
            assert!(seen.insert(op), "duplicate op in HIP_SUPPORTED_OPS: {op}");
        }
        // Native BackendInt overrides must be declared.
        assert!(caps.supports("argmax_rows"));
        assert!(caps.supports("topk_rows"));
        // Core nanolab GPT ops must be declared.
        for req in [
            "embedding_forward",
            "embedding_backward",
            "linear_forward",
            "linear_backward",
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
            "silu_forward",
            "silu_backward",
            "mul_forward",
            "mul_backward",
            "residual_add_forward",
            "residual_add_backward",
            "cross_entropy_mean_forward",
            "cross_entropy_mean_backward",
            "clip_grad_norm",
            "adamw_step",
            "muon_ns5_step",
            "cached_attention_forward",
            "kv_cache_write",
        ] {
            assert!(caps.supports(req), "missing nanolab op {req}");
        }
    }

    #[cfg(not(feature = "hip"))]
    #[test]
    fn default_build_hip_backend_open_fails_closed_with_not_compiled() {
        let err = HipBackend::open(Budget::new(1 << 20)).unwrap_err();
        assert_eq!(err, DeviceError::NotCompiled { kind: Device::Hip });
    }

    #[cfg(feature = "hip")]
    #[test]
    fn hip_feature_open_fails_closed_without_rocm_never_falls_back_to_cpu() {
        match HipBackend::open(Budget::new(1 << 20)) {
            Ok(backend) => {
                // On an AMD ROCm host, verify BackendId and MemoryProbe.
                assert_eq!(backend.id(), BackendId::Hip);
                let mem = backend.memory().expect("hip memory probe");
                assert_eq!(mem.kind(), Device::Hip);
            }
            Err(DeviceError::NoDevice {
                kind: Device::Hip, ..
            }) => {}
            Err(other) => panic!("unexpected HIP open error: {other}"),
        }
    }
}
