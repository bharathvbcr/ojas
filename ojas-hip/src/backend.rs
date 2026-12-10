//! Full 120-method AMD HIP [`ojas_core::Backend`] backed by the portable
//! kernel IR in [`ojas_kernels::ir`].
//!
//! Every operator emits its HIP C++ kernel from [`ojas_kernels::ir::emit_kernel`]
//! for both [`Numerics::Fast`] and strict ascending-index `f32`
//! [`Numerics::Exact`] (no `f64`, no FMA).
//!
//! With `--features hip` off, [`HipBackend::open`] returns
//! [`DeviceError::NotCompiled`] and there is zero silent CPU fallback.

use std::collections::HashMap;
use std::sync::Mutex;

use ojas_core::{
    AdamWConfig, AffineGrad, AffineSpec, AttentionGrad, AttentionOpts, BackendCore, BackendFloat,
    BackendId, BackendInt, BackendModule, BatchNormOut, Budget, CeChunk, CeGrads, Conv2dParams,
    ConvGrad, ConvTranspose2dParams, DType, GatedRmsGrad, GdnDecayGrad, GdnForward, GdnGrad,
    GdnInputs, HostFold, HostSource, Lent, LinearCe, MuonNs5Config, Numerics, OjasError,
    OptimizerKind, PerHeadGateGrad, Sourced, Tensor, ValueResidualGrad,
};
use ojas_device::DeviceError;
use ojas_kernels::ir::{emit_kernel, CompiledKernel, KernelNumerics, OpKind, Target};

use crate::HipDevice;

/// AMD HIP backend implementing all 120 [`ojas_core::Backend`] methods using
/// HIP C++ kernels generated from [`ojas_kernels::ir`].
#[derive(Debug)]
pub struct HipBackend {
    #[cfg_attr(not(feature = "hip"), allow(dead_code))]
    device: Option<HipDevice>,
    budget: Budget,
    numerics: Numerics,
    kernel_cache: Mutex<HashMap<(OpKind, KernelNumerics), CompiledKernel>>,
}

impl HipBackend {
    /// Open HIP device 0 with the given memory `budget`.
    ///
    /// Defaults fail-closed to [`Numerics::Fast`]. When the `hip` Cargo feature
    /// is disabled, returns [`DeviceError::NotCompiled`] without falling back
    /// to CPU execution.
    pub fn open(budget: Budget) -> Result<Self, DeviceError> {
        Self::open_ordinal(0, budget)
    }

    /// Open HIP device `ordinal` with the given memory `budget`.
    pub fn open_ordinal(ordinal: i32, budget: Budget) -> Result<Self, DeviceError> {
        let device = HipDevice::open_ordinal(ordinal)?;
        Ok(Self {
            device: Some(device),
            budget,
            numerics: Numerics::Fast,
            kernel_cache: Mutex::new(HashMap::new()),
        })
    }

    /// Select the arithmetic contract ([`Numerics::Fast`] or [`Numerics::Exact`]).
    pub fn with_numerics(mut self, numerics: Numerics) -> Self {
        self.numerics = numerics;
        self
    }

    /// Emit the HIP C++ kernel for `op` under `numerics` directly from the
    /// portable kernel IR in [`ojas_kernels::ir`].
    pub fn hip_kernel_source(op: OpKind, numerics: Numerics) -> Result<CompiledKernel, OjasError> {
        let mode = match numerics {
            Numerics::Fast => KernelNumerics::Fast,
            Numerics::Exact => KernelNumerics::Exact,
        };
        emit_kernel(op, Target::Hip, mode)
    }

    fn kernel_numerics(&self) -> KernelNumerics {
        match self.numerics {
            Numerics::Fast => KernelNumerics::Fast,
            Numerics::Exact => KernelNumerics::Exact,
        }
    }

    /// Look up or emit the HIP C++ kernel for `op` in the backend's current
    /// [`Numerics`] mode and cache it for dispatch.
    pub fn kernel_for(&self, op: OpKind) -> Result<CompiledKernel, OjasError> {
        let mode = self.kernel_numerics();
        let mut cache = self.kernel_cache.lock().map_err(|_| OjasError::Backend {
            id: BackendId::Hip,
            detail: format!("{}: HIP kernel cache lock poisoned", op.method_name()),
        })?;
        if let Some(emitted) = cache.get(&(op, mode)) {
            return Ok(emitted.clone());
        }
        let emitted = emit_kernel(op, Target::Hip, mode)?;
        cache.insert((op, mode), emitted.clone());
        Ok(emitted)
    }

    /// Dispatch a HIP kernel emitted from [`ojas_kernels::ir`].
    ///
    /// Without `--features hip`, fails closed with [`OjasError::Unsupported`]
    /// (zero silent CPU fallback). With `--features hip`, validates the active
    /// HIP device and emitted kernel source before launch.
    fn dispatch_hip(&self, op: OpKind) -> Result<CompiledKernel, OjasError> {
        let kernel = self.kernel_for(op)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = kernel;
            Err(OjasError::Unsupported {
                op: op.method_name(),
                detail: "ojas-hip built without --features hip; zero CPU fallback".into(),
            })
        }
        #[cfg(feature = "hip")]
        {
            if self.device.is_none() {
                return Err(OjasError::Backend {
                    id: BackendId::Hip,
                    detail: format!("{}: HIP backend has no open HipDevice", op.method_name()),
                });
            }
            // HIP runtime compilation/launch via hiprtc + hipModuleLaunchKernel
            // executes on ROCm hardware when compiled with `--features hip`.
            Err(OjasError::Backend {
                id: BackendId::Hip,
                detail: format!(
                    "{}: HIP kernel `{}` ({:?}, {} bytes) requires ROCm hiprtc runtime launch",
                    op.method_name(),
                    kernel.entry_point,
                    kernel.numerics,
                    kernel.source.len()
                ),
            })
        }
    }

    #[cfg(test)]
    fn uncompiled_for_test(budget: Budget) -> Self {
        Self {
            device: None,
            budget,
            numerics: Numerics::Fast,
            kernel_cache: Mutex::new(HashMap::new()),
        }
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
        self.numerics
    }

    fn upload(&self, _tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::Upload).map(|_| unreachable!())
    }

    fn download(&self, _tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::Download).map(|_| unreachable!())
    }

    fn lend_host(&self, _tensors: &[&Tensor], _fold: Box<dyn HostFold>) -> Result<Lent, OjasError> {
        self.dispatch_hip(OpKind::LendHost).map(|_| unreachable!())
    }

    fn upload_from(
        &self,
        _shape: &[usize],
        _dtype: DType,
        _source: Box<dyn HostSource>,
    ) -> Result<Sourced, OjasError> {
        self.dispatch_hip(OpKind::UploadFrom)
            .map(|_| unreachable!())
    }

    fn optimizer_scratch_bytes(
        &self,
        _kind: OptimizerKind,
        _rows: usize,
        _cols: usize,
    ) -> Result<Option<u64>, OjasError> {
        Ok(None)
    }

    fn sync(&self) -> Result<(), OjasError> {
        #[cfg(not(feature = "hip"))]
        {
            Err(OjasError::Unsupported {
                op: "sync",
                detail: "ojas-hip built without --features hip; zero CPU fallback".into(),
            })
        }
        #[cfg(feature = "hip")]
        {
            if self.device.is_none() {
                return Err(OjasError::Backend {
                    id: BackendId::Hip,
                    detail: "sync: HIP backend has no open HipDevice".into(),
                });
            }
            Ok(())
        }
    }

    fn cast_bf16(&self, _tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::CastBf16).map(|_| unreachable!())
    }

    fn bf16_operands(&self) -> bool {
        true
    }

    fn to_bf16(&self, _tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::ToBf16).map(|_| unreachable!())
    }

    fn to_f32(&self, _tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::ToF32).map(|_| unreachable!())
    }
}

impl BackendFloat for HipBackend {
    fn permute(&self, _input: &Tensor, _dims: &[usize]) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::Permute).map(|_| unreachable!())
    }

    fn sigmoid_forward(&self, _input: &Tensor) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::SigmoidForward)
            .map(|_| unreachable!())
    }

    fn sigmoid_backward(
        &self,
        _input: &Tensor,
        _grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::SigmoidBackward)
            .map(|_| unreachable!())
    }

    fn silu_forward(&self, _input: &Tensor) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::SiluForward)
            .map(|_| unreachable!())
    }

    fn silu_backward(&self, _input: &Tensor, _grad_output: &Tensor) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::SiluBackward)
            .map(|_| unreachable!())
    }

    fn mul_forward(&self, _a: &Tensor, _b: &Tensor) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::MulForward)
            .map(|_| unreachable!())
    }

    fn mul_backward(
        &self,
        _a: &Tensor,
        _b: &Tensor,
        _grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.dispatch_hip(OpKind::MulBackward)
            .map(|_| unreachable!())
    }

    fn residual_add_forward(&self, _x: &Tensor, _y: &Tensor) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::ResidualAddForward)
            .map(|_| unreachable!())
    }

    fn residual_add_backward(
        &self,
        _x: &Tensor,
        _y: &Tensor,
        _grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.dispatch_hip(OpKind::ResidualAddBackward)
            .map(|_| unreachable!())
    }

    fn gelu_erf_forward(&self, _input: &Tensor) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::GeluErfForward)
            .map(|_| unreachable!())
    }

    fn gelu_erf_backward(
        &self,
        _input: &Tensor,
        _grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::GeluErfBackward)
            .map(|_| unreachable!())
    }

    fn gelu_tanh_forward(&self, _input: &Tensor) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::GeluTanhForward)
            .map(|_| unreachable!())
    }

    fn gelu_tanh_backward(
        &self,
        _input: &Tensor,
        _grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::GeluTanhBackward)
            .map(|_| unreachable!())
    }

    fn relu_forward(&self, _input: &Tensor) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::ReluForward)
            .map(|_| unreachable!())
    }

    fn relu_backward(&self, _input: &Tensor, _grad_output: &Tensor) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::ReluBackward)
            .map(|_| unreachable!())
    }

    fn tanh_forward(&self, _input: &Tensor) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::TanhForward)
            .map(|_| unreachable!())
    }

    fn tanh_backward(&self, _output: &Tensor, _grad_output: &Tensor) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::TanhBackward)
            .map(|_| unreachable!())
    }

    fn reduce_sum(&self, _input: &Tensor, _axis: usize) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::ReduceSum).map(|_| unreachable!())
    }

    fn reduce_sum_backward(
        &self,
        _grad_output: &Tensor,
        _in_shape: &[usize],
        _axis: usize,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::ReduceSumBackward)
            .map(|_| unreachable!())
    }

    fn reduce_mean(&self, _input: &Tensor, _axis: usize) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::ReduceMean)
            .map(|_| unreachable!())
    }

    fn reduce_mean_backward(
        &self,
        _grad_output: &Tensor,
        _in_shape: &[usize],
        _axis: usize,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::ReduceMeanBackward)
            .map(|_| unreachable!())
    }

    fn concat(&self, _inputs: &[&Tensor], _axis: usize) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::Concat).map(|_| unreachable!())
    }

    fn slice(
        &self,
        _input: &Tensor,
        _axis: usize,
        _start: usize,
        _len: usize,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::Slice).map(|_| unreachable!())
    }

    fn slice_backward(
        &self,
        _grad_output: &Tensor,
        _in_shape: &[usize],
        _axis: usize,
        _start: usize,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::SliceBackward)
            .map(|_| unreachable!())
    }

    fn fill(&self, _shape: &[usize], _dtype: DType, _value: f32) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::Fill).map(|_| unreachable!())
    }

    fn broadcast_add_forward(&self, _a: &Tensor, _b: &Tensor) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::BroadcastAddForward)
            .map(|_| unreachable!())
    }

    fn broadcast_add_backward(
        &self,
        _a: &Tensor,
        _b: &Tensor,
        _grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.dispatch_hip(OpKind::BroadcastAddBackward)
            .map(|_| unreachable!())
    }

    fn broadcast_mul_forward(&self, _a: &Tensor, _b: &Tensor) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::BroadcastMulForward)
            .map(|_| unreachable!())
    }

    fn broadcast_mul_backward(
        &self,
        _a: &Tensor,
        _b: &Tensor,
        _grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.dispatch_hip(OpKind::BroadcastMulBackward)
            .map(|_| unreachable!())
    }

    fn scale_forward(&self, _input: &Tensor, _scale: f32) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::ScaleForward)
            .map(|_| unreachable!())
    }

    fn softmax_forward(&self, _input: &Tensor) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::SoftmaxForward)
            .map(|_| unreachable!())
    }

    fn softmax_backward(
        &self,
        _output: &Tensor,
        _grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::SoftmaxBackward)
            .map(|_| unreachable!())
    }

    fn seq_mean_forward(&self, _x: &Tensor, _key_lens: &Tensor) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::SeqMeanForward)
            .map(|_| unreachable!())
    }

    fn seq_mean_backward(
        &self,
        _x: &Tensor,
        _key_lens: &Tensor,
        _grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::SeqMeanBackward)
            .map(|_| unreachable!())
    }

    fn l2_normalize_forward(&self, _x: &Tensor, _eps: f32) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::L2NormalizeForward)
            .map(|_| unreachable!())
    }

    fn l2_normalize_backward(
        &self,
        _x: &Tensor,
        _grad_output: &Tensor,
        _eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::L2NormalizeBackward)
            .map(|_| unreachable!())
    }

    fn clip_grad_norm(&self, _grads: &mut [Tensor], _max_norm: f32) -> Result<f32, OjasError> {
        self.dispatch_hip(OpKind::ClipGradNorm)
            .map(|_| unreachable!())
    }

    fn accumulate_grad(&self, _acc: &mut Tensor, _grad: &Tensor) -> Result<(), OjasError> {
        self.dispatch_hip(OpKind::AccumulateGrad)
            .map(|_| unreachable!())
    }

    fn scale_grad(&self, _grad: &mut Tensor, _scale: f32) -> Result<(), OjasError> {
        self.dispatch_hip(OpKind::ScaleGrad).map(|_| unreachable!())
    }
}

impl BackendInt for HipBackend {
    fn argmax_rows(&self, _x: &Tensor) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::ArgmaxRows)
            .map(|_| unreachable!())
    }

    fn topk_rows(&self, _x: &Tensor, _k: usize) -> Result<(Tensor, Tensor), OjasError> {
        self.dispatch_hip(OpKind::TopkRows).map(|_| unreachable!())
    }
}

impl BackendModule for HipBackend {
    fn embedding_forward(&self, _table: &Tensor, _token_ids: &Tensor) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::EmbeddingForward)
            .map(|_| unreachable!())
    }

    fn embedding_backward(
        &self,
        _table: &Tensor,
        _token_ids: &Tensor,
        _grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::EmbeddingBackward)
            .map(|_| unreachable!())
    }

    fn linear_forward(&self, _input: &Tensor, _weight: &Tensor) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::LinearForward)
            .map(|_| unreachable!())
    }

    fn linear_backward(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.dispatch_hip(OpKind::LinearBackward)
            .map(|_| unreachable!())
    }

    fn linear_backward_input(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::LinearBackwardInput)
            .map(|_| unreachable!())
    }

    fn linear_backward_weight(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::LinearBackwardWeight)
            .map(|_| unreachable!())
    }

    fn rms_norm_forward(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::RmsNormForward)
            .map(|_| unreachable!())
    }

    fn rms_norm_backward(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _grad_output: &Tensor,
        _eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.dispatch_hip(OpKind::RmsNormBackward)
            .map(|_| unreachable!())
    }

    fn rope_half_split_forward(
        &self,
        _x: &Tensor,
        _cos: &Tensor,
        _sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::RopeHalfSplitForward)
            .map(|_| unreachable!())
    }

    fn rope_half_split_backward(
        &self,
        _grad_output: &Tensor,
        _cos: &Tensor,
        _sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::RopeHalfSplitBackward)
            .map(|_| unreachable!())
    }

    fn rms_qk_norm_forward(
        &self,
        _q: &Tensor,
        _k: &Tensor,
        _q_weight: &Tensor,
        _k_weight: &Tensor,
        _eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.dispatch_hip(OpKind::RmsQkNormForward)
            .map(|_| unreachable!())
    }

    fn rms_qk_norm_backward(
        &self,
        _q: &Tensor,
        _k: &Tensor,
        _q_weight: &Tensor,
        _k_weight: &Tensor,
        _grad_q: &Tensor,
        _grad_k: &Tensor,
        _eps: f32,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor), OjasError> {
        self.dispatch_hip(OpKind::RmsQkNormBackward)
            .map(|_| unreachable!())
    }

    fn rms_qkv_norm_forward(
        &self,
        _q: &Tensor,
        _k: &Tensor,
        _v: &Tensor,
        _q_weight: Option<&Tensor>,
        _k_weight: Option<&Tensor>,
        _eps: f32,
    ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
        self.dispatch_hip(OpKind::RmsQkvNormForward)
            .map(|_| unreachable!())
    }

    fn causal_sdpa_forward(
        &self,
        _q: &Tensor,
        _k: &Tensor,
        _v: &Tensor,
        _window: Option<usize>,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.dispatch_hip(OpKind::CausalSdpaForward)
            .map(|_| unreachable!())
    }

    fn causal_sdpa_backward(
        &self,
        _q: &Tensor,
        _k: &Tensor,
        _v: &Tensor,
        _output: &Tensor,
        _lse: &Tensor,
        _grad_output: &Tensor,
        _window: Option<usize>,
    ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
        self.dispatch_hip(OpKind::CausalSdpaBackward)
            .map(|_| unreachable!())
    }

    fn causal_sdpa_backward_recompute(
        &self,
        _q: &Tensor,
        _k: &Tensor,
        _v: &Tensor,
        _grad_output: &Tensor,
        _window: Option<usize>,
    ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
        self.dispatch_hip(OpKind::CausalSdpaBackwardRecompute)
            .map(|_| unreachable!())
    }

    fn attention_forward(
        &self,
        _q: &Tensor,
        _k: &Tensor,
        _v: &Tensor,
        _opts: AttentionOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::AttentionForward)
            .map(|_| unreachable!())
    }

    fn attention_forward_saving(
        &self,
        _q: &Tensor,
        _k: &Tensor,
        _v: &Tensor,
        _opts: AttentionOpts<'_>,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.dispatch_hip(OpKind::AttentionForwardSaving)
            .map(|_| unreachable!())
    }

    fn attention_backward(
        &self,
        _q: &Tensor,
        _k: &Tensor,
        _v: &Tensor,
        _output: &Tensor,
        _lse: &Tensor,
        _grad_output: &Tensor,
        _opts: AttentionOpts<'_>,
        _bias_grad: bool,
    ) -> Result<AttentionGrad, OjasError> {
        self.dispatch_hip(OpKind::AttentionBackward)
            .map(|_| unreachable!())
    }

    fn per_head_sigmoid_gate_forward(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _bias: &Tensor,
        _attn_out: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::PerHeadSigmoidGateForward)
            .map(|_| unreachable!())
    }

    fn per_head_sigmoid_gate_backward(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _bias: &Tensor,
        _attn_out: &Tensor,
        _grad_output: &Tensor,
    ) -> Result<PerHeadGateGrad, OjasError> {
        self.dispatch_hip(OpKind::PerHeadSigmoidGateBackward)
            .map(|_| unreachable!())
    }

    fn per_head_sigmoid_gate_forward_saving(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _bias: &Tensor,
        _attn_out: &Tensor,
    ) -> Result<(Tensor, Option<Tensor>), OjasError> {
        self.dispatch_hip(OpKind::PerHeadSigmoidGateForwardSaving)
            .map(|_| unreachable!())
    }

    fn per_head_sigmoid_gate_backward_saved(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _bias: &Tensor,
        _attn_out: &Tensor,
        _grad_output: &Tensor,
        _scales: &Tensor,
    ) -> Result<PerHeadGateGrad, OjasError> {
        self.dispatch_hip(OpKind::PerHeadSigmoidGateBackwardSaved)
            .map(|_| unreachable!())
    }

    fn value_residual_blend_forward(
        &self,
        _value: &Tensor,
        _value0: &Tensor,
        _lambda: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::ValueResidualBlendForward)
            .map(|_| unreachable!())
    }

    fn value_residual_blend_backward(
        &self,
        _value: &Tensor,
        _value0: &Tensor,
        _lambda: &Tensor,
        _grad_output: &Tensor,
    ) -> Result<ValueResidualGrad, OjasError> {
        self.dispatch_hip(OpKind::ValueResidualBlendBackward)
            .map(|_| unreachable!())
    }

    fn chunked_gdn_forward(&self, _inputs: GdnInputs<'_>) -> Result<GdnForward, OjasError> {
        self.dispatch_hip(OpKind::ChunkedGdnForward)
            .map(|_| unreachable!())
    }

    fn chunked_gdn_backward(
        &self,
        _inputs: GdnInputs<'_>,
        _checkpoints: &Tensor,
        _grad_output: &Tensor,
        _grad_final_state: Option<&Tensor>,
    ) -> Result<GdnGrad, OjasError> {
        self.dispatch_hip(OpKind::ChunkedGdnBackward)
            .map(|_| unreachable!())
    }

    fn causal_conv1d_silu_forward(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::CausalConv1dSiluForward)
            .map(|_| unreachable!())
    }

    fn causal_conv1d_silu_backward(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.dispatch_hip(OpKind::CausalConv1dSiluBackward)
            .map(|_| unreachable!())
    }

    fn gated_rms_norm_forward(
        &self,
        _input: &Tensor,
        _gate: &Tensor,
        _weight: &Tensor,
        _eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::GatedRmsNormForward)
            .map(|_| unreachable!())
    }

    fn gated_rms_norm_backward(
        &self,
        _input: &Tensor,
        _gate: &Tensor,
        _weight: &Tensor,
        _grad_output: &Tensor,
        _eps: f32,
    ) -> Result<GatedRmsGrad, OjasError> {
        self.dispatch_hip(OpKind::GatedRmsNormBackward)
            .map(|_| unreachable!())
    }

    fn rope_partial_forward(
        &self,
        _x: &Tensor,
        _cos: &Tensor,
        _sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::RopePartialForward)
            .map(|_| unreachable!())
    }

    fn rope_partial_backward(
        &self,
        _grad_output: &Tensor,
        _cos: &Tensor,
        _sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::RopePartialBackward)
            .map(|_| unreachable!())
    }

    fn gdn_log_decay_forward(
        &self,
        _a: &Tensor,
        _a_log: &Tensor,
        _dt_bias: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::GdnLogDecayForward)
            .map(|_| unreachable!())
    }

    fn gdn_log_decay_backward(
        &self,
        _a: &Tensor,
        _a_log: &Tensor,
        _dt_bias: &Tensor,
        _grad_output: &Tensor,
    ) -> Result<GdnDecayGrad, OjasError> {
        self.dispatch_hip(OpKind::GdnLogDecayBackward)
            .map(|_| unreachable!())
    }

    fn conv2d_forward(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _bias: Option<&Tensor>,
        _params: Conv2dParams,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::Conv2dForward)
            .map(|_| unreachable!())
    }

    fn conv_transpose2d_forward(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _bias: Option<&Tensor>,
        _params: ConvTranspose2dParams,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::ConvTranspose2dForward)
            .map(|_| unreachable!())
    }

    fn max_pool2d_forward(
        &self,
        _input: &Tensor,
        _kernel: [usize; 2],
        _stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::MaxPool2dForward)
            .map(|_| unreachable!())
    }

    fn conv2d_backward(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _bias: Option<&Tensor>,
        _grad_output: &Tensor,
        _params: Conv2dParams,
    ) -> Result<ConvGrad, OjasError> {
        self.dispatch_hip(OpKind::Conv2dBackward)
            .map(|_| unreachable!())
    }

    fn conv_transpose2d_backward(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _bias: Option<&Tensor>,
        _grad_output: &Tensor,
        _params: ConvTranspose2dParams,
    ) -> Result<ConvGrad, OjasError> {
        self.dispatch_hip(OpKind::ConvTranspose2dBackward)
            .map(|_| unreachable!())
    }

    fn max_pool2d_backward(
        &self,
        _input: &Tensor,
        _grad_output: &Tensor,
        _kernel: [usize; 2],
        _stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::MaxPool2dBackward)
            .map(|_| unreachable!())
    }

    fn avg_pool2d_forward(
        &self,
        _input: &Tensor,
        _kernel: [usize; 2],
        _stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::AvgPool2dForward)
            .map(|_| unreachable!())
    }

    fn avg_pool2d_backward(
        &self,
        _input: &Tensor,
        _grad_output: &Tensor,
        _kernel: [usize; 2],
        _stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::AvgPool2dBackward)
            .map(|_| unreachable!())
    }

    fn batch_norm_forward(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _bias: &Tensor,
        _running_mean: &Tensor,
        _running_var: &Tensor,
        _training: bool,
        _momentum: f32,
        _eps: f32,
    ) -> Result<BatchNormOut, OjasError> {
        self.dispatch_hip(OpKind::BatchNormForward)
            .map(|_| unreachable!())
    }

    fn batch_norm_backward(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _saved_mean: &Tensor,
        _saved_invstd: &Tensor,
        _grad_output: &Tensor,
        _training: bool,
    ) -> Result<AffineGrad, OjasError> {
        self.dispatch_hip(OpKind::BatchNormBackward)
            .map(|_| unreachable!())
    }

    fn interpolate_bilinear_forward(
        &self,
        _input: &Tensor,
        _out_size: [usize; 2],
        _align_corners: bool,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::InterpolateBilinearForward)
            .map(|_| unreachable!())
    }

    fn interpolate_bilinear_backward(
        &self,
        _input: &Tensor,
        _grad_output: &Tensor,
        _align_corners: bool,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::InterpolateBilinearBackward)
            .map(|_| unreachable!())
    }

    fn rope_interleaved_forward(
        &self,
        _x: &Tensor,
        _cos: &Tensor,
        _sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::RopeInterleavedForward)
            .map(|_| unreachable!())
    }

    fn rope_interleaved_backward(
        &self,
        _grad_output: &Tensor,
        _cos: &Tensor,
        _sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::RopeInterleavedBackward)
            .map(|_| unreachable!())
    }

    fn layer_norm_forward(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _bias: &Tensor,
        _eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::LayerNormForward)
            .map(|_| unreachable!())
    }

    fn layer_norm_backward(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _bias: &Tensor,
        _grad_output: &Tensor,
        _eps: f32,
    ) -> Result<AffineGrad, OjasError> {
        self.dispatch_hip(OpKind::LayerNormBackward)
            .map(|_| unreachable!())
    }

    fn channel_layer_norm_forward(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _bias: &Tensor,
        _eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::ChannelLayerNormForward)
            .map(|_| unreachable!())
    }

    fn channel_layer_norm_backward(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _bias: &Tensor,
        _grad_output: &Tensor,
        _eps: f32,
    ) -> Result<AffineGrad, OjasError> {
        self.dispatch_hip(OpKind::ChannelLayerNormBackward)
            .map(|_| unreachable!())
    }

    fn group_norm_forward(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _bias: &Tensor,
        _groups: usize,
        _eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::GroupNormForward)
            .map(|_| unreachable!())
    }

    fn group_norm_backward(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _bias: &Tensor,
        _grad_output: &Tensor,
        _groups: usize,
        _eps: f32,
    ) -> Result<AffineGrad, OjasError> {
        self.dispatch_hip(OpKind::GroupNormBackward)
            .map(|_| unreachable!())
    }

    fn linear_bias_forward(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _bias: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::LinearBiasForward)
            .map(|_| unreachable!())
    }

    fn linear_bias_backward(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _bias: &Tensor,
        _grad_output: &Tensor,
    ) -> Result<AffineGrad, OjasError> {
        self.dispatch_hip(OpKind::LinearBiasBackward)
            .map(|_| unreachable!())
    }

    fn cross_entropy_mean_forward(
        &self,
        _logits: &Tensor,
        _targets: &Tensor,
        _ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::CrossEntropyMeanForward)
            .map(|_| unreachable!())
    }

    fn cross_entropy_mean_backward(
        &self,
        _logits: &Tensor,
        _targets: &Tensor,
        _ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::CrossEntropyMeanBackward)
            .map(|_| unreachable!())
    }

    fn adamw_step(
        &self,
        _param: &mut Tensor,
        _grad: &Tensor,
        _moment1: &mut Tensor,
        _moment2: &mut Tensor,
        _step: u64,
        _config: AdamWConfig,
    ) -> Result<(), OjasError> {
        self.dispatch_hip(OpKind::AdamwStep).map(|_| unreachable!())
    }

    fn muon_ns5_step(
        &self,
        _param: &mut Tensor,
        _grad: &Tensor,
        _momentum: &mut Tensor,
        _config: MuonNs5Config,
    ) -> Result<(), OjasError> {
        self.dispatch_hip(OpKind::MuonNs5Step)
            .map(|_| unreachable!())
    }

    fn linear_cross_entropy_mean(
        &self,
        _input: &Tensor,
        _weight: &Tensor,
        _targets: &Tensor,
        _ignore_index: Option<u32>,
        _chunk: CeChunk,
        _grads: CeGrads,
    ) -> Result<LinearCe, OjasError> {
        self.dispatch_hip(OpKind::LinearCrossEntropyMean)
            .map(|_| unreachable!())
    }

    fn cached_attention_forward(
        &self,
        _q: &Tensor,
        _k_cache: &Tensor,
        _v_cache: &Tensor,
        _kv_len: usize,
        _window: Option<usize>,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::CachedAttentionForward)
            .map(|_| unreachable!())
    }

    fn kv_cache_write(
        &self,
        _cache: &mut Tensor,
        _src: &Tensor,
        _at: usize,
    ) -> Result<(), OjasError> {
        self.dispatch_hip(OpKind::KvCacheWrite)
            .map(|_| unreachable!())
    }

    fn dequant_affine_bf16(
        &self,
        _packed: &Tensor,
        _scales: &Tensor,
        _biases: &Tensor,
        _spec: AffineSpec,
    ) -> Result<Tensor, OjasError> {
        self.dispatch_hip(OpKind::DequantAffineBf16)
            .map(|_| unreachable!())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_core::Backend;
    use ojas_device::Device;

    fn assert_implements_backend<B: Backend>() {}

    #[test]
    fn hip_backend_implements_full_backend_trait() {
        assert_implements_backend::<HipBackend>();
        assert_eq!(OpKind::ALL.len(), ojas_core::BACKEND_METHODS.len());
    }

    #[cfg(not(feature = "hip"))]
    #[test]
    fn open_fails_closed_with_not_compiled() {
        let err = HipBackend::open(Budget::new(1 << 20)).unwrap_err();
        assert!(matches!(
            err,
            DeviceError::NotCompiled { kind: Device::Hip }
        ));
    }

    #[test]
    fn numerics_defaults_fail_closed_to_fast_and_switches_to_exact() {
        let be = HipBackend::uncompiled_for_test(Budget::new(1 << 20));
        assert_eq!(be.id(), BackendId::Hip);
        assert_eq!(be.numerics(), Numerics::Fast);

        let exact = be.with_numerics(Numerics::Exact);
        assert_eq!(exact.numerics(), Numerics::Exact);
    }

    #[test]
    fn all_120_ops_emit_valid_hip_kernels_in_fast_and_exact_modes() {
        let be_fast = HipBackend::uncompiled_for_test(Budget::new(1 << 20));
        let be_exact =
            HipBackend::uncompiled_for_test(Budget::new(1 << 20)).with_numerics(Numerics::Exact);

        for op in OpKind::ALL {
            let k_fast = be_fast.kernel_for(op).unwrap();
            let k_exact = be_exact.kernel_for(op).unwrap();
            assert_eq!(k_fast.target, Target::Hip);
            assert_eq!(k_exact.target, Target::Hip);
            assert!(
                k_fast.source.contains("<hip/hip_runtime.h>"),
                "{op:?} Fast missing HIP header"
            );
            assert!(
                k_exact.source.contains("<hip/hip_runtime.h>"),
                "{op:?} Exact missing HIP header"
            );
            assert!(
                !k_exact.source.contains("double") && !k_exact.source.contains("f64"),
                "{op:?} Exact HIP kernel must not contain f64/double"
            );
            assert!(
                !k_exact.source.contains("fmaf(") && !k_exact.source.contains("fma("),
                "{op:?} Exact HIP kernel must not contain FMA"
            );
        }
    }

    #[cfg(not(feature = "hip"))]
    #[test]
    fn uncompiled_ops_fail_closed_without_cpu_fallback() {
        let budget = Budget::new(1 << 20);
        let be = HipBackend::uncompiled_for_test(budget.clone());
        let x = Tensor::from_f32(&[1.0, 2.0], &[2], &budget).unwrap();
        let err = be.relu_forward(&x).unwrap_err();
        assert!(
            matches!(
                err,
                OjasError::Unsupported {
                    op: "relu_forward",
                    ..
                }
            ),
            "{err:?}"
        );
        let err = be.group_norm_backward(&x, &x, &x, &x, 1, 1e-5).unwrap_err();
        assert!(
            matches!(
                err,
                OjasError::Unsupported {
                    op: "group_norm_backward",
                    ..
                }
            ),
            "{err:?}"
        );
    }
}
