//! Pluggable operator registry and vendor library bridge contract.
//!
//! [`OpRegistry`] dispatches general deep-learning operators (`matmul`, axis
//! reductions, `Dropout`, `RNN`, `LSTM`, `GRU`, `Conv3d`, `MSE`, `BCE`,
//! `KLDiv`, and strided/broadcastable binary ops) to backend-registered
//! [`VendorBridge`] providers (such as oneDNN on CPU, MPSGraph on Metal, or
//! cuDNN/cuBLASLt on CUDA).
//!
//! Every bridged call is wrapped with:
//! 1. **Strided descriptor extraction** ([`StridedDescriptor`]) so strided
//!    views and broadcastable operands pass through without `OjasError::Shape`
//!    rejections.
//! 2. **Buffer lifetime tracking** via [`BridgeContext`], which retains `Tensor`
//!    handles for all inputs for the entire duration of the vendor call.
//! 3. **Memory budget accounting** via [`Budget::try_reserve`] for vendor
//!    workspace allocations before dispatch.
//! 4. **Post-op non-finite validation gates** ([`validate_tensor_finite`])
//!    reporting [`OjasError::NonFinite`] on any NaN or infinity output.
//!
//! Backends without a registered bridge (such as `ojas-wgpu`, or minimal builds
//! with vendor features disabled) return [`OjasError::Unsupported`] without any
//! silent host download or CPU fallback.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use crate::{
    BackendId, Budget, DType, Numerics, OjasError, Reservation, StridedDescriptor, Tensor,
};

/// High-level operator category dispatched through [`OpRegistry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpKind {
    /// General (optionally batched) matrix multiplication.
    Matmul,
    /// Strided, broadcastable elementwise addition.
    BroadcastAdd,
    /// Strided, broadcastable elementwise multiplication.
    BroadcastMul,
    /// Axis sum reduction.
    ReduceSum,
    /// Axis mean reduction.
    ReduceMean,
    /// Axis maximum reduction.
    ReduceMax,
    /// Inverted dropout.
    Dropout,
    /// Single-layer Elman RNN.
    Rnn,
    /// Single-layer LSTM.
    Lstm,
    /// Single-layer GRU.
    Gru,
    /// 3D convolution.
    Conv3d,
    /// Mean squared error loss.
    MseLoss,
    /// Binary cross-entropy loss.
    BceLoss,
    /// Kullback-Leibler divergence loss.
    KlDivLoss,
}

/// Nonlinearity for [`OpSpec::Rnn`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RnnNonlinearity {
    /// Hyperbolic tangent (`tanh`).
    Tanh,
    /// Rectified linear unit (`relu`).
    Relu,
}

/// Reduction mode for standard loss operators (`MSE`, `BCE`, `KLDiv`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LossReduction {
    /// Average across all elements.
    Mean,
    /// Sum across all elements.
    Sum,
    /// Return elementwise losses without reducing.
    None,
}

/// Parameters for 3D convolution (`[N, C_in, D, H, W]` with `[C_out, C_in/groups, kD, kH, kW]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Conv3dParams {
    /// Stride along `[D, H, W]`.
    pub stride: [usize; 3],
    /// Zero-padding along `[D, H, W]`.
    pub padding: [usize; 3],
    /// Kernel dilation along `[D, H, W]`.
    pub dilation: [usize; 3],
    /// Number of channel groups.
    pub groups: usize,
}

impl Default for Conv3dParams {
    fn default() -> Self {
        Self {
            stride: [1, 1, 1],
            padding: [0, 0, 0],
            dilation: [1, 1, 1],
            groups: 1,
        }
    }
}

/// Typed operator specification dispatched through [`OpRegistry::dispatch`].
#[derive(Clone, Debug, PartialEq)]
pub enum OpSpec {
    /// General (optionally batched) matrix multiplication supporting `F32`,
    /// `F64`, `Bf16`, `F16`, `Fp8E4M3`, and `Fp8E5M2`.
    Matmul {
        /// Whether to transpose the left-hand matrix operand.
        transpose_a: bool,
        /// Whether to transpose the right-hand matrix operand.
        transpose_b: bool,
    },
    /// Strided, broadcastable elementwise addition.
    BroadcastAdd,
    /// Strided, broadcastable elementwise multiplication.
    BroadcastMul,
    /// Sum reduction along `axis`.
    ReduceSum {
        /// Axis index to reduce.
        axis: usize,
        /// Whether to retain the reduced axis with size 1.
        keep_dim: bool,
    },
    /// Mean reduction along `axis`.
    ReduceMean {
        /// Axis index to reduce.
        axis: usize,
        /// Whether to retain the reduced axis with size 1.
        keep_dim: bool,
    },
    /// Max reduction along `axis`.
    ReduceMax {
        /// Axis index to reduce.
        axis: usize,
        /// Whether to retain the reduced axis with size 1.
        keep_dim: bool,
    },
    /// Inverted dropout with drop probability `p` in `[0, 1)`.
    Dropout {
        /// Drop probability in `[0, 1)`.
        p: f32,
        /// Deterministic RNG seed for mask generation.
        seed: u64,
        /// Whether dropout is active (`false` returns input unchanged).
        training: bool,
    },
    /// Single-layer Elman RNN: inputs `[x, w_ih, w_hh, (optional b_ih, b_hh, h0)]`.
    Rnn {
        /// Number of hidden state features.
        hidden_size: usize,
        /// Activation function applied to hidden updates.
        nonlinearity: RnnNonlinearity,
    },
    /// Single-layer LSTM: inputs `[x, w_ih, w_hh, (optional b_ih, b_hh, h0, c0)]`.
    Lstm {
        /// Number of hidden and cell state features.
        hidden_size: usize,
    },
    /// Single-layer GRU: inputs `[x, w_ih, w_hh, (optional b_ih, b_hh, h0)]`.
    Gru {
        /// Number of hidden state features.
        hidden_size: usize,
    },
    /// 3D convolution: inputs `[input, weight, (optional bias)]`.
    Conv3d(Conv3dParams),
    /// Mean squared error loss: inputs `[pred, target]`.
    MseLoss {
        /// Loss reduction mode.
        reduction: LossReduction,
    },
    /// Binary cross-entropy loss: inputs `[pred, target]`.
    BceLoss {
        /// Loss reduction mode.
        reduction: LossReduction,
    },
    /// Kullback-Leibler divergence loss: inputs `[log_pred, target]`.
    KlDivLoss {
        /// Loss reduction mode.
        reduction: LossReduction,
        /// Whether `target` is already in log-probability space.
        log_target: bool,
    },
}

impl OpSpec {
    /// Operator kind used for bridge capability matching.
    pub fn kind(&self) -> OpKind {
        match self {
            OpSpec::Matmul { .. } => OpKind::Matmul,
            OpSpec::BroadcastAdd => OpKind::BroadcastAdd,
            OpSpec::BroadcastMul => OpKind::BroadcastMul,
            OpSpec::ReduceSum { .. } => OpKind::ReduceSum,
            OpSpec::ReduceMean { .. } => OpKind::ReduceMean,
            OpSpec::ReduceMax { .. } => OpKind::ReduceMax,
            OpSpec::Dropout { .. } => OpKind::Dropout,
            OpSpec::Rnn { .. } => OpKind::Rnn,
            OpSpec::Lstm { .. } => OpKind::Lstm,
            OpSpec::Gru { .. } => OpKind::Gru,
            OpSpec::Conv3d(_) => OpKind::Conv3d,
            OpSpec::MseLoss { .. } => OpKind::MseLoss,
            OpSpec::BceLoss { .. } => OpKind::BceLoss,
            OpSpec::KlDivLoss { .. } => OpKind::KlDivLoss,
        }
    }

    /// Stable operator name used in diagnostics and [`OjasError`] reports.
    pub fn name(&self) -> &'static str {
        match self {
            OpSpec::Matmul { .. } => "op_registry::matmul",
            OpSpec::BroadcastAdd => "op_registry::broadcast_add",
            OpSpec::BroadcastMul => "op_registry::broadcast_mul",
            OpSpec::ReduceSum { .. } => "op_registry::reduce_sum",
            OpSpec::ReduceMean { .. } => "op_registry::reduce_mean",
            OpSpec::ReduceMax { .. } => "op_registry::reduce_max",
            OpSpec::Dropout { .. } => "op_registry::dropout",
            OpSpec::Rnn { .. } => "op_registry::rnn",
            OpSpec::Lstm { .. } => "op_registry::lstm",
            OpSpec::Gru { .. } => "op_registry::gru",
            OpSpec::Conv3d(_) => "op_registry::conv3d",
            OpSpec::MseLoss { .. } => "op_registry::mse_loss",
            OpSpec::BceLoss { .. } => "op_registry::bce_loss",
            OpSpec::KlDivLoss { .. } => "op_registry::kl_div_loss",
        }
    }
}

/// Execution context passed to every [`VendorBridge::execute`] call.
///
/// Tracks:
/// - **Buffer lifetimes**: all input [`Tensor`] handles are pinned inside
///   `pinned_buffers` for the full duration of the vendor call.
/// - **Workspace budget accounting**: vendor scratch allocations are reserved
///   against `budget` before execution and released when `BridgeContext` drops.
pub struct BridgeContext {
    budget: Budget,
    backend_id: BackendId,
    numerics: Numerics,
    pinned_buffers: Vec<Tensor>,
    workspace_reservations: Vec<Reservation>,
    workspace_bytes: u64,
}

impl BridgeContext {
    /// Create a new context pinning `inputs` against `budget` under
    /// [`Numerics::Exact`] by default.
    pub fn new(backend_id: BackendId, budget: Budget, inputs: &[Tensor]) -> Self {
        Self {
            budget,
            backend_id,
            numerics: Numerics::Exact,
            pinned_buffers: inputs.to_vec(),
            workspace_reservations: Vec::new(),
            workspace_bytes: 0,
        }
    }

    /// Configure the [`Numerics`] mode governing this bridged execution.
    pub fn with_numerics(mut self, numerics: Numerics) -> Self {
        self.numerics = numerics;
        self
    }

    /// Numerics mode governing this bridged call.
    pub fn numerics(&self) -> Numerics {
        self.numerics
    }

    /// Backend targeted by this bridged call.
    pub fn backend_id(&self) -> BackendId {
        self.backend_id
    }

    /// Memory budget governing outputs and workspace allocations.
    pub fn budget(&self) -> &Budget {
        &self.budget
    }

    /// Number of input buffers currently pinned for the vendor call lifetime.
    pub fn pinned_count(&self) -> usize {
        self.pinned_buffers.len()
    }

    /// Pin an additional transient buffer for the duration of the vendor call.
    pub fn pin_buffer(&mut self, tensor: Tensor) {
        self.pinned_buffers.push(tensor);
    }

    /// Reserve `bytes` of workspace scratch against the backend's [`Budget`].
    ///
    /// Fails with [`OjasError::CapacityExceeded`] if the budget would be
    /// exceeded. The reservation is held until the `BridgeContext` drops.
    pub fn reserve_workspace(&mut self, bytes: usize) -> Result<(), OjasError> {
        if bytes == 0 {
            return Ok(());
        }
        let bytes_u64 = u64::try_from(bytes).map_err(|_| OjasError::OutOfRange {
            op: "BridgeContext::reserve_workspace",
            detail: "workspace byte count overflows u64".to_string(),
        })?;
        let reservation = self.budget.try_reserve(bytes_u64)?;
        self.workspace_bytes = self.workspace_bytes.saturating_add(bytes_u64);
        self.workspace_reservations.push(reservation);
        Ok(())
    }

    /// Total workspace bytes reserved during this bridged call.
    pub fn workspace_bytes(&self) -> u64 {
        self.workspace_bytes
    }
}

/// Output of a successful [`OpRegistry::dispatch`] call.
#[derive(Clone, Debug)]
pub struct BridgeOutput {
    /// Output tensors produced by the vendor bridge.
    pub outputs: Vec<Tensor>,
    /// Workspace bytes reserved against the budget during execution.
    pub workspace_bytes: u64,
    /// Name of the vendor bridge provider that executed the op.
    pub provider_name: &'static str,
}

/// Validate that every element of a host tensor is finite, returning
/// [`OjasError::NonFinite`] if any NaN or infinity is present.
///
/// Supports `F32`, `F64`, `Bf16`, `F16`, `Fp8E4M3`, and `Fp8E5M2` (both
/// contiguous and strided views). Integer and `Bool` tensors are always finite.
pub fn validate_tensor_finite(op: &'static str, tensor: &Tensor) -> Result<(), OjasError> {
    if tensor.device().is_some() {
        return Err(OjasError::Unsupported {
            op,
            detail: "device tensor finiteness must be verified by the backend bridge without silent host download".to_string(),
        });
    }
    if !tensor.all_finite_any_dtype()? {
        return Err(OjasError::NonFinite { op });
    }
    Ok(())
}

/// Trait implemented by backend-specific vendor library bridges (e.g. oneDNN
/// for `ojas-cpu`, MPSGraph for `ojas-metal`, cuDNN/cuBLASLt for `ojas-cuda`).
pub trait VendorBridge: Send + Sync {
    /// Human-readable provider identifier (e.g. `"onednn"`, `"mpsgraph"`, `"cudnn-cublaslt"`).
    fn name(&self) -> &'static str;

    /// Backend this bridge serves.
    fn backend_id(&self) -> BackendId;

    /// Whether this bridge supports `op` for the given input `dtypes`.
    fn supports(&self, op: OpKind, dtypes: &[DType]) -> bool;

    /// Estimate workspace scratch bytes required for `spec` and `descriptors`.
    /// Charged to the backend [`Budget`] before [`Self::execute`] runs.
    fn workspace_estimate(
        &self,
        spec: &OpSpec,
        descriptors: &[StridedDescriptor],
    ) -> Result<usize, OjasError>;

    /// Execute the operator using strided descriptors and a lifetime/budget
    /// tracked [`BridgeContext`].
    fn execute(
        &self,
        spec: &OpSpec,
        inputs: &[Tensor],
        descriptors: &[StridedDescriptor],
        ctx: &mut BridgeContext,
    ) -> Result<Vec<Tensor>, OjasError>;

    /// Post-op non-finite validation gate for each output tensor produced by
    /// this bridge. Defaults to [`validate_tensor_finite`] for host tensors.
    fn validate_finite(&self, op: &'static str, tensor: &Tensor) -> Result<(), OjasError> {
        validate_tensor_finite(op, tensor)
    }
}

/// Pluggable registry mapping `(BackendId, OpKind, dtypes)` to registered
/// [`VendorBridge`] implementations.
#[derive(Default)]
pub struct OpRegistry {
    bridges: RwLock<HashMap<BackendId, Vec<Arc<dyn VendorBridge>>>>,
}

impl OpRegistry {
    /// Create an empty registry with no registered bridges.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a [`VendorBridge`] for its [`VendorBridge::backend_id`].
    ///
    /// Later registrations take precedence over earlier ones for the same
    /// backend so callers can override default providers.
    pub fn register(&self, bridge: Arc<dyn VendorBridge>) -> Result<(), OjasError> {
        let mut map = self.bridges.write().map_err(|_| OjasError::Backend {
            id: bridge.backend_id(),
            detail: "OpRegistry lock poisoned".to_string(),
        })?;
        map.entry(bridge.backend_id()).or_default().push(bridge);
        Ok(())
    }

    /// Check whether a bridge supporting `(backend_id, op, dtypes)` is registered.
    pub fn supports(&self, backend_id: BackendId, op: OpKind, dtypes: &[DType]) -> bool {
        let Ok(map) = self.bridges.read() else {
            return false;
        };
        let Some(list) = map.get(&backend_id) else {
            return false;
        };
        list.iter().rev().any(|b| b.supports(op, dtypes))
    }

    /// Dispatch `spec` on `backend_id` with `inputs` under [`Numerics::Exact`],
    /// wrapping the call with strided descriptor extraction, buffer lifetime
    /// pinning, workspace budget reservation, and post-op non-finite validation.
    ///
    /// Returns [`OjasError::Unsupported`] if no bridge is registered for
    /// `backend_id` and `(spec, dtypes)` — never silently downloads to host.
    pub fn dispatch(
        &self,
        backend_id: BackendId,
        budget: &Budget,
        spec: &OpSpec,
        inputs: &[Tensor],
    ) -> Result<BridgeOutput, OjasError> {
        self.dispatch_with_numerics(backend_id, budget, Numerics::Exact, spec, inputs)
    }

    /// Dispatch `spec` on `backend_id` with `inputs` under the requested
    /// [`Numerics`] mode, wrapping the call with strided descriptor extraction,
    /// buffer lifetime pinning, workspace budget reservation, and post-op
    /// non-finite validation.
    ///
    /// Returns [`OjasError::Unsupported`] if no bridge is registered for
    /// `backend_id` and `(spec, dtypes)` — never silently downloads to host.
    pub fn dispatch_with_numerics(
        &self,
        backend_id: BackendId,
        budget: &Budget,
        numerics: Numerics,
        spec: &OpSpec,
        inputs: &[Tensor],
    ) -> Result<BridgeOutput, OjasError> {
        let op_name = spec.name();
        let mut descriptors = Vec::with_capacity(inputs.len());
        let mut dtypes = Vec::with_capacity(inputs.len());
        for t in inputs {
            let desc = t.strided_descriptor()?;
            dtypes.push(desc.dtype);
            descriptors.push(desc);
        }

        let bridge = {
            let map = self.bridges.read().map_err(|_| OjasError::Backend {
                id: backend_id,
                detail: "OpRegistry lock poisoned".to_string(),
            })?;
            map.get(&backend_id)
                .and_then(|list| {
                    list.iter()
                        .rev()
                        .find(|b| b.supports(spec.kind(), &dtypes))
                        .cloned()
                })
                .ok_or_else(|| OjasError::Unsupported {
                    op: op_name,
                    detail: format!(
                        "no vendor bridge registered for backend {:?} supporting {:?} with dtypes {:?}",
                        backend_id,
                        spec.kind(),
                        dtypes
                    ),
                })?
        };

        let mut ctx =
            BridgeContext::new(backend_id, budget.clone(), inputs).with_numerics(numerics);
        let ws_bytes = bridge.workspace_estimate(spec, &descriptors)?;
        ctx.reserve_workspace(ws_bytes)?;

        let outputs = bridge.execute(spec, inputs, &descriptors, &mut ctx)?;
        for out in &outputs {
            bridge.validate_finite(op_name, out)?;
        }

        let workspace_bytes = ctx.workspace_bytes();
        let provider_name = bridge.name();
        drop(ctx);

        Ok(BridgeOutput {
            outputs,
            workspace_bytes,
            provider_name,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockBridge {
        ws_bytes: usize,
        emit_nan: bool,
    }

    impl VendorBridge for MockBridge {
        fn name(&self) -> &'static str {
            "mock-bridge"
        }

        fn backend_id(&self) -> BackendId {
            BackendId::Cpu
        }

        fn supports(&self, op: OpKind, _dtypes: &[DType]) -> bool {
            op == OpKind::Matmul
        }

        fn workspace_estimate(
            &self,
            _spec: &OpSpec,
            _descriptors: &[StridedDescriptor],
        ) -> Result<usize, OjasError> {
            Ok(self.ws_bytes)
        }

        fn execute(
            &self,
            _spec: &OpSpec,
            inputs: &[Tensor],
            descriptors: &[StridedDescriptor],
            ctx: &mut BridgeContext,
        ) -> Result<Vec<Tensor>, OjasError> {
            assert_eq!(ctx.pinned_count(), inputs.len());
            assert_eq!(descriptors.len(), inputs.len());
            let val = if self.emit_nan { f32::NAN } else { 1.0 };
            let out = Tensor::from_f32(&[val], &[1], ctx.budget())?;
            Ok(vec![out])
        }
    }

    #[test]
    fn unregistered_backend_returns_unsupported_without_fallback() {
        let budget = Budget::new(1 << 20);
        let reg = OpRegistry::new();
        let a = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], &budget).unwrap();
        let err = reg
            .dispatch(
                BackendId::Wgpu,
                &budget,
                &OpSpec::Matmul {
                    transpose_a: false,
                    transpose_b: false,
                },
                &[a.clone(), a],
            )
            .unwrap_err();
        assert!(matches!(
            err,
            OjasError::Unsupported {
                op: "op_registry::matmul",
                ..
            }
        ));
    }

    #[test]
    fn workspace_budget_is_enforced_and_released_after_dispatch() {
        let budget = Budget::new(1024);
        let reg = OpRegistry::new();
        reg.register(Arc::new(MockBridge {
            ws_bytes: 2048,
            emit_nan: false,
        }))
        .unwrap();
        let a = Tensor::from_f32(&[1.0], &[1], &budget).unwrap();
        let err = reg
            .dispatch(
                BackendId::Cpu,
                &budget,
                &OpSpec::Matmul {
                    transpose_a: false,
                    transpose_b: false,
                },
                &[a.clone(), a.clone()],
            )
            .unwrap_err();
        assert!(matches!(err, OjasError::CapacityExceeded { .. }));

        // Smaller workspace fits and is released when dispatch returns.
        let reg2 = OpRegistry::new();
        reg2.register(Arc::new(MockBridge {
            ws_bytes: 256,
            emit_nan: false,
        }))
        .unwrap();
        let live_before = budget.live_bytes().unwrap();
        let out = reg2
            .dispatch(
                BackendId::Cpu,
                &budget,
                &OpSpec::Matmul {
                    transpose_a: false,
                    transpose_b: false,
                },
                &[a.clone(), a.clone()],
            )
            .unwrap();
        assert_eq!(out.workspace_bytes, 256);
        assert_eq!(out.provider_name, "mock-bridge");
        // Only the 4-byte output tensor remains live above `a`; workspace was released.
        assert_eq!(budget.live_bytes().unwrap(), live_before + 4);
        drop(a);
    }

    #[test]
    fn post_op_non_finite_gate_reports_non_finite() {
        let budget = Budget::new(1 << 20);
        let reg = OpRegistry::new();
        reg.register(Arc::new(MockBridge {
            ws_bytes: 0,
            emit_nan: true,
        }))
        .unwrap();
        let a = Tensor::from_f32(&[1.0], &[1], &budget).unwrap();
        let err = reg
            .dispatch(
                BackendId::Cpu,
                &budget,
                &OpSpec::Matmul {
                    transpose_a: false,
                    transpose_b: false,
                },
                &[a.clone(), a],
            )
            .unwrap_err();
        assert!(matches!(
            err,
            OjasError::NonFinite {
                op: "op_registry::matmul"
            }
        ));
    }

    #[test]
    fn bridge_context_defaults_to_exact_and_propagates_numerics() {
        struct NumericsCheckBridge {
            expected: Numerics,
        }

        impl VendorBridge for NumericsCheckBridge {
            fn name(&self) -> &'static str {
                "numerics-check"
            }

            fn backend_id(&self) -> BackendId {
                BackendId::Cpu
            }

            fn supports(&self, op: OpKind, _dtypes: &[DType]) -> bool {
                op == OpKind::Matmul
            }

            fn workspace_estimate(
                &self,
                _spec: &OpSpec,
                _descriptors: &[StridedDescriptor],
            ) -> Result<usize, OjasError> {
                Ok(0)
            }

            fn execute(
                &self,
                spec: &OpSpec,
                _inputs: &[Tensor],
                _descriptors: &[StridedDescriptor],
                ctx: &mut BridgeContext,
            ) -> Result<Vec<Tensor>, OjasError> {
                if ctx.numerics() != self.expected {
                    return Err(OjasError::Unsupported {
                        op: spec.name(),
                        detail: format!("unexpected numerics {:?}", ctx.numerics()),
                    });
                }
                Ok(vec![Tensor::from_f32(&[1.0], &[1], ctx.budget())?])
            }
        }

        let budget = Budget::new(1 << 20);
        let a = Tensor::from_f32(&[1.0], &[1], &budget).unwrap();
        let ctx = BridgeContext::new(BackendId::Cpu, budget.clone(), std::slice::from_ref(&a));
        assert_eq!(ctx.numerics(), Numerics::Exact);
        assert_eq!(ctx.with_numerics(Numerics::Fast).numerics(), Numerics::Fast);

        let reg_exact = OpRegistry::new();
        reg_exact
            .register(Arc::new(NumericsCheckBridge {
                expected: Numerics::Exact,
            }))
            .unwrap();
        let spec = OpSpec::Matmul {
            transpose_a: false,
            transpose_b: false,
        };
        reg_exact
            .dispatch(BackendId::Cpu, &budget, &spec, &[a.clone(), a.clone()])
            .unwrap();
        assert!(matches!(
            reg_exact.dispatch_with_numerics(
                BackendId::Cpu,
                &budget,
                Numerics::Fast,
                &spec,
                &[a.clone(), a.clone()],
            ),
            Err(OjasError::Unsupported { .. })
        ));

        let reg_fast = OpRegistry::new();
        reg_fast
            .register(Arc::new(NumericsCheckBridge {
                expected: Numerics::Fast,
            }))
            .unwrap();
        reg_fast
            .dispatch_with_numerics(
                BackendId::Cpu,
                &budget,
                Numerics::Fast,
                &spec,
                &[a.clone(), a],
            )
            .unwrap();
    }
}
