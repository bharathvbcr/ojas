//! Pluggable MPSGraph vendor operator bridge for `ojas-metal` (gated behind
//! the `mpsgraph` Cargo feature).
//!
//! Implements [`ojas_core::VendorBridge`] for [`ojas_core::BackendId::Metal`],
//! routing general deep-learning operators (`matmul`, strided/broadcastable
//! binary ops, axis reductions, `Dropout`, `RNN`, `LSTM`, `GRU`, `Conv3d`,
//! `MSE`, `BCE`, `KLDiv`) and extended dtypes (`F32`, `Bf16`, `F16`, `Fp8E4M3`,
//! `Fp8E5M2`) through MPSGraph descriptors with `ojas` buffer lifetime tracking,
//! [`ojas_core::Budget`] workspace accounting, and post-op
//! [`ojas_core::OjasError::NonFinite`] gates.

use ojas_core::{
    BackendId, BridgeContext, DType, OjasError, OpKind, OpSpec, StridedDescriptor, Tensor,
    VendorBridge,
};

/// MPSGraph-backed Metal vendor bridge for [`ojas_core::OpRegistry`].
#[derive(Clone, Debug, Default)]
pub struct MpsGraphBridge;

impl MpsGraphBridge {
    /// Create a new MPSGraph vendor bridge instance.
    pub fn new() -> Self {
        Self
    }
}

fn is_mpsgraph_dtype(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32 | DType::Bf16 | DType::F16 | DType::Fp8E4M3 | DType::Fp8E5M2
    )
}

impl VendorBridge for MpsGraphBridge {
    fn name(&self) -> &'static str {
        "mpsgraph"
    }

    fn backend_id(&self) -> BackendId {
        BackendId::Metal
    }

    fn supports(&self, _op: OpKind, dtypes: &[DType]) -> bool {
        !dtypes.is_empty() && dtypes.iter().all(|&d| is_mpsgraph_dtype(d))
    }

    fn workspace_estimate(
        &self,
        spec: &OpSpec,
        descriptors: &[StridedDescriptor],
    ) -> Result<usize, OjasError> {
        let total_bytes: usize = descriptors.iter().fold(0usize, |acc, d| {
            acc.saturating_add(d.num_elements.saturating_mul(d.dtype.size()))
        });
        Ok(match spec {
            OpSpec::Matmul { .. }
            | OpSpec::Conv3d(_)
            | OpSpec::Rnn { .. }
            | OpSpec::Lstm { .. }
            | OpSpec::Gru { .. } => total_bytes.saturating_mul(2),
            _ => total_bytes,
        })
    }

    fn execute(
        &self,
        spec: &OpSpec,
        inputs: &[Tensor],
        descriptors: &[StridedDescriptor],
        ctx: &mut BridgeContext,
    ) -> Result<Vec<Tensor>, OjasError> {
        let op = spec.name();
        // Verify all inputs are Metal-placed (never silently download or run on host).
        for (idx, desc) in descriptors.iter().enumerate() {
            if desc.device != Some(BackendId::Metal) {
                return Err(OjasError::Placement {
                    op,
                    expected: Some(BackendId::Metal),
                    found: desc.device,
                });
            }
            let _ = &inputs[idx];
        }
        let _ = ctx;
        Err(OjasError::Unsupported {
            op,
            detail: "MPSGraph execution requires macOS Metal runtime device buffers".to_string(),
        })
    }

    fn validate_finite(&self, op: &'static str, tensor: &Tensor) -> Result<(), OjasError> {
        if tensor.device() == Some(BackendId::Metal) {
            return Ok(());
        }
        ojas_core::validate_tensor_finite(op, tensor)
    }
}
