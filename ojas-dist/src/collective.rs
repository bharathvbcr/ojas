//! Core collective communication abstractions.

use ojas_core::{DType, OjasError, Tensor};

/// Reduction operation for collective primitives (`all_reduce`, `reduce_scatter`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    /// Element-wise sum across all ranks.
    Sum,
    /// Element-wise arithmetic mean across all ranks (`Sum / world_size`).
    Mean,
    /// Element-wise maximum across all ranks.
    Max,
    /// Element-wise minimum across all ranks.
    Min,
}

/// Abstract collective communication backend across a process or thread group.
///
/// Implementations must preserve strict non-finite refusal semantics: if any
/// participating rank supplies a non-finite value (`NaN` or `±Inf`) or if a
/// reduction overflows to a non-finite `f32`, the collective must return
/// `Err(OjasError::NonFinite { .. })` without mutating output tensors.
pub trait CollectiveBackend: Send + Sync {
    /// Zero-based rank of this participant in `0..world_size()`.
    fn rank(&self) -> usize;

    /// Total number of participants in this collective group (`>= 1`).
    fn world_size(&self) -> usize;

    /// In-place all-reduce of `tensor` across all ranks using `op`.
    fn all_reduce(&self, tensor: &mut Tensor, op: ReduceOp) -> Result<(), OjasError>;

    /// Reduce `input` across all ranks using `op` and scatter equal contiguous
    /// shards into `output` (`input.numel() == output.numel() * world_size()`).
    fn reduce_scatter(
        &self,
        input: &Tensor,
        output: &mut Tensor,
        op: ReduceOp,
    ) -> Result<(), OjasError>;

    /// Gather `input` shards from all ranks in rank order into `output`
    /// (`output.numel() == input.numel() * world_size()`).
    fn all_gather(&self, input: &Tensor, output: &mut Tensor) -> Result<(), OjasError>;

    /// Broadcast `tensor` from `root` rank to all ranks in place.
    fn broadcast(&self, tensor: &mut Tensor, root: usize) -> Result<(), OjasError>;

    /// Synchronize all ranks at a global barrier.
    fn barrier(&self) -> Result<(), OjasError>;
}

/// Total number of logical elements in `tensor`.
pub(crate) fn tensor_numel(tensor: &Tensor) -> usize {
    tensor.shape().iter().product()
}

/// Validate that a tensor is host-resident `F32` and return its values if all
/// elements are finite.
pub(crate) fn read_finite_f32(op: &'static str, tensor: &Tensor) -> Result<Vec<f32>, OjasError> {
    if tensor.dtype() != DType::F32 {
        return Err(OjasError::Dtype {
            op,
            expected: DType::F32,
            got: tensor.dtype(),
        });
    }
    let vals = tensor.to_f32_vec()?;
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(OjasError::NonFinite { op });
    }
    Ok(vals)
}

/// Validate that a tensor is host-resident `F32` and writable, then copy
/// `src` into it.
pub(crate) fn write_f32(
    op: &'static str,
    tensor: &mut Tensor,
    src: &[f32],
) -> Result<(), OjasError> {
    if tensor.dtype() != DType::F32 {
        return Err(OjasError::Dtype {
            op,
            expected: DType::F32,
            got: tensor.dtype(),
        });
    }
    if tensor_numel(tensor) != src.len() {
        return Err(OjasError::Shape {
            op,
            detail: format!(
                "output length {} does not match reduced length {}",
                tensor_numel(tensor),
                src.len()
            ),
        });
    }
    let dst = tensor.f32_slice_mut()?;
    dst.copy_from_slice(src);
    Ok(())
}

/// Deterministically reduce rank-ordered slices `per_rank[0..world_size]` into
/// a single `Vec<f32>`. Uses `f64` accumulation for `Sum` and `Mean` so order
/// of arrival never changes bits, and refuses any non-finite result.
pub(crate) fn reduce_rank_ordered(
    op_name: &'static str,
    per_rank: &[Vec<f32>],
    op: ReduceOp,
) -> Result<Vec<f32>, OjasError> {
    let world_size = per_rank.len();
    if world_size == 0 {
        return Err(OjasError::OutOfRange {
            op: op_name,
            detail: "world_size must be at least 1".to_string(),
        });
    }
    let len = per_rank[0].len();
    for (r, buf) in per_rank.iter().enumerate() {
        if buf.len() != len {
            return Err(OjasError::Shape {
                op: op_name,
                detail: format!(
                    "rank {r} length {} differs from rank 0 length {len}",
                    buf.len()
                ),
            });
        }
        if buf.iter().any(|v| !v.is_finite()) {
            return Err(OjasError::NonFinite { op: op_name });
        }
    }

    let mut out = vec![0.0f32; len];
    match op {
        ReduceOp::Sum | ReduceOp::Mean => {
            let inv = if op == ReduceOp::Mean {
                1.0 / world_size as f64
            } else {
                1.0
            };
            for (i, slot) in out.iter_mut().enumerate() {
                let mut acc = 0.0f64;
                for buf in per_rank {
                    acc += f64::from(buf[i]);
                }
                let val = (acc * inv) as f32;
                if !val.is_finite() {
                    return Err(OjasError::NonFinite { op: op_name });
                }
                *slot = val;
            }
        }
        ReduceOp::Max => {
            for (i, slot) in out.iter_mut().enumerate() {
                let mut acc = per_rank[0][i];
                for buf in &per_rank[1..] {
                    if buf[i] > acc {
                        acc = buf[i];
                    }
                }
                *slot = acc;
            }
        }
        ReduceOp::Min => {
            for (i, slot) in out.iter_mut().enumerate() {
                let mut acc = per_rank[0][i];
                for buf in &per_rank[1..] {
                    if buf[i] < acc {
                        acc = buf[i];
                    }
                }
                *slot = acc;
            }
        }
    }
    Ok(out)
}
