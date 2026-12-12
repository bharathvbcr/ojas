//! Host side of the vision-op remainder: validate with the pure `*_dims`
//! validators, charge the budget for the output, and send one command. The
//! kernels are in `kernels/ojas_vision.metal`; the device side is
//! `device/vision_dev.rs`.
//!
//! Numerics against the CPU reference (`ojas-cpu/src/vision_ops.rs`):
//!
//! - `tanh_forward` is `precise::tanh` in `f32`; the CPU forms the value in
//!   `f64` and rounds once, so the two agree to a few `f32` ulps. The
//!   backward is `dy * (1 - y) * (1 + y)` in `f32` against the CPU's
//!   `dy * (1 - y^2)` in `f64`.
//! - `reduce_sum` and `reduce_mean` sum in `f32` on a fixed tree (one
//!   threadgroup an output), where the CPU sums in `f64`: they agree to the
//!   `f32` rounding of the partial sums, which the tests bound. The
//!   `bf16_accumulation` flag does not apply to them.
//! - The two reduction backwards are bit for bit the CPU's: a copy, and for
//!   the mean one division. That holds because `precise::divide` is the IEEE
//!   correctly rounded `f32` quotient (the CPU's `f64` quotient rounded to
//!   `f32` is the same value when the divisor is exact in `f32`) and the extent
//!   converts to `f32` exactly only up to 2^24, so a mean over an axis longer
//!   than 2^24 is refused as `Unsupported` (forward and backward alike)
//!   rather than divided by a rounded count.
//! - `linear_backward_weight` is the weight product of `linear_backward`:
//!   the same lane, the same `gemm_tn`, so its bits are that op's `grad_weight`.

use ojas_core::shapes::{
    reduce_mean_backward_dims, reduce_mean_dims, reduce_sum_backward_dims, reduce_sum_dims,
    tanh_backward_dims, tanh_forward_dims,
};
use ojas_core::{OjasError, Tensor};

use super::{product, u32_dim, MetalBackend, Res};
use crate::link::Cmd;

/// The largest axis extent whose `f32` conversion is exact: the mean kernels
/// divide by it.
const MAX_MEAN_EXTENT: usize = 1 << 24;

/// A mean over an axis past [`MAX_MEAN_EXTENT`] is refused.
fn mean_extent_fits(op: &'static str, axis_len: usize) -> Res<()> {
    if axis_len > MAX_MEAN_EXTENT {
        return Err(OjasError::Unsupported {
            op,
            detail: format!(
                "a mean over {axis_len} values exceeds the kernel's exact f32 count 2^24"
            ),
        });
    }
    Ok(())
}

impl MetalBackend {
    /// One element a thread on `ojas_tanh_fwd`; a view is read in place.
    pub(super) fn vision_tanh_forward(&self, input: &Tensor) -> Res<Tensor> {
        const OP: &str = "tanh_forward";
        tanh_forward_dims(input)?;
        let x = self.f32(OP, input)?;
        self.one(OP, input.shape(), 0, Cmd::Tanh { x, gy: None })
    }

    /// `grad_output * (1 - output^2)`, one element a thread on
    /// `ojas_tanh_bwd`.
    pub(super) fn vision_tanh_backward(
        &self,
        output: &Tensor,
        grad_output: &Tensor,
    ) -> Res<Tensor> {
        const OP: &str = "tanh_backward";
        tanh_backward_dims(output, grad_output)?;
        let (y, gy) = (self.f32(OP, output)?, self.f32(OP, grad_output)?);
        self.one(OP, output.shape(), 0, Cmd::Tanh { x: y, gy: Some(gy) })
    }

    /// The sum (or mean) over `axis`: one threadgroup an output element on
    /// `ojas_reduce_axis`.
    pub(super) fn vision_reduce(&self, input: &Tensor, axis: usize, mean: bool) -> Res<Tensor> {
        let (op, dims) = if mean {
            ("reduce_mean", reduce_mean_dims(input, axis)?)
        } else {
            ("reduce_sum", reduce_sum_dims(input, axis)?)
        };
        if mean {
            mean_extent_fits(op, dims.axis_len)?;
        }
        let x = self.f32(op, input)?;
        let geometry = [
            u32_dim(op, dims.outer)?,
            u32_dim(op, dims.axis_len)?,
            u32_dim(op, dims.inner)?,
        ];
        self.one(
            op,
            &dims.out_shape,
            0,
            Cmd::ReduceAxis {
                x,
                dims: geometry,
                mean,
            },
        )
    }

    /// The gradient of the sum (or mean) over `axis`: the gradient spread
    /// back to `in_shape`, one element a thread on `ojas_reduce_axis_bwd`.
    pub(super) fn vision_reduce_backward(
        &self,
        grad_output: &Tensor,
        in_shape: &[usize],
        axis: usize,
        mean: bool,
    ) -> Res<Tensor> {
        let (op, dims) = if mean {
            (
                "reduce_mean_backward",
                reduce_mean_backward_dims(grad_output, in_shape, axis)?,
            )
        } else {
            (
                "reduce_sum_backward",
                reduce_sum_backward_dims(grad_output, in_shape, axis)?,
            )
        };
        if mean {
            mean_extent_fits(op, dims.axis_len)?;
        }
        let g = self.f32(op, grad_output)?;
        let total = product(op, &[dims.outer, dims.axis_len, dims.inner])?;
        u32_dim(op, total)?;
        let geometry = [
            u32_dim(op, dims.outer)?,
            u32_dim(op, dims.axis_len)?,
            u32_dim(op, dims.inner)?,
        ];
        self.one(
            op,
            in_shape,
            0,
            Cmd::ReduceAxisBwd {
                g,
                dims: geometry,
                mean,
            },
        )
    }
}
