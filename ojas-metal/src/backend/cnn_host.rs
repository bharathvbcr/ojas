//! Host side of average pooling and BatchNorm2d on `MetalBackend` (card
//! ft-96023b34): validate with the pure `*_dims` validators (so a malformed
//! call is refused with the CPU's variant, op name and detail), charge the
//! outputs, and send one command. The kernels are in
//! `kernels/ojas_vision.metal`; the device side is `device/cnn_dev.rs`.
//!
//! Numerics against the CPU reference (`ojas-cpu/src/cnn_ops.rs`):
//!
//! - `avg_pool2d_forward` sums each window ascending in `f32` where the CPU
//!   sums in `f64`; the two agree to the `f32` rounding of a window's sum,
//!   which is at most `(area - 1) * 2^-24` of the window's `sum(|x|)` before
//!   the division (the tests hold that bound). A window of one value per
//!   output (`kernel == stride` with an area of 1) and the non-overlapping
//!   backward (each input covered once: a copy and one division) are bit for
//!   bit the CPU's, because `precise::divide` is the correctly rounded `f32`
//!   quotient. The backward of overlapping windows sums the covering `dy` in
//!   `f32`: the same bound. The window area converts to `f32` exactly only up
//!   to 2^24, so a larger one is `Unsupported`, forward and backward alike.
//! - BatchNorm2d sums per channel on a fixed tree (`VISION_REDUCE_THREADS`
//!   lanes each summing a strided share from the front, then a pairwise
//!   halving), in `f32`; the CPU's are `f64`. The statistics, the running
//!   statistics and the gradients therefore agree to the `f32` rounding of
//!   those sums, not bit for bit. The CPU is the more accurate of the two and
//!   is the Exact-tier reference; it is not made to copy the GPU's tree
//!   (which would make the reference less accurate and tie it to a threadgroup
//!   size), so the card's "running statistics bit-identical CPU vs Metal" is
//!   NOT MET and the tests hold a derived tolerance instead. Training with
//!   `N * H * W` above 2^24 is `Unsupported` (the count converts to `f32`
//!   exactly only up to there).
//! - Overflow: the kernels sum (and square) in `f32`, the CPU in `f64`, so a
//!   value the CPU survives can overflow here and surface as a deferred
//!   `NonFinite` at the next sync: `avg_pool2d` of four `f32::MAX` (the CPU's
//!   mean is `f32::MAX`), and BatchNorm2d training with `|x|` near 1e20 (the
//!   squared deviations are ~1e40). The CPU is the only tier that answers
//!   these; the Metal test `f32_overflow_in_a_sum_is_a_deferred_fault_where_the_cpu_f64_path_survives`
//!   pins it.
//! - Both backward passes of BatchNorm2d are deterministic: no atomics, every
//!   sum on the fixed tree, every element written by one thread.

use ojas_core::shapes::{batch_norm_backward_dims, batch_norm_forward_dims, BatchNormDims};
use ojas_core::spatial::{avg_pool2d_backward_dims, avg_pool2d_forward_dims, AvgPool2dDims};
use ojas_core::{AffineGrad, BatchNormOut, OjasError, RunningStats, Tensor};

use super::pool::geometry;
use super::{product, u32_dim, MetalBackend, Res};
use crate::link::{metal_err, BatchNormGeom, Cmd};

/// The largest count whose `f32` conversion is exact: the kernels divide by
/// a window's area, and by N * H * W in training.
const MAX_EXACT_COUNT: usize = 1 << 24;

fn count_fits(op: &'static str, what: &str, count: usize) -> Res<()> {
    if count > MAX_EXACT_COUNT {
        return Err(OjasError::Unsupported {
            op,
            detail: format!("{what} {count} exceeds the kernel's exact f32 count 2^24"),
        });
    }
    Ok(())
}

fn window_area_fits(op: &'static str, dims: &AvgPool2dDims) -> Res<()> {
    let area = product(op, &dims.kernel)?;
    count_fits(op, "a pooling window of", area)
}

/// The kernel geometry of validated BatchNorm2d `dims`, with the 32-bit cap
/// on the element count the kernels index with.
fn bn_geometry(op: &'static str, dims: &BatchNormDims) -> Res<BatchNormGeom> {
    u32_dim(op, product(op, &[dims.batch, dims.channels, dims.spatial])?)?;
    Ok(BatchNormGeom {
        batch: u32_dim(op, dims.batch)?,
        channels: u32_dim(op, dims.channels)?,
        spatial: u32_dim(op, dims.spatial)?,
    })
}

impl MetalBackend {
    /// `avg_pool2d_forward` on `ojas_avg_pool2d_fwd`, one thread an output.
    pub(super) fn cnn_avg_pool_forward(
        &self,
        input: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Res<Tensor> {
        const OP: &str = "avg_pool2d_forward";
        let dims = avg_pool2d_forward_dims(input, kernel, stride)?;
        window_area_fits(OP, &dims)?;
        let x = self.f32(OP, input)?;
        let geom = geometry(OP, &dims)?;
        self.one(OP, &dims.out_shape(), 0, Cmd::AvgPool2d { x, geom })
    }

    /// `avg_pool2d_backward` on `ojas_avg_pool2d_bwd`, one thread an input
    /// element. `input` supplies the shape only: it is not bound.
    pub(super) fn cnn_avg_pool_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Res<Tensor> {
        const OP: &str = "avg_pool2d_backward";
        let dims = avg_pool2d_backward_dims(input, grad_output, kernel, stride)?;
        window_area_fits(OP, &dims)?;
        let dy = self.f32(OP, grad_output)?;
        let geom = geometry(OP, &dims)?;
        self.one(
            OP,
            &[dims.batch, dims.channels, dims.height, dims.width],
            0,
            Cmd::AvgPool2dBwd { dy, geom },
        )
    }

    /// `batch_norm_forward`: `ojas_bn_stats` then `ojas_bn_apply`. The
    /// outputs are, in order, `y`, the saved mean and invstd and, in training
    /// mode, the updated running mean and variance; nothing else is allocated.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn cnn_batch_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        running_mean: &Tensor,
        running_var: &Tensor,
        training: bool,
        momentum: f32,
        eps: f32,
    ) -> Res<BatchNormOut> {
        const OP: &str = "batch_norm_forward";
        let dims = batch_norm_forward_dims(
            input,
            weight,
            bias,
            running_mean,
            running_var,
            training,
            momentum,
            eps,
        )?;
        if training {
            count_fits(OP, "N * H * W of", dims.count())?;
        }
        let args = [
            self.f32(OP, input)?,
            self.f32(OP, weight)?,
            self.f32(OP, bias)?,
            self.f32(OP, running_mean)?,
            self.f32(OP, running_var)?,
        ];
        let geom = bn_geometry(OP, &dims)?;
        let per_channel = [dims.channels];
        let mut shapes: Vec<&[usize]> = vec![input.shape(), &per_channel[..], &per_channel[..]];
        if training {
            shapes.extend([&per_channel[..], &per_channel[..]]);
        }
        let cmd = Cmd::BatchNorm {
            args,
            geom,
            training,
            momentum,
            eps,
        };
        let mut out = self.outputs(OP, &shapes, 0, cmd)?.into_iter();
        let mut next = || {
            out.next()
                .ok_or_else(|| metal_err(format!("{OP}: missing outputs")))
        };
        let (output, saved_mean, saved_invstd) = (next()?, next()?, next()?);
        let running = if training {
            Some(RunningStats {
                mean: next()?,
                var: next()?,
            })
        } else {
            None
        };
        Ok(BatchNormOut {
            output,
            saved_mean,
            saved_invstd,
            running,
        })
    }

    /// `batch_norm_backward`: `ojas_bn_bwd_sums` then `ojas_bn_bwd_dx`; the
    /// outputs are `dx`, `dweight` and `dbias`.
    pub(super) fn cnn_batch_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        saved_mean: &Tensor,
        saved_invstd: &Tensor,
        grad_output: &Tensor,
        training: bool,
    ) -> Res<AffineGrad> {
        const OP: &str = "batch_norm_backward";
        let dims = batch_norm_backward_dims(
            input,
            weight,
            saved_mean,
            saved_invstd,
            grad_output,
            training,
        )?;
        if training {
            count_fits(OP, "N * H * W of", dims.count())?;
        }
        let args = [
            self.f32(OP, input)?,
            self.f32(OP, weight)?,
            self.f32(OP, saved_mean)?,
            self.f32(OP, saved_invstd)?,
            self.f32(OP, grad_output)?,
        ];
        let geom = bn_geometry(OP, &dims)?;
        let per_channel = [dims.channels];
        let shapes: [&[usize]; 3] = [input.shape(), &per_channel[..], &per_channel[..]];
        let cmd = Cmd::BatchNormBwd {
            args,
            geom,
            training,
        };
        let mut out = self.outputs(OP, &shapes, 0, cmd)?.into_iter();
        match (out.next(), out.next(), out.next()) {
            (Some(input), Some(weight), Some(bias)) => Ok(AffineGrad {
                input,
                weight,
                bias,
            }),
            _ => Err(metal_err(format!("{OP}: missing outputs"))),
        }
    }
}
