//! Host side of the backwards of relu, slice and bilinear resampling on
//! `MetalBackend` (cards ft-4f11ce5a and ft-96023b34): validate with the pure
//! `*_dims` validators (so a malformed call is refused with the CPU's variant,
//! op name and detail), charge the output, and send one command. The kernels
//! are in `kernels/ojas_vision.metal`; the device side is
//! `device/vision_bwd_dev.rs`.
//!
//! Numerics against the CPU references:
//!
//! - `relu_backward` and `slice_backward` are selects and copies: bit for bit
//!   the CPU's (a negative gradient under a non-positive input is +0, and the
//!   rows outside the slice are +0).
//! - `interpolate_bilinear_backward` is a gather per input pixel over tables
//!   built here from the forward's own taps (the same `f32` formulas as
//!   `ojas-cpu`'s `bilinear_axis` and the Metal forward kernel), so nothing is
//!   scattered and no atomics are used. The CPU sums each input's products in
//!   `f64`, the kernel in `f32`: they agree to the `f32` rounding of a sum of
//!   at most (outputs reading it in y) * (outputs reading it in x) products,
//!   which the tests bound.

use ojas_core::shapes::{relu_backward_dims, slice_backward_dims};
use ojas_core::spatial::interpolate_bilinear_backward_dims;
use ojas_core::Tensor;

use super::{bilinear_scale, overflow, product, u32_dim, MetalBackend, Res};
use crate::link::{AxisTable, BilinearGeom, Cmd};

/// One bilinear axis seen from the input side, with the forward's `f32` taps:
/// the CPU's `AxisGather`, in `f32`.
fn axis_table(op: &'static str, size: usize, out: usize, align_corners: bool) -> Res<AxisTable> {
    let scale = bilinear_scale(size, out, align_corners);
    let taps: Vec<(usize, usize, f32)> = (0..out)
        .map(|o| {
            let src = if align_corners {
                scale * o as f32
            } else {
                (scale * (o as f32 + 0.5) - 0.5).max(0.0)
            };
            let i0 = (src.floor() as usize).min(size - 1);
            let lambda = (src - i0 as f32).clamp(0.0, 1.0);
            (i0, i0 + usize::from(i0 + 1 < size), lambda)
        })
        .collect();
    let mut starts = vec![0usize; size + 1];
    for &(i0, i1, _) in &taps {
        starts[i0 + 1] += 1;
        if i1 != i0 {
            starts[i1 + 1] += 1;
        }
    }
    let mut run = 0usize;
    for s in &mut starts {
        run += *s;
        *s = run;
    }
    let mut next = starts.clone();
    let mut table = AxisTable {
        starts: starts
            .iter()
            .map(|&s| u32::try_from(s).map_err(|_| overflow(op)))
            .collect::<Res<Vec<u32>>>()?,
        taps: vec![0; run],
        weights: vec![0; run],
    };
    for (o, &(i0, i1, lambda)) in taps.iter().enumerate() {
        let (w0, w1) = (1.0 - lambda, lambda);
        if i1 == i0 {
            table.taps[next[i0]] = o as u32;
            table.weights[next[i0]] = (w0 + w1).to_bits();
            next[i0] += 1;
        } else {
            table.taps[next[i0]] = o as u32;
            table.weights[next[i0]] = w0.to_bits();
            next[i0] += 1;
            table.taps[next[i1]] = o as u32;
            table.weights[next[i1]] = w1.to_bits();
            next[i1] += 1;
        }
    }
    Ok(table)
}

impl MetalBackend {
    /// `relu_backward` on `ojas_relu_bwd`.
    pub(super) fn vision_relu_backward(&self, input: &Tensor, grad_output: &Tensor) -> Res<Tensor> {
        const OP: &str = "relu_backward";
        relu_backward_dims(input, grad_output)?;
        ojas_core::backend_contract::refuse_bf16_pointwise(OP, &[input, grad_output])?;
        let (x, gy) = (self.f32(OP, input)?, self.f32(OP, grad_output)?);
        self.one(OP, input.shape(), 0, Cmd::ReluBwd { x, gy })
    }

    /// `slice_backward` on `ojas_slice_bwd`.
    pub(super) fn vision_slice_backward(
        &self,
        grad_output: &Tensor,
        in_shape: &[usize],
        axis: usize,
        start: usize,
    ) -> Res<Tensor> {
        const OP: &str = "slice_backward";
        let dims = slice_backward_dims(grad_output, in_shape, axis, start)?;
        ojas_core::backend_contract::refuse_bf16_pointwise(OP, &[grad_output])?;
        let g = self.f32(OP, grad_output)?;
        u32_dim(OP, product(OP, in_shape)?)?;
        let cmd = Cmd::SliceBwd {
            g,
            dims: [
                u32_dim(OP, dims.outer)?,
                u32_dim(OP, dims.inner)?,
                u32_dim(OP, dims.axis_len)?,
                u32_dim(OP, dims.start)?,
                u32_dim(OP, dims.len)?,
            ],
        };
        self.one(OP, in_shape, 0, cmd)
    }

    /// `interpolate_bilinear_backward` on `ojas_bilinear_bwd`. The two axis
    /// tables are host data sent with the command and charged as scratch.
    pub(super) fn vision_bilinear_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        align_corners: bool,
    ) -> Res<Tensor> {
        const OP: &str = "interpolate_bilinear_backward";
        let dims = interpolate_bilinear_backward_dims(input, grad_output)?;
        let (x, dy) = (self.f32(OP, input)?, self.f32(OP, grad_output)?);
        let geom = BilinearGeom {
            planes: u32_dim(OP, product(OP, &[dims.batch, dims.channels])?)?,
            h: u32_dim(OP, dims.height)?,
            w: u32_dim(OP, dims.width)?,
            oh: u32_dim(OP, dims.out_height)?,
            ow: u32_dim(OP, dims.out_width)?,
            scale_y: bilinear_scale(dims.height, dims.out_height, align_corners),
            scale_x: bilinear_scale(dims.width, dims.out_width, align_corners),
            align_corners,
        };
        u32_dim(
            OP,
            product(OP, &[dims.batch, dims.channels, dims.height, dims.width])?,
        )?;
        u32_dim(OP, product(OP, &dims.out_shape())?)?;
        // Per axis: starts, then at most two taps and two weights an output.
        // The host tables and their device copies are charged before either
        // exists (the host words here, held through the call; the device words
        // as the command's scratch), so a cap refuses a huge output instead of
        // growing the process.
        let words = |size: usize, out: usize| size + 1 + 4 * out;
        let scratch = words(dims.height, dims.out_height)
            .checked_add(words(dims.width, dims.out_width))
            .ok_or_else(|| overflow(OP))?;
        let _host_tables = self.reserve(OP, scratch)?;
        let ys = axis_table(OP, dims.height, dims.out_height, align_corners)?;
        let xs = axis_table(OP, dims.width, dims.out_width, align_corners)?;
        self.one(
            OP,
            &[dims.batch, dims.channels, dims.height, dims.width],
            scratch,
            Cmd::BilinearBwd {
                x,
                dy,
                geom,
                ys,
                xs,
            },
        )
    }
}
