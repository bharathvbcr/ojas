//! Spatial (2D vision + interleaved RoPE) ops on `WgpuBackend`.
//! Every backward pass is gather-only (zero float atomics).

use ojas_core::spatial::{
    avg_pool2d_backward_dims, avg_pool2d_forward_dims, conv2d_backward_dims, conv2d_forward_dims,
    conv_transpose2d_backward_dims, conv_transpose2d_forward_dims,
    interpolate_bilinear_backward_dims, interpolate_bilinear_forward_dims,
    max_pool2d_backward_dims, max_pool2d_forward_dims, rope_interleaved_backward_dims,
    rope_interleaved_forward_dims, BilinearDims, Conv2dDims, ConvTranspose2dDims,
    InterleavedRopeDims, MaxPool2dDims,
};
use ojas_core::{Conv2dParams, ConvGrad, ConvTranspose2dParams, DType, OjasError, Tensor};
use ojas_kernels::WgslModule;

use super::{
    bind, k, product, u, Job, Kernel, Mm, Op, WgpuBackend, AVGPOOL2D_B, AVGPOOL2D_F, BILINEAR_B,
    BILINEAR_F, CONV2D_B, CONV2D_F, CONVT2D_B, CONVT2D_F, MAXPOOL2D_B, MAXPOOL2D_F, NARROW_BF16,
    ROPE_INT_B, ROPE_INT_F,
};
use crate::context::{Binding, Slot::R, Slot::W};

const IM2COL: Kernel = k(WgslModule::Spatial, "im2col", &[R(2), W(6)]);
const COL2IM: Kernel = k(WgslModule::Spatial, "col2im", &[R(2), R(3), W(6)]);
const NCHW_FROM_NPC: Kernel = k(WgslModule::Spatial, "nchw_from_npc", &[R(2), R(3), W(6)]);
const NPC_FROM_NCHW: Kernel = k(WgslModule::Spatial, "npc_from_nchw", &[R(2), W(6)]);
const CHAN_SUM_PARTIAL: Kernel = k(WgslModule::Spatial, "chan_sum_partial", &[R(2), W(6)]);
const CHAN_SUM_FINISH: Kernel = k(WgslModule::Spatial, "chan_sum_finish", &[R(2), W(6)]);

const DWCONV_FWD: Kernel = k(WgslModule::Spatial, "dwconv_fwd", &[R(2), R(3), R(4), W(6)]);
const DWCONV_BWD_DX: Kernel = k(WgslModule::Spatial, "dwconv_bwd_dx", &[R(2), R(3), W(6)]);
const DWCONV_BWD_DW: Kernel = k(WgslModule::Spatial, "dwconv_bwd_dw", &[R(2), R(3), W(6)]);

const MAX_POOL2D_FWD: Kernel = k(WgslModule::Spatial, "max_pool2d_fwd", &[R(2), W(6)]);
const MAX_POOL2D_BWD: Kernel = k(WgslModule::Spatial, "max_pool2d_bwd", &[R(2), R(3), W(6)]);
const AVG_POOL2D_FWD: Kernel = k(WgslModule::Spatial, "avg_pool2d_fwd", &[R(2), W(6)]);
const AVG_POOL2D_BWD: Kernel = k(WgslModule::Spatial, "avg_pool2d_bwd", &[R(2), W(6)]);

const BILINEAR_FWD: Kernel = k(WgslModule::Spatial, "bilinear_fwd", &[R(2), W(6)]);
const BILINEAR_BWD: Kernel = k(
    WgslModule::Spatial,
    "bilinear_bwd",
    &[R(2), R(3), R(5), W(6)],
);
const ROPE_INTERLEAVED: Kernel = k(
    WgslModule::Spatial,
    "rope_interleaved",
    &[R(2), R(3), R(4), W(6)],
);

/// Refuses unsupported conv2d configurations after shape validation.
/// Returns `Ok(true)` for depthwise (`groups == Cin == Cout`), `Ok(false)` for
/// standard (`groups == 1`).
fn classify_conv2d(op: Op, d: &Conv2dDims) -> Result<bool, OjasError> {
    if d.params.dilation != [1, 1] {
        return Err(OjasError::Unsupported {
            op: op.name(),
            detail: format!(
                "conv2d dilation {:?} is not supported (only [1, 1])",
                d.params.dilation
            ),
        });
    }
    if d.params.groups == 1 {
        return Ok(false);
    }
    if d.params.groups == d.in_channels && d.in_channels == d.out_channels {
        return Ok(true);
    }
    Err(OjasError::Unsupported {
        op: op.name(),
        detail: format!(
            "conv2d groups={} with in_channels={}, out_channels={} is not supported \
             (only groups=1 or depthwise groups=in_channels=out_channels)",
            d.params.groups, d.in_channels, d.out_channels
        ),
    })
}

fn bilinear_axis(size: usize, out: usize, align_corners: bool) -> Vec<(usize, usize, f32)> {
    let scale = if align_corners {
        if out > 1 {
            (size - 1) as f32 / (out - 1) as f32
        } else {
            0.0
        }
    } else {
        size as f32 / out as f32
    };
    (0..out)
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
        .collect()
}

/// Compressed CSR gather table for one bilinear axis: `(starts, out_indices, weights)`.
fn axis_gather_csr(size: usize, out: usize, align_corners: bool) -> (Vec<u32>, Vec<u32>, Vec<f32>) {
    let axis = bilinear_axis(size, out, align_corners);
    let mut starts = vec![0usize; size + 1];
    for &(i0, i1, _) in &axis {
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
    let mut idx = vec![0u32; run];
    let mut wts = vec![0.0f32; run];
    for (o, &(i0, i1, lambda)) in axis.iter().enumerate() {
        let (w0, w1) = (1.0f32 - lambda, lambda);
        if i1 == i0 {
            idx[next[i0]] = o as u32;
            wts[next[i0]] = w0 + w1;
            next[i0] += 1;
        } else {
            idx[next[i0]] = o as u32;
            wts[next[i0]] = w0;
            next[i0] += 1;
            idx[next[i1]] = o as u32;
            wts[next[i1]] = w1;
            next[i1] += 1;
        }
    }
    let starts_u32 = starts.into_iter().map(|v| v as u32).collect();
    (starts_u32, idx, wts)
}

/// Returns `true` when a 1D strided window `[o * stride - pad, o * stride - pad + kernel)`
/// over `o in 0..out` can leave at least one index in `0..size` unvisited.
fn axis_has_unvisited(size: usize, out: usize, kernel: usize, stride: usize, pad: usize) -> bool {
    if out == 0 {
        return size > 0;
    }
    if stride > kernel && out > 1 {
        return true;
    }
    let covered = (out - 1).saturating_mul(stride).saturating_add(kernel);
    covered < size.saturating_add(pad)
}

/// Returns `true` when either spatial axis of a 2D strided window can leave
/// input pixels unvisited.
fn spatial_has_unvisited(
    size: [usize; 2],
    out: [usize; 2],
    kernel: [usize; 2],
    stride: [usize; 2],
    pad: [usize; 2],
) -> bool {
    axis_has_unvisited(size[0], out[0], kernel[0], stride[0], pad[0])
        || axis_has_unvisited(size[1], out[1], kernel[1], stride[1], pad[1])
}

impl WgpuBackend {
    #[allow(clippy::too_many_arguments)]
    fn chan_sum_into(
        &self,
        op: Op,
        job: &mut Job<'_>,
        src: &dyn Binding,
        dst: &dyn Binding,
        batch: usize,
        channels: usize,
        spatial: usize,
    ) -> Result<(), OjasError> {
        let max = self.ctx.limits().max_compute_workgroups_per_dimension;
        let chunks = (batch * spatial)
            .div_ceil(4096)
            .min(64)
            .min((max as usize).max(1))
            .max(1);
        let gx = u(op, chunks)?;
        let gy = u(op, channels)?;
        if gx > max || gy > max {
            return Err(OjasError::OutOfRange {
                op: op.name(),
                detail: format!("channel sum grid ({gx}, {gy}) exceeds {max} per axis"),
            });
        }
        let part_elems = product(op, &[channels, chunks])?;
        let part = job.scratch((part_elems as u64) * 4)?;
        job.dispatch(
            &CHAN_SUM_PARTIAL,
            &[
                u(op, batch)?,
                u(op, channels)?,
                u(op, spatial)?,
                u(op, chunks)?,
            ],
            &[src, &part],
            (gx, gy, 1),
        )?;
        job.dispatch(
            &CHAN_SUM_FINISH,
            &[u(op, channels)?, u(op, chunks)?],
            &[&part, dst],
            self.groups(channels)?,
        )
    }

    pub(super) fn conv2d_forward_impl(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        params: Conv2dParams,
    ) -> Result<Tensor, OjasError> {
        let op = CONV2D_F;
        let d = conv2d_forward_dims(input, weight, bias, params)?;
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let bv = bias.map(|b| self.placed(op, b)).transpose()?;
        let depthwise = classify_conv2d(op, &d)?;
        let out_shape = d.out_shape();
        let out_elems = product(op, &out_shape)?;

        let input_partial = spatial_has_unvisited(
            [d.height, d.width],
            [d.out_height, d.out_width],
            d.kernel,
            d.params.stride,
            d.params.padding,
        );

        if depthwise {
            let grid = self.lanes(out_elems)?;
            let (y, yb) = self.out(op, &out_shape)?;
            let mut job = self.job(op);
            let xb = bind(op, &mut job, &xv)?;
            let wb = bind(op, &mut job, &wv)?;
            let bb = match &bv {
                Some(b) => Some(bind(op, &mut job, b)?),
                None => None,
            };
            if input_partial {
                self.check_finite_f32(op, &mut job, &xv, &xb)?;
            }
            let b_ref: &dyn Binding = match &bb {
                Some(b) => b,
                None => &wb,
            };
            job.dispatch(
                &DWCONV_FWD,
                &[
                    u(op, d.batch)?,
                    u(op, d.in_channels)?,
                    u(op, d.height)?,
                    u(op, d.width)?,
                    u(op, d.out_height)?,
                    u(op, d.out_width)?,
                    u(op, d.kernel[0])?,
                    u(op, d.kernel[1])?,
                    u(op, d.params.stride[0])?,
                    u(op, d.params.stride[1])?,
                    u(op, d.params.padding[0])?,
                    u(op, d.params.padding[1])?,
                    u32::from(bv.is_some()),
                ],
                &[&xb, &wb, b_ref, &yb],
                grid,
            )?;
            job.commit()?;
            return Ok(y);
        }

        // Standard conv2d (groups == 1): im2col + gemm_nt + nchw_from_npc (with bias).
        let p = product(op, &[d.out_height, d.out_width])?;
        let m = product(op, &[d.batch, p])?;
        let k_dim = product(op, &[d.in_channels, d.kernel[0], d.kernel[1]])?;
        let col_elems = product(op, &[m, k_dim])?;
        self.fits(op, col_elems)?;
        self.fits(op, out_elems)?;
        let (y, yb) = self.out(op, &out_shape)?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let wb = bind(op, &mut job, &wv)?;
        let bb = match &bv {
            Some(b) => Some(bind(op, &mut job, b)?),
            None => None,
        };
        if input_partial {
            self.check_finite_f32(op, &mut job, &xv, &xb)?;
        }
        let col = job.scratch((col_elems as u64) * 4)?;
        job.dispatch(
            &IM2COL,
            &[
                u(op, d.batch)?,
                u(op, d.in_channels)?,
                u(op, d.height)?,
                u(op, d.width)?,
                u(op, d.out_height)?,
                u(op, d.out_width)?,
                u(op, d.kernel[0])?,
                u(op, d.kernel[1])?,
                u(op, d.params.stride[0])?,
                u(op, d.params.stride[1])?,
                u(op, d.params.padding[0])?,
                u(op, d.params.padding[1])?,
            ],
            &[&xb, &col],
            self.lanes(col_elems)?,
        )?;
        let y_npc = job.scratch((out_elems as u64) * 4)?;
        self.gemm(
            op,
            &mut job,
            Mm::Nt,
            &col,
            &wb,
            &y_npc,
            (m, d.out_channels, k_dim),
            [k_dim, 1, 1, k_dim],
        )?;
        let b_ref: &dyn Binding = match &bb {
            Some(b) => b,
            None => &wb,
        };
        job.dispatch(
            &NCHW_FROM_NPC,
            &[
                u(op, d.batch)?,
                u(op, d.out_channels)?,
                u(op, p)?,
                u32::from(bv.is_some()),
            ],
            &[&y_npc, b_ref, &yb],
            self.lanes(out_elems)?,
        )?;
        job.commit()?;
        Ok(y)
    }

    pub(super) fn conv2d_backward_impl(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        grad_output: &Tensor,
        params: Conv2dParams,
    ) -> Result<ConvGrad, OjasError> {
        let op = CONV2D_B;
        let d = conv2d_backward_dims(input, weight, bias, grad_output, params)?;
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let bv = bias.map(|b| self.placed(op, b)).transpose()?;
        let gv = self.placed(op, grad_output)?;
        let depthwise = classify_conv2d(op, &d)?;
        let p = product(op, &[d.out_height, d.out_width])?;
        let input_partial = spatial_has_unvisited(
            [d.height, d.width],
            [d.out_height, d.out_width],
            d.kernel,
            d.params.stride,
            d.params.padding,
        );

        if depthwise {
            let (gx, gxb) = self.out(op, xv.shape())?;
            let (gw, gwb) = self.out(op, wv.shape())?;
            let gbias = if bv.is_some() {
                Some(self.out(op, &[d.out_channels])?)
            } else {
                None
            };
            let mut job = self.job(op);
            let xb = bind(op, &mut job, &xv)?;
            let wb = bind(op, &mut job, &wv)?;
            let dy = bind(op, &mut job, &gv)?;
            if input_partial {
                self.check_finite_f32(op, &mut job, &xv, &xb)?;
            }
            if let Some(b) = &bv {
                let bb = bind(op, &mut job, b)?;
                self.check_finite(op, &mut job, &bb, d.out_channels)?;
            }
            let words = [
                u(op, d.batch)?,
                u(op, d.in_channels)?,
                u(op, d.height)?,
                u(op, d.width)?,
                u(op, d.out_height)?,
                u(op, d.out_width)?,
                u(op, d.kernel[0])?,
                u(op, d.kernel[1])?,
                u(op, d.params.stride[0])?,
                u(op, d.params.stride[1])?,
                u(op, d.params.padding[0])?,
                u(op, d.params.padding[1])?,
            ];
            job.dispatch(
                &DWCONV_BWD_DX,
                &words,
                &[&dy, &wb, &gxb],
                self.lanes(xv.elems)?,
            )?;
            job.dispatch(
                &DWCONV_BWD_DW,
                &words,
                &[&xb, &dy, &gwb],
                self.groups(wv.elems)?,
            )?;
            let bias_out = if let Some((gb_t, gb_b)) = gbias {
                self.chan_sum_into(op, &mut job, &dy, &gb_b, d.batch, d.out_channels, p)?;
                Some(gb_t)
            } else {
                None
            };
            job.commit()?;
            return Ok(ConvGrad {
                input: gx,
                weight: gw,
                bias: bias_out,
            });
        }

        // Standard conv2d backward (groups == 1): gather-only col2im + GEMMs.
        let m = product(op, &[d.batch, p])?;
        let k_dim = product(op, &[d.in_channels, d.kernel[0], d.kernel[1]])?;
        let col_elems = product(op, &[m, k_dim])?;
        self.fits(op, col_elems)?;
        self.fits(op, gv.elems)?;
        let (gx, gxb) = self.out(op, xv.shape())?;
        let (gw, gwb) = self.out(op, wv.shape())?;
        let gbias = if bv.is_some() {
            Some(self.out(op, &[d.out_channels])?)
        } else {
            None
        };
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let wb = bind(op, &mut job, &wv)?;
        let dy = bind(op, &mut job, &gv)?;
        if input_partial {
            self.check_finite_f32(op, &mut job, &xv, &xb)?;
        }
        if let Some(b) = &bv {
            let bb = bind(op, &mut job, b)?;
            self.check_finite(op, &mut job, &bb, d.out_channels)?;
        }
        let dy_npc = job.scratch((gv.elems as u64) * 4)?;
        job.dispatch(
            &NPC_FROM_NCHW,
            &[u(op, d.batch)?, u(op, d.out_channels)?, u(op, p)?],
            &[&dy, &dy_npc],
            self.lanes(gv.elems)?,
        )?;
        let col = job.scratch((col_elems as u64) * 4)?;
        let conv_words = [
            u(op, d.batch)?,
            u(op, d.in_channels)?,
            u(op, d.height)?,
            u(op, d.width)?,
            u(op, d.out_height)?,
            u(op, d.out_width)?,
            u(op, d.kernel[0])?,
            u(op, d.kernel[1])?,
            u(op, d.params.stride[0])?,
            u(op, d.params.stride[1])?,
            u(op, d.params.padding[0])?,
            u(op, d.params.padding[1])?,
        ];
        job.dispatch(&IM2COL, &conv_words, &[&xb, &col], self.lanes(col_elems)?)?;
        // dW [Cout, K] = dy_npc [M, Cout]^T @ col [M, K]
        self.gemm(
            op,
            &mut job,
            Mm::Tn,
            &dy_npc,
            &col,
            &gwb,
            (d.out_channels, k_dim, m),
            [1, d.out_channels, k_dim, 1],
        )?;
        // dcol [M, K] = dy_npc [M, Cout] @ W [Cout, K] (reuse `col` scratch)
        self.gemm(
            op,
            &mut job,
            Mm::Nn,
            &dy_npc,
            &wb,
            &col,
            (m, k_dim, d.out_channels),
            [d.out_channels, 1, k_dim, 1],
        )?;
        let col2im_words = [
            conv_words[0],
            conv_words[1],
            conv_words[2],
            conv_words[3],
            conv_words[4],
            conv_words[5],
            conv_words[6],
            conv_words[7],
            conv_words[8],
            conv_words[9],
            conv_words[10],
            conv_words[11],
            0,
        ];
        job.dispatch(
            &COL2IM,
            &col2im_words,
            &[&col, &wb, &gxb],
            self.lanes(xv.elems)?,
        )?;
        let bias_out = if let Some((gb_t, gb_b)) = gbias {
            self.chan_sum_into(op, &mut job, &dy, &gb_b, d.batch, d.out_channels, p)?;
            Some(gb_t)
        } else {
            None
        };
        job.commit()?;
        Ok(ConvGrad {
            input: gx,
            weight: gw,
            bias: bias_out,
        })
    }

    pub(super) fn conv_transpose2d_forward_impl(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        params: ConvTranspose2dParams,
    ) -> Result<Tensor, OjasError> {
        let op = CONVT2D_F;
        let d: ConvTranspose2dDims = conv_transpose2d_forward_dims(input, weight, bias, params)?;
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let bv = bias.map(|b| self.placed(op, b)).transpose()?;
        let out_shape = d.out_shape();
        let out_elems = product(op, &out_shape)?;
        let in_p = product(op, &[d.height, d.width])?;
        let m = product(op, &[d.batch, in_p])?;
        let k_dim = product(op, &[d.out_channels, d.kernel[0], d.kernel[1]])?;
        let col_elems = product(op, &[m, k_dim])?;
        self.fits(op, xv.elems)?;
        self.fits(op, col_elems)?;
        let (y, yb) = self.out(op, &out_shape)?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let wb = bind(op, &mut job, &wv)?;
        let bb = match &bv {
            Some(b) => Some(bind(op, &mut job, b)?),
            None => None,
        };
        let x_npc = job.scratch((xv.elems as u64) * 4)?;
        job.dispatch(
            &NPC_FROM_NCHW,
            &[u(op, d.batch)?, u(op, d.in_channels)?, u(op, in_p)?],
            &[&xb, &x_npc],
            self.lanes(xv.elems)?,
        )?;
        let col = job.scratch((col_elems as u64) * 4)?;
        // col [N*H*W, Cout*Kh*Kw] = x_npc [N*H*W, Cin] @ W [Cin, Cout*Kh*Kw]
        self.gemm(
            op,
            &mut job,
            Mm::Nn,
            &x_npc,
            &wb,
            &col,
            (m, k_dim, d.in_channels),
            [d.in_channels, 1, k_dim, 1],
        )?;
        let b_ref: &dyn Binding = match &bb {
            Some(b) => b,
            None => &wb,
        };
        // Gather-only col2im into [N, Cout, Oh, Ow] with optional bias!
        job.dispatch(
            &COL2IM,
            &[
                u(op, d.batch)?,
                u(op, d.out_channels)?,
                u(op, d.out_height)?,
                u(op, d.out_width)?,
                u(op, d.height)?,
                u(op, d.width)?,
                u(op, d.kernel[0])?,
                u(op, d.kernel[1])?,
                u(op, d.params.stride[0])?,
                u(op, d.params.stride[1])?,
                u(op, d.params.padding[0])?,
                u(op, d.params.padding[1])?,
                u32::from(bv.is_some()),
            ],
            &[&col, b_ref, &yb],
            self.lanes(out_elems)?,
        )?;
        job.commit()?;
        Ok(y)
    }

    pub(super) fn conv_transpose2d_backward_impl(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        grad_output: &Tensor,
        params: ConvTranspose2dParams,
    ) -> Result<ConvGrad, OjasError> {
        let op = CONVT2D_B;
        let d = conv_transpose2d_backward_dims(input, weight, bias, grad_output, params)?;
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let bv = bias.map(|b| self.placed(op, b)).transpose()?;
        let gv = self.placed(op, grad_output)?;
        let in_p = product(op, &[d.height, d.width])?;
        let out_p = product(op, &[d.out_height, d.out_width])?;
        let m = product(op, &[d.batch, in_p])?;
        let k_dim = product(op, &[d.out_channels, d.kernel[0], d.kernel[1]])?;
        let col_elems = product(op, &[m, k_dim])?;
        self.fits(op, xv.elems)?;
        self.fits(op, col_elems)?;
        let (gx, gxb) = self.out(op, xv.shape())?;
        let (gw, gwb) = self.out(op, wv.shape())?;
        let gbias = if bv.is_some() {
            Some(self.out(op, &[d.out_channels])?)
        } else {
            None
        };
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let wb = bind(op, &mut job, &wv)?;
        let dy = bind(op, &mut job, &gv)?;
        if let Some(b) = &bv {
            let bb = bind(op, &mut job, b)?;
            self.check_finite(op, &mut job, &bb, d.out_channels)?;
        } else if spatial_has_unvisited(
            [d.out_height, d.out_width],
            [d.height, d.width],
            d.kernel,
            d.params.stride,
            d.params.padding,
        ) {
            self.check_finite_f32(op, &mut job, &gv, &dy)?;
        }
        // dy_col [N*H*W, Cout*Kh*Kw] = im2col(dy [N, Cout, Oh, Ow])
        let dy_col = job.scratch((col_elems as u64) * 4)?;
        job.dispatch(
            &IM2COL,
            &[
                u(op, d.batch)?,
                u(op, d.out_channels)?,
                u(op, d.out_height)?,
                u(op, d.out_width)?,
                u(op, d.height)?,
                u(op, d.width)?,
                u(op, d.kernel[0])?,
                u(op, d.kernel[1])?,
                u(op, d.params.stride[0])?,
                u(op, d.params.stride[1])?,
                u(op, d.params.padding[0])?,
                u(op, d.params.padding[1])?,
            ],
            &[&dy, &dy_col],
            self.lanes(col_elems)?,
        )?;
        // dx_npc [N*H*W, Cin] = dy_col [M, K] @ W [Cin, K]^T
        let dx_npc = job.scratch((xv.elems as u64) * 4)?;
        self.gemm(
            op,
            &mut job,
            Mm::Nt,
            &dy_col,
            &wb,
            &dx_npc,
            (m, d.in_channels, k_dim),
            [k_dim, 1, 1, k_dim],
        )?;
        job.dispatch(
            &NCHW_FROM_NPC,
            &[u(op, d.batch)?, u(op, d.in_channels)?, u(op, in_p)?, 0],
            &[&dx_npc, &wb, &gxb],
            self.lanes(xv.elems)?,
        )?;
        // dW [Cin, K] = x_npc [M, Cin]^T @ dy_col [M, K] (reuse dx_npc scratch for x_npc)
        job.dispatch(
            &NPC_FROM_NCHW,
            &[u(op, d.batch)?, u(op, d.in_channels)?, u(op, in_p)?],
            &[&xb, &dx_npc],
            self.lanes(xv.elems)?,
        )?;
        self.gemm(
            op,
            &mut job,
            Mm::Tn,
            &dx_npc,
            &dy_col,
            &gwb,
            (d.in_channels, k_dim, m),
            [1, d.in_channels, k_dim, 1],
        )?;
        let bias_out = if let Some((gb_t, gb_b)) = gbias {
            self.chan_sum_into(op, &mut job, &dy, &gb_b, d.batch, d.out_channels, out_p)?;
            Some(gb_t)
        } else {
            None
        };
        job.commit()?;
        Ok(ConvGrad {
            input: gx,
            weight: gw,
            bias: bias_out,
        })
    }

    fn pool_words(op: Op, d: &MaxPool2dDims) -> Result<[u32; 9], OjasError> {
        let planes = product(op, &[d.batch, d.channels])?;
        Ok([
            u(op, planes)?,
            u(op, d.height)?,
            u(op, d.width)?,
            u(op, d.out_height)?,
            u(op, d.out_width)?,
            u(op, d.kernel[0])?,
            u(op, d.kernel[1])?,
            u(op, d.stride[0])?,
            u(op, d.stride[1])?,
        ])
    }

    pub(super) fn max_pool2d_forward_impl(
        &self,
        input: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        let op = MAXPOOL2D_F;
        let d = max_pool2d_forward_dims(input, kernel, stride)?;
        let xv = self.placed(op, input)?;
        let out_shape = d.out_shape();
        let out_elems = product(op, &out_shape)?;
        let words = Self::pool_words(op, &d)?;
        let grid = self.lanes(out_elems)?;
        let (y, yb) = self.out(op, &out_shape)?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        if spatial_has_unvisited(
            [d.height, d.width],
            [d.out_height, d.out_width],
            d.kernel,
            d.stride,
            [0, 0],
        ) {
            self.check_finite_f32(op, &mut job, &xv, &xb)?;
        }
        job.dispatch(&MAX_POOL2D_FWD, &words, &[&xb, &yb], grid)?;
        job.commit()?;
        Ok(y)
    }

    pub(super) fn max_pool2d_backward_impl(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        let op = MAXPOOL2D_B;
        let d = max_pool2d_backward_dims(input, grad_output, kernel, stride)?;
        let xv = self.placed(op, input)?;
        let gv = self.placed(op, grad_output)?;
        let words = Self::pool_words(op, &d)?;
        let grid = self.lanes(xv.elems)?;
        let (gx, gxb) = self.out(op, xv.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let dy = bind(op, &mut job, &gv)?;
        if spatial_has_unvisited(
            [d.height, d.width],
            [d.out_height, d.out_width],
            d.kernel,
            d.stride,
            [0, 0],
        ) {
            self.check_finite_f32(op, &mut job, &xv, &xb)?;
        }
        job.dispatch(&MAX_POOL2D_BWD, &words, &[&xb, &dy, &gxb], grid)?;
        job.commit()?;
        Ok(gx)
    }

    pub(super) fn avg_pool2d_forward_impl(
        &self,
        input: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        let op = AVGPOOL2D_F;
        let d = avg_pool2d_forward_dims(input, kernel, stride)?;
        let xv = self.placed(op, input)?;
        let out_shape = d.out_shape();
        let out_elems = product(op, &out_shape)?;
        let words = Self::pool_words(op, &d)?;
        let grid = self.lanes(out_elems)?;
        let (y, yb) = self.out(op, &out_shape)?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        if spatial_has_unvisited(
            [d.height, d.width],
            [d.out_height, d.out_width],
            d.kernel,
            d.stride,
            [0, 0],
        ) {
            self.check_finite_f32(op, &mut job, &xv, &xb)?;
        }
        job.dispatch(&AVG_POOL2D_FWD, &words, &[&xb, &yb], grid)?;
        job.commit()?;
        Ok(y)
    }

    pub(super) fn avg_pool2d_backward_impl(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        let op = AVGPOOL2D_B;
        let d = avg_pool2d_backward_dims(input, grad_output, kernel, stride)?;
        let xv = self.placed(op, input)?;
        let gv = self.placed(op, grad_output)?;
        let words = Self::pool_words(op, &d)?;
        let grid = self.lanes(xv.elems)?;
        let (gx, gxb) = self.out(op, xv.shape())?;
        let mut job = self.job(op);
        let dy = bind(op, &mut job, &gv)?;
        job.dispatch(&AVG_POOL2D_BWD, &words, &[&dy, &gxb], grid)?;
        job.commit()?;
        Ok(gx)
    }

    pub(super) fn interpolate_bilinear_forward_impl(
        &self,
        input: &Tensor,
        out_size: [usize; 2],
        align_corners: bool,
    ) -> Result<Tensor, OjasError> {
        let op = BILINEAR_F;
        let d: BilinearDims = interpolate_bilinear_forward_dims(input, out_size)?;
        let xv = self.placed(op, input)?;
        let out_shape = d.out_shape();
        let out_elems = product(op, &out_shape)?;
        let planes = product(op, &[d.batch, d.channels])?;
        let grid = self.lanes(out_elems)?;
        let (y, yb) = self.out(op, &out_shape)?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        if d.out_height < d.height || d.out_width < d.width {
            self.check_finite_f32(op, &mut job, &xv, &xb)?;
        }
        job.dispatch(
            &BILINEAR_FWD,
            &[
                u(op, planes)?,
                u(op, d.height)?,
                u(op, d.width)?,
                u(op, d.out_height)?,
                u(op, d.out_width)?,
                u32::from(align_corners),
            ],
            &[&xb, &yb],
            grid,
        )?;
        job.commit()?;
        Ok(y)
    }

    pub(super) fn interpolate_bilinear_backward_impl(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        align_corners: bool,
    ) -> Result<Tensor, OjasError> {
        let op = BILINEAR_B;
        let d = interpolate_bilinear_backward_dims(input, grad_output)?;
        let xv = self.placed(op, input)?;
        let gv = self.placed(op, grad_output)?;
        let planes = product(op, &[d.batch, d.channels])?;
        let (ys, yi, yw) = axis_gather_csr(d.height, d.out_height, align_corners);
        let (xs, xi, xw) = axis_gather_csr(d.width, d.out_width, align_corners);
        let ny = yi.len();
        let mut csr = Vec::with_capacity(ys.len() + yi.len() + xs.len() + xi.len());
        csr.extend_from_slice(&ys);
        csr.extend_from_slice(&yi);
        csr.extend_from_slice(&xs);
        csr.extend_from_slice(&xi);
        let mut wts_bits = Vec::with_capacity(yw.len() + xw.len());
        for w in yw.into_iter().chain(xw) {
            wts_bits.push(w.to_bits());
        }
        let grid = self.lanes(xv.elems)?;
        let (gx, gxb) = self.out(op, xv.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        self.check_finite_f32(op, &mut job, &xv, &xb)?;
        let dy = bind(op, &mut job, &gv)?;
        let csr_b = job.upload_u32(&csr)?;
        let wts_b = job.upload_u32(&wts_bits)?;
        job.dispatch(
            &BILINEAR_BWD,
            &[
                u(op, planes)?,
                u(op, d.height)?,
                u(op, d.width)?,
                u(op, d.out_height)?,
                u(op, d.out_width)?,
                u(op, ny)?,
            ],
            &[&dy, &wts_b, &csr_b, &gxb],
            grid,
        )?;
        job.commit()?;
        Ok(gx)
    }

    fn rope_interleaved_impl(
        &self,
        op: Op,
        d: InterleavedRopeDims,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        inverse: bool,
    ) -> Result<Tensor, OjasError> {
        let xv = self.placed(op, x)?;
        let cv = self.placed(op, cos)?;
        let sv = self.placed(op, sin)?;
        let bf16 = xv.t.dtype() == DType::Bf16;
        let half = d.dim / 2;
        let pairs = product(op, &[d.rows, half])?;
        let grid = self.lanes(pairs)?;
        let (y, yb) = if bf16 {
            self.out_bf16(op, xv.shape())?
        } else {
            self.out(op, xv.shape())?
        };
        let mut job = self.job(op);
        let xb = self.operand(op, &mut job, &xv)?;
        let cb = self.operand(op, &mut job, &cv)?;
        let sb = self.operand(op, &mut job, &sv)?;
        let sign = if inverse { -1.0f32 } else { 1.0f32 };
        let words = [
            u(op, d.rows)?,
            u(op, d.time)?,
            u(op, d.heads)?,
            u(op, half)?,
            sign.to_bits(),
        ];
        if bf16 {
            let n = xv.elems;
            let y_f32 = job.scratch((n as u64) * 4)?;
            job.dispatch(&ROPE_INTERLEAVED, &words, &[&xb, &cb, &sb, &y_f32], grid)?;
            job.dispatch(
                &NARROW_BF16,
                &[u(op, n)?, 1],
                &[&y_f32, &yb],
                self.lanes(n.div_ceil(2))?,
            )?;
        } else {
            job.dispatch(&ROPE_INTERLEAVED, &words, &[&xb, &cb, &sb, &yb], grid)?;
        }
        job.commit()?;
        Ok(y)
    }

    pub(super) fn rope_interleaved_forward_impl(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let d = rope_interleaved_forward_dims(x, cos, sin)?;
        self.rope_interleaved_impl(ROPE_INT_F, d, x, cos, sin, false)
    }

    pub(super) fn rope_interleaved_backward_impl(
        &self,
        grad_output: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let d = rope_interleaved_backward_dims(grad_output, cos, sin)?;
        self.rope_interleaved_impl(ROPE_INT_B, d, grad_output, cos, sin, true)
    }
}
