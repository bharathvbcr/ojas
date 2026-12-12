//! Spatial ops on the CPU: 2D convolution as im2col and one GEMM per image
//! and group (or a direct loop for the depthwise case), transposed
//! convolution as a GEMM and a gather, max pooling, bilinear resampling and
//! interleaved RoPE, for SAM-style vision models.
//!
//! `NCHW` images, PyTorch weight layouts. Every sum ascends from index 0 in
//! f32 with no `mul_add` outside the GEMM, whose own contract
//! ([`crate::linalg`]) covers the convolution's reduction over `(channel,
//! kh, kw)`. Row-parallel passes cut whole rows ([`fill_rows`],
//! [`scoped::rows_into`]) and never split a sum, so the bits do not depend on
//! the thread count. The shapes are checked by the `ojas_core::spatial`
//! validators before these run.

use ojas_core::{
    BilinearDims, Budget, Conv2dDims, Conv2dParams, Conv3dDims, ConvGrad, ConvTranspose2dDims,
    InterleavedRopeDims, MaxPool2dDims, OjasError, Scratch, Tensor,
};

use crate::gemm::{gemm_acc, gemm_out, scratch, Mat};
use crate::pool::{scoped, Exec};
use crate::validate::{check_f32s, fill_out, fill_outs, fill_rows, product, room_for};

/// A convolution's checked `input`, `weight` and optional `bias` values.
pub(crate) type ConvOperands<'t> = (&'t [f32], &'t [f32], Option<&'t [f32]>);

/// The checked values of a convolution's `input` and `weight`, and of its
/// `bias` when there is one.
pub(crate) fn operands_with_bias<'t>(
    op: &'static str,
    exec: Exec<'_>,
    input: &'t Tensor,
    weight: &'t Tensor,
    bias: Option<&'t Tensor>,
) -> Result<ConvOperands<'t>, OjasError> {
    let mut operands = vec![input, weight];
    operands.extend(bias);
    let values = check_f32s(op, exec, &operands)?;
    Ok((values[0], values[1], values.get(2).copied()))
}

/// `bias[row % channels]` added to every value of the `[rows, width]`
/// matrix `out`, whose rows are `(image, channel)` pairs.
fn add_channel_bias(
    exec: Exec<'_>,
    out: &mut [f32],
    rows: usize,
    width: usize,
    channels: usize,
    bias: &[f32],
) -> Result<(), OjasError> {
    scoped::rows_into(exec, out, rows, width, |range, part| {
        for (local, row) in range.enumerate() {
            let b = bias[row % channels];
            for v in &mut part[local * width..(local + 1) * width] {
                *v += b;
            }
        }
        Ok(())
    })?;
    Ok(())
}

/// The input coordinate that output index `o` and kernel tap `k` read on an
/// axis, or `None` where it is zero padding: `o * stride + k * dilation -
/// pad` inside `0..size`.
fn tap(
    o: usize,
    k: usize,
    stride: usize,
    dilation: usize,
    pad: usize,
    size: usize,
) -> Option<usize> {
    (o * stride + k * dilation)
        .checked_sub(pad)
        .filter(|&i| i < size)
}

/// The im2col matrix of one group's input planes `x` (`[cg, H, W]`):
/// `[cg * kh * kw, Ho * Wo]`, row `(c * kh + i) * kw + j`, zero where a tap
/// falls on padding.
fn im2col(exec: Exec<'_>, d: &Conv2dDims, x: &[f32], cols: &mut [f32]) -> Result<(), OjasError> {
    let Conv2dDims {
        height,
        width,
        kernel: [kh, kw],
        params,
        out_height,
        out_width,
        ..
    } = *d;
    let p = out_height * out_width;
    let rows = d.in_per_group() * kh * kw;
    scoped::rows_into(exec, cols, rows, p, |range, part| {
        for (local, row) in range.enumerate() {
            let (c, i, j) = (row / (kh * kw), (row / kw) % kh, row % kw);
            let plane = &x[c * height * width..(c + 1) * height * width];
            let dst = &mut part[local * p..(local + 1) * p];
            for oh in 0..out_height {
                let line = &mut dst[oh * out_width..(oh + 1) * out_width];
                match tap(
                    oh,
                    i,
                    params.stride[0],
                    params.dilation[0],
                    params.padding[0],
                    height,
                ) {
                    None => line.fill(0.0),
                    Some(ih) => {
                        for (ow, v) in line.iter_mut().enumerate() {
                            *v = tap(
                                ow,
                                j,
                                params.stride[1],
                                params.dilation[1],
                                params.padding[1],
                                width,
                            )
                            .map_or(0.0, |iw| plane[ih * width + iw]);
                        }
                    }
                }
            }
        }
        Ok(())
    })?;
    Ok(())
}

/// [`ojas_core::BackendModule::conv2d_forward`].
///
/// A group with one input channel (depthwise, and its channel multipliers)
/// is a direct loop over the taps in `(kh, kw)` order. Any other group is
/// `out[Og, Ho * Wo] = weight[Og, K] . cols[K, Ho * Wo]` with `K = cg * kh *
/// kw`; a 1x1 stride-1 unpadded convolution reads the image in place as
/// `cols`. The bias is added last.
pub(crate) fn conv2d_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: Conv2dDims,
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
) -> Result<Tensor, OjasError> {
    let Conv2dDims {
        batch,
        in_channels,
        height,
        width,
        out_channels,
        kernel: [kh, kw],
        params,
        out_height,
        out_width,
    } = d;
    let (cg, og) = (d.in_per_group(), d.out_per_group());
    let p = out_height * out_width;
    let shape = d.out_shape();
    if cg == 1 {
        return fill_rows(
            op,
            budget,
            exec,
            &shape,
            batch * out_channels,
            p,
            |range, out| {
                for (local, row) in range.enumerate() {
                    let (b, oc) = (row / out_channels, row % out_channels);
                    let plane_at = (b * in_channels + oc / og) * height * width;
                    let plane = &x[plane_at..plane_at + height * width];
                    let taps = &w[oc * kh * kw..(oc + 1) * kh * kw];
                    for oh in 0..out_height {
                        for ow in 0..out_width {
                            let mut acc = 0.0f32;
                            for i in 0..kh {
                                let Some(ih) = tap(
                                    oh,
                                    i,
                                    params.stride[0],
                                    params.dilation[0],
                                    params.padding[0],
                                    height,
                                ) else {
                                    continue;
                                };
                                for j in 0..kw {
                                    if let Some(iw) = tap(
                                        ow,
                                        j,
                                        params.stride[1],
                                        params.dilation[1],
                                        params.padding[1],
                                        width,
                                    ) {
                                        acc += taps[i * kw + j] * plane[ih * width + iw];
                                    }
                                }
                            }
                            out[local * p + oh * out_width + ow] =
                                bias.map_or(acc, |b| acc + b[oc]);
                        }
                    }
                }
                Ok(())
            },
        );
    }
    let k = product(op, &[cg, kh, kw])?;
    let in_place = [kh, kw] == [1, 1] && params.stride == [1, 1] && params.padding == [0, 0];
    fill_out(op, budget, exec, &shape, |out| {
        let mut cols = if in_place {
            None
        } else {
            Some(Scratch::<f32>::try_alloc(product(op, &[k, p])?, budget)?)
        };
        let _gemm = room_for(op, budget, scratch(op, exec, og, k, p)?)?;
        let plane = height * width;
        for b in 0..batch {
            for g in 0..params.groups {
                let at = (b * in_channels + g * cg) * plane;
                let xs = &x[at..at + cg * plane];
                if let Some(cols) = cols.as_mut() {
                    im2col(exec, &d, xs, cols.as_mut_slice())?;
                }
                let cols = cols.as_ref().map_or(xs, Scratch::as_slice);
                let weights = Mat::row_major(&w[g * og * k..(g + 1) * og * k], og, k);
                let patches = Mat::row_major(cols, k, p);
                let to = (b * out_channels + g * og) * p;
                gemm_out(op, exec, &weights, &patches, &mut out[to..to + og * p])?;
            }
        }
        if let Some(bias) = bias {
            add_channel_bias(exec, out, batch * out_channels, p, out_channels, bias)?;
        }
        Ok(())
    })
}

/// [`ojas_core::BackendModule::conv_transpose2d_forward`]: per image, the GEMM
/// `cols[O * kh * kw, H * W] = weight^T[O * kh * kw, C] . x[C, H * W]`
/// (`weight` is `[C, O * kh * kw]`, read transposed in place), then a gather:
/// output pixel `(oh, ow)` of channel `oc` sums `cols[(oc, i, j), (ih, iw)]`
/// over the taps with `ih * stride + i = oh + pad` and
/// `iw * stride + j = ow + pad`, in ascending `(i, j)`, then adds the bias. A
/// gather rather than a scatter, so no two threads write one value and the
/// order is fixed.
pub(crate) fn conv_transpose2d_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: ConvTranspose2dDims,
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
) -> Result<Tensor, OjasError> {
    let ConvTranspose2dDims {
        batch,
        in_channels,
        height,
        width,
        out_channels,
        kernel: [kh, kw],
        params,
        out_height,
        out_width,
    } = d;
    let hw = height * width;
    let p = out_height * out_width;
    let okk = product(op, &[out_channels, kh, kw])?;
    let shape = d.out_shape();
    fill_out(op, budget, exec, &shape, |out| {
        let mut cols = Scratch::<f32>::try_alloc(product(op, &[okk, hw])?, budget)?;
        let _gemm = room_for(op, budget, scratch(op, exec, okk, in_channels, hw)?)?;
        let weights = Mat::row_major(w, in_channels, okk).t();
        for b in 0..batch {
            let image = Mat::row_major(
                &x[b * in_channels * hw..(b + 1) * in_channels * hw],
                in_channels,
                hw,
            );
            gemm_out(op, exec, &weights, &image, cols.as_mut_slice())?;
            let cols = cols.as_slice();
            let rows_at = b * out_channels * p;
            let target = &mut out[rows_at..rows_at + out_channels * p];
            scoped::rows_into(exec, target, out_channels, p, |range, part| {
                for (local, oc) in range.enumerate() {
                    for oh in 0..out_height {
                        for ow in 0..out_width {
                            let mut acc = 0.0f32;
                            for i in 0..kh {
                                let Some(ih) =
                                    source(oh, i, params.stride[0], params.padding[0], height)
                                else {
                                    continue;
                                };
                                for j in 0..kw {
                                    if let Some(iw) =
                                        source(ow, j, params.stride[1], params.padding[1], width)
                                    {
                                        acc +=
                                            cols[((oc * kh + i) * kw + j) * hw + ih * width + iw];
                                    }
                                }
                            }
                            part[local * p + oh * out_width + ow] =
                                bias.map_or(acc, |b| acc + b[oc]);
                        }
                    }
                }
                Ok(())
            })?;
        }
        Ok(())
    })
}

/// The input index whose tap `k` lands on output `o` of a transposed
/// convolution: `i * stride + k = o + pad` with `i` inside `0..size`.
///
/// It is also [`tap`] inverted: the output index of a convolution whose tap
/// `j` reads input `o` is `source(o, j * dilation, stride, pad, out_size)`.
fn source(o: usize, k: usize, stride: usize, pad: usize, size: usize) -> Option<usize> {
    let at = (o + pad).checked_sub(k)?;
    (at % stride == 0)
        .then_some(at / stride)
        .filter(|&i| i < size)
}

/// [`ojas_core::BackendModule::conv2d_backward`].
///
/// Per image and group, with `K = cg * kh * kw` and `P = Ho * Wo`: the
/// weight gradient accumulates `dY[Og, P] . cols^T[P, K]` over the images in
/// ascending order ([`gemm_acc`], so under Exact each weight is one
/// ascending sum over `(image, p)`), and the column gradient `dcols[K, P] =
/// W^T[K, Og] . dY[Og, P]` is gathered back onto the image ([`col2im`]):
/// an input value sums the entries of its taps in ascending `(kh, kw)`. A
/// 1x1 stride-1 unpadded convolution reads the image in place as `cols` and
/// writes `dcols` straight into the input gradient. The bias gradient sums
/// `dY` over `(image, p)` in ascending order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv2d_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: Conv2dDims,
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    with_bias: bool,
) -> Result<ConvGrad, OjasError> {
    let Conv2dDims {
        batch,
        in_channels,
        height,
        width,
        out_channels,
        kernel: [kh, kw],
        params,
        out_height,
        out_width,
    } = d;
    let (cg, og) = (d.in_per_group(), d.out_per_group());
    let p = out_height * out_width;
    let plane = height * width;
    let k = product(op, &[cg, kh, kw])?;
    let in_place = [kh, kw] == [1, 1] && params.stride == [1, 1] && params.padding == [0, 0];
    let x_shape = [batch, in_channels, height, width];
    let w_shape = [out_channels, cg, kh, kw];
    let [input, weight] = fill_outs(op, budget, exec, [&x_shape, &w_shape], |[gx, gw]| {
        let (mut cols, mut dcols) = if in_place {
            (None, None)
        } else {
            let len = product(op, &[k, p])?;
            (
                Some(Scratch::<f32>::try_alloc(len, budget)?),
                Some(Scratch::<f32>::try_alloc(len, budget)?),
            )
        };
        // The two products run one after the other; the accumulating one
        // also holds an `og * k` copy of its output when it is split.
        let _gemm = room_for(
            op,
            budget,
            scratch(op, exec, og, p, k)?
                .saturating_add(og * k)
                .max(scratch(op, exec, k, og, p)?),
        )?;
        for b in 0..batch {
            for g in 0..params.groups {
                let at = (b * in_channels + g * cg) * plane;
                let xs = &x[at..at + cg * plane];
                if let Some(cols) = cols.as_mut() {
                    im2col(exec, &d, xs, cols.as_mut_slice())?;
                }
                let patches = Mat::row_major(cols.as_ref().map_or(xs, Scratch::as_slice), k, p);
                let from = (b * out_channels + g * og) * p;
                let grads = Mat::row_major(&dy[from..from + og * p], og, p);
                let taps = g * og * k..(g + 1) * og * k;
                gemm_acc(op, exec, &grads, &patches.t(), &mut gw[taps.clone()])?;
                let weights = Mat::row_major(&w[taps], og, k).t();
                let dst = &mut gx[at..at + cg * plane];
                match dcols.as_mut() {
                    None => gemm_out(op, exec, &weights, &grads, dst)?,
                    Some(dcols) => {
                        gemm_out(op, exec, &weights, &grads, dcols.as_mut_slice())?;
                        col2im(exec, &d, dcols.as_slice(), dst)?;
                    }
                }
            }
        }
        Ok(())
    })?;
    let bias = with_bias
        .then(|| channel_sums(op, budget, exec, dy, batch, out_channels, p))
        .transpose()?;
    Ok(ConvGrad {
        input,
        weight,
        bias,
    })
}

/// [`im2col`]'s adjoint as a gather: one group's input-gradient planes `dx`
/// (`[cg, H, W]`) from its column gradient `dcols` (`[cg * kh * kw, Ho *
/// Wo]`). Input `(c, ih, iw)` sums `dcols[(c, i, j), (oh, ow)]` over the
/// taps `(i, j)` that read it, in ascending `(i, j)`; a value no tap reads
/// is zero. No two threads write one value.
fn col2im(exec: Exec<'_>, d: &Conv2dDims, dcols: &[f32], dx: &mut [f32]) -> Result<(), OjasError> {
    let Conv2dDims {
        height,
        width,
        kernel: [kh, kw],
        params,
        out_height,
        out_width,
        ..
    } = *d;
    let p = out_height * out_width;
    let plane = height * width;
    let [sh, sw] = params.stride;
    let [dh, dw] = params.dilation;
    let [ph, pw] = params.padding;
    scoped::rows_into(exec, dx, d.in_per_group(), plane, |range, part| {
        for (local, c) in range.enumerate() {
            let dst = &mut part[local * plane..(local + 1) * plane];
            for ih in 0..height {
                for iw in 0..width {
                    let mut acc = 0.0f32;
                    for i in 0..kh {
                        let Some(oh) = source(ih, i * dh, sh, ph, out_height) else {
                            continue;
                        };
                        for j in 0..kw {
                            if let Some(ow) = source(iw, j * dw, sw, pw, out_width) {
                                acc += dcols[((c * kh + i) * kw + j) * p + oh * out_width + ow];
                            }
                        }
                    }
                    dst[ih * width + iw] = acc;
                }
            }
        }
        Ok(())
    })?;
    Ok(())
}

/// The bias gradient `[channels]` of an `NCHW` output gradient `dy`
/// (`[batch, channels, p]`): channel `c` sums `dy[b, c, ..]` over `b` and then
/// the plane, both ascending.
fn channel_sums(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    dy: &[f32],
    batch: usize,
    channels: usize,
    p: usize,
) -> Result<Tensor, OjasError> {
    fill_rows(op, budget, exec, &[channels], channels, 1, |range, out| {
        for (local, c) in range.enumerate() {
            let mut acc = 0.0f32;
            for b in 0..batch {
                let at = (b * channels + c) * p;
                for &v in &dy[at..at + p] {
                    acc += v;
                }
            }
            out[local] = acc;
        }
        Ok(())
    })
}

/// [`ojas_core::BackendModule::conv_transpose2d_backward`].
///
/// The column gradient `dcols[(oc, i, j), (ih, iw)] = dY[oc, ih * stride + i
/// - pad, iw * stride + j - pad]` (zero off the output) is [`im2col`] of
/// `dY` with this layer's stride and padding, read back onto the input's
/// grid. Per image, the input gradient is `W[C, O * kh * kw] . dcols` and
/// the weight gradient accumulates `x[C, H * W] . dcols^T` over the images
/// in ascending order ([`gemm_acc`]). The bias gradient sums `dY` over
/// `(image, p)` in ascending order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_transpose2d_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: ConvTranspose2dDims,
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    with_bias: bool,
) -> Result<ConvGrad, OjasError> {
    let ConvTranspose2dDims {
        batch,
        in_channels,
        height,
        width,
        out_channels,
        kernel: [kh, kw],
        params,
        out_height,
        out_width,
    } = d;
    let hw = height * width;
    let p = out_height * out_width;
    let okk = product(op, &[out_channels, kh, kw])?;
    // `dY` as the input of a convolution whose output grid is this layer's
    // input: tap `(i, j)` of output `(ih, iw)` reads `dY` at `ih * stride +
    // i - pad`, exactly where the forward put `x[.., ih, iw]`'s tap.
    let unfold = Conv2dDims {
        batch,
        in_channels: out_channels,
        height: out_height,
        width: out_width,
        out_channels: in_channels,
        kernel: [kh, kw],
        params: Conv2dParams {
            stride: params.stride,
            padding: params.padding,
            dilation: [1, 1],
            groups: 1,
        },
        out_height: height,
        out_width: width,
    };
    let x_shape = [batch, in_channels, height, width];
    let w_shape = [in_channels, out_channels, kh, kw];
    let [input, weight] = fill_outs(op, budget, exec, [&x_shape, &w_shape], |[gx, gw]| {
        let mut cols = Scratch::<f32>::try_alloc(product(op, &[okk, hw])?, budget)?;
        let _gemm = room_for(
            op,
            budget,
            scratch(op, exec, in_channels, okk, hw)?
                .max(scratch(op, exec, in_channels, hw, okk)?.saturating_add(in_channels * okk)),
        )?;
        let weights = Mat::row_major(w, in_channels, okk);
        for b in 0..batch {
            im2col(
                exec,
                &unfold,
                &dy[b * out_channels * p..(b + 1) * out_channels * p],
                cols.as_mut_slice(),
            )?;
            let columns = Mat::row_major(cols.as_slice(), okk, hw);
            let at = b * in_channels * hw;
            gemm_out(
                op,
                exec,
                &weights,
                &columns,
                &mut gx[at..at + in_channels * hw],
            )?;
            let image = Mat::row_major(&x[at..at + in_channels * hw], in_channels, hw);
            gemm_acc(op, exec, &image, &columns.t(), gw)?;
        }
        Ok(())
    })?;
    let bias = with_bias
        .then(|| channel_sums(op, budget, exec, dy, batch, out_channels, p))
        .transpose()?;
    Ok(ConvGrad {
        input,
        weight,
        bias,
    })
}

/// The index in `plane` of the first input of window `(oh, ow)`, in `(kh,
/// kw)` order, that holds the window's maximum. The forward reads its value
/// and the backward credits it, so the two agree on every tie.
fn window_argmax(plane: &[f32], d: &MaxPool2dDims, oh: usize, ow: usize) -> usize {
    let [kh, kw] = d.kernel;
    let [sh, sw] = d.stride;
    let mut best = (oh * sh) * d.width + ow * sw;
    for i in 0..kh {
        let row = (oh * sh + i) * d.width + ow * sw;
        for (j, &v) in plane[row..row + kw].iter().enumerate() {
            if v > plane[best] {
                best = row + j;
            }
        }
    }
    best
}

/// The windows `lo..hi` on one pooling axis that cover input index `i`:
/// `o * stride <= i < o * stride + kernel` with `o < count`.
pub(crate) fn covering(
    i: usize,
    kernel: usize,
    stride: usize,
    count: usize,
) -> std::ops::Range<usize> {
    (i + 1).saturating_sub(kernel).div_ceil(stride)..(i / stride + 1).min(count)
}

/// [`ojas_core::BackendModule::max_pool2d_forward`].
pub(crate) fn max_pool2d_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: MaxPool2dDims,
    x: &[f32],
) -> Result<Tensor, OjasError> {
    let MaxPool2dDims {
        batch,
        channels,
        height,
        width,
        out_height,
        out_width,
        ..
    } = d;
    let p = out_height * out_width;
    fill_rows(
        op,
        budget,
        exec,
        &d.out_shape(),
        batch * channels,
        p,
        |range, out| {
            for (local, plane_index) in range.enumerate() {
                let plane = &x[plane_index * height * width..(plane_index + 1) * height * width];
                for oh in 0..out_height {
                    for ow in 0..out_width {
                        out[local * p + oh * out_width + ow] =
                            plane[window_argmax(plane, &d, oh, ow)];
                    }
                }
            }
            Ok(())
        },
    )
}

/// [`ojas_core::BackendModule::max_pool2d_backward`]: a gather. Input `(ih, iw)`
/// visits the windows that cover it in ascending `(oh, ow)` and sums the
/// `grad_output` of those whose [`window_argmax`] it is. Each window's
/// argmax is found again from `x` rather than stored by the forward.
pub(crate) fn max_pool2d_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: MaxPool2dDims,
    x: &[f32],
    dy: &[f32],
) -> Result<Tensor, OjasError> {
    let MaxPool2dDims {
        batch,
        channels,
        height,
        width,
        kernel: [kh, kw],
        stride: [sh, sw],
        out_height,
        out_width,
    } = d;
    let (p, plane_len) = (out_height * out_width, height * width);
    fill_rows(
        op,
        budget,
        exec,
        &[batch, channels, height, width],
        batch * channels,
        plane_len,
        |range, out| {
            for (local, plane_index) in range.enumerate() {
                let plane = &x[plane_index * plane_len..(plane_index + 1) * plane_len];
                let grads = &dy[plane_index * p..(plane_index + 1) * p];
                let dst = &mut out[local * plane_len..(local + 1) * plane_len];
                for ih in 0..height {
                    let rows = covering(ih, kh, sh, out_height);
                    for iw in 0..width {
                        let at = ih * width + iw;
                        let mut acc = 0.0f32;
                        for oh in rows.clone() {
                            for ow in covering(iw, kw, sw, out_width) {
                                if window_argmax(plane, &d, oh, ow) == at {
                                    acc += grads[oh * out_width + ow];
                                }
                            }
                        }
                        dst[at] = acc;
                    }
                }
            }
            Ok(())
        },
    )
}

/// One output index of a bilinear axis: the two source indices and the weight
/// of the second.
type BilinearTap = (usize, usize, f32);

/// One axis of the bilinear resample: for each output index, the two source
/// indices and the weight of the second, as `torch` computes them
/// (`area_pixel_compute_source_index`, `guard_index_and_lambda`).
fn bilinear_axis(size: usize, out: usize, align_corners: bool) -> Vec<BilinearTap> {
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

/// [`ojas_core::BackendModule::interpolate_bilinear_forward`]: per output value
/// `(1 - ly) * ((1 - lx) * v00 + lx * v01) + ly * ((1 - lx) * v10 + lx *
/// v11)`.
pub(crate) fn interpolate_bilinear_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: BilinearDims,
    x: &[f32],
    align_corners: bool,
) -> Result<Tensor, OjasError> {
    let BilinearDims {
        batch,
        channels,
        height,
        width,
        out_height,
        out_width,
    } = d;
    // The two axis tables are heap scratch, charged before they exist so a
    // cap refuses a skinny `1 x n` output instead of growing the process.
    let table_f32s = std::mem::size_of::<BilinearTap>()
        .div_ceil(std::mem::size_of::<f32>())
        .saturating_mul(out_height.saturating_add(out_width));
    let _tables = room_for(op, budget, table_f32s)?;
    let ys = bilinear_axis(height, out_height, align_corners);
    let xs = bilinear_axis(width, out_width, align_corners);
    let p = out_height * out_width;
    fill_rows(
        op,
        budget,
        exec,
        &d.out_shape(),
        batch * channels,
        p,
        |range, out| {
            for (local, plane_index) in range.enumerate() {
                let plane = &x[plane_index * height * width..(plane_index + 1) * height * width];
                for (oh, &(y0, y1, ly)) in ys.iter().enumerate() {
                    for (ow, &(x0, x1, lx)) in xs.iter().enumerate() {
                        let (w0, w1) = (1.0 - lx, lx);
                        let top = w0 * plane[y0 * width + x0] + w1 * plane[y0 * width + x1];
                        let bottom = w0 * plane[y1 * width + x0] + w1 * plane[y1 * width + x1];
                        out[local * p + oh * out_width + ow] = (1.0 - ly) * top + ly * bottom;
                    }
                }
            }
            Ok(())
        },
    )
}

/// One bilinear axis seen from the input side, in compressed rows: input
/// index `i` is read by the output indices `taps[starts[i]..starts[i + 1]]`,
/// ascending, each with the `f64` weight it gives `i`. An output whose two
/// source indices are the same (the last input index, where the forward
/// reads it twice) lists that input once with the two weights added.
struct AxisGather {
    starts: Vec<usize>,
    taps: Vec<(usize, f64)>,
}

impl AxisGather {
    /// The inverse of [`bilinear_axis`]`(size, out, align_corners)`, built
    /// from the same table so the backward uses the forward's own weights.
    fn new(size: usize, out: usize, align_corners: bool) -> Self {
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
        let mut taps = vec![(0usize, 0.0f64); run];
        for (o, &(i0, i1, lambda)) in axis.iter().enumerate() {
            // The forward's own weights: `1.0 - lambda` in `f32` for the
            // first source, `lambda` for the second.
            let (w0, w1) = (f64::from(1.0 - lambda), f64::from(lambda));
            if i1 == i0 {
                taps[next[i0]] = (o, w0 + w1);
                next[i0] += 1;
            } else {
                taps[next[i0]] = (o, w0);
                next[i0] += 1;
                taps[next[i1]] = (o, w1);
                next[i1] += 1;
            }
        }
        Self { starts, taps }
    }

    /// The `(output index, weight)` pairs that read input index `i`.
    fn reading(&self, i: usize) -> &[(usize, f64)] {
        &self.taps[self.starts[i]..self.starts[i + 1]]
    }
}

/// [`ojas_core::BackendModule::interpolate_bilinear_backward`]: a gather. Input
/// `(ih, iw)` sums `dy[oh, ow] * wy * wx` over the output rows that read
/// row `ih` and the output columns that read column `iw`, in ascending `(oh,
/// ow)`, as one `f64` sum rounded once. `wy` and `wx` are the forward's
/// weights ([`AxisGather`]), so nothing is scattered, no two threads write
/// one value, and the bits do not depend on the thread count. `d` comes from
/// [`ojas_core::interpolate_bilinear_backward_dims`] and `dy` is the
/// gradient `[batch, channels, out_height, out_width]`.
pub(crate) fn interpolate_bilinear_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: BilinearDims,
    dy: &[f32],
    align_corners: bool,
) -> Result<Tensor, OjasError> {
    let BilinearDims {
        batch,
        channels,
        height,
        width,
        out_height,
        out_width,
    } = d;
    let p = product(op, &[out_height, out_width])?;
    let plane_len = product(op, &[height, width])?;
    let planes = product(op, &[batch, channels])?;
    if plane_len == 0 || p == 0 || dy.len() != product(op, &[planes, p])? {
        return Err(crate::validate::shape(
            op,
            "bilinear backward gradient is empty or does not match shape",
        ));
    }
    // The two axis tables are heap scratch, charged before they exist: per
    // axis the forward table (three words an output), the compressed rows
    // (a `usize` an input, one `(usize, f64)` or two an output) and the
    // cursor copy of the row starts, in `f32` elements.
    let outs = out_height.saturating_add(out_width);
    let ins = height.saturating_add(width).saturating_add(2);
    let table_f32s = outs
        .saturating_mul(14)
        .saturating_add(ins.saturating_mul(4));
    let _tables = room_for(op, budget, table_f32s)?;
    let ys = AxisGather::new(height, out_height, align_corners);
    let xs = AxisGather::new(width, out_width, align_corners);
    fill_rows(
        op,
        budget,
        exec,
        &[batch, channels, height, width],
        planes,
        plane_len,
        |range, out| {
            for (local, plane_index) in range.enumerate() {
                let grads = &dy[plane_index * p..(plane_index + 1) * p];
                let dst = &mut out[local * plane_len..(local + 1) * plane_len];
                for (ih, dst_row) in dst.chunks_exact_mut(width).enumerate() {
                    let rows = ys.reading(ih);
                    for (iw, slot) in dst_row.iter_mut().enumerate() {
                        let cols = xs.reading(iw);
                        let mut acc = 0.0f64;
                        for &(oh, wy) in rows {
                            let row = &grads[oh * out_width..(oh + 1) * out_width];
                            for &(ow, wx) in cols {
                                acc += f64::from(row[ow]) * (wy * wx);
                            }
                        }
                        *slot = acc as f32;
                    }
                }
            }
            Ok(())
        },
    )
}

/// [`ojas_core::BackendModule::rope_interleaved_forward`] (`inverse == false`) and
/// [`ojas_core::BackendModule::rope_interleaved_backward`] (`inverse == true`, the
/// rotation by `-angle`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn rope_interleaved(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: InterleavedRopeDims,
    x: &[f32],
    cos: &[f32],
    sin: &[f32],
    inverse: bool,
    shape: &[usize],
) -> Result<Tensor, OjasError> {
    let InterleavedRopeDims {
        rows,
        time,
        heads,
        dim,
    } = d;
    let half = dim / 2;
    let sign = if inverse { -1.0f32 } else { 1.0 };
    fill_rows(op, budget, exec, shape, rows, dim, |range, out| {
        for (local, row) in range.enumerate() {
            let t = (row / heads) % time;
            let (c, s) = (
                &cos[t * half..(t + 1) * half],
                &sin[t * half..(t + 1) * half],
            );
            let src = &x[row * dim..(row + 1) * dim];
            let dst = &mut out[local * dim..(local + 1) * dim];
            for i in 0..half {
                let (a, b) = (src[2 * i], src[2 * i + 1]);
                let s = sign * s[i];
                dst[2 * i] = a * c[i] - b * s;
                dst[2 * i + 1] = a * s + b * c[i];
            }
        }
        Ok(())
    })
}

/// [`ojas_core::BackendModule::conv3d_forward`]: direct `f64`-accumulated 3D
/// convolution (`NCDHW`) parallelized across `(batch, out_channel)` rows so
/// no reduction is split across threads.
pub(crate) fn conv3d_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: &Conv3dDims,
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
) -> Result<Tensor, OjasError> {
    let Conv3dDims {
        batch,
        in_channels,
        depth,
        height,
        width,
        out_channels,
        kernel: [kd, kh, kw],
        params,
        out_depth,
        out_height,
        out_width,
    } = *d;
    let in_per_group = d.in_per_group();
    let out_per_group = d.out_per_group();
    let in_vol = depth * height * width;
    let out_vol = out_depth * out_height * out_width;
    let w_vol = in_per_group * kd * kh * kw;
    let [sd, sh, sw] = params.stride;
    let [pd, ph, pw] = params.padding;
    let [dd, dh, dw] = params.dilation;

    fill_rows(
        op,
        budget,
        exec,
        &d.out_shape(),
        batch * out_channels,
        out_vol,
        |range, out| {
            for (local, row) in range.enumerate() {
                let n = row / out_channels;
                let oc = row % out_channels;
                let g = oc / out_per_group;
                let ic_base = g * in_per_group;
                let w_oc = &weight[oc * w_vol..(oc + 1) * w_vol];
                let x_n = &input[n * in_channels * in_vol..(n + 1) * in_channels * in_vol];
                let dst = &mut out[local * out_vol..(local + 1) * out_vol];
                let b_val = bias.map_or(0.0f64, |b| f64::from(b[oc]));
                for od in 0..out_depth {
                    for oh in 0..out_height {
                        for ow in 0..out_width {
                            let mut acc = b_val;
                            for ic_l in 0..in_per_group {
                                let x_c =
                                    &x_n[(ic_base + ic_l) * in_vol..(ic_base + ic_l + 1) * in_vol];
                                let w_c = &w_oc[ic_l * kd * kh * kw..(ic_l + 1) * kd * kh * kw];
                                for fd in 0..kd {
                                    let Some(id) = tap(od, fd, sd, dd, pd, depth) else {
                                        continue;
                                    };
                                    for fh in 0..kh {
                                        let Some(ih) = tap(oh, fh, sh, dh, ph, height) else {
                                            continue;
                                        };
                                        for fw in 0..kw {
                                            let Some(iw) = tap(ow, fw, sw, dw, pw, width) else {
                                                continue;
                                            };
                                            let xv = x_c[(id * height + ih) * width + iw];
                                            let wv = w_c[(fd * kh + fh) * kw + fw];
                                            acc += f64::from(xv) * f64::from(wv);
                                        }
                                    }
                                }
                            }
                            dst[(od * out_height + oh) * out_width + ow] = acc as f32;
                        }
                    }
                }
            }
            Ok(())
        },
    )
}

/// [`ojas_core::BackendModule::conv3d_backward`]: `grad_input`, `grad_weight`,
/// and optional `grad_bias`, each accumulated in `f64` with fixed ascending
/// reduction order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv3d_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: &Conv3dDims,
    input: &[f32],
    weight: &[f32],
    has_bias: bool,
    dy: &[f32],
) -> Result<ConvGrad, OjasError> {
    let Conv3dDims {
        batch,
        in_channels,
        depth,
        height,
        width,
        out_channels,
        kernel: [kd, kh, kw],
        params,
        out_depth,
        out_height,
        out_width,
    } = *d;
    let in_per_group = d.in_per_group();
    let out_per_group = d.out_per_group();
    let in_vol = depth * height * width;
    let out_vol = out_depth * out_height * out_width;
    let w_vol = in_per_group * kd * kh * kw;
    let [sd, sh, sw] = params.stride;
    let [pd, ph, pw] = params.padding;
    let [dd, dh, dw] = params.dilation;

    let rev_tap = |coord: usize,
                   k: usize,
                   stride: usize,
                   dil: usize,
                   pad: usize,
                   out_lim: usize|
     -> Option<usize> {
        let num = (coord + pad).checked_sub(k * dil)?;
        if num % stride != 0 {
            return None;
        }
        let o = num / stride;
        (o < out_lim).then_some(o)
    };

    let grad_input = fill_rows(
        op,
        budget,
        exec,
        &[batch, in_channels, depth, height, width],
        batch * in_channels,
        in_vol,
        |range, out| {
            for (local, row) in range.enumerate() {
                let n = row / in_channels;
                let ic = row % in_channels;
                let g = ic / in_per_group;
                let ic_l = ic % in_per_group;
                let oc_base = g * out_per_group;
                let dy_n = &dy[n * out_channels * out_vol..(n + 1) * out_channels * out_vol];
                let dst = &mut out[local * in_vol..(local + 1) * in_vol];
                for id in 0..depth {
                    for ih in 0..height {
                        for iw in 0..width {
                            let mut acc = 0.0f64;
                            for oc_l in 0..out_per_group {
                                let oc = oc_base + oc_l;
                                let dy_c = &dy_n[oc * out_vol..(oc + 1) * out_vol];
                                let w_c = &weight[oc * w_vol + ic_l * kd * kh * kw
                                    ..oc * w_vol + (ic_l + 1) * kd * kh * kw];
                                for fd in 0..kd {
                                    let Some(od) = rev_tap(id, fd, sd, dd, pd, out_depth) else {
                                        continue;
                                    };
                                    for fh in 0..kh {
                                        let Some(oh) = rev_tap(ih, fh, sh, dh, ph, out_height)
                                        else {
                                            continue;
                                        };
                                        for fw in 0..kw {
                                            let Some(ow) = rev_tap(iw, fw, sw, dw, pw, out_width)
                                            else {
                                                continue;
                                            };
                                            let gv = dy_c[(od * out_height + oh) * out_width + ow];
                                            let wv = w_c[(fd * kh + fh) * kw + fw];
                                            acc += f64::from(gv) * f64::from(wv);
                                        }
                                    }
                                }
                            }
                            dst[(id * height + ih) * width + iw] = acc as f32;
                        }
                    }
                }
            }
            Ok(())
        },
    )?;

    let grad_weight = fill_rows(
        op,
        budget,
        exec,
        &[out_channels, in_per_group, kd, kh, kw],
        out_channels,
        w_vol,
        |range, out| {
            for (local, oc) in range.enumerate() {
                let g = oc / out_per_group;
                let ic_base = g * in_per_group;
                let dst = &mut out[local * w_vol..(local + 1) * w_vol];
                for ic_l in 0..in_per_group {
                    let ic = ic_base + ic_l;
                    for fd in 0..kd {
                        for fh in 0..kh {
                            for fw in 0..kw {
                                let mut acc = 0.0f64;
                                for n in 0..batch {
                                    let x_c = &input[(n * in_channels + ic) * in_vol
                                        ..(n * in_channels + ic + 1) * in_vol];
                                    let dy_c = &dy[(n * out_channels + oc) * out_vol
                                        ..(n * out_channels + oc + 1) * out_vol];
                                    for od in 0..out_depth {
                                        let Some(id) = tap(od, fd, sd, dd, pd, depth) else {
                                            continue;
                                        };
                                        for oh in 0..out_height {
                                            let Some(ih) = tap(oh, fh, sh, dh, ph, height) else {
                                                continue;
                                            };
                                            for ow in 0..out_width {
                                                let Some(iw) = tap(ow, fw, sw, dw, pw, width)
                                                else {
                                                    continue;
                                                };
                                                let gv =
                                                    dy_c[(od * out_height + oh) * out_width + ow];
                                                let xv = x_c[(id * height + ih) * width + iw];
                                                acc += f64::from(gv) * f64::from(xv);
                                            }
                                        }
                                    }
                                }
                                dst[((ic_l * kd + fd) * kh + fh) * kw + fw] = acc as f32;
                            }
                        }
                    }
                }
            }
            Ok(())
        },
    )?;

    let grad_bias = if has_bias {
        Some(fill_rows(
            op,
            budget,
            exec,
            &[out_channels],
            out_channels,
            1,
            |range, out| {
                for (local, oc) in range.enumerate() {
                    let mut acc = 0.0f64;
                    for n in 0..batch {
                        let dy_c = &dy[(n * out_channels + oc) * out_vol
                            ..(n * out_channels + oc + 1) * out_vol];
                        for &v in dy_c {
                            acc += f64::from(v);
                        }
                    }
                    out[local] = acc as f32;
                }
                Ok(())
            },
        )?)
    } else {
        None
    };

    Ok(ConvGrad {
        input: grad_input,
        weight: grad_weight,
        bias: grad_bias,
    })
}
