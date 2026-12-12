//! Average pooling and BatchNorm2d on the CPU (card ft-96023b34): the Exact
//! reference of the Metal kernels in `ojas-metal/kernels/ojas_vision.metal`.
//!
//! - `avg_pool2d`: each output is one `f64` sum over its window, ascending in
//!   `(kh, kw)`, divided by the window size in `f64` and rounded once. The
//!   backward is a gather: each input sums the `grad_output` of the windows
//!   that cover it, ascending in `(oh, ow)`, in `f64`, divided by the window
//!   size and rounded once; an uncovered input is 0. No sum is split across
//!   threads and every output is written by one thread, so the bits do not
//!   depend on the thread count.
//! - BatchNorm2d statistics are `f64`, two-pass (the mean, then the sum of
//!   squared deviations from it), each channel one ascending sum over
//!   `(n, h, w)`. The saved mean and `invstd = 1 / sqrt(var + eps)` are rounded
//!   once to `f32`, and the normalisation and the backward read those saved
//!   `f32` values, so the backward needs nothing the forward did not return.
//!   The running statistics update in `f64` and are rounded once. Channels are
//!   independent pieces ([`fill_outs_chunked`]), so no sum is split.
//!
//! The Metal kernels sum in `f32` on a fixed tree; the two agree to the `f32`
//! rounding of those sums, not bit for bit (the CPU is the more accurate of
//! the two, which is what a reference is for; `ojas-metal/src/backend/cnn_host.rs`
//! states the bound the tests hold).

use ojas_core::shapes::BatchNormDims;
use ojas_core::spatial::AvgPool2dDims;
use ojas_core::{AffineGrad, BatchNormOut, Budget, OjasError, RunningStats, Tensor};

use crate::pool::Exec;
use crate::spatial::covering;
use crate::validate::{f32_values, fill_outs_chunked, fill_rows, product, shape};

/// [`ojas_core::BackendModule::avg_pool2d_forward`].
pub(crate) fn avg_pool2d_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: AvgPool2dDims,
    x: &[f32],
) -> Result<Tensor, OjasError> {
    let AvgPool2dDims {
        batch,
        channels,
        height,
        width,
        kernel: [kh, kw],
        stride: [sh, sw],
        out_height,
        out_width,
    } = d;
    let (plane_len, p) = (height * width, out_height * out_width);
    if x.len() != product(op, &[batch, channels, plane_len])? {
        return Err(shape(op, "avg_pool2d data length does not match shape"));
    }
    let count = (kh * kw) as f64;
    fill_rows(
        op,
        budget,
        exec,
        &d.out_shape(),
        batch * channels,
        p,
        |range, out| {
            for (local, plane_index) in range.enumerate() {
                let plane = &x[plane_index * plane_len..(plane_index + 1) * plane_len];
                for oh in 0..out_height {
                    for ow in 0..out_width {
                        let mut sum = 0.0f64;
                        for i in 0..kh {
                            let row = (oh * sh + i) * width + ow * sw;
                            for &v in &plane[row..row + kw] {
                                sum += f64::from(v);
                            }
                        }
                        out[local * p + oh * out_width + ow] = (sum / count) as f32;
                    }
                }
            }
            Ok(())
        },
    )
}

/// [`ojas_core::BackendModule::avg_pool2d_backward`]: a gather over the
/// windows that cover each input.
pub(crate) fn avg_pool2d_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: AvgPool2dDims,
    dy: &[f32],
) -> Result<Tensor, OjasError> {
    let AvgPool2dDims {
        batch,
        channels,
        height,
        width,
        kernel: [kh, kw],
        stride: [sh, sw],
        out_height,
        out_width,
    } = d;
    let (plane_len, p) = (height * width, out_height * out_width);
    if dy.len() != product(op, &[batch, channels, p])? {
        return Err(shape(
            op,
            "avg_pool2d backward data length does not match shape",
        ));
    }
    let count = (kh * kw) as f64;
    fill_rows(
        op,
        budget,
        exec,
        &[batch, channels, height, width],
        batch * channels,
        plane_len,
        |range, out| {
            for (local, plane_index) in range.enumerate() {
                let grads = &dy[plane_index * p..(plane_index + 1) * p];
                let dst = &mut out[local * plane_len..(local + 1) * plane_len];
                for ih in 0..height {
                    let rows = covering(ih, kh, sh, out_height);
                    for iw in 0..width {
                        let mut acc = 0.0f64;
                        for oh in rows.clone() {
                            for ow in covering(iw, kw, sw, out_width) {
                                acc += f64::from(grads[oh * out_width + ow]);
                            }
                        }
                        dst[ih * width + iw] = (acc / count) as f32;
                    }
                }
            }
            Ok(())
        },
    )
}

/// The checked operands of [`batch_norm_forward`], in the order of
/// [`ojas_core::BackendModule::batch_norm_forward`]: `input`, `weight`,
/// `bias`, `running_mean`, `running_var`.
pub(crate) type BatchNormOperands<'t> = [&'t [f32]; 5];

/// [`ojas_core::BackendModule::batch_norm_forward`] over `dims` from
/// [`ojas_core::shapes::batch_norm_forward_dims`]; `out_shape` is the input's shape.
#[allow(clippy::too_many_arguments)]
pub(crate) fn batch_norm_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    out_shape: &[usize],
    d: BatchNormDims,
    [x, w, b, rm, rv]: BatchNormOperands<'_>,
    training: bool,
    momentum: f32,
    eps: f32,
) -> Result<BatchNormOut, OjasError> {
    let BatchNormDims {
        batch,
        channels,
        spatial,
    } = d;
    if x.len() != product(op, &[batch, channels, spatial])?
        || [w, b, rm, rv].iter().any(|v| v.len() != channels)
    {
        return Err(shape(op, "batch_norm data length does not match shape"));
    }
    let (n, mom, eps) = (d.count() as f64, f64::from(momentum), f64::from(eps));
    let per_channel = [channels];
    // One piece is a run of whole channels: the statistics of a channel are
    // sums in a fixed order that no piece boundary splits. Every output is
    // scanned, so an eval-mode `running_var` below `-eps` (a NaN `invstd`) or a
    // statistic that overflows `f32` is `NonFinite`.
    let ([mean_t, invstd_t, rm_t, rv_t], _) = fill_outs_chunked(
        op,
        budget,
        exec,
        [&per_channel[..]; 4],
        channels,
        [1; 4],
        1,
        |range, [mean_o, invstd_o, rm_o, rv_o]| {
            for (local, c) in range.enumerate() {
                if training {
                    let mut sum = 0.0f64;
                    for img in 0..batch {
                        let base = (img * channels + c) * spatial;
                        for &v in &x[base..base + spatial] {
                            sum += f64::from(v);
                        }
                    }
                    let mean = sum / n;
                    let mut squares = 0.0f64;
                    for img in 0..batch {
                        let base = (img * channels + c) * spatial;
                        for &v in &x[base..base + spatial] {
                            let delta = f64::from(v) - mean;
                            squares += delta * delta;
                        }
                    }
                    let var = squares / n;
                    mean_o[local] = mean as f32;
                    invstd_o[local] = (1.0 / (var + eps).sqrt()) as f32;
                    rm_o[local] = ((1.0 - mom) * f64::from(rm[c]) + mom * mean) as f32;
                    rv_o[local] =
                        ((1.0 - mom) * f64::from(rv[c]) + mom * (var * n / (n - 1.0))) as f32;
                } else {
                    mean_o[local] = rm[c];
                    invstd_o[local] = (1.0 / (f64::from(rv[c]) + eps).sqrt()) as f32;
                    rm_o[local] = rm[c];
                    rv_o[local] = rv[c];
                }
            }
            Ok(())
        },
    )?;
    let (mean, invstd) = (f32_values(op, &mean_t)?, f32_values(op, &invstd_t)?);
    let output = fill_rows(
        op,
        budget,
        exec,
        out_shape,
        batch * channels,
        spatial,
        |range, out| {
            for (local, plane) in range.enumerate() {
                let c = plane % channels;
                let (m, iv) = (f64::from(mean[c]), f64::from(invstd[c]));
                let (wc, bc) = (f64::from(w[c]), f64::from(b[c]));
                let src = &x[plane * spatial..(plane + 1) * spatial];
                let dst = &mut out[local * spatial..(local + 1) * spatial];
                for (o, &v) in dst.iter_mut().zip(src) {
                    *o = (((f64::from(v) - m) * iv) * wc + bc) as f32;
                }
            }
            Ok(())
        },
    )?;
    Ok(BatchNormOut {
        output,
        saved_mean: mean_t,
        saved_invstd: invstd_t,
        running: training.then_some(RunningStats {
            mean: rm_t,
            var: rv_t,
        }),
    })
}

/// The checked operands of [`batch_norm_backward`]: `input`, `weight`,
/// `saved_mean`, `saved_invstd`, `grad_output`.
pub(crate) type BatchNormBackwardOperands<'t> = [&'t [f32]; 5];

/// [`ojas_core::BackendModule::batch_norm_backward`] over `dims` from
/// [`ojas_core::shapes::batch_norm_backward_dims`]; `out_shape` is the input's shape.
pub(crate) fn batch_norm_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    out_shape: &[usize],
    d: BatchNormDims,
    [x, w, mean, invstd, dy]: BatchNormBackwardOperands<'_>,
    training: bool,
) -> Result<AffineGrad, OjasError> {
    let BatchNormDims {
        batch,
        channels,
        spatial,
    } = d;
    let total = product(op, &[batch, channels, spatial])?;
    if x.len() != total
        || dy.len() != total
        || [w, mean, invstd].iter().any(|v| v.len() != channels)
    {
        return Err(shape(
            op,
            "batch_norm backward data length does not match shape",
        ));
    }
    let per_channel = [channels];
    // `dbias[c] = sum(g)` and `dweight[c] = sum(g * xhat)`: the two outputs
    // and, unrounded, what `dx` needs. Pieces come back in channel order.
    let ([db_t, dw_t], pieces) = fill_outs_chunked(
        op,
        budget,
        exec,
        [&per_channel[..]; 2],
        channels,
        [1; 2],
        1,
        |range, [db_o, dw_o]| {
            let mut sums = Vec::with_capacity(range.len());
            for (local, c) in range.enumerate() {
                let (m, iv) = (f64::from(mean[c]), f64::from(invstd[c]));
                let (mut sum_dy, mut sum_dxhat) = (0.0f64, 0.0f64);
                for img in 0..batch {
                    let base = (img * channels + c) * spatial;
                    let values = x[base..base + spatial].iter();
                    for (&v, &gv) in values.zip(&dy[base..base + spatial]) {
                        let g = f64::from(gv);
                        sum_dy += g;
                        sum_dxhat += g * ((f64::from(v) - m) * iv);
                    }
                }
                db_o[local] = sum_dy as f32;
                dw_o[local] = sum_dxhat as f32;
                sums.push((sum_dy, sum_dxhat));
            }
            Ok(sums)
        },
    )?;
    let sums: Vec<(f64, f64)> = pieces.into_iter().flatten().collect();
    if sums.len() != channels {
        return Err(shape(op, "batch_norm backward lost a channel's sums"));
    }
    let n = d.count() as f64;
    let dx = fill_rows(
        op,
        budget,
        exec,
        out_shape,
        batch * channels,
        spatial,
        |range, out| {
            for (local, plane) in range.enumerate() {
                let c = plane % channels;
                let (m, iv) = (f64::from(mean[c]), f64::from(invstd[c]));
                let (sum_dy, sum_dxhat) = sums[c];
                let scale = f64::from(w[c]) * iv;
                let base = plane * spatial;
                let dst = &mut out[local * spatial..(local + 1) * spatial];
                for (j, o) in dst.iter_mut().enumerate() {
                    let g = f64::from(dy[base + j]);
                    *o = if training {
                        let xhat = (f64::from(x[base + j]) - m) * iv;
                        (scale * (g - sum_dy / n - xhat * sum_dxhat / n)) as f32
                    } else {
                        (g * scale) as f32
                    };
                }
            }
            Ok(())
        },
    )?;
    Ok(AffineGrad {
        input: dx,
        weight: dw_t,
        bias: db_t,
    })
}
