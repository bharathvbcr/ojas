//! Spatial (image-shaped) ops for SAM-style vision models: the shape contract
//! of 2D convolution, transposed convolution, max pooling, bilinear
//! resampling and interleaved RoPE; the axial 2D RoPE tables; and the layout
//! ops (window split and merge, pixel shuffle) that are views and
//! [`crate::BackendFloat::permute`] rather than kernels.
//!
//! Image tensors are `NCHW` and convolution weights are PyTorch's
//! (`[out, in / groups, kh, kw]`; transposed `[in, out, kh, kw]`), so a
//! checkpoint's tensors load without a transpose. The windowed attention
//! layout is `NHWC`, as SAM's ViT blocks hold it.
//!
//! Like [`crate::shapes`], every `*_dims` function is pure: it reads tensor
//! metadata, never values, placement or a [`crate::Budget`], and a backend
//! calls it before it reserves budget or dispatches. A malformed call is
//! refused with the same variant, op name and detail on every backend.

use crate::shapes::{
    f32_operand, f32_operands, f32_product, pointwise_operand, rank4, refuse, same, too_large,
};
use crate::{Backend, Budget, DType, OjasError, Tensor};

const CONV2D: &str = "conv2d_forward";
const CONV_TRANSPOSE2D: &str = "conv_transpose2d_forward";
const MAX_POOL2D: &str = "max_pool2d_forward";
const CONV2D_BACKWARD: &str = "conv2d_backward";
const CONV_TRANSPOSE2D_BACKWARD: &str = "conv_transpose2d_backward";
const MAX_POOL2D_BACKWARD: &str = "max_pool2d_backward";
const AVG_POOL2D: &str = "avg_pool2d_forward";
const AVG_POOL2D_BACKWARD: &str = "avg_pool2d_backward";
const BILINEAR: &str = "interpolate_bilinear_forward";
const BILINEAR_BACKWARD: &str = "interpolate_bilinear_backward";
const ROPE_INTERLEAVED_FORWARD: &str = "rope_interleaved_forward";
const ROPE_INTERLEAVED_BACKWARD: &str = "rope_interleaved_backward";
const AXIAL_TABLES: &str = "axial_rope_2d_tables";
const WINDOW_PARTITION: &str = "window_partition";
const WINDOW_MERGE: &str = "window_merge";
const PIXEL_SHUFFLE: &str = "pixel_shuffle";
const PIXEL_UNSHUFFLE: &str = "pixel_unshuffle";

/// Hyper-parameters of [`crate::BackendModule::conv2d_forward`], each pair `[h, w]`.
/// `groups == in_channels` is a depthwise convolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv2dParams {
    /// Stride (`stride`).
    pub stride: [usize; 2],
    /// Zero padding on each side of each spatial axis.
    pub padding: [usize; 2],
    /// Dilation (`dilation`).
    pub dilation: [usize; 2],
    /// Groups (`groups`).
    pub groups: usize,
}

impl Conv2dParams {
    /// Stride 1, no padding, dilation 1, one group.
    pub const fn new() -> Self {
        Self {
            stride: [1, 1],
            padding: [0, 0],
            dilation: [1, 1],
            groups: 1,
        }
    }
}

impl Default for Conv2dParams {
    fn default() -> Self {
        Self::new()
    }
}

/// Validated dimensions of [`crate::BackendModule::conv2d_forward`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv2dDims {
    /// Batch (`batch`).
    pub batch: usize,
    /// In channels (`in_channels`).
    pub in_channels: usize,
    /// Height (`height`).
    pub height: usize,
    /// Width (`width`).
    pub width: usize,
    /// Out channels (`out_channels`).
    pub out_channels: usize,
    /// Kernel (`kernel`).
    pub kernel: [usize; 2],
    /// Params (`params`).
    pub params: Conv2dParams,
    /// Out height (`out_height`).
    pub out_height: usize,
    /// Out width (`out_width`).
    pub out_width: usize,
}

impl Conv2dDims {
    /// Input channels of one group (the weight's second axis).
    pub fn in_per_group(&self) -> usize {
        self.in_channels / self.params.groups
    }

    /// Output channels of one group.
    pub fn out_per_group(&self) -> usize {
        self.out_channels / self.params.groups
    }

    /// `[batch, out_channels, out_height, out_width]`.
    pub fn out_shape(&self) -> [usize; 4] {
        [
            self.batch,
            self.out_channels,
            self.out_height,
            self.out_width,
        ]
    }
}

/// Hyper-parameters of [`crate::BackendModule::conv_transpose2d_forward`], each pair
/// `[h, w]`. One group, dilation 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvTranspose2dParams {
    /// Stride (`stride`).
    pub stride: [usize; 2],
    /// Rows and columns trimmed from each side of the full output.
    pub padding: [usize; 2],
    /// Rows and columns added to the bottom and right of the output; below
    /// the stride on each axis.
    pub output_padding: [usize; 2],
}

impl ConvTranspose2dParams {
    /// Stride 1, no padding, no output padding.
    pub const fn new() -> Self {
        Self {
            stride: [1, 1],
            padding: [0, 0],
            output_padding: [0, 0],
        }
    }
}

impl Default for ConvTranspose2dParams {
    fn default() -> Self {
        Self::new()
    }
}

/// Validated dimensions of [`crate::BackendModule::conv_transpose2d_forward`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvTranspose2dDims {
    /// Batch (`batch`).
    pub batch: usize,
    /// In channels (`in_channels`).
    pub in_channels: usize,
    /// Height (`height`).
    pub height: usize,
    /// Width (`width`).
    pub width: usize,
    /// Out channels (`out_channels`).
    pub out_channels: usize,
    /// Kernel (`kernel`).
    pub kernel: [usize; 2],
    /// Params (`params`).
    pub params: ConvTranspose2dParams,
    /// Out height (`out_height`).
    pub out_height: usize,
    /// Out width (`out_width`).
    pub out_width: usize,
}

impl ConvTranspose2dDims {
    /// `[batch, out_channels, out_height, out_width]`.
    pub fn out_shape(&self) -> [usize; 4] {
        [
            self.batch,
            self.out_channels,
            self.out_height,
            self.out_width,
        ]
    }
}

/// Validated dimensions of [`crate::BackendModule::max_pool2d_forward`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaxPool2dDims {
    /// Batch (`batch`).
    pub batch: usize,
    /// Channels (`channels`).
    pub channels: usize,
    /// Height (`height`).
    pub height: usize,
    /// Width (`width`).
    pub width: usize,
    /// Kernel (`kernel`).
    pub kernel: [usize; 2],
    /// Stride (`stride`).
    pub stride: [usize; 2],
    /// Out height (`out_height`).
    pub out_height: usize,
    /// Out width (`out_width`).
    pub out_width: usize,
}

impl MaxPool2dDims {
    /// `[batch, channels, out_height, out_width]`.
    pub fn out_shape(&self) -> [usize; 4] {
        [self.batch, self.channels, self.out_height, self.out_width]
    }
}

/// Validated dimensions of [`crate::BackendModule::avg_pool2d_forward`]: the
/// geometry of [`MaxPool2dDims`] (no padding, floor mode), so the two pooling
/// ops share one validator and one kernel geometry. A global average pool is
/// `kernel == stride == [H, W]`, whose output is `[N, C, 1, 1]`.
pub type AvgPool2dDims = MaxPool2dDims;

/// Gradients of [`crate::BackendModule::conv2d_forward`] or
/// [`crate::BackendModule::conv_transpose2d_forward`], each shaped like its operand.
/// `bias` is `Some` exactly when the forward had a bias.
#[derive(Clone, Debug)]
pub struct ConvGrad {
    /// Input (`input`).
    pub input: Tensor,
    /// Weight (`weight`).
    pub weight: Tensor,
    /// Bias (`bias`).
    pub bias: Option<Tensor>,
}

/// Validated dimensions of [`crate::BackendModule::interpolate_bilinear_forward`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BilinearDims {
    /// Batch (`batch`).
    pub batch: usize,
    /// Channels (`channels`).
    pub channels: usize,
    /// Height (`height`).
    pub height: usize,
    /// Width (`width`).
    pub width: usize,
    /// Out height (`out_height`).
    pub out_height: usize,
    /// Out width (`out_width`).
    pub out_width: usize,
}

impl BilinearDims {
    /// `[batch, channels, out_height, out_width]`.
    pub fn out_shape(&self) -> [usize; 4] {
        [self.batch, self.channels, self.out_height, self.out_width]
    }
}

/// Dimensions of an interleaved RoPE over `[batch, time, heads, dim]` with
/// `[time, dim / 2]` tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InterleavedRopeDims {
    /// `batch * time * heads`.
    pub rows: usize,
    /// Time (`time`).
    pub time: usize,
    /// Heads (`heads`).
    pub heads: usize,
    /// Dim (`dim`).
    pub dim: usize,
}

fn positive_pair(op: &'static str, what: &str, v: [usize; 2]) -> Result<(), OjasError> {
    if v.contains(&0) {
        Err(refuse(op, format!("{what} {v:?} must be at least 1")))
    } else {
        Ok(())
    }
}

/// `(size + 2 * pad - span) / stride + 1` where `span` is the extent one
/// window covers, or a refusal when the window does not fit the padded
/// axis.
fn window_count(
    op: &'static str,
    size: usize,
    pad: usize,
    span: usize,
    stride: usize,
) -> Result<usize, OjasError> {
    let padded = pad
        .checked_mul(2)
        .and_then(|p| p.checked_add(size))
        .ok_or_else(|| too_large(op, "padded extent overflows"))?;
    let room = padded.checked_sub(span).ok_or_else(|| {
        refuse(
            op,
            format!("window extent {span} exceeds the padded input extent {padded}"),
        )
    })?;
    Ok(room / stride + 1)
}

fn bias_vector(op: &'static str, bias: Option<&Tensor>, len: usize) -> Result<(), OjasError> {
    let Some(bias) = bias else { return Ok(()) };
    f32_operand(op, bias)?;
    if bias.shape() != [len] {
        return Err(refuse(
            op,
            format!("bias shape {:?} != [{len}] (out channels)", bias.shape()),
        ));
    }
    Ok(())
}

/// [`crate::BackendModule::conv2d_forward`]: `input` `[N, C, H, W]`, `weight`
/// `[O, C / groups, kh, kw]` and an optional `bias` `[O]`, all `F32`.
/// `stride`, `dilation` and `groups` are at least 1, `groups` divides both
/// `C` and `O`, and the dilated kernel fits the padded input. The output is
/// `[N, O, Ho, Wo]` with `Ho = (H + 2 pad - dil (kh - 1) - 1) / stride + 1`.
pub fn conv2d_forward_dims(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    params: Conv2dParams,
) -> Result<Conv2dDims, OjasError> {
    conv2d_dims(CONV2D, input, weight, bias, params)
}

/// [`crate::BackendModule::conv2d_backward`]: the operands of
/// [`conv2d_forward_dims`], refused under this op's name, and a
/// `grad_output` `F32` shaped like the forward's output.
pub fn conv2d_backward_dims(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    grad_output: &Tensor,
    params: Conv2dParams,
) -> Result<Conv2dDims, OjasError> {
    let dims = conv2d_dims(CONV2D_BACKWARD, input, weight, bias, params)?;
    output_gradient(CONV2D_BACKWARD, grad_output, &dims.out_shape())?;
    Ok(dims)
}

/// A backward's `grad_output`: `F32` and shaped `out`.
fn output_gradient(op: &'static str, grad_output: &Tensor, out: &[usize]) -> Result<(), OjasError> {
    f32_operand(op, grad_output)?;
    same(op, grad_output.shape(), out)
}

fn conv2d_dims(
    op: &'static str,
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    params: Conv2dParams,
) -> Result<Conv2dDims, OjasError> {
    f32_operands(op, &[input, weight])?;
    let [batch, in_channels, height, width] = rank4(op, "input", input)?;
    let [out_channels, per_group, kh, kw] = rank4(op, "weight", weight)?;
    positive_pair(op, "stride", params.stride)?;
    positive_pair(op, "dilation", params.dilation)?;
    let groups = params.groups;
    if groups == 0 || in_channels % groups != 0 || out_channels % groups != 0 {
        return Err(refuse(
            op,
            format!(
                "groups {groups} must be at least 1 and divide the input channels \
                 {in_channels} and the output channels {out_channels}"
            ),
        ));
    }
    if per_group != in_channels / groups {
        return Err(refuse(
            op,
            format!(
                "weight in-channels {per_group} != input channels {in_channels} / groups {groups}"
            ),
        ));
    }
    bias_vector(op, bias, out_channels)?;
    let span = |k: usize, d: usize| d.checked_mul(k - 1).and_then(|s| s.checked_add(1));
    let (span_h, span_w) = span(kh, params.dilation[0])
        .zip(span(kw, params.dilation[1]))
        .ok_or_else(|| too_large(op, "dilated kernel extent overflows"))?;
    let out_height = window_count(op, height, params.padding[0], span_h, params.stride[0])?;
    let out_width = window_count(op, width, params.padding[1], span_w, params.stride[1])?;
    let dims = Conv2dDims {
        batch,
        in_channels,
        height,
        width,
        out_channels,
        kernel: [kh, kw],
        params,
        out_height,
        out_width,
    };
    f32_product(op, &dims.out_shape())?;
    // The im2col matrix of one group, `[in / groups * kh * kw, Ho * Wo]`.
    f32_product(op, &[per_group, kh, kw, out_height, out_width])?;
    Ok(dims)
}

/// [`crate::BackendModule::conv_transpose2d_forward`]: `input` `[N, C, H, W]`, `weight`
/// `[C, O, kh, kw]` and an optional `bias` `[O]`, all `F32`. `stride` is at
/// least 1, `output_padding` is below `stride`, and `padding` leaves a
/// non-empty output. The output is `[N, O, Ho, Wo]` with `Ho = (H - 1)
/// stride - 2 pad + kh + output_padding`.
pub fn conv_transpose2d_forward_dims(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    params: ConvTranspose2dParams,
) -> Result<ConvTranspose2dDims, OjasError> {
    conv_transpose2d_dims(CONV_TRANSPOSE2D, input, weight, bias, params)
}

/// [`crate::BackendModule::conv_transpose2d_backward`]: the operands of
/// [`conv_transpose2d_forward_dims`], refused under this op's name, and a
/// `grad_output` `F32` shaped like the forward's output.
pub fn conv_transpose2d_backward_dims(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    grad_output: &Tensor,
    params: ConvTranspose2dParams,
) -> Result<ConvTranspose2dDims, OjasError> {
    let dims = conv_transpose2d_dims(CONV_TRANSPOSE2D_BACKWARD, input, weight, bias, params)?;
    output_gradient(CONV_TRANSPOSE2D_BACKWARD, grad_output, &dims.out_shape())?;
    Ok(dims)
}

fn conv_transpose2d_dims(
    op: &'static str,
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    params: ConvTranspose2dParams,
) -> Result<ConvTranspose2dDims, OjasError> {
    f32_operands(op, &[input, weight])?;
    let [batch, in_channels, height, width] = rank4(op, "input", input)?;
    let [w_in, out_channels, kh, kw] = rank4(op, "weight", weight)?;
    positive_pair(op, "stride", params.stride)?;
    if w_in != in_channels {
        return Err(refuse(
            op,
            format!("weight in-channels {w_in} != input channels {in_channels}"),
        ));
    }
    for axis in 0..2 {
        if params.output_padding[axis] >= params.stride[axis] {
            return Err(refuse(
                op,
                format!(
                    "output_padding {:?} must be below stride {:?}",
                    params.output_padding, params.stride
                ),
            ));
        }
    }
    bias_vector(op, bias, out_channels)?;
    let extent = |size: usize, k: usize, axis: usize| {
        (size - 1)
            .checked_mul(params.stride[axis])
            .and_then(|v| v.checked_add(k))
            .and_then(|v| v.checked_add(params.output_padding[axis]))
            .ok_or_else(|| too_large(op, "output extent overflows"))
            .and_then(|full| {
                params.padding[axis]
                    .checked_mul(2)
                    .and_then(|trim| full.checked_sub(trim))
                    .filter(|&n| n > 0)
                    .ok_or_else(|| {
                        refuse(
                            op,
                            format!(
                                "padding {} leaves no output on axis {axis} (full extent {full})",
                                params.padding[axis]
                            ),
                        )
                    })
            })
    };
    let out_height = extent(height, kh, 0)?;
    let out_width = extent(width, kw, 1)?;
    let dims = ConvTranspose2dDims {
        batch,
        in_channels,
        height,
        width,
        out_channels,
        kernel: [kh, kw],
        params,
        out_height,
        out_width,
    };
    f32_product(op, &dims.out_shape())?;
    // The column matrix, `[O * kh * kw, H * W]`.
    f32_product(op, &[out_channels, kh, kw, height, width])?;
    Ok(dims)
}

/// [`crate::BackendModule::max_pool2d_forward`]: `input` `[N, C, H, W]` `F32`, `kernel`
/// and `stride` at least 1, the kernel no larger than the input. The output
/// is `[N, C, (H - kh) / sh + 1, (W - kw) / sw + 1]`; there is no padding
/// and a window never leaves the input.
pub fn max_pool2d_forward_dims(
    input: &Tensor,
    kernel: [usize; 2],
    stride: [usize; 2],
) -> Result<MaxPool2dDims, OjasError> {
    max_pool2d_dims(MAX_POOL2D, input, kernel, stride)
}

/// [`crate::BackendModule::max_pool2d_backward`]: the operands of
/// [`max_pool2d_forward_dims`], refused under this op's name, and a
/// `grad_output` `F32` shaped like the forward's output.
pub fn max_pool2d_backward_dims(
    input: &Tensor,
    grad_output: &Tensor,
    kernel: [usize; 2],
    stride: [usize; 2],
) -> Result<MaxPool2dDims, OjasError> {
    let dims = max_pool2d_dims(MAX_POOL2D_BACKWARD, input, kernel, stride)?;
    output_gradient(MAX_POOL2D_BACKWARD, grad_output, &dims.out_shape())?;
    Ok(dims)
}

fn max_pool2d_dims(
    op: &'static str,
    input: &Tensor,
    kernel: [usize; 2],
    stride: [usize; 2],
) -> Result<MaxPool2dDims, OjasError> {
    f32_operand(op, input)?;
    let [batch, channels, height, width] = rank4(op, "input", input)?;
    positive_pair(op, "kernel", kernel)?;
    positive_pair(op, "stride", stride)?;
    let out_height = window_count(op, height, 0, kernel[0], stride[0])?;
    let out_width = window_count(op, width, 0, kernel[1], stride[1])?;
    let dims = MaxPool2dDims {
        batch,
        channels,
        height,
        width,
        kernel,
        stride,
        out_height,
        out_width,
    };
    f32_product(op, &dims.out_shape())?;
    Ok(dims)
}

/// [`crate::BackendModule::avg_pool2d_forward`]: the contract of
/// [`max_pool2d_forward_dims`] under this op's name.
pub fn avg_pool2d_forward_dims(
    input: &Tensor,
    kernel: [usize; 2],
    stride: [usize; 2],
) -> Result<AvgPool2dDims, OjasError> {
    max_pool2d_dims(AVG_POOL2D, input, kernel, stride)
}

/// [`crate::BackendModule::avg_pool2d_backward`]: the operands of
/// [`avg_pool2d_forward_dims`], refused under this op's name, and a
/// `grad_output` `F32` shaped like the forward's output. `input` is read for
/// its shape only.
pub fn avg_pool2d_backward_dims(
    input: &Tensor,
    grad_output: &Tensor,
    kernel: [usize; 2],
    stride: [usize; 2],
) -> Result<AvgPool2dDims, OjasError> {
    let dims = max_pool2d_dims(AVG_POOL2D_BACKWARD, input, kernel, stride)?;
    output_gradient(AVG_POOL2D_BACKWARD, grad_output, &dims.out_shape())?;
    Ok(dims)
}

/// [`crate::BackendModule::interpolate_bilinear_forward`]: `input` `[N, C, H, W]` `F32`
/// and a target size of at least 1 on each axis. The output is
/// `[N, C, out_h, out_w]`.
pub fn interpolate_bilinear_forward_dims(
    input: &Tensor,
    out_size: [usize; 2],
) -> Result<BilinearDims, OjasError> {
    const OP: &str = BILINEAR;
    f32_operand(OP, input)?;
    bilinear_dims(OP, input, out_size)
}

/// [`crate::BackendModule::interpolate_bilinear_backward`]: `input` `[N, C, H, W]` and
/// `grad_output` `[N, C, out_h, out_w]`, both `F32`, checked in that order
/// (dtype, then no zero extent, then size), then the rank of each, then that
/// `grad_output` has the input's batch and channels. The returned dims are
/// the forward's for `out_size = [out_h, out_w]`, so `out_size` is
/// `grad_output`'s extents and the gradient is shaped like `input`.
/// `align_corners` changes no shape and is not checked.
pub fn interpolate_bilinear_backward_dims(
    input: &Tensor,
    grad_output: &Tensor,
) -> Result<BilinearDims, OjasError> {
    const OP: &str = BILINEAR_BACKWARD;
    f32_operands(OP, &[input, grad_output])?;
    let [_, _, out_h, out_w] = rank4(OP, "grad_output", grad_output)?;
    let dims = bilinear_dims(OP, input, [out_h, out_w])?;
    same(OP, grad_output.shape(), &dims.out_shape())?;
    Ok(dims)
}

/// The rules the bilinear forward and backward share, after the operands'
/// own dtype rules.
fn bilinear_dims(
    op: &'static str,
    input: &Tensor,
    out_size: [usize; 2],
) -> Result<BilinearDims, OjasError> {
    let [batch, channels, height, width] = rank4(op, "input", input)?;
    positive_pair(op, "out_size", out_size)?;
    let dims = BilinearDims {
        batch,
        channels,
        height,
        width,
        out_height: out_size[0],
        out_width: out_size[1],
    };
    f32_product(op, &dims.out_shape())?;
    Ok(dims)
}

fn rope_interleaved_layout(
    op: &'static str,
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<InterleavedRopeDims, OjasError> {
    pointwise_operand(op, x)?;
    f32_operands(op, &[cos, sin])?;
    let [batch, time, heads, dim] = rank4(op, "x", x)?;
    if dim % 2 != 0 {
        return Err(refuse(op, format!("head dim {dim} must be even")));
    }
    same(op, cos.shape(), sin.shape())?;
    if cos.shape() != [time, dim / 2] {
        return Err(refuse(
            op,
            format!(
                "tables {:?} != [time {time}, dim / 2 = {}]",
                cos.shape(),
                dim / 2
            ),
        ));
    }
    let rows = f32_product(op, &[batch, time, heads])?;
    Ok(InterleavedRopeDims {
        rows,
        time,
        heads,
        dim,
    })
}

/// [`crate::BackendModule::rope_interleaved_forward`]: `x` `[batch, time, heads, dim]`
/// (`F32`, `Bf16`, or `F16`) with `dim` even and `cos`, `sin` `[time, dim / 2]` (`F32`).
pub fn rope_interleaved_forward_dims(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<InterleavedRopeDims, OjasError> {
    rope_interleaved_layout(ROPE_INTERLEAVED_FORWARD, x, cos, sin)
}

/// [`crate::BackendModule::rope_interleaved_backward`]: `grad_output` shaped like `x`.
pub fn rope_interleaved_backward_dims(
    grad_output: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<InterleavedRopeDims, OjasError> {
    rope_interleaved_layout(ROPE_INTERLEAVED_BACKWARD, grad_output, cos, sin)
}

/// `cos` and `sin`, each `[grid_h * grid_w, head_dim / 2]`, of SAM2 and SAM3's
/// 2D axial RoPE (`compute_axial_cis`), for [`crate::BackendModule::rope_interleaved_forward`].
///
/// Token `t` of the row-major grid sits at column `t % grid_w` and row `t /
/// grid_w`. The first `head_dim / 4` pairs rotate by `column * scale_pos *
/// f_j` and the last `head_dim / 4` by `row * scale_pos * f_j`, with `f_j =
/// 1 / theta^(4 j / head_dim)`. Frequencies and angles are formed in f32 as
/// torch forms them (the power comes from the platform's `powf`); only the
/// cosine and sine are taken in f64 and rounded once. Nothing is normalised:
/// this is the rotation alone, with no QK-norm.
///
/// Refused: `head_dim` not a positive multiple of 4, an empty grid, `theta`
/// not finite and above 1 as an f32 (the power is formed in f32, so a theta
/// that rounds to infinity or to 1 there is refused, not silently
/// degenerate), `scale_pos` not finite and positive, or one that makes an
/// angle overflow f32. The two `[tokens, head_dim / 2]` tables and the
/// `head_dim / 4` frequencies are checked against `budget` before anything is
/// allocated, and the frequencies are charged while they exist.
pub fn axial_rope_2d_tables(
    head_dim: usize,
    grid_h: usize,
    grid_w: usize,
    theta: f64,
    scale_pos: f32,
    budget: &Budget,
) -> Result<(Tensor, Tensor), OjasError> {
    const OP: &str = AXIAL_TABLES;
    let range = |detail: String| OjasError::OutOfRange { op: OP, detail };
    if head_dim == 0 || !head_dim.is_multiple_of(4) {
        return Err(range(format!(
            "head_dim {head_dim} must be a positive multiple of 4"
        )));
    }
    if grid_h == 0 || grid_w == 0 {
        return Err(refuse(
            OP,
            format!("grid {grid_h} x {grid_w} must be non-empty"),
        ));
    }
    let theta32 = theta as f32;
    if !(theta.is_finite() && theta > 1.0 && theta32.is_finite() && theta32 > 1.0) {
        return Err(range(format!(
            "theta {theta} must be finite and above 1 as an f32"
        )));
    }
    if !(scale_pos.is_finite() && scale_pos > 0.0) {
        return Err(range(format!(
            "scale_pos {scale_pos} must be finite and positive"
        )));
    }
    let tokens = grid_h
        .checked_mul(grid_w)
        .ok_or_else(|| too_large(OP, "grid size overflows"))?;
    let (half, quarter) = (head_dim / 2, head_dim / 4);
    // Everything that will exist at once, in bytes: both tables and the
    // frequencies. Refused before the first allocation, so a huge `head_dim`
    // is an error and not an allocator abort.
    let f32_bytes = DType::F32.size();
    let bytes = |elements: Option<usize>| {
        elements
            .and_then(|n| n.checked_mul(f32_bytes))
            .ok_or_else(|| too_large(OP, "table size overflows"))
    };
    let table_bytes = bytes(tokens.checked_mul(half))?;
    let freq_bytes = bytes(Some(quarter))?;
    let total = table_bytes
        .checked_mul(2)
        .and_then(|t| t.checked_add(freq_bytes))
        .and_then(|t| u64::try_from(t).ok())
        .ok_or_else(|| too_large(OP, "table size overflows"))?;
    budget.check_room(total)?;
    let _freqs_hold = budget.try_reserve(freq_bytes as u64)?;
    let mut freqs: Vec<f32> = Vec::new();
    if freqs.try_reserve_exact(quarter).is_err() {
        return Err(OjasError::capacity_exceeded(
            freq_bytes as u64,
            budget.cap_bytes(),
            budget.live_bytes()?,
        ));
    }
    freqs.extend((0..quarter).map(|j| 1.0 / theta32.powf((4 * j) as f32 / head_dim as f32)));
    let mut cos = Tensor::zeros(&[tokens, half], DType::F32, budget)?;
    let mut sin = Tensor::zeros(&[tokens, half], DType::F32, budget)?;
    {
        let (c, s) = (cos.f32_slice_mut()?, sin.f32_slice_mut()?);
        let rows = c.chunks_exact_mut(half).zip(s.chunks_exact_mut(half));
        for (t, (c_row, s_row)) in rows.enumerate() {
            let (col, row) = ((t % grid_w) as f32, (t / grid_w) as f32);
            let (col, row) = (col * scale_pos, row * scale_pos);
            for (j, &f) in freqs.iter().enumerate() {
                for (pair, pos) in [(j, col), (quarter + j, row)] {
                    let angle = pos * f;
                    if !angle.is_finite() {
                        return Err(range(format!(
                            "scale_pos {scale_pos} overflows the angle at token {t}"
                        )));
                    }
                    let (sv, cv) = f64::from(angle).sin_cos();
                    c_row[pair] = cv as f32;
                    s_row[pair] = sv as f32;
                }
            }
        }
    }
    Ok((cos, sin))
}

/// `size / by` for a `size` that `by` divides exactly; a zero `by` or a
/// remainder is refused. For the callers whose cut has no padding to fall
/// back on: the pixel shuffles and [`window_merge`]'s window count.
fn divides(op: &'static str, what: &str, size: usize, by: usize) -> Result<usize, OjasError> {
    if by == 0 || !size.is_multiple_of(by) {
        Err(refuse(
            op,
            format!("{what} {size} is not a multiple of {by}"),
        ))
    } else {
        Ok(size / by)
    }
}

/// How `size` rows or columns split into windows of `window`: the window
/// count a side and the extent they cover, `count * window`, which is `size`
/// itself exactly when `window` divides it. A zero `window` is refused, and so
/// is an extent whose rounded-up cover would pass `usize`.
fn window_cover(
    op: &'static str,
    what: &str,
    size: usize,
    window: usize,
) -> Result<(usize, usize), OjasError> {
    if window == 0 {
        return Err(refuse(op, format!("window is 0, cannot cut {what} {size}")));
    }
    let covered = size.checked_next_multiple_of(window).ok_or_else(|| {
        too_large(
            op,
            format!("{what} {size} rounded up to a multiple of {window} overflows"),
        )
    })?;
    Ok((covered / window, covered))
}

/// A padding or cropping step that the backend does not implement, refused
/// under the window op's own name so a caller sees which op needs it. Every
/// other error passes through unchanged.
fn windowed<T>(op: &'static str, step: &str, result: Result<T, OjasError>) -> Result<T, OjasError> {
    result.map_err(|e| match e {
        OjasError::Unsupported { op: inner, detail } => OjasError::Unsupported {
            op,
            detail: format!(
                "{op} on a height or width that is not a multiple of the window needs \
                 {inner} to {step}: {detail}"
            ),
        },
        other => other,
    })
}

/// Splits `x` `[B, H, W, C]` into non-overlapping `window x window` windows:
/// `[B * ceil(H / window) * ceil(W / window), window, window, C]`, windows in
/// row-major grid order within each batch element.
///
/// An `H` or `W` that `window` does not divide is zero-padded at the bottom
/// and the right to the next multiple, as SAM's `window_partition` does with
/// `F.pad(x, (0, 0, 0, pad_w, 0, pad_h))`. When both divide, nothing is
/// padded: a reshape (a view), one [`crate::BackendFloat::permute`] and a reshape, with no
/// [`crate::BackendFloat::fill`], [`crate::BackendFloat::concat`] or [`crate::BackendFloat::slice`] call, so a
/// backend without those ops runs it. Padding adds one `fill` and one
/// `concat` per padded axis (up to two copies besides the permute's); a
/// backend that lacks either refuses with [`OjasError::Unsupported`] naming
/// `window_partition`. The copy count is the permute plus those concats, not
/// torch's. Inverse of [`window_merge`], which crops the padding.
pub fn window_partition<B: Backend + ?Sized>(
    backend: &B,
    x: &Tensor,
    window: usize,
) -> Result<Tensor, OjasError> {
    const OP: &str = WINDOW_PARTITION;
    f32_operand(OP, x)?;
    let [b, h, w, c] = rank4(OP, "input [batch, height, width, channels]", x)?;
    let ((nh, padded_h), (nw, padded_w)) = (
        window_cover(OP, "height", h, window)?,
        window_cover(OP, "width", w, window)?,
    );
    let mut padded = None;
    if padded_h != h {
        let zeros = windowed(
            OP,
            "make the bottom padding",
            backend.fill(&[b, padded_h - h, w, c], DType::F32, 0.0),
        )?;
        padded = Some(windowed(
            OP,
            "pad the bottom",
            backend.concat(&[x, &zeros], 1),
        )?);
    }
    if padded_w != w {
        let zeros = windowed(
            OP,
            "make the right padding",
            backend.fill(&[b, padded_h, padded_w - w, c], DType::F32, 0.0),
        )?;
        let rows = padded.as_ref().unwrap_or(x);
        padded = Some(windowed(
            OP,
            "pad the right",
            backend.concat(&[rows, &zeros], 2),
        )?);
    }
    let grid = padded.as_ref().unwrap_or(x);
    let split = grid.reshape(&[b, nh, window, nw, window, c])?;
    let grouped = backend.permute(&split, &[0, 1, 3, 2, 4, 5])?;
    let count = nh
        .checked_mul(nw)
        .and_then(|n| n.checked_mul(b))
        .ok_or_else(|| too_large(OP, "window count overflows"))?;
    grouped.reshape(&[count, window, window, c])
}

/// Merges `windows` `[B * ceil(H / window) * ceil(W / window), window, window,
/// C]` back into `[B, height, width, C]`. The window grid is derived from
/// `height`, `width` and the windows' size, so a `height` or `width` that
/// `window` does not divide is the padded grid cropped back to its top-left
/// `height x width`, as SAM's `window_unpartition` does with
/// `x[:, :H, :W, :].contiguous()`. Several sizes in `(padded - window,
/// padded]` share one grid, so the caller supplies the true one. When both
/// divide there is no crop: a reshape (a view), one [`crate::BackendFloat::permute`] and a
/// reshape, with no [`crate::BackendFloat::slice`] call. A crop adds one `slice` per
/// cropped axis after the permute; a backend without `slice` refuses with
/// [`OjasError::Unsupported`] naming `window_merge`. A zero `height` or
/// `width` is refused, as every op refuses an empty tensor. Inverse of
/// [`window_partition`]; the cropped region is whatever the windows hold, so
/// the padding is dropped, not checked.
pub fn window_merge<B: Backend + ?Sized>(
    backend: &B,
    windows: &Tensor,
    height: usize,
    width: usize,
) -> Result<Tensor, OjasError> {
    const OP: &str = WINDOW_MERGE;
    f32_operand(OP, windows)?;
    let [count, window, w2, c] = rank4(OP, "windows [windows, window, window, channels]", windows)?;
    if window != w2 {
        return Err(refuse(
            OP,
            format!("windows {window} x {w2} are not square"),
        ));
    }
    if height == 0 || width == 0 {
        return Err(refuse(OP, format!("empty output {height} x {width}")));
    }
    let ((nh, padded_h), (nw, padded_w)) = (
        window_cover(OP, "height", height, window)?,
        window_cover(OP, "width", width, window)?,
    );
    let per_image = nh
        .checked_mul(nw)
        .ok_or_else(|| too_large(OP, "windows per image overflow"))?;
    let b = divides(OP, "window count", count, per_image)?;
    let split = windows.reshape(&[b, nh, nw, window, window, c])?;
    let grouped = backend.permute(&split, &[0, 1, 3, 2, 4, 5])?;
    let grid = grouped.reshape(&[b, padded_h, padded_w, c])?;
    let mut cropped = None;
    if padded_h != height {
        cropped = Some(windowed(
            OP,
            "crop the bottom padding",
            backend.slice(&grid, 1, 0, height),
        )?);
    }
    if padded_w != width {
        let rows = cropped.as_ref().unwrap_or(&grid);
        cropped = Some(windowed(
            OP,
            "crop the right padding",
            backend.slice(rows, 2, 0, width),
        )?);
    }
    Ok(cropped.unwrap_or(grid))
}

/// `torch.nn.functional.pixel_shuffle`: `x` `[N, C * r * r, H, W]` to
/// `[N, C, H * r, W * r]`, channel `c * r * r + i * r + j` landing at row
/// `h * r + i`, column `w * r + j`. A view and one [`crate::BackendFloat::permute`].
pub fn pixel_shuffle<B: Backend + ?Sized>(
    backend: &B,
    x: &Tensor,
    factor: usize,
) -> Result<Tensor, OjasError> {
    const OP: &str = PIXEL_SHUFFLE;
    f32_operand(OP, x)?;
    let [n, ch, h, w] = rank4(OP, "input [N, C, H, W]", x)?;
    let r2 = factor
        .checked_mul(factor)
        .ok_or_else(|| too_large(OP, "factor squared overflows"))?;
    let c = divides(OP, "channels", ch, r2)?;
    let split = x.reshape(&[n, c, factor, factor, h, w])?;
    let moved = backend.permute(&split, &[0, 1, 4, 2, 5, 3])?;
    moved.reshape(&[n, c, h * factor, w * factor])
}

/// `torch.nn.functional.pixel_unshuffle`, the inverse of [`pixel_shuffle`]:
/// `x` `[N, C, H * r, W * r]` to `[N, C * r * r, H, W]`.
pub fn pixel_unshuffle<B: Backend + ?Sized>(
    backend: &B,
    x: &Tensor,
    factor: usize,
) -> Result<Tensor, OjasError> {
    const OP: &str = PIXEL_UNSHUFFLE;
    f32_operand(OP, x)?;
    let [n, c, hr, wr] = rank4(OP, "input [N, C, H, W]", x)?;
    let (h, w) = (
        divides(OP, "height", hr, factor)?,
        divides(OP, "width", wr, factor)?,
    );
    let split = x.reshape(&[n, c, h, factor, w, factor])?;
    let moved = backend.permute(&split, &[0, 1, 3, 5, 2, 4])?;
    moved.reshape(&[n, c * factor * factor, h, w])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(dtype: DType, shape: &[usize]) -> Tensor {
        Tensor::zeros(shape, dtype, &Budget::new(1 << 24)).unwrap()
    }

    fn f(shape: &[usize]) -> Tensor {
        tensor(DType::F32, shape)
    }

    #[track_caller]
    fn shape_err<T: std::fmt::Debug>(r: Result<T, OjasError>, needle: &str) {
        match r {
            Err(OjasError::Shape { op, detail }) => {
                assert_eq!(op, "interpolate_bilinear_backward", "{detail}");
                assert!(detail.contains(needle), "{detail:?} lacks {needle:?}");
            }
            other => panic!("expected Shape containing {needle:?}, got {other:?}"),
        }
    }

    #[test]
    fn bilinear_backward_dims_are_the_forwards_for_the_gradients_extents() {
        let input = f(&[2, 3, 5, 7]);
        let grad = f(&[2, 3, 9, 13]);
        let d = interpolate_bilinear_backward_dims(&input, &grad).unwrap();
        assert_eq!(
            d,
            interpolate_bilinear_forward_dims(&input, [9, 13]).unwrap()
        );
        assert_eq!(d.out_shape(), [2, 3, 9, 13]);
        assert_eq!((d.height, d.width), (5, 7));
        // Shrinking and a 1 x N edge are legal shapes too.
        let d = interpolate_bilinear_backward_dims(&f(&[1, 2, 1, 6]), &f(&[1, 2, 1, 3])).unwrap();
        assert_eq!((d.height, d.width, d.out_height, d.out_width), (1, 6, 1, 3));
    }

    #[test]
    fn bilinear_backward_dims_refuse_under_the_backwards_name() {
        let input = f(&[2, 3, 5, 7]);
        let grad = f(&[2, 3, 9, 13]);
        // The gradient must share the input's batch and channels.
        shape_err(
            interpolate_bilinear_backward_dims(&input, &f(&[1, 3, 9, 13])),
            "does not match",
        );
        shape_err(
            interpolate_bilinear_backward_dims(&input, &f(&[2, 4, 9, 13])),
            "does not match",
        );
        // Ranks.
        shape_err(
            interpolate_bilinear_backward_dims(&input, &f(&[3, 9, 13])),
            "rank",
        );
        shape_err(
            interpolate_bilinear_backward_dims(&f(&[3, 5, 7]), &grad),
            "rank",
        );
        // Dtype precedes shape, in argument order, and a zero extent is empty.
        for (a, b) in [
            (tensor(DType::U32, &[2, 3, 5, 7]), grad.clone()),
            (input.clone(), tensor(DType::U32, &[2, 3, 9, 13])),
        ] {
            assert!(matches!(
                interpolate_bilinear_backward_dims(&a, &b),
                Err(OjasError::Dtype {
                    op: "interpolate_bilinear_backward",
                    expected: DType::F32,
                    got: DType::U32
                })
            ));
        }
        shape_err(
            interpolate_bilinear_backward_dims(&input, &f(&[2, 3, 0, 13])),
            "empty tensor",
        );
        shape_err(
            interpolate_bilinear_backward_dims(&f(&[2, 3, 0, 7]), &grad),
            "empty tensor",
        );
        // The forward keeps its own name.
        assert!(matches!(
            interpolate_bilinear_forward_dims(&f(&[3, 5, 7]), [2, 2]),
            Err(OjasError::Shape {
                op: "interpolate_bilinear_forward",
                ..
            })
        ));
    }
}
