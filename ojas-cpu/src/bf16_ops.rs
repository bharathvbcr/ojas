//! Native `DType::Bf16` and `DType::F16` pointwise, residual, RoPE, and
//! data-movement ops on CPU.
//!
//! Arithmetic ops widen each half-precision element to `f32` in registers
//! (`bf16_to_f32` / `f16_to_f32`), evaluate the exact `f32` formula, check
//! finiteness (including half-precision rounding overflow), and round outputs
//! to 2-byte `DType::Bf16` or `DType::F16` into a `Scratch<u16>`. Data-movement
//! ops (`permute`, `concat`, `slice`, `slice_backward`, `residual_add_backward`)
//! copy `u16` elements directly after validating layout and finiteness.

use ojas_core::shapes::{ConcatDims, PartialRopeDims, RmsDims, RopeDims, SliceDims};
use ojas_core::spatial::InterleavedRopeDims;
use ojas_core::{
    bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, gelu_erf_backward_exact, gelu_erf_exact,
    gelu_tanh_backward_exact, gelu_tanh_exact, AffineGrad, Budget, DType, GatedRmsGrad, OjasError,
    RopeLayout, Scratch, Tensor,
};

use crate::encoder_ops::{layer_norm_backward, layer_norm_forward};
use crate::hybrid::{gated_rms_backward, gated_rms_forward};
use crate::norm::{rms_backward, rms_forward};
use crate::pointwise::sigmoid;
use crate::pool::Exec;
use crate::validate::{check_halfs, f32_operands, fill_outs, half_operands, nonfinite, product};

const BF16_EXP_MASK: u16 = 0x7f80;
const F16_EXP_MASK: u16 = 0x7c00;

#[inline]
fn half_to_f32(dtype: DType, bits: u16) -> f32 {
    match dtype {
        DType::Bf16 => bf16_to_f32(bits),
        DType::F16 => f16_to_f32(bits),
        _ => unreachable!("half_to_f32 called for non-half dtype"),
    }
}

#[inline]
fn round_checked(op: &'static str, dtype: DType, v: f32) -> Result<u16, OjasError> {
    if !v.is_finite() {
        return Err(nonfinite(op));
    }
    let (b, mask) = match dtype {
        DType::Bf16 => (f32_to_bf16(v), BF16_EXP_MASK),
        DType::F16 => (f32_to_f16(v), F16_EXP_MASK),
        _ => unreachable!("round_checked called for non-half dtype"),
    };
    if b & mask == mask {
        return Err(nonfinite(op));
    }
    Ok(b)
}

fn unary_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    input: &Tensor,
    f: impl Fn(f32) -> f32,
) -> Result<Tensor, OjasError> {
    let dtype = input.dtype();
    let [x] = half_operands(op, exec, dtype, [input])?;
    let mut out = Scratch::<u16>::try_alloc(x.len(), budget)?;
    for (dst, &bits) in out.as_mut_slice().iter_mut().zip(x) {
        *dst = round_checked(op, dtype, f(half_to_f32(dtype, bits)))?;
    }
    Tensor::from_half_scratch(out, dtype, input.shape())
}

fn binary_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    a: &Tensor,
    b: &Tensor,
    f: impl Fn(f32, f32) -> f32,
) -> Result<Tensor, OjasError> {
    let dtype = a.dtype();
    let [av, bv] = half_operands(op, exec, dtype, [a, b])?;
    let mut out = Scratch::<u16>::try_alloc(av.len(), budget)?;
    for (dst, (&ab, &bb)) in out.as_mut_slice().iter_mut().zip(av.iter().zip(bv)) {
        *dst = round_checked(op, dtype, f(half_to_f32(dtype, ab), half_to_f32(dtype, bb)))?;
    }
    Tensor::from_half_scratch(out, dtype, a.shape())
}

pub(crate) fn silu_forward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    input: &Tensor,
) -> Result<Tensor, OjasError> {
    unary_bf16(op, budget, exec, input, |v| v * sigmoid(v))
}

pub(crate) fn silu_backward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    input: &Tensor,
    grad_output: &Tensor,
) -> Result<Tensor, OjasError> {
    binary_bf16(op, budget, exec, input, grad_output, |v, g| {
        let s = sigmoid(v);
        g * (s * (1.0 + v * (1.0 - s)))
    })
}

pub(crate) fn swiglu_forward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    gate: &Tensor,
    up: &Tensor,
) -> Result<Tensor, OjasError> {
    binary_bf16(op, budget, exec, gate, up, |g, u| (g * sigmoid(g)) * u)
}

pub(crate) fn swiglu_backward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    gate: &Tensor,
    up: &Tensor,
    grad_output: &Tensor,
) -> Result<(Tensor, Tensor), OjasError> {
    let dtype = gate.dtype();
    let [gv, uv, dv] = half_operands(op, exec, dtype, [gate, up, grad_output])?;
    let mut dg = Scratch::<u16>::try_alloc(gv.len(), budget)?;
    let mut du = Scratch::<u16>::try_alloc(uv.len(), budget)?;
    for ((og, ou), ((&gb, &ub), &db)) in dg
        .as_mut_slice()
        .iter_mut()
        .zip(du.as_mut_slice().iter_mut())
        .zip(gv.iter().zip(uv).zip(dv))
    {
        let g = half_to_f32(dtype, gb);
        let u = half_to_f32(dtype, ub);
        let dy = half_to_f32(dtype, db);
        let s = sigmoid(g);
        let silu_g = g * s;
        let silu_grad = s * (1.0 + g * (1.0 - s));
        *og = round_checked(op, dtype, (dy * u) * silu_grad)?;
        *ou = round_checked(op, dtype, dy * silu_g)?;
    }
    Ok((
        Tensor::from_half_scratch(dg, dtype, gate.shape())?,
        Tensor::from_half_scratch(du, dtype, up.shape())?,
    ))
}

pub(crate) fn gelu_erf_forward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    input: &Tensor,
) -> Result<Tensor, OjasError> {
    unary_bf16(op, budget, exec, input, gelu_erf_exact)
}

pub(crate) fn gelu_erf_backward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    input: &Tensor,
    grad_output: &Tensor,
) -> Result<Tensor, OjasError> {
    binary_bf16(
        op,
        budget,
        exec,
        input,
        grad_output,
        gelu_erf_backward_exact,
    )
}

pub(crate) fn gelu_tanh_forward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    input: &Tensor,
) -> Result<Tensor, OjasError> {
    unary_bf16(op, budget, exec, input, gelu_tanh_exact)
}

pub(crate) fn gelu_tanh_backward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    input: &Tensor,
    grad_output: &Tensor,
) -> Result<Tensor, OjasError> {
    binary_bf16(
        op,
        budget,
        exec,
        input,
        grad_output,
        gelu_tanh_backward_exact,
    )
}

pub(crate) fn relu_forward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    input: &Tensor,
) -> Result<Tensor, OjasError> {
    unary_bf16(op, budget, exec, input, |v| if v < 0.0 { 0.0 } else { v })
}

pub(crate) fn relu_backward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    input: &Tensor,
    grad_output: &Tensor,
) -> Result<Tensor, OjasError> {
    binary_bf16(op, budget, exec, input, grad_output, |v, g| {
        if v > 0.0 {
            g
        } else {
            0.0
        }
    })
}

pub(crate) fn mul_forward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    a: &Tensor,
    b: &Tensor,
) -> Result<Tensor, OjasError> {
    binary_bf16(op, budget, exec, a, b, |x, y| x * y)
}

pub(crate) fn mul_backward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    a: &Tensor,
    b: &Tensor,
    grad_output: &Tensor,
) -> Result<(Tensor, Tensor), OjasError> {
    let dtype = a.dtype();
    let [av, bv, gv] = half_operands(op, exec, dtype, [a, b, grad_output])?;
    let mut ga = Scratch::<u16>::try_alloc(av.len(), budget)?;
    let mut gb = Scratch::<u16>::try_alloc(bv.len(), budget)?;
    for ((da, db), ((&ab, &bb), &g)) in ga
        .as_mut_slice()
        .iter_mut()
        .zip(gb.as_mut_slice().iter_mut())
        .zip(av.iter().zip(bv).zip(gv))
    {
        let af = half_to_f32(dtype, ab);
        let bf = half_to_f32(dtype, bb);
        let gf = half_to_f32(dtype, g);
        *da = round_checked(op, dtype, gf * bf)?;
        *db = round_checked(op, dtype, gf * af)?;
    }
    Ok((
        Tensor::from_half_scratch(ga, dtype, a.shape())?,
        Tensor::from_half_scratch(gb, dtype, b.shape())?,
    ))
}

pub(crate) fn add_forward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    x: &Tensor,
    y: &Tensor,
) -> Result<Tensor, OjasError> {
    binary_bf16(op, budget, exec, x, y, |a, b| a + b)
}

pub(crate) fn add_backward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    x: &Tensor,
    y: &Tensor,
    grad_output: &Tensor,
) -> Result<(Tensor, Tensor), OjasError> {
    let dtype = x.dtype();
    let [_, _, gv] = half_operands(op, exec, dtype, [x, y, grad_output])?;
    let mut gx = Scratch::<u16>::try_alloc(gv.len(), budget)?;
    let mut gy = Scratch::<u16>::try_alloc(gv.len(), budget)?;
    gx.as_mut_slice().copy_from_slice(gv);
    gy.as_mut_slice().copy_from_slice(gv);
    Ok((
        Tensor::from_half_scratch(gx, dtype, x.shape())?,
        Tensor::from_half_scratch(gy, dtype, y.shape())?,
    ))
}

pub(crate) fn rope_half_split_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    (x, cos, sin): (&Tensor, &Tensor, &Tensor),
    dims: RopeDims,
    inverse: bool,
) -> Result<Tensor, OjasError> {
    let dtype = x.dtype();
    let [xv] = half_operands(op, exec, dtype, [x])?;
    let [cv, sv] = f32_operands(op, exec, [cos, sin])?;
    let RopeDims { rows, dim, layout } = dims;
    let half = dim / 2;
    let n = product(op, &[rows, dim])?;
    let mut out = Scratch::<u16>::try_alloc(n, budget)?;
    let dst = out.as_mut_slice();
    for row in 0..rows {
        let cs_row = match layout {
            RopeLayout::Same => row,
            RopeLayout::TimeDim { time, heads } => (row / heads) % time,
            RopeLayout::BatchTimeDim { heads, .. } => row / heads,
        };
        let src = &xv[row * dim..(row + 1) * dim];
        let c = &cv[cs_row * dim..(cs_row + 1) * dim];
        let s = &sv[cs_row * dim..(cs_row + 1) * dim];
        let out_row = &mut dst[row * dim..(row + 1) * dim];
        for i in 0..half {
            let a = half_to_f32(dtype, src[i]);
            let b = half_to_f32(dtype, src[i + half]);
            let (lo, hi) = if inverse {
                (a * c[i] + b * s[i + half], (-a) * s[i] + b * c[i + half])
            } else {
                (a * c[i] + (-b) * s[i], b * c[i + half] + a * s[i + half])
            };
            out_row[i] = round_checked(op, dtype, lo)?;
            out_row[i + half] = round_checked(op, dtype, hi)?;
        }
    }
    Tensor::from_half_scratch(out, dtype, x.shape())
}

pub(crate) fn rope_partial_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    (x, cos, sin): (&Tensor, &Tensor, &Tensor),
    dims: PartialRopeDims,
    inverse: bool,
) -> Result<Tensor, OjasError> {
    let dtype = x.dtype();
    let [xv] = half_operands(op, exec, dtype, [x])?;
    let [cv, sv] = f32_operands(op, exec, [cos, sin])?;
    let PartialRopeDims {
        rows,
        time,
        heads,
        dim,
        rotary,
    } = dims;
    let half = rotary / 2;
    let n = product(op, &[rows, dim])?;
    let mut out = Scratch::<u16>::try_alloc(n, budget)?;
    let dst = out.as_mut_slice();
    for row in 0..rows {
        let t = (row / heads) % time;
        let src = &xv[row * dim..(row + 1) * dim];
        let c = &cv[t * rotary..(t + 1) * rotary];
        let s = &sv[t * rotary..(t + 1) * rotary];
        let out_row = &mut dst[row * dim..(row + 1) * dim];
        for i in 0..half {
            let a = half_to_f32(dtype, src[i]);
            let b = half_to_f32(dtype, src[i + half]);
            let (lo, hi) = if inverse {
                (a * c[i] + b * s[i + half], (-a) * s[i] + b * c[i + half])
            } else {
                (a * c[i] + (-b) * s[i], b * c[i + half] + a * s[i + half])
            };
            out_row[i] = round_checked(op, dtype, lo)?;
            out_row[i + half] = round_checked(op, dtype, hi)?;
        }
        if rotary < dim {
            out_row[rotary..dim].copy_from_slice(&src[rotary..dim]);
        }
    }
    Tensor::from_half_scratch(out, dtype, x.shape())
}

pub(crate) fn rope_interleaved_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    (x, cos, sin): (&Tensor, &Tensor, &Tensor),
    dims: InterleavedRopeDims,
    inverse: bool,
) -> Result<Tensor, OjasError> {
    let dtype = x.dtype();
    let [xv] = half_operands(op, exec, dtype, [x])?;
    let [cv, sv] = f32_operands(op, exec, [cos, sin])?;
    let InterleavedRopeDims {
        rows,
        time,
        heads,
        dim,
    } = dims;
    let half = dim / 2;
    let sign = if inverse { -1.0f32 } else { 1.0 };
    let n = product(op, &[rows, dim])?;
    let mut out = Scratch::<u16>::try_alloc(n, budget)?;
    let dst = out.as_mut_slice();
    for row in 0..rows {
        let t = (row / heads) % time;
        let src = &xv[row * dim..(row + 1) * dim];
        let c = &cv[t * half..(t + 1) * half];
        let s = &sv[t * half..(t + 1) * half];
        let out_row = &mut dst[row * dim..(row + 1) * dim];
        for i in 0..half {
            let x0 = half_to_f32(dtype, src[2 * i]);
            let x1 = half_to_f32(dtype, src[2 * i + 1]);
            let sn = sign * s[i];
            let y0 = x0 * c[i] - x1 * sn;
            let y1 = x0 * sn + x1 * c[i];
            out_row[2 * i] = round_checked(op, dtype, y0)?;
            out_row[2 * i + 1] = round_checked(op, dtype, y1)?;
        }
    }
    Tensor::from_half_scratch(out, dtype, x.shape())
}

pub(crate) fn permute_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    input: &Tensor,
    dims: &[usize],
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    let dtype = input.dtype();
    let [src] = half_operands(op, exec, dtype, [input])?;
    let rank = input.shape().len();
    let mut in_strides = vec![1usize; rank];
    for a in (0..rank.saturating_sub(1)).rev() {
        in_strides[a] = in_strides[a + 1] * input.shape()[a + 1];
    }
    let perm_strides: Vec<usize> = dims.iter().map(|&d| in_strides[d]).collect();
    let mut out = Scratch::<u16>::try_alloc(src.len(), budget)?;
    let dst = out.as_mut_slice();
    for (i, slot) in dst.iter_mut().enumerate() {
        let mut rem = i;
        let mut src_idx = 0usize;
        for a in (0..rank).rev() {
            let extent = out_shape[a];
            let coord = rem % extent;
            rem /= extent;
            src_idx += coord * perm_strides[a];
        }
        *slot = src[src_idx];
    }
    Tensor::from_half_scratch(out, dtype, out_shape)
}

pub(crate) fn concat_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    inputs: &[&Tensor],
    dims: ConcatDims,
) -> Result<Tensor, OjasError> {
    let dtype = inputs[0].dtype();
    let srcs = check_halfs(op, exec, dtype, inputs)?;
    let total_elems = product(op, &dims.out_shape)?;
    let mut out = Scratch::<u16>::try_alloc(total_elems, budget)?;
    let dst = out.as_mut_slice();
    let total_axis: usize = dims.axis_lens.iter().sum();
    let dst_row_stride = total_axis * dims.inner;
    let mut axis_off = 0usize;
    for (src, &axis_len) in srcs.iter().zip(&dims.axis_lens) {
        let chunk = axis_len * dims.inner;
        let col_off = axis_off * dims.inner;
        for o in 0..dims.outer {
            let s_start = o * chunk;
            let d_start = o * dst_row_stride + col_off;
            dst[d_start..d_start + chunk].copy_from_slice(&src[s_start..s_start + chunk]);
        }
        axis_off += axis_len;
    }
    Tensor::from_half_scratch(out, dtype, &dims.out_shape)
}

pub(crate) fn slice_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    input: &Tensor,
    dims: SliceDims,
) -> Result<Tensor, OjasError> {
    let dtype = input.dtype();
    let [src] = half_operands(op, exec, dtype, [input])?;
    let total_elems = product(op, &dims.out_shape)?;
    let mut out = Scratch::<u16>::try_alloc(total_elems, budget)?;
    let dst = out.as_mut_slice();
    let src_row_stride = dims.axis_len * dims.inner;
    let dst_row_stride = dims.len * dims.inner;
    let col_off = dims.start * dims.inner;
    for o in 0..dims.outer {
        let s_start = o * src_row_stride + col_off;
        let d_start = o * dst_row_stride;
        dst[d_start..d_start + dst_row_stride]
            .copy_from_slice(&src[s_start..s_start + dst_row_stride]);
    }
    Tensor::from_half_scratch(out, dtype, &dims.out_shape)
}

pub(crate) fn slice_backward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    grad_output: &Tensor,
    dims: SliceDims,
) -> Result<Tensor, OjasError> {
    let dtype = grad_output.dtype();
    let [src] = half_operands(op, exec, dtype, [grad_output])?;
    let total_elems = product(op, &dims.out_shape)?;
    let mut out = Scratch::<u16>::try_alloc(total_elems, budget)?;
    let dst = out.as_mut_slice();
    let dst_row_stride = dims.axis_len * dims.inner;
    let src_row_stride = dims.len * dims.inner;
    let col_off = dims.start * dims.inner;
    for o in 0..dims.outer {
        let s_start = o * src_row_stride;
        let d_start = o * dst_row_stride + col_off;
        dst[d_start..d_start + src_row_stride]
            .copy_from_slice(&src[s_start..s_start + src_row_stride]);
    }
    Tensor::from_half_scratch(out, dtype, &dims.out_shape)
}

fn widen_bf16_slice(budget: &Budget, bits: &[u16]) -> Result<Scratch<f32>, OjasError> {
    let mut out = Scratch::<f32>::try_alloc(bits.len(), budget)?;
    for (dst, &b) in out.as_mut_slice().iter_mut().zip(bits) {
        *dst = bf16_to_f32(b);
    }
    Ok(out)
}

fn narrow_f32_tensor(
    op: &'static str,
    budget: &Budget,
    tensor: &Tensor,
) -> Result<Tensor, OjasError> {
    let vals = tensor.f32_slice()?;
    let mut out = Scratch::<u16>::try_alloc(vals.len(), budget)?;
    for (dst, &v) in out.as_mut_slice().iter_mut().zip(vals) {
        *dst = round_checked(op, DType::Bf16, v)?;
    }
    Tensor::from_half_scratch(out, DType::Bf16, tensor.shape())
}

pub(crate) fn rms_norm_forward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    dims: RmsDims,
    input: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> Result<Tensor, OjasError> {
    let [x, w] = half_operands(op, exec, DType::Bf16, [input, weight])?;
    let xw = widen_bf16_slice(budget, x)?;
    let ww = widen_bf16_slice(budget, w)?;
    let y = rms_forward(
        op,
        budget,
        exec,
        xw.as_slice(),
        ww.as_slice(),
        dims,
        eps,
        input.shape(),
    )?;
    narrow_f32_tensor(op, budget, &y)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn rms_norm_backward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    dims: RmsDims,
    input: &Tensor,
    weight: &Tensor,
    grad_output: &Tensor,
    eps: f32,
) -> Result<(Tensor, Tensor), OjasError> {
    let [x, w, gy] = half_operands(op, exec, DType::Bf16, [input, weight, grad_output])?;
    let xw = widen_bf16_slice(budget, x)?;
    let ww = widen_bf16_slice(budget, w)?;
    let gyw = widen_bf16_slice(budget, gy)?;
    let shapes = [input.shape(), weight.shape()];
    let [grad_x, grad_w] = fill_outs(op, budget, exec, shapes, |grads| {
        rms_backward(
            op,
            budget,
            exec,
            [xw.as_slice(), ww.as_slice(), gyw.as_slice()],
            dims,
            eps,
            grads,
        )
    })?;
    Ok((
        narrow_f32_tensor(op, budget, &grad_x)?,
        narrow_f32_tensor(op, budget, &grad_w)?,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_rms_norm_forward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    dims: RmsDims,
    input: &Tensor,
    gate: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> Result<Tensor, OjasError> {
    let [x, z, w] = half_operands(op, exec, DType::Bf16, [input, gate, weight])?;
    let xw = widen_bf16_slice(budget, x)?;
    let zw = widen_bf16_slice(budget, z)?;
    let ww = widen_bf16_slice(budget, w)?;
    let y = gated_rms_forward(
        op,
        budget,
        exec,
        dims,
        [xw.as_slice(), zw.as_slice(), ww.as_slice()],
        eps,
        input.shape(),
    )?;
    narrow_f32_tensor(op, budget, &y)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_rms_norm_backward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    dims: RmsDims,
    input: &Tensor,
    gate: &Tensor,
    weight: &Tensor,
    grad_output: &Tensor,
    eps: f32,
) -> Result<GatedRmsGrad, OjasError> {
    let [x, z, w, gy] = half_operands(op, exec, DType::Bf16, [input, gate, weight, grad_output])?;
    let xw = widen_bf16_slice(budget, x)?;
    let zw = widen_bf16_slice(budget, z)?;
    let ww = widen_bf16_slice(budget, w)?;
    let gyw = widen_bf16_slice(budget, gy)?;
    let shapes = [input.shape(), gate.shape(), weight.shape()];
    let (dx, dz, dw) = gated_rms_backward(
        op,
        budget,
        exec,
        dims,
        [xw.as_slice(), zw.as_slice(), ww.as_slice(), gyw.as_slice()],
        eps,
        shapes,
    )?;
    Ok(GatedRmsGrad {
        input: narrow_f32_tensor(op, budget, &dx)?,
        gate: narrow_f32_tensor(op, budget, &dz)?,
        weight: narrow_f32_tensor(op, budget, &dw)?,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn layer_norm_forward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    dims: RmsDims,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f32,
) -> Result<Tensor, OjasError> {
    let [x, w, b] = half_operands(op, exec, DType::Bf16, [input, weight, bias])?;
    let xw = widen_bf16_slice(budget, x)?;
    let ww = widen_bf16_slice(budget, w)?;
    let bw = widen_bf16_slice(budget, b)?;
    let y = layer_norm_forward(
        op,
        budget,
        exec,
        xw.as_slice(),
        ww.as_slice(),
        bw.as_slice(),
        dims,
        eps,
        input.shape(),
    )?;
    narrow_f32_tensor(op, budget, &y)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn layer_norm_backward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    dims: RmsDims,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    grad_output: &Tensor,
    eps: f32,
) -> Result<AffineGrad, OjasError> {
    // `bias` is read for its shape only, but scanned as every operand is.
    let [x, w, _b, gy] = half_operands(op, exec, DType::Bf16, [input, weight, bias, grad_output])?;
    let xw = widen_bf16_slice(budget, x)?;
    let ww = widen_bf16_slice(budget, w)?;
    let gyw = widen_bf16_slice(budget, gy)?;
    let shapes = [input.shape(), weight.shape(), bias.shape()];
    let [dx, dw, db] = fill_outs(op, budget, exec, shapes, |grads| {
        layer_norm_backward(
            op,
            budget,
            exec,
            [xw.as_slice(), ww.as_slice(), gyw.as_slice()],
            dims,
            eps,
            grads,
        )
    })?;
    Ok(AffineGrad {
        input: narrow_f32_tensor(op, budget, &dx)?,
        weight: narrow_f32_tensor(op, budget, &dw)?,
        bias: narrow_f32_tensor(op, budget, &db)?,
    })
}

#[cfg(test)]
mod tests {
    use ojas_core::{
        bf16_to_f32, rope_tables_2d, BackendFloat, BackendModule, Budget, DType, RopeScaling,
        Tensor,
    };

    use crate::CpuBackend;

    fn bf16_tensor(vals: &[f32], shape: &[usize], budget: &Budget) -> Tensor {
        let f32_t = Tensor::from_f32(vals, shape, budget).unwrap();
        let cpu = CpuBackend::new(budget.clone());
        ojas_core::BackendCore::to_bf16(&cpu, &f32_t).unwrap()
    }

    fn bf16_to_f32_vec(t: &Tensor) -> Vec<f32> {
        t.bf16_slice()
            .unwrap()
            .iter()
            .copied()
            .map(bf16_to_f32)
            .collect()
    }

    #[test]
    fn swiglu_f32_and_bf16_match_silu_mul_and_finite_diff() {
        let budget = Budget::new(1 << 22);
        let cpu = CpuBackend::new(budget.clone());
        let gate_vals: Vec<f32> = (-12..12).map(|i| i as f32 * 0.25).collect();
        let up_vals: Vec<f32> = (-12..12).map(|i| (i as f32 * -0.15) + 0.5).collect();
        let dy_vals: Vec<f32> = (-12..12).map(|i| (i as f32 * 0.1) - 0.3).collect();

        let gate = Tensor::from_f32(&gate_vals, &[3, 8], &budget).unwrap();
        let up = Tensor::from_f32(&up_vals, &[3, 8], &budget).unwrap();
        let dy = Tensor::from_f32(&dy_vals, &[3, 8], &budget).unwrap();
        let out = cpu.swiglu_forward(&gate, &up).unwrap();
        let ref_out = cpu
            .mul_forward(&cpu.silu_forward(&gate).unwrap(), &up)
            .unwrap();
        for (a, b) in out
            .to_f32_vec()
            .unwrap()
            .iter()
            .zip(ref_out.to_f32_vec().unwrap().iter())
        {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }

        let (dg, du) = cpu.swiglu_backward(&gate, &up, &dy).unwrap();
        let dg_v = dg.to_f32_vec().unwrap();
        let du_v = du.to_f32_vec().unwrap();
        let eps = 1e-3f32;
        for i in 0..gate_vals.len() {
            let mut gp = gate_vals.clone();
            let mut gm = gate_vals.clone();
            gp[i] += eps;
            gm[i] -= eps;
            let yp = cpu
                .swiglu_forward(&Tensor::from_f32(&gp, &[3, 8], &budget).unwrap(), &up)
                .unwrap()
                .to_f32_vec()
                .unwrap();
            let ym = cpu
                .swiglu_forward(&Tensor::from_f32(&gm, &[3, 8], &budget).unwrap(), &up)
                .unwrap()
                .to_f32_vec()
                .unwrap();
            let num_dg: f32 = yp
                .iter()
                .zip(ym.iter())
                .zip(dy_vals.iter())
                .map(|((a, b), d)| (a - b) * d)
                .sum::<f32>()
                / (2.0 * eps);
            assert!(
                (dg_v[i] - num_dg).abs() < 2e-3,
                "dg[{i}]: got {} vs num {num_dg}",
                dg_v[i]
            );

            let mut up_p = up_vals.clone();
            let mut up_m = up_vals.clone();
            up_p[i] += eps;
            up_m[i] -= eps;
            let yp = cpu
                .swiglu_forward(&gate, &Tensor::from_f32(&up_p, &[3, 8], &budget).unwrap())
                .unwrap()
                .to_f32_vec()
                .unwrap();
            let ym = cpu
                .swiglu_forward(&gate, &Tensor::from_f32(&up_m, &[3, 8], &budget).unwrap())
                .unwrap()
                .to_f32_vec()
                .unwrap();
            let num_du: f32 = yp
                .iter()
                .zip(ym.iter())
                .zip(dy_vals.iter())
                .map(|((a, b), d)| (a - b) * d)
                .sum::<f32>()
                / (2.0 * eps);
            assert!(
                (du_v[i] - num_du).abs() < 2e-3,
                "du[{i}]: got {} vs num {num_du}",
                du_v[i]
            );
        }

        let gate_bf = bf16_tensor(&gate_vals, &[3, 8], &budget);
        let up_bf = bf16_tensor(&up_vals, &[3, 8], &budget);
        let dy_bf = bf16_tensor(&dy_vals, &[3, 8], &budget);
        let out_bf = cpu.swiglu_forward(&gate_bf, &up_bf).unwrap();
        assert_eq!(out_bf.dtype(), DType::Bf16);
        let (dg_bf, du_bf) = cpu.swiglu_backward(&gate_bf, &up_bf, &dy_bf).unwrap();
        assert_eq!(dg_bf.dtype(), DType::Bf16);
        assert_eq!(du_bf.dtype(), DType::Bf16);
        for (a, b) in bf16_to_f32_vec(&out_bf)
            .iter()
            .zip(out.to_f32_vec().unwrap().iter())
        {
            assert!((a - b).abs() <= 0.05 * b.abs() + 0.02, "{a} vs {b}");
        }
        for (a, b) in bf16_to_f32_vec(&dg_bf).iter().zip(dg_v.iter()) {
            assert!((a - b).abs() <= 0.05 * b.abs() + 0.02, "dg {a} vs {b}");
        }
        for (a, b) in bf16_to_f32_vec(&du_bf).iter().zip(du_v.iter()) {
            assert!((a - b).abs() <= 0.05 * b.abs() + 0.02, "du {a} vs {b}");
        }
    }

    #[test]
    fn rope_2d_batched_f32_and_bf16_roundtrip_and_interleaved_bf16() {
        let budget = Budget::new(1 << 22);
        let cpu = CpuBackend::new(budget.clone());
        let (b, t, h, d, rotary) = (2usize, 4usize, 3usize, 8usize, 4usize);
        let pos_ids = Tensor::from_u32(&[0u32, 1, 2, 3, 10, 11, 20, 21], &[b, t], &budget).unwrap();

        let (cos_full, sin_full) = rope_tables_2d(
            &pos_ids,
            d,
            10000.0,
            RopeScaling::Linear { factor: 2.0 },
            &budget,
        )
        .unwrap();
        assert_eq!(cos_full.shape(), &[b, t, d]);
        let pos_1d: Vec<u32> = (0..t as u32).collect();
        let (cos_part, sin_part) = ojas_core::rope_tables_1d(
            &pos_1d,
            rotary,
            10000.0,
            RopeScaling::Yarn {
                factor: 2.0,
                original_max_position_embeddings: 64,
                beta_fast: 32.0,
                beta_slow: 1.0,
                attention_factor: None,
            },
            &budget,
        )
        .unwrap();
        assert_eq!(cos_part.shape(), &[t, rotary]);

        let x_vals: Vec<f32> = (0..b * t * h * d)
            .map(|i| ((i as f32 * 0.37).sin()) * 1.5)
            .collect();
        let x_f32 = Tensor::from_f32(&x_vals, &[b, t, h, d], &budget).unwrap();
        let x_bf = bf16_tensor(&x_vals, &[b, t, h, d], &budget);

        let y_hs = cpu
            .rope_half_split_forward(&x_f32, &cos_full, &sin_full)
            .unwrap();
        let x_rec = cpu
            .rope_half_split_backward(&y_hs, &cos_full, &sin_full)
            .unwrap();
        for (a, b) in x_rec.to_f32_vec().unwrap().iter().zip(x_vals.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        let y_hs_bf = cpu
            .rope_half_split_forward(&x_bf, &cos_full, &sin_full)
            .unwrap();
        assert_eq!(y_hs_bf.dtype(), DType::Bf16);
        let x_rec_bf = cpu
            .rope_half_split_backward(&y_hs_bf, &cos_full, &sin_full)
            .unwrap();
        assert_eq!(x_rec_bf.dtype(), DType::Bf16);

        let y_p = cpu
            .rope_partial_forward(&x_f32, &cos_part, &sin_part)
            .unwrap();
        let y_p_bf = cpu
            .rope_partial_forward(&x_bf, &cos_part, &sin_part)
            .unwrap();
        assert_eq!(y_p_bf.dtype(), DType::Bf16);
        for (a, b) in bf16_to_f32_vec(&y_p_bf)
            .iter()
            .zip(y_p.to_f32_vec().unwrap().iter())
        {
            assert!((a - b).abs() <= 0.04 * b.abs() + 0.02, "{a} vs {b}");
        }

        let half = d / 2;
        let cos_i = Tensor::from_f32(&vec![0.8f32; t * half], &[t, half], &budget).unwrap();
        let sin_i = Tensor::from_f32(&vec![0.6f32; t * half], &[t, half], &budget).unwrap();
        let y_int_bf = cpu.rope_interleaved_forward(&x_bf, &cos_i, &sin_i).unwrap();
        assert_eq!(y_int_bf.dtype(), DType::Bf16);
        let dx_int_bf = cpu
            .rope_interleaved_backward(&y_int_bf, &cos_i, &sin_i)
            .unwrap();
        assert_eq!(dx_int_bf.dtype(), DType::Bf16);
    }

    #[test]
    fn bf16_norms_match_f32_reference_after_rounding() {
        let budget = Budget::new(16 << 20);
        let cpu = CpuBackend::new(budget.clone());
        let rows = 3;
        let dim = 8;
        let x_vals: Vec<f32> = (0..rows * dim)
            .map(|i| ((i as f32 * 0.41).sin()) * 1.3 - 0.1)
            .collect();
        let g_vals: Vec<f32> = (0..rows * dim)
            .map(|i| ((i as f32 * 0.29).cos()) * 0.9)
            .collect();
        let dy_vals: Vec<f32> = (0..rows * dim)
            .map(|i| ((i as f32 * 0.53).sin()) * 0.7)
            .collect();
        let w_vals: Vec<f32> = (0..dim).map(|i| 0.8 + 0.05 * i as f32).collect();
        let b_vals: Vec<f32> = (0..dim).map(|i| -0.2 + 0.04 * i as f32).collect();

        let x_bf = bf16_tensor(&x_vals, &[rows, dim], &budget);
        let g_bf = bf16_tensor(&g_vals, &[rows, dim], &budget);
        let dy_bf = bf16_tensor(&dy_vals, &[rows, dim], &budget);
        let w_bf = bf16_tensor(&w_vals, &[dim], &budget);
        let b_bf = bf16_tensor(&b_vals, &[dim], &budget);

        let x_f = Tensor::from_f32(&bf16_to_f32_vec(&x_bf), &[rows, dim], &budget).unwrap();
        let g_f = Tensor::from_f32(&bf16_to_f32_vec(&g_bf), &[rows, dim], &budget).unwrap();
        let dy_f = Tensor::from_f32(&bf16_to_f32_vec(&dy_bf), &[rows, dim], &budget).unwrap();
        let w_f = Tensor::from_f32(&bf16_to_f32_vec(&w_bf), &[dim], &budget).unwrap();
        let b_f = Tensor::from_f32(&bf16_to_f32_vec(&b_bf), &[dim], &budget).unwrap();

        let assert_exact_bf16 = |got: &Tensor, ref_f32: &Tensor| {
            assert_eq!(got.dtype(), DType::Bf16);
            let want = ojas_core::BackendCore::to_bf16(&cpu, ref_f32).unwrap();
            assert_eq!(got.bf16_slice().unwrap(), want.bf16_slice().unwrap());
        };

        // RMSNorm
        let y_bf = cpu.rms_norm_forward(&x_bf, &w_bf, 1e-5).unwrap();
        let y_f = cpu.rms_norm_forward(&x_f, &w_f, 1e-5).unwrap();
        assert_exact_bf16(&y_bf, &y_f);
        let (dx_bf, dw_bf) = cpu.rms_norm_backward(&x_bf, &w_bf, &dy_bf, 1e-5).unwrap();
        let (dx_f, dw_f) = cpu.rms_norm_backward(&x_f, &w_f, &dy_f, 1e-5).unwrap();
        assert_exact_bf16(&dx_bf, &dx_f);
        assert_exact_bf16(&dw_bf, &dw_f);

        // RMS QKV Norm (weightless + weighted)
        let (qn_bf, kn_bf, vn_bf) = cpu
            .rms_qkv_norm_forward(&x_bf, &g_bf, &dy_bf, None, Some(&w_bf), 1e-5)
            .unwrap();
        let (qn_f, kn_f, vn_f) = cpu
            .rms_qkv_norm_forward(&x_f, &g_f, &dy_f, None, Some(&w_f), 1e-5)
            .unwrap();
        assert_exact_bf16(&qn_bf, &qn_f);
        assert_exact_bf16(&kn_bf, &kn_f);
        assert_exact_bf16(&vn_bf, &vn_f);

        // Gated RMSNorm
        let gy_bf = cpu
            .gated_rms_norm_forward(&x_bf, &g_bf, &w_bf, 1e-5)
            .unwrap();
        let gy_f = cpu.gated_rms_norm_forward(&x_f, &g_f, &w_f, 1e-5).unwrap();
        assert_exact_bf16(&gy_bf, &gy_f);
        let gg_bf = cpu
            .gated_rms_norm_backward(&x_bf, &g_bf, &w_bf, &dy_bf, 1e-5)
            .unwrap();
        let gg_f = cpu
            .gated_rms_norm_backward(&x_f, &g_f, &w_f, &dy_f, 1e-5)
            .unwrap();
        assert_exact_bf16(&gg_bf.input, &gg_f.input);
        assert_exact_bf16(&gg_bf.gate, &gg_f.gate);
        assert_exact_bf16(&gg_bf.weight, &gg_f.weight);

        // LayerNorm
        let ln_bf = cpu.layer_norm_forward(&x_bf, &w_bf, &b_bf, 1e-5).unwrap();
        let ln_f = cpu.layer_norm_forward(&x_f, &w_f, &b_f, 1e-5).unwrap();
        assert_exact_bf16(&ln_bf, &ln_f);
        let lng_bf = cpu
            .layer_norm_backward(&x_bf, &w_bf, &b_bf, &dy_bf, 1e-5)
            .unwrap();
        let lng_f = cpu
            .layer_norm_backward(&x_f, &w_f, &b_f, &dy_f, 1e-5)
            .unwrap();
        assert_exact_bf16(&lng_bf.input, &lng_f.input);
        assert_exact_bf16(&lng_bf.weight, &lng_f.weight);
        assert_exact_bf16(&lng_bf.bias, &lng_f.bias);
    }

    #[test]
    fn bf16_norms_match_f32_and_exact_equals_fast() {
        let budget = Budget::new(1 << 22);
        let fast = CpuBackend::new(budget.clone());
        let exact = CpuBackend::new(budget.clone()).with_numerics(ojas_core::Numerics::Exact);

        let (rows, dim) = (5usize, 13usize);
        let x_vals: Vec<f32> = (0..rows * dim)
            .map(|i| ((i as f32 * 0.31).sin()) * 1.2 + 0.1)
            .collect();
        let z_vals: Vec<f32> = (0..rows * dim)
            .map(|i| ((i as f32 * 0.23).cos()) * 1.1)
            .collect();
        let gy_vals: Vec<f32> = (0..rows * dim)
            .map(|i| ((i as f32 * 0.19).sin()) * 0.7)
            .collect();
        let w_vals: Vec<f32> = (0..dim).map(|i| 0.8 + 0.05 * i as f32).collect();
        let b_vals: Vec<f32> = (0..dim).map(|i| -0.2 + 0.03 * i as f32).collect();

        let x_bf = bf16_tensor(&x_vals, &[rows, dim], &budget);
        let z_bf = bf16_tensor(&z_vals, &[rows, dim], &budget);
        let gy_bf = bf16_tensor(&gy_vals, &[rows, dim], &budget);
        let w_bf = bf16_tensor(&w_vals, &[dim], &budget);
        let b_bf = bf16_tensor(&b_vals, &[dim], &budget);

        let x_f = Tensor::from_f32(&bf16_to_f32_vec(&x_bf), &[rows, dim], &budget).unwrap();
        let z_f = Tensor::from_f32(&bf16_to_f32_vec(&z_bf), &[rows, dim], &budget).unwrap();
        let gy_f = Tensor::from_f32(&bf16_to_f32_vec(&gy_bf), &[rows, dim], &budget).unwrap();
        let w_f = Tensor::from_f32(&bf16_to_f32_vec(&w_bf), &[dim], &budget).unwrap();
        let b_f = Tensor::from_f32(&bf16_to_f32_vec(&b_bf), &[dim], &budget).unwrap();

        let eps = 1e-5;

        // RMSNorm forward & backward
        let y_rms = fast.rms_norm_forward(&x_bf, &w_bf, eps).unwrap();
        let y_rms_ex = exact.rms_norm_forward(&x_bf, &w_bf, eps).unwrap();
        assert_eq!(y_rms.dtype(), DType::Bf16);
        assert_eq!(y_rms.bf16_slice().unwrap(), y_rms_ex.bf16_slice().unwrap());
        let y_rms_ref = exact.rms_norm_forward(&x_f, &w_f, eps).unwrap();
        for (a, b) in bf16_to_f32_vec(&y_rms)
            .iter()
            .zip(y_rms_ref.to_f32_vec().unwrap().iter())
        {
            assert!((a - b).abs() <= 0.02 * b.abs() + 0.01, "rms fwd {a} vs {b}");
        }
        let (dx_rms, dw_rms) = fast.rms_norm_backward(&x_bf, &w_bf, &gy_bf, eps).unwrap();
        let (dx_rms_ex, dw_rms_ex) = exact.rms_norm_backward(&x_bf, &w_bf, &gy_bf, eps).unwrap();
        assert_eq!(dx_rms.dtype(), DType::Bf16);
        assert_eq!(dw_rms.dtype(), DType::Bf16);
        assert_eq!(
            dx_rms.bf16_slice().unwrap(),
            dx_rms_ex.bf16_slice().unwrap()
        );
        assert_eq!(
            dw_rms.bf16_slice().unwrap(),
            dw_rms_ex.bf16_slice().unwrap()
        );
        let (dx_rms_ref, dw_rms_ref) = exact.rms_norm_backward(&x_f, &w_f, &gy_f, eps).unwrap();
        for (a, b) in bf16_to_f32_vec(&dx_rms)
            .iter()
            .zip(dx_rms_ref.to_f32_vec().unwrap().iter())
        {
            assert!(
                (a - b).abs() <= 0.03 * b.abs() + 0.02,
                "rms bwd dx {a} vs {b}"
            );
        }
        for (a, b) in bf16_to_f32_vec(&dw_rms)
            .iter()
            .zip(dw_rms_ref.to_f32_vec().unwrap().iter())
        {
            assert!(
                (a - b).abs() <= 0.03 * b.abs() + 0.02,
                "rms bwd dw {a} vs {b}"
            );
        }

        // rms_qkv_norm_forward with weightless BF16
        let (qn, kn, vn) = fast
            .rms_qkv_norm_forward(&x_bf, &z_bf, &gy_bf, Some(&w_bf), None, eps)
            .unwrap();
        assert_eq!(qn.dtype(), DType::Bf16);
        assert_eq!(kn.dtype(), DType::Bf16);
        assert_eq!(vn.dtype(), DType::Bf16);

        // Gated RMSNorm forward & backward
        let y_g = fast
            .gated_rms_norm_forward(&x_bf, &z_bf, &w_bf, eps)
            .unwrap();
        let y_g_ex = exact
            .gated_rms_norm_forward(&x_bf, &z_bf, &w_bf, eps)
            .unwrap();
        assert_eq!(y_g.dtype(), DType::Bf16);
        assert_eq!(y_g.bf16_slice().unwrap(), y_g_ex.bf16_slice().unwrap());
        let y_g_ref = exact.gated_rms_norm_forward(&x_f, &z_f, &w_f, eps).unwrap();
        for (a, b) in bf16_to_f32_vec(&y_g)
            .iter()
            .zip(y_g_ref.to_f32_vec().unwrap().iter())
        {
            assert!(
                (a - b).abs() <= 0.03 * b.abs() + 0.02,
                "gated rms fwd {a} vs {b}"
            );
        }
        let g_bwd = fast
            .gated_rms_norm_backward(&x_bf, &z_bf, &w_bf, &gy_bf, eps)
            .unwrap();
        let g_bwd_ex = exact
            .gated_rms_norm_backward(&x_bf, &z_bf, &w_bf, &gy_bf, eps)
            .unwrap();
        assert_eq!(
            g_bwd.input.bf16_slice().unwrap(),
            g_bwd_ex.input.bf16_slice().unwrap()
        );
        assert_eq!(
            g_bwd.gate.bf16_slice().unwrap(),
            g_bwd_ex.gate.bf16_slice().unwrap()
        );
        assert_eq!(
            g_bwd.weight.bf16_slice().unwrap(),
            g_bwd_ex.weight.bf16_slice().unwrap()
        );

        // LayerNorm forward & backward
        let y_ln = fast.layer_norm_forward(&x_bf, &w_bf, &b_bf, eps).unwrap();
        let y_ln_ex = exact.layer_norm_forward(&x_bf, &w_bf, &b_bf, eps).unwrap();
        assert_eq!(y_ln.dtype(), DType::Bf16);
        assert_eq!(y_ln.bf16_slice().unwrap(), y_ln_ex.bf16_slice().unwrap());
        let y_ln_ref = exact.layer_norm_forward(&x_f, &w_f, &b_f, eps).unwrap();
        for (a, b) in bf16_to_f32_vec(&y_ln)
            .iter()
            .zip(y_ln_ref.to_f32_vec().unwrap().iter())
        {
            assert!((a - b).abs() <= 0.02 * b.abs() + 0.01, "ln fwd {a} vs {b}");
        }
        let ln_bwd = fast
            .layer_norm_backward(&x_bf, &w_bf, &b_bf, &gy_bf, eps)
            .unwrap();
        let ln_bwd_ex = exact
            .layer_norm_backward(&x_bf, &w_bf, &b_bf, &gy_bf, eps)
            .unwrap();
        assert_eq!(
            ln_bwd.input.bf16_slice().unwrap(),
            ln_bwd_ex.input.bf16_slice().unwrap()
        );
        assert_eq!(
            ln_bwd.weight.bf16_slice().unwrap(),
            ln_bwd_ex.weight.bf16_slice().unwrap()
        );
        assert_eq!(
            ln_bwd.bias.bf16_slice().unwrap(),
            ln_bwd_ex.bias.bf16_slice().unwrap()
        );
    }

    // From #373: F16 movement ops copy bits and refuse non-finite payloads.
    #[test]
    fn f16_data_movement_ops_copy_bits_and_refuse_nonfinite() {
        use ojas_core::{f16_to_f32, f32_to_f16, OjasError};

        let budget = Budget::new(1 << 20);
        let cpu = CpuBackend::new(budget.clone());

        let vals: Vec<f32> = (0..24).map(|i| (i as f32 - 12.0) * 0.25).collect();
        let bits: Vec<u16> = vals.iter().map(|&v| f32_to_f16(v)).collect();
        let x_f16 = Tensor::from_f16_bits(&bits, &[2, 3, 4], &budget).unwrap();
        let x_f32 = Tensor::from_f32(
            &bits.iter().map(|&b| f16_to_f32(b)).collect::<Vec<_>>(),
            &[2, 3, 4],
            &budget,
        )
        .unwrap();

        let p_f16 = cpu.permute(&x_f16, &[0, 2, 1]).unwrap();
        let p_f32 = cpu.permute(&x_f32, &[0, 2, 1]).unwrap();
        assert_eq!(p_f16.dtype(), DType::F16);
        assert_eq!(p_f16.shape(), p_f32.shape());
        assert_eq!(
            p_f16.f16_slice().unwrap(),
            &p_f32
                .to_f32_vec()
                .unwrap()
                .iter()
                .map(|&v| f32_to_f16(v))
                .collect::<Vec<_>>()[..]
        );

        let s_f16 = cpu.slice(&x_f16, 1, 1, 2).unwrap();
        let s_f32 = cpu.slice(&x_f32, 1, 1, 2).unwrap();
        assert_eq!(s_f16.dtype(), DType::F16);
        assert_eq!(s_f16.shape(), s_f32.shape());
        assert_eq!(
            s_f16.f16_slice().unwrap(),
            &s_f32
                .to_f32_vec()
                .unwrap()
                .iter()
                .map(|&v| f32_to_f16(v))
                .collect::<Vec<_>>()[..]
        );

        let sb_f16 = cpu.slice_backward(&s_f16, &[2, 3, 4], 1, 1).unwrap();
        let sb_f32 = cpu.slice_backward(&s_f32, &[2, 3, 4], 1, 1).unwrap();
        assert_eq!(sb_f16.dtype(), DType::F16);
        assert_eq!(sb_f16.shape(), sb_f32.shape());
        assert_eq!(
            sb_f16.f16_slice().unwrap(),
            &sb_f32
                .to_f32_vec()
                .unwrap()
                .iter()
                .map(|&v| f32_to_f16(v))
                .collect::<Vec<_>>()[..]
        );

        let c_f16 = cpu.concat(&[&x_f16, &x_f16], 1).unwrap();
        let c_f32 = cpu.concat(&[&x_f32, &x_f32], 1).unwrap();
        assert_eq!(c_f16.dtype(), DType::F16);
        assert_eq!(c_f16.shape(), c_f32.shape());
        assert_eq!(
            c_f16.f16_slice().unwrap(),
            &c_f32
                .to_f32_vec()
                .unwrap()
                .iter()
                .map(|&v| f32_to_f16(v))
                .collect::<Vec<_>>()[..]
        );

        // Non-finite F16 payloads (+Inf = 0x7c00, qNaN = 0x7e00) are refused with NonFinite.
        for bad_bits in [0x7c00u16, 0x7e00u16] {
            let mut bad = bits.clone();
            bad[5] = bad_bits;
            let bad_t = Tensor::from_f16_bits(&bad, &[2, 3, 4], &budget).unwrap();
            assert!(matches!(
                cpu.permute(&bad_t, &[0, 2, 1]),
                Err(OjasError::NonFinite { op: "permute" })
            ));
            assert!(matches!(
                cpu.slice(&bad_t, 1, 0, 2),
                Err(OjasError::NonFinite { op: "slice" })
            ));
            assert!(matches!(
                cpu.slice_backward(&bad_t, &[2, 4, 4], 1, 0),
                Err(OjasError::NonFinite {
                    op: "slice_backward"
                })
            ));
            assert!(matches!(
                cpu.concat(&[&x_f16, &bad_t], 1),
                Err(OjasError::NonFinite { op: "concat" })
            ));
        }

        // Mixed F16 + F32 concat is refused with Dtype.
        assert!(matches!(
            cpu.concat(&[&x_f16, &x_f32], 1),
            Err(OjasError::Dtype {
                op: "concat",
                expected: DType::F16,
                got: DType::F32,
            })
        ));
    }
}
