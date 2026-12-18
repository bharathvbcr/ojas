//! Native `DType::Bf16` pointwise, residual, RoPE, and data-movement ops on CPU.
//!
//! Arithmetic ops widen each bf16 element to `f32` in registers (`bf16_to_f32`),
//! evaluate the exact `f32` formula, check finiteness (including bf16 rounding
//! overflow), and round outputs to 2-byte `DType::Bf16` via `f32_to_bf16` into
//! a `Scratch<u16>`. Data-movement ops (`permute`, `concat`, `slice`,
//! `slice_backward`, `residual_add_backward`) copy `u16` elements directly
//! after validating layout and finiteness.

use ojas_core::shapes::{ConcatDims, PartialRopeDims, RopeDims, SliceDims};
use ojas_core::spatial::InterleavedRopeDims;
use ojas_core::{
    bf16_to_f32, f32_to_bf16, gelu_erf_backward_exact, gelu_erf_exact, gelu_tanh_backward_exact,
    gelu_tanh_exact, Budget, DType, OjasError, RopeLayout, Scratch, Tensor,
};

use crate::pointwise::sigmoid;
use crate::pool::Exec;
use crate::validate::{bf16_operands, check_bf16s, f32_operands, nonfinite, product};

const BF16_EXP_MASK: u16 = 0x7f80;

#[inline]
fn round_checked(op: &'static str, v: f32) -> Result<u16, OjasError> {
    if !v.is_finite() {
        return Err(nonfinite(op));
    }
    let b = f32_to_bf16(v);
    if b & BF16_EXP_MASK == BF16_EXP_MASK {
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
    let [x] = bf16_operands(op, exec, [input])?;
    let mut out = Scratch::<u16>::try_alloc(x.len(), budget)?;
    for (dst, &bits) in out.as_mut_slice().iter_mut().zip(x) {
        *dst = round_checked(op, f(bf16_to_f32(bits)))?;
    }
    Tensor::from_half_scratch(out, DType::Bf16, input.shape())
}

fn binary_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    a: &Tensor,
    b: &Tensor,
    f: impl Fn(f32, f32) -> f32,
) -> Result<Tensor, OjasError> {
    let [av, bv] = bf16_operands(op, exec, [a, b])?;
    let mut out = Scratch::<u16>::try_alloc(av.len(), budget)?;
    for (dst, (&ab, &bb)) in out.as_mut_slice().iter_mut().zip(av.iter().zip(bv)) {
        *dst = round_checked(op, f(bf16_to_f32(ab), bf16_to_f32(bb)))?;
    }
    Tensor::from_half_scratch(out, DType::Bf16, a.shape())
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
    let [av, bv, gv] = bf16_operands(op, exec, [a, b, grad_output])?;
    let mut ga = Scratch::<u16>::try_alloc(av.len(), budget)?;
    let mut gb = Scratch::<u16>::try_alloc(bv.len(), budget)?;
    for ((da, db), ((&ab, &bb), &g)) in ga
        .as_mut_slice()
        .iter_mut()
        .zip(gb.as_mut_slice().iter_mut())
        .zip(av.iter().zip(bv).zip(gv))
    {
        let af = bf16_to_f32(ab);
        let bf = bf16_to_f32(bb);
        let gf = bf16_to_f32(g);
        *da = round_checked(op, gf * bf)?;
        *db = round_checked(op, gf * af)?;
    }
    Ok((
        Tensor::from_half_scratch(ga, DType::Bf16, a.shape())?,
        Tensor::from_half_scratch(gb, DType::Bf16, b.shape())?,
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
    let [_, _, gv] = bf16_operands(op, exec, [x, y, grad_output])?;
    let mut gx = Scratch::<u16>::try_alloc(gv.len(), budget)?;
    let mut gy = Scratch::<u16>::try_alloc(gv.len(), budget)?;
    gx.as_mut_slice().copy_from_slice(gv);
    gy.as_mut_slice().copy_from_slice(gv);
    Ok((
        Tensor::from_half_scratch(gx, DType::Bf16, x.shape())?,
        Tensor::from_half_scratch(gy, DType::Bf16, y.shape())?,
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
    let [xv] = bf16_operands(op, exec, [x])?;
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
        };
        let src = &xv[row * dim..(row + 1) * dim];
        let c = &cv[cs_row * dim..(cs_row + 1) * dim];
        let s = &sv[cs_row * dim..(cs_row + 1) * dim];
        let out_row = &mut dst[row * dim..(row + 1) * dim];
        for i in 0..half {
            let a = bf16_to_f32(src[i]);
            let b = bf16_to_f32(src[i + half]);
            let (lo, hi) = if inverse {
                (a * c[i] + b * s[i + half], (-a) * s[i] + b * c[i + half])
            } else {
                (a * c[i] + (-b) * s[i], b * c[i + half] + a * s[i + half])
            };
            out_row[i] = round_checked(op, lo)?;
            out_row[i + half] = round_checked(op, hi)?;
        }
    }
    Tensor::from_half_scratch(out, DType::Bf16, x.shape())
}

pub(crate) fn rope_partial_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    (x, cos, sin): (&Tensor, &Tensor, &Tensor),
    dims: PartialRopeDims,
    inverse: bool,
) -> Result<Tensor, OjasError> {
    let [xv] = bf16_operands(op, exec, [x])?;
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
            let a = bf16_to_f32(src[i]);
            let b = bf16_to_f32(src[i + half]);
            let (lo, hi) = if inverse {
                (a * c[i] + b * s[i + half], (-a) * s[i] + b * c[i + half])
            } else {
                (a * c[i] + (-b) * s[i], b * c[i + half] + a * s[i + half])
            };
            out_row[i] = round_checked(op, lo)?;
            out_row[i + half] = round_checked(op, hi)?;
        }
        if rotary < dim {
            out_row[rotary..dim].copy_from_slice(&src[rotary..dim]);
        }
    }
    Tensor::from_half_scratch(out, DType::Bf16, x.shape())
}

pub(crate) fn rope_interleaved_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    (x, cos, sin): (&Tensor, &Tensor, &Tensor),
    dims: InterleavedRopeDims,
    inverse: bool,
) -> Result<Tensor, OjasError> {
    let [xv] = bf16_operands(op, exec, [x])?;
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
            let x0 = bf16_to_f32(src[2 * i]);
            let x1 = bf16_to_f32(src[2 * i + 1]);
            let sn = sign * s[i];
            let y0 = x0 * c[i] - x1 * sn;
            let y1 = x0 * sn + x1 * c[i];
            out_row[2 * i] = round_checked(op, y0)?;
            out_row[2 * i + 1] = round_checked(op, y1)?;
        }
    }
    Tensor::from_half_scratch(out, DType::Bf16, x.shape())
}

pub(crate) fn permute_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    input: &Tensor,
    dims: &[usize],
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    let [src] = bf16_operands(op, exec, [input])?;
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
    Tensor::from_half_scratch(out, DType::Bf16, out_shape)
}

pub(crate) fn concat_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    inputs: &[&Tensor],
    dims: ConcatDims,
) -> Result<Tensor, OjasError> {
    let srcs = check_bf16s(op, exec, inputs)?;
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
    Tensor::from_half_scratch(out, DType::Bf16, &dims.out_shape)
}

pub(crate) fn slice_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    input: &Tensor,
    dims: SliceDims,
) -> Result<Tensor, OjasError> {
    let [src] = bf16_operands(op, exec, [input])?;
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
    Tensor::from_half_scratch(out, DType::Bf16, &dims.out_shape)
}

pub(crate) fn slice_backward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    grad_output: &Tensor,
    dims: SliceDims,
) -> Result<Tensor, OjasError> {
    let [src] = bf16_operands(op, exec, [grad_output])?;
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
    Tensor::from_half_scratch(out, DType::Bf16, &dims.out_shape)
}
