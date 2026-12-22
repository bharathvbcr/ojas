//! Native `DType::Bf16` pointwise, residual, RoPE, and data-movement ops on CPU.
//!
//! Arithmetic ops widen each bf16 element to `f32` in registers (`bf16_to_f32`),
//! evaluate the exact `f32` formula, check finiteness (including bf16 rounding
//! overflow), and round outputs to 2-byte `DType::Bf16` via `f32_to_bf16` into
//! a `Scratch<u16>`. Data-movement ops (`permute`, `concat`, `slice`,
//! `slice_backward`, `residual_add_backward`) copy `u16` elements directly
//! after validating layout and finiteness.

use ojas_core::shapes::{ConcatDims, PartialRopeDims, RmsDims, RopeDims, SliceDims};
use ojas_core::spatial::InterleavedRopeDims;
use ojas_core::{
    bf16_to_f32, f32_to_bf16, gelu_erf_backward_exact, gelu_erf_exact, gelu_tanh_backward_exact,
    gelu_tanh_exact, Budget, DType, OjasError, RopeLayout, Scratch, Tensor,
};

use crate::pointwise::sigmoid;
use crate::pool::Exec;
use crate::validate::{bf16_operands, check_bf16s, f32_operands, nonfinite, product, room_for};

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
    let [gv, uv, dv] = bf16_operands(op, exec, [gate, up, grad_output])?;
    let mut dg = Scratch::<u16>::try_alloc(gv.len(), budget)?;
    let mut du = Scratch::<u16>::try_alloc(uv.len(), budget)?;
    for ((og, ou), ((&gb, &ub), &db)) in dg
        .as_mut_slice()
        .iter_mut()
        .zip(du.as_mut_slice().iter_mut())
        .zip(gv.iter().zip(uv).zip(dv))
    {
        let g = bf16_to_f32(gb);
        let u = bf16_to_f32(ub);
        let dy = bf16_to_f32(db);
        let s = sigmoid(g);
        let silu_g = g * s;
        let silu_grad = s * (1.0 + g * (1.0 - s));
        *og = round_checked(op, (dy * u) * silu_grad)?;
        *ou = round_checked(op, dy * silu_g)?;
    }
    Ok((
        Tensor::from_half_scratch(dg, DType::Bf16, gate.shape())?,
        Tensor::from_half_scratch(du, DType::Bf16, up.shape())?,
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
            RopeLayout::BatchTimeDim { heads, .. } => row / heads,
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

fn rstd_bf16_row(op: &'static str, row: &[u16], eps: f32) -> Result<f32, OjasError> {
    let mut sum_sq = 0.0f32;
    for &bits in row {
        let v = bf16_to_f32(bits);
        sum_sq += v * v;
    }
    let denom = sum_sq / row.len() as f32 + eps;
    if denom.is_finite() {
        if denom <= 0.0 {
            return Err(nonfinite(op));
        }
        let r = 1.0 / denom.sqrt();
        if !r.is_finite() {
            return Err(nonfinite(op));
        }
        return Ok(r);
    }
    let mut sum_sq64 = 0.0f64;
    for &bits in row {
        let v = f64::from(bf16_to_f32(bits));
        sum_sq64 += v * v;
    }
    let denom64 = sum_sq64 / row.len() as f64 + f64::from(eps);
    if !(denom64.is_finite() && denom64 > 0.0) {
        return Err(nonfinite(op));
    }
    let r = (1.0 / denom64.sqrt()) as f32;
    if !r.is_finite() {
        return Err(nonfinite(op));
    }
    Ok(r)
}

pub(crate) fn rms_norm_forward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    input: &Tensor,
    weight: &Tensor,
    dims: RmsDims,
    eps: f32,
) -> Result<Tensor, OjasError> {
    let [x, w] = bf16_operands(op, exec, [input, weight])?;
    let RmsDims { rows, dim } = dims;
    let n = product(op, &[rows, dim])?;
    let mut out = Scratch::<u16>::try_alloc(n, budget)?;
    let dst = out.as_mut_slice();
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let rstd = rstd_bf16_row(op, row, eps)?;
        let out_row = &mut dst[r * dim..(r + 1) * dim];
        for ((slot, &xb), &wb) in out_row.iter_mut().zip(row).zip(w) {
            let v = bf16_to_f32(xb) * rstd * bf16_to_f32(wb);
            *slot = round_checked(op, v)?;
        }
    }
    Tensor::from_half_scratch(out, DType::Bf16, input.shape())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn rms_norm_backward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    input: &Tensor,
    weight: &Tensor,
    grad_output: &Tensor,
    dims: RmsDims,
    eps: f32,
) -> Result<(Tensor, Tensor), OjasError> {
    let [x, w, gy] = bf16_operands(op, exec, [input, weight, grad_output])?;
    let RmsDims { rows, dim } = dims;
    let n = product(op, &[rows, dim])?;
    let _hold = room_for(op, budget, rows.saturating_add(dim))?;
    let mut gx = Scratch::<u16>::try_alloc(n, budget)?;
    let mut gw = Scratch::<u16>::try_alloc(dim, budget)?;
    let mut rstds = Vec::with_capacity(rows);
    let inv_dim = 1.0f32 / dim as f32;
    let gx_s = gx.as_mut_slice();
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let gr = &gy[r * dim..(r + 1) * dim];
        let rstd = rstd_bf16_row(op, xr, eps)?;
        let mut dot = 0.0f32;
        for ((&gb, &wb), &xb) in gr.iter().zip(w).zip(xr) {
            dot += (bf16_to_f32(gb) * bf16_to_f32(wb)) * (bf16_to_f32(xb) * rstd);
        }
        let mean = dot * inv_dim;
        let dst = &mut gx_s[r * dim..(r + 1) * dim];
        for (((slot, &gb), &wb), &xb) in dst.iter_mut().zip(gr).zip(w).zip(xr) {
            let dxhat = bf16_to_f32(gb) * bf16_to_f32(wb);
            let xhat = bf16_to_f32(xb) * rstd;
            *slot = round_checked(op, (dxhat - xhat * mean) * rstd)?;
        }
        rstds.push(rstd);
    }
    let mut dw_acc = vec![0.0f32; dim];
    for (r, &rstd) in rstds.iter().enumerate() {
        let xr = &x[r * dim..(r + 1) * dim];
        let gr = &gy[r * dim..(r + 1) * dim];
        for ((acc, &gb), &xb) in dw_acc.iter_mut().zip(gr).zip(xr) {
            *acc += bf16_to_f32(gb) * (bf16_to_f32(xb) * rstd);
        }
    }
    for (slot, &acc) in gw.as_mut_slice().iter_mut().zip(&dw_acc) {
        *slot = round_checked(op, acc)?;
    }
    Ok((
        Tensor::from_half_scratch(gx, DType::Bf16, input.shape())?,
        Tensor::from_half_scratch(gw, DType::Bf16, weight.shape())?,
    ))
}

#[inline]
fn silu_and_slope(z: f32) -> (f32, f32) {
    let s = sigmoid(z);
    (z * s, s * (1.0 + z * (1.0 - s)))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_rms_norm_forward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    input: &Tensor,
    gate: &Tensor,
    weight: &Tensor,
    dims: RmsDims,
    eps: f32,
) -> Result<Tensor, OjasError> {
    let [x, z, w] = bf16_operands(op, exec, [input, gate, weight])?;
    let RmsDims { rows, dim } = dims;
    let n = product(op, &[rows, dim])?;
    let mut out = Scratch::<u16>::try_alloc(n, budget)?;
    let dst = out.as_mut_slice();
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let zr = &z[r * dim..(r + 1) * dim];
        let rstd = rstd_bf16_row(op, xr, eps)?;
        let out_row = &mut dst[r * dim..(r + 1) * dim];
        for (((slot, &xb), &zb), &wb) in out_row.iter_mut().zip(xr).zip(zr).zip(w) {
            let v =
                (bf16_to_f32(wb) * (bf16_to_f32(xb) * rstd)) * silu_and_slope(bf16_to_f32(zb)).0;
            *slot = round_checked(op, v)?;
        }
    }
    Tensor::from_half_scratch(out, DType::Bf16, input.shape())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_rms_norm_backward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    input: &Tensor,
    gate: &Tensor,
    weight: &Tensor,
    grad_output: &Tensor,
    dims: RmsDims,
    eps: f32,
) -> Result<(Tensor, Tensor, Tensor), OjasError> {
    let [x, z, w, gy] = bf16_operands(op, exec, [input, gate, weight, grad_output])?;
    let RmsDims { rows, dim } = dims;
    let n = product(op, &[rows, dim])?;
    let _hold = room_for(op, budget, rows.saturating_add(dim))?;
    let mut gx = Scratch::<u16>::try_alloc(n, budget)?;
    let mut gz = Scratch::<u16>::try_alloc(n, budget)?;
    let mut gw = Scratch::<u16>::try_alloc(dim, budget)?;
    let mut rstds = Vec::with_capacity(rows);
    let gx_s = gx.as_mut_slice();
    let gz_s = gz.as_mut_slice();
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let zr = &z[r * dim..(r + 1) * dim];
        let gr = &gy[r * dim..(r + 1) * dim];
        let rstd = rstd_bf16_row(op, xr, eps)?;
        let mut dot = 0.0f32;
        for (((&xb, &zb), &gb), &wb) in xr.iter().zip(zr).zip(gr).zip(w) {
            let dn = (bf16_to_f32(gb) * bf16_to_f32(wb)) * silu_and_slope(bf16_to_f32(zb)).0;
            dot += dn * (bf16_to_f32(xb) * rstd);
        }
        let mean = dot / dim as f32;
        let dx_row = &mut gx_s[r * dim..(r + 1) * dim];
        let dz_row = &mut gz_s[r * dim..(r + 1) * dim];
        for ((((&xb, &zb), &gb), &wb), (dx, dz)) in xr
            .iter()
            .zip(zr)
            .zip(gr)
            .zip(w)
            .zip(dx_row.iter_mut().zip(dz_row.iter_mut()))
        {
            let xv = bf16_to_f32(xb);
            let zv = bf16_to_f32(zb);
            let gv = bf16_to_f32(gb);
            let wv = bf16_to_f32(wb);
            let n_val = xv * rstd;
            let (g, slope) = silu_and_slope(zv);
            let dn = (gv * wv) * g;
            *dx = round_checked(op, rstd * (dn - n_val * mean))?;
            *dz = round_checked(op, ((gv * wv) * n_val) * slope)?;
        }
        rstds.push(rstd);
    }
    let mut dw_acc = vec![0.0f32; dim];
    for (r, &rstd) in rstds.iter().enumerate() {
        let xr = &x[r * dim..(r + 1) * dim];
        let zr = &z[r * dim..(r + 1) * dim];
        let gr = &gy[r * dim..(r + 1) * dim];
        for (acc, ((&xb, &zb), &gb)) in dw_acc.iter_mut().zip(xr.iter().zip(zr).zip(gr)) {
            let n_val = bf16_to_f32(xb) * rstd;
            *acc += (bf16_to_f32(gb) * n_val) * silu_and_slope(bf16_to_f32(zb)).0;
        }
    }
    for (slot, &acc) in gw.as_mut_slice().iter_mut().zip(&dw_acc) {
        *slot = round_checked(op, acc)?;
    }
    Ok((
        Tensor::from_half_scratch(gx, DType::Bf16, input.shape())?,
        Tensor::from_half_scratch(gz, DType::Bf16, gate.shape())?,
        Tensor::from_half_scratch(gw, DType::Bf16, weight.shape())?,
    ))
}

fn layer_stats_bf16(op: &'static str, row: &[u16], eps: f32) -> Result<(f64, f64), OjasError> {
    let mut sum = 0.0f64;
    for &bits in row {
        sum += f64::from(bf16_to_f32(bits));
    }
    let mean = sum / row.len() as f64;
    let mut dev = 0.0f64;
    for &bits in row {
        let d = f64::from(bf16_to_f32(bits)) - mean;
        dev += d * d;
    }
    let denom = dev / row.len() as f64 + f64::from(eps);
    if !(denom.is_finite() && denom > 0.0) {
        return Err(nonfinite(op));
    }
    let rstd = 1.0 / denom.sqrt();
    if !rstd.is_finite() {
        return Err(nonfinite(op));
    }
    Ok((mean, rstd))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn layer_norm_forward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    dims: RmsDims,
    eps: f32,
) -> Result<Tensor, OjasError> {
    let [x, w, b] = bf16_operands(op, exec, [input, weight, bias])?;
    let RmsDims { rows, dim } = dims;
    let n = product(op, &[rows, dim])?;
    let mut out = Scratch::<u16>::try_alloc(n, budget)?;
    let dst = out.as_mut_slice();
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let (mean, rstd) = layer_stats_bf16(op, row, eps)?;
        let out_row = &mut dst[r * dim..(r + 1) * dim];
        for (((slot, &xb), &wb), &bb) in out_row.iter_mut().zip(row).zip(w).zip(b) {
            let xhat = ((f64::from(bf16_to_f32(xb)) - mean) * rstd) as f32;
            let v = xhat * bf16_to_f32(wb) + bf16_to_f32(bb);
            *slot = round_checked(op, v)?;
        }
    }
    Tensor::from_half_scratch(out, DType::Bf16, input.shape())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn layer_norm_backward_bf16(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    grad_output: &Tensor,
    dims: RmsDims,
    eps: f32,
) -> Result<(Tensor, Tensor, Tensor), OjasError> {
    let [x, w, _b, gy] = bf16_operands(op, exec, [input, weight, bias, grad_output])?;
    let RmsDims { rows, dim } = dims;
    let n = product(op, &[rows, dim])?;
    let held = product(op, &[rows, 4])?.saturating_add(dim.saturating_mul(4));
    let _hold = room_for(op, budget, held)?;
    let mut gx = Scratch::<u16>::try_alloc(n, budget)?;
    let mut gw = Scratch::<u16>::try_alloc(dim, budget)?;
    let mut gb = Scratch::<u16>::try_alloc(dim, budget)?;
    let mut stats = Vec::with_capacity(rows);
    let gx_s = gx.as_mut_slice();
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let gr = &gy[r * dim..(r + 1) * dim];
        let (mean, rstd) = layer_stats_bf16(op, xr, eps)?;
        let (mut sum_g, mut sum_gx) = (0.0f64, 0.0f64);
        for ((&xb, &gb_bits), &wb) in xr.iter().zip(gr).zip(w) {
            let dxhat = f64::from(bf16_to_f32(gb_bits)) * f64::from(bf16_to_f32(wb));
            sum_g += dxhat;
            sum_gx += dxhat * ((f64::from(bf16_to_f32(xb)) - mean) * rstd);
        }
        let (mean_g, mean_gx) = (sum_g / dim as f64, sum_gx / dim as f64);
        let dst = &mut gx_s[r * dim..(r + 1) * dim];
        for (((slot, &xb), &gb_bits), &wb) in dst.iter_mut().zip(xr).zip(gr).zip(w) {
            let xhat = (f64::from(bf16_to_f32(xb)) - mean) * rstd;
            let dxhat = f64::from(bf16_to_f32(gb_bits)) * f64::from(bf16_to_f32(wb));
            let val = (rstd * (dxhat - mean_g - xhat * mean_gx)) as f32;
            *slot = round_checked(op, val)?;
        }
        stats.push((mean, rstd));
    }
    let mut sum_w = vec![0.0f64; dim];
    let mut sum_b = vec![0.0f64; dim];
    for (r, &(mean, rstd)) in stats.iter().enumerate() {
        let xr = &x[r * dim..(r + 1) * dim];
        let gr = &gy[r * dim..(r + 1) * dim];
        for (((aw, ab), &xb), &gb_bits) in sum_w.iter_mut().zip(sum_b.iter_mut()).zip(xr).zip(gr) {
            let g = f64::from(bf16_to_f32(gb_bits));
            *aw += g * ((f64::from(bf16_to_f32(xb)) - mean) * rstd);
            *ab += g;
        }
    }
    for (slot, &acc) in gw.as_mut_slice().iter_mut().zip(&sum_w) {
        *slot = round_checked(op, acc as f32)?;
    }
    for (slot, &acc) in gb.as_mut_slice().iter_mut().zip(&sum_b) {
        *slot = round_checked(op, acc as f32)?;
    }
    Ok((
        Tensor::from_half_scratch(gx, DType::Bf16, input.shape())?,
        Tensor::from_half_scratch(gw, DType::Bf16, weight.shape())?,
        Tensor::from_half_scratch(gb, DType::Bf16, bias.shape())?,
    ))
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
}
