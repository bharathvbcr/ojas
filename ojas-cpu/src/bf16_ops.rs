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
use crate::validate::{
    bf16_operands, check_halfs, f32_operands, half_operands, nonfinite, product,
};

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

pub(crate) fn permute_half(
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

pub(crate) fn concat_half(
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

pub(crate) fn slice_half(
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

pub(crate) fn slice_backward_half(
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
