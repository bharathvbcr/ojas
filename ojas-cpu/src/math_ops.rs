//! Elementwise math ops (`sub`, `div`, `pow`, `sqrt`, `exp`, `log`, seeded
//! `dropout`) and regression losses (`mse_loss`, `l1_loss`, `huber_loss`).
//!
//! Every op validates shapes and scalars through `ojas_core::*_dims`, refuses
//! non-finite inputs or outputs with [`OjasError::NonFinite`], charges all
//! buffers to `budget`, and produces bit-identical results across thread
//! counts under [`ojas_core::Numerics::Exact`].

use ojas_core::shapes::{
    BroadcastDims, CeDims, ReduceDims, RmsDims, StridedBroadcastDims, StridedUnaryDims,
};
use ojas_core::{
    exp_exact, exp_f64, ln_exact, ln_f64, log1p_f64, mix_seed_stream, pow_exact,
    splitmix64_counter, Budget, LossReduction, OjasError, Scratch, Tensor,
};

use crate::encoder_ops::Operand;
use crate::pool::scoped;
use crate::pool::Exec;
use crate::validate::{nonfinite, product, scanned_f32, shape, StridedStorage};

const CHUNK: usize = 1 << 14;

/// Zero-copy strided unary map over an `F32` or `F16` tensor (possibly
/// non-contiguous). Checks input and output finiteness and preserves
/// `Numerics::Exact` determinism across thread counts.
pub(crate) fn strided_unary_map(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    dims: &StridedUnaryDims,
    input: &Tensor,
    f: impl Fn(f32) -> f32 + Sync,
) -> Result<Tensor, OjasError> {
    let storage = StridedStorage::open(op, input)?;
    let n = dims.elems;
    let rank = dims.shape.len();
    let mut out = Scratch::<f32>::try_alloc(n, budget)?;
    scoped::chunks_into_n(exec, [out.as_mut_slice()], n, [1], CHUNK, |range, [dst]| {
        for (j, slot) in dst.iter_mut().enumerate() {
            let mut rem = range.start + j;
            let mut rel = 0usize;
            for axis in (0..rank).rev() {
                let dim = dims.shape[axis];
                let coord = rem % dim;
                rem /= dim;
                rel += coord * dims.strides[axis];
            }
            let x = storage.get(rel);
            if !x.is_finite() {
                return Err(nonfinite(op));
            }
            *slot = f(x);
        }
        Ok(())
    })?;
    scanned_f32(op, exec, out, &dims.shape)
}

/// Zero-copy strided/broadcasted binary map over two `F32` or `F16` tensors.
/// Checks input and output finiteness and preserves `Numerics::Exact`
/// determinism across thread counts.
pub(crate) fn strided_binary_map(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    dims: &StridedBroadcastDims,
    a: &Tensor,
    b: &Tensor,
    f: impl Fn(f32, f32) -> f32 + Sync,
) -> Result<Tensor, OjasError> {
    let sa = StridedStorage::open(op, a)?;
    let sb = StridedStorage::open(op, b)?;
    let n = dims.out_elems;
    let rank = dims.out_shape.len();
    let mut out = Scratch::<f32>::try_alloc(n, budget)?;
    scoped::chunks_into_n(exec, [out.as_mut_slice()], n, [1], CHUNK, |range, [dst]| {
        for (j, slot) in dst.iter_mut().enumerate() {
            let mut rem = range.start + j;
            let mut a_rel = 0usize;
            let mut b_rel = 0usize;
            for axis in (0..rank).rev() {
                let dim = dims.out_shape[axis];
                let coord = rem % dim;
                rem /= dim;
                a_rel += coord * dims.a_strides[axis];
                b_rel += coord * dims.b_strides[axis];
            }
            let x = sa.get(a_rel);
            let y = sb.get(b_rel);
            if !x.is_finite() || !y.is_finite() {
                return Err(nonfinite(op));
            }
            *slot = f(x, y);
        }
        Ok(())
    })?;
    scanned_f32(op, exec, out, &dims.out_shape)
}

/// Run a per-element unary function across chunks, checking output finiteness.
fn unary_map(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    input: &[f32],
    f: impl Fn(f32) -> f32 + Sync,
) -> Result<Tensor, OjasError> {
    let mut out = Scratch::<f32>::try_alloc(input.len(), budget)?;
    scoped::chunks_into_n(
        exec,
        [out.as_mut_slice()],
        input.len(),
        [1],
        CHUNK,
        |range, [dst]| {
            let src = &input[range];
            for (d, &x) in dst.iter_mut().zip(src) {
                *d = f(x);
            }
            Ok(())
        },
    )?;
    scanned_f32(op, exec, out, shape)
}

/// Run a per-element binary function across chunks, checking output finiteness.
fn binary_map(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    a: &[f32],
    b: &[f32],
    f: impl Fn(f32, f32) -> f32 + Sync,
) -> Result<Tensor, OjasError> {
    let mut out = Scratch::<f32>::try_alloc(a.len(), budget)?;
    scoped::chunks_into_n(
        exec,
        [out.as_mut_slice()],
        a.len(),
        [1],
        CHUNK,
        |range, [dst]| {
            let sa = &a[range.clone()];
            let sb = &b[range];
            for ((d, &x), &y) in dst.iter_mut().zip(sa).zip(sb) {
                *d = f(x, y);
            }
            Ok(())
        },
    )?;
    scanned_f32(op, exec, out, shape)
}

pub(crate) fn sub_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    a: &[f32],
    b: &[f32],
) -> Result<Tensor, OjasError> {
    binary_map(op, budget, exec, shape, a, b, |x, y| x - y)
}

pub(crate) fn sub_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    grad_output: &[f32],
) -> Result<(Tensor, Tensor), OjasError> {
    let ga = unary_map(op, budget, exec, shape, grad_output, |g| g)?;
    let gb = unary_map(op, budget, exec, shape, grad_output, |g| -g)?;
    Ok((ga, gb))
}

pub(crate) fn div_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    a: &[f32],
    b: &[f32],
) -> Result<Tensor, OjasError> {
    binary_map(op, budget, exec, shape, a, b, |x, y| {
        if y == 0.0 {
            f32::NAN
        } else {
            x / y
        }
    })
}

pub(crate) fn div_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    a: &[f32],
    b: &[f32],
    grad_output: &[f32],
) -> Result<(Tensor, Tensor), OjasError> {
    let n = a.len();
    let mut ga = Scratch::<f32>::try_alloc(n, budget)?;
    let mut gb = Scratch::<f32>::try_alloc(n, budget)?;
    scoped::chunks_into_n(
        exec,
        [ga.as_mut_slice(), gb.as_mut_slice()],
        n,
        [1, 1],
        CHUNK,
        |range, [dst_a, dst_b]| {
            let sa = &a[range.clone()];
            let sb = &b[range.clone()];
            let sg = &grad_output[range];
            for ((((da, db), &x), &y), &g) in dst_a
                .iter_mut()
                .zip(dst_b.iter_mut())
                .zip(sa)
                .zip(sb)
                .zip(sg)
            {
                if y == 0.0 {
                    *da = f32::NAN;
                    *db = f32::NAN;
                } else {
                    let yd = f64::from(y);
                    *da = (f64::from(g) / yd) as f32;
                    *db = (-f64::from(g) * f64::from(x) / (yd * yd)) as f32;
                }
            }
            Ok(())
        },
    )?;
    let ga = scanned_f32(op, exec, ga, shape)?;
    let gb = scanned_f32(op, exec, gb, shape)?;
    Ok((ga, gb))
}

pub(crate) fn pow_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    input: &[f32],
    exponent: f32,
) -> Result<Tensor, OjasError> {
    unary_map(op, budget, exec, shape, input, |x| pow_exact(x, exponent))
}

pub(crate) fn pow_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    input: &[f32],
    grad_output: &[f32],
    exponent: f32,
) -> Result<Tensor, OjasError> {
    binary_map(op, budget, exec, shape, input, grad_output, |x, g| {
        if exponent == 0.0 {
            0.0
        } else if exponent == 1.0 {
            g
        } else if exponent == 2.0 {
            (2.0 * f64::from(x) * f64::from(g)) as f32
        } else {
            let base = pow_exact(x, exponent - 1.0);
            (f64::from(g) * f64::from(exponent) * f64::from(base)) as f32
        }
    })
}

pub(crate) fn sqrt_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    input: &[f32],
) -> Result<Tensor, OjasError> {
    unary_map(op, budget, exec, shape, input, |x| {
        if x < 0.0 {
            f32::NAN
        } else {
            f64::from(x).sqrt() as f32
        }
    })
}

pub(crate) fn sqrt_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    output: &[f32],
    grad_output: &[f32],
) -> Result<Tensor, OjasError> {
    binary_map(op, budget, exec, shape, output, grad_output, |y, g| {
        if y <= 0.0 {
            f32::NAN
        } else {
            (f64::from(g) / (2.0 * f64::from(y))) as f32
        }
    })
}

pub(crate) fn exp_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    input: &[f32],
) -> Result<Tensor, OjasError> {
    unary_map(op, budget, exec, shape, input, exp_exact)
}

pub(crate) fn exp_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    output: &[f32],
    grad_output: &[f32],
) -> Result<Tensor, OjasError> {
    binary_map(op, budget, exec, shape, output, grad_output, |y, g| {
        (f64::from(g) * f64::from(y)) as f32
    })
}

pub(crate) fn log_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    input: &[f32],
) -> Result<Tensor, OjasError> {
    unary_map(op, budget, exec, shape, input, ln_exact)
}

pub(crate) fn log_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    input: &[f32],
    grad_output: &[f32],
) -> Result<Tensor, OjasError> {
    binary_map(op, budget, exec, shape, input, grad_output, |x, g| {
        if x <= 0.0 {
            f32::NAN
        } else {
            (f64::from(g) / f64::from(x)) as f32
        }
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dropout_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    input: &[f32],
    p: f32,
    seed: u64,
    stream: u64,
) -> Result<(Tensor, Tensor), OjasError> {
    let n = input.len();
    let mut out = Scratch::<f32>::try_alloc(n, budget)?;
    let mut mask = Scratch::<f32>::try_alloc(n, budget)?;
    let base = mix_seed_stream(seed, stream);
    let scale = if p == 0.0 {
        1.0f64
    } else {
        1.0f64 / (1.0f64 - f64::from(p))
    };
    let scale_f32 = scale as f32;
    if !scale_f32.is_finite() {
        return Err(nonfinite(op));
    }
    scoped::chunks_into_n(
        exec,
        [out.as_mut_slice(), mask.as_mut_slice()],
        n,
        [1, 1],
        CHUNK,
        |range, [dst_out, dst_mask]| {
            let offset = range.start;
            let src = &input[range];
            for (j, ((do_slot, dm_slot), &x)) in dst_out
                .iter_mut()
                .zip(dst_mask.iter_mut())
                .zip(src)
                .enumerate()
            {
                if p == 0.0 {
                    *dm_slot = 1.0;
                    *do_slot = x;
                } else {
                    let word = splitmix64_counter(base, (offset + j) as u64);
                    let u = (word >> 40) as f32 / (1u64 << 24) as f32;
                    if u >= p {
                        *dm_slot = scale_f32;
                        *do_slot = (f64::from(x) * scale) as f32;
                    } else {
                        *dm_slot = 0.0;
                        *do_slot = 0.0;
                    }
                }
            }
            Ok(())
        },
    )?;
    let out = scanned_f32(op, exec, out, shape)?;
    let mask = scanned_f32(op, exec, mask, shape)?;
    Ok((out, mask))
}

pub(crate) fn dropout_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    mask: &[f32],
    grad_output: &[f32],
) -> Result<Tensor, OjasError> {
    binary_map(op, budget, exec, shape, mask, grad_output, |m, g| {
        if m == 0.0 {
            0.0
        } else {
            (f64::from(g) * f64::from(m)) as f32
        }
    })
}

pub(crate) fn mse_loss_forward(
    op: &'static str,
    budget: &Budget,
    pred: &[f32],
    target: &[f32],
) -> Result<Tensor, OjasError> {
    let mut sum = 0.0f64;
    for (&p, &t) in pred.iter().zip(target) {
        let d = f64::from(p) - f64::from(t);
        sum += d * d;
    }
    let mean = (sum / pred.len() as f64) as f32;
    if !mean.is_finite() {
        return Err(nonfinite(op));
    }
    Tensor::from_f32(&[mean], &[1], budget)
}

pub(crate) fn mse_loss_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    pred: &[f32],
    target: &[f32],
) -> Result<Tensor, OjasError> {
    let scale = 2.0f64 / pred.len() as f64;
    binary_map(op, budget, exec, shape, pred, target, |p, t| {
        (scale * (f64::from(p) - f64::from(t))) as f32
    })
}

pub(crate) fn l1_loss_forward(
    op: &'static str,
    budget: &Budget,
    pred: &[f32],
    target: &[f32],
) -> Result<Tensor, OjasError> {
    let mut sum = 0.0f64;
    for (&p, &t) in pred.iter().zip(target) {
        sum += (f64::from(p) - f64::from(t)).abs();
    }
    let mean = (sum / pred.len() as f64) as f32;
    if !mean.is_finite() {
        return Err(nonfinite(op));
    }
    Tensor::from_f32(&[mean], &[1], budget)
}

pub(crate) fn l1_loss_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    pred: &[f32],
    target: &[f32],
) -> Result<Tensor, OjasError> {
    let inv_n = 1.0f64 / pred.len() as f64;
    let pos = inv_n as f32;
    let neg = (-inv_n) as f32;
    binary_map(op, budget, exec, shape, pred, target, |p, t| {
        let d = f64::from(p) - f64::from(t);
        if d > 0.0 {
            pos
        } else if d < 0.0 {
            neg
        } else {
            0.0
        }
    })
}

pub(crate) fn huber_loss_forward(
    op: &'static str,
    budget: &Budget,
    pred: &[f32],
    target: &[f32],
    delta: f32,
) -> Result<Tensor, OjasError> {
    let dd = f64::from(delta);
    let mut sum = 0.0f64;
    for (&p, &t) in pred.iter().zip(target) {
        let a = (f64::from(p) - f64::from(t)).abs();
        sum += if a <= dd {
            0.5 * a * a
        } else {
            dd * (a - 0.5 * dd)
        };
    }
    let mean = (sum / pred.len() as f64) as f32;
    if !mean.is_finite() {
        return Err(nonfinite(op));
    }
    Tensor::from_f32(&[mean], &[1], budget)
}

pub(crate) fn huber_loss_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    pred: &[f32],
    target: &[f32],
    delta: f32,
) -> Result<Tensor, OjasError> {
    let dd = f64::from(delta);
    let inv_n = 1.0f64 / pred.len() as f64;
    binary_map(op, budget, exec, shape, pred, target, |p, t| {
        let d = f64::from(p) - f64::from(t);
        let g = if d.abs() <= dd {
            d
        } else if d > 0.0 {
            dd
        } else {
            -dd
        };
        (g * inv_n) as f32
    })
}

/// Zero-copy strided + broadcasted binary backward pass.
///
/// Accumulates gradients into contiguous `F32` outputs matching `a.shape()` and
/// `b.shape()` in ascending output-element order so `Numerics::Exact` remains
/// bit-for-bit deterministic across thread counts.
#[allow(clippy::too_many_arguments)]
pub(crate) fn strided_binary_backward<F>(
    op: &'static str,
    budget: &Budget,
    dims: &ojas_core::shapes::StridedBroadcastDims,
    a: &Tensor,
    b: &Tensor,
    grad_output: &Tensor,
    f: F,
) -> Result<(Tensor, Tensor), OjasError>
where
    F: Fn(f32, f32, f32) -> (f32, f32),
{
    let sa = crate::validate::StridedStorage::open(op, a)?;
    let sb = crate::validate::StridedStorage::open(op, b)?;
    let sg = crate::validate::StridedStorage::open(op, grad_output)?;

    // Validate finiteness of all accessed elements up front.
    let rank = dims.out_shape.len();
    let mut out_strides = vec![1usize; rank];
    for axis in (0..rank).rev() {
        if axis + 1 < rank {
            out_strides[axis] = out_strides[axis + 1] * dims.out_shape[axis + 1];
        }
    }
    let g_strides = grad_output.strides();

    let a_elems: usize = a.shape().iter().product();
    let b_elems: usize = b.shape().iter().product();
    let a_rank = a.shape().len();
    let b_rank = b.shape().len();
    let mut a_contig = vec![1usize; a_rank];
    for axis in (0..a_rank).rev() {
        if axis + 1 < a_rank {
            a_contig[axis] = a_contig[axis + 1] * a.shape()[axis + 1];
        }
    }
    let mut b_contig = vec![1usize; b_rank];
    for axis in (0..b_rank).rev() {
        if axis + 1 < b_rank {
            b_contig[axis] = b_contig[axis + 1] * b.shape()[axis + 1];
        }
    }

    let mut ga_scratch = ojas_core::Scratch::<f32>::try_alloc(a_elems, budget)?;
    let mut gb_scratch = ojas_core::Scratch::<f32>::try_alloc(b_elems, budget)?;
    let ga_buf = ga_scratch.as_mut_slice();
    let gb_buf = gb_scratch.as_mut_slice();

    for flat in 0..dims.out_elems {
        let mut rem = flat;
        let mut ia = 0usize;
        let mut ib = 0usize;
        let mut ig = 0usize;
        let mut oa = 0usize;
        let mut ob = 0usize;
        for axis in 0..rank {
            let coord = rem / out_strides[axis];
            rem %= out_strides[axis];
            ia += coord * dims.a_strides[axis];
            ib += coord * dims.b_strides[axis];
            ig += coord * g_strides[axis];
            if axis >= rank - a_rank {
                let ak = axis - (rank - a_rank);
                if a.shape()[ak] != 1 {
                    oa += coord * a_contig[ak];
                }
            }
            if axis >= rank - b_rank {
                let bk = axis - (rank - b_rank);
                if b.shape()[bk] != 1 {
                    ob += coord * b_contig[bk];
                }
            }
        }
        let av = sa.get(ia);
        let bv = sb.get(ib);
        let gv = sg.get(ig);
        if !av.is_finite() || !bv.is_finite() || !gv.is_finite() {
            return Err(nonfinite(op));
        }
        let (da, db) = f(av, bv, gv);
        ga_buf[oa] += da;
        gb_buf[ob] += db;
    }

    if ga_buf.iter().any(|v| !v.is_finite()) || gb_buf.iter().any(|v| !v.is_finite()) {
        return Err(nonfinite(op));
    }

    let ga = Tensor::from_scratch(ga_scratch, a.shape())?;
    let gb = Tensor::from_scratch(gb_scratch, b.shape())?;
    Ok((ga, gb))
}

pub(crate) fn abs_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    input: &[f32],
) -> Result<Tensor, OjasError> {
    unary_map(op, budget, exec, shape, input, f32::abs)
}

pub(crate) fn abs_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    input: &[f32],
    grad_output: &[f32],
) -> Result<Tensor, OjasError> {
    binary_map(op, budget, exec, shape, input, grad_output, |x, g| {
        if x > 0.0 {
            g
        } else if x < 0.0 {
            -g
        } else {
            0.0
        }
    })
}

pub(crate) fn neg_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    input: &[f32],
) -> Result<Tensor, OjasError> {
    unary_map(op, budget, exec, shape, input, |x| -x)
}

pub(crate) fn neg_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    grad_output: &[f32],
) -> Result<Tensor, OjasError> {
    unary_map(op, budget, exec, shape, grad_output, |g| -g)
}

pub(crate) fn clamp_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    input: &[f32],
    min: f32,
    max: f32,
) -> Result<Tensor, OjasError> {
    unary_map(op, budget, exec, shape, input, |x| x.clamp(min, max))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn clamp_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    input: &[f32],
    grad_output: &[f32],
    min: f32,
    max: f32,
) -> Result<Tensor, OjasError> {
    binary_map(op, budget, exec, shape, input, grad_output, |x, g| {
        if x < min || x > max {
            0.0
        } else {
            g
        }
    })
}

pub(crate) fn reduce_extrema(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    input: &[f32],
    dims: &ReduceDims,
    is_max: bool,
) -> Result<Tensor, OjasError> {
    let ReduceDims {
        outer,
        axis_len,
        inner,
        ref out_shape,
    } = *dims;
    let out_len = product(op, &[outer, inner])?;
    let mut out = Scratch::<f32>::try_alloc(out_len, budget)?;
    scoped::reduce_into_n(
        exec,
        [out.as_mut_slice()],
        outer,
        [inner],
        (CHUNK / axis_len.saturating_mul(inner).max(1)).max(1),
        |range, [dst]| {
            for (local_o, o) in range.enumerate() {
                let out_base = local_o * inner;
                let in_base = o * axis_len * inner;
                for i in 0..inner {
                    let mut best = input[in_base + i];
                    for k in 1..axis_len {
                        let v = input[in_base + k * inner + i];
                        if (is_max && v > best) || (!is_max && v < best) {
                            best = v;
                        }
                    }
                    dst[out_base + i] = best;
                }
            }
            Ok(())
        },
    )?;
    scanned_f32(op, exec, out, out_shape)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn reduce_extrema_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    in_shape: &[usize],
    input: &[f32],
    grad_output: &[f32],
    dims: &ReduceDims,
    is_max: bool,
) -> Result<Tensor, OjasError> {
    let ReduceDims {
        outer,
        axis_len,
        inner,
        ..
    } = *dims;
    let slice_len = product(op, &[axis_len, inner])?;
    let total = product(op, &[outer, slice_len])?;
    let mut out = Scratch::<f32>::try_alloc(total, budget)?;
    scoped::chunks_into_n(
        exec,
        [out.as_mut_slice()],
        outer,
        [slice_len],
        (CHUNK / slice_len.max(1)).max(1),
        |range, [dst]| {
            dst.fill(0.0);
            for (local_o, o) in range.enumerate() {
                let dst_base = local_o * slice_len;
                let in_base = o * slice_len;
                let go_base = o * inner;
                for i in 0..inner {
                    let mut best_k = 0usize;
                    let mut best = input[in_base + i];
                    for k in 1..axis_len {
                        let v = input[in_base + k * inner + i];
                        if (is_max && v > best) || (!is_max && v < best) {
                            best = v;
                            best_k = k;
                        }
                    }
                    dst[dst_base + best_k * inner + i] = grad_output[go_base + i];
                }
            }
            Ok(())
        },
    )?;
    scanned_f32(op, exec, out, in_shape)
}

pub(crate) fn log_softmax_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    x: &[f32],
    dims: RmsDims,
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    let RmsDims { rows, dim } = dims;
    let n = product(op, &[rows, dim])?;
    if x.len() != n {
        return Err(shape(op, "log_softmax data length does not match shape"));
    }
    let mut out = Scratch::<f32>::try_alloc(n, budget)?;
    scoped::chunks_into_n(
        exec,
        [out.as_mut_slice()],
        rows,
        [dim],
        (CHUNK / dim.max(1)).max(1),
        |range, [dst]| {
            let src = &x[range.start * dim..range.end * dim];
            for (d_row, x_row) in dst.chunks_exact_mut(dim).zip(src.chunks_exact(dim)) {
                let mut m = x_row[0];
                for &v in &x_row[1..] {
                    if v > m {
                        m = v;
                    }
                }
                let md = f64::from(m);
                let mut sum_exp = 0.0f64;
                for &v in x_row {
                    sum_exp += exp_f64(f64::from(v) - md);
                }
                let lse = md + ln_f64(sum_exp);
                for (d, &v) in d_row.iter_mut().zip(x_row) {
                    *d = (f64::from(v) - lse) as f32;
                }
            }
            Ok(())
        },
    )?;
    scanned_f32(op, exec, out, out_shape)
}

pub(crate) fn log_softmax_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    y: &[f32],
    grad_y: &[f32],
    dims: RmsDims,
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    let RmsDims { rows, dim } = dims;
    let n = product(op, &[rows, dim])?;
    if y.len() != n || grad_y.len() != n {
        return Err(shape(
            op,
            "log_softmax backward data length does not match shape",
        ));
    }
    let mut out = Scratch::<f32>::try_alloc(n, budget)?;
    scoped::chunks_into_n(
        exec,
        [out.as_mut_slice()],
        rows,
        [dim],
        (CHUNK / dim.max(1)).max(1),
        |range, [dst]| {
            let ys = &y[range.start * dim..range.end * dim];
            let gs = &grad_y[range.start * dim..range.end * dim];
            for (d_row, (y_row, g_row)) in dst
                .chunks_exact_mut(dim)
                .zip(ys.chunks_exact(dim).zip(gs.chunks_exact(dim)))
            {
                let mut sum_g = 0.0f64;
                for &g in g_row {
                    sum_g += f64::from(g);
                }
                for ((d, &lv), &g) in d_row.iter_mut().zip(y_row).zip(g_row) {
                    *d = (f64::from(g) - exp_f64(f64::from(lv)) * sum_g) as f32;
                }
            }
            Ok(())
        },
    )?;
    scanned_f32(op, exec, out, out_shape)
}

#[inline]
fn sigmoid_f64(xd: f64) -> f64 {
    if xd >= 0.0 {
        1.0 / (1.0 + exp_f64(-xd))
    } else {
        let e = exp_f64(xd);
        e / (1.0 + e)
    }
}

#[inline]
fn softplus_scalar_f64(x: f32) -> f32 {
    let xd = f64::from(x);
    let y = if xd >= 0.0 {
        xd + log1p_f64(exp_f64(-xd))
    } else {
        log1p_f64(exp_f64(xd))
    };
    y as f32
}

pub(crate) fn softplus_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    x: &[f32],
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    unary_map(op, budget, exec, out_shape, x, softplus_scalar_f64)
}

pub(crate) fn softplus_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    x: &[f32],
    grad_y: &[f32],
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    binary_map(op, budget, exec, out_shape, x, grad_y, |v, g| {
        (f64::from(g) * sigmoid_f64(f64::from(v))) as f32
    })
}

fn check_sequence_targets(
    op: &'static str,
    targets: &[u32],
    vocab: usize,
    ignore_index: Option<u32>,
) -> Result<(), OjasError> {
    for (row, &t) in targets.iter().enumerate() {
        if ignore_index == Some(t) {
            continue;
        }
        if (t as usize) >= vocab {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("target {t} at row {row} is out of range for vocab {vocab}"),
            });
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sequence_log_probs_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    logits: &[f32],
    targets: &[u32],
    ignore_index: Option<u32>,
    dims: CeDims,
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    let CeDims { rows, vocab } = dims;
    let n = product(op, &[rows, vocab])?;
    if logits.len() != n || targets.len() != rows {
        return Err(shape(
            op,
            "sequence_log_probs data length does not match shape",
        ));
    }
    check_sequence_targets(op, targets, vocab, ignore_index)?;
    let mut out = Scratch::<f32>::try_alloc(rows, budget)?;
    scoped::reduce_into_n(
        exec,
        [out.as_mut_slice()],
        rows,
        [1],
        (CHUNK / vocab.max(1)).max(1),
        |range, [dst]| {
            for (local_r, dst_val) in dst.iter_mut().enumerate() {
                let r = range.start + local_r;
                let t = targets[r];
                if ignore_index == Some(t) {
                    *dst_val = 0.0;
                    continue;
                }
                let t_idx = t as usize;
                let row = &logits[r * vocab..(r + 1) * vocab];
                let mut m = row[0];
                for &v in &row[1..] {
                    if v > m {
                        m = v;
                    }
                }
                let md = f64::from(m);
                let mut sum_other = 0.0f64;
                for (v_idx, &v) in row.iter().enumerate() {
                    if v_idx != t_idx {
                        sum_other += exp_f64(f64::from(v) - md);
                    }
                }
                let lp = if row[t_idx] == m {
                    -log1p_f64(sum_other)
                } else {
                    let t_diff = f64::from(row[t_idx]) - md;
                    let total = exp_f64(t_diff) + sum_other;
                    t_diff - ln_f64(total)
                };
                *dst_val = lp as f32;
            }
            Ok(())
        },
    )?;
    scanned_f32(op, exec, out, out_shape)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sequence_log_probs_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    logits: &[f32],
    targets: &[u32],
    grad_y: &[f32],
    ignore_index: Option<u32>,
    dims: CeDims,
    logits_shape: &[usize],
) -> Result<Tensor, OjasError> {
    let CeDims { rows, vocab } = dims;
    let n = product(op, &[rows, vocab])?;
    if logits.len() != n || targets.len() != rows || grad_y.len() != rows {
        return Err(shape(
            op,
            "sequence_log_probs backward data length does not match shape",
        ));
    }
    check_sequence_targets(op, targets, vocab, ignore_index)?;
    let mut out = Scratch::<f32>::try_alloc(n, budget)?;
    scoped::chunks_into_n(
        exec,
        [out.as_mut_slice()],
        rows,
        [vocab],
        (CHUNK / vocab.max(1)).max(1),
        |range, [dst]| {
            for (local_r, d_row) in dst.chunks_exact_mut(vocab).enumerate() {
                let r = range.start + local_r;
                let t = targets[r];
                if ignore_index == Some(t) {
                    d_row.fill(0.0);
                    continue;
                }
                let t_idx = t as usize;
                let row = &logits[r * vocab..(r + 1) * vocab];
                let mut m = row[0];
                for &v in &row[1..] {
                    if v > m {
                        m = v;
                    }
                }
                let md = f64::from(m);
                let mut sum_other = 0.0f64;
                for (v_idx, &v) in row.iter().enumerate() {
                    if v_idx != t_idx {
                        sum_other += exp_f64(f64::from(v) - md);
                    }
                }
                let t_term = exp_f64(f64::from(row[t_idx]) - md);
                let total = t_term + sum_other;
                let gd = f64::from(grad_y[r]);
                for (v_idx, (d, &v)) in d_row.iter_mut().zip(row).enumerate() {
                    if v_idx == t_idx {
                        *d = (gd * (sum_other / total)) as f32;
                    } else {
                        let p = exp_f64(f64::from(v) - md) / total;
                        *d = (-gd * p) as f32;
                    }
                }
            }
            Ok(())
        },
    )?;
    scanned_f32(op, exec, out, logits_shape)
}

#[derive(Clone, Copy)]
struct BcastAxis {
    extent: usize,
    out: usize,
    mate: usize,
}

/// Gather gradient for one operand of `broadcast_div`:
/// - `Operand::A`: `sum (g[o] / b[p])` in `f64`
/// - `Operand::B`: `sum (-g[o] * a[p] / (b[t] * b[t]))` in `f64`
#[allow(clippy::too_many_arguments)]
pub(crate) fn broadcast_div_grad(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    dims: &BroadcastDims,
    which: Operand,
    a: &[f32],
    b: &[f32],
    g: &[f32],
    grad_shape: &[usize],
) -> Result<Tensor, OjasError> {
    let out_shape = dims.out_shape.as_slice();
    let (own, mate) = match which {
        Operand::A => (&dims.a_strides, &dims.b_strides),
        Operand::B => (&dims.b_strides, &dims.a_strides),
    };
    if g.len() != product(op, out_shape)? {
        return Err(shape(op, "broadcast grad length does not match its shape"));
    }
    let rank = out_shape.len();
    let mut kept = Vec::with_capacity(rank);
    let mut reduced = Vec::with_capacity(rank);
    let mut run = 1usize;
    for axis in (0..rank).rev() {
        let extent = out_shape[axis];
        let ax = BcastAxis {
            extent,
            out: run,
            mate: mate[axis],
        };
        run = run.saturating_mul(extent);
        if own[axis] != 0 {
            kept.push(ax);
        } else if extent > 1 {
            reduced.push(ax);
        }
    }
    kept.reverse();
    reduced.reverse();
    let kept_extents: Vec<usize> = kept.iter().map(|ax| ax.extent).collect();
    let count = product(op, &kept_extents)?;
    if count != product(op, grad_shape)? {
        return Err(shape(op, "broadcast grad shape does not match its operand"));
    }
    let (inner, outer) = match reduced.split_last() {
        Some((inner, outer)) => (Some(*inner), outer),
        None => (None, &[][..]),
    };

    let mut out = Scratch::<f32>::try_alloc(count, budget)?;
    scoped::chunks_into_n(
        exec,
        [out.as_mut_slice()],
        count,
        [1],
        CHUNK,
        |range, [dst]| {
            let mut idx = vec![0usize; outer.len()];
            for (slot, t) in dst.iter_mut().zip(range) {
                let (mut base_o, mut base_p) = (0usize, 0usize);
                let mut rest = t;
                for ax in kept.iter().rev() {
                    let coord = rest % ax.extent;
                    rest /= ax.extent;
                    base_o += coord * ax.out;
                    base_p += coord * ax.mate;
                }
                let (mut o, mut p) = (base_o, base_p);
                idx.fill(0);
                let mut acc = 0.0f64;
                let b_self = match which {
                    Operand::A => 0.0f64,
                    Operand::B => f64::from(b[t]),
                };
                let mut bad = matches!(which, Operand::B) && b_self == 0.0;
                if !bad {
                    loop {
                        match inner {
                            Some(ax) => {
                                let (mut oi, mut pi) = (o, p);
                                for _ in 0..ax.extent {
                                    match which {
                                        Operand::A => {
                                            let bv = f64::from(b[pi]);
                                            if bv == 0.0 {
                                                bad = true;
                                                break;
                                            }
                                            acc += f64::from(g[oi]) / bv;
                                        }
                                        Operand::B => {
                                            acc += -f64::from(g[oi]) * f64::from(a[pi])
                                                / (b_self * b_self);
                                        }
                                    }
                                    oi += ax.out;
                                    pi += ax.mate;
                                }
                            }
                            None => match which {
                                Operand::A => {
                                    let bv = f64::from(b[p]);
                                    if bv == 0.0 {
                                        bad = true;
                                    } else {
                                        acc += f64::from(g[o]) / bv;
                                    }
                                }
                                Operand::B => {
                                    acc += -f64::from(g[o]) * f64::from(a[p]) / (b_self * b_self);
                                }
                            },
                        }
                        if bad {
                            break;
                        }
                        let mut done = true;
                        for (k, ax) in outer.iter().enumerate().rev() {
                            idx[k] += 1;
                            o += ax.out;
                            p += ax.mate;
                            if idx[k] < ax.extent {
                                done = false;
                                break;
                            }
                            o -= idx[k] * ax.out;
                            p -= idx[k] * ax.mate;
                            idx[k] = 0;
                        }
                        if done {
                            break;
                        }
                    }
                }
                *slot = if bad { f32::NAN } else { acc as f32 };
            }
            Ok(())
        },
    )?;
    scanned_f32(op, exec, out, grad_shape)
}

pub(crate) struct BceSlices<'a> {
    pub(crate) reduction: LossReduction,
    pub(crate) pos_weight: Option<&'a [f32]>,
    pub(crate) weight: Option<&'a [f32]>,
    pub(crate) mask: Option<&'a [f32]>,
}

fn validate_bce_opt_values(op: &'static str, opts: &BceSlices<'_>) -> Result<(), OjasError> {
    if let Some(pw) = opts.pos_weight {
        for &v in pw {
            if v < 0.0 {
                return Err(OjasError::OutOfRange {
                    op,
                    detail: format!("bce pos_weight {v} must be non-negative"),
                });
            }
        }
    }
    if let Some(w) = opts.weight {
        for &v in w {
            if v < 0.0 {
                return Err(OjasError::OutOfRange {
                    op,
                    detail: format!("bce weight {v} must be non-negative"),
                });
            }
        }
    }
    if let Some(m) = opts.mask {
        for &v in m {
            if v < 0.0 {
                return Err(OjasError::OutOfRange {
                    op,
                    detail: format!("bce mask {v} must be non-negative"),
                });
            }
        }
    }
    Ok(())
}

pub(crate) fn bce_loss_with_opts_forward(
    op: &'static str,
    budget: &Budget,
    shape: &[usize],
    pred: &[f32],
    target: &[f32],
    opts: BceSlices<'_>,
) -> Result<Tensor, OjasError> {
    validate_bce_opt_values(op, &opts)?;
    let n = pred.len();
    let mut elem_out = match opts.reduction {
        LossReduction::None => Some(Scratch::<f32>::try_alloc(n, budget)?),
        LossReduction::Mean | LossReduction::Sum => None,
    };
    let mut sum = 0.0f64;
    let mut valid = 0usize;
    for i in 0..n {
        let p = pred[i];
        let t = target[i];
        if !(0.0..=1.0).contains(&p) {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("bce_loss pred {p} must be in [0, 1]"),
            });
        }
        if !(0.0..=1.0).contains(&t) {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("bce_loss target {t} must be in [0, 1]"),
            });
        }
        let active = opts.mask.is_none_or(|m| m[i] != 0.0);
        if !active {
            if let Some(buf) = elem_out.as_mut() {
                buf.as_mut_slice()[i] = 0.0;
            }
            continue;
        }
        valid += 1;
        let pw = opts
            .pos_weight
            .map_or(1.0f64, |pw| f64::from(pw[i % pw.len()]));
        let w = opts.weight.map_or(1.0f64, |w| f64::from(w[i]));
        let td = f64::from(t);
        let pd = f64::from(p);
        let term1 = if td == 0.0 || pw == 0.0 {
            0.0
        } else if p == 0.0 {
            return Err(nonfinite(op));
        } else {
            pw * td * ln_f64(pd)
        };
        let term2 = if td == 1.0 {
            0.0
        } else if p == 1.0 {
            return Err(nonfinite(op));
        } else {
            (1.0 - td) * ln_f64(1.0 - pd)
        };
        let loss_i = -w * (term1 + term2);
        if !loss_i.is_finite() {
            return Err(nonfinite(op));
        }
        if let Some(buf) = elem_out.as_mut() {
            let v = loss_i as f32;
            if !v.is_finite() {
                return Err(nonfinite(op));
            }
            buf.as_mut_slice()[i] = v;
        } else {
            sum += loss_i;
        }
    }
    match opts.reduction {
        LossReduction::None => {
            let buf = elem_out.expect("allocated for LossReduction::None");
            Tensor::from_f32(buf.as_slice(), shape, budget)
        }
        LossReduction::Sum => {
            let val = sum as f32;
            if !val.is_finite() {
                return Err(nonfinite(op));
            }
            Tensor::from_f32(&[val], &[1], budget)
        }
        LossReduction::Mean => {
            if valid == 0 {
                return Err(nonfinite(op));
            }
            let mean = (sum / valid as f64) as f32;
            if !mean.is_finite() {
                return Err(nonfinite(op));
            }
            Tensor::from_f32(&[mean], &[1], budget)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn bce_loss_with_opts_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    pred: &[f32],
    target: &[f32],
    grad_output: Option<&[f32]>,
    opts: BceSlices<'_>,
) -> Result<Tensor, OjasError> {
    validate_bce_opt_values(op, &opts)?;
    let n = pred.len();
    let mut valid = 0usize;
    for i in 0..n {
        let p = pred[i];
        let t = target[i];
        if !(0.0..=1.0).contains(&p) {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("bce_loss pred {p} must be in [0, 1]"),
            });
        }
        if !(0.0..=1.0).contains(&t) {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("bce_loss target {t} must be in [0, 1]"),
            });
        }
        if opts.mask.is_none_or(|m| m[i] != 0.0) {
            valid += 1;
        }
    }
    let scale_factor = match opts.reduction {
        LossReduction::Mean => {
            if valid == 0 {
                return Err(nonfinite(op));
            }
            1.0f64 / valid as f64
        }
        LossReduction::Sum | LossReduction::None => 1.0f64,
    };
    let mut out = Scratch::<f32>::try_alloc(n, budget)?;
    scoped::chunks_into_n(exec, [out.as_mut_slice()], n, [1], CHUNK, |range, [dst]| {
        for (local_i, i) in range.enumerate() {
            if !opts.mask.is_none_or(|m| m[i] != 0.0) {
                dst[local_i] = 0.0;
                continue;
            }
            let p = pred[i];
            let t = target[i];
            if p == 0.0 || p == 1.0 {
                dst[local_i] = f32::NAN;
                continue;
            }
            let pd = f64::from(p);
            let td = f64::from(t);
            let pw = opts
                .pos_weight
                .map_or(1.0f64, |pw| f64::from(pw[i % pw.len()]));
            let w = opts.weight.map_or(1.0f64, |w| f64::from(w[i]));
            let g = match (grad_output, opts.reduction) {
                (None, _) => 1.0f64,
                (Some(go), LossReduction::None) => f64::from(go[i]),
                (Some(go), LossReduction::Mean | LossReduction::Sum) => f64::from(go[0]),
            };
            let num = (1.0 - td) * pd - pw * td * (1.0 - pd);
            let den = pd * (1.0 - pd);
            dst[local_i] = ((num / den) * w * g * scale_factor) as f32;
        }
        Ok(())
    })?;
    scanned_f32(op, exec, out, shape)
}

pub(crate) fn bce_loss_forward(
    op: &'static str,
    budget: &Budget,
    pred: &[f32],
    target: &[f32],
) -> Result<Tensor, OjasError> {
    let mut sum = 0.0f64;
    for (&p, &t) in pred.iter().zip(target) {
        if !(0.0..=1.0).contains(&p) {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("bce_loss pred {p} must be in [0, 1]"),
            });
        }
        if !(0.0..=1.0).contains(&t) {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("bce_loss target {t} must be in [0, 1]"),
            });
        }
        let pd = f64::from(p);
        let td = f64::from(t);
        let term1 = if td == 0.0 {
            0.0
        } else if pd == 0.0 {
            return Err(nonfinite(op));
        } else {
            td * ln_f64(pd)
        };
        let term2 = if td == 1.0 {
            0.0
        } else if pd == 1.0 {
            return Err(nonfinite(op));
        } else {
            (1.0 - td) * ln_f64(1.0 - pd)
        };
        sum += -(term1 + term2);
    }
    let mean = (sum / pred.len() as f64) as f32;
    if !mean.is_finite() {
        return Err(nonfinite(op));
    }
    Tensor::from_f32(&[mean], &[1], budget)
}

pub(crate) fn bce_loss_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    pred: &[f32],
    target: &[f32],
) -> Result<Tensor, OjasError> {
    for (&p, &t) in pred.iter().zip(target) {
        if !(0.0..=1.0).contains(&p) {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("bce_loss pred {p} must be in [0, 1]"),
            });
        }
        if !(0.0..=1.0).contains(&t) {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("bce_loss target {t} must be in [0, 1]"),
            });
        }
    }
    let inv_n = 1.0f64 / pred.len() as f64;
    binary_map(op, budget, exec, shape, pred, target, |p, t| {
        if p == 0.0 || p == 1.0 {
            f32::NAN
        } else {
            let pd = f64::from(p);
            let td = f64::from(t);
            (((pd - td) / (pd * (1.0 - pd))) * inv_n) as f32
        }
    })
}

pub(crate) fn bce_with_logits_with_opts_forward(
    op: &'static str,
    budget: &Budget,
    shape: &[usize],
    logits: &[f32],
    target: &[f32],
    opts: BceSlices<'_>,
) -> Result<Tensor, OjasError> {
    validate_bce_opt_values(op, &opts)?;
    let n = logits.len();
    let mut elem_out = match opts.reduction {
        LossReduction::None => Some(Scratch::<f32>::try_alloc(n, budget)?),
        LossReduction::Mean | LossReduction::Sum => None,
    };
    let mut sum = 0.0f64;
    let mut valid = 0usize;
    for i in 0..n {
        let active = opts.mask.is_none_or(|m| m[i] != 0.0);
        if !active {
            if let Some(buf) = elem_out.as_mut() {
                buf.as_mut_slice()[i] = 0.0;
            }
            continue;
        }
        valid += 1;
        let x = logits[i];
        let xd = f64::from(x);
        let td = f64::from(target[i]);
        let pw = opts
            .pos_weight
            .map_or(1.0f64, |pw| f64::from(pw[i % pw.len()]));
        let w = opts.weight.map_or(1.0f64, |w| f64::from(w[i]));
        let base = if xd >= 0.0 {
            (1.0 - td) * xd
        } else {
            -pw * td * xd
        };
        let log_weight = 1.0 + (pw - 1.0) * td;
        let loss_i = w * (base + log_weight * log1p_f64(exp_f64(-xd.abs())));
        if !loss_i.is_finite() {
            return Err(nonfinite(op));
        }
        if let Some(buf) = elem_out.as_mut() {
            let v = loss_i as f32;
            if !v.is_finite() {
                return Err(nonfinite(op));
            }
            buf.as_mut_slice()[i] = v;
        } else {
            sum += loss_i;
        }
    }
    match opts.reduction {
        LossReduction::None => {
            let buf = elem_out.expect("allocated for LossReduction::None");
            Tensor::from_f32(buf.as_slice(), shape, budget)
        }
        LossReduction::Sum => {
            let val = sum as f32;
            if !val.is_finite() {
                return Err(nonfinite(op));
            }
            Tensor::from_f32(&[val], &[1], budget)
        }
        LossReduction::Mean => {
            if valid == 0 {
                return Err(nonfinite(op));
            }
            let mean = (sum / valid as f64) as f32;
            if !mean.is_finite() {
                return Err(nonfinite(op));
            }
            Tensor::from_f32(&[mean], &[1], budget)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn bce_with_logits_with_opts_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    logits: &[f32],
    target: &[f32],
    grad_output: Option<&[f32]>,
    opts: BceSlices<'_>,
) -> Result<Tensor, OjasError> {
    validate_bce_opt_values(op, &opts)?;
    let n = logits.len();
    let valid = match opts.mask {
        None => n,
        Some(m) => m.iter().filter(|&&v| v != 0.0).count(),
    };
    let scale_factor = match opts.reduction {
        LossReduction::Mean => {
            if valid == 0 {
                return Err(nonfinite(op));
            }
            1.0f64 / valid as f64
        }
        LossReduction::Sum | LossReduction::None => 1.0f64,
    };
    let mut out = Scratch::<f32>::try_alloc(n, budget)?;
    scoped::chunks_into_n(exec, [out.as_mut_slice()], n, [1], CHUNK, |range, [dst]| {
        for (local_i, i) in range.enumerate() {
            if !opts.mask.is_none_or(|m| m[i] != 0.0) {
                dst[local_i] = 0.0;
                continue;
            }
            let x = logits[i];
            let td = f64::from(target[i]);
            let pw = opts
                .pos_weight
                .map_or(1.0f64, |pw| f64::from(pw[i % pw.len()]));
            let w = opts.weight.map_or(1.0f64, |w| f64::from(w[i]));
            let g = match (grad_output, opts.reduction) {
                (None, _) => 1.0f64,
                (Some(go), LossReduction::None) => f64::from(go[i]),
                (Some(go), LossReduction::Mean | LossReduction::Sum) => f64::from(go[0]),
            };
            let sig = if x >= 0.0 {
                1.0 / (1.0 + exp_f64(-f64::from(x)))
            } else {
                let e = exp_f64(f64::from(x));
                e / (1.0 + e)
            };
            let d_i = sig * (1.0 + (pw - 1.0) * td) - pw * td;
            dst[local_i] = (d_i * w * g * scale_factor) as f32;
        }
        Ok(())
    })?;
    scanned_f32(op, exec, out, shape)
}

pub(crate) fn bce_with_logits_forward(
    op: &'static str,
    budget: &Budget,
    logits: &[f32],
    target: &[f32],
) -> Result<Tensor, OjasError> {
    let mut sum = 0.0f64;
    for (&x, &t) in logits.iter().zip(target) {
        let xd = f64::from(x);
        let td = f64::from(t);
        let max_val = xd.max(0.0);
        sum += max_val - xd * td + log1p_f64(exp_f64(-xd.abs()));
    }
    let mean = (sum / logits.len() as f64) as f32;
    if !mean.is_finite() {
        return Err(nonfinite(op));
    }
    Tensor::from_f32(&[mean], &[1], budget)
}

pub(crate) fn bce_with_logits_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    logits: &[f32],
    target: &[f32],
) -> Result<Tensor, OjasError> {
    let inv_n = 1.0f64 / logits.len() as f64;
    binary_map(op, budget, exec, shape, logits, target, |x, t| {
        let xd = f64::from(x);
        let sig = if xd >= 0.0 {
            1.0 / (1.0 + exp_f64(-xd))
        } else {
            let e = exp_f64(xd);
            e / (1.0 + e)
        };
        ((sig - f64::from(t)) * inv_n) as f32
    })
}

pub(crate) fn log_sigmoid_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    input: &[f32],
) -> Result<Tensor, OjasError> {
    unary_map(op, budget, exec, shape, input, |x| {
        let xd = f64::from(x);
        (xd.min(0.0) - log1p_f64(exp_f64(-xd.abs()))) as f32
    })
}

pub(crate) fn log_sigmoid_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    input: &[f32],
    grad_output: &[f32],
) -> Result<Tensor, OjasError> {
    binary_map(op, budget, exec, shape, input, grad_output, |x, g| {
        let xd = f64::from(x);
        let sig_neg = if xd <= 0.0 {
            1.0 / (1.0 + exp_f64(xd))
        } else {
            let e = exp_f64(-xd);
            e / (1.0 + e)
        };
        (f64::from(g) * sig_neg) as f32
    })
}

pub(crate) fn kl_div_forward(
    op: &'static str,
    budget: &Budget,
    log_probs: &[f32],
    targets: &[f32],
) -> Result<Tensor, OjasError> {
    let mut sum = 0.0f64;
    for (&lp, &q) in log_probs.iter().zip(targets) {
        if q < 0.0 {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("kl_div target {q} must be non-negative"),
            });
        }
        if q > 0.0 {
            let qd = f64::from(q);
            sum += qd * (ln_f64(qd) - f64::from(lp));
        }
    }
    let mean = (sum / log_probs.len() as f64) as f32;
    if !mean.is_finite() {
        return Err(nonfinite(op));
    }
    Tensor::from_f32(&[mean], &[1], budget)
}

pub(crate) fn kl_div_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    targets: &[f32],
) -> Result<Tensor, OjasError> {
    for &q in targets {
        if q < 0.0 {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("kl_div target {q} must be non-negative"),
            });
        }
    }
    let inv_n = 1.0f64 / targets.len() as f64;
    unary_map(op, budget, exec, shape, targets, |q| {
        if q == 0.0 {
            0.0
        } else {
            (-f64::from(q) * inv_n) as f32
        }
    })
}

pub(crate) fn nll_loss_forward(
    op: &'static str,
    budget: &Budget,
    log_probs: &[f32],
    targets: &[u32],
    dims: CeDims,
    ignore_index: Option<u32>,
) -> Result<Tensor, OjasError> {
    let CeDims { rows, vocab } = dims;
    let mut sum = 0.0f64;
    let mut valid = 0usize;
    for (r, &t) in targets.iter().enumerate() {
        if ignore_index == Some(t) {
            continue;
        }
        let c = t as usize;
        if c >= vocab {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("target {t} out of range for {vocab} classes"),
            });
        }
        sum += -f64::from(log_probs[r * vocab + c]);
        valid += 1;
    }
    if valid == 0 {
        return Err(nonfinite(op));
    }
    debug_assert_eq!(targets.len(), rows);
    let mean = (sum / valid as f64) as f32;
    if !mean.is_finite() {
        return Err(nonfinite(op));
    }
    Tensor::from_f32(&[mean], &[1], budget)
}

pub(crate) fn nll_loss_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    shape: &[usize],
    targets: &[u32],
    dims: CeDims,
    ignore_index: Option<u32>,
) -> Result<Tensor, OjasError> {
    let CeDims { rows, vocab } = dims;
    let mut valid = 0usize;
    for &t in targets {
        if ignore_index == Some(t) {
            continue;
        }
        if (t as usize) >= vocab {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("target {t} out of range for {vocab} classes"),
            });
        }
        valid += 1;
    }
    if valid == 0 {
        return Err(nonfinite(op));
    }
    let scale = (-1.0f64 / valid as f64) as f32;
    let total = product(op, &[rows, vocab])?;
    let mut out = Scratch::<f32>::try_alloc(total, budget)?;
    scoped::chunks_into_n(
        exec,
        [out.as_mut_slice()],
        rows,
        [vocab],
        (CHUNK / vocab.max(1)).max(1),
        |range, [dst]| {
            dst.fill(0.0);
            for (local_r, r) in range.enumerate() {
                let t = targets[r];
                if ignore_index == Some(t) {
                    continue;
                }
                dst[local_r * vocab + t as usize] = scale;
            }
            Ok(())
        },
    )?;
    scanned_f32(op, exec, out, shape)
}
