//! Elementwise math ops (`sub`, `div`, `pow`, `sqrt`, `exp`, `log`, seeded
//! `dropout`) and regression losses (`mse_loss`, `l1_loss`, `huber_loss`).
//!
//! Every op validates shapes and scalars through `ojas_core::*_dims`, refuses
//! non-finite inputs or outputs with [`OjasError::NonFinite`], charges all
//! buffers to `budget`, and produces bit-identical results across thread
//! counts under [`ojas_core::Numerics::Exact`].

use ojas_core::{
    exp_exact, ln_exact, mix_seed_stream, pow_exact, splitmix64_counter, Budget, OjasError,
    Scratch, StridedBroadcastDims, StridedUnaryDims, Tensor,
};

use crate::pool::scoped;
use crate::pool::Exec;
use crate::validate::{nonfinite, scanned_f32, StridedStorage};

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
    dims: &ojas_core::StridedBroadcastDims,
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
