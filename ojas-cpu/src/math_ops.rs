//! Elementwise math ops (`sub`, `div`, `pow`, `sqrt`, `exp`, `log`, seeded
//! `dropout`) and regression losses (`mse_loss`, `l1_loss`, `huber_loss`).
//!
//! Every elementwise op computes each element independently, so parallel chunk
//! boundaries never affect output bits. Seeded dropout uses a counter-based
//! SplitMix64 hash of `(seed, element_index)`, making its mask and scaled
//! outputs 100% independent of thread count. Every regression loss reduces in
//! `f64` in ascending element order `0..n` and rounds once to `f32`, preserving
//! `Numerics::Exact` bit-identity across thread counts.

use ojas_core::{exp_exact, ln_exact, pow_backward_exact, pow_exact, Budget, OjasError, Tensor};

use crate::pool::{Exec, ROW_MIN_ELEMS};
use crate::validate::{alloc_f32, fill_outs_chunked, fill_rows, nonfinite};

/// Counter-based SplitMix64 hash for deterministic per-element dropout masks.
#[inline]
fn dropout_u01(seed: u64, index: usize) -> f64 {
    let mut z = seed.wrapping_add((index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    let bits = z ^ (z >> 31);
    ((bits >> 11) as f64) * (1.0f64 / (1u64 << 53) as f64)
}

pub(crate) fn sub_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    a: &[f32],
    b: &[f32],
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    fill_rows(op, budget, exec, out_shape, a.len(), 1, |range, dst| {
        for ((out, &av), &bv) in dst
            .iter_mut()
            .zip(&a[range.start..range.end])
            .zip(&b[range.start..range.end])
        {
            *out = av - bv;
        }
        Ok(())
    })
}

pub(crate) fn sub_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    g: &[f32],
    out_shape: &[usize],
) -> Result<(Tensor, Tensor), OjasError> {
    let ([da, db], _) = fill_outs_chunked(
        op,
        budget,
        exec,
        [out_shape, out_shape],
        g.len(),
        [1, 1],
        ROW_MIN_ELEMS,
        |range, [pa, pb]| {
            for ((oa, ob), &gv) in pa
                .iter_mut()
                .zip(pb.iter_mut())
                .zip(&g[range.start..range.end])
            {
                *oa = gv;
                *ob = -gv;
            }
            Ok(())
        },
    )?;
    Ok((da, db))
}

pub(crate) fn div_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    a: &[f32],
    b: &[f32],
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    fill_rows(op, budget, exec, out_shape, a.len(), 1, |range, dst| {
        for ((out, &av), &bv) in dst
            .iter_mut()
            .zip(&a[range.start..range.end])
            .zip(&b[range.start..range.end])
        {
            *out = av / bv;
        }
        Ok(())
    })
}

pub(crate) fn div_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    a: &[f32],
    b: &[f32],
    g: &[f32],
    out_shape: &[usize],
) -> Result<(Tensor, Tensor), OjasError> {
    let ([da, db], _) = fill_outs_chunked(
        op,
        budget,
        exec,
        [out_shape, out_shape],
        g.len(),
        [1, 1],
        ROW_MIN_ELEMS,
        |range, [pa, pb]| {
            for ((((oa, ob), &av), &bv), &gv) in pa
                .iter_mut()
                .zip(pb.iter_mut())
                .zip(&a[range.start..range.end])
                .zip(&b[range.start..range.end])
                .zip(&g[range.start..range.end])
            {
                let ad = f64::from(av);
                let bd = f64::from(bv);
                let gd = f64::from(gv);
                *oa = (gd / bd) as f32;
                *ob = (-gd * ad / (bd * bd)) as f32;
            }
            Ok(())
        },
    )?;
    Ok((da, db))
}

pub(crate) fn pow_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    x: &[f32],
    exponent: f32,
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    fill_rows(op, budget, exec, out_shape, x.len(), 1, |range, dst| {
        for (out, &xv) in dst.iter_mut().zip(&x[range.start..range.end]) {
            *out = pow_exact(xv, exponent);
        }
        Ok(())
    })
}

pub(crate) fn pow_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    x: &[f32],
    g: &[f32],
    exponent: f32,
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    fill_rows(op, budget, exec, out_shape, x.len(), 1, |range, dst| {
        for ((out, &xv), &gv) in dst
            .iter_mut()
            .zip(&x[range.start..range.end])
            .zip(&g[range.start..range.end])
        {
            *out = pow_backward_exact(xv, gv, exponent);
        }
        Ok(())
    })
}

pub(crate) fn sqrt_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    x: &[f32],
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    fill_rows(op, budget, exec, out_shape, x.len(), 1, |range, dst| {
        for (out, &xv) in dst.iter_mut().zip(&x[range.start..range.end]) {
            *out = if xv < 0.0 {
                f32::NAN
            } else {
                f64::from(xv).sqrt() as f32
            };
        }
        Ok(())
    })
}

pub(crate) fn sqrt_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    y: &[f32],
    g: &[f32],
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    fill_rows(op, budget, exec, out_shape, y.len(), 1, |range, dst| {
        for ((out, &yv), &gv) in dst
            .iter_mut()
            .zip(&y[range.start..range.end])
            .zip(&g[range.start..range.end])
        {
            *out = if yv <= 0.0 {
                f32::NAN
            } else {
                (f64::from(gv) / (2.0 * f64::from(yv))) as f32
            };
        }
        Ok(())
    })
}

pub(crate) fn exp_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    x: &[f32],
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    fill_rows(op, budget, exec, out_shape, x.len(), 1, |range, dst| {
        for (out, &xv) in dst.iter_mut().zip(&x[range.start..range.end]) {
            *out = exp_exact(xv);
        }
        Ok(())
    })
}

pub(crate) fn exp_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    y: &[f32],
    g: &[f32],
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    fill_rows(op, budget, exec, out_shape, y.len(), 1, |range, dst| {
        for ((out, &yv), &gv) in dst
            .iter_mut()
            .zip(&y[range.start..range.end])
            .zip(&g[range.start..range.end])
        {
            *out = (f64::from(gv) * f64::from(yv)) as f32;
        }
        Ok(())
    })
}

pub(crate) fn log_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    x: &[f32],
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    fill_rows(op, budget, exec, out_shape, x.len(), 1, |range, dst| {
        for (out, &xv) in dst.iter_mut().zip(&x[range.start..range.end]) {
            *out = ln_exact(xv);
        }
        Ok(())
    })
}

pub(crate) fn log_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    x: &[f32],
    g: &[f32],
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    fill_rows(op, budget, exec, out_shape, x.len(), 1, |range, dst| {
        for ((out, &xv), &gv) in dst
            .iter_mut()
            .zip(&x[range.start..range.end])
            .zip(&g[range.start..range.end])
        {
            *out = if xv <= 0.0 {
                f32::NAN
            } else {
                (f64::from(gv) / f64::from(xv)) as f32
            };
        }
        Ok(())
    })
}

pub(crate) fn dropout(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    x: &[f32],
    p: f32,
    seed: u64,
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    let p_f64 = f64::from(p);
    let keep_denom = 1.0 - p_f64;
    fill_rows(op, budget, exec, out_shape, x.len(), 1, |range, dst| {
        if p == 0.0 {
            dst.copy_from_slice(&x[range.start..range.end]);
        } else {
            for (offset, (out, &xv)) in dst.iter_mut().zip(&x[range.start..range.end]).enumerate() {
                let idx = range.start + offset;
                *out = if dropout_u01(seed, idx) >= p_f64 {
                    (f64::from(xv) / keep_denom) as f32
                } else {
                    0.0
                };
            }
        }
        Ok(())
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
    let loss = (sum / pred.len() as f64) as f32;
    if !loss.is_finite() {
        return Err(nonfinite(op));
    }
    alloc_f32(op, budget, &[loss], &[])
}

pub(crate) fn mse_loss_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    pred: &[f32],
    target: &[f32],
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    let n = pred.len() as f64;
    fill_rows(op, budget, exec, out_shape, pred.len(), 1, |range, dst| {
        for ((out, &p), &t) in dst
            .iter_mut()
            .zip(&pred[range.start..range.end])
            .zip(&target[range.start..range.end])
        {
            *out = (2.0 * (f64::from(p) - f64::from(t)) / n) as f32;
        }
        Ok(())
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
    let loss = (sum / pred.len() as f64) as f32;
    if !loss.is_finite() {
        return Err(nonfinite(op));
    }
    alloc_f32(op, budget, &[loss], &[])
}

pub(crate) fn l1_loss_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    pred: &[f32],
    target: &[f32],
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    let n = pred.len() as f64;
    fill_rows(op, budget, exec, out_shape, pred.len(), 1, |range, dst| {
        for ((out, &p), &t) in dst
            .iter_mut()
            .zip(&pred[range.start..range.end])
            .zip(&target[range.start..range.end])
        {
            let d = f64::from(p) - f64::from(t);
            let s = if d > 0.0 {
                1.0
            } else if d < 0.0 {
                -1.0
            } else {
                0.0
            };
            *out = (s / n) as f32;
        }
        Ok(())
    })
}

pub(crate) fn huber_loss_forward(
    op: &'static str,
    budget: &Budget,
    pred: &[f32],
    target: &[f32],
    delta: f32,
) -> Result<Tensor, OjasError> {
    let d = f64::from(delta);
    let mut sum = 0.0f64;
    for (&p, &t) in pred.iter().zip(target) {
        let abs_diff = (f64::from(p) - f64::from(t)).abs();
        sum += if abs_diff <= d {
            0.5 * abs_diff * abs_diff
        } else {
            d * (abs_diff - 0.5 * d)
        };
    }
    let loss = (sum / pred.len() as f64) as f32;
    if !loss.is_finite() {
        return Err(nonfinite(op));
    }
    alloc_f32(op, budget, &[loss], &[])
}

pub(crate) fn huber_loss_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    pred: &[f32],
    target: &[f32],
    delta: f32,
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    let d = f64::from(delta);
    let n = pred.len() as f64;
    fill_rows(op, budget, exec, out_shape, pred.len(), 1, |range, dst| {
        for ((out, &p), &t) in dst
            .iter_mut()
            .zip(&pred[range.start..range.end])
            .zip(&target[range.start..range.end])
        {
            let diff = f64::from(p) - f64::from(t);
            let grad = if diff.abs() <= d {
                diff
            } else if diff > 0.0 {
                d
            } else {
                -d
            };
            *out = (grad / n) as f32;
        }
        Ok(())
    })
}
