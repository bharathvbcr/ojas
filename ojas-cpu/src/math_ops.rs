//! Elementwise math ops (`sub`, `div`, `pow`, `sqrt`, `exp`, `log`, seeded
//! `dropout`) and regression losses (`mse_loss`, `huber_loss`) on the CPU.
//!
//! Every op computes intermediate arithmetic in `f64` and rounds once to `f32`,
//! refusing any non-finite output via [`fill_rows`] / [`OjasError::NonFinite`].
//! Reductions (`mse_loss_forward`, `huber_loss_forward`) accumulate in
//! ascending index order in `f64`, and `dropout` uses a counter-based
//! SplitMix64 keyed by `(seed, element_index)`, so every op is bit-identical
//! across thread counts under [`ojas_core::Numerics::Exact`].

use ojas_core::{Budget, OjasError, Tensor};

use crate::pool::Exec;
use crate::validate::{alloc_f32, fill_rows};

/// Counter-based SplitMix64 uniform `[0, 1)` for `(seed, index)`.
#[inline]
fn dropout_u01(seed: u64, index: u64) -> f32 {
    let mut z = seed
        .wrapping_add(index.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    const INV_2_24: f32 = 1.0 / ((1u32 << 24) as f32);
    ((z >> 40) as u32 as f32) * INV_2_24
}

pub(crate) fn sub_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    a: &[f32],
    b: &[f32],
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    fill_rows(op, budget, exec, out_shape, a.len(), 1, |range, y| {
        for (o, (&va, &vb)) in y.iter_mut().zip(a[range.clone()].iter().zip(&b[range])) {
            *o = (f64::from(va) - f64::from(vb)) as f32;
        }
        Ok(())
    })
}

pub(crate) fn sub_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    gy: &[f32],
    out_shape: &[usize],
) -> Result<(Tensor, Tensor), OjasError> {
    let da = fill_rows(op, budget, exec, out_shape, gy.len(), 1, |range, y| {
        y.copy_from_slice(&gy[range]);
        Ok(())
    })?;
    let db = fill_rows(op, budget, exec, out_shape, gy.len(), 1, |range, y| {
        for (o, &g) in y.iter_mut().zip(&gy[range]) {
            *o = -g;
        }
        Ok(())
    })?;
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
    fill_rows(op, budget, exec, out_shape, a.len(), 1, |range, y| {
        for (o, (&va, &vb)) in y.iter_mut().zip(a[range.clone()].iter().zip(&b[range])) {
            let v = (f64::from(va) / f64::from(vb)) as f32;
            if !v.is_finite() {
                return Err(OjasError::NonFinite { op });
            }
            *o = v;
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
    gy: &[f32],
    out_shape: &[usize],
) -> Result<(Tensor, Tensor), OjasError> {
    let da = fill_rows(op, budget, exec, out_shape, a.len(), 1, |range, y| {
        for (o, (&vb, &g)) in y.iter_mut().zip(b[range.clone()].iter().zip(&gy[range])) {
            let v = (f64::from(g) / f64::from(vb)) as f32;
            if !v.is_finite() {
                return Err(OjasError::NonFinite { op });
            }
            *o = v;
        }
        Ok(())
    })?;
    let db = fill_rows(op, budget, exec, out_shape, a.len(), 1, |range, y| {
        for (o, ((&va, &vb), &g)) in y.iter_mut().zip(
            a[range.clone()]
                .iter()
                .zip(&b[range.clone()])
                .zip(&gy[range]),
        ) {
            let bf = f64::from(vb);
            let v = (-f64::from(g) * f64::from(va) / (bf * bf)) as f32;
            if !v.is_finite() {
                return Err(OjasError::NonFinite { op });
            }
            *o = v;
        }
        Ok(())
    })?;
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
    let p = f64::from(exponent);
    fill_rows(op, budget, exec, out_shape, x.len(), 1, |range, y| {
        for (o, &vx) in y.iter_mut().zip(&x[range]) {
            let v = f64::from(vx).powf(p) as f32;
            if !v.is_finite() {
                return Err(OjasError::NonFinite { op });
            }
            *o = v;
        }
        Ok(())
    })
}

pub(crate) fn pow_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    x: &[f32],
    gy: &[f32],
    exponent: f32,
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    let p = f64::from(exponent);
    fill_rows(op, budget, exec, out_shape, x.len(), 1, |range, y| {
        for (o, (&vx, &g)) in y.iter_mut().zip(x[range.clone()].iter().zip(&gy[range])) {
            let v = if p == 0.0 {
                0.0f32
            } else {
                (f64::from(g) * p * f64::from(vx).powf(p - 1.0)) as f32
            };
            if !v.is_finite() {
                return Err(OjasError::NonFinite { op });
            }
            *o = v;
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
    fill_rows(op, budget, exec, out_shape, x.len(), 1, |range, y| {
        for (o, &vx) in y.iter_mut().zip(&x[range]) {
            if vx < 0.0 {
                return Err(OjasError::NonFinite { op });
            }
            let v = f64::from(vx).sqrt() as f32;
            if !v.is_finite() {
                return Err(OjasError::NonFinite { op });
            }
            *o = v;
        }
        Ok(())
    })
}

pub(crate) fn sqrt_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    x: &[f32],
    gy: &[f32],
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    fill_rows(op, budget, exec, out_shape, x.len(), 1, |range, y| {
        for (o, (&vx, &g)) in y.iter_mut().zip(x[range.clone()].iter().zip(&gy[range])) {
            if vx <= 0.0 {
                return Err(OjasError::NonFinite { op });
            }
            let v = (f64::from(g) / (2.0 * f64::from(vx).sqrt())) as f32;
            if !v.is_finite() {
                return Err(OjasError::NonFinite { op });
            }
            *o = v;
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
    fill_rows(op, budget, exec, out_shape, x.len(), 1, |range, y| {
        for (o, &vx) in y.iter_mut().zip(&x[range]) {
            let v = f64::from(vx).exp() as f32;
            if !v.is_finite() {
                return Err(OjasError::NonFinite { op });
            }
            *o = v;
        }
        Ok(())
    })
}

pub(crate) fn exp_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    x: &[f32],
    gy: &[f32],
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    fill_rows(op, budget, exec, out_shape, x.len(), 1, |range, y| {
        for (o, (&vx, &g)) in y.iter_mut().zip(x[range.clone()].iter().zip(&gy[range])) {
            let v = (f64::from(g) * f64::from(vx).exp()) as f32;
            if !v.is_finite() {
                return Err(OjasError::NonFinite { op });
            }
            *o = v;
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
    fill_rows(op, budget, exec, out_shape, x.len(), 1, |range, y| {
        for (o, &vx) in y.iter_mut().zip(&x[range]) {
            if vx <= 0.0 {
                return Err(OjasError::NonFinite { op });
            }
            let v = f64::from(vx).ln() as f32;
            if !v.is_finite() {
                return Err(OjasError::NonFinite { op });
            }
            *o = v;
        }
        Ok(())
    })
}

pub(crate) fn log_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    x: &[f32],
    gy: &[f32],
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    fill_rows(op, budget, exec, out_shape, x.len(), 1, |range, y| {
        for (o, (&vx, &g)) in y.iter_mut().zip(x[range.clone()].iter().zip(&gy[range])) {
            if vx <= 0.0 {
                return Err(OjasError::NonFinite { op });
            }
            let v = (f64::from(g) / f64::from(vx)) as f32;
            if !v.is_finite() {
                return Err(OjasError::NonFinite { op });
            }
            *o = v;
        }
        Ok(())
    })
}

pub(crate) fn dropout_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    x: &[f32],
    p: f32,
    seed: u64,
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    let keep = 1.0 - f64::from(p);
    fill_rows(op, budget, exec, out_shape, x.len(), 1, |range, y| {
        for (idx, (o, &vx)) in range.clone().zip(y.iter_mut().zip(&x[range])) {
            if p == 0.0 {
                *o = vx;
            } else if dropout_u01(seed, idx as u64) < p {
                *o = 0.0;
            } else {
                let v = (f64::from(vx) / keep) as f32;
                if !v.is_finite() {
                    return Err(OjasError::NonFinite { op });
                }
                *o = v;
            }
        }
        Ok(())
    })
}

pub(crate) fn dropout_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    gy: &[f32],
    p: f32,
    seed: u64,
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    let keep = 1.0 - f64::from(p);
    fill_rows(op, budget, exec, out_shape, gy.len(), 1, |range, y| {
        for (idx, (o, &g)) in range.clone().zip(y.iter_mut().zip(&gy[range])) {
            if p == 0.0 {
                *o = g;
            } else if dropout_u01(seed, idx as u64) < p {
                *o = 0.0;
            } else {
                let v = (f64::from(g) / keep) as f32;
                if !v.is_finite() {
                    return Err(OjasError::NonFinite { op });
                }
                *o = v;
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
        return Err(OjasError::NonFinite { op });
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
    let scale = 2.0 / pred.len() as f64;
    fill_rows(op, budget, exec, out_shape, pred.len(), 1, |range, y| {
        for (o, (&p, &t)) in y
            .iter_mut()
            .zip(pred[range.clone()].iter().zip(&target[range]))
        {
            let v = ((f64::from(p) - f64::from(t)) * scale) as f32;
            if !v.is_finite() {
                return Err(OjasError::NonFinite { op });
            }
            *o = v;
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
    let d_lim = f64::from(delta);
    let mut sum = 0.0f64;
    for (&p, &t) in pred.iter().zip(target) {
        let diff = f64::from(p) - f64::from(t);
        let abs = diff.abs();
        sum += if abs <= d_lim {
            0.5 * diff * diff
        } else {
            d_lim * (abs - 0.5 * d_lim)
        };
    }
    let loss = (sum / pred.len() as f64) as f32;
    if !loss.is_finite() {
        return Err(OjasError::NonFinite { op });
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
    let d_lim = f64::from(delta);
    let inv_n = 1.0 / pred.len() as f64;
    fill_rows(op, budget, exec, out_shape, pred.len(), 1, |range, y| {
        for (o, (&p, &t)) in y
            .iter_mut()
            .zip(pred[range.clone()].iter().zip(&target[range]))
        {
            let diff = f64::from(p) - f64::from(t);
            let abs = diff.abs();
            let g = if abs <= d_lim {
                diff * inv_n
            } else {
                d_lim * diff.signum() * inv_n
            };
            let v = g as f32;
            if !v.is_finite() {
                return Err(OjasError::NonFinite { op });
            }
            *o = v;
        }
        Ok(())
    })
}
