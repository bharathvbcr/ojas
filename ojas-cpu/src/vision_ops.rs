//! The vision-op remainder on the CPU: `tanh`, the sum and mean over one
//! axis, and their backwards (card ft-4f11ce5a).
//!
//! These are the reference arms of the Metal kernels in
//! `ojas-metal/kernels/ojas_vision.metal`.
//!
//! - `tanh` is [`ojas_core::tanh_exact`] and its backward is
//!   [`ojas_core::tanh_backward_exact`] from the forward's output: plain `f64`
//!   arithmetic rounded once, so the bits are the same on every platform,
//!   under both numerics tiers and under every thread count.
//! - A reduction output is one `f64` sum ascending in the axis (`f64` holds
//!   the sum of any `f32` values exactly enough that the order is the only
//!   choice left, and it is fixed), rounded once to `f32`; the mean divides
//!   that sum by the extent in `f64` before the rounding. Each output is
//!   written by one thread, so no sum is split and no bits depend on the
//!   thread count or on `Numerics`.
//! - A reduction's backward is a gather: each input element reads its lane's
//!   gradient, and the mean divides it by the extent in `f64`, rounded once.
//!
//! Each output is scanned for NaN and infinity as it is stored
//! ([`fill_rows`]), so a sum that overflows `f32` is
//! [`OjasError::NonFinite`], not `inf`.

use ojas_core::shapes::ReduceDims;
use ojas_core::{tanh_backward_exact, tanh_exact, Budget, OjasError, Tensor};

use crate::pool::Exec;
use crate::validate::{fill_rows, product, shape};

/// `tanh` of every element.
pub(crate) fn tanh_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    x: &[f32],
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    fill_rows(op, budget, exec, out_shape, x.len(), 1, |range, y| {
        for (out, &v) in y.iter_mut().zip(&x[range]) {
            *out = tanh_exact(v);
        }
        Ok(())
    })
}

/// `g * (1 - y^2)` for the forward's output `y`.
pub(crate) fn tanh_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    y: &[f32],
    gy: &[f32],
    out_shape: &[usize],
) -> Result<Tensor, OjasError> {
    if y.len() != gy.len() {
        return Err(shape(op, "tanh backward data length does not match shape"));
    }
    fill_rows(op, budget, exec, out_shape, y.len(), 1, |range, out| {
        let each = y[range.clone()].iter().zip(&gy[range]);
        for (o, (&v, &g)) in out.iter_mut().zip(each) {
            *o = tanh_backward_exact(v, g);
        }
        Ok(())
    })
}

/// The sum (or, with `mean`, the mean) of `x` viewed as `[outer, axis_len,
/// inner]` over its middle axis: one output per `(outer, inner)` pair, each an
/// ascending `f64` sum. `dims` comes from [`ojas_core::shapes::reduce_sum_dims`] or
/// [`ojas_core::shapes::reduce_mean_dims`].
pub(crate) fn reduce_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    x: &[f32],
    dims: &ReduceDims,
    mean: bool,
) -> Result<Tensor, OjasError> {
    let ReduceDims {
        outer,
        axis_len,
        inner,
        ref out_shape,
    } = *dims;
    let outputs = product(op, &[outer, inner])?;
    if axis_len == 0 || x.len() != product(op, &[outer, axis_len, inner])? {
        return Err(shape(op, "reduce data length does not match shape"));
    }
    let count = axis_len as f64;
    fill_rows(op, budget, exec, out_shape, outputs, 1, |range, y| {
        for (out, r) in y.iter_mut().zip(range) {
            let (o, i) = (r / inner, r % inner);
            let base = o * axis_len * inner + i;
            let mut sum = 0.0f64;
            for a in 0..axis_len {
                sum += f64::from(x[base + a * inner]);
            }
            *out = (if mean { sum / count } else { sum }) as f32;
        }
        Ok(())
    })
}

/// The gradient of [`reduce_forward`]: `g` (shaped `[outer, inner]`) copied
/// along the axis into `out_shape` (`[outer, axis_len, inner]`), divided by the
/// extent in `f64` for the mean.
pub(crate) fn reduce_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    g: &[f32],
    dims: &ReduceDims,
    out_shape: &[usize],
    mean: bool,
) -> Result<Tensor, OjasError> {
    let ReduceDims {
        outer,
        axis_len,
        inner,
        ..
    } = *dims;
    if axis_len == 0 || g.len() != product(op, &[outer, inner])? {
        return Err(shape(
            op,
            "reduce backward data length does not match shape",
        ));
    }
    let rows = product(op, &[outer, axis_len])?;
    let count = axis_len as f64;
    fill_rows(op, budget, exec, out_shape, rows, inner, |range, dx| {
        for (dst, r) in dx.chunks_exact_mut(inner).zip(range) {
            let o = r / axis_len;
            let lane = &g[o * inner..(o + 1) * inner];
            if mean {
                for (out, &v) in dst.iter_mut().zip(lane) {
                    *out = (f64::from(v) / count) as f32;
                }
            } else {
                dst.copy_from_slice(lane);
            }
        }
        Ok(())
    })
}
