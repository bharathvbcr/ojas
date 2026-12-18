//! `tanh` and its gradient from the output, for [`crate::BackendFloat::tanh_forward`]
//! and [`crate::BackendFloat::tanh_backward`].
//!
//! Like [`crate::gelu_tanh_exact`] this is plain `f64` arithmetic over
//! [`crate::exp_exact`]'s exponential: no libm call (libm `tanh` differs
//! between platforms) and no fused multiply-add, so the bits are the same
//! everywhere and under every thread count.
//!
//! For `|x| >= 0.1` it is `(1 - e) / (1 + e)` with `e = e^(-2|x|)`, where the
//! subtraction loses at most three of the 53 bits. Below that `1 - e` would
//! cancel, so the Taylor series through `x^13` is used instead: its first
//! omitted term is below `2e-18` at `0.1`, under half an `f64` ulp of the
//! value. The sign is copied from the input, so `tanh(-0.0)` is `-0.0` as in
//! torch.

use crate::erf_exact::exp_neg;

/// Below this `|x|` the series is used.
const SERIES_BELOW: f64 = 0.1;

/// `tanh(x)` for finite `x`, from the Taylor series through `x^13` (Horner,
/// in `x^2`): `x - x^3/3 + 2x^5/15 - 17x^7/315 + 62x^9/2835 - 1382x^11/155925 +
/// 21844x^13/6081075`.
fn tanh_series(a: f64) -> f64 {
    let a2 = a * a;
    let poly = 1.0
        + a2 * (-1.0 / 3.0
            + a2 * (2.0 / 15.0
                + a2 * (-17.0 / 315.0
                    + a2 * (62.0 / 2835.0
                        + a2 * (-1382.0 / 155_925.0 + a2 * (21_844.0 / 6_081_075.0))))));
    a * poly
}

/// `tanh(x)` formed in pure-Rust `f64` arithmetic without calling platform
/// `libm`, so the bits are identical across platforms. NaN stays NaN; an
/// infinity is `+-1.0`; `-0.0` preserves its sign.
pub fn tanh_f64(xd: f64) -> f64 {
    if xd.is_nan() {
        return f64::NAN;
    }
    let a = xd.abs();
    let t = if a < SERIES_BELOW {
        tanh_series(a)
    } else {
        let e = exp_neg(2.0 * a);
        (1.0 - e) / (1.0 + e)
    };
    t.copysign(xd)
}

/// `tanh(x)` formed in `f64` and rounded once to `f32`, the same bits on every
/// platform. NaN stays NaN; an infinity is `+-1` (the backend refuses a
/// non-finite operand before this runs).
pub fn tanh_exact(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    tanh_f64(f64::from(x)) as f32
}

/// `dy * (1 - y^2)` from the forward's output `y`, formed in `f64` and rounded
/// once to `f32`, the same bits on every platform. The square of an `f32` is
/// exact in `f64`, and so is `1 - y^2` for `|y| >= 0.25` (at most 51 bits);
/// for a smaller `|y|` that difference, and in every case the product with
/// `dy`, rounds once at `f64` precision (relative error `2^-53`) before the
/// `f32` rounding. NaN stays NaN.
pub fn tanh_backward_exact(y: f32, dy: f32) -> f32 {
    let yd = f64::from(y);
    (f64::from(dy) * (1.0 - yd * yd)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_libm_to_one_f32_rounding_across_the_series_seam() {
        let mut x = -12.0f64;
        while x <= 12.0 {
            let xf = x as f32;
            let want = f64::from(xf).tanh();
            let got = f64::from(tanh_exact(xf));
            let tol = 6.1e-8 * want.abs() + 1e-30;
            assert!((got - want).abs() <= tol, "x = {x}: {got} vs {want}");
            x += 0.0173;
        }
        for xf in [0.0999999f32, 0.1, 0.1000001, 1e-8, 1e-30, 3e-45, -0.05] {
            let want = f64::from(xf).tanh();
            let got = f64::from(tanh_exact(xf));
            assert!(
                (got - want).abs() <= 6.1e-8 * want.abs() + 1e-45,
                "x = {xf:e}: {got:e} vs {want:e}"
            );
        }
    }

    #[test]
    fn has_its_closed_form_values_and_signs() {
        assert_eq!(tanh_exact(0.0).to_bits(), 0.0f32.to_bits());
        assert_eq!(tanh_exact(-0.0).to_bits(), (-0.0f32).to_bits());
        assert_eq!(tanh_exact(20.0), 1.0);
        assert_eq!(tanh_exact(-20.0), -1.0);
        assert_eq!(tanh_exact(f32::MAX), 1.0);
        assert_eq!(tanh_exact(f32::MIN), -1.0);
        assert_eq!(tanh_exact(1e-30), 1e-30);
        assert!(tanh_exact(f32::NAN).is_nan());
        for x in [0.3f32, 1.7, 4.0] {
            assert_eq!(tanh_exact(-x), -tanh_exact(x), "x = {x}");
        }
    }

    #[test]
    fn backward_is_dy_times_one_minus_y_squared() {
        assert_eq!(tanh_backward_exact(0.0, 2.5), 2.5);
        assert_eq!(tanh_backward_exact(1.0, 2.5), 0.0);
        assert_eq!(tanh_backward_exact(-1.0, 2.5), 0.0);
        assert_eq!(tanh_backward_exact(0.5, 4.0), 3.0);
        assert_eq!(tanh_backward_exact(0.5, -4.0), -3.0);
        assert!(tanh_backward_exact(f32::NAN, 1.0).is_nan());
        // y one ulp below 1: 1 - y^2 = 2^-23 - 2^-48, formed exactly in f64.
        let y = f32::from_bits(0x3f7f_ffff);
        let want = (1.0f64 / 8_388_608.0 - 1.0f64 / 281_474_976_710_656.0) as f32;
        assert_eq!(tanh_backward_exact(y, 1.0), want);
    }
}
