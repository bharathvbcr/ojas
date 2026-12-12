//! `e^x` correctly rounded to `f32`, the exponential of
//! [`crate::Numerics::Exact`]. Plain `f64` arithmetic with no fused
//! multiply-add and no libm call, so the bits are the same on every
//! platform; libm `expf` is not (`expf(-2^-25)` is `0x3f800000` on glibc
//! 2.41 and `0x3f7fffff` on macOS 27).

/// Above this `e^x` overflows `f32`, below `EXACT_LO` it rounds to `+0.0`
/// (`e^-104` is below `2^-150`, half the smallest subnormal). Between them
/// the `f64` value rounds itself to `+inf`, a subnormal or `+0.0`.
const EXACT_HI: f32 = 89.0;
const EXACT_LO: f32 = -104.0;
/// `1.5 · 2^52`: adding and subtracting it rounds an `f64` below `2^51` to
/// the nearest integer, ties to even.
const ROUND_F64: f64 = 6_755_399_441_055_744.0;
/// `256 / ln 2`, and `ln 2 / 256` split so `k · LN2_256_HI` is exact for
/// `|k| < 2^17` (36 significant bits).
const INV_LN2_256: f64 = f64::from_bits(0x4077_1547_652b_82fe);
const LN2_256_HI: f64 = f64::from_bits(0x3f66_2e42_fefa_0000);
const LN2_256_LO: f64 = f64::from_bits(0x3cfc_f79a_bc9e_3b3a);
/// `e^r - 1 - r` Taylor coefficients. With `|r| <= ln 2 / 512` the first
/// term left out, `r^5 / 120`, is below `2^-54` relative.
const C2: f64 = 1.0 / 2.0;
const C3: f64 = 1.0 / 6.0;
const C4: f64 = 1.0 / 24.0;

/// `2^(j/256)` as `(hi, lo)`; see the generator note in the file.
const EXP2_J256: [(f64, f64); 256] = include!("exp2_j256.rs");

/// `e^x` correctly rounded to `f32` (round to nearest, ties to even), the
/// same bits on every platform. NaN stays NaN, `+inf` and overflow are
/// `+inf`, `-inf` and underflow are `+0.0`.
///
/// `x = k·ln2/256 + r`, `k` rounded to nearest and `|r| <= ln2/512`, then
/// `e^x = 2^(k >> 8) · 2^((k & 255)/256) · e^r`, all in `f64`, and one
/// rounding to `f32` at the end. The `f64` value is within `2^-50` relative
/// of `e^x` (the largest error measured against `decimal` is `2^-53`). The
/// sweep in the tests covers every `f32` input: none whose `e^x` lies that
/// close to a rounding boundary is rounded the wrong way.
#[inline]
pub fn exp_exact(x: f32) -> f32 {
    exp_exact_wide(x) as f32
}

/// The `f64` value [`exp_exact`] rounds, before the rounding.
#[inline(always)]
fn exp_exact_wide(x: f32) -> f64 {
    if x.is_nan() {
        return f64::from(x);
    }
    if x > EXACT_HI {
        return f64::INFINITY;
    }
    if x < EXACT_LO {
        return 0.0;
    }
    exp_in_range_f64(f64::from(x))
}

/// `e^x` for `x` in `[EXACT_LO, EXACT_HI]`, the `f64` value [`exp_exact`]
/// rounds. [`crate::erf_exact`] takes it without the `f32` rounding.
#[inline(always)]
pub(crate) fn exp_in_range_f64(xd: f64) -> f64 {
    // |xd · 256/ln 2| < 38500: the shift rounds it exactly to an integer.
    let kf = (xd * INV_LN2_256 + ROUND_F64) - ROUND_F64;
    let k = kf as i64;
    let r = (xd - kf * LN2_256_HI) - kf * LN2_256_LO;
    let (t_hi, t_lo) = EXP2_J256[(k & 255) as usize];
    let p = r + r * r * (C2 + r * (C3 + r * C4));
    let y = t_hi + (t_hi * p + t_lo);
    // k is in [-38410, 32871], so k >> 8 is in [-151, 128]: 2^(k >> 8) is a
    // normal f64 and the product is exact.
    y * f64::from_bits((((k >> 8) + 1023) as u64) << 52)
}

/// `ln 2` split so `e · LN2_HI` is exact for `|e| < 2^20`.
const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);

/// `max + ln(sum)` rounded once to `f32`: the log-sum-exp of a softmax row
/// whose largest score is `max` and whose weights `e^(s - max)` add to
/// `sum`. Plain `f64` arithmetic with no fused multiply-add and no libm
/// call, so, like [`exp_exact`], the bits are the same on every platform.
/// The `f64` logarithm is within `2^-50` relative; this is not claimed to
/// be correctly rounded. `sum` not positive and finite, or `max` not
/// finite, gives NaN.
pub fn log_sum_exp_exact(max: f32, sum: f32) -> f32 {
    if !(max.is_finite() && sum.is_finite() && sum > 0.0) {
        return f32::NAN;
    }
    (f64::from(max) + ln_wide(f64::from(sum))) as f32
}

/// `ln(1 + x)` for `x` in `[0, 1]`, rounded once to `f32`, with no libm call:
/// `2 atanh(z)`, `z = x / (2 + x) <= 1/3`, by its odd series in `f64`. The
/// 24 terms leave out `z^49/49 < 2^-77` relative, so the result is within
/// `f64` rounding of `ln(1 + x)` before the single rounding to `f32`; like
/// [`log_sum_exp_exact`] it is not claimed to be correctly rounded, and the
/// bits are the same on every platform. `x == 0` is `0`, and a tiny `x` is
/// returned unchanged (`2z = x`) where `1 + x` would have lost it. The domain
/// is the target-excluded sum of a softmax row whose target gradient the
/// standard form rounds to 0, below `vocab * 2^-24`; a `x` outside `[0, 1]`
/// or NaN gives NaN rather than a series that has not converged. This is a
/// different reduction from `ln_wide`'s (a small argument, no exponent
/// split), so it is not folded into it.
pub fn log1p_exact(x: f32) -> f32 {
    if !(0.0..=1.0).contains(&x) {
        return f32::NAN;
    }
    let x = f64::from(x);
    let z = x / (2.0 + x);
    let z2 = z * z;
    let (mut term, mut sum) = (z, 0.0f64);
    for k in 0..24 {
        sum += term / f64::from(2 * k + 1);
        term *= z2;
    }
    (2.0 * sum) as f32
}

/// `ln x` for a positive finite `f32`, rounded once to `f32` with no libm
/// call, so the bits are the same on every platform. Non-positive or
/// non-finite `x` returns `f32::NAN`.
#[inline]
pub fn ln_exact(x: f32) -> f32 {
    if !(x.is_finite() && x > 0.0) {
        return f32::NAN;
    }
    ln_wide(f64::from(x)) as f32
}

/// `x^p` for finite `f32` operands, computed in `f64` with no libm call so
/// the bits are the same on every platform.
///
/// Handles special cases deterministically:
/// - `p == 0.0`: `1.0` (for finite `x`)
/// - `p == 1.0`: `x`
/// - `p == 2.0`: `(x as f64 * x as f64) as f32`
/// - `x == 0.0`: `0.0` if `p > 0.0`, `+inf` if `p < 0.0`
/// - `x < 0.0`: exact integer exponents are supported (`|x|^p` with sign
///   for odd integers); non-integer exponents return `f32::NAN`.
/// - `x > 0.0`: `exp_in_range_f64(p * ln_wide(x))` clamped to `+inf` / `0.0`
///   outside `[EXACT_LO, EXACT_HI]`.
#[inline]
pub fn pow_exact(x: f32, p: f32) -> f32 {
    if !x.is_finite() || !p.is_finite() {
        return f32::NAN;
    }
    if p == 0.0 {
        return 1.0;
    }
    if p == 1.0 {
        return x;
    }
    if p == 2.0 {
        let xd = f64::from(x);
        return (xd * xd) as f32;
    }
    if x == 0.0 {
        return if p > 0.0 { 0.0 } else { f32::INFINITY };
    }
    let neg = x < 0.0;
    let abs_x = if neg { -f64::from(x) } else { f64::from(x) };
    let sign = if neg {
        let pd = f64::from(p);
        let trunc = pd.trunc();
        if pd != trunc {
            return f32::NAN;
        }
        // Check parity of integer exponent; all |p| >= 2^24 in f32 are even.
        if pd.abs() < 16_777_216.0 && (trunc as i64).rem_euclid(2) == 1 {
            -1.0f64
        } else {
            1.0f64
        }
    } else {
        1.0f64
    };
    let y = f64::from(p) * ln_wide(abs_x);
    let mag = if y > f64::from(EXACT_HI) {
        f64::INFINITY
    } else if y < f64::from(EXACT_LO) {
        0.0
    } else {
        exp_in_range_f64(y)
    };
    (sign * mag) as f32
}

/// `ln x` for a positive normal `f64` (every positive finite `f32` is one):
/// `x = m · 2^e` with `m` in `[√½, √2)`, then
/// `ln m = 2·atanh(z)`, `z = (m - 1)/(m + 1)`, `|z| <= 0.1716`, by its odd
/// series. Twelve terms leave out `z^25/25 < 2^-63` relative.
pub(crate) fn ln_wide(x: f64) -> f64 {
    let bits = x.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let z = (m - 1.0) / (m + 1.0);
    let z2 = z * z;
    let mut series = 0.0f64;
    for k in (0..12).rev() {
        series = series * z2 + 1.0 / (2 * k + 1) as f64;
    }
    let ef = e as f64;
    ef * LN2_HI + (ef * LN2_LO + 2.0 * z * series)
}

/// `ln x` for any `f64`, with plain `f64` arithmetic and no libm call so the
/// bits are the same on every platform.
///
/// Handles special values deterministically:
/// - `x.is_nan()` or `x < 0.0`: `f64::NAN`
/// - `x == 0.0`: `f64::NEG_INFINITY`
/// - `x == f64::INFINITY`: `f64::INFINITY`
/// - subnormal positive `x`: scaled into the normal range before reduction.
#[inline]
pub fn ln_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x < f64::MIN_POSITIVE {
        // Scale subnormal f64 by 2^54 into the normal range.
        const TWO_54: f64 = f64::from_bits((1023u64 + 54) << 52);
        let scaled = x * TWO_54;
        return ln_wide(scaled) - 54.0 * LN2_HI - 54.0 * LN2_LO;
    }
    ln_wide(x)
}

/// Unbounded `ln(1 + x)` for any `f64`, with plain `f64` arithmetic and no
/// libm call so the bits are the same on every platform.
///
/// Handles the full domain `x >= -1.0`:
/// - `x.is_nan()` or `x < -1.0`: `f64::NAN`
/// - `x == -1.0`: `f64::NEG_INFINITY`
/// - `x == f64::INFINITY`: `f64::INFINITY`
/// - `x == 0.0`: `x`
/// - `|x| <= 0.5`: `2 · atanh(x / (2 + x))` by its 24-term odd series
///   (avoids cancellation near `0` and leaves out `< 2^-77` relative)
/// - `-1.0 < x < -0.5`: `1 + x` is exact by Sterbenz's lemma, so `ln_f64(1 + x)`
/// - `x > 0.5`: Dekker-compensated `s = 1 + x`, `c = (1 + x) - s`,
///   `ln_f64(s) + c / s` (for `x >= 2^54`, `ln_f64(x)`).
#[inline]
pub fn log1p_f64(x: f64) -> f64 {
    if x.is_nan() || x < -1.0 {
        return f64::NAN;
    }
    if x == -1.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == 0.0 {
        return x;
    }
    if (-0.5..=0.5).contains(&x) {
        let z = x / (2.0 + x);
        let z2 = z * z;
        let (mut term, mut sum) = (z, 0.0f64);
        for k in 0..24 {
            sum += term / f64::from(2 * k + 1);
            term *= z2;
        }
        return 2.0 * sum;
    }
    if x < 0.0 {
        return ln_f64(1.0 + x);
    }
    // For x >= 2^54, 1.0 + x == x and 1 / x < 2^-54.
    const LARGE: f64 = f64::from_bits((1023u64 + 54) << 52);
    if x >= LARGE {
        return ln_f64(x);
    }
    let s = 1.0 + x;
    let c = if x >= 1.0 {
        1.0 - (s - x)
    } else {
        x - (s - 1.0)
    };
    ln_f64(s) + c / s
}

/// `e^x` for any `f64`, with plain `f64` arithmetic and no libm call so the
/// bits are the same on every platform.
#[inline]
pub fn exp_f64(x: f64) -> f64 {
    const EXP_F64_HI: f64 = 709.782_712_893_384;
    const EXP_F64_LO: f64 = -745.133_219_101_941_2;
    if x.is_nan() {
        return f64::NAN;
    }
    if x > EXP_F64_HI {
        return f64::INFINITY;
    }
    if x < EXP_F64_LO {
        return 0.0;
    }
    // Split k = (e << 8) + j so e * LN2_HI and j * LN2_256_HI are both exact
    // across the full f64 exponent range (|e| <= 1075, 0 <= j < 256).
    let kf = (x * INV_LN2_256 + ROUND_F64) - ROUND_F64;
    let k = kf as i64;
    let e = k >> 8;
    let j = (k & 255) as usize;
    let ef = e as f64;
    let jf = j as f64;
    let r = (((x - ef * LN2_HI) - jf * LN2_256_HI) - ef * LN2_LO) - jf * LN2_256_LO;
    let (t_hi, t_lo) = EXP2_J256[j];
    let p = r + r * r * (C2 + r * (C3 + r * C4));
    let y = t_hi + (t_hi * p + t_lo);
    if e > 1023 {
        const TWO_512: f64 = f64::from_bits((1023u64 + 512) << 52);
        let scale = f64::from_bits((((e - 512) + 1023) as u64) << 52);
        (y * TWO_512) * scale
    } else if e < -1022 {
        const TWO_M512: f64 = f64::from_bits((1023u64 - 512) << 52);
        let scale = f64::from_bits((((e + 512) + 1023) as u64) << 52);
        (y * TWO_M512) * scale
    } else {
        y * f64::from_bits(((e + 1023) as u64) << 52)
    }
}

/// `2 / pi` for nearest-quadrant selection.
const INV_PIO2: f64 = f64::from_bits(0x3fe4_5f30_6dc9_c883);
/// `pi / 2` split into four parts: the first three each have at most 24
/// significant bits, so `k * PIO2_i` is exact in `f64` for all `|k| < 2^29`
/// (`|x| < 8.4e8`), and their sum matches `pi / 2` to 125+ bits.
const PIO2_1: f64 = f64::from_bits(0x3ff9_21fb_4000_0000);
const PIO2_2: f64 = f64::from_bits(0x3e74_442d_0000_0000);
const PIO2_3: f64 = f64::from_bits(0x3cf8_4698_8000_0000);
const PIO2_4: f64 = f64::from_bits(0x3b78_cc51_701b_839a);

/// `(sin(x), cos(x))` in `f64` with plain `f64` arithmetic and no libm call,
/// so the bits are the same on every platform.
///
/// Uses 4-part Cody-Waite range reduction modulo `pi / 2` (exact for
/// `|x| < 2^28 * pi / 2 ≈ 4.2e8`, with iterative reduction for larger finite
/// magnitudes) followed by 8-term Taylor polynomials on `[-pi/4, pi/4]`.
/// Non-finite inputs return `(f64::NAN, f64::NAN)`.
#[inline]
pub fn sin_cos_f64(x: f64) -> (f64, f64) {
    if !x.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    // Keep |k| < 2^28 so k * PIO2_{1,2,3} are exact in f64.
    const MAX_DIRECT_X: f64 = 4.0e8;
    let mut xr = x;
    if xr.abs() > MAX_DIRECT_X {
        // Reduce by multiples of 2*pi = 4 * (pi/2) in chunks of at most 2^26 * 2*pi.
        const TWO_PI_1: f64 = 4.0 * PIO2_1;
        const TWO_PI_2: f64 = 4.0 * PIO2_2;
        const TWO_PI_3: f64 = 4.0 * PIO2_3;
        const TWO_PI_4: f64 = 4.0 * PIO2_4;
        const INV_TWO_PI: f64 = INV_PIO2 * 0.25;
        let q = (xr * INV_TWO_PI).trunc();
        xr = (((xr - q * TWO_PI_1) - q * TWO_PI_2) - q * TWO_PI_3) - q * TWO_PI_4;
    }
    let kf = (xr * INV_PIO2 + ROUND_F64) - ROUND_F64;
    let k = kf as i64;
    let r = (((xr - kf * PIO2_1) - kf * PIO2_2) - kf * PIO2_3) - kf * PIO2_4;
    let r2 = r * r;
    // Exact Taylor coefficients on [-pi/4, pi/4]:
    // sin(r) truncation error <= (pi/4)^17 / 17! < 2^-54
    // cos(r) truncation error <= (pi/4)^18 / 18! < 2^-58
    const S1: f64 = -1.0 / 6.0;
    const S2: f64 = 1.0 / 120.0;
    const S3: f64 = -1.0 / 5_040.0;
    const S4: f64 = 1.0 / 362_880.0;
    const S5: f64 = -1.0 / 39_916_800.0;
    const S6: f64 = 1.0 / 6_227_020_800.0;
    const S7: f64 = -1.0 / 1_307_674_368_000.0;

    const K1: f64 = -1.0 / 2.0;
    const K2: f64 = 1.0 / 24.0;
    const K3: f64 = -1.0 / 720.0;
    const K4: f64 = 1.0 / 40_320.0;
    const K5: f64 = -1.0 / 3_628_800.0;
    const K6: f64 = 1.0 / 479_001_600.0;
    const K7: f64 = -1.0 / 87_178_291_200.0;
    const K8: f64 = 1.0 / 20_922_789_888_000.0;

    let s =
        r * (1.0 + r2 * (S1 + r2 * (S2 + r2 * (S3 + r2 * (S4 + r2 * (S5 + r2 * (S6 + r2 * S7)))))));
    let c = 1.0
        + r2 * (K1
            + r2 * (K2 + r2 * (K3 + r2 * (K4 + r2 * (K5 + r2 * (K6 + r2 * (K7 + r2 * K8)))))));

    match k.rem_euclid(4) {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// `cos(x)` in `f64` with plain `f64` arithmetic and no libm call, so the bits
/// are the same on every platform.
#[inline]
pub fn cos_f64(x: f64) -> f64 {
    sin_cos_f64(x).1
}

/// `x^p` in `f64` with plain `f64` arithmetic and no libm call, so the bits
/// are the same on every platform.
///
/// Handles special cases deterministically:
/// - `p == 0.0`: `1.0` (for finite `x`)
/// - `p == 1.0`: `x`
/// - `p == 2.0`: `x * x`
/// - `x == 1.0`: `1.0` (for finite `p`)
/// - `x == 0.0`: `0.0` if `p > 0.0`, `+inf` if `p < 0.0`
/// - `x < 0.0`: exact integer exponents are supported (`|x|^p` with sign for
///   odd integers); non-integer exponents return `f64::NAN`.
/// - `x > 0.0`: `exp_f64(p * ln_f64(x))`.
#[inline]
pub fn pow_f64(x: f64, p: f64) -> f64 {
    if !x.is_finite() || !p.is_finite() {
        return f64::NAN;
    }
    if p == 0.0 {
        return 1.0;
    }
    if p == 1.0 {
        return x;
    }
    if p == 2.0 {
        return x * x;
    }
    if x == 1.0 {
        return 1.0;
    }
    if x == 0.0 {
        return if p > 0.0 { 0.0 } else { f64::INFINITY };
    }
    let neg = x < 0.0;
    let abs_x = if neg { -x } else { x };
    let sign = if neg {
        let trunc = p.trunc();
        if p != trunc {
            return f64::NAN;
        }
        // All finite |p| >= 2^53 in f64 are even integers.
        const TWO_53: f64 = f64::from_bits((1023u64 + 53) << 52);
        if p.abs() < TWO_53 && (trunc as i64).rem_euclid(2) == 1 {
            -1.0f64
        } else {
            1.0f64
        }
    } else {
        1.0f64
    };
    sign * exp_f64(p * ln_f64(abs_x))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The relative bound on `exp_exact_wide`'s error the sweep assumes.
    const WIDE_ERR: f64 = 1.0 / (1u64 << 50) as f64;

    /// The `f32` rounding boundary nearest `y`: the midpoint between `y as
    /// f32` and its neighbour on `y`'s side. Midpoints of adjacent `f32`s
    /// are exact in `f64`.
    fn boundary(y: f64) -> f64 {
        let f = y as f32;
        if f == f32::INFINITY {
            // Between f32::MAX and 2^128.
            return f64::from(f32::MAX) + f64::from_bits(((103 + 1023) as u64) << 52);
        }
        let fd = f64::from(f);
        let next = if y > fd {
            f32::from_bits(f.to_bits() + 1)
        } else if f == 0.0 {
            return f64::from(f32::from_bits(1)) / 2.0;
        } else {
            f32::from_bits(f.to_bits() - 1)
        };
        (fd + f64::from(next)) / 2.0
    }

    fn pins() -> Vec<(u32, u32)> {
        include_str!("exp_exact_pins.txt")
            .lines()
            .filter(|l| !l.starts_with('#'))
            .map(|l| {
                let (x, y) = l.split_once(' ').unwrap();
                (
                    u32::from_str_radix(x, 16).unwrap(),
                    u32::from_str_radix(y, 16).unwrap(),
                )
            })
            .collect()
    }

    #[test]
    fn matches_the_pinned_correctly_rounded_values() {
        let pins = pins();
        assert!(pins.len() > 2000, "{} pins", pins.len());
        for (x, want) in pins {
            let got = exp_exact(f32::from_bits(x)).to_bits();
            assert_eq!(got, want, "exp_exact({x:08x}) = {got:08x}, want {want:08x}");
        }
    }

    #[test]
    fn special_values_and_the_range_edges() {
        assert!(exp_exact(f32::NAN).is_nan());
        assert_eq!(exp_exact(f32::INFINITY), f32::INFINITY);
        assert_eq!(exp_exact(f32::NEG_INFINITY).to_bits(), 0);
        assert_eq!(exp_exact(0.0), 1.0);
        assert_eq!(exp_exact(-0.0), 1.0);
        assert_eq!(exp_exact(f32::MAX), f32::INFINITY);
        assert_eq!(exp_exact(f32::MIN).to_bits(), 0);
        // 0x42b17217 is the last finite result, 0xc2cff1b4 the last non-zero
        // one (the smallest subnormal).
        assert_eq!(
            exp_exact(f32::from_bits(0x42b1_7217)),
            f32::from_bits(0x7f7f_ff84)
        );
        assert_eq!(exp_exact(f32::from_bits(0x42b1_7218)), f32::INFINITY);
        assert_eq!(exp_exact(f32::from_bits(0xc2cf_f1b4)).to_bits(), 1);
        assert_eq!(exp_exact(f32::from_bits(0xc2cf_f1b5)).to_bits(), 0);
    }

    /// Every `f32` in `[EXACT_LO, EXACT_HI]`, about 2.2e9 inputs. Prints
    /// each input whose `f64` value lies within `WIDE_ERR` of a rounding
    /// boundary (`amb`), each of which must be pinned, and fails on any
    /// result that differs from libm's `f64` `exp` rounded to `f32` outside
    /// that window (libm's `f64` error is below `2^-52`, so outside the
    /// window it rounds correctly).
    ///
    /// ```text
    /// cargo test -p ojas-core --release --lib exp_exact::tests::sweep -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "exhaustive sweep of about 2.2e9 f32 inputs against libm f64 exp; run with --ignored --nocapture"]
    fn sweep() {
        let ranges = [
            (0x0000_0000u32, EXACT_HI.to_bits()),
            (0x8000_0000u32, EXACT_LO.to_bits()),
        ];
        let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
        let mut lines = Vec::new();
        for (lo, hi) in ranges {
            let n = u64::from(hi - lo) + 1;
            let per = n.div_ceil(threads as u64);
            let parts: Vec<Vec<String>> = std::thread::scope(|s| {
                let handles: Vec<_> = (0..threads as u64)
                    .map(|t| {
                        s.spawn(move || {
                            let mut out = Vec::new();
                            let start = u64::from(lo) + t * per;
                            let end = (start + per).min(u64::from(hi) + 1);
                            for b in start..end {
                                let x = f32::from_bits(b as u32);
                                let y = exp_exact_wide(x);
                                let got = y as f32;
                                let edge = boundary(y);
                                if (y - edge).abs() <= WIDE_ERR * y {
                                    out.push(format!("amb {:08x} {:08x}", b, got.to_bits()));
                                    continue;
                                }
                                let libm = f64::from(x).exp() as f32;
                                if libm.to_bits() != got.to_bits() {
                                    out.push(format!(
                                        "dis {:08x} {:08x} {:08x}",
                                        b,
                                        got.to_bits(),
                                        libm.to_bits()
                                    ));
                                }
                            }
                            out
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            lines.extend(parts.into_iter().flatten());
        }
        for line in &lines {
            println!("{line}");
        }
        let dis = lines.iter().filter(|l| l.starts_with("dis")).count();
        println!("total {} amb {} dis {dis}", lines.len(), lines.len() - dis);
        assert_eq!(dis, 0, "results that differ from libm outside the window");
        let pins = pins();
        for line in lines.iter().filter(|l| l.starts_with("amb")) {
            let mut parts = line.split(' ').skip(1);
            let x = u32::from_str_radix(parts.next().unwrap(), 16).unwrap();
            let got = u32::from_str_radix(parts.next().unwrap(), 16).unwrap();
            let want = pins.iter().find(|p| p.0 == x).map(|p| p.1);
            assert_eq!(
                want,
                Some(got),
                "unpinned or wrong near-boundary input {x:08x}"
            );
        }
    }

    /// Per-call time of libm `f32::exp` and `exp_exact` over `[-20, 0]`,
    /// alternated five times (2026-10-05, M5 Pro: about 1.33 and 1.92 ns).
    ///
    /// ```text
    /// cargo test -p ojas-core --release --lib exp_exact::tests::per_call_cost -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "timing benchmark, no assertions; run with --ignored --nocapture"]
    fn per_call_cost() {
        let xs: Vec<f32> = (0..1 << 20)
            .map(|i| -(i as f32) * (20.0 / (1 << 20) as f32))
            .collect();
        for round in 0..5 {
            for (name, f) in [("libm", f32::exp as fn(f32) -> f32), ("exact", exp_exact)] {
                let start = std::time::Instant::now();
                let mut acc = 0.0f32;
                for _ in 0..20 {
                    for &x in &xs {
                        acc += f(std::hint::black_box(x));
                    }
                }
                let ns = start.elapsed().as_secs_f64() * 1e9 / (20.0 * xs.len() as f64);
                println!("cost {round} {name} {ns:.2} ns {acc}");
            }
        }
    }

    /// Prints the inputs `exp_exact_pins.txt` was made from, with this
    /// crate's outputs, for the decimal oracle to check.
    #[test]
    #[ignore = "generator: prints the inputs exp_exact_pins.txt was made from, asserts nothing; run with --ignored --nocapture"]
    fn print_pin_candidates() {
        let mut xs: Vec<u32> = Vec::new();
        for (lo, hi) in [
            (0u32, EXACT_HI.to_bits()),
            (0x8000_0000, EXACT_LO.to_bits()),
        ] {
            xs.extend((lo..=hi).step_by(1 << 20));
        }
        // The last finite and first infinite result, and the last non-zero
        // and first zero result.
        let up = (0x42b1_0000u32..0x42b3_0000)
            .find(|&b| exp_exact(f32::from_bits(b)) == f32::INFINITY)
            .unwrap();
        let down = (0xc2cf_0000u32..0xc2d1_0000)
            .find(|&b| exp_exact(f32::from_bits(b)) == 0.0)
            .unwrap();
        xs.extend(up - 3..up + 3);
        xs.extend(down - 3..down + 3);
        for b in xs {
            println!("p {b:08x} {:08x}", exp_exact(f32::from_bits(b)).to_bits());
        }
    }

    #[test]
    fn ln_wide_matches_the_platform_log_to_within_its_bound() {
        assert_eq!(LN2_HI + LN2_LO, std::f64::consts::LN_2);
        // Every 4099th positive finite f32, plus the edges.
        let mut xs: Vec<u32> = (1u32..0x7f80_0000).step_by(4099).collect();
        xs.extend([1, 0x0080_0000, 0x3f80_0000, 0x3fb5_04f3, 0x7f7f_ffff]);
        for b in xs {
            let x = f64::from(f32::from_bits(b));
            let (got, want) = (ln_wide(x), x.ln());
            let err = (got - want).abs() / want.abs().max(f64::MIN_POSITIVE);
            // ln 1 = 0 exactly; elsewhere the relative bound holds.
            assert!(
                (want == 0.0 && got == 0.0) || err < 1.0 / (1u64 << 50) as f64,
                "ln({x:e}) = {got:e}, platform {want:e}"
            );
        }
    }

    #[test]
    fn log1p_exact_matches_f64_within_one_ulp_on_zero_to_one() {
        assert_eq!(log1p_exact(0.0).to_bits(), 0);
        assert_eq!(log1p_exact(-0.0).to_bits(), 0);
        // A tiny x comes back unchanged, down to the subnormals.
        for x in [1.0e-30f32, 1.0e-20, f32::MIN_POSITIVE, f32::from_bits(1)] {
            assert_eq!(log1p_exact(x), x, "log1p({x:e})");
        }
        let check = |x: f32| {
            let got = log1p_exact(x);
            let want = f64::from(x).ln_1p() as f32;
            assert!(
                got.to_bits().abs_diff(want.to_bits()) <= 1,
                "log1p({x:e}) = {got:e}, f64 {want:e}"
            );
        };
        // Sums of the size a vocabulary of 50k classes leaves (2^-24 * V),
        // the powers of two between 2^-60 and 1, and a grid over the domain.
        for k in 0..=60 {
            check(2.0f32.powi(-k));
            if k >= 1 {
                check(2.0f32.powi(-k) * 1.37);
            }
        }
        for i in 0..=20_000u32 {
            check(i as f32 / 20_000.0);
        }
        check(50_304.0 * 2.0f32.powi(-24));
        check(1.0);
        check(f32::from_bits(1.0f32.to_bits() - 1));
        for bad in [-0.5f32, -f32::MIN_POSITIVE, 1.5, f32::INFINITY, f32::NAN] {
            assert!(log1p_exact(bad).is_nan(), "log1p({bad:e})");
        }
    }

    #[test]
    fn log_sum_exp_exact_is_max_plus_ln_sum_and_refuses_bad_input() {
        for (max, sum) in [(0.0f32, 1.0f32), (3.5, 1.0), (-7.25, 17.0), (1e-3, 4096.0)] {
            let want = (f64::from(max) + f64::from(sum).ln()) as f32;
            let got = log_sum_exp_exact(max, sum);
            assert!(
                got.to_bits().abs_diff(want.to_bits()) <= 1,
                "lse({max}, {sum}) = {got}, want {want}"
            );
        }
        assert_eq!(log_sum_exp_exact(2.0, 1.0), 2.0);
        for (max, sum) in [
            (f32::NAN, 1.0),
            (f32::INFINITY, 1.0),
            (0.0, 0.0),
            (0.0, -1.0),
            (0.0, f32::INFINITY),
            (0.0, f32::NAN),
        ] {
            assert!(log_sum_exp_exact(max, sum).is_nan(), "{max} {sum}");
        }
    }

    #[test]
    fn ln_f64_handles_full_domain_and_special_values() {
        assert!(ln_f64(f64::NAN).is_nan());
        assert!(ln_f64(-1.0).is_nan());
        assert!(ln_f64(f64::NEG_INFINITY).is_nan());
        assert_eq!(ln_f64(0.0), f64::NEG_INFINITY);
        assert_eq!(ln_f64(-0.0), f64::NEG_INFINITY);
        assert_eq!(ln_f64(f64::INFINITY), f64::INFINITY);
        assert_eq!(ln_f64(1.0), 0.0);

        // Subnormals, tiny, normal, and huge values.
        let samples = [
            f64::from_bits(1),
            f64::from_bits(0x0008_0000_0000_0000),
            f64::MIN_POSITIVE,
            1e-100,
            0.25,
            0.5,
            0.999_999_9,
            1.0,
            1.000_000_1,
            2.0,
            std::f64::consts::E,
            10.0,
            10_000.0,
            1e100,
            f64::MAX,
        ];
        for x in samples {
            let got = ln_f64(x);
            let want = x.ln();
            if want == 0.0 {
                assert_eq!(got, 0.0);
            } else {
                let rel = (got - want).abs() / want.abs();
                assert!(
                    rel < 1e-14,
                    "ln_f64({x:e}) = {got:e}, want {want:e}, rel {rel:e}"
                );
            }
        }
    }

    #[test]
    fn log1p_f64_unbounded_matches_reference_across_domain() {
        assert!(log1p_f64(f64::NAN).is_nan());
        assert!(log1p_f64(-1.5).is_nan());
        assert!(log1p_f64(f64::NEG_INFINITY).is_nan());
        assert_eq!(log1p_f64(-1.0), f64::NEG_INFINITY);
        assert_eq!(log1p_f64(f64::INFINITY), f64::INFINITY);
        assert_eq!(log1p_f64(0.0).to_bits(), 0.0f64.to_bits());

        // Tiny values preserve precision without cancellation.
        for x in [1e-30f64, 1e-16, 1e-12, -1e-16, -1e-12] {
            let got = log1p_f64(x);
            let want = x.ln_1p();
            let rel = (got - want).abs() / want.abs();
            assert!(rel < 1e-14, "log1p_f64({x:e}) = {got:e}, want {want:e}");
        }

        // Full unbounded range including GDN softplus values up to exp(20) ~ 4.85e8 and beyond.
        let samples = [
            -0.999_999,
            -0.75,
            -0.5,
            -0.25,
            -1e-6,
            1e-6,
            0.25,
            0.5,
            0.500_001,
            1.0,
            2.0,
            10.0,
            1000.0,
            4.851_651_95e8,
            1e15,
            1e20,
            1e100,
        ];
        for x in samples {
            let got = log1p_f64(x);
            let want = x.ln_1p();
            let rel = (got - want).abs() / want.abs();
            assert!(
                rel < 1e-14,
                "log1p_f64({x:e}) = {got:e}, want {want:e}, rel {rel:e}"
            );
        }
    }

    #[test]
    fn exp_f64_matches_reference_across_full_range() {
        assert!(exp_f64(f64::NAN).is_nan());
        assert_eq!(exp_f64(f64::INFINITY), f64::INFINITY);
        assert_eq!(exp_f64(f64::NEG_INFINITY), 0.0);
        assert_eq!(exp_f64(800.0), f64::INFINITY);
        assert_eq!(exp_f64(-800.0), 0.0);
        assert_eq!(exp_f64(0.0), 1.0);

        let samples = [
            -740.0, -708.0, -500.0, -100.0, -10.0, -1.0, -1e-8, 0.0, 1e-8, 1.0, 10.0, 100.0, 500.0,
            709.0,
        ];
        for x in samples {
            let got = exp_f64(x);
            let want = x.exp();
            let rel = (got - want).abs() / want.abs().max(f64::MIN_POSITIVE);
            assert!(
                rel < 1e-14,
                "exp_f64({x:e}) = {got:e}, want {want:e}, rel {rel:e}"
            );
        }
    }

    #[test]
    fn sin_cos_f64_and_cos_f64_match_reference() {
        let (sn, cn) = sin_cos_f64(f64::NAN);
        assert!(sn.is_nan() && cn.is_nan());
        let (si, ci) = sin_cos_f64(f64::INFINITY);
        assert!(si.is_nan() && ci.is_nan());
        assert!(cos_f64(f64::NAN).is_nan());
        assert_eq!(sin_cos_f64(0.0), (0.0, 1.0));
        assert_eq!(cos_f64(0.0), 1.0);

        // Cosine schedule grid in [0, pi] and RoPE angles up to 1e7.
        let mut xs: Vec<f64> = (0..=1000)
            .map(|i| std::f64::consts::PI * (i as f64) / 1000.0)
            .collect();
        xs.extend([
            -1e7, -131_072.0, -1000.0, -10.0, -1.0, -1e-6, 1e-6, 1.0, 10.0, 1000.0, 131_072.0, 1e7,
            5e8,
        ]);
        for x in xs {
            let (gs, gc) = sin_cos_f64(x);
            let (ws, wc) = x.sin_cos();
            assert!(
                (gs - ws).abs() < 1e-13,
                "sin_f64({x:e}) = {gs:e}, want {ws:e}"
            );
            assert!(
                (gc - wc).abs() < 1e-13,
                "cos_f64({x:e}) = {gc:e}, want {wc:e}"
            );
            assert_eq!(cos_f64(x).to_bits(), gc.to_bits());
        }
    }

    #[test]
    fn pow_f64_matches_reference_and_handles_special_cases() {
        assert!(pow_f64(f64::NAN, 2.0).is_nan());
        assert!(pow_f64(2.0, f64::NAN).is_nan());
        assert!(pow_f64(f64::INFINITY, 2.0).is_nan());
        assert_eq!(pow_f64(5.0, 0.0), 1.0);
        assert_eq!(pow_f64(5.0, 1.0), 5.0);
        assert_eq!(pow_f64(5.0, 2.0), 25.0);
        assert_eq!(pow_f64(1.0, 123.456), 1.0);
        assert_eq!(pow_f64(0.0, 2.5), 0.0);
        assert_eq!(pow_f64(0.0, -2.5), f64::INFINITY);
        assert!((pow_f64(-2.0, 3.0) - (-8.0)).abs() < 1e-13);
        assert!((pow_f64(-2.0, 4.0) - 16.0).abs() < 1e-13);
        assert!(pow_f64(-2.0, 0.5).is_nan());

        // RoPE inverse frequencies: rope_base^(-2i / head_dim).
        for base in [10_000.0f64, 500_000.0, 1_000_000.0] {
            for dim in [64usize, 128] {
                for i in 0..(dim / 2) {
                    let exp = -((2 * i) as f64) / (dim as f64);
                    let got = pow_f64(base, exp);
                    let want = base.powf(exp);
                    let rel = (got - want).abs() / want.abs();
                    assert!(
                        rel < 1e-14,
                        "pow_f64({base}, {exp}) = {got:e}, want {want:e}, rel {rel:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn pinned_f64_helpers_are_bit_exact() {
        // Golden bit patterns for cross-platform determinism (independent of libm).
        assert_eq!(ln_f64(1.0).to_bits(), 0x0000_0000_0000_0000);
        assert_eq!(ln_f64(2.0).to_bits(), std::f64::consts::LN_2.to_bits());
        assert_eq!(log1p_f64(0.0).to_bits(), 0x0000_0000_0000_0000);
        assert_eq!(cos_f64(0.0).to_bits(), 0x3ff0_0000_0000_0000);
        assert_eq!(sin_cos_f64(0.0).0.to_bits(), 0x0000_0000_0000_0000);
        assert_eq!(pow_f64(10_000.0, 0.0).to_bits(), 0x3ff0_0000_0000_0000);
        assert_eq!(pow_f64(10_000.0, -0.5).to_bits(), 0x3f84_7ae1_47ae_1478);
        assert!((pow_f64(10_000.0, -0.5) - 0.01).abs() < 1e-15);
    }
}
