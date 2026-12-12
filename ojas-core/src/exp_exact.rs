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

/// Pure-IEEE round-to-nearest-even for `|v| < 2^51`, with no libm call.
#[inline(always)]
fn round_nearest_even_f64(v: f64) -> f64 {
    const TWO52: f64 = 4_503_599_627_370_496.0; // 2^52
    if v >= 0.0 {
        (v + TWO52) - TWO52
    } else {
        (v - TWO52) + TWO52
    }
}

/// `e^x` for any `f64` with no libm call and no fused multiply-add, so the
/// bits are identical on every platform.
pub(crate) fn exp_f64(xd: f64) -> f64 {
    if xd.is_nan() {
        return xd;
    }
    if xd > 709.782_712_893_384 {
        return f64::INFINITY;
    }
    if xd < -745.133_219_101_941_2 {
        return 0.0;
    }
    let kf = round_nearest_even_f64(xd * INV_LN2_256);
    let k = kf as i64;
    let r = (xd - kf * LN2_256_HI) - kf * LN2_256_LO;
    let (t_hi, t_lo) = EXP2_J256[(k & 255) as usize];
    let p = r + r * r * (C2 + r * (C3 + r * C4));
    let y = t_hi + (t_hi * p + t_lo);
    let m = k >> 8;
    if (-1022..=1023).contains(&m) {
        y * f64::from_bits(((m + 1023) as u64) << 52)
    } else if m < -1022 {
        let m1 = -512i64;
        let m2 = m - m1;
        let s1 = f64::from_bits(((m1 + 1023) as u64) << 52);
        let s2 = f64::from_bits(((m2 + 1023) as u64) << 52);
        (y * s1) * s2
    } else {
        let m1 = 512i64;
        let m2 = m - m1;
        let s1 = f64::from_bits(((m1 + 1023) as u64) << 52);
        let s2 = f64::from_bits(((m2 + 1023) as u64) << 52);
        (y * s1) * s2
    }
}

/// `ln x` in `f64` with no libm call and no fused multiply-add, so the bits
/// are identical on every platform. Handles subnormal `f64` inputs, `0.0 ->
/// -inf`, `+inf -> +inf`, and negative/NaN inputs -> `NaN`.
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
    // Scale subnormal f64 inputs into the normal range before exponent extraction.
    const TWO54: f64 = f64::from_bits((54 + 1023) << 52);
    if x < f64::MIN_POSITIVE {
        let scaled = ln_wide(x * TWO54);
        return scaled - (54.0 * LN2_HI + 54.0 * LN2_LO);
    }
    ln_wide(x)
}

/// Unbounded `ln(1 + x)` in `f64` for `x > -1`, with no libm call and no
/// fused multiply-add, so the bits are identical on every platform.
///
/// For `|x| <= 0.5`, evaluates `2 * atanh(x / (2 + x))` by its 24-term odd
/// series (error below `2^-77` relative, preserving full accuracy near zero).
/// For `x > 0.5`, computes `ln_f64(1 + x)` with Sterbenz/TwoSum rounding
/// compensation. For `-1 < x < -0.5`, `1 + x` is exact by Sterbenz's lemma.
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
    if x.abs() <= 0.5 {
        let z = x / (2.0 + x);
        let z2 = z * z;
        let (mut term, mut sum) = (z, 0.0f64);
        for k in 0..24 {
            sum += term / f64::from(2 * k + 1);
            term *= z2;
        }
        return 2.0 * sum;
    }
    let u = 1.0 + x;
    if x > 0.5 && x < 9_007_199_254_740_992.0 {
        let c = if x >= 1.0 {
            1.0 - (u - x)
        } else {
            x - (u - 1.0)
        };
        ln_f64(u) + c / u
    } else {
        ln_f64(u)
    }
}

/// `2 / pi` for quadrant reduction.
const INV_PIO2: f64 = f64::from_bits(0x3fe4_5f30_6dc9_c883);
/// Three-part Cody-Waite split of `pi / 2` (33 + 33 + 53 = 119 bits):
/// `kf * PIO2_1` and `kf * PIO2_2` are exact for `|kf| < 2^20`.
const PIO2_1: f64 = f64::from_bits(0x3ff9_21fb_5440_0000);
const PIO2_2: f64 = f64::from_bits(0x3dd0_b461_1a60_0000);
const PIO2_3: f64 = f64::from_bits(0x3ba3_198a_2e03_7073);

/// `(sin(x), cos(x))` in `f64` with no libm call and no fused multiply-add,
/// so the bits are identical on every platform.
///
/// Uses 3-part Cody-Waite reduction modulo `pi / 2` into `[-pi/4, pi/4]`
/// followed by 10-term odd/even Taylor polynomials (truncation error below
/// `2^-68`). Non-finite inputs return `(NaN, NaN)`.
#[inline]
pub fn sin_cos_f64(x: f64) -> (f64, f64) {
    if !x.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let kf = round_nearest_even_f64(x * INV_PIO2);
    let q = (kf as i64).rem_euclid(4);
    let r = ((x - kf * PIO2_1) - kf * PIO2_2) - kf * PIO2_3;
    let r2 = r * r;

    // sin(r) = r * (1 - r^2/3! + r^4/5! - ... - r^18/19!)
    let mut s_poly = -1.0 / 121_645_100_408_832_000.0; // -1/19!
    s_poly = s_poly * r2 + 1.0 / 355_687_428_096_000.0; // +1/17!
    s_poly = s_poly * r2 - 1.0 / 1_307_674_368_000.0; // -1/15!
    s_poly = s_poly * r2 + 1.0 / 6_227_020_800.0; // +1/13!
    s_poly = s_poly * r2 - 1.0 / 39_916_800.0; // -1/11!
    s_poly = s_poly * r2 + 1.0 / 362_880.0; // +1/9!
    s_poly = s_poly * r2 - 1.0 / 5_040.0; // -1/7!
    s_poly = s_poly * r2 + 1.0 / 120.0; // +1/5!
    s_poly = s_poly * r2 - 1.0 / 6.0; // -1/3!
    let s = r + r * (r2 * s_poly);

    // cos(r) = 1 - r^2/2! + r^4/4! - ... - r^18/18!
    let mut c_poly = -1.0 / 6_402_373_705_728_000.0; // -1/18!
    c_poly = c_poly * r2 + 1.0 / 20_922_789_888_000.0; // +1/16!
    c_poly = c_poly * r2 - 1.0 / 87_178_291_200.0; // -1/14!
    c_poly = c_poly * r2 + 1.0 / 479_001_600.0; // +1/12!
    c_poly = c_poly * r2 - 1.0 / 3_628_800.0; // -1/10!
    c_poly = c_poly * r2 + 1.0 / 40_320.0; // +1/8!
    c_poly = c_poly * r2 - 1.0 / 720.0; // -1/6!
    c_poly = c_poly * r2 + 1.0 / 24.0; // +1/4!
    c_poly = c_poly * r2 - 1.0 / 2.0; // -1/2!
    let c = 1.0 + r2 * c_poly;

    match q {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// `cos(x)` in `f64` with no libm call and no fused multiply-add, so the bits
/// are identical on every platform.
#[inline]
pub fn cos_f64(x: f64) -> f64 {
    sin_cos_f64(x).1
}

/// `x^p` in `f64` with no libm call and no fused multiply-add, so the bits
/// are identical on every platform.
#[inline]
pub fn pow_f64(x: f64, p: f64) -> f64 {
    if p == 0.0 || x == 1.0 {
        return 1.0;
    }
    if x.is_nan() || p.is_nan() {
        return f64::NAN;
    }
    if p == 1.0 {
        return x;
    }
    if p == 2.0 {
        return x * x;
    }
    if x == 0.0 {
        return if p > 0.0 { 0.0 } else { f64::INFINITY };
    }
    if !x.is_finite() || !p.is_finite() {
        return f64::NAN;
    }
    let neg = x < 0.0;
    let abs_x = if neg { -x } else { x };
    let sign = if neg {
        let is_int = p.abs() >= 4_503_599_627_370_496.0 || round_nearest_even_f64(p) == p;
        if !is_int {
            return f64::NAN;
        }
        if p.abs() < 4_503_599_627_370_496.0 && (p as i64).rem_euclid(2) == 1 {
            -1.0
        } else {
            1.0
        }
    } else {
        1.0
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
    fn ln_f64_matches_libm_and_handles_specials() {
        assert!(ln_f64(f64::NAN).is_nan());
        assert!(ln_f64(-1.0).is_nan());
        assert_eq!(ln_f64(0.0), f64::NEG_INFINITY);
        assert_eq!(ln_f64(f64::INFINITY), f64::INFINITY);
        assert_eq!(ln_f64(1.0), 0.0);
        for x in [
            f64::from_bits(1),
            f64::MIN_POSITIVE / 16.0,
            f64::MIN_POSITIVE,
            1e-100,
            0.5,
            0.7071067811865475,
            std::f64::consts::SQRT_2,
            2.0,
            std::f64::consts::E,
            100.0,
            1e100,
            f64::MAX,
        ] {
            let got = ln_f64(x);
            let want = x.ln();
            assert!(
                got.to_bits().abs_diff(want.to_bits()) <= 4,
                "ln_f64({x:e}) = {got:e}, libm {want:e}, ulp={}",
                got.to_bits().abs_diff(want.to_bits())
            );
        }
    }

    #[test]
    fn log1p_f64_unbounded_matches_libm_and_handles_specials() {
        assert!(log1p_f64(f64::NAN).is_nan());
        assert!(log1p_f64(-1.5).is_nan());
        assert_eq!(log1p_f64(-1.0), f64::NEG_INFINITY);
        assert_eq!(log1p_f64(f64::INFINITY), f64::INFINITY);
        assert_eq!(log1p_f64(0.0).to_bits(), 0);
        for x in [
            -0.999999, -0.75, -0.5, -0.1, -1e-12, 1e-30, 1e-12, 0.25, 0.5, 0.500001, 1.0, 2.5,
            100.0, 4.85e8, // exp(20), softplus threshold
            1e20,
        ] {
            let got = log1p_f64(x);
            let want = x.ln_1p();
            assert!(
                got.to_bits().abs_diff(want.to_bits()) <= 4,
                "log1p_f64({x:e}) = {got:e}, libm {want:e}, ulp={}",
                got.to_bits().abs_diff(want.to_bits())
            );
        }
    }

    #[test]
    fn sin_cos_f64_and_cos_f64_match_libm() {
        assert!(cos_f64(f64::NAN).is_nan());
        assert!(cos_f64(f64::INFINITY).is_nan());
        let (sn, cn) = sin_cos_f64(f64::NEG_INFINITY);
        assert!(sn.is_nan() && cn.is_nan());
        for i in -2000..=2000 {
            let x = i as f64 * 0.0137;
            let (s, c) = sin_cos_f64(x);
            let (ws, wc) = x.sin_cos();
            assert!(
                (s - ws).abs() <= 1e-15,
                "sin_f64({x}) = {s}, want {ws}, diff={}",
                (s - ws).abs()
            );
            assert!(
                (c - wc).abs() <= 1e-15,
                "cos_f64({x}) = {c}, want {wc}, diff={}",
                (c - wc).abs()
            );
            assert_eq!(cos_f64(x).to_bits(), c.to_bits());
        }
        // Large RoPE angles
        for x in [100.0, 1000.0, 65536.0, -12345.6789] {
            let (s, c) = sin_cos_f64(x);
            let (ws, wc) = x.sin_cos();
            assert!((s - ws).abs() <= 1e-12, "sin({x}): {s} vs {ws}");
            assert!((c - wc).abs() <= 1e-12, "cos({x}): {c} vs {wc}");
        }
    }

    #[test]
    fn pow_f64_matches_libm_for_rope_and_general_inputs() {
        assert_eq!(pow_f64(10000.0, 0.0), 1.0);
        assert_eq!(pow_f64(10000.0, 1.0), 10000.0);
        assert_eq!(pow_f64(3.0, 2.0), 9.0);
        assert!((pow_f64(-2.0, 3.0) - (-8.0)).abs() <= 1e-14);
        assert!((pow_f64(-2.0, 4.0) - 16.0).abs() <= 1e-14);
        assert!(pow_f64(-2.0, 0.5).is_nan());
        assert_eq!(pow_f64(0.0, 2.0), 0.0);
        assert_eq!(pow_f64(0.0, -1.0), f64::INFINITY);
        for base in [10_000.0f64, 500_000.0, 1_000_000.0, 2.5] {
            for i in 0..64 {
                let exp = -((2 * i) as f64) / 128.0;
                let got = pow_f64(base, exp);
                let want = base.powf(exp);
                let rel = (got - want).abs() / want.abs();
                assert!(
                    rel <= 1e-14,
                    "pow_f64({base}, {exp}) = {got}, want {want}, rel={rel:e}"
                );
            }
        }
    }
}
