//! One comparator that refuses to score a vacuous or poisoned comparison.
//!
//! The folds this replaces looked like `fold(0.0, f64::max)` over
//! `|got - want|`. `f32::max` and `f64::max` return the other operand when one
//! side is NaN, and `NaN > x` is false, so such a fold scores a NaN as zero
//! error and a poisoned output passes. A reference that is all zeros makes a
//! relative error meaningless for the same reason: the scale is zero, so the
//! fold divides by nothing or by a floor and passes.
//!
//! Every entry here therefore refuses, before it measures anything:
//! - an empty comparison (it proves nothing),
//! - a length mismatch (`zip` would silently truncate),
//! - a non-finite value on either side (reported with its index and side),
//! - an all-zero reference, except through the entries whose name says
//!   `zero_reference` or whose absolute tolerance gives a zero reference a
//!   meaning.
//!
//! The inputs are slices of `f32` or `f64` (anything `Copy + Into<f64>`), so
//! one comparator serves an f32 device output against an f64 oracle. The
//! crate stays a leaf: nothing here names an ojas type.

use std::fmt;

/// Which operand of a comparison a refusal names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// The value under test.
    Got,
    /// The reference.
    Want,
}

/// Why a comparison was refused before it measured anything.
#[derive(Debug, Clone, PartialEq)]
pub enum Refusal {
    /// Both slices are empty: nothing was compared.
    Empty,
    /// The slices differ in length.
    Length {
        /// Length of the value under test.
        got: usize,
        /// Length of the reference.
        want: usize,
    },
    /// A NaN or infinity on one side.
    NonFinite {
        /// The operand holding it.
        side: Side,
        /// Its index.
        index: usize,
        /// The value, widened to f64.
        value: f64,
    },
    /// Every reference value is zero, so a relative error has no scale.
    AllZeroReference,
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "empty comparison"),
            Self::Length { got, want } => {
                write!(f, "length: got {got} values, reference has {want}")
            }
            Self::NonFinite { side, index, value } => {
                write!(f, "non-finite {side:?} at {index}: {value}")
            }
            Self::AllZeroReference => write!(f, "the reference is all zeros"),
        }
    }
}

impl std::error::Error for Refusal {}

/// The measured distance between two slices that were accepted.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Closeness {
    /// Index of the largest `|got - want|` (the first, on a tie).
    pub worst_index: usize,
    /// The largest `|got - want|`.
    pub max_abs_err: f64,
    /// The largest `|want|`: the reference's scale.
    pub ref_peak: f64,
}

fn compare_with<G, W>(
    got: &[G],
    want: &[W],
    allow_zero_reference: bool,
) -> Result<Closeness, Refusal>
where
    G: Copy + Into<f64>,
    W: Copy + Into<f64>,
{
    if got.len() != want.len() {
        return Err(Refusal::Length {
            got: got.len(),
            want: want.len(),
        });
    }
    if got.is_empty() {
        return Err(Refusal::Empty);
    }
    let mut worst = Closeness {
        worst_index: 0,
        max_abs_err: 0.0,
        ref_peak: 0.0,
    };
    for (index, (&g, &w)) in got.iter().zip(want).enumerate() {
        let (g, w): (f64, f64) = (g.into(), w.into());
        if !g.is_finite() {
            return Err(Refusal::NonFinite {
                side: Side::Got,
                index,
                value: g,
            });
        }
        if !w.is_finite() {
            return Err(Refusal::NonFinite {
                side: Side::Want,
                index,
                value: w,
            });
        }
        let err = (g - w).abs();
        if err > worst.max_abs_err {
            worst.max_abs_err = err;
            worst.worst_index = index;
        }
        if w.abs() > worst.ref_peak {
            worst.ref_peak = w.abs();
        }
    }
    if worst.ref_peak == 0.0 && !allow_zero_reference {
        return Err(Refusal::AllZeroReference);
    }
    Ok(worst)
}

/// Compare `got` against `want`, refusing every case in the module doc.
///
/// # Errors
/// The [`Refusal`] naming the first reason the comparison is vacuous.
pub fn compare<G, W>(got: &[G], want: &[W]) -> Result<Closeness, Refusal>
where
    G: Copy + Into<f64>,
    W: Copy + Into<f64>,
{
    compare_with(got, want, false)
}

/// As [`compare`], but an all-zero reference is accepted. Use it only where
/// the test intends a zero reference (a gradient that is exactly zero by
/// construction); every other refusal still applies.
///
/// # Errors
/// The [`Refusal`] naming the first reason the comparison is vacuous.
pub fn compare_zero_reference<G, W>(got: &[G], want: &[W]) -> Result<Closeness, Refusal>
where
    G: Copy + Into<f64>,
    W: Copy + Into<f64>,
{
    compare_with(got, want, true)
}

/// Refuse a tolerance, scale or floor that is NaN, infinite or negative: a NaN
/// makes every comparison false, so a check built on it passes anything, and an
/// infinity accepts anything. Panics naming `name`.
fn require_bound(what: &str, name: &str, value: f64) {
    assert!(
        value.is_finite() && value >= 0.0,
        "{what}: {name} must be finite and non-negative, got {value}"
    );
}

fn accepted<G, W>(what: &str, got: &[G], want: &[W]) -> Closeness
where
    G: Copy + Into<f64>,
    W: Copy + Into<f64>,
{
    match compare(got, want) {
        Ok(c) => c,
        Err(refusal) => panic!("{what}: {refusal}"),
    }
}

/// The largest `|got - want|`, panicking with `what` on any [`Refusal`].
pub fn max_abs_err<G, W>(what: &str, got: &[G], want: &[W]) -> f64
where
    G: Copy + Into<f64>,
    W: Copy + Into<f64>,
{
    accepted(what, got, want).max_abs_err
}

/// `max |got - want| / max(floor, max |want|)`, panicking with `what` on any
/// [`Refusal`] (an all-zero reference included). `floor` is `0.0` for a plain
/// normwise error, or the absolute scale below which the reference counts as
/// small.
pub fn normalized_err<G, W>(what: &str, got: &[G], want: &[W], floor: f64) -> f64
where
    G: Copy + Into<f64>,
    W: Copy + Into<f64>,
{
    require_bound(what, "floor", floor);
    let c = accepted(what, got, want);
    c.max_abs_err / c.ref_peak.max(floor)
}

/// As [`normalized_err`] with no floor, except that an all-zero reference is
/// the test's stated intent: the result is then the absolute error.
///
/// # Panics
/// On any other [`Refusal`].
pub fn normalized_err_zero_reference<G, W>(what: &str, got: &[G], want: &[W]) -> f64
where
    G: Copy + Into<f64>,
    W: Copy + Into<f64>,
{
    match compare_zero_reference(got, want) {
        Ok(c) if c.ref_peak == 0.0 => c.max_abs_err,
        Ok(c) => c.max_abs_err / c.ref_peak,
        Err(refusal) => panic!("{what}: {refusal}"),
    }
}

/// Assert `max |got - want| <= tol * max |want|`, naming the worst index. `tol`
/// must be finite and non-negative. A difference that overflows f64 is a
/// failure, whatever the bound, and the comparison needs a finite error and
/// `err <= bound`, so nothing NaN can pass.
pub fn assert_normwise<G, W>(what: &str, got: &[G], want: &[W], tol: f64)
where
    G: Copy + Into<f64>,
    W: Copy + Into<f64>,
{
    require_bound(what, "tol", tol);
    let c = accepted(what, got, want);
    let (g, w): (f64, f64) = (got[c.worst_index].into(), want[c.worst_index].into());
    assert!(
        c.max_abs_err.is_finite() && c.max_abs_err <= tol * c.ref_peak,
        "{what}: max error {:e} at {} (got {g} want {w}) > {tol:e} * {:e}",
        c.max_abs_err,
        c.worst_index,
        c.ref_peak
    );
}

/// Assert `|got - want| <= atol + rtol * |want|` at every index, naming the
/// index that exceeds it by the most. `atol` and `rtol` must be finite and
/// non-negative. A difference that overflows f64 is a failure at that index
/// (never an `inf - inf` NaN that passes), and the verdict is written
/// as a `partial_cmp` that is false for NaN, so nothing NaN can pass. An all-zero reference is
/// accepted here because the tolerance is checked against it: the got values
/// must sit within `atol` of zero (exactly zero when `atol` is 0). Every other
/// [`Refusal`] still panics.
pub fn assert_close<G, W>(what: &str, got: &[G], want: &[W], atol: f64, rtol: f64)
where
    G: Copy + Into<f64>,
    W: Copy + Into<f64>,
{
    require_bound(what, "atol", atol);
    require_bound(what, "rtol", rtol);
    if let Err(refusal) = compare_zero_reference(got, want) {
        panic!("{what}: {refusal}");
    }
    let mut worst = (0usize, 0.0f64);
    for (index, (&g, &w)) in got.iter().zip(want).enumerate() {
        let (g, w): (f64, f64) = (g.into(), w.into());
        let diff = (g - w).abs();
        let excess = if diff.is_finite() {
            diff - (atol + rtol * w.abs())
        } else {
            f64::INFINITY
        };
        if excess > worst.1 {
            worst = (index, excess);
        }
    }
    let i = worst.0;
    let (g, w): (f64, f64) = (got[i].into(), want[i].into());
    assert!(
        worst
            .1
            .partial_cmp(&0.0)
            .is_some_and(std::cmp::Ordering::is_le),
        "{what}: index {i} got {g} want {w} (atol {atol}, rtol {rtol})"
    );
}

/// The absolute bound on a cross-entropy logit-gradient comparison between two implementations
/// of the same row-softmax (Fast against Exact on the CPU, a device against CPU Exact), for
/// `vocab` classes and `kept_rows` non-ignored rows: `|got - want| <= atol` at every index.
///
/// The bound is stated against the signal's scale, `1 / kept_rows`, not per element. An entry
/// is `(p_j - [j = t]) / n` with `n = kept_rows`, and its error is set by the row's large
/// terms: the error in `p_j` is at most `p_j * delta <= delta` whatever the size of the entry.
/// The target entry `p_t - 1` cancels to near 0 on a confident row, so an elementwise rtol
/// binds hardest on the smallest entries and measures the normaliser, not the entry (an
/// `atol 1e-9 rtol 1e-4` bound failed at 7e-4 to 8.7e-4 relative on three backends). So the
/// bound needs no assumption on the data.
///
/// `delta` for one arm, in units of `eps = 2^-23` (`f32::EPSILON`): the exp is within 2 ulp
/// of correctly rounded (the CPU Fast exp's `MAX_ULP`, and a device is held to the same), so
/// 2 eps in the numerator and 2 eps in the sum, plus at most `(V - 1) / 2` eps of f32
/// summation, plus 1/2 eps for the division: `delta <= (5 + V / 2) eps`, a worst case. The
/// two arms are both approximations of the exact softmax, so they differ by up to the sum of
/// their errors: `2 * delta = (5 + V) eps`. That is the bound, divided by `n`.
///
/// Measured use of the single-arm bound on the M5 Pro was at most 0.173, so this doubled bound
/// has room. Panics on `vocab == 0` or `kept_rows == 0`: with no kept row there is no
/// gradient to bound, and an infinite bound would pass anything.
pub fn ce_gradient_atol(vocab: usize, kept_rows: usize) -> f64 {
    assert!(vocab > 0, "ce_gradient_atol: vocab is 0");
    assert!(kept_rows > 0, "ce_gradient_atol: kept_rows is 0");
    (5.0 + vocab as f64) * f64::from(f32::EPSILON) / kept_rows as f64
}

/// Assert a cross-entropy gradient against its reference within [`ce_gradient_atol`], and print
/// the share of the bound the worst index used (`GRAD ...` on stderr), as the evidence that the
/// bound has room. NaN and infinity are refused as in [`assert_close`].
pub fn assert_ce_gradient_close(
    what: &str,
    got: &[f32],
    want: &[f32],
    vocab: usize,
    kept_rows: usize,
) {
    let atol = ce_gradient_atol(vocab, kept_rows);
    let err = max_abs_err(what, got, want);
    eprintln!(
        "GRAD {what} V {vocab} n {kept_rows}: max_abs_err {err:e}, bound {atol:e}, used {:.3}",
        err / atol
    );
    assert_close(what, got, want, atol, 0.0);
}

/// Compare two `f32` slices for exact bit-identity, optionally allowing
/// documented hardware subnormal flush-to-zero (Apple Silicon Metal).
///
/// Always rejects empty slices, length mismatches, and non-finite values.
pub fn exact_or_subnormal_ftz(
    got: &[f32],
    want: &[f32],
    flushes_subnormals_to_zero: bool,
) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!(
            "length mismatch: got {} values, want {}",
            got.len(),
            want.len()
        ));
    }
    if got.is_empty() {
        return Err("empty comparison".to_string());
    }
    for (idx, (&g, &w)) in got.iter().zip(want).enumerate() {
        if !g.is_finite() || !w.is_finite() {
            return Err(format!("non-finite at index {idx}: got {g:?}, want {w:?}"));
        }
        if g.to_bits() == w.to_bits() {
            continue;
        }
        if flushes_subnormals_to_zero && g == 0.0 && w.is_subnormal() {
            continue;
        }
        return Err(format!(
            "bit mismatch at index {idx}: got {g:?} ({:#010x}), want {w:?} ({:#010x})",
            g.to_bits(),
            w.to_bits()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod ftz_tests {
    use super::*;

    #[test]
    fn exact_or_subnormal_ftz_respects_hardware_flag() {
        let sub = f32::from_bits(1);
        assert!(sub.is_subnormal());
        assert!(exact_or_subnormal_ftz(&[0.0], &[sub], true).is_ok());
        assert!(exact_or_subnormal_ftz(&[0.0], &[sub], false).is_err());
        assert!(exact_or_subnormal_ftz(&[1.0], &[1.0], false).is_ok());
        assert!(exact_or_subnormal_ftz(&[f32::NAN], &[1.0], true).is_err());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ce_gradient_atol_is_5_plus_vocab_eps_over_rows() {
        let eps = f64::from(f32::EPSILON);
        assert_eq!(ce_gradient_atol(3, 1), 8.0 * eps);
        assert_eq!(ce_gradient_atol(40, 18), 45.0 * eps / 18.0);
        assert_eq!(ce_gradient_atol(301, 12), 306.0 * eps / 12.0);
    }

    #[test]
    #[should_panic(expected = "kept_rows is 0")]
    fn ce_gradient_atol_refuses_no_kept_rows() {
        ce_gradient_atol(40, 0);
    }

    #[test]
    #[should_panic(expected = "vocab is 0")]
    fn ce_gradient_atol_refuses_an_empty_vocab() {
        ce_gradient_atol(0, 4);
    }

    #[test]
    fn assert_ce_gradient_close_passes_at_the_bound_and_fails_just_past_it() {
        let atol = ce_gradient_atol(3, 2);
        let want = [0.25f32, -0.5];
        assert_ce_gradient_close("at", &[0.25 + atol as f32 * 0.5, -0.5], &want, 3, 2);
        let r = std::panic::catch_unwind(|| {
            assert_ce_gradient_close(
                "past",
                &[0.25 + atol as f32 * 4.0, -0.5],
                &[0.25, -0.5],
                3,
                2,
            );
        });
        assert!(r.is_err());
    }

    #[test]
    fn a_close_pair_passes_and_reports_the_worst_index() {
        let c = compare(&[1.0f32, 2.5, 3.0], &[1.0f64, 2.0, 3.0]).unwrap();
        assert_eq!(c.worst_index, 1);
        assert_eq!(c.max_abs_err, 0.5);
        assert_eq!(c.ref_peak, 3.0);
        assert_eq!(max_abs_err("pair", &[1.0f64], &[1.25f64]), 0.25);
        assert_normwise("pair", &[1.0f32, 3.0], &[1.0f32, 3.0], 0.0);
    }

    #[test]
    fn a_nan_in_got_is_refused_not_scored_as_zero() {
        let got = [1.0f32, f32::NAN, 3.0];
        let want = [1.0f32, 2.0, 3.0];
        // The fold this replaces: the NaN vanishes and the error reads 0.
        let fold = got
            .iter()
            .zip(&want)
            .fold(0.0f32, |m, (g, w)| m.max((g - w).abs()));
        assert_eq!(fold, 0.0);
        match compare(&got, &want) {
            Err(Refusal::NonFinite {
                side: Side::Got,
                index: 1,
                value,
            }) => assert!(value.is_nan()),
            other => panic!("expected a NaN refusal in got, got {other:?}"),
        }
    }

    #[test]
    fn a_nan_in_want_is_refused() {
        match compare(&[1.0f64, 2.0], &[f64::NAN, 2.0]) {
            Err(Refusal::NonFinite {
                side: Side::Want,
                index: 0,
                value,
            }) => assert!(value.is_nan()),
            other => panic!("expected a NaN refusal in want, got {other:?}"),
        }
    }

    #[test]
    fn an_infinity_on_either_side_is_refused() {
        assert_eq!(
            compare(&[f32::INFINITY, 1.0], &[1.0f32, 1.0]),
            Err(Refusal::NonFinite {
                side: Side::Got,
                index: 0,
                value: f64::INFINITY
            })
        );
        assert_eq!(
            compare(&[1.0f32, 1.0], &[1.0f32, f32::NEG_INFINITY]),
            Err(Refusal::NonFinite {
                side: Side::Want,
                index: 1,
                value: f64::NEG_INFINITY
            })
        );
    }

    #[test]
    fn a_length_mismatch_and_an_empty_input_are_refused() {
        assert_eq!(
            compare(&[1.0f32, 2.0], &[1.0f32]),
            Err(Refusal::Length { got: 2, want: 1 })
        );
        assert_eq!(compare::<f32, f32>(&[], &[]), Err(Refusal::Empty));
    }

    #[test]
    fn an_all_zero_reference_is_refused_unless_the_test_says_it_intends_one() {
        assert_eq!(
            compare(&[0.0f32, 1e-9], &[0.0f32, 0.0]),
            Err(Refusal::AllZeroReference)
        );
        let c = compare_zero_reference(&[0.0f32, 1e-3], &[0.0f32, 0.0]).unwrap();
        assert_eq!((c.worst_index, c.ref_peak), (1, 0.0));
        assert_eq!(
            normalized_err_zero_reference("zero", &[0.0f32, 0.5], &[0.0f32, 0.0]),
            0.5
        );
        match compare_zero_reference(&[f32::NAN], &[0.0f32]) {
            Err(Refusal::NonFinite {
                side: Side::Got, ..
            }) => {}
            other => panic!("a NaN is refused even with a zero reference, got {other:?}"),
        }
    }

    #[test]
    #[should_panic(expected = "poisoned: non-finite Got at 1")]
    fn the_panicking_entries_name_the_refusal() {
        let _ = max_abs_err("poisoned", &[1.0f32, f32::NAN], &[1.0f32, 1.0]);
    }

    #[test]
    #[should_panic(expected = "norm: the reference is all zeros")]
    fn normalized_err_refuses_a_zero_reference() {
        let _ = normalized_err("norm", &[0.0f32], &[0.0f32], 0.0);
    }

    #[test]
    #[should_panic(expected = "atol: index 1")]
    fn assert_close_fails_past_its_tolerance() {
        assert_close("atol", &[0.0f32, 1.0], &[0.0f32, 2.0], 0.5, 0.1);
    }

    #[test]
    fn assert_close_accepts_within_its_tolerance_and_a_zero_reference() {
        assert_close("ok", &[1.0f32, 2.05], &[1.0f32, 2.0], 0.0, 0.05);
        assert_close("zero", &[0.0f32, 1e-4], &[0.0f32, 0.0], 1e-3, 0.0);
    }

    #[test]
    #[should_panic(expected = "norm: max error")]
    fn assert_normwise_fails_past_its_tolerance() {
        assert_normwise("norm", &[1.0f32, 3.0], &[1.0f32, 2.0], 0.1);
    }
}
