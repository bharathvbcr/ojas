//! Hostile tests for the NaN-refusing comparator and the refusal helpers.
//!
//! Each test names the verdict it expects. Tests whose name starts with
//! `break_` assert the CORRECT behaviour on a case where the helper is
//! suspected to be wrong, so they are expected to FAIL until the helper is fixed.

use ojas_test_support::close::{
    assert_close, assert_normwise, compare, compare_zero_reference, max_abs_err, normalized_err,
    normalized_err_zero_reference, Refusal, Side,
};
use ojas_test_support::refusal::{expect_refusal, refuses_and_leaves_live_unchanged};
use std::cell::Cell;

fn nonfinite(r: Result<ojas_test_support::close::Closeness, Refusal>) -> (Side, usize, f64) {
    match r {
        Err(Refusal::NonFinite { side, index, value }) => (side, index, value),
        other => panic!("expected a NonFinite refusal, got {other:?}"),
    }
}

// ---- NaN placement: every one must be REFUSED ----

#[test]
fn nan_at_index_zero_is_refused() {
    let got = [f32::NAN, 1.0, 1.0];
    let want = [1.0f32, 1.0, 1.0];
    let (s, i, v) = nonfinite(compare(&got, &want));
    assert_eq!((s, i), (Side::Got, 0));
    assert!(v.is_nan());
}

#[test]
fn nan_at_last_index_is_refused_in_a_large_input() {
    let n = 100_000;
    let mut got = vec![1.0f32; n];
    let want = vec![1.0f32; n];
    got[n - 1] = f32::NAN;
    let (s, i, _) = nonfinite(compare(&got, &want));
    assert_eq!((s, i), (Side::Got, n - 1));
}

#[test]
fn nan_at_the_index_that_would_be_worst_is_refused_not_masked_by_a_finite_worst() {
    let mut got = vec![1.0f64; 1000];
    let want = vec![1.0f64; 1000];
    got[10] = 1e6; // huge finite error
    got[500] = f64::NAN; // would be the "worst" if NaN compared as huge
    let (s, i, _) = nonfinite(compare(&got, &want));
    assert_eq!((s, i), (Side::Got, 500));
}

#[test]
#[should_panic(expected = "masked: non-finite Got at 1")]
fn nan_after_a_large_finite_error_still_panics_in_max_abs_err() {
    let _ = max_abs_err("masked", &[100.0f32, f32::NAN], &[1.0f32, 1.0]);
}

#[test]
fn payload_carrying_and_negative_and_signalling_nans_are_all_refused() {
    for bits in [0x7fc0_0001u32, 0xffc0_0000, 0x7f80_0001, 0x7fff_ffff] {
        let n = f32::from_bits(bits);
        assert!(n.is_nan());
        let (s, i, v) = nonfinite(compare(&[1.0f32, n], &[1.0f32, 1.0]));
        assert_eq!((s, i), (Side::Got, 1), "bits {bits:#x}");
        assert!(v.is_nan(), "bits {bits:#x}");
    }
    let n = f64::from_bits(0x7ff8_0000_dead_beef);
    let (s, i, _) = nonfinite(compare(&[1.0f64], &[n]));
    assert_eq!((s, i), (Side::Want, 0));
}

#[test]
fn nan_in_want_only_is_refused_naming_the_want_side() {
    let (s, i, v) = nonfinite(compare(&[1.0f32, 2.0], &[1.0f32, f32::NAN]));
    assert_eq!((s, i), (Side::Want, 1));
    assert!(v.is_nan());
}

#[test]
fn nan_in_both_sides_at_the_same_index_is_refused_naming_got_first() {
    let (s, i, _) = nonfinite(compare(&[f32::NAN], &[f32::NAN]));
    assert_eq!((s, i), (Side::Got, 0));
}

#[test]
fn the_first_poisoned_index_wins_even_when_it_is_in_want_and_got_is_poisoned_later() {
    let got = [1.0f32, 1.0, 1.0, 1.0, f32::NAN];
    let want = [1.0f32, 1.0, f32::NAN, 1.0, 1.0];
    let (s, i, _) = nonfinite(compare(&got, &want));
    assert_eq!((s, i), (Side::Want, 2));
}

#[test]
fn nan_is_refused_by_every_entry_point_zero_reference_included() {
    let nan = [f32::NAN, 0.0];
    let zero = [0.0f32, 0.0];
    assert!(matches!(
        compare_zero_reference(&nan, &zero),
        Err(Refusal::NonFinite {
            side: Side::Got,
            index: 0,
            ..
        })
    ));
    assert!(matches!(
        compare_zero_reference(&zero, &nan),
        Err(Refusal::NonFinite {
            side: Side::Want,
            index: 0,
            ..
        })
    ));
}

#[test]
#[should_panic(expected = "nz: non-finite Got at 0")]
fn normalized_err_zero_reference_panics_on_nan_got() {
    let _ = normalized_err_zero_reference("nz", &[f32::NAN], &[0.0f32]);
}

#[test]
#[should_panic(expected = "ac: atol must be finite and non-negative, got inf")]
fn assert_close_refuses_an_infinite_atol() {
    assert_close("ac", &[1.0f32, 1.0], &[1.0f32, 1.0], f64::INFINITY, 0.0);
}

#[test]
#[should_panic(expected = "ac: non-finite Want at 1")]
fn assert_close_panics_on_nan_want_even_with_a_huge_finite_atol() {
    assert_close("ac", &[1.0f32, 1.0], &[1.0f32, f32::NAN], f64::MAX, 0.0);
}

#[test]
#[should_panic(expected = "nw: tol must be finite and non-negative, got inf")]
fn assert_normwise_refuses_an_infinite_tol() {
    assert_normwise("nw", &[1.0f32, 1.0], &[1.0f32, 1.0], f64::INFINITY);
}

#[test]
#[should_panic(expected = "nw: non-finite Got at 1")]
fn assert_normwise_panics_on_nan_got_even_with_a_huge_finite_tol() {
    assert_normwise("nw", &[1.0f32, f32::NAN], &[1.0f32, 1.0], f64::MAX);
}

// ---- infinities ----

#[test]
fn plus_and_minus_infinity_on_each_side_are_refused() {
    for inf in [f32::INFINITY, f32::NEG_INFINITY] {
        let (s, i, v) = nonfinite(compare(&[1.0f32, inf], &[1.0f32, 1.0]));
        assert_eq!((s, i), (Side::Got, 1));
        assert!(v.is_infinite());
        let (s, i, v) = nonfinite(compare(&[inf, 1.0], &[1.0f32, 1.0]));
        assert_eq!((s, i), (Side::Got, 0));
        assert!(v.is_infinite());
        let (s, i, v) = nonfinite(compare(&[1.0f32, 1.0], &[inf, 1.0]));
        assert_eq!((s, i), (Side::Want, 0));
        assert!(v.is_infinite());
        let (s, i, _) = nonfinite(compare(&[1.0f32, 1.0], &[1.0f32, inf]));
        assert_eq!((s, i), (Side::Want, 1));
    }
}

#[test]
fn inf_minus_inf_equal_infinities_are_refused_not_scored_as_nan_or_zero() {
    // inf - inf is NaN and NaN > x is false: a naive fold accepts. Must refuse.
    let (s, i, _) = nonfinite(compare(&[f64::INFINITY], &[f64::INFINITY]));
    assert_eq!((s, i), (Side::Got, 0));
    let (s, i, _) = nonfinite(compare(&[f64::NEG_INFINITY], &[f64::NEG_INFINITY]));
    assert_eq!((s, i), (Side::Got, 0));
}

#[test]
#[should_panic(expected = "infinf: non-finite Got at 0")]
fn assert_close_refuses_matching_infinities_whatever_the_tolerance() {
    assert_close("infinf", &[f32::INFINITY], &[f32::INFINITY], 1e9, 1e9);
}

#[test]
fn an_f32_value_that_widens_to_a_finite_f64_is_not_mistaken_for_infinity() {
    let c = compare(&[f32::MAX], &[f32::MAX]).unwrap();
    assert_eq!(c.max_abs_err, 0.0);
    assert_eq!(c.ref_peak, f32::MAX as f64);
}

// ---- overflow ----

#[test]
fn f32_max_opposite_signs_widens_without_overflow_and_measures_twice_max() {
    let c = compare(&[f32::MAX], &[-f32::MAX]).unwrap();
    assert_eq!(c.max_abs_err, 2.0 * f32::MAX as f64);
    assert!(c.max_abs_err.is_finite());
}

#[test]
#[should_panic(expected = "f32max: index 0")]
fn f32_max_opposite_signs_fails_assert_close_with_a_tight_tolerance() {
    assert_close("f32max", &[f32::MAX], &[-f32::MAX], 1.0, 0.5);
}

#[test]
fn f32_max_opposite_signs_passes_assert_close_when_the_true_tolerance_covers_it() {
    // diff = 2*MAX, tol = 0 + 2*MAX exactly: accepted at equality.
    assert_close("f32max_ok", &[f32::MAX], &[-f32::MAX], 0.0, 2.0);
}

#[test]
fn f64_max_difference_overflowing_to_inf_is_reported_not_accepted_by_max_abs_err() {
    let e = max_abs_err("ovf", &[f64::MAX], &[-f64::MAX]);
    assert!(
        e.is_infinite() && e > 0.0,
        "an overflowed error must read as +inf, got {e}"
    );
}

#[test]
#[should_panic(expected = "ovf_nw: max error")]
fn f64_max_overflowed_error_fails_assert_normwise_with_a_small_tol() {
    assert_normwise("ovf_nw", &[f64::MAX], &[-f64::MAX], 0.5);
}

#[test]
#[should_panic(expected = "ovf_ac: index 0")]
fn f64_max_overflowed_error_fails_assert_close_when_tolerance_is_finite() {
    // diff = inf, tol = MAX (finite): inf - MAX = inf > 0.
    assert_close("ovf_ac", &[f64::MAX], &[-f64::MAX], 0.0, 1.0);
}

#[test]
fn normalized_err_of_an_overflowed_error_is_not_nan() {
    let r = normalized_err("ovf_n", &[f64::MAX], &[-f64::MAX], 0.0);
    assert!(
        !r.is_nan() && r > 1.0,
        "overflow must read as a huge error, got {r}"
    );
}

// ---- suspected breaks: these assert the CORRECT verdict and are expected to fail ----

/// True diff 2*MAX > true tolerance 1.5*MAX. Both overflow to inf in f64, so
/// `excess = inf - inf = NaN` and `NaN > 0` is false: the helper ACCEPTS.
#[test]
#[should_panic(expected = "break_ac_ovf: index 0")]
fn break_assert_close_must_refuse_when_diff_and_tolerance_both_overflow_but_diff_is_larger() {
    assert_close("break_ac_ovf", &[f64::MAX], &[-f64::MAX], 0.0, 1.5);
}

/// err = inf, tol*peak = 1.5*MAX = inf, `inf <= inf` is true: ACCEPTS a true error
/// of 2*MAX against a true bound of 1.5*MAX.
#[test]
#[should_panic(expected = "break_nw_ovf: max error")]
fn break_assert_normwise_must_refuse_when_error_and_bound_both_overflow_but_error_is_larger() {
    assert_normwise("break_nw_ovf", &[f64::MAX], &[-f64::MAX], 1.5);
}

/// A NaN atol makes the tolerance NaN, excess NaN, and every comparison false:
/// any output is accepted.
#[test]
#[should_panic]
fn break_assert_close_must_not_accept_wrong_output_under_a_nan_atol() {
    assert_close("break_nan_atol", &[1000.0f32], &[1.0f32], f64::NAN, 0.0);
}

#[test]
#[should_panic]
fn break_assert_close_must_not_accept_wrong_output_under_a_nan_rtol() {
    assert_close("break_nan_rtol", &[1000.0f32], &[1.0f32], 0.0, f64::NAN);
}

/// rtol = inf with want = 0: inf * 0 = NaN tolerance, accepted.
#[test]
#[should_panic]
fn break_assert_close_must_not_accept_wrong_output_when_inf_rtol_meets_a_zero_want() {
    assert_close(
        "break_inf_rtol",
        &[1000.0f32, 1.0],
        &[0.0f32, 1.0],
        0.0,
        f64::INFINITY,
    );
}

/// A NaN floor is silently ignored by f64::max, so the caller's floor never applies.
#[test]
#[should_panic]
fn break_normalized_err_must_not_silently_drop_a_nan_floor() {
    let _ = normalized_err("break_floor", &[1.0f32], &[2.0f32], f64::NAN);
}

// ---- signed zero and subnormals ----

#[test]
fn negative_zero_against_positive_zero_is_zero_error() {
    let c = compare(&[0.0f32, 2.0], &[-0.0f32, 2.0]).unwrap();
    assert_eq!(c.max_abs_err, 0.0);
    assert_eq!(c.ref_peak, 2.0);
}

#[test]
fn a_reference_of_all_negative_zero_is_refused_as_all_zero() {
    assert_eq!(
        compare(&[1.0f32, 1.0], &[-0.0f32, -0.0]),
        Err(Refusal::AllZeroReference)
    );
}

#[test]
fn a_reference_of_zeros_with_a_single_negative_zero_is_refused_as_all_zero() {
    assert_eq!(
        compare(&[1.0f32, 0.0, 0.0], &[0.0f32, -0.0, 0.0]),
        Err(Refusal::AllZeroReference)
    );
}

#[test]
fn a_zero_reference_entry_accepts_all_negative_zero_and_reports_absolute_error() {
    let c = compare_zero_reference(&[0.5f32], &[-0.0f32]).unwrap();
    assert_eq!((c.worst_index, c.max_abs_err, c.ref_peak), (0, 0.5, 0.0));
    assert_eq!(
        normalized_err_zero_reference("nz0", &[0.5f32], &[-0.0f32]),
        0.5
    );
}

#[test]
#[should_panic(expected = "negz: the reference is all zeros")]
fn normalized_err_refuses_an_all_negative_zero_reference() {
    let _ = normalized_err("negz", &[0.0f32], &[-0.0f32], 0.0);
}

#[test]
#[should_panic(expected = "negz_nw: the reference is all zeros")]
fn assert_normwise_refuses_an_all_negative_zero_reference_even_for_a_matching_got() {
    assert_normwise("negz_nw", &[0.0f32], &[-0.0f32], 1.0);
}

#[test]
fn assert_close_accepts_signed_zero_pairs_under_a_zero_tolerance() {
    assert_close("sz", &[0.0f32, -0.0], &[-0.0f32, 0.0], 0.0, 0.0);
}

#[test]
fn a_subnormal_only_reference_is_not_an_all_zero_reference() {
    let tiny = f32::from_bits(1); // smallest positive subnormal
    let c = compare(&[0.0f32], &[tiny]).unwrap();
    assert_eq!(c.ref_peak, tiny as f64);
    assert!(c.ref_peak > 0.0);
}

#[test]
fn a_subnormal_error_is_measured_exactly_not_flushed_to_zero() {
    let tiny = f32::from_bits(1);
    assert_eq!(normalized_err("sub", &[0.0f32], &[tiny], 0.0), 1.0);
    assert_eq!(max_abs_err("sub", &[0.0f32], &[tiny]), tiny as f64);
}

#[test]
#[should_panic(expected = "sub_nw: max error")]
fn assert_normwise_fails_a_subnormal_reference_matched_by_zero() {
    let tiny = f32::from_bits(1);
    assert_normwise("sub_nw", &[0.0f32], &[tiny], 0.5);
}

#[test]
#[should_panic(expected = "sub_ac: index 0")]
fn assert_close_fails_a_subnormal_difference_under_a_zero_tolerance() {
    let tiny = f32::from_bits(1);
    assert_close("sub_ac", &[tiny], &[0.0f32], 0.0, 0.0);
}

// ---- lengths ----

#[test]
fn mismatched_lengths_are_refused_in_both_directions() {
    assert_eq!(
        compare(&[1.0f32, 2.0, 3.0], &[1.0f32, 2.0]),
        Err(Refusal::Length { got: 3, want: 2 })
    );
    assert_eq!(
        compare(&[1.0f32], &[1.0f32, 2.0]),
        Err(Refusal::Length { got: 1, want: 2 })
    );
}

#[test]
fn one_empty_side_is_a_length_refusal_not_an_empty_pass() {
    assert_eq!(
        compare::<f32, f32>(&[], &[1.0]),
        Err(Refusal::Length { got: 0, want: 1 })
    );
    assert_eq!(
        compare::<f32, f32>(&[1.0], &[]),
        Err(Refusal::Length { got: 1, want: 0 })
    );
}

#[test]
fn both_empty_is_refused_by_every_entry_including_zero_reference() {
    assert_eq!(compare::<f32, f32>(&[], &[]), Err(Refusal::Empty));
    assert_eq!(
        compare_zero_reference::<f32, f32>(&[], &[]),
        Err(Refusal::Empty)
    );
}

#[test]
fn a_length_mismatch_wins_over_a_nan_that_a_truncating_zip_would_skip() {
    // zip would stop at the shorter slice and never see the NaN at index 5.
    let mut got = [1.0f32; 10];
    got[5] = f32::NAN;
    assert_eq!(
        compare(&got, &[1.0f32; 3]),
        Err(Refusal::Length { got: 10, want: 3 })
    );
}

#[test]
#[should_panic(expected = "len: length: got 4 values, reference has 3")]
fn assert_close_panics_on_a_length_mismatch_even_when_the_prefix_matches() {
    assert_close(
        "len",
        &[1.0f32, 2.0, 3.0, 99.0],
        &[1.0f32, 2.0, 3.0],
        0.0,
        0.0,
    );
}

#[test]
#[should_panic(expected = "len_e: empty comparison")]
fn assert_close_panics_on_empty_input() {
    assert_close::<f32, f32>("len_e", &[], &[], 1.0, 1.0);
}

#[test]
#[should_panic(expected = "len_nw: length: got 1 values, reference has 2")]
fn assert_normwise_panics_on_a_length_mismatch() {
    assert_normwise("len_nw", &[1.0f32], &[1.0f32, 1.0], 1.0);
}

#[test]
fn a_large_clean_input_is_accepted_with_the_right_worst_index() {
    let n = 100_000;
    let want: Vec<f32> = (0..n).map(|i| 1.0 + (i % 7) as f32).collect();
    let mut got = want.clone();
    got[73_000] += 0.25;
    let c = compare(&got, &want).unwrap();
    assert_eq!(c.worst_index, 73_000);
    assert_eq!(c.max_abs_err, 0.25);
    assert_eq!(c.ref_peak, 7.0);
}

#[test]
fn a_large_all_zero_reference_is_refused() {
    let n = 100_000;
    assert_eq!(
        compare(&vec![1.0f32; n], &vec![0.0f32; n]),
        Err(Refusal::AllZeroReference)
    );
}

#[test]
fn a_large_reference_with_one_nonzero_at_the_last_index_is_not_all_zero() {
    let n = 100_000;
    let mut want = vec![0.0f32; n];
    want[n - 1] = 1.0;
    assert!(compare(&vec![0.0f32; n], &want).is_ok());
}

// ---- f64 widening at a tolerance boundary ----

#[test]
fn f32_got_against_f64_want_is_judged_after_widening_exact_boundary_passes() {
    let got = 0.1f32;
    let want = 0.1f64;
    let diff = (got as f64 - want).abs(); // ~1.49e-9, not 0
    assert!(diff > 0.0);
    // Equality at the boundary passes (<=).
    assert_close("bound_eq", &[got], &[want], diff, 0.0);
}

#[test]
#[should_panic(expected = "bound_below: index 0")]
fn f32_got_against_f64_want_just_under_the_widened_boundary_fails() {
    let got = 0.1f32;
    let want = 0.1f64;
    let diff = (got as f64 - want).abs();
    // One f64 ulp below the true difference must be refused; f32 rounding of
    // the tolerance or the difference would wrongly accept it.
    assert_close(
        "bound_below",
        &[got],
        &[want],
        f64::from_bits(diff.to_bits() - 1),
        0.0,
    );
}

#[test]
fn the_widened_difference_is_not_computed_in_f32() {
    // In f32 arithmetic 0.1f32 - 0.1f32 style rounding would hide this: the
    // f64 distance between an f32 and its f64 source is ~1.49e-9.
    let c = compare(&[0.1f32], &[0.1f64]).unwrap();
    assert_eq!(c.max_abs_err, (0.1f32 as f64 - 0.1f64).abs());
    assert!(c.max_abs_err > 1e-9);
}

#[test]
fn rtol_boundary_with_a_widened_f32_reference_is_exact() {
    let got = 1.0000001f32;
    let want = 1.0f32;
    let diff = got as f64 - want as f64;
    assert_close("rtol_eq", &[got], &[want], 0.0, diff);
}

#[test]
#[should_panic(expected = "rtol_below: index 0")]
fn rtol_just_below_the_widened_difference_fails() {
    let got = 1.0000001f32;
    let want = 1.0f32;
    let diff = got as f64 - want as f64;
    assert_close(
        "rtol_below",
        &[got],
        &[want],
        0.0,
        f64::from_bits(diff.to_bits() - 1),
    );
}

#[test]
fn assert_normwise_boundary_equality_passes_and_just_below_fails() {
    let got = [1.5f32, 4.0];
    let want = [1.0f32, 4.0];
    assert_normwise("nw_eq", &got, &want, 0.5 / 4.0);
}

#[test]
#[should_panic(expected = "nw_below: max error")]
fn assert_normwise_just_below_the_boundary_fails() {
    let got = [1.5f32, 4.0];
    let want = [1.0f32, 4.0];
    assert_normwise(
        "nw_below",
        &got,
        &want,
        f64::from_bits((0.5f64 / 4.0).to_bits() - 1),
    );
}

#[test]
#[should_panic(expected = "worst: index 3")]
fn assert_close_names_the_index_that_exceeds_by_the_most_not_the_first_offender() {
    let got = [1.0f32, 5.0, 3.0, 100.0, 5.0];
    let want = [1.0f32, 2.0, 3.0, 3.0, 5.0];
    assert_close("worst", &got, &want, 0.1, 0.0);
}

#[test]
fn assert_close_scales_rtol_by_the_reference_not_by_got() {
    // |got-want| = 10 <= 0 + 0.5*|want| = 10 passes; scaling by got would be 15.
    assert_close("rtol_ref", &[30.0f64], &[20.0f64], 0.0, 0.5);
}

#[test]
#[should_panic(expected = "rtol_ref2: index 0")]
fn assert_close_rtol_scaled_by_a_small_reference_fails_a_large_got() {
    assert_close("rtol_ref2", &[30.0f64], &[10.0f64], 0.0, 0.5);
}

// ---- refusal helpers ----

#[derive(Debug, PartialEq)]
enum E {
    Shape(&'static str),
    Capacity,
}

fn is_shape(op: &'static str) -> impl Fn(&E) -> bool {
    move |e| matches!(e, E::Shape(got) if *got == op)
}

#[test]
#[should_panic(expected = "ok_call: expected a refusal, got Ok(())")]
fn expect_refusal_panics_on_an_ok_unit() {
    let _ = expect_refusal("ok_call", Ok::<(), E>(()), |_| true);
}

#[test]
#[should_panic(expected = "ok_match: expected a refusal, got Ok")]
fn expect_refusal_panics_on_ok_even_when_the_matcher_would_accept_anything() {
    let _ = expect_refusal("ok_match", Ok::<i32, E>(1), |_| true);
}

#[test]
#[should_panic(expected = "wrongvar: refused with the wrong error: Capacity")]
fn expect_refusal_panics_on_the_wrong_variant() {
    let _ = expect_refusal("wrongvar", Err::<(), _>(E::Capacity), is_shape("linear"));
}

#[test]
#[should_panic(expected = "wrongop: refused with the wrong error: Shape(\"conv\")")]
fn expect_refusal_panics_on_the_right_variant_with_the_wrong_op() {
    let _ = expect_refusal(
        "wrongop",
        Err::<(), _>(E::Shape("conv")),
        is_shape("linear"),
    );
}

#[test]
fn expect_refusal_returns_the_error_unchanged_when_the_matcher_accepts() {
    let e = expect_refusal("good", Err::<(), _>(E::Shape("linear")), is_shape("linear"));
    assert_eq!(e, E::Shape("linear"));
}

#[test]
fn a_refusal_that_leaves_live_unchanged_passes_and_returns_the_error() {
    let live = Cell::new(64u64);
    let e = refuses_and_leaves_live_unchanged(
        "clean",
        || live.get(),
        || Err::<(), _>(E::Capacity),
        |e| *e == E::Capacity,
    );
    assert_eq!(e, E::Capacity);
    assert_eq!(live.get(), 64);
}

#[test]
#[should_panic(expected = "plus1: the refusal left the budget's live bytes changed")]
fn live_bytes_that_grow_by_one_fail() {
    let live = Cell::new(64u64);
    let _ = refuses_and_leaves_live_unchanged(
        "plus1",
        || live.get(),
        || {
            live.set(live.get() + 1);
            Err::<(), _>(E::Capacity)
        },
        |e| *e == E::Capacity,
    );
}

#[test]
#[should_panic(expected = "minus1: the refusal left the budget's live bytes changed")]
fn live_bytes_that_shrink_by_one_fail() {
    let live = Cell::new(64u64);
    let _ = refuses_and_leaves_live_unchanged(
        "minus1",
        || live.get(),
        || {
            live.set(live.get() - 1);
            Err::<(), _>(E::Capacity)
        },
        |e| *e == E::Capacity,
    );
}

#[test]
#[should_panic(expected = "signed: the refusal left the budget's live bytes changed")]
fn signed_live_bytes_that_shrink_by_one_fail() {
    let live = Cell::new(0i64);
    let _ = refuses_and_leaves_live_unchanged(
        "signed",
        || live.get(),
        || {
            live.set(-1);
            Err::<(), _>(E::Capacity)
        },
        |e| *e == E::Capacity,
    );
}

#[test]
#[should_panic(expected = "ok_leak: expected a refusal, got Ok(7)")]
fn an_ok_call_panics_as_not_a_refusal_before_live_is_compared() {
    let live = Cell::new(0u64);
    let _ = refuses_and_leaves_live_unchanged(
        "ok_leak",
        || live.get(),
        || {
            live.set(1);
            Ok::<_, E>(7)
        },
        |_| true,
    );
}

#[test]
#[should_panic(expected = "wrong_clean: refused with the wrong error: Capacity")]
fn the_wrong_variant_panics_even_when_live_is_unchanged() {
    let _ = refuses_and_leaves_live_unchanged(
        "wrong_clean",
        || 0u64,
        || Err::<(), _>(E::Capacity),
        is_shape("linear"),
    );
}

#[test]
#[should_panic(expected = "wrong_leak: refused with the wrong error")]
fn the_wrong_variant_panics_when_live_also_changed() {
    let live = Cell::new(0u64);
    let _ = refuses_and_leaves_live_unchanged(
        "wrong_leak",
        || live.get(),
        || {
            live.set(5);
            Err::<(), _>(E::Capacity)
        },
        is_shape("linear"),
    );
}

#[test]
#[should_panic(expected = "live closure exploded")]
fn a_live_closure_that_panics_before_the_call_propagates_and_never_passes() {
    let _ = refuses_and_leaves_live_unchanged::<(), E, u64>(
        "live_panic_before",
        || panic!("live closure exploded"),
        || Err(E::Capacity),
        |_| true,
    );
}

#[test]
#[should_panic(expected = "live closure exploded after")]
fn a_live_closure_that_panics_only_on_the_second_read_propagates_and_never_passes() {
    let reads = Cell::new(0u32);
    let _ = refuses_and_leaves_live_unchanged::<(), E, u32>(
        "live_panic_after",
        || {
            reads.set(reads.get() + 1);
            if reads.get() == 2 {
                panic!("live closure exploded after");
            }
            reads.get()
        },
        || Err(E::Capacity),
        |_| true,
    );
}

#[test]
#[should_panic(expected = "call exploded")]
fn a_call_that_panics_is_not_swallowed_into_a_pass() {
    let _ = refuses_and_leaves_live_unchanged::<(), E, u64>(
        "call_panic",
        || 0,
        || panic!("call exploded"),
        |_| true,
    );
}

#[test]
#[should_panic(expected = "matcher exploded")]
fn a_matcher_that_panics_is_not_swallowed_into_a_pass() {
    let _ = expect_refusal("matcher_panic", Err::<(), _>(E::Capacity), |_| {
        panic!("matcher exploded")
    });
}

#[test]
fn live_is_read_exactly_twice_around_the_call() {
    let reads = Cell::new(0u32);
    let _ = refuses_and_leaves_live_unchanged(
        "reads",
        || {
            reads.set(reads.get() + 1);
            0u64
        },
        || {
            assert_eq!(reads.get(), 1, "live must be read once before the call");
            Err::<(), _>(E::Capacity)
        },
        |_| true,
    );
    assert_eq!(reads.get(), 2, "live must be read once after the call");
}
