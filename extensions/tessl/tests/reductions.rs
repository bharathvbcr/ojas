//! Row-wise reductions: softmax, sum, max.
//!
//! Softmax's whole reason for existing in a stable form is the overflow it
//! avoids, so the tests feed it the inputs that would overflow a naive one —
//! logits far above `ln(f32::MAX)`, and a fully masked row of `-inf` — rather
//! than only well-scaled random data where naive and stable agree.

#![cfg(target_os = "macos")]

mod common;

use common::{buf, empty, random_f32, reduction_bound, tensor_f32, with_gpu};
use tessl::gemm::{gemm, GemmBackend};
use tessl::nn;
use tessl::tensor::{f16_bits_to_f32, f32_slice_to_f16, f32_to_f16_bits};

/// f64 reference, so the comparison is against better arithmetic than the
/// kernel's rather than against the same rounding.
fn softmax_ref(row: &[f32]) -> Vec<f32> {
    let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    if !m.is_finite() {
        return vec![1.0 / row.len() as f32; row.len()];
    }
    let exps: Vec<f64> = row.iter().map(|v| ((*v - m) as f64).exp()).collect();
    let s: f64 = exps.iter().sum();
    exps.iter().map(|e| (e / s) as f32).collect()
}

#[test]
fn softmax_matches_a_f64_reference() {
    with_gpu(|rt| {
        for &(rows, cols) in &[(1usize, 1usize), (4, 17), (8, 512), (3, 4096)] {
            let x: Vec<f32> = random_f32(rows * cols, 0x50F + cols as u64)
                .iter()
                .map(|v| v * 8.0)
                .collect();
            let xb = buf(rt, &x);
            let ob = empty(rt, rows * cols);
            nn::softmax_rows_f32(rt, &xb, &ob, rows as u32, cols as u32).unwrap();
            rt.synchronize().unwrap();

            let got = ob.read_f32();
            for r in 0..rows {
                let want = softmax_ref(&x[r * cols..(r + 1) * cols]);
                let mut sum = 0.0f64;
                for c in 0..cols {
                    let g = got[r * cols + c];
                    assert!(
                        (g - want[c]).abs() <= 1e-6,
                        "softmax[{r},{c}] = {g}, want {} ({rows}x{cols})",
                        want[c]
                    );
                    sum += g as f64;
                }
                let sum_bound = reduction_bound(cols, 1.0);
                assert!(
                    (sum - 1.0).abs() <= sum_bound,
                    "row {r} of {rows}x{cols} sums to {sum}, not 1 (bound {sum_bound})"
                );
            }
        }
    });
}

#[test]
fn softmax_survives_logits_that_overflow_a_naive_exp() {
    with_gpu(|rt| {
        // exp(89) is already infinity in f32. A softmax that does not subtract
        // the row max returns NaN for every one of these rows.
        let cols = 64usize;
        let rows = 4usize;
        let mut x = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                x[r * cols + c] = 100.0 + (r * cols + c) as f32 * 0.5;
            }
        }
        let xb = buf(rt, &x);
        let ob = empty(rt, rows * cols);
        nn::softmax_rows_f32(rt, &xb, &ob, rows as u32, cols as u32).unwrap();
        rt.synchronize().unwrap();

        let got = ob.read_f32();
        assert!(
            got[..rows * cols].iter().all(|v| v.is_finite()),
            "large logits produced a non-finite softmax"
        );
        for r in 0..rows {
            let want = softmax_ref(&x[r * cols..(r + 1) * cols]);
            for c in 0..cols {
                assert!(
                    (got[r * cols + c] - want[c]).abs() <= 1e-6,
                    "row {r} col {c}: {} vs {}",
                    got[r * cols + c],
                    want[c]
                );
            }
        }
    });
}

#[test]
fn a_fully_masked_row_is_uniform_not_nan() {
    with_gpu(|rt| {
        // Every position masked out is what an attention row looks like when
        // nothing is visible. Dividing by a zero denominator would give NaN and
        // silently poison whatever consumes it.
        let cols = 32usize;
        let x = vec![f32::NEG_INFINITY; cols];
        let xb = buf(rt, &x);
        let ob = empty(rt, cols);
        nn::softmax_rows_f32(rt, &xb, &ob, 1, cols as u32).unwrap();
        rt.synchronize().unwrap();

        let got = ob.read_f32();
        let uniform = 1.0 / cols as f32;
        for (c, g) in got.iter().take(cols).enumerate() {
            assert!(
                (g - uniform).abs() < 1e-6,
                "masked row position {c} = {g}, want uniform {uniform}"
            );
        }
    });
}

#[test]
fn softmax_in_place_matches_out_of_place() {
    with_gpu(|rt| {
        let (rows, cols) = (5usize, 129usize);
        let x = random_f32(rows * cols, 0xA1A1);
        let a = buf(rt, &x);
        let out = empty(rt, rows * cols);
        nn::softmax_rows_f32(rt, &a, &out, rows as u32, cols as u32).unwrap();

        let b = buf(rt, &x);
        nn::softmax_rows_f32(rt, &b, &b, rows as u32, cols as u32).unwrap();
        rt.synchronize().unwrap();

        // In place, the kernel re-reads `x` after writing part of it. It only
        // works because each pass finishes before the next begins; if that
        // stopped holding, the two would diverge here and nowhere else.
        let (o, i) = (out.read_f32(), b.read_f32());
        for k in 0..rows * cols {
            assert_eq!(o[k].to_bits(), i[k].to_bits(), "in-place differs at {k}");
        }
    });
}

#[test]
fn row_sum_and_row_max_match_a_f64_reference() {
    with_gpu(|rt| {
        let (rows, cols) = (7usize, 1000usize);
        let x = random_f32(rows * cols, 0x5115);
        let xb = buf(rt, &x);
        let sums = empty(rt, rows);
        let maxes = empty(rt, rows);
        nn::row_sum_f32(rt, &xb, &sums, rows as u32, cols as u32).unwrap();
        nn::row_max_f32(rt, &xb, &maxes, rows as u32, cols as u32).unwrap();
        rt.synchronize().unwrap();

        let (gs, gm) = (sums.read_f32(), maxes.read_f32());
        for r in 0..rows {
            let row = &x[r * cols..(r + 1) * cols];
            let want_sum: f64 = row.iter().map(|v| *v as f64).sum();
            let want_max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            // A tree reduction reassociates against a sequential f64 sum; the
            // bound is the usual n*eps*max|term|.
            let bound = 8.0 * f32::EPSILON * cols as f32 * row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(
                (gs[r] as f64 - want_sum).abs() <= bound as f64,
                "row_sum[{r}] = {} want {want_sum} (bound {bound})",
                gs[r]
            );
            assert_eq!(gm[r], want_max, "row_max[{r}]");
        }
    });
}

/// The max reductions seed from the row's own data, not from an infinity.
///
/// Kernels compile with fast math, which may assume no value is infinite, so
/// the lane seed and the padding of lanes past the last simdgroup must not be
/// `-INFINITY`. Neither may they be `-FLT_MAX`: a row of only `-inf` would
/// then report `-FLT_MAX`. Widths around one simdgroup (lanes with no element,
/// a partial last simdgroup) and past one threadgroup, rows of all `-inf`, and
/// rows whose one finite entry is `-FLT_MAX` itself.
#[test]
fn row_max_and_softmax_of_masked_rows_never_invent_a_value() {
    with_gpu(|rt| {
        for cols in [1usize, 31, 33, 100, 1000, 5000] {
            let rows = 3usize;
            let mut x = vec![f32::NEG_INFINITY; rows * cols];
            x[cols + cols / 2] = f32::MIN;
            x[2 * cols + cols - 1] = -2.5;
            let xb = buf(rt, &x);
            let maxes = empty(rt, rows);
            let soft = empty(rt, rows * cols);
            nn::row_max_f32(rt, &xb, &maxes, rows as u32, cols as u32).unwrap();
            nn::softmax_rows_f32(rt, &xb, &soft, rows as u32, cols as u32).unwrap();
            rt.synchronize().unwrap();
            let gm = maxes.read_f32();
            assert_eq!(gm[0], f32::NEG_INFINITY, "cols={cols}: max of an all -inf row");
            assert_eq!(gm[1], f32::MIN, "cols={cols}: max whose only finite entry is f32::MIN");
            assert_eq!(gm[2], -2.5, "cols={cols}: max whose only finite entry is -2.5");
            let got = soft.read_f32();
            let uniform = 1.0 / cols as f32;
            for (c, g) in got[..cols].iter().enumerate() {
                assert!(
                    (g - uniform).abs() <= 1e-6 * uniform.max(1.0),
                    "cols={cols}: masked row [{c}] = {g}, want {uniform}"
                );
            }
            for r in 1..rows {
                let want = softmax_ref(&x[r * cols..(r + 1) * cols]);
                for (c, (g, w)) in got[r * cols..(r + 1) * cols].iter().zip(&want).enumerate() {
                    assert!((g - w).abs() <= 1e-6, "cols={cols} row {r} [{c}] = {g}, want {w}");
                }
            }
        }
    });
}

#[test]
fn reductions_reject_empty_and_undersized_operands() {
    with_gpu(|rt| {
        let full = empty(rt, 4 * 16);
        let short = empty(rt, 3);
        let err = nn::softmax_rows_f32(rt, &full, &full, 4, 0).expect_err("zero cols");
        assert!(err.contains("non-zero"), "{err}");
        let err = nn::row_sum_f32(rt, &full, &short, 4, 16).expect_err("short out");
        assert!(err.contains("buffer holds"), "{err}");
        let err = nn::softmax_rows_f32(rt, &short, &full, 4, 16).expect_err("short x");
        assert!(err.contains("buffer holds"), "{err}");
        assert_eq!(rt.take_dispatch_count(), 0);
    });
}

/// Bit patterns of a read-back row, so "untouched" means bit-identical (NaN included).
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// One run of the three row reductions over `rows x cols`: `(sum, max, softmax)`.
fn run_reductions(
    rt: &std::sync::Arc<tessl::GpuRuntime>,
    x: &[f32],
    rows: usize,
    cols: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let xb = buf(rt, x);
    let (s, m, sm) = (empty(rt, rows), empty(rt, rows), empty(rt, rows * cols));
    nn::row_sum_f32(rt, &xb, &s, rows as u32, cols as u32).unwrap();
    nn::row_max_f32(rt, &xb, &m, rows as u32, cols as u32).unwrap();
    nn::softmax_rows_f32(rt, &xb, &sm, rows as u32, cols as u32).unwrap();
    rt.synchronize().unwrap();
    (s.read_f32(), m.read_f32(), sm.read_f32())
}

/// NaN, +inf and -inf planted at known positions of known rows.
///
/// Rows: 0 clean, 1 one NaN, 2 one +inf, 3 one -inf (not at the maximum), 4 +inf and -inf,
/// 5 clean. The same data without the plants is run first; rows 0 and 5 must come back
/// bit-identical to it, so a poisoned row cannot leak into a neighbour through a shared
/// scratch or a mis-strided read.
///
/// Kernels compile with fast math (`build.rs`), so the compiler is allowed to assume no NaN or
/// inf, yet the device was observed to propagate them: the sum is NaN/+inf/-inf/NaN by row, the
/// +inf maximum wins, and softmax is NaN throughout for any row holding a NaN or +inf. Only the
/// max of a NaN row is left as a set (NaN, or the finite maximum, which is what `fmax` gives):
/// that is the one result fast math may legitimately take either way. The all--inf row is
/// tested above (`row_max_and_softmax_of_masked_rows_never_invent_a_value`) and unchanged.
#[test]
fn planted_non_finite_inputs_poison_exactly_their_rows() {
    with_gpu(|rt| {
        for cols in [33usize, 1000, 5000] {
            let rows = 6usize;
            let clean = random_f32(rows * cols, 0xBAD + cols as u64);
            let mut x = clean.clone();
            let at = |r: usize, c: usize| r * cols + c;
            let (c_nan, c_pinf, c_ninf, c_a, c_b) = (cols / 3, cols - 1, 1, 0, cols / 2);
            x[at(1, c_nan)] = f32::NAN;
            x[at(2, c_pinf)] = f32::INFINITY;
            x[at(3, c_ninf)] = f32::NEG_INFINITY;
            x[at(4, c_a)] = f32::INFINITY;
            x[at(4, c_b)] = f32::NEG_INFINITY;

            let (cs, cm, csm) = run_reductions(rt, &clean, rows, cols);
            let (s, m, sm) = run_reductions(rt, &x, rows, cols);
            let row = |v: &[f32], r: usize| v[r * cols..(r + 1) * cols].to_vec();
            let label = format!("cols={cols}");

            for r in [0usize, 5] {
                assert_eq!(s[r].to_bits(), cs[r].to_bits(), "{label}: sum of clean row {r}");
                assert_eq!(m[r].to_bits(), cm[r].to_bits(), "{label}: max of clean row {r}");
                assert_eq!(
                    bits(&row(&sm, r)),
                    bits(&row(&csm, r)),
                    "{label}: softmax of clean row {r}"
                );
            }

            // Sum: IEEE, row by row.
            assert!(s[1].is_nan(), "{label}: NaN + finite = NaN, got {}", s[1]);
            assert_eq!(s[2], f32::INFINITY, "{label}: sum of a +inf row");
            assert_eq!(s[3], f32::NEG_INFINITY, "{label}: sum of a -inf row");
            assert!(s[4].is_nan(), "{label}: +inf + -inf = NaN, got {}", s[4]);

            // Max: +inf wins; a planted -inf never is the maximum of a row that has finite
            // entries (compared to the row's own finite maximum); a NaN gives NaN or the
            // finite maximum.
            assert_eq!(m[2], f32::INFINITY, "{label}: max of a +inf row");
            assert_eq!(m[4], f32::INFINITY, "{label}: max of a +inf and -inf row");
            let finite_max_3 = row(&x, 3)
                .iter()
                .cloned()
                .filter(|v| v.is_finite())
                .fold(f32::NEG_INFINITY, f32::max);
            assert_eq!(m[3], finite_max_3, "{label}: a planted -inf cannot be a row's maximum");
            let finite_max_1 = row(&x, 1)
                .iter()
                .cloned()
                .filter(|v| v.is_finite())
                .fold(f32::NEG_INFINITY, f32::max);
            assert!(
                m[1].is_nan() || m[1] == finite_max_1,
                "{label}: max of a NaN row is NaN or the finite maximum {finite_max_1}, got {}",
                m[1]
            );

            // Softmax: a row holding a NaN or a +inf is NaN in every entry (torch's answer),
            // never a valid-looking distribution. Before the kernel fix these three rows came
            // back as the uniform 1/cols with no NaN at all (observed on the device, cols 33,
            // 1000 and 5000): the all--inf fallback caught any non-positive denominator,
            // NaN included.
            for (r, what) in [(1usize, "a NaN"), (2, "a +inf"), (4, "a +inf and a -inf")] {
                let out = row(&sm, r);
                assert!(
                    out.iter().all(|p| p.is_nan()),
                    "{label}: softmax of a row holding {what} must be NaN throughout, got {} NaN of {cols}, first {:?}",
                    out.iter().filter(|p| p.is_nan()).count(),
                    &out[..4.min(cols)]
                );
            }
            // A -inf next to finite entries is an ordinary masked row: a distribution over the
            // finite entries with exactly zero mass at the -inf position.
            let out3 = row(&sm, 3);
            let sum_bound = reduction_bound(cols, 1.0);
            assert!(
                out3.iter().all(|p| p.is_finite() && (0.0..=1.0).contains(p))
                    && (out3.iter().map(|p| f64::from(*p)).sum::<f64>() - 1.0).abs() <= sum_bound,
                "{label}: softmax of a masked row is not a distribution (bound {sum_bound})"
            );
            assert_eq!(sm[at(3, c_ninf)], 0.0, "{label}: softmax at a planted -inf");
        }
    });
}

/// Subnormal inputs. Budget for the normal row: `reduction_bound(n, scale)` with scale = sum of
/// |terms|.
///
/// Pinned to what this Apple GPU's fast math was observed to do, not to either outcome. A kernel
/// that takes the other branch fails:
///
/// * `row_sum_f32` flushes. A row of 1000 x 1e-40 sums to 0, and one negative subnormal among
///   zeros sums to 0.
/// * `row_max_f32` keeps the subnormal. The max of that row is 1e-40, not 0.
#[test]
fn subnormal_inputs_are_summed_or_flushed_never_invented() {
    with_gpu(|rt| {
        let cols = 1000usize;
        let sub = 1.0e-40f32;
        assert!(sub > 0.0 && sub < f32::MIN_POSITIVE, "1e-40 must be subnormal in f32");
        let rows = 3usize;
        let mut x = vec![0.0f32; rows * cols];
        x[..cols].fill(sub); // row 0: all subnormal
        x[cols..2 * cols].fill(1.0); // row 1: normal, with one subnormal that must not matter
        x[cols + 7] = sub;
        x[2 * cols + 11] = -sub; // row 2: one negative subnormal in zeros
        let (s, m, _) = run_reductions(rt, &x, rows, cols);
        eprintln!(
            "OBSERVED subnormal sum row0 = {:e}, row2 = {:e}, max row0 = {:e}",
            s[0], s[2], m[0]
        );

        assert_eq!(
            s[0], 0.0,
            "row_sum_f32 flushes a subnormal row: sum of {cols} x {sub:e} got {:e}",
            s[0]
        );
        let ref1 = (cols - 1) as f64 + f64::from(sub);
        let b1 = reduction_bound(cols, ref1);
        assert!(
            (f64::from(s[1]) - ref1).abs() <= b1,
            "normal row with a subnormal: {} want {ref1} +- {b1}",
            s[1]
        );
        assert_eq!(
            s[2], 0.0,
            "row_sum_f32 flushes one negative subnormal among zeros, got {:e}",
            s[2]
        );
        assert_eq!(
            m[0], sub,
            "row_max_f32 keeps a subnormal: max got {:e}, want {sub:e}",
            m[0]
        );
        assert_eq!(m[1], 1.0, "max of the normal row");
        assert_eq!(
            m[2], 0.0,
            "max of zeros and one negative subnormal is 0, got {:e}",
            m[2]
        );
    });
}

/// What an fp16 running sum does with `terms`: every partial sum rounded to f16.
fn f16_running_sum(terms: &[f32]) -> f32 {
    terms
        .iter()
        .fold(0.0f32, |acc, t| f16_bits_to_f32(f32_to_f16_bits(acc + t)))
}

/// f16 within each tile of `tile` products, then those tile sums added in f32.
/// A tile of 1 is the contract (f32 accumulation of f16 products). Width 2 and up is the
/// tiled f16 accumulator the all-ones input does not catch.
fn f16_tiled_sum(terms: &[f32], tile: usize) -> f32 {
    let mut acc = 0.0f32;
    for chunk in terms.chunks(tile) {
        acc += f16_running_sum(chunk);
    }
    acc
}

fn f16_roundtrip(v: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(v))
}

/// One row of A. `b_val` is every element of B, so each product is `a * b_val`.
struct F16Case {
    k: usize,
    m: usize,
    n: usize,
    b_val: f32,
    /// When set, every tile width in 2, 4, 8, 16, 32 must miss the f32 budget.
    tiled: bool,
    row: fn(usize) -> Vec<f32>,
}

fn f16_row_ones(k: usize) -> Vec<f32> {
    vec![1.0; k]
}

fn f16_row_sixteens(k: usize) -> Vec<f32> {
    vec![16.0; k]
}

/// Pairs of +65504, +65504, -65504, -65504. The f32 sum is 0. Any f16 tile of
/// two or more products overflows before the cancellation (65504 + 65504 is
/// past f16's finite range). All ones do not: a tile of ones is exact in f16.
fn f16_row_cancel(k: usize) -> Vec<f32> {
    let h = 65504.0f32;
    (0..k).map(|i| if i % 4 < 2 { h } else { -h }).collect()
}

/// A K-long dot product of f16 operands accumulates in f32 (the contract: f16/bf16 operands
/// "accumulate in f32", `tests/f16.rs`). Each input is checked on the host first, so a
/// vacuous input cannot pass:
///
/// * K = 8192 products of 1.0: a running f16 sum stalls at 2048. A tiled f16 sum of ones
///   stays exact, so this case does not claim to catch a tile.
/// * K = 4096 products of 256.0: the true 2^20 exceeds f16's 65504, so a running f16 sum
///   is +inf. A tile of 64 * 256 still fits in f16.
/// * K = 128 of the cancelling ±65504 pattern: every tile width from 2 to 32 is non-finite
///   or far from the f32 sum 0.
///
/// `GemmBackend::Simdgroup` has no f16 kernel and must refuse. A backend that accepts the
/// call is held to the same f32 reference. Reference: f64 over the products; budget
/// `reduction_bound(K, sum |terms|)`.
#[test]
fn f16_operands_accumulate_in_f32() {
    let cases = [
        F16Case {
            k: 8192,
            m: 128,
            n: 64,
            b_val: 1.0,
            tiled: false,
            row: f16_row_ones,
        },
        F16Case {
            k: 4096,
            m: 128,
            n: 64,
            b_val: 16.0,
            tiled: false,
            row: f16_row_sixteens,
        },
        F16Case {
            k: 128,
            m: 64,
            n: 64,
            b_val: 1.0,
            tiled: true,
            row: f16_row_cancel,
        },
    ];
    with_gpu(|rt| {
        for case in cases {
            let a_row = (case.row)(case.k);
            assert_eq!(a_row.len(), case.k);
            let terms: Vec<f32> = a_row.iter().map(|a| a * case.b_val).collect();
            for (i, t) in terms.iter().enumerate() {
                assert_eq!(f16_roundtrip(*t), *t, "k={}: product {i} is not f16-exact", case.k);
            }
            let abs_sum: f64 = terms.iter().map(|t| f64::from(t.abs())).sum();
            let want = terms.iter().map(|t| f64::from(*t)).sum::<f64>();
            let bound = reduction_bound(case.k, abs_sum);
            let f16_sum = f64::from(f16_running_sum(&terms));
            assert!(
                !f16_sum.is_finite() || (f16_sum - want).abs() > 100.0 * bound,
                "k={}: input does not discriminate (f16 sum {f16_sum}, f32 {want}, bound {bound})",
                case.k
            );
            if case.tiled {
                for tile in [2usize, 4, 8, 16, 32] {
                    assert_eq!(case.k % tile, 0, "k {} not divisible by tile {tile}", case.k);
                    let got = f64::from(f16_tiled_sum(&terms, tile));
                    assert!(
                        !got.is_finite() || (got - want).abs() > 100.0 * bound,
                        "tile {tile}: tiled f16 accumulator is not off the f32 result ({got} vs {want} +- {bound})"
                    );
                }
            }

            let mut a_host = vec![0.0f32; case.m * case.k];
            for row in 0..case.m {
                a_host[row * case.k..(row + 1) * case.k].copy_from_slice(&a_row);
            }
            let a = rt.alloc_tensor_f16(&[case.m, case.k]).unwrap();
            a.buffer.write_f16_bits(&f32_slice_to_f16(&a_host));
            let b = rt.alloc_tensor_f16(&[case.k, case.n]).unwrap();
            b.buffer
                .write_f16_bits(&f32_slice_to_f16(&vec![case.b_val; case.k * case.n]));
            for backend in [GemmBackend::TensorOps, GemmBackend::Simdgroup] {
                let c = tensor_f32(rt, &[case.m, case.n], &vec![0.0; case.m * case.n]);
                match gemm(&a, &b, &c, backend) {
                    Ok(()) => {
                        rt.synchronize().unwrap();
                        for (i, got) in c.buffer.read_f32().iter().enumerate() {
                            assert!(
                                (f64::from(*got) - want).abs() <= bound,
                                "k={} {backend:?}: c[{i}] = {got}, f32-accumulated reference {want} +- {bound} (an f16 accumulator gives {f16_sum})",
                                case.k
                            );
                        }
                    }
                    Err(e) => {
                        assert!(
                            backend == GemmBackend::Simdgroup && e.contains("f16 require TensorOps"),
                            "k={} {backend:?} f16 refusal: {e}",
                            case.k
                        );
                    }
                }
            }
        }
    });
}
