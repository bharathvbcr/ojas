//! The order-proof rescale products the MSL and WGSL emitters share.
//!
//! The max-rescaled loss reductions finish by multiplying a scaled mean back
//! up by the scale (`s * (s * mean)` for MSE, `(2 * mean) * m` for L1, and the
//! Huber branches). Written in that order, every intermediate stays finite
//! whenever the result does. A shader compiler that may reorder float
//! products, as Metal does for wgpu's shaders (wgpu-hal builds them with
//! Metal's default fast math), can instead evaluate `(s * s) * mean` and
//! overflow to inf on a finite loss: `mse_loss_forward` of a single 1e20
//! outlier in 1000 elements (true value 1e37) returned `NonFinite` that way.
//!
//! [`rescale_fns`] emits `gen_rescale2(a, b) = a * b` and
//! `gen_rescale3(a, b, c) = a * (b * c)` computed in the extended-range float
//! (`GenWideFloat`, value = m * 2^e). Each product multiplies two mantissas in
//! `[1, 2)` and adds exponents, and the value only returns to `f32` through
//! the bit-level `gen_wide_to_f32`, so no reordering can overflow or underflow
//! an intermediate. When no written intermediate leaves the normal range the
//! result has the same bits as the written `f32` products. A result beyond
//! the `f32` range is inf, so a true overflow still faults; a result below the
//! normal range is the zero of its sign, as the FTZ contract requires.
//!
//! The same compiler freedom breaks the scale itself and the per-element
//! scaling. `0.5 * p - 0.5 * t` (the half-difference that keeps
//! `|p - t| <= 2 * FLT_MAX` finite) may be factored into `0.5 * (p - t)`, which
//! overflows for opposite-sign inputs near `FLT_MAX`; `gen_half` halves from
//! the bits, which no algebraic rewrite sees through. And `d / m` may be
//! evaluated as `d * (1 / m)`, whose reciprocal flushes to zero once
//! `m > 2^126`, zeroing every scaled term; `gen_quot` divides the mantissas,
//! both in `[1, 2)`, and subtracts exponents, so no reciprocal leaves the
//! normal range. Its mantissa quotient is the target's own `/`, so it is as
//! accurate as that division and no more.
//!
//! WGSL has no precise divide, so the WGSL emitter writes every `f32`
//! division (`BinaryOp::Div`) as `gen_quot`, and the hand-written norm and
//! clip kernels divide by their scales through it too. The WGSL `gen_quot`
//! therefore settles IEEE's special cases from the bits before dividing:
//! NaN in, `0 / 0` and `inf / inf` give NaN; `x / 0` and `inf / x` give the
//! signed infinity; `x / inf` and `0 / x` give the signed zero. An input whose
//! exponent field is zero is a zero (FTZ), so a subnormal divisor divides as
//! zero. MSL keeps `precise::divide` for `BinaryOp::Div` and its `gen_quot`
//! text is unchanged.
//!
//! [`rescale_fns`] is the only place either emitter gets the helpers' text
//! from.

use crate::ftz::Lang;

/// Name of the emitted two-factor helper, `a * b`.
pub(crate) const RESCALE2_FN: &str = "gen_rescale2";

/// Name of the emitted three-factor helper, `a * (b * c)`.
pub(crate) const RESCALE3_FN: &str = "gen_rescale3";

/// Name of the emitted halving helper, `0.5 * x` from the bits.
pub(crate) const HALF_FN: &str = "gen_half";

/// Name of the emitted quotient helper, `a / b` in the extended-range float.
pub(crate) const QUOT_FN: &str = "gen_quot";

/// Source text of the rescale and halving helpers for `lang`, followed by a
/// blank line. The emitter's `GenWideFloat` helpers and its flush helper must
/// already be defined.
pub(crate) fn rescale_fns(lang: Lang) -> String {
    let (sig2, sig3, sig_quot, sig_half, bits, to_float) = match lang {
        Lang::Msl => (
            format!("inline float {RESCALE2_FN}(float a, float b)"),
            format!("inline float {RESCALE3_FN}(float a, float b, float c)"),
            format!("inline float {QUOT_FN}(float a, float b)"),
            format!("inline float {HALF_FN}(float x)"),
            "const uint w = as_type<uint>(x);\nconst uint e = w & 0x7f800000u;",
            "as_type<float>",
        ),
        Lang::Wgsl => (
            format!("fn {RESCALE2_FN}(a: f32, b: f32) -> f32"),
            format!("fn {RESCALE3_FN}(a: f32, b: f32, c: f32) -> f32"),
            format!("fn {QUOT_FN}(a: f32, b: f32) -> f32"),
            format!("fn {HALF_FN}(x: f32) -> f32"),
            "let w = bitcast<u32>(x);\nlet e = w & 0x7f800000u;",
            "bitcast<f32>",
        ),
    };
    // WGSL's `gen_quot` is every generated f32 division (the emitter's
    // `BinaryOp::Div`) and the hand-written norm and clip kernels' too, so it
    // settles the IEEE special cases from the bits: fast math may assume no
    // inf or NaN reaches a float operation, so `a / b` cannot be trusted to.
    // An input with a zero exponent field is a zero (FTZ). MSL divides with
    // `precise::divide` and never calls its `gen_quot`, whose text stays as
    // tessl pins it.
    let quot_body = match lang {
        Lang::Msl => "return gen_wide_to_f32(gen_wide_div(gen_wide_from_f32(a), gen_wide_from_f32(b)));\n",
        Lang::Wgsl => "let ua = bitcast<u32>(a);\n\
                       let ub = bitcast<u32>(b);\n\
                       let sign = (ua ^ ub) & 0x80000000u;\n\
                       let ea = ua & 0x7f800000u;\n\
                       let eb = ub & 0x7f800000u;\n\
                       let a_inf = ea == 0x7f800000u;\n\
                       let b_inf = eb == 0x7f800000u;\n\
                       let a_nan = a_inf && (ua & 0x007fffffu) != 0u;\n\
                       let b_nan = b_inf && (ub & 0x007fffffu) != 0u;\n\
                       let a_zero = ea == 0u;\n\
                       let b_zero = eb == 0u;\n\
                       if (a_nan || b_nan || (a_inf && b_inf) || (a_zero && b_zero)) {\n\
                       return bitcast<f32>(0x7fc00000u);\n\
                       }\n\
                       if (a_inf || b_zero) {\n\
                       return bitcast<f32>(sign | 0x7f800000u);\n\
                       }\n\
                       if (b_inf || a_zero) {\n\
                       return bitcast<f32>(sign);\n\
                       }\n\
                       return gen_wide_to_f32(gen_wide_div(gen_wide_from_f32(a), gen_wide_from_f32(b)));\n",
    };
    // Unindented, like the rest of each emitter's helper prelude.
    format!(
        "// a * b and a * (b * c) in the extended-range float: no reordering of the\n\
         // products can overflow an intermediate that the written order keeps finite.\n\
         {sig2} {{\n\
         return gen_wide_to_f32(gen_wide_mul(gen_wide_from_f32(a), gen_wide_from_f32(b)));\n\
         }}\n\
         \n\
         {sig3} {{\n\
         return gen_wide_to_f32(gen_wide_mul(gen_wide_from_f32(a), gen_wide_mul(gen_wide_from_f32(b), gen_wide_from_f32(c))));\n\
         }}\n\
         \n\
         // a / b in the extended-range float: the divisor's mantissa is in [1, 2), so a\n\
         // compiler that divides through a reciprocal cannot flush 1 / b to zero when\n\
         // |b| > 2^126.\n\
         {sig_quot} {{\n\
         {quot_body}\
         }}\n\
         \n\
         // 0.5 * x from the bits (exact; a result below the normal range is the zero of\n\
         // its sign), so `{HALF_FN}(p) - {HALF_FN}(t)` cannot be refactored into the\n\
         // overflowing 0.5 * (p - t).\n\
         {sig_half} {{\n\
         {bits}\n\
         if (e == 0x7f800000u) {{\n\
         return x;\n\
         }}\n\
         if (e <= 0x00800000u) {{\n\
         return {to_float}(w & 0x80000000u);\n\
         }}\n\
         return {to_float}(w - 0x00800000u);\n\
         }}\n\
         \n"
    )
}
