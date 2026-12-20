//! The explicit subnormal flush the MSL and WGSL emitters share.
//!
//! Metal and wgpu declare `ojas_core::SubnormalMode::FlushToZero`. The
//! generated kernels make that flush explicit instead of leaving it to the
//! hardware, which may or may not flush (Apple GPUs do; a software Vulkan
//! adapter may not): every `f32` the generated ops load from, or store to, a
//! device buffer passes through [`FLUSH_FN`], and the wide-float helpers treat
//! a zero exponent field as a signed zero.
//!
//! The helper is the bit-level pattern of `flush_subnormal` in
//! `ojas-kernels/src/wgsl/quant.wgsl`: a value whose exponent field is zero
//! becomes the zero with its sign, read from the bits, with no float multiply.
//! [`flush_subnormal_fn`] is the only place either emitter gets its text from.

/// Name of the emitted flush helper, `f32 -> f32` in both languages.
pub(crate) const FLUSH_FN: &str = "gen_flush_subnormal";

/// Shading language an emitter writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lang {
    /// Metal Shading Language (`emit_msl`).
    Msl,
    /// WGSL (`emit_wgsl`).
    Wgsl,
}

/// Source text of the flush helper for `lang`, followed by a blank line.
pub(crate) fn flush_subnormal_fn(lang: Lang) -> String {
    let (signature, bits, from_bits) = match lang {
        Lang::Msl => (
            format!("inline float {FLUSH_FN}(float x)"),
            "const uint w = as_type<uint>(x);",
            "as_type<float>(w & 0x80000000u)",
        ),
        Lang::Wgsl => (
            format!("fn {FLUSH_FN}(x: f32) -> f32"),
            "let w = bitcast<u32>(x);",
            "bitcast<f32>(w & 0x80000000u)",
        ),
    };
    // Unindented, like the rest of each emitter's helper prelude.
    format!(
        "// Subnormal f32 -> zero of the same sign, from the bits (the declared FTZ contract).\n\
         {signature} {{\n\
         {bits}\n\
         if ((w & 0x7f800000u) == 0u) {{\n\
         return {from_bits};\n\
         }}\n\
         return x;\n\
         }}\n\
         \n"
    )
}

/// `expr` wrapped in the flush helper.
pub(crate) fn flush(expr: &str) -> String {
    format!("{FLUSH_FN}({expr})")
}
