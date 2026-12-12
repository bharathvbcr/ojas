//! Fixed-order `Numerics::Exact` Metal kernel metadata and Apple GPU subnormal
//! flush-to-zero boundary documentation and parity classification.
//!
//! All kernels in `kernels/ojas_exact.metal` are compiled with
//! `-ffp-contract=off -fmetal-math-mode=safe` and execute strictly ascending
//! index reductions without FMA, atomics, or cross-thread tree reductions.
//!
//! ## Apple GPU subnormal boundary
//!
//! Apple GPUs flush `f32` subnormals to zero (operands, products, partial sums,
//! and results) regardless of Metal compiler options. Under [`ojas_core::Numerics::Exact`],
//! `MetalBackend` therefore guarantees bit-identity with `CpuBackend(Numerics::Exact)`
//! on all normal values, while any divergence caused by a subnormal operand,
//! intermediate, or result is classified as [`MetalSubnormalBehavior::FlushToZero`].

/// Every fixed-order kernel defined in `kernels/ojas_exact.metal`, preloaded at
/// Metal device thread startup.
pub const EXACT_KERNELS: &[&str] = &[
    "ojas_exact_reduce_axis_f32",
    "ojas_exact_reduce_axis_bwd_f32",
    "ojas_exact_softmax_fwd_f32",
    "ojas_exact_softmax_bwd_f32",
    "ojas_exact_rms_norm_fwd_f32",
    "ojas_exact_rms_norm_bwd_dx_f32",
    "ojas_exact_rms_norm_bwd_dw_f32",
    "ojas_exact_layer_norm_fwd_f32",
    "ojas_exact_layer_norm_bwd_dx_f32",
    "ojas_exact_layer_norm_bwd_dwb_f32",
    "ojas_exact_group_norm_fwd_f32",
    "ojas_exact_attn_fwd_f32",
    "ojas_exact_attn_bwd_dq_f32",
    "ojas_exact_attn_bwd_dkv_f32",
    "ojas_exact_ce_fwd_row_f32",
    "ojas_exact_ce_fwd_mean_f32",
    "ojas_exact_ce_bwd_f32",
    "ojas_exact_lce_stats_f32",
];

/// Subnormal arithmetic behavior of fixed-order `f32` kernels on a backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MetalSubnormalBehavior {
    /// Apple GPU hardware/driver flushes `f32` subnormal operands, products,
    /// partial sums, and results to zero regardless of compiler flags.
    /// Bit-identity with CPU `Exact` holds on all normal values; subnormal
    /// divergences are classified as flushed-to-zero.
    FlushToZero,
}

/// Element-wise parity classification between `MetalBackend(Numerics::Exact)`
/// and `CpuBackend(Numerics::Exact)`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MetalExactParityTally {
    /// Elements that are bit-identical (or both NaN).
    pub equal: usize,
    /// Elements that differ from CPU `Exact` solely because Apple GPU flushed
    /// a subnormal result, operand, or intermediate to zero.
    pub flushed_subnormal: usize,
    /// Elements whose divergence is NOT explained by subnormal flush-to-zero.
    pub unexplained: usize,
    /// Diagnostic description of the first unexplained divergence, if any.
    pub first_unexplained: Option<String>,
}

/// Flush an `f32` subnormal value to signed zero, matching Apple GPU FTZ.
#[inline]
pub fn flush_subnormal_f32(x: f32) -> f32 {
    if x.is_subnormal() {
        0.0f32.copysign(x)
    } else {
        x
    }
}

/// Classify `metal` against `cpu` (and optional `flushed_refs` computed on CPU
/// with subnormal operands flushed to zero).
pub fn classify_metal_exact_parity(
    metal: &[f32],
    cpu: &[f32],
    flushed_refs: &[&[f32]],
) -> MetalExactParityTally {
    assert_eq!(metal.len(), cpu.len());
    let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
    let mut tally = MetalExactParityTally::default();
    for (i, (&m, &c)) in metal.iter().zip(cpu).enumerate() {
        if same(m, c) {
            tally.equal += 1;
        } else if (m == 0.0 && c.is_subnormal()) || flushed_refs.iter().any(|f| same(m, f[i])) {
            tally.flushed_subnormal += 1;
        } else {
            tally.unexplained += 1;
            if tally.first_unexplained.is_none() {
                tally.first_unexplained = Some(format!(
                    "idx {i}: metal={m:e} (0x{:08x}) cpu={c:e} (0x{:08x})",
                    m.to_bits(),
                    c.to_bits()
                ));
            }
        }
    }
    tally
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXACT_METAL_SOURCE: &str = include_str!("../kernels/ojas_exact.metal");

    #[test]
    fn exact_metal_source_defines_every_kernel_and_forbids_fma_and_atomics() {
        for &name in EXACT_KERNELS {
            let decl = format!("kernel void {name}(");
            assert!(
                EXACT_METAL_SOURCE.contains(&decl),
                "ojas_exact.metal is missing kernel `{name}`"
            );
        }
        // Strip line comments so doc notes mentioning forbidden ops don't trigger.
        let code: String = EXACT_METAL_SOURCE
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        for forbidden in ["fma(", "fmaf(", "atomic_fetch_add", "simd_sum", "simd_max"] {
            assert!(
                !code.contains(forbidden),
                "ojas_exact.metal must not use `{forbidden}`"
            );
        }
    }

    #[test]
    fn classify_metal_exact_parity_distinguishes_normal_subnormal_and_mismatch() {
        let sub = f32::from_bits(1); // smallest positive subnormal
        assert!(sub.is_subnormal());
        let cpu = [1.0f32, sub, 2.5f32];
        let metal = [1.0f32, 0.0f32, 2.5f32];
        let tally = classify_metal_exact_parity(&metal, &cpu, &[]);
        assert_eq!(tally.equal, 2);
        assert_eq!(tally.flushed_subnormal, 1);
        assert_eq!(tally.unexplained, 0);
        assert!(tally.first_unexplained.is_none());

        let bad_metal = [1.0f32, 0.0f32, 2.75f32];
        let bad = classify_metal_exact_parity(&bad_metal, &cpu, &[]);
        assert_eq!(bad.unexplained, 1);
        assert!(bad.first_unexplained.is_some());
    }
}
