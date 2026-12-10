//! Bulk SIMD widening for BF16/F16 little-endian byte slices to `f32`, plus
//! bulk little-endian `u16`/`f32` copies.
//!
//! Bit-identity contract:
//! - `widen_bf16_le_to_f32` matches `f32::from_bits(u32::from(bits) << 16)`
//!   for every one of the 65,536 `u16` inputs.
//! - `widen_f16_le_to_f32` matches `ojas_io::f16_to_f32` bit-for-bit across
//!   all 65,536 `u16` inputs, including subnormals, signed zeros, infinities,
//!   and NaN payloads (preserving signaling NaN bits rather than quieting them).

/// Scalar exact BF16 -> F32 conversion.
#[inline(always)]
fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Scalar exact F16 -> F32 conversion, bit-identical to `ojas_io::f16_to_f32`.
#[inline(always)]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let man = u32::from(bits & 0x03FF);
    match (exp, man) {
        (0, 0) => f32::from_bits(sign),
        (0, _) => f32::from_bits(sign | (man as f32 * f32::from_bits(0x3380_0000)).to_bits()),
        (31, 0) => f32::from_bits(sign | 0x7F80_0000),
        (31, _) => f32::from_bits(sign | 0x7F80_0000 | (man << 13)),
        _ => f32::from_bits(sign | ((exp + 112) << 23) | (man << 13)),
    }
}

pub(crate) fn widen_bf16_le_to_f32_portable(src: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len() * 2);
    for (s, d) in src.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
        *d = bf16_bits_to_f32(u16::from_le_bytes(*s));
    }
}

pub(crate) fn widen_f16_le_to_f32_portable(src: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len() * 2);
    for (s, d) in src.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
        *d = f16_bits_to_f32(u16::from_le_bytes(*s));
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{widen_bf16_le_to_f32_portable, widen_f16_le_to_f32_portable};
    use core::arch::x86_64::{
        __m128i, _mm256_and_si256, _mm256_castsi256_ps, _mm256_cmpgt_epi32, _mm256_cvtepu16_epi32,
        _mm256_cvtph_ps, _mm256_movemask_ps, _mm256_set1_epi32, _mm256_slli_epi32,
        _mm256_storeu_ps, _mm_loadu_si128,
    };

    /// # Safety
    ///
    /// Caller must ensure `avx2` is supported and `src.len() == dst.len() * 2`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn widen_bf16_avx2(src: &[u8], dst: &mut [f32]) {
        let n = dst.len();
        let chunks = n / 8;
        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr();
        for i in 0..chunks {
            // SAFETY: `i < n / 8`, so `i * 16 + 16 <= src.len()` and `i * 8 + 8 <= dst.len()`.
            unsafe {
                let raw = _mm_loadu_si128(src_ptr.add(i * 16).cast::<__m128i>());
                let wide = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(raw));
                _mm256_storeu_ps(dst_ptr.add(i * 8), _mm256_castsi256_ps(wide));
            }
        }
        let done = chunks * 8;
        if done < n {
            widen_bf16_le_to_f32_portable(&src[done * 2..], &mut dst[done..]);
        }
    }

    /// # Safety
    ///
    /// Caller must ensure `avx2` and `f16c` are supported and `src.len() == dst.len() * 2`.
    #[target_feature(enable = "avx2,f16c")]
    pub(super) unsafe fn widen_f16_avx2_f16c(src: &[u8], dst: &mut [f32]) {
        let n = dst.len();
        let chunks = n / 8;
        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr();
        let abs_mask = _mm256_set1_epi32(0x7FFF);
        let inf_bits = _mm256_set1_epi32(0x7C00);
        for i in 0..chunks {
            // SAFETY: `i < n / 8`, so `i * 16 + 16 <= src.len()` and `i * 8 + 8 <= dst.len()`.
            unsafe {
                let raw = _mm_loadu_si128(src_ptr.add(i * 16).cast::<__m128i>());
                // Hardware `vcvtph2ps` quiets signaling NaNs, whereas `ojas_io::f16_to_f32`
                // preserves the exact 10-bit payload (`man << 13`) without setting bit 22.
                // Check for any NaN lane (`(bits & 0x7FFF) > 0x7C00`); finite/inf/subnormal
                // lanes take the single-instruction hardware fast path.
                let u32s = _mm256_cvtepu16_epi32(raw);
                let is_nan = _mm256_cmpgt_epi32(_mm256_and_si256(u32s, abs_mask), inf_bits);
                if _mm256_movemask_ps(_mm256_castsi256_ps(is_nan)) == 0 {
                    let f = _mm256_cvtph_ps(raw);
                    _mm256_storeu_ps(dst_ptr.add(i * 8), f);
                } else {
                    widen_f16_le_to_f32_portable(
                        &src[i * 16..i * 16 + 16],
                        &mut dst[i * 8..i * 8 + 8],
                    );
                }
            }
        }
        let done = chunks * 8;
        if done < n {
            widen_f16_le_to_f32_portable(&src[done * 2..], &mut dst[done..]);
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod aarch64_neon {
    use super::widen_bf16_le_to_f32_portable;
    use core::arch::aarch64::{
        vld1_u8, vmovl_u16, vreinterpret_u16_u8, vreinterpretq_f32_u32, vshlq_n_u32, vst1q_f32,
    };

    /// # Safety
    ///
    /// NEON must be available and `src.len() == dst.len() * 2`.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn widen_bf16_neon(src: &[u8], dst: &mut [f32]) {
        let n = dst.len();
        let chunks = n / 4;
        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr();
        for i in 0..chunks {
            // SAFETY: `i < n / 4`, so `i * 8 + 8 <= src.len()` and `i * 4 + 4 <= dst.len()`.
            unsafe {
                let raw = vreinterpret_u16_u8(vld1_u8(src_ptr.add(i * 8)));
                let wide = vshlq_n_u32::<16>(vmovl_u16(raw));
                vst1q_f32(dst_ptr.add(i * 4), vreinterpretq_f32_u32(wide));
            }
        }
        let done = chunks * 4;
        if done < n {
            widen_bf16_le_to_f32_portable(&src[done * 2..], &mut dst[done..]);
        }
    }
}

pub(crate) fn widen_bf16_le_to_f32(src: &[u8], dst: &mut [f32]) {
    assert_eq!(
        src.len(),
        dst.len().checked_mul(2).expect("length overflow")
    );
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` is detected and `src.len() == dst.len() * 2`.
            unsafe { x86::widen_bf16_avx2(src, dst) };
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `neon` is enabled and `src.len() == dst.len() * 2`.
        unsafe { aarch64_neon::widen_bf16_neon(src, dst) };
        return;
    }
    #[allow(unreachable_code)]
    widen_bf16_le_to_f32_portable(src, dst);
}

pub(crate) fn widen_f16_le_to_f32(src: &[u8], dst: &mut [f32]) {
    assert_eq!(
        src.len(),
        dst.len().checked_mul(2).expect("length overflow")
    );
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c") {
            // SAFETY: `avx2` and `f16c` are detected and `src.len() == dst.len() * 2`.
            unsafe { x86::widen_f16_avx2_f16c(src, dst) };
            return;
        }
    }
    widen_f16_le_to_f32_portable(src, dst);
}

pub(crate) fn copy_le_u16(src: &[u8], dst: &mut [u16]) {
    assert_eq!(
        src.len(),
        dst.len().checked_mul(2).expect("length overflow")
    );
    if src.is_empty() {
        return;
    }
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `src` and `dst` are valid, non-overlapping (shared vs exclusive borrow),
        // and `src.len() == dst.len() * 2` bytes; `u16` has no invalid bit patterns.
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), src.len());
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (s, d) in src.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
            *d = u16::from_le_bytes(*s);
        }
    }
}

pub(crate) fn copy_le_f32(src: &[u8], dst: &mut [f32]) {
    assert_eq!(
        src.len(),
        dst.len().checked_mul(4).expect("length overflow")
    );
    if src.is_empty() {
        return;
    }
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `src` and `dst` are valid, non-overlapping (shared vs exclusive borrow),
        // and `src.len() == dst.len() * 4` bytes; `f32` has no invalid bit patterns.
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), src.len());
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (s, d) in src.as_chunks::<4>().0.iter().zip(dst.iter_mut()) {
            *d = f32::from_le_bytes(*s);
        }
    }
}
