//! Bulk SIMD little-endian float and half-precision decoders.
//!
//! Every routine is bit-for-bit identical to the scalar conversions in
//! `ojas-core` and `ojas-io`, including signed zeros, subnormals, infinities
//! and NaN payloads.

use crate::arch;

/// Decodes little-endian BF16 bytes (`src.len() == dst.len() * 2`) into `f32`
/// values (`u32::from(bits) << 16`).
///
/// # Panics
///
/// Panics if `src.len() != dst.len().checked_mul(2)`.
pub fn decode_bf16_le_to_f32(src: &[u8], dst: &mut [f32]) {
    assert_eq!(
        src.len(),
        dst.len().checked_mul(2).expect("bf16 byte length overflow"),
        "decode_bf16_le_to_f32: src.len() must equal dst.len() * 2"
    );
    if dst.is_empty() {
        return;
    }
    if arch::decode_bf16_le_to_f32_simd(src, dst) {
        return;
    }
    decode_bf16_le_to_f32_scalar(src, dst);
}

#[inline]
pub(crate) fn decode_bf16_le_to_f32_scalar(src: &[u8], dst: &mut [f32]) {
    for (s, d) in src.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
        *d = f32::from_bits(u32::from(u16::from_le_bytes(*s)) << 16);
    }
}

/// Decodes little-endian F32 bytes (`src.len() == dst.len() * 4`) into `f32`.
///
/// # Panics
///
/// Panics if `src.len() != dst.len().checked_mul(4)`.
pub fn decode_f32_le_to_f32(src: &[u8], dst: &mut [f32]) {
    assert_eq!(
        src.len(),
        dst.len().checked_mul(4).expect("f32 byte length overflow"),
        "decode_f32_le_to_f32: src.len() must equal dst.len() * 4"
    );
    for (s, d) in src.as_chunks::<4>().0.iter().zip(dst.iter_mut()) {
        *d = f32::from_le_bytes(*s);
    }
}

/// Decodes little-endian 16-bit BF16 bytes (`src.len() == dst.len() * 2`)
/// into raw `u16` bit patterns.
///
/// # Panics
///
/// Panics if `src.len() != dst.len().checked_mul(2)`.
pub fn decode_bf16_le_to_u16(src: &[u8], dst: &mut [u16]) {
    assert_eq!(
        src.len(),
        dst.len().checked_mul(2).expect("bf16 byte length overflow"),
        "decode_bf16_le_to_u16: src.len() must equal dst.len() * 2"
    );
    for (s, d) in src.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
        *d = u16::from_le_bytes(*s);
    }
}

/// Decodes little-endian F32 bytes (`src.len() == dst.len() * 4`) into BF16
/// `u16` bits using round-to-nearest-even with quiet-NaN preservation
/// (identical to `ojas_core::f32_to_bf16`).
///
/// # Panics
///
/// Panics if `src.len() != dst.len().checked_mul(4)`.
pub fn decode_f32_le_to_bf16(src: &[u8], dst: &mut [u16]) {
    assert_eq!(
        src.len(),
        dst.len().checked_mul(4).expect("f32 byte length overflow"),
        "decode_f32_le_to_bf16: src.len() must equal dst.len() * 4"
    );
    if dst.is_empty() {
        return;
    }
    if arch::decode_f32_le_to_bf16_simd(src, dst) {
        return;
    }
    decode_f32_le_to_bf16_scalar(src, dst);
}

#[inline]
pub(crate) fn f32_bits_to_bf16(bits: u32) -> u16 {
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        ((bits >> 16) as u16) | 0x0040
    } else {
        let round = 0x7FFF + ((bits >> 16) & 1);
        (bits.wrapping_add(round) >> 16) as u16
    }
}

#[inline]
pub(crate) fn decode_f32_le_to_bf16_scalar(src: &[u8], dst: &mut [u16]) {
    for (s, d) in src.as_chunks::<4>().0.iter().zip(dst.iter_mut()) {
        *d = f32_bits_to_bf16(u32::from_le_bytes(*s));
    }
}

/// Exact IEEE 754 binary16 to binary32 conversion, preserving NaN payloads
/// bit-for-bit as `ojas_io::f16_to_f32` does.
#[inline]
pub(crate) fn f16_bits_to_f32(bits: u16) -> f32 {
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

/// Decodes little-endian IEEE F16 bytes (`src.len() == dst.len() * 2`) into
/// `f32`, bit-for-bit identical to `ojas_io::f16_to_f32`.
///
/// # Panics
///
/// Panics if `src.len() != dst.len().checked_mul(2)`.
pub fn decode_f16_le_to_f32(src: &[u8], dst: &mut [f32]) {
    assert_eq!(
        src.len(),
        dst.len().checked_mul(2).expect("f16 byte length overflow"),
        "decode_f16_le_to_f32: src.len() must equal dst.len() * 2"
    );
    if dst.is_empty() {
        return;
    }
    if arch::decode_f16_le_to_f32_simd(src, dst) {
        return;
    }
    decode_f16_le_to_f32_scalar(src, dst);
}

#[inline]
pub(crate) fn decode_f16_le_to_f32_scalar(src: &[u8], dst: &mut [f32]) {
    for (s, d) in src.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
        *d = f16_bits_to_f32(u16::from_le_bytes(*s));
    }
}

/// Decodes little-endian IEEE F16 bytes (`src.len() == dst.len() * 2`) into
/// BF16 `u16` bits (widening exactly to `f32`, then rounding once to nearest
/// even).
///
/// # Panics
///
/// Panics if `src.len() != dst.len().checked_mul(2)`.
pub fn decode_f16_le_to_bf16(src: &[u8], dst: &mut [u16]) {
    assert_eq!(
        src.len(),
        dst.len().checked_mul(2).expect("f16 byte length overflow"),
        "decode_f16_le_to_bf16: src.len() must equal dst.len() * 2"
    );
    for (s, d) in src.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
        *d = f32_bits_to_bf16(f16_bits_to_f32(u16::from_le_bytes(*s)).to_bits());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_le_to_f32_is_bit_identical_for_all_u16_values() {
        let mut src = Vec::with_capacity(65536 * 2);
        for v in 0u16..=u16::MAX {
            src.extend_from_slice(&v.to_le_bytes());
        }
        // Test full 65536 + odd tail lengths.
        for len in [0usize, 1, 3, 7, 8, 9, 15, 16, 17, 65536] {
            let mut got = vec![0.0f32; len];
            let mut want = vec![0.0f32; len];
            decode_bf16_le_to_f32(&src[..len * 2], &mut got);
            decode_bf16_le_to_f32_scalar(&src[..len * 2], &mut want);
            for i in 0..len {
                assert_eq!(got[i].to_bits(), want[i].to_bits(), "len {len} idx {i}");
            }
        }
    }

    #[test]
    fn f16_le_to_f32_is_bit_identical_for_all_u16_values() {
        let mut src = Vec::with_capacity(65536 * 2);
        for v in 0u16..=u16::MAX {
            src.extend_from_slice(&v.to_le_bytes());
        }
        for len in [0usize, 1, 7, 8, 9, 31, 65536] {
            let mut got = vec![0.0f32; len];
            let mut want = vec![0.0f32; len];
            decode_f16_le_to_f32(&src[..len * 2], &mut got);
            decode_f16_le_to_f32_scalar(&src[..len * 2], &mut want);
            for i in 0..len {
                assert_eq!(
                    got[i].to_bits(),
                    want[i].to_bits(),
                    "f16 len {len} idx {i} (bits 0x{:04x})",
                    i as u16
                );
            }
        }
    }

    #[test]
    fn f32_le_to_bf16_is_bit_identical_across_edge_cases() {
        let cases: Vec<u32> = vec![
            0x0000_0000, // +0
            0x8000_0000, // -0
            0x3f80_0000, // 1.0
            0x3f80_7fff, // just below tie
            0x3f80_8000, // tie to even (down)
            0x3f81_8000, // tie to even (up)
            0x3f80_8001, // just above tie
            0x7f7f_ffff, // max finite -> inf
            0x7f80_0000, // +inf
            0xff80_0000, // -inf
            0x7f80_0001, // sNaN payload in low bits only
            0xff80_0001, // negative sNaN payload in low bits only
            0x7fc0_0000, // qNaN
            0x7fff_ffff, // max NaN
            0x0000_0001, // min subnormal
            0xbf80_8000, // negative tie
            0xbf81_8000, // negative tie up
        ];
        let mut src = Vec::new();
        for &b in &cases {
            src.extend_from_slice(&b.to_le_bytes());
        }
        // Add pseudo-random patterns to exercise multiple AVX2 vectors + tail.
        let mut x = 0x1234_5678u32;
        for _ in 0..1024 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            src.extend_from_slice(&x.to_le_bytes());
        }
        let n = src.len() / 4;
        let mut got = vec![0u16; n];
        let mut want = vec![0u16; n];
        decode_f32_le_to_bf16(&src, &mut got);
        decode_f32_le_to_bf16_scalar(&src, &mut want);
        assert_eq!(got, want);
    }
}
