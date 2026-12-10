//! Exhaustive 65,536-input bit-identity tests for BF16/F16 bulk widening and LE copies.

use ojas_simd::{
    copy_le_f32, copy_le_u16, widen_bf16_le_to_f32, widen_bf16_le_to_f32_portable,
    widen_f16_le_to_f32, widen_f16_le_to_f32_portable, SimdError,
};

#[test]
fn bf16_widen_matches_portable_across_all_65536_inputs() {
    let mut bytes = Vec::with_capacity(65536 * 2);
    for bits in 0u16..=u16::MAX {
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    let mut simd = vec![0.0f32; 65536];
    let mut portable = vec![0.0f32; 65536];
    widen_bf16_le_to_f32(&bytes, &mut simd).unwrap();
    widen_bf16_le_to_f32_portable(&bytes, &mut portable).unwrap();
    for bits in 0usize..65536 {
        assert_eq!(
            simd[bits].to_bits(),
            portable[bits].to_bits(),
            "bf16 mismatch at 0x{bits:04x}"
        );
        assert_eq!(simd[bits].to_bits(), (bits as u32) << 16);
    }
}

#[test]
fn f16_widen_matches_portable_across_all_65536_inputs() {
    let mut bytes = Vec::with_capacity(65536 * 2);
    for bits in 0u16..=u16::MAX {
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    let mut simd = vec![0.0f32; 65536];
    let mut portable = vec![0.0f32; 65536];
    widen_f16_le_to_f32(&bytes, &mut simd).unwrap();
    widen_f16_le_to_f32_portable(&bytes, &mut portable).unwrap();
    for bits in 0usize..65536 {
        assert_eq!(
            simd[bits].to_bits(),
            portable[bits].to_bits(),
            "f16 mismatch at 0x{bits:04x}: simd=0x{:08x}, portable=0x{:08x}",
            simd[bits].to_bits(),
            portable[bits].to_bits()
        );
    }
}

#[test]
fn tail_lengths_0_to_25_and_error_checks() {
    let sample_bits: Vec<u16> = (0..25u16)
        .map(|i| match i {
            0 => 0x0000, // +0
            1 => 0x8000, // -0
            2 => 0x0001, // smallest subnormal
            3 => 0x7C00, // +inf
            4 => 0xFC00, // -inf
            5 => 0x7C01, // sNaN
            6 => 0x7E01, // qNaN
            7 => 0xFFFF, // -qNaN
            _ => 0x3C00u16.wrapping_add(i * 137),
        })
        .collect();
    let sample_bytes: Vec<u8> = sample_bits.iter().flat_map(|b| b.to_le_bytes()).collect();

    for len in 0..=sample_bits.len() {
        let mut bf_simd = vec![0.0f32; len];
        let mut bf_port = vec![0.0f32; len];
        widen_bf16_le_to_f32(&sample_bytes[..len * 2], &mut bf_simd).unwrap();
        widen_bf16_le_to_f32_portable(&sample_bytes[..len * 2], &mut bf_port).unwrap();
        for i in 0..len {
            assert_eq!(bf_simd[i].to_bits(), bf_port[i].to_bits());
        }

        let mut f16_simd = vec![0.0f32; len];
        let mut f16_port = vec![0.0f32; len];
        widen_f16_le_to_f32(&sample_bytes[..len * 2], &mut f16_simd).unwrap();
        widen_f16_le_to_f32_portable(&sample_bytes[..len * 2], &mut f16_port).unwrap();
        for i in 0..len {
            assert_eq!(f16_simd[i].to_bits(), f16_port[i].to_bits());
        }

        let mut u16_out = vec![0u16; len];
        copy_le_u16(&sample_bytes[..len * 2], &mut u16_out).unwrap();
        assert_eq!(u16_out, sample_bits[..len]);
    }

    let mut f32_out = [0.0f32; 2];
    assert!(matches!(
        widen_bf16_le_to_f32(&[0u8; 3], &mut f32_out),
        Err(SimdError::OutputLength {
            output: 3,
            expected: 4
        })
    ));
    assert!(matches!(
        widen_f16_le_to_f32(&[0u8; 5], &mut f32_out),
        Err(SimdError::OutputLength {
            output: 5,
            expected: 4
        })
    ));
    let mut u16_out = [0u16; 2];
    assert!(matches!(
        copy_le_u16(&[0u8; 3], &mut u16_out),
        Err(SimdError::OutputLength {
            output: 3,
            expected: 4
        })
    ));
    let f32_vals = [1.5f32, -0.0, f32::INFINITY, f32::from_bits(0x7fc0_0001)];
    let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut f32_copied = [0.0f32; 4];
    copy_le_f32(&f32_bytes, &mut f32_copied).unwrap();
    for (a, b) in f32_vals.iter().zip(f32_copied.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!(matches!(
        copy_le_f32(&[0u8; 7], &mut f32_out),
        Err(SimdError::OutputLength {
            output: 7,
            expected: 8
        })
    ));
}
