//! Correctness tests for BF16 GEMM and Gram kernels.

mod common;

use common::*;
use ojas_simd::{
    bf16_gemm_tile, bf16_gemm_tile_scratch, bf16_gemm_tile_with, bf16_gram, Bf16Backend, SimdError,
};

fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[test]
fn bf16_backend_detection_and_unavailable_error() {
    let d = Bf16Backend::detect();
    assert!(d.is_available());
    assert!(Bf16Backend::Portable.is_available());
    for bk in Bf16Backend::ALL.into_iter().filter(|b| !b.is_available()) {
        let mut c = [0.0f32; 1];
        let r = bf16_gemm_tile_with(
            bk,
            1,
            1,
            1,
            &[0x3f80],
            1,
            1,
            &[0x3f80],
            1,
            1,
            &mut c,
            1,
            false,
        );
        assert_eq!(r, Err(SimdError::Bf16BackendUnavailable { backend: bk }));
        assert_eq!(c, [0.0]);
    }
}

#[test]
fn bf16_gemm_matches_f64_reference_across_shapes_and_layouts() {
    let mut rng = Rng::new(101);
    let shapes = [
        (1, 1, 1),
        (7, 9, 5),
        (17, 33, 19),
        (32, 64, 37),
        (65, 13, 129),
    ];
    for &(m, n, k) in &shapes {
        for (a_trans, b_trans) in [(false, false), (false, true), (true, false), (true, true)] {
            let (a_rs, a_cs) = if a_trans { (1, m) } else { (k, 1) };
            let (b_rs, b_cs) = if b_trans { (1, k) } else { (n, 1) };
            let a_u16: Vec<u16> = (0..m * k).map(|_| f32_to_bf16_bits(rng.unit())).collect();
            let b_u16: Vec<u16> = (0..k * n).map(|_| f32_to_bf16_bits(rng.unit())).collect();
            let (c0, c_rs) = output(&mut rng, m, n, 2);

            for accumulate in [false, true] {
                for bk in Bf16Backend::ALL.into_iter().filter(|b| b.is_available()) {
                    let mut got = c0.clone();
                    bf16_gemm_tile_with(
                        bk, m, n, k, &a_u16, a_rs, a_cs, &b_u16, b_rs, b_cs, &mut got, c_rs,
                        accumulate,
                    )
                    .unwrap();

                    for i in 0..m {
                        for j in 0..n {
                            let mut acc = if accumulate {
                                f64::from(c0[i * c_rs + j])
                            } else {
                                0.0
                            };
                            let mut mag = if accumulate { acc.abs() } else { 0.0 };
                            for p in 0..k {
                                let av = f64::from(bf16_to_f32(a_u16[i * a_rs + p * a_cs]));
                                let bv = f64::from(bf16_to_f32(b_u16[p * b_rs + j * b_cs]));
                                acc += av * bv;
                                mag += (av * bv).abs();
                            }
                            let g = f64::from(got[i * c_rs + j]);
                            let tol = 2.0 * (k as f64 + 1.0) * f64::from(f32::EPSILON) * mag + 1e-6;
                            assert!(
                                (g - acc).abs() <= tol,
                                "{} {m}x{n}x{k} trans=({a_trans},{b_trans}) acc={accumulate} [{i},{j}]: got={g} ref={acc} tol={tol}",
                                bk.name()
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn bf16_gram_is_symmetric_and_matches_gemm() {
    let mut rng = Rng::new(102);
    for &(n, k) in &[(1, 1), (7, 13), (64, 33), (97, 65)] {
        for transposed in [false, true] {
            let (a_rs, a_cs) = if transposed { (1, n) } else { (k, 1) };
            let a_u16: Vec<u16> = (0..n * k).map(|_| f32_to_bf16_bits(rng.unit())).collect();
            let c_rs = n + 3;
            let mut gram = vec![f32::NAN; n * c_rs];
            bf16_gram(n, k, &a_u16, a_rs, a_cs, &mut gram, c_rs).unwrap();

            let mut ref_gemm = vec![0.0f32; n * c_rs];
            bf16_gemm_tile(
                n,
                n,
                k,
                &a_u16,
                a_rs,
                a_cs,
                &a_u16,
                a_cs,
                a_rs,
                &mut ref_gemm,
                c_rs,
                false,
            )
            .unwrap();

            for i in 0..n {
                for j in 0..n {
                    let g = gram[i * c_rs + j];
                    assert!(g.is_finite(), "gram[{i},{j}] not finite");
                    assert_eq!(
                        g.to_bits(),
                        gram[j * c_rs + i].to_bits(),
                        "gram not symmetric at ({i},{j})"
                    );
                    let r = ref_gemm[i * c_rs + j];
                    assert!(
                        (g - r).abs() <= 1e-4 * (g.abs().max(r.abs()) + 1.0),
                        "gram vs gemm at ({i},{j}): {g} vs {r}"
                    );
                }
            }
        }
    }
}

#[test]
fn bf16_scratch_zero_when_empty_and_nonzero_otherwise() {
    assert_eq!(bf16_gemm_tile_scratch(0, 8, 8), 0);
    assert_eq!(bf16_gemm_tile_scratch(8, 0, 8), 0);
    assert_eq!(bf16_gemm_tile_scratch(8, 8, 0), 0);
    assert!(bf16_gemm_tile_scratch(32, 64, 128) > 0);
}
