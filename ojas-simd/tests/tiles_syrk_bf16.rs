//! Integration tests for scoped tile sets (`with_sgemm_tiles`, `with_ssyrk_tiles`),
//! symmetric `ssyrk_tile`, and BF16 GEMM/Gram kernels.

mod common;

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};

use common::*;
use ojas_simd::{
    bf16_gemm_tile, bf16_gemm_tile_scratch, bf16_gemm_tile_with, bf16_syrk_tile,
    bf16_syrk_tile_with, sgemm_tile, sgemm_tile_with, ssyrk_tile, ssyrk_tile_with,
    with_bf16_gemm_tiles, with_bf16_gemm_tiles_with, with_bf16_syrk_tiles,
    with_bf16_syrk_tiles_with, with_sgemm_tiles, with_sgemm_tiles_with, with_ssyrk_tiles, Backend,
    Bf16Backend, SimdError,
};

fn round_bf16(v: f32) -> f32 {
    let bits = v.to_bits();
    if v.is_nan() {
        return f32::from_bits((((bits >> 16) as u16) | 0x0040) as u32 * 65536);
    }
    let round = 0x7FFF + ((bits >> 16) & 1);
    let b16 = ((bits + round) >> 16) as u16;
    f32::from_bits(u32::from(b16) << 16)
}

#[test]
fn ssyrk_tile_matches_sgemm_bit_for_bit_and_is_symmetric() {
    let mut rng = Rng::new(101);
    for &(n, k, pad) in &[
        (0, 5, 0),
        (1, 7, 0),
        (5, 0, 2),
        (7, 13, 0),
        (19, 29, 3),
        (65, 131, 4),
        (129, 73, 0),
    ] {
        for kind in [Kind::RowMajor, Kind::ColMajor, Kind::PaddedRow(2)] {
            let a = operand(&mut rng, n, k, kind);
            let c_rs = n + pad;
            let len = if n == 0 { 0 } else { (n - 1) * c_rs + n };
            for bk in available_backends() {
                let mut ref_c = vec![SENTINEL; len];
                let mut got_c = vec![SENTINEL; len];
                // Fill valid slots with NaN to verify ssyrk never reads old C.
                for i in 0..n {
                    for j in 0..n {
                        ref_c[i * c_rs + j] = f32::NAN;
                        got_c[i * c_rs + j] = f32::NAN;
                    }
                }
                sgemm_tile_with(
                    bk, n, n, k, &a.buf, a.rs, a.cs, &a.buf, a.cs, a.rs, &mut ref_c, c_rs, false,
                )
                .unwrap();
                ssyrk_tile_with(bk, n, k, &a.buf, a.rs, a.cs, &mut got_c, c_rs).unwrap();
                assert_bits_eq(
                    &got_c,
                    &ref_c,
                    &format!("{bk:?} {n}x{k} {kind:?} pad={pad}"),
                );
                for i in 0..n {
                    for j in 0..n {
                        assert_eq!(
                            got_c[i * c_rs + j].to_bits(),
                            got_c[j * c_rs + i].to_bits(),
                            "symmetry {bk:?} {n}x{k} [{i},{j}]"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn with_sgemm_tiles_matches_sgemm_across_threads_and_layouts() {
    let mut rng = Rng::new(202);
    for &(m, n, k, tm, tn, pad) in &[
        (37, 53, 41, 12, 16, 0),
        (97, 83, 67, 24, 32, 5),
        (13, 17, 0, 6, 8, 2),
        (1, 64, 33, 1, 16, 0),
    ] {
        let a = operand(&mut rng, m, k, Kind::RowMajor);
        let b = operand(&mut rng, k, n, Kind::ColMajor);
        let (c0, c_rs) = output(&mut rng, m, n, pad);
        for accumulate in [false, true] {
            let mut want = c0.clone();
            sgemm_tile(
                m, n, k, &a.buf, a.rs, a.cs, &b.buf, b.rs, b.cs, &mut want, c_rs, accumulate,
            )
            .unwrap();
            for threads in [1usize, 2, 4, 8] {
                let mut got = c0.clone();
                let res = with_sgemm_tiles(
                    m,
                    n,
                    k,
                    &a.buf,
                    a.rs,
                    a.cs,
                    &b.buf,
                    b.rs,
                    b.cs,
                    &mut got,
                    c_rs,
                    accumulate,
                    tm,
                    tn,
                    |tiles| -> Result<(), SimdError> {
                        let next = Arc::new(AtomicUsize::new(0));
                        let total = tiles.count();
                        let mut handles = Vec::new();
                        for _ in 0..threads {
                            let tiles = tiles.clone();
                            let next = Arc::clone(&next);
                            handles.push(std::thread::spawn(move || -> Result<(), SimdError> {
                                loop {
                                    let idx = next.fetch_add(1, Ordering::Relaxed);
                                    if idx >= total {
                                        return Ok(());
                                    }
                                    assert!(tiles.run(idx)?);
                                }
                            }));
                        }
                        for h in handles {
                            h.join().unwrap()?;
                        }
                        // Double-claim and out-of-bounds return Ok(false).
                        assert!(!tiles.run(0)?);
                        assert!(!tiles.run(total)?);
                        Ok(())
                    },
                )
                .unwrap();
                res.unwrap();
                assert_bits_eq(
                    &got,
                    &want,
                    &format!("{m}x{n}x{k} tm={tm} tn={tn} acc={accumulate} t={threads}"),
                );
            }
        }
    }
}

#[test]
fn with_sgemm_tiles_fences_late_worker_and_unwind() {
    let a = vec![1.0f32; 16 * 16];
    let b = vec![2.0f32; 16 * 16];
    let mut c = vec![0.0f32; 16 * 16];
    let mut escaped = None;
    let res = with_sgemm_tiles(
        16,
        16,
        16,
        &a,
        16,
        1,
        &b,
        16,
        1,
        &mut c,
        16,
        false,
        8,
        8,
        |tiles| -> Result<(), ()> {
            escaped = Some(tiles.clone());
            // Run only tile 0 inside the scope.
            assert!(tiles.run(0).unwrap());
            Ok(())
        },
    )
    .unwrap();
    res.unwrap();
    // Late run after scope close is a safe no-op returning Ok(false).
    assert!(!escaped.unwrap().run(1).unwrap());

    // Unwind inside body still fences an in-flight worker before releasing c.
    let mut c2 = vec![0.0f32; 16 * 16];
    let (tx, rx) = mpsc::channel();
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let _ = with_sgemm_tiles(
            16,
            16,
            16,
            &a,
            16,
            1,
            &b,
            16,
            1,
            &mut c2,
            16,
            false,
            8,
            8,
            |tiles| -> Result<(), ()> {
                let worker = tiles.clone();
                let handle = std::thread::spawn(move || {
                    tx.send(()).unwrap();
                    let _ = worker.run(0);
                });
                rx.recv().unwrap();
                // Panic while worker may be running or about to run.
                let _ = handle;
                panic!("body unwind");
            },
        );
    }));
    assert!(outcome.is_err());
    // If ScopeGuard failed to fence, c2 could still be written concurrently here.
    assert!(c2.iter().all(|v| v.is_finite()));
}

#[test]
fn with_sgemm_tiles_rejects_zero_tile_size_and_unavailable_backend() {
    let a = [1.0f32; 4];
    let b = [1.0f32; 4];
    let mut c = [0.0f32; 4];
    let err = with_sgemm_tiles(2, 2, 2, &a, 2, 1, &b, 2, 1, &mut c, 2, false, 0, 2, |_| {
        Ok::<(), ()>(())
    })
    .unwrap_err();
    assert_eq!(err, SimdError::ZeroTileSize);

    for bk in Backend::ALL.into_iter().filter(|b| !b.is_available()) {
        let err = with_sgemm_tiles_with(
            bk,
            2,
            2,
            2,
            &a,
            2,
            1,
            &b,
            2,
            1,
            &mut c,
            2,
            false,
            2,
            2,
            |_| Ok::<(), ()>(()),
        )
        .unwrap_err();
        assert_eq!(err, SimdError::BackendUnavailable { backend: bk });
    }
}

#[test]
fn with_ssyrk_tiles_matches_ssyrk_across_threads_and_detects_incomplete() {
    let mut rng = Rng::new(303);
    let (n, k) = (97, 63);
    let a = operand(&mut rng, n, k, Kind::RowMajor);
    let mut want = vec![0.0f32; n * n];
    ssyrk_tile(n, k, &a.buf, a.rs, a.cs, &mut want, n).unwrap();

    for threads in [1usize, 2, 4, 8] {
        let mut got = vec![f32::NAN; n * n];
        let res = with_ssyrk_tiles(n, k, &a.buf, a.rs, a.cs, &mut got, n, 24, |tiles| {
            let next = Arc::new(AtomicUsize::new(0));
            let total = tiles.count();
            let mut handles = Vec::new();
            for _ in 0..threads {
                let tiles = tiles.clone();
                let next = Arc::clone(&next);
                handles.push(std::thread::spawn(move || -> Result<(), SimdError> {
                    loop {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        if idx >= total {
                            return Ok(());
                        }
                        assert!(tiles.run(idx)?);
                    }
                }));
            }
            for h in handles {
                h.join().unwrap()?;
            }
            Ok::<(), SimdError>(())
        })
        .unwrap();
        res.unwrap();
        assert_bits_eq(&got, &want, &format!("with_ssyrk_tiles t={threads}"));
    }

    // Skipping tiles returns SimdError::Incomplete.
    let mut partial = vec![0.0f32; n * n];
    let err = with_ssyrk_tiles(n, k, &a.buf, a.rs, a.cs, &mut partial, n, 24, |tiles| {
        assert!(tiles.run(0).unwrap());
        Ok::<(), ()>(())
    })
    .unwrap_err();
    assert!(
        matches!(err, SimdError::Incomplete { done: 1, .. }),
        "{err:?}"
    );
}

#[test]
fn bf16_gemm_and_syrk_match_f64_reference_and_are_thread_invariant() {
    let mut rng = Rng::new(404);
    for &(m, n, k) in &[(1, 1, 1), (7, 13, 9), (33, 47, 51), (64, 64, 129)] {
        let a = operand(&mut rng, m, k, Kind::RowMajor);
        let b = operand(&mut rng, k, n, Kind::ColMajor);
        let mut ref_c = vec![0.0f64; m * n];
        let mut mag_c = vec![0.0f64; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0f64;
                let mut mag = 0.0f64;
                for p in 0..k {
                    let av = f64::from(round_bf16(a.buf[i * a.rs + p * a.cs]));
                    let bv = f64::from(round_bf16(b.buf[p * b.rs + j * b.cs]));
                    s += av * bv;
                    mag += (av * bv).abs();
                }
                ref_c[i * n + j] = s;
                mag_c[i * n + j] = mag;
            }
        }
        for bk in Bf16Backend::ALL.into_iter().filter(|b| b.is_available()) {
            let mut got = vec![f32::NAN; m * n];
            bf16_gemm_tile_with(
                bk, m, n, k, &a.buf, a.rs, a.cs, &b.buf, b.rs, b.cs, &mut got, n, false,
            )
            .unwrap();
            for idx in 0..m * n {
                let tol = (k as f64 + 1.0) * f64::from(f32::EPSILON) * mag_c[idx] + 1e-6;
                assert!(
                    (f64::from(got[idx]) - ref_c[idx]).abs() <= tol,
                    "{bk:?} {m}x{n}x{k} idx={idx}: got {} vs ref {}",
                    got[idx],
                    ref_c[idx]
                );
            }
        }

        // Thread-count bit-identity via with_bf16_gemm_tiles.
        let mut baseline = vec![0.0f32; m * n];
        bf16_gemm_tile(
            m,
            n,
            k,
            &a.buf,
            a.rs,
            a.cs,
            &b.buf,
            b.rs,
            b.cs,
            &mut baseline,
            n,
            false,
        )
        .unwrap();
        for threads in [1usize, 2, 4] {
            let mut got = vec![f32::NAN; m * n];
            with_bf16_gemm_tiles(
                m,
                n,
                k,
                &a.buf,
                a.rs,
                a.cs,
                &b.buf,
                b.rs,
                b.cs,
                &mut got,
                n,
                false,
                16,
                16,
                |tiles| {
                    let next = Arc::new(AtomicUsize::new(0));
                    let total = tiles.count();
                    let mut handles = Vec::new();
                    for _ in 0..threads {
                        let tiles = tiles.clone();
                        let next = Arc::clone(&next);
                        handles.push(std::thread::spawn(move || -> Result<(), SimdError> {
                            loop {
                                let idx = next.fetch_add(1, Ordering::Relaxed);
                                if idx >= total {
                                    return Ok(());
                                }
                                assert!(tiles.run(idx)?);
                            }
                        }));
                    }
                    for h in handles {
                        h.join().unwrap()?;
                    }
                    Ok::<(), SimdError>(())
                },
            )
            .unwrap()
            .unwrap();
            assert_bits_eq(
                &got,
                &baseline,
                &format!("bf16 gemm {m}x{n}x{k} t={threads}"),
            );
        }
    }

    // BF16 SYRK symmetry & thread-count bit-identity.
    let (n, k) = (65, 53);
    let a = operand(&mut rng, n, k, Kind::RowMajor);
    let mut syrk_ref = vec![f32::NAN; n * n];
    bf16_syrk_tile(n, k, &a.buf, a.rs, a.cs, &mut syrk_ref, n).unwrap();
    for i in 0..n {
        for j in 0..n {
            assert_eq!(
                syrk_ref[i * n + j].to_bits(),
                syrk_ref[j * n + i].to_bits(),
                "bf16 syrk symmetry [{i},{j}]"
            );
        }
    }
    let mut gemm_ref = vec![0.0f32; n * n];
    bf16_gemm_tile(
        n,
        n,
        k,
        &a.buf,
        a.rs,
        a.cs,
        &a.buf,
        a.cs,
        a.rs,
        &mut gemm_ref,
        n,
        false,
    )
    .unwrap();
    for i in 0..n {
        for j in i..n {
            assert_eq!(
                syrk_ref[i * n + j].to_bits(),
                gemm_ref[i * n + j].to_bits(),
                "bf16 syrk upper triangle [{i},{j}]"
            );
        }
    }
    for threads in [1usize, 2, 4] {
        let mut got = vec![f32::NAN; n * n];
        with_bf16_syrk_tiles(n, k, &a.buf, a.rs, a.cs, &mut got, n, 16, |tiles| {
            let next = Arc::new(AtomicUsize::new(0));
            let total = tiles.count();
            let mut handles = Vec::new();
            for _ in 0..threads {
                let tiles = tiles.clone();
                let next = Arc::clone(&next);
                handles.push(std::thread::spawn(move || -> Result<(), SimdError> {
                    loop {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        if idx >= total {
                            return Ok(());
                        }
                        assert!(tiles.run(idx)?);
                    }
                }));
            }
            for h in handles {
                h.join().unwrap()?;
            }
            Ok::<(), SimdError>(())
        })
        .unwrap()
        .unwrap();
        assert_bits_eq(&got, &syrk_ref, &format!("bf16 syrk t={threads}"));
    }

    // Unavailable BF16 backends report Bf16BackendUnavailable.
    for bk in Bf16Backend::ALL.into_iter().filter(|b| !b.is_available()) {
        let mut c = [0.0f32; 1];
        assert_eq!(
            bf16_gemm_tile_with(bk, 1, 1, 1, &[1.0], 1, 1, &[1.0], 1, 1, &mut c, 1, false),
            Err(SimdError::Bf16BackendUnavailable { backend: bk })
        );
        assert_eq!(
            bf16_syrk_tile_with(bk, 1, 1, &[1.0], 1, 1, &mut c, 1),
            Err(SimdError::Bf16BackendUnavailable { backend: bk })
        );
    }

    assert_eq!(bf16_gemm_tile_scratch(0, 8, 8), 0);
    assert!(bf16_gemm_tile_scratch(32, 32, 32) > 0);
}

#[test]
fn with_bf16_gemm_tiles_fences_late_worker_and_unwind() {
    let a = vec![1.0f32; 16 * 16];
    let b = vec![2.0f32; 16 * 16];
    let mut c = vec![0.0f32; 16 * 16];
    let mut escaped = None;
    let res = with_bf16_gemm_tiles(
        16,
        16,
        16,
        &a,
        16,
        1,
        &b,
        16,
        1,
        &mut c,
        16,
        false,
        8,
        8,
        |tiles| -> Result<(), ()> {
            escaped = Some(tiles.clone());
            assert!(tiles.run(0).unwrap());
            // Double-claim and out-of-bounds return Ok(false).
            assert!(!tiles.run(0).unwrap());
            assert!(!tiles.run(tiles.count()).unwrap());
            Ok(())
        },
    )
    .unwrap();
    res.unwrap();
    // Late run after scope close is a safe no-op returning Ok(false).
    assert!(!escaped.unwrap().run(1).unwrap());

    // Unwind inside body still fences an in-flight worker before releasing c2.
    let mut c2 = vec![0.0f32; 16 * 16];
    let (tx, rx) = mpsc::channel();
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let _ = with_bf16_gemm_tiles(
            16,
            16,
            16,
            &a,
            16,
            1,
            &b,
            16,
            1,
            &mut c2,
            16,
            false,
            8,
            8,
            |tiles| -> Result<(), ()> {
                let worker = tiles.clone();
                let handle = std::thread::spawn(move || {
                    tx.send(()).unwrap();
                    let _ = worker.run(0);
                });
                rx.recv().unwrap();
                let _ = handle;
                panic!("bf16 gemm body unwind");
            },
        );
    }));
    assert!(outcome.is_err());
    assert!(c2.iter().all(|v| v.is_finite()));
}

#[test]
fn with_bf16_syrk_tiles_fences_late_worker_and_unwind() {
    let a = vec![1.0f32; 16 * 16];
    let mut c = vec![0.0f32; 16 * 16];
    let mut escaped = None;
    let res = with_bf16_syrk_tiles(
        16,
        16,
        &a,
        16,
        1,
        &mut c,
        16,
        8,
        |tiles| -> Result<(), &'static str> {
            escaped = Some(tiles.clone());
            assert!(tiles.run(0).unwrap());
            assert!(!tiles.run(0).unwrap());
            assert!(!tiles.run(tiles.count()).unwrap());
            Err("abort early")
        },
    )
    .unwrap();
    assert_eq!(res, Err("abort early"));
    // Late run after scope close is a safe no-op returning Ok(false).
    assert!(!escaped.unwrap().run(1).unwrap());

    // Unwind inside body still fences an in-flight worker before releasing c2.
    let mut c2 = vec![0.0f32; 16 * 16];
    let (tx, rx) = mpsc::channel();
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let _ = with_bf16_syrk_tiles(
            16,
            16,
            &a,
            16,
            1,
            &mut c2,
            16,
            8,
            |tiles| -> Result<(), ()> {
                let worker = tiles.clone();
                let handle = std::thread::spawn(move || {
                    tx.send(()).unwrap();
                    let _ = worker.run(0);
                });
                rx.recv().unwrap();
                let _ = handle;
                panic!("bf16 syrk body unwind");
            },
        );
    }));
    assert!(outcome.is_err());
    assert!(c2.iter().all(|v| v.is_finite()));
}

#[test]
fn with_bf16_tiles_rejects_zero_tile_size_and_unavailable_backend() {
    let a = [1.0f32; 4];
    let b = [1.0f32; 4];
    let mut c = [0.0f32; 4];

    assert_eq!(
        with_bf16_gemm_tiles(2, 2, 2, &a, 2, 1, &b, 2, 1, &mut c, 2, false, 0, 2, |_| {
            Ok::<(), ()>(())
        })
        .unwrap_err(),
        SimdError::ZeroTileSize
    );
    assert_eq!(
        with_bf16_gemm_tiles(2, 2, 2, &a, 2, 1, &b, 2, 1, &mut c, 2, false, 2, 0, |_| {
            Ok::<(), ()>(())
        })
        .unwrap_err(),
        SimdError::ZeroTileSize
    );
    assert_eq!(
        with_bf16_syrk_tiles(2, 2, &a, 2, 1, &mut c, 2, 0, |_| Ok::<(), ()>(())).unwrap_err(),
        SimdError::ZeroTileSize
    );

    for bk in Bf16Backend::ALL.into_iter().filter(|b| !b.is_available()) {
        // ZeroTileSize is checked before Bf16BackendUnavailable.
        assert_eq!(
            with_bf16_gemm_tiles_with(
                bk,
                2,
                2,
                2,
                &a,
                2,
                1,
                &b,
                2,
                1,
                &mut c,
                2,
                false,
                0,
                2,
                |_| Ok::<(), ()>(()),
            )
            .unwrap_err(),
            SimdError::ZeroTileSize
        );
        assert_eq!(
            with_bf16_syrk_tiles_with(bk, 2, 2, &a, 2, 1, &mut c, 2, 0, |_| Ok::<(), ()>(()))
                .unwrap_err(),
            SimdError::ZeroTileSize
        );

        assert_eq!(
            with_bf16_gemm_tiles_with(
                bk,
                2,
                2,
                2,
                &a,
                2,
                1,
                &b,
                2,
                1,
                &mut c,
                2,
                false,
                2,
                2,
                |_| Ok::<(), ()>(()),
            )
            .unwrap_err(),
            SimdError::Bf16BackendUnavailable { backend: bk }
        );
        assert_eq!(
            with_bf16_syrk_tiles_with(bk, 2, 2, &a, 2, 1, &mut c, 2, 2, |_| Ok::<(), ()>(()))
                .unwrap_err(),
            SimdError::Bf16BackendUnavailable { backend: bk }
        );
    }
}

#[test]
fn with_bf16_syrk_tiles_detects_incomplete_and_handles_k_zero() {
    let mut rng = Rng::new(505);
    let (n, k) = (65, 53);
    let a = operand(&mut rng, n, k, Kind::RowMajor);

    // Skipping tiles returns SimdError::Incomplete for both default and explicit backends.
    let mut partial = vec![0.0f32; n * n];
    let err = with_bf16_syrk_tiles(n, k, &a.buf, a.rs, a.cs, &mut partial, n, 16, |tiles| {
        assert!(tiles.run(0).unwrap());
        Ok::<(), ()>(())
    })
    .unwrap_err();
    assert!(
        matches!(err, SimdError::Incomplete { done: 1, .. }),
        "{err:?}"
    );

    let err = with_bf16_syrk_tiles_with(
        Bf16Backend::Portable,
        n,
        k,
        &a.buf,
        a.rs,
        a.cs,
        &mut partial,
        n,
        16,
        |tiles| {
            assert!(tiles.run(0).unwrap());
            Ok::<(), ()>(())
        },
    )
    .unwrap_err();
    assert!(
        matches!(err, SimdError::Incomplete { done: 1, .. }),
        "{err:?}"
    );

    // k == 0 with empty A/B slices never triggers out-of-bounds pointer arithmetic.
    let mut c_gemm = vec![f32::NAN; 13 * 17];
    with_bf16_gemm_tiles_with(
        Bf16Backend::Portable,
        13,
        17,
        0,
        &[],
        0,
        1,
        &[],
        17,
        1,
        &mut c_gemm,
        17,
        false,
        6,
        8,
        |tiles| -> Result<(), SimdError> {
            for idx in 0..tiles.count() {
                assert!(tiles.run(idx)?);
            }
            Ok(())
        },
    )
    .unwrap()
    .unwrap();
    assert!(c_gemm.iter().all(|&v| v.to_bits() == 0.0f32.to_bits()));

    let mut c_syrk = vec![f32::NAN; 13 * 13];
    with_bf16_syrk_tiles_with(
        Bf16Backend::Portable,
        13,
        0,
        &[],
        0,
        1,
        &mut c_syrk,
        13,
        6,
        |tiles| -> Result<(), SimdError> {
            for idx in 0..tiles.count() {
                assert!(tiles.run(idx)?);
            }
            Ok(())
        },
    )
    .unwrap()
    .unwrap();
    for i in 0..13 {
        for j in i..13 {
            assert_eq!(c_syrk[i * 13 + j].to_bits(), 0.0f32.to_bits());
        }
    }
}
