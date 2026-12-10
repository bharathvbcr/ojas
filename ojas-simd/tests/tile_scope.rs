//! Correctness and safety tests for `with_sgemm_tiles` and `with_bf16_gemm_tiles`.

mod common;

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

use common::*;
use ojas_simd::{
    bf16_gemm_tile, sgemm_tile, with_bf16_gemm_tiles, with_sgemm_tiles, SgemmTileRunner, SimdError,
};

#[test]
fn scoped_tiles_match_sgemm_tile_bit_for_bit_across_threads() {
    let mut rng = Rng::new(77);
    let shapes = [
        (37, 41, 29, 12, 16),
        (96, 128, 64, 32, 32),
        (1, 65, 17, 1, 16),
        (65, 1, 17, 16, 1),
        (16, 16, 0, 8, 8),
    ];
    for &(m, n, k, tm, tn) in &shapes {
        let a = operand(&mut rng, m, k, Kind::RowMajor);
        let b = operand(&mut rng, k, n, Kind::ColMajor);
        let (c0, c_rs) = output(&mut rng, m, n, 3);
        for accumulate in [false, true] {
            let mut want = c0.clone();
            sgemm_tile(
                m, n, k, &a.buf, a.rs, a.cs, &b.buf, b.rs, b.cs, &mut want, c_rs, accumulate,
            )
            .unwrap();

            let mut got = c0.clone();
            let ran = with_sgemm_tiles(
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
                |runner| {
                    let count = runner.tile_count();
                    let next = Arc::new(AtomicUsize::new(0));
                    let handles: Vec<_> = (0..4)
                        .map(|_| {
                            let r = runner.clone();
                            let next = Arc::clone(&next);
                            std::thread::spawn(move || {
                                let mut done = 0usize;
                                loop {
                                    let t = next.fetch_add(1, Ordering::Relaxed);
                                    if t >= count {
                                        break;
                                    }
                                    assert!(r.run_tile(t));
                                    done += 1;
                                }
                                done
                            })
                        })
                        .collect();
                    let total: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
                    Ok::<_, ()>(total)
                },
            )
            .unwrap()
            .unwrap();
            assert_eq!(ran, m.div_ceil(tm) * n.div_ceil(tn));
            assert_bits_eq(&got, &want, &format!("scoped {m}x{n}x{k} acc={accumulate}"));
        }
    }
}

#[test]
fn duplicate_and_out_of_range_and_late_tiles_are_safe_noops() {
    let a = vec![1.0f32; 16 * 8];
    let b = vec![2.0f32; 8 * 16];
    let mut c = vec![0.0f32; 16 * 16];
    let mut escaped: Option<SgemmTileRunner> = None;

    with_sgemm_tiles(
        16,
        16,
        8,
        &a,
        8,
        1,
        &b,
        16,
        1,
        &mut c,
        16,
        false,
        8,
        8,
        |r| {
            assert_eq!(r.tile_count(), 4);
            assert!(r.run_tile(0));
            assert!(!r.run_tile(0), "duplicate tile must not run twice");
            assert!(!r.run_tile(4), "out-of-range tile must return false");
            escaped = Some(r);
            Ok::<_, ()>(())
        },
    )
    .unwrap()
    .unwrap();

    // Even after `c` is dropped, a late `run_tile` on the escaped runner must
    // be a safe no-op returning `false`.
    drop((a, b, c));
    let runner = escaped.unwrap();
    assert!(!runner.run_tile(1));
    assert!(!runner.run_tile(2));
}

#[test]
fn unwind_waits_for_active_worker_before_returning() {
    let a = vec![1.0f32; 64 * 64];
    let b = vec![1.0f32; 64 * 64];
    let mut c = vec![0.0f32; 64 * 64];
    let barrier = Arc::new(Barrier::new(2));
    let mut worker_handle = None;

    let res = catch_unwind(AssertUnwindSafe(|| {
        let _ = with_sgemm_tiles(
            64,
            64,
            64,
            &a,
            64,
            1,
            &b,
            64,
            1,
            &mut c,
            64,
            false,
            32,
            32,
            |runner| {
                let b2 = Arc::clone(&barrier);
                let r2 = runner.clone();
                worker_handle = Some(std::thread::spawn(move || {
                    b2.wait();
                    // Runs either concurrently during unwind wait or after close.
                    r2.run_tile(0);
                    r2.run_tile(1);
                }));
                barrier.wait();
                panic!("simulated body panic");
                #[allow(unreachable_code)]
                Ok::<(), ()>(())
            },
        );
    }));
    assert!(res.is_err());
    // Dropping `a`, `b`, `c` immediately after unwind is safe because the
    // scope guard closed and waited for any active tile before unwinding.
    drop((a, b, c));
    worker_handle.unwrap().join().unwrap();
}

#[test]
fn invalid_tile_size_refused_without_touching_c() {
    let a = vec![1.0f32; 4];
    let b = vec![1.0f32; 4];
    let mut c = vec![9.0f32; 4];
    let err = with_sgemm_tiles(2, 2, 2, &a, 2, 1, &b, 2, 1, &mut c, 2, false, 0, 2, |_| {
        Ok::<(), ()>(())
    })
    .unwrap_err();
    assert_eq!(err, SimdError::InvalidTileSize { rows: 0, cols: 2 });
    assert_eq!(c, vec![9.0; 4]);
}

#[test]
fn bf16_scoped_tiles_match_bf16_gemm_tile() {
    let mut rng = Rng::new(88);
    let (m, n, k) = (25, 31, 19);
    let a: Vec<u16> = (0..m * k)
        .map(|_| (rng.unit().to_bits() >> 16) as u16)
        .collect();
    let b: Vec<u16> = (0..k * n)
        .map(|_| (rng.unit().to_bits() >> 16) as u16)
        .collect();
    let mut want = vec![0.0f32; m * n];
    bf16_gemm_tile(m, n, k, &a, k, 1, &b, n, 1, &mut want, n, false).unwrap();

    let mut got = vec![f32::NAN; m * n];
    with_bf16_gemm_tiles(
        m,
        n,
        k,
        &a,
        k,
        1,
        &b,
        n,
        1,
        &mut got,
        n,
        false,
        12,
        16,
        |r| {
            for t in 0..r.tile_count() {
                assert!(r.run_tile(t));
            }
            Ok::<_, ()>(())
        },
    )
    .unwrap()
    .unwrap();
    assert_bits_eq(&got, &want, "bf16 scoped tiles");
}
