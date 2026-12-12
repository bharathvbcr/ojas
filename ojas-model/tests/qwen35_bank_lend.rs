//! `AdapterBank::scan` reads every stored gradient in one `ojas_core::lend`
//! (the lend-host design plan (kept outside this repository), P3). Its
//! summaries must be bit for bit those of reading each gradient on its own:
//! the reference here sums the values the test stored, in entry order and
//! row-major order, in f64, as the scan does after a download.
//!
//! Adversarial gradients: NaN payloads of both signs (the largest magnitude
//! carries the payload), infinities, -0.0, the smallest subnormal, the
//! largest finite, the 1e30 refusal limit and the next f32 above it, a
//! one-element entry, an entry over 1 MiB, and zero markers between stored
//! entries, which carry the running sum through unchanged. On CPU and, on a
//! Mac with a GPU, Metal.

mod common;

use ojas_core::{Backend, Budget, Numerics, Tensor};
use ojas_cpu::CpuBackend;
use ojas_model::qwen35::bank::{AdapterBank, BankEntry, BankError, BankMode, GradScan};

/// One entry of the test bank: stored values, or a zero marker.
enum Grad {
    Values(Vec<f32>),
    Zero,
}

fn adversarial(n: usize, shift: usize) -> Vec<f32> {
    let special = [
        1.5f32,
        -0.0,
        f32::from_bits(1),
        f32::MAX,
        1e30,
        f32::from_bits(1e30f32.to_bits() + 1),
        -3.25,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_0001),
        f32::from_bits(0xffc0_1234),
    ];
    (0..n)
        .map(|i| special[(i + shift) % special.len()])
        .collect()
}

/// Finite values only, so a running sum is defined to the last bit.
fn finite(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed);
            (x >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        })
        .collect()
}

/// The reference: each stored gradient's summary, from the values stored, in
/// entry order. A marker reads as zeros.
fn reference(grads: &[Grad], norm: bool) -> Vec<(Option<u64>, u32, bool)> {
    let mut running = norm.then_some(0.0f64);
    grads
        .iter()
        .map(|g| {
            let values: &[f32] = match g {
                Grad::Values(v) => v,
                Grad::Zero => &[],
            };
            let mut max_bits = 0u32;
            for &x in values {
                if let Some(acc) = running.as_mut() {
                    let w = f64::from(x);
                    *acc += w * w;
                }
                max_bits = max_bits.max(x.to_bits() & 0x7fff_ffff);
            }
            (running.map(f64::to_bits), max_bits, max_bits >= 0x7f80_0000)
        })
        .collect()
}

fn summary(scans: &[GradScan]) -> Vec<(Option<u64>, u32, bool)> {
    scans
        .iter()
        .map(|s| {
            (
                s.running_sq.map(f64::to_bits),
                s.max_abs.to_bits(),
                s.non_finite,
            )
        })
        .collect()
}

fn bank_of<B: Backend + ?Sized>(backend: &B, grads: &[Grad]) -> AdapterBank {
    let entries = grads
        .iter()
        .enumerate()
        .map(|(i, g)| BankEntry {
            name: format!("e{i}"),
            shape: vec![match g {
                Grad::Values(v) => v.len(),
                Grad::Zero => 4,
            }],
        })
        .collect();
    let mut bank = AdapterBank::new(entries).unwrap();
    for (i, g) in grads.iter().enumerate() {
        match g {
            Grad::Values(v) => {
                let host = Tensor::from_f32(v, &[v.len()], &Budget::new(1 << 30)).unwrap();
                let placed = backend.upload(&host).unwrap();
                bank.accumulate(backend, i, BankMode::Overwrite, placed)
                    .unwrap();
            }
            Grad::Zero => bank.accumulate_zero(i, BankMode::Overwrite).unwrap(),
        }
    }
    bank
}

/// A finite bank (so the norm is defined) and a bank with every adversarial
/// value; both with markers between stored entries.
fn cases() -> Vec<Vec<Grad>> {
    vec![
        vec![
            Grad::Values(finite(1, 1)),
            Grad::Zero,
            Grad::Values(finite((1 << 20) / 4 + 13, 2)),
            Grad::Values(finite(333, 3)),
            Grad::Zero,
            Grad::Values(vec![-0.0, f32::from_bits(1), 1e30, -1e30]),
        ],
        vec![
            Grad::Zero,
            Grad::Values(adversarial(1, 0)),
            Grad::Values(adversarial(11, 3)),
            Grad::Zero,
            Grad::Values(adversarial(500, 7)),
        ],
    ]
}

fn scans_match_the_reference<B: Backend + ?Sized>(backend: &B) {
    for (case, grads) in cases().iter().enumerate() {
        for norm in [false, true] {
            let mut bank = bank_of(backend, grads);
            let got = summary(bank.scan(backend, norm).unwrap());
            assert_eq!(got, reference(grads, norm), "case {case}, norm {norm}");
        }
    }
}

fn cpu() -> CpuBackend {
    CpuBackend::new(Budget::new(1 << 30)).with_numerics(Numerics::Exact)
}

#[test]
fn on_cpu_the_scan_is_the_per_entry_reference_bit_for_bit() {
    scans_match_the_reference(&cpu());
}

#[test]
fn device_scan_defaults_off_and_opt_in_matches_host_fold_on_cpu() {
    let backend = cpu();
    for (case, grads) in cases().iter().enumerate() {
        for norm in [false, true] {
            let mut bank = bank_of(&backend, grads);
            assert!(!bank.device_scan());
            let host_got = summary(bank.scan(&backend, norm).unwrap());
            bank.set_device_scan(true);
            assert!(bank.device_scan());
            let dev_got = summary(bank.scan(&backend, norm).unwrap());
            assert_eq!(dev_got.len(), host_got.len(), "case {case}, norm {norm}");
            for (i, (d, h)) in dev_got.iter().zip(&host_got).enumerate() {
                assert_eq!(d.1, h.1, "case {case}, norm {norm}, entry {i} max_abs");
                assert_eq!(d.2, h.2, "case {case}, norm {norm}, entry {i} non_finite");
                if !h.2 {
                    match (d.0, h.0) {
                        (Some(ds), Some(hs)) => {
                            let (dv, hv) = (f64::from_bits(ds), f64::from_bits(hs));
                            if hv.is_finite() {
                                let tol = hv.abs() * 1e-12 + 1e-12;
                                assert!(
                                    (dv - hv).abs() <= tol,
                                    "case {case}, norm {norm}, entry {i} sq_norm {dv} vs {hv}"
                                );
                            } else {
                                assert_eq!(
                                    (dv.is_nan(), dv.is_infinite()),
                                    (hv.is_nan(), hv.is_infinite()),
                                    "case {case}, norm {norm}, entry {i} sq_norm {dv} vs {hv}"
                                );
                            }
                        }
                        (None, None) => {}
                        other => panic!("case {case}, norm {norm}, entry {i} mismatch {other:?}"),
                    }
                }
            }
        }
    }
}

#[test]
fn on_cpu_the_scan_lends_in_place_and_reads_back_nothing() {
    let backend = cpu();
    let grads = &cases()[0];
    let mut bank = bank_of(&backend, grads);
    let budget = backend.budget().clone();
    let (lends, readbacks) = (budget.host_lends(), budget.device_readbacks());
    bank.scan(&backend, true).unwrap();
    let stored = grads
        .iter()
        .filter(|g| matches!(g, Grad::Values(_)))
        .count();
    assert_eq!(budget.host_lends().0 - lends.0, stored as u64);
    assert_eq!(budget.device_readbacks(), readbacks);
}

#[test]
fn an_empty_slot_is_unfilled_after_the_stored_entries_are_read() {
    let backend = cpu();
    let entries = (0..4)
        .map(|i| BankEntry {
            name: format!("e{i}"),
            shape: vec![2],
        })
        .collect();
    let mut bank = AdapterBank::new(entries).unwrap();
    let g = |v: f32| Tensor::from_f32(&[v, v], &[2], backend.budget()).unwrap();
    bank.accumulate(&backend, 0, BankMode::Overwrite, g(1.0))
        .unwrap();
    bank.accumulate(&backend, 3, BankMode::Overwrite, g(2.0))
        .unwrap();
    match bank.scan(&backend, true) {
        Err(BankError::Unfilled { entry: 1, name }) => assert_eq!(name, "e1"),
        other => panic!("expected entry 1 unfilled, got {other:?}"),
    }
}

#[test]
fn sq_norm_scanned_matches_sq_norm_bit_for_bit_and_orders_unfilled_before_nonfinite() {
    let backend = cpu();
    // 1. Finite multi-entry bank (with zero markers): sq_norm_scanned == sq_norm bit for bit.
    let grads = &cases()[0];
    let mut bank = bank_of(&backend, grads);
    let direct = bank.sq_norm(&backend).unwrap();
    let scanned = bank.sq_norm_scanned(&backend).unwrap();
    assert_eq!(scanned.to_bits(), direct.to_bits());

    // 2. NonFinite on a filled entry before an empty slot: Unfilled is reported by scan()
    //    (because scan() reports Unfilled on empty slots before sq_norm_scanned checks non_finite).
    let entries = (0..3)
        .map(|i| BankEntry {
            name: format!("e{i}"),
            shape: vec![2],
        })
        .collect();
    let mut bank = AdapterBank::new(entries).unwrap();
    let nan_t = Tensor::from_f32(&[1.0, f32::NAN], &[2], backend.budget()).unwrap();
    let ok_t = Tensor::from_f32(&[1.0, 2.0], &[2], backend.budget()).unwrap();
    bank.accumulate(&backend, 0, BankMode::Overwrite, nan_t)
        .unwrap();
    // Entry 1 left empty; entry 2 filled.
    bank.accumulate(&backend, 2, BankMode::Overwrite, ok_t.clone())
        .unwrap();
    assert!(matches!(
        bank.sq_norm_scanned(&backend),
        Err(BankError::Unfilled { entry: 1, .. })
    ));

    // Once entry 1 is filled, sq_norm_scanned reports NonFinite on entry 0.
    bank.accumulate(&backend, 1, BankMode::Overwrite, ok_t)
        .unwrap();
    assert!(matches!(
        bank.sq_norm_scanned(&backend),
        Err(BankError::NonFinite { entry: 0, .. })
    ));
}

#[cfg(target_os = "macos")]
mod on_metal {
    use super::*;
    use ojas_core::{BackendCore, BackendFloat, OjasError};

    fn metal() -> Option<ojas_metal::MetalBackend> {
        crate::common::metal_or_skip(Budget::new(4 << 30))
    }

    #[test]
    fn the_scan_is_the_per_entry_reference_bit_for_bit() {
        let Some(m) = metal() else {
            return;
        };
        scans_match_the_reference(&m);
    }

    #[test]
    fn the_scan_is_one_lend_with_no_readback_and_markers_alone_lend_nothing() {
        let Some(m) = metal() else {
            return;
        };
        let grads = &cases()[0];
        let mut bank = bank_of(&m, grads);
        let budget = m.budget().clone();
        let (lends, readbacks, waits) = (
            budget.host_lends(),
            budget.device_readbacks(),
            m.wait_counts(),
        );
        bank.scan(&m, true).unwrap();
        let stored = grads
            .iter()
            .filter(|g| matches!(g, Grad::Values(_)))
            .count();
        assert_eq!(budget.host_lends().0 - lends.0, stored as u64);
        assert_eq!(budget.device_readbacks(), readbacks);
        let waited = m.wait_counts().since(&waits);
        assert!(waited.lend <= 1, "{waited:?}");
        assert_eq!((waited.read, waited.sync), (0, 0), "{waited:?}");

        let markers: Vec<Grad> = (0..3).map(|_| Grad::Zero).collect();
        let mut bank = bank_of(&m, &markers);
        let (lends, waits) = (budget.host_lends(), m.wait_counts());
        bank.scan(&m, true).unwrap();
        assert_eq!(budget.host_lends(), lends, "markers alone were lent");
        assert_eq!(m.wait_counts().since(&waits).total(), 0);
    }

    #[test]
    fn a_pending_fault_names_the_first_stored_entry() {
        let Some(m) = metal() else {
            return;
        };
        let grads = vec![
            Grad::Zero,
            Grad::Values(finite(8, 9)),
            Grad::Values(finite(8, 10)),
        ];
        let mut bank = bank_of(&m, &grads);
        let x = m
            .upload(&Tensor::from_f32(&[1.0, f32::NAN], &[2], &Budget::new(1 << 20)).unwrap())
            .unwrap();
        let _faulted = m.silu_forward(&x).unwrap();
        match bank.scan(&m, true) {
            Err(BankError::Core {
                entry: 1,
                name,
                source: OjasError::NonFinite { op },
            }) => assert_eq!((name.as_str(), op), ("e1", "silu_forward")),
            other => panic!("expected the fault on entry 1, got {other:?}"),
        }
        // Reported once: the scan now runs.
        assert_eq!(bank.scan(&m, true).unwrap().len(), 3);
    }
}
