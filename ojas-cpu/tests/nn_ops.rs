//! CPU reference tests for the elementwise math ops (`sub`, `div`, `pow`,
//! `sqrt`, `exp`, `log`, seeded `dropout`) and regression losses (`mse_loss`,
//! `l1_loss`, `huber_loss`).
//!
//! Verifies:
//! 1. Bit-identical results across thread counts (1, 2, 4) under `Numerics::Exact`.
//! 2. Non-finite and domain refusals (`OjasError::NonFinite` / `OjasError::OutOfRange`).
//! 3. Budget accounting and `OjasError::CapacityExceeded` on overflow.

use ojas_core::{BackendFloat, BackendModule, Budget, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;

fn cpu(threads: usize) -> CpuBackend {
    CpuBackend::with_threads(Budget::new(64 << 20), threads)
        .unwrap()
        .with_numerics(Numerics::Exact)
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

#[test]
fn all_new_ops_are_bit_identical_across_thread_counts_under_exact() {
    let b = Budget::new(64 << 20);
    // Size > CHUNK (16384) so multi-thread chunking actually splits across workers.
    let n = 40_000usize;
    let a = Tensor::randn_seeded(&[n], 101, 1, &b).unwrap();
    let c = Tensor::randn_seeded(&[n], 101, 2, &b).unwrap();
    // Positive values in [0.5, 2.5) for div, pow, sqrt, log.
    let pos_raw: Vec<f32> = Tensor::rand_seeded(&[n], 101, 3, &b)
        .unwrap()
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(|v| 0.5 + 2.0 * v)
        .collect();
    let pos = Tensor::from_f32(&pos_raw, &[n], &b).unwrap();
    let g = Tensor::randn_seeded(&[n], 101, 4, &b).unwrap();

    let run_all = |threads: usize| -> Vec<Vec<u32>> {
        let be = cpu(threads);
        let mut out = Vec::new();

        out.push(bits(&be.sub_forward(&a, &c).unwrap()));
        let (ga, gb) = be.sub_backward(&a, &c, &g).unwrap();
        out.push(bits(&ga));
        out.push(bits(&gb));

        out.push(bits(&be.div_forward(&a, &pos).unwrap()));
        let (ga, gb) = be.div_backward(&a, &pos, &g).unwrap();
        out.push(bits(&ga));
        out.push(bits(&gb));

        out.push(bits(&be.pow_forward(&pos, 2.5).unwrap()));
        out.push(bits(&be.pow_backward(&pos, &g, 2.5).unwrap()));

        let sq = be.sqrt_forward(&pos).unwrap();
        out.push(bits(&sq));
        out.push(bits(&be.sqrt_backward(&sq, &g).unwrap()));

        let ex = be.exp_forward(&a).unwrap();
        out.push(bits(&ex));
        out.push(bits(&be.exp_backward(&ex, &g).unwrap()));

        out.push(bits(&be.log_forward(&pos).unwrap()));
        out.push(bits(&be.log_backward(&pos, &g).unwrap()));

        let (dout, mask) = be.dropout_forward(&a, 0.3, 42, 99).unwrap();
        out.push(bits(&dout));
        out.push(bits(&mask));
        out.push(bits(&be.dropout_backward(&mask, &g).unwrap()));

        out.push(bits(&be.mse_loss_forward(&a, &c).unwrap()));
        out.push(bits(&be.mse_loss_backward(&a, &c).unwrap()));

        out.push(bits(&be.l1_loss_forward(&a, &c).unwrap()));
        out.push(bits(&be.l1_loss_backward(&a, &c).unwrap()));

        out.push(bits(&be.huber_loss_forward(&a, &c, 0.75).unwrap()));
        out.push(bits(&be.huber_loss_backward(&a, &c, 0.75).unwrap()));

        out
    };

    let t1 = run_all(1);
    let t2 = run_all(2);
    let t4 = run_all(4);
    assert_eq!(t1, t2, "1 vs 2 threads differed under Numerics::Exact");
    assert_eq!(t1, t4, "1 vs 4 threads differed under Numerics::Exact");
}

#[test]
fn domain_and_nonfinite_refusals() {
    let b = Budget::new(1 << 20);
    let be = cpu(1);
    let x = Tensor::from_f32(&[1.0, 2.0], &[2], &b).unwrap();
    let zero = Tensor::from_f32(&[1.0, 0.0], &[2], &b).unwrap();
    let neg = Tensor::from_f32(&[1.0, -0.5], &[2], &b).unwrap();
    let nan = Tensor::from_f32(&[1.0, f32::NAN], &[2], &b).unwrap();
    let big = Tensor::from_f32(&[100.0, 1.0], &[2], &b).unwrap();

    assert!(matches!(
        be.div_forward(&x, &zero),
        Err(OjasError::NonFinite { op: "div_forward" })
    ));
    assert!(matches!(
        be.sqrt_forward(&neg),
        Err(OjasError::NonFinite { op: "sqrt_forward" })
    ));
    assert!(matches!(
        be.log_forward(&zero),
        Err(OjasError::NonFinite { op: "log_forward" })
    ));
    assert!(matches!(
        be.log_forward(&neg),
        Err(OjasError::NonFinite { op: "log_forward" })
    ));
    assert!(matches!(
        be.exp_forward(&big),
        Err(OjasError::NonFinite { op: "exp_forward" })
    ));
    assert!(matches!(
        be.pow_forward(&neg, 0.5),
        Err(OjasError::NonFinite { op: "pow_forward" })
    ));
    assert!(matches!(
        be.sub_forward(&x, &nan),
        Err(OjasError::NonFinite { op: "sub_forward" })
    ));
    assert!(matches!(
        be.dropout_forward(&x, 1.0, 0, 0),
        Err(OjasError::OutOfRange {
            op: "dropout_forward",
            ..
        })
    ));
    assert!(matches!(
        be.dropout_forward(&x, -0.1, 0, 0),
        Err(OjasError::OutOfRange {
            op: "dropout_forward",
            ..
        })
    ));
    assert!(matches!(
        be.huber_loss_forward(&x, &x, 0.0),
        Err(OjasError::OutOfRange {
            op: "huber_loss_forward",
            ..
        })
    ));
}

#[test]
fn dropout_and_ops_charge_budget_and_refuse_on_overflow() {
    let host_b = Budget::new(1 << 20);
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], &host_b).unwrap(); // 16 bytes
                                                                             // Tiny budget of 16 bytes: dropout needs 32 bytes (output + mask), must fail with CapacityExceeded.
    let tiny = Budget::new(16);
    let be = CpuBackend::new(tiny).with_numerics(Numerics::Exact);
    assert!(matches!(
        be.dropout_forward(&x, 0.5, 1, 2),
        Err(OjasError::CapacityExceeded { .. })
    ));
}
