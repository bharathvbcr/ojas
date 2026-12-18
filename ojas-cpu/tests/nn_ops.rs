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

#[test]
fn new_broadcast_unary_reduce_matmul_and_losses_are_bit_identical_across_threads() {
    let b = Budget::new(64 << 20);
    // Large enough to split across threads (> CHUNK = 16384).
    let rows = 512usize;
    let cols = 64usize;
    let a = Tensor::randn_seeded(&[rows, cols], 201, 1, &b).unwrap();
    let bv = Tensor::randn_seeded(&[1, cols], 201, 2, &b).unwrap();
    let pos_b_raw: Vec<f32> = Tensor::rand_seeded(&[1, cols], 201, 3, &b)
        .unwrap()
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(|v| 0.5 + 2.0 * v)
        .collect();
    let pos_b = Tensor::from_f32(&pos_b_raw, &[1, cols], &b).unwrap();
    let gy = Tensor::randn_seeded(&[rows, cols], 201, 4, &b).unwrap();
    let gy_red = Tensor::randn_seeded(&[rows], 201, 5, &b).unwrap();

    let prob_p_raw: Vec<f32> = Tensor::rand_seeded(&[rows, cols], 201, 6, &b)
        .unwrap()
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(|v| 0.05 + 0.9 * v)
        .collect();
    let prob_p = Tensor::from_f32(&prob_p_raw, &[rows, cols], &b).unwrap();
    let prob_t_raw: Vec<f32> = Tensor::rand_seeded(&[rows, cols], 201, 7, &b)
        .unwrap()
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(|v| 0.05 + 0.9 * v)
        .collect();
    let prob_t = Tensor::from_f32(&prob_t_raw, &[rows, cols], &b).unwrap();
    let targets_u32: Vec<u32> = (0..rows).map(|i| (i % cols) as u32).collect();
    let targets = Tensor::from_u32(&targets_u32, &[rows], &b).unwrap();

    // Batched broadcast matmul: [2, 3, 16, 12] @ [1, 3, 12, 8] -> [2, 3, 16, 8]
    let ma = Tensor::randn_seeded(&[2, 3, 16, 12], 202, 1, &b).unwrap();
    let mb = Tensor::randn_seeded(&[1, 3, 12, 8], 202, 2, &b).unwrap();
    let mg = Tensor::randn_seeded(&[2, 3, 16, 8], 202, 3, &b).unwrap();

    let run = |threads: usize| -> Vec<Vec<u32>> {
        let be = cpu(threads);
        let mut out = Vec::new();

        out.push(bits(&be.broadcast_sub_forward(&a, &bv).unwrap()));
        let (ga, gb) = be.broadcast_sub_backward(&a, &bv, &gy).unwrap();
        out.push(bits(&ga));
        out.push(bits(&gb));

        out.push(bits(&be.broadcast_div_forward(&a, &pos_b).unwrap()));
        let (ga, gb) = be.broadcast_div_backward(&a, &pos_b, &gy).unwrap();
        out.push(bits(&ga));
        out.push(bits(&gb));

        out.push(bits(&be.abs_forward(&a).unwrap()));
        out.push(bits(&be.abs_backward(&a, &gy).unwrap()));

        out.push(bits(&be.neg_forward(&a).unwrap()));
        out.push(bits(&be.neg_backward(&gy).unwrap()));

        out.push(bits(&be.clamp_forward(&a, -0.5, 0.75).unwrap()));
        out.push(bits(&be.clamp_backward(&a, &gy, -0.5, 0.75).unwrap()));

        out.push(bits(&be.reduce_max(&a, 1).unwrap()));
        out.push(bits(&be.reduce_max_backward(&a, &gy_red, 1).unwrap()));

        out.push(bits(&be.reduce_min(&a, 1).unwrap()));
        out.push(bits(&be.reduce_min_backward(&a, &gy_red, 1).unwrap()));

        let lsm = be.log_softmax_forward(&a).unwrap();
        out.push(bits(&lsm));
        out.push(bits(&be.log_softmax_backward(&lsm, &gy).unwrap()));

        out.push(bits(&be.matmul_forward(&ma, &mb).unwrap()));
        let (gma, gmb) = be.matmul_backward(&ma, &mb, &mg).unwrap();
        out.push(bits(&gma));
        out.push(bits(&gmb));

        out.push(bits(&be.bce_loss_forward(&prob_p, &prob_t).unwrap()));
        out.push(bits(&be.bce_loss_backward(&prob_p, &prob_t).unwrap()));

        out.push(bits(&be.bce_with_logits_forward(&a, &prob_t).unwrap()));
        out.push(bits(&be.bce_with_logits_backward(&a, &prob_t).unwrap()));

        out.push(bits(&be.kl_div_forward(&lsm, &prob_t).unwrap()));
        out.push(bits(&be.kl_div_backward(&lsm, &prob_t).unwrap()));

        out.push(bits(&be.nll_loss_forward(&lsm, &targets, Some(0)).unwrap()));
        out.push(bits(
            &be.nll_loss_backward(&lsm, &targets, Some(0)).unwrap(),
        ));

        out
    };

    let t1 = run(1);
    let t2 = run(2);
    let t4 = run(4);
    assert_eq!(t1, t2, "1 vs 2 threads differed under Numerics::Exact");
    assert_eq!(t1, t4, "1 vs 4 threads differed under Numerics::Exact");
}

#[test]
fn new_ops_numerical_identities_and_edge_cases() {
    let b = Budget::new(1 << 20);
    let be = cpu(1);

    // log_softmax + nll_loss matches cross_entropy_mean
    let logits = Tensor::from_f32(&[1.2, -0.4, 0.8, -1.0, 2.5, 0.3], &[2, 3], &b).unwrap();
    let targets = Tensor::from_u32(&[2, 1], &[2], &b).unwrap();
    let lsm = be.log_softmax_forward(&logits).unwrap();
    let nll = be.nll_loss_forward(&lsm, &targets, None).unwrap();
    let ce = be
        .cross_entropy_mean_forward(&logits, &targets, None)
        .unwrap();
    assert!((nll.item_f32().unwrap() - ce.item_f32().unwrap()).abs() < 1e-6);

    // bce_with_logits handles extreme logits without overflow
    let extreme = Tensor::from_f32(&[-80.0, 80.0, 0.0, 50.0], &[4], &b).unwrap();
    let t = Tensor::from_f32(&[0.0, 1.0, 0.5, 0.0], &[4], &b).unwrap();
    let bce_l = be.bce_with_logits_forward(&extreme, &t).unwrap();
    assert!(bce_l.item_f32().unwrap().is_finite());
    let bce_g = be.bce_with_logits_backward(&extreme, &t).unwrap();
    assert!(bce_g.to_f32_vec().unwrap().iter().all(|v| v.is_finite()));

    // reduce_max / reduce_min tie-breaking sends gradient to lowest index
    let tied = Tensor::from_f32(&[1.0, 3.0, 3.0, 2.0], &[1, 4], &b).unwrap();
    let go = Tensor::from_f32(&[7.0], &[1], &b).unwrap();
    let gmax = be
        .reduce_max_backward(&tied, &go, 1)
        .unwrap()
        .to_f32_vec()
        .unwrap();
    assert_eq!(gmax, vec![0.0, 7.0, 0.0, 0.0]);
    let tied_min = Tensor::from_f32(&[2.0, -1.0, -1.0, 3.0], &[1, 4], &b).unwrap();
    let gmin = be
        .reduce_min_backward(&tied_min, &go, 1)
        .unwrap()
        .to_f32_vec()
        .unwrap();
    assert_eq!(gmin, vec![0.0, 7.0, 0.0, 0.0]);

    // abs_backward at 0.0 produces 0.0; clamp_backward at boundary passes grad
    let x = Tensor::from_f32(&[-2.0, 0.0, 2.0], &[3], &b).unwrap();
    let g = Tensor::from_f32(&[5.0, 5.0, 5.0], &[3], &b).unwrap();
    assert_eq!(
        be.abs_backward(&x, &g).unwrap().to_f32_vec().unwrap(),
        vec![-5.0, 0.0, 5.0]
    );
    assert_eq!(
        be.clamp_backward(&x, &g, -1.0, 2.0)
            .unwrap()
            .to_f32_vec()
            .unwrap(),
        vec![0.0, 5.0, 5.0]
    );

    // kl_div handles q == 0 cleanly (0 * log(0) == 0)
    let lp = Tensor::from_f32(&[-1.0, -2.0], &[2], &b).unwrap();
    let q = Tensor::from_f32(&[0.0, 1.0], &[2], &b).unwrap();
    let kl = be.kl_div_forward(&lp, &q).unwrap().item_f32().unwrap();
    assert!((kl - 1.0).abs() < 1e-6); // (0 + 1*(0 - (-2))) / 2 = 1.0
    assert_eq!(
        be.kl_div_backward(&lp, &q).unwrap().to_f32_vec().unwrap(),
        vec![0.0, -0.5]
    );
}

#[test]
fn new_ops_domain_and_shape_refusals() {
    let b = Budget::new(1 << 20);
    let be = cpu(1);
    let x = Tensor::from_f32(&[0.5, 0.5], &[2], &b).unwrap();
    let bad_hi = Tensor::from_f32(&[0.5, 1.2], &[2], &b).unwrap();
    let bad_lo = Tensor::from_f32(&[-0.1, 0.5], &[2], &b).unwrap();
    let boundary = Tensor::from_f32(&[0.0, 0.5], &[2], &b).unwrap();
    let zero = Tensor::from_f32(&[0.0], &[1], &b).unwrap();

    assert!(matches!(
        be.broadcast_div_forward(&x, &zero),
        Err(OjasError::NonFinite {
            op: "broadcast_div_forward"
        })
    ));
    assert!(matches!(
        be.clamp_forward(&x, 2.0, 1.0),
        Err(OjasError::OutOfRange {
            op: "clamp_forward",
            ..
        })
    ));
    assert!(matches!(
        be.bce_loss_forward(&bad_hi, &x),
        Err(OjasError::OutOfRange {
            op: "bce_loss_forward",
            ..
        })
    ));
    assert!(matches!(
        be.bce_loss_forward(&bad_lo, &x),
        Err(OjasError::OutOfRange {
            op: "bce_loss_forward",
            ..
        })
    ));
    assert!(matches!(
        be.bce_loss_forward(&boundary, &x),
        Err(OjasError::NonFinite {
            op: "bce_loss_forward"
        })
    ));
    assert!(matches!(
        be.bce_loss_backward(&boundary, &x),
        Err(OjasError::NonFinite {
            op: "bce_loss_backward"
        })
    ));
    assert!(matches!(
        be.kl_div_forward(&x, &bad_lo),
        Err(OjasError::OutOfRange {
            op: "kl_div_forward",
            ..
        })
    ));
    assert!(matches!(
        be.kl_div_backward(&x, &bad_lo),
        Err(OjasError::OutOfRange {
            op: "kl_div_backward",
            ..
        })
    ));
    let lp2d = Tensor::from_f32(&[-1.0, -1.0], &[1, 2], &b).unwrap();
    let bad_target = Tensor::from_u32(&[2], &[1], &b).unwrap();
    assert!(matches!(
        be.nll_loss_forward(&lp2d, &bad_target, None),
        Err(OjasError::OutOfRange {
            op: "nll_loss_forward",
            ..
        })
    ));
    let ignored_all = Tensor::from_u32(&[0], &[1], &b).unwrap();
    assert!(matches!(
        be.nll_loss_forward(&lp2d, &ignored_all, Some(0)),
        Err(OjasError::NonFinite {
            op: "nll_loss_forward"
        })
    ));
    let m1 = Tensor::from_f32(&[1.0; 6], &[2, 3], &b).unwrap();
    let m2 = Tensor::from_f32(&[1.0; 8], &[2, 4], &b).unwrap();
    assert!(matches!(
        be.matmul_forward(&m1, &m2),
        Err(OjasError::Shape {
            op: "matmul_forward",
            ..
        })
    ));

    // Configurable BCE: all-masked Mean -> NonFinite, negative options -> OutOfRange
    let zeros_mask = Tensor::from_f32(&[0.0, 0.0], &[2], &b).unwrap();
    let neg_opt = Tensor::from_f32(&[-0.5, 1.0], &[2], &b).unwrap();
    assert!(matches!(
        be.bce_with_logits_with_opts_forward(
            &x,
            &x,
            ojas_core::BceOpts {
                reduction: ojas_core::LossReduction::Mean,
                mask: Some(&zeros_mask),
                ..ojas_core::BceOpts::default()
            }
        ),
        Err(OjasError::NonFinite {
            op: "bce_with_logits_with_opts_forward"
        })
    ));
    assert!(matches!(
        be.bce_with_logits_with_opts_backward(
            &x,
            &x,
            None,
            ojas_core::BceOpts {
                reduction: ojas_core::LossReduction::Mean,
                mask: Some(&zeros_mask),
                ..ojas_core::BceOpts::default()
            }
        ),
        Err(OjasError::NonFinite {
            op: "bce_with_logits_with_opts_backward"
        })
    ));
    assert!(matches!(
        be.bce_loss_with_opts_forward(
            &x,
            &x,
            ojas_core::BceOpts {
                pos_weight: Some(&neg_opt),
                ..ojas_core::BceOpts::default()
            }
        ),
        Err(OjasError::OutOfRange {
            op: "bce_loss_with_opts_forward",
            ..
        })
    ));
    assert!(matches!(
        be.bce_loss_with_opts_forward(
            &x,
            &x,
            ojas_core::BceOpts {
                weight: Some(&neg_opt),
                ..ojas_core::BceOpts::default()
            }
        ),
        Err(OjasError::OutOfRange {
            op: "bce_loss_with_opts_forward",
            ..
        })
    ));
    assert!(matches!(
        be.bce_loss_with_opts_forward(
            &x,
            &x,
            ojas_core::BceOpts {
                mask: Some(&neg_opt),
                ..ojas_core::BceOpts::default()
            }
        ),
        Err(OjasError::OutOfRange {
            op: "bce_loss_with_opts_forward",
            ..
        })
    ));
}

#[test]
fn configurable_bce_and_exact_losses_are_bit_identical_across_thread_counts() {
    let b = Budget::new(1 << 24);
    let b1 = CpuBackend::with_threads(b.clone(), 1)
        .unwrap()
        .with_numerics(Numerics::Exact);
    let b4 = CpuBackend::with_threads(b.clone(), 4)
        .unwrap()
        .with_numerics(Numerics::Exact);

    let probs = Tensor::from_f32(
        &[
            0.1, 0.25, 0.5, 0.75, 0.9, 0.2, 0.6, 0.8, 0.15, 0.35, 0.45, 0.65, 0.85, 0.3, 0.7, 0.55,
        ],
        &[4, 4],
        &b,
    )
    .unwrap();
    let logits = Tensor::from_f32(
        &[
            -2.0, -1.0, 0.0, 1.0, 2.0, -0.5, 0.5, 1.5, -1.5, 0.25, -0.25, 0.75, -0.75, 3.0, -3.0,
            0.1,
        ],
        &[4, 4],
        &b,
    )
    .unwrap();
    let targ = Tensor::from_f32(
        &[
            0.0, 1.0, 0.5, 1.0, 0.0, 0.2, 0.8, 1.0, 1.0, 0.0, 0.5, 0.0, 1.0, 0.4, 0.6, 0.0,
        ],
        &[4, 4],
        &b,
    )
    .unwrap();
    let pw = Tensor::from_f32(&[2.0, 0.5, 1.5, 3.0], &[4], &b).unwrap();
    let w = Tensor::from_f32(
        &[
            1.0, 2.0, 0.5, 1.5, 0.75, 1.25, 2.5, 0.25, 1.0, 0.5, 1.5, 2.0, 0.8, 1.2, 0.4, 1.6,
        ],
        &[4, 4],
        &b,
    )
    .unwrap();
    let mask = Tensor::from_f32(
        &[
            1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0,
        ],
        &[4, 4],
        &b,
    )
    .unwrap();
    let targets = Tensor::from_u32(&[0, 3, 2, 1], &[4], &b).unwrap();

    let run = |be: &CpuBackend| -> Vec<Vec<u32>> {
        let mut out = Vec::new();
        let lsm = be.log_softmax_forward(&logits).unwrap();
        out.push(bits(&lsm));
        out.push(bits(&be.log_softmax_backward(&lsm, &logits).unwrap()));
        out.push(bits(&be.bce_loss_forward(&probs, &targ).unwrap()));
        out.push(bits(&be.bce_loss_backward(&probs, &targ).unwrap()));
        out.push(bits(&be.bce_with_logits_forward(&logits, &targ).unwrap()));
        out.push(bits(&be.bce_with_logits_backward(&logits, &targ).unwrap()));
        out.push(bits(&be.kl_div_forward(&lsm, &probs).unwrap()));
        out.push(bits(&be.kl_div_backward(&lsm, &probs).unwrap()));
        out.push(bits(&be.nll_loss_forward(&lsm, &targets, None).unwrap()));
        out.push(bits(&be.nll_loss_backward(&lsm, &targets, None).unwrap()));
        for red in [
            ojas_core::LossReduction::Mean,
            ojas_core::LossReduction::Sum,
            ojas_core::LossReduction::None,
        ] {
            let opts = ojas_core::BceOpts {
                reduction: red,
                pos_weight: Some(&pw),
                weight: Some(&w),
                mask: Some(&mask),
            };
            out.push(bits(
                &be.bce_loss_with_opts_forward(&probs, &targ, opts).unwrap(),
            ));
            out.push(bits(
                &be.bce_loss_with_opts_backward(&probs, &targ, None, opts)
                    .unwrap(),
            ));
            out.push(bits(
                &be.bce_with_logits_with_opts_forward(&logits, &targ, opts)
                    .unwrap(),
            ));
            out.push(bits(
                &be.bce_with_logits_with_opts_backward(&logits, &targ, None, opts)
                    .unwrap(),
            ));
        }
        out
    };
    assert_eq!(
        run(&b1),
        run(&b4),
        "Numerics::Exact must be bit-identical across 1 vs 4 threads"
    );
}

#[test]
fn log_sigmoid_matches_f64_reference_and_is_thread_invariant() {
    let b = Budget::new(4 << 20);
    let shape = &[3, 4];
    let logits_data: Vec<f32> = vec![
        -80.0, -2.5, -0.3, 0.0, 0.4, 1.7, 3.2, 80.0, -5.0, 0.1, -0.9, 12.0,
    ];
    let grad_elem_data: Vec<f32> = vec![
        0.5, -1.2, 0.3, 2.0, -0.7, 1.1, 0.4, -0.9, 1.5, -0.2, 0.8, 0.6,
    ];

    let logits = Tensor::from_f32(&logits_data, shape, &b).unwrap();
    let grad_elem = Tensor::from_f32(&grad_elem_data, shape, &b).unwrap();

    let be1 = cpu(1);
    let be2 = cpu(2);
    let be4 = cpu(4);

    // log_sigmoid forward and backward + thread invariance
    let ls1 = be1.log_sigmoid_forward(&logits).unwrap();
    let ls2 = be2.log_sigmoid_forward(&logits).unwrap();
    let ls4 = be4.log_sigmoid_forward(&logits).unwrap();
    assert_eq!(bits(&ls1), bits(&ls2));
    assert_eq!(bits(&ls1), bits(&ls4));
    for (i, (&g, &x)) in ls1
        .to_f32_vec()
        .unwrap()
        .iter()
        .zip(&logits_data)
        .enumerate()
    {
        let xd = f64::from(x);
        let r = (xd.min(0.0) - (-xd.abs()).exp().ln_1p()) as f32;
        assert!(g.is_finite(), "log_sigmoid {i} non-finite");
        assert!((g - r).abs() <= 1e-6 * (1.0 + r.abs()));
    }
    let lsg1 = be1.log_sigmoid_backward(&logits, &grad_elem).unwrap();
    let lsg2 = be2.log_sigmoid_backward(&logits, &grad_elem).unwrap();
    let lsg4 = be4.log_sigmoid_backward(&logits, &grad_elem).unwrap();
    assert_eq!(bits(&lsg1), bits(&lsg2));
    assert_eq!(bits(&lsg1), bits(&lsg4));
    for (i, (&g, (&x, &go))) in lsg1
        .to_f32_vec()
        .unwrap()
        .iter()
        .zip(logits_data.iter().zip(&grad_elem_data))
        .enumerate()
    {
        let xd = f64::from(x);
        let sig_neg = 1.0 / (1.0 + xd.exp());
        let r = (f64::from(go) * sig_neg) as f32;
        assert!(g.is_finite(), "log_sigmoid_bwd {i} non-finite");
        assert!((g - r).abs() <= 1e-6 * (1.0 + r.abs()));
    }
}

#[test]
fn bce_exact_golden_vectors_match_bit_for_bit() {
    use ojas_core::{exp_f64, ln_f64, log1p_f64};

    let b = Budget::new(1 << 20);
    let pred_vals = [0.1f32, 0.25, 0.5, 0.75, 0.9];
    let logit_vals = [-4.0f32, -0.75, 0.0, 0.75, 4.0];
    let target_vals = [0.0f32, 1.0, 0.5, 0.25, 1.0];

    let pred = Tensor::from_f32(&pred_vals, &[5], &b).unwrap();
    let logits = Tensor::from_f32(&logit_vals, &[5], &b).unwrap();
    let target = Tensor::from_f32(&target_vals, &[5], &b).unwrap();

    // Independent pure-f64 reference using ojas_core exact helpers.
    let expected_bce_fwd = {
        let mut sum = 0.0f64;
        for (&p, &t) in pred_vals.iter().zip(&target_vals) {
            let pd = f64::from(p);
            let td = f64::from(t);
            let t1 = if td == 0.0 { 0.0 } else { td * ln_f64(pd) };
            let t2 = if td == 1.0 {
                0.0
            } else {
                (1.0 - td) * ln_f64(1.0 - pd)
            };
            sum += -(t1 + t2);
        }
        vec![((sum / pred_vals.len() as f64) as f32).to_bits()]
    };
    let expected_bce_bwd: Vec<u32> = pred_vals
        .iter()
        .zip(&target_vals)
        .map(|(&p, &t)| {
            let pd = f64::from(p);
            let td = f64::from(t);
            ((((pd - td) / (pd * (1.0 - pd))) * (1.0 / pred_vals.len() as f64)) as f32).to_bits()
        })
        .collect();
    let expected_logits_fwd = {
        let mut sum = 0.0f64;
        for (&x, &t) in logit_vals.iter().zip(&target_vals) {
            let xd = f64::from(x);
            let td = f64::from(t);
            sum += xd.max(0.0) - xd * td + log1p_f64(exp_f64(-xd.abs()));
        }
        vec![((sum / logit_vals.len() as f64) as f32).to_bits()]
    };
    let expected_logits_bwd: Vec<u32> = logit_vals
        .iter()
        .zip(&target_vals)
        .map(|(&x, &t)| {
            let xd = f64::from(x);
            let sig = if xd >= 0.0 {
                1.0 / (1.0 + exp_f64(-xd))
            } else {
                let e = exp_f64(xd);
                e / (1.0 + e)
            };
            (((sig - f64::from(t)) * (1.0 / logit_vals.len() as f64)) as f32).to_bits()
        })
        .collect();

    // Pinned cross-platform golden u32 vectors (verified bit-identical across Linux/macOS).
    const GOLDEN_BCE_FWD: [u32; 1] = [0x3f2e_2c20];
    const GOLDEN_BCE_BWD: [u32; 5] = [
        0x3e63_8e39,
        0xbf4c_cccd,
        0x0000_0000,
        0x3f08_8889,
        0xbe63_8e39,
    ];
    const GOLDEN_LOGITS_FWD: [u32; 1] = [0x3f10_29cd];
    const GOLDEN_LOGITS_BWD: [u32; 5] = [
        0x3b6b_bfb5,
        0xbe0b_1886,
        0x0000_0000,
        0x3daf_caa6,
        0xbb6b_bfb5,
    ];

    for threads in [1, 4] {
        let be = cpu(threads);
        let bce_fwd = bits(&be.bce_loss_forward(&pred, &target).unwrap());
        let bce_bwd = bits(&be.bce_loss_backward(&pred, &target).unwrap());
        let logits_fwd = bits(&be.bce_with_logits_forward(&logits, &target).unwrap());
        let logits_bwd = bits(&be.bce_with_logits_backward(&logits, &target).unwrap());

        assert_eq!(bce_fwd, expected_bce_fwd, "threads={threads} bce_fwd ref");
        assert_eq!(bce_bwd, expected_bce_bwd, "threads={threads} bce_bwd ref");
        assert_eq!(
            logits_fwd, expected_logits_fwd,
            "threads={threads} logits_fwd ref"
        );
        assert_eq!(
            logits_bwd, expected_logits_bwd,
            "threads={threads} logits_bwd ref"
        );

        assert_eq!(bce_fwd, GOLDEN_BCE_FWD, "threads={threads} bce_fwd golden");
        assert_eq!(bce_bwd, GOLDEN_BCE_BWD, "threads={threads} bce_bwd golden");
        assert_eq!(
            logits_fwd, GOLDEN_LOGITS_FWD,
            "threads={threads} logits_fwd golden"
        );
        assert_eq!(
            logits_bwd, GOLDEN_LOGITS_BWD,
            "threads={threads} logits_bwd golden"
        );
    }
}

#[test]
fn bce_ops_match_golden_u32_bits_and_are_thread_count_invariant() {
    let b = Budget::new(64 << 20);

    // Deterministic inputs covering interior probabilities, non-singular
    // boundaries (0.0 with 0.0, 1.0 with 1.0), and extreme logits.
    let pred_fwd = Tensor::from_f32(&[0.2, 0.8, 0.5, 0.125, 0.0, 1.0], &[6], &b).unwrap();
    let target_fwd = Tensor::from_f32(&[0.0, 1.0, 0.5, 0.75, 0.0, 1.0], &[6], &b).unwrap();

    let pred_bwd = Tensor::from_f32(&[0.2, 0.8, 0.5, 0.125], &[4], &b).unwrap();
    let target_bwd = Tensor::from_f32(&[0.0, 1.0, 0.5, 0.75], &[4], &b).unwrap();

    let logits = Tensor::from_f32(&[-80.0, -1.5, 0.0, 1.5, 80.0, 0.25], &[6], &b).unwrap();
    let target_logits = Tensor::from_f32(&[0.0, 0.25, 0.5, 0.75, 1.0, 1.0], &[6], &b).unwrap();

    // Independent pure-f64 reference using ojas_core exact helpers so every
    // platform (Linux/macOS, x86_64/aarch64) produces the exact same u32 bits.
    let expected_bce_fwd = {
        let ps = [0.2f32, 0.8, 0.5, 0.125, 0.0, 1.0];
        let ts = [0.0f32, 1.0, 0.5, 0.75, 0.0, 1.0];
        let mut sum = 0.0f64;
        for (&p, &t) in ps.iter().zip(&ts) {
            let pd = f64::from(p);
            let td = f64::from(t);
            let t1 = if td == 0.0 {
                0.0
            } else {
                td * ojas_core::ln_f64(pd)
            };
            let t2 = if td == 1.0 {
                0.0
            } else {
                (1.0 - td) * ojas_core::ln_f64(1.0 - pd)
            };
            sum += -(t1 + t2);
        }
        vec![((sum / ps.len() as f64) as f32).to_bits()]
    };
    let expected_bce_bwd: Vec<u32> = [0.2f32, 0.8, 0.5, 0.125]
        .iter()
        .zip(&[0.0f32, 1.0, 0.5, 0.75])
        .map(|(&p, &t)| {
            let pd = f64::from(p);
            let td = f64::from(t);
            ((((pd - td) / (pd * (1.0 - pd))) * 0.25) as f32).to_bits()
        })
        .collect();
    let expected_logits_fwd = {
        let xs = [-80.0f32, -1.5, 0.0, 1.5, 80.0, 0.25];
        let ts = [0.0f32, 0.25, 0.5, 0.75, 1.0, 1.0];
        let mut sum = 0.0f64;
        for (&x, &t) in xs.iter().zip(&ts) {
            let xd = f64::from(x);
            let td = f64::from(t);
            sum += xd.max(0.0) - xd * td + ojas_core::log1p_f64(ojas_core::exp_f64(-xd.abs()));
        }
        vec![((sum / xs.len() as f64) as f32).to_bits()]
    };
    let expected_logits_bwd: Vec<u32> = [-80.0f32, -1.5, 0.0, 1.5, 80.0, 0.25]
        .iter()
        .zip(&[0.0f32, 0.25, 0.5, 0.75, 1.0, 1.0])
        .map(|(&x, &t)| {
            let xd = f64::from(x);
            let sig = if xd >= 0.0 {
                1.0 / (1.0 + ojas_core::exp_f64(-xd))
            } else {
                let e = ojas_core::exp_f64(xd);
                e / (1.0 + e)
            };
            (((sig - f64::from(t)) * (1.0 / 6.0)) as f32).to_bits()
        })
        .collect();

    // Pinned IEEE-754 golden u32 vectors (verified cross-platform exact).
    const GOLDEN_BCE_FWD: [u32; 1] = [0x3ee9_2a27];
    const GOLDEN_BCE_BWD: [u32; 4] = [0x3ea0_0000, 0xbea0_0000, 0x0000_0000, 0xbfb6_db6e];
    const GOLDEN_LOGITS_FWD: [u32; 1] = [0x3ece_ab80];
    const GOLDEN_LOGITS_BWD: [u32; 6] = [
        0x047f_e64e,
        0xbc38_85fc,
        0x0000_0000,
        0x3c38_85fc,
        0x0000_0000,
        0xbd95_719a,
    ];

    assert_eq!(expected_bce_fwd, GOLDEN_BCE_FWD);
    assert_eq!(expected_bce_bwd, GOLDEN_BCE_BWD);
    assert_eq!(expected_logits_fwd, GOLDEN_LOGITS_FWD);
    assert_eq!(expected_logits_bwd, GOLDEN_LOGITS_BWD);

    for threads in [1usize, 2, 4] {
        let be = cpu(threads);
        assert_eq!(
            bits(&be.bce_loss_forward(&pred_fwd, &target_fwd).unwrap()),
            GOLDEN_BCE_FWD,
            "bce_loss_forward mismatch at {threads} threads"
        );
        assert_eq!(
            bits(&be.bce_loss_backward(&pred_bwd, &target_bwd).unwrap()),
            GOLDEN_BCE_BWD,
            "bce_loss_backward mismatch at {threads} threads"
        );
        assert_eq!(
            bits(&be.bce_with_logits_forward(&logits, &target_logits).unwrap()),
            GOLDEN_LOGITS_FWD,
            "bce_with_logits_forward mismatch at {threads} threads"
        );
        assert_eq!(
            bits(
                &be.bce_with_logits_backward(&logits, &target_logits)
                    .unwrap()
            ),
            GOLDEN_LOGITS_BWD,
            "bce_with_logits_backward mismatch at {threads} threads"
        );
    }

    // Large tensor (> CHUNK = 16384) to exercise parallel chunking across threads.
    let n = 40_000usize;
    let large_p_vals: Vec<f32> = Tensor::rand_seeded(&[n], 303, 1, &b)
        .unwrap()
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(|v| 0.05 + 0.9 * v)
        .collect();
    let large_p = Tensor::from_f32(&large_p_vals, &[n], &b).unwrap();
    let large_t = Tensor::rand_seeded(&[n], 303, 2, &b).unwrap();
    let large_x = Tensor::randn_seeded(&[n], 303, 3, &b).unwrap();

    let run_large = |threads: usize| {
        let be = cpu(threads);
        (
            bits(&be.bce_loss_forward(&large_p, &large_t).unwrap()),
            bits(&be.bce_loss_backward(&large_p, &large_t).unwrap()),
            bits(&be.bce_with_logits_forward(&large_x, &large_t).unwrap()),
            bits(&be.bce_with_logits_backward(&large_x, &large_t).unwrap()),
        )
    };
    let r1 = run_large(1);
    let r2 = run_large(2);
    let r4 = run_large(4);
    assert_eq!(r1, r2, "large BCE 1 vs 2 threads differed");
    assert_eq!(r1, r4, "large BCE 1 vs 4 threads differed");
}

#[test]
fn log_sigmoid_forward_backward_exact_extremes_and_oom() {
    let b = Budget::new(1 << 24);
    let be = cpu(1);
    let xs = vec![
        -1000.0f32, -80.0, -15.0, -2.5, -0.5, 0.0, 0.5, 2.5, 15.0, 80.0, 1000.0,
    ];
    let gs = vec![
        1.5f32, -0.75, 2.0, -1.0, 0.25, 1.0, -0.5, 3.0, -2.0, 0.5, -1.25,
    ];
    let x = Tensor::from_f32(&xs, &[xs.len()], &b).unwrap();
    let g = Tensor::from_f32(&gs, &[gs.len()], &b).unwrap();

    let y = be.log_sigmoid_forward(&x).unwrap();
    let dx = be.log_sigmoid_backward(&x, &g).unwrap();
    let yv = y.to_f32_vec().unwrap();
    let dxv = dx.to_f32_vec().unwrap();

    for i in 0..xs.len() {
        let xd = f64::from(xs[i]);
        let ref_y = if xd >= 0.0 {
            -(-xd).exp().ln_1p()
        } else {
            xd - xd.exp().ln_1p()
        } as f32;
        let ref_sig_neg = if xd >= 0.0 {
            let e = (-xd).exp();
            e / (1.0 + e)
        } else {
            1.0 / (1.0 + xd.exp())
        };
        let ref_dx = (f64::from(gs[i]) * ref_sig_neg) as f32;
        assert!(yv[i].is_finite(), "log_sigmoid_forward[{i}] not finite");
        assert!(dxv[i].is_finite(), "log_sigmoid_backward[{i}] not finite");
        assert!(
            (yv[i] - ref_y).abs() <= 1e-6 * ref_y.abs().max(1.0),
            "log_sigmoid_forward[{i}]: got {} expected {ref_y}",
            yv[i]
        );
        assert!(
            (dxv[i] - ref_dx).abs() <= 1e-6 * ref_dx.abs().max(1.0),
            "log_sigmoid_backward[{i}]: got {} expected {ref_dx}",
            dxv[i]
        );
    }

    // Thread-count invariance (bit-identical)
    let y4 = cpu(4).log_sigmoid_forward(&x).unwrap();
    let dx4 = cpu(4).log_sigmoid_backward(&x, &g).unwrap();
    assert_eq!(bits(&y), bits(&y4));
    assert_eq!(bits(&dx), bits(&dx4));

    // Non-finite inputs refused
    let nan_t = Tensor::from_f32(&[0.0, f32::NAN], &[2], &b).unwrap();
    let ok2 = Tensor::from_f32(&[1.0, 1.0], &[2], &b).unwrap();
    assert!(matches!(
        be.log_sigmoid_forward(&nan_t),
        Err(OjasError::NonFinite {
            op: "log_sigmoid_forward"
        })
    ));
    assert!(matches!(
        be.log_sigmoid_backward(&nan_t, &ok2),
        Err(OjasError::NonFinite {
            op: "log_sigmoid_backward"
        })
    ));

    // Budget OOM refusal
    let tiny = Budget::new(16);
    let tiny_be = CpuBackend::with_threads(tiny.clone(), 1).unwrap();
    assert!(matches!(
        tiny_be.log_sigmoid_forward(&x),
        Err(OjasError::CapacityExceeded { .. })
    ));
    assert!(matches!(
        tiny_be.log_sigmoid_backward(&x, &g),
        Err(OjasError::CapacityExceeded { .. })
    ));
}
