//! Fused `CpuBackend::linear_q_forward` and `CpuBackend::linear_q_backward_input` tests:
//! bitwise `Numerics::Exact` parity across thread counts, `Numerics::Fast` parity,
//! `F32` and `Bf16` operands, non-tile-aligned shapes, non-finite refusal, and
//! tight-budget proof that no `[out, in]` BF16 or F32 weight buffer is allocated.

use ojas_core::{
    dequantize_affine_bf16_tensors, f32_to_bf16, quantize_affine, AffineSpec, BackendModule,
    Budget, Numerics, OjasError, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_test_support::vals::vals_range as vals;

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_f32_vec()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn quantised(
    seed: u64,
    out: usize,
    inn: usize,
    spec: AffineSpec,
    budget: &Budget,
) -> ojas_core::AffineQuantized {
    let bf: Vec<u16> = vals(seed, out * inn, -1.5, 1.5)
        .into_iter()
        .map(f32_to_bf16)
        .collect();
    let w = Tensor::from_bf16_bits(&bf, &[out, inn], budget).unwrap();
    quantize_affine(&w, spec, budget).unwrap()
}

fn to_bf16_tensor(t: &Tensor, budget: &Budget) -> Tensor {
    let bf: Vec<u16> = t
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f32_to_bf16)
        .collect();
    Tensor::from_bf16_bits(&bf, t.shape(), budget).unwrap()
}

#[test]
fn linear_q_exact_matches_dequant_plus_dense_bitwise_across_shapes_dtypes_and_threads() {
    let shapes = [
        (1, 64, 1),
        (5, 64, 13),
        (7, 128, 17),
        (13, 320, 35),
        (20, 256, 64),
    ];
    for spec in [AffineSpec::q4(), AffineSpec::q8()] {
        for &(m, k, n) in &shapes {
            let budget = Budget::new(1 << 28);
            let q = quantised(101 + m as u64 + n as u64, n, k, spec, &budget);
            let x_f32 = Tensor::from_f32(&vals(17, m * k, -1.0, 1.0), &[m, k], &budget).unwrap();
            let dy_f32 = Tensor::from_f32(&vals(29, m * n, -1.0, 1.0), &[m, n], &budget).unwrap();
            let x_bf16 = to_bf16_tensor(&x_f32, &budget);
            let dy_bf16 = to_bf16_tensor(&dy_f32, &budget);

            let ref_be = CpuBackend::new(Budget::new(1 << 28));
            let dense_w = dequantize_affine_bf16_tensors(
                q.packed(),
                q.scales(),
                q.biases(),
                spec,
                ref_be.budget(),
            )
            .unwrap();

            for (label, x, dy) in [
                ("f32", &x_f32, &dy_f32),
                ("bf16", &x_bf16, &dy_bf16),
                ("mixed_x_bf16", &x_bf16, &dy_f32),
                ("mixed_dy_bf16", &x_f32, &dy_bf16),
            ] {
                let want_y = ref_be.linear_forward(x, &dense_w).unwrap();
                let want_dx = ref_be.linear_backward_input(x, &dense_w, dy).unwrap();

                for threads in [1usize, 2, 4] {
                    let be = CpuBackend::with_threads(Budget::new(1 << 28), threads).unwrap();
                    let got_y = be
                        .linear_q_forward(x, q.packed(), q.scales(), q.biases(), spec)
                        .unwrap();
                    let got_dx = be
                        .linear_q_backward_input(x, q.packed(), q.scales(), q.biases(), spec, dy)
                        .unwrap();
                    assert_eq!(
                        bits(&got_y),
                        bits(&want_y),
                        "{spec:?} {label} ({m}x{k}x{n}) threads={threads}: forward mismatch"
                    );
                    assert_eq!(
                        bits(&got_dx),
                        bits(&want_dx),
                        "{spec:?} {label} ({m}x{k}x{n}) threads={threads}: backward_input mismatch"
                    );
                }
            }
        }
    }
}

#[test]
fn linear_q_fast_matches_dequant_plus_dense_within_tolerance_and_is_thread_deterministic() {
    let shapes = [(1, 64, 17), (19, 320, 37), (64, 256, 96)];
    for spec in [AffineSpec::q4(), AffineSpec::q8()] {
        for &(m, k, n) in &shapes {
            let budget = Budget::new(1 << 28);
            let q = quantised(55 + n as u64, n, k, spec, &budget);
            let x = Tensor::from_f32(&vals(31, m * k, -1.0, 1.0), &[m, k], &budget).unwrap();
            let dy = Tensor::from_f32(&vals(43, m * n, -1.0, 1.0), &[m, n], &budget).unwrap();

            let ref_be = CpuBackend::new(Budget::new(1 << 28));
            let dense_w = dequantize_affine_bf16_tensors(
                q.packed(),
                q.scales(),
                q.biases(),
                spec,
                ref_be.budget(),
            )
            .unwrap();
            let want_y = ref_be
                .linear_forward(&x, &dense_w)
                .unwrap()
                .to_f32_vec()
                .unwrap();
            let want_dx = ref_be
                .linear_backward_input(&x, &dense_w, &dy)
                .unwrap()
                .to_f32_vec()
                .unwrap();

            let be1 = CpuBackend::with_threads(Budget::new(1 << 28), 1)
                .unwrap()
                .with_numerics(Numerics::Fast);
            let be4 = CpuBackend::with_threads(Budget::new(1 << 28), 4)
                .unwrap()
                .with_numerics(Numerics::Fast);

            let y1 = be1
                .linear_q_forward(&x, q.packed(), q.scales(), q.biases(), spec)
                .unwrap();
            let y4 = be4
                .linear_q_forward(&x, q.packed(), q.scales(), q.biases(), spec)
                .unwrap();
            assert_eq!(
                bits(&y1),
                bits(&y4),
                "{spec:?} ({m}x{k}x{n}): Fast forward thread drift"
            );

            let dx1 = be1
                .linear_q_backward_input(&x, q.packed(), q.scales(), q.biases(), spec, &dy)
                .unwrap();
            let dx4 = be4
                .linear_q_backward_input(&x, q.packed(), q.scales(), q.biases(), spec, &dy)
                .unwrap();
            assert_eq!(
                bits(&dx1),
                bits(&dx4),
                "{spec:?} ({m}x{k}x{n}): Fast backward_input thread drift"
            );

            let got_y = y1.to_f32_vec().unwrap();
            assert_eq!(got_y.len(), want_y.len());
            for (a, b) in got_y.iter().zip(&want_y) {
                assert!(
                    (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                    "{spec:?} ({m}x{k}x{n}) forward: {a} vs {b}"
                );
            }
            let got_dx = dx1.to_f32_vec().unwrap();
            assert_eq!(got_dx.len(), want_dx.len());
            for (a, b) in got_dx.iter().zip(&want_dx) {
                assert!(
                    (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                    "{spec:?} ({m}x{k}x{n}) backward_input: {a} vs {b}"
                );
            }
        }
    }
}

#[test]
fn linear_q_refuses_non_finite_scales_biases_overflow_and_poisoned_inputs() {
    let budget = Budget::new(1 << 26);
    let be = CpuBackend::new(budget.clone());
    let (m, k, n) = (4, 64, 8);
    let x = Tensor::from_f32(&[0.5f32; 4 * 64], &[m, k], &budget).unwrap();
    let dy = Tensor::from_f32(&[0.5f32; 4 * 8], &[m, n], &budget).unwrap();

    for spec in [AffineSpec::q4(), AffineSpec::q8()] {
        let wpr = spec.words_per_group();
        let packed = Tensor::from_u32(&vec![u32::MAX; n * wpr], &[n, wpr], &budget).unwrap();
        let good_s = Tensor::from_bf16_bits(&vec![0x3F80u16; n], &[n, 1], &budget).unwrap();
        let good_b = Tensor::from_bf16_bits(&vec![0x0000u16; n], &[n, 1], &budget).unwrap();

        // Non-finite scale (NaN)
        let mut bad_s_bits = vec![0x3F80u16; n];
        bad_s_bits[n - 1] = 0x7FC0;
        let bad_s = Tensor::from_bf16_bits(&bad_s_bits, &[n, 1], &budget).unwrap();
        assert!(matches!(
            be.linear_q_forward(&x, &packed, &bad_s, &good_b, spec),
            Err(OjasError::NonFinite {
                op: "linear_q_forward"
            })
        ));
        assert!(matches!(
            be.linear_q_backward_input(&x, &packed, &bad_s, &good_b, spec, &dy),
            Err(OjasError::NonFinite {
                op: "linear_q_backward_input"
            })
        ));

        // Non-finite bias (+inf)
        let mut bad_b_bits = vec![0x0000u16; n];
        bad_b_bits[0] = 0x7F80;
        let bad_b = Tensor::from_bf16_bits(&bad_b_bits, &[n, 1], &budget).unwrap();
        assert!(matches!(
            be.linear_q_forward(&x, &packed, &good_s, &bad_b, spec),
            Err(OjasError::NonFinite {
                op: "linear_q_forward"
            })
        ));
        assert!(matches!(
            be.linear_q_backward_input(&x, &packed, &good_s, &bad_b, spec, &dy),
            Err(OjasError::NonFinite {
                op: "linear_q_backward_input"
            })
        ));

        // Finite scale + bias that overflows BF16 when multiplied by max code
        let mut ovf_s_bits = vec![0x3F80u16; n];
        ovf_s_bits[3] = 0x7F7F; // bf16::MAX
        let ovf_s = Tensor::from_bf16_bits(&ovf_s_bits, &[n, 1], &budget).unwrap();
        let ovf_b = Tensor::from_bf16_bits(&vec![0x7F7Fu16; n], &[n, 1], &budget).unwrap();
        assert!(matches!(
            be.linear_q_forward(&x, &packed, &ovf_s, &ovf_b, spec),
            Err(OjasError::NonFinite {
                op: "linear_q_forward"
            })
        ));
        assert!(matches!(
            be.linear_q_backward_input(&x, &packed, &ovf_s, &ovf_b, spec, &dy),
            Err(OjasError::NonFinite {
                op: "linear_q_backward_input"
            })
        ));

        // Poisoned `input` in `linear_q_backward_input` (F32 and Bf16) must be refused even though
        // the matrix product reads only `grad_output` and the quantised weight.
        let mut bad_x_vals = vec![0.5f32; m * k];
        bad_x_vals[m * k - 1] = f32::NAN;
        let bad_x_f32 = Tensor::from_f32(&bad_x_vals, &[m, k], &budget).unwrap();
        assert!(matches!(
            be.linear_q_backward_input(&bad_x_f32, &packed, &good_s, &good_b, spec, &dy),
            Err(OjasError::NonFinite {
                op: "linear_q_backward_input"
            })
        ));

        let mut bad_x_bf = vec![0x3F00u16; m * k];
        bad_x_bf[5] = 0x7F80; // +inf
        let bad_x_bf16 = Tensor::from_bf16_bits(&bad_x_bf, &[m, k], &budget).unwrap();
        assert!(matches!(
            be.linear_q_backward_input(&bad_x_bf16, &packed, &good_s, &good_b, spec, &dy),
            Err(OjasError::NonFinite {
                op: "linear_q_backward_input"
            })
        ));

        // Poisoned `grad_output`
        let mut bad_dy_vals = vec![0.5f32; m * n];
        bad_dy_vals[2] = f32::INFINITY;
        let bad_dy = Tensor::from_f32(&bad_dy_vals, &[m, n], &budget).unwrap();
        assert!(matches!(
            be.linear_q_backward_input(&x, &packed, &good_s, &good_b, spec, &bad_dy),
            Err(OjasError::NonFinite {
                op: "linear_q_backward_input"
            })
        ));
    }
}

/// Proves that `CpuBackend::linear_q_forward` and `linear_q_backward_input` do not
/// materialise a full `[out, in]` BF16 or F32 weight buffer: a `[1024, 1024]` dense BF16
/// weight requires 2 MiB (and 4 MiB widened to F32), yet both ops succeed under a fresh
/// 512 KiB backend budget.
#[test]
fn linear_q_does_not_allocate_dense_weight_matrix() {
    let (m, k, n) = (4, 1024, 1024);
    let setup_budget = Budget::new(1 << 26);
    for spec in [AffineSpec::q4(), AffineSpec::q8()] {
        let q = quantised(77, n, k, spec, &setup_budget);
        let x = Tensor::from_f32(&vals(11, m * k, -0.5, 0.5), &[m, k], &setup_budget).unwrap();
        let dy = Tensor::from_f32(&vals(13, m * n, -0.5, 0.5), &[m, n], &setup_budget).unwrap();

        // 512 KiB is strictly smaller than `[1024, 1024]` BF16 (2 MiB).
        let tight = CpuBackend::with_threads(Budget::new(512 * 1024), 1).unwrap();
        assert!(
            tight
                .dequant_affine_bf16(q.packed(), q.scales(), q.biases(), spec)
                .is_err(),
            "dense dequant must exceed the 512 KiB budget"
        );
        let y = tight
            .linear_q_forward(&x, q.packed(), q.scales(), q.biases(), spec)
            .expect("fused linear_q_forward must fit in 512 KiB without dense weight allocation");
        assert_eq!(y.shape(), [m, n]);
        drop(y);

        let dx = tight
            .linear_q_backward_input(&x, q.packed(), q.scales(), q.biases(), spec, &dy)
            .expect(
                "fused linear_q_backward_input must fit in 512 KiB without dense weight allocation",
            );
        assert_eq!(dx.shape(), [m, k]);
    }
}

/// Proves that a Qwen3.5-2B MLP-scale `[6144, 2048]` projection (24 MiB dense BF16,
/// 48 MiB widened F32) succeeds under a tight 4 MiB backend budget without materialising
/// dense weights.
#[test]
fn linear_q_qwen35_2b_mlp_projection_fits_tight_budget() {
    let (m, k, n) = (2, 2048, 6144);
    let setup_budget = Budget::new(1 << 28);
    for spec in [AffineSpec::q4(), AffineSpec::q8()] {
        let groups = k / spec.group_size();
        let wpr = groups * spec.words_per_group();
        let packed =
            Tensor::from_u32(&vec![0x1234_5678u32; n * wpr], &[n, wpr], &setup_budget).unwrap();
        let scales =
            Tensor::from_bf16_bits(&vec![0x3B80u16; n * groups], &[n, groups], &setup_budget)
                .unwrap();
        let biases =
            Tensor::from_bf16_bits(&vec![0x0000u16; n * groups], &[n, groups], &setup_budget)
                .unwrap();
        let x = Tensor::from_f32(&vec![0.25f32; m * k], &[m, k], &setup_budget).unwrap();
        let dy = Tensor::from_f32(&vec![0.25f32; m * n], &[m, n], &setup_budget).unwrap();

        // 4 MiB is far smaller than `[6144, 2048]` BF16 (24 MiB).
        let tight = CpuBackend::with_threads(Budget::new(4 * 1024 * 1024), 1).unwrap();
        assert!(
            tight
                .dequant_affine_bf16(&packed, &scales, &biases, spec)
                .is_err(),
            "dense [6144, 2048] dequant must exceed 4 MiB budget"
        );
        let y = tight
            .linear_q_forward(&x, &packed, &scales, &biases, spec)
            .expect("fused [6144, 2048] linear_q_forward must fit in 4 MiB");
        assert_eq!(y.shape(), [m, n]);
        drop(y);

        let dx = tight
            .linear_q_backward_input(&x, &packed, &scales, &biases, spec, &dy)
            .expect("fused [6144, 2048] linear_q_backward_input must fit in 4 MiB");
        assert_eq!(dx.shape(), [m, k]);
    }
}
