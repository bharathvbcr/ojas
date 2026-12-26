//! The bf16 operand contract (`ojas_oracle::bf16_operands`) on wgpu: every
//! mix of `F32` and `Bf16` operands of the matmul-class ops gives the
//! all-`F32` bits, the other ops refuse `Bf16`, a bf16 NaN or infinity is a
//! deferred `NonFinite`, and the device `to_bf16` / `to_f32` give the host
//! conversions' bits. wgpu has no tied-table lane, so every `Bf16` table
//! (embedding forward and backward, the fused cross-entropy weight) is
//! refused with `Dtype`. It injects faults, so it runs on a backend of its
//! own.

mod common;

use common::{data, fresh, host_budget};
use ojas_core::{
    f32_to_bf16, round_f32_to_bf16, BackendCore, BackendModule, DType, OjasError, Tensor,
};
use ojas_oracle::bf16_operands::bf16_operand_contract;
use ojas_wgpu::WgpuBackend;

fn up_bf16(g: &WgpuBackend, vals: &[f32], shape: &[usize]) -> Tensor {
    let bits: Vec<u16> = vals.iter().map(|&v| f32_to_bf16(v)).collect();
    let host = Tensor::from_bf16_bits(&bits, shape, host_budget()).unwrap();
    g.upload(&host).unwrap()
}

fn nonfinite_op(r: Result<(), OjasError>) -> &'static str {
    match r {
        Err(OjasError::NonFinite { op }) => op,
        other => panic!("expected NonFinite, got {other:?}"),
    }
}

#[test]
fn wgpu_keeps_the_bf16_operand_contract() {
    let r = bf16_operand_contract(&fresh()).unwrap();
    eprintln!("wgpu: {r:?}");
    assert_eq!(r.mixed_calls, 2 * (2 * 10 + 2 * 38));
    assert!(!r.table_lane);
    assert!(!r.pointwise_lane);
    assert!(r.sdpa_window);
    // The 2 + 11 always-refused calls, the 3 pointwise/RoPE/movement ops, plus the 3 Bf16 tables.
    assert_eq!(r.refusals, 2 + 14 + 3);
    assert_eq!(r.non_finite, 2 * 5 + 2 * 8);
}

/// BF16 `linear_forward`, `linear_backward`, `causal_sdpa_forward`, and
/// `causal_sdpa_backward` unpack inline and charge zero F32 widening scratch.
#[test]
fn bf16_linear_and_sdpa_allocate_no_widening_scratch() {
    let g = fresh();
    // Test both 64x64 (`gemm_tile`) and 128x128 (`gemm_big`) GEMM paths.
    for (m, k, n) in [(32usize, 48usize, 40usize), (132, 144, 136)] {
        let x = up_bf16(&g, &data(7100, m * k), &[m, k]);
        let w = up_bf16(&g, &data(7101, n * k), &[n, k]);
        let gy = up_bf16(&g, &data(7102, m * n), &[m, n]);
        g.sync().unwrap();

        let live = g.budget().live_bytes().unwrap();
        g.budget().reset_peak();
        let y = g.linear_forward(&x, &w).unwrap();
        let fwd_delta = g.budget().peak_bytes() - live;
        assert_eq!(
            fwd_delta,
            (m * n * 4) as u64,
            "BF16 linear_forward [{m},{k}]x[{n},{k}] charged extra scratch"
        );
        drop(y);
        g.sync().unwrap();

        let live = g.budget().live_bytes().unwrap();
        g.budget().reset_peak();
        let (gx, gw) = g.linear_backward(&x, &w, &gy).unwrap();
        let bwd_delta = g.budget().peak_bytes() - live;
        assert_eq!(
            bwd_delta,
            ((m * k + n * k) * 4) as u64,
            "BF16 linear_backward [{m},{k}]x[{n},{k}] charged extra scratch"
        );
        drop((gx, gw));
        g.sync().unwrap();
    }

    // BF16 causal SDPA forward and backward at D=256 with GQA (H=4, Hkv=2).
    let (b, h, hkv, t, d) = (1usize, 4usize, 2usize, 64usize, 256usize);
    let q = up_bf16(&g, &data(7200, b * h * t * d), &[b, h, t, d]);
    let k = up_bf16(&g, &data(7201, b * hkv * t * d), &[b, hkv, t, d]);
    let v = up_bf16(&g, &data(7202, b * hkv * t * d), &[b, hkv, t, d]);
    let gy = up_bf16(&g, &data(7203, b * h * t * d), &[b, h, t, d]);
    g.sync().unwrap();

    let live = g.budget().live_bytes().unwrap();
    g.budget().reset_peak();
    let (y, lse) = g.causal_sdpa_forward(&q, &k, &v, None).unwrap();
    let fwd_delta = g.budget().peak_bytes() - live;
    let expected_fwd = ((b * h * t * d + b * h * t) * 4) as u64;
    assert_eq!(
        fwd_delta, expected_fwd,
        "BF16 causal_sdpa_forward charged widening scratch"
    );
    let y_bf16 = g.to_bf16(&y).unwrap();
    g.sync().unwrap();

    let live = g.budget().live_bytes().unwrap();
    g.budget().reset_peak();
    let (gq, gk, gv) = g
        .causal_sdpa_backward(&q, &k, &v, &y_bf16, &lse, &gy, None)
        .unwrap();
    let bwd_delta = g.budget().peak_bytes() - live;
    // Outputs (gq + gk + gv) plus the 2 * B * H * T row stats scratch; zero widening scratch.
    let expected_bwd = ((b * h * t * d + 2 * b * hkv * t * d + 2 * b * h * t) * 4) as u64;
    assert_eq!(
        bwd_delta, expected_bwd,
        "BF16 causal_sdpa_backward charged widening scratch"
    );
    drop((gq, gk, gv, y, y_bf16, lse));
    g.sync().unwrap();
}

/// BF16 inline unpacking detects NaN and +/-Inf at `sync` on both GEMM tile
/// sizes and on D=256 SDPA, including odd-offset BF16 views.
#[test]
fn bf16_inline_unpack_detects_nan_and_inf_at_sync() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        // Large 128x128 GEMM tile with BF16 non-finite in weight.
        let g = fresh();
        let (m, k, n) = (128usize, 64usize, 128usize);
        let x = up_bf16(&g, &data(7300, m * k), &[m, k]);
        let mut w_vals = data(7301, n * k);
        w_vals[n * k / 2 + 3] = bad;
        let w = up_bf16(&g, &w_vals, &[n, k]);
        let _ = g.linear_forward(&x, &w).unwrap();
        assert_eq!(nonfinite_op(g.sync()), "linear_forward");

        // Odd-offset BF16 view with non-finite in linear_backward.
        let gy_vals = data(7302, m * n);
        let mut padded = vec![f32_to_bf16(1.0)];
        padded.extend(gy_vals.iter().map(|&v| f32_to_bf16(round_f32_to_bf16(v))));
        padded[1 + 7] = f32_to_bf16(bad);
        let whole = g
            .upload(&Tensor::from_bf16_bits(&padded, &[padded.len()], host_budget()).unwrap())
            .unwrap();
        let gy_odd = whole.view(&[m, n], &[n, 1], 2).unwrap();
        let w_clean = up_bf16(&g, &data(7301, n * k), &[n, k]);
        assert_eq!(gy_odd.dtype(), DType::Bf16);
        let _ = g.linear_backward(&x, &w_clean, &gy_odd).unwrap();
        assert_eq!(nonfinite_op(g.sync()), "linear_backward");

        // D=256 SDPA forward and backward with BF16 non-finite.
        let (b, h, t, d) = (1usize, 1usize, 32usize, 256usize);
        let q = up_bf16(&g, &data(7400, b * h * t * d), &[b, h, t, d]);
        let mut k_vals = data(7401, b * h * t * d);
        k_vals[13 * d + 19] = bad;
        let k_bad = up_bf16(&g, &k_vals, &[b, h, t, d]);
        let v = up_bf16(&g, &data(7402, b * h * t * d), &[b, h, t, d]);
        let _ = g.causal_sdpa_forward(&q, &k_bad, &v, None).unwrap();
        assert_eq!(nonfinite_op(g.sync()), "causal_sdpa_forward");

        let k_clean = up_bf16(&g, &data(7401, b * h * t * d), &[b, h, t, d]);
        let (y, lse) = g.causal_sdpa_forward(&q, &k_clean, &v, None).unwrap();
        let y_bf16 = g.to_bf16(&y).unwrap();
        let mut gy_sdpa = data(7403, b * h * t * d);
        gy_sdpa[7 * d + 201] = bad;
        let gy_bad = up_bf16(&g, &gy_sdpa, &[b, h, t, d]);
        g.sync().unwrap();
        let _ = g
            .causal_sdpa_backward(&q, &k_clean, &v, &y_bf16, &lse, &gy_bad, None)
            .unwrap();
        assert_eq!(nonfinite_op(g.sync()), "causal_sdpa_backward");
    }
}

#[test]
fn wgpu_refuses_f16_on_all_16_pointwise_rope_and_movement_ops() {
    use ojas_core::{f32_to_f16, BackendFloat};

    let g = fresh();
    let up_f16 = |vals: &[f32], shape: &[usize]| -> Tensor {
        let bits: Vec<u16> = vals.iter().map(|&v| f32_to_f16(v)).collect();
        let host = Tensor::from_f16_bits(&bits, shape, host_budget()).unwrap();
        g.upload(&host).unwrap()
    };
    let assert_refused = |res: Result<Tensor, OjasError>, expected_op: &'static str| match res {
        Err(OjasError::Dtype {
            op,
            expected: DType::F32,
            got: DType::F16,
        }) => assert_eq!(op, expected_op),
        other => panic!("{expected_op}: expected Dtype(F32, got F16), got {other:?}"),
    };

    let x2 = up_f16(&[0.5; 8], &[2, 4]);
    let y2 = up_f16(&[0.25; 8], &[2, 4]);
    let g2 = up_f16(&[1.0; 8], &[2, 4]);
    let sl2 = up_f16(&[1.0; 4], &[2, 2]);
    let x4 = up_f16(&[0.5; 48], &[1, 3, 2, 8]);
    let cos_full = g
        .upload(&Tensor::from_f32(&[1.0; 24], &[3, 8], host_budget()).unwrap())
        .unwrap();
    let sin_full = g
        .upload(&Tensor::from_f32(&[0.0; 24], &[3, 8], host_budget()).unwrap())
        .unwrap();
    let cos_half = g
        .upload(&Tensor::from_f32(&[1.0; 12], &[3, 4], host_budget()).unwrap())
        .unwrap();
    let sin_half = g
        .upload(&Tensor::from_f32(&[0.0; 12], &[3, 4], host_budget()).unwrap())
        .unwrap();

    assert_refused(g.permute(&x2, &[1, 0]), "permute");
    assert_refused(g.slice(&x2, 1, 0, 2), "slice");
    assert_refused(g.slice_backward(&sl2, &[2, 4], 1, 0), "slice_backward");
    assert_refused(g.concat(&[&x2, &y2], 0), "concat");
    assert_refused(g.silu_backward(&x2, &g2), "silu_backward");
    assert_refused(g.swiglu_forward(&x2, &y2), "swiglu_forward");
    match g.swiglu_backward(&x2, &y2, &g2) {
        Err(OjasError::Dtype {
            op: "swiglu_backward",
            expected: DType::F32,
            got: DType::F16,
        }) => {}
        other => panic!("swiglu_backward: expected Dtype(F32, got F16), got {other:?}"),
    }
    assert_refused(g.gelu_erf_backward(&x2, &g2), "gelu_erf_backward");
    assert_refused(g.gelu_tanh_backward(&x2, &g2), "gelu_tanh_backward");
    assert_refused(g.relu_backward(&x2, &g2), "relu_backward");
    assert_refused(
        g.rope_half_split_forward(&x4, &cos_full, &sin_full),
        "rope_half_split_forward",
    );
    assert_refused(
        g.rope_half_split_backward(&x4, &cos_full, &sin_full),
        "rope_half_split_backward",
    );
    assert_refused(
        g.rope_partial_forward(&x4, &cos_half, &sin_half),
        "rope_partial_forward",
    );
    assert_refused(
        g.rope_partial_backward(&x4, &cos_half, &sin_half),
        "rope_partial_backward",
    );
    assert_refused(
        g.rope_interleaved_forward(&x4, &cos_half, &sin_half),
        "rope_interleaved_forward",
    );
    assert_refused(
        g.rope_interleaved_backward(&x4, &cos_half, &sin_half),
        "rope_interleaved_backward",
    );
}
