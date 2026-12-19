//! Cross-backend regression tests for `MetalBackend::with_numerics(Numerics::Exact)`
//! against `CpuBackend::with_numerics(Numerics::Exact)`:
//! 1. All 18 non-GEMM exact ops report `OjasError::NonFinite` on non-finite inputs
//!    (including `±Inf` on saturating ops like `sigmoid_forward`/`sigmoid_backward`
//!    and `relu_forward`/`relu_backward`) and non-finite outputs.
//! 2. `adamw_step` on Metal `Numerics::Exact` propagates `bad_flag` asynchronously
//!    through the status slab, returns `OjasError::NonFinite`, and leaves parameters
//!    and moments unmodified.
//! 3. Non-contiguous `F32` and `F16` inputs to exact pointwise ops (and non-contiguous
//!    or broadcasted inputs to `mul_backward` and `residual_add_backward`) fail closed
//!    with `OjasError::Unsupported` under `Numerics::Exact` while `Numerics::Fast`
//!    continues to succeed.

#![cfg(target_os = "macos")]

mod common;

use common::*;
use ojas_core::{
    AdamWConfig, BackendCore, BackendFloat, BackendModule, BackendOptim, DType, Numerics, OjasError,
};
use ojas_metal::MetalBackend;

fn expect_non_finite<T: std::fmt::Debug>(
    label: &str,
    res: Result<T, OjasError>,
    sync: impl FnOnce() -> Result<(), OjasError>,
) {
    let final_res = res.and_then(|_| sync());
    assert!(
        matches!(final_res, Err(OjasError::NonFinite { .. })),
        "{label}: expected OjasError::NonFinite, got {final_res:?}"
    );
}

#[test]
fn metal_exact_all_18_non_gemm_ops_report_non_finite_matching_cpu() {
    let base = metal();
    let m = base.with_numerics(Numerics::Exact);
    let c = cpu();

    for (tag, bad) in [
        ("nan", f32::NAN),
        ("pos_inf", f32::INFINITY),
        ("neg_inf", f32::NEG_INFINITY),
    ] {
        // Shared shapes and tensors.
        let mut x2_vals = values(4 * 8, 10, 1.0);
        x2_vals[5] = bad;
        let x2_bad_h = host(&x2_vals, &[4, 8]);
        let x2_bad_m = up(&m, &x2_bad_h);
        let x2_ok_h = rand(&[4, 8], 11, 1.0);
        let x2_ok_m = up(&m, &x2_ok_h);
        let w8_ok_h = rand(&[8], 12, 1.0);
        let w8_ok_m = up(&m, &w8_ok_h);

        // 1. rms_norm_forward
        assert!(matches!(
            c.rms_norm_forward(&x2_bad_h, &w8_ok_h, 1e-5),
            Err(OjasError::NonFinite { .. })
        ));
        expect_non_finite(
            &format!("rms_norm_forward({tag})"),
            m.rms_norm_forward(&x2_bad_m, &w8_ok_m, 1e-5),
            || m.sync(),
        );

        // 2. rms_norm_backward
        assert!(matches!(
            c.rms_norm_backward(&x2_bad_h, &w8_ok_h, &x2_ok_h, 1e-5),
            Err(OjasError::NonFinite { .. })
        ));
        expect_non_finite(
            &format!("rms_norm_backward({tag})"),
            m.rms_norm_backward(&x2_bad_m, &w8_ok_m, &x2_ok_m, 1e-5),
            || m.sync(),
        );

        // 3. softmax_forward
        assert!(matches!(
            c.softmax_forward(&x2_bad_h),
            Err(OjasError::NonFinite { .. })
        ));
        expect_non_finite(
            &format!("softmax_forward({tag})"),
            m.softmax_forward(&x2_bad_m),
            || m.sync(),
        );

        // 4. softmax_backward
        assert!(matches!(
            c.softmax_backward(&x2_ok_h, &x2_bad_h),
            Err(OjasError::NonFinite { .. })
        ));
        expect_non_finite(
            &format!("softmax_backward({tag})"),
            m.softmax_backward(&x2_ok_m, &x2_bad_m),
            || m.sync(),
        );

        // 5 & 6. causal_sdpa_forward & causal_sdpa_backward
        let mut q_vals = values(2 * 4 * 8, 20, 0.5);
        q_vals[3] = bad;
        let q_bad_h = host(&q_vals, &[1, 2, 4, 8]);
        let q_bad_m = up(&m, &q_bad_h);
        let q_ok_h = rand(&[1, 2, 4, 8], 21, 0.5);
        let q_ok_m = up(&m, &q_ok_h);
        let k_ok_h = rand(&[1, 2, 4, 8], 22, 0.5);
        let k_ok_m = up(&m, &k_ok_h);
        let v_ok_h = rand(&[1, 2, 4, 8], 23, 0.5);
        let v_ok_m = up(&m, &v_ok_h);
        let (out_ok_h, lse_ok_h) = c
            .causal_sdpa_forward(&q_ok_h, &k_ok_h, &v_ok_h, None)
            .unwrap();
        let (out_ok_m, lse_ok_m) = m
            .causal_sdpa_forward(&q_ok_m, &k_ok_m, &v_ok_m, None)
            .unwrap();
        m.sync().unwrap();

        assert!(matches!(
            c.causal_sdpa_forward(&q_bad_h, &k_ok_h, &v_ok_h, None),
            Err(OjasError::NonFinite { .. })
        ));
        expect_non_finite(
            &format!("causal_sdpa_forward({tag})"),
            m.causal_sdpa_forward(&q_bad_m, &k_ok_m, &v_ok_m, None),
            || m.sync(),
        );

        assert!(matches!(
            c.causal_sdpa_backward(&q_ok_h, &k_ok_h, &v_ok_h, &out_ok_h, &lse_ok_h, &q_bad_h, None),
            Err(OjasError::NonFinite { .. })
        ));
        expect_non_finite(
            &format!("causal_sdpa_backward({tag})"),
            m.causal_sdpa_backward(
                &q_ok_m, &k_ok_m, &v_ok_m, &out_ok_m, &lse_ok_m, &q_bad_m, None,
            ),
            || m.sync(),
        );

        // 7 & 8. cross_entropy_mean_forward & cross_entropy_mean_backward
        let targets_h = host_u32(&[0, 1, 2, 3], &[4]);
        let targets_m = up(&m, &targets_h);

        assert!(matches!(
            c.cross_entropy_mean_forward(&x2_bad_h, &targets_h, None),
            Err(OjasError::NonFinite { .. })
        ));
        expect_non_finite(
            &format!("cross_entropy_mean_forward({tag})"),
            m.cross_entropy_mean_forward(&x2_bad_m, &targets_m, None),
            || m.sync(),
        );

        assert!(matches!(
            c.cross_entropy_mean_backward(&x2_bad_h, &targets_h, None),
            Err(OjasError::NonFinite { .. })
        ));
        expect_non_finite(
            &format!("cross_entropy_mean_backward({tag})"),
            m.cross_entropy_mean_backward(&x2_bad_m, &targets_m, None),
            || m.sync(),
        );

        // 9-17. Exact unary, binary, and scale pointwise ops
        assert!(matches!(
            c.relu_forward(&x2_bad_h),
            Err(OjasError::NonFinite { .. })
        ));
        expect_non_finite(
            &format!("relu_forward({tag})"),
            m.relu_forward(&x2_bad_m),
            || m.sync(),
        );

        assert!(matches!(
            c.relu_backward(&x2_bad_h, &x2_ok_h),
            Err(OjasError::NonFinite { .. })
        ));
        expect_non_finite(
            &format!("relu_backward({tag})"),
            m.relu_backward(&x2_bad_m, &x2_ok_m),
            || m.sync(),
        );

        assert!(matches!(
            c.sigmoid_forward(&x2_bad_h),
            Err(OjasError::NonFinite { .. })
        ));
        expect_non_finite(
            &format!("sigmoid_forward({tag})"),
            m.sigmoid_forward(&x2_bad_m),
            || m.sync(),
        );

        assert!(matches!(
            c.sigmoid_backward(&x2_bad_h, &x2_ok_h),
            Err(OjasError::NonFinite { .. })
        ));
        expect_non_finite(
            &format!("sigmoid_backward({tag})"),
            m.sigmoid_backward(&x2_bad_m, &x2_ok_m),
            || m.sync(),
        );

        assert!(matches!(
            c.silu_forward(&x2_bad_h),
            Err(OjasError::NonFinite { .. })
        ));
        expect_non_finite(
            &format!("silu_forward({tag})"),
            m.silu_forward(&x2_bad_m),
            || m.sync(),
        );

        assert!(matches!(
            c.silu_backward(&x2_bad_h, &x2_ok_h),
            Err(OjasError::NonFinite { .. })
        ));
        expect_non_finite(
            &format!("silu_backward({tag})"),
            m.silu_backward(&x2_bad_m, &x2_ok_m),
            || m.sync(),
        );

        assert!(matches!(
            c.mul_forward(&x2_bad_h, &x2_ok_h),
            Err(OjasError::NonFinite { .. })
        ));
        expect_non_finite(
            &format!("mul_forward({tag})"),
            m.mul_forward(&x2_bad_m, &x2_ok_m),
            || m.sync(),
        );

        assert!(matches!(
            c.residual_add_forward(&x2_bad_h, &x2_ok_h),
            Err(OjasError::NonFinite { .. })
        ));
        expect_non_finite(
            &format!("residual_add_forward({tag})"),
            m.residual_add_forward(&x2_bad_m, &x2_ok_m),
            || m.sync(),
        );

        assert!(matches!(
            c.scale_forward(&x2_bad_h, 2.0),
            Err(OjasError::NonFinite { .. })
        ));
        expect_non_finite(
            &format!("scale_forward({tag})"),
            m.scale_forward(&x2_bad_m, 2.0),
            || m.sync(),
        );

        // 18. adamw_step (transactional: leaves param, m1, m2 unmodified)
        let cfg = AdamWConfig {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            grad_scale: 1.0,
        };
        let p_init = host(&[1.0, -2.0, 3.0, 0.5], &[4]);
        let m1_init = host(&[0.1, 0.2, 0.3, 0.4], &[4]);
        let m2_init = host(&[0.01, 0.02, 0.03, 0.04], &[4]);
        let g_bad_h = host(&[0.5, bad, -0.5, 0.25], &[4]);

        let mut p_c = host(p_init.f32_slice().unwrap(), &[4]);
        let mut m1_c = host(m1_init.f32_slice().unwrap(), &[4]);
        let mut m2_c = host(m2_init.f32_slice().unwrap(), &[4]);
        assert!(matches!(
            c.adamw_step(&mut p_c, &g_bad_h, &mut m1_c, &mut m2_c, 1, cfg),
            Err(OjasError::NonFinite { .. })
        ));
        assert_eq!(
            bits(p_c.f32_slice().unwrap()),
            bits(p_init.f32_slice().unwrap())
        );
        assert_eq!(
            bits(m1_c.f32_slice().unwrap()),
            bits(m1_init.f32_slice().unwrap())
        );
        assert_eq!(
            bits(m2_c.f32_slice().unwrap()),
            bits(m2_init.f32_slice().unwrap())
        );

        let mut p_m = up(&m, &p_init);
        let g_bad_m = up(&m, &g_bad_h);
        let mut m1_m = up(&m, &m1_init);
        let mut m2_m = up(&m, &m2_init);
        expect_non_finite(
            &format!("adamw_step({tag})"),
            m.adamw_step(&mut p_m, &g_bad_m, &mut m1_m, &mut m2_m, 1, cfg),
            || m.sync(),
        );
        assert_eq!(bits(&down(&p_m)), bits(p_init.f32_slice().unwrap()));
        assert_eq!(bits(&down(&m1_m)), bits(m1_init.f32_slice().unwrap()));
        assert_eq!(bits(&down(&m2_m)), bits(m2_init.f32_slice().unwrap()));
    }

    // Output overflow check: finite inputs whose product overflows to +Inf.
    let big_h = host(&[f32::MAX, 1.0, 1.0, 1.0], &[4]);
    let big_m = up(&m, &big_h);
    assert!(matches!(
        c.scale_forward(&big_h, 2.0),
        Err(OjasError::NonFinite { .. })
    ));
    expect_non_finite(
        "scale_forward(overflow)",
        m.scale_forward(&big_m, 2.0),
        || m.sync(),
    );
}

#[test]
fn metal_exact_refuses_strided_broadcast_and_f16_pointwise_and_backward() {
    let fast: MetalBackend = metal();
    let exact = fast.clone().with_numerics(Numerics::Exact);

    let base_h = rand(&[4, 3], 30, 1.0);
    let base_d = up(&exact, &base_h);
    let strided_d = base_d.view(&[3, 4], &[1, 3], 0).unwrap();
    assert!(!strided_d.is_contiguous().unwrap());

    let contig_d = up(&exact, &rand(&[3, 4], 31, 1.0));
    let bcast_d = up(&exact, &rand(&[1, 4], 32, 1.0));
    let f16_d = fast.fill(&[3, 4], DType::F16, 0.5).unwrap();

    // Non-contiguous F32 inputs fail closed under Exact.
    assert!(matches!(
        exact.relu_forward(&strided_d),
        Err(OjasError::Unsupported {
            op: "relu_forward",
            ..
        })
    ));
    assert!(matches!(
        exact.sigmoid_forward(&strided_d),
        Err(OjasError::Unsupported {
            op: "sigmoid_forward",
            ..
        })
    ));
    assert!(matches!(
        exact.silu_forward(&strided_d),
        Err(OjasError::Unsupported {
            op: "silu_forward",
            ..
        })
    ));
    assert!(matches!(
        exact.mul_forward(&strided_d, &contig_d),
        Err(OjasError::Unsupported {
            op: "mul_forward",
            ..
        })
    ));
    assert!(matches!(
        exact.residual_add_forward(&strided_d, &contig_d),
        Err(OjasError::Unsupported {
            op: "residual_add_forward",
            ..
        })
    ));
    assert!(matches!(
        exact.scale_forward(&strided_d, 2.0),
        Err(OjasError::Unsupported {
            op: "scale_forward",
            ..
        })
    ));

    // F16 inputs fail closed under Exact.
    assert!(matches!(
        exact.relu_forward(&f16_d),
        Err(OjasError::Unsupported {
            op: "relu_forward",
            ..
        })
    ));
    assert!(matches!(
        exact.sigmoid_forward(&f16_d),
        Err(OjasError::Unsupported {
            op: "sigmoid_forward",
            ..
        })
    ));
    assert!(matches!(
        exact.silu_forward(&f16_d),
        Err(OjasError::Unsupported {
            op: "silu_forward",
            ..
        })
    ));
    assert!(matches!(
        exact.mul_forward(&f16_d, &f16_d),
        Err(OjasError::Unsupported {
            op: "mul_forward",
            ..
        })
    ));
    assert!(matches!(
        exact.residual_add_forward(&f16_d, &f16_d),
        Err(OjasError::Unsupported {
            op: "residual_add_forward",
            ..
        })
    ));
    assert!(matches!(
        exact.scale_forward(&f16_d, 2.0),
        Err(OjasError::Unsupported {
            op: "scale_forward",
            ..
        })
    ));

    // Non-contiguous / broadcasted backward ops fail closed under Exact.
    assert!(matches!(
        exact.mul_backward(&contig_d, &bcast_d, &contig_d),
        Err(OjasError::Unsupported { .. })
    ));
    assert!(matches!(
        exact.mul_backward(&strided_d, &contig_d, &contig_d),
        Err(OjasError::Unsupported { .. })
    ));
    assert!(matches!(
        exact.residual_add_backward(&contig_d, &bcast_d, &contig_d),
        Err(OjasError::Unsupported { .. })
    ));
    assert!(matches!(
        exact.residual_add_backward(&strided_d, &contig_d, &contig_d),
        Err(OjasError::Unsupported { .. })
    ));

    // Numerics::Fast continues to execute strided and F16 paths cleanly.
    let _: Vec<f32> = down(&fast.sigmoid_forward(&strided_d).unwrap());
    let _: Vec<f32> = down(&fast.sigmoid_forward(&f16_d).unwrap());
}
