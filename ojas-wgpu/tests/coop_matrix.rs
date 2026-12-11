//! Cooperative-matrix capability probing, WGSL -> MSL/SPIR-V lowering validation,
//! automatic portable fallback, and zero-widening BF16 dispatch tests.

mod common;

use common::{data, fresh, host_budget};
use ojas_core::{BackendCore, BackendModule, Budget, DType, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_kernels::{coop_attention_tiles, wgsl_module, WgslModule};
use ojas_wgpu::{select_cooperative_matrix, CooperativeMatrixSupport, WgpuBackend, WgpuContext};

fn prop(
    m: u32,
    n: u32,
    k: u32,
    ab: wgpu::CooperativeScalarType,
    cr: wgpu::CooperativeScalarType,
) -> wgpu::CooperativeMatrixProperties {
    wgpu::CooperativeMatrixProperties {
        m_size: m,
        n_size: n,
        k_size: k,
        ab_type: ab,
        cr_type: cr,
        saturating_accumulation: false,
    }
}

#[test]
fn select_cooperative_matrix_enforces_feature_and_8x8x8_f32_config() {
    use wgpu::{CooperativeScalarType as S, Features};
    let f32_8 = prop(8, 8, 8, S::F32, S::F32);
    let f16_f32_8 = prop(8, 8, 8, S::F16, S::F32);
    let f16_16 = prop(16, 16, 16, S::F16, S::F32);
    let f32_16 = prop(16, 16, 16, S::F32, S::F32);

    // Feature absent -> always None even if properties contain 8x8x8 f32.
    assert_eq!(select_cooperative_matrix(Features::empty(), &[f32_8]), None);
    // Feature present, empty properties -> None.
    assert_eq!(
        select_cooperative_matrix(Features::EXPERIMENTAL_COOPERATIVE_MATRIX, &[]),
        None
    );
    // Non-8x8x8 or f16-only configurations -> None (falls back to portable).
    assert_eq!(
        select_cooperative_matrix(
            Features::EXPERIMENTAL_COOPERATIVE_MATRIX,
            &[f16_16, f32_16, f16_f32_8]
        ),
        None
    );
    // 8x8x8 f32 without f16->f32.
    assert_eq!(
        select_cooperative_matrix(Features::EXPERIMENTAL_COOPERATIVE_MATRIX, &[f32_8]),
        Some(CooperativeMatrixSupport {
            m_size: 8,
            n_size: 8,
            k_size: 8,
            has_f16_f32: false,
        })
    );
    // Apple M5 Pro style: 8x8x8 f32 + f16->f32.
    assert_eq!(
        select_cooperative_matrix(
            Features::EXPERIMENTAL_COOPERATIVE_MATRIX,
            &[f16_f32_8, f32_8]
        ),
        Some(CooperativeMatrixSupport {
            m_size: 8,
            n_size: 8,
            k_size: 8,
            has_f16_f32: true,
        })
    );
}

/// Parse, validate with `COOPERATIVE_MATRIX`, and lower `src` to both Metal MSL
/// (v2.3+, simdgroup_matrix) and Vulkan SPIR-V (`SPV_KHR_cooperative_matrix`).
fn validate_and_lower_coop_wgsl(label: &str, src: &str) {
    use wgpu::naga::{back, front::wgsl, valid};

    let module = wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("{label}: WGSL parse failed:\n{}", e.emit_to_string(src)));
    let info = valid::Validator::new(
        valid::ValidationFlags::all(),
        valid::Capabilities::COOPERATIVE_MATRIX,
    )
    .validate(&module)
    .unwrap_or_else(|e| {
        panic!(
            "{label}: naga validation failed:\n{}",
            e.emit_to_string(src)
        )
    });

    // Metal MSL 2.3+ (Apple Silicon simdgroup_matrix), enabled on Apple hosts.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        let msl_opts = back::msl::Options {
            lang_version: (2, 3),
            ..Default::default()
        };
        let (msl, _) = back::msl::write_string(
            &module,
            &info,
            &msl_opts,
            &back::msl::PipelineOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{label}: MSL lowering failed: {e:?}"));
        assert!(
            msl.contains("simdgroup_multiply_accumulate"),
            "{label}: expected simdgroup_multiply_accumulate in MSL output"
        );
    }

    // Vulkan SPIR-V (VK_KHR_cooperative_matrix).
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let spv_opts = back::spv::Options {
            lang_version: (1, 6),
            capabilities: None,
            ..Default::default()
        };
        let words = back::spv::write_vec(&module, &info, &spv_opts, None)
            .unwrap_or_else(|e| panic!("{label}: SPIR-V lowering failed: {e:?}"));
        assert!(!words.is_empty(), "{label}: empty SPIR-V output");
    }
}

#[test]
fn coop_gemm_and_attention_wgsl_validate_and_lower_to_msl_and_spirv() {
    let gemm_src = wgsl_module(WgslModule::GemmCoop).expect("GemmCoop source");
    validate_and_lower_coop_wgsl("GemmCoop", &gemm_src);

    for d in [16u32, 32, 64, 128, 256] {
        for cap in [16 * 1024u32, 32 * 1024] {
            if let Some(tiles) = coop_attention_tiles(d, cap) {
                assert!(
                    tiles.shared_bytes <= cap,
                    "D={d} cap={cap}: shared_bytes {} exceeds cap",
                    tiles.shared_bytes
                );
                let src = wgsl_module(WgslModule::AttentionCoop(tiles)).expect("AttentionCoop");
                validate_and_lower_coop_wgsl(&format!("AttentionCoop(D={d}, cap={cap})"), &src);
            }
        }
    }
}

#[test]
fn default_or_unsupported_adapter_falls_back_to_portable_kernels() {
    let _ctx = WgpuContext::open().expect("wgpu adapter");
    #[cfg(not(feature = "cooperative-matrix"))]
    assert_eq!(
        _ctx.cooperative_matrix(),
        None,
        "default build must not enable cooperative-matrix"
    );

    // Even with the feature on, capping shared memory below COOP_GEMM_SHARED_BYTES
    // forces fallback to portable GEMM and attention kernels.
    let small = wgpu::Limits {
        max_compute_workgroup_storage_size: 16 * 1024,
        ..Default::default()
    };
    let capped_ctx = WgpuContext::open_capped(&small).expect("capped wgpu adapter");
    let g = WgpuBackend::with_context(capped_ctx, Budget::new(256 << 20));
    let c = CpuBackend::new(host_budget().clone());

    // Linear forward + backward (F32 and BF16) must match CPU.
    let x = Tensor::from_f32(&data(401, 37 * 29), &[37, 29], host_budget()).unwrap();
    let w = Tensor::from_f32(&data(402, 41 * 29), &[41, 29], host_budget()).unwrap();
    let gy = Tensor::from_f32(&data(403, 37 * 41), &[37, 41], host_budget()).unwrap();

    let cy = c.linear_forward(&x, &w).unwrap();
    let (cgx, cgw) = c.linear_backward(&x, &w, &gy).unwrap();

    let (dx, dw, dgy) = (
        g.upload(&x).unwrap(),
        g.upload(&w).unwrap(),
        g.upload(&gy).unwrap(),
    );
    let y = g.download(&g.linear_forward(&dx, &dw).unwrap()).unwrap();
    let (gx, gw) = g.linear_backward(&dx, &dw, &dgy).unwrap();
    let (gx, gw) = (g.download(&gx).unwrap(), g.download(&gw).unwrap());

    for (name, got, want) in [
        ("y", y.to_f32_vec().unwrap(), cy.to_f32_vec().unwrap()),
        ("gx", gx.to_f32_vec().unwrap(), cgx.to_f32_vec().unwrap()),
        ("gw", gw.to_f32_vec().unwrap(), cgw.to_f32_vec().unwrap()),
    ] {
        let max_err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err <= 1e-4, "{name}: max_err={max_err}");
    }

    // Causal SDPA forward + backward (GQA + window) must match CPU.
    let q = Tensor::from_f32(&data(404, 4 * 25 * 48), &[1, 4, 25, 48], host_budget()).unwrap();
    let k = Tensor::from_f32(&data(405, 2 * 25 * 48), &[1, 2, 25, 48], host_budget()).unwrap();
    let v = Tensor::from_f32(&data(406, 2 * 25 * 48), &[1, 2, 25, 48], host_budget()).unwrap();
    let go = Tensor::from_f32(&data(407, 4 * 25 * 48), &[1, 4, 25, 48], host_budget()).unwrap();

    let (co, cl) = c.causal_sdpa_forward(&q, &k, &v, Some(9)).unwrap();
    let (cdq, cdk, cdv) = c
        .causal_sdpa_backward(&q, &k, &v, &co, &cl, &go, Some(9))
        .unwrap();

    let (dq, dk, dv, dgo) = (
        g.upload(&q).unwrap(),
        g.upload(&k).unwrap(),
        g.upload(&v).unwrap(),
        g.upload(&go).unwrap(),
    );
    let (o, lse) = g.causal_sdpa_forward(&dq, &dk, &dv, Some(9)).unwrap();
    let (gdq, gdk, gdv) = g
        .causal_sdpa_backward(&dq, &dk, &dv, &o, &lse, &dgo, Some(9))
        .unwrap();
    for (name, got, want) in [
        ("o", g.download(&o).unwrap(), co),
        ("dq", g.download(&gdq).unwrap(), cdq),
        ("dk", g.download(&gdk).unwrap(), cdk),
        ("dv", g.download(&gdv).unwrap(), cdv),
    ] {
        let max_err = got
            .to_f32_vec()
            .unwrap()
            .iter()
            .zip(want.to_f32_vec().unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err <= 1e-4, "{name}: max_err={max_err}");
    }
}

#[test]
fn coop_bf16_dispatches_skip_widen_and_report_nonfinite_when_active() {
    let g = fresh();
    if g.context().cooperative_matrix().is_none() {
        eprintln!(
            "adapter {} does not expose 8x8x8 f32 cooperative matrices (or feature off); \
             skipping live coop-matrix dispatch assertions",
            g.context().adapter_name()
        );
        return;
    }

    // Warm up pipelines once so compile counts don't affect dispatch assertions.
    let x = g
        .to_bf16(
            &g.upload(&Tensor::from_f32(&data(501, 64 * 64), &[64, 64], host_budget()).unwrap())
                .unwrap(),
        )
        .unwrap();
    let w = g
        .to_bf16(
            &g.upload(&Tensor::from_f32(&data(502, 64 * 64), &[64, 64], host_budget()).unwrap())
                .unwrap(),
        )
        .unwrap();
    let gy = g
        .to_bf16(
            &g.upload(&Tensor::from_f32(&data(503, 64 * 64), &[64, 64], host_budget()).unwrap())
                .unwrap(),
        )
        .unwrap();
    assert_eq!(x.dtype(), DType::Bf16);
    g.sync().unwrap();

    // Linear forward BF16: must be 1 dispatch (no WIDEN_BF16).
    let before = g.context().stats().dispatches;
    let _y = g.linear_forward(&x, &w).unwrap();
    let after = g.context().stats().dispatches;
    assert_eq!(
        after - before,
        1,
        "BF16 linear_forward on coop path must not dispatch WIDEN_BF16"
    );

    // Linear backward BF16: must be 2 dispatches (dX and dW, no WIDEN_BF16).
    let before = g.context().stats().dispatches;
    let (_gx, _gw) = g.linear_backward(&x, &w, &gy).unwrap();
    let after = g.context().stats().dispatches;
    assert_eq!(
        after - before,
        2,
        "BF16 linear_backward on coop path must not dispatch WIDEN_BF16"
    );

    // SDPA forward + backward BF16: 1 dispatch fwd, 3 dispatches bwd (no WIDEN_BF16).
    let mk = |seed| {
        let t = Tensor::from_f32(&data(seed, 2 * 32 * 64), &[1, 2, 32, 64], host_budget()).unwrap();
        g.to_bf16(&g.upload(&t).unwrap()).unwrap()
    };
    let (q, k, v, dgo) = (mk(510), mk(511), mk(512), mk(513));
    g.sync().unwrap();

    let before = g.context().stats().dispatches;
    let (o, lse) = g.causal_sdpa_forward(&q, &k, &v, None).unwrap();
    let after = g.context().stats().dispatches;
    assert_eq!(
        after - before,
        1,
        "BF16 causal_sdpa_forward on coop path must not dispatch WIDEN_BF16"
    );

    let o_bf16 = g.to_bf16(&o).unwrap();
    g.sync().unwrap();
    let before = g.context().stats().dispatches;
    let _ = g
        .causal_sdpa_backward(&q, &k, &v, &o_bf16, &lse, &dgo, None)
        .unwrap();
    let after = g.context().stats().dispatches;
    assert_eq!(
        after - before,
        3,
        "BF16 causal_sdpa_backward on coop path must not dispatch WIDEN_BF16"
    );

    // BF16 NaN fault reporting at sync().
    let mut bad = data(520, 16 * 16);
    bad[3] = f32::NAN;
    let bad_t = g
        .to_bf16(
            &g.upload(&Tensor::from_f32(&bad, &[16, 16], host_budget()).unwrap())
                .unwrap(),
        )
        .unwrap();
    let good_w = g
        .to_bf16(
            &g.upload(&Tensor::from_f32(&data(521, 16 * 16), &[16, 16], host_budget()).unwrap())
                .unwrap(),
        )
        .unwrap();
    let _ = g.linear_forward(&bad_t, &good_w).unwrap();
    assert!(matches!(
        g.sync(),
        Err(OjasError::NonFinite {
            op: "linear_forward"
        })
    ));
}
