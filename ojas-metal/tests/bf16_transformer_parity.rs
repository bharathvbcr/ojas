//! End-to-end numerical parity tests for native BF16 Transformer kernels
//! on `MetalBackend` against `ojas_cpu::CpuBackend` (`Numerics::Exact`).
#![cfg(target_os = "macos")]

mod common;

use common::{cpu, host, metal, ok, up, values, GIB};
use ojas_core::{
    bf16_to_f32, f32_to_bf16, BackendCore, BackendFloat, BackendModule, Budget, DType, Numerics,
    OjasError, Tensor,
};
use ojas_metal::MetalBackend;

fn host_bf16(vals: &[f32], shape: &[usize]) -> Tensor {
    let bits: Vec<u16> = vals.iter().map(|&v| f32_to_bf16(v)).collect();
    ok(
        "host_bf16",
        Tensor::from_bf16_bits(&bits, shape, &Budget::new(GIB)),
    )
}

fn read_bf16_as_f32(m: &MetalBackend, t: &Tensor) -> Vec<f32> {
    assert_eq!(t.dtype(), DType::Bf16);
    ok("sync", m.sync());
    let h = ok("download", t.to_host(&Budget::new(GIB)));
    ok("bf16_slice", h.bf16_slice())
        .iter()
        .map(|&b| bf16_to_f32(b))
        .collect()
}

fn cpu_bf16_as_f32(t: &Tensor) -> Vec<f32> {
    assert_eq!(t.dtype(), DType::Bf16);
    ok("bf16_slice", t.bf16_slice())
        .iter()
        .map(|&b| bf16_to_f32(b))
        .collect()
}

fn assert_close(label: &str, got: &[f32], want: &[f32], atol: f32, rtol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            a.is_finite() && b.is_finite(),
            "{label}[{i}]: non-finite got={a} want={b}"
        );
        let diff = (a - b).abs();
        let tol = atol + rtol * b.abs();
        assert!(
            diff <= tol,
            "{label}[{i}]: got={a} want={b} diff={diff} tol={tol}"
        );
    }
}

#[test]
fn bf16_silu_and_swiglu_parity() {
    let c = cpu();
    let m = metal();

    for &n in &[7usize, 32, 257] {
        let x_h = host_bf16(&values(n, 100, 1.0), &[n]);
        let u_h = host_bf16(&values(n, 101, 1.0), &[n]);
        let gy_h = host_bf16(&values(n, 102, 1.0), &[n]);

        let x_m = up(&m, &x_h);
        let u_m = up(&m, &u_h);
        let gy_m = up(&m, &gy_h);

        let y_c = ok("cpu silu", c.silu_forward(&x_h));
        let y_m = ok("metal silu", m.silu_forward(&x_m));
        assert_close(
            "silu_fwd",
            &read_bf16_as_f32(&m, &y_m),
            &cpu_bf16_as_f32(&y_c),
            1e-2,
            1e-2,
        );

        let gx_c = ok("cpu silu bwd", c.silu_backward(&x_h, &gy_h));
        let gx_m = ok("metal silu bwd", m.silu_backward(&x_m, &gy_m));
        assert_close(
            "silu_bwd",
            &read_bf16_as_f32(&m, &gx_m),
            &cpu_bf16_as_f32(&gx_c),
            1e-2,
            1e-2,
        );

        let sy_c = ok("cpu swiglu", c.swiglu_forward(&x_h, &u_h));
        let sy_m = ok("metal swiglu", m.swiglu_forward(&x_m, &u_m));
        assert_close(
            "swiglu_fwd",
            &read_bf16_as_f32(&m, &sy_m),
            &cpu_bf16_as_f32(&sy_c),
            1e-2,
            1e-2,
        );

        let (gg_c, gu_c) = ok("cpu swiglu bwd", c.swiglu_backward(&x_h, &u_h, &gy_h));
        let (gg_m, gu_m) = ok("metal swiglu bwd", m.swiglu_backward(&x_m, &u_m, &gy_m));
        assert_close(
            "swiglu_bwd_gate",
            &read_bf16_as_f32(&m, &gg_m),
            &cpu_bf16_as_f32(&gg_c),
            1e-2,
            1e-2,
        );
        assert_close(
            "swiglu_bwd_up",
            &read_bf16_as_f32(&m, &gu_m),
            &cpu_bf16_as_f32(&gu_c),
            1e-2,
            1e-2,
        );
    }
}

#[test]
fn bf16_rope_variants_parity() {
    let c = cpu();
    let m = metal();

    for &(b, t, h, d) in &[(2usize, 3, 2, 6), (2, 4, 3, 16)] {
        let x_h = host_bf16(&values(b * t * h * d, 200, 1.0), &[b, t, h, d]);
        let gy_h = host_bf16(&values(b * t * h * d, 201, 1.0), &[b, t, h, d]);
        let cos_h = host(&values(t * d, 202, 1.0), &[t, d]);
        let sin_h = host(&values(t * d, 203, 1.0), &[t, d]);

        let (x_m, gy_m, cos_m, sin_m) =
            (up(&m, &x_h), up(&m, &gy_h), up(&m, &cos_h), up(&m, &sin_h));

        let yf_c = ok(
            "cpu rope half fwd",
            c.rope_half_split_forward(&x_h, &cos_h, &sin_h),
        );
        let yf_m = ok(
            "metal rope half fwd",
            m.rope_half_split_forward(&x_m, &cos_m, &sin_m),
        );
        assert_close(
            "rope_half_fwd",
            &read_bf16_as_f32(&m, &yf_m),
            &cpu_bf16_as_f32(&yf_c),
            1e-2,
            1e-2,
        );

        let yb_c = ok(
            "cpu rope half bwd",
            c.rope_half_split_backward(&gy_h, &cos_h, &sin_h),
        );
        let yb_m = ok(
            "metal rope half bwd",
            m.rope_half_split_backward(&gy_m, &cos_m, &sin_m),
        );
        assert_close(
            "rope_half_bwd",
            &read_bf16_as_f32(&m, &yb_m),
            &cpu_bf16_as_f32(&yb_c),
            1e-2,
            1e-2,
        );
    }

    for &(b, t, h, d, r) in &[(2usize, 3, 2, 7, 4), (2, 4, 2, 16, 8)] {
        let x_h = host_bf16(&values(b * t * h * d, 210, 1.0), &[b, t, h, d]);
        let gy_h = host_bf16(&values(b * t * h * d, 211, 1.0), &[b, t, h, d]);
        let cos_h = host(&values(t * r, 212, 1.0), &[t, r]);
        let sin_h = host(&values(t * r, 213, 1.0), &[t, r]);

        let (x_m, gy_m, cos_m, sin_m) =
            (up(&m, &x_h), up(&m, &gy_h), up(&m, &cos_h), up(&m, &sin_h));

        let yf_c = ok(
            "cpu rope partial fwd",
            c.rope_partial_forward(&x_h, &cos_h, &sin_h),
        );
        let yf_m = ok(
            "metal rope partial fwd",
            m.rope_partial_forward(&x_m, &cos_m, &sin_m),
        );
        assert_close(
            "rope_partial_fwd",
            &read_bf16_as_f32(&m, &yf_m),
            &cpu_bf16_as_f32(&yf_c),
            1e-2,
            1e-2,
        );

        let yb_c = ok(
            "cpu rope partial bwd",
            c.rope_partial_backward(&gy_h, &cos_h, &sin_h),
        );
        let yb_m = ok(
            "metal rope partial bwd",
            m.rope_partial_backward(&gy_m, &cos_m, &sin_m),
        );
        assert_close(
            "rope_partial_bwd",
            &read_bf16_as_f32(&m, &yb_m),
            &cpu_bf16_as_f32(&yb_c),
            1e-2,
            1e-2,
        );
    }

    for &(b, t, h, d) in &[(2usize, 3, 2, 6), (2, 4, 2, 16)] {
        let half = d / 2;
        let x_h = host_bf16(&values(b * t * h * d, 220, 1.0), &[b, t, h, d]);
        let gy_h = host_bf16(&values(b * t * h * d, 221, 1.0), &[b, t, h, d]);
        let cos_h = host(&values(t * half, 222, 1.0), &[t, half]);
        let sin_h = host(&values(t * half, 223, 1.0), &[t, half]);

        let (x_m, gy_m, cos_m, sin_m) =
            (up(&m, &x_h), up(&m, &gy_h), up(&m, &cos_h), up(&m, &sin_h));

        let yf_c = ok(
            "cpu rope int fwd",
            c.rope_interleaved_forward(&x_h, &cos_h, &sin_h),
        );
        let yf_m = ok(
            "metal rope int fwd",
            m.rope_interleaved_forward(&x_m, &cos_m, &sin_m),
        );
        assert_close(
            "rope_interleaved_fwd",
            &read_bf16_as_f32(&m, &yf_m),
            &cpu_bf16_as_f32(&yf_c),
            1e-2,
            1e-2,
        );

        let yb_c = ok(
            "cpu rope int bwd",
            c.rope_interleaved_backward(&gy_h, &cos_h, &sin_h),
        );
        let yb_m = ok(
            "metal rope int bwd",
            m.rope_interleaved_backward(&gy_m, &cos_m, &sin_m),
        );
        assert_close(
            "rope_interleaved_bwd",
            &read_bf16_as_f32(&m, &yb_m),
            &cpu_bf16_as_f32(&yb_c),
            1e-2,
            1e-2,
        );
    }
}

#[test]
fn bf16_norms_and_permute_parity() {
    let c = cpu();
    let m = metal();
    let eps = 1e-5;

    for &(rows, dim) in &[(5usize, 7usize), (8, 32)] {
        let x_h = host_bf16(&values(rows * dim, 300, 1.0), &[rows, dim]);
        let z_h = host_bf16(&values(rows * dim, 301, 1.0), &[rows, dim]);
        let w_h = host_bf16(&values(dim, 302, 1.0), &[dim]);
        let b_h = host_bf16(&values(dim, 303, 1.0), &[dim]);
        let gy_h = host_bf16(&values(rows * dim, 304, 1.0), &[rows, dim]);

        let (x_m, z_m, w_m, b_m, gy_m) = (
            up(&m, &x_h),
            up(&m, &z_h),
            up(&m, &w_h),
            up(&m, &b_h),
            up(&m, &gy_h),
        );

        // Permute
        let p_c = ok("cpu permute", c.permute(&x_h, &[1, 0]));
        let p_m = ok("metal permute", m.permute(&x_m, &[1, 0]));
        assert_close(
            "permute",
            &read_bf16_as_f32(&m, &p_m),
            &cpu_bf16_as_f32(&p_c),
            0.0,
            0.0,
        );

        // RMSNorm
        let rms_c = ok("cpu rms", c.rms_norm_forward(&x_h, &w_h, eps));
        let rms_m = ok("metal rms", m.rms_norm_forward(&x_m, &w_m, eps));
        assert_close(
            "rms_fwd",
            &read_bf16_as_f32(&m, &rms_m),
            &cpu_bf16_as_f32(&rms_c),
            1.5e-2,
            1.5e-2,
        );

        let (rgx_c, rgw_c) = ok("cpu rms bwd", c.rms_norm_backward(&x_h, &w_h, &gy_h, eps));
        let (rgx_m, rgw_m) = ok("metal rms bwd", m.rms_norm_backward(&x_m, &w_m, &gy_m, eps));
        assert_close(
            "rms_bwd_dx",
            &read_bf16_as_f32(&m, &rgx_m),
            &cpu_bf16_as_f32(&rgx_c),
            2e-2,
            2e-2,
        );
        assert_close(
            "rms_bwd_dw",
            &read_bf16_as_f32(&m, &rgw_m),
            &cpu_bf16_as_f32(&rgw_c),
            2e-2,
            2e-2,
        );

        // rms_qkv_norm_forward
        let (qn_c, kn_c, vn_c) = ok(
            "cpu qkv norm",
            c.rms_qkv_norm_forward(&x_h, &z_h, &gy_h, Some(&w_h), None, eps),
        );
        let (qn_m, kn_m, vn_m) = ok(
            "metal qkv norm",
            m.rms_qkv_norm_forward(&x_m, &z_m, &gy_m, Some(&w_m), None, eps),
        );
        assert_close(
            "qkv_q",
            &read_bf16_as_f32(&m, &qn_m),
            &cpu_bf16_as_f32(&qn_c),
            1.5e-2,
            1.5e-2,
        );
        assert_close(
            "qkv_k",
            &read_bf16_as_f32(&m, &kn_m),
            &cpu_bf16_as_f32(&kn_c),
            1.5e-2,
            1.5e-2,
        );
        assert_close(
            "qkv_v",
            &read_bf16_as_f32(&m, &vn_m),
            &cpu_bf16_as_f32(&vn_c),
            1.5e-2,
            1.5e-2,
        );

        // Gated RMSNorm
        let grms_c = ok("cpu grms", c.gated_rms_norm_forward(&x_h, &z_h, &w_h, eps));
        let grms_m = ok(
            "metal grms",
            m.gated_rms_norm_forward(&x_m, &z_m, &w_m, eps),
        );
        assert_close(
            "gated_rms_fwd",
            &read_bf16_as_f32(&m, &grms_m),
            &cpu_bf16_as_f32(&grms_c),
            1.5e-2,
            1.5e-2,
        );

        let gg_c = ok(
            "cpu grms bwd",
            c.gated_rms_norm_backward(&x_h, &z_h, &w_h, &gy_h, eps),
        );
        let gg_m = ok(
            "metal grms bwd",
            m.gated_rms_norm_backward(&x_m, &z_m, &w_m, &gy_m, eps),
        );
        assert_close(
            "gated_rms_bwd_dx",
            &read_bf16_as_f32(&m, &gg_m.input),
            &cpu_bf16_as_f32(&gg_c.input),
            2e-2,
            2e-2,
        );
        assert_close(
            "gated_rms_bwd_dz",
            &read_bf16_as_f32(&m, &gg_m.gate),
            &cpu_bf16_as_f32(&gg_c.gate),
            2e-2,
            2e-2,
        );
        assert_close(
            "gated_rms_bwd_dw",
            &read_bf16_as_f32(&m, &gg_m.weight),
            &cpu_bf16_as_f32(&gg_c.weight),
            2e-2,
            2e-2,
        );

        // LayerNorm
        let ln_c = ok("cpu ln", c.layer_norm_forward(&x_h, &w_h, &b_h, eps));
        let ln_m = ok("metal ln", m.layer_norm_forward(&x_m, &w_m, &b_m, eps));
        assert_close(
            "ln_fwd",
            &read_bf16_as_f32(&m, &ln_m),
            &cpu_bf16_as_f32(&ln_c),
            1.5e-2,
            1.5e-2,
        );

        let lg_c = ok(
            "cpu ln bwd",
            c.layer_norm_backward(&x_h, &w_h, &b_h, &gy_h, eps),
        );
        let lg_m = ok(
            "metal ln bwd",
            m.layer_norm_backward(&x_m, &w_m, &b_m, &gy_m, eps),
        );
        assert_close(
            "ln_bwd_dx",
            &read_bf16_as_f32(&m, &lg_m.input),
            &cpu_bf16_as_f32(&lg_c.input),
            2e-2,
            2e-2,
        );
        assert_close(
            "ln_bwd_dw",
            &read_bf16_as_f32(&m, &lg_m.weight),
            &cpu_bf16_as_f32(&lg_c.weight),
            2e-2,
            2e-2,
        );
        assert_close(
            "ln_bwd_db",
            &read_bf16_as_f32(&m, &lg_m.bias),
            &cpu_bf16_as_f32(&lg_c.bias),
            2e-2,
            2e-2,
        );
    }
}

#[test]
fn bf16_exact_numerics_fails_closed() {
    let m = metal().with_numerics(Numerics::Exact);
    let x = up(&m, &host_bf16(&values(16, 500, 1.0), &[2, 8]));
    let w = up(&m, &host_bf16(&values(8, 501, 1.0), &[8]));
    let gy = up(&m, &host_bf16(&values(16, 502, 1.0), &[2, 8]));

    assert!(matches!(
        m.rms_norm_forward(&x, &w, 1e-5),
        Err(OjasError::Unsupported { .. })
    ));
    assert!(matches!(
        m.rms_norm_backward(&x, &w, &gy, 1e-5),
        Err(OjasError::Unsupported { .. })
    ));
    assert!(matches!(
        m.silu_forward(&x),
        Err(OjasError::Unsupported { .. })
    ));
    assert!(matches!(
        m.silu_backward(&x, &gy),
        Err(OjasError::Unsupported { .. })
    ));
}
