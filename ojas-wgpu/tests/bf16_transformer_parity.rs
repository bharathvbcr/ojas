//! End-to-end numerical parity tests for the BF16 Transformer ops (staged
//! through the `F32` kernels) on `WgpuBackend` against `ojas_cpu::CpuBackend` (`Numerics::Exact`).

mod common;

use common::{data, fresh, host_budget};
use ojas_core::{
    bf16_to_f32, f32_to_bf16, BackendCore, BackendFloat, BackendModule, CeChunk, CeGrads, DType,
    Numerics, OjasError, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_wgpu::WgpuBackend;

fn host_bf16(vals: &[f32], shape: &[usize]) -> Tensor {
    let bits: Vec<u16> = vals.iter().map(|&v| f32_to_bf16(v)).collect();
    Tensor::from_bf16_bits(&bits, shape, host_budget()).unwrap()
}

fn host_f32(vals: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_f32(vals, shape, host_budget()).unwrap()
}

fn host_u32(vals: &[u32], shape: &[usize]) -> Tensor {
    Tensor::from_u32(vals, shape, host_budget()).unwrap()
}

fn up(g: &WgpuBackend, t: &Tensor) -> Tensor {
    g.upload(t).unwrap()
}

fn read_bf16_as_f32(g: &WgpuBackend, t: &Tensor) -> Vec<f32> {
    assert_eq!(t.dtype(), DType::Bf16);
    let host = g.download(t).unwrap();
    host.bf16_slice()
        .unwrap()
        .iter()
        .map(|&b| bf16_to_f32(b))
        .collect()
}

fn cpu_bf16_as_f32(t: &Tensor) -> Vec<f32> {
    assert_eq!(t.dtype(), DType::Bf16);
    t.bf16_slice()
        .unwrap()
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
    let cpu = CpuBackend::new(host_budget().clone());
    let gpu = fresh();

    for &n in &[7usize, 32, 257] {
        let x_h = host_bf16(&data(100, n), &[n]);
        let u_h = host_bf16(&data(101, n), &[n]);
        let gy_h = host_bf16(&data(102, n), &[n]);

        let x_g = up(&gpu, &x_h);
        let u_g = up(&gpu, &u_h);
        let gy_g = up(&gpu, &gy_h);

        let y_cpu = cpu.silu_forward(&x_h).unwrap();
        let y_gpu = gpu.silu_forward(&x_g).unwrap();
        assert_close(
            "silu_fwd",
            &read_bf16_as_f32(&gpu, &y_gpu),
            &cpu_bf16_as_f32(&y_cpu),
            1e-2,
            1e-2,
        );

        let gx_cpu = cpu.silu_backward(&x_h, &gy_h).unwrap();
        let gx_gpu = gpu.silu_backward(&x_g, &gy_g).unwrap();
        assert_close(
            "silu_bwd",
            &read_bf16_as_f32(&gpu, &gx_gpu),
            &cpu_bf16_as_f32(&gx_cpu),
            1e-2,
            1e-2,
        );

        let sy_cpu = cpu.swiglu_forward(&x_h, &u_h).unwrap();
        let sy_gpu = gpu.swiglu_forward(&x_g, &u_g).unwrap();
        assert_close(
            "swiglu_fwd",
            &read_bf16_as_f32(&gpu, &sy_gpu),
            &cpu_bf16_as_f32(&sy_cpu),
            1e-2,
            1e-2,
        );

        let (gg_cpu, gu_cpu) = cpu.swiglu_backward(&x_h, &u_h, &gy_h).unwrap();
        let (gg_gpu, gu_gpu) = gpu.swiglu_backward(&x_g, &u_g, &gy_g).unwrap();
        assert_close(
            "swiglu_bwd_gate",
            &read_bf16_as_f32(&gpu, &gg_gpu),
            &cpu_bf16_as_f32(&gg_cpu),
            1e-2,
            1e-2,
        );
        assert_close(
            "swiglu_bwd_up",
            &read_bf16_as_f32(&gpu, &gu_gpu),
            &cpu_bf16_as_f32(&gu_cpu),
            1e-2,
            1e-2,
        );
    }
}

#[test]
fn bf16_rope_variants_parity() {
    let cpu = CpuBackend::new(host_budget().clone());
    let gpu = fresh();

    // Half-split RoPE (including odd half = 3 with dim = 6)
    for &(b, t, h, d) in &[(2usize, 3, 2, 6), (2, 4, 3, 16)] {
        let x_h = host_bf16(&data(200, b * t * h * d), &[b, t, h, d]);
        let gy_h = host_bf16(&data(201, b * t * h * d), &[b, t, h, d]);
        let cos_h = host_f32(&data(202, t * d), &[t, d]);
        let sin_h = host_f32(&data(203, t * d), &[t, d]);

        let x_g = up(&gpu, &x_h);
        let gy_g = up(&gpu, &gy_h);
        let cos_g = up(&gpu, &cos_h);
        let sin_g = up(&gpu, &sin_h);

        let yf_c = cpu.rope_half_split_forward(&x_h, &cos_h, &sin_h).unwrap();
        let yf_g = gpu.rope_half_split_forward(&x_g, &cos_g, &sin_g).unwrap();
        assert_close(
            "rope_half_fwd",
            &read_bf16_as_f32(&gpu, &yf_g),
            &cpu_bf16_as_f32(&yf_c),
            1e-2,
            1e-2,
        );

        let yb_c = cpu.rope_half_split_backward(&gy_h, &cos_h, &sin_h).unwrap();
        let yb_g = gpu.rope_half_split_backward(&gy_g, &cos_g, &sin_g).unwrap();
        assert_close(
            "rope_half_bwd",
            &read_bf16_as_f32(&gpu, &yb_g),
            &cpu_bf16_as_f32(&yb_c),
            1e-2,
            1e-2,
        );
    }

    // Partial RoPE (including odd dim = 7, rotary = 4)
    for &(b, t, h, d, r) in &[(2usize, 3, 2, 7, 4), (2, 4, 2, 16, 8)] {
        let x_h = host_bf16(&data(210, b * t * h * d), &[b, t, h, d]);
        let gy_h = host_bf16(&data(211, b * t * h * d), &[b, t, h, d]);
        let cos_h = host_f32(&data(212, t * r), &[t, r]);
        let sin_h = host_f32(&data(213, t * r), &[t, r]);

        let x_g = up(&gpu, &x_h);
        let gy_g = up(&gpu, &gy_h);
        let cos_g = up(&gpu, &cos_h);
        let sin_g = up(&gpu, &sin_h);

        let yf_c = cpu.rope_partial_forward(&x_h, &cos_h, &sin_h).unwrap();
        let yf_g = gpu.rope_partial_forward(&x_g, &cos_g, &sin_g).unwrap();
        assert_close(
            "rope_partial_fwd",
            &read_bf16_as_f32(&gpu, &yf_g),
            &cpu_bf16_as_f32(&yf_c),
            1e-2,
            1e-2,
        );

        let yb_c = cpu.rope_partial_backward(&gy_h, &cos_h, &sin_h).unwrap();
        let yb_g = gpu.rope_partial_backward(&gy_g, &cos_g, &sin_g).unwrap();
        assert_close(
            "rope_partial_bwd",
            &read_bf16_as_f32(&gpu, &yb_g),
            &cpu_bf16_as_f32(&yb_c),
            1e-2,
            1e-2,
        );
    }

    // Interleaved RoPE
    for &(b, t, h, d) in &[(2usize, 3, 2, 6), (2, 4, 2, 16)] {
        let half = d / 2;
        let x_h = host_bf16(&data(220, b * t * h * d), &[b, t, h, d]);
        let gy_h = host_bf16(&data(221, b * t * h * d), &[b, t, h, d]);
        let cos_h = host_f32(&data(222, t * half), &[t, half]);
        let sin_h = host_f32(&data(223, t * half), &[t, half]);

        let x_g = up(&gpu, &x_h);
        let gy_g = up(&gpu, &gy_h);
        let cos_g = up(&gpu, &cos_h);
        let sin_g = up(&gpu, &sin_h);

        let yf_c = cpu.rope_interleaved_forward(&x_h, &cos_h, &sin_h).unwrap();
        let yf_g = gpu.rope_interleaved_forward(&x_g, &cos_g, &sin_g).unwrap();
        assert_close(
            "rope_interleaved_fwd",
            &read_bf16_as_f32(&gpu, &yf_g),
            &cpu_bf16_as_f32(&yf_c),
            1e-2,
            1e-2,
        );

        let yb_c = cpu
            .rope_interleaved_backward(&gy_h, &cos_h, &sin_h)
            .unwrap();
        let yb_g = gpu
            .rope_interleaved_backward(&gy_g, &cos_g, &sin_g)
            .unwrap();
        assert_close(
            "rope_interleaved_bwd",
            &read_bf16_as_f32(&gpu, &yb_g),
            &cpu_bf16_as_f32(&yb_c),
            1e-2,
            1e-2,
        );
    }
}

#[test]
fn bf16_norms_parity() {
    let cpu = CpuBackend::new(host_budget().clone());
    let gpu = fresh();
    let eps = 1e-5;

    for &(rows, dim) in &[(5usize, 7usize), (8, 32)] {
        let x_h = host_bf16(&data(300, rows * dim), &[rows, dim]);
        let z_h = host_bf16(&data(301, rows * dim), &[rows, dim]);
        let w_h = host_bf16(&data(302, dim), &[dim]);
        let b_h = host_bf16(&data(303, dim), &[dim]);
        let gy_h = host_bf16(&data(304, rows * dim), &[rows, dim]);

        let x_g = up(&gpu, &x_h);
        let z_g = up(&gpu, &z_h);
        let w_g = up(&gpu, &w_h);
        let b_g = up(&gpu, &b_h);
        let gy_g = up(&gpu, &gy_h);

        // RMSNorm
        let rms_c = cpu.rms_norm_forward(&x_h, &w_h, eps).unwrap();
        let rms_g = gpu.rms_norm_forward(&x_g, &w_g, eps).unwrap();
        assert_close(
            "rms_fwd",
            &read_bf16_as_f32(&gpu, &rms_g),
            &cpu_bf16_as_f32(&rms_c),
            1.5e-2,
            1.5e-2,
        );

        let (rgx_c, rgw_c) = cpu.rms_norm_backward(&x_h, &w_h, &gy_h, eps).unwrap();
        let (rgx_g, rgw_g) = gpu.rms_norm_backward(&x_g, &w_g, &gy_g, eps).unwrap();
        assert_close(
            "rms_bwd_dx",
            &read_bf16_as_f32(&gpu, &rgx_g),
            &cpu_bf16_as_f32(&rgx_c),
            2e-2,
            2e-2,
        );
        assert_close(
            "rms_bwd_dw",
            &read_bf16_as_f32(&gpu, &rgw_g),
            &cpu_bf16_as_f32(&rgw_c),
            2e-2,
            2e-2,
        );

        // Gated RMSNorm
        let grms_c = cpu.gated_rms_norm_forward(&x_h, &z_h, &w_h, eps).unwrap();
        let grms_g = gpu.gated_rms_norm_forward(&x_g, &z_g, &w_g, eps).unwrap();
        assert_close(
            "gated_rms_fwd",
            &read_bf16_as_f32(&gpu, &grms_g),
            &cpu_bf16_as_f32(&grms_c),
            1.5e-2,
            1.5e-2,
        );

        let gg_c = cpu
            .gated_rms_norm_backward(&x_h, &z_h, &w_h, &gy_h, eps)
            .unwrap();
        let gg_g = gpu
            .gated_rms_norm_backward(&x_g, &z_g, &w_g, &gy_g, eps)
            .unwrap();
        assert_close(
            "gated_rms_bwd_dx",
            &read_bf16_as_f32(&gpu, &gg_g.input),
            &cpu_bf16_as_f32(&gg_c.input),
            2e-2,
            2e-2,
        );
        assert_close(
            "gated_rms_bwd_dz",
            &read_bf16_as_f32(&gpu, &gg_g.gate),
            &cpu_bf16_as_f32(&gg_c.gate),
            2e-2,
            2e-2,
        );
        assert_close(
            "gated_rms_bwd_dw",
            &read_bf16_as_f32(&gpu, &gg_g.weight),
            &cpu_bf16_as_f32(&gg_c.weight),
            2e-2,
            2e-2,
        );

        // LayerNorm
        let ln_c = cpu.layer_norm_forward(&x_h, &w_h, &b_h, eps).unwrap();
        let ln_g = gpu.layer_norm_forward(&x_g, &w_g, &b_g, eps).unwrap();
        assert_close(
            "ln_fwd",
            &read_bf16_as_f32(&gpu, &ln_g),
            &cpu_bf16_as_f32(&ln_c),
            1.5e-2,
            1.5e-2,
        );

        let lg_c = cpu
            .layer_norm_backward(&x_h, &w_h, &b_h, &gy_h, eps)
            .unwrap();
        let lg_g = gpu
            .layer_norm_backward(&x_g, &w_g, &b_g, &gy_g, eps)
            .unwrap();
        assert_close(
            "ln_bwd_dx",
            &read_bf16_as_f32(&gpu, &lg_g.input),
            &cpu_bf16_as_f32(&lg_c.input),
            2e-2,
            2e-2,
        );
        assert_close(
            "ln_bwd_dw",
            &read_bf16_as_f32(&gpu, &lg_g.weight),
            &cpu_bf16_as_f32(&lg_c.weight),
            2e-2,
            2e-2,
        );
        assert_close(
            "ln_bwd_db",
            &read_bf16_as_f32(&gpu, &lg_g.bias),
            &cpu_bf16_as_f32(&lg_c.bias),
            2e-2,
            2e-2,
        );
    }
}

#[test]
fn bf16_embedding_and_linear_ce_parity() {
    let cpu = CpuBackend::new(host_budget().clone());
    let gpu = fresh();

    // Embedding (BF16 table -> F32 output)
    let (vocab, dim, tokens) = (17usize, 11usize, 9usize);
    let table_h = host_bf16(&data(400, vocab * dim), &[vocab, dim]);
    let ids_h = host_u32(&[0, 5, 16, 5, 2, 0, 11, 16, 3], &[tokens]);
    let gy_h = host_f32(&data(401, tokens * dim), &[tokens, dim]);

    let table_g = up(&gpu, &table_h);
    let ids_g = up(&gpu, &ids_h);
    let gy_g = up(&gpu, &gy_h);

    let ef_c = cpu.embedding_forward(&table_h, &ids_h).unwrap();
    let ef_g = gpu.embedding_forward(&table_g, &ids_g).unwrap();
    assert_eq!(ef_g.dtype(), DType::F32);
    assert_close(
        "embed_fwd",
        gpu.download(&ef_g).unwrap().f32_slice().unwrap(),
        ef_c.f32_slice().unwrap(),
        0.0,
        0.0,
    );

    let eb_c = cpu.embedding_backward(&table_h, &ids_h, &gy_h).unwrap();
    let eb_g = gpu.embedding_backward(&table_g, &ids_g, &gy_g).unwrap();
    assert_eq!(eb_g.dtype(), DType::F32);
    assert_close(
        "embed_bwd",
        gpu.download(&eb_g).unwrap().f32_slice().unwrap(),
        eb_c.f32_slice().unwrap(),
        1e-5,
        1e-5,
    );

    // linear_cross_entropy_mean (F32 input, BF16 weight -> F32 loss and grads, multi-tile)
    let (n, d, v) = (10usize, 13usize, 19usize);
    let x_h = host_f32(&data(410, n * d), &[n, d]);
    let w_h = host_bf16(&data(411, v * d), &[v, d]);
    let tgt_h = host_u32(&[0, 18, 7, 3, 99, 12, 1, 18, 5, 9], &[n]);

    let x_g = up(&gpu, &x_h);
    let w_g = up(&gpu, &w_h);
    let tgt_g = up(&gpu, &tgt_h);

    let chunk = CeChunk { rows: 4, cols: 8 };
    let grads = CeGrads {
        input: true,
        weight: true,
    };
    let lce_c = cpu
        .linear_cross_entropy_mean(&x_h, &w_h, &tgt_h, Some(99), chunk, grads)
        .unwrap();
    let lce_g = gpu
        .linear_cross_entropy_mean(&x_g, &w_g, &tgt_g, Some(99), chunk, grads)
        .unwrap();
    assert_close(
        "lce_loss",
        gpu.download(&lce_g.loss).unwrap().f32_slice().unwrap(),
        lce_c.loss.f32_slice().unwrap(),
        1e-4,
        1e-4,
    );
    assert_close(
        "lce_gx",
        gpu.download(lce_g.grad_input.as_ref().unwrap())
            .unwrap()
            .f32_slice()
            .unwrap(),
        lce_c.grad_input.as_ref().unwrap().f32_slice().unwrap(),
        1e-4,
        1e-4,
    );
    assert_close(
        "lce_gw",
        gpu.download(lce_g.grad_weight.as_ref().unwrap())
            .unwrap()
            .f32_slice()
            .unwrap(),
        lce_c.grad_weight.as_ref().unwrap().f32_slice().unwrap(),
        1e-4,
        1e-4,
    );
}

/// BF16 is staged through the `F32` kernels (#365): where wgpu has an
/// `Exact` `F32` kernel, the BF16 op runs under `Numerics::Exact` and its bits
/// equal the CPU `Exact` reference (widen and round-to-nearest-even are exact
/// and elementwise). Ops without an `Exact` kernel refuse; that half is
/// pinned in `bf16_staged_ops.rs`.
#[test]
fn bf16_exact_numerics_matches_cpu_exact_bit_for_bit() {
    let gpu = fresh().with_numerics(Numerics::Exact);
    let cpu = CpuBackend::new(host_budget().clone()).with_numerics(Numerics::Exact);
    let xh = host_bf16(&data(500, 16), &[2, 8]);
    let wh = host_bf16(&data(501, 8), &[8]);
    let gyh = host_bf16(&data(502, 16), &[2, 8]);
    let x = up(&gpu, &xh);
    let w = up(&gpu, &wh);
    let gy = up(&gpu, &gyh);
    let bits = |t: &Tensor| -> Vec<u16> {
        let host = if t.device_buffer().is_some() {
            gpu.download(t).unwrap()
        } else {
            t.clone()
        };
        host.bf16_slice().unwrap().to_vec()
    };

    let (g, c) = (
        gpu.rms_norm_forward(&x, &w, 1e-5).unwrap(),
        cpu.rms_norm_forward(&xh, &wh, 1e-5).unwrap(),
    );
    assert_eq!(bits(&g), bits(&c), "rms_norm_forward");
    let (g, c) = (
        gpu.rms_norm_backward(&x, &w, &gy, 1e-5).unwrap(),
        cpu.rms_norm_backward(&xh, &wh, &gyh, 1e-5).unwrap(),
    );
    assert_eq!(bits(&g.0), bits(&c.0), "rms_norm_backward dx");
    assert_eq!(bits(&g.1), bits(&c.1), "rms_norm_backward dw");
    let (g, c) = (gpu.silu_forward(&x), cpu.silu_forward(&xh).unwrap());
    match g {
        Ok(g) => assert_eq!(bits(&g), bits(&c), "silu_forward"),
        Err(e) => assert!(matches!(e, OjasError::Unsupported { .. }), "{e:?}"),
    }
    let (g, c) = (
        gpu.silu_backward(&x, &gy),
        cpu.silu_backward(&xh, &gyh).unwrap(),
    );
    match g {
        Ok(g) => assert_eq!(bits(&g), bits(&c), "silu_backward"),
        Err(e) => assert!(matches!(e, OjasError::Unsupported { .. }), "{e:?}"),
    }
}
