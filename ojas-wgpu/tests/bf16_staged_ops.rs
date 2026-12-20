//! Parity, GPU budget charging, and `Numerics::Exact` fail-closed tests for
//! BF16 Transformer ops staged via on-GPU F32 on `WgpuBackend`.

mod common;

use common::{cpu, data, gpu, host, host_budget, host_u32, own, readbacks};
use ojas_core::{
    bf16_to_f32, f32_to_bf16, BackendCore, BackendFloat, BackendModule, Budget, CeChunk, CeGrads,
    DType, Numerics, OjasError, Tensor,
};
use ojas_wgpu::WgpuBackend;

fn host_bf16(seed: u64, shape: &[usize]) -> Tensor {
    let n: usize = shape.iter().product();
    let bits: Vec<u16> = data(seed, n).into_iter().map(f32_to_bf16).collect();
    Tensor::from_bf16_bits(&bits, shape, host_budget()).unwrap()
}

fn down_bf16_as_f32(g: &WgpuBackend, t: &Tensor) -> Vec<f32> {
    assert_eq!(t.dtype(), DType::Bf16, "expected Bf16 output");
    g.download(t)
        .unwrap()
        .bf16_slice()
        .unwrap()
        .iter()
        .map(|&b| bf16_to_f32(b))
        .collect()
}

fn host_bf16_as_f32(t: &Tensor) -> Vec<f32> {
    assert_eq!(t.dtype(), DType::Bf16, "expected Bf16 host reference");
    t.bf16_slice()
        .unwrap()
        .iter()
        .map(|&b| bf16_to_f32(b))
        .collect()
}

fn assert_bf16_close(name: &str, g: &WgpuBackend, got: &Tensor, want: &Tensor) {
    assert_eq!(got.shape(), want.shape(), "{name}: shape");
    assert_eq!(got.dtype(), DType::Bf16, "{name}: dtype");
    let got_f32 = down_bf16_as_f32(g, got);
    let want_f32 = host_bf16_as_f32(want);
    // BF16 has 7 mantissa bits (eps ~ 7.8e-3); F32 reduction differences of 1e-6
    // can flip a BF16 tie by 1 ULP, so normwise 1e-2 covers 1-ULP ties cleanly.
    ojas_test_support::close::assert_normwise(name, &got_f32, &want_f32, 1.0e-2);
}

#[test]
fn bf16_norms_parity_against_cpu_exact() {
    let g = own();
    let c = cpu();

    let (rows, dim) = (6usize, 32usize);
    let hx = host_bf16(101, &[rows, dim]);
    let hw = host_bf16(102, &[dim]);
    let hb = host_bf16(103, &[dim]);
    let hg = host_bf16(104, &[rows, dim]);
    let hgy = host_bf16(105, &[rows, dim]);

    let dx = g.upload(&hx).unwrap();
    let dw = g.upload(&hw).unwrap();
    let db = g.upload(&hb).unwrap();
    let dg = g.upload(&hg).unwrap();
    let dgy = g.upload(&hgy).unwrap();

    let rb_before = readbacks(&g);

    // RMSNorm
    let wy = c.rms_norm_forward(&hx, &hw, 1e-5).unwrap();
    let (wgx, wgw) = c.rms_norm_backward(&hx, &hw, &hgy, 1e-5).unwrap();
    let dy = g.rms_norm_forward(&dx, &dw, 1e-5).unwrap();
    let (dgx, dgw) = g.rms_norm_backward(&dx, &dw, &dgy, 1e-5).unwrap();

    // RMS QK Norm
    let hq = host_bf16(110, &[1, 4, 2, 16]);
    let hk = host_bf16(111, &[1, 4, 2, 16]);
    let hqw = host_bf16(112, &[16]);
    let hkw = host_bf16(113, &[16]);
    let hgq = host_bf16(114, &[1, 4, 2, 16]);
    let hgk = host_bf16(115, &[1, 4, 2, 16]);
    let (dq, dk, dqw, dkw, dgq, dgk) = (
        g.upload(&hq).unwrap(),
        g.upload(&hk).unwrap(),
        g.upload(&hqw).unwrap(),
        g.upload(&hkw).unwrap(),
        g.upload(&hgq).unwrap(),
        g.upload(&hgk).unwrap(),
    );
    let (wqy, wky) = c.rms_qk_norm_forward(&hq, &hk, &hqw, &hkw, 1e-5).unwrap();
    let (wgqx, wgqw, wgkx, wgkw) = c
        .rms_qk_norm_backward(&hq, &hk, &hqw, &hkw, &hgq, &hgk, 1e-5)
        .unwrap();
    let (dqy, dky) = g.rms_qk_norm_forward(&dq, &dk, &dqw, &dkw, 1e-5).unwrap();
    let (dgqx, dgqw, dgkx, dgkw) = g
        .rms_qk_norm_backward(&dq, &dk, &dqw, &dkw, &dgq, &dgk, 1e-5)
        .unwrap();

    // Gated RMSNorm
    let wgy_out = c.gated_rms_norm_forward(&hx, &hg, &hw, 1e-5).unwrap();
    let wgg = c
        .gated_rms_norm_backward(&hx, &hg, &hw, &hgy, 1e-5)
        .unwrap();
    let dgy_out = g.gated_rms_norm_forward(&dx, &dg, &dw, 1e-5).unwrap();
    let dgg = g
        .gated_rms_norm_backward(&dx, &dg, &dw, &dgy, 1e-5)
        .unwrap();

    // LayerNorm
    let wln = c.layer_norm_forward(&hx, &hw, &hb, 1e-5).unwrap();
    let wln_g = c.layer_norm_backward(&hx, &hw, &hb, &hgy, 1e-5).unwrap();
    let dln = g.layer_norm_forward(&dx, &dw, &db, 1e-5).unwrap();
    let dln_g = g.layer_norm_backward(&dx, &dw, &db, &dgy, 1e-5).unwrap();

    g.sync().unwrap();
    // Zero host readbacks happened during the GPU ops themselves.
    assert_eq!(readbacks(&g), rb_before, "GPU norm ops triggered readbacks");

    assert_bf16_close("rms_norm_forward", &g, &dy, &wy);
    assert_bf16_close("rms_norm_backward gx", &g, &dgx, &wgx);
    assert_bf16_close("rms_norm_backward gw", &g, &dgw, &wgw);

    assert_bf16_close("rms_qk_norm_forward q", &g, &dqy, &wqy);
    assert_bf16_close("rms_qk_norm_forward k", &g, &dky, &wky);
    assert_bf16_close("rms_qk_norm_backward gq", &g, &dgqx, &wgqx);
    assert_bf16_close("rms_qk_norm_backward gqw", &g, &dgqw, &wgqw);
    assert_bf16_close("rms_qk_norm_backward gk", &g, &dgkx, &wgkx);
    assert_bf16_close("rms_qk_norm_backward gkw", &g, &dgkw, &wgkw);

    assert_bf16_close("gated_rms_norm_forward", &g, &dgy_out, &wgy_out);
    assert_bf16_close("gated_rms_norm_backward gx", &g, &dgg.input, &wgg.input);
    assert_bf16_close("gated_rms_norm_backward gg", &g, &dgg.gate, &wgg.gate);
    assert_bf16_close("gated_rms_norm_backward gw", &g, &dgg.weight, &wgg.weight);

    assert_bf16_close("layer_norm_forward", &g, &dln, &wln);
    assert_bf16_close("layer_norm_backward gx", &g, &dln_g.input, &wln_g.input);
    assert_bf16_close("layer_norm_backward gw", &g, &dln_g.weight, &wln_g.weight);
    assert_bf16_close("layer_norm_backward gb", &g, &dln_g.bias, &wln_g.bias);
}

#[test]
fn bf16_pointwise_rope_and_tables_parity_against_cpu_exact() {
    let g = own();
    let c = cpu();

    let hx = host_bf16(201, &[4, 16]);
    let hu = host_bf16(202, &[4, 16]);
    let hgy = host_bf16(203, &[4, 16]);
    let (dx, du, dgy) = (
        g.upload(&hx).unwrap(),
        g.upload(&hu).unwrap(),
        g.upload(&hgy).unwrap(),
    );

    // SiLU & SwiGLU
    let w_silu = c.silu_forward(&hx).unwrap();
    let w_silu_b = c.silu_backward(&hx, &hgy).unwrap();
    let w_swiglu = c.swiglu_forward(&hx, &hu).unwrap();
    let (w_sgx, w_sgu) = c.swiglu_backward(&hx, &hu, &hgy).unwrap();

    let d_silu = g.silu_forward(&dx).unwrap();
    let d_silu_b = g.silu_backward(&dx, &dgy).unwrap();
    let d_swiglu = g.swiglu_forward(&dx, &du).unwrap();
    let (d_sgx, d_sgu) = g.swiglu_backward(&dx, &du, &dgy).unwrap();

    // RoPE: half-split, partial, interleaved
    let hr = host_bf16(210, &[1, 4, 2, 16]);
    let hrg = host_bf16(211, &[1, 4, 2, 16]);
    let hcos16 = host(212, &[4, 16]);
    let hsin16 = host(213, &[4, 16]);
    let hcos8 = host(214, &[4, 8]);
    let hsin8 = host(215, &[4, 8]);
    let (dr, drg, dcos16, dsin16, dcos8, dsin8) = (
        g.upload(&hr).unwrap(),
        g.upload(&hrg).unwrap(),
        g.upload(&hcos16).unwrap(),
        g.upload(&hsin16).unwrap(),
        g.upload(&hcos8).unwrap(),
        g.upload(&hsin8).unwrap(),
    );

    let w_rh = c.rope_half_split_forward(&hr, &hcos16, &hsin16).unwrap();
    let w_rhb = c.rope_half_split_backward(&hrg, &hcos16, &hsin16).unwrap();
    let w_rp = c.rope_partial_forward(&hr, &hcos8, &hsin8).unwrap();
    let w_rpb = c.rope_partial_backward(&hrg, &hcos8, &hsin8).unwrap();
    let w_ri = c.rope_interleaved_forward(&hr, &hcos8, &hsin8).unwrap();
    let w_rib = c.rope_interleaved_backward(&hrg, &hcos8, &hsin8).unwrap();

    let d_rh = g.rope_half_split_forward(&dr, &dcos16, &dsin16).unwrap();
    let d_rhb = g.rope_half_split_backward(&drg, &dcos16, &dsin16).unwrap();
    let d_rp = g.rope_partial_forward(&dr, &dcos8, &dsin8).unwrap();
    let d_rpb = g.rope_partial_backward(&drg, &dcos8, &dsin8).unwrap();
    let d_ri = g.rope_interleaved_forward(&dr, &dcos8, &dsin8).unwrap();
    let d_rib = g.rope_interleaved_backward(&drg, &dcos8, &dsin8).unwrap();

    // Embeddings and linear_cross_entropy_mean with BF16 table/weight -> F32 outputs
    let htab = host_bf16(220, &[12, 16]);
    let hids = host_u32(&[0, 5, 11, 2], &[4]);
    let hxe = host(221, &[4, 16]);
    let (dtab, dids, dxe) = (
        g.upload(&htab).unwrap(),
        g.upload(&hids).unwrap(),
        g.upload(&hxe).unwrap(),
    );
    let w_emb = c.embedding_forward(&htab, &hids).unwrap();
    let w_embb = c.embedding_backward(&htab, &hids, &hxe).unwrap();
    let chunk = CeChunk { rows: 2, cols: 6 };
    let w_lce = c
        .linear_cross_entropy_mean(&hxe, &htab, &hids, None, chunk, CeGrads::BOTH)
        .unwrap();

    let d_emb = g.embedding_forward(&dtab, &dids).unwrap();
    let d_embb = g.embedding_backward(&dtab, &dids, &dxe).unwrap();
    let d_lce = g
        .linear_cross_entropy_mean(&dxe, &dtab, &dids, None, chunk, CeGrads::BOTH)
        .unwrap();

    g.sync().unwrap();

    assert_bf16_close("silu_forward", &g, &d_silu, &w_silu);
    assert_bf16_close("silu_backward", &g, &d_silu_b, &w_silu_b);
    assert_bf16_close("swiglu_forward", &g, &d_swiglu, &w_swiglu);
    assert_bf16_close("swiglu_backward gx", &g, &d_sgx, &w_sgx);
    assert_bf16_close("swiglu_backward gu", &g, &d_sgu, &w_sgu);

    assert_bf16_close("rope_half_split_forward", &g, &d_rh, &w_rh);
    assert_bf16_close("rope_half_split_backward", &g, &d_rhb, &w_rhb);
    assert_bf16_close("rope_partial_forward", &g, &d_rp, &w_rp);
    assert_bf16_close("rope_partial_backward", &g, &d_rpb, &w_rpb);
    assert_bf16_close("rope_interleaved_forward", &g, &d_ri, &w_ri);
    assert_bf16_close("rope_interleaved_backward", &g, &d_rib, &w_rib);

    assert_eq!(d_emb.dtype(), DType::F32);
    assert_eq!(d_embb.dtype(), DType::F32);
    assert_eq!(d_lce.loss.dtype(), DType::F32);
    ojas_test_support::close::assert_normwise(
        "embedding_forward",
        &g.download(&d_emb).unwrap().to_f32_vec().unwrap(),
        &w_emb.to_f32_vec().unwrap(),
        1e-4,
    );
    ojas_test_support::close::assert_normwise(
        "embedding_backward",
        &g.download(&d_embb).unwrap().to_f32_vec().unwrap(),
        &w_embb.to_f32_vec().unwrap(),
        1e-4,
    );
    ojas_test_support::close::assert_normwise(
        "lce loss",
        &g.download(&d_lce.loss).unwrap().to_f32_vec().unwrap(),
        &w_lce.loss.to_f32_vec().unwrap(),
        1e-4,
    );
    ojas_test_support::close::assert_normwise(
        "lce grad_input",
        &g.download(d_lce.grad_input.as_ref().unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap(),
        &w_lce.grad_input.as_ref().unwrap().to_f32_vec().unwrap(),
        1e-4,
    );
    ojas_test_support::close::assert_normwise(
        "lce grad_weight",
        &g.download(d_lce.grad_weight.as_ref().unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap(),
        &w_lce.grad_weight.as_ref().unwrap().to_f32_vec().unwrap(),
        1e-4,
    );
}

#[test]
fn bf16_staging_charges_gpu_budget_and_fails_closed_on_capacity_exceeded() {
    // Allocate a budget large enough for BF16 inputs [64, 64] + [64] (8192 + 128 = 8320 bytes)
    // and BF16 output (8192 bytes), but NOT enough for the F32 staging buffers (2 * 16384 bytes).
    let rows = 64usize;
    let dim = 64usize;
    let bf16_bytes = (rows * dim * 2 + dim * 2) as u64;
    let tight = WgpuBackend::with_context(gpu().context().clone(), Budget::new(bf16_bytes + 8192));
    let dx = tight.upload(&host_bf16(301, &[rows, dim])).unwrap();
    let dw = tight.upload(&host_bf16(302, &[dim])).unwrap();

    let rb_before = readbacks(&tight);
    let err = tight.rms_norm_forward(&dx, &dw, 1e-5).unwrap_err();
    assert!(
        matches!(err, OjasError::CapacityExceeded { .. }),
        "expected CapacityExceeded for tight budget, got {err:?}"
    );
    assert_eq!(
        readbacks(&tight),
        rb_before,
        "CapacityExceeded must not fall back to CPU"
    );

    let err_silu = tight.silu_forward(&dx).unwrap_err();
    assert!(
        matches!(err_silu, OjasError::CapacityExceeded { .. }),
        "expected CapacityExceeded for silu_forward, got {err_silu:?}"
    );
}

#[test]
fn bf16_exact_mode_stays_fail_closed_where_exact_shaders_do_not_exist() {
    let g = own().with_numerics(Numerics::Exact);
    let dx = g.upload(&host_bf16(401, &[4, 16])).unwrap();
    let dg = g.upload(&host_bf16(402, &[4, 16])).unwrap();
    let dw = g.upload(&host_bf16(403, &[16])).unwrap();
    let db = g.upload(&host_bf16(404, &[16])).unwrap();

    // Gated RMSNorm and LayerNorm have no Exact GPU shader and must still refuse.
    assert!(matches!(
        g.gated_rms_norm_forward(&dx, &dg, &dw, 1e-5),
        Err(OjasError::Unsupported { .. })
    ));
    assert!(matches!(
        g.layer_norm_forward(&dx, &dw, &db, 1e-5),
        Err(OjasError::Unsupported { .. })
    ));
}
