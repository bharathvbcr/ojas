//! Live `WgpuBackend` parity tests for `dequant_affine_bf16`, fused
//! `linear_q_forward`, `linear_quant_forward` (Affine g=32/64/128, GGUF Q4_K,
//! GGUF Q6_K, Int8PerChannel), `paged_kv_write`, and `paged_attention_forward`
//! (`F32`, `Bf16`, `Q8`) against `CpuBackend` (`Numerics::Exact`).

mod common;

use common::*;
use ojas_core::{
    AffineSpec, BackendCore, BackendModule, BlockTable, KvBlockPool, KvPageDType, OjasError,
    QuantScheme, QuantizedWeight, Tensor,
};

fn assert_close(label: &str, got: &Tensor, want: &Tensor, tol: f32) {
    let g = gpu().download(got).unwrap().to_f32_vec().unwrap();
    let w = want.to_f32_vec().unwrap();
    assert_eq!(g.len(), w.len(), "{label}: length mismatch");
    let mut worst = 0.0f32;
    for (i, (&a, &b)) in g.iter().zip(w.iter()).enumerate() {
        let d = (a - b).abs();
        if d > worst {
            worst = d;
        }
        assert!(
            d <= tol,
            "{label}[{i}]: gpu={a} cpu={b} diff={d} > tol={tol}"
        );
    }
}

#[test]
fn dequant_affine_bf16_matches_cpu_for_all_group_sizes() {
    let g = gpu();
    let c = cpu();
    let hb = host_budget();

    let rows = 6usize;
    let cols = 128usize;
    let hw_raw = host(101, &[rows, cols]);
    let bf_bits: Vec<u16> = hw_raw
        .f32_slice()
        .unwrap()
        .iter()
        .map(|&v| ojas_core::f32_to_bf16(v))
        .collect();
    let hw = Tensor::from_bf16_bits(&bf_bits, &[rows, cols], hb).unwrap();

    for bits in [4u32, 8] {
        for gs in [32usize, 64, 128] {
            let spec = AffineSpec::new(bits, gs).unwrap();
            let qw = QuantizedWeight::quantize(&hw, QuantScheme::Affine(spec), hb).unwrap();
            let scales = qw.scales().unwrap();
            let biases = qw.biases().unwrap();

            let cpu_out = c
                .dequant_affine_bf16(qw.packed(), scales, biases, spec)
                .unwrap();
            let dp = up(qw.packed());
            let ds = up(scales);
            let db = up(biases);
            let gpu_out = g.dequant_affine_bf16(&dp, &ds, &db, spec).unwrap();

            let gpu_host = g.download(&gpu_out).unwrap();
            let gb = gpu_host.bf16_slice().unwrap();
            let cb = cpu_out.bf16_slice().unwrap();
            assert_eq!(
                gb, cb,
                "dequant_affine_bf16 mismatch for bits={bits} gs={gs}"
            );
        }
    }
}

#[test]
fn linear_quant_forward_matches_cpu_across_all_schemes() {
    let g = gpu();
    let c = cpu();
    let hb = host_budget();

    let m = 4usize;
    let rows = 8usize;
    let cols = 256usize;
    let hx = host(201, &[m, cols]);
    let hw_raw = host(202, &[rows, cols]);
    let hw_bf16_bits: Vec<u16> = hw_raw
        .f32_slice()
        .unwrap()
        .iter()
        .map(|&v| ojas_core::f32_to_bf16(v))
        .collect();
    let hw_bf16 = Tensor::from_bf16_bits(&hw_bf16_bits, &[rows, cols], hb).unwrap();
    let hw = hw_raw;
    let dx = up(&hx);

    let schemes = [
        QuantScheme::Affine(AffineSpec::new(4, 32).unwrap()),
        QuantScheme::Affine(AffineSpec::new(4, 64).unwrap()),
        QuantScheme::Affine(AffineSpec::new(4, 128).unwrap()),
        QuantScheme::Affine(AffineSpec::new(8, 32).unwrap()),
        QuantScheme::Affine(AffineSpec::new(8, 64).unwrap()),
        QuantScheme::Affine(AffineSpec::new(8, 128).unwrap()),
        QuantScheme::GgufQ4K,
        QuantScheme::GgufQ6K,
        QuantScheme::Int8PerChannel,
    ];

    for scheme in schemes {
        let src_w = match scheme {
            QuantScheme::Affine(_) => &hw_bf16,
            _ => &hw,
        };
        let qw = QuantizedWeight::quantize(src_w, scheme, hb).unwrap();
        let cpu_y = c
            .linear_quant_forward(
                &hx,
                qw.packed(),
                qw.scales(),
                qw.biases(),
                scheme,
                rows,
                cols,
            )
            .unwrap();
        let dp = up(qw.packed());
        let ds = qw.scales().map(up);
        let db = qw.biases().map(up);
        let gpu_y = g
            .linear_quant_forward(&dx, &dp, ds.as_ref(), db.as_ref(), scheme, rows, cols)
            .unwrap();
        assert_close(
            &format!("linear_quant_forward({scheme:?})"),
            &gpu_y,
            &cpu_y,
            1e-4,
        );

        if let QuantScheme::Affine(spec) = scheme {
            let gpu_lq = g
                .linear_q_forward(&dx, &dp, ds.as_ref().unwrap(), db.as_ref().unwrap(), spec)
                .unwrap();
            assert_close(
                &format!("linear_q_forward({spec:?})"),
                &gpu_lq,
                &cpu_y,
                1e-4,
            );
        }
    }

    // Non-finite input must be detected on sync.
    let mut bad = hx.to_f32_vec().unwrap();
    bad[0] = f32::NAN;
    let hbad = Tensor::from_f32(&bad, &[m, cols], hb).unwrap();
    let dbad = up(&hbad);
    let qw = QuantizedWeight::quantize(&hw, QuantScheme::Int8PerChannel, hb).unwrap();
    let dp = up(qw.packed());
    let ds = up(qw.scales().unwrap());
    let res = g.linear_quant_forward(
        &dbad,
        &dp,
        Some(&ds),
        None,
        QuantScheme::Int8PerChannel,
        rows,
        cols,
    );
    let err = match res {
        Err(e) => e,
        Ok(t) => g.download(&t).unwrap_err(),
    };
    assert!(
        matches!(err, OjasError::NonFinite { .. }),
        "expected NonFinite, got {err:?}"
    );
}

#[test]
fn paged_kv_write_and_attention_match_cpu_all_page_dtypes() {
    let g = gpu();
    let c = cpu();
    let hb = host_budget();

    let batch = 2usize;
    let n_head = 4usize;
    let n_kv_head = 2usize;
    let head_dim = 16usize;
    let block_size = 4usize;
    let num_blocks = 8usize;
    let q_len = 2usize;

    let hq = host(301, &[batch, q_len, n_head, head_dim]);
    let hk_seq0 = host(302, &[5, n_kv_head, head_dim]);
    let hv_seq0 = host(303, &[5, n_kv_head, head_dim]);
    let hk_seq1 = host(304, &[7, n_kv_head, head_dim]);
    let hv_seq1 = host(305, &[7, n_kv_head, head_dim]);

    // Non-contiguous physical block assignments for the 2 sequences.
    let mut t0 = BlockTable::new(block_size).unwrap();
    t0.push_block(5);
    t0.push_block(1);
    t0.advance(5).unwrap();

    let mut t1 = BlockTable::new(block_size).unwrap();
    t1.push_block(6);
    t1.push_block(2);
    t1.advance(7).unwrap();

    let (h_bt, h_ctx) = BlockTable::pack_batch(&[&t0, &t1], hb).unwrap();
    let slots0: Vec<u32> = (0..5).map(|p| t0.physical_slot(p).unwrap()).collect();
    let slots1: Vec<u32> = (0..7).map(|p| t1.physical_slot(p).unwrap()).collect();
    let hs0 = Tensor::from_u32(&slots0, &[5], hb).unwrap();
    let hs1 = Tensor::from_u32(&slots1, &[7], hb).unwrap();

    for page_dtype in [KvPageDType::F32, KvPageDType::Bf16, KvPageDType::Q8] {
        let mut c_pool = KvBlockPool::new(
            &c, 1, num_blocks, block_size, n_kv_head, head_dim, page_dtype,
        )
        .unwrap();
        let mut g_pool = KvBlockPool::new(
            g, 1, num_blocks, block_size, n_kv_head, head_dim, page_dtype,
        )
        .unwrap();

        {
            let (ck, cv) = c_pool.layer_mut(0).unwrap();
            c.paged_kv_write(ck, &hk_seq0, &hs0, block_size, page_dtype)
                .unwrap();
            c.paged_kv_write(cv, &hv_seq0, &hs0, block_size, page_dtype)
                .unwrap();
            c.paged_kv_write(ck, &hk_seq1, &hs1, block_size, page_dtype)
                .unwrap();
            c.paged_kv_write(cv, &hv_seq1, &hs1, block_size, page_dtype)
                .unwrap();
        }
        {
            let (gk, gv) = g_pool.layer_mut(0).unwrap();
            g.paged_kv_write(gk, &up(&hk_seq0), &up(&hs0), block_size, page_dtype)
                .unwrap();
            g.paged_kv_write(gv, &up(&hv_seq0), &up(&hs0), block_size, page_dtype)
                .unwrap();
            g.paged_kv_write(gk, &up(&hk_seq1), &up(&hs1), block_size, page_dtype)
                .unwrap();
            g.paged_kv_write(gv, &up(&hv_seq1), &up(&hs1), block_size, page_dtype)
                .unwrap();
        }

        let (ck, cv) = c_pool.layer(0).unwrap();
        let cpu_out = c
            .paged_kv_attention_forward(&hq, ck, cv, &h_bt, &h_ctx, block_size, page_dtype, None)
            .unwrap();
        let (gk, gv) = g_pool.layer(0).unwrap();
        let gpu_out = g
            .paged_kv_attention_forward(
                &up(&hq),
                gk,
                gv,
                &up(&h_bt),
                &up(&h_ctx),
                block_size,
                page_dtype,
                None,
            )
            .unwrap();

        let tol = match page_dtype {
            KvPageDType::F32 => 1e-4,
            KvPageDType::Bf16 => 1e-3,
            KvPageDType::Q8 => 2e-2,
        };
        assert_close(
            &format!("paged_attention_forward({page_dtype:?})"),
            &gpu_out,
            &cpu_out,
            tol,
        );
    }
}

#[test]
fn linear_quant_forward_matches_cpu_for_decode_and_prefill_shapes() {
    let g = gpu();
    let c = cpu();
    let hb = host_budget();

    let rows = 64usize;
    let cols = 256usize;
    let hw = host(401, &[rows, cols]);
    let bf_bits: Vec<u16> = hw
        .f32_slice()
        .unwrap()
        .iter()
        .map(|&v| ojas_core::f32_to_bf16(v))
        .collect();
    let hw_bf16 = Tensor::from_bf16_bits(&bf_bits, &[rows, cols], hb).unwrap();

    for m in [1usize, 64] {
        let hx = host(410 + m as u64, &[m, cols]);
        let dx = up(&hx);
        for scheme in [
            QuantScheme::Affine(AffineSpec::new(4, 64).unwrap()),
            QuantScheme::Affine(AffineSpec::new(4, 128).unwrap()),
            QuantScheme::GgufQ4K,
            QuantScheme::GgufQ6K,
            QuantScheme::Int8PerChannel,
        ] {
            let src_w = match scheme {
                QuantScheme::Affine(_) => &hw_bf16,
                _ => &hw,
            };
            let qw = QuantizedWeight::quantize(src_w, scheme, hb).unwrap();
            let cpu_y = c
                .linear_quant_forward(
                    &hx,
                    qw.packed(),
                    qw.scales(),
                    qw.biases(),
                    scheme,
                    rows,
                    cols,
                )
                .unwrap();
            let dp = up(qw.packed());
            let ds = qw.scales().map(up);
            let db = qw.biases().map(up);
            let gpu_y = g
                .linear_quant_forward(&dx, &dp, ds.as_ref(), db.as_ref(), scheme, rows, cols)
                .unwrap();
            assert_close(
                &format!("linear_quant_forward(m={m}, {scheme:?})"),
                &gpu_y,
                &cpu_y,
                1e-3,
            );
        }
    }
}

#[test]
fn paged_kv_attention_decode_and_window_match_cpu() {
    let g = gpu();
    let c = cpu();
    let hb = host_budget();

    let batch = 2usize;
    let n_head = 4usize;
    let n_kv_head = 2usize;
    let head_dim = 128usize;
    let block_size = 16usize;
    let num_blocks = 8usize;
    let q_len = 1usize;

    let hq = host(501, &[batch, q_len, n_head, head_dim]);
    let hk0 = host(502, &[20, n_kv_head, head_dim]);
    let hv0 = host(503, &[20, n_kv_head, head_dim]);
    let hk1 = host(504, &[33, n_kv_head, head_dim]);
    let hv1 = host(505, &[33, n_kv_head, head_dim]);

    let mut t0 = BlockTable::new(block_size).unwrap();
    t0.push_block(3);
    t0.push_block(0);
    t0.advance(20).unwrap();

    let mut t1 = BlockTable::new(block_size).unwrap();
    t1.push_block(7);
    t1.push_block(2);
    t1.push_block(5);
    t1.advance(33).unwrap();

    let (h_bt, h_ctx) = BlockTable::pack_batch(&[&t0, &t1], hb).unwrap();
    let s0: Vec<u32> = (0..20).map(|p| t0.physical_slot(p).unwrap()).collect();
    let s1: Vec<u32> = (0..33).map(|p| t1.physical_slot(p).unwrap()).collect();
    let hs0 = Tensor::from_u32(&s0, &[20], hb).unwrap();
    let hs1 = Tensor::from_u32(&s1, &[33], hb).unwrap();

    for page_dtype in [KvPageDType::F32, KvPageDType::Bf16, KvPageDType::Q8] {
        let mut c_pool = KvBlockPool::new(
            &c, 1, num_blocks, block_size, n_kv_head, head_dim, page_dtype,
        )
        .unwrap();
        let mut g_pool = KvBlockPool::new(
            g, 1, num_blocks, block_size, n_kv_head, head_dim, page_dtype,
        )
        .unwrap();
        {
            let (ck, cv) = c_pool.layer_mut(0).unwrap();
            c.paged_kv_write(ck, &hk0, &hs0, block_size, page_dtype)
                .unwrap();
            c.paged_kv_write(cv, &hv0, &hs0, block_size, page_dtype)
                .unwrap();
            c.paged_kv_write(ck, &hk1, &hs1, block_size, page_dtype)
                .unwrap();
            c.paged_kv_write(cv, &hv1, &hs1, block_size, page_dtype)
                .unwrap();
        }
        {
            let (gk, gv) = g_pool.layer_mut(0).unwrap();
            g.paged_kv_write(gk, &up(&hk0), &up(&hs0), block_size, page_dtype)
                .unwrap();
            g.paged_kv_write(gv, &up(&hv0), &up(&hs0), block_size, page_dtype)
                .unwrap();
            g.paged_kv_write(gk, &up(&hk1), &up(&hs1), block_size, page_dtype)
                .unwrap();
            g.paged_kv_write(gv, &up(&hv1), &up(&hs1), block_size, page_dtype)
                .unwrap();
        }

        let (ck, cv) = c_pool.layer(0).unwrap();
        let (gk, gv) = g_pool.layer(0).unwrap();
        for window in [None, Some(12usize)] {
            let cpu_out = c
                .paged_kv_attention_forward(
                    &hq, ck, cv, &h_bt, &h_ctx, block_size, page_dtype, window,
                )
                .unwrap();
            let gpu_out = g
                .paged_kv_attention_forward(
                    &up(&hq),
                    gk,
                    gv,
                    &up(&h_bt),
                    &up(&h_ctx),
                    block_size,
                    page_dtype,
                    window,
                )
                .unwrap();
            let tol = match page_dtype {
                KvPageDType::F32 => 1e-4,
                KvPageDType::Bf16 => 2e-3,
                KvPageDType::Q8 => 3e-2,
            };
            assert_close(
                &format!("paged_kv_decode({page_dtype:?}, window={window:?})"),
                &gpu_out,
                &cpu_out,
                tol,
            );
        }
    }
}
