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

fn pool_bits(t: &Tensor, page_dtype: KvPageDType) -> Vec<u32> {
    match page_dtype {
        KvPageDType::F32 => t.f32_slice().unwrap().iter().map(|v| v.to_bits()).collect(),
        KvPageDType::Bf16 => t
            .bf16_slice()
            .unwrap()
            .iter()
            .map(|&v| u32::from(v))
            .collect(),
        KvPageDType::Q8 => t.u32_slice().unwrap().to_vec(),
    }
}

#[test]
fn paged_kv_write_duplicate_slots_and_zero_q8_head_match_cpu_bits() {
    let g = gpu();
    let c = cpu();
    let hb = host_budget();

    let num_blocks = 4usize;
    let block_size = 4usize;
    let n_kv_head = 2usize;
    let head_dim = 8usize;
    // 11 tokens (non-power-of-two, exercises bitonic sort padding & multi-way duplicates).
    let slots = vec![3u32, 0, 3, 7, 1, 7, 3, 15, 0, 7, 3];
    let n_tokens = slots.len();
    let mut src_vals = host(401, &[n_tokens, n_kv_head, head_dim])
        .to_f32_vec()
        .unwrap();
    // Make token 7, head 1 all-zeros to verify Q8 zero-head scale == 0.0f.
    let zero_start = (7 * n_kv_head + 1) * head_dim;
    for v in &mut src_vals[zero_start..zero_start + head_dim] {
        *v = 0.0;
    }
    let h_src = Tensor::from_f32(&src_vals, &[n_tokens, n_kv_head, head_dim], hb).unwrap();
    let h_slots = Tensor::from_u32(&slots, &[n_tokens], hb).unwrap();

    for page_dtype in [KvPageDType::F32, KvPageDType::Bf16, KvPageDType::Q8] {
        let mut c_pool = KvBlockPool::new(
            &c, 1, num_blocks, block_size, n_kv_head, head_dim, page_dtype,
        )
        .unwrap();
        let mut g_pool = KvBlockPool::new(
            g, 1, num_blocks, block_size, n_kv_head, head_dim, page_dtype,
        )
        .unwrap();

        let (ck, _) = c_pool.layer_mut(0).unwrap();
        c.paged_kv_write(ck, &h_src, &h_slots, block_size, page_dtype)
            .unwrap();
        let (gk, _) = g_pool.layer_mut(0).unwrap();
        g.paged_kv_write(gk, &up(&h_src), &up(&h_slots), block_size, page_dtype)
            .unwrap();
        g.sync().unwrap();

        let got = g.download(gk).unwrap();
        assert_eq!(
            pool_bits(&got, page_dtype),
            pool_bits(ck, page_dtype),
            "duplicate-slot bit-for-bit mismatch for {page_dtype:?}"
        );
        if page_dtype == KvPageDType::Q8 {
            // Slot 15, head 1 was written by token 7 (all zeros) -> scale word must be 0.0f.
            let last_dim = page_dtype.last_dim(head_dim);
            let scale_idx = (15 * n_kv_head + 1) * last_dim;
            assert_eq!(got.u32_slice().unwrap()[scale_idx], 0.0f32.to_bits());
        }
    }
}

#[test]
fn paged_kv_write_faults_report_typed_errors_and_leave_pool_unchanged() {
    let g = gpu();
    let hb = host_budget();

    let num_blocks = 2usize;
    let block_size = 4usize; // total_slots = 8
    let n_kv_head = 2usize;
    let head_dim = 4usize;
    let init_src = host(402, &[2, n_kv_head, head_dim]);
    let init_slots = Tensor::from_u32(&[0, 5], &[2], hb).unwrap();

    for page_dtype in [KvPageDType::F32, KvPageDType::Bf16, KvPageDType::Q8] {
        let mut g_pool = KvBlockPool::new(
            g, 1, num_blocks, block_size, n_kv_head, head_dim, page_dtype,
        )
        .unwrap();
        let (gk, _) = g_pool.layer_mut(0).unwrap();
        g.paged_kv_write(gk, &up(&init_src), &up(&init_slots), block_size, page_dtype)
            .unwrap();
        g.sync().unwrap();
        let baseline = pool_bits(&g.download(gk).unwrap(), page_dtype);

        // 1. Out-of-range slot alongside a valid slot -> OutOfRange and zero pool mutation.
        let new_src = host(403, &[2, n_kv_head, head_dim]);
        let oob_slots = Tensor::from_u32(&[1, 8], &[2], hb).unwrap();
        let _ = g.paged_kv_write(gk, &up(&new_src), &up(&oob_slots), block_size, page_dtype);
        let err = g.sync().unwrap_err();
        assert!(
            matches!(
                err,
                OjasError::OutOfRange {
                    op: "paged_kv_write",
                    ..
                }
            ),
            "expected OutOfRange for {page_dtype:?}, got {err:?}"
        );
        assert_eq!(
            pool_bits(&g.download(gk).unwrap(), page_dtype),
            baseline,
            "OOB paged_kv_write mutated pool for {page_dtype:?}"
        );

        // 2. Non-finite src -> NonFinite and zero pool mutation.
        let mut nf_vals = new_src.to_f32_vec().unwrap();
        *nf_vals.last_mut().unwrap() = f32::NAN;
        let nf_src = Tensor::from_f32(&nf_vals, &[2, n_kv_head, head_dim], hb).unwrap();
        let ok_slots = Tensor::from_u32(&[1, 2], &[2], hb).unwrap();
        let _ = g.paged_kv_write(gk, &up(&nf_src), &up(&ok_slots), block_size, page_dtype);
        let err = g.sync().unwrap_err();
        assert!(
            matches!(
                err,
                OjasError::NonFinite {
                    op: "paged_kv_write"
                }
            ),
            "expected NonFinite for {page_dtype:?}, got {err:?}"
        );
        assert_eq!(
            pool_bits(&g.download(gk).unwrap(), page_dtype),
            baseline,
            "non-finite paged_kv_write mutated pool for {page_dtype:?}"
        );

        // 3. Non-finite src + OOB slot -> NonFinite takes precedence over OutOfRange.
        let _ = g.paged_kv_write(gk, &up(&nf_src), &up(&oob_slots), block_size, page_dtype);
        let err = g.sync().unwrap_err();
        assert!(
            matches!(
                err,
                OjasError::NonFinite {
                    op: "paged_kv_write"
                }
            ),
            "expected NonFinite precedence over OutOfRange for {page_dtype:?}, got {err:?}"
        );
        assert_eq!(
            pool_bits(&g.download(gk).unwrap(), page_dtype),
            baseline,
            "combined fault paged_kv_write mutated pool for {page_dtype:?}"
        );
    }
}

#[test]
fn paged_kv_attention_bounds_and_nonfinite_precedence() {
    let g = gpu();
    let hb = host_budget();

    let batch = 1usize;
    let tq = 2usize;
    let n_head = 2usize;
    let n_kv_head = 2usize;
    let head_dim = 4usize;
    let block_size = 4usize;
    let num_blocks = 2usize;
    let page_dtype = KvPageDType::F32;

    let g_pool = KvBlockPool::new(
        g, 1, num_blocks, block_size, n_kv_head, head_dim, page_dtype,
    )
    .unwrap();
    let hq = host(404, &[batch, tq, n_head, head_dim]);
    let dq = up(&hq);
    let (gk, gv) = g_pool.layer(0).unwrap();

    // 1. seq_lens < tq -> OutOfRange
    let bt_ok = Tensor::from_u32(&[0, 1], &[batch, 2], hb).unwrap();
    let sl_small = Tensor::from_u32(&[1], &[batch], hb).unwrap();
    let _ = g.paged_kv_attention_forward(
        &dq,
        gk,
        gv,
        &up(&bt_ok),
        &up(&sl_small),
        block_size,
        page_dtype,
        None,
    );
    let err = g.sync().unwrap_err();
    assert!(
        matches!(
            err,
            OjasError::OutOfRange {
                op: "paged_kv_attention_forward",
                ..
            }
        ),
        "expected OutOfRange for sl < tq, got {err:?}"
    );

    // 2. blocks_needed > max_blocks -> OutOfRange (even with small window)
    let sl_too_big = Tensor::from_u32(&[9], &[batch], hb).unwrap();
    let _ = g.paged_kv_attention_forward(
        &dq,
        gk,
        gv,
        &up(&bt_ok),
        &up(&sl_too_big),
        block_size,
        page_dtype,
        Some(2),
    );
    let err = g.sync().unwrap_err();
    assert!(
        matches!(
            err,
            OjasError::OutOfRange {
                op: "paged_kv_attention_forward",
                ..
            }
        ),
        "expected OutOfRange for blocks_needed > max_blocks, got {err:?}"
    );

    // 3. Invalid block_table entry in a prefix block skipped by window -> OutOfRange
    let bt_bad_prefix = Tensor::from_u32(&[99, 1], &[batch, 2], hb).unwrap();
    let sl_6 = Tensor::from_u32(&[6], &[batch], hb).unwrap();
    let _ = g.paged_kv_attention_forward(
        &dq,
        gk,
        gv,
        &up(&bt_bad_prefix),
        &up(&sl_6),
        block_size,
        page_dtype,
        Some(1),
    );
    let err = g.sync().unwrap_err();
    assert!(
        matches!(
            err,
            OjasError::OutOfRange {
                op: "paged_kv_attention_forward",
                ..
            }
        ),
        "expected OutOfRange for invalid prefix block under window, got {err:?}"
    );

    // 4. Non-finite q + OOB seq_len -> NonFinite takes precedence over OutOfRange.
    let mut nf_q_vals = hq.to_f32_vec().unwrap();
    nf_q_vals[0] = f32::INFINITY;
    let nf_q = Tensor::from_f32(&nf_q_vals, &[batch, tq, n_head, head_dim], hb).unwrap();
    let _ = g.paged_kv_attention_forward(
        &up(&nf_q),
        gk,
        gv,
        &up(&bt_ok),
        &up(&sl_small),
        block_size,
        page_dtype,
        None,
    );
    let err = g.sync().unwrap_err();
    assert!(
        matches!(
            err,
            OjasError::NonFinite {
                op: "paged_kv_attention_forward"
            }
        ),
        "expected NonFinite precedence over OutOfRange, got {err:?}"
    );
}
