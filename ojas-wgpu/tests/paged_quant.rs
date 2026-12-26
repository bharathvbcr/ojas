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

fn assert_page_pool_bits_eq(label: &str, page_dtype: KvPageDType, got: &Tensor, want: &Tensor) {
    assert_eq!(
        pool_bits(got, page_dtype),
        pool_bits(want, page_dtype),
        "{label} {page_dtype:?} bit mismatch"
    );
}

#[test]
fn paged_kv_write_duplicate_slots_and_oob_match_cpu() {
    let g = gpu();
    let c = cpu();

    let num_blocks = 8usize;
    let block_size = 4usize;
    let total_slots = num_blocks * block_size;
    let kv_heads = 2usize;
    let head_dim = 16usize;

    let cases: &[(&str, &[u32])] = &[
        ("single_dup", &[3, 1, 3, 2]),
        ("interleaved_dups", &[2, 9, 2, 15, 9, 9, 0, 2, 31, 0]),
        ("all_same_slot", &[5, 5, 5, 5, 5, 5, 5, 5]),
    ];

    for (case_idx, &(name, slots)) in cases.iter().enumerate() {
        let slot_map = host_u32(slots, &[slots.len()]);
        let src = host(400 + case_idx as u64, &[slots.len(), kv_heads, head_dim]);
        let d_src = up(&src);
        let d_slots = up(&slot_map);

        for page_dtype in [KvPageDType::F32, KvPageDType::Bf16, KvPageDType::Q8] {
            let mut c_pool = KvBlockPool::new(
                &c, 1, num_blocks, block_size, kv_heads, head_dim, page_dtype,
            )
            .unwrap();
            let mut g_pool =
                KvBlockPool::new(g, 1, num_blocks, block_size, kv_heads, head_dim, page_dtype)
                    .unwrap();

            {
                let (ck, _) = c_pool.layer_mut(0).unwrap();
                c.paged_kv_write(ck, &src, &slot_map, block_size, page_dtype)
                    .unwrap();
            }
            {
                let (gk, _) = g_pool.layer_mut(0).unwrap();
                g.paged_kv_write(gk, &d_src, &d_slots, block_size, page_dtype)
                    .unwrap();
            }

            let (ck, _) = c_pool.layer(0).unwrap();
            let (gk, _) = g_pool.layer(0).unwrap();
            let g_host = g.download(gk).unwrap();
            assert_page_pool_bits_eq(&format!("{name} {page_dtype:?}"), page_dtype, &g_host, ck);

            // Out-of-range slot must fail with OutOfRange and leave cache_pool unchanged.
            let mut bad_slots = slots.to_vec();
            *bad_slots.last_mut().unwrap() = total_slots as u32;
            let bad_slot_map = host_u32(&bad_slots, &[bad_slots.len()]);
            let (gk_mut, _) = g_pool.layer_mut(0).unwrap();
            let err = g.paged_kv_write(gk_mut, &d_src, &up(&bad_slot_map), block_size, page_dtype);
            assert!(
                matches!(
                    err,
                    Err(OjasError::OutOfRange {
                        op: "paged_kv_write",
                        ..
                    })
                ),
                "{name} {page_dtype:?}: expected OutOfRange, got {err:?}"
            );
            let (gk_after, _) = g_pool.layer(0).unwrap();
            let g_host_after = g.download(gk_after).unwrap();
            assert_page_pool_bits_eq(
                &format!("{name} {page_dtype:?} after OOB"),
                page_dtype,
                &g_host_after,
                ck,
            );
        }
    }
}

#[test]
fn paged_kv_write_nonfinite_leaves_pool_unmutated() {
    let c = cpu();
    let hb = host_budget();

    let num_blocks = 4usize;
    let block_size = 4usize;
    let kv_heads = 2usize;
    let head_dim = 16usize;

    let init_slots = host_u32(&[0, 5, 10], &[3]);
    let init_src = host(501, &[3, kv_heads, head_dim]);
    let mut bad_vals = host(502, &[3, kv_heads, head_dim]).to_f32_vec().unwrap();
    bad_vals[kv_heads * head_dim + 3] = f32::NAN;
    let bad_src = Tensor::from_f32(&bad_vals, &[3, kv_heads, head_dim], hb).unwrap();

    for page_dtype in [KvPageDType::F32, KvPageDType::Bf16, KvPageDType::Q8] {
        let g = fresh();
        let mut c_pool = KvBlockPool::new(
            &c, 1, num_blocks, block_size, kv_heads, head_dim, page_dtype,
        )
        .unwrap();
        let mut g_pool = KvBlockPool::new(
            &g, 1, num_blocks, block_size, kv_heads, head_dim, page_dtype,
        )
        .unwrap();

        let d_init_src = g.upload(&init_src).unwrap();
        let d_init_slots = g.upload(&init_slots).unwrap();
        let d_bad_src = g.upload(&bad_src).unwrap();

        {
            let (ck, _) = c_pool.layer_mut(0).unwrap();
            c.paged_kv_write(ck, &init_src, &init_slots, block_size, page_dtype)
                .unwrap();
        }
        {
            let (gk, _) = g_pool.layer_mut(0).unwrap();
            g.paged_kv_write(gk, &d_init_src, &d_init_slots, block_size, page_dtype)
                .unwrap();
        }
        g.sync().unwrap();

        // Write with NaN in src must report NonFinite and leave cache_pool untouched.
        let res = {
            let (gk, _) = g_pool.layer_mut(0).unwrap();
            g.paged_kv_write(gk, &d_bad_src, &d_init_slots, block_size, page_dtype)
        };
        let err = match res {
            Err(e) => e,
            Ok(()) => g.sync().unwrap_err(),
        };
        assert!(
            matches!(err, OjasError::NonFinite { .. }),
            "{page_dtype:?}: expected NonFinite, got {err:?}"
        );

        let (ck, _) = c_pool.layer(0).unwrap();
        let (gk, _) = g_pool.layer(0).unwrap();
        let g_host_after = g.download(gk).unwrap();
        assert_page_pool_bits_eq(
            &format!("nonfinite immutability {page_dtype:?}"),
            page_dtype,
            &g_host_after,
            ck,
        );
    }
}

#[test]
fn paged_kv_write_q8_all_zero_head_matches_pack_q8_head_and_cpu() {
    let g = gpu();
    let c = cpu();
    let hb = host_budget();

    let num_blocks = 2usize;
    let block_size = 4usize;
    let kv_heads = 2usize;
    let head_dim = 16usize;

    // Token 0: head 0 all zeros, head 1 non-zero; token 1: all zeros.
    let mut vals = vec![0.0f32; 2 * kv_heads * head_dim];
    for d in 0..head_dim {
        vals[head_dim + d] = (d as f32 - 7.5) * 0.25;
    }
    let src = Tensor::from_f32(&vals, &[2, kv_heads, head_dim], hb).unwrap();
    let slots = host_u32(&[1, 6], &[2]);

    let mut c_pool = KvBlockPool::new(
        &c,
        1,
        num_blocks,
        block_size,
        kv_heads,
        head_dim,
        KvPageDType::Q8,
    )
    .unwrap();
    let mut g_pool = KvBlockPool::new(
        g,
        1,
        num_blocks,
        block_size,
        kv_heads,
        head_dim,
        KvPageDType::Q8,
    )
    .unwrap();

    {
        let (ck, _) = c_pool.layer_mut(0).unwrap();
        c.paged_kv_write(ck, &src, &slots, block_size, KvPageDType::Q8)
            .unwrap();
    }
    {
        let (gk, _) = g_pool.layer_mut(0).unwrap();
        g.paged_kv_write(gk, &up(&src), &up(&slots), block_size, KvPageDType::Q8)
            .unwrap();
    }

    let (ck, _) = c_pool.layer(0).unwrap();
    let (gk, _) = g_pool.layer(0).unwrap();
    let g_host = g.download(gk).unwrap();
    assert_page_pool_bits_eq("q8 all-zero head", KvPageDType::Q8, &g_host, ck);

    let words_per_head = ojas_core::q8_words_per_head(head_dim);
    let mut expected_zero = vec![0u32; words_per_head];
    ojas_core::pack_q8_head(&vec![0.0f32; head_dim], &mut expected_zero);
    assert_eq!(expected_zero[0], 0.0f32.to_bits());

    let slot1_head0 =
        &g_host.u32_slice().unwrap()[kv_heads * words_per_head..(kv_heads + 1) * words_per_head];
    assert_eq!(slot1_head0, expected_zero.as_slice());
}

#[test]
fn paged_kv_attention_refuses_invalid_seq_lens_and_block_tables() {
    let g = gpu();
    let hb = host_budget();

    let batch = 2usize;
    let tq = 3usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 16usize;
    let num_blocks = 4usize;
    let block_size = 4usize;
    let max_blocks = 2usize;

    let q = up(&host(601, &[batch, tq, heads, head_dim]));
    let pool = KvBlockPool::new(
        g,
        1,
        num_blocks,
        block_size,
        kv_heads,
        head_dim,
        KvPageDType::F32,
    )
    .unwrap();
    let (gk, gv) = pool.layer(0).unwrap();

    // Case 1: seq_lens[0] < tq
    let bt_ok = up(&Tensor::from_u32(&[0, 1, 2, 3], &[batch, max_blocks], hb).unwrap());
    let sl_too_short = up(&Tensor::from_u32(&[2, 4], &[batch], hb).unwrap());
    let err = g.paged_kv_attention_forward(
        &q,
        gk,
        gv,
        &bt_ok,
        &sl_too_short,
        block_size,
        KvPageDType::F32,
        None,
    );
    assert!(
        matches!(
            err,
            Err(OjasError::OutOfRange {
                op: "paged_kv_attention_forward",
                ..
            })
        ),
        "sl < tq: expected OutOfRange, got {err:?}"
    );

    // Case 2: blocks_needed > max_blocks_per_seq (9 needs 3 blocks > 2)
    let sl_too_long = up(&Tensor::from_u32(&[4, 9], &[batch], hb).unwrap());
    let err = g.paged_kv_attention_forward(
        &q,
        gk,
        gv,
        &bt_ok,
        &sl_too_long,
        block_size,
        KvPageDType::F32,
        None,
    );
    assert!(
        matches!(
            err,
            Err(OjasError::OutOfRange {
                op: "paged_kv_attention_forward",
                ..
            })
        ),
        "blocks_needed > max_blocks: expected OutOfRange, got {err:?}"
    );

    // Case 3: phys >= num_blocks
    let bt_oob = up(&Tensor::from_u32(&[0, 1, 2, 4], &[batch, max_blocks], hb).unwrap());
    let sl_ok = up(&Tensor::from_u32(&[4, 8], &[batch], hb).unwrap());
    let err = g.paged_kv_attention_forward(
        &q,
        gk,
        gv,
        &bt_oob,
        &sl_ok,
        block_size,
        KvPageDType::F32,
        None,
    );
    assert!(
        matches!(
            err,
            Err(OjasError::OutOfRange {
                op: "paged_kv_attention_forward",
                ..
            })
        ),
        "phys >= num_blocks: expected OutOfRange, got {err:?}"
    );
}

#[test]
fn paged_kv_ops_refuse_exact_mode_on_wgpu() {
    let g = own().with_numerics(ojas_core::Numerics::Exact);
    let hb = host_budget();

    let mut pool = KvBlockPool::new(&g, 1, 2, 4, 2, 16, KvPageDType::F32).unwrap();
    let src = g.upload(&host(701, &[1, 2, 16])).unwrap();
    let slots = g.upload(&host_u32(&[0], &[1])).unwrap();
    let (gk_mut, _) = pool.layer_mut(0).unwrap();
    let err = g.paged_kv_write(gk_mut, &src, &slots, 4, KvPageDType::F32);
    assert!(
        matches!(
            err,
            Err(OjasError::Unsupported {
                op: "paged_kv_write",
                ..
            })
        ),
        "expected Unsupported in Exact mode for paged_kv_write, got {err:?}"
    );

    let q = g.upload(&host(702, &[1, 1, 2, 16])).unwrap();
    let bt = g
        .upload(&Tensor::from_u32(&[0], &[1, 1], hb).unwrap())
        .unwrap();
    let sl = g
        .upload(&Tensor::from_u32(&[1], &[1], hb).unwrap())
        .unwrap();
    let (gk, gv) = pool.layer(0).unwrap();
    let err = g.paged_kv_attention_forward(&q, gk, gv, &bt, &sl, 4, KvPageDType::F32, None);
    assert!(
        matches!(
            err,
            Err(OjasError::Unsupported {
                op: "paged_kv_attention_forward",
                ..
            })
        ),
        "expected Unsupported in Exact mode for paged_kv_attention_forward, got {err:?}"
    );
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
    // 11 tokens with two-, three- and four-way duplicates.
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
        // The slot map is checked on its host copy, so the call itself refuses
        // and records nothing for a later sync to report.
        let err = g
            .paged_kv_write(gk, &up(&new_src), &up(&oob_slots), block_size, page_dtype)
            .unwrap_err();
        g.sync().unwrap();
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

        // 3. Non-finite src + OOB slot -> the host-side slot check refuses the
        // call before the device scans src, so OutOfRange is what is reported.
        let err = g
            .paged_kv_write(gk, &up(&nf_src), &up(&oob_slots), block_size, page_dtype)
            .unwrap_err();
        g.sync().unwrap();
        assert!(
            matches!(
                err,
                OjasError::OutOfRange {
                    op: "paged_kv_write",
                    ..
                }
            ),
            "expected OutOfRange for a doubly bad call for {page_dtype:?}, got {err:?}"
        );
        assert_eq!(
            pool_bits(&g.download(gk).unwrap(), page_dtype),
            baseline,
            "combined fault paged_kv_write mutated pool for {page_dtype:?}"
        );
    }
}

#[test]
fn paged_kv_attention_bounds_refuse_before_dispatch_and_nonfinite_q_faults() {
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
    let err = g
        .paged_kv_attention_forward(
            &dq,
            gk,
            gv,
            &up(&bt_ok),
            &up(&sl_small),
            block_size,
            page_dtype,
            None,
        )
        .unwrap_err();
    g.sync().unwrap();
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
    let err = g
        .paged_kv_attention_forward(
            &dq,
            gk,
            gv,
            &up(&bt_ok),
            &up(&sl_too_big),
            block_size,
            page_dtype,
            Some(2),
        )
        .unwrap_err();
    g.sync().unwrap();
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
    let err = g
        .paged_kv_attention_forward(
            &dq,
            gk,
            gv,
            &up(&bt_bad_prefix),
            &up(&sl_6),
            block_size,
            page_dtype,
            Some(1),
        )
        .unwrap_err();
    g.sync().unwrap();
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

    // 4. Non-finite q + OOB seq_len -> refused by the host-side index check, so
    // OutOfRange is what is reported and nothing reaches the device.
    let mut nf_q_vals = hq.to_f32_vec().unwrap();
    nf_q_vals[0] = f32::INFINITY;
    let nf_q = Tensor::from_f32(&nf_q_vals, &[batch, tq, n_head, head_dim], hb).unwrap();
    let err = g
        .paged_kv_attention_forward(
            &up(&nf_q),
            gk,
            gv,
            &up(&bt_ok),
            &up(&sl_small),
            block_size,
            page_dtype,
            None,
        )
        .unwrap_err();
    g.sync().unwrap();
    assert!(
        matches!(
            err,
            OjasError::OutOfRange {
                op: "paged_kv_attention_forward",
                ..
            }
        ),
        "expected OutOfRange for a doubly bad call, got {err:?}"
    );

    // 5. Non-finite q with good indices -> NonFinite naming this op at the sync.
    let sl_ok = Tensor::from_u32(&[6], &[batch], hb).unwrap();
    let _ = g.paged_kv_attention_forward(
        &up(&nf_q),
        gk,
        gv,
        &up(&bt_ok),
        &up(&sl_ok),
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
        "expected NonFinite for a non-finite q, got {err:?}"
    );
}

#[test]
fn paged_kv_write_duplicate_slots_bounds_and_finiteness_atomicity() {
    let g = gpu();
    let c = cpu();
    let hb = host_budget();

    let num_blocks = 2usize;
    let block_size = 4usize;
    let n_kv_head = 2usize;
    let head_dim = 8usize;

    let h_src = host(401, &[4, n_kv_head, head_dim]);
    let h_dup_slots = Tensor::from_u32(&[3, 1, 3, 1], &[4], hb).unwrap();
    let h_oob_slots = Tensor::from_u32(&[0, 8, 2, 3], &[4], hb).unwrap();
    let h_ok_slots = Tensor::from_u32(&[0, 2, 4, 6], &[4], hb).unwrap();

    let mut bad_vals = h_src.to_f32_vec().unwrap();
    bad_vals[2 * n_kv_head * head_dim + 1] = f32::NAN;
    let h_bad_src = Tensor::from_f32(&bad_vals, &[4, n_kv_head, head_dim], hb).unwrap();

    for page_dtype in [KvPageDType::F32, KvPageDType::Bf16, KvPageDType::Q8] {
        let mut c_pool = KvBlockPool::new(
            &c, 1, num_blocks, block_size, n_kv_head, head_dim, page_dtype,
        )
        .unwrap();
        let mut g_pool = KvBlockPool::new(
            g, 1, num_blocks, block_size, n_kv_head, head_dim, page_dtype,
        )
        .unwrap();

        // Duplicate slots must resolve deterministically (last token wins) matching CPU.
        {
            let (ck, _) = c_pool.layer_mut(0).unwrap();
            c.paged_kv_write(ck, &h_src, &h_dup_slots, block_size, page_dtype)
                .unwrap();
        }
        {
            let (gk, _) = g_pool.layer_mut(0).unwrap();
            g.paged_kv_write(gk, &up(&h_src), &up(&h_dup_slots), block_size, page_dtype)
                .unwrap();
        }
        let c_bits = pool_bits(c_pool.layer(0).unwrap().0, page_dtype);
        let g_host_before = g.download(g_pool.layer(0).unwrap().0).unwrap();
        let g_bits_before = pool_bits(&g_host_before, page_dtype);
        assert_eq!(
            g_bits_before, c_bits,
            "duplicate-slot paged_kv_write({page_dtype:?}) diverged from CPU"
        );

        // Out-of-range slot must return OutOfRange and leave cache_pool untouched.
        {
            let (gk, _) = g_pool.layer_mut(0).unwrap();
            let err = g
                .paged_kv_write(gk, &up(&h_src), &up(&h_oob_slots), block_size, page_dtype)
                .unwrap_err();
            assert!(
                matches!(err, OjasError::OutOfRange { .. }),
                "{page_dtype:?}: expected OutOfRange, got {err:?}"
            );
        }
        let g_host_after_oob = g.download(g_pool.layer(0).unwrap().0).unwrap();
        assert_eq!(
            pool_bits(&g_host_after_oob, page_dtype),
            g_bits_before,
            "{page_dtype:?}: cache_pool mutated on OutOfRange"
        );

        // Non-finite input must report NonFinite and leave cache_pool untouched.
        {
            let (gk, _) = g_pool.layer_mut(0).unwrap();
            let res = g.paged_kv_write(
                gk,
                &up(&h_bad_src),
                &up(&h_ok_slots),
                block_size,
                page_dtype,
            );
            let err = match res {
                Err(e) => e,
                Ok(()) => g.sync().unwrap_err(),
            };
            assert!(
                matches!(err, OjasError::NonFinite { .. }),
                "{page_dtype:?}: expected NonFinite, got {err:?}"
            );
        }
        let g_host_after_nan = g.download(g_pool.layer(0).unwrap().0).unwrap();
        assert_eq!(
            pool_bits(&g_host_after_nan, page_dtype),
            g_bits_before,
            "{page_dtype:?}: cache_pool mutated on NonFinite"
        );
    }

    // Q8 all-zero head must encode scale as 0.0f matching CPU.
    let mut g_pool = KvBlockPool::new(
        g,
        1,
        num_blocks,
        block_size,
        n_kv_head,
        head_dim,
        KvPageDType::Q8,
    )
    .unwrap();
    let h_zeros = Tensor::from_f32(
        &vec![0.0f32; n_kv_head * head_dim],
        &[1, n_kv_head, head_dim],
        hb,
    )
    .unwrap();
    let h_slot0 = Tensor::from_u32(&[0], &[1], hb).unwrap();
    {
        let (gk, _) = g_pool.layer_mut(0).unwrap();
        g.paged_kv_write(
            gk,
            &up(&h_zeros),
            &up(&h_slot0),
            block_size,
            KvPageDType::Q8,
        )
        .unwrap();
    }
    let g_zero_host = g.download(g_pool.layer(0).unwrap().0).unwrap();
    let words = g_zero_host.u32_slice().unwrap();
    let q8_w = ojas_core::q8_words_per_head(head_dim);
    assert_eq!(words[0], 0.0f32.to_bits());
    assert_eq!(words[q8_w], 0.0f32.to_bits());
}

#[test]
fn paged_kv_attention_forward_reports_out_of_range() {
    let g = gpu();
    let hb = host_budget();

    let n_head = 4usize;
    let n_kv_head = 2usize;
    let head_dim = 8usize;
    let block_size = 4usize;
    let num_blocks = 2usize;
    let tq = 2usize;

    let g_pool = KvBlockPool::new(
        g,
        1,
        num_blocks,
        block_size,
        n_kv_head,
        head_dim,
        KvPageDType::F32,
    )
    .unwrap();
    let (gk, gv) = g_pool.layer(0).unwrap();
    let dq = up(&host(501, &[1, tq, n_head, head_dim]));

    let check_oor = |label: &str, bt: &[u32], sl: &[u32]| {
        let d_bt = up(&Tensor::from_u32(bt, &[1, bt.len()], hb).unwrap());
        let d_sl = up(&Tensor::from_u32(sl, &[1], hb).unwrap());
        let res = g.paged_kv_attention_forward(
            &dq,
            gk,
            gv,
            &d_bt,
            &d_sl,
            block_size,
            KvPageDType::F32,
            None,
        );
        let err = match res {
            Err(e) => e,
            Ok(out) => g.download(&out).unwrap_err(),
        };
        assert!(
            matches!(err, OjasError::OutOfRange { .. }),
            "{label}: expected OutOfRange, got {err:?}"
        );
    };

    // sl < tq (1 < 2)
    check_oor("sl < tq", &[0, 1], &[1]);
    // lb >= max_blocks (sl = 9 needs 3 blocks > max_blocks 2)
    check_oor("lb >= max_blocks", &[0, 1], &[9]);
    // phys >= num_blocks (block 2 >= num_blocks 2)
    check_oor("phys >= num_blocks", &[0, 2], &[5]);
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

#[test]
fn linear_quant_tiled_matches_cpu_at_partial_tiles() {
    let g = gpu();
    let c = cpu();
    let hb = host_budget();

    // 32 x 32 x 32 tiles: M and rows end mid-tile on both halves of the 2 x 2
    // sub-tile split, and M crosses from the per-element kernel (M <= 4).
    for (m, rows) in [(4usize, 33usize), (5, 1), (5, 17), (33, 15), (37, 45)] {
        let schemes = [
            (
                QuantScheme::Affine(AffineSpec::new(4, 32).unwrap()),
                96usize,
            ),
            (QuantScheme::Affine(AffineSpec::new(8, 128).unwrap()), 128),
            (QuantScheme::GgufQ4K, 512),
            (QuantScheme::GgufQ6K, 512),
            (QuantScheme::Int8PerChannel, 76),
        ];
        for (scheme, cols) in schemes {
            let hx = host(801 + m as u64, &[m, cols]);
            let hw = host(802 + rows as u64, &[rows, cols]);
            let src_w = match scheme {
                QuantScheme::Affine(_) => {
                    let bits: Vec<u16> = hw
                        .f32_slice()
                        .unwrap()
                        .iter()
                        .map(|&v| ojas_core::f32_to_bf16(v))
                        .collect();
                    Tensor::from_bf16_bits(&bits, &[rows, cols], hb).unwrap()
                }
                _ => hw,
            };
            let qw = QuantizedWeight::quantize(&src_w, scheme, hb).unwrap();
            let want = c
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
            let ds = qw.scales().map(up);
            let db = qw.biases().map(up);
            let got = g
                .linear_quant_forward(
                    &up(&hx),
                    &up(qw.packed()),
                    ds.as_ref(),
                    db.as_ref(),
                    scheme,
                    rows,
                    cols,
                )
                .unwrap();
            assert_close(
                &format!("linear_quant_forward(m={m}, rows={rows}, cols={cols}, {scheme:?})"),
                &got,
                &want,
                1e-3,
            );
        }
    }
}

#[test]
fn paged_kv_attention_covers_lane_counts_and_refuses_wide_heads() {
    let g = gpu();
    let c = cpu();
    let (block_size, num_blocks, tokens) = (4usize, 3usize, 9usize);

    // The kernel puts up to four elements on each of 64 lanes: cover a row
    // narrower than the lanes, ones ending mid-lane-group, and the 256 limit.
    for head_dim in [6usize, 64, 70, 130, 200, 256, 258] {
        let hq = host(901, &[1, 2, 2, head_dim]);
        let hk = host(902, &[tokens, 1, head_dim]);
        let hv = host(903, &[tokens, 1, head_dim]);
        let slots: Vec<u32> = (0..tokens as u32).collect();
        let hs = host_u32(&slots, &[tokens]);
        let bt = host_u32(&[0, 1, 2], &[1, 3]);
        let sl = host_u32(&[tokens as u32], &[1]);
        for dtype in [KvPageDType::F32, KvPageDType::Bf16, KvPageDType::Q8] {
            let mut cp =
                KvBlockPool::new(&c, 1, num_blocks, block_size, 1, head_dim, dtype).unwrap();
            let mut gp =
                KvBlockPool::new(g, 1, num_blocks, block_size, 1, head_dim, dtype).unwrap();
            let (ck, cv) = cp.layer_mut(0).unwrap();
            c.paged_kv_write(ck, &hk, &hs, block_size, dtype).unwrap();
            c.paged_kv_write(cv, &hv, &hs, block_size, dtype).unwrap();
            let (gk, gv) = gp.layer_mut(0).unwrap();
            g.paged_kv_write(gk, &up(&hk), &up(&hs), block_size, dtype)
                .unwrap();
            g.paged_kv_write(gv, &up(&hv), &up(&hs), block_size, dtype)
                .unwrap();
            let got = g.paged_kv_attention_forward(
                &up(&hq),
                gk,
                gv,
                &up(&bt),
                &up(&sl),
                block_size,
                dtype,
                None,
            );
            if head_dim > 256 {
                assert!(
                    matches!(
                        got,
                        Err(OjasError::UnsupportedHeadDim {
                            head_dim: 258,
                            limit: 256
                        })
                    ),
                    "{dtype:?}: expected UnsupportedHeadDim, got {got:?}"
                );
                continue;
            }
            let want = c
                .paged_kv_attention_forward(&hq, ck, cv, &bt, &sl, block_size, dtype, None)
                .unwrap();
            assert_close(
                &format!("paged_kv_attention(D={head_dim}, {dtype:?})"),
                &got.unwrap(),
                &want,
                1e-3,
            );
        }
    }
}

/// Write `heads` (one token per head row, one kv head) as Q8 on both backends
/// and compare every pool word.
fn assert_q8_write_matches_cpu(label: &str, vals: &[f32], head_dim: usize) {
    let g = gpu();
    let c = cpu();
    let n = vals.len() / head_dim;
    let page = KvPageDType::Q8;
    let src = Tensor::from_f32(vals, &[n, 1, head_dim], host_budget()).unwrap();
    let ids: Vec<u32> = (0..n as u32).collect();
    let slots = host_u32(&ids, &[n]);
    let mut c_pool = KvBlockPool::new(&c, 1, n, 1, 1, head_dim, page).unwrap();
    let mut g_pool = KvBlockPool::new(g, 1, n, 1, 1, head_dim, page).unwrap();
    let (ck, _) = c_pool.layer_mut(0).unwrap();
    c.paged_kv_write(ck, &src, &slots, 1, page).unwrap();
    let (gk, _) = g_pool.layer_mut(0).unwrap();
    g.paged_kv_write(gk, &up(&src), &up(&slots), 1, page)
        .unwrap();
    let got = g.download(gk).unwrap();
    assert_page_pool_bits_eq(label, page, &got, ck);
}

/// WGSL `/` is only good to 2.5 ULP, and Metal's `max / 127` was one ULP off
/// the CPU's. Sweep the significand and the exponent of the head maximum.
#[test]
fn paged_kv_write_q8_scale_is_correctly_rounded() {
    let head_dim = 4usize;
    let mut vals = Vec::new();
    for i in 0..4096u32 {
        let exp = 127 - 40 + i % 81;
        let max = f32::from_bits((exp << 23) | (i.wrapping_mul(0x9E37_79B1) >> 9));
        vals.extend([max, -max * 0.7, max * 0.3, 0.0]);
    }
    // Exact quotients and the ends of a binade.
    for max in [127.0, 254.0, 1.0, 2.0, 1.999_999_9, 1.000_000_1, 63.5] {
        vals.extend([-max, max * 0.5, max * 0.25, max * 0.1]);
    }
    assert_q8_write_matches_cpu("scale sweep", &vals, head_dim);
}

/// The CPU rounds a half code away from zero; WGSL `round` goes to even.
#[test]
fn paged_kv_write_q8_rounds_half_codes_away_from_zero() {
    // A maximum of 127 makes the scale exactly 1, so these are exact ties.
    let vals = [
        127.0,
        0.5,
        -0.5,
        1.5,
        2.5,
        -2.5,
        4.5,
        -126.5, //
        -127.0,
        0.499_999_97,
        -0.499_999_97,
        3.5,
        -4.5,
        6.5,
        100.5,
        0.0,
    ];
    assert_q8_write_matches_cpu("half codes", &vals, 8);
}
