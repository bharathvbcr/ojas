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

fn assert_page_pool_bits_eq(label: &str, page_dtype: KvPageDType, got: &Tensor, want: &Tensor) {
    match page_dtype {
        KvPageDType::F32 => {
            let g_bits: Vec<u32> = got
                .f32_slice()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let w_bits: Vec<u32> = want
                .f32_slice()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(g_bits, w_bits, "{label} F32 bit mismatch");
        }
        KvPageDType::Bf16 => {
            assert_eq!(
                got.bf16_slice().unwrap(),
                want.bf16_slice().unwrap(),
                "{label} Bf16 bit mismatch"
            );
        }
        KvPageDType::Q8 => {
            assert_eq!(
                got.u32_slice().unwrap(),
                want.u32_slice().unwrap(),
                "{label} Q8 u32 bit mismatch"
            );
        }
    }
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
