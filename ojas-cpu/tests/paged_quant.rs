//! CPU `Numerics::Exact` tests for paged KV ops and unified fused quantized linear ops.

use ojas_core::{
    AffineSpec, BackendModule, BlockTable, Budget, DType, KvBlockPool, KvPageDType, Numerics,
    OjasError, QuantScheme, QuantizedWeight, Tensor,
};
use ojas_cpu::CpuBackend;

fn deterministic_vec(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 2.0
        })
        .collect()
}

#[test]
fn paged_attention_f32_matches_cached_attention_bit_for_bit() {
    let budget = Budget::new(32 << 20);
    let cpu = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let (h, hkv, d, seq_len, block_size) = (4, 2, 16, 11, 4);

    let k_data = deterministic_vec(seq_len * hkv * d, 101);
    let v_data = deterministic_vec(seq_len * hkv * d, 202);
    let q_data = deterministic_vec(h * d, 303);

    // Reference: contiguous cached_attention_forward
    let mut k_cache = Tensor::zeros(&[1, seq_len, hkv, d], DType::F32, &budget).unwrap();
    let mut v_cache = Tensor::zeros(&[1, seq_len, hkv, d], DType::F32, &budget).unwrap();
    let k_src_4d = Tensor::from_f32(&k_data, &[1, seq_len, hkv, d], &budget).unwrap();
    let v_src_4d = Tensor::from_f32(&v_data, &[1, seq_len, hkv, d], &budget).unwrap();
    cpu.kv_cache_write(&mut k_cache, &k_src_4d, 0).unwrap();
    cpu.kv_cache_write(&mut v_cache, &v_src_4d, 0).unwrap();
    let q = Tensor::from_f32(&q_data, &[1, 1, h, d], &budget).unwrap();
    let expected = cpu
        .cached_attention_forward(&q, &k_cache, &v_cache, seq_len, None)
        .unwrap();

    // Paged KV pool with non-contiguous block mapping [5, 2, 7]
    let mut pool = KvBlockPool::new(&cpu, 1, 8, block_size, hkv, d, KvPageDType::F32).unwrap();
    let mut bt = BlockTable::new(block_size).unwrap();
    for phys in [5u32, 2, 7] {
        bt.push_block(phys);
    }
    bt.advance(seq_len).unwrap();
    let slots: Vec<u32> = (0..seq_len).map(|p| bt.physical_slot(p).unwrap()).collect();
    let slot_tensor = Tensor::from_u32(&slots, &[seq_len], &budget).unwrap();
    let k_src = Tensor::from_f32(&k_data, &[seq_len, hkv, d], &budget).unwrap();
    let v_src = Tensor::from_f32(&v_data, &[seq_len, hkv, d], &budget).unwrap();

    {
        let (kp, vp) = pool.layer_mut(0).unwrap();
        cpu.paged_kv_write(kp, &k_src, &slot_tensor, block_size, KvPageDType::F32)
            .unwrap();
        cpu.paged_kv_write(vp, &v_src, &slot_tensor, block_size, KvPageDType::F32)
            .unwrap();
    }

    let (bt_t, sl_t) = BlockTable::pack_batch(&[&bt], &budget).unwrap();
    let (kp, vp) = pool.layer(0).unwrap();
    let actual = cpu
        .paged_kv_attention_forward(&q, kp, vp, &bt_t, &sl_t, block_size, KvPageDType::F32, None)
        .unwrap();

    assert_eq!(
        actual.to_f32_vec().unwrap(),
        expected.to_f32_vec().unwrap(),
        "F32 paged attention must match cached_attention_forward bit-for-bit"
    );
}

#[test]
fn paged_attention_bf16_and_q8_match_f32_within_tolerance() {
    let budget = Budget::new(32 << 20);
    let cpu = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let (h, hkv, d, seq_len, block_size) = (4, 2, 16, 9, 4);

    let k_data = deterministic_vec(seq_len * hkv * d, 11);
    let v_data = deterministic_vec(seq_len * hkv * d, 22);
    let q_data = deterministic_vec(h * d, 33);
    let q = Tensor::from_f32(&q_data, &[1, 1, h, d], &budget).unwrap();
    let k_src = Tensor::from_f32(&k_data, &[seq_len, hkv, d], &budget).unwrap();
    let v_src = Tensor::from_f32(&v_data, &[seq_len, hkv, d], &budget).unwrap();

    let run = |page_dtype: KvPageDType| -> Vec<f32> {
        let mut pool = KvBlockPool::new(&cpu, 1, 6, block_size, hkv, d, page_dtype).unwrap();
        let mut bt = BlockTable::new(block_size).unwrap();
        pool.ensure_blocks_for(&mut bt, seq_len).unwrap();
        bt.advance(seq_len).unwrap();
        let slots: Vec<u32> = (0..seq_len).map(|p| bt.physical_slot(p).unwrap()).collect();
        let slot_t = Tensor::from_u32(&slots, &[seq_len], &budget).unwrap();
        {
            let (kp, vp) = pool.layer_mut(0).unwrap();
            cpu.paged_kv_write(kp, &k_src, &slot_t, block_size, page_dtype)
                .unwrap();
            cpu.paged_kv_write(vp, &v_src, &slot_t, block_size, page_dtype)
                .unwrap();
        }
        let (bt_t, sl_t) = BlockTable::pack_batch(&[&bt], &budget).unwrap();
        let (kp, vp) = pool.layer(0).unwrap();
        cpu.paged_kv_attention_forward(&q, kp, vp, &bt_t, &sl_t, block_size, page_dtype, None)
            .unwrap()
            .to_f32_vec()
            .unwrap()
    };

    let f32_out = run(KvPageDType::F32);
    let bf16_out = run(KvPageDType::Bf16);
    let q8_out = run(KvPageDType::Q8);

    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    assert!(max_diff(&f32_out, &bf16_out) < 2e-2);
    assert!(max_diff(&f32_out, &q8_out) < 2e-2);
}

#[test]
fn fused_linear_quant_forward_covers_all_schemes_and_refuses_non_finite() {
    let budget = Budget::new(32 << 20);
    let cpu = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let (m, rows, cols) = (3, 8, 256);

    let x_vals = deterministic_vec(m * cols, 777);
    let w_vals: Vec<f32> = deterministic_vec(rows * cols, 888)
        .into_iter()
        .map(|v| ojas_core::bf16_to_f32(ojas_core::f32_to_bf16(v)))
        .collect();
    let x = Tensor::from_f32(&x_vals, &[m, cols], &budget).unwrap();
    let w = Tensor::from_f32(&w_vals, &[rows, cols], &budget).unwrap();
    let dense_y = cpu.linear_forward(&x, &w).unwrap().to_f32_vec().unwrap();

    let schemes = [
        (QuantScheme::Affine(AffineSpec::new(4, 32).unwrap()), 1.5),
        (QuantScheme::Affine(AffineSpec::new(8, 32).unwrap()), 0.1),
        (QuantScheme::Affine(AffineSpec::new(4, 64).unwrap()), 1.5),
        (QuantScheme::Affine(AffineSpec::new(8, 64).unwrap()), 0.1),
        (QuantScheme::Affine(AffineSpec::new(4, 128).unwrap()), 1.5),
        (QuantScheme::Affine(AffineSpec::new(8, 128).unwrap()), 0.1),
        (QuantScheme::GgufQ4K, 1.5),
        (QuantScheme::GgufQ6K, 0.25),
        (QuantScheme::Int8PerChannel, 0.1),
    ];

    for (scheme, tol) in schemes {
        let qw = QuantizedWeight::quantize(&w, scheme, &budget).unwrap();
        let y = cpu
            .linear_quant_forward(
                &x,
                qw.packed(),
                qw.scales(),
                qw.biases(),
                scheme,
                rows,
                cols,
            )
            .unwrap()
            .to_f32_vec()
            .unwrap();

        // 1. Exact match against explicit row-dequantized dense matmul.
        let mut w_deq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            qw.dequantize_row_f32(r, &mut w_deq[r * cols..(r + 1) * cols])
                .unwrap();
        }
        let w_deq_t = Tensor::from_f32(&w_deq, &[rows, cols], &budget).unwrap();
        let ref_y = cpu
            .linear_forward(&x, &w_deq_t)
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert_eq!(
            y, ref_y,
            "scheme {scheme:?} fused output must match exact dequant matmul"
        );

        // 2. Quantization error vs original dense weight is bounded.
        let max_err = dense_y
            .iter()
            .zip(&y)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < tol,
            "scheme {scheme:?} max_err={max_err} >= tol={tol}"
        );

        // Non-finite input must be refused.
        let mut bad_x = x_vals.clone();
        bad_x[0] = f32::NAN;
        let bad_t = Tensor::from_f32(&bad_x, &[m, cols], &budget).unwrap();
        let err = cpu
            .linear_quant_forward(
                &bad_t,
                qw.packed(),
                qw.scales(),
                qw.biases(),
                scheme,
                rows,
                cols,
            )
            .unwrap_err();
        assert!(
            matches!(err, OjasError::NonFinite { .. }),
            "{scheme:?}: {err:?}"
        );
    }
}
