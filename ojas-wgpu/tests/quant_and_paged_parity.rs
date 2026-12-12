//! GPU parity tests for affine Q4/Q8 (configurable group sizes), OCP FP8
//! E4M3FN dequantization, BF16/FP8 KV caches, and paged KV-cache write and
//! attention against the CPU reference oracle.

mod common;

use common::*;
use ojas_core::{
    quantize_affine, quantize_fp8_e4m3, AffineSpec, BackendCore, BackendModule, DType, Fp8Spec,
    Tensor,
};

#[test]
fn dequant_affine_bf16_matches_cpu_across_group_sizes() {
    let g = gpu();
    let c = cpu();
    let b = host_budget();

    let rows = 5;
    let cols = 256;
    let w = c.to_bf16(&host(42, &[rows, cols])).unwrap();

    for bits in [4u32, 8u32] {
        for group_size in [32usize, 64, 128, 256] {
            let spec = AffineSpec::new(bits, group_size).unwrap();
            let q = quantize_affine(&w, spec, b).unwrap();
            let cpu_out = c
                .dequant_affine_bf16(q.packed(), q.scales(), q.biases(), spec)
                .unwrap();

            let dp = up(q.packed());
            let ds = up(q.scales());
            let db = up(q.biases());
            let gpu_out = g.dequant_affine_bf16(&dp, &ds, &db, spec).unwrap();
            let gpu_host = g.download(&gpu_out).unwrap();

            assert_eq!(
                gpu_host.bf16_slice().unwrap(),
                cpu_out.bf16_slice().unwrap(),
                "bits={bits}, group_size={group_size} mismatch"
            );
        }
    }
}

#[test]
fn dequant_fp8_bf16_matches_cpu_across_granularity() {
    let g = gpu();
    let c = cpu();
    let b = host_budget();

    let rows = 7;
    let cols = 256;
    let w = host(99, &[rows, cols]);

    for group_size in [32usize, 64, 128, 256] {
        let spec = Fp8Spec::new(group_size).unwrap();
        let q = quantize_fp8_e4m3(&w, spec, b).unwrap();
        let cpu_out = c.dequant_fp8_bf16(q.data(), q.scales(), spec).unwrap();

        let dd = up(q.data());
        let ds = up(q.scales());
        let gpu_out = g.dequant_fp8_bf16(&dd, &ds, spec).unwrap();
        let gpu_host = g.download(&gpu_out).unwrap();

        assert_eq!(
            gpu_host.bf16_slice().unwrap(),
            cpu_out.bf16_slice().unwrap(),
            "spec={spec:?} mismatch"
        );
    }
}

#[test]
fn typed_kv_cache_write_and_attention_match_cpu() {
    let g = gpu();
    let c = cpu();
    let b = host_budget();

    let batch = 2;
    let cap = 16;
    let kv_heads = 2;
    let heads = 4;
    let head_dim = 16;
    let prefill = 6;
    let decode = 1;

    for dtype in [DType::F32, DType::Bf16, DType::Fp8E4m3] {
        let mut ck = Tensor::zeros(&[batch, cap, kv_heads, head_dim], dtype, b).unwrap();
        let mut cv = Tensor::zeros(&[batch, cap, kv_heads, head_dim], dtype, b).unwrap();
        let mut gk = up(&ck);
        let mut gv = up(&cv);

        let k_pre = host(10, &[batch, prefill, kv_heads, head_dim]);
        let v_pre = host(11, &[batch, prefill, kv_heads, head_dim]);
        let q_pre = host(12, &[batch, prefill, heads, head_dim]);

        c.kv_cache_write(&mut ck, &k_pre, 0).unwrap();
        c.kv_cache_write(&mut cv, &v_pre, 0).unwrap();
        let cy_pre = c
            .cached_attention_forward(&q_pre, &ck, &cv, prefill, None)
            .unwrap();

        g.kv_cache_write(&mut gk, &up(&k_pre), 0).unwrap();
        g.kv_cache_write(&mut gv, &up(&v_pre), 0).unwrap();
        let gy_pre = g
            .cached_attention_forward(&up(&q_pre), &gk, &gv, prefill, None)
            .unwrap();
        close(&format!("prefill {dtype:?}"), &gy_pre, &cy_pre);

        // Decode step with sliding window.
        let k_dec = host(20, &[batch, decode, kv_heads, head_dim]);
        let v_dec = host(21, &[batch, decode, kv_heads, head_dim]);
        let q_dec = host(22, &[batch, decode, heads, head_dim]);

        c.kv_cache_write(&mut ck, &k_dec, prefill).unwrap();
        c.kv_cache_write(&mut cv, &v_dec, prefill).unwrap();
        let cy_dec = c
            .cached_attention_forward(&q_dec, &ck, &cv, prefill + decode, Some(4))
            .unwrap();

        g.kv_cache_write(&mut gk, &up(&k_dec), prefill).unwrap();
        g.kv_cache_write(&mut gv, &up(&v_dec), prefill).unwrap();
        let gy_dec = g
            .cached_attention_forward(&up(&q_dec), &gk, &gv, prefill + decode, Some(4))
            .unwrap();
        close(&format!("decode {dtype:?}"), &gy_dec, &cy_dec);
    }
}

#[test]
fn paged_kv_write_and_attention_match_cpu() {
    let g = gpu();
    let c = cpu();
    let b = host_budget();

    let num_blocks = 8;
    let block_size = 4;
    let kv_heads = 2;
    let heads = 4;
    let head_dim = 16;

    // 2 sequences with interleaved non-contiguous block assignments:
    // seq 0 (len 6): blocks [5, 1] -> slots 20..24, 4..6
    // seq 1 (len 5): blocks [2, 6] -> slots 8..12, 24..25
    let bt_data = vec![5u32, 1, 2, 6];
    let bt = host_u32(&bt_data, &[2, 2]);
    let write_slots = vec![20u32, 21, 22, 23, 4, 5, 8, 9, 10, 11, 24];
    let slot_map = host_u32(&write_slots, &[write_slots.len()]);

    let k_src = host(30, &[write_slots.len(), kv_heads, head_dim]);
    let v_src = host(31, &[write_slots.len(), kv_heads, head_dim]);

    // Mixed batch query: 3 prefill tokens from seq 0 (ctx_len 6, positions 3, 4, 5)
    // + 1 decode token from seq 1 (ctx_len 5, position 4).
    let q_toks = host(32, &[4, heads, head_dim]);
    let context_lens = host_u32(&[6, 5], &[2]);
    let query_offsets = host_u32(&[0, 3, 4], &[3]);

    for dtype in [DType::F32, DType::Bf16, DType::Fp8E4m3] {
        let mut ck_pool =
            Tensor::zeros(&[num_blocks, block_size, kv_heads, head_dim], dtype, b).unwrap();
        let mut cv_pool =
            Tensor::zeros(&[num_blocks, block_size, kv_heads, head_dim], dtype, b).unwrap();
        let mut gk_pool = up(&ck_pool);
        let mut gv_pool = up(&cv_pool);

        c.paged_kv_cache_write(&mut ck_pool, &k_src, &slot_map)
            .unwrap();
        c.paged_kv_cache_write(&mut cv_pool, &v_src, &slot_map)
            .unwrap();

        g.paged_kv_cache_write(&mut gk_pool, &up(&k_src), &up(&slot_map))
            .unwrap();
        g.paged_kv_cache_write(&mut gv_pool, &up(&v_src), &up(&slot_map))
            .unwrap();

        for window in [None, Some(3)] {
            let cy = c
                .paged_attention_forward(
                    &q_toks,
                    &ck_pool,
                    &cv_pool,
                    &bt,
                    &context_lens,
                    &query_offsets,
                    window,
                )
                .unwrap();
            let gy = g
                .paged_attention_forward(
                    &up(&q_toks),
                    &gk_pool,
                    &gv_pool,
                    &up(&bt),
                    &up(&context_lens),
                    &up(&query_offsets),
                    window,
                )
                .unwrap();
            close(&format!("paged_attn {dtype:?} win={window:?}"), &gy, &cy);
        }
    }
}
