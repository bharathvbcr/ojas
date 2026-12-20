//! Live `MetalBackend` parity tests for unified `linear_quant_forward`
//! (`Affine` g=32/64/128, `GgufQ4K`, `GgufQ6K`, `Int8PerChannel`),
//! `paged_kv_write`, `paged_kv_attention_forward` (`F32`, `Bf16`, `Q8`),
//! and `paged_kv_copy_blocks` against `CpuBackend`.
#![cfg(all(target_os = "macos", feature = "metal"))]

use ojas_core::{
    AffineSpec, BackendCore, BackendModule, BlockTable, Budget, KvBlockPool, KvPageDType, Numerics,
    QuantScheme, QuantizedWeight, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_metal::MetalBackend;

fn host(seed: u64, shape: &[usize], budget: &Budget) -> Tensor {
    let n: usize = shape.iter().product();
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
        out.push(u * 0.4 - 0.2);
    }
    Tensor::from_f32(&out, shape, budget).unwrap()
}

fn assert_close(metal: &MetalBackend, label: &str, got: &Tensor, want: &Tensor, tol: f32) {
    let g = metal.download(got).unwrap().to_f32_vec().unwrap();
    let w = want.to_f32_vec().unwrap();
    assert_eq!(g.len(), w.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in g.iter().zip(w.iter()).enumerate() {
        let d = (a - b).abs();
        assert!(
            d <= tol,
            "{label}[{i}]: metal={a} cpu={b} diff={d} > tol={tol}"
        );
    }
}

#[test]
fn linear_quant_forward_matches_cpu_across_all_schemes() {
    let hb = Budget::new(256 << 20);
    let cpu = CpuBackend::with_numerics(Budget::new(256 << 20), Numerics::Exact);
    let metal = MetalBackend::new(Budget::new(512 << 20)).unwrap();

    let rows = 64usize;
    let cols = 256usize;
    let hw = host(101, &[rows, cols], &hb);
    let bf_bits: Vec<u16> = hw
        .f32_slice()
        .unwrap()
        .iter()
        .map(|&v| ojas_core::f32_to_bf16(v))
        .collect();
    let hw_bf16 = Tensor::from_bf16_bits(&bf_bits, &[rows, cols], &hb).unwrap();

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

    for m in [1usize, 64] {
        let hx = host(200 + m as u64, &[m, cols], &hb);
        let dx = metal.upload(&hx).unwrap();
        for scheme in schemes {
            let src_w = match scheme {
                QuantScheme::Affine(_) => &hw_bf16,
                _ => &hw,
            };
            let qw = QuantizedWeight::quantize(src_w, scheme, &hb).unwrap();
            let cpu_y = cpu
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
            let dp = metal.upload(qw.packed()).unwrap();
            let ds = qw.scales().map(|s| metal.upload(s).unwrap());
            let db = qw.biases().map(|b| metal.upload(b).unwrap());
            let metal_y = metal
                .linear_quant_forward(&dx, &dp, ds.as_ref(), db.as_ref(), scheme, rows, cols)
                .unwrap();
            assert_close(
                &metal,
                &format!("linear_quant_forward(m={m}, {scheme:?})"),
                &metal_y,
                &cpu_y,
                1e-3,
            );
        }
    }
}

#[test]
fn paged_kv_unified_ops_match_cpu_all_page_dtypes() {
    let hb = Budget::new(256 << 20);
    let cpu = CpuBackend::with_numerics(Budget::new(256 << 20), Numerics::Exact);
    let metal = MetalBackend::new(Budget::new(512 << 20)).unwrap();

    let batch = 2usize;
    let n_head = 4usize;
    let n_kv_head = 2usize;
    let head_dim = 64usize;
    let block_size = 8usize;
    let num_blocks = 8usize;
    let q_len = 2usize;

    let hq = host(301, &[batch, q_len, n_head, head_dim], &hb);
    let hk0 = host(302, &[10, n_kv_head, head_dim], &hb);
    let hv0 = host(303, &[10, n_kv_head, head_dim], &hb);
    let hk1 = host(304, &[14, n_kv_head, head_dim], &hb);
    let hv1 = host(305, &[14, n_kv_head, head_dim], &hb);

    let mut t0 = BlockTable::new(block_size).unwrap();
    t0.push_block(5);
    t0.push_block(1);
    t0.advance(10).unwrap();

    let mut t1 = BlockTable::new(block_size).unwrap();
    t1.push_block(6);
    t1.push_block(2);
    t1.advance(14).unwrap();

    let (h_bt, h_ctx) = BlockTable::pack_batch(&[&t0, &t1], &hb).unwrap();
    let s0: Vec<u32> = (0..10).map(|p| t0.physical_slot(p).unwrap()).collect();
    let s1: Vec<u32> = (0..14).map(|p| t1.physical_slot(p).unwrap()).collect();
    let hs0 = Tensor::from_u32(&s0, &[10], &hb).unwrap();
    let hs1 = Tensor::from_u32(&s1, &[14], &hb).unwrap();

    for page_dtype in [KvPageDType::F32, KvPageDType::Bf16, KvPageDType::Q8] {
        let mut c_pool = KvBlockPool::new(
            &cpu, 1, num_blocks, block_size, n_kv_head, head_dim, page_dtype,
        )
        .unwrap();
        let mut m_pool = KvBlockPool::new(
            &metal, 1, num_blocks, block_size, n_kv_head, head_dim, page_dtype,
        )
        .unwrap();

        {
            let (ck, cv) = c_pool.layer_mut(0).unwrap();
            cpu.paged_kv_write(ck, &hk0, &hs0, block_size, page_dtype)
                .unwrap();
            cpu.paged_kv_write(cv, &hv0, &hs0, block_size, page_dtype)
                .unwrap();
            cpu.paged_kv_write(ck, &hk1, &hs1, block_size, page_dtype)
                .unwrap();
            cpu.paged_kv_write(cv, &hv1, &hs1, block_size, page_dtype)
                .unwrap();
        }
        {
            let (mk, mv) = m_pool.layer_mut(0).unwrap();
            metal
                .paged_kv_write(
                    mk,
                    &metal.upload(&hk0).unwrap(),
                    &metal.upload(&hs0).unwrap(),
                    block_size,
                    page_dtype,
                )
                .unwrap();
            metal
                .paged_kv_write(
                    mv,
                    &metal.upload(&hv0).unwrap(),
                    &metal.upload(&hs0).unwrap(),
                    block_size,
                    page_dtype,
                )
                .unwrap();
            metal
                .paged_kv_write(
                    mk,
                    &metal.upload(&hk1).unwrap(),
                    &metal.upload(&hs1).unwrap(),
                    block_size,
                    page_dtype,
                )
                .unwrap();
            metal
                .paged_kv_write(
                    mv,
                    &metal.upload(&hv1).unwrap(),
                    &metal.upload(&hs1).unwrap(),
                    block_size,
                    page_dtype,
                )
                .unwrap();
        }

        let (ck, cv) = c_pool.layer(0).unwrap();
        let (mk, mv) = m_pool.layer(0).unwrap();
        for window in [None, Some(6usize)] {
            let cpu_out = cpu
                .paged_kv_attention_forward(
                    &hq, ck, cv, &h_bt, &h_ctx, block_size, page_dtype, window,
                )
                .unwrap();
            let metal_out = metal
                .paged_kv_attention_forward(
                    &metal.upload(&hq).unwrap(),
                    mk,
                    mv,
                    &metal.upload(&h_bt).unwrap(),
                    &metal.upload(&h_ctx).unwrap(),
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
                &metal,
                &format!("paged_kv_attention_forward({page_dtype:?}, window={window:?})"),
                &metal_out,
                &cpu_out,
                tol,
            );
        }
    }

    // Verify paged_kv_copy_blocks on F32 pool.
    let mut c_pool = KvBlockPool::new(
        &cpu,
        1,
        num_blocks,
        block_size,
        n_kv_head,
        head_dim,
        KvPageDType::F32,
    )
    .unwrap();
    let mut m_pool = KvBlockPool::new(
        &metal,
        1,
        num_blocks,
        block_size,
        n_kv_head,
        head_dim,
        KvPageDType::F32,
    )
    .unwrap();
    let bm = Tensor::from_u32(&[5, 0, 1, 3], &[2, 2], &hb).unwrap();
    {
        let (ck, _) = c_pool.layer_mut(0).unwrap();
        cpu.paged_kv_write(ck, &hk0, &hs0, block_size, KvPageDType::F32)
            .unwrap();
        cpu.paged_kv_copy_blocks(ck, &bm).unwrap();
    }
    {
        let (mk, _) = m_pool.layer_mut(0).unwrap();
        metal
            .paged_kv_write(
                mk,
                &metal.upload(&hk0).unwrap(),
                &metal.upload(&hs0).unwrap(),
                block_size,
                KvPageDType::F32,
            )
            .unwrap();
        metal
            .paged_kv_copy_blocks(mk, &metal.upload(&bm).unwrap())
            .unwrap();
    }
    let (ck, _) = c_pool.layer(0).unwrap();
    let (mk, _) = m_pool.layer(0).unwrap();
    assert_close(&metal, "paged_kv_copy_blocks", mk, ck, 0.0);
}
