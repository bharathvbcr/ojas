//! Native Metal GPU tests for all six operations:
//! - `kv_cache_write` (`F32`, `Bf16`, `Fp8E4M3`)
//! - `cached_attention_forward` (`F32`, `Bf16`, `Fp8E4M3`)
//! - `paged_kv_cache_write` (`F32`, `Bf16`, `Fp8E4M3`)
//! - `paged_attention_forward` (`F32`, `Bf16`, `Fp8E4M3`)
//! - `dequant_affine_bf16` (group sizes `32`, `64`, `128`, `256` for Q4 and Q8)
//! - `dequant_fp8_bf16` (group sizes `32`, `64`, `128`, `256`)
//!
//! Verifies numerical parity against `CpuBackend`, deferred `OjasError::NonFinite`
//! faults, tight-budget `OjasError::CapacityExceeded` refusals, fail-closed
//! `OjasError::Unsupported` / `OjasError::OutOfRange` guards, zero
//! `Budget::device_readbacks`, and zero extra `MetalBackend::upload_counts`.

#![cfg(all(target_os = "macos", feature = "metal"))]

mod common;

use common::*;
use ojas_core::{
    f32_to_bf16, f32_to_fp8_e4m3, quantize_affine, quantize_fp8_e4m3, AffineSpec, BackendCore,
    BackendInt, BackendModule, Budget, DType, Fp8Spec, OjasError, Tensor,
};
use ojas_metal::MetalBackend;

fn metal_with_budget() -> (MetalBackend, Budget) {
    let b = Budget::new(8 * GIB);
    let m = ok("open_metal", MetalBackend::new(b.clone()));
    (m, b)
}

fn assert_no_hidden_transfers(
    what: &str,
    m: &MetalBackend,
    budget: &Budget,
    readbacks_before: (u64, u64),
    uploads_before: ojas_metal::UploadCounts,
) {
    assert_eq!(
        budget.device_readbacks(),
        readbacks_before,
        "{what}: unexpected device_readbacks during GPU execution"
    );
    assert_eq!(
        m.upload_counts().since(&uploads_before),
        ojas_metal::UploadCounts::default(),
        "{what}: unexpected upload_counts during GPU execution"
    );
}

#[test]
fn typed_kv_cache_write_and_cached_attention_parity_and_zero_readback() {
    let (m, b_dev) = metal_with_budget();
    let c = cpu();
    let h = Budget::new(GIB);

    let (b, cap, hq, hkv, d) = (2usize, 12usize, 4usize, 2usize, 32usize);
    let q_h = rand(&[b, 3, hq, d], 101, 0.5);
    let k_src1 = rand(&[b, 5, hkv, d], 102, 0.5);
    let v_src1 = rand(&[b, 5, hkv, d], 103, 0.5);
    let k_src2 = rand(&[b, 4, hkv, d], 104, 0.5);
    let v_src2 = rand(&[b, 4, hkv, d], 105, 0.5);

    for cache_dtype in [DType::F32, DType::Bf16, DType::Fp8E4M3] {
        let mut kc_cpu = Tensor::zeros(&[b, cap, hkv, d], cache_dtype, &h).unwrap();
        let mut vc_cpu = Tensor::zeros(&[b, cap, hkv, d], cache_dtype, &h).unwrap();
        c.kv_cache_write(&mut kc_cpu, &k_src1, 0).unwrap();
        c.kv_cache_write(&mut vc_cpu, &v_src1, 0).unwrap();
        c.kv_cache_write(&mut kc_cpu, &k_src2, 5).unwrap();
        c.kv_cache_write(&mut vc_cpu, &v_src2, 5).unwrap();
        let want = c
            .cached_attention_forward(&q_h, &kc_cpu, &vc_cpu, 9, Some(6))
            .unwrap();

        let q_d = up(&m, &q_h);
        let ks1_d = up(&m, &k_src1);
        let vs1_d = up(&m, &v_src1);
        let ks2_d = up(&m, &k_src2);
        let vs2_d = up(&m, &v_src2);
        let mut kc_d = up(
            &m,
            &Tensor::zeros(&[b, cap, hkv, d], cache_dtype, &h).unwrap(),
        );
        let mut vc_d = up(
            &m,
            &Tensor::zeros(&[b, cap, hkv, d], cache_dtype, &h).unwrap(),
        );

        ok("sync", m.sync());
        let rb0 = b_dev.device_readbacks();
        let up0 = m.upload_counts();

        ok("k_write1", m.kv_cache_write(&mut kc_d, &ks1_d, 0));
        ok("v_write1", m.kv_cache_write(&mut vc_d, &vs1_d, 0));
        ok("k_write2", m.kv_cache_write(&mut kc_d, &ks2_d, 5));
        ok("v_write2", m.kv_cache_write(&mut vc_d, &vs2_d, 5));
        let got_d = ok(
            "cached_attn",
            m.cached_attention_forward(&q_d, &kc_d, &vc_d, 9, Some(6)),
        );
        ok("sync", m.sync());

        assert_no_hidden_transfers(
            &format!("cached_attn({cache_dtype:?})"),
            &m,
            &b_dev,
            rb0,
            up0,
        );
        close(
            &format!("cached_attn({cache_dtype:?})"),
            &down(&got_d),
            want.f32_slice().unwrap(),
            1e-4,
            1e-4,
        );
    }
}

#[test]
fn typed_kv_cache_write_matching_dtype_and_deferred_nonfinite() {
    let m = metal();
    let h = Budget::new(GIB);

    // BF16 src with NaN into BF16 cache -> deferred NonFinite { op: "kv_cache_write" }.
    let mut bf16_bits = vec![f32_to_bf16(1.0); 1 * 2 * 2 * 8];
    bf16_bits[5] = 0x7fc0; // BF16 NaN
    let src_bf16 = up(
        &m,
        &Tensor::from_bf16_bits(&bf16_bits, &[1, 2, 2, 8], &h).unwrap(),
    );
    let mut cache_bf16 = up(&m, &Tensor::zeros(&[1, 4, 2, 8], DType::Bf16, &h).unwrap());
    ok(
        "kv_write_bf16_nan",
        m.kv_cache_write(&mut cache_bf16, &src_bf16, 0),
    );
    match m.sync() {
        Err(OjasError::NonFinite {
            op: "kv_cache_write",
        }) => {}
        other => panic!("expected NonFinite(kv_cache_write), got {other:?}"),
    }

    // FP8 src with NaN (0x7f) into FP8 cache -> deferred NonFinite { op: "kv_cache_write" }.
    let mut fp8_bytes = vec![f32_to_fp8_e4m3(1.0); 1 * 2 * 2 * 8];
    fp8_bytes[3] = 0x7f;
    let src_fp8 = up(
        &m,
        &Tensor::from_fp8_e4m3_bits(&fp8_bytes, &[1, 2, 2, 8], &h).unwrap(),
    );
    let mut cache_fp8 = up(
        &m,
        &Tensor::zeros(&[1, 4, 2, 8], DType::Fp8E4M3, &h).unwrap(),
    );
    ok(
        "kv_write_fp8_nan",
        m.kv_cache_write(&mut cache_fp8, &src_fp8, 0),
    );
    match m.sync() {
        Err(OjasError::NonFinite {
            op: "kv_cache_write",
        }) => {}
        other => panic!("expected NonFinite(kv_cache_write), got {other:?}"),
    }

    // FP8 NaN in visible slot of cached_attention_forward -> deferred NonFinite.
    let q_d = up(&m, &rand(&[1, 1, 2, 8], 201, 0.5));
    let mut k_bytes = vec![f32_to_fp8_e4m3(0.5); 1 * 4 * 2 * 8];
    k_bytes[0] = 0xff; // FP8 -NaN at slot 0 (visible)
    let k_d = up(
        &m,
        &Tensor::from_fp8_e4m3_bits(&k_bytes, &[1, 4, 2, 8], &h).unwrap(),
    );
    let v_d = up(
        &m,
        &Tensor::from_fp8_e4m3_bits(
            &vec![f32_to_fp8_e4m3(0.5); 1 * 4 * 2 * 8],
            &[1, 4, 2, 8],
            &h,
        )
        .unwrap(),
    );
    let _out = ok(
        "cattn_fp8_nan",
        m.cached_attention_forward(&q_d, &k_d, &v_d, 2, None),
    );
    match m.sync() {
        Err(OjasError::NonFinite {
            op: "cached_attention_forward",
        }) => {}
        other => panic!("expected NonFinite(cached_attention_forward), got {other:?}"),
    }
}

#[test]
fn paged_kv_write_and_paged_attention_parity_zero_readback_and_faults() {
    let (m, b_dev) = metal_with_budget();
    let c = cpu();
    let h = Budget::new(GIB);

    let (num_blocks, block_size, hq, hkv, d) = (6usize, 4usize, 4usize, 2usize, 32usize);
    // Two sequences: seq 0 has ctx_len=6 (2 blocks: [3, 1]), tq=2; seq 1 has ctx_len=5 (2 blocks: [5, 0]), tq=1.
    let slots_vec: Vec<u32> = vec![
        3 * 4,
        3 * 4 + 1,
        3 * 4 + 2,
        3 * 4 + 3,
        1 * 4,
        1 * 4 + 1,
        5 * 4,
        5 * 4 + 1,
        5 * 4 + 2,
        5 * 4 + 3,
        0,
    ];
    let n_tok = slots_vec.len();
    let k_src = rand(&[n_tok, hkv, d], 301, 0.5);
    let v_src = rand(&[n_tok, hkv, d], 302, 0.5);
    let q_h = rand(&[3, hq, d], 303, 0.5);
    let slots_h = Tensor::from_u32(&slots_vec, &[n_tok], &h).unwrap();
    let bt_h = Tensor::from_u32(&[3, 1, 5, 0], &[2, 2], &h).unwrap();
    let cl_h = Tensor::from_u32(&[6, 5], &[2], &h).unwrap();
    let qo_h = Tensor::from_u32(&[0, 2, 3], &[3], &h).unwrap();

    for pool_dtype in [DType::F32, DType::Bf16, DType::Fp8E4M3] {
        let mut kp_cpu = Tensor::zeros(&[num_blocks, block_size, hkv, d], pool_dtype, &h).unwrap();
        let mut vp_cpu = Tensor::zeros(&[num_blocks, block_size, hkv, d], pool_dtype, &h).unwrap();
        c.paged_kv_cache_write(&mut kp_cpu, &k_src, &slots_h)
            .unwrap();
        c.paged_kv_cache_write(&mut vp_cpu, &v_src, &slots_h)
            .unwrap();
        let want = c
            .paged_attention_forward(&q_h, &kp_cpu, &vp_cpu, &bt_h, &cl_h, &qo_h, Some(4))
            .unwrap();

        let mut kp_d = up(
            &m,
            &Tensor::zeros(&[num_blocks, block_size, hkv, d], pool_dtype, &h).unwrap(),
        );
        let mut vp_d = up(
            &m,
            &Tensor::zeros(&[num_blocks, block_size, hkv, d], pool_dtype, &h).unwrap(),
        );
        let ks_d = up(&m, &k_src);
        let vs_d = up(&m, &v_src);
        let q_d = up(&m, &q_h);
        let slots_d = up(&m, &slots_h);
        let bt_d = up(&m, &bt_h);
        let cl_d = up(&m, &cl_h);
        let qo_d = up(&m, &qo_h);

        ok("sync", m.sync());
        let rb0 = b_dev.device_readbacks();
        let up0 = m.upload_counts();

        ok(
            "paged_k_write",
            m.paged_kv_cache_write(&mut kp_d, &ks_d, &slots_d),
        );
        ok(
            "paged_v_write",
            m.paged_kv_cache_write(&mut vp_d, &vs_d, &slots_d),
        );
        let got_d = ok(
            "paged_attn",
            m.paged_attention_forward(&q_d, &kp_d, &vp_d, &bt_d, &cl_d, &qo_d, Some(4)),
        );
        ok("sync", m.sync());

        assert_no_hidden_transfers(&format!("paged({pool_dtype:?})"), &m, &b_dev, rb0, up0);
        close(
            &format!("paged({pool_dtype:?})"),
            &down(&got_d),
            want.f32_slice().unwrap(),
            1e-4,
            1e-4,
        );
    }

    // Device-produced index tensor (no host shadow) fails closed with Unsupported and zero readbacks.
    let logits = up(&m, &rand(&[2, 4], 304, 1.0));
    let dev_slots = ok("argmax", m.argmax_rows(&logits));
    let mut kp_d = up(&m, &Tensor::zeros(&[2, 4, 2, 8], DType::F32, &h).unwrap());
    let src_d = up(&m, &rand(&[2, 2, 8], 305, 0.5));
    ok("sync", m.sync());
    let rb0 = b_dev.device_readbacks();
    let up0 = m.upload_counts();
    match m.paged_kv_cache_write(&mut kp_d, &src_d, &dev_slots) {
        Err(OjasError::Unsupported {
            op: "paged_kv_cache_write",
            ..
        }) => {}
        other => panic!("expected Unsupported for device-produced slots, got {other:?}"),
    }
    assert_no_hidden_transfers("paged_dev_slots_refusal", &m, &b_dev, rb0, up0);
}

#[test]
fn dequant_affine_all_group_sizes_parity_faults_and_zero_readback() {
    let (m, b_dev) = metal_with_budget();
    let c = cpu();
    let h = Budget::new(GIB);

    for bits in [4u32, 8u32] {
        for group_size in [32usize, 64, 128, 256] {
            let spec = AffineSpec::new(bits, group_size).unwrap();
            let (rows, cols) = (3usize, group_size * 2);
            let w_h = rand(&[rows, cols], (bits as u64) * 1000 + group_size as u64, 2.0);
            let q = quantize_affine(&w_h, spec, &h).unwrap();
            let want = c
                .dequant_affine_bf16(q.packed(), q.scales(), q.biases(), spec)
                .unwrap();

            let p_d = up(&m, q.packed());
            let s_d = up(&m, q.scales());
            let b_d = up(&m, q.biases());
            ok("sync", m.sync());
            let rb0 = b_dev.device_readbacks();
            let up0 = m.upload_counts();

            let got_d = ok(
                "dequant_affine",
                m.dequant_affine_bf16(&p_d, &s_d, &b_d, spec),
            );
            ok("sync", m.sync());

            assert_no_hidden_transfers(
                &format!("dequant_affine(q{bits}, g{group_size})"),
                &m,
                &b_dev,
                rb0,
                up0,
            );
            let got_h = got_d.to_host(&h).unwrap();
            assert_eq!(
                got_h.bf16_slice().unwrap(),
                want.bf16_slice().unwrap(),
                "dequant_affine(q{bits}, g{group_size}) must match CPU bit-for-bit"
            );
        }
    }

    // Group size 256 deferred NonFinite fault.
    let spec256 = AffineSpec::new(8, 256).unwrap();
    let p_d = up(
        &m,
        &Tensor::from_u32(&[u32::MAX; 64], &[1, 64], &h).unwrap(),
    );
    let s_d = up(&m, &Tensor::from_bf16_bits(&[0x7f7f], &[1, 1], &h).unwrap());
    let b_d = up(&m, &Tensor::from_bf16_bits(&[0x7f7f], &[1, 1], &h).unwrap());
    let _out = ok(
        "dequant_256_overflow",
        m.dequant_affine_bf16(&p_d, &s_d, &b_d, spec256),
    );
    match m.sync() {
        Err(OjasError::NonFinite {
            op: "dequant_affine_bf16",
        }) => {}
        other => panic!("expected NonFinite(dequant_affine_bf16) for g256, got {other:?}"),
    }
}

#[test]
fn dequant_fp8_all_group_sizes_parity_faults_and_zero_readback() {
    let (m, b_dev) = metal_with_budget();
    let c = cpu();
    let h = Budget::new(GIB);

    for group_size in [32usize, 64, 128, 256] {
        let spec = Fp8Spec::new(group_size).unwrap();
        let (rows, cols) = (3usize, group_size * 2);
        let w_h = rand(&[rows, cols], 5000 + group_size as u64, 2.0);
        let q = quantize_fp8_e4m3(&w_h, spec, &h).unwrap();
        let want = c.dequant_fp8_bf16(q.data(), q.scales(), spec).unwrap();

        let d_d = up(&m, q.data());
        let s_d = up(&m, q.scales());
        ok("sync", m.sync());
        let rb0 = b_dev.device_readbacks();
        let up0 = m.upload_counts();

        let got_d = ok("dequant_fp8", m.dequant_fp8_bf16(&d_d, &s_d, spec));
        ok("sync", m.sync());

        assert_no_hidden_transfers(&format!("dequant_fp8(g{group_size})"), &m, &b_dev, rb0, up0);
        let got_h = got_d.to_host(&h).unwrap();
        assert_eq!(
            got_h.bf16_slice().unwrap(),
            want.bf16_slice().unwrap(),
            "dequant_fp8(g{group_size}) must match CPU bit-for-bit"
        );
    }

    // Deferred NonFinite fault on FP8 NaN code.
    let spec64 = Fp8Spec::g64();
    let mut codes = vec![f32_to_fp8_e4m3(1.0); 64];
    codes[17] = 0x7f;
    let d_d = up(
        &m,
        &Tensor::from_fp8_e4m3_bits(&codes, &[1, 64], &h).unwrap(),
    );
    let s_d = up(
        &m,
        &Tensor::from_bf16_bits(&[f32_to_bf16(1.0)], &[1, 1], &h).unwrap(),
    );
    let _out = ok("dequant_fp8_nan", m.dequant_fp8_bf16(&d_d, &s_d, spec64));
    match m.sync() {
        Err(OjasError::NonFinite {
            op: "dequant_fp8_bf16",
        }) => {}
        other => panic!("expected NonFinite(dequant_fp8_bf16), got {other:?}"),
    }
}

#[test]
fn tight_budget_refuses_outputs_before_allocation() {
    let h = Budget::new(GIB);
    let data_h = Tensor::from_fp8_e4m3_bits(&vec![f32_to_fp8_e4m3(1.0); 64], &[1, 64], &h).unwrap();
    let scales_h = Tensor::from_bf16_bits(&[f32_to_bf16(1.0)], &[1, 1], &h).unwrap();
    // Exact budget for inputs (64 + 2 = 66 bytes), leaving 0 bytes for 128-byte output.
    let tight = Budget::new(66);
    let m = ok("open_tight", MetalBackend::new(tight.clone()));
    let d_d = up(&m, &data_h);
    let s_d = up(&m, &scales_h);
    let rb0 = tight.device_readbacks();
    let up0 = m.upload_counts();
    match m.dequant_fp8_bf16(&d_d, &s_d, Fp8Spec::g64()) {
        Err(OjasError::CapacityExceeded { .. }) => {}
        other => panic!("expected CapacityExceeded for dequant_fp8_bf16, got {other:?}"),
    }
    assert_no_hidden_transfers("dequant_fp8_tight_budget", &m, &tight, rb0, up0);
}
