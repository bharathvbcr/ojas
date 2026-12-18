//! Native 4D `DType::Bool` attention masks on `CpuBackend`:
//! - Branched tree masks (zero cross-branch leakage)
//! - Broadcast masks (`Bm=1`, `Hm=1`, `Tqm=1`) and GQA (`H > Hkv`)
//! - Composition with finite `bias`, `causal`, `window`, `radius`, `key_lens`
//! - All-masked rows (`0.0` output, `0.0` lse, `0.0` gradients, no `NonFinite`)
//! - Fail-closed `OjasError::NonFinite` on non-finite `bias` when `allow_neg_inf_bias == false`
//! - Exact bit-identity across thread counts (1T vs 4T)
//! - Exact bit-identity with `causal_sdpa_forward` / `causal_sdpa_backward`
//! - `cached_attention_masked_forward` (F32, BF16, FP8, ring wrap, broadcast, all-masked)

use ojas_core::{
    AttentionOpts, BackendFloat, BackendModule, Budget, DType, Numerics, OjasError, Tensor,
};
use ojas_cpu::CpuBackend;

fn backend(threads: usize) -> CpuBackend {
    CpuBackend::with_threads(Budget::new(1 << 40), threads)
        .unwrap()
        .with_numerics(Numerics::Exact)
}

fn f32_tensor(vals: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_f32(vals, shape, &Budget::new(u64::MAX)).unwrap()
}

fn bool_tensor(vals: &[bool], shape: &[usize]) -> Tensor {
    Tensor::from_bool(vals, shape, &Budget::new(u64::MAX)).unwrap()
}

fn u32_tensor(vals: &[u32], shape: &[usize]) -> Tensor {
    Tensor::from_u32(vals, shape, &Budget::new(u64::MAX)).unwrap()
}

fn deterministic(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * amp
        })
        .collect()
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.f32_slice().unwrap().iter().map(|v| v.to_bits()).collect()
}

/// Build a branched tree mask of shape `[1, 1, 6, 6]`:
/// - positions 0, 1: shared causal prefix
/// - positions 2, 3: branch A (sees 0..=1 and causal within {2, 3})
/// - positions 4, 5: branch B (sees 0..=1 and causal within {4, 5}; cannot see {2, 3})
fn tree_mask_6() -> Vec<bool> {
    let mut m = vec![false; 36];
    let allow = [
        vec![0],
        vec![0, 1],
        vec![0, 1, 2],
        vec![0, 1, 2, 3],
        vec![0, 1, 4],
        vec![0, 1, 4, 5],
    ];
    for (i, js) in allow.iter().enumerate() {
        for &j in js {
            m[i * 6 + j] = true;
        }
    }
    m
}

#[test]
fn branched_tree_mask_prevents_cross_branch_leakage_fwd_and_bwd() {
    let b = backend(1);
    let (batch, heads, kv_heads, seq, dim) = (2, 4, 2, 6, 8);
    let q = f32_tensor(
        &deterministic(batch * heads * seq * dim, 1, 0.5),
        &[batch, heads, seq, dim],
    );
    let mut k_data = deterministic(batch * kv_heads * seq * dim, 2, 0.5);
    let mut v_data = deterministic(batch * kv_heads * seq * dim, 3, 0.5);
    let dy = f32_tensor(
        &deterministic(batch * heads * seq * dim, 4, 0.5),
        &[batch, heads, seq, dim],
    );
    let mask = bool_tensor(&tree_mask_6(), &[1, 1, seq, seq]);

    let k1 = f32_tensor(&k_data, &[batch, kv_heads, seq, dim]);
    let v1 = f32_tensor(&v_data, &[batch, kv_heads, seq, dim]);
    let opts = AttentionOpts {
        mask: Some(&mask),
        ..Default::default()
    };
    let (out1, lse1) = b.attention_forward_saving(&q, &k1, &v1, opts).unwrap();
    let g1 = b
        .attention_backward(&q, &k1, &v1, &out1, &lse1, &dy, opts, false)
        .unwrap();

    // Perturb branch B keys & values (positions 4, 5) heavily.
    for bi in 0..batch {
        for hi in 0..kv_heads {
            for pos in [4, 5] {
                for di in 0..dim {
                    let idx = ((bi * kv_heads + hi) * seq + pos) * dim + di;
                    k_data[idx] += 3.5;
                    v_data[idx] -= 4.25;
                }
            }
        }
    }
    let k2 = f32_tensor(&k_data, &[batch, kv_heads, seq, dim]);
    let v2 = f32_tensor(&v_data, &[batch, kv_heads, seq, dim]);
    let (out2, lse2) = b.attention_forward_saving(&q, &k2, &v2, opts).unwrap();
    let g2 = b
        .attention_backward(&q, &k2, &v2, &out2, &lse2, &dy, opts, false)
        .unwrap();

    // Prefix (0, 1) and Branch A (2, 3) outputs, LSEs, and dQ must be bit-identical.
    let o1s = out1.f32_slice().unwrap();
    let o2s = out2.f32_slice().unwrap();
    let l1s = lse1.f32_slice().unwrap();
    let l2s = lse2.f32_slice().unwrap();
    let dq1s = g1.q.f32_slice().unwrap();
    let dq2s = g2.q.f32_slice().unwrap();
    for bi in 0..batch {
        for hi in 0..heads {
            for pos in 0..4 {
                let l_idx = (bi * heads + hi) * seq + pos;
                assert_eq!(l1s[l_idx].to_bits(), l2s[l_idx].to_bits());
                for di in 0..dim {
                    let idx = l_idx * dim + di;
                    assert_eq!(o1s[idx].to_bits(), o2s[idx].to_bits());
                    assert_eq!(dq1s[idx].to_bits(), dq2s[idx].to_bits());
                }
            }
        }
    }
    // Branch B (4, 5) must actually differ so the test is non-vacuous.
    let mut branch_b_differs = false;
    for bi in 0..batch {
        for hi in 0..heads {
            for pos in 4..6 {
                let idx = ((bi * heads + hi) * seq + pos) * dim;
                if o1s[idx].to_bits() != o2s[idx].to_bits() {
                    branch_b_differs = true;
                }
            }
        }
    }
    assert!(
        branch_b_differs,
        "branch B output should change when branch B K/V are perturbed"
    );
}

#[test]
fn lower_triangular_bool_mask_is_bit_identical_to_causal_sdpa() {
    let b = backend(1);
    let (batch, heads, kv_heads, seq, dim) = (2, 4, 2, 7, 8);
    let q = f32_tensor(
        &deterministic(batch * heads * seq * dim, 10, 0.6),
        &[batch, heads, seq, dim],
    );
    let k = f32_tensor(
        &deterministic(batch * kv_heads * seq * dim, 11, 0.6),
        &[batch, kv_heads, seq, dim],
    );
    let v = f32_tensor(
        &deterministic(batch * kv_heads * seq * dim, 12, 0.6),
        &[batch, kv_heads, seq, dim],
    );
    let dy = f32_tensor(
        &deterministic(batch * heads * seq * dim, 13, 0.6),
        &[batch, heads, seq, dim],
    );

    let mut tri = vec![false; seq * seq];
    for i in 0..seq {
        for j in 0..=i {
            tri[i * seq + j] = true;
        }
    }
    let mask = bool_tensor(&tri, &[1, 1, seq, seq]);

    let (ref_out, ref_lse) = b.causal_sdpa_forward(&q, &k, &v, None).unwrap();
    let (ref_dq, ref_dk, ref_dv) = b
        .causal_sdpa_backward(&q, &k, &v, &ref_out, &ref_lse, &dy, None)
        .unwrap();

    let opts = AttentionOpts {
        causal: false,
        mask: Some(&mask),
        ..Default::default()
    };
    let (got_out, got_lse) = b.attention_forward_saving(&q, &k, &v, opts).unwrap();
    let got_grad = b
        .attention_backward(&q, &k, &v, &got_out, &got_lse, &dy, opts, false)
        .unwrap();

    assert_eq!(bits(&got_out), bits(&ref_out));
    assert_eq!(bits(&got_lse), bits(&ref_lse));
    assert_eq!(bits(&got_grad.q), bits(&ref_dq));
    assert_eq!(bits(&got_grad.k), bits(&ref_dk));
    assert_eq!(bits(&got_grad.v), bits(&ref_dv));
}

#[test]
fn thread_count_determinism_with_mask_and_bias() {
    let b1 = backend(1);
    let b4 = backend(4);
    let (batch, heads, kv_heads, tq, tk, dim) = (3, 4, 2, 9, 11, 8);
    let q = f32_tensor(
        &deterministic(batch * heads * tq * dim, 20, 0.5),
        &[batch, heads, tq, dim],
    );
    let k = f32_tensor(
        &deterministic(batch * kv_heads * tk * dim, 21, 0.5),
        &[batch, kv_heads, tk, dim],
    );
    let v = f32_tensor(
        &deterministic(batch * kv_heads * tk * dim, 22, 0.5),
        &[batch, kv_heads, tk, dim],
    );
    let dy = f32_tensor(
        &deterministic(batch * heads * tq * dim, 23, 0.5),
        &[batch, heads, tq, dim],
    );
    let bias = f32_tensor(
        &deterministic(batch * tq * tk, 24, 0.3),
        &[batch, 1, tq, tk],
    );
    let mask_vals: Vec<bool> = (0..batch * heads * tq * tk)
        .map(|idx| (idx % 3 != 0) && (idx / tk % tq != 4))
        .collect();
    let mask = bool_tensor(&mask_vals, &[batch, heads, tq, tk]);
    let opts = AttentionOpts {
        bias: Some(&bias),
        mask: Some(&mask),
        ..Default::default()
    };

    let (o1, l1) = b1.attention_forward_saving(&q, &k, &v, opts).unwrap();
    let g1 = b1
        .attention_backward(&q, &k, &v, &o1, &l1, &dy, opts, true)
        .unwrap();
    let (o4, l4) = b4.attention_forward_saving(&q, &k, &v, opts).unwrap();
    let g4 = b4
        .attention_backward(&q, &k, &v, &o4, &l4, &dy, opts, true)
        .unwrap();

    assert_eq!(bits(&o1), bits(&o4));
    assert_eq!(bits(&l1), bits(&l4));
    assert_eq!(bits(&g1.q), bits(&g4.q));
    assert_eq!(bits(&g1.k), bits(&g4.k));
    assert_eq!(bits(&g1.v), bits(&g4.v));
    assert_eq!(
        bits(g1.bias.as_ref().unwrap()),
        bits(g4.bias.as_ref().unwrap())
    );
}

#[test]
fn all_masked_rows_emit_zeros_without_nonfinite() {
    let b = backend(1);
    let (batch, heads, kv_heads, tq, tk, dim) = (2, 2, 2, 3, 4, 4);
    let q = f32_tensor(
        &deterministic(batch * heads * tq * dim, 30, 0.7),
        &[batch, heads, tq, dim],
    );
    let k = f32_tensor(
        &deterministic(batch * kv_heads * tk * dim, 31, 0.7),
        &[batch, kv_heads, tk, dim],
    );
    let v = f32_tensor(
        &deterministic(batch * kv_heads * tk * dim, 32, 0.7),
        &[batch, kv_heads, tk, dim],
    );
    let dy = f32_tensor(
        &deterministic(batch * heads * tq * dim, 33, 0.7),
        &[batch, heads, tq, dim],
    );
    let bias = f32_tensor(&deterministic(tq * tk, 34, 0.2), &[1, 1, tq, tk]);

    // Every entry masked out.
    let all_false = bool_tensor(&vec![false; tq * tk], &[1, 1, tq, tk]);
    let opts = AttentionOpts {
        bias: Some(&bias),
        mask: Some(&all_false),
        ..Default::default()
    };
    let (out, lse) = b.attention_forward_saving(&q, &k, &v, opts).unwrap();
    let grad = b
        .attention_backward(&q, &k, &v, &out, &lse, &dy, opts, true)
        .unwrap();

    assert!(out.f32_slice().unwrap().iter().all(|&x| x == 0.0));
    assert!(lse.f32_slice().unwrap().iter().all(|&x| x == 0.0));
    assert!(grad.q.f32_slice().unwrap().iter().all(|&x| x == 0.0));
    assert!(grad.k.f32_slice().unwrap().iter().all(|&x| x == 0.0));
    assert!(grad.v.f32_slice().unwrap().iter().all(|&x| x == 0.0));
    assert!(grad
        .bias
        .as_ref()
        .unwrap()
        .f32_slice()
        .unwrap()
        .iter()
        .all(|&x| x == 0.0));
}

#[test]
fn nonfinite_bias_still_rejected_when_allow_neg_inf_bias_is_false() {
    let b = backend(1);
    let q = f32_tensor(&deterministic(2 * 3 * 4, 40, 0.5), &[1, 2, 3, 4]);
    let k = f32_tensor(&deterministic(2 * 3 * 4, 41, 0.5), &[1, 2, 3, 4]);
    let v = f32_tensor(&deterministic(2 * 3 * 4, 42, 0.5), &[1, 2, 3, 4]);
    let mask = bool_tensor(&[false; 9], &[1, 1, 3, 3]);

    for bad in [f32::NEG_INFINITY, f32::INFINITY, f32::NAN] {
        let mut bdata = vec![0.0f32; 9];
        bdata[4] = bad;
        let bias = f32_tensor(&bdata, &[1, 1, 3, 3]);
        let opts = AttentionOpts {
            bias: Some(&bias),
            mask: Some(&mask),
            allow_neg_inf_bias: false,
            ..Default::default()
        };
        assert!(matches!(
            b.attention_forward(&q, &k, &v, opts),
            Err(OjasError::NonFinite { .. })
        ));
    }
}

#[test]
fn mask_composes_with_causal_window_radius_and_key_lens() {
    let b = backend(1);
    let (batch, heads, kv_heads, seq, dim) = (2, 2, 2, 5, 4);
    let q = f32_tensor(
        &deterministic(batch * heads * seq * dim, 50, 0.5),
        &[batch, heads, seq, dim],
    );
    let k = f32_tensor(
        &deterministic(batch * kv_heads * seq * dim, 51, 0.5),
        &[batch, kv_heads, seq, dim],
    );
    let v = f32_tensor(
        &deterministic(batch * kv_heads * seq * dim, 52, 0.5),
        &[batch, kv_heads, seq, dim],
    );

    // Broadcast mask [1, 1, 1, seq] hiding key index 1.
    let mask = bool_tensor(&[true, false, true, true, true], &[1, 1, 1, seq]);
    let lens = u32_tensor(&[4, 2], &[batch]);

    // Causal + window(3) + key_lens + mask must equal explicit combined mask with causal=false.
    let out_composed = b
        .attention_forward(
            &q,
            &k,
            &v,
            AttentionOpts {
                causal: true,
                window: Some(3),
                key_lens: Some(&lens),
                mask: Some(&mask),
                ..Default::default()
            },
        )
        .unwrap();

    let mut explicit = vec![false; batch * seq * seq];
    for (bi, &len) in [4usize, 2usize].iter().enumerate() {
        for i in 0..seq {
            if i >= len {
                continue;
            }
            let lo = (i + 1).saturating_sub(3);
            for j in lo..=i {
                if j != 1 {
                    explicit[(bi * seq + i) * seq + j] = true;
                }
            }
        }
    }
    let explicit_mask = bool_tensor(&explicit, &[batch, 1, seq, seq]);
    let out_explicit = b
        .attention_forward(
            &q,
            &k,
            &v,
            AttentionOpts {
                mask: Some(&explicit_mask),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(bits(&out_composed), bits(&out_explicit));

    // Radius(1) + mask must also match explicit intersection.
    let out_radius = b
        .attention_forward(
            &q,
            &k,
            &v,
            AttentionOpts {
                radius: Some(1),
                mask: Some(&mask),
                ..Default::default()
            },
        )
        .unwrap();
    let mut exp_rad = vec![false; seq * seq];
    for i in 0..seq {
        for j in 0..seq {
            if i.abs_diff(j) <= 1 && j != 1 {
                exp_rad[i * seq + j] = true;
            }
        }
    }
    let exp_rad_mask = bool_tensor(&exp_rad, &[1, 1, seq, seq]);
    let out_rad_explicit = b
        .attention_forward(
            &q,
            &k,
            &v,
            AttentionOpts {
                mask: Some(&exp_rad_mask),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(bits(&out_radius), bits(&out_rad_explicit));
}

#[test]
fn cached_attention_masked_forward_f32_bf16_fp8_ring_and_parity() {
    let b = backend(1);
    let (batch, heads, kv_heads, cap, dim) = (1, 4, 2, 8, 8);
    let prefix = 2usize;
    let t_new = 4usize; // 2 tokens branch A (pos 2,3) + 2 tokens branch B (pos 4,5)
    let kv_len = prefix + t_new;

    // Full K/V in [B, kv_len, Hkv, D], Q_new in [B, t_new, H, D].
    let k_all = f32_tensor(
        &deterministic(batch * kv_len * kv_heads * dim, 60, 0.5),
        &[batch, kv_len, kv_heads, dim],
    );
    let v_all = f32_tensor(
        &deterministic(batch * kv_len * kv_heads * dim, 61, 0.5),
        &[batch, kv_len, kv_heads, dim],
    );
    let q_new = f32_tensor(
        &deterministic(batch * t_new * heads * dim, 62, 0.5),
        &[batch, t_new, heads, dim],
    );

    // Write into F32 cache.
    let mut k_cache = Tensor::zeros(&[batch, cap, kv_heads, dim], DType::F32, b.budget()).unwrap();
    let mut v_cache = Tensor::zeros(&[batch, cap, kv_heads, dim], DType::F32, b.budget()).unwrap();
    b.kv_cache_write(&mut k_cache, &k_all, 0).unwrap();
    b.kv_cache_write(&mut v_cache, &v_all, 0).unwrap();

    // Branched mask for the 4 new queries over kv_len = 6 keys:
    // i=0 (pos 2, branch A): sees 0,1,2
    // i=1 (pos 3, branch A): sees 0,1,2,3
    // i=2 (pos 4, branch B): sees 0,1,4
    // i=3 (pos 5, branch B): sees 0,1,4,5
    let m_rows = [
        [true, true, true, false, false, false],
        [true, true, true, true, false, false],
        [true, true, false, false, true, false],
        [true, true, false, false, true, true],
    ];
    let m_flat: Vec<bool> = m_rows.iter().flat_map(|r| r.iter().copied()).collect();
    let mask = bool_tensor(&m_flat, &[1, 1, t_new, kv_len]);

    let cached_out = b
        .cached_attention_masked_forward(&q_new, &k_cache, &v_cache, kv_len, None, Some(&mask))
        .unwrap();

    // Must be bit-identical to uncached attention_forward on permuted [B, H, T, D].
    let q_bhtd = b.permute(&q_new, &[0, 2, 1, 3]).unwrap();
    let k_bhtd = b.permute(&k_all, &[0, 2, 1, 3]).unwrap();
    let v_bhtd = b.permute(&v_all, &[0, 2, 1, 3]).unwrap();
    let uncached_bhtd = b
        .attention_forward(
            &q_bhtd,
            &k_bhtd,
            &v_bhtd,
            AttentionOpts {
                causal: true,
                mask: Some(&mask),
                ..Default::default()
            },
        )
        .unwrap();
    let uncached_out = b.permute(&uncached_bhtd, &[0, 2, 1, 3]).unwrap();
    assert_eq!(bits(&cached_out), bits(&uncached_out));

    // All-masked rows in cached_attention_masked_forward emit zeros.
    let all_false = bool_tensor(&vec![false; t_new * kv_len], &[1, 1, t_new, kv_len]);
    let zero_out = b
        .cached_attention_masked_forward(&q_new, &k_cache, &v_cache, kv_len, None, Some(&all_false))
        .unwrap();
    assert!(zero_out.f32_slice().unwrap().iter().all(|&x| x == 0.0));

    // BF16 and FP8 caches + ring-wrapped cache (cap=4, kv_len=6, window=4, t_new=2).
    for dtype in [DType::Bf16, DType::Fp8E4M3] {
        let mut kc = Tensor::zeros(&[batch, 4, kv_heads, dim], dtype, b.budget()).unwrap();
        let mut vc = Tensor::zeros(&[batch, 4, kv_heads, dim], dtype, b.budget()).unwrap();
        let k_part1 = b.slice(&k_all, 1, 0, 4).unwrap();
        let v_part1 = b.slice(&v_all, 1, 0, 4).unwrap();
        let k_part2 = b.slice(&k_all, 1, 4, 2).unwrap();
        let v_part2 = b.slice(&v_all, 1, 4, 2).unwrap();
        b.kv_cache_write(&mut kc, &k_part1, 0).unwrap();
        b.kv_cache_write(&mut vc, &v_part1, 0).unwrap();
        b.kv_cache_write(&mut kc, &k_part2, 4).unwrap();
        b.kv_cache_write(&mut vc, &v_part2, 4).unwrap();

        let q2 = b.slice(&q_new, 1, 2, 2).unwrap();
        let m2 = bool_tensor(&[true, true, false, true, true, true], &[1, 1, 1, 6]);
        let out = b
            .cached_attention_masked_forward(&q2, &kc, &vc, 6, Some(3), Some(&m2))
            .unwrap();
        assert_eq!(out.shape(), &[batch, 2, heads, dim]);
        assert!(out.f32_slice().unwrap().iter().all(|x| x.is_finite()));
    }
}
