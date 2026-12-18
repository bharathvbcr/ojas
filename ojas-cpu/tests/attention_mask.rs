//! Integration tests for 4D `DType::Bool` attention masks and
//! `cached_attention_masked_forward` on `CpuBackend`.

use ojas_core::{
    AttentionOpts, BackendFloat, BackendModule, Budget, DType, Numerics, OjasError, Tensor,
};
use ojas_cpu::CpuBackend;

fn budget() -> Budget {
    Budget::new(1 << 26)
}

fn backend(threads: usize) -> CpuBackend {
    CpuBackend::with_threads(budget(), threads)
        .unwrap()
        .with_numerics(Numerics::Exact)
}

fn fill_vals(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = ((x >> 40) as u32) as f32 / ((1u32 << 24) as f32);
            bits * 1.4 - 0.7
        })
        .collect()
}

fn bool_tensor(vals: &[u8], shape: &[usize], b: &Budget) -> Tensor {
    let bools: Vec<bool> = vals.iter().map(|&v| v != 0).collect();
    Tensor::from_bool(&bools, shape, b).unwrap()
}

type RefAttentionOut = (
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Option<Vec<f64>>,
);

/// f64 reference for general attention with 4D bool mask, causal/window/radius,
/// key_lens, and additive bias.
#[allow(clippy::too_many_arguments)]
fn ref_attention(
    shape: (usize, usize, usize, usize, usize, usize), // (B, H, Hkv, Tq, Tk, D)
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gy: &[f32],
    causal: bool,
    window: Option<usize>,
    radius: Option<usize>,
    bias: Option<(&[f32], [usize; 4])>,
    mask: Option<(&[u8], [usize; 4])>,
    key_lens: Option<&[u32]>,
) -> RefAttentionOut {
    let (batch, heads, kv_heads, tq, tk, d) = shape;
    let rep = heads / kv_heads;
    let scale = 1.0 / (d as f64).sqrt();
    let mut out = vec![0.0f64; batch * heads * tq * d];
    let mut lse = vec![0.0f64; batch * heads * tq];
    let mut dq = vec![0.0f64; batch * heads * tq * d];
    let mut dk = vec![0.0f64; batch * kv_heads * tk * d];
    let mut dv = vec![0.0f64; batch * kv_heads * tk * d];
    let mut dbias = bias.map(|(b_vals, _)| vec![0.0f64; b_vals.len()]);

    for b in 0..batch {
        let len = key_lens.map_or(tk, |kl| (kl[b] as usize).min(tk));
        for h in 0..heads {
            let kh = h / rep;
            for i in 0..tq {
                let (lo, hi) = if tq == tk && i >= len {
                    (0, 0)
                } else if causal {
                    match (i + tk).checked_sub(tq).map(|p| p + 1) {
                        None => (0, 0),
                        Some(seen) => {
                            let lo = window.map_or(0, |w| seen.saturating_sub(w));
                            (lo, seen.min(len))
                        }
                    }
                } else if let Some(r) = radius {
                    (i.saturating_sub(r), (i + r + 1).min(len))
                } else {
                    (0, len)
                };

                let q_off = ((b * heads + h) * tq + i) * d;
                let row_idx = (b * heads + h) * tq + i;
                let mut scores = Vec::new();
                let mut js = Vec::new();
                for j in lo..hi {
                    if let Some((m_vals, [mb, mh, mq, _])) = mask {
                        let bi = if mb == 1 { 0 } else { b };
                        let hi_m = if mh == 1 { 0 } else { h };
                        let qi = if mq == 1 { 0 } else { i };
                        let midx = ((bi * mh + hi_m) * mq + qi) * tk + j;
                        if m_vals[midx] == 0 {
                            continue;
                        }
                    }
                    let k_off = ((b * kv_heads + kh) * tk + j) * d;
                    let mut dot = 0.0f64;
                    for c in 0..d {
                        dot += f64::from(q[q_off + c]) * f64::from(k[k_off + c]);
                    }
                    let mut s = dot * scale;
                    if let Some((b_vals, [bb, bh, bq, _])) = bias {
                        let bi = if bb == 1 { 0 } else { b };
                        let hi_b = if bh == 1 { 0 } else { h };
                        let qi = if bq == 1 { 0 } else { i };
                        s += f64::from(b_vals[((bi * bh + hi_b) * bq + qi) * tk + j]);
                    }
                    scores.push(s);
                    js.push(j);
                }
                if js.is_empty() {
                    lse[row_idx] = 0.0;
                    continue;
                }
                let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                let sum_e: f64 = exps.iter().sum();
                lse[row_idx] = max_s + sum_e.ln();
                let probs: Vec<f64> = exps.iter().map(|&e| e / sum_e).collect();
                for (&j, &p) in js.iter().zip(&probs) {
                    let v_off = ((b * kv_heads + kh) * tk + j) * d;
                    for c in 0..d {
                        out[q_off + c] += p * f64::from(v[v_off + c]);
                    }
                }
                let mut delta = 0.0f64;
                for c in 0..d {
                    delta += out[q_off + c] * f64::from(gy[q_off + c]);
                }
                for (&j, &p) in js.iter().zip(&probs) {
                    let kv_off = ((b * kv_heads + kh) * tk + j) * d;
                    let mut dp = 0.0f64;
                    for c in 0..d {
                        dp += f64::from(gy[q_off + c]) * f64::from(v[kv_off + c]);
                        dv[kv_off + c] += p * f64::from(gy[q_off + c]);
                    }
                    let ds = p * (dp - delta);
                    for c in 0..d {
                        dq[q_off + c] += ds * scale * f64::from(k[kv_off + c]);
                        dk[kv_off + c] += ds * scale * f64::from(q[q_off + c]);
                    }
                    if let (Some(db), Some((_, [bb, bh, bq, _]))) = (dbias.as_mut(), bias) {
                        let bi = if bb == 1 { 0 } else { b };
                        let hi_b = if bh == 1 { 0 } else { h };
                        let qi = if bq == 1 { 0 } else { i };
                        db[((bi * bh + hi_b) * bq + qi) * tk + j] += ds;
                    }
                }
            }
        }
    }
    (out, lse, dq, dk, dv, dbias)
}

fn assert_close(got: &[f32], want: &[f64], tol: f64, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (idx, (&g, &w)) in got.iter().zip(want).enumerate() {
        let err = (f64::from(g) - w).abs();
        assert!(err <= tol, "{label}[{idx}]: got={g} want={w} err={err}");
    }
}

#[test]
fn branched_tree_mask_forward_backward_bias_and_determinism() {
    let b = budget();
    let be1 = backend(1);
    let be4 = backend(4);

    // Non-contiguous branched tree: prefix [0, 1], branch A [2, 3], branch B [4, 5].
    // Branch A sees [0, 1, 2..=i]; Branch B sees [0, 1, 4..=i] (skips 2, 3!).
    let (batch, heads, kv_heads, tq, tk, d) = (2, 4, 2, 6, 6, 8);
    let tree_row: [[u8; 6]; 6] = [
        [1, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 0, 0],
        [1, 1, 0, 0, 1, 0],
        [1, 1, 0, 0, 1, 1],
    ];
    let mask_vals: Vec<u8> = tree_row.into_iter().flatten().collect();
    let qv = fill_vals(batch * heads * tq * d, 1);
    let kv = fill_vals(batch * kv_heads * tk * d, 2);
    let vv = fill_vals(batch * kv_heads * tk * d, 3);
    let gyv = fill_vals(batch * heads * tq * d, 4);
    let bias_vals = fill_vals(heads * tq * tk, 5);

    let q = Tensor::from_f32(&qv, &[batch, heads, tq, d], &b).unwrap();
    let k = Tensor::from_f32(&kv, &[batch, kv_heads, tk, d], &b).unwrap();
    let v = Tensor::from_f32(&vv, &[batch, kv_heads, tk, d], &b).unwrap();
    let gy = Tensor::from_f32(&gyv, &[batch, heads, tq, d], &b).unwrap();
    let bias = Tensor::from_f32(&bias_vals, &[1, heads, tq, tk], &b).unwrap();
    let mask = bool_tensor(&mask_vals, &[1, 1, tq, tk], &b);

    let opts = AttentionOpts {
        bias: Some(&bias),
        mask: Some(&mask),
        ..AttentionOpts::default()
    };

    let (out1, lse1) = be1.attention_forward_saving(&q, &k, &v, opts).unwrap();
    let out1_plain = be1.attention_forward(&q, &k, &v, opts).unwrap();
    let grad1 = be1
        .attention_backward(&q, &k, &v, &out1, &lse1, &gy, opts, true)
        .unwrap();

    let (out4, lse4) = be4.attention_forward_saving(&q, &k, &v, opts).unwrap();
    let grad4 = be4
        .attention_backward(&q, &k, &v, &out4, &lse4, &gy, opts, true)
        .unwrap();

    // Bit-identical across thread counts under Numerics::Exact.
    assert_eq!(out1.f32_slice().unwrap(), out1_plain.f32_slice().unwrap());
    assert_eq!(out1.f32_slice().unwrap(), out4.f32_slice().unwrap());
    assert_eq!(lse1.f32_slice().unwrap(), lse4.f32_slice().unwrap());
    assert_eq!(grad1.q.f32_slice().unwrap(), grad4.q.f32_slice().unwrap());
    assert_eq!(grad1.k.f32_slice().unwrap(), grad4.k.f32_slice().unwrap());
    assert_eq!(grad1.v.f32_slice().unwrap(), grad4.v.f32_slice().unwrap());
    assert_eq!(
        grad1.bias.as_ref().unwrap().f32_slice().unwrap(),
        grad4.bias.as_ref().unwrap().f32_slice().unwrap()
    );

    // Match f64 oracle.
    let (w_out, w_lse, w_dq, w_dk, w_dv, w_db) = ref_attention(
        (batch, heads, kv_heads, tq, tk, d),
        &qv,
        &kv,
        &vv,
        &gyv,
        false,
        None,
        None,
        Some((&bias_vals, [1, heads, tq, tk])),
        Some((&mask_vals, [1, 1, tq, tk])),
        None,
    );
    assert_close(out1.f32_slice().unwrap(), &w_out, 1e-5, "tree out");
    assert_close(lse1.f32_slice().unwrap(), &w_lse, 1e-5, "tree lse");
    assert_close(grad1.q.f32_slice().unwrap(), &w_dq, 1e-5, "tree dq");
    assert_close(grad1.k.f32_slice().unwrap(), &w_dk, 1e-5, "tree dk");
    assert_close(grad1.v.f32_slice().unwrap(), &w_dv, 1e-5, "tree dv");
    let got_db = grad1.bias.as_ref().unwrap().f32_slice().unwrap();
    assert_close(got_db, w_db.as_ref().unwrap(), 1e-5, "tree dbias");

    // Verify masked-out positions have exact zero bias gradient.
    for h in 0..heads {
        for i in 0..tq {
            for j in 0..tk {
                if tree_row[i][j] == 0 {
                    assert_eq!(got_db[(h * tq + i) * tk + j], 0.0);
                }
            }
        }
    }
}

#[test]
fn mask_intersects_causal_window_radius_and_key_lens() {
    let b = budget();
    let be = backend(2);
    let (batch, heads, kv_heads, tq, tk, d) = (2, 2, 2, 5, 5, 8);
    let qv = fill_vals(batch * heads * tq * d, 10);
    let kv = fill_vals(batch * kv_heads * tk * d, 11);
    let vv = fill_vals(batch * kv_heads * tk * d, 12);
    let gyv = fill_vals(batch * heads * tq * d, 13);
    let q = Tensor::from_f32(&qv, &[batch, heads, tq, d], &b).unwrap();
    let k = Tensor::from_f32(&kv, &[batch, kv_heads, tk, d], &b).unwrap();
    let v = Tensor::from_f32(&vv, &[batch, kv_heads, tk, d], &b).unwrap();
    let gy = Tensor::from_f32(&gyv, &[batch, heads, tq, d], &b).unwrap();

    // [B, 1, 1, Tk] broadcast mask that hides key 1 in batch 0 and key 0 in batch 1.
    let m_vals = vec![1, 0, 1, 1, 1, 0, 1, 1, 1, 1];
    let mask = bool_tensor(&m_vals, &[batch, 1, 1, tk], &b);
    let kl = [5u32, 4u32];
    let key_lens = Tensor::from_u32(&kl, &[batch], &b).unwrap();

    // Case 1: causal + window(3) + key_lens + mask.
    let opts_cw = AttentionOpts {
        causal: true,
        window: Some(3),
        mask: Some(&mask),
        key_lens: Some(&key_lens),
        ..AttentionOpts::default()
    };
    let (out, lse) = be.attention_forward_saving(&q, &k, &v, opts_cw).unwrap();
    let grad = be
        .attention_backward(&q, &k, &v, &out, &lse, &gy, opts_cw, false)
        .unwrap();
    let (w_out, w_lse, w_dq, w_dk, w_dv, _) = ref_attention(
        (batch, heads, kv_heads, tq, tk, d),
        &qv,
        &kv,
        &vv,
        &gyv,
        true,
        Some(3),
        None,
        None,
        Some((&m_vals, [batch, 1, 1, tk])),
        Some(&kl),
    );
    assert_close(out.f32_slice().unwrap(), &w_out, 1e-5, "cw out");
    assert_close(lse.f32_slice().unwrap(), &w_lse, 1e-5, "cw lse");
    assert_close(grad.q.f32_slice().unwrap(), &w_dq, 1e-5, "cw dq");
    assert_close(grad.k.f32_slice().unwrap(), &w_dk, 1e-5, "cw dk");
    assert_close(grad.v.f32_slice().unwrap(), &w_dv, 1e-5, "cw dv");

    // Case 2: radius(2) + key_lens + mask.
    let opts_r = AttentionOpts {
        radius: Some(2),
        mask: Some(&mask),
        key_lens: Some(&key_lens),
        ..AttentionOpts::default()
    };
    let (out, lse) = be.attention_forward_saving(&q, &k, &v, opts_r).unwrap();
    let grad = be
        .attention_backward(&q, &k, &v, &out, &lse, &gy, opts_r, false)
        .unwrap();
    let (w_out, w_lse, w_dq, w_dk, w_dv, _) = ref_attention(
        (batch, heads, kv_heads, tq, tk, d),
        &qv,
        &kv,
        &vv,
        &gyv,
        false,
        None,
        Some(2),
        None,
        Some((&m_vals, [batch, 1, 1, tk])),
        Some(&kl),
    );
    assert_close(out.f32_slice().unwrap(), &w_out, 1e-5, "rad out");
    assert_close(lse.f32_slice().unwrap(), &w_lse, 1e-5, "rad lse");
    assert_close(grad.q.f32_slice().unwrap(), &w_dq, 1e-5, "rad dq");
    assert_close(grad.k.f32_slice().unwrap(), &w_dk, 1e-5, "rad dk");
    assert_close(grad.v.f32_slice().unwrap(), &w_dv, 1e-5, "rad dv");
}

#[test]
fn fully_masked_query_rows_zero_out_lse_and_grads() {
    let b = budget();
    let be = backend(2);
    let (batch, heads, kv_heads, tq, tk, d) = (1, 2, 2, 3, 4, 4);
    let q = Tensor::from_f32(
        &fill_vals(batch * heads * tq * d, 20),
        &[batch, heads, tq, d],
        &b,
    )
    .unwrap();
    let k = Tensor::from_f32(
        &fill_vals(batch * kv_heads * tk * d, 21),
        &[batch, kv_heads, tk, d],
        &b,
    )
    .unwrap();
    let v = Tensor::from_f32(
        &fill_vals(batch * kv_heads * tk * d, 22),
        &[batch, kv_heads, tk, d],
        &b,
    )
    .unwrap();
    let gy = Tensor::from_f32(
        &fill_vals(batch * heads * tq * d, 23),
        &[batch, heads, tq, d],
        &b,
    )
    .unwrap();

    // Query row 1 is completely masked out (all 0s).
    let m_vals = [1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1];
    let mask = bool_tensor(&m_vals, &[1, 1, tq, tk], &b);
    let opts = AttentionOpts {
        mask: Some(&mask),
        ..AttentionOpts::default()
    };

    let (out, lse) = be.attention_forward_saving(&q, &k, &v, opts).unwrap();
    let grad = be
        .attention_backward(&q, &k, &v, &out, &lse, &gy, opts, false)
        .unwrap();

    let out_s = out.f32_slice().unwrap();
    let lse_s = lse.f32_slice().unwrap();
    let dq_s = grad.q.f32_slice().unwrap();
    for h in 0..heads {
        assert_eq!(lse_s[h * tq + 1], 0.0);
        for c in 0..d {
            assert_eq!(out_s[(h * tq + 1) * d + c], 0.0);
            assert_eq!(dq_s[(h * tq + 1) * d + c], 0.0);
        }
    }
    assert!(grad.k.f32_slice().unwrap().iter().all(|x| x.is_finite()));
    assert!(grad.v.f32_slice().unwrap().iter().all(|x| x.is_finite()));
}

#[test]
fn causal_bool_mask_is_bit_identical_to_causal_sdpa() {
    let b = budget();
    let be = backend(2);
    let (batch, heads, kv_heads, seq, d) = (2, 4, 2, 7, 16);
    let q = Tensor::from_f32(
        &fill_vals(batch * heads * seq * d, 30),
        &[batch, heads, seq, d],
        &b,
    )
    .unwrap();
    let k = Tensor::from_f32(
        &fill_vals(batch * kv_heads * seq * d, 31),
        &[batch, kv_heads, seq, d],
        &b,
    )
    .unwrap();
    let v = Tensor::from_f32(
        &fill_vals(batch * kv_heads * seq * d, 32),
        &[batch, kv_heads, seq, d],
        &b,
    )
    .unwrap();
    let gy = Tensor::from_f32(
        &fill_vals(batch * heads * seq * d, 33),
        &[batch, heads, seq, d],
        &b,
    )
    .unwrap();

    let (sdpa_out, sdpa_lse) = be.causal_sdpa_forward(&q, &k, &v, None).unwrap();
    let sdpa_grad = be
        .causal_sdpa_backward(&q, &k, &v, &sdpa_out, &sdpa_lse, &gy, None)
        .unwrap();

    let mut tri = vec![0u8; seq * seq];
    for i in 0..seq {
        for j in 0..=i {
            tri[i * seq + j] = 1;
        }
    }
    let mask = bool_tensor(&tri, &[1, 1, seq, seq], &b);
    for causal in [false, true] {
        let opts = AttentionOpts {
            causal,
            mask: Some(&mask),
            ..AttentionOpts::default()
        };
        let (out, lse) = be.attention_forward_saving(&q, &k, &v, opts).unwrap();
        let grad = be
            .attention_backward(&q, &k, &v, &out, &lse, &gy, opts, false)
            .unwrap();
        assert_eq!(out.f32_slice().unwrap(), sdpa_out.f32_slice().unwrap());
        assert_eq!(lse.f32_slice().unwrap(), sdpa_lse.f32_slice().unwrap());
        assert_eq!(
            grad.q.f32_slice().unwrap(),
            sdpa_grad.0.f32_slice().unwrap()
        );
        assert_eq!(
            grad.k.f32_slice().unwrap(),
            sdpa_grad.1.f32_slice().unwrap()
        );
        assert_eq!(
            grad.v.f32_slice().unwrap(),
            sdpa_grad.2.f32_slice().unwrap()
        );
    }
}

#[test]
fn nonfinite_float_operands_still_refused_even_when_masked() {
    let b = budget();
    let be = backend(1);
    let mut kv = fill_vals(2 * 4 * 4, 40);
    kv[3 * 4] = f32::NAN; // key 3 is masked out below, must still be rejected
    let q = Tensor::from_f32(&fill_vals(2 * 2 * 4, 41), &[1, 2, 2, 4], &b).unwrap();
    let k = Tensor::from_f32(&kv, &[1, 2, 4, 4], &b).unwrap();
    let v = Tensor::from_f32(&fill_vals(2 * 4 * 4, 42), &[1, 2, 4, 4], &b).unwrap();
    let mask = bool_tensor(&[1, 1, 0, 0, 1, 0, 0, 0], &[1, 1, 2, 4], &b);
    let res = be.attention_forward(
        &q,
        &k,
        &v,
        AttentionOpts {
            mask: Some(&mask),
            ..AttentionOpts::default()
        },
    );
    assert!(matches!(res, Err(OjasError::NonFinite { .. })));
}

#[test]
fn cached_attention_masked_prefix_tree_f32_bf16_fp8_and_ring() {
    let b = budget();
    let be = backend(2);
    let (batch, heads, kv_heads, cap, d) = (1, 4, 2, 8, 8);
    // Prefix length 2, then 4 tree-branched query tokens (branch A: 2,3; branch B: 4,5).
    let tq = 4;
    let kv_len = 6;

    let q_bthd_vals = fill_vals(batch * tq * heads * d, 50);
    let k_full_vals = fill_vals(batch * kv_len * kv_heads * d, 51);
    let v_full_vals = fill_vals(batch * kv_len * kv_heads * d, 52);

    let q_bthd = Tensor::from_f32(&q_bthd_vals, &[batch, tq, heads, d], &b).unwrap();
    let k_src = Tensor::from_f32(&k_full_vals, &[batch, kv_len, kv_heads, d], &b).unwrap();
    let v_src = Tensor::from_f32(&v_full_vals, &[batch, kv_len, kv_heads, d], &b).unwrap();

    let mut k_cache = Tensor::zeros(&[batch, cap, kv_heads, d], DType::F32, &b).unwrap();
    let mut v_cache = Tensor::zeros(&[batch, cap, kv_heads, d], DType::F32, &b).unwrap();
    be.kv_cache_write(&mut k_cache, &k_src, 0).unwrap();
    be.kv_cache_write(&mut v_cache, &v_src, 0).unwrap();

    // Tree mask for queries at positions [2, 3, 4, 5] over keys [0..6]:
    // q0 (pos 2): [1,1,1,0,0,0]
    // q1 (pos 3): [1,1,1,1,0,0]
    // q2 (pos 4): [1,1,0,0,1,0]
    // q3 (pos 5): [1,1,0,0,1,1]
    let m_vals: Vec<u8> = [
        [1, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 0, 0],
        [1, 1, 0, 0, 1, 0],
        [1, 1, 0, 0, 1, 1],
    ]
    .into_iter()
    .flatten()
    .collect();
    let mask = bool_tensor(&m_vals, &[1, 1, tq, kv_len], &b);

    // Compare cached_attention_masked_forward (F32) with permuted attention_forward.
    let cached_out = be
        .cached_attention_masked_forward(&q_bthd, &k_cache, &v_cache, kv_len, None, Some(&mask))
        .unwrap();
    let q_bhtd = be.permute(&q_bthd, &[0, 2, 1, 3]).unwrap();
    let k_bhtd = be.permute(&k_src, &[0, 2, 1, 3]).unwrap();
    let v_bhtd = be.permute(&v_src, &[0, 2, 1, 3]).unwrap();
    let attn_out = be
        .attention_forward(
            &q_bhtd,
            &k_bhtd,
            &v_bhtd,
            AttentionOpts {
                causal: true,
                mask: Some(&mask),
                ..AttentionOpts::default()
            },
        )
        .unwrap();
    let want_bthd = be.permute(&attn_out, &[0, 2, 1, 3]).unwrap();
    assert_eq!(
        cached_out.f32_slice().unwrap(),
        want_bthd.f32_slice().unwrap()
    );

    // mask: None matches cached_attention_forward bit-for-bit.
    let unmasked = be
        .cached_attention_masked_forward(&q_bthd, &k_cache, &v_cache, kv_len, None, None)
        .unwrap();
    let plain = be
        .cached_attention_forward(&q_bthd, &k_cache, &v_cache, kv_len, None)
        .unwrap();
    assert_eq!(unmasked.f32_slice().unwrap(), plain.f32_slice().unwrap());

    // BF16 and FP8 caches work and stay close to F32.
    for (dtype, tol) in [(DType::Bf16, 2e-2), (DType::Fp8E4M3, 1.5e-1)] {
        let mut kc = Tensor::zeros(&[batch, cap, kv_heads, d], dtype, &b).unwrap();
        let mut vc = Tensor::zeros(&[batch, cap, kv_heads, d], dtype, &b).unwrap();
        be.kv_cache_write(&mut kc, &k_src, 0).unwrap();
        be.kv_cache_write(&mut vc, &v_src, 0).unwrap();
        let got = be
            .cached_attention_masked_forward(&q_bthd, &kc, &vc, kv_len, None, Some(&mask))
            .unwrap();
        let want: Vec<f64> = want_bthd
            .f32_slice()
            .unwrap()
            .iter()
            .map(|&x| f64::from(x))
            .collect();
        assert_close(got.f32_slice().unwrap(), &want, tol, &format!("{dtype:?}"));
    }

    // Ring buffer wrap (kv_len > capacity) with mask.
    let mut k_ring = Tensor::zeros(&[batch, 4, kv_heads, d], DType::F32, &b).unwrap();
    let mut v_ring = Tensor::zeros(&[batch, 4, kv_heads, d], DType::F32, &b).unwrap();
    let k_step0 = be.slice(&k_src, 1, 0, 3).unwrap();
    let v_step0 = be.slice(&v_src, 1, 0, 3).unwrap();
    let k_step1 = be.slice(&k_src, 1, 3, 3).unwrap();
    let v_step1 = be.slice(&v_src, 1, 3, 3).unwrap();
    be.kv_cache_write(&mut k_ring, &k_step0, 0).unwrap();
    be.kv_cache_write(&mut v_ring, &v_step0, 0).unwrap();
    be.kv_cache_write(&mut k_ring, &k_step1, 3).unwrap();
    be.kv_cache_write(&mut v_ring, &v_step1, 3).unwrap();
    // Query at pos 5 (tq=1), window=4 sees logical positions 2..=5.
    let q1 = be.slice(&q_bthd, 1, 3, 1).unwrap();
    let m_ring = bool_tensor(&[1, 1, 0, 0, 1, 1], &[1, 1, 1, kv_len], &b);
    let ring_out = be
        .cached_attention_masked_forward(&q1, &k_ring, &v_ring, kv_len, Some(4), Some(&m_ring))
        .unwrap();
    // Compare against non-wrapped cache with the same window=4 and mask.
    let ref_out = be
        .cached_attention_masked_forward(&q1, &k_cache, &v_cache, kv_len, Some(4), Some(&m_ring))
        .unwrap();
    assert_eq!(ring_out.f32_slice().unwrap(), ref_out.f32_slice().unwrap());
}
