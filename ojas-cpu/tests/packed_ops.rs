//! Bitwise parity and segment-isolation tests for packed (`cu_seqlens`) ops
//! in `ojas-cpu`: attention, chunked GDN, and causal conv1d+SiLU.

use ojas_core::{AttentionOpts, BackendModule, Budget, GdnInputs, Numerics, Tensor};
use ojas_cpu::CpuBackend;

fn backend() -> CpuBackend {
    CpuBackend::new(Budget::new(64 * 1024 * 1024)).with_numerics(Numerics::Exact)
}

fn fill_pattern(len: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = (x >> 40) as f32 / (1u64 << 24) as f32;
            (u - 0.5) * 0.8
        })
        .collect()
}

fn f32s(t: &Tensor) -> &[f32] {
    t.f32_slice().unwrap()
}

#[test]
fn packed_attention_matches_independent_segments_bitwise() {
    let be = backend();
    let segs = [5usize, 9, 4];
    let total: usize = segs.iter().sum();
    let cu: Vec<u32> = vec![0, 5, 14, 18];
    let (h, kv_h, d) = (4usize, 2usize, 8usize);

    let q_all = fill_pattern(h * total * d, 1);
    let k_all = fill_pattern(kv_h * total * d, 2);
    let v_all = fill_pattern(kv_h * total * d, 3);
    let gy_all = fill_pattern(h * total * d, 4);

    let q = Tensor::from_f32(&q_all, &[1, h, total, d], be.budget()).unwrap();
    let k = Tensor::from_f32(&k_all, &[1, kv_h, total, d], be.budget()).unwrap();
    let v = Tensor::from_f32(&v_all, &[1, kv_h, total, d], be.budget()).unwrap();
    let gy = Tensor::from_f32(&gy_all, &[1, h, total, d], be.budget()).unwrap();

    let opts = AttentionOpts {
        causal: true,
        cu_seqlens: Some(&cu),
        ..AttentionOpts::default()
    };
    let (out_p, lse_p) = be.attention_forward_saving(&q, &k, &v, opts).unwrap();
    let grad_p = be
        .attention_backward(&q, &k, &v, &out_p, &lse_p, &gy, opts, false)
        .unwrap();

    let out_p_v = f32s(&out_p);
    let lse_p_v = f32s(&lse_p);
    let gq_p_v = f32s(&grad_p.q);
    let gk_p_v = f32s(&grad_p.k);
    let gv_p_v = f32s(&grad_p.v);

    for (seg_idx, w) in cu.windows(2).enumerate() {
        let (s0, s1) = (w[0] as usize, w[1] as usize);
        let len = s1 - s0;
        let slice_h = |src: &[f32], heads: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(heads * len * d);
            for hi in 0..heads {
                let start = (hi * total + s0) * d;
                let end = (hi * total + s1) * d;
                out.extend_from_slice(&src[start..end]);
            }
            out
        };
        let qs = Tensor::from_f32(&slice_h(&q_all, h), &[1, h, len, d], be.budget()).unwrap();
        let ks = Tensor::from_f32(&slice_h(&k_all, kv_h), &[1, kv_h, len, d], be.budget()).unwrap();
        let vs = Tensor::from_f32(&slice_h(&v_all, kv_h), &[1, kv_h, len, d], be.budget()).unwrap();
        let gys = Tensor::from_f32(&slice_h(&gy_all, h), &[1, h, len, d], be.budget()).unwrap();

        let causal = AttentionOpts {
            causal: true,
            ..AttentionOpts::default()
        };
        let (out_s, lse_s) = be.attention_forward_saving(&qs, &ks, &vs, causal).unwrap();
        let grad_s = be
            .attention_backward(&qs, &ks, &vs, &out_s, &lse_s, &gys, causal, false)
            .unwrap();

        assert_eq!(
            slice_h(out_p_v, h),
            f32s(&out_s),
            "seg {seg_idx} out mismatch"
        );
        for hi in 0..h {
            assert_eq!(
                &lse_p_v[hi * total + s0..hi * total + s1],
                &f32s(&lse_s)[hi * len..(hi + 1) * len],
                "seg {seg_idx} head {hi} lse mismatch"
            );
        }
        assert_eq!(
            slice_h(gq_p_v, h),
            f32s(&grad_s.q),
            "seg {seg_idx} grad_q mismatch"
        );
        assert_eq!(
            slice_h(gk_p_v, kv_h),
            f32s(&grad_s.k),
            "seg {seg_idx} grad_k mismatch"
        );
        assert_eq!(
            slice_h(gv_p_v, kv_h),
            f32s(&grad_s.v),
            "seg {seg_idx} grad_v mismatch"
        );
    }
}

#[test]
fn packed_gdn_matches_independent_segments_bitwise_across_chunks() {
    let be = backend();
    // Includes a segment > 64 tokens to exercise multi-checkpoint boundaries.
    let segs = [7usize, 70, 12];
    let total: usize = segs.iter().sum();
    let cu = vec![0u32, 7, 77, 89];
    let (h, dk, dv) = (3usize, 6usize, 8usize);

    let q_all = fill_pattern(total * h * dk, 11);
    let k_all = fill_pattern(total * h * dk, 12);
    let v_all = fill_pattern(total * h * dv, 13);
    let g_all: Vec<f32> = fill_pattern(total * h, 14)
        .into_iter()
        .map(|x| -x.abs() - 0.1)
        .collect();
    let beta_all: Vec<f32> = fill_pattern(total * h, 15)
        .into_iter()
        .map(|x| 1.0 / (1.0 + (-x).exp()))
        .collect();
    let do_all = fill_pattern(total * h * dv, 16);

    let q = Tensor::from_f32(&q_all, &[1, total, h, dk], be.budget()).unwrap();
    let k = Tensor::from_f32(&k_all, &[1, total, h, dk], be.budget()).unwrap();
    let v = Tensor::from_f32(&v_all, &[1, total, h, dv], be.budget()).unwrap();
    let g = Tensor::from_f32(&g_all, &[1, total, h], be.budget()).unwrap();
    let beta = Tensor::from_f32(&beta_all, &[1, total, h], be.budget()).unwrap();
    let d_o = Tensor::from_f32(&do_all, &[1, total, h, dv], be.budget()).unwrap();

    let inputs = GdnInputs {
        q: &q,
        k: &k,
        v: &v,
        g: &g,
        beta: &beta,
        initial_state: None,
        cu_seqlens: Some(&cu),
    };
    let fwd_p = be.chunked_gdn_forward(inputs).unwrap();
    assert_eq!(fwd_p.final_state.shape(), &[3, h, dk, dv]);
    let bwd_p = be
        .chunked_gdn_backward(inputs, &fwd_p.checkpoints, &d_o, None)
        .unwrap();

    for (seg_idx, w) in cu.windows(2).enumerate() {
        let (s0, s1) = (w[0] as usize, w[1] as usize);
        let len = s1 - s0;
        let qs = Tensor::from_f32(
            &q_all[s0 * h * dk..s1 * h * dk],
            &[1, len, h, dk],
            be.budget(),
        )
        .unwrap();
        let ks = Tensor::from_f32(
            &k_all[s0 * h * dk..s1 * h * dk],
            &[1, len, h, dk],
            be.budget(),
        )
        .unwrap();
        let vs = Tensor::from_f32(
            &v_all[s0 * h * dv..s1 * h * dv],
            &[1, len, h, dv],
            be.budget(),
        )
        .unwrap();
        let gs = Tensor::from_f32(&g_all[s0 * h..s1 * h], &[1, len, h], be.budget()).unwrap();
        let betas = Tensor::from_f32(&beta_all[s0 * h..s1 * h], &[1, len, h], be.budget()).unwrap();
        let dos = Tensor::from_f32(
            &do_all[s0 * h * dv..s1 * h * dv],
            &[1, len, h, dv],
            be.budget(),
        )
        .unwrap();

        let in_s = GdnInputs {
            q: &qs,
            k: &ks,
            v: &vs,
            g: &gs,
            beta: &betas,
            initial_state: None,
            cu_seqlens: None,
        };
        let fwd_s = be.chunked_gdn_forward(in_s).unwrap();
        let bwd_s = be
            .chunked_gdn_backward(in_s, &fwd_s.checkpoints, &dos, None)
            .unwrap();

        assert_eq!(
            &f32s(&fwd_p.output)[s0 * h * dv..s1 * h * dv],
            f32s(&fwd_s.output),
            "seg {seg_idx} gdn out"
        );
        let state_stride = h * dk * dv;
        assert_eq!(
            &f32s(&fwd_p.final_state)[seg_idx * state_stride..(seg_idx + 1) * state_stride],
            f32s(&fwd_s.final_state),
            "seg {seg_idx} gdn final_state"
        );
        assert_eq!(
            &f32s(&bwd_p.q)[s0 * h * dk..s1 * h * dk],
            f32s(&bwd_s.q),
            "seg {seg_idx} gdn dq"
        );
        assert_eq!(
            &f32s(&bwd_p.k)[s0 * h * dk..s1 * h * dk],
            f32s(&bwd_s.k),
            "seg {seg_idx} gdn dk"
        );
        assert_eq!(
            &f32s(&bwd_p.v)[s0 * h * dv..s1 * h * dv],
            f32s(&bwd_s.v),
            "seg {seg_idx} gdn dv"
        );
        assert_eq!(
            &f32s(&bwd_p.g)[s0 * h..s1 * h],
            f32s(&bwd_s.g),
            "seg {seg_idx} gdn dg"
        );
        assert_eq!(
            &f32s(&bwd_p.beta)[s0 * h..s1 * h],
            f32s(&bwd_s.beta),
            "seg {seg_idx} gdn dbeta"
        );
    }
}

#[test]
fn packed_conv1d_silu_matches_independent_segments_bitwise() {
    let be = backend();
    let segs = [5usize, 8, 3];
    let total: usize = segs.iter().sum();
    let cu = vec![0u32, 5, 13, 16];
    let (c, k) = (12usize, 4usize);

    let x_all = fill_pattern(total * c, 21);
    let w_all = fill_pattern(c * k, 22);
    let gy_all = fill_pattern(total * c, 23);

    let x = Tensor::from_f32(&x_all, &[1, total, c], be.budget()).unwrap();
    let w = Tensor::from_f32(&w_all, &[c, k], be.budget()).unwrap();
    let gy = Tensor::from_f32(&gy_all, &[1, total, c], be.budget()).unwrap();

    let y_p = be.causal_conv1d_silu_packed_forward(&x, &w, &cu).unwrap();
    let (gx_p, gw_p) = be
        .causal_conv1d_silu_packed_backward(&x, &w, &cu, &gy)
        .unwrap();

    let mut gw_sum = vec![0.0f32; c * k];
    for (seg_idx, win) in cu.windows(2).enumerate() {
        let (s0, s1) = (win[0] as usize, win[1] as usize);
        let len = s1 - s0;
        let xs = Tensor::from_f32(&x_all[s0 * c..s1 * c], &[1, len, c], be.budget()).unwrap();
        let gys = Tensor::from_f32(&gy_all[s0 * c..s1 * c], &[1, len, c], be.budget()).unwrap();
        let ys = be.causal_conv1d_silu_forward(&xs, &w).unwrap();
        let (gxs, gws) = be.causal_conv1d_silu_backward(&xs, &w, &gys).unwrap();

        assert_eq!(
            &f32s(&y_p)[s0 * c..s1 * c],
            f32s(&ys),
            "seg {seg_idx} conv1d y"
        );
        assert_eq!(
            &f32s(&gx_p)[s0 * c..s1 * c],
            f32s(&gxs),
            "seg {seg_idx} conv1d gx"
        );
        for (a, &b) in gw_sum.iter_mut().zip(f32s(&gws)) {
            *a += b;
        }
    }
    for (i, (&got, &want)) in f32s(&gw_p).iter().zip(&gw_sum).enumerate() {
        assert!(
            (got - want).abs() <= 1e-6,
            "conv1d gw[{i}] got {got} want {want}"
        );
    }
}
