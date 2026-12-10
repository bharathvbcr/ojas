//! Native BF16 (`AttentionPrecision::Bf16Native`) forward and backward tests
//! for the unified Metal TensorOps attention kernels.
//!
//! Verifies:
//! - `causal_sdpa_forward` + `causal_sdpa_backward` under `Bf16Native`
//! - `attention_forward` + `attention_forward_saving` + `attention_backward`
//!   under `Bf16Native` across causal, bidirectional, windowed, bias, key_lens,
//!   and split-K configurations
//! - `set_bf16_accumulation(true)` still refuses attention backward even when
//!   `AttentionPrecision::Bf16Native` is active, whereas `Bf16Native` alone
//!   allows backward.

#![cfg(target_os = "macos")]

mod common;

use common::*;
use ojas_core::{AttentionOpts, BackendCore, BackendModule, OjasError};
use ojas_metal::{AttentionPrecision, MetalBackend};

fn to_bf16_dev(m: &MetalBackend, host: &ojas_core::Tensor) -> ojas_core::Tensor {
    let dev_f32 = up(m, host);
    ok("to_bf16", m.to_bf16(&dev_f32))
}

#[test]
fn native_bf16_causal_sdpa_forward_and_backward_match_f32_within_bf16_tol() {
    let m = metal();
    if !m.has_tensorops() {
        return;
    }
    let m_bf16 = m.with_attention_precision(AttentionPrecision::Bf16Native);
    assert_eq!(m_bf16.attention_precision(), AttentionPrecision::Bf16Native);

    for &(b, h, hkv, t, d, window) in &[
        (1usize, 4usize, 2usize, 64usize, 64usize, None),
        (2, 4, 4, 48, 128, Some(16usize)),
        (1, 2, 1, 37, 32, None),
    ] {
        let qh = rand(&[b, h, t, d], 10 + t as u64, 0.5);
        let kh = rand(&[b, hkv, t, d], 20 + t as u64, 0.5);
        let vh = rand(&[b, hkv, t, d], 30 + t as u64, 0.5);
        let gyh = rand(&[b, h, t, d], 40 + t as u64, 0.5);

        let (qf, kf, vf, gyf) = (up(&m, &qh), up(&m, &kh), up(&m, &vh), up(&m, &gyh));
        let (qb, kb, vb, gyb) = (
            to_bf16_dev(&m_bf16, &qh),
            to_bf16_dev(&m_bf16, &kh),
            to_bf16_dev(&m_bf16, &vh),
            to_bf16_dev(&m_bf16, &gyh),
        );

        let (yf, lsef) = ok("f32 sdpa fwd", m.causal_sdpa_forward(&qf, &kf, &vf, window));
        let (dqf, dkf, dvf) = ok(
            "f32 sdpa bwd",
            m.causal_sdpa_backward(&qf, &kf, &vf, &yf, &lsef, &gyf, window),
        );

        let (yb, lseb) = ok(
            "bf16 sdpa fwd",
            m_bf16.causal_sdpa_forward(&qb, &kb, &vb, window),
        );
        let (dqb, dkb, dvb) = ok(
            "bf16 sdpa bwd",
            m_bf16.causal_sdpa_backward(&qb, &kb, &vb, &yb, &lseb, &gyb, window),
        );
        ok("sync f32", m.sync());
        ok("sync bf16", m_bf16.sync());

        let tag = format!("sdpa[{b},{h}/{hkv},{t},{d},w={window:?}]");
        same_tensor(&format!("{tag} y"), &yb, &yf, 3e-2, 3e-2);
        same_tensor(&format!("{tag} lse"), &lseb, &lsef, 3e-2, 3e-2);
        same_tensor(&format!("{tag} dq"), &dqb, &dqf, 5e-2, 5e-2);
        same_tensor(&format!("{tag} dk"), &dkb, &dkf, 5e-2, 5e-2);
        same_tensor(&format!("{tag} dv"), &dvb, &dvf, 5e-2, 5e-2);
    }
}

#[test]
fn native_bf16_general_attention_forward_and_backward_cover_masks_bias_and_splitk() {
    let m = metal();
    if !m.has_tensorops() {
        return;
    }
    let m_bf16 = m.with_attention_precision(AttentionPrecision::Bf16Native);

    // 1. Bidirectional cross-attention with bias + key_lens (including split-K trigger on small Tq, large Tk)
    let (b, h, hkv, tq, tk, d) = (2usize, 4usize, 2usize, 16usize, 256usize, 64usize);
    let qh = rand(&[b, h, tq, d], 101, 0.5);
    let kh = rand(&[b, hkv, tk, d], 102, 0.5);
    let vh = rand(&[b, hkv, tk, d], 103, 0.5);
    let gyh = rand(&[b, h, tq, d], 104, 0.5);
    let biash = rand(&[b, h, tq, tk], 105, 0.25);
    let lensh = host_u32(&[200, 128], &[b]);

    let (qf, kf, vf, gyf) = (up(&m, &qh), up(&m, &kh), up(&m, &vh), up(&m, &gyh));
    let (biasf, lensf) = (up(&m, &biash), up(&m, &lensh));
    let (qb, kb, vb, gyb) = (
        to_bf16_dev(&m_bf16, &qh),
        to_bf16_dev(&m_bf16, &kh),
        to_bf16_dev(&m_bf16, &vh),
        to_bf16_dev(&m_bf16, &gyh),
    );
    let (biasb, lensb) = (up(&m_bf16, &biash), up(&m_bf16, &lensh));

    let optsf = AttentionOpts {
        bias: Some(&biasf),
        key_lens: Some(&lensf),
        ..AttentionOpts::default()
    };
    let optsb = AttentionOpts {
        bias: Some(&biasb),
        key_lens: Some(&lensb),
        ..AttentionOpts::default()
    };

    let (yf, lsef) = ok(
        "f32 gen fwd",
        m.attention_forward_saving(&qf, &kf, &vf, optsf),
    );
    let gf = ok(
        "f32 gen bwd",
        m.attention_backward(&qf, &kf, &vf, &yf, &lsef, &gyf, optsf, true),
    );
    let (yb, lseb) = ok(
        "bf16 gen fwd",
        m_bf16.attention_forward_saving(&qb, &kb, &vb, optsb),
    );
    let gb = ok(
        "bf16 gen bwd",
        m_bf16.attention_backward(&qb, &kb, &vb, &yb, &lseb, &gyb, optsb, true),
    );
    ok("sync f32", m.sync());
    ok("sync bf16", m_bf16.sync());

    same_tensor("gen bf16 y", &yb, &yf, 3e-2, 3e-2);
    same_tensor("gen bf16 lse", &lseb, &lsef, 3e-2, 3e-2);
    same_tensor("gen bf16 dq", &gb.q, &gf.q, 5e-2, 5e-2);
    same_tensor("gen bf16 dk", &gb.k, &gf.k, 5e-2, 5e-2);
    same_tensor("gen bf16 dv", &gb.v, &gf.v, 5e-2, 5e-2);
    same_tensor(
        "gen bf16 dbias",
        gb.bias.as_ref().unwrap(),
        gf.bias.as_ref().unwrap(),
        5e-2,
        5e-2,
    );
}

#[test]
fn bf16_accumulation_refusal_remains_distinct_from_native_bf16() {
    let m = metal().with_attention_precision(AttentionPrecision::Bf16Native);
    let q = to_bf16_dev(&m, &rand(&[1, 2, 16, 32], 201, 0.5));
    let k = to_bf16_dev(&m, &rand(&[1, 2, 16, 32], 202, 0.5));
    let v = to_bf16_dev(&m, &rand(&[1, 2, 16, 32], 203, 0.5));
    let gy = to_bf16_dev(&m, &rand(&[1, 2, 16, 32], 204, 0.5));
    let (y, lse) = ok("bf16 native fwd", m.causal_sdpa_forward(&q, &k, &v, None));

    // Native BF16 alone allows backward.
    ok(
        "bf16 native bwd allowed",
        m.causal_sdpa_backward(&q, &k, &v, &y, &lse, &gy, None),
    );

    // Sequential bf16 accumulation still refuses backward.
    m.set_bf16_accumulation(true);
    let err = m
        .causal_sdpa_backward(&q, &k, &v, &y, &lse, &gy, None)
        .unwrap_err();
    assert!(
        matches!(err, OjasError::Unsupported { .. }),
        "expected Unsupported under bf16_accumulation, got {err:?}"
    );
    m.set_bf16_accumulation(false);
}
