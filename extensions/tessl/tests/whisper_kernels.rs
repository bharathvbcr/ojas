//! Numeric parity and adversarial fail-closed tests for `kernels/whisper.metal`,
//! `src/whisper_kernels.rs`, and the NT IEEE f16 GEMM additions in `src/gemm.rs`.
//!
//! Every numeric test fills its output buffer with a distinctive sentinel pattern
//! before dispatching and compares against an independent f64 CPU reference.
//! Every error-path test verifies `Err` with zero GPU dispatches.

#![cfg(target_os = "macos")]

mod common;

use std::sync::Arc;

use common::{random_f32, tensor_bf16, tensor_f32, with_gpu, with_two_gpus};
use tessl::bert::bias_add;
use tessl::gemm::{cast_f16_to_f32_into, cast_f32_to_f16_into, gemm_nt_f16, gemm_nt_f16_bias};
use tessl::tensor::{
    bf16_bits_to_f32, f16_bits_to_f32, f32_slice_to_bf16, f32_slice_to_f16, f32_to_bf16_bits, f32_to_f16_bits,
    GpuBuffer, Tensor,
};
use tessl::whisper_kernels::{
    add_pos_f32, align_zscore_median_mean_f32, bias_gelu_erf_cast_bf16, bias_gelu_erf_cast_f16, bias_gelu_erf_f32,
    conv1d_im2col_k3_bf16, conv1d_im2col_k3_f16, conv1d_im2col_k3_f32, conv1d_k3_out_len, cross_attn_h64_bf16,
    cross_attn_h64_f16, cross_attn_h64_f32, embed_token_pos_f32, layer_norm_cast_bf16, layer_norm_cast_f16,
    layer_norm_f32, log_mel_spectrogram_f32, mel_log_norm_f32, residual_add_f32, stft_power_f32, Conv1dInputLayout,
    CrossAttnAlign, WHISPER_ALIGN_SKIP_HEAD, WHISPER_HEAD_DIM, WHISPER_N_FFT, WHISPER_N_FREQ_BINS,
};
use tessl::GpuRuntime;

const SENTINEL_F32_BITS: u32 = 0x7fa5_a5a5;
const SENTINEL_U16: u16 = 0x7e55;

fn buf_f32(rt: &Arc<GpuRuntime>, data: &[f32]) -> GpuBuffer {
    let b = rt.alloc_buffer(data.len() * 4).expect("alloc f32");
    b.write_f32(data);
    b
}

fn buf_f32_sentinel(rt: &Arc<GpuRuntime>, n: usize) -> GpuBuffer {
    buf_f32(rt, &vec![f32::from_bits(SENTINEL_F32_BITS); n])
}

fn buf_u16_sentinel(rt: &Arc<GpuRuntime>, n: usize) -> GpuBuffer {
    let b = rt.alloc_buffer(n * 2).expect("alloc u16");
    b.write_bf16_bits(&vec![SENTINEL_U16; n]);
    b
}

fn buf_u32(rt: &Arc<GpuRuntime>, data: &[u32]) -> GpuBuffer {
    let b = rt.alloc_buffer(data.len() * 4).expect("alloc u32");
    b.write_u32(data);
    b
}

fn read_u16_bits(buf: &GpuBuffer, n: usize) -> Vec<u16> {
    let bytes = buf.contents_u8();
    bytes[..n * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

fn tensor_f16(rt: &Arc<GpuRuntime>, shape: &[usize], data: &[f32]) -> Tensor {
    let t = rt.alloc_tensor_f16(shape).expect("alloc f16");
    t.buffer.write_f16_bits(&f32_slice_to_f16(data));
    t
}

/// Independent f64 erf(x) via power series (|x| <= 3.5) and Laplace continued
/// fraction for erfc(|x|) (|x| > 3.5), accurate to ~1e-14 everywhere.
fn erf_f64_ref(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let val = if ax <= 3.5 {
        let mut sum = ax;
        let mut term = ax;
        let x2 = ax * ax;
        for k in 1..120 {
            term *= -x2 / (k as f64);
            let add = term / (2 * k + 1) as f64;
            sum += add;
            if add.abs() <= sum.abs() * 1e-16 {
                break;
            }
        }
        (2.0 / std::f64::consts::PI.sqrt()) * sum
    } else {
        // Continued fraction for erfc(ax):
        // erfc(x) = (exp(-x^2) / (x * sqrt(pi))) * (1 / (1 + (1/2)/x^2 / (1 + (2/2)/x^2 / ...)))
        // Evaluate bottom-up from N = 60.
        let mut cf = 0.0f64;
        for n in (1..=60).rev() {
            cf = (0.5 * n as f64) / (ax * ax + cf);
        }
        let erfc_val = (-ax * ax).exp() / (ax * std::f64::consts::PI.sqrt()) / (1.0 + cf);
        1.0 - erfc_val
    };
    sign * val
}

fn gelu_erf_f64(x: f64) -> f64 {
    0.5 * x * (1.0 + erf_f64_ref(x / std::f64::consts::SQRT_2))
}

fn assert_close(label: &str, got: &[f32], want: &[f64], atol: f64, rtol: f64) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let mut worst_abs = 0.0f64;
    let mut worst_idx = 0usize;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.is_finite(), "{label}: non-finite output at {i}: {g}");
        let diff = (g as f64 - w).abs();
        let tol = atol + rtol * w.abs();
        if diff > worst_abs {
            worst_abs = diff;
            worst_idx = i;
        }
        assert!(
            diff <= tol,
            "{label}: mismatch at {i}: got {g}, want {w} (|diff|={diff:.3e} > tol={tol:.3e})"
        );
    }
    let _ = (worst_abs, worst_idx);
}

// =============================================================================
// 1. NT IEEE f16 GEMM (`gemm_nt_f16`, `gemm_nt_f16_bias`, `cast_*_into`)
// =============================================================================

#[test]
fn gemm_nt_f16_and_bias_match_f64_reference_and_bit_parity() {
    with_gpu(|rt| {
        for &(m, n, k) in &[(1usize, 64usize, 64usize), (17, 73, 96), (128, 64, 128), (133, 130, 80)] {
            let a_h = random_f32(m * k, 0x1001 ^ (m * 31 + k) as u64);
            let b_h = random_f32(n * k, 0x2002 ^ (n * 17 + k) as u64);
            let bias_h = random_f32(n, 0x3003 ^ n as u64);

            let a_f16 = tensor_f16(rt, &[m, k], &a_h);
            let b_f16 = tensor_f16(rt, &[n, k], &b_h);
            let bias = tensor_f32(rt, &[n], &bias_h);

            // Sentinel-filled outputs.
            let c_plain = tensor_f32(rt, &[m, n], &vec![f32::from_bits(SENTINEL_F32_BITS); m * n]);
            let c_fused = tensor_f32(rt, &[m, n], &vec![f32::from_bits(SENTINEL_F32_BITS); m * n]);
            let c_from_f32 = tensor_f32(rt, &[m, n], &vec![f32::from_bits(SENTINEL_F32_BITS); m * n]);

            gemm_nt_f16(&a_f16, &b_f16, &c_plain).expect("gemm_nt_f16");
            gemm_nt_f16_bias(&a_f16, &b_f16, &c_fused, &bias).expect("gemm_nt_f16_bias");

            // Also test f32 auto-cast path into gemm_nt_f16_bias.
            let a_f32 = tensor_f32(rt, &[m, k], &a_h);
            let b_f32 = tensor_f32(rt, &[n, k], &b_h);
            gemm_nt_f16_bias(&a_f32, &b_f32, &c_from_f32, &bias).expect("gemm_nt_f16_bias f32 auto-cast");

            // Two-step separate bias_add for bit-identity check.
            let c_two_step = tensor_f32(rt, &[m, n], &vec![f32::from_bits(SENTINEL_F32_BITS); m * n]);
            gemm_nt_f16(&a_f16, &b_f16, &c_two_step).expect("gemm_nt_f16 two-step");
            bias_add(rt, &c_two_step.buffer, &bias.buffer, m as u32, n as u32).expect("bias_add");
            rt.synchronize().expect("sync");

            let got_plain = c_plain.buffer.read_f32();
            let got_fused = c_fused.buffer.read_f32();
            let got_two_step = c_two_step.buffer.read_f32();
            let got_auto = c_from_f32.buffer.read_f32();

            // Fused bias must match plain NT + bias_add bit for bit.
            for i in 0..(m * n) {
                assert_eq!(
                    got_fused[i].to_bits(),
                    got_two_step[i].to_bits(),
                    "gemm_nt_f16_bias bit mismatch vs two-step at ({m}x{n}x{k})[{i}]"
                );
                assert_eq!(
                    got_fused[i].to_bits(),
                    got_auto[i].to_bits(),
                    "gemm_nt_f16_bias f32 auto-cast mismatch at ({m}x{n}x{k})[{i}]"
                );
            }

            // Independent f64 reference over f16-rounded operands.
            let ar: Vec<f64> = a_h
                .iter()
                .map(|&v| f16_bits_to_f32(f32_to_f16_bits(v)) as f64)
                .collect();
            let br: Vec<f64> = b_h
                .iter()
                .map(|&v| f16_bits_to_f32(f32_to_f16_bits(v)) as f64)
                .collect();
            let mut ref_plain = vec![0.0f64; m * n];
            let mut ref_bias = vec![0.0f64; m * n];
            for i in 0..m {
                for j in 0..n {
                    let mut acc = 0.0f64;
                    for p in 0..k {
                        acc += ar[i * k + p] * br[j * k + p];
                    }
                    ref_plain[i * n + j] = acc;
                    ref_bias[i * n + j] = acc + bias_h[j] as f64;
                }
            }
            let bound = (8.0 * f32::EPSILON as f64 * k as f64).max(1e-3);
            assert_close(&format!("gemm_nt_f16 {m}x{n}x{k}"), &got_plain, &ref_plain, bound, 1e-4);
            assert_close(
                &format!("gemm_nt_f16_bias {m}x{n}x{k}"),
                &got_fused,
                &ref_bias,
                bound,
                1e-4,
            );
        }

        // Also verify cast_f32_to_f16_into and cast_f16_to_f32_into round-trip.
        let n = 513usize;
        let src_h = random_f32(n, 0x4444);
        let src = tensor_f32(rt, &[n], &src_h);
        let mid = rt.alloc_tensor_f16(&[n]).unwrap();
        mid.buffer.write_f16_bits(&vec![SENTINEL_U16; n]);
        let dst = tensor_f32(rt, &[n], &vec![f32::from_bits(SENTINEL_F32_BITS); n]);
        cast_f32_to_f16_into(&src, &mid).expect("cast_f32_to_f16_into");
        cast_f16_to_f32_into(&mid, &dst).expect("cast_f16_to_f32_into");
        rt.synchronize().unwrap();
        let got = dst.buffer.read_f32();
        for (i, &v) in src_h.iter().enumerate() {
            let want = f16_bits_to_f32(f32_to_f16_bits(v));
            assert_eq!(got[i].to_bits(), want.to_bits(), "cast_into mismatch at {i}");
        }
    });
}

#[test]
fn gemm_nt_f16_adversarial_errors_zero_dispatches() {
    with_two_gpus(|rt, other| {
        let a = tensor_f16(rt, &[16, 32], &vec![1.0; 16 * 32]);
        let b = tensor_f16(rt, &[24, 32], &vec![1.0; 24 * 32]);
        let c = tensor_f32(rt, &[16, 24], &vec![0.0; 16 * 24]);
        let bias = tensor_f32(rt, &[24], &[0.0; 24]);

        let a_f32 = tensor_f32(rt, &[16, 32], &vec![1.0; 16 * 32]);
        let a_bf = tensor_bf16(rt, &[16, 32], &vec![1.0; 16 * 32]);
        let b_bf = tensor_bf16(rt, &[24, 32], &vec![1.0; 24 * 32]);
        let b_wrong = tensor_f16(rt, &[24, 16], &vec![1.0; 24 * 16]);
        let bias_wrong_len = tensor_f32(rt, &[16], &[0.0; 16]);
        let bias_f16 = tensor_f16(rt, &[24], &[0.0; 24]);
        let bias_other = tensor_f32(other, &[24], &[0.0; 24]);

        rt.take_dispatch_count();
        assert!(gemm_nt_f16(&a_bf, &b, &c).is_err(), "bf16 operand must be refused");
        assert!(
            gemm_nt_f16(&a_f32, &b_bf, &c).is_err(),
            "(f32, bf16) must be refused before casting A"
        );
        assert!(gemm_nt_f16(&a, &b_wrong, &c).is_err(), "K mismatch must be refused");
        assert!(
            gemm_nt_f16_bias(&a_bf, &b, &c, &bias).is_err(),
            "bf16 operand must be refused"
        );
        assert!(
            gemm_nt_f16_bias(&a_f32, &b_bf, &c, &bias).is_err(),
            "(f32, bf16) with bias must be refused before casting A"
        );
        assert!(
            gemm_nt_f16_bias(&a, &b, &c, &bias_wrong_len).is_err(),
            "bias length mismatch"
        );
        assert!(
            gemm_nt_f16_bias(&a, &b, &c, &bias_f16).is_err(),
            "f16 bias must be refused"
        );
        assert!(
            gemm_nt_f16_bias(&a, &b, &c, &bias_other).is_err(),
            "foreign runtime bias"
        );
        let c_small = tensor_f32(rt, &[1, 24], &[0.0; 24]);
        let a_one = tensor_f16(rt, &[1, 32], &[1.0; 32]);
        assert!(
            gemm_nt_f16_bias(&a_one, &b, &c_small, &c_small).is_err(),
            "overlapping bias and c must be refused"
        );
        assert_eq!(rt.take_dispatch_count(), 0, "errors must encode zero dispatches");
    });
}

// =============================================================================
// 2. Conv1d k=3 im2col (`f32`, `bf16`, `f16`; ChannelsFirst & TimeFirst; s=1,2)
// =============================================================================

#[test]
fn conv1d_im2col_k3_matches_f64_reference_all_precisions_and_layouts() {
    with_gpu(|rt| {
        for layout in [Conv1dInputLayout::ChannelsFirst, Conv1dInputLayout::TimeFirst] {
            for stride in [1u32, 2u32] {
                for &(c_in, t_in) in &[(1u32, 1u32), (3, 7), (16, 33), (80, 64)] {
                    let t_out = conv1d_k3_out_len(t_in, stride).unwrap();
                    let col_w = (c_in * 3) as usize;
                    let x_h = random_f32((c_in * t_in) as usize, 0x5150 ^ ((c_in as u64) << 16) ^ t_in as u64);
                    let x_buf = buf_f32(rt, &x_h);

                    let out_f32 = buf_f32_sentinel(rt, t_out as usize * col_w);
                    let out_bf16 = buf_u16_sentinel(rt, t_out as usize * col_w);
                    let out_f16 = buf_u16_sentinel(rt, t_out as usize * col_w);

                    assert_eq!(
                        conv1d_im2col_k3_f32(rt, &x_buf, &out_f32, c_in, t_in, stride, layout).unwrap(),
                        t_out
                    );
                    assert_eq!(
                        conv1d_im2col_k3_bf16(rt, &x_buf, &out_bf16, c_in, t_in, stride, layout).unwrap(),
                        t_out
                    );
                    assert_eq!(
                        conv1d_im2col_k3_f16(rt, &x_buf, &out_f16, c_in, t_in, stride, layout).unwrap(),
                        t_out
                    );
                    rt.synchronize().unwrap();

                    let got_f32 = out_f32.read_f32();
                    let got_bf16 = read_u16_bits(&out_bf16, t_out as usize * col_w);
                    let got_f16 = read_u16_bits(&out_f16, t_out as usize * col_w);

                    for to in 0..t_out as usize {
                        for c in 0..c_in as usize {
                            for k in 0..3usize {
                                let ti = to as isize * stride as isize + k as isize - 1;
                                let expected = if ti >= 0 && ti < t_in as isize {
                                    let idx = match layout {
                                        Conv1dInputLayout::ChannelsFirst => c * t_in as usize + ti as usize,
                                        Conv1dInputLayout::TimeFirst => ti as usize * c_in as usize + c,
                                    };
                                    x_h[idx]
                                } else {
                                    0.0f32
                                };
                                let o_idx = to * col_w + c * 3 + k;
                                assert_eq!(
                                    got_f32[o_idx].to_bits(),
                                    expected.to_bits(),
                                    "im2col f32 mismatch ({layout:?} s={stride} c={c_in} t={t_in}) at [{to},{c},{k}]"
                                );
                                assert_eq!(
                                    got_bf16[o_idx],
                                    f32_to_bf16_bits(expected),
                                    "im2col bf16 mismatch at [{to},{c},{k}]"
                                );
                                assert_eq!(
                                    got_f16[o_idx],
                                    f32_to_f16_bits(expected),
                                    "im2col f16 mismatch at [{to},{c},{k}]"
                                );
                            }
                        }
                    }
                }
            }
        }
    });
}

// =============================================================================
// 3. Bias+GELU-erf, AddPos, Token+Pos Embed, ResidualAdd, LayerNorm Cast
// =============================================================================

#[test]
fn bias_gelu_erf_and_cast_variants_match_f64_reference() {
    with_gpu(|rt| {
        let rows = 19u32;
        let cols = 67u32;
        let n = (rows * cols) as usize;
        let mut x_h = random_f32(n, 0x6e10);
        // Include extreme negative tails, zero, and large positive values.
        for (i, v) in x_h.iter_mut().enumerate() {
            *v = match i % 7 {
                0 => -12.0 + (i as f32 * 0.001),
                1 => -4.5,
                2 => -0.75,
                3 => 0.0,
                4 => 0.5,
                5 => 3.25,
                _ => *v * 5.0,
            };
        }
        let bias_h = random_f32(cols as usize, 0x6e11);

        for with_bias in [true, false] {
            let x_ip = buf_f32(rt, &x_h);
            let x_ro = buf_f32(rt, &x_h);
            let b_buf = buf_f32(rt, &bias_h);
            let bias_opt = with_bias.then_some(&b_buf);
            let out_bf = buf_u16_sentinel(rt, n);
            let out_f16 = buf_u16_sentinel(rt, n);

            bias_gelu_erf_f32(rt, &x_ip, bias_opt, rows, cols).unwrap();
            bias_gelu_erf_cast_bf16(rt, &x_ro, bias_opt, &out_bf, rows, cols).unwrap();
            bias_gelu_erf_cast_f16(rt, &x_ro, bias_opt, &out_f16, rows, cols).unwrap();
            rt.synchronize().unwrap();

            let got_f32 = x_ip.read_f32();
            let got_bf = read_u16_bits(&out_bf, n);
            let got_f16 = read_u16_bits(&out_f16, n);

            let want: Vec<f64> = (0..n)
                .map(|i| {
                    let c = i % cols as usize;
                    let v = x_h[i] as f64 + if with_bias { bias_h[c] as f64 } else { 0.0 };
                    gelu_erf_f64(v)
                })
                .collect();
            assert_close(&format!("gelu_erf f32 bias={with_bias}"), &got_f32, &want, 1e-6, 1e-5);
            for i in 0..n {
                let want_bf = bf16_bits_to_f32(f32_to_bf16_bits(got_f32[i]));
                let want_f16 = f16_bits_to_f32(f32_to_f16_bits(got_f32[i]));
                assert_eq!(
                    bf16_bits_to_f32(got_bf[i]).to_bits(),
                    want_bf.to_bits(),
                    "gelu_erf cast bf16 mismatch at {i}"
                );
                assert_eq!(
                    f16_bits_to_f32(got_f16[i]).to_bits(),
                    want_f16.to_bits(),
                    "gelu_erf cast f16 mismatch at {i}"
                );
            }
        }
    });
}

#[test]
fn add_pos_embed_token_pos_and_residual_add_match_f64_reference() {
    with_gpu(|rt| {
        let rows = 7u32;
        let dim = 64u32;
        let vocab = 32u32;
        let max_pos = 20u32;
        let pos_offset = 5u32;

        let x_h = random_f32((rows * dim) as usize, 0x7001);
        let y_h = random_f32((rows * dim) as usize, 0x7002);
        let bias_h = random_f32(dim as usize, 0x7003);
        let tok_h = random_f32((vocab * dim) as usize, 0x7004);
        let pos_h = random_f32((max_pos * dim) as usize, 0x7005);

        // 1. add_pos_f32
        let x_buf = buf_f32(rt, &x_h);
        let pos_buf = buf_f32(rt, &pos_h);
        add_pos_f32(rt, &x_buf, &pos_buf, rows, dim, pos_offset, max_pos).unwrap();

        // 2. embed_token_pos_f32 with one OOB token id -> quiet NaN 0x7fc00000u.
        let ids_h = vec![0u32, 31, vocab, 12, u32::MAX, 5, 19];
        let ids_buf = buf_u32(rt, &ids_h);
        let tok_buf = buf_f32(rt, &tok_h);
        let emb_out = buf_f32_sentinel(rt, (rows * dim) as usize);
        embed_token_pos_f32(
            rt, &ids_buf, &tok_buf, &pos_buf, &emb_out, rows, dim, vocab, pos_offset, max_pos,
        )
        .unwrap();

        // 3. residual_add_f32 (with bias and without bias)
        let r1 = buf_f32(rt, &x_h);
        let r2 = buf_f32(rt, &x_h);
        let y_buf = buf_f32(rt, &y_h);
        let b_buf = buf_f32(rt, &bias_h);
        residual_add_f32(rt, &r1, &y_buf, Some(&b_buf), rows, dim).unwrap();
        residual_add_f32(rt, &r2, &y_buf, None, rows, dim).unwrap();
        rt.synchronize().unwrap();

        let got_add_pos = x_buf.read_f32();
        let got_emb = emb_out.read_f32();
        let got_r1 = r1.read_f32();
        let got_r2 = r2.read_f32();

        for r in 0..rows as usize {
            for d in 0..dim as usize {
                let i = r * dim as usize + d;
                let p = pos_h[(pos_offset as usize + r) * dim as usize + d];
                assert!((got_add_pos[i] as f64 - (x_h[i] as f64 + p as f64)).abs() <= 1e-6);

                let id = ids_h[r];
                if id >= vocab {
                    assert_eq!(
                        got_emb[i].to_bits(),
                        0x7fc0_0000,
                        "OOB id {id} at row {r} col {d} must write quiet NaN 0x7fc00000"
                    );
                } else {
                    let want = tok_h[id as usize * dim as usize + d] as f64 + p as f64;
                    assert!((got_emb[i] as f64 - want).abs() <= 1e-6);
                }

                let w1 = x_h[i] as f64 + y_h[i] as f64 + bias_h[d] as f64;
                let w2 = x_h[i] as f64 + y_h[i] as f64;
                assert!((got_r1[i] as f64 - w1).abs() <= 1e-6);
                assert!((got_r2[i] as f64 - w2).abs() <= 1e-6);
            }
        }
    });
}

#[test]
fn layer_norm_f32_and_cast_variants_match_f64_reference() {
    with_gpu(|rt| {
        let rows = 5u32;
        let dim = 384u32;
        let eps = 1e-5f32;
        let n = (rows * dim) as usize;
        let mut x_h = random_f32(n, 0x8001);
        // Row 0: large mean cancellation stress test.
        for v in &mut x_h[0..dim as usize] {
            *v += 10_000.0;
        }
        // Row 1: constant row (zero variance -> output must equal bias b).
        x_h[dim as usize..2 * dim as usize].fill(42.5);

        let w_h = random_f32(dim as usize, 0x8002);
        let b_h = random_f32(dim as usize, 0x8003);
        let x = buf_f32(rt, &x_h);
        let w = buf_f32(rt, &w_h);
        let b = buf_f32(rt, &b_h);

        let out_f32 = buf_f32_sentinel(rt, n);
        let out_bf = buf_u16_sentinel(rt, n);
        let out_f16 = buf_u16_sentinel(rt, n);

        layer_norm_f32(rt, &x, &w, &b, &out_f32, rows, dim, eps).unwrap();
        layer_norm_cast_bf16(rt, &x, &w, &b, &out_bf, rows, dim, eps).unwrap();
        layer_norm_cast_f16(rt, &x, &w, &b, &out_f16, rows, dim, eps).unwrap();
        rt.synchronize().unwrap();

        let got_f32 = out_f32.read_f32();
        let got_bf = read_u16_bits(&out_bf, n);
        let got_f16 = read_u16_bits(&out_f16, n);

        let mut want = vec![0.0f64; n];
        for r in 0..rows as usize {
            let row = &x_h[r * dim as usize..(r + 1) * dim as usize];
            let mean = row.iter().map(|&v| v as f64).sum::<f64>() / dim as f64;
            let var = row
                .iter()
                .map(|&v| {
                    let c = v as f64 - mean;
                    c * c
                })
                .sum::<f64>()
                / dim as f64;
            let inv = 1.0 / (var + eps as f64).sqrt();
            for d in 0..dim as usize {
                want[r * dim as usize + d] = (row[d] as f64 - mean) * inv * w_h[d] as f64 + b_h[d] as f64;
            }
        }
        assert_close("layer_norm_f32", &got_f32, &want, 2e-4, 2e-4);
        // Constant row 1 must be exact bias.
        for d in 0..dim as usize {
            assert!((got_f32[dim as usize + d] - b_h[d]).abs() <= 1e-6);
        }
        for i in 0..n {
            assert!((bf16_bits_to_f32(got_bf[i]) as f64 - want[i]).abs() <= 2e-2);
            assert!((f16_bits_to_f32(got_f16[i]) as f64 - want[i]).abs() <= 3e-3);
        }
    });
}

// =============================================================================
// 4. Fused Cross-Attention (`f32`, `bf16`, `f16`) + Alignment Extraction
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn cross_attn_f64_ref(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    t_q: usize,
    t_enc: usize,
    heads: usize,
    scale: f64,
    slots: &[u32],
    n_align: usize,
) -> (Vec<f64>, Vec<f64>) {
    let d = WHISPER_HEAD_DIM as usize;
    let mut o = vec![0.0f64; t_q * heads * d];
    let mut align = vec![0.0f64; n_align * t_q * t_enc];
    for tq in 0..t_q {
        for (h, &slot) in slots.iter().enumerate().take(heads) {
            let q_off = (tq * heads + h) * d;
            let mut scores = vec![0.0f64; t_enc];
            let mut max_s = f64::NEG_INFINITY;
            for (tk, score_slot) in scores.iter_mut().enumerate() {
                let k_off = (tk * heads + h) * d;
                let mut dot = 0.0f64;
                for i in 0..d {
                    dot += q[q_off + i] * k[k_off + i];
                }
                let s = dot * scale;
                *score_slot = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum = 0.0f64;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum += *s;
            }
            for (tk, &w) in scores.iter().enumerate() {
                let p = w / sum;
                if (slot as usize) < n_align {
                    align[(slot as usize * t_q + tq) * t_enc + tk] = p;
                }
                let v_off = (tk * heads + h) * d;
                for i in 0..d {
                    o[q_off + i] += p * v[v_off + i];
                }
            }
        }
    }
    (o, align)
}

#[test]
fn cross_attn_h64_matches_f64_reference_all_precisions_and_paths() {
    with_gpu(|rt| {
        let scale = 1.0f32 / (WHISPER_HEAD_DIM as f32).sqrt();
        // Covers T_q=1 decode, T_q>1 prefill, T_enc=1 edge, T_enc<=2048 cached path,
        // and T_enc>2048 streaming path!
        for &(t_q, t_enc, heads) in &[(1u32, 1u32, 4u32), (1, 137, 6), (5, 257, 6), (2, 2055, 2)] {
            let d = WHISPER_HEAD_DIM as usize;
            let q_h = random_f32(t_q as usize * heads as usize * d, 0x9001 ^ t_enc as u64);
            let k_h = random_f32(t_enc as usize * heads as usize * d, 0x9002 ^ t_enc as u64);
            let v_h = random_f32(t_enc as usize * heads as usize * d, 0x9003 ^ t_enc as u64);

            // Capture a sparse subset of heads into alignment slots.
            let mut slots = vec![WHISPER_ALIGN_SKIP_HEAD; heads as usize];
            slots[0] = 0;
            let n_align = if heads > 2 {
                slots[heads as usize - 1] = 1;
                2u32
            } else {
                1u32
            };
            let slots_buf = buf_u32(rt, &slots);

            // --- F32 ---
            let q_f32 = buf_f32(rt, &q_h);
            let k_f32 = buf_f32(rt, &k_h);
            let v_f32 = buf_f32(rt, &v_h);
            let o_f32 = buf_f32_sentinel(rt, q_h.len());
            let o_f32_noalign = buf_f32_sentinel(rt, q_h.len());
            let align_f32 = buf_f32_sentinel(rt, n_align as usize * t_q as usize * t_enc as usize);

            cross_attn_h64_f32(
                rt,
                &q_f32,
                &k_f32,
                &v_f32,
                &o_f32,
                t_q,
                t_enc,
                heads,
                scale,
                Some(CrossAttnAlign {
                    head_slots: &slots_buf,
                    out: &align_f32,
                    n_align,
                }),
            )
            .unwrap();
            cross_attn_h64_f32(
                rt,
                &q_f32,
                &k_f32,
                &v_f32,
                &o_f32_noalign,
                t_q,
                t_enc,
                heads,
                scale,
                None,
            )
            .unwrap();

            // --- BF16 ---
            let q_bf_bits = f32_slice_to_bf16(&q_h);
            let k_bf_bits = f32_slice_to_bf16(&k_h);
            let v_bf_bits = f32_slice_to_bf16(&v_h);
            let q_bf = rt.alloc_buffer(q_bf_bits.len() * 2).unwrap();
            q_bf.write_bf16_bits(&q_bf_bits);
            let k_bf = rt.alloc_buffer(k_bf_bits.len() * 2).unwrap();
            k_bf.write_bf16_bits(&k_bf_bits);
            let v_bf = rt.alloc_buffer(v_bf_bits.len() * 2).unwrap();
            v_bf.write_bf16_bits(&v_bf_bits);
            let o_bf = buf_f32_sentinel(rt, q_h.len());
            let align_bf = buf_f32_sentinel(rt, n_align as usize * t_q as usize * t_enc as usize);
            cross_attn_h64_bf16(
                rt,
                &q_bf,
                &k_bf,
                &v_bf,
                &o_bf,
                t_q,
                t_enc,
                heads,
                scale,
                Some(CrossAttnAlign {
                    head_slots: &slots_buf,
                    out: &align_bf,
                    n_align,
                }),
            )
            .unwrap();

            // --- F16 ---
            let q_f16_bits = f32_slice_to_f16(&q_h);
            let k_f16_bits = f32_slice_to_f16(&k_h);
            let v_f16_bits = f32_slice_to_f16(&v_h);
            let q_f16 = rt.alloc_buffer(q_f16_bits.len() * 2).unwrap();
            q_f16.write_f16_bits(&q_f16_bits);
            let k_f16 = rt.alloc_buffer(k_f16_bits.len() * 2).unwrap();
            k_f16.write_f16_bits(&k_f16_bits);
            let v_f16 = rt.alloc_buffer(v_f16_bits.len() * 2).unwrap();
            v_f16.write_f16_bits(&v_f16_bits);
            let o_f16 = buf_f32_sentinel(rt, q_h.len());
            let align_f16 = buf_f32_sentinel(rt, n_align as usize * t_q as usize * t_enc as usize);
            cross_attn_h64_f16(
                rt,
                &q_f16,
                &k_f16,
                &v_f16,
                &o_f16,
                t_q,
                t_enc,
                heads,
                scale,
                Some(CrossAttnAlign {
                    head_slots: &slots_buf,
                    out: &align_f16,
                    n_align,
                }),
            )
            .unwrap();

            rt.synchronize().unwrap();

            // Compare F32.
            let q64: Vec<f64> = q_h.iter().map(|&x| x as f64).collect();
            let k64: Vec<f64> = k_h.iter().map(|&x| x as f64).collect();
            let v64: Vec<f64> = v_h.iter().map(|&x| x as f64).collect();
            let (want_o, want_a) = cross_attn_f64_ref(
                &q64,
                &k64,
                &v64,
                t_q as usize,
                t_enc as usize,
                heads as usize,
                scale as f64,
                &slots,
                n_align as usize,
            );
            let got_o_f32 = o_f32.read_f32();
            let got_o_noalign = o_f32_noalign.read_f32();
            let got_a_f32 = align_f32.read_f32();
            assert_eq!(
                got_o_f32.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                got_o_noalign.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "align=Some must not change O"
            );
            assert_close(
                &format!("cross_attn f32 O ({t_q},{t_enc},{heads})"),
                &got_o_f32,
                &want_o,
                1e-5,
                1e-4,
            );
            assert_close(
                &format!("cross_attn f32 A ({t_q},{t_enc},{heads})"),
                &got_a_f32,
                &want_a,
                1e-5,
                1e-4,
            );

            // Verify every captured alignment row sums to 1.0.
            for slot in 0..n_align as usize {
                for tq in 0..t_q as usize {
                    let row_start = (slot * t_q as usize + tq) * t_enc as usize;
                    let row_sum: f64 = got_a_f32[row_start..row_start + t_enc as usize]
                        .iter()
                        .map(|&x| x as f64)
                        .sum();
                    assert!((row_sum - 1.0).abs() < 1e-4, "alignment row sum {row_sum} != 1.0");
                }
            }

            // Compare BF16 against f64 over bf16-rounded operands.
            let q64_bf: Vec<f64> = q_bf_bits.iter().map(|&b| bf16_bits_to_f32(b) as f64).collect();
            let k64_bf: Vec<f64> = k_bf_bits.iter().map(|&b| bf16_bits_to_f32(b) as f64).collect();
            let v64_bf: Vec<f64> = v_bf_bits.iter().map(|&b| bf16_bits_to_f32(b) as f64).collect();
            let (want_o_bf, want_a_bf) = cross_attn_f64_ref(
                &q64_bf,
                &k64_bf,
                &v64_bf,
                t_q as usize,
                t_enc as usize,
                heads as usize,
                scale as f64,
                &slots,
                n_align as usize,
            );
            assert_close(
                &format!("cross_attn bf16 O ({t_q},{t_enc},{heads})"),
                &o_bf.read_f32(),
                &want_o_bf,
                1e-5,
                1e-4,
            );
            assert_close(
                &format!("cross_attn bf16 A ({t_q},{t_enc},{heads})"),
                &align_bf.read_f32(),
                &want_a_bf,
                1e-5,
                1e-4,
            );

            // Compare F16 against f64 over f16-rounded operands.
            let q64_f16: Vec<f64> = q_f16_bits.iter().map(|&b| f16_bits_to_f32(b) as f64).collect();
            let k64_f16: Vec<f64> = k_f16_bits.iter().map(|&b| f16_bits_to_f32(b) as f64).collect();
            let v64_f16: Vec<f64> = v_f16_bits.iter().map(|&b| f16_bits_to_f32(b) as f64).collect();
            let (want_o_f16, want_a_f16) = cross_attn_f64_ref(
                &q64_f16,
                &k64_f16,
                &v64_f16,
                t_q as usize,
                t_enc as usize,
                heads as usize,
                scale as f64,
                &slots,
                n_align as usize,
            );
            assert_close(
                &format!("cross_attn f16 O ({t_q},{t_enc},{heads})"),
                &o_f16.read_f32(),
                &want_o_f16,
                1e-5,
                1e-4,
            );
            assert_close(
                &format!("cross_attn f16 A ({t_q},{t_enc},{heads})"),
                &align_f16.read_f32(),
                &want_a_f16,
                1e-5,
                1e-4,
            );
        }
    });
}

// =============================================================================
// 5. GPU Log-Mel Spectrogram (`stft_power_f32`, `mel_log_norm_f32`, `log_mel_spectrogram_f32`)
// =============================================================================

#[test]
fn log_mel_spectrogram_matches_f64_dft_reference() {
    with_gpu(|rt| {
        let n_mels = 80u32;
        let n_frames = 300u32; // crosses multiple 256-frame blocks
        let hop = 160u32;
        let padded_len = (n_frames - 1) * hop + WHISPER_N_FFT;

        // Multi-tone + chirp PCM with quiet silence tail to exercise max-8 clamp.
        let mut pcm_h = vec![0.0f32; padded_len as usize];
        for (i, sample) in pcm_h.iter_mut().enumerate().take((padded_len as usize) * 3 / 4) {
            let t = i as f64 / 16_000.0;
            let s = 0.5 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()
                + 0.25 * (2.0 * std::f64::consts::PI * 1760.0 * t).cos()
                + 0.1 * (2.0 * std::f64::consts::PI * 3200.0 * t).sin();
            *sample = s as f32;
        }

        // Periodic Hann window (N = 400).
        let window_h: Vec<f32> = (0..WHISPER_N_FFT as usize)
            .map(|n| (0.5 * (1.0 - (2.0 * std::f64::consts::PI * n as f64 / WHISPER_N_FFT as f64).cos())) as f32)
            .collect();

        // Synthetic non-negative triangular mel filterbank [n_mels, 201].
        let mut filters_h = vec![0.0f32; (n_mels * WHISPER_N_FREQ_BINS) as usize];
        for m in 0..n_mels as usize {
            let center = (m * (WHISPER_N_FREQ_BINS as usize - 1)) / (n_mels as usize);
            filters_h[m * WHISPER_N_FREQ_BINS as usize + center] = 0.5;
            if center + 1 < WHISPER_N_FREQ_BINS as usize {
                filters_h[m * WHISPER_N_FREQ_BINS as usize + center + 1] = 0.25;
            }
            if center > 0 {
                filters_h[m * WHISPER_N_FREQ_BINS as usize + center - 1] = 0.25;
            }
        }

        let pcm_buf = buf_f32(rt, &pcm_h);
        let win_buf = buf_f32(rt, &window_h);
        let filt_buf = buf_f32(rt, &filters_h);
        let power_buf = buf_f32_sentinel(rt, (n_frames * WHISPER_N_FREQ_BINS) as usize);
        let mel_buf = buf_f32_sentinel(rt, (n_mels * n_frames) as usize);
        let mel_split_buf = buf_f32_sentinel(rt, (n_mels * n_frames) as usize);

        stft_power_f32(rt, &pcm_buf, &win_buf, &power_buf, padded_len, n_frames, hop).unwrap();
        mel_log_norm_f32(rt, &power_buf, &filt_buf, &mel_split_buf, n_frames, n_mels).unwrap();
        log_mel_spectrogram_f32(
            rt, &pcm_buf, &win_buf, &filt_buf, &mel_buf, padded_len, n_frames, n_mels, hop,
        )
        .unwrap();
        rt.synchronize().unwrap();

        let got_power = power_buf.read_f32();
        let got_mel = mel_buf.read_f32();
        let got_mel_split = mel_split_buf.read_f32();
        assert_eq!(
            got_mel.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            got_mel_split.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "log_mel_spectrogram_f32 must match split stft_power + mel_log_norm"
        );

        // Independent f64 DFT + mel + log10 + clamp + norm reference.
        let mut ref_power = vec![0.0f64; (n_frames * WHISPER_N_FREQ_BINS) as usize];
        for t in 0..n_frames as usize {
            let base = t * hop as usize;
            let windowed: Vec<f64> = (0..WHISPER_N_FFT as usize)
                .map(|n| pcm_h[base + n] as f64 * window_h[n] as f64)
                .collect();
            for k in 0..WHISPER_N_FREQ_BINS as usize {
                let mut re = 0.0f64;
                let mut im = 0.0f64;
                let factor = 2.0 * std::f64::consts::PI * k as f64 / WHISPER_N_FFT as f64;
                for (n, &xn) in windowed.iter().enumerate() {
                    let ang = factor * n as f64;
                    re += xn * ang.cos();
                    im -= xn * ang.sin();
                }
                ref_power[t * WHISPER_N_FREQ_BINS as usize + k] = re * re + im * im;
            }
        }
        assert_close("stft_power_f32", &got_power, &ref_power, 5e-4, 5e-5);

        let mut ref_mel = vec![0.0f64; (n_mels * n_frames) as usize];
        let mut gmax = f64::NEG_INFINITY;
        for m in 0..n_mels as usize {
            for t in 0..n_frames as usize {
                let mut acc = 0.0f64;
                for k in 0..WHISPER_N_FREQ_BINS as usize {
                    acc += filters_h[m * WHISPER_N_FREQ_BINS as usize + k] as f64
                        * ref_power[t * WHISPER_N_FREQ_BINS as usize + k];
                }
                let lv = acc.max(1e-10).log10();
                if lv > gmax {
                    gmax = lv;
                }
                ref_mel[m * n_frames as usize + t] = lv;
            }
        }
        for v in &mut ref_mel {
            *v = (v.max(gmax - 8.0) + 4.0) / 4.0;
        }
        assert_close("log_mel_spectrogram_f32", &got_mel, &ref_mel, 5e-4, 5e-4);
    });
}

// =============================================================================
// 6. GPU Alignment Post-Processing (`align_zscore_median_mean_f32`)
// =============================================================================

fn align_postproc_f64_ref(
    weights: &[f32],
    n_align: usize,
    n_tok: usize,
    n_frames: usize,
    medfilt_width: usize,
) -> Vec<f64> {
    let half = medfilt_width / 2;
    let mut out = vec![0.0f64; n_tok * n_frames];
    for h in 0..n_align {
        for t in 0..n_tok {
            let row = &weights[(h * n_tok + t) * n_frames..(h * n_tok + t + 1) * n_frames];
            let mean = row.iter().map(|&x| x as f64).sum::<f64>() / n_frames as f64;
            let var = row
                .iter()
                .map(|&x| {
                    let c = x as f64 - mean;
                    c * c
                })
                .sum::<f64>()
                / n_frames as f64;
            let inv_std = if var > 1e-12 { 1.0 / var.sqrt() } else { 0.0 };
            let z: Vec<f64> = row.iter().map(|&x| (x as f64 - mean) * inv_std).collect();
            for f in 0..n_frames {
                let mut win: Vec<f64> = (0..medfilt_width)
                    .map(|k| {
                        let idx = (f as isize + k as isize - half as isize).clamp(0, n_frames as isize - 1) as usize;
                        z[idx]
                    })
                    .collect();
                win.sort_by(|a, b| a.total_cmp(b));
                out[t * n_frames + f] += win[half];
            }
        }
    }
    for v in &mut out {
        *v /= n_align as f64;
    }
    out
}

#[test]
fn align_zscore_median_mean_matches_f64_reference_both_paths() {
    with_gpu(|rt| {
        // Test edge n_frames=1, typical Whisper shapes, multiple median widths,
        // and n_frames > 2048 streaming path!
        for &(n_align, n_tok, n_frames, med_w) in &[
            (2u32, 3u32, 1u32, 7u32),
            (6, 11, 73, 7),
            (4, 5, 128, 1),
            (3, 4, 95, 11),
            (2, 2, 2060, 7),
        ] {
            let total = (n_align * n_tok * n_frames) as usize;
            let mut w_h = random_f32(total, 0xa119 ^ (n_frames as u64) ^ (med_w as u64));
            // Make token 0 of head 0 constant to test the var <= 1e-12 zero-guard.
            w_h[0..n_frames as usize].fill(0.25);

            let w_buf = buf_f32(rt, &w_h);
            let out_buf = buf_f32_sentinel(rt, (n_tok * n_frames) as usize);
            align_zscore_median_mean_f32(rt, &w_buf, &out_buf, n_align, n_tok, n_frames, med_w).unwrap();
            rt.synchronize().unwrap();

            let got = out_buf.read_f32();
            let want = align_postproc_f64_ref(
                &w_h,
                n_align as usize,
                n_tok as usize,
                n_frames as usize,
                med_w as usize,
            );
            assert_close(
                &format!("align_postproc ({n_align},{n_tok},{n_frames},w={med_w})"),
                &got,
                &want,
                1e-4,
                1e-4,
            );
        }
    });
}

// =============================================================================
// 7. Adversarial Error-Path Tests (ZERO Dispatches on Err)
// =============================================================================

#[test]
fn whisper_kernels_adversarial_errors_zero_dispatches() {
    with_two_gpus(|rt, other| {
        let f32_big = buf_f32(rt, &vec![0.0; 4096]);
        let f32_big2 = buf_f32(rt, &vec![0.0; 4096]);
        let f32_small = buf_f32(rt, &[0.0; 4]);
        let u32_buf = buf_u32(rt, &[0u32; 64]);
        let foreign = buf_f32(other, &vec![0.0; 4096]);

        rt.take_dispatch_count();

        // conv1d_im2col_k3
        assert!(conv1d_k3_out_len(0, 1).is_err());
        assert!(conv1d_k3_out_len(10, 0).is_err());
        assert!(conv1d_k3_out_len(10, 3).is_err());
        assert!(conv1d_im2col_k3_f32(rt, &f32_big, &f32_big2, 0, 10, 1, Conv1dInputLayout::ChannelsFirst).is_err());
        assert!(conv1d_im2col_k3_f32(rt, &f32_big, &f32_big2, 4, 0, 1, Conv1dInputLayout::ChannelsFirst).is_err());
        assert!(conv1d_im2col_k3_f32(rt, &f32_big, &f32_big2, 4, 10, 3, Conv1dInputLayout::ChannelsFirst).is_err());
        assert!(conv1d_im2col_k3_f32(rt, &f32_big, &f32_big, 4, 10, 1, Conv1dInputLayout::ChannelsFirst).is_err());
        assert!(conv1d_im2col_k3_f32(rt, &f32_small, &f32_big2, 4, 10, 1, Conv1dInputLayout::ChannelsFirst).is_err());
        assert!(conv1d_im2col_k3_f32(rt, &foreign, &f32_big2, 4, 10, 1, Conv1dInputLayout::ChannelsFirst).is_err());

        // bias_gelu_erf
        assert!(bias_gelu_erf_f32(rt, &f32_big, None, 0, 16).is_err());
        assert!(bias_gelu_erf_f32(rt, &f32_big, None, 4, 0).is_err());
        assert!(bias_gelu_erf_f32(rt, &f32_big, Some(&f32_big), 4, 16).is_err());
        assert!(bias_gelu_erf_cast_bf16(rt, &f32_big, None, &f32_big, 4, 16).is_err());
        assert!(bias_gelu_erf_cast_f16(rt, &f32_big, Some(&f32_small), &f32_big2, 4, 16).is_err());

        // add_pos & embed_token_pos & residual_add & layer_norm
        assert!(add_pos_f32(rt, &f32_big, &f32_big2, 4, 16, 10, 12).is_err()); // 10+4 > 12
        assert!(add_pos_f32(rt, &f32_big, &f32_big, 4, 16, 0, 12).is_err()); // overlap
        assert!(embed_token_pos_f32(rt, &u32_buf, &f32_big, &f32_big2, &f32_big, 4, 16, 8, 0, 10).is_err()); // overlap
        assert!(embed_token_pos_f32(rt, &u32_buf, &f32_big, &f32_big2, &f32_small, 4, 16, 8, 0, 10).is_err()); // OOB out
        assert!(embed_token_pos_f32(rt, &u32_buf, &f32_big, &f32_big2, &f32_big2, 4, 16, 0, 0, 10).is_err()); // vocab=0
        assert!(residual_add_f32(rt, &f32_big, &f32_big, None, 4, 16).is_err()); // overlap
        assert!(layer_norm_f32(rt, &f32_big, &f32_big2, &f32_big2, &f32_big, 0, 16, 1e-5).is_err());
        assert!(layer_norm_cast_bf16(rt, &f32_big, &f32_big2, &f32_big2, &f32_big, 4, 16, 0.0).is_err());
        assert!(layer_norm_cast_f16(rt, &f32_big, &f32_big2, &f32_big2, &f32_big, 4, 16, f32::NAN).is_err());

        // cross_attn_h64
        assert!(cross_attn_h64_f32(rt, &f32_big, &f32_big, &f32_big, &f32_big2, 0, 4, 2, 0.125, None).is_err());
        assert!(cross_attn_h64_f32(rt, &f32_big, &f32_big, &f32_big, &f32_big2, 2, 0, 2, 0.125, None).is_err());
        assert!(cross_attn_h64_f32(rt, &f32_big, &f32_big, &f32_big, &f32_big2, 2, 4, 0, 0.125, None).is_err());
        assert!(cross_attn_h64_f32(rt, &f32_big, &f32_big, &f32_big, &f32_big2, 2, 4, 2, f32::NAN, None).is_err());
        assert!(cross_attn_h64_f32(rt, &f32_big, &f32_big, &f32_big, &f32_big, 2, 4, 2, 0.125, None).is_err());
        assert!(cross_attn_h64_f32(
            rt,
            &f32_big,
            &f32_big,
            &f32_big,
            &f32_big2,
            2,
            4,
            2,
            0.125,
            Some(CrossAttnAlign {
                head_slots: &u32_buf,
                out: &f32_big2, // overlaps O!
                n_align: 1,
            })
        )
        .is_err());
        assert!(cross_attn_h64_f32(
            rt,
            &f32_big,
            &f32_big,
            &f32_big,
            &f32_big2,
            2,
            4,
            2,
            0.125,
            Some(CrossAttnAlign {
                head_slots: &u32_buf,
                out: &f32_small,
                n_align: 0,
            })
        )
        .is_err());

        // stft_power / mel_log_norm / log_mel_spectrogram
        assert!(stft_power_f32(rt, &f32_big, &f32_big, &f32_big2, 100, 1, 160).is_err()); // padded_len < 400
        assert!(stft_power_f32(rt, &f32_big, &f32_big, &f32_big2, 400, 0, 160).is_err());
        assert!(stft_power_f32(rt, &f32_big, &f32_big, &f32_big2, 400, 1, 0).is_err());
        assert!(mel_log_norm_f32(rt, &f32_big, &f32_big, &f32_big2, 0, 80).is_err());
        assert!(mel_log_norm_f32(rt, &f32_big, &f32_big, &f32_big2, 4, 0).is_err());
        assert!(log_mel_spectrogram_f32(rt, &f32_big, &f32_big, &f32_big, &f32_big, 400, 1, 1, 160).is_err());

        // align_zscore_median_mean
        assert!(align_zscore_median_mean_f32(rt, &f32_big, &f32_big2, 0, 2, 10, 7).is_err());
        assert!(align_zscore_median_mean_f32(rt, &f32_big, &f32_big2, 2, 0, 10, 7).is_err());
        assert!(align_zscore_median_mean_f32(rt, &f32_big, &f32_big2, 2, 2, 0, 7).is_err());
        assert!(align_zscore_median_mean_f32(rt, &f32_big, &f32_big2, 2, 2, 10, 0).is_err());
        assert!(align_zscore_median_mean_f32(rt, &f32_big, &f32_big2, 2, 2, 10, 6).is_err()); // even
        assert!(align_zscore_median_mean_f32(rt, &f32_big, &f32_big2, 2, 2, 10, 17).is_err()); // > 15
        assert!(align_zscore_median_mean_f32(rt, &f32_big, &f32_big, 2, 2, 10, 7).is_err()); // overlap

        assert_eq!(
            rt.take_dispatch_count(),
            0,
            "every adversarial error must return Err with ZERO GPU dispatches"
        );
    });
}
