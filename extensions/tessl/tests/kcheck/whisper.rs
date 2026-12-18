//! Whisper kernels (kernels/whisper.metal), each credited through its public
//! launcher against an independent f64 CPU reference.
//!
//! Outputs are sentinel-filled before dispatch, so an unwritten element fails the
//! comparison. Tolerances are stated at each call: pure data movement and casts
//! are compared bit for bit, f32 arithmetic with an absolute plus relative bound.
//! The alignment post-process is checked against its current documented spec
//! (per-(head, token) z-score over frames, then an edge-clamped median over
//! frames, then the mean over heads), not against upstream Whisper.

use std::sync::Arc;

use crate::common::random_f32;
use tessl::tensor::{
    bf16_bits_to_f32, f16_bits_to_f32, f32_slice_to_bf16, f32_slice_to_f16, f32_to_bf16_bits, f32_to_f16_bits,
    GpuBuffer,
};
use tessl::whisper_kernels::{
    add_pos_f32, align_zscore_median_mean_f32, bias_gelu_erf_cast_bf16, bias_gelu_erf_cast_f16, bias_gelu_erf_f32,
    conv1d_im2col_k3_bf16, conv1d_im2col_k3_f16, conv1d_im2col_k3_f32, conv1d_k3_out_len, cross_attn_h64_bf16,
    cross_attn_h64_f16, cross_attn_h64_f32, embed_token_pos_f32, layer_norm_cast_bf16, layer_norm_cast_f16,
    mel_log_norm_f32, residual_add_f32, stft_power_f32, Conv1dInputLayout, CrossAttnAlign, WHISPER_ALIGN_SKIP_HEAD,
    WHISPER_HEAD_DIM, WHISPER_N_FFT, WHISPER_N_FREQ_BINS,
};
use tessl::GpuRuntime;

use super::Ledger;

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

fn buf_u16(rt: &Arc<GpuRuntime>, bits: &[u16]) -> GpuBuffer {
    let b = rt.alloc_buffer(bits.len() * 2).expect("alloc u16");
    b.write_bf16_bits(bits);
    b
}

fn buf_u32(rt: &Arc<GpuRuntime>, data: &[u32]) -> GpuBuffer {
    let b = rt.alloc_buffer(data.len() * 4).expect("alloc u32");
    b.write_u32(data);
    b
}

fn read_u16(buf: &GpuBuffer, n: usize) -> Vec<u16> {
    buf.contents_u16()[..n].to_vec()
}

fn sync(rt: &GpuRuntime) {
    rt.synchronize().expect("sync");
}

/// |got - want| <= atol + rtol * |want| elementwise, finite outputs only.
fn assert_close(label: &str, got: &[f32], want: &[f64], atol: f64, rtol: f64) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.is_finite(), "{label}: non-finite output at {i}: {g}");
        let diff = (f64::from(g) - w).abs();
        let tol = atol + rtol * w.abs();
        assert!(
            diff <= tol,
            "{label}: mismatch at {i}: got {g}, want {w} (|diff|={diff:.3e} > tol={tol:.3e})"
        );
    }
}

fn widen(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| f64::from(x)).collect()
}

/// erf(x) in f64: power series for |x| <= 3.5, Laplace continued fraction for
/// erfc beyond it. Independent of the kernel's erf.
fn erf_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let val = if ax <= 3.5 {
        let mut sum = ax;
        let mut term = ax;
        let x2 = ax * ax;
        for k in 1..120 {
            term *= -x2 / f64::from(k);
            let add = term / f64::from(2 * k + 1);
            sum += add;
            if add.abs() <= sum.abs() * 1e-16 {
                break;
            }
        }
        (2.0 / std::f64::consts::PI.sqrt()) * sum
    } else {
        let mut cf = 0.0f64;
        for n in (1..=60).rev() {
            cf = (0.5 * f64::from(n)) / (ax * ax + cf);
        }
        1.0 - (-ax * ax).exp() / (ax * std::f64::consts::PI.sqrt()) / (1.0 + cf)
    };
    sign * val
}

fn gelu_erf_f64(x: f64) -> f64 {
    0.5 * x * (1.0 + erf_f64(x / std::f64::consts::SQRT_2))
}

type Im2colLaunch =
    fn(&Arc<GpuRuntime>, &GpuBuffer, &GpuBuffer, u32, u32, u32, Conv1dInputLayout) -> Result<u32, String>;

type CrossAttnLaunch = for<'a> fn(
    &Arc<GpuRuntime>,
    &GpuBuffer,
    &GpuBuffer,
    &GpuBuffer,
    &GpuBuffer,
    u32,
    u32,
    u32,
    f32,
    Option<CrossAttnAlign<'a>>,
) -> Result<(), String>;

/// One im2col case: kernel name, launcher, and the bits an element is expected to hold.
struct Im2colCase {
    name: &'static str,
    launch: Im2colLaunch,
    encode: fn(f32) -> u32,
}

/// One cross-attention case: kernel name, launcher, host values to a device
/// buffer, and the value the device sees for each host element.
struct CrossAttnCase {
    name: &'static str,
    launch: CrossAttnLaunch,
    to_dev: fn(&Arc<GpuRuntime>, &[f32]) -> GpuBuffer,
    visible: fn(f32) -> f32,
}

/// Exact: im2col only moves (and narrows) values, so every output element is
/// compared bit for bit against the padded-window gather.
fn conv1d(rt: &Arc<GpuRuntime>, ledger: &mut Ledger) {
    let cases = [
        Im2colCase {
            name: "whisper_conv1d_im2col_k3_f32",
            launch: conv1d_im2col_k3_f32,
            encode: |v| v.to_bits(),
        },
        Im2colCase {
            name: "whisper_conv1d_im2col_k3_bf16",
            launch: conv1d_im2col_k3_bf16,
            encode: |v| u32::from(f32_to_bf16_bits(v)),
        },
        Im2colCase {
            name: "whisper_conv1d_im2col_k3_f16",
            launch: conv1d_im2col_k3_f16,
            encode: |v| u32::from(f32_to_f16_bits(v)),
        },
    ];
    for Im2colCase { name, launch, encode } in cases {
        let wide = name.ends_with("_f32");
        ledger.credit(rt, name, &[name], || {
            for layout in [Conv1dInputLayout::ChannelsFirst, Conv1dInputLayout::TimeFirst] {
                for stride in [1u32, 2] {
                    for &(c_in, t_in) in &[(3u32, 7u32), (16, 33)] {
                        let t_out = conv1d_k3_out_len(t_in, stride).expect("out len");
                        let n_out = t_out as usize * c_in as usize * 3;
                        let x_h = random_f32(
                            (c_in * t_in) as usize,
                            0x5150 ^ (u64::from(c_in) << 16) ^ u64::from(t_in),
                        );
                        let x = buf_f32(rt, &x_h);
                        let out = if wide {
                            buf_f32_sentinel(rt, n_out)
                        } else {
                            buf_u16_sentinel(rt, n_out)
                        };
                        assert_eq!(launch(rt, &x, &out, c_in, t_in, stride, layout).expect(name), t_out);
                        sync(rt);
                        let got: Vec<u32> = if wide {
                            out.read_f32().iter().map(|v| v.to_bits()).collect()
                        } else {
                            read_u16(&out, n_out).into_iter().map(u32::from).collect()
                        };
                        for to in 0..t_out as usize {
                            for c in 0..c_in as usize {
                                for k in 0..3usize {
                                    let ti = to as isize * stride as isize + k as isize - 1;
                                    let want = if (0..t_in as isize).contains(&ti) {
                                        x_h[match layout {
                                            Conv1dInputLayout::ChannelsFirst => c * t_in as usize + ti as usize,
                                            Conv1dInputLayout::TimeFirst => ti as usize * c_in as usize + c,
                                        }]
                                    } else {
                                        0.0
                                    };
                                    let idx = to * c_in as usize * 3 + c * 3 + k;
                                    assert_eq!(
                                        got[idx],
                                        encode(want),
                                        "{name} ({layout:?} s={stride} c={c_in} t={t_in}) [{to},{c},{k}]"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        });
    }
}

/// GELU(erf) against the f64 erf reference: atol 1e-6, rtol 1e-5 in f32. The
/// cast variants add the output format's rounding step to the relative bound
/// (bf16 2^-8, f16 2^-11) with the same atol.
fn gelu(rt: &Arc<GpuRuntime>, ledger: &mut Ledger) {
    let (rows, cols) = (5u32, 67u32);
    let n = (rows * cols) as usize;
    let mut x_h = random_f32(n, 0x6e10);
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
    let want = |with_bias: bool| -> Vec<f64> {
        (0..n)
            .map(|i| {
                let b = if with_bias {
                    f64::from(bias_h[i % cols as usize])
                } else {
                    0.0
                };
                gelu_erf_f64(f64::from(x_h[i]) + b)
            })
            .collect()
    };
    ledger.credit(rt, "whisper_bias_gelu_erf_f32", &["whisper_bias_gelu_erf_f32"], || {
        for with_bias in [true, false] {
            let x = buf_f32(rt, &x_h);
            let b = buf_f32(rt, &bias_h);
            bias_gelu_erf_f32(rt, &x, with_bias.then_some(&b), rows, cols).expect("gelu f32");
            sync(rt);
            assert_close("whisper_bias_gelu_erf_f32", &x.read_f32(), &want(with_bias), 1e-6, 1e-5);
        }
    });
    ledger.credit(
        rt,
        "whisper_bias_gelu_erf_cast_bf16",
        &["whisper_bias_gelu_erf_cast_bf16"],
        || {
            for with_bias in [true, false] {
                let x = buf_f32(rt, &x_h);
                let b = buf_f32(rt, &bias_h);
                let out = buf_u16_sentinel(rt, n);
                bias_gelu_erf_cast_bf16(rt, &x, with_bias.then_some(&b), &out, rows, cols).expect("gelu bf16");
                sync(rt);
                let got: Vec<f32> = read_u16(&out, n).into_iter().map(bf16_bits_to_f32).collect();
                assert_close(
                    "whisper_bias_gelu_erf_cast_bf16",
                    &got,
                    &want(with_bias),
                    1e-6,
                    2.0f64.powi(-8),
                );
            }
        },
    );
    ledger.credit(
        rt,
        "whisper_bias_gelu_erf_cast_f16",
        &["whisper_bias_gelu_erf_cast_f16"],
        || {
            for with_bias in [true, false] {
                let x = buf_f32(rt, &x_h);
                let b = buf_f32(rt, &bias_h);
                let out = buf_u16_sentinel(rt, n);
                bias_gelu_erf_cast_f16(rt, &x, with_bias.then_some(&b), &out, rows, cols).expect("gelu f16");
                sync(rt);
                let got: Vec<f32> = read_u16(&out, n).into_iter().map(f16_bits_to_f32).collect();
                // Absolute floor 1e-6 covers the f16 subnormal range of the negative tail.
                assert_close(
                    "whisper_bias_gelu_erf_cast_f16",
                    &got,
                    &want(with_bias),
                    1e-6,
                    2.0f64.powi(-11),
                );
            }
        },
    );
}

/// add_pos, token+position embedding (an out-of-range id writes quiet NaN) and
/// residual add, each against the f64 sum with atol 1e-6.
fn elementwise(rt: &Arc<GpuRuntime>, ledger: &mut Ledger) {
    let (rows, dim, vocab, max_pos, pos_offset) = (7u32, 64u32, 32u32, 20u32, 5u32);
    let d = dim as usize;
    let x_h = random_f32((rows * dim) as usize, 0x7001);
    let y_h = random_f32((rows * dim) as usize, 0x7002);
    let bias_h = random_f32(d, 0x7003);
    let tok_h = random_f32((vocab * dim) as usize, 0x7004);
    let pos_h = random_f32((max_pos * dim) as usize, 0x7005);
    let pos = |r: usize, c: usize| f64::from(pos_h[(pos_offset as usize + r) * d + c]);

    ledger.credit(rt, "whisper_add_pos_f32", &["whisper_add_pos_f32"], || {
        let x = buf_f32(rt, &x_h);
        let p = buf_f32(rt, &pos_h);
        add_pos_f32(rt, &x, &p, rows, dim, pos_offset, max_pos).expect("add_pos");
        sync(rt);
        let want: Vec<f64> = (0..(rows * dim) as usize)
            .map(|i| f64::from(x_h[i]) + pos(i / d, i % d))
            .collect();
        assert_close("whisper_add_pos_f32", &x.read_f32(), &want, 1e-6, 0.0);
    });

    ledger.credit(
        rt,
        "whisper_embed_token_pos_f32",
        &["whisper_embed_token_pos_f32"],
        || {
            let ids_h = [0u32, 31, vocab, 12, u32::MAX, 5, 19];
            let ids = buf_u32(rt, &ids_h);
            let tok = buf_f32(rt, &tok_h);
            let p = buf_f32(rt, &pos_h);
            let out = buf_f32_sentinel(rt, (rows * dim) as usize);
            embed_token_pos_f32(rt, &ids, &tok, &p, &out, rows, dim, vocab, pos_offset, max_pos).expect("embed");
            sync(rt);
            let got = out.read_f32();
            for r in 0..rows as usize {
                for c in 0..d {
                    let i = r * d + c;
                    if ids_h[r] >= vocab {
                        assert_eq!(got[i].to_bits(), 0x7fc0_0000, "OOB id at [{r},{c}] must be quiet NaN");
                    } else {
                        let want = f64::from(tok_h[ids_h[r] as usize * d + c]) + pos(r, c);
                        assert!((f64::from(got[i]) - want).abs() <= 1e-6, "embed [{r},{c}]");
                    }
                }
            }
        },
    );

    ledger.credit(rt, "whisper_residual_add_f32", &["whisper_residual_add_f32"], || {
        let y = buf_f32(rt, &y_h);
        let b = buf_f32(rt, &bias_h);
        for with_bias in [true, false] {
            let x = buf_f32(rt, &x_h);
            residual_add_f32(rt, &x, &y, with_bias.then_some(&b), rows, dim).expect("residual");
            sync(rt);
            let want: Vec<f64> = (0..(rows * dim) as usize)
                .map(|i| f64::from(x_h[i]) + f64::from(y_h[i]) + if with_bias { f64::from(bias_h[i % d]) } else { 0.0 })
                .collect();
            assert_close("whisper_residual_add_f32", &x.read_f32(), &want, 1e-6, 0.0);
        }
    });
}

/// LayerNorm cast variants against the f64 two-pass reference. The inputs
/// include a large-mean row and a constant row (output must be the bias). Bound:
/// bf16 atol 2e-2, f16 atol 3e-3 (output rounding of values up to ~|4|).
fn layer_norm(rt: &Arc<GpuRuntime>, ledger: &mut Ledger) {
    let (rows, dim, eps) = (4u32, 384u32, 1e-5f32);
    let d = dim as usize;
    let n = (rows * dim) as usize;
    let mut x_h = random_f32(n, 0x8001);
    for v in &mut x_h[0..d] {
        *v += 10_000.0;
    }
    x_h[d..2 * d].fill(42.5);
    let w_h = random_f32(d, 0x8002);
    let b_h = random_f32(d, 0x8003);
    let mut want = vec![0.0f64; n];
    for r in 0..rows as usize {
        let row = &x_h[r * d..(r + 1) * d];
        let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / d as f64;
        let var = row.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / d as f64;
        let inv = 1.0 / (var + f64::from(eps)).sqrt();
        for c in 0..d {
            want[r * d + c] = (f64::from(row[c]) - mean) * inv * f64::from(w_h[c]) + f64::from(b_h[c]);
        }
    }
    let x = buf_f32(rt, &x_h);
    let w = buf_f32(rt, &w_h);
    let b = buf_f32(rt, &b_h);
    ledger.credit(
        rt,
        "whisper_layer_norm_cast_bf16",
        &["whisper_layer_norm_cast_bf16"],
        || {
            let out = buf_u16_sentinel(rt, n);
            layer_norm_cast_bf16(rt, &x, &w, &b, &out, rows, dim, eps).expect("ln bf16");
            sync(rt);
            let got: Vec<f32> = read_u16(&out, n).into_iter().map(bf16_bits_to_f32).collect();
            assert_close("whisper_layer_norm_cast_bf16", &got, &want, 2e-2, 0.0);
        },
    );
    ledger.credit(
        rt,
        "whisper_layer_norm_cast_f16",
        &["whisper_layer_norm_cast_f16"],
        || {
            let out = buf_u16_sentinel(rt, n);
            layer_norm_cast_f16(rt, &x, &w, &b, &out, rows, dim, eps).expect("ln f16");
            sync(rt);
            let got: Vec<f32> = read_u16(&out, n).into_iter().map(f16_bits_to_f32).collect();
            assert_close("whisper_layer_norm_cast_f16", &got, &want, 3e-3, 0.0);
        },
    );
}

/// f64 softmax cross-attention over [t_q, heads, 64] queries and [t_enc, heads, 64]
/// keys and values; also the post-softmax weights of every captured head slot.
#[allow(clippy::too_many_arguments)]
fn cross_attn_ref(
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
        for (h, &slot) in slots.iter().enumerate() {
            let q_off = (tq * heads + h) * d;
            let scores: Vec<f64> = (0..t_enc)
                .map(|tk| {
                    let k_off = (tk * heads + h) * d;
                    (0..d).map(|i| q[q_off + i] * k[k_off + i]).sum::<f64>() * scale
                })
                .collect();
            let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|s| (s - max_s).exp()).collect();
            let sum: f64 = exps.iter().sum();
            for (tk, &e) in exps.iter().enumerate() {
                let p = e / sum;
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

/// Cross-attention, f32 / bf16 / f16 operands, against the f64 reference over
/// the operands as the GPU reads them (atol 1e-5, rtol 1e-4 on O and on the
/// captured weights). Shapes cover decode, a multi-query prefill, and
/// t_enc > 2048 (the streaming path).
fn cross_attn(rt: &Arc<GpuRuntime>, ledger: &mut Ledger) {
    let cases = [
        CrossAttnCase {
            name: "whisper_cross_attn_h64_f32",
            launch: cross_attn_h64_f32,
            to_dev: buf_f32,
            visible: |v| v,
        },
        CrossAttnCase {
            name: "whisper_cross_attn_h64_bf16",
            launch: cross_attn_h64_bf16,
            to_dev: |rt, v| buf_u16(rt, &f32_slice_to_bf16(v)),
            visible: |v| bf16_bits_to_f32(f32_to_bf16_bits(v)),
        },
        CrossAttnCase {
            name: "whisper_cross_attn_h64_f16",
            launch: cross_attn_h64_f16,
            to_dev: |rt, v| buf_u16(rt, &f32_slice_to_f16(v)),
            visible: |v| f16_bits_to_f32(f32_to_f16_bits(v)),
        },
    ];
    let scale = 1.0f32 / (WHISPER_HEAD_DIM as f32).sqrt();
    let d = WHISPER_HEAD_DIM as usize;
    for CrossAttnCase {
        name,
        launch,
        to_dev,
        visible,
    } in cases
    {
        ledger.credit(rt, name, &[name], || {
            for &(t_q, t_enc, heads) in &[(1u32, 137u32, 6u32), (3, 65, 6), (2, 2055, 2)] {
                let seed = u64::from(t_enc);
                let q_h = random_f32(t_q as usize * heads as usize * d, 0x9001 ^ seed);
                let k_h = random_f32(t_enc as usize * heads as usize * d, 0x9002 ^ seed);
                let v_h = random_f32(t_enc as usize * heads as usize * d, 0x9003 ^ seed);
                let mut slots = vec![WHISPER_ALIGN_SKIP_HEAD; heads as usize];
                slots[0] = 0;
                let n_align = if heads > 2 {
                    slots[heads as usize - 1] = 1;
                    2u32
                } else {
                    1
                };
                let slots_buf = buf_u32(rt, &slots);
                let o = buf_f32_sentinel(rt, q_h.len());
                let align = buf_f32_sentinel(rt, (n_align * t_q * t_enc) as usize);
                launch(
                    rt,
                    &to_dev(rt, &q_h),
                    &to_dev(rt, &k_h),
                    &to_dev(rt, &v_h),
                    &o,
                    t_q,
                    t_enc,
                    heads,
                    scale,
                    Some(CrossAttnAlign {
                        head_slots: &slots_buf,
                        out: &align,
                        n_align,
                    }),
                )
                .expect(name);
                sync(rt);
                let dev = |h: &[f32]| widen(&h.iter().map(|&x| visible(x)).collect::<Vec<_>>());
                let (want_o, want_a) = cross_attn_ref(
                    &dev(&q_h),
                    &dev(&k_h),
                    &dev(&v_h),
                    t_q as usize,
                    t_enc as usize,
                    heads as usize,
                    f64::from(scale),
                    &slots,
                    n_align as usize,
                );
                let tag = format!("{name} ({t_q},{t_enc},{heads})");
                assert_close(&format!("{tag} O"), &o.read_f32(), &want_o, 1e-5, 1e-4);
                assert_close(&format!("{tag} align"), &align.read_f32(), &want_a, 1e-5, 1e-4);
            }
        });
    }
}

/// STFT power (400-point Hann-windowed DFT, 201 bins) and the three-kernel mel
/// projection, log10, global-max clamp and normalise, against an f64 DFT.
/// Bounds: power atol 5e-4 rtol 5e-5, mel atol 5e-4 rtol 5e-4. The PCM has a
/// silent tail so the max-minus-8 clamp is exercised.
fn log_mel(rt: &Arc<GpuRuntime>, ledger: &mut Ledger) {
    let (n_mels, n_frames, hop) = (16u32, 300u32, 160u32);
    let n_fft = WHISPER_N_FFT as usize;
    let bins = WHISPER_N_FREQ_BINS as usize;
    let padded_len = (n_frames - 1) * hop + WHISPER_N_FFT;
    let tau = 2.0 * std::f64::consts::PI;
    let mut pcm_h = vec![0.0f32; padded_len as usize];
    for (i, s) in pcm_h.iter_mut().enumerate().take(padded_len as usize * 3 / 4) {
        let t = i as f64 / 16_000.0;
        *s = (0.5 * (tau * 440.0 * t).sin() + 0.25 * (tau * 1760.0 * t).cos() + 0.1 * (tau * 3200.0 * t).sin()) as f32;
    }
    let window_h: Vec<f32> = (0..n_fft)
        .map(|n| (0.5 * (1.0 - (tau * n as f64 / n_fft as f64).cos())) as f32)
        .collect();
    let mut filters_h = vec![0.0f32; n_mels as usize * bins];
    for m in 0..n_mels as usize {
        let center = (m * (bins - 1)) / n_mels as usize;
        filters_h[m * bins + center] = 0.5;
        filters_h[m * bins + center + 1] = 0.25;
        if center > 0 {
            filters_h[m * bins + center - 1] = 0.25;
        }
    }
    // cos/sin of 2 pi j / n_fft; the DFT phase k*n reduces mod n_fft.
    let cos_t: Vec<f64> = (0..n_fft).map(|j| (tau * j as f64 / n_fft as f64).cos()).collect();
    let sin_t: Vec<f64> = (0..n_fft).map(|j| (tau * j as f64 / n_fft as f64).sin()).collect();
    let mut ref_power = vec![0.0f64; n_frames as usize * bins];
    for t in 0..n_frames as usize {
        let windowed: Vec<f64> = (0..n_fft)
            .map(|n| f64::from(pcm_h[t * hop as usize + n]) * f64::from(window_h[n]))
            .collect();
        for k in 0..bins {
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for (n, &xn) in windowed.iter().enumerate() {
                let j = (k * n) % n_fft;
                re += xn * cos_t[j];
                im -= xn * sin_t[j];
            }
            ref_power[t * bins + k] = re * re + im * im;
        }
    }

    let pcm = buf_f32(rt, &pcm_h);
    let window = buf_f32(rt, &window_h);
    let power = buf_f32_sentinel(rt, n_frames as usize * bins);
    ledger.credit(rt, "whisper_stft_power_f32", &["whisper_stft_power_f32"], || {
        stft_power_f32(rt, &pcm, &window, &power, padded_len, n_frames, hop).expect("stft");
        sync(rt);
        assert_close("whisper_stft_power_f32", &power.read_f32(), &ref_power, 5e-4, 5e-5);
    });

    // The mel stage reads the GPU power, so its reference uses the same power
    // the kernel read rather than compounding the STFT error into the mel bound.
    let gpu_power = widen(&power.read_f32());
    let mut ref_mel = vec![0.0f64; n_mels as usize * n_frames as usize];
    let mut gmax = f64::NEG_INFINITY;
    for m in 0..n_mels as usize {
        for t in 0..n_frames as usize {
            let acc: f64 = (0..bins)
                .map(|k| f64::from(filters_h[m * bins + k]) * gpu_power[t * bins + k])
                .sum();
            let lv = acc.max(1e-10).log10();
            gmax = gmax.max(lv);
            ref_mel[m * n_frames as usize + t] = lv;
        }
    }
    for v in &mut ref_mel {
        *v = (v.max(gmax - 8.0) + 4.0) / 4.0;
    }
    let filters = buf_f32(rt, &filters_h);
    let mel = buf_f32_sentinel(rt, n_mels as usize * n_frames as usize);
    let names = [
        "whisper_mel_proj_log10_f32",
        "whisper_mel_global_max_f32",
        "whisper_mel_clamp_norm_f32",
    ];
    ledger.credit(rt, "whisper mel_log_norm", &names, || {
        mel_log_norm_f32(rt, &power, &filters, &mel, n_frames, n_mels).expect("mel");
        sync(rt);
        assert_close("whisper mel_log_norm", &mel.read_f32(), &ref_mel, 5e-4, 5e-4);
    });
}

/// The current documented spec of the alignment post-process, not upstream
/// Whisper: z-score each (head, token) row over frames (population variance,
/// zero when variance <= 1e-12), take an edge-clamped median of odd width over
/// frames, then average over heads.
fn align_ref(w: &[f32], n_align: usize, n_tok: usize, n_frames: usize, width: usize) -> Vec<f64> {
    let half = width / 2;
    let mut out = vec![0.0f64; n_tok * n_frames];
    for h in 0..n_align {
        for t in 0..n_tok {
            let row = &w[(h * n_tok + t) * n_frames..(h * n_tok + t + 1) * n_frames];
            let mean = row.iter().map(|&x| f64::from(x)).sum::<f64>() / n_frames as f64;
            let var = row.iter().map(|&x| (f64::from(x) - mean).powi(2)).sum::<f64>() / n_frames as f64;
            let inv_std = if var > 1e-12 { 1.0 / var.sqrt() } else { 0.0 };
            let z: Vec<f64> = row.iter().map(|&x| (f64::from(x) - mean) * inv_std).collect();
            for f in 0..n_frames {
                let mut win: Vec<f64> = (0..width)
                    .map(|k| z[(f as isize + k as isize - half as isize).clamp(0, n_frames as isize - 1) as usize])
                    .collect();
                win.sort_by(f64::total_cmp);
                out[t * n_frames + f] += win[half];
            }
        }
    }
    for v in &mut out {
        *v /= n_align as f64;
    }
    out
}

/// Alignment post-process against [align_ref], atol 1e-4 rtol 1e-4. Covers one
/// frame, a constant row (the zero-variance guard), odd widths 1, 7, 11,
/// and n_frames > 2048 (the streaming path).
fn align(rt: &Arc<GpuRuntime>, ledger: &mut Ledger) {
    let name = "whisper_align_zscore_median_mean_f32";
    ledger.credit(rt, name, &[name], || {
        for &(n_align, n_tok, n_frames, width) in &[
            (2u32, 3u32, 1u32, 7u32),
            (6, 11, 73, 7),
            (4, 5, 128, 1),
            (3, 4, 95, 11),
            (2, 2, 2060, 7),
        ] {
            let mut w_h = random_f32(
                (n_align * n_tok * n_frames) as usize,
                0xa119 ^ u64::from(n_frames) ^ u64::from(width),
            );
            w_h[0..n_frames as usize].fill(0.25);
            let w = buf_f32(rt, &w_h);
            let out = buf_f32_sentinel(rt, (n_tok * n_frames) as usize);
            align_zscore_median_mean_f32(rt, &w, &out, n_align, n_tok, n_frames, width).expect(name);
            sync(rt);
            let want = align_ref(
                &w_h,
                n_align as usize,
                n_tok as usize,
                n_frames as usize,
                width as usize,
            );
            assert_close(
                &format!("{name} ({n_align},{n_tok},{n_frames},w={width})"),
                &out.read_f32(),
                &want,
                1e-4,
                1e-4,
            );
        }
    });
}

pub fn run(rt: &Arc<GpuRuntime>, ledger: &mut Ledger) {
    conv1d(rt, ledger);
    gelu(rt, ledger);
    elementwise(rt, ledger);
    layer_norm(rt, ledger);
    cross_attn(rt, ledger);
    log_mel(rt, ledger);
    align(rt, ledger);
}
