//! Safe-math fixed-order `Numerics::Exact` entry points (`kernels/exact_ops.metal`)
//! against independent CPU references.

use std::sync::Arc;

use crate::common::{buf, buf_u32};
use tessl::exact_ops::{self, ExactCeParams, ExactSdpaParams};
use tessl::GpuRuntime;

use super::Ledger;

fn ok(what: &str, r: Result<(), String>) {
    r.unwrap_or_else(|e| panic!("{what}: {e}"));
}

fn bits_eq(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{what}[{i}]: got {g} ({:#010x}) want {w} ({:#010x})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

fn close_peak(what: &str, got: &[f32], want: &[f64], rel: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let peak = want.iter().fold(0.0f64, |m, x| m.max(x.abs())).max(1e-30);
    let mut worst = (0.0f64, 0usize);
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite(), "{what}[{i}]: non-finite {g}");
        let e = (f64::from(g) - w).abs();
        if e > worst.0 {
            worst = (e, i);
        }
    }
    assert!(
        worst.0 <= rel * peak,
        "{what}: max err {:.3e} at {} (got {} want {}), {:.3e} of peak {:.3e} (bound {rel:.1e})",
        worst.0,
        worst.1,
        got[worst.1],
        want[worst.1],
        worst.0 / peak,
        peak
    );
}

fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

pub fn run(rt: &Arc<GpuRuntime>, ledger: &mut Ledger) {
    // --- RMSNorm fwd / bwd_dx / bwd_dw ---
    {
        let rows = 3usize;
        let dim = 5usize;
        let eps = 1e-5f32;
        let x: Vec<f32> = (0..rows * dim)
            .map(|i| ((i as f32) * 0.37 - 1.5).sin() * 1.25)
            .collect();
        let w: Vec<f32> = (0..dim).map(|c| 0.75 + 0.1 * c as f32).collect();
        let gy: Vec<f32> = (0..rows * dim).map(|i| ((i as f32) * 0.23 + 0.4).cos() * 0.8).collect();

        let bx = buf(rt, &x);
        let bw = buf(rt, &w);
        let bgy = buf(rt, &gy);
        let by = buf(rt, &vec![0.0f32; rows * dim]);
        let bgx = buf(rt, &vec![0.0f32; rows * dim]);
        let brstd = buf(rt, &vec![0.0f32; rows]);
        let bgw = buf(rt, &vec![0.0f32; dim]);
        let bstatus = buf_u32(rt, &[0u32]);

        ledger.credit(rt, "exact_rms_norm_fwd_f32", &["exact_rms_norm_fwd_f32"], || {
            ok(
                "exact_rms_norm_fwd_f32",
                exact_ops::rms_norm_fwd_f32(rt, &bx, 0, &bw, 0, &by, 0, rows as u32, dim as u32, eps, &bstatus, 0),
            );
        });
        let mut want_y = vec![0.0f64; rows * dim];
        let mut want_rstd = vec![0.0f64; rows];
        for r in 0..rows {
            let mut sum_sq = 0.0f64;
            for c in 0..dim {
                let v = f64::from(x[r * dim + c]);
                sum_sq += v * v;
            }
            let rstd = 1.0 / (sum_sq / dim as f64 + f64::from(eps)).sqrt();
            want_rstd[r] = rstd;
            for c in 0..dim {
                want_y[r * dim + c] = f64::from(x[r * dim + c]) * rstd * f64::from(w[c]);
            }
        }
        close_peak(
            "exact_rms_norm_fwd_f32",
            &by.contents_f32()[..rows * dim],
            &want_y,
            1e-5,
        );

        ledger.credit(rt, "exact_rms_norm_bwd_dx_f32", &["exact_rms_norm_bwd_dx_f32"], || {
            ok(
                "exact_rms_norm_bwd_dx_f32",
                exact_ops::rms_norm_bwd_dx_f32(
                    rt,
                    &bx,
                    0,
                    &bw,
                    0,
                    &bgy,
                    0,
                    &bgx,
                    0,
                    &brstd,
                    rows as u32,
                    dim as u32,
                    eps,
                    &bstatus,
                    0,
                ),
            );
        });
        let mut want_gx = vec![0.0f64; rows * dim];
        for r in 0..rows {
            let rstd = want_rstd[r];
            let mut dot = 0.0f64;
            for c in 0..dim {
                let dxhat = f64::from(gy[r * dim + c]) * f64::from(w[c]);
                let xhat = f64::from(x[r * dim + c]) * rstd;
                dot += dxhat * xhat;
            }
            let mean = dot / dim as f64;
            for c in 0..dim {
                let dxhat = f64::from(gy[r * dim + c]) * f64::from(w[c]);
                let xhat = f64::from(x[r * dim + c]) * rstd;
                want_gx[r * dim + c] = (dxhat - xhat * mean) * rstd;
            }
        }
        close_peak(
            "exact_rms_norm_bwd_dx_f32 rstd",
            &brstd.contents_f32()[..rows],
            &want_rstd,
            1e-5,
        );
        close_peak(
            "exact_rms_norm_bwd_dx_f32 gx",
            &bgx.contents_f32()[..rows * dim],
            &want_gx,
            1e-5,
        );

        ledger.credit(rt, "exact_rms_norm_bwd_dw_f32", &["exact_rms_norm_bwd_dw_f32"], || {
            ok(
                "exact_rms_norm_bwd_dw_f32",
                exact_ops::rms_norm_bwd_dw_f32(
                    rt,
                    &bx,
                    0,
                    &brstd,
                    &bgy,
                    0,
                    &bgw,
                    0,
                    rows as u32,
                    dim as u32,
                    &bstatus,
                    0,
                ),
            );
        });
        let mut want_gw = vec![0.0f64; dim];
        for c in 0..dim {
            let mut acc = 0.0f64;
            for r in 0..rows {
                acc += f64::from(gy[r * dim + c]) * (f64::from(x[r * dim + c]) * want_rstd[r]);
            }
            want_gw[c] = acc;
        }
        close_peak("exact_rms_norm_bwd_dw_f32", &bgw.contents_f32()[..dim], &want_gw, 1e-5);
    }

    // --- Softmax fwd / bwd ---
    {
        let rows = 3usize;
        let dim = 6usize;
        let x: Vec<f32> = (0..rows * dim).map(|i| -2.0 + 0.31 * i as f32).collect();
        let gy: Vec<f32> = (0..rows * dim).map(|i| ((i as f32) * 0.41).sin()).collect();
        let bx = buf(rt, &x);
        let by = buf(rt, &vec![0.0f32; rows * dim]);
        let bgy = buf(rt, &gy);
        let bgx = buf(rt, &vec![0.0f32; rows * dim]);
        let bstatus = buf_u32(rt, &[0u32]);

        ledger.credit(rt, "exact_softmax_fwd_f32", &["exact_softmax_fwd_f32"], || {
            ok(
                "exact_softmax_fwd_f32",
                exact_ops::softmax_fwd_f32(rt, &bx, 0, &by, 0, rows as u32, dim as u32, &bstatus, 0),
            );
        });
        let mut want_y = vec![0.0f64; rows * dim];
        for r in 0..rows {
            let mx = x[r * dim..(r + 1) * dim]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let sum: f64 = (0..dim).map(|c| f64::from(x[r * dim + c] - mx).exp()).sum();
            for c in 0..dim {
                want_y[r * dim + c] = f64::from(x[r * dim + c] - mx).exp() / sum;
            }
        }
        let got_y = by.contents_f32()[..rows * dim].to_vec();
        close_peak("exact_softmax_fwd_f32", &got_y, &want_y, 1e-5);

        ledger.credit(rt, "exact_softmax_bwd_f32", &["exact_softmax_bwd_f32"], || {
            ok(
                "exact_softmax_bwd_f32",
                exact_ops::softmax_bwd_f32(rt, &by, 0, &bgy, 0, &bgx, 0, rows as u32, dim as u32, &bstatus, 0),
            );
        });
        // Softmax backward uses pure IEEE-754 f64 arithmetic: bit-identical to Rust f64.
        let mut want_gx = vec![0.0f32; rows * dim];
        for r in 0..rows {
            let mut dot = 0.0f64;
            for c in 0..dim {
                dot += f64::from(got_y[r * dim + c]) * f64::from(gy[r * dim + c]);
            }
            for c in 0..dim {
                let yv = f64::from(got_y[r * dim + c]);
                let gv = f64::from(gy[r * dim + c]);
                want_gx[r * dim + c] = (yv * (gv - dot)) as f32;
            }
        }
        bits_eq("exact_softmax_bwd_f32", &bgx.contents_f32()[..rows * dim], &want_gx);
    }

    // --- Causal SDPA fwd (GQA: heads=2, kv_heads=1, time=4, dim=4) ---
    {
        let params = ExactSdpaParams {
            total_heads: 2,
            time: 4,
            dim: 4,
            scale: 0.5,
            kv_heads: 1,
            heads: 2,
            window: 0,
        };
        let q_len = (params.total_heads * params.time * params.dim) as usize;
        let kv_len = (params.kv_heads * params.time * params.dim) as usize;
        let lse_len = (params.total_heads * params.time) as usize;
        let q: Vec<f32> = (0..q_len).map(|i| ((i as f32) * 0.29 - 0.5).sin()).collect();
        let k: Vec<f32> = (0..kv_len).map(|i| ((i as f32) * 0.37 + 0.2).cos()).collect();
        let v: Vec<f32> = (0..kv_len).map(|i| ((i as f32) * 0.19 - 0.3).sin()).collect();

        let bq = buf(rt, &q);
        let bk = buf(rt, &k);
        let bv = buf(rt, &v);
        let bout = buf(rt, &vec![0.0f32; q_len]);
        let blse = buf(rt, &vec![0.0f32; lse_len]);
        let bstatus = buf_u32(rt, &[0u32]);

        ledger.credit(rt, "exact_causal_sdpa_fwd_f32", &["exact_causal_sdpa_fwd_f32"], || {
            ok(
                "exact_causal_sdpa_fwd_f32",
                exact_ops::causal_sdpa_fwd_f32(rt, &bq, 0, &bk, 0, &bv, 0, &bout, 0, &blse, 0, params, &bstatus, 0),
            );
        });
        let mut want_out = vec![0.0f64; q_len];
        let mut want_lse = vec![0.0f64; lse_len];
        let t_len = params.time as usize;
        let d_len = params.dim as usize;
        for h in 0..params.total_heads as usize {
            for t in 0..t_len {
                let q_off = (h * t_len + t) * d_len;
                let mut scores = Vec::with_capacity(t + 1);
                for j in 0..=t {
                    let k_off = j * d_len;
                    let mut dot = 0.0f64;
                    for d in 0..d_len {
                        dot += f64::from(q[q_off + d]) * f64::from(k[k_off + d]);
                    }
                    scores.push(dot * f64::from(params.scale));
                }
                let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sum: f64 = scores.iter().map(|&s| (s - mx).exp()).sum();
                want_lse[h * t_len + t] = mx + sum.ln();
                for d in 0..d_len {
                    let mut acc = 0.0f64;
                    for j in 0..=t {
                        let prob = (scores[j] - mx).exp() / sum;
                        acc += prob * f64::from(v[j * d_len + d]);
                    }
                    want_out[q_off + d] = acc;
                }
            }
        }
        close_peak(
            "exact_causal_sdpa_fwd_f32 out",
            &bout.contents_f32()[..q_len],
            &want_out,
            1e-5,
        );
        close_peak(
            "exact_causal_sdpa_fwd_f32 lse",
            &blse.contents_f32()[..lse_len],
            &want_lse,
            1e-5,
        );
    }

    // --- Cross-Entropy fwd_rows / fwd_mean / bwd ---
    {
        let rows = 3usize;
        let vocab = 5usize;
        let logits: Vec<f32> = (0..rows * vocab).map(|i| -1.5 + 0.35 * i as f32).collect();
        let targets: Vec<u32> = vec![2, 99, 4]; // row 1 ignored
        let params = ExactCeParams {
            rows: rows as u32,
            vocab: vocab as u32,
            has_ignore: 1,
            ignore_index: 99,
            denom: 2.0,
        };
        let blogits = buf(rt, &logits);
        let btargets = buf_u32(rt, &targets);
        let brow_loss = buf(rt, &vec![0.0f32; rows]);
        let bmean = buf(rt, &[0.0f32; 1]);
        let bgrad = buf(rt, &vec![0.0f32; rows * vocab]);
        let bstatus = buf_u32(rt, &[0u32]);

        ledger.credit(rt, "exact_ce_fwd_rows_f32", &["exact_ce_fwd_rows_f32"], || {
            ok(
                "exact_ce_fwd_rows_f32",
                exact_ops::ce_fwd_rows_f32(rt, &blogits, 0, &btargets, 0, &brow_loss, params, &bstatus, 0),
            );
        });
        let mut want_rows = vec![0.0f64; rows];
        let mut want_grad = vec![0.0f64; rows * vocab];
        for r in 0..rows {
            if targets[r] == params.ignore_index {
                want_rows[r] = 0.0;
                continue;
            }
            let tgt = targets[r] as usize;
            let row = &logits[r * vocab..(r + 1) * vocab];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f64 = row.iter().map(|&v| f64::from(v - mx).exp()).sum();
            want_rows[r] = (f64::from(mx) + sum.ln()) - f64::from(row[tgt]);
            for c in 0..vocab {
                let prob = f64::from(row[c] - mx).exp() / sum;
                let g = prob - if c == tgt { 1.0 } else { 0.0 };
                want_grad[r * vocab + c] = g / f64::from(params.denom);
            }
        }
        close_peak(
            "exact_ce_fwd_rows_f32",
            &brow_loss.contents_f32()[..rows],
            &want_rows,
            1e-5,
        );

        ledger.credit(rt, "exact_ce_fwd_mean_f32", &["exact_ce_fwd_mean_f32"], || {
            ok(
                "exact_ce_fwd_mean_f32",
                exact_ops::ce_fwd_mean_f32(rt, &brow_loss, &bmean, 0, rows as u32, params.denom, &bstatus, 0),
            );
        });
        let want_mean = [want_rows.iter().sum::<f64>() / f64::from(params.denom)];
        close_peak("exact_ce_fwd_mean_f32", &bmean.contents_f32()[..1], &want_mean, 1e-5);

        ledger.credit(rt, "exact_ce_bwd_f32", &["exact_ce_bwd_f32"], || {
            ok(
                "exact_ce_bwd_f32",
                exact_ops::ce_bwd_f32(rt, &blogits, 0, &btargets, 0, &bgrad, 0, params, &bstatus, 0),
            );
        });
        close_peak(
            "exact_ce_bwd_f32",
            &bgrad.contents_f32()[..rows * vocab],
            &want_grad,
            1e-5,
        );
    }

    // --- Elementwise unary / binary / scale (9 kernels) ---
    {
        let n = 8usize;
        let a: Vec<f32> = vec![-2.5, -1.0, -0.25, 0.0, 0.25, 1.0, 2.5, 4.0];
        let b: Vec<f32> = vec![0.5, -1.5, 2.0, 0.25, -0.75, 1.25, -0.5, 3.0];
        let ba = buf(rt, &a);
        let bb = buf(rt, &b);
        let by = buf(rt, &vec![0.0f32; n]);
        let bstatus = buf_u32(rt, &[0u32]);

        ledger.credit(rt, "exact_silu_fwd_f32", &["exact_silu_fwd_f32"], || {
            ok(
                "exact_silu_fwd_f32",
                exact_ops::unary_f32(rt, "exact_silu_fwd_f32", &ba, 0, &by, 0, n as u32, &bstatus, 0),
            );
        });
        let want_silu: Vec<f64> = a.iter().map(|&v| f64::from(v) * sigmoid_f64(f64::from(v))).collect();
        close_peak("exact_silu_fwd_f32", &by.contents_f32()[..n], &want_silu, 1e-5);

        ledger.credit(rt, "exact_silu_bwd_f32", &["exact_silu_bwd_f32"], || {
            ok(
                "exact_silu_bwd_f32",
                exact_ops::binary_f32(rt, "exact_silu_bwd_f32", &ba, 0, &bb, 0, &by, 0, n as u32, &bstatus, 0),
            );
        });
        let want_silu_bwd: Vec<f64> = a
            .iter()
            .zip(&b)
            .map(|(&v, &g)| {
                let s = sigmoid_f64(f64::from(v));
                f64::from(g) * s * (1.0 + f64::from(v) * (1.0 - s))
            })
            .collect();
        close_peak("exact_silu_bwd_f32", &by.contents_f32()[..n], &want_silu_bwd, 1e-5);

        ledger.credit(rt, "exact_sigmoid_fwd_f32", &["exact_sigmoid_fwd_f32"], || {
            ok(
                "exact_sigmoid_fwd_f32",
                exact_ops::unary_f32(rt, "exact_sigmoid_fwd_f32", &ba, 0, &by, 0, n as u32, &bstatus, 0),
            );
        });
        let want_sig: Vec<f64> = a.iter().map(|&v| sigmoid_f64(f64::from(v))).collect();
        close_peak("exact_sigmoid_fwd_f32", &by.contents_f32()[..n], &want_sig, 1e-5);

        ledger.credit(rt, "exact_sigmoid_bwd_f32", &["exact_sigmoid_bwd_f32"], || {
            ok(
                "exact_sigmoid_bwd_f32",
                exact_ops::binary_f32(
                    rt,
                    "exact_sigmoid_bwd_f32",
                    &ba,
                    0,
                    &bb,
                    0,
                    &by,
                    0,
                    n as u32,
                    &bstatus,
                    0,
                ),
            );
        });
        let want_sig_bwd: Vec<f64> = a
            .iter()
            .zip(&b)
            .map(|(&v, &g)| f64::from(g) * sigmoid_f64(f64::from(v)) * sigmoid_f64(-f64::from(v)))
            .collect();
        close_peak("exact_sigmoid_bwd_f32", &by.contents_f32()[..n], &want_sig_bwd, 1e-5);

        ledger.credit(rt, "exact_mul_fwd_f32", &["exact_mul_fwd_f32"], || {
            ok(
                "exact_mul_fwd_f32",
                exact_ops::binary_f32(rt, "exact_mul_fwd_f32", &ba, 0, &bb, 0, &by, 0, n as u32, &bstatus, 0),
            );
        });
        let want_mul: Vec<f32> = a.iter().zip(&b).map(|(&x, &y)| x * y).collect();
        bits_eq("exact_mul_fwd_f32", &by.contents_f32()[..n], &want_mul);

        ledger.credit(
            rt,
            "exact_residual_add_fwd_f32",
            &["exact_residual_add_fwd_f32"],
            || {
                ok(
                    "exact_residual_add_fwd_f32",
                    exact_ops::binary_f32(
                        rt,
                        "exact_residual_add_fwd_f32",
                        &ba,
                        0,
                        &bb,
                        0,
                        &by,
                        0,
                        n as u32,
                        &bstatus,
                        0,
                    ),
                );
            },
        );
        let want_add: Vec<f32> = a.iter().zip(&b).map(|(&x, &y)| x + y).collect();
        bits_eq("exact_residual_add_fwd_f32", &by.contents_f32()[..n], &want_add);

        ledger.credit(rt, "exact_relu_fwd_f32", &["exact_relu_fwd_f32"], || {
            ok(
                "exact_relu_fwd_f32",
                exact_ops::unary_f32(rt, "exact_relu_fwd_f32", &ba, 0, &by, 0, n as u32, &bstatus, 0),
            );
        });
        let want_relu: Vec<f32> = a.iter().map(|&v| if v > 0.0 { v } else { 0.0 }).collect();
        bits_eq("exact_relu_fwd_f32", &by.contents_f32()[..n], &want_relu);

        ledger.credit(rt, "exact_relu_bwd_f32", &["exact_relu_bwd_f32"], || {
            ok(
                "exact_relu_bwd_f32",
                exact_ops::binary_f32(rt, "exact_relu_bwd_f32", &ba, 0, &bb, 0, &by, 0, n as u32, &bstatus, 0),
            );
        });
        let want_relu_bwd: Vec<f32> = a.iter().zip(&b).map(|(&x, &g)| if x > 0.0 { g } else { 0.0 }).collect();
        bits_eq("exact_relu_bwd_f32", &by.contents_f32()[..n], &want_relu_bwd);

        let scale = -1.75f32;
        ledger.credit(rt, "exact_scale_fwd_f32", &["exact_scale_fwd_f32"], || {
            ok(
                "exact_scale_fwd_f32",
                exact_ops::scale_fwd_f32(rt, &ba, 0, &by, 0, n as u32, scale, &bstatus, 0),
            );
        });
        let want_scale: Vec<f32> = a.iter().map(|&v| v * scale).collect();
        bits_eq("exact_scale_fwd_f32", &by.contents_f32()[..n], &want_scale);

        // Strided unary (transposed [2, 4] -> [4, 2] sigmoid) and strided binary (add).
        let u_geom: Vec<u32> = vec![4, 2, 1, 4];
        ledger.credit(rt, "exact_strided_unary", &["exact_strided_unary"], || {
            ok(
                "exact_strided_unary",
                exact_ops::strided_unary_f32(rt, &ba, 0, &u_geom, &by, 0, n as u32, 2, 2, 0, 0.0, &bstatus, 0),
            );
        });
        let b_geom: Vec<u32> = vec![4, 2, 1, 4, 1, 4];
        ledger.credit(rt, "exact_strided_binary", &["exact_strided_binary"], || {
            ok(
                "exact_strided_binary",
                exact_ops::strided_binary_f32(rt, &ba, 0, &bb, 0, &b_geom, &by, 0, n as u32, 2, 0, 0, &bstatus, 0),
            );
        });
        assert_eq!(
            bstatus.contents_u32()[0],
            0,
            "finite elementwise exact ops must not set status"
        );
    }

    // --- AdamW check + apply (normal step including carry-stressing 0x3fffffff, plus non-finite rollback) ---
    {
        let p0 = vec![f32::from_bits(0x3fff_ffff), 1.5, -2.25, 0.75];
        let g0 = vec![0.0, 0.25, -0.5, 0.125];
        let m0 = vec![0.0, 0.1, -0.2, 0.05];
        let v0 = vec![0.0, 0.04, 0.09, 0.01];
        // [step_scale, bias2_sqrt, eps, beta1, one_minus_beta1, beta2, one_minus_beta2, decay_coeff]
        let scalars: [f64; 8] = [
            0.01,
            1.0,
            1e-8,
            0.9,
            0.1,
            0.999,
            0.001,
            f64::from_bits(0x3fef_ffff_ffff_ffff),
        ];
        let flags = 1u32 | 2u32; // decays + low

        let bp = buf(rt, &p0);
        let bg = buf(rt, &g0);
        let bm1 = buf(rt, &m0);
        let bm2 = buf(rt, &v0);
        let bflag = buf_u32(rt, &[0u32]);

        ledger.credit(
            rt,
            "exact_adamw_step_f32",
            &["exact_adamw_check_f32", "exact_adamw_apply_f32"],
            || {
                ok(
                    "exact_adamw_step_f32",
                    exact_ops::adamw_step_f32(
                        rt,
                        &bp,
                        0,
                        &bg,
                        0,
                        &bm1,
                        0,
                        &bm2,
                        0,
                        &bflag,
                        0,
                        p0.len() as u32,
                        flags,
                        scalars,
                    ),
                );
            },
        );
        assert_eq!(bflag.contents_u32()[0], 0, "finite AdamW step must not set bad_flag");
        let mut want_p = Vec::with_capacity(p0.len());
        let mut want_m = Vec::with_capacity(p0.len());
        let mut want_v = Vec::with_capacity(p0.len());
        for i in 0..p0.len() {
            let g = f64::from(g0[i]);
            let mi = f64::from(m0[i]) + scalars[4] * (g - f64::from(m0[i]));
            let vi = scalars[5] * f64::from(v0[i]) + (scalars[6] * g) * g;
            let denom = vi.sqrt() / scalars[1] + scalars[2];
            let delta = (-scalars[0] * mi) / denom;
            let q = f64::from(p0[i]) * scalars[7] + delta;
            want_p.push(q as f32);
            want_m.push(mi as f32);
            want_v.push(vi as f32);
        }
        bits_eq("exact_adamw_apply_f32 param", &bp.contents_f32()[..p0.len()], &want_p);
        bits_eq("exact_adamw_apply_f32 m1", &bm1.contents_f32()[..p0.len()], &want_m);
        bits_eq("exact_adamw_apply_f32 m2", &bm2.contents_f32()[..p0.len()], &want_v);

        // Non-finite gradient must set bad_flag and leave every lane untouched.
        let p_before = bp.contents_f32()[..p0.len()].to_vec();
        let m_before = bm1.contents_f32()[..p0.len()].to_vec();
        let v_before = bm2.contents_f32()[..p0.len()].to_vec();
        let bg_nan = buf(rt, &[0.1, f32::NAN, 0.2, 0.3]);
        let bflag2 = buf_u32(rt, &[0u32]);
        ok(
            "exact_adamw_step_f32 nonfinite",
            exact_ops::adamw_step_f32(
                rt,
                &bp,
                0,
                &bg_nan,
                0,
                &bm1,
                0,
                &bm2,
                0,
                &bflag2,
                0,
                p0.len() as u32,
                flags,
                scalars,
            ),
        );
        rt.synchronize().expect("sync after nonfinite exact_adamw_step_f32");
        assert_eq!(bflag2.contents_u32()[0], 1, "NaN gradient must set bad_flag");
        bits_eq("exact_adamw rollback param", &bp.contents_f32()[..p0.len()], &p_before);
        bits_eq("exact_adamw rollback m1", &bm1.contents_f32()[..p0.len()], &m_before);
        bits_eq("exact_adamw rollback m2", &bm2.contents_f32()[..p0.len()], &v_before);
    }
}
