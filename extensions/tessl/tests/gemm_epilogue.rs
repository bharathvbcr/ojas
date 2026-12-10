//! Fused GEMM epilogue: `C = act(alpha * A@B + beta * C_prev + bias)`.
//!
//! The gate is equivalence with the unfused sequence a caller writes today —
//! a GEMM, then a scale, then a bias add, then an activation, each its own
//! dispatch. Fusing must change *when* the arithmetic happens, not what it is.
//!
//! Bias is the part most likely to be subtly wrong. It reaches the kernel
//! through a row-stride-0 tensor view so that one `load` broadcasts a
//! per-column vector across every row of the tile. If that view is wrong the
//! result still looks like a plausible matrix, so the tests below check bias
//! against a reference that indexes it explicitly, at shapes that are not tile
//! multiples, where the edge path takes a different code branch.

#![cfg(target_os = "macos")]

mod common;

use std::sync::Arc;

use common::{close_rel, gelu_pytorch_tanh, random_f32, silu, tensor_bf16, with_gpu};
use tessl::gemm::{
    cast_f32_to_f16, gemm, gemm_epilogue, gemm_epilogue_tiled, Activation, EpiTile, Epilogue, GemmBackend,
};
use tessl::tensor::Tensor;
use tessl::GpuRuntime;

fn tensor(rt: &Arc<GpuRuntime>, shape: &[usize], data: &[f32]) -> Tensor {
    let t = rt.alloc_tensor_f32(shape).expect("alloc");
    t.buffer.write_f32(data);
    t
}

/// The scalar terms of the fused expression, grouped so the reference below
/// takes seven arguments rather than eight.
#[derive(Clone, Copy)]
struct RefEpi {
    alpha: f32,
    beta: f32,
    act: Activation,
}

/// CPU reference for the whole fused expression.
fn reference(
    a: &[f32],
    b: &[f32],
    c_prev: &[f32],
    bias: Option<&[f32]>,
    (m, n, k): (usize, usize, usize),
    e: RefEpi,
) -> Vec<f32> {
    let (alpha, beta, act) = (e.alpha, e.beta, e.act);
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += a[i * k + p] * b[p * n + j];
            }
            let mut v = alpha * acc + beta * c_prev[i * n + j];
            if let Some(bias) = bias {
                v += bias[j];
            }
            out[i * n + j] = match act {
                Activation::None => v,
                Activation::Relu => v.max(0.0),
                Activation::GeluTanh => gelu_pytorch_tanh(v as f64) as f32,
                Activation::Silu => silu(v as f64) as f32,
            };
        }
    }
    out
}

/// Relaxed f32 is required for the cooperative path, and it is tf32-class: the
/// product carries far less mantissa than an f32 reference does.
/// Every activation here is non-expansive on the range these operands reach —
/// ReLU can only shrink, GELU and SiLU are contractive near zero and roughly
/// identity far from it — so the bound does not depend on which one ran.
fn tol(k: usize) -> f32 {
    2e-2 * (k as f32).sqrt()
}

fn residual_or_silu<'a>(full: bool, bias: &'a Tensor) -> Epilogue<'a> {
    if full {
        Epilogue {
            alpha: 0.75,
            beta: 0.5,
            bias: Some(bias),
            activation: Activation::Silu,
        }
    } else {
        Epilogue {
            beta: 1.0,
            ..Epilogue::default()
        }
    }
}

fn close(what: &str, got: &[f32], want: &[f32], tol: f32) {
    let mut worst = 0.0f32;
    let mut at = 0usize;
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let d = (g - w).abs();
        if d > worst {
            worst = d;
            at = i;
        }
    }
    assert!(
        worst <= tol,
        "{what}: worst |delta| = {worst} at {at} (got {} want {}), tol {tol}",
        got[at],
        want[at]
    );
}

const SHAPES: &[(usize, usize, usize)] = &[
    // Tile multiples (128x64 sg4) and deliberately not: the edge path is a
    // different branch, and the bias view is rebuilt differently there.
    (128, 64, 64),
    (256, 128, 128),
    (100, 70, 96),
    (37, 45, 64),
];

#[test]
fn fused_epilogue_matches_the_unfused_sequence() {
    with_gpu(|rt| {
        rt.set_relaxed_precision(true);
        for &(m, n, k) in SHAPES {
            for act in [
                Activation::None,
                Activation::Relu,
                Activation::GeluTanh,
                Activation::Silu,
            ] {
                let a_h = random_f32(m * k, 0x11 + k as u64);
                let b_h = random_f32(k * n, 0x22 + n as u64);
                let c_h = random_f32(m * n, 0x33 + m as u64);
                let bias_h = random_f32(n, 0x44);

                let a = tensor(rt, &[m, k], &a_h);
                let b = tensor(rt, &[k, n], &b_h);
                let c = tensor(rt, &[m, n], &c_h);
                let bias = tensor(rt, &[n], &bias_h);

                let epi = Epilogue {
                    alpha: 0.75,
                    beta: 0.5,
                    bias: Some(&bias),
                    activation: act,
                };
                gemm_epilogue(&a, &b, &c, GemmBackend::TensorOps, epi).expect("gemm_epilogue");
                rt.synchronize().unwrap();

                let want = reference(
                    &a_h,
                    &b_h,
                    &c_h,
                    Some(&bias_h),
                    (m, n, k),
                    RefEpi {
                        alpha: 0.75,
                        beta: 0.5,
                        act,
                    },
                );
                close(
                    &format!("{m}x{n}x{k} act={act:?}"),
                    &c.buffer.read_f32()[..m * n],
                    &want,
                    tol(k),
                );
            }
        }
    });
}

/// GELU past the cubic's clamp must keep growing with its input.
///
/// `act.h` clamps `x` to ±20 before cubing so `x^3` cannot overflow, but the
/// outer factor is the original `x`. A copy that multiplied by the clamped value
/// instead returned exactly 20 for every input above 20, which no random-operand
/// test reaches. `A = B = 0` and `beta = 1` make the pre-activation `C_prev`
/// verbatim, so the probes arrive unrounded by the tf32-class product.
#[test]
fn gelu_epilogue_tracks_x_past_the_cubic_clamp() {
    const PROBES: &[f32] = &[20.5, 25.0, 50.0, 1.0e4, -25.0, -1.0e4, 3.0, -3.0, 0.0];
    with_gpu(|rt| {
        rt.set_relaxed_precision(true);
        // Interior-only and edge-only shapes; f32 and both bf16 tile geometries.
        for &(m, n, k) in &[(128usize, 64usize, 64usize), (37, 45, 64)] {
            let c_h: Vec<f32> = (0..m * n).map(|i| PROBES[i % PROBES.len()]).collect();
            let want: Vec<f32> = c_h.iter().map(|&v| gelu_pytorch_tanh(v as f64) as f32).collect();
            let epi = Epilogue {
                beta: 1.0,
                activation: Activation::GeluTanh,
                ..Epilogue::default()
            };

            let a = tensor(rt, &[m, k], &vec![0.0f32; m * k]);
            let b = tensor(rt, &[k, n], &vec![0.0f32; k * n]);
            let c = tensor(rt, &[m, n], &c_h);
            gemm_epilogue(&a, &b, &c, GemmBackend::TensorOps, epi).expect("f32 gelu epilogue");
            rt.synchronize().unwrap();
            close_rel(
                &format!("f32 {m}x{n}x{k} gelu"),
                &c.buffer.read_f32()[..m * n],
                &want,
                1e-4,
            );

            let a16 = tensor_bf16(rt, &[m, k], &vec![0.0f32; m * k]);
            let b16 = tensor_bf16(rt, &[k, n], &vec![0.0f32; k * n]);
            for tile in [EpiTile::Wide, EpiTile::Narrow] {
                let c = tensor(rt, &[m, n], &c_h);
                gemm_epilogue_tiled(&a16, &b16, &c, GemmBackend::TensorOps, epi, tile).expect("bf16 gelu epilogue");
                rt.synchronize().unwrap();
                close_rel(
                    &format!("bf16 {tile:?} {m}x{n}x{k} gelu"),
                    &c.buffer.read_f32()[..m * n],
                    &want,
                    1e-4,
                );
            }
        }
    });
}

/// SiLU must stay finite where the accumulator is below -89.
///
/// There `exp(-x)` overflows f32, and under fast math the textbook
/// `x / (1 + exp(-x))` leaves the result to however the backend lowers a
/// division by +inf. The pre-activation comes out of the product itself:
/// `A[i, 0] = r_i`, `B[0, j] = probe_j`, zero elsewhere, so `A@B` is
/// `r_i * probe_j` exactly. Every factor is a power of two or a bf16-exact
/// integer, so neither the tf32-class f32 product nor bf16 operands round it.
/// The textbook epilogue passed this too on the M5 Pro (exactly -0 at -88.5,
/// -89, -96 and -100 on the f32 path): a guard against a lowering that NaNs,
/// not a repro.
#[test]
fn silu_epilogue_stays_finite_past_exp_overflow() {
    const PROBES: &[f32] = &[
        -100.0, -96.0, -89.0, -88.5, -64.0, -20.0, -1.0, 0.0, 1.0, 20.0, 64.0, 88.5, 89.0, 100.0,
    ];
    const ROW_SCALE: &[f32] = &[1.0, -1.0, 0.5];
    with_gpu(|rt| {
        rt.set_relaxed_precision(true);
        // Interior-only and edge-only shapes; f32 and both bf16 tile geometries.
        for &(m, n, k) in &[(128usize, 64usize, 64usize), (37, 45, 64)] {
            let mut a_h = vec![0.0f32; m * k];
            let mut b_h = vec![0.0f32; k * n];
            for i in 0..m {
                a_h[i * k] = ROW_SCALE[i % ROW_SCALE.len()];
            }
            for j in 0..n {
                b_h[j] = PROBES[j % PROBES.len()];
            }
            let pre: Vec<f64> = (0..m * n)
                .map(|idx| a_h[(idx / n) * k] as f64 * b_h[idx % n] as f64)
                .collect();
            assert!(
                pre.iter().any(|&x| x < -89.0),
                "{m}x{n}: no accumulator reaches below -89"
            );
            let want: Vec<f32> = pre.iter().map(|&x| silu(x) as f32).collect();
            let epi = Epilogue {
                activation: Activation::Silu,
                ..Epilogue::default()
            };

            let a = tensor(rt, &[m, k], &a_h);
            let b = tensor(rt, &[k, n], &b_h);
            let c = tensor(rt, &[m, n], &vec![0.0f32; m * n]);
            gemm_epilogue(&a, &b, &c, GemmBackend::TensorOps, epi).expect("f32 silu epilogue");
            rt.synchronize().unwrap();
            close_rel(
                &format!("f32 {m}x{n}x{k} silu"),
                &c.buffer.read_f32()[..m * n],
                &want,
                1e-5,
            );

            let a16 = tensor_bf16(rt, &[m, k], &a_h);
            let b16 = tensor_bf16(rt, &[k, n], &b_h);
            for tile in [EpiTile::Wide, EpiTile::Narrow] {
                let c = tensor(rt, &[m, n], &vec![0.0f32; m * n]);
                gemm_epilogue_tiled(&a16, &b16, &c, GemmBackend::TensorOps, epi, tile).expect("bf16 silu epilogue");
                rt.synchronize().unwrap();
                close_rel(
                    &format!("bf16 {tile:?} {m}x{n}x{k} silu"),
                    &c.buffer.read_f32()[..m * n],
                    &want,
                    1e-5,
                );
            }
        }
    });
}

#[test]
fn bias_is_per_column_not_per_row() {
    // The single likeliest way to get the stride-0 broadcast wrong is to
    // transpose it. A bias that varies only along N, checked on a
    // deliberately non-square shape, catches that: a per-row reading would
    // need a length-M vector and would produce visibly different columns.
    with_gpu(|rt| {
        rt.set_relaxed_precision(true);
        // Two shapes on purpose. The tile is 128x64, so 96x48 has *no* interior
        // tile and exercises only the bounds-checked edge path, while 256x128
        // is all interior. The two build the bias view differently — an offset
        // pointer against a sliced tensor — and a transposed stride in one of
        // them is invisible to a test that only reaches the other. Found by
        // mutation: transposing the interior stride left this test green.
        for &(m, n, k) in &[(96usize, 48usize, 64usize), (256, 128, 64)] {
            // A and B zero, so C is exactly the bias: no product to hide behind.
            let a = tensor(rt, &[m, k], &vec![0.0f32; m * k]);
            let b = tensor(rt, &[k, n], &vec![0.0f32; k * n]);
            let c = tensor(rt, &[m, n], &vec![0.0f32; m * n]);
            let bias_h: Vec<f32> = (0..n).map(|j| j as f32 + 1.0).collect();
            let bias = tensor(rt, &[n], &bias_h);

            gemm_epilogue(
                &a,
                &b,
                &c,
                GemmBackend::TensorOps,
                Epilogue {
                    bias: Some(&bias),
                    ..Default::default()
                },
            )
            .expect("gemm_epilogue");
            rt.synchronize().unwrap();

            let got = c.buffer.read_f32();
            for i in 0..m {
                for j in 0..n {
                    assert!(
                        (got[i * n + j] - bias_h[j]).abs() < 1e-4,
                        "bias broadcast wrong at ({i},{j}) for {m}x{n}: got {} want {}",
                        got[i * n + j],
                        bias_h[j]
                    );
                }
            }
        }
    });
}

#[test]
fn beta_zero_ignores_whatever_c_held() {
    // `beta == 0` skips reading C entirely, which is a bandwidth decision. If
    // it were implemented as a multiply by zero instead, a C holding NaN or
    // infinity would poison the result rather than being ignored.
    with_gpu(|rt| {
        rt.set_relaxed_precision(true);
        let (m, n, k) = (128usize, 64usize, 64usize);
        let a_h = random_f32(m * k, 0x55);
        let b_h = random_f32(k * n, 0x66);
        let a = tensor(rt, &[m, k], &a_h);
        let b = tensor(rt, &[k, n], &b_h);
        let c = tensor(rt, &[m, n], &vec![f32::NAN; m * n]);

        gemm_epilogue(
            &a,
            &b,
            &c,
            GemmBackend::TensorOps,
            Epilogue {
                alpha: 1.0,
                beta: 0.0,
                bias: None,
                activation: Activation::Relu,
            },
        )
        .expect("gemm_epilogue");
        rt.synchronize().unwrap();

        let got = c.buffer.read_f32();
        assert!(
            got[..m * n].iter().all(|v| v.is_finite()),
            "a NaN-filled C leaked through beta = 0"
        );
        let want = reference(
            &a_h,
            &b_h,
            &vec![0.0; m * n],
            None,
            (m, n, k),
            RefEpi {
                alpha: 1.0,
                beta: 0.0,
                act: Activation::Relu,
            },
        );
        close("beta=0", &got[..m * n], &want, tol(k));
    });
}

#[test]
fn an_identity_epilogue_equals_a_plain_gemm_bit_for_bit() {
    // The identity dispatches to `gemm`, so this is not an approximation: any
    // difference means the fast path stopped being taken.
    with_gpu(|rt| {
        rt.set_relaxed_precision(true);
        let (m, n, k) = (128usize, 64usize, 128usize);
        let a_h = random_f32(m * k, 0x77);
        let b_h = random_f32(k * n, 0x88);
        let a = tensor(rt, &[m, k], &a_h);
        let b = tensor(rt, &[k, n], &b_h);

        let plain = tensor(rt, &[m, n], &vec![0.0f32; m * n]);
        gemm(&a, &b, &plain, GemmBackend::TensorOps).expect("gemm");
        let fused = tensor(rt, &[m, n], &vec![0.0f32; m * n]);
        gemm_epilogue(&a, &b, &fused, GemmBackend::TensorOps, Epilogue::default()).expect("gemm_epilogue");
        rt.synchronize().unwrap();

        let (p, f) = (plain.buffer.read_f32(), fused.buffer.read_f32());
        for i in 0..m * n {
            assert_eq!(p[i].to_bits(), f[i].to_bits(), "identity epilogue differs at {i}");
        }
    });
}

#[test]
fn the_epilogue_refuses_paths_with_nothing_to_fuse_into() {
    with_gpu(|rt| {
        let (m, n, k) = (64usize, 64usize, 64usize);
        let a = tensor(rt, &[m, k], &vec![1.0f32; m * k]);
        let b = tensor(rt, &[k, n], &vec![1.0f32; k * n]);
        let c = tensor(rt, &[m, n], &vec![0.0f32; m * n]);
        let epi = Epilogue {
            activation: Activation::Relu,
            ..Default::default()
        };

        // Simdgroup writes C straight from the matmul: no register accumulator.
        let err = gemm_epilogue(&a, &b, &c, GemmBackend::Simdgroup, epi).expect_err("simdgroup has nowhere to fuse");
        assert!(err.contains("cooperative-destination"), "{err}");

        // Exact f32 on TensorOps now fuses (tests/gemm_exact_f32_epilogue.rs).
        rt.set_relaxed_precision(false);
        gemm_epilogue(&a, &b, &c, GemmBackend::TensorOps, epi).expect("exact f32 fuses into its own kernel");
    });
}

/// The refusal reads as one line and names the backend it needs. It once
/// named `PrecisionMode::Relaxed`, which does not exist, and carried two
/// 14-space runs from a multi-line literal written without `\` continuations.
/// `qwen35::project_residual` returns the same refusal.
#[test]
fn epilogue_refusals_read_as_one_line() {
    with_gpu(|rt| {
        rt.set_relaxed_precision(false);
        let (m, n, k) = (64usize, 64usize, 64usize);
        let a = tensor(rt, &[m, k], &vec![1.0f32; m * k]);
        let b = tensor(rt, &[k, n], &vec![1.0f32; k * n]);
        let c = tensor(rt, &[m, n], &vec![0.0f32; m * n]);
        let epi = Epilogue {
            activation: Activation::Relu,
            ..Default::default()
        };
        let direct = gemm_epilogue(&a, &b, &c, GemmBackend::Simdgroup, epi).expect_err("simdgroup");
        let residual = tessl::qwen35::project_residual(&a, &b, &c, GemmBackend::Simdgroup).expect_err("simdgroup");
        for err in [&direct, &residual] {
            assert!(err.contains("TensorOps"), "{err}");
            assert!(!err.contains("PrecisionMode::Relaxed"), "{err}");
            assert!(!err.contains("  ") && !err.contains('\n'), "whitespace run in: {err:?}");
        }

        rt.set_relaxed_precision(true);
        let short = tensor(rt, &[n - 1], &vec![0.0f32; n - 1]);
        let err = gemm_epilogue(
            &a,
            &b,
            &c,
            GemmBackend::TensorOps,
            Epilogue {
                bias: Some(&short),
                ..Default::default()
            },
        )
        .expect_err("short bias");
        assert_eq!(
            err,
            format!(
                "GEMM epilogue: bias is per-column and must hold at least N = {n} elements, got {}",
                n - 1
            )
        );
    });
}

#[test]
fn a_short_bias_is_refused() {
    with_gpu(|rt| {
        rt.set_relaxed_precision(true);
        let (m, n, k) = (128usize, 64usize, 64usize);
        let a = tensor(rt, &[m, k], &vec![1.0f32; m * k]);
        let b = tensor(rt, &[k, n], &vec![1.0f32; k * n]);
        let c = tensor(rt, &[m, n], &vec![0.0f32; m * n]);
        // Per-column means length N. A length-M bias is the transposed
        // mistake, and on a non-square shape it is also the wrong size.
        let short = tensor(rt, &[n - 1], &vec![0.0f32; n - 1]);
        let err = gemm_epilogue(
            &a,
            &b,
            &c,
            GemmBackend::TensorOps,
            Epilogue {
                bias: Some(&short),
                ..Default::default()
            },
        )
        .expect_err("short bias");
        assert!(err.contains("per-column"), "{err}");

        let err = gemm_epilogue(
            &a,
            &b,
            &c,
            GemmBackend::TensorOps,
            Epilogue {
                alpha: f32::NAN,
                ..Default::default()
            },
        )
        .expect_err("non-finite alpha");
        assert!(err.contains("finite"), "{err}");
    });
}

/// The 64×64 bf16 epilogue against the 128×64 epilogue, on the same operands.
///
/// Bound is [`tol`], the same one [`fused_epilogue_matches_the_unfused_sequence`]
/// uses against the unfused sequence. Qwen3.5-2B's output projection is
/// K = 8×256 and N = 2048; M = 61 does not fill a 128-row tile and M = 200 does.
#[test]
fn narrow_bf16_epilogue_matches_wide_within_unfused_tolerance() {
    with_gpu(|rt| {
        // (m, n, k, full epilogue). The residual-add cases are `project_residual`
        // (beta = 1). The last case is not a tile multiple, so both geometries
        // take the bounds-checked edge path, and it runs bias plus SiLU.
        let cases = [
            (61usize, 2048usize, 2048usize, false),
            (200, 2048, 2048, false),
            (37, 70, 96, true),
        ];
        for (i, &(m, n, k, full)) in cases.iter().enumerate() {
            let a_h = random_f32(m * k, 0xE100 + i as u64);
            let b_h = random_f32(k * n, 0xE200 + i as u64);
            let c_h = random_f32(m * n, 0xE300 + i as u64);
            let bias_h = random_f32(n, 0xE400 + i as u64);
            let a = tensor_bf16(rt, &[m, k], &a_h);
            let b = tensor_bf16(rt, &[k, n], &b_h);
            let bias = tensor(rt, &[n], &bias_h);
            let wide = tensor(rt, &[m, n], &c_h);
            let narrow = tensor(rt, &[m, n], &c_h);
            gemm_epilogue_tiled(
                &a,
                &b,
                &wide,
                GemmBackend::TensorOps,
                residual_or_silu(full, &bias),
                EpiTile::Wide,
            )
            .expect("wide epilogue");
            gemm_epilogue_tiled(
                &a,
                &b,
                &narrow,
                GemmBackend::TensorOps,
                residual_or_silu(full, &bias),
                EpiTile::Narrow,
            )
            .expect("narrow epilogue");
            rt.synchronize().unwrap();

            let wide_out = wide.buffer.read_f32();
            let narrow_out = narrow.buffer.read_f32();
            assert!(
                wide_out[..m * n].iter().any(|v| v.abs() > 1e-3),
                "{m}x{n}x{k}: wide epilogue wrote nothing"
            );
            let mut worst = 0.0f32;
            let mut bits_differ = 0usize;
            for (g, w) in narrow_out[..m * n].iter().zip(wide_out[..m * n].iter()) {
                worst = worst.max((g - w).abs());
                if g.to_bits() != w.to_bits() {
                    bits_differ += 1;
                }
            }
            println!(
                "{m}x{n}x{k}: worst |narrow-wide| = {worst:.6e} tol {:.6e} bits_differ {bits_differ}/{}",
                tol(k),
                m * n
            );
            close(
                &format!("64x64 vs 128x64 {m}x{n}x{k}"),
                &narrow_out[..m * n],
                &wide_out[..m * n],
                tol(k),
            );

            // The automatic selector must launch the tile this test just compared.
            let auto = tensor(rt, &[m, n], &c_h);
            gemm_epilogue(&a, &b, &auto, GemmBackend::TensorOps, residual_or_silu(full, &bias)).expect("auto epilogue");
            rt.synchronize().unwrap();
            let auto_out = auto.buffer.read_f32();
            let followed = if m < 128 { &narrow_out } else { &wide_out };
            for (j, (got, want)) in auto_out[..m * n].iter().zip(followed[..m * n].iter()).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "{m}x{n}x{k}: auto epilogue diverged from the selected tile at {j}"
                );
            }
        }

        // f16 and relaxed f32 have the 64x64 epilogue too (the plain path's
        // N <= 512 tile), and it gives the wide tile's bits.
        let (m, n, k) = (200usize, 384usize, 96usize);
        let a_h = random_f32(m * k, 0xE500);
        let b_h = random_f32(k * n, 0xE600);
        let c_h = random_f32(m * n, 0xE700);
        let bias_h = random_f32(n, 0xE800);
        let bias = tensor(rt, &[n], &bias_h);
        for relaxed in [false, true] {
            rt.set_relaxed_precision(relaxed);
            let (a, b) = if relaxed {
                (tensor(rt, &[m, k], &a_h), tensor(rt, &[k, n], &b_h))
            } else {
                let (a, b) = (tensor(rt, &[m, k], &a_h), tensor(rt, &[k, n], &b_h));
                (cast_f32_to_f16(&a).unwrap(), cast_f32_to_f16(&b).unwrap())
            };
            let outs: Vec<Vec<f32>> = [Some(EpiTile::Wide), Some(EpiTile::Narrow), None]
                .into_iter()
                .map(|tile| {
                    let c = tensor(rt, &[m, n], &c_h);
                    let epi = residual_or_silu(true, &bias);
                    match tile {
                        Some(t) => gemm_epilogue_tiled(&a, &b, &c, GemmBackend::TensorOps, epi, t),
                        None => gemm_epilogue(&a, &b, &c, GemmBackend::TensorOps, epi),
                    }
                    .expect("epilogue");
                    rt.synchronize().unwrap();
                    c.buffer.read_f32()[..m * n].to_vec()
                })
                .collect();
            assert!(
                outs[0].iter().any(|v| v.abs() > 1e-3),
                "relaxed={relaxed}: wide wrote nothing"
            );
            for (name, out) in [("narrow", &outs[1]), ("auto", &outs[2])] {
                let differ = out
                    .iter()
                    .zip(&outs[0])
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count();
                assert_eq!(
                    differ, 0,
                    "relaxed={relaxed}: {name} epilogue differs from wide in {differ} outputs"
                );
            }
        }
        rt.set_relaxed_precision(false);
    });
}
