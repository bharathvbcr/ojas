//! The Qwen3.5 text model (`tessl::qwen35_model`) end to end.
//!
//! **Against transformers** (opt-in): the whole Qwen3.5-2B forward. Every
//! kernel is checked against transformers on its own; this checks their
//! composition: layer order, norm offsets, weight layouts, the tied LM head.
//! It needs the real checkpoint and the reference outputs
//! `tools/qwen35_ref/make_reference.py` writes, so it is ignored by default:
//!
//! ```text
//! python3 tools/qwen35_ref/make_reference.py      # once: target/qwen35_ref/
//! QWEN35_2B_SAFETENSORS=/path/to/model.safetensors-00001-of-00001.safetensors \
//!   cargo test --release --test qwen35_model -- --ignored --test-threads=1
//! ```
//!
//! `QWEN35_REF_DIR` overrides `target/qwen35_ref`. A missing variable or file
//! fails the test rather than skipping it.
//!
//! Bounds, fixed before any run:
//!
//! * `F32`: the same arithmetic as transformers' fp32 forward up to operation
//!   order. Each layer's residual stream within 1e-4 of its largest magnitude,
//!   the logits within 1e-3 of the largest logit, and the same top-1 token at
//!   every position. (The kernels agree with f64 to ~1e-7 relative each; 24
//!   layers of reordering leave orders of magnitude of margin.)
//! * `Bf16`: bf16 GEMM inputs are a real change of numerics, so it is held to
//!   transformers' own bf16 forward instead: its mean KL divergence from the
//!   fp32 reference and its top-1 disagreements with it may not exceed the
//!   bf16 reference's. `make_reference.py --ids tests/fixtures/qwen35_text_ids.npy --out
//!   target/qwen35_ref_text` with `QWEN35_REF_DIR` pointed at it runs both
//!   tests on 512 natural-text tokens instead of the prompt.
//!
//! **Against the forward itself** (always run, on the tiny two-layer
//! checkpoint in `tests/fixtures/qwen35_train/` and a seeded four-layer
//! tower with grouped GDN heads): decode, chosen logit rows and answer
//! scoring each give what `forward` gives. Bounds, fixed before any run, as
//! `max |got - want| / max |want|` over the compared logits:
//!
//! * Decode (`prefill(N)` then steps, against `forward(N + k)`'s last row):
//!   `F32` 1e-5 and the same top-1 token. Decode runs the recurrent GDN rule
//!   and split-KV attention where the prefill runs the chunked rule and tiled
//!   attention, which agree with f64 to ~1e-7 relative each, so a few layers
//!   of different summation order stay two orders of magnitude inside it,
//!   while a wrong state, position or slot moves a logit by its own size.
//!   `Bf16` 2e-2: the two paths' f32 values can round to neighbouring bf16
//!   values (2^-9 relative) on the way into a GEMM.
//! * Chosen rows (`forward_rows`, `Staged::logits`) against the same rows of
//!   `forward`: 1e-5 at both precisions; the rows' arithmetic is the same,
//!   and only the head GEMM's row count differs.
//! * Answer scores against `forward`'s logits at the answer tokens: `F32`
//!   1e-5; `Bf16` 2e-2, since the scoring kernel keeps the normed row f32
//!   where the bf16 head GEMM rounds it to bf16 (2^-9 relative per element).
//!   The log-probabilities are held to the log-softmax of `forward`'s answer
//!   logits within the same bound, in absolute terms.

#![cfg(target_os = "macos")]

mod common;

use std::path::{Path, PathBuf};

use common::logit_dev::{
    argmax, ear, kl_rows, load_ref, load_ref_in, log_softmax, logit_dev, ref_dir, LogitDev, EAR_TOP_K,
};
use common::with_gpu;
use tessl::npy::read_npy;
use tessl::qwen35::{self, AttnProjLayout, GdnProjLayout, GdnScanSlice};
use tessl::qwen35_model::{LayerKind, LayerPart, LogitRows, Precision, Qwen35Config, Qwen35Model};
use tessl::safetensors::{CheckpointView, SafeTensors};
use tessl::GpuRuntime;

const PREFIX: &str = "model.language_model.";

fn checkpoint() -> SafeTensors<'static> {
    let path = std::env::var("QWEN35_2B_SAFETENSORS")
        .expect("set QWEN35_2B_SAFETENSORS to the Qwen3.5-2B-Base .safetensors file");
    SafeTensors::open(Path::new(&path)).unwrap()
}

fn ids() -> Vec<u32> {
    let (_, ids) = load_ref("ids");
    ids.iter()
        .map(|&x| u32::try_from(x as i64).expect("token id fits u32"))
        .collect()
}

/// max |got - want| / max |want|.
fn rel(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0.0f64, |m, &w| m.max(w.abs()));
    let err = got
        .iter()
        .zip(want)
        .fold(0.0f64, |m, (&g, &w)| m.max((g as f64 - w).abs()));
    err / scale.max(f64::MIN_POSITIVE)
}

fn run(precision: Precision) -> (Vec<f32>, Vec<Vec<f32>>) {
    let rt = GpuRuntime::new().unwrap();
    let st = checkpoint();
    let model = Qwen35Model::load(&rt, &st, PREFIX, Qwen35Config::qwen35_2b().unwrap(), precision).unwrap();
    let out = model.forward(&ids(), true).unwrap();
    assert!(out.logits.iter().all(|x| x.is_finite()), "non-finite logits");
    (out.logits, out.trace)
}

#[test]
#[ignore = "requires local model weights, device, or opt-in benchmark run"]
fn f32_forward_matches_transformers_fp32_layer_by_layer() {
    let (logits, trace) = run(Precision::F32);
    let cfg = Qwen35Config::qwen35_2b().unwrap();
    let n_layers = cfg.layers.len();
    assert_eq!(trace.len(), n_layers + 1, "trace: every layer, then the final norm");
    let mut worst = 0.0f64;
    for (l, got) in trace[..n_layers - 1].iter().enumerate() {
        let (_, want) = load_ref(&format!("hidden_f32_{l}"));
        let r = rel(got, &want);
        eprintln!("layer {l:2} ({:?}): rel err {r:.2e}", cfg.layers[l]);
        worst = worst.max(r);
        assert!(r <= 1e-4, "layer {l}: residual stream rel err {r:.3e} > 1e-4");
    }
    // transformers reports the final norm's output in place of the last
    // layer's residual stream.
    let (_, want) = load_ref("final_norm_f32");
    let r = rel(&trace[n_layers], &want);
    eprintln!("final norm: rel err {r:.2e} (worst layer {worst:.2e})");
    assert!(r <= 1e-4, "final norm rel err {r:.3e} > 1e-4");

    let (shape, want) = load_ref("logits_f32");
    let vocab = shape[1];
    let r = rel(&logits, &want);
    let got64: Vec<f64> = logits.iter().map(|&x| x as f64).collect();
    let mismatched: Vec<usize> = got64
        .chunks(vocab)
        .zip(want.chunks(vocab))
        .enumerate()
        .filter(|(_, (g, w))| argmax(g) != argmax(w))
        .map(|(t, _)| t)
        .collect();
    let kl = kl_rows(&want, &got64, vocab);
    let kl_max = kl.iter().cloned().fold(0.0, f64::max);
    eprintln!(
        "logits: rel err {r:.2e}, top-1 mismatches {}/{}, max KL {kl_max:.2e}",
        mismatched.len(),
        shape[0]
    );
    assert!(r <= 1e-3, "logits rel err {r:.3e} > 1e-3");
    assert!(mismatched.is_empty(), "top-1 differs at positions {mismatched:?}");
}

#[test]
#[ignore = "requires local model weights, device, or opt-in benchmark run"]
fn bf16_forward_is_no_worse_than_transformers_bf16() {
    let (shape, fp32) = load_ref("logits_f32");
    let (_, hf_bf16) = load_ref("logits_bf16");
    let vocab = shape[1];
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let top1_miss = |q: &[f64]| {
        fp32.chunks(vocab)
            .zip(q.chunks(vocab))
            .filter(|(p, q)| argmax(p) != argmax(q))
            .count()
    };
    let kl_hf = kl_rows(&fp32, &hf_bf16, vocab);
    let m_h = top1_miss(&hf_bf16);
    eprintln!(
        "vs fp32 over {} positions: transformers bf16 mean KL {:.3e} (max {:.3e}), top-1 misses {m_h}",
        shape[0],
        mean(&kl_hf),
        kl_hf.iter().cloned().fold(0.0, f64::max),
    );
    let (logits, _) = run(Precision::Bf16);
    let got64: Vec<f64> = logits.iter().map(|&x| x as f64).collect();
    let kl_tessl = kl_rows(&fp32, &got64, vocab);
    let m_t = top1_miss(&got64);
    eprintln!(
        "vs fp32: tessl bf16 mean KL {:.3e} (max {:.3e}), top-1 misses {m_t}, logits rel err {:.3e}",
        mean(&kl_tessl),
        kl_tessl.iter().cloned().fold(0.0, f64::max),
        rel(&logits, &fp32),
    );
    assert!(
        mean(&kl_tessl) <= mean(&kl_hf),
        "tessl bf16 is further from fp32 than transformers' bf16 forward"
    );
    assert!(
        m_t <= m_h,
        "tessl bf16 misses more top-1 tokens ({m_t}) than transformers bf16 ({m_h})"
    );
}

// ------------------------------------------- real-2B logit deviation report ---

// The one peak-footprint reader (also the bench bins'), included by path.
#[path = "../src/bin/common/footprint.rs"]
mod footprint;

fn ids_in(dir: &Path) -> Vec<u32> {
    let (_, ids) = load_ref_in(dir, "ids");
    ids.iter()
        .map(|&x| u32::try_from(x as i64).expect("token id fits u32"))
        .collect()
}

/// One forward of the real 2B at `precision`, the logits only. The model and
/// its runtime are dropped on return, so one model is resident at a time (two
/// F32 copies of the 2B would be ~15 GB).
fn real_2b_logits(ids: &[u32], precision: Precision) -> Vec<f32> {
    let rt = GpuRuntime::new().unwrap();
    let st = checkpoint();
    let model = Qwen35Model::load(&rt, &st, PREFIX, Qwen35Config::qwen35_2b().unwrap(), precision).unwrap();
    let logits = model.forward(ids, false).unwrap().logits;
    assert!(logits.iter().all(|x| x.is_finite()), "{precision:?}: non-finite logits");
    logits
}

/// Largest allowed gap between tessl's Q4 EAR and mlx-lm's own Q4 EAR (float32
/// activations), both against transformers fp32, on a prompt's mean.
const EAR_Q4_PARITY_DELTA: f64 = 5e-3;

/// One forward of the MLX affine 4-bit 2B in `dir` (`tools/qwen35_ref/make_mlx_q4.py`'s
/// output, built from the same bf16 weights as the reference), the logits only.
fn q4_2b_logits(dir: &Path, ids: &[u32]) -> Vec<f32> {
    let rt = GpuRuntime::new().unwrap();
    let cfg_text = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let cfg = Qwen35Config::from_config_json(&cfg_text).unwrap();
    let st = CheckpointView::open(dir).unwrap();
    let (model, _) = Qwen35Model::load_mlx_q4(&rt, &st, cfg, &cfg_text).unwrap();
    let logits = model.forward(ids, false).unwrap().logits;
    assert!(logits.iter().all(|x| x.is_finite()), "Q4: non-finite logits");
    logits
}

/// The Q4 checkpoint directory: `QWEN35_2B_MLX_Q4_DIR`, else `target/qwen35_2b_mlx_q4`.
fn q4_dir() -> PathBuf {
    std::env::var_os("QWEN35_2B_MLX_Q4_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("target/qwen35_2b_mlx_q4"))
}

/// A missing Q4 checkpoint is a failed check, not a measured pass.
/// `config_present` is whether that directory's `config.json` is a file.
fn q4_checkpoint_gate(config_present: bool) -> Result<(), String> {
    if config_present {
        Ok(())
    } else {
        Err("COULD NOT RUN: MLX Q4 checkpoint is missing (config.json is missing)".to_string())
    }
}

fn to_f32(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

/// For each of `variants`, one forward on the prompt in `dir`, against tessl's
/// own F32 logits (computed once and kept on the host) and against
/// transformers' `logits_f32.npy`; then the transformers noise floor,
/// `logits_bf16.npy` against `logits_f32.npy`. Returns the failures of the F32
/// gate: 1e-3 of the largest logit and no top-1 miss, the bounds of
/// `f32_forward_matches_transformers_fp32_layer_by_layer`.
fn logit_deviation_rows(label: &str, dir: &Path, q4_sub: &str, variants: &[Precision]) -> Vec<String> {
    let ids = ids_in(dir);
    let (shape, hf_f32) = load_ref_in(dir, "logits_f32");
    let (shape_bf16, hf_bf16) = load_ref_in(dir, "logits_bf16");
    assert_eq!(shape, shape_bf16, "{label}: logits_f32 and logits_bf16 shapes differ");
    assert_eq!(shape.len(), 2, "{label}: logits are [positions, vocab]");
    assert_eq!(shape[0], ids.len(), "{label}: logits rows != ids");
    let vocab = shape[1];
    eprintln!("== {label}: {} ({} positions, vocab {vocab})", dir.display(), ids.len());

    let tessl_f32 = real_2b_logits(&ids, Precision::F32);
    let tessl_f32_64: Vec<f64> = tessl_f32.iter().map(|&x| f64::from(x)).collect();
    let hf_bf16_ref = to_f32(&hf_bf16);
    let mut failures = Vec::new();
    // EAR (SLQ's Expected Acceptance Rate, top-10) against the bf16 model: transformers'
    // bf16 forward, `logits_bf16`. Reported, not gated.
    // Each candidate is also scored against transformers fp32: the bf16 reference is itself
    // noisy at the 0.99 bar (even exact fp32 misses it), so the fp32 rows are what separate
    // exact models from lossy ones.
    let mut ear_rows = Vec::new();
    let ear_both = |ear_rows: &mut Vec<String>, name: &str, got: &[f32]| {
        ear_rows.push(ear(got, &hf_bf16, vocab, EAR_TOP_K).row(&format!("{name} vs transformers bf16")));
        let vs_f32 = ear(got, &hf_f32, vocab, EAR_TOP_K);
        ear_rows.push(vs_f32.row(&format!("{name} vs transformers fp32")));
        vs_f32.mean
    };
    for &variant in variants {
        let fresh = (variant != Precision::F32).then(|| real_2b_logits(&ids, variant));
        let got: &[f32] = fresh.as_deref().unwrap_or(&tessl_f32);
        ear_both(&mut ear_rows, &format!("{variant:?}"), got);
        let vs_tessl = logit_dev(got, &tessl_f32_64, vocab);
        let vs_hf = logit_dev(got, &hf_f32, vocab);
        eprintln!("{}", vs_tessl.row(&format!("{variant:?} vs tessl F32")));
        eprintln!("{}", vs_hf.row(&format!("{variant:?} vs transformers fp32")));
        if variant == Precision::F32 {
            if !vs_hf.within_rel(1e-3) {
                failures.push(format!("{label}: F32 logits rel err {:.3e} > 1e-3", vs_hf.max_rel()));
            }
            if vs_hf.top1_misses() != 0 || !vs_hf.is_finite() {
                failures.push(format!(
                    "{label}: F32 top-1 differs at {} of {} positions (non-finite: {} got, {} want)",
                    vs_hf.top1_misses(),
                    vs_hf.positions,
                    vs_hf.nonfinite_got,
                    vs_hf.nonfinite_want
                ));
            }
        }
    }
    let floor = logit_dev(&hf_bf16_ref, &hf_f32, vocab);
    eprintln!("{}", floor.row("transformers bf16 vs fp32 (floor)"));
    ear_both(&mut ear_rows, "transformers bf16 (floor)", &hf_bf16_ref);
    let q4 = q4_dir();
    match q4_checkpoint_gate(q4.join("config.json").is_file()) {
        Err(msg) => {
            failures.push(msg.clone());
            eprintln!("{msg} ({})", q4.display());
        }
        Ok(()) => {
            let got = q4_2b_logits(&q4, &ids);
            eprintln!("{}", logit_dev(&got, &hf_f32, vocab).row("MLX Q4 vs transformers fp32"));
            let tessl_q4 = ear_both(&mut ear_rows, "tessl MLX Q4", &got);
            // mlx-lm's own forward on the same 4-bit weights and ids (make_mlx_q4.py): bf16
            // activations and float32 activations. Host files only.
            let mlx_dir = q4.join("ref").join(q4_sub);
            assert_eq!(
                ids_in(&mlx_dir),
                ids,
                "{label}: mlx-lm ids differ from the reference ids"
            );
            let mut mlx_f32_mean = None;
            for (file, name) in [
                ("logits_mlx", "mlx-lm Q4 (bf16 acts)"),
                ("logits_mlx_f32", "mlx-lm Q4 (f32 acts)"),
            ] {
                let (mshape, mlx) = load_ref_in(&mlx_dir, file);
                assert_eq!(mshape, shape, "{label}: {file} shape differs from the reference");
                let mlx32 = to_f32(&mlx);
                let m = ear_both(&mut ear_rows, name, &mlx32);
                if file == "logits_mlx_f32" {
                    mlx_f32_mean = Some(m);
                    ear_rows.push(ear(&got, &mlx, vocab, EAR_TOP_K).row("tessl MLX Q4 vs mlx-lm Q4 (f32 acts)"));
                }
            }
            // Pinned before the first run: tessl's Q4 forward is the same format as mlx-lm's, so
            // its EAR against fp32 is within 5e-3 of mlx-lm's float32-activation forward. A
            // faithful kernel moves the mean far less than the 4-bit format itself moves it.
            let m = mlx_f32_mean.unwrap();
            let gap = (tessl_q4 - m).abs();
            if !gap.is_finite() || gap > EAR_Q4_PARITY_DELTA {
                failures.push(format!(
                "{label}: tessl Q4 EAR vs fp32 {tessl_q4:.6} differs from mlx-lm Q4 {m:.6} by more than {EAR_Q4_PARITY_DELTA}"
            ));
            }
        }
    }
    for r in &ear_rows {
        eprintln!("{r}");
    }
    failures
}

/// Real-2B logit deviation, one table per prompt: how far each precision
/// variant's logits are from tessl's F32 and from transformers' fp32, next to
/// transformers' own bf16-vs-fp32 noise floor. The report is the product; only
/// the F32 row is asserted. Needs `QWEN35_2B_SAFETENSORS` and the reference
/// directory of `QWEN35_REF_DIR` (`target/qwen35_ref`); with
/// `QWEN35_REF_TEXT_DIR` set it repeats on that directory's prompt (the 512
/// natural-text ids of `make_reference.py --ids tests/fixtures/qwen35_text_ids.npy`),
/// and prints NOT RUN for it when unset. A missing Q4 checkpoint (`config.json`
/// not a file) fails this report: a check that could not run is not a pass.
/// Add a variant by extending `variants`.
#[test]
#[ignore = "requires local model weights, device, or opt-in benchmark run"]
fn logit_deviation_report() {
    let variants = [Precision::F32, Precision::Bf16];
    let mut failures = logit_deviation_rows("default prompt", &ref_dir(), "default", &variants);
    match std::env::var_os("QWEN35_REF_TEXT_DIR") {
        Some(dir) => failures.extend(logit_deviation_rows("text prompt", Path::new(&dir), "text", &variants)),
        None => eprintln!("== text prompt: NOT RUN (QWEN35_REF_TEXT_DIR is unset)"),
    }
    match footprint::peak_footprint() {
        Ok(peak) => eprintln!(
            "logit_deviation_report: peak footprint {:.2} GiB (memguard cap 32 GiB)",
            peak as f64 / (1u64 << 30) as f64
        ),
        Err(e) => failures.push(format!("peak footprint unreadable: {e}")),
    }
    assert!(failures.is_empty(), "F32 gate failed:\n{}", failures.join("\n"));
}

// Device-free tests of `common::logit_dev`: they live in this one binary so the
// others keep their test counts (see scripts/hosted_tests.txt).

fn dev_rows() -> Vec<f64> {
    vec![0.5, 2.0, -1.0, 0.0, 3.0, 1.0, -2.0, 0.5, 0.25, 1.5, -0.5, 0.0]
}

#[test]
fn q4_checkpoint_gate_fails_closed_when_the_checkpoint_is_missing() {
    assert!(q4_checkpoint_gate(true).is_ok());
    let err = q4_checkpoint_gate(false).expect_err("a missing checkpoint is an error");
    assert!(err.contains("COULD NOT RUN"), "{err}");
    assert!(err.contains("MLX Q4"), "{err}");
    assert!(err.contains("config.json"), "{err}");
    assert!(err.contains("missing"), "{err}");
    assert!(
        !err.contains("MLX Q4: NOT RUN"),
        "the old passing line must not be the failure: {err}"
    );
}

#[test]
fn logit_dev_identical_rows_are_exact() {
    let want = dev_rows();
    let d = logit_dev(&to_f32(&want), &want, 4);
    assert_eq!((d.positions, d.top1_agree), (3, 3));
    assert_eq!((d.max_abs, d.mean_abs, d.max_kl, d.mean_kl), (0.0, 0.0, 0.0, 0.0));
    assert_eq!(d.ref_scale, 3.0);
    assert!(d.is_finite());
    assert_eq!((d.max_rel(), d.top1_misses()), (0.0, 0));
}

#[test]
fn logit_dev_one_flipped_argmax_is_one_miss_with_positive_kl() {
    let want = dev_rows();
    let mut got = to_f32(&want);
    got[1] = -5.0; // row 0: argmax 1 -> 0
    let d = logit_dev(&got, &want, 4);
    assert_eq!((d.top1_agree, d.positions), (2, 3));
    assert_eq!(d.top1_misses(), 1);
    assert_eq!(d.max_abs, 7.0);
    assert!((d.mean_abs - 7.0 / 12.0).abs() < 1e-12);
    assert!((d.max_rel() - 7.0 / 3.0).abs() < 1e-12);
    assert!(d.max_kl > 0.0 && d.mean_kl > 0.0 && d.mean_kl < d.max_kl);
}

#[test]
fn logit_dev_nan_and_inf_never_pass_a_bound() {
    let want = dev_rows();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut got = to_f32(&want);
        got[5] = bad;
        let d = logit_dev(&got, &want, 4);
        assert!(!d.is_finite() && d.nonfinite_got == 1 && d.nonfinite_want == 0);
        assert!(!d.within_rel(1e-3), "{bad}: a bound must not pass");
        assert!(d.mean_kl.is_infinite() && d.max_kl.is_infinite());
        assert_eq!(d.top1_agree, 0);
        assert!(d.row("x").contains("NON-FINITE"));
    }
    let mut w = want.clone();
    w[0] = f64::NAN;
    let d = logit_dev(&to_f32(&want), &w, 4);
    assert!(d.nonfinite_want == 1 && !d.within_rel(1e-3));
}

#[test]
fn logit_dev_within_rel_is_false_for_nan_and_inf_operands() {
    let want = dev_rows();
    let d = logit_dev(&to_f32(&want), &want, 4);
    assert!(d.within_rel(1e-3), "an exact match is within a finite bound");
    assert!(!d.within_rel(f64::NAN));
    assert!(!d.within_rel(f64::INFINITY));
    assert!(!d.within_rel(f64::NEG_INFINITY));
    // A NaN or infinite reference scale, with a zero deviation, must not pass.
    for bad in [f64::NAN, f64::INFINITY] {
        let e = LogitDev {
            ref_scale: bad,
            ..d.clone()
        };
        assert!(!e.within_rel(1e-3), "ref_scale {bad}");
    }
    // A NaN deviation.
    let e = LogitDev {
        max_abs: f64::NAN,
        ..d.clone()
    };
    assert!(!e.within_rel(1e-3));
    // Non-finite logits.
    let mut got = to_f32(&want);
    got[0] = f32::NAN;
    assert!(!logit_dev(&got, &want, 4).within_rel(1e-3));
}

#[test]
fn logit_dev_nan_in_the_last_element_is_not_skipped_by_max() {
    // f64::max(x, NaN) == x: the failure this guards against.
    let want = dev_rows();
    let mut got = to_f32(&want);
    got[11] = f32::NAN;
    assert!(logit_dev(&got, &want, 4).max_abs.is_infinite());
}

#[test]
fn logit_dev_zero_reference_scale_only_matches_exactly() {
    let want = vec![0.0f64; 8];
    assert_eq!(logit_dev(&[0.0; 8], &want, 4).max_rel(), 0.0);
    let off = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    assert!(logit_dev(&off, &want, 4).max_rel().is_infinite());
}

#[test]
#[should_panic(expected = "differ in length")]
fn logit_dev_shape_mismatch_panics() {
    logit_dev(&[0.0; 8], &[0.0; 12], 4);
}

#[test]
#[should_panic(expected = "does not divide")]
fn logit_dev_vocab_not_dividing_len_panics() {
    logit_dev(&[0.0; 10], &[0.0; 10], 4);
}

/// SLQ's EAR, hand-computed. Reference row 0 is `[ln 3, -5, 0, -9]`: its top-2 are
/// indices 0 and 2, so `p = softmax(ln 3, 0) = (3/4, 1/4)`. The candidate's row 0 is
/// `[0, 7, 0, 7]`; gathered at 0 and 2 it is `(0, 0)`, `q = (1/2, 1/2)`, and
/// `EAR = min(3/4, 1/2) + min(1/4, 1/2) = 3/4`. The 7s sit outside the reference's
/// top-2 and must not matter. Row 1 is identical on both sides, EAR 1.
#[test]
fn ear_matches_a_hand_computed_two_row_case() {
    let ln3 = 3f64.ln();
    let want = vec![ln3, -5.0, 0.0, -9.0, 1.0, 0.0, -2.0, 4.0];
    let mut got = to_f32(&want);
    got[..4].copy_from_slice(&[0.0, 7.0, 0.0, 7.0]);
    let e = ear(&got, &want, 4, 2);
    assert_eq!((e.positions, e.k, e.nonfinite), (2, 2, 0));
    assert!((e.per_position[0] - 0.75).abs() < 1e-12, "{:?}", e.per_position);
    assert!((e.per_position[1] - 1.0).abs() < 1e-6, "{:?}", e.per_position);
    assert!((e.mean - 0.875).abs() < 1e-6 && (e.min - 0.75).abs() < 1e-12, "{e:?}");
    assert!(!e.clears(0.99) && e.clears(0.87));
    // Top-1 is the identity on the argmax: a one-entry softmax is 1 on both sides.
    assert_eq!(ear(&got, &want, 4, 1).mean, 1.0);
}

#[test]
fn ear_of_identical_logits_is_one_and_nonfinite_never_clears() {
    let want = dev_rows();
    let e = ear(&to_f32(&want), &want, 4, 4);
    assert!(e.clears(0.99) && (e.mean - 1.0).abs() < 1e-6 && e.min > 0.999999);
    let mut got = to_f32(&want);
    got[11] = f32::NAN;
    let bad = ear(&got, &want, 4, 4);
    assert_eq!(bad.nonfinite, 1);
    assert!(bad.mean.is_nan() && !bad.clears(0.0) && !bad.clears(f64::NEG_INFINITY));
}

#[test]
#[should_panic(expected = "outside 1..=4")]
fn ear_k_beyond_the_vocab_panics() {
    ear(&[0.0; 4], &[0.0; 4], 4, 5);
}

#[test]
#[should_panic(expected = "no logits")]
fn logit_dev_empty_panics() {
    logit_dev(&[], &[], 4);
}

/// The real 2B at F32, on the staged and decode entry points the tiny tests
/// cover: `begin` / `advance_to` / `final_norm_f32` on a `load_tower` model
/// give `forward`'s traced final norm, and `prefill` then three `Decode::step`s
/// give `forward`'s last row at every length. Bounds are the tiny tests': the
/// decode test's F32 1e-5, with the same top-1 token wherever the top two
/// logits are further apart than that bound (`check_row`), and 1e-5 for the
/// staged final norm (the same arithmetic as the forward's). Needs only the
/// checkpoint, not the transformers reference. One model is resident at a time:
/// two F32 copies of the 2B would be ~15 GB.
#[test]
#[ignore = "requires local model weights, device, or opt-in benchmark run"]
fn f32_staged_and_decode_match_forward_on_the_real_2b() {
    const STEPS: usize = 3;
    const PROMPT: usize = 12;
    let rt = GpuRuntime::new().unwrap();
    let st = checkpoint();
    let cfg = Qwen35Config::qwen35_2b().unwrap();
    let n_layers = cfg.layers.len();
    let hidden = cfg.hidden as usize;
    let vocab = cfg.vocab;
    let ids: Vec<u32> = (0..(PROMPT + STEPS) as u32).map(|i| (i * 7919 + 101) % vocab).collect();

    let want_norm = {
        let model = Qwen35Model::load(&rt, &st, PREFIX, cfg.clone(), Precision::F32).unwrap();
        let (mut dec, first) = model.prefill(&ids[..PROMPT], STEPS as u32).unwrap();
        let mut got = vec![first];
        for k in 0..STEPS {
            got.push(dec.step(ids[PROMPT + k]).unwrap());
        }
        for (k, row) in got.iter().enumerate() {
            let want = forward_last(&model, &ids[..PROMPT + k]);
            check_row(&format!("prefill {PROMPT} + {k} decoded"), row, &want, 1e-5);
        }
        // The same steps on the fused decode kernels (add + norm, gate/up + SiLU),
        // against the separate-kernel rows: add+norm is bit-identical and the
        // dense gate/up differs by f32 rounding of its two sums, inside 1e-5.
        let (mut dec, first) = model.prefill(&ids[..PROMPT], STEPS as u32).unwrap();
        dec.set_fusion(tessl::qwen35_model::DecodeFusion::ALL);
        let mut fused = vec![first];
        for k in 0..STEPS {
            fused.push(dec.step(ids[PROMPT + k]).unwrap());
        }
        for (k, (f, u)) in fused.iter().zip(&got).enumerate() {
            check_row(&format!("fused vs unfused, prefill {PROMPT} + {k} decoded"), f, u, 1e-5);
        }
        let traced = model.forward(&ids[..PROMPT], true).unwrap();
        traced.trace[n_layers].clone()
    };

    let tower = Qwen35Model::load_tower(&rt, &st, PREFIX, cfg, Precision::F32).unwrap();
    let mut s = tower.begin(&ids[..PROMPT]).unwrap();
    for stop in [1, n_layers / 2, n_layers] {
        s.advance_to(stop).unwrap();
        assert_eq!(s.layers_done(), stop);
    }
    let out = rt.alloc_tensor_f32(&[PROMPT, hidden]).unwrap();
    s.final_norm_f32(&out).unwrap();
    rt.synchronize().unwrap();
    let r = rel32(&out.buffer.read_f32(), &want_norm);
    assert!(r <= 1e-5, "staged final norm vs forward's: rel err {r:.3e} > 1e-5");
}

/// The production bf16 forward on the real 2B: `GREEDY` greedy tokens from a
/// 12-token prompt, each session choosing its own next token, fused
/// (`DecodeFusion::ALL`) against separate kernels. The tokens must be identical
/// and every step's logits within 2e-2 of the peak (the bf16 decode bound; the
/// dense gate/up sums in another order than the GEMM, which can flip a bf16
/// rounding of the MLP's middle activation). Prints the worst step. A token
/// mismatch is reported with its logit gap, since a tie may break either way.
#[test]
#[ignore = "requires local model weights, device, or opt-in benchmark run"]
fn bf16_fused_decode_greedy_tokens_match_unfused_on_the_real_2b() {
    const GREEDY: usize = 32;
    const PROMPT: usize = 12;
    let rt = GpuRuntime::new().unwrap();
    let st = checkpoint();
    let cfg = Qwen35Config::qwen35_2b().unwrap();
    let vocab = cfg.vocab;
    let model = Qwen35Model::load(&rt, &st, PREFIX, cfg, Precision::Bf16).unwrap();
    let ids: Vec<u32> = (0..PROMPT as u32).map(|i| (i * 7919 + 101) % vocab).collect();
    let run = |fusion: tessl::qwen35_model::DecodeFusion| {
        let (mut dec, first) = model.prefill(&ids, GREEDY as u32).unwrap();
        dec.set_fusion(fusion);
        let (mut toks, mut rows) = (vec![], vec![first.clone()]);
        let mut next = argmax32(&first) as u32;
        for _ in 0..GREEDY {
            toks.push(next);
            let row = dec.step(next).unwrap();
            next = argmax32(&row) as u32;
            rows.push(row);
        }
        (toks, rows)
    };
    let (t0, r0) = run(tessl::qwen35_model::DecodeFusion::NONE);
    let (t1, r1) = run(tessl::qwen35_model::DecodeFusion::ALL);
    let mut worst = 0.0f64;
    for (k, (a, b)) in r1.iter().zip(&r0).enumerate() {
        worst = worst.max(rel32(a, b));
        assert!(
            rel32(a, b) <= 2e-2,
            "step {k}: fused logits differ by {:.3e}",
            rel32(a, b)
        );
    }
    let first_diff = t0.iter().zip(&t1).position(|(a, b)| a != b);
    eprintln!("real 2B bf16: {GREEDY} greedy tokens, first mismatch {first_diff:?}, worst logit rel err {worst:.3e}");
    eprintln!("unfused tokens {t0:?}\nfused   tokens {t1:?}");
    assert_eq!(first_diff, None, "greedy tokens diverged");
}

// ------------------------------------------------- decode, rows and answers ---

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen35_train")
}

fn tiny_config() -> Qwen35Config {
    Qwen35Config::from_config_file(&fixture().join("config.json")).unwrap()
}

/// Four layers (GDN, attention, GDN, attention) at the tiny model's widths,
/// with two GDN value heads per key head (the 4B's grouping) where the
/// fixture has one: the decode path's head repetition, and a layer order
/// longer than one of each.
fn grouped_config() -> Qwen35Config {
    let cfg = Qwen35Config {
        layers: vec![
            LayerKind::LinearAttention,
            LayerKind::FullAttention,
            LayerKind::LinearAttention,
            LayerKind::FullAttention,
        ],
        gdn: GdnProjLayout::new(1, 2, 128).unwrap(),
        attn: AttnProjLayout::new(2, 1, 256).unwrap(),
        ..tiny_config()
    };
    assert_eq!(cfg.vocab, 64);
    cfg
}

/// Deterministic ids below the tiny vocabulary of 64.
fn seq(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + 11) % 64).collect()
}

/// max |got - want| / max |want|, in f64.
fn rel32(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let peak = want.iter().fold(0.0f64, |m, &w| m.max(f64::from(w).abs()));
    let err = got
        .iter()
        .zip(want)
        .fold(0.0f64, |m, (&g, &w)| m.max((f64::from(g) - f64::from(w)).abs()));
    err / peak.max(f64::MIN_POSITIVE)
}

fn argmax32(row: &[f32]) -> usize {
    let wide: Vec<f64> = row.iter().map(|&x| f64::from(x)).collect();
    argmax(&wide)
}

/// The models the always-run tests cover: the fixture at both precisions
/// (with its packed bf16 head), the grouped tower at F32 (whose head is the
/// embedding itself) and the grouped random model at bf16 (with its packed head).
fn models(rt: &std::sync::Arc<GpuRuntime>) -> Vec<(&'static str, Qwen35Model)> {
    let st = SafeTensors::open(&fixture().join("model.safetensors")).unwrap();
    vec![
        (
            "fixture f32",
            Qwen35Model::load(rt, &st, "model.", tiny_config(), Precision::F32).unwrap(),
        ),
        (
            "fixture bf16",
            Qwen35Model::load(rt, &st, "model.", tiny_config(), Precision::Bf16).unwrap(),
        ),
        (
            "grouped f32",
            Qwen35Model::random_tower(rt, grouped_config(), Precision::F32, 7).unwrap(),
        ),
        (
            "grouped bf16",
            Qwen35Model::random(rt, grouped_config(), Precision::Bf16, 7).unwrap(),
        ),
    ]
}

fn bound(precision: Precision) -> f64 {
    match precision {
        Precision::F32 => 1e-5,
        Precision::Bf16 => 2e-2,
    }
}

/// The last row of `forward(ids)`'s logits.
fn forward_last(model: &Qwen35Model, ids: &[u32]) -> Vec<f32> {
    let v = model.config().vocab as usize;
    let all = model.forward(ids, false).unwrap().logits;
    all[(ids.len() - 1) * v..].to_vec()
}

/// `prefill(N)` and then three decode steps give `forward(N + k)`'s last
/// row at every k, from N = 1 (a conv history shorter than its kernel) past
/// the GDN chunk boundary (64). Three steps, because the conv state
/// alternates between two buffers and the attention suffix grows a slot per
/// step: one step cannot see a fault in either.
#[test]
fn prefill_then_decode_matches_forward_at_the_last_row() {
    const STEPS: u32 = 3;
    with_gpu(|rt| {
        for (name, model) in models(rt) {
            let b = bound(model.precision());
            let mut worst = 0.0f64;
            for n in [1usize, 2, 3, 5, 63, 64, 65, 70] {
                let ids = seq(n + STEPS as usize);
                let (mut dec, first) = model.prefill(&ids[..n], STEPS).unwrap();
                assert_eq!((dec.position(), dec.remaining()), (n as u32, STEPS));
                let mut got = vec![first];
                for k in 0..STEPS as usize {
                    got.push(dec.step(ids[n + k]).unwrap());
                }
                assert_eq!((dec.position(), dec.remaining()), (n as u32 + STEPS, 0));
                for (k, row) in got.iter().enumerate() {
                    let want = forward_last(&model, &ids[..n + k]);
                    let r = rel32(row, &want);
                    worst = worst.max(r);
                    assert!(r <= b, "{name}: prefill {n} + {k} decoded: rel err {r:.3e} > {b:.0e}");
                    if model.precision() == Precision::F32 {
                        assert_eq!(argmax32(row), argmax32(&want), "{name}: prefill {n} + {k}: top-1");
                    }
                }
            }
            eprintln!("{name}: decode vs forward, worst rel err {worst:.2e} (bound {b:.0e})");
        }
    });
}

/// `forward_rows` and `Staged::logits` return `forward`'s rows for the
/// positions chosen, in the order chosen, repeats included.
#[test]
fn chosen_logit_rows_are_forwards_rows() {
    with_gpu(|rt| {
        for (name, model) in models(rt) {
            let v = model.config().vocab as usize;
            for t in [1usize, 5, 70] {
                let ids = seq(t);
                let all = model.forward(&ids, true).unwrap();
                let row = |p: usize| &all.logits[p * v..(p + 1) * v];
                let picks: Vec<u32> = [t - 1, 0, t / 2, t - 1].iter().map(|&p| p as u32).collect();
                for (label, rows, want) in [
                    ("all", LogitRows::All, all.logits.clone()),
                    ("last", LogitRows::Last, row(t - 1).to_vec()),
                    (
                        "chosen",
                        LogitRows::Rows(&picks),
                        picks.iter().flat_map(|&p| row(p as usize).to_vec()).collect(),
                    ),
                ] {
                    let out = model.forward_rows(&ids, rows, true).unwrap();
                    assert_eq!(out.logits.len(), want.len(), "{name} t={t} {label}: row count");
                    let r = rel32(&out.logits, &want);
                    assert!(r <= 1e-5, "{name} t={t} {label}: rel err {r:.3e}");
                    // The trace does not depend on the rows chosen.
                    assert_eq!(out.trace.len(), all.trace.len());
                    for (a, b) in out.trace.iter().zip(&all.trace) {
                        assert!(
                            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                            "{name} {label}: trace"
                        );
                    }
                    let mut s = model.begin(&ids).unwrap();
                    s.advance_to(model.config().layers.len()).unwrap();
                    let staged = s.logits(rows).unwrap();
                    assert_eq!(
                        staged.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        out.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        "{name} t={t} {label}: Staged::logits vs forward_rows"
                    );
                }
                let none = model.forward_rows(&ids, LogitRows::Rows(&[]), false).unwrap();
                assert!(none.logits.is_empty());
            }
        }
    });
}

/// `Staged::score_answers` gives `forward`'s logits at the answer tokens, and
/// their log-softmax over the answers alone, on a full model and on a bf16
/// tower that has no head to run `forward` with.
#[test]
fn answer_scores_are_forwards_logits_at_the_answers() {
    let st = SafeTensors::open(&fixture().join("model.safetensors")).unwrap();
    let cfg = tiny_config();
    let n_layers = cfg.layers.len();
    let v = cfg.vocab as usize;
    let answers = [3u32, 17, 42, 63, 3];
    with_gpu(|rt| {
        for precision in [Precision::F32, Precision::Bf16] {
            let full = Qwen35Model::load(rt, &st, "model.", cfg.clone(), precision).unwrap();
            let tower = Qwen35Model::load_tower(rt, &st, "model.", cfg.clone(), precision).unwrap();
            let b = bound(precision);
            for t in [1usize, 9, 70] {
                let ids = seq(t);
                let logits = full.forward(&ids, false).unwrap().logits;
                let rows: Vec<u32> = [t - 1, 0, t - 1].iter().map(|&p| p as u32).collect();
                for model in [&full, &tower] {
                    let mut s = model.begin(&ids).unwrap();
                    s.advance_to(n_layers).unwrap();
                    let got = s.score_answers(&rows, &answers).unwrap();
                    assert_eq!(got.logits.len(), rows.len() * answers.len());
                    for (i, &p) in rows.iter().enumerate() {
                        let full_row = &logits[p as usize * v..(p as usize + 1) * v];
                        let want: Vec<f32> = answers.iter().map(|&a| full_row[a as usize]).collect();
                        let peak = full_row.iter().fold(0.0f64, |m, &x| m.max(f64::from(x).abs()));
                        let row = &got.logits[i * answers.len()..(i + 1) * answers.len()];
                        let err = row
                            .iter()
                            .zip(&want)
                            .fold(0.0f64, |m, (&g, &w)| m.max((f64::from(g) - f64::from(w)).abs()));
                        assert!(
                            err <= b * peak,
                            "{precision:?} t={t} row {p}: {err:.3e} vs peak {peak:.3e}"
                        );
                        let wide: Vec<f64> = want.iter().map(|&x| f64::from(x)).collect();
                        let want_lp = log_softmax(&wide);
                        let lp = &got.logprobs[i * answers.len()..(i + 1) * answers.len()];
                        for (g, w) in lp.iter().zip(&want_lp) {
                            assert!(
                                (f64::from(*g) - w).abs() <= b,
                                "{precision:?} t={t} row {p}: logprob {g} vs {w}"
                            );
                        }
                    }
                }
            }
        }
    });
}

/// Everything refused is refused before it changes anything: a session keeps
/// decoding after a refused step, and stays at its position.
#[test]
fn decode_and_row_refusals() {
    let st = SafeTensors::open(&fixture().join("model.safetensors")).unwrap();
    let cfg = tiny_config();
    let n_layers = cfg.layers.len();
    with_gpu(|rt| {
        let model = Qwen35Model::load(rt, &st, "model.", cfg.clone(), Precision::F32).unwrap();
        let ids = seq(6);
        assert!(model.prefill(&ids, 0).is_err(), "max_new 0");
        assert!(model.prefill(&[], 2).is_err(), "no tokens");
        assert!(model.prefill(&[cfg.vocab], 2).is_err(), "id past vocab");
        let tower = Qwen35Model::load_tower(rt, &st, "model.", cfg.clone(), Precision::Bf16).unwrap();
        let m = tower.prefill(&ids, 2).err().expect("a bf16 tower has no head");
        assert!(m.contains("load_tower"), "{m}");
        assert!(tower.forward_rows(&ids, LogitRows::Last, false).is_err());

        let (mut dec, _) = model.prefill(&ids[..4], 2).unwrap();
        assert!(dec.step(cfg.vocab).is_err(), "id past vocab");
        assert_eq!(dec.position(), 4, "a refused step must not move");
        // Still continues the sequence after the refusal.
        let got = dec.step(ids[4]).unwrap();
        assert!(rel32(&got, &forward_last(&model, &ids[..5])) <= 1e-5);
        dec.step(ids[5]).unwrap();
        let m = dec.step(ids[0]).unwrap_err();
        assert!(m.contains("max_new"), "{m}");
        assert_eq!((dec.position(), dec.remaining()), (6, 0));

        let mut s = model.begin(&ids).unwrap();
        s.advance_to(n_layers).unwrap();
        let m = s.logits(LogitRows::Rows(&[0, 6])).unwrap_err();
        assert!(m.contains("position 6 >= 6"), "{m}");
        assert!(model.forward_rows(&ids, LogitRows::Rows(&[6]), false).is_err());
        assert!(s.score_answers(&[6], &[1]).is_err(), "position past the sequence");
        assert!(s.score_answers(&[0], &[cfg.vocab]).is_err(), "answer past vocab");
        assert!(s.score_answers(&[0], &[]).is_err(), "no answers");
        assert!(s.score_answers(&[], &[1]).unwrap().logits.is_empty());
    });
}

/// `final_norm_f32` of `s`'s residual stream, read back.
fn final_norm_bits(
    rt: &std::sync::Arc<GpuRuntime>,
    model: &Qwen35Model,
    s: &tessl::qwen35_model::Staged<'_>,
) -> Vec<u32> {
    let out = rt
        .alloc_tensor_f32(&[s.tokens() as usize, model.config().hidden as usize])
        .unwrap();
    s.final_norm_f32(&out).unwrap();
    rt.synchronize().unwrap();
    out.buffer.read_f32().iter().map(|x| x.to_bits()).collect()
}

/// A random bf16 model has the packed LM head, so `forward` and `prefill`
/// run on it (the bench times them on random weights); `random_tower` is the
/// same weights without the head and still refuses both, and the two give the
/// same hidden states bit for bit.
#[test]
fn random_bf16_model_runs_forward_and_prefill() {
    with_gpu(|rt| {
        let cfg = grouped_config();
        let model = Qwen35Model::random(rt, cfg.clone(), Precision::Bf16, 7).unwrap();
        assert!(model.describe().contains("packed bf16 copy"), "{}", model.describe());
        let ids = seq(9);
        let v = cfg.vocab as usize;
        let fwd = model.forward_rows(&ids, LogitRows::Last, false).unwrap().logits;
        assert_eq!(fwd.len(), v);
        assert!(
            fwd.iter().all(|x| x.is_finite()) && fwd.iter().any(|&x| x != 0.0),
            "forward logits"
        );
        let (mut dec, first) = model.prefill(&ids, 2).unwrap();
        assert!(
            rel32(&first, &fwd) <= bound(Precision::Bf16),
            "prefill's last row is forward's"
        );
        for id in [3u32, 5] {
            let row = dec.step(id).unwrap();
            assert_eq!(row.len(), v);
            assert!(row.iter().all(|x| x.is_finite()), "decoded logits");
        }

        let tower = Qwen35Model::random_tower(rt, cfg, Precision::Bf16, 7).unwrap();
        let m = tower.prefill(&ids, 2).err().expect("a bf16 tower has no head");
        assert!(m.contains("random_tower"), "{m}");
        assert!(tower.forward(&ids, false).is_err());
        let (mut a, mut b) = (model.begin(&ids).unwrap(), tower.begin(&ids).unwrap());
        a.advance_to(4).unwrap();
        b.advance_to(4).unwrap();
        assert_eq!(final_norm_bits(rt, &model, &a), final_norm_bits(rt, &tower, &b));
    });
}

/// The GDN scan's column slice changes speed, not bits: a model told to run
/// `Cols32` returns the default's logits exactly, through `forward`.
#[test]
fn gdn_scan_slice_is_bit_identical_on_the_model() {
    with_gpu(|rt| {
        let ids = seq(70);
        let run = |slice: Option<GdnScanSlice>| {
            let m = Qwen35Model::random(rt, grouped_config(), Precision::Bf16, 7).unwrap();
            let m = match slice {
                Some(s) => m.with_gdn_scan_slice(s),
                None => m,
            };
            m.forward(&ids, false)
                .unwrap()
                .logits
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        };
        let default = run(None);
        assert_eq!(default, run(Some(GdnScanSlice::Cols16)), "Cols16 is the default");
        assert_eq!(default, run(Some(GdnScanSlice::Cols32)), "Cols32 changed bits");
    });
}

/// `Staged::encode_part` runs a layer's four parts as `advance_to` runs the
/// layer (the same code, in `LayerPart::ORDER`), and refuses a layer the model
/// does not have.
#[test]
fn encode_part_in_order_is_advance_to() {
    with_gpu(|rt| {
        let model = Qwen35Model::random(rt, grouped_config(), Precision::Bf16, 7).unwrap();
        let ids = seq(33);
        let n = model.config().layers.len();
        let mut whole = model.begin(&ids).unwrap();
        whole.advance_to(n).unwrap();
        let parts = model.begin(&ids).unwrap();
        for l in 0..n {
            for part in LayerPart::ORDER {
                parts.encode_part(l, part).unwrap();
            }
        }
        assert_eq!(parts.layers_done(), 0, "encode_part does not advance the session");
        assert_eq!(final_norm_bits(rt, &model, &whole), final_norm_bits(rt, &model, &parts));
        let m = parts.encode_part(n, LayerPart::Mlp).unwrap_err();
        assert!(m.contains("layer 4 of a model with 4"), "{m}");
    });
}

/// Adversarial: `encode_part` refuses a layer index at the extremes and a
/// session an earlier failed advance broke, before encoding anything.
#[test]
fn encode_part_refuses_extreme_layers_and_a_broken_session() {
    with_gpu(|rt| {
        let model = Qwen35Model::random(rt, grouped_config(), Precision::Bf16, 7).unwrap();
        let ids = seq(9);
        let s = model.begin(&ids).unwrap();
        for l in [usize::MAX, usize::MAX - 1, model.config().layers.len()] {
            let e = s.encode_part(l, LayerPart::Mixer).unwrap_err();
            assert!(e.contains("encode_part"), "{e}");
        }
        let mut broken = model.begin(&ids).unwrap();
        model.fail_layer_after_for_test(1);
        assert!(broken.advance_to(3).is_err());
        let _ = rt.take_dispatch_count();
        let e = broken.encode_part(0, LayerPart::InputNorm).unwrap_err();
        assert!(e.contains("earlier advance failed"), "{e}");
        assert_eq!(rt.take_dispatch_count(), 0, "a refused part encoded work");
    });
}

/// Adversarial: same seed is the same model, another seed is not, and the f32
/// `random` is `random_tower` bit for bit (its head is the embedding either way).
#[test]
fn random_is_seeded_and_f32_matches_the_tower() {
    with_gpu(|rt| {
        let ids = seq(9);
        let bits = |m: &Qwen35Model| -> Vec<u32> {
            m.forward(&ids, false)
                .unwrap()
                .logits
                .iter()
                .map(|x| x.to_bits())
                .collect()
        };
        let a = Qwen35Model::random(rt, grouped_config(), Precision::F32, 7).unwrap();
        let b = Qwen35Model::random_tower(rt, grouped_config(), Precision::F32, 7).unwrap();
        let c = Qwen35Model::random(rt, grouped_config(), Precision::F32, 8).unwrap();
        assert_eq!(bits(&a), bits(&b), "f32 random vs random_tower");
        assert_ne!(bits(&a), bits(&c), "seed ignored");
        let d = Qwen35Model::random(rt, grouped_config(), Precision::Bf16, 7).unwrap();
        let e = Qwen35Model::random(rt, grouped_config(), Precision::Bf16, 7).unwrap();
        assert_eq!(bits(&d), bits(&e), "bf16 not reproducible");
    });
}

/// Adversarial: the scan-slice knob reaches `prefill` and `begin`/`advance_to`
/// as well as `forward`, and a slice set before use survives repeated sessions.
#[test]
fn gdn_scan_slice_reaches_prefill_and_staged() {
    with_gpu(|rt| {
        let ids = seq(70);
        let m16 = Qwen35Model::random(rt, grouped_config(), Precision::Bf16, 7).unwrap();
        let m32 = Qwen35Model::random(rt, grouped_config(), Precision::Bf16, 7)
            .unwrap()
            .with_gdn_scan_slice(GdnScanSlice::Cols32);
        let first =
            |m: &Qwen35Model| -> Vec<u32> { m.prefill(&ids, 1).unwrap().1.iter().map(|x| x.to_bits()).collect() };
        assert_eq!(first(&m16), first(&m32), "prefill differs across slices");
        let n = m16.config().layers.len();
        let (mut a, mut b) = (m16.begin(&ids).unwrap(), m32.begin(&ids).unwrap());
        a.advance_to(n).unwrap();
        b.advance_to(n).unwrap();
        assert_eq!(final_norm_bits(rt, &m16, &a), final_norm_bits(rt, &m32, &b));
        let mut b2 = m32.begin(&ids).unwrap();
        b2.advance_to(n).unwrap();
        assert_eq!(final_norm_bits(rt, &m32, &b), final_norm_bits(rt, &m32, &b2));
    });
}

// ------------------------------------------------------------- hardening ---

/// A conv width the kernel is not compiled for (`conv1d_silu` takes 2..=8)
/// is refused with the config, not part way through a forward.
#[test]
fn conv_widths_the_kernel_lacks_are_refused_at_the_config() {
    let text = std::fs::read_to_string(fixture().join("config.json")).unwrap();
    for kw in [0u32, 1, 9, 64] {
        let bad = text.replace(
            "\"linear_conv_kernel_dim\": 4",
            &format!("\"linear_conv_kernel_dim\": {kw}"),
        );
        assert_ne!(bad, text);
        let m = Qwen35Config::from_config_json(&bad)
            .err()
            .unwrap_or_else(|| panic!("conv_kernel {kw} was accepted"));
        assert!(m.contains("conv_kernel"), "kw {kw}: {m}");
    }
    for kw in [2u32, 8] {
        let ok = text.replace(
            "\"linear_conv_kernel_dim\": 4",
            &format!("\"linear_conv_kernel_dim\": {kw}"),
        );
        Qwen35Config::from_config_json(&ok).unwrap();
    }
    with_gpu(|rt| {
        let cfg = Qwen35Config {
            conv_kernel: 9,
            ..tiny_config()
        };
        assert!(Qwen35Model::random_tower(rt, cfg, Precision::F32, 1).is_err());
    });
}

/// Weights written under a live session or staged prefill (write_parameters,
/// adamw_step) would leave it continuing from state the old weights made:
/// both refuse, before encoding anything, and a fresh prefill works.
#[test]
fn sessions_refuse_to_continue_across_a_weight_write() {
    let st = SafeTensors::open(&fixture().join("model.safetensors")).unwrap();
    let cfg = tiny_config();
    with_gpu(|rt| {
        let model = Qwen35Model::load(rt, &st, "model.", cfg.clone(), Precision::F32).unwrap();
        let ids = seq(6);
        let (mut dec, _) = model.prefill(&ids[..4], 2).unwrap();
        let mut staged = model.begin(&ids).unwrap();
        staged.advance_to(1).unwrap();
        let table = model.parameter_table().unwrap();
        let values: Vec<tessl::Tensor> = table
            .iter()
            .map(|i| rt.alloc_tensor_f32(&i.storage_shape()).unwrap())
            .collect();
        model.read_parameters(&values).unwrap();
        model.write_parameters(&values).unwrap();
        let _ = rt.take_dispatch_count();
        let m = dec.step(ids[4]).unwrap_err();
        assert!(m.contains("parameters were written"), "{m}");
        assert_eq!(dec.position(), 4);
        let m = staged.advance_to(2).unwrap_err();
        assert!(m.contains("parameters were written"), "{m}");
        assert!(staged.logits(LogitRows::Last).is_err());
        assert!(staged.score_answers(&[0], &[1]).is_err());
        let out = rt.alloc_tensor_f32(&[6, cfg.hidden as usize]).unwrap();
        assert!(staged.final_norm_f32(&out).is_err());
        assert_eq!(rt.take_dispatch_count(), 0, "a refused call encoded work");
        let (mut dec, _) = model.prefill(&ids[..4], 2).unwrap();
        let got = dec.step(ids[4]).unwrap();
        assert!(rel32(&got, &forward_last(&model, &ids[..5])) <= 1e-5);
    });
}

/// A prefill whose kept state would not fit the device's recommended working
/// set is refused before any GPU work, as a training step is.
#[test]
fn a_prefill_over_the_working_set_is_refused_before_it_runs() {
    let st = SafeTensors::open(&fixture().join("model.safetensors")).unwrap();
    with_gpu(|rt| {
        let model = Qwen35Model::load(rt, &st, "model.", tiny_config(), Precision::F32).unwrap();
        let ids = seq(4);
        rt.set_recommended_working_set_for_test(rt.current_allocated_bytes() + (1 << 20));
        let _ = rt.take_dispatch_count();
        // 8M suffix slots of one KV head of 256 f32 K and V: 16 GiB.
        let m = model
            .prefill(&ids, 8 << 20)
            .err()
            .expect("an oversized prefill was accepted");
        assert!(m.contains("working set"), "{m}");
        assert_eq!(rt.take_dispatch_count(), 0, "the refused prefill encoded work");
        model.prefill(&ids, 4).expect("a prefill that fits still runs");
    });
}

/// The bytes a refusal names ("needs N B on top of the H B allocated").
fn refused_need(msg: &str) -> u64 {
    let head = &msg[..msg
        .find(" B on top of")
        .unwrap_or_else(|| panic!("not a working-set refusal: {msg}"))];
    let digits: String = head
        .chars()
        .rev()
        .take_while(char::is_ascii_digit)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    digits.parse().unwrap_or_else(|_| panic!("no byte count in {msg}"))
}

/// The pre-flight counts what the prefill allocates, not only what the
/// session keeps: its activations for every token (with the GDN workspace),
/// the decode activations and the logits. A limit that admits a one-token
/// prompt with the same K/V capacity refuses a 4096-token prompt before any
/// GPU work; `forward` and `begin` are refused on their activations alone.
#[test]
fn a_prefill_counts_its_own_activations_against_the_working_set() {
    let st = SafeTensors::open(&fixture().join("model.safetensors")).unwrap();
    with_gpu(|rt| {
        let model = Qwen35Model::load(rt, &st, "model.", tiny_config(), Precision::F32).unwrap();
        let (long, max_new) = (4096usize, 4u32);
        let ids = seq(long);
        let refuse = |limit_over: u64, f: &dyn Fn() -> Result<(), String>| {
            rt.set_recommended_working_set_for_test(rt.current_allocated_bytes() + limit_over);
            let _ = rt.take_dispatch_count();
            f()
        };
        // What a session of the same K/V capacity needs at one token, from
        // the refusal's own figure.
        let small = refuse(0, &|| model.prefill(&ids[..1], max_new + long as u32 - 1).map(|_| ()))
            .expect_err("a zero limit admitted a prefill");
        let kept = refused_need(&small);
        let margin = 1 << 20;
        let m = refuse(kept + margin, &|| model.prefill(&ids, max_new).map(|_| ()))
            .expect_err("a prefill whose activations do not fit was accepted");
        assert!(m.contains("working set") && m.contains("Qwen35Model::prefill"), "{m}");
        assert!(
            refused_need(&m) > kept + margin,
            "the activations of 4096 tokens were not counted: {m}"
        );
        assert_eq!(rt.take_dispatch_count(), 0, "the refused prefill encoded work");
        // The same limit still admits the small session: the figure is not inflated.
        refuse(kept + margin, &|| {
            model.prefill(&ids[..1], max_new + long as u32 - 1).map(|_| ())
        })
        .expect("a prefill that fits was refused");

        for (what, run) in [
            (
                "forward",
                &(|| model.forward(&ids, false).map(|_| ())) as &dyn Fn() -> Result<(), String>,
            ),
            ("begin", &|| model.begin(&ids).map(|_| ())),
        ] {
            let m = refuse(margin, run).expect_err("an oversized forward was accepted");
            assert!(
                m.contains("working set") && m.contains(&format!("Qwen35Model::{what}")),
                "{m}"
            );
            assert_eq!(rt.take_dispatch_count(), 0, "the refused {what} encoded work");
        }
        rt.set_recommended_working_set_for_test(u64::MAX / 2);
        model.forward(&ids[..8], false).expect("a forward that fits still runs");
    });
}

// ---------------------------------------------------------------- stress ---

/// A tiny deterministic generator (splitmix64) for the randomized shapes.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[(self.next() % from.len() as u64) as usize]
    }

    fn below(&mut self, n: u32) -> u32 {
        (self.next() % u64::from(n)) as u32
    }
}

/// A random Qwen3.5 shape the kernels are compiled for: 1..=5 layers in any
/// order, grouped GDN and attention heads, every conv width, value dims and
/// rotary widths across their range.
fn random_config(r: &mut Rng) -> Qwen35Config {
    let n_layers = 1 + r.below(5) as usize;
    let layers = (0..n_layers)
        .map(|_| {
            if r.below(2) == 0 {
                LayerKind::LinearAttention
            } else {
                LayerKind::FullAttention
            }
        })
        .collect();
    let k_heads = r.pick(&[1u32, 2]);
    let q_heads = r.pick(&[1u32, 2, 4]);
    let kv_heads = r.pick(&[1u32, 2].map(|d| (q_heads / d).max(1)));
    Qwen35Config {
        hidden: r.pick(&[32u32, 64, 128]),
        intermediate: r.pick(&[64u32, 128, 192]),
        vocab: r.pick(&[17u32, 64, 100]),
        layers,
        gdn: GdnProjLayout::new(k_heads, k_heads * r.pick(&[1u32, 2]), r.pick(&[32u32, 64, 128])).unwrap(),
        conv_kernel: 2 + r.below(7),
        attn: AttnProjLayout::new(q_heads, kv_heads, 256).unwrap(),
        rotary_dim: r.pick(&[2u32, 64, 128, 256]),
        rope_theta: r.pick(&[1e4f32, 1e7]),
        rms_norm_eps: 1e-6,
        tie_word_embeddings: true,
    }
}

/// `row` matches `want` within `bound`, and has its top-1 token unless the
/// top two of `want` are closer than the bound allows telling apart.
fn check_row(label: &str, row: &[f32], want: &[f32], bound: f64) -> f64 {
    let r = rel32(row, want);
    assert!(r <= bound, "{label}: rel err {r:.3e} > {bound:.0e}");
    let peak = want.iter().fold(0.0f64, |m, &w| m.max(f64::from(w).abs()));
    let mut sorted: Vec<f64> = want.iter().map(|&x| f64::from(x)).collect();
    sorted.sort_by(|a, b| b.total_cmp(a));
    if sorted.len() < 2 || sorted[0] - sorted[1] > 2.0 * bound * peak {
        assert_eq!(argmax32(row), argmax32(want), "{label}: top-1");
    }
    r
}

/// Decode against the forward on 40 random F32 shapes, prompts of 1..=150
/// tokens and 1..=6 steps, with the runtime's encoding synchronous and then
/// asynchronous (one command buffer until a wait, so every buffer a call
/// allocates and drops must outlive the work that reads it). Bound: the
/// decode test's F32 1e-5.
#[test]
fn stress_decode_matches_forward_on_random_shapes() {
    let mut r = Rng(0x51ce_d00d);
    // (shape, prompt tokens, steps, weight seed)
    type Case = (Qwen35Config, usize, u32, u64);
    let cases: Vec<Case> = (0..40)
        .map(|_| {
            let cfg = random_config(&mut r);
            let n = 1 + r.below(150) as usize;
            (cfg, n, 1 + r.below(6), r.next())
        })
        .collect();
    // The seed must reach what the sweep claims to cover.
    let covered = |f: &dyn Fn(&Case) -> bool| cases.iter().any(f);
    for kw in qwen35::CONV_KERNEL_WIDTHS {
        assert!(
            covered(&|c| c.0.conv_kernel == kw && c.0.layers.contains(&LayerKind::LinearAttention)),
            "conv {kw}"
        );
    }
    assert!(covered(
        &|c| c.0.gdn.v_heads() > c.0.gdn.k_heads() && c.0.layers.contains(&LayerKind::LinearAttention)
    ));
    assert!(covered(
        &|c| c.0.attn.q_heads() > c.0.attn.kv_heads() && c.0.layers.contains(&LayerKind::FullAttention)
    ));
    assert!(covered(&|c| c.0.layers.len() >= 4 && c.1 > 64));
    assert!(covered(&|c| c.1 < c.0.conv_kernel as usize - 1));
    for async_encode in [false, true] {
        with_gpu(|rt| {
            rt.set_async_encode(async_encode).unwrap();
            let mut worst = 0.0f64;
            for (i, (cfg, n, steps, seed)) in cases.iter().enumerate() {
                let label = format!("case {i} (async {async_encode}, n {n}, steps {steps}, {cfg:?})");
                let model = Qwen35Model::random_tower(rt, cfg.clone(), Precision::F32, *seed).unwrap();
                let v = cfg.vocab;
                let ids: Vec<u32> = (0..*n as u32 + steps).map(|j| (j * 31 + *seed as u32) % v).collect();
                let (mut dec, first) = model.prefill(&ids[..*n], *steps).unwrap();
                worst = worst.max(check_row(&label, &first, &forward_last(&model, &ids[..*n]), 1e-5));
                for k in 0..*steps as usize {
                    let got = dec.step(ids[n + k]).unwrap();
                    let want = forward_last(&model, &ids[..n + k + 1]);
                    worst = worst.max(check_row(&format!("{label} step {k}"), &got, &want, 1e-5));
                }
                assert_eq!(dec.remaining(), 0);
            }
            eprintln!("async {async_encode}: 40 random shapes, worst rel err {worst:.2e}");
            rt.set_async_encode(false).unwrap();
        });
    }
}

/// 140 tokens decoded after a one-token prompt, past two GDN chunk
/// boundaries of the forward it is compared with, at both precisions: a
/// state that drifts, or a suffix slot that wraps, shows up as the steps go.
#[test]
fn stress_long_decode_stays_on_the_forward() {
    const STEPS: u32 = 140;
    let st = SafeTensors::open(&fixture().join("model.safetensors")).unwrap();
    with_gpu(|rt| {
        for precision in [Precision::F32, Precision::Bf16] {
            let model = Qwen35Model::load(rt, &st, "model.", tiny_config(), precision).unwrap();
            let ids = seq(1 + STEPS as usize);
            let (mut dec, _) = model.prefill(&ids[..1], STEPS).unwrap();
            let mut worst = 0.0f64;
            for k in 0..STEPS as usize {
                let got = dec.step(ids[1 + k]).unwrap();
                let want = forward_last(&model, &ids[..k + 2]);
                worst = worst.max(check_row(
                    &format!("{precision:?} step {k}"),
                    &got,
                    &want,
                    bound(precision),
                ));
            }
            assert!(dec.step(ids[0]).is_err(), "past max_new");
            eprintln!("{precision:?}: {STEPS} steps, worst rel err {worst:.2e}");
        }
    });
}

/// Three sessions of one model decoded in turn, the forward oracle and a
/// dropped session churning the buffer pool between their steps, under async
/// encode: no session's state may leak into another's, and none may read a
/// buffer the pool handed elsewhere.
#[test]
fn stress_interleaved_sessions_keep_their_own_state() {
    let st = SafeTensors::open(&fixture().join("model.safetensors")).unwrap();
    with_gpu(|rt| {
        rt.set_async_encode(true).unwrap();
        let model = Qwen35Model::load(rt, &st, "model.", tiny_config(), Precision::F32).unwrap();
        let prompts: [Vec<u32>; 3] = [seq(80), seq(3).iter().map(|x| 63 - x).collect(), seq(65)];
        let mut sessions: Vec<_> = prompts
            .iter()
            .map(|p| (p.clone(), model.prefill(p, 12).unwrap().0))
            .collect();
        for k in 0..12u32 {
            for (s, (ids, dec)) in sessions.iter_mut().enumerate() {
                let id = (k * 7 + s as u32 * 13) % 64;
                let got = dec.step(id).unwrap();
                ids.push(id);
                check_row(&format!("session {s} step {k}"), &got, &forward_last(&model, ids), 1e-5);
                // Churn: a session made and dropped, and a forward of another length.
                drop(model.prefill(&seq(1 + (k as usize * 5) % 70), 3).unwrap());
                model.forward(&seq(1 + k as usize), false).unwrap();
            }
        }
        rt.set_async_encode(false).unwrap();
    });
}

/// Switching the runtime to relaxed-f32 GEMMs under an F32 session refuses
/// its steps without breaking it, and switching back continues the sequence.
#[test]
fn stress_relaxed_precision_mid_session_is_refused_not_fatal() {
    let st = SafeTensors::open(&fixture().join("model.safetensors")).unwrap();
    with_gpu(|rt| {
        let model = Qwen35Model::load(rt, &st, "model.", tiny_config(), Precision::F32).unwrap();
        let ids = seq(10);
        let (mut dec, _) = model.prefill(&ids[..7], 3).unwrap();
        rt.set_relaxed_precision(true);
        let _ = rt.take_dispatch_count();
        let m = dec.step(ids[7]).unwrap_err();
        assert!(m.contains("relaxed precision"), "{m}");
        assert_eq!(rt.take_dispatch_count(), 0);
        rt.set_relaxed_precision(false);
        for k in 7..10 {
            let got = dec.step(ids[k]).unwrap();
            check_row(&format!("step {k}"), &got, &forward_last(&model, &ids[..=k]), 1e-5);
        }
    });
}

/// A step that fails after the first layer leaves the position where it was
/// and poisons the session for good: the next step is refused before any work.
#[test]
fn decode_step_failing_part_way_poisons_the_session() {
    let st = SafeTensors::open(&fixture().join("model.safetensors")).unwrap();
    with_gpu(|rt| {
        let model = Qwen35Model::load(rt, &st, "model.", tiny_config(), Precision::F32).unwrap();
        let ids = seq(10);
        let (mut dec, _) = model.prefill(&ids[..7], 3).unwrap();
        dec.step(ids[7]).unwrap();
        let at = dec.position();
        model.fail_layer_after_for_test(1);
        let e = dec.step(ids[8]).unwrap_err();
        assert!(e.contains("injected fault"), "{e}");
        assert_eq!(dec.position(), at, "a failed step does not advance");
        let _ = rt.take_dispatch_count();
        let e = dec.step(ids[8]).unwrap_err();
        assert!(e.contains("earlier step failed"), "{e}");
        assert_eq!(rt.take_dispatch_count(), 0, "the refused step encoded work");
        assert_eq!(dec.position(), at);
    });
}

/// A step whose logits cannot be read back after its layers ran does not
/// advance the session: `position()` stays where it was (the token's logits
/// were lost, so counting it decoded would skip it), and the session is
/// poisoned, since its layers' state moved on.
#[test]
fn decode_step_failing_to_read_its_logits_does_not_advance() {
    let st = SafeTensors::open(&fixture().join("model.safetensors")).unwrap();
    with_gpu(|rt| {
        let model = Qwen35Model::load(rt, &st, "model.", tiny_config(), Precision::F32).unwrap();
        let ids = seq(10);
        let (mut dec, _) = model.prefill(&ids[..7], 3).unwrap();
        dec.step(ids[7]).unwrap();
        let at = (dec.position(), dec.remaining());
        model.fail_host_read_after_for_test(0);
        let e = dec.step(ids[8]).unwrap_err();
        assert!(e.contains("injected fault"), "{e}");
        assert_eq!(
            (dec.position(), dec.remaining()),
            at,
            "a failed read advanced the session"
        );
        let _ = rt.take_dispatch_count();
        let e = dec.step(ids[8]).unwrap_err();
        assert!(e.contains("earlier step failed"), "{e}");
        assert_eq!(rt.take_dispatch_count(), 0, "the refused step encoded work");
    });
}

/// Hostile but valid row and answer selections: the last token id, one row
/// asked for a thousand times, the largest answer set, and one past it.
#[test]
fn stress_hostile_rows_and_answers() {
    let st = SafeTensors::open(&fixture().join("model.safetensors")).unwrap();
    let cfg = tiny_config();
    let v = cfg.vocab as usize;
    with_gpu(|rt| {
        let model = Qwen35Model::load(rt, &st, "model.", cfg.clone(), Precision::F32).unwrap();
        let ids = vec![cfg.vocab - 1; 9];
        let all = model.forward(&ids, false).unwrap().logits;
        let rows = vec![8u32; 1000];
        let got = model.forward_rows(&ids, LogitRows::Rows(&rows), false).unwrap().logits;
        assert_eq!(got.len(), 1000 * v);
        for chunk in got.chunks(v) {
            assert!(rel32(chunk, &all[8 * v..]) <= 1e-5);
        }
        let mut s = model.begin(&ids).unwrap();
        s.advance_to(cfg.layers.len()).unwrap();
        let max = qwen35::MAX_ANSWERS as usize;
        let answers: Vec<u32> = (0..max as u32).map(|i| i % cfg.vocab).collect();
        let scores = s.score_answers(&[8, 0], &answers).unwrap();
        assert_eq!(scores.logits.len(), 2 * max);
        assert!(scores.logits.iter().chain(&scores.logprobs).all(|x| x.is_finite()));
        for (i, &a) in answers.iter().enumerate().take(v) {
            let w = all[8 * v + a as usize];
            assert!((scores.logits[i] - w).abs() <= 1e-5 * w.abs().max(1.0), "answer {a}");
        }
        let too_many = vec![0u32; max + 1];
        assert!(s.score_answers(&[0], &too_many).is_err());
    });
}

/// Attention heads that do not group (query heads not a multiple of the KV
/// heads) are refused with the config, not by attention part way through a
/// forward.
#[test]
fn ungrouped_attention_heads_are_refused_at_the_config() {
    let text = std::fs::read_to_string(fixture().join("config.json")).unwrap();
    let bad = text
        .replace("\"num_attention_heads\": 2", "\"num_attention_heads\": 3")
        .replace("\"num_key_value_heads\": 1", "\"num_key_value_heads\": 2");
    let m = Qwen35Config::from_config_json(&bad).expect_err("3 query over 2 KV heads was accepted");
    assert!(m.contains("num_key_value_heads") || m.contains("kv_heads"), "{m}");
    with_gpu(|rt| {
        let cfg = Qwen35Config {
            attn: AttnProjLayout::new(3, 2, 256).unwrap(),
            ..tiny_config()
        };
        assert!(Qwen35Model::random_tower(rt, cfg, Precision::F32, 1).is_err());
    });
}

/// What `forward_rows`, `prefill` and `score_answers` can tell is wrong from
/// their arguments is refused before the forward runs: no dispatch at all.
#[test]
fn argument_refusals_encode_nothing() {
    let st = SafeTensors::open(&fixture().join("model.safetensors")).unwrap();
    let cfg = tiny_config();
    with_gpu(|rt| {
        let model = Qwen35Model::load(rt, &st, "model.", cfg.clone(), Precision::F32).unwrap();
        let ids = seq(5);
        let _ = rt.take_dispatch_count();
        assert!(model.forward_rows(&ids, LogitRows::Rows(&[1, 5]), false).is_err());
        assert_eq!(rt.take_dispatch_count(), 0, "forward_rows ran before refusing a row");
        let mut s = model.begin(&ids).unwrap();
        s.advance_to(cfg.layers.len()).unwrap();
        let before = rt.current_allocated_bytes();
        let huge = vec![0u32; qwen35::MAX_ANSWERS as usize + 1];
        let m = s
            .score_answers(&vec![0u32; 1 << 16], &huge)
            .err()
            .expect("4097 answers were accepted");
        assert!(m.contains("answers"), "{m}");
        assert!(
            rt.current_allocated_bytes() <= before,
            "score_answers allocated before refusing"
        );
    });
}

// ------------------------------------------ unread tensors and config keys ---

/// A checkpoint tensor: name, safetensors dtype name, shape, bytes.
type Entry = (String, String, Vec<usize>, Vec<u8>);

/// Every tensor of `st`, in name order.
fn entries_of(st: &SafeTensors) -> Vec<Entry> {
    st.names()
        .map(|name| {
            let (info, bytes) = st.read_raw(name).unwrap();
            let dtype = format!("{:?}", info.dtype).to_uppercase();
            assert!(dtype == "F32" || dtype == "BF16", "{name}: fixture dtype {dtype}");
            (name.to_string(), dtype, info.shape_usize(), bytes)
        })
        .collect()
}

/// The bytes of a `.safetensors` file holding `entries` in the order given.
fn safetensors_bytes(entries: &[Entry]) -> Vec<u8> {
    let (mut header, mut data) = (String::from("{"), Vec::new());
    for (i, (name, dtype, shape, bytes)) in entries.iter().enumerate() {
        let dims: Vec<String> = shape.iter().map(usize::to_string).collect();
        header += &format!(
            "{}\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            if i > 0 { "," } else { "" },
            dims.join(","),
            data.len(),
            data.len() + bytes.len()
        );
        data.extend_from_slice(bytes);
    }
    header.push('}');
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&data);
    out
}

fn checkpoint_of(entries: &[Entry]) -> SafeTensors<'static> {
    SafeTensors::from_bytes_named("qwen35 loader test", safetensors_bytes(entries)).unwrap()
}

/// `st`'s tensors plus `extra` `(name, shape)` F32 zeros, as a checkpoint.
fn checkpoint_with(st: &SafeTensors, extra: &[(&str, &[usize])]) -> SafeTensors<'static> {
    let mut entries = entries_of(st);
    for &(name, shape) in extra {
        let n: usize = shape.iter().product();
        entries.push((name.to_string(), "F32".into(), shape.to_vec(), vec![0u8; n * 4]));
    }
    checkpoint_of(&entries)
}

/// A tensor under the prefix the model never reads is refused by name, for
/// each way it can arise: a layer past the config's stack (a config shorter
/// than the checkpoint), a projection bias, an extra norm. Tensors outside
/// the prefix are not the loader's business.
#[test]
fn tensors_the_model_never_reads_are_refused_by_name() {
    let st = SafeTensors::open(&fixture().join("model.safetensors")).unwrap();
    let full = tiny_config();
    let shorter = Qwen35Config {
        layers: vec![LayerKind::LinearAttention],
        ..tiny_config()
    };
    with_gpu(|rt| {
        // The unmodified checkpoint loads.
        Qwen35Model::load(rt, &st, "model.", full.clone(), Precision::F32).unwrap();

        // (a) Fewer layers than the checkpoint: layer 1 is dropped unless refused.
        let m = Qwen35Model::load(rt, &st, "model.", shorter, Precision::F32)
            .err()
            .expect("a config with fewer layers than the checkpoint loaded");
        assert!(m.contains("model.layers.1."), "{m}");

        // (b) A stray bias, an extra norm, an extra layer's tensor.
        for stray in [
            "model.layers.1.self_attn.q_proj.bias",
            "model.layers.0.linear_attn.extra_norm.weight",
            "model.layers.2.mlp.up_proj.weight",
        ] {
            let bad = checkpoint_with(&st, &[(stray, &[4])]);
            for precision in [Precision::F32, Precision::Bf16] {
                let m = Qwen35Model::load(rt, &bad, "model.", full.clone(), precision)
                    .err()
                    .unwrap_or_else(|| panic!("{stray}: loaded at {precision:?}"));
                assert!(m.contains(stray), "{stray}: error does not name it: {m}");
            }
            let m = Qwen35Model::load_tower(rt, &bad, "model.", full.clone(), Precision::F32)
                .err()
                .unwrap_or_else(|| panic!("{stray}: load_tower accepted it"));
            assert!(m.contains(stray), "{stray}: load_tower error does not name it: {m}");
        }

        // Outside the prefix: the visual tower and `mtp.` ride along.
        let ok = checkpoint_with(&st, &[("visual.blocks.0.attn.qkv.bias", &[4]), ("mtp.fc.weight", &[4])]);
        Qwen35Model::load(rt, &ok, "model.", full, Precision::F32).unwrap();
    });
}

fn with_key(text: &str, key_line: &str) -> String {
    let anchor = "\"head_dim\": 256,";
    assert!(text.contains(anchor));
    text.replacen(anchor, &format!("{anchor}\n {key_line},"), 1)
}

/// `mamba_ssm_dtype` is accepted absent or `"float32"` (transformers casts
/// the GDN rules to float32 unconditionally) and refused, by name, otherwise.
#[test]
fn mamba_ssm_dtype_other_than_float32_is_refused_at_the_config() {
    let text = std::fs::read_to_string(fixture().join("config.json")).unwrap();
    assert!(!text.contains("mamba_ssm_dtype"));
    Qwen35Config::from_config_json(&text).expect("an absent mamba_ssm_dtype is float32");
    Qwen35Config::from_config_json(&with_key(&text, "\"mamba_ssm_dtype\": \"float32\"")).unwrap();
    for bad in ["\"bfloat16\"", "\"float16\"", "\"\"", "1", "null"] {
        let m = Qwen35Config::from_config_json(&with_key(&text, &format!("\"mamba_ssm_dtype\": {bad}")))
            .err()
            .unwrap_or_else(|| panic!("mamba_ssm_dtype {bad} was accepted"));
        assert!(m.contains("mamba_ssm_dtype"), "{bad}: {m}");
    }
}

/// `attention_dropout` is accepted only as 0 (the fixture carries 0.0).
#[test]
fn nonzero_attention_dropout_is_refused_at_the_config() {
    let text = std::fs::read_to_string(fixture().join("config.json")).unwrap();
    assert!(text.contains("\"attention_dropout\": 0.0,"));
    for bad in ["0.1", "1e-9", "1", "-0.5", "\"0.0\"", "null"] {
        let t = text.replace("\"attention_dropout\": 0.0,", &format!("\"attention_dropout\": {bad},"));
        let m = Qwen35Config::from_config_json(&t)
            .err()
            .unwrap_or_else(|| panic!("attention_dropout {bad} was accepted"));
        assert!(m.contains("attention_dropout"), "{bad}: {m}");
    }
    let t = text.replace("\"attention_dropout\": 0.0,", "");
    Qwen35Config::from_config_json(&t).expect("an absent attention_dropout is 0");
}

/// The real 2B's `config.json` (text_config with `mamba_ssm_dtype: float32`
/// and `attention_dropout: 0.0`) still loads.
#[test]
fn the_real_2b_config_shape_still_loads() {
    let text = r#"{"model_type":"qwen3_5","tie_word_embeddings":true,"text_config":{
        "attention_bias":false,"attention_dropout":0.0,"attn_output_gate":true,"dtype":"bfloat16",
        "full_attention_interval":4,"head_dim":256,"hidden_act":"silu","hidden_size":2048,
        "intermediate_size":6144,"linear_conv_kernel_dim":4,"linear_key_head_dim":128,
        "linear_num_key_heads":16,"linear_num_value_heads":16,"linear_value_head_dim":128,
        "mlp_only_layers":[],"mtp_num_hidden_layers":1,"num_attention_heads":8,"num_hidden_layers":24,
        "num_key_value_heads":2,"rms_norm_eps":1e-06,"tie_word_embeddings":true,"vocab_size":248320,
        "mamba_ssm_dtype":"float32","rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],
        "rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}}}"#;
    let cfg = Qwen35Config::from_config_json(text).unwrap();
    assert_eq!(cfg.layers.len(), 24);
}

/// A per-entry host write moves the generation too: the session and the
/// staged prefill from before it refuse, naming the write API, before
/// encoding anything.
#[test]
fn sessions_refuse_to_continue_across_a_per_entry_host_write() {
    let st = SafeTensors::open(&fixture().join("model.safetensors")).unwrap();
    let cfg = tiny_config();
    with_gpu(|rt| {
        let model = Qwen35Model::load(rt, &st, "model.", cfg.clone(), Precision::F32).unwrap();
        let ids = seq(6);
        let (mut dec, _) = model.prefill(&ids[..4], 2).unwrap();
        let mut staged = model.begin(&ids).unwrap();
        staged.advance_to(1).unwrap();
        let table = model.parameter_table().unwrap();
        let last = table.len() - 1;
        let mut v = vec![0.0f32; table[last].shape.iter().product()];
        model.read_parameter_host(last, &mut v).unwrap();
        model.write_parameter_host(last, &v).unwrap();
        let _ = rt.take_dispatch_count();
        let m = dec.step(ids[4]).unwrap_err();
        assert!(
            m.contains("parameters were written") && m.contains("write_parameter_host"),
            "{m}"
        );
        let m = staged.advance_to(2).unwrap_err();
        assert!(
            m.contains("parameters were written") && m.contains("write_parameter_host"),
            "{m}"
        );
        let m = staged.logits(LogitRows::Last).unwrap_err();
        assert!(m.contains("write_parameter_host"), "{m}");
        let m = staged.score_answers(&[0], &[1]).err().expect("score_answers ran");
        assert!(m.contains("write_parameter_host"), "{m}");
        assert_eq!(rt.take_dispatch_count(), 0, "a refused call encoded work");
        let (mut dec, _) = model.prefill(&ids[..4], 2).unwrap();
        dec.step(ids[4]).unwrap();
    });
}

// ------------------------------------------------------------ untied head ---

/// `make_train_fixture.py tiny --untied`: the tiny model with
/// `tie_word_embeddings: false`, a separate `lm_head.weight` at the
/// checkpoint root, and transformers' float32 logits (`logits.npy`).
fn untied_fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen35_train_untied")
}

fn untied_config() -> Qwen35Config {
    let cfg = Qwen35Config::from_config_file(&untied_fixture().join("config.json")).unwrap();
    assert!(!cfg.tie_word_embeddings);
    cfg
}

fn untied_ids() -> Vec<u32> {
    let a = read_npy(&untied_fixture().join("ids.npy")).unwrap();
    a.i64_slice().unwrap().iter().map(|&x| x as u32).collect()
}

fn untied_logits() -> Vec<f32> {
    let a = read_npy(&untied_fixture().join("logits.npy")).unwrap();
    assert_eq!(a.shape, [untied_ids().len(), 64]);
    a.f32_slice().unwrap().to_vec()
}

fn untied_checkpoint() -> SafeTensors<'static> {
    SafeTensors::open(&untied_fixture().join("model.safetensors")).unwrap()
}

/// An untied checkpoint's logits are transformers' (f32 to the existing
/// bound, bf16 to its own), through the head GEMM over `lm_head.weight`, not
/// the embedding: the fixture's head and embedding differ everywhere.
#[test]
fn untied_forward_matches_transformers_logits() {
    let st = untied_checkpoint();
    let ids = untied_ids();
    let want: Vec<f32> = untied_logits();
    with_gpu(|rt| {
        for precision in [Precision::F32, Precision::Bf16] {
            let model = Qwen35Model::load(rt, &st, "model.", untied_config(), precision).unwrap();
            let got = model.forward(&ids, false).unwrap().logits;
            let r = rel32(&got, &want);
            let b = bound(precision);
            eprintln!("untied {precision:?}: logits rel err {r:.3e} (bound {b:.0e})");
            assert!(r <= b, "untied {precision:?}: logits rel err {r:.3e} > {b:.0e}");
            assert!(
                model.describe().contains(match precision {
                    Precision::F32 => "untied",
                    Precision::Bf16 => "packed bf16 copy",
                }),
                "{}",
                model.describe()
            );
        }
    });
}

/// Every head consumer reads `lm_head.weight`: prefill then decode (the
/// decode step's head), chosen rows, `Staged::logits`, and `score_answers`
/// on a full model and on a tower, each against `forward`'s transformers-
/// checked logits.
#[test]
fn untied_decode_rows_and_answers_use_the_own_head() {
    let st = untied_checkpoint();
    let ids = untied_ids();
    let want = untied_logits();
    let (v, t) = (64usize, ids.len());
    let n_layers = untied_config().layers.len();
    let answers = [3u32, 17, 42, 63];
    with_gpu(|rt| {
        for precision in [Precision::F32, Precision::Bf16] {
            let b = bound(precision);
            let model = Qwen35Model::load(rt, &st, "model.", untied_config(), precision).unwrap();
            let tower = Qwen35Model::load_tower(rt, &st, "model.", untied_config(), precision).unwrap();
            // prefill N, then decode: the last row of forward(N + k).
            let n = t - 3;
            let (mut dec, first) = model.prefill(&ids[..n], 3).unwrap();
            let mut got = vec![first];
            for k in 0..3 {
                got.push(dec.step(ids[n + k]).unwrap());
            }
            for (k, row) in got.iter().enumerate() {
                let p = n + k - 1;
                let r = rel32(row, &want[p * v..(p + 1) * v]);
                assert!(r <= b, "untied {precision:?}: decoded {k}: rel err {r:.3e} > {b:.0e}");
            }
            // chosen rows and Staged::logits.
            let picks = [t as u32 - 1, 0, 30];
            let rows = model.forward_rows(&ids, LogitRows::Rows(&picks), false).unwrap().logits;
            let expect: Vec<f32> = picks
                .iter()
                .flat_map(|&p| want[p as usize * v..(p as usize + 1) * v].to_vec())
                .collect();
            let r = rel32(&rows, &expect);
            assert!(r <= b, "untied {precision:?}: forward_rows rel err {r:.3e}");
            let mut s = model.begin(&ids).unwrap();
            s.advance_to(n_layers).unwrap();
            let staged = s.logits(LogitRows::Last).unwrap();
            assert!(
                rel32(&staged, &want[(t - 1) * v..]) <= b,
                "untied {precision:?}: Staged::logits"
            );
            // score_answers, full and tower.
            for m in [&model, &tower] {
                let mut s = m.begin(&ids).unwrap();
                s.advance_to(n_layers).unwrap();
                let sc = s.score_answers(&[t as u32 - 1, 0], &answers).unwrap();
                for (i, &p) in [t - 1, 0].iter().enumerate() {
                    let row = &want[p * v..(p + 1) * v];
                    let peak = row.iter().fold(0.0f64, |m, &x| m.max(f64::from(x).abs()));
                    for (j, &a) in answers.iter().enumerate() {
                        let err = (f64::from(sc.logits[i * answers.len() + j]) - f64::from(row[a as usize])).abs();
                        assert!(
                            err <= b * peak,
                            "untied {precision:?}: score_answers [{p}, {a}]: {err:.3e}"
                        );
                    }
                }
            }
        }
    });
}

/// A checkpoint and its config must agree on the head, in both directions:
/// an untied config needs `lm_head.weight`; a tied config refuses a
/// checkpoint carrying one (nothing would read it). Neither loads anything.
#[test]
fn head_and_config_must_agree() {
    let tied_st = SafeTensors::open(&fixture().join("model.safetensors")).unwrap();
    let untied_st = untied_checkpoint();
    with_gpu(|rt| {
        for precision in [Precision::F32, Precision::Bf16] {
            let e = Qwen35Model::load(rt, &tied_st, "model.", untied_config(), precision)
                .err()
                .expect("an untied config over a checkpoint with no lm_head.weight");
            assert!(e.contains("lm_head.weight"), "{e}");
            let e = Qwen35Model::load(rt, &untied_st, "model.", tiny_config(), precision)
                .err()
                .expect("a tied config over a checkpoint with lm_head.weight");
            assert!(e.contains("lm_head.weight") && e.contains("ties"), "{e}");
            let e = Qwen35Model::load_tower(rt, &untied_st, "model.", tiny_config(), precision)
                .err()
                .expect("the same through load_tower");
            assert!(e.contains("lm_head.weight"), "{e}");
        }
        // A head of the wrong shape is refused by name and shape.
        let mut cfg = untied_config();
        cfg.vocab = 63;
        let e = Qwen35Model::load(rt, &untied_st, "model.", cfg, Precision::F32)
            .err()
            .unwrap();
        assert!(e.contains("shape"), "{e}");
        // The tied layout is untouched: the same fixture loads tied as before.
        Qwen35Model::load(rt, &tied_st, "model.", tiny_config(), Precision::F32).unwrap();
    });
}

/// `random`'s untied head is its own table, drawn after the tower: the
/// tower's weights are the tied model's, the logits are not, and the bf16
/// packed head (from `lm_head`) agrees with the f32 model's.
#[test]
fn random_untied_model_has_its_own_head() {
    with_gpu(|rt| {
        let tied = grouped_config();
        let untied = Qwen35Config {
            tie_word_embeddings: false,
            ..grouped_config()
        };
        let ids = seq(9);
        let a = Qwen35Model::random(rt, tied.clone(), Precision::F32, 11).unwrap();
        let b = Qwen35Model::random(rt, untied.clone(), Precision::F32, 11).unwrap();
        let tower = Qwen35Model::random_tower(rt, untied.clone(), Precision::F32, 11).unwrap();
        let (fa, fb) = (a.forward(&ids, true).unwrap(), b.forward(&ids, true).unwrap());
        // The same tower: the traces (every layer and the final norm) are bit-equal.
        assert_eq!(fa.trace.len(), fb.trace.len());
        for (x, y) in fa.trace.iter().zip(&fb.trace) {
            assert!(
                x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()),
                "tower differs"
            );
        }
        assert!(
            rel32(&fa.logits, &fb.logits) > 0.1,
            "an untied head is not the embedding"
        );
        let mut s = tower.begin(&ids).unwrap();
        s.advance_to(untied.layers.len()).unwrap();
        let sc = s.score_answers(&[8], &[1, 2, 3]).unwrap();
        let v = untied.vocab as usize;
        for (j, &id) in [1usize, 2, 3].iter().enumerate() {
            let want = fb.logits[8 * v + id];
            assert!(
                (sc.logits[j] - want).abs() <= 1e-4 * want.abs().max(1.0),
                "score {j}: {} vs {want}",
                sc.logits[j]
            );
        }
        let bf = Qwen35Model::random(rt, untied, Precision::Bf16, 11).unwrap();
        let fbf = bf.forward(&ids, false).unwrap();
        assert!(rel32(&fbf.logits, &fb.logits) <= 2e-2, "bf16 packed head vs f32");
    });
}

// ------------------------------------------- untied head: layout refusals ---

const HEAD: &str = "lm_head.weight";

/// The untied fixture's entries with `lm_head.weight` replaced by `head`.
fn untied_entries_with_head(head: Option<Entry>) -> Vec<Entry> {
    let mut entries: Vec<Entry> = entries_of(&untied_checkpoint())
        .into_iter()
        .filter(|e| e.0 != HEAD)
        .collect();
    entries.extend(head);
    entries
}

fn untied_head_entry() -> Entry {
    entries_of(&untied_checkpoint())
        .into_iter()
        .find(|e| e.0 == HEAD)
        .unwrap()
}

fn load_err(st: &dyn tessl::safetensors::TensorSource, prefix: &str, p: Precision) -> String {
    with_gpu(|rt| {
        Qwen35Model::load(rt, st, prefix, untied_config(), p)
            .err()
            .expect("this checkpoint must be refused")
    })
}

/// A head stored in a dtype the model's precision does not read is refused by
/// name and dtype, not widened or narrowed: bf16 reads bf16 bits only, and f32
/// reads F32, BF16 and F16 only (I32 here).
#[test]
fn an_untied_head_in_the_wrong_dtype_is_refused() {
    let (_, _, shape, bytes) = untied_head_entry();
    let n: usize = shape.iter().product();
    assert_eq!(bytes.len(), n * 2, "the fixture's head is bf16");
    let as_f32: Vec<u8> = bytes
        .chunks(2)
        .flat_map(|b| (f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)).to_le_bytes())
        .collect();
    let f32_head = checkpoint_of(&untied_entries_with_head(Some((
        HEAD.into(),
        "F32".into(),
        shape.clone(),
        as_f32,
    ))));
    let e = load_err(&f32_head, "model.", Precision::Bf16);
    assert!(
        e.contains(HEAD) && e.contains("expected BF16") && e.contains("F32"),
        "{e}"
    );
    let i32_head = checkpoint_of(&untied_entries_with_head(Some((
        HEAD.into(),
        "I32".into(),
        shape.clone(),
        vec![0u8; n * 4],
    ))));
    let e = load_err(&i32_head, "model.", Precision::F32);
    assert!(e.contains(HEAD) && e.contains("cannot read"), "{e}");
    // The same checkpoint with the head in its own dtype loads.
    let good = checkpoint_of(&untied_entries_with_head(Some(untied_head_entry())));
    with_gpu(|rt| {
        Qwen35Model::load(rt, &good, "model.", untied_config(), Precision::Bf16).unwrap();
    });
}

/// `lm_head.weight` lives at the checkpoint root. One inside the tower's
/// prefix (`model.language_model.lm_head.weight`, the real checkpoints'
/// prefix) is not read: with none at the root the load fails for the missing
/// head, and beside the root's it is refused as an unread tensor, by name.
#[test]
fn a_head_inside_the_tower_prefix_is_refused_as_unread() {
    const P: &str = "model.language_model.";
    let renamed = |entries: Vec<Entry>| -> Vec<Entry> {
        entries
            .into_iter()
            .map(|(n, d, s, b)| match n.strip_prefix("model.") {
                Some(rest) => (format!("{P}{rest}"), d, s, b),
                None => (n, d, s, b),
            })
            .collect()
    };
    let (_, dtype, shape, bytes) = untied_head_entry();
    let in_tower: Entry = (format!("{P}{HEAD}"), dtype, shape, bytes);
    // The real layout (tower under the prefix, head at the root) loads.
    let real = checkpoint_of(&renamed(untied_entries_with_head(Some(untied_head_entry()))));
    with_gpu(|rt| {
        Qwen35Model::load(rt, &real, P, untied_config(), Precision::F32).unwrap();
    });
    // Head only inside the tower prefix: the root has none.
    let only_in_tower = checkpoint_of(
        &renamed(untied_entries_with_head(None))
            .into_iter()
            .chain([in_tower.clone()])
            .collect::<Vec<_>>(),
    );
    let e = load_err(&only_in_tower, P, Precision::F32);
    assert!(e.contains(HEAD), "{e}");
    // Both: the root's is read, the tower's is an unread tensor under the prefix.
    let both = checkpoint_of(
        &renamed(untied_entries_with_head(Some(untied_head_entry())))
            .into_iter()
            .chain([in_tower])
            .collect::<Vec<_>>(),
    );
    let e = load_err(&both, P, Precision::F32);
    assert!(
        e.contains(&format!("{P}{HEAD}")) && e.contains("not part of the model"),
        "{e}"
    );
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("tessl-qwen35-untied-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A sharded checkpoint whose `lm_head.weight` is in a different shard from
/// `embed_tokens.weight` loads, and is the single file's model bit for bit
/// (parameters, then logits), in both precisions.
#[test]
fn a_head_in_another_shard_than_the_embedding_loads() {
    let sc = Scratch::new("shards");
    let all = entries_of(&untied_checkpoint());
    let (head, rest): (Vec<Entry>, Vec<Entry>) = all.iter().cloned().partition(|e| e.0 == HEAD);
    assert!(head.len() == 1 && rest.iter().any(|e| e.0 == "model.embed_tokens.weight"));
    let (f1, f2) = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors");
    std::fs::write(sc.0.join(f1), safetensors_bytes(&rest)).unwrap();
    std::fs::write(sc.0.join(f2), safetensors_bytes(&head)).unwrap();
    let map: Vec<String> = rest
        .iter()
        .map(|e| format!("{:?}:{f1:?}", e.0))
        .chain([format!("{HEAD:?}:{f2:?}")])
        .collect();
    std::fs::write(
        sc.0.join(tessl::safetensors::INDEX_FILE_NAME),
        format!(
            "{{\"metadata\":{{\"total_size\":1}},\"weight_map\":{{{}}}}}",
            map.join(",")
        ),
    )
    .unwrap();
    let view = tessl::safetensors::CheckpointView::open(&sc.0).unwrap();
    assert_eq!(view.shard_count(), 2);
    let single = untied_checkpoint();
    let ids = untied_ids();
    with_gpu(|rt| {
        for precision in [Precision::F32, Precision::Bf16] {
            let a = Qwen35Model::load(rt, &single, "model.", untied_config(), precision).unwrap();
            let b = Qwen35Model::load(rt, &view, "model.", untied_config(), precision).unwrap();
            let table = a.parameter_table().unwrap();
            assert_eq!(table.last().unwrap().name, HEAD);
            for (i, p) in table.iter().enumerate() {
                let n: usize = p.shape.iter().product();
                let (mut x, mut y) = (vec![0f32; n], vec![0f32; n]);
                a.read_parameter_host(i, &mut x).unwrap();
                b.read_parameter_host(i, &mut y).unwrap();
                assert!(
                    x.iter().zip(&y).all(|(p, q)| p.to_bits() == q.to_bits()),
                    "{precision:?} {}: sharded load differs",
                    p.name
                );
            }
            let (la, lb) = (
                a.forward(&ids, false).unwrap().logits,
                b.forward(&ids, false).unwrap().logits,
            );
            assert!(la == lb, "{precision:?}: sharded logits differ");
        }
    });
}

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|x| x.to_bits()).collect()
}

/// `Decode::step_with` reads each token's logits in place, from the session's
/// own logits buffer: across a greedy decode it copies no byte to the host
/// (`GpuRuntime::take_host_copy_bytes`), where `step` copies one `[vocab]` f32
/// row per token. The two give bit-identical logits and the same greedy
/// tokens, unfused and fused, on every always-run model.
#[test]
fn step_with_reads_logits_in_place_bit_identical_to_step() {
    use tessl::qwen35_model::DecodeFusion;
    const STEPS: u32 = 4;
    with_gpu(|rt| {
        for (name, model) in models(rt) {
            let vocab = model.config().vocab as usize;
            for fusion in [DecodeFusion::NONE, DecodeFusion::ALL] {
                let ids = seq(5);
                let (mut copied, first_c) = model.prefill(&ids, STEPS).unwrap();
                let (mut in_place, first_p) = model.prefill(&ids, STEPS).unwrap();
                copied.set_fusion(fusion);
                in_place.set_fusion(fusion);
                assert_eq!(bits(&first_c), bits(&first_p), "{name}: prefill rows");
                let (mut next_c, mut next_p) = (argmax32(&first_c) as u32, argmax32(&first_p) as u32);
                for k in 0..STEPS {
                    rt.take_host_copy_bytes();
                    let row = copied.step(next_c).unwrap();
                    assert_eq!(
                        rt.take_host_copy_bytes(),
                        (vocab * 4) as u64,
                        "{name} {fusion:?} step {k}: step copies one row"
                    );
                    let (tok, got) = in_place.step_with(next_p, |l| (argmax32(l) as u32, bits(l))).unwrap();
                    assert_eq!(
                        rt.take_host_copy_bytes(),
                        0,
                        "{name} {fusion:?} step {k}: step_with copied logits to the host"
                    );
                    assert_eq!(got, bits(&row), "{name} {fusion:?} step {k}: logits bits differ");
                    next_c = argmax32(&row) as u32;
                    next_p = tok;
                    assert_eq!(next_c, next_p, "{name} {fusion:?} step {k}: greedy token");
                }
                assert_eq!(copied.position(), in_place.position());
            }
        }
    });
}

/// A refused `step_with` never calls its closure and leaves the session
/// where it was: an id past the vocabulary, and a step past `max_new`.
#[test]
fn a_refused_step_with_never_calls_its_closure() {
    let st = SafeTensors::open(&fixture().join("model.safetensors")).unwrap();
    let cfg = tiny_config();
    with_gpu(|rt| {
        let model = Qwen35Model::load(rt, &st, "model.", cfg.clone(), Precision::F32).unwrap();
        let ids = seq(5);
        let (mut dec, _) = model.prefill(&ids[..4], 1).unwrap();
        let mut called = false;
        assert!(dec.step_with(cfg.vocab, |_| called = true).is_err(), "id past vocab");
        assert!(!called, "a refused step called the closure");
        assert_eq!(dec.position(), 4, "a refused step must not move");
        let len = dec.step_with(ids[4], <[f32]>::len).unwrap();
        assert_eq!(len, cfg.vocab as usize);
        let e = dec.step_with(ids[0], |_| called = true).unwrap_err();
        assert!(e.contains("max_new"), "{e}");
        assert!(!called, "a step past max_new called the closure");
    });
}
