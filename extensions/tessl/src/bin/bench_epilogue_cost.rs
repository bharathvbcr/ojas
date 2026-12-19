//! Paired benchmark for fused GEMM epilogue (`gemm_epilogue`) vs plain `gemm`
//! and unfused `gemm + bias_add + mlp_gelu_tanh`.
//!
//! Three arms per `(shape, precision)` across `bf16`, relaxed `f32`, and exact
//! `f32`:
//!
//!   * `plain`: `gemm` alone (the matmul floor).
//!   * `fused`: `gemm_epilogue` with per-column bias and `Activation::GeluTanh`.
//!   * `unfused`: `gemm` followed by `bert::bias_add` and `nn::mlp_gelu_tanh`
//!     (with an all-ones `up` operand so it computes the exact same
//!     `gelu_pytorch_tanh(A @ B + bias)`).
//!
//! Before any timing runs, every `(shape, precision)` pre-poisons `C` with
//! `NaN`, runs both `fused` and `unfused`, reads back `C`, verifies finiteness
//! and non-zero output, and asserts numerical parity between `fused` and
//! `unfused` within the precision tolerance.
//!
//! Two modes:
//!   * Default (standalone paired A/B): uses `common::run_paired` with
//!     alternating forward/reverse rounds, reports the median of per-round
//!     ratios (not differences of independent minimums), and exits with status 3
//!     (publishing no quotable summary) if baseline `self_spread` exceeds
//!     `SELF_SPREAD_LIMIT` (10%) or paired ratio spread (`hi / lo`) exceeds
//!     `MAX_RATIO_SPREAD` (1.25).
//!   * `--rows`: emits a JSON array on stdout for `bench_paired --format
//!     rows:shape,backend,median_ms --evidence --max-spread 1.25 --out ...` so
//!     `tessl` interleaves round by round with `bench/epilogue_cost_mlx.py`
//!     (PyTorch MPS / MPSGraph and MLX).

#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

#[cfg(target_os = "macos")]
mod common;

#[cfg(target_os = "macos")]
use std::sync::Arc;
#[cfg(target_os = "macos")]
use std::time::Instant;

#[cfg(target_os = "macos")]
use common::{
    check_against, check_lane_output, env_usize, fill, median, ratio_stats, run_paired, self_spread, Arm,
    SELF_SPREAD_LIMIT,
};
#[cfg(target_os = "macos")]
use tessl::bert;
#[cfg(target_os = "macos")]
use tessl::gemm::{cast_f32_to_bf16, gemm, gemm_epilogue, Activation, Epilogue, GemmBackend};
#[cfg(target_os = "macos")]
use tessl::nn;
#[cfg(target_os = "macos")]
use tessl::runtime::GpuRuntime;
#[cfg(target_os = "macos")]
use tessl::tensor::Tensor;

/// Default benchmark shapes: `(M, N, K)`.
const SHAPES: &[(usize, usize, usize)] = &[(512, 512, 512), (1024, 1024, 1024), (2048, 2048, 512)];

/// Hard cap on paired per-round ratio spread (`hi / lo`), matching
/// `bench_paired --max-spread 1.25`.
const MAX_RATIO_SPREAD: f64 = 1.25;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Precision {
    Bf16,
    F32Relaxed,
    F32Exact,
}

impl Precision {
    const ALL: &'static [Precision] = &[Precision::Bf16, Precision::F32Relaxed, Precision::F32Exact];

    fn name(self) -> &'static str {
        match self {
            Precision::Bf16 => "bf16",
            Precision::F32Relaxed => "f32_relaxed",
            Precision::F32Exact => "f32_exact",
        }
    }

    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim() {
            "bf16" => Ok(Precision::Bf16),
            "f32_relaxed" | "tf32" => Ok(Precision::F32Relaxed),
            "f32_exact" | "f32" => Ok(Precision::F32Exact),
            other => Err(format!(
                "BENCH_PRECISIONS: unknown precision {other:?}; expected bf16, f32_relaxed, or f32_exact"
            )),
        }
    }

    /// `(abs, rel)` parity tolerance between fused `gemm_epilogue` and unfused
    /// `gemm + bias_add + mlp_gelu_tanh`. Both arms compute the same matmul
    /// precision and the same `tessl_gelu_pytorch_tanh`; differences come only
    /// from tile/accumulation order and intermediate f32 rounding.
    fn parity_tol(self) -> (f64, f64) {
        match self {
            Precision::Bf16 => (2e-3, 2e-3),
            Precision::F32Relaxed => (5e-3, 5e-3),
            Precision::F32Exact => (1e-4, 1e-4),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Plan {
    rows_mode: bool,
    warmup: usize,
    iters: usize,
    rounds: usize,
    reps: usize,
    shapes: Vec<(usize, usize, usize, String)>,
    precisions: Vec<Precision>,
}

fn parse_shapes(raw: &str) -> Result<Vec<(usize, usize, usize, String)>, String> {
    let mut out = Vec::new();
    for spec in raw.split(',').filter(|s| !s.trim().is_empty()) {
        let spec = spec.trim();
        let parts: Vec<&str> = spec.split('x').collect();
        if parts.len() != 3 {
            return Err(format!("BENCH_SHAPES entry must be MxNxK, got {spec:?}"));
        }
        let mut dims = [0usize; 3];
        for (slot, text) in dims.iter_mut().zip(parts.iter()) {
            *slot = text
                .trim()
                .parse()
                .map_err(|_| format!("BENCH_SHAPES entry {spec:?}: {text:?} is not an integer"))?;
            if *slot == 0 {
                return Err(format!("BENCH_SHAPES entry {spec:?} has a zero dimension"));
            }
        }
        let (m, n, k) = (dims[0], dims[1], dims[2]);
        out.push((m, n, k, format!("{m}x{n}x{k}")));
    }
    if out.is_empty() {
        return Err("BENCH_SHAPES is set but parsed to no shapes".to_string());
    }
    Ok(out)
}

fn shapes_from_env() -> Result<Vec<(usize, usize, usize, String)>, String> {
    match std::env::var("BENCH_SHAPES") {
        Ok(v) => parse_shapes(&v),
        Err(std::env::VarError::NotPresent) => Ok(SHAPES
            .iter()
            .map(|&(m, n, k)| (m, n, k, format!("{m}x{n}x{k}")))
            .collect()),
        Err(e) => Err(format!("BENCH_SHAPES: {e}")),
    }
}

fn parse_precisions(raw: &str) -> Result<Vec<Precision>, String> {
    let mut out = Vec::new();
    for token in raw.split(',').filter(|s| !s.trim().is_empty()) {
        let p = Precision::parse(token)?;
        if !out.contains(&p) {
            out.push(p);
        }
    }
    if out.is_empty() {
        return Err("BENCH_PRECISIONS is set but parsed to no precisions".to_string());
    }
    Ok(out)
}

fn precisions_from_env() -> Result<Vec<Precision>, String> {
    match std::env::var("BENCH_PRECISIONS") {
        Ok(v) => parse_precisions(&v),
        Err(std::env::VarError::NotPresent) => Ok(Precision::ALL.to_vec()),
        Err(e) => Err(format!("BENCH_PRECISIONS: {e}")),
    }
}

fn parse_args(args: &[String]) -> Result<bool, String> {
    let mut rows_mode = false;
    for arg in args.iter().skip(1) {
        match arg.as_str() {
            "--rows" => rows_mode = true,
            "--paired" => rows_mode = false,
            other => {
                return Err(format!(
                    "bench_epilogue_cost: unknown argument {other:?}; expected --paired or --rows"
                ));
            }
        }
    }
    Ok(rows_mode)
}

#[cfg(target_os = "macos")]
impl Plan {
    fn from_args_and_env(args: &[String]) -> Result<Self, String> {
        let rows_mode = parse_args(args)?;
        let default_warmup = if rows_mode { 10 } else { 2 };
        let default_iters = if rows_mode { 30 } else { 8 };
        let warmup = env_usize("BENCH_WARMUP", default_warmup, 0)?;
        let iters = env_usize("BENCH_ITERS", default_iters, 1)?;
        let rounds = env_usize("BENCH_ROUNDS", 6, 2)?;
        let reps = env_usize("BENCH_REPS", 10, 1)?;
        let shapes = shapes_from_env()?;
        let precisions = precisions_from_env()?;
        Ok(Plan {
            rows_mode,
            warmup,
            iters,
            rounds,
            reps,
            shapes,
            precisions,
        })
    }
}

/// Evaluate paired spread gates for one `(shape, precision)` measurement.
/// Returns `Ok(median_ratio)` when both `base_spread <= SELF_SPREAD_LIMIT` and
/// `ratio_hi / ratio_lo <= MAX_RATIO_SPREAD`, or `Err(reason)` when either
/// gate trips (including non-finite spreads/ratios).
#[cfg(target_os = "macos")]
fn check_spread_gates(
    base_rounds: &[f64],
    fused_rounds: &[f64],
    unfused_rounds: &[f64],
) -> Result<(f64, f64, f64, f64), String> {
    let base_spread = self_spread(base_rounds);
    let (med_ratio, ratio_lo, ratio_hi) = ratio_stats(unfused_rounds, fused_rounds)?;
    if !base_spread.is_finite() || base_spread > SELF_SPREAD_LIMIT {
        return Err(format!(
            "baseline self-spread {:.1}% EXCEEDS {:.0}%",
            base_spread * 100.0,
            SELF_SPREAD_LIMIT * 100.0
        ));
    }
    let ratio_spread = ratio_hi / ratio_lo;
    if !ratio_spread.is_finite() || ratio_lo <= 0.0 || ratio_spread > MAX_RATIO_SPREAD {
        return Err(format!(
            "paired ratio spread {ratio_spread:.2}x ([{ratio_lo:.2}..{ratio_hi:.2}]) EXCEEDS {MAX_RATIO_SPREAD:.2}x"
        ));
    }
    Ok((med_ratio, ratio_lo, ratio_hi, base_spread))
}

/// Verify fused vs unfused output parity for one `(shape, precision)` before
/// timing. Fails on any non-finite value, all-zero output, or element outside
/// `precision.parity_tol()`.
#[cfg(target_os = "macos")]
fn verify_parity_values(label: &str, precision: Precision, fused: &[f32], unfused: &[f32]) -> Result<f64, String> {
    check_lane_output(&format!("{label}/{}/fused", precision.name()), fused)?;
    check_lane_output(&format!("{label}/{}/unfused", precision.name()), unfused)?;
    let (abs, rel) = precision.parity_tol();
    check_against(&format!("{label}/{}", precision.name()), fused, unfused, abs, rel)
}

#[cfg(target_os = "macos")]
struct Operands {
    a: Tensor,
    b: Tensor,
    c: Tensor,
    bias: Tensor,
    ones: Tensor,
    m: usize,
    n: usize,
}

#[cfg(target_os = "macos")]
fn prepare_operands(
    rt: &Arc<GpuRuntime>,
    m: usize,
    n: usize,
    k: usize,
    precision: Precision,
) -> Result<Operands, String> {
    let a_f32 = rt.alloc_tensor_f32(&[m, k])?;
    let b_f32 = rt.alloc_tensor_f32(&[k, n])?;
    // Scale inputs by 0.05 so A@B stays well-conditioned across K up to 1024
    // and exercises the non-saturated region of GELU-tanh.
    let a_data: Vec<f32> = fill(m * k, 1).into_iter().map(|x| x * 0.05).collect();
    let b_data: Vec<f32> = fill(k * n, 2).into_iter().map(|x| x * 0.05).collect();
    let bias_data: Vec<f32> = fill(n, 3).into_iter().map(|x| x * 0.25).collect();
    a_f32.buffer.write_f32(&a_data);
    b_f32.buffer.write_f32(&b_data);

    let (a, b) = match precision {
        Precision::Bf16 => (cast_f32_to_bf16(&a_f32)?, cast_f32_to_bf16(&b_f32)?),
        Precision::F32Relaxed | Precision::F32Exact => (a_f32, b_f32),
    };
    let c = rt.alloc_tensor_f32(&[m, n])?;
    let bias = rt.alloc_tensor_f32(&[n])?;
    bias.buffer.write_f32(&bias_data);
    let ones = rt.alloc_tensor_f32(&[m, n])?;
    ones.buffer.write_f32(&vec![1.0f32; m * n]);
    Ok(Operands {
        a,
        b,
        c,
        bias,
        ones,
        m,
        n,
    })
}

#[cfg(target_os = "macos")]
fn run_unfused(rt: &Arc<GpuRuntime>, ops: &Operands) -> Result<(), String> {
    gemm(&ops.a, &ops.b, &ops.c, GemmBackend::TensorOps)?;
    bert::bias_add(rt, &ops.c.buffer, &ops.bias.buffer, ops.m as u32, ops.n as u32)?;
    nn::mlp_gelu_tanh(
        rt,
        &ops.c.buffer,
        &ops.ones.buffer,
        &ops.c.buffer,
        (ops.m * ops.n) as u32,
    )
}

#[cfg(target_os = "macos")]
fn check_parity_gpu(rt: &Arc<GpuRuntime>, label: &str, precision: Precision, ops: &Operands) -> Result<f64, String> {
    let elems = ops.m * ops.n;
    let epi = Epilogue {
        alpha: 1.0,
        beta: 0.0,
        bias: Some(&ops.bias),
        activation: Activation::GeluTanh,
    };

    ops.c.buffer.write_f32(&vec![f32::NAN; elems]);
    gemm_epilogue(&ops.a, &ops.b, &ops.c, GemmBackend::TensorOps, epi)?;
    rt.synchronize()?;
    let fused = ops.c.buffer.read_f32();

    ops.c.buffer.write_f32(&vec![f32::NAN; elems]);
    run_unfused(rt, ops)?;
    rt.synchronize()?;
    let unfused = ops.c.buffer.read_f32();

    verify_parity_values(label, precision, &fused[..elems], &unfused[..elems])
}

#[cfg(target_os = "macos")]
fn time_sync_iters(
    rt: &GpuRuntime,
    warmup: usize,
    iters: usize,
    mut f: impl FnMut() -> Result<(), String>,
) -> Result<Vec<f64>, String> {
    for _ in 0..warmup {
        f()?;
        rt.synchronize()?;
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f()?;
        rt.synchronize()?;
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    Ok(samples)
}

#[cfg(target_os = "macos")]
fn run_rows_mode(rt: &Arc<GpuRuntime>, plan: &Plan) -> Result<(), String> {
    let mut rows: Vec<String> = Vec::new();
    for &precision in &plan.precisions {
        rt.set_relaxed_precision(precision == Precision::F32Relaxed);
        for (m, n, k, label) in &plan.shapes {
            let (m, n, k) = (*m, *n, *k);
            let ops = prepare_operands(rt, m, n, k, precision)?;
            let max_err = check_parity_gpu(rt, label, precision, &ops)?;
            let epi = Epilogue {
                alpha: 1.0,
                beta: 0.0,
                bias: Some(&ops.bias),
                activation: Activation::GeluTanh,
            };

            let plain_samples = time_sync_iters(rt, plan.warmup, plan.iters, || {
                gemm(&ops.a, &ops.b, &ops.c, GemmBackend::TensorOps)
            })?;
            let fused_samples = time_sync_iters(rt, plan.warmup, plan.iters, || {
                gemm_epilogue(&ops.a, &ops.b, &ops.c, GemmBackend::TensorOps, epi)
            })?;
            let unfused_samples = time_sync_iters(rt, plan.warmup, plan.iters, || run_unfused(rt, &ops))?;

            for (arm_name, samples) in [
                ("plain", plain_samples),
                ("fused", fused_samples),
                ("unfused", unfused_samples),
            ] {
                let med = median(samples.clone())?;
                if med <= 0.0 {
                    rt.set_relaxed_precision(false);
                    return Err(format!(
                        "{label}/{}/{arm_name}: non-positive median {med}",
                        precision.name()
                    ));
                }
                let best = samples.iter().copied().fold(f64::INFINITY, f64::min);
                let backend = format!("tessl-{arm_name}-{}", precision.name());
                eprintln!(
                    "{label:<14} {backend:<24} median={med:8.3} ms  best={best:8.3} ms  parity_err={max_err:.2e}"
                );
                rows.push(format!(
                    r#"{{"shape":"{label}","backend":"{backend}","runtime":"tessl","precision":"{}","arm":"{arm_name}","m":{m},"n":{n},"k":{k},"median_ms":{med:.6},"best_ms":{best:.6},"parity_max_err":{max_err:.6e}}}"#,
                    precision.name()
                ));
            }
        }
    }
    rt.set_relaxed_precision(false);
    println!("[{}]", rows.join(","));
    Ok(())
}

#[cfg(target_os = "macos")]
fn run_paired_mode(rt: &Arc<GpuRuntime>, plan: &Plan) -> Result<(), String> {
    eprintln!(
        "device: {} (rounds={} iters={} reps={} warmup={})",
        rt.device_name(),
        plan.rounds,
        plan.iters,
        plan.reps,
        plan.warmup
    );

    let mut unstable: Vec<String> = Vec::new();
    let mut lines: Vec<String> = Vec::new();

    for &precision in &plan.precisions {
        rt.set_relaxed_precision(precision == Precision::F32Relaxed);
        for (m, n, k, label) in &plan.shapes {
            let (m, n, k) = (*m, *n, *k);
            let ops = prepare_operands(rt, m, n, k, precision)?;
            let max_err = check_parity_gpu(rt, label, precision, &ops)?;
            let epi = Epilogue {
                alpha: 1.0,
                beta: 0.0,
                bias: Some(&ops.bias),
                activation: Activation::GeluTanh,
            };
            let reps = plan.reps;

            let mut arms = vec![
                Arm {
                    name: "plain".to_string(),
                    reps,
                    run: Box::new(|| {
                        for _ in 0..reps {
                            gemm(&ops.a, &ops.b, &ops.c, GemmBackend::TensorOps)?;
                        }
                        rt.synchronize()
                    }),
                },
                Arm {
                    name: "fused".to_string(),
                    reps,
                    run: Box::new(|| {
                        for _ in 0..reps {
                            gemm_epilogue(&ops.a, &ops.b, &ops.c, GemmBackend::TensorOps, epi)?;
                        }
                        rt.synchronize()
                    }),
                },
                Arm {
                    name: "unfused".to_string(),
                    reps,
                    run: Box::new(|| {
                        for _ in 0..reps {
                            run_unfused(rt, &ops)?;
                        }
                        rt.synchronize()
                    }),
                },
            ];

            let paired = run_paired(&mut arms, plan.warmup, plan.iters, plan.rounds)?;
            let plain_med = median(paired.rounds[0].clone())?;
            let fused_med = median(paired.rounds[1].clone())?;
            let unfused_med = median(paired.rounds[2].clone())?;
            let tag = format!("{label}/{}", precision.name());

            match check_spread_gates(&paired.rounds[0], &paired.rounds[1], &paired.rounds[2]) {
                Ok((med_ratio, ratio_lo, ratio_hi, base_spread)) => {
                    lines.push(format!(
                        "  {:<14} {:<12} {:>9.3} {:>9.3} {:>10.3} {:>8.2}x [{:.2}..{:.2}] {:>7.1}% {:>9.2e}",
                        label,
                        precision.name(),
                        plain_med,
                        fused_med,
                        unfused_med,
                        med_ratio,
                        ratio_lo,
                        ratio_hi,
                        base_spread * 100.0,
                        max_err,
                    ));
                }
                Err(reason) => {
                    eprintln!("bench_epilogue_cost: {tag}: {reason}");
                    unstable.push(tag);
                }
            }
        }
    }
    rt.set_relaxed_precision(false);

    // Publish no quotable summary when any shape/precision failed the spread gate.
    common::exit_if_unstable("bench_epilogue_cost", &unstable);

    println!("device: {}", rt.device_name());
    println!(
        "  {:<14} {:<12} {:>9} {:>9} {:>10} {:>19} {:>8} {:>9}",
        "shape", "precision", "plain ms", "fused ms", "unfused ms", "unfused/fused", "drift", "parity"
    );
    for line in &lines {
        println!("{line}");
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let plan = Plan::from_args_and_env(&args)?;
    let rt = GpuRuntime::new()?;
    if !rt.has_tensorops() {
        return Err("bench_epilogue_cost requires TensorOps metallib".to_string());
    }
    if plan.rows_mode {
        run_rows_mode(&rt, &plan)
    } else {
        run_paired_mode(&rt, &plan)
    }
}

#[cfg(target_os = "macos")]
fn main() -> Result<(), String> {
    let outcome = run();
    common::emit_kernel_trace();
    outcome
}

#[cfg(not(target_os = "macos"))]
fn main() {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_args_accepts_paired_and_rows_and_rejects_unknown() {
        let bin = "bench_epilogue_cost".to_string();
        assert!(!parse_args(std::slice::from_ref(&bin)).unwrap());
        assert!(!parse_args(&[bin.clone(), "--paired".into()]).unwrap());
        assert!(parse_args(&[bin.clone(), "--rows".into()]).unwrap());
        assert!(parse_args(&[bin, "--bogus".into()]).is_err());
    }

    #[test]
    fn parse_shapes_validates_format_and_zero_dims() {
        let shapes = parse_shapes("512x512x512, 1024x2048x256").unwrap();
        assert_eq!(shapes.len(), 2);
        assert_eq!(shapes[0], (512, 512, 512, "512x512x512".to_string()));
        assert_eq!(shapes[1], (1024, 2048, 256, "1024x2048x256".to_string()));
        assert!(parse_shapes("").is_err());
        assert!(parse_shapes("512x512").is_err());
        assert!(parse_shapes("0x512x512").is_err());
        assert!(parse_shapes("512xabx512").is_err());
    }

    #[test]
    fn parse_precisions_deduplicates_and_rejects_unknown() {
        let p = parse_precisions("bf16, f32_relaxed, f32_exact, bf16").unwrap();
        assert_eq!(p, vec![Precision::Bf16, Precision::F32Relaxed, Precision::F32Exact]);
        assert!(parse_precisions("").is_err());
        assert!(parse_precisions("fp8").is_err());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn verify_parity_values_accepts_within_tol_and_rejects_nan_or_drift() {
        let a = vec![1.0f32, -0.5, 2.0, 0.25];
        let b = vec![1.00001f32, -0.50001, 2.00002, 0.25];
        assert!(verify_parity_values("512x512x512", Precision::F32Exact, &a, &b).is_ok());

        let mut bad_nan = b.clone();
        bad_nan[2] = f32::NAN;
        assert!(verify_parity_values("512x512x512", Precision::F32Exact, &a, &bad_nan).is_err());

        let mut bad_drift = b.clone();
        bad_drift[0] = 1.5;
        assert!(verify_parity_values("512x512x512", Precision::F32Exact, &a, &bad_drift).is_err());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn spread_gates_reject_baseline_drift_and_ratio_spread() {
        // Stable baseline (2% drift) and tight ratio (1.50x..1.52x) pass.
        let base = vec![1.00, 1.01, 1.02, 1.00];
        let fused = vec![1.20, 1.21, 1.22, 1.20];
        let unfused = vec![1.80, 1.82, 1.84, 1.80];
        let (med, _, _, drift) = check_spread_gates(&base, &fused, &unfused).unwrap();
        assert!((med - 1.5).abs() < 0.02);
        assert!(drift <= SELF_SPREAD_LIMIT);

        // Baseline drift > 10% fails.
        let noisy_base = vec![1.00, 1.15, 1.02, 1.01];
        assert!(check_spread_gates(&noisy_base, &fused, &unfused).is_err());

        // Paired ratio spread > 1.25x fails even with a stable baseline.
        let noisy_unfused = vec![1.50, 2.10, 1.80, 1.80];
        assert!(check_spread_gates(&base, &fused, &noisy_unfused).is_err());
    }
}
