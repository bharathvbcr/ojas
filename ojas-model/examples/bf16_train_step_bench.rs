//! Paired `ojas` `Tape`-based `train_step` benchmark comparing exact `f32` vs
//! `bf16` operands (`AutocastMode::Off` vs `AutocastMode::Bf16`) with inline
//! loss and gradient parity checks, AC-power enforcement, and spread gating.
//!
//! Replaces the retired ABI 14 standalone `qwen35_train` benchmark binary:
//! `ojas`'s autograd `Tape` now owns Metal training steps.
//!
//! Usage:
//! ```text
//! cargo run --release -p ojas-model --example bf16_train_step_bench -- \
//!     [--backend metal|cpu] [--model nanolab124m|tiny] [--batch 1] [--seq 1024] \
//!     [--rounds 6] [--warmup 1] [--iters 3] [--out PATH] [--allow-battery]
//! ```
//!
//! Exit codes:
//! - `0`: AC-power check, gradient parity, 10% baseline spread guard, and 1.25x
//!   paired ratio spread gate all passed; provenance-stamped JSON emitted.
//! - `1`: Runtime, AC-power, or gradient parity failure.
//! - `2`: Usage / argument error.
//! - `3`: Noise-floor refusal (baseline `f32` self-spread > 10% or paired ratio
//!   spread `hi / lo` > 1.25x).

use std::fs;
use std::path::Path;
use std::process::{self, Command};
use std::time::Instant;

use ojas_autograd::Tape;
use ojas_core::prelude::*;
use ojas_core::HostSlice;
use ojas_cpu::CpuBackend;
use ojas_model::{
    forward_loss, init_params, ActivationCheckpoint, Graph, ModelParams, ModelSpec, Rope,
    DEFAULT_CE_CHUNK,
};

const MAX_BASELINE_SELF_SPREAD: f64 = 0.10;
const MAX_PAIRED_RATIO_SPREAD: f64 = 1.25;
const MAX_LOSS_REL_DELTA: f64 = 0.05;
const MIN_GRAD_COSINE_SIM: f64 = 0.99;

struct CliArgs {
    backend: String,
    model: String,
    batch: usize,
    seq: usize,
    rounds: usize,
    warmup: usize,
    iters: usize,
    out_path: Option<String>,
    allow_battery: bool,
}

impl CliArgs {
    fn parse(raw: &[String]) -> Result<Self, String> {
        let mut backend = if cfg!(target_os = "macos") {
            "metal".to_string()
        } else {
            "cpu".to_string()
        };
        let mut model = "nanolab124m".to_string();
        let mut batch = 1usize;
        let mut seq = 1024usize;
        let mut rounds = 6usize;
        let mut warmup = 1usize;
        let mut iters = 3usize;
        let mut out_path = None;
        let mut allow_battery = false;

        let mut i = 1;
        while i < raw.len() {
            match raw[i].as_str() {
                "--backend" => {
                    backend = raw.get(i + 1).ok_or("--backend needs cpu|metal")?.clone();
                    i += 2;
                }
                "--model" => {
                    model = raw
                        .get(i + 1)
                        .ok_or("--model needs nanolab124m|tiny")?
                        .clone();
                    i += 2;
                }
                "--batch" => {
                    batch = parse_pos(raw.get(i + 1), "--batch")?;
                    i += 2;
                }
                "--seq" => {
                    seq = parse_pos(raw.get(i + 1), "--seq")?;
                    i += 2;
                }
                "--rounds" => {
                    rounds = parse_pos(raw.get(i + 1), "--rounds")?;
                    i += 2;
                }
                "--warmup" => {
                    warmup = raw
                        .get(i + 1)
                        .ok_or("--warmup needs a count")?
                        .parse()
                        .map_err(|_| "--warmup must be an integer".to_string())?;
                    i += 2;
                }
                "--iters" => {
                    iters = parse_pos(raw.get(i + 1), "--iters")?;
                    i += 2;
                }
                "--out" => {
                    out_path = Some(raw.get(i + 1).ok_or("--out needs a PATH")?.clone());
                    i += 2;
                }
                "--allow-battery" => {
                    allow_battery = true;
                    i += 1;
                }
                other => {
                    return Err(format!("unknown argument {other:?}"));
                }
            }
        }
        if rounds < 4 || !rounds.is_multiple_of(2) {
            return Err(format!(
                "--rounds must be an even integer >= 4 for interleaved A/B, got {rounds}"
            ));
        }
        Ok(CliArgs {
            backend,
            model,
            batch,
            seq,
            rounds,
            warmup,
            iters,
            out_path,
            allow_battery,
        })
    }
}

fn parse_pos(val: Option<&String>, flag: &str) -> Result<usize, String> {
    let v: usize = val
        .ok_or_else(|| format!("{flag} requires a value"))?
        .parse()
        .map_err(|_| format!("{flag} must be a positive integer"))?;
    if v == 0 {
        return Err(format!("{flag} must be >= 1"));
    }
    Ok(v)
}

fn probe_stdout(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!text.is_empty()).then_some(text)
}

fn check_power_source(allow_battery: bool) -> Result<String, String> {
    if cfg!(target_os = "macos") {
        let batt = probe_stdout("pmset", &["-g", "batt"]).unwrap_or_default();
        let on_ac = batt.contains("AC Power");
        let low_power = probe_stdout("pmset", &["-g"])
            .map(|s| {
                s.lines()
                    .any(|l| l.contains("lowpowermode") && l.trim_end().ends_with('1'))
            })
            .unwrap_or(false);
        if (!on_ac || low_power) && !allow_battery {
            return Err(format!(
                "refusing non-AC or low-power run (ac={on_ac}, low_power={low_power}); plug in AC power and disable Low Power Mode (or pass --allow-battery for dry-run)"
            ));
        }
        Ok(if on_ac && !low_power {
            "AC Power".to_string()
        } else if low_power {
            "Low Power Mode (override)".to_string()
        } else {
            "Battery (override)".to_string()
        })
    } else {
        Ok("host-ac-assumed".to_string())
    }
}

struct Provenance {
    git_sha: String,
    dirty_files: usize,
    macos_version: String,
    device_name: String,
    power_source: String,
}

fn collect_provenance(device_name: String, power_source: String) -> Provenance {
    let git_sha =
        probe_stdout("git", &["rev-parse", "HEAD"]).unwrap_or_else(|| "unknown".to_string());
    let dirty_files = Command::new("git")
        .args(["status", "--porcelain"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .filter(|l| !l.trim().is_empty())
                .count()
        })
        .unwrap_or(0);
    let macos_version = probe_stdout("sw_vers", &["-productVersion"])
        .unwrap_or_else(|| std::env::consts::OS.to_string());
    Provenance {
        git_sha,
        dirty_files,
        macos_version,
        device_name,
        power_source,
    }
}

fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn median(mut xs: Vec<f64>) -> Result<f64, String> {
    if xs.is_empty() || xs.iter().any(|x| !x.is_finite()) {
        return Err("non-finite or empty timing samples".to_string());
    }
    xs.sort_by(|a, b| a.total_cmp(b));
    let n = xs.len();
    Ok(if n.is_multiple_of(2) {
        0.5 * (xs[n / 2 - 1] + xs[n / 2])
    } else {
        xs[n / 2]
    })
}

fn self_spread(xs: &[f64]) -> f64 {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &x in xs {
        lo = lo.min(x);
        hi = hi.max(x);
    }
    if lo <= 0.0 || !lo.is_finite() || !hi.is_finite() {
        return f64::INFINITY;
    }
    (hi - lo) / lo
}

struct ParityReport {
    loss_f32: f64,
    loss_bf16: f64,
    loss_abs_delta: f64,
    loss_rel_delta: f64,
    grad_elements: usize,
    grad_all_finite: bool,
    grad_max_abs_delta: f64,
    grad_max_rel_delta: f64,
    grad_l2_rel_delta: f64,
    grad_cosine_similarity: f64,
    passed: bool,
}

fn compare_gradients(
    loss_f32: f64,
    loss_bf16: f64,
    grads_f32: &[Option<Vec<f32>>],
    grads_bf16: &[Option<Vec<f32>>],
) -> Result<ParityReport, String> {
    if !loss_f32.is_finite() || !loss_bf16.is_finite() {
        return Err(format!(
            "non-finite loss detected: f32={loss_f32}, bf16={loss_bf16}"
        ));
    }
    if grads_f32.len() != grads_bf16.len() {
        return Err(format!(
            "parameter gradient count mismatch: {} vs {}",
            grads_f32.len(),
            grads_bf16.len()
        ));
    }
    let loss_abs_delta = (loss_f32 - loss_bf16).abs();
    let loss_rel_delta = loss_abs_delta / loss_f32.abs().max(1e-12);

    let mut grad_elements = 0usize;
    let mut grad_all_finite = true;
    let mut grad_max_abs_delta = 0.0f64;
    let mut grad_max_rel_delta = 0.0f64;
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    let mut bf_sq = 0.0f64;
    let mut dot = 0.0f64;

    for (idx, (gf_opt, gb_opt)) in grads_f32.iter().zip(grads_bf16.iter()).enumerate() {
        let (gf, gb) = match (gf_opt, gb_opt) {
            (Some(a), Some(b)) => (a, b),
            (None, None) => continue,
            (Some(_), None) | (None, Some(_)) => {
                return Err(format!(
                    "gradient presence mismatch at parameter index {idx}"
                ));
            }
        };
        if gf.len() != gb.len() {
            return Err(format!(
                "gradient tensor length mismatch at parameter {idx}: {} vs {}",
                gf.len(),
                gb.len()
            ));
        }
        for (&a, &b) in gf.iter().zip(gb.iter()) {
            grad_elements += 1;
            if !a.is_finite() || !b.is_finite() {
                grad_all_finite = false;
                continue;
            }
            let af = f64::from(a);
            let bf = f64::from(b);
            let d = (af - bf).abs();
            grad_max_abs_delta = grad_max_abs_delta.max(d);
            let rel = d / af.abs().max(1e-3);
            grad_max_rel_delta = grad_max_rel_delta.max(rel);
            diff_sq += d * d;
            ref_sq += af * af;
            bf_sq += bf * bf;
            dot += af * bf;
        }
    }
    let grad_l2_rel_delta = if ref_sq > 0.0 {
        (diff_sq / ref_sq).sqrt()
    } else if diff_sq == 0.0 {
        0.0
    } else {
        f64::INFINITY
    };
    let grad_cosine_similarity = if ref_sq > 0.0 && bf_sq > 0.0 {
        dot / (ref_sq.sqrt() * bf_sq.sqrt())
    } else if ref_sq == 0.0 && bf_sq == 0.0 {
        1.0
    } else {
        0.0
    };

    let passed = grad_all_finite
        && grad_elements > 0
        && loss_rel_delta <= MAX_LOSS_REL_DELTA
        && grad_cosine_similarity >= MIN_GRAD_COSINE_SIM;

    Ok(ParityReport {
        loss_f32,
        loss_bf16,
        loss_abs_delta,
        loss_rel_delta,
        grad_elements,
        grad_all_finite,
        grad_max_abs_delta,
        grad_max_rel_delta,
        grad_l2_rel_delta,
        grad_cosine_similarity,
        passed,
    })
}

fn synthetic_tokens(n: usize, vocab: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(n);
    let mut x = 1u32;
    for i in 0..n {
        x = if i % 97 == 0 {
            (i as u32 / 97 * 31 + 7) % vocab
        } else {
            (5 * x + 3) % vocab
        };
        out.push(x);
    }
    out
}

fn tensor_to_f32_vec(t: &Tensor) -> Result<Vec<f32>, OjasError> {
    match t.host_slice()? {
        HostSlice::F32(s) => Ok(s.to_vec()),
        other => Err(OjasError::Dtype {
            op: "bf16_train_step_bench",
            expected: DType::F32,
            got: other.dtype(),
        }),
    }
}

type TapeStepOutput = (f64, Vec<Option<Vec<f32>>>);

#[allow(clippy::too_many_arguments)]
fn run_tape_step<B: Backend>(
    backend: &B,
    spec: &ModelSpec,
    params: &[Tensor],
    ids: &Tensor,
    targets: &Tensor,
    rope: &Rope,
    mode: AutocastMode,
    read_grads: bool,
) -> Result<TapeStepOutput, OjasError> {
    let mut tape = Tape::new(backend);
    let flat_vars = params
        .iter()
        .map(|t| tape.param(t))
        .collect::<Result<Vec<_>, _>>()?;
    let bound = ModelParams::from_flat(spec, flat_vars.clone())?;
    let loss_var = {
        let _guard = if mode == AutocastMode::Off {
            None
        } else {
            Some(tape.backend().autocast_region(mode)?)
        };
        forward_loss(
            &mut tape,
            spec,
            &bound,
            ids,
            targets,
            rope,
            None,
            DEFAULT_CE_CHUNK,
            ActivationCheckpoint::Off,
        )?
    };
    tape.backward(loss_var)?;
    backend.sync()?;

    if !read_grads {
        return Ok((0.0, Vec::new()));
    }

    let loss_host = backend.download(tape.tensor(&loss_var)?)?;
    let loss_val = f64::from(tensor_to_f32_vec(&loss_host)?[0]);
    let mut grads = Vec::with_capacity(flat_vars.len());
    for var in flat_vars {
        match tape.grad(var)?.present() {
            Some(g) => {
                let host = backend.download(g)?;
                grads.push(Some(tensor_to_f32_vec(&host)?));
            }
            None => grads.push(None),
        }
    }
    Ok((loss_val, grads))
}

fn run_benchmark<B: Backend>(
    backend_name: &str,
    device_name: String,
    inner: B,
    cli: &CliArgs,
    power_source: String,
) -> Result<i32, String> {
    let spec = match cli.model.as_str() {
        "tiny" => ModelSpec::tiny(),
        "nanolab124m" => ModelSpec::nanolab_124m(),
        other => {
            return Err(format!(
                "unknown --model {other:?} (expected tiny or nanolab124m)"
            ))
        }
    };
    let host_budget = Budget::new(4 << 30);
    let host_params = init_params(&spec, 1337, &host_budget).map_err(|e| format!("init: {e}"))?;
    let backend = Autocast::new(inner);
    let bf16_operands = backend.bf16_operands();

    let dev_params: Vec<Tensor> = host_params
        .iter()
        .map(|t| backend.upload(t))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("upload params: {e}"))?;
    let rope = Rope::new(&spec, cli.seq, &host_budget)
        .and_then(|r| r.upload(&backend))
        .map_err(|e| format!("rope: {e}"))?;

    let raw_toks = synthetic_tokens(cli.batch * (cli.seq + 1), spec.vocab as u32);
    let mut in_ids = Vec::with_capacity(cli.batch * cli.seq);
    let mut tgt_ids = Vec::with_capacity(cli.batch * cli.seq);
    for b in 0..cli.batch {
        let off = b * (cli.seq + 1);
        in_ids.extend_from_slice(&raw_toks[off..off + cli.seq]);
        tgt_ids.extend_from_slice(&raw_toks[off + 1..off + 1 + cli.seq]);
    }
    let ids = backend
        .upload(
            &Tensor::from_u32(&in_ids, &[cli.batch, cli.seq], &host_budget)
                .map_err(|e| format!("ids: {e}"))?,
        )
        .map_err(|e| format!("upload ids: {e}"))?;
    let targets = backend
        .upload(
            &Tensor::from_u32(&tgt_ids, &[cli.batch, cli.seq], &host_budget)
                .map_err(|e| format!("targets: {e}"))?,
        )
        .map_err(|e| format!("upload targets: {e}"))?;

    // 1. Pre-timing gradient parity verification against exact f32.
    let (loss_f32, grads_f32) = run_tape_step(
        &backend,
        &spec,
        &dev_params,
        &ids,
        &targets,
        &rope,
        AutocastMode::Off,
        true,
    )
    .map_err(|e| format!("f32 parity step failed: {e}"))?;
    let (loss_bf16, grads_bf16) = run_tape_step(
        &backend,
        &spec,
        &dev_params,
        &ids,
        &targets,
        &rope,
        AutocastMode::Bf16,
        true,
    )
    .map_err(|e| format!("bf16 parity step failed: {e}"))?;

    let parity = compare_gradients(loss_f32, loss_bf16, &grads_f32, &grads_bf16)?;
    eprintln!(
        "parity: loss_f32={:.6} loss_bf16={:.6} loss_rel={:.3e} grad_cos={:.6} grad_l2_rel={:.3e} grad_max_abs={:.3e} passed={}",
        parity.loss_f32,
        parity.loss_bf16,
        parity.loss_rel_delta,
        parity.grad_cosine_similarity,
        parity.grad_l2_rel_delta,
        parity.grad_max_abs_delta,
        parity.passed,
    );
    if !parity.passed {
        return Err(format!(
            "gradient parity failed (all_finite={}, loss_rel={:.3e}, grad_cos={:.6})",
            parity.grad_all_finite, parity.loss_rel_delta, parity.grad_cosine_similarity
        ));
    }

    // 2. Interleaved paired timing rounds.
    let mut f32_rounds = Vec::with_capacity(cli.rounds);
    let mut bf16_rounds = Vec::with_capacity(cli.rounds);
    for round in 0..cli.rounds {
        let order = if round % 2 == 0 {
            [AutocastMode::Off, AutocastMode::Bf16]
        } else {
            [AutocastMode::Bf16, AutocastMode::Off]
        };
        for mode in order {
            for _ in 0..cli.warmup {
                run_tape_step(
                    &backend,
                    &spec,
                    &dev_params,
                    &ids,
                    &targets,
                    &rope,
                    mode,
                    false,
                )
                .map_err(|e| format!("warmup failed: {e}"))?;
            }
            let mut samples = Vec::with_capacity(cli.iters);
            for _ in 0..cli.iters {
                let t0 = Instant::now();
                run_tape_step(
                    &backend,
                    &spec,
                    &dev_params,
                    &ids,
                    &targets,
                    &rope,
                    mode,
                    false,
                )
                .map_err(|e| format!("timed step failed: {e}"))?;
                samples.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            let med = median(samples)?;
            if mode == AutocastMode::Off {
                f32_rounds.push(med);
            } else {
                bf16_rounds.push(med);
            }
        }
    }

    let f32_med = median(f32_rounds.clone())?;
    let bf16_med = median(bf16_rounds.clone())?;
    let f32_spread = self_spread(&f32_rounds);
    let ratios: Vec<f64> = f32_rounds
        .iter()
        .zip(&bf16_rounds)
        .map(|(f, b)| f / b)
        .collect();
    let speedup_med = median(ratios.clone())?;
    let speedup_lo = ratios.iter().copied().fold(f64::INFINITY, f64::min);
    let speedup_hi = ratios.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let ratio_spread = speedup_hi / speedup_lo;

    eprintln!(
        "paired ({} rounds): f32={:.3} ms (self-spread {:.1}%)  bf16={:.3} ms  speedup={:.3}x [{:.3}..{:.3}] (ratio spread {:.3}x)",
        cli.rounds,
        f32_med,
        f32_spread * 100.0,
        bf16_med,
        speedup_med,
        speedup_lo,
        speedup_hi,
        ratio_spread,
    );

    if !f32_spread.is_finite() || f32_spread > MAX_BASELINE_SELF_SPREAD {
        eprintln!(
            "bf16_train_step_bench: baseline f32 self-spread {:.1}% EXCEEDS {:.0}% noise floor; refusing to publish",
            f32_spread * 100.0,
            MAX_BASELINE_SELF_SPREAD * 100.0,
        );
        return Ok(3);
    }
    if !ratio_spread.is_finite() || speedup_lo <= 0.0 || ratio_spread > MAX_PAIRED_RATIO_SPREAD {
        eprintln!(
            "bf16_train_step_bench: paired ratio spread {:.3}x EXCEEDS {:.2}x noise floor; refusing to publish",
            ratio_spread, MAX_PAIRED_RATIO_SPREAD,
        );
        return Ok(3);
    }

    let prov = collect_provenance(device_name, power_source);
    let fmt_vec = |xs: &[f64]| {
        xs.iter()
            .map(|v| format!("{v:.6}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let json = format!(
        "{{\n  \"git_sha\": {},\n  \"dirty_files\": {},\n  \"macos_version\": {},\n  \"device_name\": {},\n  \"power_source\": {},\n  \"backend\": {},\n  \"model\": {},\n  \"batch\": {},\n  \"seq\": {},\n  \"rounds\": {},\n  \"iters\": {},\n  \"warmup\": {},\n  \"bf16_operands\": {},\n  \"parity\": {{\n    \"passed\": {},\n    \"loss_f32\": {:.8},\n    \"loss_bf16\": {:.8},\n    \"loss_abs_delta\": {:.8e},\n    \"loss_rel_delta\": {:.8e},\n    \"grad_elements\": {},\n    \"grad_all_finite\": {},\n    \"grad_max_abs_delta\": {:.8e},\n    \"grad_max_rel_delta\": {:.8e},\n    \"grad_l2_rel_delta\": {:.8e},\n    \"grad_cosine_similarity\": {:.8}\n  }},\n  \"f32_median_ms\": {:.6},\n  \"bf16_median_ms\": {:.6},\n  \"f32_self_spread\": {:.6},\n  \"speedup_median\": {:.6},\n  \"speedup_lo\": {:.6},\n  \"speedup_hi\": {:.6},\n  \"ratio_spread\": {:.6},\n  \"f32_rounds_ms\": [{}],\n  \"bf16_rounds_ms\": [{}]\n}}\n",
        json_quote(&prov.git_sha),
        prov.dirty_files,
        json_quote(&prov.macos_version),
        json_quote(&prov.device_name),
        json_quote(&prov.power_source),
        json_quote(backend_name),
        json_quote(&cli.model),
        cli.batch,
        cli.seq,
        cli.rounds,
        cli.iters,
        cli.warmup,
        bf16_operands,
        parity.passed,
        parity.loss_f32,
        parity.loss_bf16,
        parity.loss_abs_delta,
        parity.loss_rel_delta,
        parity.grad_elements,
        parity.grad_all_finite,
        parity.grad_max_abs_delta,
        parity.grad_max_rel_delta,
        parity.grad_l2_rel_delta,
        parity.grad_cosine_similarity,
        f32_med,
        bf16_med,
        f32_spread,
        speedup_med,
        speedup_lo,
        speedup_hi,
        ratio_spread,
        fmt_vec(&f32_rounds),
        fmt_vec(&bf16_rounds),
    );

    if let Some(ref path) = cli.out_path {
        if let Some(parent) = Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
            }
        }
        fs::write(path, json.as_bytes()).map_err(|e| format!("write {path}: {e}"))?;
    }
    print!("{json}");
    Ok(0)
}

fn main() {
    let raw: Vec<String> = std::env::args().collect();
    let cli = match CliArgs::parse(&raw) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("bf16_train_step_bench: {e}");
            process::exit(2);
        }
    };
    let power_source = match check_power_source(cli.allow_battery) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("bf16_train_step_bench: {e}");
            process::exit(1);
        }
    };
    let budget = Budget::new(48 << 30);
    let outcome = match cli.backend.as_str() {
        "cpu" => run_benchmark(
            "cpu",
            std::env::consts::ARCH.to_string(),
            CpuBackend::new(budget).with_numerics(Numerics::Exact),
            &cli,
            power_source,
        ),
        #[cfg(target_os = "macos")]
        "metal" => match ojas_metal::MetalBackend::new(budget) {
            Ok(be) => {
                let dev = probe_stdout("sysctl", &["-n", "machdep.cpu.brand_string"])
                    .unwrap_or_else(|| "Apple Silicon Metal".to_string());
                run_benchmark("metal", dev, be, &cli, power_source)
            }
            Err(e) => Err(format!("open metal backend: {e}")),
        },
        other => Err(format!(
            "backend {other:?} is unavailable on this OS (supported: cpu{})",
            if cfg!(target_os = "macos") {
                ", metal"
            } else {
                ""
            }
        )),
    };
    match outcome {
        Ok(code) => process::exit(code),
        Err(e) => {
            eprintln!("bf16_train_step_bench: {e}");
            process::exit(1);
        }
    }
}
