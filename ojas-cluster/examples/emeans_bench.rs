//! Interleaved A/B benchmark comparing full-pass Lloyd's `k`-means (fixed 25-iteration and
//! matched-tolerance `tol = 1e-4` on CPU and Metal 4 GPU, plus optional PyTorch/FAISS GPU)
//! against scaling-law `e-means` (`nepochs = 2.0` and `2.6`) across multi-core CPU SIMD/BLAS
//! and Apple Silicon Metal 4 (`F32`, `Bf16AssignF32Stats`, `Bf16`).
//!
//! ```text
//! cargo run --release -p ojas-cluster --example emeans_bench
//! ```

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use ojas_cluster::{
    lloyd_fit, resolve_recipe, ClusterDevice, CpuMath, CpuPool, EmeansConfig, EmeansEngine,
    LloydConfig, MetalPrecision, SplitMix64,
};
use ojas_core::{Budget, OjasError, Tensor};

const ROUNDS: usize = 5;
const LLOYD_ITERS: usize = 25;
const LLOYD_MATCHED_TOL: f32 = 1.0e-4;
const BUDGET_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const INIT_SEED_XOR: u64 = 0x494e_4954_4345_4e54;

/// Maximum acceptable relative timing spread (`(max_ms / min_ms - 1) * 100`).
/// Rows exceeding this threshold are flagged as [`STATUS_NOISY`].
pub const SPREAD_NOISE_THRESHOLD_PCT: f64 = 10.0;
pub const STATUS_OK: &str = "ok";
pub const STATUS_NOISY: &str = "noisy - not quoted";

pub struct ShapeSpec {
    pub id: &'static str,
    pub title: &'static str,
    pub n: usize,
    pub d: usize,
    pub k: usize,
    pub seed: u64,
}

const SHAPES: [ShapeSpec; 2] = [
    ShapeSpec {
        id: "shape_a",
        title: "Shape A (n=100_000, d=128, k=1024)",
        n: 100_000,
        d: 128,
        k: 1_024,
        seed: 0x2026_1110_0128_1024,
    },
    ShapeSpec {
        id: "shape_b",
        title: "Shape B (n=65_536, d=512, k=1024)",
        n: 65_536,
        d: 512,
        k: 1_024,
        seed: 0x2026_1110_0512_1024,
    },
];

pub struct Workload {
    pub spec: &'static ShapeSpec,
    pub x_rows: Vec<f32>,
    pub x: Tensor,
    pub init_centroids: Tensor,
    pub init_mse_f64: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExternalGpuBackend {
    TorchMps,
    TorchCuda,
    FaissGpu,
}

impl ExternalGpuBackend {
    fn id(self) -> &'static str {
        match self {
            Self::TorchMps => "lloyd_25_torch_mps",
            Self::TorchCuda => "lloyd_25_torch_cuda",
            Self::FaissGpu => "lloyd_25_faiss_gpu",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::TorchMps => "Lloyd 25-iter (PyTorch::MPS)",
            Self::TorchCuda => "Lloyd 25-iter (PyTorch::CUDA)",
            Self::FaissGpu => "Lloyd 25-iter (FAISS::GPU)",
        }
    }

    fn tag(self) -> &'static str {
        match self {
            Self::TorchMps => "torch_mps",
            Self::TorchCuda => "torch_cuda",
            Self::FaissGpu => "faiss_gpu",
        }
    }
}

enum ContenderKind<'a> {
    LloydCpu {
        cfg: LloydConfig,
        expect_full_iters: bool,
    },
    LloydGpu {
        engine: &'a EmeansEngine,
        max_iters: usize,
        tol: f32,
        seed: u64,
        expect_full_iters: bool,
    },
    ExternalGpuLloyd {
        backend: ExternalGpuBackend,
        max_iters: usize,
    },
    Emeans {
        engine: &'a EmeansEngine,
        cfg: EmeansConfig,
    },
}

struct Contender<'a> {
    id: &'static str,
    label: &'static str,
    is_gpu: bool,
    kind: ContenderKind<'a>,
}

#[derive(Clone)]
struct RoundSample {
    elapsed_ms: f64,
    mse_f64: f64,
    non_empty: usize,
    revived: usize,
    iters: usize,
}

pub struct CachedMse {
    pub bits: Vec<u32>,
    pub labels: Vec<u32>,
    pub cluster_counts: Vec<u64>,
    pub revived: usize,
    pub mse_f64: f64,
}

/// Result of running full-pass Lloyd's `k`-means through an [`EmeansEngine`]
/// (`batch_size = n`, `alpha0 = 1.0`, `unused_threshold = 0.0`, 1 epoch per iteration).
pub struct EngineLloydFit {
    pub centroids: Tensor,
    pub labels: Vec<u32>,
    pub cluster_counts: Vec<u64>,
    pub iters_run: usize,
}

/// Compute `(spread_ms, spread_pct)` from `min_ms` and `max_ms`.
#[inline]
pub fn compute_spread(min_ms: f64, max_ms: f64) -> (f64, f64) {
    let spread_ms = max_ms - min_ms;
    let spread_pct = if min_ms > 0.0 {
        (max_ms / min_ms - 1.0) * 100.0
    } else if max_ms > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };
    (spread_ms, spread_pct)
}

/// Returns `true` when `spread_pct` exceeds the 10% noise floor (or is non-finite).
#[inline]
pub fn is_noisy_spread(spread_pct: f64) -> bool {
    !spread_pct.is_finite() || spread_pct > SPREAD_NOISE_THRESHOLD_PCT
}

/// Human-readable spread gate status (`"ok"` or `"noisy - not quoted"`).
#[inline]
pub fn spread_status(spread_pct: f64) -> &'static str {
    if is_noisy_spread(spread_pct) {
        STATUS_NOISY
    } else {
        STATUS_OK
    }
}

/// Execute full-pass Lloyd's `k`-means on an [`EmeansEngine`] (CPU or Metal 4 GPU).
///
/// Each pass runs one full epoch (`nepochs = 1.0`, `batch_size = Some(n)`, `alpha0 = Some(1.0)`,
/// `unused_threshold = Some(0.0)`, `init_usage = 0.0`) so every row is assigned to its nearest
/// centroid on the engine's compute substrate and accumulated into closing centroids without
/// mini-batch EMA decay or dead-cluster split revival. When `tol > 0.0`, stops early once the
/// maximum centroid L2 shift across all `k` clusters falls at or below `tol`.
pub fn engine_lloyd_fit(
    engine: &EmeansEngine,
    x: &Tensor,
    init_centroids: &Tensor,
    k: usize,
    max_iters: usize,
    tol: f32,
    seed: u64,
) -> Result<EngineLloydFit, OjasError> {
    let n = x.shape()[0];
    let d = x.shape()[1];
    let mut step_cfg = EmeansConfig::new(k);
    step_cfg.nepochs = 1.0;
    step_cfg.batch_size = Some(n);
    step_cfg.alpha0 = Some(1.0);
    step_cfg.unused_threshold = Some(0.0);
    step_cfg.init_usage = 0.0;
    step_cfg.seed = seed;
    step_cfg.capture_assignments = true;

    let tol_sq = f64::from(tol) * f64::from(tol);
    let mut centroids = init_centroids.clone();
    let mut last_labels = Vec::new();
    let mut last_counts = Vec::new();
    let mut iters_run = 0_usize;

    for _iter in 0..max_iters {
        let fit = engine.fit_with_init(x, &centroids, &step_cfg)?;
        iters_run += 1;

        let converged = if tol > 0.0 {
            let prev = centroids.f32_slice()?;
            let next = fit.centroids.f32_slice()?;
            let mut max_shift_sq = 0.0_f64;
            for j in 0..k {
                let mut shift_sq = 0.0_f64;
                let base = j * d;
                for m in 0..d {
                    let diff = f64::from(next[base + m]) - f64::from(prev[base + m]);
                    shift_sq += diff * diff;
                }
                if shift_sq > max_shift_sq {
                    max_shift_sq = shift_sq;
                }
            }
            max_shift_sq <= tol_sq
        } else {
            false
        };

        centroids = fit.centroids;
        last_labels = fit.labels;
        last_counts = fit.cluster_counts;

        if converged {
            break;
        }
    }

    Ok(EngineLloydFit {
        centroids,
        labels: last_labels,
        cluster_counts: last_counts,
        iters_run,
    })
}

fn cmd_line(prog: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(prog).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8(out.stdout).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn detect_cpu_brand() -> String {
    if let Some(brand) = cmd_line("sysctl", &["-n", "machdep.cpu.brand_string"]) {
        return brand;
    }
    if let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") {
        for line in cpuinfo.lines() {
            if let Some(rest) = line.strip_prefix("model name") {
                if let Some((_, val)) = rest.split_once(':') {
                    let trimmed = val.trim();
                    if !trimmed.is_empty() {
                        return trimmed.to_string();
                    }
                }
            }
        }
    }
    std::env::consts::ARCH.to_string()
}

fn detect_os_version() -> String {
    if let Some(ver) = cmd_line("sw_vers", &["-productVersion"]) {
        format!("macOS {ver} ({})", std::env::consts::ARCH)
    } else {
        format!("{} ({})", std::env::consts::OS, std::env::consts::ARCH)
    }
}

fn detect_rustc_version() -> String {
    cmd_line("rustc", &["--version"]).unwrap_or_else(|| "rustc (unknown)".to_string())
}

fn detect_loadavg() -> String {
    if let Some(s) = cmd_line("sysctl", &["-n", "vm.loadavg"]) {
        return s
            .trim_matches(|c| c == '{' || c == '}' || c == ' ')
            .to_string();
    }
    if let Ok(text) = fs::read_to_string("/proc/loadavg") {
        let parts: Vec<&str> = text.split_whitespace().take(3).collect();
        if parts.len() == 3 {
            return parts.join(" ");
        }
    }
    "n/a".to_string()
}

fn probe_external_gpu_baseline() -> Option<ExternalGpuBackend> {
    let probe_script = r#"
import sys
try:
    import torch
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("torch_mps")
        sys.exit(0)
    if torch.cuda.is_available():
        print("torch_cuda")
        sys.exit(0)
except Exception:
    pass
try:
    import faiss
    if hasattr(faiss, "get_num_gpus") and faiss.get_num_gpus() > 0:
        print("faiss_gpu")
        sys.exit(0)
except Exception:
    pass
print("none")
"#;
    let out = cmd_line("python3", &["-c", probe_script])?;
    match out.as_str() {
        "torch_mps" => Some(ExternalGpuBackend::TorchMps),
        "torch_cuda" => Some(ExternalGpuBackend::TorchCuda),
        "faiss_gpu" => Some(ExternalGpuBackend::FaissGpu),
        _ => None,
    }
}

struct ExternalGpuOutput {
    elapsed_ms: f64,
    centroids: Vec<f32>,
    labels: Vec<u32>,
    counts: Vec<u64>,
}

fn run_external_gpu_lloyd(
    backend: ExternalGpuBackend,
    workload: &Workload,
    max_iters: usize,
) -> Result<ExternalGpuOutput, OjasError> {
    let n = workload.spec.n;
    let d = workload.spec.d;
    let k = workload.spec.k;
    let tmp_dir: PathBuf = std::env::temp_dir().join(format!(
        "ojas_emeans_ext_{}_{}",
        std::process::id(),
        workload.spec.id
    ));
    let x_path = tmp_dir.join("x.f32");
    let init_path = tmp_dir.join("init.f32");
    let out_c_path = tmp_dir.join("centroids.f32");
    let out_l_path = tmp_dir.join("labels.u32");

    let io_err = |msg: String| OjasError::Unsupported {
        op: "emeans_bench_external_gpu",
        detail: msg,
    };

    fs::create_dir_all(&tmp_dir).map_err(|e| io_err(format!("create temp dir: {e}")))?;
    let write_f32s = |path: &PathBuf, data: &[f32]| -> Result<(), OjasError> {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_ne_bytes());
        }
        fs::write(path, bytes).map_err(|e| io_err(format!("write {}: {e}", path.display())))
    };
    write_f32s(&x_path, &workload.x_rows)?;
    write_f32s(&init_path, workload.init_centroids.f32_slice()?)?;

    let runner_script = r#"
import sys, time
import numpy as np

backend, x_path, init_path, out_c_path, out_l_path, n, d, k, iters = sys.argv[1:]
n, d, k, iters = int(n), int(d), int(k), int(iters)
x_np = np.fromfile(x_path, dtype=np.float32).reshape(n, d)
c_np = np.fromfile(init_path, dtype=np.float32).reshape(k, d)

if backend in ("torch_mps", "torch_cuda"):
    import torch
    dev = torch.device("mps" if backend == "torch_mps" else "cuda")
    sync = torch.mps.synchronize if backend == "torch_mps" else torch.cuda.synchronize
    x = torch.from_numpy(x_np).to(dev)
    c = torch.from_numpy(c_np).to(dev)
    x_norm = (x * x).sum(dim=1, keepdim=True)
    sync()
    t0 = time.perf_counter()
    labels = None
    for _ in range(iters):
        c_norm = (c * c).sum(dim=1).unsqueeze(0)
        dists = x_norm + c_norm - 2.0 * (x @ c.T)
        labels = torch.argmin(dists, dim=1)
        sums = torch.zeros_like(c)
        sums.index_add_(0, labels, x)
        counts = torch.bincount(labels, minlength=k).to(x.dtype).unsqueeze(1)
        mask = counts > 0
        c = torch.where(mask, sums / counts.clamp_min(1.0), c)
    sync()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    c.cpu().numpy().astype(np.float32).tofile(out_c_path)
    labels.cpu().numpy().astype(np.uint32).tofile(out_l_path)
    print(f"{elapsed_ms:.6f}")
elif backend == "faiss_gpu":
    import faiss
    km = faiss.Kmeans(d, k, niter=iters, gpu=True, verbose=False, max_points_per_centroid=n)
    t0 = time.perf_counter()
    km.train(x_np, init_centroids=c_np)
    _, idx = km.index.search(x_np, 1)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    km.centroids.astype(np.float32).tofile(out_c_path)
    idx.reshape(-1).astype(np.uint32).tofile(out_l_path)
    print(f"{elapsed_ms:.6f}")
else:
    raise SystemExit(f"unknown backend: {backend}")
"#;

    let output = Command::new("python3")
        .args([
            "-c",
            runner_script,
            backend.tag(),
            x_path.to_str().unwrap_or(""),
            init_path.to_str().unwrap_or(""),
            out_c_path.to_str().unwrap_or(""),
            out_l_path.to_str().unwrap_or(""),
            &n.to_string(),
            &d.to_string(),
            &k.to_string(),
            &max_iters.to_string(),
        ])
        .output();

    let result = (|| -> Result<ExternalGpuOutput, OjasError> {
        let out = output.map_err(|e| io_err(format!("spawn python3: {e}")))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(io_err(format!("python3 external GPU failed: {stderr}")));
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        let elapsed_ms: f64 = stdout
            .trim()
            .parse()
            .map_err(|e| io_err(format!("parse elapsed_ms '{stdout}': {e}")))?;

        let c_bytes =
            fs::read(&out_c_path).map_err(|e| io_err(format!("read centroids output: {e}")))?;
        let l_bytes =
            fs::read(&out_l_path).map_err(|e| io_err(format!("read labels output: {e}")))?;
        if c_bytes.len() != k * d * 4 || l_bytes.len() != n * 4 {
            return Err(io_err(
                "external GPU output byte length mismatch".to_string(),
            ));
        }
        let centroids: Vec<f32> = c_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_ne_bytes(b))
            .collect();
        let labels: Vec<u32> = l_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| u32::from_ne_bytes(b))
            .collect();
        let mut counts = vec![0_u64; k];
        for &lbl in &labels {
            if (lbl as usize) < k {
                counts[lbl as usize] += 1;
            }
        }
        Ok(ExternalGpuOutput {
            elapsed_ms,
            centroids,
            labels,
            counts,
        })
    })();

    let _ = fs::remove_dir_all(&tmp_dir);
    result
}

fn try_open_metal(
    precision: MetalPrecision,
    budget: &Budget,
) -> Result<Option<EmeansEngine>, OjasError> {
    let compiled_with_metal = cfg!(all(target_os = "macos", feature = "metal"));
    let allow_no_gpu = std::env::var("OJAS_ALLOW_NO_GPU").ok().as_deref() == Some("1");
    match EmeansEngine::new(ClusterDevice::Metal { precision }, budget) {
        Ok(engine) => Ok(Some(engine)),
        Err(OjasError::Unsupported { .. }) if !compiled_with_metal => Ok(None),
        Err(err) if allow_no_gpu => {
            eprintln!("SKIP (OJAS_ALLOW_NO_GPU=1): Metal {precision:?} unavailable: {err}");
            Ok(None)
        }
        Err(err) => Err(err),
    }
}

#[inline]
fn standard_normal_pair(rng: &mut SplitMix64) -> (f64, f64) {
    let u1 = ((rng.next_u64() >> 11) | 1) as f64 * (1.0 / ((1_u64 << 53) as f64));
    let u2 = (rng.next_u64() >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64));
    let r = (-2.0 * u1.ln()).sqrt();
    let theta = 2.0 * std::f64::consts::PI * u2;
    (r * theta.cos(), r * theta.sin())
}

fn fill_normal_f32(rng: &mut SplitMix64, scale: f64, dst: &mut [f32]) {
    let mut i = 0;
    while i + 1 < dst.len() {
        let (z0, z1) = standard_normal_pair(rng);
        dst[i] = (z0 * scale) as f32;
        dst[i + 1] = (z1 * scale) as f32;
        i += 2;
    }
    if i < dst.len() {
        let (z0, _) = standard_normal_pair(rng);
        dst[i] = (z0 * scale) as f32;
    }
}

/// Build a deterministic Zipf-weighted Gaussian mixture in `R^d` plus shared Forgy `init_centroids`.
///
/// Component centers have unit expected L2 norm (`sigma_center = 1 / sqrt(d)`) and within-cluster
/// perturbations have expected L2 norm `0.25` (`sigma_noise = 0.25 / sqrt(d)`). Power-law component
/// weights `w_j proportional to (j + 16)^(-0.75)` produce realistic cluster mass skew so uniform
/// Forgy initialization seeds multiple centroids inside dense modes while leaving tail clusters
/// unseeded, exercising both MSE convergence and `e-means` Gumbel split revival.
pub fn build_workload(
    spec: &'static ShapeSpec,
    eval_workers: usize,
    budget: &Budget,
) -> Result<Workload, OjasError> {
    let n = spec.n;
    let d = spec.d;
    let k = spec.k;
    let mut rng = SplitMix64::new(spec.seed);

    let inv_sqrt_d = 1.0 / (d as f64).sqrt();
    let center_scale = inv_sqrt_d;
    let noise_scale = 0.25 * inv_sqrt_d;

    let mut true_centers = vec![0.0_f32; k * d];
    fill_normal_f32(&mut rng, center_scale, &mut true_centers);

    let mut cdf = Vec::with_capacity(k);
    let mut weight_sum = 0.0_f64;
    for j in 0..k {
        weight_sum += ((j + 16) as f64).powf(-0.75);
        cdf.push(weight_sum);
    }
    for val in &mut cdf {
        *val /= weight_sum;
    }
    if let Some(last) = cdf.last_mut() {
        *last = 1.0;
    }

    let mut x_rows = vec![0.0_f32; n * d];
    let mut noise_buf = vec![0.0_f32; d];
    for r in 0..n {
        let u = (rng.next_u64() >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64));
        let comp = cdf.partition_point(|&p| p < u).min(k - 1);
        fill_normal_f32(&mut rng, noise_scale, &mut noise_buf);
        let c_row = &true_centers[comp * d..(comp + 1) * d];
        let x_row = &mut x_rows[r * d..(r + 1) * d];
        for col in 0..d {
            x_row[col] = c_row[col] + noise_buf[col];
        }
    }

    // Shared Forgy initialization: sample `k` distinct rows uniformly without replacement.
    let mut indices: Vec<u32> = (0..(n as u32)).collect();
    let mut init_rng = SplitMix64::new(SplitMix64::mix(spec.seed ^ INIT_SEED_XOR));
    for i in 0..k {
        let rem = (n - i) as u64;
        let pick = i + (init_rng.next_bounded_u64(rem) as usize);
        indices.swap(i, pick);
    }
    let mut init_c = vec![0.0_f32; k * d];
    for (j, &row_idx) in indices[..k].iter().enumerate() {
        let src_start = (row_idx as usize) * d;
        init_c[j * d..(j + 1) * d].copy_from_slice(&x_rows[src_start..src_start + d]);
    }

    let init_mse_f64 = exact_euclidean_mse_f64(&x_rows, &init_c, n, d, k, eval_workers);
    let x = Tensor::from_f32(&x_rows, &[n, d], budget)?;
    let init_centroids = Tensor::from_f32(&init_c, &[k, d], budget)?;

    Ok(Workload {
        spec,
        x_rows,
        x,
        init_centroids,
        init_mse_f64,
    })
}

/// Evaluate exact `f64` mean squared Euclidean distance `mean_i min_j sum_col (x[i,col] - c[j,col])^2`
/// with zero `||x||^2 + ||c||^2 - 2<x,c>` cancellation.
pub fn exact_euclidean_mse_f64(
    x: &[f32],
    centroids: &[f32],
    n: usize,
    d: usize,
    k: usize,
    workers: usize,
) -> f64 {
    assert_eq!(x.len(), n * d);
    assert_eq!(centroids.len(), k * d);

    let c_f64: Vec<f64> = centroids.iter().map(|&v| f64::from(v)).collect();
    let num_workers = workers.max(1).min(n);
    let rows_per_worker = n.div_ceil(num_workers);

    let per_worker_bests: Vec<Vec<f64>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(num_workers);
        let c_ref = &c_f64;
        for w in 0..num_workers {
            let r_start = w * rows_per_worker;
            if r_start >= n {
                break;
            }
            let r_end = (r_start + rows_per_worker).min(n);
            let x_slice = &x[r_start * d..r_end * d];
            handles.push(scope.spawn(move || {
                let mut x_row_f64 = vec![0.0_f64; d];
                let mut bests = Vec::with_capacity(r_end - r_start);
                let k4 = k / 4 * 4;
                for r in 0..(r_end - r_start) {
                    let xr = &x_slice[r * d..(r + 1) * d];
                    for (dst, &src) in x_row_f64.iter_mut().zip(xr.iter()) {
                        *dst = f64::from(src);
                    }
                    let mut best = f64::INFINITY;
                    let mut j = 0_usize;
                    while j < k4 {
                        let c0 = &c_ref[j * d..(j + 1) * d];
                        let c1 = &c_ref[(j + 1) * d..(j + 2) * d];
                        let c2 = &c_ref[(j + 2) * d..(j + 3) * d];
                        let c3 = &c_ref[(j + 3) * d..(j + 4) * d];
                        let mut s0 = 0.0_f64;
                        let mut s1 = 0.0_f64;
                        let mut s2 = 0.0_f64;
                        let mut s3 = 0.0_f64;
                        for col in 0..d {
                            let xv = x_row_f64[col];
                            let d0 = xv - c0[col];
                            let d1 = xv - c1[col];
                            let d2 = xv - c2[col];
                            let d3 = xv - c3[col];
                            s0 += d0 * d0;
                            s1 += d1 * d1;
                            s2 += d2 * d2;
                            s3 += d3 * d3;
                        }
                        if s0 < best {
                            best = s0;
                        }
                        if s1 < best {
                            best = s1;
                        }
                        if s2 < best {
                            best = s2;
                        }
                        if s3 < best {
                            best = s3;
                        }
                        j += 4;
                    }
                    while j < k {
                        let cj = &c_ref[j * d..(j + 1) * d];
                        let mut sj = 0.0_f64;
                        for col in 0..d {
                            let diff = x_row_f64[col] - cj[col];
                            sj += diff * diff;
                        }
                        if sj < best {
                            best = sj;
                        }
                        j += 1;
                    }
                    bests.push(best);
                }
                bests
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("MSE evaluation thread panicked"))
            .collect()
    });

    let mut total = 0.0_f64;
    for chunk in per_worker_bests {
        for best in chunk {
            total += best;
        }
    }
    total / (n as f64)
}

fn run_contender_once(
    contender: &Contender<'_>,
    workload: &Workload,
    budget: &Budget,
    eval_workers: usize,
    run_tag: &str,
    mse_cache: &mut Vec<CachedMse>,
) -> Result<RoundSample, OjasError> {
    match &contender.kind {
        ContenderKind::LloydCpu {
            cfg,
            expect_full_iters,
        } => {
            let t0 = Instant::now();
            let fit = lloyd_fit(&workload.x, Some(&workload.init_centroids), cfg, budget)?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

            let iters = fit.iter_objectives.len();
            if *expect_full_iters {
                assert_eq!(
                    iters, cfg.max_iters,
                    "lloyd_fit must execute all {} passes unconditionally (tol = 0.0)",
                    cfg.max_iters
                );
            } else {
                assert!(
                    (1..=cfg.max_iters).contains(&iters),
                    "lloyd_fit iter count {iters} out of range 1..={}",
                    cfg.max_iters
                );
            }
            assert_eq!(fit.labels.len(), workload.spec.n);
            let c_slice = fit.centroids.f32_slice()?;
            let non_empty = fit.cluster_counts.iter().filter(|&&c| c > 0).count();
            let mse_f64 = lookup_or_eval_mse(
                workload.spec,
                contender.id,
                run_tag,
                &workload.x_rows,
                c_slice,
                &fit.labels,
                &fit.cluster_counts,
                0,
                eval_workers,
                mse_cache,
            );
            Ok(RoundSample {
                elapsed_ms,
                mse_f64,
                non_empty,
                revived: 0,
                iters,
            })
        }
        ContenderKind::LloydGpu {
            engine,
            max_iters,
            tol,
            seed,
            expect_full_iters,
        } => {
            let t0 = Instant::now();
            let fit = engine_lloyd_fit(
                engine,
                &workload.x,
                &workload.init_centroids,
                workload.spec.k,
                *max_iters,
                *tol,
                *seed,
            )?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

            if *expect_full_iters {
                assert_eq!(
                    fit.iters_run, *max_iters,
                    "GPU lloyd must execute all {max_iters} passes unconditionally (tol = 0.0)"
                );
            } else {
                assert!(
                    (1..=*max_iters).contains(&fit.iters_run),
                    "GPU lloyd iter count {} out of range 1..={max_iters}",
                    fit.iters_run
                );
            }
            assert_eq!(fit.labels.len(), workload.spec.n);
            let c_slice = fit.centroids.f32_slice()?;
            let non_empty = fit.cluster_counts.iter().filter(|&&c| c > 0).count();
            let mse_f64 = lookup_or_eval_mse(
                workload.spec,
                contender.id,
                run_tag,
                &workload.x_rows,
                c_slice,
                &fit.labels,
                &fit.cluster_counts,
                0,
                eval_workers,
                mse_cache,
            );
            Ok(RoundSample {
                elapsed_ms,
                mse_f64,
                non_empty,
                revived: 0,
                iters: fit.iters_run,
            })
        }
        ContenderKind::ExternalGpuLloyd { backend, max_iters } => {
            let ExternalGpuOutput {
                elapsed_ms,
                centroids,
                labels,
                counts,
            } = run_external_gpu_lloyd(*backend, workload, *max_iters)?;
            let non_empty = counts.iter().filter(|&&c| c > 0).count();
            let mse_f64 = exact_euclidean_mse_f64(
                &workload.x_rows,
                &centroids,
                workload.spec.n,
                workload.spec.d,
                workload.spec.k,
                eval_workers,
            );
            if mse_cache.is_empty() {
                mse_cache.push(CachedMse {
                    bits: centroids.iter().map(|v| v.to_bits()).collect(),
                    labels,
                    cluster_counts: counts,
                    revived: 0,
                    mse_f64,
                });
            }
            Ok(RoundSample {
                elapsed_ms,
                mse_f64,
                non_empty,
                revived: 0,
                iters: *max_iters,
            })
        }
        ContenderKind::Emeans { engine, cfg } => {
            let t0 = Instant::now();
            let fit = engine.fit_with_init(&workload.x, &workload.init_centroids, cfg)?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

            assert_eq!(fit.labels.len(), workload.spec.n);
            let c_slice = fit.centroids.f32_slice()?;
            let non_empty = fit.cluster_counts.iter().filter(|&&c| c > 0).count();
            let revived = fit.epoch_stats.iter().map(|s| s.revived_clusters).sum();
            let iters = fit.epoch_stats.len();
            let mse_f64 = lookup_or_eval_mse(
                workload.spec,
                contender.id,
                run_tag,
                &workload.x_rows,
                c_slice,
                &fit.labels,
                &fit.cluster_counts,
                revived,
                eval_workers,
                mse_cache,
            );
            Ok(RoundSample {
                elapsed_ms,
                mse_f64,
                non_empty,
                revived,
                iters,
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn lookup_or_eval_mse(
    spec: &ShapeSpec,
    contender_id: &str,
    run_tag: &str,
    x_rows: &[f32],
    centroids: &[f32],
    labels: &[u32],
    cluster_counts: &[u64],
    revived: usize,
    eval_workers: usize,
    cache: &mut Vec<CachedMse>,
) -> f64 {
    let bits: Vec<u32> = centroids.iter().map(|v| v.to_bits()).collect();
    if let Some(baseline) = cache.first() {
        if bits != baseline.bits {
            let mse_f64 =
                exact_euclidean_mse_f64(x_rows, centroids, spec.n, spec.d, spec.k, eval_workers);
            let (first_idx, (&wb, &rb)) = baseline
                .bits
                .iter()
                .zip(bits.iter())
                .enumerate()
                .find(|(_, (a, b))| a != b)
                .expect("bits differed from warmup baseline");
            let cluster = first_idx / spec.d;
            let col = first_idx % spec.d;
            let warm_mse = baseline.mse_f64;
            cache.push(CachedMse {
                bits,
                labels: labels.to_vec(),
                cluster_counts: cluster_counts.to_vec(),
                revived,
                mse_f64,
            });
            panic!(
                "repeat-run non-determinism on shape={} contender={} ({run_tag}): \
                 unique_centroid_hashes={} != 1; first centroid bit mismatch at \
                 cluster={cluster} col={col} (warmup={:#010x} [{}] mse={warm_mse:.8} vs \
                 {run_tag}={:#010x} [{}] mse={mse_f64:.8})",
                spec.id,
                contender_id,
                cache.len(),
                wb,
                f32::from_bits(wb),
                rb,
                f32::from_bits(rb),
            );
        }
        assert_eq!(
            revived, baseline.revived,
            "repeat-run non-determinism on shape={} contender={} ({run_tag}): revived_clusters {} != warmup {}",
            spec.id, contender_id, revived, baseline.revived
        );
        assert_eq!(
            cluster_counts,
            baseline.cluster_counts.as_slice(),
            "repeat-run non-determinism on shape={} contender={} ({run_tag}): cluster_counts diverged from warmup",
            spec.id,
            contender_id
        );
        assert_eq!(
            labels,
            baseline.labels.as_slice(),
            "repeat-run non-determinism on shape={} contender={} ({run_tag}): labels diverged from warmup",
            spec.id,
            contender_id
        );
        return baseline.mse_f64;
    }

    let mse_f64 = exact_euclidean_mse_f64(x_rows, centroids, spec.n, spec.d, spec.k, eval_workers);
    cache.push(CachedMse {
        bits,
        labels: labels.to_vec(),
        cluster_counts: cluster_counts.to_vec(),
        revived,
        mse_f64,
    });
    mse_f64
}

pub fn min_f64(xs: &[f64]) -> f64 {
    xs.iter().copied().fold(f64::INFINITY, f64::min)
}

pub fn max_f64(xs: &[f64]) -> f64 {
    xs.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

pub fn median_f64(xs: &[f64]) -> f64 {
    let mut sorted = xs.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

pub struct RowSummary {
    pub id: &'static str,
    pub label: &'static str,
    pub iters: usize,
    pub c_min: f64,
    pub c_med: f64,
    pub c_max: f64,
    pub spread_ms: f64,
    pub spread_pct: f64,
    pub noisy: bool,
    pub status: &'static str,
    pub c_mse: f64,
    pub mse_delta_pct: f64,
    pub mse_ratio: f64,
    pub cpu_speedup_min: f64,
    pub cpu_speedup_med: f64,
    pub gpu_speedup_min: Option<f64>,
    pub gpu_speedup_med: Option<f64>,
    pub paired_med: f64,
    pub paired_min: f64,
    pub paired_max: f64,
    pub non_empty: usize,
    pub revived: usize,
    pub unique_hashes: usize,
}

fn fmt_opt_speedup(v: Option<f64>) -> String {
    match v {
        Some(x) => format!("{x:>9.2}x"),
        None => format!("{:>10}", "n/a"),
    }
}

fn fmt_opt_speedup_raw(v: Option<f64>) -> String {
    match v {
        Some(x) => format!("{x:.3}"),
        None => "n/a".to_string(),
    }
}

pub fn format_summary_row(row: &RowSummary, k: usize) -> String {
    format!(
        "| {:<41} | {:>5} | {:>9.2} | {:>9.2} | {:>9.2} | {:>7.2} ({:>5.1}%) | {:<18} | {:>10.6} | {:>+6.2}% ({:.4}x) | {:>9.2}x | {:>9.2}x | {:>10} | {:>10} | {:>5.2}x [{:>5.2}-{:>5.2}x] | {:>4}/{:<4} | {:>7} |",
        row.label,
        row.iters,
        row.c_min,
        row.c_med,
        row.c_max,
        row.spread_ms,
        row.spread_pct,
        row.status,
        row.c_mse,
        row.mse_delta_pct,
        row.mse_ratio,
        row.cpu_speedup_min,
        row.cpu_speedup_med,
        fmt_opt_speedup(row.gpu_speedup_min),
        fmt_opt_speedup(row.gpu_speedup_med),
        row.paired_med,
        row.paired_min,
        row.paired_max,
        row.non_empty,
        k,
        row.revived,
    )
}

fn emeans_cfg(k: usize, nepochs: f64, seed: u64) -> EmeansConfig {
    let mut cfg = EmeansConfig::new(k);
    cfg.nepochs = nepochs;
    cfg.seed = seed;
    cfg.capture_assignments = true;
    cfg
}

fn run_bench() -> Result<(), OjasError> {
    let budget = Budget::new(BUDGET_BYTES);
    let pool_probe = CpuPool::new(None)?;
    let cpu_pool_threads = pool_probe.threads();
    drop(pool_probe);
    let host_parallelism = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let eval_workers = host_parallelism.clamp(1, 12);

    let cpu_engine = EmeansEngine::new(
        ClusterDevice::Cpu {
            threads: None,
            math: CpuMath::Fast,
        },
        &budget,
    )?;
    let metal_f32 = try_open_metal(MetalPrecision::F32, &budget)?;
    let metal_mixed = try_open_metal(MetalPrecision::Bf16AssignF32Stats, &budget)?;
    let metal_bf16 = try_open_metal(MetalPrecision::Bf16, &budget)?;
    let metal_active = metal_f32.is_some() && metal_mixed.is_some() && metal_bf16.is_some();
    let external_gpu = probe_external_gpu_baseline();

    println!("# ojas-cluster e-means vs CPU/GPU Lloyd A/B benchmark");
    println!("cpu_brand: {}", detect_cpu_brand());
    println!("os: {}", detect_os_version());
    println!("rustc: {}", detect_rustc_version());
    println!(
        "cpu_threads: pool={} host_available_parallelism={} simd_backend={}",
        cpu_pool_threads,
        host_parallelism,
        ojas_simd::backend_name()
    );
    println!(
        "metal_4_gpu: {}",
        if metal_active {
            "enabled (Lloyd25/tol F32 + e-means F32, Bf16AssignF32Stats, Bf16)"
        } else {
            "skipped"
        }
    );
    println!(
        "external_gpu_baseline: {}",
        match external_gpu {
            Some(b) => b.label(),
            None => "skipped (no PyTorch MPS/CUDA or FAISS GPU detected)",
        }
    );
    println!(
        "protocol: 1 untimed warmup per contender + {ROUNDS} cyclic-interleaved paired rounds per shape"
    );
    println!(
        "spread_gate: spread_pct > {:.1}% flagged as '{}'",
        SPREAD_NOISE_THRESHOLD_PCT, STATUS_NOISY
    );
    println!("objective: exact f64 Euclidean MSE = (1/n) * sum_i min_j ||x_i - c_j||_2^2");
    println!("loadavg_start: {}", detect_loadavg());
    println!();

    for spec in &SHAPES {
        let workload = build_workload(spec, eval_workers, &budget)?;
        let cfg_20 = emeans_cfg(spec.k, 2.0, spec.seed);
        let cfg_26 = emeans_cfg(spec.k, 2.6, spec.seed);
        let rec_20 = resolve_recipe(spec.n, spec.d, &cfg_20)?;
        let rec_26 = resolve_recipe(spec.n, spec.d, &cfg_26)?;

        let mut lloyd_25_cfg = LloydConfig::new(spec.k);
        lloyd_25_cfg.max_iters = LLOYD_ITERS;
        lloyd_25_cfg.tol = 0.0;
        lloyd_25_cfg.seed = spec.seed;
        lloyd_25_cfg.threads = None;
        lloyd_25_cfg.math = CpuMath::Fast;

        let mut lloyd_tol_cfg = lloyd_25_cfg.clone();
        lloyd_tol_cfg.tol = LLOYD_MATCHED_TOL;

        let mut contenders = vec![
            Contender {
                id: "lloyd_25_cpu_fast",
                label: "Lloyd 25-iter (CpuMath::Fast)",
                is_gpu: false,
                kind: ContenderKind::LloydCpu {
                    cfg: lloyd_25_cfg,
                    expect_full_iters: true,
                },
            },
            Contender {
                id: "lloyd_tol_cpu_fast",
                label: "Lloyd tol=1e-4 (CpuMath::Fast)",
                is_gpu: false,
                kind: ContenderKind::LloydCpu {
                    cfg: lloyd_tol_cfg,
                    expect_full_iters: false,
                },
            },
            Contender {
                id: "emeans_t2.0_cpu_fast",
                label: "e-means T=2.0 (CpuMath::Fast)",
                is_gpu: false,
                kind: ContenderKind::Emeans {
                    engine: &cpu_engine,
                    cfg: cfg_20.clone(),
                },
            },
            Contender {
                id: "emeans_t2.6_cpu_fast",
                label: "e-means T=2.6 (CpuMath::Fast)",
                is_gpu: false,
                kind: ContenderKind::Emeans {
                    engine: &cpu_engine,
                    cfg: cfg_26.clone(),
                },
            },
        ];

        let mut gpu_baseline_idx: Option<usize> = None;

        if let Some(ref eng) = metal_f32 {
            gpu_baseline_idx = Some(contenders.len());
            contenders.push(Contender {
                id: "lloyd_25_metal_f32",
                label: "Lloyd 25-iter (Metal::F32)",
                is_gpu: true,
                kind: ContenderKind::LloydGpu {
                    engine: eng,
                    max_iters: LLOYD_ITERS,
                    tol: 0.0,
                    seed: spec.seed,
                    expect_full_iters: true,
                },
            });
            contenders.push(Contender {
                id: "lloyd_tol_metal_f32",
                label: "Lloyd tol=1e-4 (Metal::F32)",
                is_gpu: true,
                kind: ContenderKind::LloydGpu {
                    engine: eng,
                    max_iters: LLOYD_ITERS,
                    tol: LLOYD_MATCHED_TOL,
                    seed: spec.seed,
                    expect_full_iters: false,
                },
            });
            contenders.push(Contender {
                id: "emeans_t2.0_metal_f32",
                label: "e-means T=2.0 (Metal::F32)",
                is_gpu: true,
                kind: ContenderKind::Emeans {
                    engine: eng,
                    cfg: cfg_20.clone(),
                },
            });
            contenders.push(Contender {
                id: "emeans_t2.6_metal_f32",
                label: "e-means T=2.6 (Metal::F32)",
                is_gpu: true,
                kind: ContenderKind::Emeans {
                    engine: eng,
                    cfg: cfg_26.clone(),
                },
            });
        }
        if let Some(ref eng) = metal_mixed {
            contenders.push(Contender {
                id: "emeans_t2.0_metal_bf16_f32stats",
                label: "e-means T=2.0 (Metal::Bf16AssignF32Stats)",
                is_gpu: true,
                kind: ContenderKind::Emeans {
                    engine: eng,
                    cfg: cfg_20.clone(),
                },
            });
            contenders.push(Contender {
                id: "emeans_t2.6_metal_bf16_f32stats",
                label: "e-means T=2.6 (Metal::Bf16AssignF32Stats)",
                is_gpu: true,
                kind: ContenderKind::Emeans {
                    engine: eng,
                    cfg: cfg_26.clone(),
                },
            });
        }
        if let Some(ref eng) = metal_bf16 {
            contenders.push(Contender {
                id: "emeans_t2.0_metal_bf16",
                label: "e-means T=2.0 (Metal::Bf16)",
                is_gpu: true,
                kind: ContenderKind::Emeans {
                    engine: eng,
                    cfg: cfg_20,
                },
            });
            contenders.push(Contender {
                id: "emeans_t2.6_metal_bf16",
                label: "e-means T=2.6 (Metal::Bf16)",
                is_gpu: true,
                kind: ContenderKind::Emeans {
                    engine: eng,
                    cfg: cfg_26,
                },
            });
        }
        if let Some(ext_backend) = external_gpu {
            if gpu_baseline_idx.is_none() {
                gpu_baseline_idx = Some(contenders.len());
            }
            contenders.push(Contender {
                id: ext_backend.id(),
                label: ext_backend.label(),
                is_gpu: true,
                kind: ContenderKind::ExternalGpuLloyd {
                    backend: ext_backend,
                    max_iters: LLOYD_ITERS,
                },
            });
        }

        println!(
            "================================================================================"
        );
        println!("{}", spec.title);
        println!(
            "shape_meta: id={} n={} d={} k={} seed=0x{:016x} init_mse_f64={:.6}",
            spec.id, spec.n, spec.d, spec.k, spec.seed, workload.init_mse_f64
        );
        println!(
            "recipe_t2.0: law={:?} batch_size={} alpha0={:.6} epoch_rows={:?} total_steps={}",
            rec_20.resolved_batch_law,
            rec_20.batch_size,
            rec_20.alpha0,
            rec_20.epoch_rows,
            rec_20.total_steps
        );
        println!(
            "recipe_t2.6: law={:?} batch_size={} alpha0={:.6} epoch_rows={:?} total_steps={}",
            rec_26.resolved_batch_law,
            rec_26.batch_size,
            rec_26.alpha0,
            rec_26.epoch_rows,
            rec_26.total_steps
        );
        println!("loadavg_before_{}: {}", spec.id, detect_loadavg());

        let num_c = contenders.len();
        let mut mse_caches: Vec<Vec<CachedMse>> = (0..num_c).map(|_| Vec::new()).collect();
        let mut samples: Vec<Vec<RoundSample>> =
            (0..num_c).map(|_| Vec::with_capacity(ROUNDS)).collect();

        // Untimed steady-state warmup on every contender.
        for (c_idx, contender) in contenders.iter().enumerate() {
            let warm = run_contender_once(
                contender,
                &workload,
                &budget,
                eval_workers,
                "warmup",
                &mut mse_caches[c_idx],
            )?;
            assert_eq!(
                mse_caches[c_idx].len(),
                1,
                "warmup must seed baseline centroid hash for shape={} contender={}",
                spec.id,
                contender.id
            );
            println!(
                "WARMUP shape={} contender={} iters={} elapsed_ms={:.3} mse_f64={:.6} non_empty={} revived={}",
                spec.id,
                contender.id,
                warm.iters,
                warm.elapsed_ms,
                warm.mse_f64,
                warm.non_empty,
                warm.revived
            );
        }

        // 5 cyclic-interleaved paired rounds across all contenders.
        for round in 0..ROUNDS {
            let run_tag = format!("round={}", round + 1);
            let mut round_slots: Vec<Option<RoundSample>> = (0..num_c).map(|_| None).collect();
            for offset in 0..num_c {
                let c_idx = (round + offset) % num_c;
                let sample = run_contender_once(
                    &contenders[c_idx],
                    &workload,
                    &budget,
                    eval_workers,
                    &run_tag,
                    &mut mse_caches[c_idx],
                )?;
                round_slots[c_idx] = Some(sample);
            }
            for (c_idx, slot) in round_slots.into_iter().enumerate() {
                let s = slot.expect("every contender ran in round");
                println!(
                    "ROUND shape={} round={} contender={} iters={} elapsed_ms={:.3} mse_f64={:.6} non_empty={} revived={}",
                    spec.id,
                    round + 1,
                    contenders[c_idx].id,
                    s.iters,
                    s.elapsed_ms,
                    s.mse_f64,
                    s.non_empty,
                    s.revived
                );
                samples[c_idx].push(s);
            }
        }

        println!("loadavg_after_{}: {}", spec.id, detect_loadavg());
        println!();

        let lloyd_times: Vec<f64> = samples[0].iter().map(|s| s.elapsed_ms).collect();
        let lloyd_mses: Vec<f64> = samples[0].iter().map(|s| s.mse_f64).collect();
        let lloyd_min_ms = min_f64(&lloyd_times);
        let lloyd_med_ms = median_f64(&lloyd_times);
        let lloyd_med_mse = median_f64(&lloyd_mses);

        let gpu_base_times: Option<(f64, f64)> = gpu_baseline_idx.map(|idx| {
            let times: Vec<f64> = samples[idx].iter().map(|s| s.elapsed_ms).collect();
            (min_f64(&times), median_f64(&times))
        });

        println!(
            "| {:<41} | {:>5} | {:>9} | {:>9} | {:>9} | {:>16} | {:<18} | {:>10} | {:>16} | {:>10} | {:>10} | {:>10} | {:>10} | {:>21} | {:>9} | {:>7} |",
            "Contender",
            "iters",
            "min_ms",
            "median_ms",
            "max_ms",
            "spread_ms (%)",
            "status",
            "MSE (f64)",
            "MSE vs Lloyd",
            "cpu_sp_min",
            "cpu_sp_med",
            "gpu_sp_min",
            "gpu_sp_med",
            "paired_med [min-max]",
            "non_empty",
            "revived"
        );
        println!(
            "| :{:-<40} | {:-<4}: | {:-<8}: | {:-<8}: | {:-<8}: | {:-<15}: | :{:-<17} | {:-<9}: | {:-<15}: | {:-<9}: | {:-<9}: | {:-<9}: | {:-<9}: | :{:-<20} | {:-<8}: | {:-<6}: |",
            "", "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""
        );

        let mut summaries = Vec::with_capacity(num_c);
        for (c_idx, contender) in contenders.iter().enumerate() {
            let times: Vec<f64> = samples[c_idx].iter().map(|s| s.elapsed_ms).collect();
            let mses: Vec<f64> = samples[c_idx].iter().map(|s| s.mse_f64).collect();
            let paired_ratios: Vec<f64> = lloyd_times
                .iter()
                .zip(times.iter())
                .map(|(&lt, &ct)| lt / ct)
                .collect();

            let c_min = min_f64(&times);
            let c_med = median_f64(&times);
            let c_max = max_f64(&times);
            let (spread_ms, spread_pct) = compute_spread(c_min, c_max);
            let noisy = is_noisy_spread(spread_pct);
            let status = spread_status(spread_pct);

            let c_mse = median_f64(&mses);
            let mse_delta_pct = (c_mse - lloyd_med_mse) / lloyd_med_mse * 100.0;
            let mse_ratio = c_mse / lloyd_med_mse;

            let cpu_speedup_min = lloyd_min_ms / c_min;
            let cpu_speedup_med = lloyd_med_ms / c_med;
            let (gpu_speedup_min, gpu_speedup_med) = match (contender.is_gpu, gpu_base_times) {
                (true, Some((g_min, g_med))) => (Some(g_min / c_min), Some(g_med / c_med)),
                _ => (None, None),
            };
            let paired_med = median_f64(&paired_ratios);
            let paired_min = min_f64(&paired_ratios);
            let paired_max = max_f64(&paired_ratios);

            let last = &samples[c_idx][ROUNDS - 1];
            summaries.push(RowSummary {
                id: contender.id,
                label: contender.label,
                iters: last.iters,
                c_min,
                c_med,
                c_max,
                spread_ms,
                spread_pct,
                noisy,
                status,
                c_mse,
                mse_delta_pct,
                mse_ratio,
                cpu_speedup_min,
                cpu_speedup_med,
                gpu_speedup_min,
                gpu_speedup_med,
                paired_med,
                paired_min,
                paired_max,
                non_empty: last.non_empty,
                revived: last.revived,
                unique_hashes: mse_caches[c_idx].len(),
            });
        }

        for row in &summaries {
            println!("{}", format_summary_row(row, spec.k));
        }
        println!();

        let noisy_count = summaries.iter().filter(|r| r.noisy).count();
        println!(
            "SPREAD_GATE shape={} threshold_pct={:.1} ok_rows={} noisy_rows={} total_rows={}",
            spec.id,
            SPREAD_NOISE_THRESHOLD_PCT,
            summaries.len() - noisy_count,
            noisy_count,
            summaries.len(),
        );

        for row in &summaries {
            assert_eq!(
                row.unique_hashes, 1,
                "shape={} contender={} expected unique_centroid_hashes == 1 across warmup + {ROUNDS} timed rounds, got {}",
                spec.id, row.id, row.unique_hashes
            );
            println!(
                "SUMMARY shape={} contender={} iters={} min_ms={:.3} median_ms={:.3} max_ms={:.3} spread_ms={:.3} spread_pct={:.2} noisy={} status=\"{}\" mse_f64={:.8} mse_delta_pct={:+.4} mse_ratio={:.6} cpu_speedup_min={:.3} cpu_speedup_med={:.3} gpu_speedup_min={} gpu_speedup_med={} paired_speedup_med={:.3} non_empty={} revived={} unique_centroid_hashes={}",
                spec.id,
                row.id,
                row.iters,
                row.c_min,
                row.c_med,
                row.c_max,
                row.spread_ms,
                row.spread_pct,
                row.noisy,
                row.status,
                row.c_mse,
                row.mse_delta_pct,
                row.mse_ratio,
                row.cpu_speedup_min,
                row.cpu_speedup_med,
                fmt_opt_speedup_raw(row.gpu_speedup_min),
                fmt_opt_speedup_raw(row.gpu_speedup_med),
                row.paired_med,
                row.non_empty,
                row.revived,
                row.unique_hashes,
            );
        }
        println!();
    }

    println!("peak_budget_bytes: {}", budget.peak_bytes());
    println!("live_budget_bytes_before_drop: {}", budget.live_bytes()?);
    drop(metal_bf16);
    drop(metal_mixed);
    drop(metal_f32);
    drop(cpu_engine);
    let live_after = budget.live_bytes()?;
    println!("live_budget_bytes_after_drop: {live_after}");
    assert_eq!(
        live_after, 0,
        "expected live_budget_bytes_after_drop == 0 after dropping all engines, got {live_after}"
    );
    Ok(())
}

fn main() {
    if let Err(err) = run_bench() {
        eprintln!("emeans_bench failed: {err}");
        std::process::exit(1);
    }
}
