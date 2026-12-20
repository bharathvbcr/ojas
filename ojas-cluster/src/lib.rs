//! Deterministic scaling-law `e-means` clustering (`canonical_v1`) over CPU SIMD and Metal 4.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod cpu;
pub mod lloyd;
pub mod provider;
pub mod recipe;
pub mod rng;
pub mod session;

pub use cpu::{assign_cpu_bf16, assign_cpu_f32, assign_cpu_tensor, fit_cpu, CpuPool, CpuSession};
pub use lloyd::{lloyd_fit, LloydConfig, LloydFit};
pub use recipe::{resolve_recipe, round_power_of_two, scheduled_alpha};
pub use rng::{
    choose_splits, epoch_permutation, gumbel_key, prescaled_unit_normalize_f32,
    prescaled_unit_normalize_f64, sample_subset_sorted, separate_collapsed_split_bf16,
    separate_collapsed_split_f32, SplitMix64,
};
pub use session::{emeans_assign, emeans_fit, EmeansEngine, EmeansSession};

/// Sentinel cluster label assigned to rows excluded by `max_points_per_centroid` subsampling.
pub const UNASSIGNED_LABEL: u32 = u32::MAX;

/// Numerical precision lane for Apple Silicon Metal 4 GPU execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MetalPrecision {
    /// Rounds rows once to `bf16`; norms, TensorOps dot products, batch sums, and closing sums
    /// all read the `bf16`-rounded values.
    #[default]
    Bf16,
    /// Runs `bf16` TensorOps assignment while accumulating batch sums and closing means from
    /// unrounded `f32` coordinates.
    Bf16AssignF32Stats,
    /// Keeps operands, cooperative `f32` TensorOps dot products, sums, and closing means in `f32`.
    F32,
}

/// Numerical reduction and GEMM mode for CPU execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CpuMath {
    /// Uses Apple Accelerate AMX when unpinned on macOS, or L2-tiled `ojas-simd` micro-kernels.
    #[default]
    Fast,
    /// Thread-count-independent L2-tiled `ojas-simd` micro-kernels and ascending CSR gather.
    DeterministicFma,
    /// Thread-count-independent non-FMA exact `f32` dot products and ascending CSR gather.
    Exact,
}

/// Empirical mini-batch size scaling law from `canonical_v1` (`faiss/contrib/e_means`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BatchLaw {
    /// Resolves to [`BatchLaw::Quality`] when `d <= 16`, else [`BatchLaw::Throughput`].
    #[default]
    Auto,
    /// High-throughput batch scaling law (`C_B = 0.035134`, power-of-two half-`n` cap).
    Throughput,
    /// Fine-grained low-dimensional batch scaling law (`C_B = 0.00439175`, `n / 2` cap).
    Quality,
}

/// Target compute substrate for clustering. Never falls back silently across devices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClusterDevice {
    /// Multi-core CPU execution (`threads: None` uses available parallelism up to ceiling).
    Cpu {
        /// Threads (`threads`).
        threads: Option<usize>,
        /// Math (`math`).
        math: CpuMath,
    },
    /// Apple Silicon Metal 4 GPU execution, supplied by a registered
    /// [`provider::ClusterEngineProvider`] (`ojas-cluster-metal` in tessl).
    /// With none registered, [`EmeansEngine::new`] refuses it.
    Metal {
        /// Precision (`precision`).
        precision: MetalPrecision,
    },
}

impl Default for ClusterDevice {
    fn default() -> Self {
        Self::Cpu {
            threads: None,
            math: CpuMath::Fast,
        }
    }
}

/// User-facing configuration for `e-means` clustering.
#[derive(Debug, Clone, PartialEq)]
pub struct EmeansConfig {
    /// K (`k`).
    pub k: usize,
    /// Nepochs (`nepochs`).
    pub nepochs: f64,
    /// Batch law (`batch_law`).
    pub batch_law: BatchLaw,
    /// Batch size (`batch_size`).
    pub batch_size: Option<usize>,
    /// Alpha0 (`alpha0`).
    pub alpha0: Option<f32>,
    /// Cosine clustering: centroids are unit-normalized and rows are scored by dot product.
    ///
    /// Caller contract: input rows must already be unit-norm. This is not checked. The
    /// distance is computed as `2 + best_dot_score` (clamped at 0), which equals the squared
    /// distance only for unit rows, and a zero-norm row scores 0 against every centroid, so it
    /// is assigned to cluster 0 by the lowest-index tie-break.
    pub spherical: bool,
    /// Seed (`seed`).
    pub seed: u64,
    /// Max points per centroid (`max_points_per_centroid`).
    pub max_points_per_centroid: Option<usize>,
    /// Assignment chunk size (`assignment_chunk_size`).
    pub assignment_chunk_size: usize,
    /// Unused threshold (`unused_threshold`).
    pub unused_threshold: Option<f32>,
    /// Split epsilon (`split_epsilon`).
    pub split_epsilon: f32,
    /// Init usage (`init_usage`).
    pub init_usage: f32,
    /// Capture assignments (`capture_assignments`).
    pub capture_assignments: bool,
}

impl EmeansConfig {
    /// Construct a default `canonical_v1` configuration for `k` clusters.
    pub fn new(k: usize) -> Self {
        Self {
            k,
            nepochs: 2.6,
            batch_law: BatchLaw::Auto,
            batch_size: None,
            alpha0: None,
            spherical: false,
            seed: 42,
            max_points_per_centroid: None,
            assignment_chunk_size: 16_384,
            unused_threshold: None,
            split_epsilon: 1.0e-4,
            init_usage: 1.0 / 65_536.0,
            capture_assignments: true,
        }
    }
}

impl Default for EmeansConfig {
    fn default() -> Self {
        Self::new(1)
    }
}

/// Fully validated and resolved `canonical_v1` execution schedule for a dataset of `[global_n, d]`.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedRecipe {
    /// Global n (`global_n`).
    pub global_n: usize,
    /// Effective n (`effective_n`).
    pub effective_n: usize,
    /// K (`k`).
    pub k: usize,
    /// D (`d`).
    pub d: usize,
    /// Nepochs (`nepochs`).
    pub nepochs: f64,
    /// Resolved batch law (`resolved_batch_law`).
    pub resolved_batch_law: BatchLaw,
    /// Batch size (`batch_size`).
    pub batch_size: usize,
    /// Alpha0 (`alpha0`).
    pub alpha0: f32,
    /// Steps per pass (`steps_per_pass`).
    pub steps_per_pass: usize,
    /// Epoch rows (`epoch_rows`).
    pub epoch_rows: Vec<usize>,
    /// Epoch steps (`epoch_steps`).
    pub epoch_steps: Vec<usize>,
    /// Total steps (`total_steps`).
    pub total_steps: usize,
    /// Assignment chunk size (`assignment_chunk_size`).
    pub assignment_chunk_size: usize,
    /// Unused threshold (`unused_threshold`).
    pub unused_threshold: f32,
    /// Split epsilon (`split_epsilon`).
    pub split_epsilon: f32,
    /// Init usage (`init_usage`).
    pub init_usage: f32,
    /// Spherical (`spherical`).
    pub spherical: bool,
    /// Seed (`seed`).
    pub seed: u64,
}

/// Progress snapshot returned after streaming rows into an active mini-batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccumulateStep {
    /// Rows accepted (`rows_accepted`).
    pub rows_accepted: usize,
    /// Remaining in batch (`remaining_in_batch`).
    pub remaining_in_batch: usize,
    /// Remaining in epoch (`remaining_in_epoch`).
    pub remaining_in_epoch: usize,
    /// Batch ready (`batch_ready`).
    pub batch_ready: bool,
}

/// Per-epoch diagnostic summary recorded at the end of each pass (or fractional pass).
#[derive(Debug, Clone, PartialEq)]
pub struct EpochStat {
    /// Epoch (`epoch`).
    pub epoch: usize,
    /// Rows seen (`rows_seen`).
    pub rows_seen: usize,
    /// Batch updates (`batch_updates`).
    pub batch_updates: usize,
    /// Mean objective (`mean_objective`).
    pub mean_objective: f64,
    /// Revived clusters (`revived_clusters`).
    pub revived_clusters: usize,
}

/// Completed `e-means` clustering result.
#[derive(Debug, Clone)]
pub struct EmeansFit {
    /// Centroids (`centroids`).
    pub centroids: ojas_core::Tensor,
    /// Labels (`labels`).
    pub labels: Vec<u32>,
    /// Cluster counts (`cluster_counts`).
    pub cluster_counts: Vec<u64>,
    /// Usage (`usage`).
    pub usage: Vec<f32>,
    /// Epoch stats (`epoch_stats`).
    pub epoch_stats: Vec<EpochStat>,
    /// Recipe (`recipe`).
    pub recipe: ResolvedRecipe,
}
