//! Out-of-tree clustering engines: the provider traits and their registry.
//!
//! `ojas-cluster` computes on the CPU itself. Other devices are supplied by
//! crates that depend on ojas, never the reverse: Apple Silicon Metal 4
//! clustering is `ojas-cluster-metal` in the
//! [`tessl`](https://github.com/bharathvbcr/tessl) repository. Such a crate
//! implements [`ClusterEngineProvider`] and registers it for its
//! [`ClusterProviderKind`] with [`register_cluster_engine_provider`], once, at
//! process start. [`EmeansEngine::new`](crate::EmeansEngine::new) then looks the
//! provider up for the requested [`ClusterDevice`]. With none registered it
//! refuses with [`OjasError::Unsupported`]; it never falls back to the CPU.
//!
//! The registry is a [`ProviderRegistry`] keyed by [`ClusterProviderKind`],
//! separate from every other ojas registry (for example `ojas-capi`'s external
//! device providers).

use std::panic::{RefUnwindSafe, UnwindSafe};
use std::sync::{Arc, LazyLock};

use ojas_core::registry::{ProviderRegistry, RegistryError};
use ojas_core::{Budget, OjasError, Tensor};

use crate::cpu::MatrixView;
use crate::{ClusterDevice, EmeansConfig, EmeansFit, ResolvedRecipe};

/// The device family a [`ClusterEngineProvider`] serves.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ClusterProviderKind {
    /// [`ClusterDevice::Metal`]: Apple Silicon Metal 4, supplied by
    /// `ojas-cluster-metal` (tessl).
    Metal,
}

impl ClusterProviderKind {
    /// The provider kind that serves `device`, or `None` for a device
    /// `ojas-cluster` computes on itself ([`ClusterDevice::Cpu`]).
    pub fn for_device(device: &ClusterDevice) -> Option<Self> {
        match device {
            ClusterDevice::Cpu { .. } => None,
            ClusterDevice::Metal { .. } => Some(Self::Metal),
        }
    }
}

/// Opens clustering engines on one device family.
pub trait ClusterEngineProvider: Send + Sync {
    /// Open an engine on `device`, charging its runtime and scratch to
    /// `budget`. `device` is always of the kind the provider was registered
    /// for. A device that is absent or cannot open is an error, never a CPU
    /// engine.
    fn open(
        &self,
        device: &ClusterDevice,
        budget: &Budget,
    ) -> Result<Box<dyn ClusterEngineBackend>, OjasError>;
}

/// One open engine on a provider's device: the device half of
/// [`EmeansEngine`](crate::EmeansEngine).
///
/// [`EmeansEngine`](crate::EmeansEngine) validates `k` against
/// [`UNASSIGNED_LABEL`](crate::UNASSIGNED_LABEL) before `fit`; everything
/// else (shapes, dtypes, finiteness, budget) is the backend's to check.
pub trait ClusterEngineBackend: Send + Sync + UnwindSafe + RefUnwindSafe + std::fmt::Debug {
    /// Synchronously evict cached device buffers, returning the bytes freed.
    fn trim_pool(&self) -> usize;

    /// Fit `cfg.k` centroids on `x`, from `init_centroids` when given, else
    /// from the deterministic `SplitMix64` initialisation.
    fn fit(
        &self,
        x: &Tensor,
        init_centroids: Option<&Tensor>,
        cfg: &EmeansConfig,
        budget: &Budget,
    ) -> Result<EmeansFit, OjasError>;

    /// Assign the rows of `x` to their nearest `centroids` in windows of
    /// `chunk_size` rows, returning `(labels, total_objective)`.
    fn assign(
        &self,
        x: &Tensor,
        centroids: &Tensor,
        spherical: bool,
        chunk_size: usize,
        budget: &Budget,
    ) -> Result<(Vec<u32>, f64), OjasError>;

    /// Begin a streaming session for `recipe`, from the `[k, d]` row-major
    /// `init_centroids_f32`.
    fn begin_session(
        &self,
        recipe: &ResolvedRecipe,
        init_centroids_f32: &[f32],
    ) -> Result<Box<dyn ClusterSessionBackend>, OjasError>;
}

/// One streaming session on a provider's device: the device half of
/// [`EmeansSession`](crate::EmeansSession).
///
/// [`EmeansSession`](crate::EmeansSession) owns the schedule (batch and
/// epoch bookkeeping, the decayed `alpha`, when to check for revival) and has
/// validated each chunk's shape and the call order before it calls in here.
pub trait ClusterSessionBackend:
    Send + Sync + UnwindSafe + RefUnwindSafe + std::fmt::Debug
{
    /// Accumulate one validated row chunk (`chunk_view` is a view of `chunk`)
    /// into the active mini-batch. Returns the chunk's labels when
    /// `capture_labels` is set.
    fn accumulate(
        &mut self,
        chunk: &Tensor,
        chunk_view: MatrixView<'_>,
        capture_labels: bool,
        budget: &Budget,
    ) -> Result<Option<Vec<u32>>, OjasError>;

    /// Apply the centroid update for one full mini-batch, returning how many
    /// clusters were revived.
    fn update(&mut self, alpha: f32, step: u64, check_revive: bool) -> Result<usize, OjasError>;

    /// Close the epoch, returning its `(objective_sum, counts)`.
    /// `next_final_epoch` is `None` after the last epoch, else whether the
    /// next epoch is the final one.
    fn end_epoch(&mut self, next_final_epoch: Option<bool>) -> Result<(f64, Vec<u64>), OjasError>;

    /// A host `[k, d]` row-major snapshot of the effective centroids,
    /// unit-normalised when `spherical`.
    fn current_centroids(&self, k: usize, d: usize, spherical: bool)
        -> Result<Vec<f32>, OjasError>;

    /// Finish the session, returning `(closing_centroids, usage)`.
    fn finalize(self: Box<Self>) -> Result<(Vec<f32>, Vec<f32>), OjasError>;
}

static PROVIDERS: LazyLock<ProviderRegistry<ClusterProviderKind, dyn ClusterEngineProvider>> =
    LazyLock::new(ProviderRegistry::new);

/// Register `provider` for `kind`.
///
/// # Errors
///
/// [`OjasError::OutOfRange`] (op `"emeans"`) if `kind` already has a
/// provider; it is left in place. Call [`unregister_cluster_engine_provider`]
/// first to replace it.
pub fn register_cluster_engine_provider(
    kind: ClusterProviderKind,
    provider: Arc<dyn ClusterEngineProvider>,
) -> Result<(), OjasError> {
    PROVIDERS
        .register(kind, provider)
        .map_err(|RegistryError::AlreadyRegistered| OjasError::OutOfRange {
            op: "emeans",
            detail: format!("a cluster engine provider is already registered for {kind:?}"),
        })
}

/// Remove and return the provider registered for `kind`, if any.
pub fn unregister_cluster_engine_provider(
    kind: ClusterProviderKind,
) -> Option<Arc<dyn ClusterEngineProvider>> {
    PROVIDERS.unregister(kind)
}

/// The provider registered for `kind`, if any.
pub fn cluster_engine_provider(
    kind: ClusterProviderKind,
) -> Option<Arc<dyn ClusterEngineProvider>> {
    PROVIDERS.get(kind)
}
