//! Single-node multi-device data-parallel (DP) training coordinator.
//!
//! Replicates model parameters across local devices reported by `ojas-device`,
//! dispatches micro-batches in parallel threads using [`std::thread::scope`],
//! averages gradients through a pluggable [`GradientReducer`] (defaulting to
//! deterministic host-side f64 [`HostAllReduce`]), and broadcasts updated
//! parameters back to every replica.
//!
//! This module is pure Rust (`#![forbid(unsafe_code)]` at the crate root) and
//! carries zero NCCL, RCCL, or MPI C dependencies.

use std::fmt;

use ojas_core::{Backend, Budget, DType, OjasError, Tensor};
use ojas_device::DeviceInfo;

/// Errors produced by [`DataParallelCoordinator`] and [`GradientReducer`].
#[derive(Debug)]
pub enum DpError {
    /// No devices were provided to configure data parallelism.
    NoDevices,
    /// Invalid coordinator configuration.
    InvalidConfig(String),
    /// The number of backends or micro-batches did not match `world_size`.
    ReplicaCountMismatch {
        /// Expected replica count.
        expected: usize,
        /// Actual replica count provided.
        got: usize,
    },
    /// A replica returned a different number of gradient tensors than parameters.
    ParamCountMismatch {
        /// Zero-based replica index.
        replica: usize,
        /// Expected number of parameter gradients.
        expected: usize,
        /// Actual number of gradients returned.
        got: usize,
    },
    /// A replica gradient tensor had a different shape or dtype than replica 0.
    ShapeMismatch {
        /// Zero-based replica index.
        replica: usize,
        /// Zero-based parameter index.
        param: usize,
        /// Expected tensor shape.
        expected: Vec<usize>,
        /// Actual tensor shape returned by the replica.
        got: Vec<usize>,
    },
    /// A replica produced a non-finite (`NaN` or `±Inf`) gradient value.
    NonFiniteGradient {
        /// Zero-based replica index.
        replica: usize,
        /// Zero-based parameter index.
        param: usize,
    },
    /// A backend call failed on `replica`.
    Backend {
        /// Zero-based replica index.
        replica: usize,
        /// Underlying backend error.
        source: OjasError,
    },
    /// The user-supplied micro-batch closure returned an error on `replica`.
    Step {
        /// Zero-based replica index.
        replica: usize,
        /// Error detail returned by the step closure.
        detail: String,
    },
}

impl fmt::Display for DpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoDevices => f.write_str("data parallel requires at least one device"),
            Self::InvalidConfig(msg) => f.write_str(msg),
            Self::ReplicaCountMismatch { expected, got } => {
                write!(f, "replica count mismatch: expected {expected}, got {got}")
            }
            Self::ParamCountMismatch {
                replica,
                expected,
                got,
            } => write!(
                f,
                "replica {replica} returned {got} gradients, expected {expected}"
            ),
            Self::ShapeMismatch {
                replica,
                param,
                expected,
                got,
            } => write!(
                f,
                "replica {replica} param {param} shape mismatch: expected {expected:?}, got {got:?}"
            ),
            Self::NonFiniteGradient { replica, param } => write!(
                f,
                "replica {replica} param {param} contains a non-finite gradient"
            ),
            Self::Backend { replica, source } => {
                write!(f, "replica {replica} backend error: {source}")
            }
            Self::Step { replica, detail } => write!(f, "replica {replica} step error: {detail}"),
        }
    }
}

impl std::error::Error for DpError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Backend { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Pluggable gradient all-reduce strategy across data-parallel replicas.
///
/// Implementations receive one `Vec<Tensor>` of host-resident gradients per
/// replica (in rank order `0..world_size`) and return the averaged gradients
/// (one tensor per parameter).
pub trait GradientReducer: Send + Sync {
    /// Average `per_replica_grads` elementwise across all replicas.
    fn reduce_mean(&self, per_replica_grads: &[Vec<Tensor>]) -> Result<Vec<Tensor>, DpError>;
}

/// Deterministic host-side f64 gradient averaging across all replicas.
///
/// Accumulates each gradient element in `f64` in rank order `0..world_size`
/// before dividing by `world_size as f64` and converting back to `f32`,
/// guaranteeing bit-identical results regardless of thread scheduling order.
#[derive(Debug, Clone)]
pub struct HostAllReduce {
    budget: Budget,
}

impl HostAllReduce {
    /// Create a host-side reducer that allocates averaged tensors under `budget`.
    pub fn new(budget: Budget) -> Self {
        Self { budget }
    }

    /// The memory budget used to allocate reduced gradient tensors.
    pub fn budget(&self) -> &Budget {
        &self.budget
    }
}

impl GradientReducer for HostAllReduce {
    fn reduce_mean(&self, per_replica_grads: &[Vec<Tensor>]) -> Result<Vec<Tensor>, DpError> {
        let world = per_replica_grads.len();
        if world == 0 {
            return Err(DpError::NoDevices);
        }
        let n_params = per_replica_grads[0].len();
        for (replica, grads) in per_replica_grads.iter().enumerate() {
            if grads.len() != n_params {
                return Err(DpError::ParamCountMismatch {
                    replica,
                    expected: n_params,
                    got: grads.len(),
                });
            }
        }

        let inv_world = 1.0f64 / world as f64;
        let mut reduced = Vec::with_capacity(n_params);
        for param in 0..n_params {
            let ref_tensor = &per_replica_grads[0][param];
            let shape = ref_tensor.shape();
            let n_elems: usize = shape.iter().product();
            let mut acc = vec![0.0f64; n_elems];

            for (replica, grads) in per_replica_grads.iter().enumerate() {
                let g = &grads[param];
                if g.shape() != shape {
                    return Err(DpError::ShapeMismatch {
                        replica,
                        param,
                        expected: shape.to_vec(),
                        got: g.shape().to_vec(),
                    });
                }
                if g.dtype() != DType::F32 {
                    return Err(DpError::InvalidConfig(format!(
                        "replica {replica} param {param} must be F32, got {:?}",
                        g.dtype()
                    )));
                }
                let vals = g
                    .to_f32_vec()
                    .map_err(|source| DpError::Backend { replica, source })?;
                for (a, &v) in acc.iter_mut().zip(vals.iter()) {
                    if !v.is_finite() {
                        return Err(DpError::NonFiniteGradient { replica, param });
                    }
                    *a += f64::from(v);
                }
            }

            let averaged: Vec<f32> = acc.into_iter().map(|s| (s * inv_world) as f32).collect();
            let tensor = Tensor::from_f32(&averaged, shape, &self.budget)
                .map_err(|source| DpError::Backend { replica: 0, source })?;
            reduced.push(tensor);
        }
        Ok(reduced)
    }
}

/// Configuration describing the local devices participating in single-node DP.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DpConfig {
    devices: Vec<DeviceInfo>,
}

impl DpConfig {
    /// Build a DP configuration from an explicit list of local devices
    /// (for example, returned by `ojas_device::probe()` or a GPU backend probe).
    pub fn from_devices(devices: Vec<DeviceInfo>) -> Result<Self, DpError> {
        if devices.is_empty() {
            return Err(DpError::NoDevices);
        }
        Ok(Self { devices })
    }

    /// Build a DP configuration from `ojas_device::probe()`.
    pub fn from_probe() -> Result<Self, DpError> {
        Self::from_devices(ojas_device::probe())
    }

    /// Devices participating in this coordinator.
    pub fn devices(&self) -> &[DeviceInfo] {
        &self.devices
    }

    /// Number of data-parallel replicas.
    pub fn world_size(&self) -> usize {
        self.devices.len()
    }
}

/// Output of a single data-parallel micro-batch step.
#[derive(Debug)]
pub struct DpStepOutput<M> {
    /// Averaged host-resident gradients, one per model parameter.
    pub avg_grads: Vec<Tensor>,
    /// Per-replica metrics returned by the micro-batch step closure, in rank order.
    pub replica_metrics: Vec<M>,
}

/// Single-node multi-device data-parallel training coordinator.
///
/// Owns one backend handle and one replicated parameter list per local device.
/// Each call to [`Self::step_microbatches`] runs the per-replica forward/backward
/// closure concurrently across all replicas using [`std::thread::scope`],
/// downloads gradients, averages them through `R`, and returns the reduced
/// gradients and per-replica metrics. [`Self::broadcast_params`] pushes updated
/// parameters back to every replica in parallel.
pub struct DataParallelCoordinator<B, R = HostAllReduce> {
    config: DpConfig,
    backends: Vec<B>,
    replicas: Vec<Vec<Tensor>>,
    reducer: R,
}

impl<B: Backend + Send + Sync, R: GradientReducer> DataParallelCoordinator<B, R> {
    /// Create a coordinator, replicating `initial_params` onto every backend in
    /// `backends` in parallel.
    pub fn new(
        config: DpConfig,
        backends: Vec<B>,
        initial_params: &[Tensor],
        reducer: R,
    ) -> Result<Self, DpError> {
        let world = config.world_size();
        if backends.len() != world {
            return Err(DpError::ReplicaCountMismatch {
                expected: world,
                got: backends.len(),
            });
        }
        if initial_params.is_empty() {
            return Err(DpError::InvalidConfig(
                "initial_params must not be empty".into(),
            ));
        }

        let replicas = upload_all_replicas(&backends, initial_params)?;
        Ok(Self {
            config,
            backends,
            replicas,
            reducer,
        })
    }

    /// Number of local replicas managed by this coordinator.
    pub fn world_size(&self) -> usize {
        self.config.world_size()
    }

    /// The [`DpConfig`] this coordinator was built with.
    pub fn config(&self) -> &DpConfig {
        &self.config
    }

    /// Local devices participating in this coordinator.
    pub fn devices(&self) -> &[DeviceInfo] {
        self.config.devices()
    }

    /// Backend handles, one per replica in rank order.
    pub fn backends(&self) -> &[B] {
        &self.backends
    }

    /// Device-resident parameter replica for `replica`.
    pub fn replica_params(&self, replica: usize) -> &[Tensor] {
        &self.replicas[replica]
    }

    /// The configured [`GradientReducer`].
    pub fn reducer(&self) -> &R {
        &self.reducer
    }

    /// Broadcast updated parameters to every replica backend in parallel.
    pub fn broadcast_params(&mut self, params: &[Tensor]) -> Result<(), DpError> {
        let expected = self.replicas[0].len();
        if params.len() != expected {
            return Err(DpError::ParamCountMismatch {
                replica: 0,
                expected,
                got: params.len(),
            });
        }
        self.replicas = upload_all_replicas(&self.backends, params)?;
        Ok(())
    }

    /// Dispatch one micro-batch per replica in parallel threads, download the
    /// resulting gradients, and reduce them via the configured [`GradientReducer`].
    ///
    /// `compute_grads` is invoked concurrently on each replica with
    /// `(rank, backend, replica_params, microbatch)` and must return
    /// `(grads, metric)` where `grads.len() == replica_params.len()`.
    pub fn step_microbatches<T, M, F>(
        &self,
        microbatches: &[T],
        compute_grads: F,
    ) -> Result<DpStepOutput<M>, DpError>
    where
        T: Sync,
        M: Send,
        F: Fn(usize, &B, &[Tensor], &T) -> Result<(Vec<Tensor>, M), String> + Sync,
    {
        let world = self.world_size();
        if microbatches.len() != world {
            return Err(DpError::ReplicaCountMismatch {
                expected: world,
                got: microbatches.len(),
            });
        }
        let expected_params = self.replicas[0].len();

        let per_replica: Vec<Result<(Vec<Tensor>, M), DpError>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(world);
            for rank in 0..world {
                let backend = &self.backends[rank];
                let params = &self.replicas[rank];
                let batch = &microbatches[rank];
                let f = &compute_grads;
                handles.push(scope.spawn(move || {
                    let (dev_grads, metric) =
                        f(rank, backend, params, batch).map_err(|detail| DpError::Step {
                            replica: rank,
                            detail,
                        })?;
                    if dev_grads.len() != expected_params {
                        return Err(DpError::ParamCountMismatch {
                            replica: rank,
                            expected: expected_params,
                            got: dev_grads.len(),
                        });
                    }
                    let mut host_grads = Vec::with_capacity(dev_grads.len());
                    for g in &dev_grads {
                        let host = backend.download(g).map_err(|source| DpError::Backend {
                            replica: rank,
                            source,
                        })?;
                        host_grads.push(host);
                    }
                    Ok((host_grads, metric))
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(DpError::Step {
                            replica: 0,
                            detail: "worker thread panicked".into(),
                        })
                    })
                })
                .collect()
        });

        let mut all_grads = Vec::with_capacity(world);
        let mut replica_metrics = Vec::with_capacity(world);
        for res in per_replica {
            let (grads, metric) = res?;
            all_grads.push(grads);
            replica_metrics.push(metric);
        }

        let avg_grads = self.reducer.reduce_mean(&all_grads)?;
        Ok(DpStepOutput {
            avg_grads,
            replica_metrics,
        })
    }

    /// Convenience helper: run [`Self::step_microbatches`], invoke `apply_update`
    /// with the averaged gradients to obtain updated parameters, and broadcast
    /// those updated parameters back to all replicas.
    pub fn step_and_update<T, M, F, U>(
        &mut self,
        microbatches: &[T],
        compute_grads: F,
        apply_update: U,
    ) -> Result<DpStepOutput<M>, DpError>
    where
        T: Sync,
        M: Send,
        F: Fn(usize, &B, &[Tensor], &T) -> Result<(Vec<Tensor>, M), String> + Sync,
        U: FnOnce(&[Tensor]) -> Result<Vec<Tensor>, DpError>,
    {
        let out = self.step_microbatches(microbatches, compute_grads)?;
        let updated = apply_update(&out.avg_grads)?;
        self.broadcast_params(&updated)?;
        Ok(out)
    }
}

fn upload_all_replicas<B: Backend + Send + Sync>(
    backends: &[B],
    params: &[Tensor],
) -> Result<Vec<Vec<Tensor>>, DpError> {
    let results: Vec<Result<Vec<Tensor>, DpError>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(backends.len());
        for (rank, backend) in backends.iter().enumerate() {
            handles.push(scope.spawn(move || {
                let mut uploaded = Vec::with_capacity(params.len());
                for p in params {
                    let dev_p = backend.upload(p).map_err(|source| DpError::Backend {
                        replica: rank,
                        source,
                    })?;
                    uploaded.push(dev_p);
                }
                Ok(uploaded)
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| {
                    Err(DpError::Step {
                        replica: 0,
                        detail: "replica upload thread panicked".into(),
                    })
                })
            })
            .collect()
    });

    let mut replicas = Vec::with_capacity(backends.len());
    for res in results {
        replicas.push(res?);
    }
    Ok(replicas)
}
