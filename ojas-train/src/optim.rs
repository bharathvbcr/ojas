//! Reusable device-resident, all-or-nothing AdamW optimizer.
//!
//! [`ojas_core::BackendOptim::adamw_step`] updates one parameter at a time.
//! [`adamw_all_or_nothing`] (and its split passes [`check_all`] / [`apply_all`])
//! wraps it in two passes so a non-finite gradient, bad config, or shared buffer
//! in entry `k` refuses the whole step before entry `0` moves.
//!
//! [`DeviceAdamW`] owns the per-parameter first and second moment buffers
//! (`m`, `v`) on the backend's [`Budget`] and tracks the optimizer step count,
//! exposing an atomic [`DeviceAdamW::step`] suitable for both `ojas-train`
//! adapters and `ojas-model` providers.

use std::fmt;

use ojas_core::backend_contract::check_adamw;
use ojas_core::shapes::adamw_step_dims;
use ojas_core::{
    step::ParamSpec, AdamWConfig, Backend, BackendId, Budget, DType, OjasError, Tensor,
};

/// The largest f32 whose square is a finite f32 (`2^64 - 2^40`, just under
/// `sqrt(f32::MAX)`): the largest gradient magnitude pass 1 accepts.
pub const GRAD_ABS_LIMIT: f32 = 1.844_674_3e19;

/// What a caller already read from a gradient (its largest magnitude and
/// whether it held a NaN or infinity), so [`check_all`] need not read it again.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradKnown {
    /// Largest absolute value observed in the gradient.
    pub max_abs: f32,
    /// Whether any gradient element was NaN or infinite.
    pub non_finite: bool,
}

/// One tensor's step: its parameter, gradient, both moments and the config
/// (already carrying this entry's learning rate and weight decay).
pub struct AdamWEntry<'a> {
    /// Parameter name for diagnostics.
    pub name: &'a str,
    /// Trainable parameter tensor updated in place.
    pub param: &'a mut Tensor,
    /// Accumulated gradient tensor for this step.
    pub grad: &'a Tensor,
    /// First-moment (`m`) buffer updated in place.
    pub moment1: &'a mut Tensor,
    /// Second-moment (`v`) buffer updated in place.
    pub moment2: &'a mut Tensor,
    /// Per-parameter AdamW hyperparameters.
    pub config: AdamWConfig,
}

/// Why [`adamw_all_or_nothing`] or [`DeviceAdamW::step`] stopped.
#[derive(Debug)]
pub enum OptimError {
    /// Pass 1 found a gradient value that is NaN, infinite or too large to
    /// square. Nothing was written.
    NonFiniteGrad {
        /// Zero-based entry index in the batch.
        entry: usize,
        /// Parameter name of the offending entry.
        name: String,
        /// Index of the first such value in row-major order.
        position: usize,
        /// The offending gradient element value.
        value: f32,
    },
    /// Pass 1 refused entry `entry`'s operands, config or step, or could not
    /// read its gradient. Nothing was written.
    Refused {
        /// Zero-based entry index in the batch.
        entry: usize,
        /// Parameter name of the refused entry.
        name: String,
        /// Underlying backend or validation error.
        source: OjasError,
    },
    /// Pass 1 could not synchronise the backend. Nothing was written.
    Sync(OjasError),
    /// Pass 2: the backend refused entry `entry` after pass 1 passed. The
    /// `applied` entries before it were stepped.
    Applied {
        /// Zero-based entry index that failed.
        entry: usize,
        /// Parameter name of the failed entry.
        name: String,
        /// Number of earlier entries already stepped before the failure.
        applied: usize,
        /// Underlying backend error.
        source: OjasError,
    },
    /// Pass 2 stepped every entry, then the backend reported a fault on
    /// the closing sync: every entry must be treated as invalid.
    SyncAfterApply(OjasError),
}

impl fmt::Display for OptimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteGrad {
                entry,
                name,
                position,
                value,
            } => write!(
                f,
                "adamw: entry {entry} ({name}): gradient value {value} at element {position} \
                 is not finite or overflows when squared; no tensor was stepped"
            ),
            Self::Refused {
                entry,
                name,
                source,
            } => write!(
                f,
                "adamw: entry {entry} ({name}): {source}; no tensor was stepped"
            ),
            Self::Sync(e) => write!(
                f,
                "adamw: backend sync before the update: {e}; no tensor was stepped"
            ),
            Self::Applied {
                entry,
                name,
                applied,
                source,
            } => write!(
                f,
                "adamw: entry {entry} ({name}): {source}; {applied} earlier entries were stepped"
            ),
            Self::SyncAfterApply(e) => {
                write!(f, "adamw: backend fault after every entry was stepped: {e}")
            }
        }
    }
}

impl std::error::Error for OptimError {}

/// Step every entry once at `step` (the count before this update, as
/// [`ojas_core::BackendOptim::adamw_step`] takes it), or none. `budget` is
/// charged for one downloaded gradient at a time.
pub fn adamw_all_or_nothing<B: Backend + ?Sized>(
    backend: &B,
    entries: &mut [AdamWEntry<'_>],
    step: u64,
    budget: &Budget,
) -> Result<(), OptimError> {
    check_all(backend, entries, step, budget, 1.0, None)?;
    apply_all(backend, entries, step, 1.0)
}

/// Pass 1 alone: refuse the batch, or accept it, writing nothing.
pub fn check_all<B: Backend + ?Sized>(
    backend: &B,
    entries: &mut [AdamWEntry<'_>],
    step: u64,
    budget: &Budget,
    grad_scale: f32,
    known: Option<&[GradKnown]>,
) -> Result<(), OptimError> {
    if let Some(k) = known {
        if k.len() != entries.len() {
            return Err(OptimError::Refused {
                entry: 0,
                name: String::new(),
                source: OjasError::OutOfRange {
                    op: "check_all",
                    detail: format!(
                        "{} gradient summaries for {} entries",
                        k.len(),
                        entries.len()
                    ),
                },
            });
        }
    }
    backend.sync().map_err(OptimError::Sync)?;
    for (i, e) in entries.iter_mut().enumerate() {
        check_entry(i, e, step, budget, grad_scale, known.map(|k| k[i]))?;
    }
    Ok(())
}

/// Pass 1 metadata-only check: validates shapes, `F32` dtypes, AdamW configs,
/// step counter, and unique ownership of every parameter and moment **without**
/// calling [`ojas_core::BackendCore::sync`] or downloading gradients to the
/// host.
///
/// Used by opt-in device-side optimizer and step-boundary finiteness modes
/// where gradient norm, clip scaling, and finiteness checking execute on the
/// device without a host round-trip.
pub fn check_all_metadata(entries: &mut [AdamWEntry<'_>], step: u64) -> Result<(), OptimError> {
    for (i, e) in entries.iter_mut().enumerate() {
        let name: &str = e.name;
        let refused = |source: OjasError| OptimError::Refused {
            entry: i,
            name: name.to_string(),
            source,
        };
        adamw_step_dims(&*e.param, e.grad, &*e.moment1, &*e.moment2).map_err(refused)?;
        for t in [&*e.param, e.grad, &*e.moment1, &*e.moment2] {
            if t.dtype() != DType::F32 {
                return Err(refused(OjasError::Dtype {
                    op: "check_all_metadata",
                    expected: DType::F32,
                    got: t.dtype(),
                }));
            }
        }
        check_adamw(e.config, step).map_err(refused)?;
        for t in [&mut *e.param, &mut *e.moment1, &mut *e.moment2] {
            if t.device().is_some() {
                t.device_buffer_mut().map_err(refused)?;
            } else {
                let n = t.num_elements().map_err(refused)?;
                t.ensure_writable_f32(n).map_err(refused)?;
            }
        }
    }
    Ok(())
}

/// Pass 2 alone: step every entry in order with `grad_scale`, then synchronise.
/// Call it only on a batch [`check_all`] accepted.
pub fn apply_all<B: Backend + ?Sized>(
    backend: &B,
    entries: &mut [AdamWEntry<'_>],
    step: u64,
    grad_scale: f32,
) -> Result<(), OptimError> {
    apply_all_no_sync(backend, entries, step, grad_scale)?;
    backend.sync().map_err(OptimError::SyncAfterApply)
}

/// Queue [`ojas_core::BackendOptim::adamw_step_scaled`] for every entry in
/// order with `grad_scale`, without calling [`ojas_core::BackendCore::sync`].
/// Intended for callers that perform a single step-boundary finiteness check
/// and sync after queuing the full optimizer pass.
pub fn apply_all_no_sync<B: Backend + ?Sized>(
    backend: &B,
    entries: &mut [AdamWEntry<'_>],
    step: u64,
    grad_scale: f32,
) -> Result<(), OptimError> {
    for (i, e) in entries.iter_mut().enumerate() {
        backend
            .adamw_step_scaled(
                e.param, e.grad, e.moment1, e.moment2, step, e.config, grad_scale,
            )
            .map_err(|source| OptimError::Applied {
                entry: i,
                name: e.name.to_string(),
                applied: i,
                source,
            })?;
    }
    Ok(())
}

fn updatable(t: &mut Tensor) -> Result<(), OjasError> {
    if t.device().is_some() {
        return t.device_buffer_mut().map(|_| ());
    }
    let n = t.num_elements()?;
    t.ensure_writable_f32(n)?;
    if t.all_finite_cached(|s| Ok(s.iter().all(|x| x.is_finite())))? {
        Ok(())
    } else {
        Err(OjasError::NonFinite {
            op: "adamw_all_or_nothing",
        })
    }
}

fn check_entry(
    i: usize,
    e: &mut AdamWEntry<'_>,
    step: u64,
    budget: &Budget,
    grad_scale: f32,
    known: Option<GradKnown>,
) -> Result<(), OptimError> {
    let name: &str = e.name;
    let refused = |source: OjasError| OptimError::Refused {
        entry: i,
        name: name.to_string(),
        source,
    };
    adamw_step_dims(&*e.param, e.grad, &*e.moment1, &*e.moment2).map_err(refused)?;
    for t in [&*e.param, e.grad, &*e.moment1, &*e.moment2] {
        if t.dtype() != DType::F32 {
            return Err(refused(OjasError::Dtype {
                op: "adamw_all_or_nothing",
                expected: DType::F32,
                got: t.dtype(),
            }));
        }
    }
    check_adamw(e.config, step).map_err(refused)?;
    for t in [&mut *e.param, &mut *e.moment1, &mut *e.moment2] {
        updatable(t).map_err(refused)?;
    }
    if let Some(k) = known {
        let worst = k.max_abs * grad_scale;
        if !k.non_finite && (worst * worst).is_finite() {
            return Ok(());
        }
    }
    let host = e.grad.to_host(budget).map_err(refused)?;
    let values = host.f32_slice().map_err(refused)?;
    let unsafe_at = |g: &f32| {
        let scaled = g * grad_scale;
        !(scaled * scaled).is_finite()
    };
    match values.iter().position(unsafe_at) {
        None => Ok(()),
        Some(position) => Err(OptimError::NonFiniteGrad {
            entry: i,
            name: e.name.to_string(),
            position,
            value: values[position],
        }),
    }
}

/// Stateful, device-resident AdamW optimizer owning the first and second moment
/// tensors for a fixed list of trainable parameters.
pub struct DeviceAdamW {
    moments: Vec<(Tensor, Tensor)>,
    step_count: u64,
}

/// Host-side snapshot of `(first_moment, second_moment)` f32 buffers for each
/// tracked parameter.
pub type MomentSnapshot = Vec<(Vec<f32>, Vec<f32>)>;

impl DeviceAdamW {
    /// Allocate zeroed F32 `(m, v)` moment buffers for every entry in `specs`,
    /// charged to `backend.budget()` and placed on `backend`.
    pub fn new<B: Backend + ?Sized>(backend: &B, specs: &[ParamSpec]) -> Result<Self, OjasError> {
        let mut moments = Vec::with_capacity(specs.len());
        for spec in specs {
            let m = Tensor::zeros(&spec.shape, DType::F32, backend.budget())?;
            let v = Tensor::zeros(&spec.shape, DType::F32, backend.budget())?;
            let (m, v) = if backend.id() == BackendId::Cpu {
                (m, v)
            } else {
                (backend.upload(&m)?, backend.upload(&v)?)
            };
            moments.push((m, v));
        }
        Ok(Self {
            moments,
            step_count: 0,
        })
    }

    /// Number of optimizer steps completed so far.
    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    /// Per-parameter `(first, second)` device moment buffers.
    pub fn moments(&self) -> &[(Tensor, Tensor)] {
        &self.moments
    }

    /// Replace the moment buffers and step count (e.g., when loading a checkpoint).
    pub fn restore<B: Backend + ?Sized>(
        &mut self,
        backend: &B,
        moments: Vec<(Tensor, Tensor)>,
        step_count: u64,
    ) -> Result<(), OjasError> {
        if moments.len() != self.moments.len() {
            return Err(OjasError::OutOfRange {
                op: "DeviceAdamW::restore",
                detail: format!(
                    "expected {} moment pairs, got {}",
                    self.moments.len(),
                    moments.len()
                ),
            });
        }
        let mut placed = Vec::with_capacity(moments.len());
        for ((m, v), (cur_m, _)) in moments.into_iter().zip(&self.moments) {
            if m.shape() != cur_m.shape() || v.shape() != cur_m.shape() {
                return Err(OjasError::Shape {
                    op: "DeviceAdamW::restore",
                    detail: format!(
                        "moment shapes {:?}/{:?} do not match {:?}",
                        m.shape(),
                        v.shape(),
                        cur_m.shape()
                    ),
                });
            }
            if m.dtype() != DType::F32 || v.dtype() != DType::F32 {
                return Err(OjasError::Dtype {
                    op: "DeviceAdamW::restore",
                    expected: DType::F32,
                    got: if m.dtype() != DType::F32 {
                        m.dtype()
                    } else {
                        v.dtype()
                    },
                });
            }
            let (m, v) = if backend.id() == BackendId::Cpu {
                (m, v)
            } else {
                (backend.upload(&m)?, backend.upload(&v)?)
            };
            placed.push((m, v));
        }
        self.moments = placed;
        self.step_count = step_count;
        Ok(())
    }

    /// Download all `(m, v)` moment pairs to host `Vec<f32>` buffers.
    pub fn read_moments<B: Backend + ?Sized>(
        &self,
        backend: &B,
    ) -> Result<MomentSnapshot, OjasError> {
        backend.sync()?;
        let mut out = Vec::with_capacity(self.moments.len());
        for (m, v) in &self.moments {
            out.push((
                backend.download(m)?.to_f32_vec()?,
                backend.download(v)?.to_f32_vec()?,
            ));
        }
        Ok(out)
    }

    /// Atomically validate and apply one AdamW step across all `params` using
    /// `grads` scaled by `grad_scale`, then advance `step_count` by 1.
    #[allow(clippy::too_many_arguments)]
    pub fn step<B: Backend + ?Sized>(
        &mut self,
        backend: &B,
        names: &[&str],
        params: &mut [Tensor],
        grads: &mut [Tensor],
        configs: &[AdamWConfig],
        grad_scale: f32,
        known: Option<&[GradKnown]>,
    ) -> Result<(), OptimError> {
        let n = self.moments.len();
        if names.len() != n || params.len() != n || grads.len() != n || configs.len() != n {
            return Err(OptimError::Refused {
                entry: 0,
                name: String::new(),
                source: OjasError::OutOfRange {
                    op: "DeviceAdamW::step",
                    detail: format!(
                        "length mismatch: {} moments, {} names, {} params, {} grads, {} configs",
                        n,
                        names.len(),
                        params.len(),
                        grads.len(),
                        configs.len()
                    ),
                },
            });
        }
        if !grad_scale.is_finite() {
            return Err(OptimError::Refused {
                entry: 0,
                name: String::new(),
                source: OjasError::NonFinite {
                    op: "DeviceAdamW::step",
                },
            });
        }
        let step_before = self.step_count;
        // Pass 1: check everything with the unscaled grads judged under `grad_scale`.
        {
            let mut entries: Vec<AdamWEntry<'_>> = names
                .iter()
                .zip(params.iter_mut())
                .zip(grads.iter())
                .zip(self.moments.iter_mut())
                .zip(configs.iter())
                .map(|((((&name, param), grad), (m1, m2)), &config)| AdamWEntry {
                    name,
                    param,
                    grad,
                    moment1: m1,
                    moment2: m2,
                    config,
                })
                .collect();
            check_all(
                backend,
                &mut entries,
                step_before,
                backend.budget(),
                grad_scale,
                known,
            )?;
        }
        // Pass 2: apply all updates in order with `grad_scale`.
        {
            let mut entries: Vec<AdamWEntry<'_>> = names
                .iter()
                .zip(params.iter_mut())
                .zip(grads.iter())
                .zip(self.moments.iter_mut())
                .zip(configs.iter())
                .map(|((((&name, param), grad), (m1, m2)), &config)| AdamWEntry {
                    name,
                    param,
                    grad,
                    moment1: m1,
                    moment2: m2,
                    config,
                })
                .collect();
            apply_all(backend, &mut entries, step_before, grad_scale)?;
        }
        self.step_count += 1;
        Ok(())
    }
}
