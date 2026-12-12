//! AdamW over a list of trainable tensors, all or nothing.
//!
//! [`ojas_core::BackendModule::adamw_step`] is one parameter: it checks its own step and
//! writes only if that step is finite. Called once per tensor, a
//! non-finite step in tensor `k` leaves tensors `0..k` stepped and the rest
//! not, and the moments of those first `k` have moved with them. That
//! contract is unchanged; [`adamw_all_or_nothing`] wraps it in two passes.
//!
//! **Pass 1** touches nothing. For every entry it checks the four operands'
//! shapes and `F32` dtype ([`adamw_step_dims`]), the config and step
//! ([`check_adamw`], so a bad config is refused before tensor 0 moves, not
//! at tensor 0), that the parameter and both moments can be updated in
//! place (uniquely owned, not shared with a clone the caller still holds;
//! a host tensor also contiguous and finite), and that every gradient value
//! is safe.
//!
//! **Pass 2** calls [`ojas_core::BackendModule::adamw_step`] on each entry in order, then
//! [`ojas_core::BackendCore::sync`] so a deferring backend's fault surfaces here.
//!
//! The passes are public separately: [`check_all`] is pass 1 and [`apply_all`]
//! is pass 2, and [`adamw_all_or_nothing`] is the two in a row. A caller that
//! owns the gradients somewhere a refusal must not lose them (the step
//! provider's bank) runs [`check_all`] while they are still there and
//! [`apply_all`] only after it has let go of them. `check_all` is the one place
//! the refusal rule lives. It also takes the gradient's already-scanned
//! summary ([`GradKnown`]) and scale: a gradient the caller has read once for
//! its norm is not read again, and a `grad_scale` the caller will apply is
//! judged on the scaled values, as if it had been applied.
//!
//! # What "safe" means, and what it costs
//!
//! `Backend` has no finite-check op, so pass 1 reads every gradient to the
//! host ([`Tensor::to_host`], after one [`ojas_core::BackendCore::sync`]) and scans it. (A
//! caller that already read a gradient passes its [`GradKnown`] summary, and
//! [`check_all`] then skips that gradient's readback when the summary shows it
//! safe by the rule below, applied to its largest magnitude times the scale; an
//! entry the summary does not clear is read as described here.) A
//! value is safe when `g * g` is a finite f32, i.e. `g` is finite and
//! `|g| <= `[`GRAD_ABS_LIMIT`] (`2^64 - 2^40`). That is exactly the
//! condition for the second moment `v' = b2 v + (1 - b2) g^2` and the first
//! `m' = b1 m + (1 - b1) g` to stay finite: both are convex combinations of
//! a finite prior moment and a finite term, so neither can overflow, and
//! the update `lr * (m_hat / (sqrt(v_hat) + eps) + wd * p)` is then finite
//! for finite `p`, `lr` and `eps > 0`. It assumes finite parameters and
//! moments on entry for device tensors (a host tensor is scanned), which
//! holds for state this module and
//! [`super::adapters`] produced (the checkpoint reader refuses a non-finite
//! one). It does not download the parameters or moments; that would be
//! four times the traffic.
//!
//! Cost: one readback of each gradient (`4 * n` bytes per tensor, charged to
//! the `budget` passed in, one tensor at a time) and one scan of it. On a
//! host-resident tensor `to_host` is a handle copy and the cost is the
//! scan alone. The backend's own per-tensor device check still runs inside
//! pass 2; if it nevertheless refuses entry `k` (a state the scan cannot
//! see), the error is [`OptimError::Applied`] and says how many entries
//! had already been stepped. Nothing is retried.

use std::fmt;

use ojas_core::{
    adamw_step_dims, check_adamw, AdamWBatchEntry, AdamWConfig, Backend, Budget, DType, OjasError,
    Tensor,
};

/// The largest f32 whose square is a finite f32 (`2^64 - 2^40`, just under
/// `sqrt(f32::MAX)`): the largest gradient magnitude pass 1 accepts.
pub const GRAD_ABS_LIMIT: f32 = 1.844_674_3e19;

/// What a caller already read from a gradient (its largest magnitude and
/// whether it held a NaN or infinity), so [`check_all`] need not read it again.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradKnown {
    pub max_abs: f32,
    pub non_finite: bool,
}

/// One tensor's step: its parameter, gradient, both moments and the config
/// (already carrying this entry's learning rate and weight decay).
pub struct AdamWEntry<'a> {
    pub name: &'a str,
    pub param: &'a mut Tensor,
    pub grad: &'a Tensor,
    pub moment1: &'a mut Tensor,
    pub moment2: &'a mut Tensor,
    pub config: AdamWConfig,
}

/// Why [`adamw_all_or_nothing`] stopped.
#[derive(Debug)]
pub enum OptimError {
    /// Pass 1 found a gradient value that is NaN, infinite or too large to
    /// square. Nothing was written.
    NonFiniteGrad {
        entry: usize,
        name: String,
        /// Index of the first such value in row-major order.
        position: usize,
        value: f32,
    },
    /// Pass 1 refused entry `entry`'s operands, config or step, or could not
    /// read its gradient. Nothing was written.
    Refused {
        entry: usize,
        name: String,
        source: OjasError,
    },
    /// Pass 1 could not synchronise the backend. Nothing was written.
    Sync(OjasError),
    /// Pass 2: the backend refused entry `entry` after pass 1 passed. The
    /// `applied` entries before it were stepped.
    Applied {
        entry: usize,
        name: String,
        applied: usize,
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
/// [`ojas_core::BackendModule::adamw_step`] takes it), or none. See the module docs for the
/// two passes, the finiteness condition and its cost. `budget` is charged
/// for one downloaded gradient at a time.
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
///
/// `grad_scale` is a factor the caller will multiply every gradient by before
/// [`apply_all`]; the gradients are judged as `g * grad_scale` (f32, the
/// product the backend's `scale_grad` forms), not as stored, so a scale that
/// pushes a finite gradient over the limit is refused here, before the caller
/// has scaled anything. `known`, when given, holds one [`GradKnown`] per entry
/// and spares the gradient's readback whenever it already shows the scaled
/// gradient safe; an entry it does not clear is read (and the first bad value
/// located) as usual, so the error is the same either way.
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

/// Queue [`ojas_core::BackendFloat::adamw_step_scaled`] for every entry in
/// order with `grad_scale`, without calling [`ojas_core::BackendCore::sync`]. Intended for callers that
/// perform a single step-boundary finiteness check and sync after queuing the
/// full optimizer pass.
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

/// Pass 2 alone with a fused `grad_scale`: step every entry through
/// [`ojas_core::BackendModule::adamw_step_batch`] (multiplying each gradient by
/// `grad_scale` on read without mutating it), then synchronise. Call it only on
/// a batch [`check_all`] accepted at the same `grad_scale`.
pub fn apply_all_scaled<B: Backend + ?Sized>(
    backend: &B,
    entries: &mut [AdamWEntry<'_>],
    step: u64,
    grad_scale: f32,
) -> Result<(), OptimError> {
    if entries.is_empty() {
        return backend.sync().map_err(OptimError::SyncAfterApply);
    }
    let first_name = entries[0].name.to_string();
    let mut batch: Vec<AdamWBatchEntry<'_>> = entries
        .iter_mut()
        .map(|e| AdamWBatchEntry {
            param: e.param,
            grad: e.grad,
            moment1: e.moment1,
            moment2: e.moment2,
            config: e.config,
        })
        .collect();
    backend
        .adamw_step_batch(&mut batch, step, grad_scale)
        .map_err(|source| OptimError::Applied {
            entry: 0,
            name: first_name,
            applied: 0,
            source,
        })?;
    backend.sync().map_err(OptimError::SyncAfterApply)
}

/// Whether a backend's in-place update of `t` would be accepted, without
/// writing: a uniquely owned allocation (a host tensor also contiguous), and
/// for a host tensor finite values. A clone of a parameter or moment kept
/// alive by the caller, or a non-finite host moment, makes the backend refuse
/// at that entry in pass 2, after the entries before it have moved.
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
    // Raw read (no device fault check): the scan below is the non-finite check.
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
