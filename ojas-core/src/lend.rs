//! Lending device results to host code where they live, without copying them.
//!
//! A training step reads back what the device computed: the gradient sums
//! that decide clipping and refusal, the loss. A readback copies the bytes
//! into a new host tensor. A lend hands them, read-only, to a
//! [`HostFold`] the caller supplies, and gives the fold back:
//!
//! - The backend first waits for the work that writes the tensors and
//!   reports any fault it deferred, exactly as [`BackendCore::download`]
//!   would. Then it calls the fold once per tensor, in argument order, with
//!   that tensor's whole contiguous window.
//! - Where the backend can read its own memory in place (the CPU's host
//!   tensors; Metal's shared buffers, on its device thread), nothing is
//!   copied and the lend is [`LendRoute::InPlace`].
//! - Anywhere else the backend downloads each tensor with its own checked
//!   `download` and lends the host copy ([`lend_by_download`],
//!   [`LendRoute::Copied`]). That is the trait's default, so every backend
//!   lends, and the route a call took is returned, never hidden.
//!
//! Call [`lend`], not [`BackendCore::lend_host`] directly: `lend` checks
//! that the backend kept the contract (each tensor folded once, in order,
//! with its own dtype and length), counts in-place lends in
//! [`crate::Budget::host_lends`], and hands back the fold's own type.
//!
//! A fold runs on whatever thread the backend reads on. On Metal that is the
//! device thread, so a fold must not call a backend (the device refuses the
//! re-entry), must not block on a lock or channel a backend caller may
//! hold, and should not reserve budget (the device thread refuses a pool
//! trim, so a reservation under pressure fails closed). Every other op on
//! that backend waits behind it. A fold's own error is returned unchanged.
//! The design and its review are in
//! the lend-host design plan (kept outside this repository).

use std::any::Any;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::backend::{BackendCore, BackendId};
use crate::{DType, OjasError, Tensor};

/// One lent tensor's contiguous window, read-only, tagged with its dtype.
///
/// Never mutable: a host write would bypass what a backend knows about its
/// own buffers (Metal's finite-scan marks, its snapshot of uploaded ids).
#[derive(Clone, Copy, Debug)]
pub enum HostSlice<'a> {
    /// `F32` variant (f32).
    F32(&'a [f32]),
    /// `U32` variant (u32).
    U32(&'a [u32]),
    /// bf16 bits (`f32` bits `>> 16`).
    Bf16(&'a [u16]),
    /// IEEE half bits.
    F16(&'a [u16]),
    /// IEEE 754 binary64 (`f64`).
    F64(&'a [f64]),
    /// FP8 E4M3 raw bytes.
    Fp8E4M3(&'a [u8]),
    /// FP8 E5M2 raw bytes.
    Fp8E5M2(&'a [u8]),
    /// Signed 8-bit integers (`i8`).
    I8(&'a [i8]),
    /// Signed 16-bit integers (`i16`).
    I16(&'a [i16]),
    /// Signed 32-bit integers (`i32`).
    I32(&'a [i32]),
    /// Signed 64-bit integers (`i64`).
    I64(&'a [i64]),
    /// Unsigned 8-bit integers (`u8`).
    U8(&'a [u8]),
    /// Boolean values encoded as `0`/`1` bytes.
    Bool(&'a [u8]),
}

impl HostSlice<'_> {
    /// Executes or returns dtype.
    pub fn dtype(&self) -> DType {
        match self {
            HostSlice::F32(_) => DType::F32,
            HostSlice::U32(_) => DType::U32,
            HostSlice::Bf16(_) => DType::Bf16,
            HostSlice::F16(_) => DType::F16,
            HostSlice::F64(_) => DType::F64,
            HostSlice::Fp8E4M3(_) => DType::Fp8E4M3,
            HostSlice::Fp8E5M2(_) => DType::Fp8E5M2,
            HostSlice::I8(_) => DType::I8,
            HostSlice::I16(_) => DType::I16,
            HostSlice::I32(_) => DType::I32,
            HostSlice::I64(_) => DType::I64,
            HostSlice::U8(_) => DType::U8,
            HostSlice::Bool(_) => DType::Bool,
        }
    }

    /// Elements in the window.
    pub fn len(&self) -> usize {
        match self {
            HostSlice::F32(v) => v.len(),
            HostSlice::U32(v) => v.len(),
            HostSlice::Bf16(v) | HostSlice::F16(v) => v.len(),
            HostSlice::F64(v) => v.len(),
            HostSlice::Fp8E4M3(v)
            | HostSlice::Fp8E5M2(v)
            | HostSlice::U8(v)
            | HostSlice::Bool(v) => v.len(),
            HostSlice::I8(v) => v.len(),
            HostSlice::I16(v) => v.len(),
            HostSlice::I32(v) => v.len(),
            HostSlice::I64(v) => v.len(),
        }
    }

    /// Executes or returns is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Host code a backend lends tensors to: called once per tensor, in
/// argument order, with exactly that tensor's window.
///
/// Owned and `'static` because a backend may run it on a thread of its own
/// and send it back. An error ends the lend: no later tensor is folded, and
/// the error is returned unchanged.
pub trait HostFold: Any + Send {
    /// Executes or returns fold.
    fn fold(&mut self, index: usize, window: HostSlice<'_>) -> Result<(), OjasError>;
}

/// How a lend reached the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LendRoute {
    /// Every window was read where it lives. Nothing was copied.
    InPlace,
    /// Every tensor was downloaded with the backend's own `download`, and
    /// the host copies were lent. Counted in
    /// [`crate::Budget::device_readbacks`].
    Copied,
}

/// A finished lend: the fold, back from wherever it ran, and the route.
pub struct Lent {
    /// Fold (`fold`).
    pub fold: Box<dyn HostFold>,
    /// Route (`route`).
    pub route: LendRoute,
}

impl fmt::Debug for Lent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Lent").field("route", &self.route).finish()
    }
}

const OP: &str = "lend_host";

/// `t`'s host window lent to `fold` as tensor `index`. A strided view is
/// refused, on every route: a lend is of whole contiguous windows.
fn fold_host(fold: &mut dyn HostFold, index: usize, t: &Tensor) -> Result<(), OjasError> {
    if !t.is_contiguous()? {
        return Err(OjasError::Shape {
            op: OP,
            detail: format!("tensor {index} is a strided view; a lend is of contiguous windows"),
        });
    }
    fold.fold(index, t.host_slice()?)
}

/// The checked copy route, and [`BackendCore::lend_host`]'s default: each
/// tensor downloaded with `b`'s own [`BackendCore::download`] (so its fault
/// checks run, and the copy is charged and counted as a readback), then
/// lent to `fold`, one at a time. [`LendRoute::Copied`].
///
/// Each tensor's faults are reported by its own download, so on a backend
/// that observes faults during a read (wgpu), a fault in a later tensor can
/// surface after earlier windows were folded. A caller discards the fold on
/// any error.
pub fn lend_by_download<B: BackendCore + ?Sized>(
    b: &B,
    tensors: &[&Tensor],
    mut fold: Box<dyn HostFold>,
) -> Result<Lent, OjasError> {
    for (index, t) in tensors.iter().enumerate() {
        let host = b.download(t)?;
        fold_host(&mut *fold, index, &host)?;
    }
    Ok(Lent {
        fold,
        route: LendRoute::Copied,
    })
}

/// The route of a backend whose own memory is the host's (the CPU): when
/// every tensor is a host tensor, each window is lent in place,
/// [`LendRoute::InPlace`]. Otherwise the whole call is
/// [`lend_by_download`]: one route per call, so the fold sees every
/// window in order either way.
pub fn lend_host_in_place<B: BackendCore + ?Sized>(
    b: &B,
    tensors: &[&Tensor],
    mut fold: Box<dyn HostFold>,
) -> Result<Lent, OjasError> {
    if tensors.iter().any(|t| t.device().is_some()) {
        return lend_by_download(b, tensors, fold);
    }
    for (index, t) in tensors.iter().enumerate() {
        fold_host(&mut *fold, index, t)?;
    }
    Ok(Lent {
        fold,
        route: LendRoute::InPlace,
    })
}

/// Wraps the caller's fold so [`lend_at`] can check that the backend kept
/// the contract (indices `0..n` in order, each window of its tensor's dtype
/// and element count) and can say which tensor a failure stopped at:
/// `done` counts the windows folded without error, shared with the caller
/// because a failed lend does not give the fold back.
struct Checked<F> {
    inner: F,
    want: Vec<(DType, usize)>,
    next: usize,
    done: Arc<AtomicUsize>,
    backend: BackendId,
}

impl<F> Checked<F> {
    fn broke(&self, detail: String) -> OjasError {
        broke(self.backend, detail)
    }
}

fn broke(backend: BackendId, detail: String) -> OjasError {
    OjasError::Backend {
        id: backend,
        detail: format!("lend_host broke its contract: {detail}"),
    }
}

impl<F: HostFold> HostFold for Checked<F> {
    fn fold(&mut self, index: usize, window: HostSlice<'_>) -> Result<(), OjasError> {
        if index != self.next {
            return Err(self.broke(format!("tensor {index} folded, {} expected", self.next)));
        }
        let Some(&(dtype, len)) = self.want.get(index) else {
            return Err(self.broke(format!(
                "tensor {index} folded, only {} lent",
                self.want.len()
            )));
        };
        if window.dtype() != dtype || window.len() != len {
            return Err(self.broke(format!(
                "tensor {index} lent as {:?} x {}, it is {dtype:?} x {len}",
                window.dtype(),
                window.len()
            )));
        }
        self.next += 1;
        self.inner.fold(index, window)?;
        self.done.store(self.next, Ordering::Release);
        Ok(())
    }
}

/// [`lend_at`] without the failing index.
///
/// The one entry point callers use. It checks the backend's side of the
/// contract (every tensor folded exactly once, in order, with its own dtype
/// and element count; a breach is [`OjasError::Backend`]) and counts every
/// window read without a copy in [`crate::Budget::host_lends`] of `b`'s
/// budget: on [`LendRoute::InPlace`] every tensor; on
/// [`LendRoute::Copied`] the host tensors, which a download hands back as
/// they are (their device tensors are counted as readbacks by their
/// downloads). So every tensor a lend reads is counted once, under one
/// counter or the other. An empty `tensors` lends nothing: it does not
/// wait, report a fault or call the backend, and returns the fold untouched
/// as [`LendRoute::InPlace`].
pub fn lend<B: BackendCore + ?Sized, F: HostFold>(
    b: &B,
    tensors: &[&Tensor],
    fold: F,
) -> Result<(F, LendRoute), OjasError> {
    lend_at(b, tensors, fold).map_err(|(_, error)| error)
}

/// Lend `tensors` to `fold` through `b` ([`BackendCore::lend_host`]) and
/// return the fold with the route the backend took, as [`lend`] documents.
///
/// A failure comes with the index of the tensor it stopped at: the number
/// of windows folded before it. A pending fault, or any error before the
/// first read, is index 0; a failed download, map or fold of tensor `k` is
/// `k`; a contract breach found after every window was folded is the last
/// index. A caller that names what failed (a gradient bank naming its entry)
/// maps the index back to its own records.
pub fn lend_at<B: BackendCore + ?Sized, F: HostFold>(
    b: &B,
    tensors: &[&Tensor],
    fold: F,
) -> Result<(F, LendRoute), (usize, OjasError)> {
    if tensors.is_empty() {
        return Ok((fold, LendRoute::InPlace));
    }
    let backend = b.id();
    let last = tensors.len() - 1;
    let mut want = Vec::new();
    want.try_reserve_exact(tensors.len()).map_err(|_| {
        (
            0,
            OjasError::CapacityExceeded {
                requested: (tensors.len() * std::mem::size_of::<(DType, usize)>()) as u64,
                cap: 0,
                live: 0,
            },
        )
    })?;
    let overflow = || OjasError::OutOfRange {
        op: OP,
        detail: "lent bytes overflow u64".to_string(),
    };
    // Bytes of every tensor, and of the host tensors alone.
    let (mut all, mut host) = (0u64, 0u64);
    let mut host_windows = 0u64;
    for (index, t) in tensors.iter().enumerate() {
        let n = t.num_elements().map_err(|e| (index, e))?;
        want.push((t.dtype(), n));
        let size = (n as u64)
            .checked_mul(t.dtype().size() as u64)
            .ok_or_else(|| (index, overflow()))?;
        all = all.checked_add(size).ok_or_else(|| (index, overflow()))?;
        if t.device().is_none() {
            host += size;
            host_windows += 1;
        }
    }
    let done = Arc::new(AtomicUsize::new(0));
    let checked = Checked {
        inner: fold,
        want,
        next: 0,
        done: Arc::clone(&done),
        backend,
    };
    let stopped = || done.load(Ordering::Acquire).min(last);
    let lent = b
        .lend_host(tensors, Box::new(checked))
        .map_err(|e| (stopped(), e))?;
    let any: Box<dyn Any> = lent.fold;
    let checked = any
        .downcast::<Checked<F>>()
        .map_err(|_| (last, broke(backend, "it returned another fold".to_string())))?;
    if checked.next != tensors.len() {
        let error = checked.broke(format!(
            "{} of {} tensors folded",
            checked.next,
            tensors.len()
        ));
        return Err((stopped(), error));
    }
    match lent.route {
        LendRoute::InPlace => b.budget().record_lends(tensors.len() as u64, all),
        LendRoute::Copied if host_windows > 0 => b.budget().record_lends(host_windows, host),
        LendRoute::Copied => {}
    }
    Ok((checked.inner, lent.route))
}

/// Bits of `|x|` at and above which an `f32` is infinite or NaN.
const NON_FINITE_BITS: u32 = 0x7f80_0000;

/// Per-tensor summary of a contiguous `F32` gradient tensor returned by
/// [`BackendCore::scan_f32_grads`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradScanSummary {
    /// Squared L2 norm of this tensor alone in `f64`, or `None` when `norm` is `false`.
    pub sq_norm: Option<f64>,
    /// Running squared L2 norm of every tensor up to and including this one in `f64`,
    /// or `None` when `norm` is `false`. On the default host lend route
    /// ([`scan_f32_grads_by_lend`]), this is the exact sequential `f64` fold across all
    /// elements in row-major order; on a device reduction route, this is the prefix sum of
    /// per-tensor `sq_norm`s.
    pub running_sq: Option<f64>,
    /// Largest `|x|` in the tensor (`f32::from_bits(max(x.to_bits() & 0x7fff_ffff))`);
    /// meaningless when `non_finite` is `true`.
    pub max_abs: f32,
    /// Whether any element was NaN or infinite (`max_bits >= 0x7f80_0000`).
    pub non_finite: bool,
}

struct GradScanFold {
    running: Option<f64>,
    summaries: Vec<GradScanSummary>,
}

impl HostFold for GradScanFold {
    fn fold(&mut self, _: usize, window: HostSlice<'_>) -> Result<(), OjasError> {
        let HostSlice::F32(values) = window else {
            return Err(OjasError::Dtype {
                op: "Tensor::f32_slice",
                expected: DType::F32,
                got: window.dtype(),
            });
        };
        let mut max_bits = 0u32;
        let (sq_norm, running_sq) = match self.running {
            Some(mut running) => {
                let mut local = 0.0f64;
                for &x in values {
                    let w = f64::from(x);
                    let sq = w * w;
                    local += sq;
                    running += sq;
                    max_bits = max_bits.max(x.to_bits() & 0x7fff_ffff);
                }
                (Some(local), Some(running))
            }
            None => {
                for &x in values {
                    max_bits = max_bits.max(x.to_bits() & 0x7fff_ffff);
                }
                (None, None)
            }
        };
        self.running = running_sq;
        self.summaries.push(GradScanSummary {
            sq_norm,
            running_sq,
            max_abs: f32::from_bits(max_bits),
            non_finite: max_bits >= NON_FINITE_BITS,
        });
        Ok(())
    }
}

/// The default [`BackendCore::scan_f32_grads`]: validates that every tensor is a
/// contiguous `F32` view and folds them in order through [`lend_at`].
pub fn scan_f32_grads_by_lend<B: BackendCore + ?Sized>(
    b: &B,
    tensors: &[&Tensor],
    norm: bool,
) -> Result<Vec<GradScanSummary>, OjasError> {
    const SLICE_OP: &str = "Tensor::f32_slice";
    for t in tensors {
        if t.dtype() != DType::F32 {
            return Err(OjasError::Dtype {
                op: SLICE_OP,
                expected: DType::F32,
                got: t.dtype(),
            });
        }
        if !t.is_contiguous()? {
            return Err(OjasError::Shape {
                op: SLICE_OP,
                detail: "view is not contiguous".to_string(),
            });
        }
    }
    if tensors.is_empty() {
        return Ok(Vec::new());
    }
    let (fold, _) = lend_at(
        b,
        tensors,
        GradScanFold {
            running: norm.then_some(0.0f64),
            summaries: Vec::with_capacity(tensors.len()),
        },
    )
    .map_err(|(_, err)| err)?;
    Ok(fold.summaries)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Budget;

    /// A backend with every default: its `download` of a host tensor is a
    /// shared clone, so the default lend is the copy route without a copy.
    struct Plain(Budget);

    impl BackendCore for Plain {
        fn id(&self) -> BackendId {
            BackendId::Cpu
        }
        fn budget(&self) -> &Budget {
            &self.0
        }
    }

    /// Lends host tensors in place, as the CPU backend does.
    struct InPlaceHost(Budget);

    impl BackendCore for InPlaceHost {
        fn id(&self) -> BackendId {
            BackendId::Cpu
        }
        fn budget(&self) -> &Budget {
            &self.0
        }
        fn lend_host(&self, ts: &[&Tensor], fold: Box<dyn HostFold>) -> Result<Lent, OjasError> {
            lend_host_in_place(self, ts, fold)
        }
    }

    /// Breaks the contract in one way per variant.
    enum Breach {
        SkipLast,
        Reorder,
        Shorten,
        OtherFold,
        Twice,
    }

    struct Rogue(Budget, Breach);

    impl BackendCore for Rogue {
        fn id(&self) -> BackendId {
            BackendId::Metal
        }
        fn budget(&self) -> &Budget {
            &self.0
        }
        fn lend_host(
            &self,
            ts: &[&Tensor],
            mut fold: Box<dyn HostFold>,
        ) -> Result<Lent, OjasError> {
            let slices: Vec<HostSlice<'_>> = ts.iter().map(|t| t.host_slice().unwrap()).collect();
            match self.1 {
                Breach::SkipLast => {
                    for (i, s) in slices.iter().enumerate().take(slices.len() - 1) {
                        fold.fold(i, *s)?;
                    }
                }
                Breach::Reorder => {
                    fold.fold(1, slices[1])?;
                    fold.fold(0, slices[0])?;
                }
                Breach::Shorten => {
                    let HostSlice::F32(v) = slices[0] else {
                        unreachable!()
                    };
                    fold.fold(0, HostSlice::F32(&v[1..]))?;
                }
                Breach::OtherFold => {
                    return Ok(Lent {
                        fold: Box::new(Sum::default()),
                        route: LendRoute::InPlace,
                    })
                }
                Breach::Twice => {
                    fold.fold(0, slices[0])?;
                    fold.fold(0, slices[0])?;
                }
            }
            Ok(Lent {
                fold,
                route: LendRoute::InPlace,
            })
        }
    }

    /// Records what it was lent.
    #[derive(Debug, Default)]
    struct Sum {
        seen: Vec<(usize, DType, usize)>,
        total: f64,
        halves: Vec<u16>,
        fail_at: Option<usize>,
    }

    impl HostFold for Sum {
        fn fold(&mut self, index: usize, w: HostSlice<'_>) -> Result<(), OjasError> {
            if self.fail_at == Some(index) {
                return Err(OjasError::NonFinite {
                    op: "fold under test",
                });
            }
            self.seen.push((index, w.dtype(), w.len()));
            match w {
                HostSlice::F32(v) => self.total += v.iter().map(|&x| f64::from(x)).sum::<f64>(),
                HostSlice::U32(v) => self.total += v.iter().map(|&x| f64::from(x)).sum::<f64>(),
                HostSlice::Bf16(v) | HostSlice::F16(v) => self.halves.extend_from_slice(v),
                HostSlice::F64(v) => self.total += v.iter().sum::<f64>(),
                HostSlice::I8(v) => self.total += v.iter().map(|&x| f64::from(x)).sum::<f64>(),
                HostSlice::I16(v) => self.total += v.iter().map(|&x| f64::from(x)).sum::<f64>(),
                HostSlice::I32(v) => self.total += v.iter().map(|&x| f64::from(x)).sum::<f64>(),
                HostSlice::I64(v) => self.total += v.iter().map(|&x| x as f64).sum::<f64>(),
                HostSlice::U8(v)
                | HostSlice::Bool(v)
                | HostSlice::Fp8E4M3(v)
                | HostSlice::Fp8E5M2(v) => {
                    self.total += v.iter().map(|&x| f64::from(x)).sum::<f64>();
                }
            }
            Ok(())
        }
    }

    fn three(budget: &Budget) -> Vec<Tensor> {
        vec![
            Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], budget).unwrap(),
            Tensor::from_u32(&[10, 20], &[2], budget).unwrap(),
            Tensor::from_bf16_bits(&[0x3f80, 0x8000], &[2], budget).unwrap(),
        ]
    }

    #[test]
    fn an_in_place_lend_folds_each_window_in_order_and_counts_lends_not_readbacks() {
        let budget = Budget::new(1 << 12);
        let ts = three(&budget);
        let refs: Vec<&Tensor> = ts.iter().collect();
        let b = InPlaceHost(budget.clone());
        let (sum, route) = lend(&b, &refs, Sum::default()).unwrap();
        assert_eq!(route, LendRoute::InPlace);
        assert_eq!(
            sum.seen,
            [(0, DType::F32, 3), (1, DType::U32, 2), (2, DType::Bf16, 2)]
        );
        assert_eq!(sum.total, 36.0);
        assert_eq!(sum.halves, [0x3f80, 0x8000]);
        assert_eq!(budget.host_lends(), (3, 12 + 8 + 4));
        assert_eq!(budget.device_readbacks(), (0, 0));
    }

    #[test]
    fn the_default_lend_is_the_copy_route_and_counts_each_host_tensor_once() {
        let budget = Budget::new(1 << 12);
        let ts = three(&budget);
        let refs: Vec<&Tensor> = ts.iter().collect();
        let (sum, route) = lend(&Plain(budget.clone()), &refs, Sum::default()).unwrap();
        assert_eq!(route, LendRoute::Copied);
        assert_eq!(sum.seen.len(), 3);
        // A download of a host tensor is the tensor itself, no readback, so
        // the lend counts it: every tensor read is counted once.
        assert_eq!(budget.host_lends(), (3, 24));
        assert_eq!(budget.device_readbacks(), (0, 0));
    }

    /// A backend whose `download` counts its calls in order and can fail one.
    struct Downloads {
        budget: Budget,
        calls: std::sync::Mutex<Vec<usize>>,
        fail_at: Option<usize>,
    }

    impl BackendCore for Downloads {
        fn id(&self) -> BackendId {
            BackendId::Wgpu
        }
        fn budget(&self) -> &Budget {
            &self.budget
        }
        fn download(&self, t: &Tensor) -> Result<Tensor, OjasError> {
            let mut calls = self.calls.lock().unwrap();
            let call = calls.len();
            calls.push(t.num_elements()?);
            if self.fail_at == Some(call) {
                return Err(OjasError::NonFinite {
                    op: "download under test",
                });
            }
            Ok(t.clone())
        }
    }

    #[test]
    fn the_copy_route_downloads_each_tensor_once_in_order_through_the_backend() {
        let budget = Budget::new(1 << 12);
        let ts = three(&budget);
        let refs: Vec<&Tensor> = ts.iter().collect();
        let b = Downloads {
            budget: budget.clone(),
            calls: std::sync::Mutex::new(Vec::new()),
            fail_at: None,
        };
        let (sum, route) = lend(&b, &refs, Sum::default()).unwrap();
        assert_eq!(route, LendRoute::Copied);
        assert_eq!(*b.calls.lock().unwrap(), [3, 2, 2]);
        assert_eq!(sum.seen.len(), 3);
    }

    #[test]
    fn lend_at_names_the_tensor_a_failure_stopped_at() {
        let budget = Budget::new(1 << 12);
        let ts = three(&budget);
        let refs: Vec<&Tensor> = ts.iter().collect();
        // The second download fails, after the first window was folded.
        let b = Downloads {
            budget: budget.clone(),
            calls: std::sync::Mutex::new(Vec::new()),
            fail_at: Some(1),
        };
        match lend_at(&b, &refs, Sum::default()) {
            Err((1, OjasError::NonFinite { op })) => assert_eq!(op, "download under test"),
            other => panic!("expected tensor 1's download error, got {other:?}"),
        }
        // A fold error at tensor 2 names tensor 2; nothing read before it fails
        // is index 0.
        let fold = Sum {
            fail_at: Some(2),
            ..Sum::default()
        };
        assert!(matches!(
            lend_at(&InPlaceHost(budget.clone()), &refs, fold),
            Err((2, OjasError::NonFinite { .. }))
        ));
        let fold = Sum {
            fail_at: Some(0),
            ..Sum::default()
        };
        assert!(matches!(
            lend_at(&InPlaceHost(budget.clone()), &refs, fold),
            Err((0, OjasError::NonFinite { .. }))
        ));
        // Contract breaches name where the backend stopped.
        let err = lend_at(
            &Rogue(budget.clone(), Breach::SkipLast),
            &refs,
            Sum::default(),
        );
        assert!(
            matches!(err, Err((2, OjasError::Backend { .. }))),
            "{err:?}"
        );
    }

    /// Records the address of each window it is lent.
    #[derive(Debug, Default)]
    struct Addresses(Vec<usize>);

    impl HostFold for Addresses {
        fn fold(&mut self, _: usize, w: HostSlice<'_>) -> Result<(), OjasError> {
            self.0.push(match w {
                HostSlice::F32(v) => v.as_ptr() as usize,
                HostSlice::U32(v) => v.as_ptr() as usize,
                HostSlice::Bf16(v) | HostSlice::F16(v) => v.as_ptr() as usize,
                HostSlice::F64(v) => v.as_ptr() as usize,
                HostSlice::I8(v) => v.as_ptr() as usize,
                HostSlice::I16(v) => v.as_ptr() as usize,
                HostSlice::I32(v) => v.as_ptr() as usize,
                HostSlice::I64(v) => v.as_ptr() as usize,
                HostSlice::U8(v)
                | HostSlice::Bool(v)
                | HostSlice::Fp8E4M3(v)
                | HostSlice::Fp8E5M2(v) => v.as_ptr() as usize,
            });
            Ok(())
        }
    }

    #[test]
    fn an_in_place_lend_hands_out_the_tensors_own_memory() {
        let budget = Budget::new(1 << 12);
        let ts = three(&budget);
        let refs: Vec<&Tensor> = ts.iter().collect();
        let (seen, route) = lend(&InPlaceHost(budget), &refs, Addresses::default()).unwrap();
        assert_eq!(route, LendRoute::InPlace);
        let own = [
            ts[0].f32_slice().unwrap().as_ptr() as usize,
            ts[1].u32_slice().unwrap().as_ptr() as usize,
            ts[2].bf16_slice().unwrap().as_ptr() as usize,
        ];
        assert_eq!(seen.0, own, "a window was copied before it was lent");
    }

    #[test]
    fn an_f16_tensor_is_lent_as_f16_bits() {
        let budget = Budget::new(1 << 12);
        let scratch =
            crate::Scratch::<u16>::try_extend(2, &budget, |v| v.extend([0x3c00, 0x7e01])).unwrap();
        let t = Tensor::from_half_scratch(scratch, DType::F16, &[2]).unwrap();
        let (sum, _) = lend(&InPlaceHost(budget), &[&t], Sum::default()).unwrap();
        assert_eq!(sum.seen, [(0, DType::F16, 2)]);
        assert_eq!(sum.halves, [0x3c00, 0x7e01]);
    }

    #[test]
    fn a_fold_error_is_returned_unchanged_and_stops_the_lend() {
        let budget = Budget::new(1 << 12);
        let ts = three(&budget);
        let refs: Vec<&Tensor> = ts.iter().collect();
        for b in [
            &InPlaceHost(budget.clone()) as &dyn BackendCore,
            &Plain(budget.clone()),
        ] {
            let fold = Sum {
                fail_at: Some(1),
                ..Sum::default()
            };
            let err = lend(b, &refs, fold).unwrap_err();
            assert!(
                matches!(
                    err,
                    OjasError::NonFinite {
                        op: "fold under test"
                    }
                ),
                "{err:?}"
            );
        }
        assert_eq!(budget.host_lends(), (0, 0), "a failed lend was counted");
    }

    #[test]
    fn a_strided_view_is_refused_on_both_routes() {
        let budget = Budget::new(1 << 12);
        let t = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], &budget).unwrap();
        // Column 0: two elements eight bytes apart.
        let column = t.narrow(0, &[2], &[2]).unwrap();
        for b in [
            &InPlaceHost(budget.clone()) as &dyn BackendCore,
            &Plain(budget.clone()),
        ] {
            let err = lend(b, &[&column], Sum::default()).unwrap_err();
            assert!(
                matches!(&err, OjasError::Shape { op: "lend_host", detail } if detail.contains("strided")),
                "{err:?}"
            );
        }
    }

    #[test]
    fn an_empty_lend_calls_nothing_and_returns_the_fold() {
        let budget = Budget::new(1 << 12);
        let rogue = Rogue(budget.clone(), Breach::OtherFold);
        let fold = Sum {
            total: 7.0,
            ..Sum::default()
        };
        let (sum, route) = lend(&rogue, &[], fold).unwrap();
        assert_eq!((sum.total, route), (7.0, LendRoute::InPlace));
        assert_eq!(budget.host_lends(), (0, 0));
    }

    #[test]
    fn a_backend_that_breaks_the_contract_is_refused_and_not_counted() {
        let budget = Budget::new(1 << 12);
        let ts = three(&budget);
        let refs: Vec<&Tensor> = ts.iter().collect();
        for (breach, want) in [
            (Breach::SkipLast, "2 of 3 tensors folded"),
            (Breach::Reorder, "tensor 1 folded, 0 expected"),
            (Breach::Shorten, "tensor 0 lent as F32 x 2, it is F32 x 3"),
            (Breach::OtherFold, "it returned another fold"),
            (Breach::Twice, "tensor 0 folded, 1 expected"),
        ] {
            let err = lend(&Rogue(budget.clone(), breach), &refs, Sum::default()).unwrap_err();
            assert!(
                matches!(&err, OjasError::Backend { id: BackendId::Metal, detail }
                    if detail == &format!("lend_host broke its contract: {want}")),
                "{want}: {err:?}"
            );
        }
        assert_eq!(budget.host_lends(), (0, 0));
    }

    #[test]
    fn default_scan_f32_grads_matches_sequential_f64_fold_bit_for_bit() {
        let budget = Budget::new(1 << 16);
        let b = Plain(budget.clone());
        let a = Tensor::from_f32(&[1.5, -2.25, 0.125, -0.0], &[4], &budget).unwrap();
        let c = Tensor::from_f32(&[1e-20, 3.75, -4.5], &[3], &budget).unwrap();
        let refs = [&a, &c];

        // Reference sequential f64 fold across both tensors.
        let mut ref_running = 0.0f64;
        let mut ref_local = Vec::new();
        let mut ref_run = Vec::new();
        for vals in [
            &[1.5f32, -2.25, 0.125, -0.0][..],
            &[1e-20f32, 3.75, -4.5][..],
        ] {
            let mut local = 0.0f64;
            for &x in vals {
                let w = f64::from(x);
                local += w * w;
                ref_running += w * w;
            }
            ref_local.push(local);
            ref_run.push(ref_running);
        }

        let got = b.scan_f32_grads(&refs, true).unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].sq_norm.unwrap().to_bits(), ref_local[0].to_bits());
        assert_eq!(got[1].sq_norm.unwrap().to_bits(), ref_local[1].to_bits());
        assert_eq!(got[0].running_sq.unwrap().to_bits(), ref_run[0].to_bits());
        assert_eq!(got[1].running_sq.unwrap().to_bits(), ref_run[1].to_bits());
        assert_eq!(got[0].max_abs.to_bits(), 2.25f32.to_bits());
        assert_eq!(got[1].max_abs.to_bits(), 4.5f32.to_bits());
        assert!(!got[0].non_finite && !got[1].non_finite);

        // norm = false omits squared norms but keeps exact max_abs and finiteness.
        let no_norm = b.scan_f32_grads(&refs, false).unwrap();
        assert_eq!(no_norm[0].sq_norm, None);
        assert_eq!(no_norm[0].running_sq, None);
        assert_eq!(no_norm[0].max_abs.to_bits(), 2.25f32.to_bits());
        assert_eq!(no_norm[1].max_abs.to_bits(), 4.5f32.to_bits());

        // Non-finite detection (NaN and -inf).
        let bad_nan = Tensor::from_f32(&[1.0, f32::NAN], &[2], &budget).unwrap();
        let bad_inf = Tensor::from_f32(&[f32::NEG_INFINITY, 1.0], &[2], &budget).unwrap();
        let bad = b.scan_f32_grads(&[&bad_nan, &bad_inf], true).unwrap();
        assert!(bad[0].non_finite);
        assert!(bad[1].non_finite);

        // Empty slice returns empty without lending.
        let lends_before = budget.host_lends();
        assert!(b.scan_f32_grads(&[], true).unwrap().is_empty());
        assert_eq!(budget.host_lends(), lends_before);
    }

    #[test]
    fn default_scan_f32_grads_refuses_non_f32_and_strided_views() {
        let budget = Budget::new(1 << 16);
        let b = Plain(budget.clone());
        let u32_t = Tensor::from_u32(&[1, 2], &[2], &budget).unwrap();
        assert!(matches!(
            b.scan_f32_grads(&[&u32_t], true),
            Err(OjasError::Dtype {
                op: "Tensor::f32_slice",
                expected: DType::F32,
                got: DType::U32,
            })
        ));
        let mat = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], &budget).unwrap();
        let strided = mat.narrow(0, &[2], &[2]).unwrap();
        assert!(matches!(
            b.scan_f32_grads(&[&strided], true),
            Err(OjasError::Shape {
                op: "Tensor::f32_slice",
                ..
            })
        ));
    }
}
