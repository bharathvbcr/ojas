//! Writing a new tensor's values straight into the memory a backend keeps
//! it in, without a host tensor first.
//!
//! An upload copies a host tensor into a new device buffer, so the values
//! exist twice: decoded on the host, then copied. An upload *from a source*
//! hands the new tensor's storage, write-only, to a [`HostSource`] the caller
//! supplies, which writes every value once:
//!
//! - Where the backend can write its own memory from the host (the CPU's
//!   host tensors; Metal's shared buffers, on its device thread), the source
//!   writes into the tensor's own storage and the upload is
//!   [`SourceRoute::Direct`]. Nothing is staged or copied.
//! - Anywhere else the source writes a charged host scratch, which the
//!   backend's own `upload` then copies ([`upload_by_staging`],
//!   [`SourceRoute::Staged`]). That is the trait's default, so every backend
//!   takes a source, and the route a call took is returned, never hidden.
//!
//! Call [`upload_from`], not [`BackendCore::upload_from`] directly:
//! `upload_from` validates the request at the boundary (an `F32`, `Bf16` or
//! `F16` tensor of at least one element), checks that the backend kept the
//! contract (the source written exactly once, into a sink of the requested
//! dtype and length, and the tensor handed back of the requested shape and
//! dtype), and refuses a source that writes fewer or more values than the
//! tensor holds: a backend's buffers are recycled, not zeroed, so a short
//! write would leave stale bytes behind. A refused or failed upload keeps
//! nothing: the half-written storage is dropped with its charge.
//!
//! A source runs on whatever thread the backend writes on. On Metal that is
//! the device thread, under the same rules as a [`crate::HostFold`]: it must
//! not call a backend (the device refuses the re-entry), must not block on a
//! lock or channel a backend caller may hold, and should not reserve budget.
//! Every other op on that backend waits behind it. A source's own error is
//! returned unchanged; its panic is resumed on the caller's thread and does
//! not poison the backend. The design is in
//! the lend-host design plan (kept outside this repository), Phase 4.

use std::any::Any;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::backend::{BackendCore, BackendId};
use crate::budget::Scratch;
use crate::{DType, OjasError, Tensor};

const OP: &str = "upload_from";

/// Write-only storage for exactly `cap` values of `T`, filled in order.
///
/// It is an [`Extend`]: values past `cap` are not written, the sink
/// remembers that it overflowed, and it stops pulling from the iterator at
/// the first value past `cap`, so an unbounded iterator ends. [`Sink::is_full`]
/// is true only when exactly `cap` values were written. Nothing can be read
/// back from it.
///
/// Only this crate makes a sink ([`fill_f32`], [`fill_half`] and the
/// staging route build them), so a source handed one cannot put another in
/// its place: the count checked after the source returns is the count of
/// the storage it was given. A source that tries does not compile:
///
/// ```compile_fail
/// use ojas_core::{HostSink, HostSource, OjasError, Sink};
///
/// struct Swap;
/// impl HostSource for Swap {
///     fn write(&mut self, sink: &mut HostSink<'_>) -> Result<(), OjasError> {
///         // An empty sink reads as full; the backend's storage would stay
///         // unwritten. No sink can be made outside ojas-core.
///         let empty: &'static mut [f32] = Vec::new().leak();
///         *sink = HostSink::F32(Sink::over_slice(empty));
///         Ok(())
///     }
/// }
/// ```
pub struct Sink<'a, T> {
    to: Backing<'a, T>,
    cap: usize,
    written: usize,
    over: bool,
}

trait ChunkTarget<T> {
    fn slot_mut(&mut self, idx: usize) -> &mut [T];
    fn num_slots(&self) -> usize;
    fn flush(&mut self, slot_idx: usize, offset: usize, count: usize) -> Result<(), OjasError>;
}

struct SlotsFlush<'s, 'b, T, F> {
    slots: &'s mut [&'b mut [T]],
    flush: F,
}

impl<T, F> ChunkTarget<T> for SlotsFlush<'_, '_, T, F>
where
    F: FnMut(usize, &[T], usize) -> Result<(), OjasError>,
{
    fn slot_mut(&mut self, idx: usize) -> &mut [T] {
        self.slots[idx]
    }

    fn num_slots(&self) -> usize {
        self.slots.len()
    }

    fn flush(&mut self, slot_idx: usize, offset: usize, count: usize) -> Result<(), OjasError> {
        (self.flush)(slot_idx, &self.slots[slot_idx][..count], offset)
    }
}

enum Backing<'a, T> {
    /// Storage that already exists (a device mapping): written in place.
    Slice(&'a mut [T]),
    /// A vector reserved for `cap` values and pushed onto: written once,
    /// never zero-filled first.
    Vec(&'a mut Vec<T>),
    /// Bounded staging slots filled sequentially and flushed to a backend
    /// callback as each slot fills (and once at the end for any partial tail).
    Chunked {
        target: &'a mut dyn ChunkTarget<T>,
        active: usize,
        pos: usize,
        flushed: usize,
        err: Option<OjasError>,
    },
}

impl<'a, T> Sink<'a, T> {
    /// A sink over storage the backend already holds, of exactly the
    /// tensor's length.
    pub(crate) fn over_slice(slice: &'a mut [T]) -> Self {
        let cap = slice.len();
        Self {
            to: Backing::Slice(slice),
            cap,
            written: 0,
            over: false,
        }
    }

    /// A sink that pushes up to `cap` values onto `vec`.
    pub(crate) fn onto_vec(vec: &'a mut Vec<T>, cap: usize) -> Self {
        Self {
            to: Backing::Vec(vec),
            cap,
            written: 0,
            over: false,
        }
    }

    /// A sink that writes up to `cap` values into bounded staging slots and
    /// flushes each slot via `target`.
    fn over_chunks(cap: usize, target: &'a mut dyn ChunkTarget<T>) -> Self {
        Self {
            to: Backing::Chunked {
                target,
                active: 0,
                pos: 0,
                flushed: 0,
                err: None,
            },
            cap,
            written: 0,
            over: false,
        }
    }

    /// Values the sink holds: its tensor's element count.
    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Values written so far, not counting any past the capacity.
    pub fn written(&self) -> usize {
        self.written
    }

    /// Exactly [`Self::capacity`] values were written, and no more were
    /// offered.
    pub fn is_full(&self) -> bool {
        self.written == self.cap && !self.over
    }

    fn take_error(&mut self) -> Option<OjasError> {
        match &mut self.to {
            Backing::Chunked { err, .. } => err.take(),
            _ => None,
        }
    }

    fn finish_chunks(&mut self) -> Result<(), OjasError> {
        if let Backing::Chunked {
            target,
            active,
            pos,
            flushed,
            err,
        } = &mut self.to
        {
            if let Some(e) = err.take() {
                return Err(e);
            }
            if *pos > 0 {
                let count = *pos;
                let offset = *flushed;
                target.flush(*active, offset, count)?;
                *flushed += count;
                *pos = 0;
                *active = (*active + 1) % target.num_slots();
            }
        }
        Ok(())
    }

    /// Writes the values `iter` yields, in order, until the sink holds
    /// `cap`; then pulls one more and, if there is one, marks the sink
    /// overflowed. A sink already overflowed pulls nothing.
    ///
    /// The values are written as a run, not one bounds-checked store per
    /// value: into existing storage by a zip over the unwritten tail, onto a
    /// vector by one `Vec::extend` of at most the room left. The vector was
    /// reserved for `cap` values, so that extend never reallocates.
    fn write_run<I: Iterator<Item = T>>(&mut self, mut iter: I) {
        if self.over {
            return;
        }
        if matches!(&self.to, Backing::Chunked { err: Some(_), .. }) {
            return;
        }
        let room = self.cap - self.written;
        let took = match &mut self.to {
            Backing::Slice(s) => {
                let mut took = 0usize;
                for (slot, value) in s[self.written..].iter_mut().zip(iter.by_ref()) {
                    *slot = value;
                    took += 1;
                }
                took
            }
            Backing::Vec(v) => {
                let before = v.len();
                v.extend(iter.by_ref().take(room));
                v.len() - before
            }
            Backing::Chunked {
                target,
                active,
                pos,
                flushed,
                err,
            } => {
                let mut took = 0usize;
                for value in iter.by_ref().take(room) {
                    let slot_len = {
                        let slot = target.slot_mut(*active);
                        slot[*pos] = value;
                        *pos += 1;
                        slot.len()
                    };
                    took += 1;
                    if *pos == slot_len {
                        let count = *pos;
                        let offset = *flushed;
                        match target.flush(*active, offset, count) {
                            Ok(()) => {
                                *flushed += count;
                                *pos = 0;
                                *active = (*active + 1) % target.num_slots();
                            }
                            Err(e) => {
                                *err = Some(e);
                                self.written += took;
                                return;
                            }
                        }
                    }
                }
                took
            }
        };
        self.written += took;
        if self.written == self.cap && iter.next().is_some() {
            self.over = true;
        }
    }
}

impl<T: Copy> Sink<'_, T> {
    /// Writes a contiguous slice of values in bulk.
    ///
    /// Equivalent to `self.extend(values.iter().copied())` without per-element
    /// capacity checks or iterator overhead: values past [`Self::capacity`] are
    /// not written and mark the sink as overflowed.
    pub fn write_slice(&mut self, values: &[T]) {
        if self.over || values.is_empty() {
            return;
        }
        if matches!(&self.to, Backing::Chunked { err: Some(_), .. }) {
            return;
        }
        let avail = self.cap - self.written;
        let (take, overflowed) = if values.len() > avail {
            (&values[..avail], true)
        } else {
            (values, false)
        };
        if !take.is_empty() {
            match &mut self.to {
                Backing::Slice(s) => {
                    s[self.written..self.written + take.len()].copy_from_slice(take);
                    self.written += take.len();
                }
                Backing::Vec(v) => {
                    v.extend_from_slice(take);
                    self.written += take.len();
                }
                Backing::Chunked {
                    target,
                    active,
                    pos,
                    flushed,
                    err,
                } => {
                    let mut rem = take;
                    while !rem.is_empty() {
                        let (n, slot_len) = {
                            let slot = target.slot_mut(*active);
                            let space = slot.len() - *pos;
                            let n = rem.len().min(space);
                            slot[*pos..*pos + n].copy_from_slice(&rem[..n]);
                            *pos += n;
                            (n, slot.len())
                        };
                        self.written += n;
                        rem = &rem[n..];
                        if *pos == slot_len {
                            let count = *pos;
                            let offset = *flushed;
                            match target.flush(*active, offset, count) {
                                Ok(()) => {
                                    *flushed += count;
                                    *pos = 0;
                                    *active = (*active + 1) % target.num_slots();
                                }
                                Err(e) => {
                                    *err = Some(e);
                                    return;
                                }
                            }
                        }
                    }
                }
            }
        }
        if overflowed {
            self.over = true;
        }
    }
}

impl<T> Extend<T> for Sink<'_, T> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        self.write_run(iter.into_iter());
    }
}

impl<'a, 'b, T: Copy + 'b> Extend<&'b T> for Sink<'a, T> {
    fn extend<I: IntoIterator<Item = &'b T>>(&mut self, iter: I) {
        self.write_run(iter.into_iter().copied());
    }
}

impl<T> fmt::Debug for Sink<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Sink")
            .field("cap", &self.cap)
            .field("written", &self.written)
            .field("over", &self.over)
            .finish()
    }
}

/// A new tensor's storage, write-only, tagged with its dtype.
#[derive(Debug)]
pub enum HostSink<'a> {
    F32(Sink<'a, f32>),
    /// bf16 bits (`f32` bits `>> 16`).
    Bf16(Sink<'a, u16>),
    /// IEEE half bits.
    F16(Sink<'a, u16>),
}

impl HostSink<'_> {
    pub fn dtype(&self) -> DType {
        match self {
            HostSink::F32(_) => DType::F32,
            HostSink::Bf16(_) => DType::Bf16,
            HostSink::F16(_) => DType::F16,
        }
    }

    pub fn capacity(&self) -> usize {
        match self {
            HostSink::F32(s) => s.capacity(),
            HostSink::Bf16(s) | HostSink::F16(s) => s.capacity(),
        }
    }

    pub fn is_full(&self) -> bool {
        match self {
            HostSink::F32(s) => s.is_full(),
            HostSink::Bf16(s) | HostSink::F16(s) => s.is_full(),
        }
    }

    /// Writes a contiguous slice of `f32` values into an `F32` sink.
    pub fn write_f32(&mut self, values: &[f32]) -> Result<(), OjasError> {
        match self {
            HostSink::F32(s) => {
                s.write_slice(values);
                Ok(())
            }
            other => Err(OjasError::Dtype {
                op: OP,
                expected: DType::F32,
                got: other.dtype(),
            }),
        }
    }

    /// Writes a contiguous slice of 16-bit half values into a `Bf16` or `F16` sink.
    pub fn write_u16(&mut self, values: &[u16]) -> Result<(), OjasError> {
        match self {
            HostSink::Bf16(s) | HostSink::F16(s) => {
                s.write_slice(values);
                Ok(())
            }
            other => Err(OjasError::Dtype {
                op: OP,
                expected: DType::Bf16,
                got: other.dtype(),
            }),
        }
    }

    fn written(&self) -> usize {
        match self {
            HostSink::F32(s) => s.written(),
            HostSink::Bf16(s) | HostSink::F16(s) => s.written(),
        }
    }

    fn take_error(&mut self) -> Option<OjasError> {
        match self {
            HostSink::F32(s) => s.take_error(),
            HostSink::Bf16(s) | HostSink::F16(s) => s.take_error(),
        }
    }

    fn finish_chunks(&mut self) -> Result<(), OjasError> {
        match self {
            HostSink::F32(s) => s.finish_chunks(),
            HostSink::Bf16(s) | HostSink::F16(s) => s.finish_chunks(),
        }
    }
}

/// Host code that writes a new tensor's values: called once, with the
/// tensor's whole storage as a [`HostSink`] of its dtype and element count,
/// and expected to fill it exactly.
///
/// Owned and `'static` because a backend may run it on a thread of its own.
/// An error ends the upload and is returned unchanged; nothing is kept.
pub trait HostSource: Any + Send {
    fn write(&mut self, sink: &mut HostSink<'_>) -> Result<(), OjasError>;
}

/// How an upload from a source reached the backend's memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceRoute {
    /// The source wrote the tensor's own storage. Nothing was staged or
    /// copied.
    Direct,
    /// The source wrote a host scratch, and the backend's `upload` copied
    /// it into the tensor.
    Staged,
}

/// A finished upload from a source: the new tensor and the route.
pub struct Sourced {
    pub tensor: Tensor,
    pub route: SourceRoute,
}

impl fmt::Debug for Sourced {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Sourced")
            .field("shape", &self.tensor.shape())
            .field("dtype", &self.tensor.dtype())
            .field("route", &self.route)
            .finish()
    }
}

/// Element count of a source upload, validated as [`upload_from`]
/// documents: `F32`, `Bf16` or `F16`, and at least one element.
pub fn source_dims(shape: &[usize], dtype: DType) -> Result<usize, OjasError> {
    if !matches!(dtype, DType::F32 | DType::Bf16 | DType::F16) {
        return Err(OjasError::Dtype {
            op: OP,
            expected: DType::F32,
            got: dtype,
        });
    }
    let n = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| OjasError::OutOfRange {
            op: OP,
            detail: format!("{shape:?} has more than usize::MAX elements"),
        })?;
    n.checked_mul(dtype.size())
        .ok_or_else(|| OjasError::OutOfRange {
            op: OP,
            detail: format!("{shape:?} of {dtype:?} has more than usize::MAX bytes"),
        })?;
    if n == 0 {
        return Err(OjasError::Shape {
            op: OP,
            detail: format!("{shape:?} has no elements; a source writes at least one"),
        });
    }
    Ok(n)
}

/// A host tensor of `shape` and `dtype` written by `source` into a charged
/// scratch on `budget`: each value written once, never zero-filled first.
fn staged(
    shape: &[usize],
    dtype: DType,
    source: &mut dyn HostSource,
    budget: &crate::Budget,
) -> Result<Tensor, OjasError> {
    let n = source_dims(shape, dtype)?;
    // `Scratch::try_extend` takes an infallible writer, so the source's
    // error is kept here and returned in place of the short-length refusal
    // it causes.
    let mut failed = None;
    match dtype {
        DType::F32 => {
            let scratch = Scratch::<f32>::try_extend(n, budget, |v| {
                let mut sink = HostSink::F32(Sink::onto_vec(v, n));
                failed = fill(source, &mut sink).err();
            });
            failed.map_or_else(|| Tensor::from_scratch(scratch?, shape), Err)
        }
        DType::Bf16 | DType::F16 => {
            let scratch = Scratch::<u16>::try_extend(n, budget, |v| {
                let sink = Sink::onto_vec(v, n);
                let mut sink = match dtype {
                    DType::Bf16 => HostSink::Bf16(sink),
                    _ => HostSink::F16(sink),
                };
                failed = fill(source, &mut sink).err();
            });
            failed.map_or_else(|| Tensor::from_half_scratch(scratch?, dtype, shape), Err)
        }
        other => Err(OjasError::Dtype {
            op: OP,
            expected: DType::F32,
            got: other,
        }),
    }
}

/// `source` writes `out`, a backend's own storage of exactly the tensor's
/// length, as an `F32` sink, which must then be full: a short or long write
/// is [`OjasError::Shape`], and the caller must not keep `out` as the
/// tensor's values. The sink is made here, so the count is the source's
/// writes into `out` and nothing else.
pub fn fill_f32(source: &mut dyn HostSource, out: &mut [f32]) -> Result<(), OjasError> {
    fill(source, &mut HostSink::F32(Sink::over_slice(out)))
}

/// [`fill_f32`] for a 16-bit tensor: `out` holds `Bf16` or `F16` bits, as
/// `dtype` says. Any other `dtype` is [`OjasError::Dtype`] and the source is
/// not called.
pub fn fill_half(
    source: &mut dyn HostSource,
    dtype: DType,
    out: &mut [u16],
) -> Result<(), OjasError> {
    let sink = Sink::over_slice(out);
    let mut sink = match dtype {
        DType::Bf16 => HostSink::Bf16(sink),
        DType::F16 => HostSink::F16(sink),
        other => {
            return Err(OjasError::Dtype {
                op: OP,
                expected: DType::Bf16,
                got: other,
            })
        }
    };
    fill(source, &mut sink)
}

/// `source` writes `total` `f32` values into bounded staging `slots`, invoking
/// `flush(slot_idx, chunk, elem_offset)` whenever `slots[slot_idx]` fills and
/// once for any trailing partial chunk after `source` finishes.
///
/// The [`HostSource`] contract is unchanged: `source.write` sees a single
/// [`HostSink::F32`] of capacity `total`. A short or long write is
/// [`OjasError::Shape`]; any error from `flush` aborts further writes and is
/// returned. `slots` must be non-empty and every slot must have non-zero length.
pub fn fill_chunked_f32<F>(
    source: &mut dyn HostSource,
    total: usize,
    slots: &mut [&mut [f32]],
    flush: F,
) -> Result<(), OjasError>
where
    F: FnMut(usize, &[f32], usize) -> Result<(), OjasError>,
{
    if total == 0 || slots.is_empty() || slots.iter().any(|s| s.is_empty()) {
        return Err(OjasError::Shape {
            op: OP,
            detail: "chunked fill requires non-zero total and non-empty staging slots".to_string(),
        });
    }
    let mut target = SlotsFlush { slots, flush };
    let mut sink = HostSink::F32(Sink::over_chunks(total, &mut target));
    fill(source, &mut sink)
}

/// [`fill_chunked_f32`] for a 16-bit tensor (`DType::Bf16` or `DType::F16`).
/// Any other `dtype` is [`OjasError::Dtype`] and the source is not called.
pub fn fill_chunked_half<F>(
    source: &mut dyn HostSource,
    dtype: DType,
    total: usize,
    slots: &mut [&mut [u16]],
    flush: F,
) -> Result<(), OjasError>
where
    F: FnMut(usize, &[u16], usize) -> Result<(), OjasError>,
{
    if !matches!(dtype, DType::Bf16 | DType::F16) {
        return Err(OjasError::Dtype {
            op: OP,
            expected: DType::Bf16,
            got: dtype,
        });
    }
    if total == 0 || slots.is_empty() || slots.iter().any(|s| s.is_empty()) {
        return Err(OjasError::Shape {
            op: OP,
            detail: "chunked fill requires non-zero total and non-empty staging slots".to_string(),
        });
    }
    let mut target = SlotsFlush { slots, flush };
    let sink = Sink::over_chunks(total, &mut target);
    let mut sink = match dtype {
        DType::Bf16 => HostSink::Bf16(sink),
        _ => HostSink::F16(sink),
    };
    fill(source, &mut sink)
}

/// `source` writes `sink`, which must then be full: a short or long write is
/// [`OjasError::Shape`]. Every route fills through this.
pub(crate) fn fill(source: &mut dyn HostSource, sink: &mut HostSink<'_>) -> Result<(), OjasError> {
    let write_res = source.write(sink);
    if let Some(flush_err) = sink.take_error() {
        return Err(flush_err);
    }
    write_res?;
    if !sink.is_full() {
        return Err(OjasError::Shape {
            op: OP,
            detail: format!(
                "the source wrote {} of {} values{}",
                sink.written(),
                sink.capacity(),
                if sink.written() == sink.capacity() {
                    " and offered more"
                } else {
                    ""
                }
            ),
        });
    }
    sink.finish_chunks()
}

/// The staging route, and [`BackendCore::upload_from`]'s default: `source`
/// writes a host scratch charged to `b`'s budget, which `b`'s own
/// [`BackendCore::upload`] then copies, and the scratch is dropped.
/// [`SourceRoute::Staged`].
pub fn upload_by_staging<B: BackendCore + ?Sized>(
    b: &B,
    shape: &[usize],
    dtype: DType,
    mut source: Box<dyn HostSource>,
) -> Result<Sourced, OjasError> {
    let host = staged(shape, dtype, &mut *source, b.budget())?;
    let tensor = b.upload(&host)?;
    Ok(Sourced {
        tensor,
        route: SourceRoute::Staged,
    })
}

/// The route of a backend whose own memory is the host's (the CPU): the
/// source writes the new host tensor's storage, which is the tensor.
/// [`SourceRoute::Direct`].
pub fn upload_from_in_place<B: BackendCore + ?Sized>(
    b: &B,
    shape: &[usize],
    dtype: DType,
    mut source: Box<dyn HostSource>,
) -> Result<Sourced, OjasError> {
    let tensor = staged(shape, dtype, &mut *source, b.budget())?;
    Ok(Sourced {
        tensor,
        route: SourceRoute::Direct,
    })
}

/// Wraps the caller's source so [`upload_from`] can check that the backend
/// kept the contract: one write, into a sink of the requested dtype and
/// length, left full. `filled` is shared with the caller because the source
/// is not handed back.
struct Checked<S> {
    inner: S,
    dtype: DType,
    n: usize,
    calls: usize,
    filled: Arc<AtomicBool>,
    backend: BackendId,
}

fn broke(backend: BackendId, detail: String) -> OjasError {
    OjasError::Backend {
        id: backend,
        detail: format!("upload_from broke its contract: {detail}"),
    }
}

impl<S: HostSource> HostSource for Checked<S> {
    fn write(&mut self, sink: &mut HostSink<'_>) -> Result<(), OjasError> {
        self.calls += 1;
        if self.calls > 1 {
            return Err(broke(
                self.backend,
                format!("the source was called {} times", self.calls),
            ));
        }
        if sink.dtype() != self.dtype || sink.capacity() != self.n {
            return Err(broke(
                self.backend,
                format!(
                    "the source was handed {:?} x {}, the tensor is {:?} x {}",
                    sink.dtype(),
                    sink.capacity(),
                    self.dtype,
                    self.n
                ),
            ));
        }
        fill(&mut self.inner, sink)?;
        self.filled.store(true, Ordering::Release);
        Ok(())
    }
}

/// A new tensor of `shape` and `dtype` on `b`, its values written once by
/// `source` ([`BackendCore::upload_from`]), with the route the backend took.
///
/// The one entry point callers use. It refuses before the backend is called
/// unless `dtype` is `F32`, `Bf16` or `F16` and `shape` has at least one
/// element ([`source_dims`]); it refuses a source that leaves the tensor
/// short or offers more values than it holds ([`OjasError::Shape`]); and it
/// checks the backend's side of the contract (the source written exactly
/// once, into a sink of the requested dtype and length, and the tensor
/// handed back of the requested shape and dtype; a breach is
/// [`OjasError::Backend`]). Any failure keeps nothing.
pub fn upload_from<B: BackendCore + ?Sized, S: HostSource>(
    b: &B,
    shape: &[usize],
    dtype: DType,
    source: S,
) -> Result<(Tensor, SourceRoute), OjasError> {
    let n = source_dims(shape, dtype)?;
    let backend = b.id();
    let filled = Arc::new(AtomicBool::new(false));
    let checked = Checked {
        inner: source,
        dtype,
        n,
        calls: 0,
        filled: Arc::clone(&filled),
        backend,
    };
    let sourced = b.upload_from(shape, dtype, Box::new(checked))?;
    if !filled.load(Ordering::Acquire) {
        return Err(broke(
            backend,
            "it returned a tensor the source did not fill".to_string(),
        ));
    }
    if sourced.tensor.shape() != shape || sourced.tensor.dtype() != dtype {
        return Err(broke(
            backend,
            format!(
                "it returned {:?} {:?}, {shape:?} {dtype:?} was asked for",
                sourced.tensor.shape(),
                sourced.tensor.dtype()
            ),
        ));
    }
    Ok((sourced.tensor, sourced.route))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Budget;

    /// Writes `0, 1, 2, ...` as its dtype, `extra` values past (or `short`
    /// values before) the end.
    #[derive(Debug, Default)]
    struct Count {
        short: usize,
        extra: usize,
    }

    impl HostSource for Count {
        fn write(&mut self, sink: &mut HostSink<'_>) -> Result<(), OjasError> {
            let n = sink.capacity() + self.extra - self.short;
            match sink {
                HostSink::F32(s) => s.extend((0..n).map(|i| i as f32)),
                HostSink::Bf16(s) | HostSink::F16(s) => s.extend((0..n).map(|i| i as u16)),
            }
            Ok(())
        }
    }

    struct Fails;
    impl HostSource for Fails {
        fn write(&mut self, sink: &mut HostSink<'_>) -> Result<(), OjasError> {
            if let HostSink::F32(s) = sink {
                s.extend([1.0f32]);
            }
            Err(OjasError::Unsupported {
                op: "source under test",
                detail: "the file went away".to_string(),
            })
        }
    }

    /// The default backend: every method a default, `upload` included (a
    /// host tensor uploads as itself).
    struct Plain(Budget);
    impl BackendCore for Plain {
        fn id(&self) -> BackendId {
            BackendId::Cpu
        }
        fn budget(&self) -> &Budget {
            &self.0
        }
        fn upload(&self, t: &Tensor) -> Result<Tensor, OjasError> {
            Ok(t.clone())
        }
    }

    #[test]
    fn the_default_route_stages_once_and_hands_back_the_values() {
        let b = Plain(Budget::new(1 << 20));
        let (t, route) = upload_from(&b, &[2, 3], DType::F32, Count::default()).unwrap();
        assert_eq!(route, SourceRoute::Staged);
        assert_eq!(t.shape(), &[2, 3]);
        assert_eq!(t.to_f32_vec().unwrap(), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        for dtype in [DType::Bf16, DType::F16] {
            let (t, _) = upload_from(&b, &[4], dtype, Count::default()).unwrap();
            assert_eq!(t.dtype(), dtype);
            assert_eq!(t.host_slice().unwrap().len(), 4);
            match (dtype, t.host_slice().unwrap()) {
                (DType::Bf16, crate::HostSlice::Bf16(v))
                | (DType::F16, crate::HostSlice::F16(v)) => {
                    assert_eq!(v, &[0, 1, 2, 3])
                }
                other => panic!("{other:?}"),
            }
        }
    }

    #[test]
    fn the_in_place_route_writes_the_tensor_itself_under_one_charge() {
        let budget = Budget::new(1 << 20);
        let b = Plain(budget.clone());
        let s = upload_from_in_place(&b, &[3], DType::F32, Box::new(Count::default())).unwrap();
        assert_eq!(s.route, SourceRoute::Direct);
        assert_eq!(budget.live_bytes().unwrap(), 12);
        drop(s);
        assert_eq!(budget.live_bytes().unwrap(), 0);
    }

    #[test]
    fn a_short_or_long_write_is_refused_and_keeps_no_charge() {
        let budget = Budget::new(1 << 20);
        let b = Plain(budget.clone());
        for (short, extra, says) in [(1, 0, "wrote 3 of 4"), (0, 1, "offered more")] {
            let err = upload_from(&b, &[4], DType::F32, Count { short, extra }).unwrap_err();
            match err {
                OjasError::Shape { op, detail } => {
                    assert_eq!(op, OP);
                    assert!(detail.contains(says), "{detail}");
                }
                other => panic!("{other:?}"),
            }
            assert_eq!(budget.live_bytes().unwrap(), 0);
        }
    }

    /// Offers an endless iterator: the sink stops at the first value past
    /// its capacity, so the write ends and is refused.
    struct Endless;
    impl HostSource for Endless {
        fn write(&mut self, sink: &mut HostSink<'_>) -> Result<(), OjasError> {
            match sink {
                HostSink::F32(s) => s.extend(std::iter::repeat(1.0f32)),
                HostSink::Bf16(s) | HostSink::F16(s) => s.extend(std::iter::repeat(1u16)),
            }
            Ok(())
        }
    }

    #[test]
    fn an_endless_source_stops_at_the_first_extra_value_and_is_refused() {
        let budget = Budget::new(1 << 20);
        let b = Plain(budget.clone());
        for dtype in [DType::F32, DType::Bf16] {
            match upload_from(&b, &[3], dtype, Endless).unwrap_err() {
                OjasError::Shape { detail, .. } => {
                    assert!(detail.contains("offered more"), "{detail}")
                }
                other => panic!("{other:?}"),
            }
        }
        let mut out = [0.0f32; 3];
        assert!(fill_f32(&mut Endless, &mut out).is_err());
        assert_eq!(budget.live_bytes().unwrap(), 0);
    }

    /// Counts the values pulled from `0, 1, 2, ...`.
    fn counting(pulled: &std::cell::Cell<usize>) -> impl Iterator<Item = u16> + '_ {
        (0u16..).inspect(move |_| pulled.set(pulled.get() + 1))
    }

    /// A sink takes values in order up to its capacity, pulls exactly one
    /// value past it to learn the source offers more, and then pulls nothing,
    /// over a backend's storage and onto a reserved vector alike; values
    /// written across several extends land after one another.
    #[test]
    fn a_sink_writes_runs_in_order_and_pulls_one_value_past_its_capacity() {
        let pulled = std::cell::Cell::new(0usize);
        let mut out = [9u16; 5];
        let mut sink = Sink::over_slice(&mut out);
        sink.extend(counting(&pulled).take(2));
        sink.extend(&[7u16, 8]);
        assert!(!sink.is_full());
        sink.extend(counting(&pulled));
        assert_eq!(pulled.get(), 2 + 2, "one value written, one pulled past");
        assert!(!sink.is_full());
        sink.extend(counting(&pulled));
        assert_eq!(pulled.get(), 4, "an overflowed sink pulls nothing");
        assert_eq!(out, [0, 1, 7, 8, 0]);

        let pulled = std::cell::Cell::new(0usize);
        let mut v = Vec::with_capacity(4);
        let mut sink = Sink::onto_vec(&mut v, 4);
        sink.extend(counting(&pulled).take(3));
        sink.extend(counting(&pulled).take(1));
        assert!(sink.is_full());
        sink.extend(std::iter::empty::<u16>());
        assert!(
            sink.is_full(),
            "an empty extend of a full sink is not an overflow"
        );
        sink.extend(counting(&pulled));
        assert!(!sink.is_full());
        assert_eq!(pulled.get(), 3 + 1 + 1);
        assert_eq!(v, [0, 1, 2, 0]);
        assert_eq!(v.capacity(), 4, "the reserved vector never grew");
    }

    #[test]
    fn fill_half_refuses_a_wide_dtype_without_calling_the_source() {
        struct Never;
        impl HostSource for Never {
            fn write(&mut self, _: &mut HostSink<'_>) -> Result<(), OjasError> {
                panic!("the source ran for a refused dtype")
            }
        }
        let mut out = [0u16; 2];
        for dtype in [DType::F32, DType::U32] {
            assert!(matches!(
                fill_half(&mut Never, dtype, &mut out),
                Err(OjasError::Dtype { op: OP, .. })
            ));
        }
        let mut c = Count::default();
        fill_half(&mut c, DType::F16, &mut out).unwrap();
        assert_eq!(out, [0, 1]);
    }

    #[test]
    fn the_sources_own_error_wins_over_its_short_write() {
        let budget = Budget::new(1 << 20);
        let b = Plain(budget.clone());
        match upload_from(&b, &[4], DType::F32, Fails).unwrap_err() {
            OjasError::Unsupported { op, .. } => assert_eq!(op, "source under test"),
            other => panic!("{other:?}"),
        }
        assert_eq!(budget.live_bytes().unwrap(), 0);
    }

    #[test]
    fn the_boundary_refuses_ids_empty_and_overflowing_shapes_before_the_backend() {
        let b = Plain(Budget::new(1 << 20));
        assert!(matches!(
            upload_from(&b, &[4], DType::U32, Count::default()),
            Err(OjasError::Dtype {
                op: OP,
                got: DType::U32,
                ..
            })
        ));
        assert!(matches!(
            upload_from(&b, &[0, 4], DType::F32, Count::default()),
            Err(OjasError::Shape { op: OP, .. })
        ));
        assert!(matches!(
            upload_from(&b, &[usize::MAX, 2], DType::F32, Count::default()),
            Err(OjasError::OutOfRange { op: OP, .. })
        ));
        assert!(matches!(
            upload_from(&b, &[usize::MAX / 2], DType::F32, Count::default()),
            Err(OjasError::OutOfRange { op: OP, .. })
        ));
    }

    #[test]
    fn a_budget_that_refuses_the_scratch_never_calls_the_source() {
        let b = Plain(Budget::new(8));
        struct Never;
        impl HostSource for Never {
            fn write(&mut self, _: &mut HostSink<'_>) -> Result<(), OjasError> {
                panic!("the source ran past a refused charge")
            }
        }
        assert!(matches!(
            upload_from(&b, &[4], DType::F32, Never),
            Err(OjasError::CapacityExceeded { .. })
        ));
    }

    /// Backends that break the contract each way: never call the source,
    /// call it twice, hand it the wrong sink, return another shape.
    enum Breach {
        Skip,
        Twice,
        WrongSink,
        WrongShape,
    }
    struct Rogue(Budget, Breach);
    impl BackendCore for Rogue {
        fn id(&self) -> BackendId {
            BackendId::Cpu
        }
        fn budget(&self) -> &Budget {
            &self.0
        }
        fn upload_from(
            &self,
            shape: &[usize],
            dtype: DType,
            mut source: Box<dyn HostSource>,
        ) -> Result<Sourced, OjasError> {
            assert_eq!(dtype, DType::F32);
            let mut v = Vec::with_capacity(8);
            let mut out = shape.to_vec();
            match self.1 {
                Breach::Skip => {}
                Breach::Twice => {
                    let mut a = HostSink::F32(Sink::onto_vec(&mut v, 4));
                    source.write(&mut a)?;
                    let mut w = Vec::with_capacity(4);
                    let mut b = HostSink::F32(Sink::onto_vec(&mut w, 4));
                    source.write(&mut b)?;
                }
                Breach::WrongSink => {
                    let mut a = HostSink::F32(Sink::onto_vec(&mut v, 3));
                    source.write(&mut a)?;
                }
                Breach::WrongShape => {
                    let mut a = HostSink::F32(Sink::onto_vec(&mut v, 4));
                    source.write(&mut a)?;
                    out = vec![2, 2];
                }
            }
            Ok(Sourced {
                tensor: Tensor::from_f32(&[0.0; 4], &out, &self.0)?,
                route: SourceRoute::Direct,
            })
        }
    }

    #[test]
    fn a_backend_that_breaks_the_contract_is_refused() {
        for (breach, says) in [
            (Breach::Skip, "did not fill"),
            (Breach::Twice, "called 2 times"),
            (Breach::WrongSink, "handed F32 x 3"),
            (Breach::WrongShape, "returned [2, 2]"),
        ] {
            let budget = Budget::new(1 << 20);
            let b = Rogue(budget.clone(), breach);
            match upload_from(&b, &[4], DType::F32, Count::default()) {
                Err(OjasError::Backend { detail, .. }) => {
                    assert!(detail.contains(says), "{detail}")
                }
                other => panic!("{says}: {other:?}"),
            }
            assert_eq!(budget.live_bytes().unwrap(), 0, "{says}");
        }
    }

    struct BulkCount {
        chunk: usize,
        short: usize,
        extra: usize,
    }

    impl HostSource for BulkCount {
        fn write(&mut self, sink: &mut HostSink<'_>) -> Result<(), OjasError> {
            let total = sink.capacity() + self.extra - self.short;
            match sink {
                HostSink::F32(s) => {
                    let vals: Vec<f32> = (0..total).map(|i| i as f32).collect();
                    for piece in vals.chunks(self.chunk) {
                        s.write_slice(piece);
                    }
                }
                HostSink::Bf16(s) | HostSink::F16(s) => {
                    let vals: Vec<u16> = (0..total).map(|i| i as u16).collect();
                    for piece in vals.chunks(self.chunk) {
                        s.write_slice(piece);
                    }
                }
            }
            Ok(())
        }
    }

    #[test]
    fn write_slice_matches_extend_for_exact_short_and_overflow() {
        let mut out = [0.0f32; 7];
        fill_f32(
            &mut BulkCount {
                chunk: 3,
                short: 0,
                extra: 0,
            },
            &mut out,
        )
        .unwrap();
        assert_eq!(out, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        assert!(matches!(
            fill_f32(
                &mut BulkCount {
                    chunk: 3,
                    short: 1,
                    extra: 0,
                },
                &mut out,
            ),
            Err(OjasError::Shape { .. })
        ));
        assert!(matches!(
            fill_f32(
                &mut BulkCount {
                    chunk: 3,
                    short: 0,
                    extra: 2,
                },
                &mut out,
            ),
            Err(OjasError::Shape { .. })
        ));
    }

    #[test]
    fn fill_chunked_f32_and_half_rotate_slots_and_handle_errors() {
        let mut s0 = [0.0f32; 4];
        let mut s1 = [0.0f32; 4];
        let mut collected = vec![0.0f32; 10];
        let mut flush_log = Vec::new();
        {
            let mut slots: [&mut [f32]; 2] = [&mut s0, &mut s1];
            // Verify slot rotation, exact offsets/counts, and payload bytes.
            fill_chunked_f32(
                &mut BulkCount {
                    chunk: 3,
                    short: 0,
                    extra: 0,
                },
                10,
                &mut slots,
                |slot_idx, data, offset| {
                    flush_log.push((slot_idx, offset, data.len()));
                    collected[offset..offset + data.len()].copy_from_slice(data);
                    Ok(())
                },
            )
            .unwrap();
        }
        assert_eq!(flush_log, vec![(0, 0, 4), (1, 4, 4), (0, 8, 2)]);
        assert_eq!(collected, (0..10).map(|i| i as f32).collect::<Vec<_>>());

        // Half dtype rotation & exactness
        let mut h0 = [0u16; 3];
        let mut h1 = [0u16; 3];
        let mut hcollected = vec![0u16; 7];
        let mut hlog = Vec::new();
        {
            let mut slots: [&mut [u16]; 2] = [&mut h0, &mut h1];
            fill_chunked_half(
                &mut BulkCount {
                    chunk: 2,
                    short: 0,
                    extra: 0,
                },
                DType::Bf16,
                7,
                &mut slots,
                |slot_idx, data, offset| {
                    hlog.push((slot_idx, offset, data.len()));
                    hcollected[offset..offset + data.len()].copy_from_slice(data);
                    Ok(())
                },
            )
            .unwrap();
        }
        assert_eq!(hlog, vec![(0, 0, 3), (1, 3, 3), (0, 6, 1)]);
        assert_eq!(hcollected, vec![0, 1, 2, 3, 4, 5, 6]);

        // Flush error stops further writes and propagates
        let mut b0 = [0.0f32; 2];
        let mut calls = 0usize;
        let err = {
            let mut slots: [&mut [f32]; 1] = [&mut b0];
            fill_chunked_f32(
                &mut BulkCount {
                    chunk: 2,
                    short: 0,
                    extra: 0,
                },
                10,
                &mut slots,
                |_, _, _| {
                    calls += 1;
                    Err(OjasError::Unsupported {
                        op: "flush",
                        detail: "boom".to_string(),
                    })
                },
            )
            .unwrap_err()
        };
        assert_eq!(calls, 1);
        assert!(matches!(err, OjasError::Unsupported { op: "flush", .. }));

        // Short and overflow writes refused
        let mut b0 = [0.0f32; 4];
        {
            let mut slots: [&mut [f32]; 1] = [&mut b0];
            assert!(matches!(
                fill_chunked_f32(
                    &mut BulkCount {
                        chunk: 2,
                        short: 1,
                        extra: 0,
                    },
                    6,
                    &mut slots,
                    |_, _, _| Ok(()),
                ),
                Err(OjasError::Shape { .. })
            ));
            assert!(matches!(
                fill_chunked_f32(
                    &mut BulkCount {
                        chunk: 2,
                        short: 0,
                        extra: 1,
                    },
                    6,
                    &mut slots,
                    |_, _, _| Ok(()),
                ),
                Err(OjasError::Shape { .. })
            ));
        }

        // Invalid dtype refused before calling source
        let mut h0 = [0u16; 2];
        let mut slots: [&mut [u16]; 1] = [&mut h0];
        assert!(matches!(
            fill_chunked_half(&mut Fails, DType::F32, 2, &mut slots, |_, _, _| Ok(())),
            Err(OjasError::Dtype { .. })
        ));
    }
}
