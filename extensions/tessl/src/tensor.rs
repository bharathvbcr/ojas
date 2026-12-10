//! Thin GPU buffer + shape/dtype. No autodiff, no graph.
//!
//! Phase 4: optional byte offset for bank/slice views (no host round-trip),
//! and GPU blit copy for deep_copy (no host memcpy).
//!
//! Pooled buffers are `Arc`-owned, and the last drop schedules a cold recycle
//! plus `removeAllocation` only after the in-flight command buffer completes.
//! Releasing earlier hands memory back while the GPU may still be reading it
//! (see [`GpuRuntime`]).

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice, MTLResource, MTLStorageMode};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};
use std::thread::ThreadId;

use crate::runtime::{BufferKind, GpuRuntime};
use crate::shared_buf::BufferFence;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
    BF16,
    /// IEEE binary16. Two bytes like [`DType::BF16`], but the bits are spent
    /// differently: 10 mantissa against bf16's 7, and 5 exponent against 8. It
    /// carries more precision and far less range — anything above 65504
    /// becomes infinity rather than merely losing digits. It exists here for
    /// interoperability, since it is what most external tooling exchanges.
    F16,
}

impl DType {
    pub fn size_of(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::BF16 => 2,
            DType::F16 => 2,
        }
    }
}

/// Checked element count shared by public inspection and storage validation.
fn checked_numel(shape: &[usize]) -> Result<usize, String> {
    shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or_else(|| "tensor element count overflow".to_string())
}

/// Checked storage size shared by allocation, views, and kernel validation.
pub(crate) fn checked_nbytes(shape: &[usize], dtype: DType) -> Result<usize, String> {
    let n = checked_numel(shape)?;
    n.checked_mul(dtype.size_of())
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| "tensor byte size overflow".to_string())
}

/// A `shape` x `dtype` view at `byte_offset` must be element-aligned and fit
/// in `nbytes`.
fn check_view_bounds(nbytes: usize, shape: &[usize], dtype: DType, byte_offset: usize) -> Result<(), String> {
    let bytes = checked_nbytes(shape, dtype)?;
    if !byte_offset.is_multiple_of(dtype.size_of()) || byte_offset.checked_add(bytes).is_none_or(|end| end > nbytes) {
        return Err("tensor view is misaligned or out of bounds".into());
    }
    Ok(())
}

/// Shared Metal buffer with recycle / residency policy.
pub(crate) struct PooledBuffer {
    pub(crate) buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) nbytes: usize,
    pub(crate) kind: BufferKind,
    pub(crate) runtime: Weak<GpuRuntime>,
    /// `buffer.gpuAddress()`, read once at construction. An `MTLBuffer`'s GPU
    /// address is fixed for the object's lifetime, so every bind reads this
    /// instead of sending `gpuAddress` again.
    pub(crate) gpu_addr: u64,
    /// The pool's byte ledger when one was installed at allocation. It lets a
    /// buffer that outlives its runtime hand its live charge back, since no
    /// runtime is left to do it.
    pub(crate) ledger: Option<Arc<dyn crate::pool_ledger::PoolLedger>>,
    /// The host/GPU fence, present once a [`crate::shared_buf::SharedBuf`]
    /// has been made over this buffer and never removed. Every host map and
    /// every owned bind asks for it, so a buffer that backs a `SharedBuf` is
    /// fenced on every route, and a plain one pays this one load.
    pub(crate) fence: OnceLock<Arc<BufferFence>>,
}

impl PooledBuffer {
    /// The buffer's fence, if it has one.
    #[inline]
    pub(crate) fn fence(&self) -> Option<&Arc<BufferFence>> {
        self.fence.get()
    }
}

impl Drop for PooledBuffer {
    fn drop(&mut self) {
        let Some(rt) = self.runtime.upgrade() else {
            if let Some(ledger) = &self.ledger {
                ledger.release(crate::pool_ledger::LedgerClass::Live, self.buffer.length() as u64);
            }
            return;
        };
        // Keep the MTLBuffer alive until after CB completion via the runtime's
        // pending queues. Cold/Bump storage is reusable and enters the
        // freelist; Hot storage is not reusable, but still must be removed from
        // residency once its final logical owner disappears.
        let buffer = self.buffer.clone();
        match self.kind {
            BufferKind::Hot => rt.schedule_hot_retirement(buffer),
            BufferKind::External => rt.schedule_external_release(buffer),
            BufferKind::Cold | BufferKind::Bump => rt.schedule_cold_recycle(buffer, self.nbytes),
        }
    }
}

/// Where a [`PooledBuffer`] released off the runtime's thread waits for that
/// thread.
///
/// A `GpuRuntime` is `!Send`, and `PooledBuffer::drop` upgrades its `Weak`
/// handle and schedules the recycle on it. Run on a worker thread, that would
/// touch the runtime off its thread, and if the upgraded `Arc` were the last
/// one, run `GpuRuntime::drop` there. So the one holder that can be dropped
/// off-thread ([`RetireToken`], inside a `SharedBuf`) parks its
/// `Arc<PooledBuffer>` here instead, and the runtime drops it on its own
/// thread at its next drain. The queue is closed when the runtime goes; after
/// that a release runs `PooledBuffer::drop` in place, which finds no runtime
/// and only hands the ledger charge back.
pub(crate) struct RetireQueue {
    /// The thread that made the runtime, which is the only one it runs on.
    owner: ThreadId,
    /// `None` once the runtime is gone.
    parked: Mutex<Option<Vec<Arc<PooledBuffer>>>>,
}

// SAFETY: the queue only stores `Arc<PooledBuffer>` and hands them back. A
// `PooledBuffer` is `!Send` because it holds a `Retained<MTLBuffer>`, a
// `Weak<GpuRuntime>` and an `Arc<dyn PoolLedger>`; none of those is touched
// here. Moving the `Arc` is an atomic count operation, and the buffer is only
// ever dropped on the owner thread (`drain`) or, once the queue is closed and
// the runtime gone, by `PooledBuffer::drop`'s no-runtime branch, which sends
// the `MTLBuffer` its release (atomic) and calls the `Send + Sync` ledger.
unsafe impl Send for RetireQueue {}
// SAFETY: as `Send`; every access to `parked` is behind the mutex.
unsafe impl Sync for RetireQueue {}

impl RetireQueue {
    /// A queue owned by the calling thread. The runtime makes one at construction.
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            owner: std::thread::current().id(),
            parked: Mutex::new(Some(Vec::new())),
        })
    }

    /// Release `buf` from wherever the caller is: in place on the owner thread
    /// or once the queue is closed, parked otherwise.
    fn retire(&self, buf: Arc<PooledBuffer>) {
        if std::thread::current().id() != self.owner {
            let mut parked = self.parked.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(items) = parked.as_mut() {
                items.push(buf);
                return;
            }
        }
        drop(buf);
    }

    /// Whether this is the runtime's own thread. `GpuBuffer` is `!Send`, so a
    /// handle made anywhere else could be dropped there.
    pub(crate) fn on_owner_thread(&self) -> bool {
        std::thread::current().id() == self.owner
    }

    /// Drop what other threads parked, on the owner thread (the caller). Each
    /// drop schedules its recycle exactly as an owner-thread release does.
    pub(crate) fn drain(&self) {
        let items = {
            let mut parked = self.parked.lock().unwrap_or_else(PoisonError::into_inner);
            parked.as_mut().map(std::mem::take).unwrap_or_default()
        };
        drop(items);
    }

    /// How many releases are parked.
    pub(crate) fn parked_len(&self) -> usize {
        self.parked
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .map_or(0, Vec::len)
    }

    /// Close the queue and drop what is parked. Run when the runtime is dropped.
    pub(crate) fn close(&self) {
        let items = self.parked.lock().unwrap_or_else(PoisonError::into_inner).take();
        drop(items);
    }
}

/// Closes a runtime's [`RetireQueue`] when the runtime's fields drop, after
/// its `Drop` body has waited for the GPU.
pub(crate) struct RetireGuard(pub(crate) Arc<RetireQueue>);

impl Drop for RetireGuard {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// The `Send` handle a `SharedBuf` keeps on its pooled buffer. Dropping it on
/// any thread but the runtime's parks the buffer for that thread instead of
/// running `PooledBuffer::drop` here.
pub(crate) struct RetireToken {
    buf: Option<Arc<PooledBuffer>>,
    queue: Arc<RetireQueue>,
}

// SAFETY: the `Arc<PooledBuffer>` inside is never dropped off the owner thread
// while the runtime lives: `Drop` hands it to the queue (see `RetireQueue`).
// Cloning it out is refused off the owner thread (`gpu_buffer`).
unsafe impl Send for RetireToken {}
// SAFETY: `&RetireToken` offers only `gpu_buffer`, which is owner-thread-only,
// and `fence`, which reads a `OnceLock` of `Send + Sync` state.
unsafe impl Sync for RetireToken {}

impl RetireToken {
    pub(crate) fn new(buf: &Arc<PooledBuffer>, queue: Arc<RetireQueue>) -> Self {
        Self {
            buf: Some(Arc::clone(buf)),
            queue,
        }
    }

    /// A `GpuBuffer` over the pooled buffer, or `None` off the runtime's thread.
    pub(crate) fn gpu_buffer(&self) -> Option<GpuBuffer> {
        if !self.queue.on_owner_thread() {
            return None;
        }
        self.buf.as_ref().map(|b| GpuBuffer { inner: Arc::clone(b) })
    }
}

impl Drop for RetireToken {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.queue.retire(buf);
        }
    }
}

/// Owning handle to a shared-memory Metal buffer plus logical shape.
#[derive(Clone)]
pub struct GpuBuffer {
    pub(crate) inner: Arc<PooledBuffer>,
}

impl std::fmt::Debug for GpuBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuBuffer")
            .field("nbytes", &self.nbytes())
            .finish_non_exhaustive()
    }
}

/// Exclusive mapped host view. GPU encoding/submission on this runtime is
/// rejected until the mapping drops. Mapping first waits for prior GPU work.
/// Use a short scope; an escaped `&mut` slice cannot outlive this guard.
pub struct HostMapping<'a, T> {
    buffer: &'a GpuBuffer,
    _runtime: Arc<GpuRuntime>,
    // Field order is drop order: the buffer's own lease goes before the
    // runtime-wide one, the reverse of the order `map_host` took them.
    _lease: Option<crate::shared_buf::FenceWriteLease>,
    _access: crate::runtime::RuntimeAccess,
    _element: std::marker::PhantomData<T>,
}

impl<T> std::ops::Deref for HostMapping<'_, T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: only private map_host constructs this, checking type alignment
        // and length. The runtime lease excludes other host/GPU accesses.
        unsafe {
            std::slice::from_raw_parts(
                self.buffer.metal().contents().as_ptr().cast::<T>(),
                self.buffer.nbytes() / std::mem::size_of::<T>(),
            )
        }
    }
}
impl<T: Copy> HostMapping<'_, T> {
    /// Copy elements `range` of the mapping into an owned `Vec`, and count
    /// the bytes in the runtime's [`GpuRuntime::take_host_copy_bytes`]. Every
    /// copy-out a library path makes goes through here, so the counter tells
    /// a read done in place from one that copied. A range past the mapping
    /// is `Err`.
    pub fn copy_out(&self, range: std::ops::Range<usize>) -> Result<Vec<T>, String> {
        let all: &[T] = self;
        let part = all.get(range.clone()).ok_or_else(|| {
            format!(
                "HostMapping::copy_out: range {range:?} of a mapping of {} elements",
                all.len()
            )
        })?;
        self._runtime.note_host_copy(std::mem::size_of_val(part));
        Ok(part.to_vec())
    }
}

impl<T> std::ops::DerefMut for HostMapping<'_, T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as `Deref`, plus exclusivity. `&mut self` on a guard that
        // only `map_host` constructs means no other `HostMapping` to this
        // buffer is alive, and the runtime lease the guard holds rejects GPU
        // encoding until it drops — so nothing else, host or device, can be
        // reading these bytes while this `&mut [T]` exists.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.buffer.metal().contents().as_ptr().cast::<T>(),
                self.buffer.nbytes() / std::mem::size_of::<T>(),
            )
        }
    }
}

impl GpuBuffer {
    /// Whether this allocation was created by `runtime`.
    ///
    /// Raw-buffer kernel entry points do not carry a [`Tensor`]'s runtime
    /// metadata, so they use this identity check before opening an encoder.
    pub(crate) fn belongs_to(&self, runtime: &GpuRuntime) -> bool {
        self.belongs_to_addr(runtime as *const GpuRuntime as usize)
    }

    /// [`Self::belongs_to`] for a holder that remembers the runtime's address
    /// instead of borrowing it (it is only compared, never dereferenced).
    pub(crate) fn belongs_to_addr(&self, runtime_addr: usize) -> bool {
        std::sync::Weak::strong_count(&self.inner.runtime) > 0
            && std::sync::Weak::as_ptr(&self.inner.runtime) as usize == runtime_addr
    }

    /// Refuse a buffer that backs a [`crate::shared_buf::SharedBuf`], for a
    /// route that freezes the buffer's address (or its `MTLBuffer`) somewhere
    /// no bind can stamp the fence again: a DecodeIcb tape, an ICB command, a
    /// plan holding an address, an `MTLTensor` bound by resource id. Such a
    /// route would replay a GPU use past the host leases. `route` names it in
    /// the error.
    ///
    /// The fence is installed when the `SharedBuf` is made, over a buffer
    /// allocated for it, before any other handle to the buffer exists. So a
    /// buffer cannot become fenced after a route has accepted it, provided
    /// the route retains the `GpuBuffer` it accepted: a route that kept only
    /// the address would let the buffer be dropped and its `MTLBuffer`
    /// recycled into a new, fenced allocation. Every route that calls this
    /// retains its buffers (the tape's `DecodeIcbBind::Buf`, `GpuTensor`'s
    /// storage, `SqNormPlan`'s pinned handles, `IcbCopySmoke`'s `src`/`dst`).
    pub(crate) fn refuse_fenced(&self, route: &str) -> Result<(), String> {
        if self.inner.fence().is_some() {
            return Err(format!(
                "{route}: the buffer backs a SharedBuf (it carries a host fence) and this route \
                 freezes its address where no bind can stamp that fence; bind it with \
                 bind_gpu_buf on every encode instead"
            ));
        }
        Ok(())
    }

    /// Whether two handles name the same Metal allocation.
    ///
    /// `GpuBuffer` has no subrange metadata, so sharing the allocation means
    /// their complete logical regions overlap. Identity is the `MTLBuffer`
    /// object, not the wrapper: two [`Tensor::from_mtl_buffer`] wraps of one
    /// buffer are two wrappers over the same memory.
    pub(crate) fn aliases(&self, other: &GpuBuffer) -> bool {
        std::ptr::eq(self.metal(), other.metal())
    }

    /// [`Self::map_host`] for the test/bench `contents_*` conveniences, which
    /// panic on a busy or poisoned runtime.
    fn contents_expect<T>(&self) -> HostMapping<'_, T> {
        self.map_host::<T>().expect("exclusive host mapping failed")
    }

    /// Overwrite the whole buffer, viewed as `T`, with `data`. `label` names
    /// the public writer in the length-mismatch error.
    fn write_exact<T: Copy>(&self, label: &str, data: &[T]) -> Result<(), String> {
        let mut dst = self.map_host::<T>()?;
        if dst.len() != data.len() {
            return Err(format!(
                "{label}: {} elements for a buffer of {}",
                data.len(),
                dst.len()
            ));
        }
        dst.copy_from_slice(data);
        Ok(())
    }

    fn map_host<T>(&self) -> Result<HostMapping<'_, T>, String> {
        // Checked before `contents()` is called at all: for private or
        // memoryless storage Metal returns nil from a method the bindings
        // declare as `NonNull`. Only a wrapped foreign buffer can be one.
        let mode = self.metal().storageMode();
        if mode != MTLStorageMode::Shared && mode != MTLStorageMode::Managed {
            return Err(format!(
                "host mapping refused: the buffer's storage is GPU-private ({mode:?}); \
                 copy it into a shared buffer on the GPU first"
            ));
        }
        if !self.nbytes().is_multiple_of(std::mem::size_of::<T>())
            || !(self.metal().contents().as_ptr() as usize).is_multiple_of(std::mem::align_of::<T>())
        {
            return Err("host mapping size/alignment mismatch".into());
        }
        let runtime = self
            .inner
            .runtime
            .upgrade()
            .ok_or_else(|| "host mapping runtime has been dropped".to_string())?;
        // Lock order: the runtime-wide lease first (it also commits, so every
        // stamp is submitted and the wait below cannot report `NotSubmitted`),
        // the buffer's write lease second. Neither blocks. See `crate::shared_buf`.
        let access = runtime.host_access()?;
        let lease = self
            .inner
            .fence()
            .map(|fence| fence.write_lease().map_err(|e| e.to_string()))
            .transpose()?;
        Ok(HostMapping {
            buffer: self,
            _runtime: runtime,
            _lease: lease,
            _access: access,
            _element: std::marker::PhantomData,
        })
    }

    pub fn nbytes(&self) -> usize {
        self.inner.nbytes
    }

    pub fn metal(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.inner.buffer
    }

    /// The buffer's base GPU address, cached at construction.
    #[inline]
    pub(crate) fn gpu_address(&self) -> u64 {
        self.inner.gpu_addr
    }

    /// Which residency pool this buffer came from.
    ///
    /// Callers choose a [`BufferKind`] at allocation time; this reads it back,
    /// which matters when a buffer is handed around and the recycling
    /// behaviour on drop (Cold recycles, Hot stays resident, Bump does not)
    /// affects what the holder may do with it.
    pub fn kind(&self) -> BufferKind {
        self.inner.kind
    }

    /// Host pointer into unified memory (StorageModeShared).
    pub fn try_contents_f32(&self) -> Result<HostMapping<'_, f32>, String> {
        self.map_host::<f32>()
    }

    /// Test/bench convenience: panics on a busy or poisoned runtime. Library
    /// code uses [`Self::try_contents_f32`].
    pub fn contents_f32(&self) -> HostMapping<'_, f32> {
        self.contents_expect::<f32>()
    }

    pub fn try_contents_u16(&self) -> Result<HostMapping<'_, u16>, String> {
        self.map_host::<u16>()
    }

    /// Test/bench convenience: panics on a busy or poisoned runtime. Library
    /// code uses [`Self::try_contents_u16`].
    pub fn contents_u16(&self) -> HostMapping<'_, u16> {
        self.contents_expect::<u16>()
    }

    /// Test/bench convenience: panics on a busy or poisoned runtime and on a
    /// length mismatch. Library code uses [`Self::try_write_f32`].
    pub fn write_f32(&self, data: &[f32]) {
        self.try_write_f32(data).expect("write_f32");
    }

    /// [`Self::write_f32`] without panicking: a poisoned or busy runtime, and a
    /// length that is not the buffer's logical `f32` count, are `Err`.
    pub fn try_write_f32(&self, data: &[f32]) -> Result<(), String> {
        self.write_exact("write_f32", data)
    }

    /// Write into the leading `data.len()` floats (buffer may be oversized scratch).
    ///
    /// Test/bench convenience: panics on a busy or poisoned runtime and on
    /// oversized `data`. Library code uses [`Self::try_write_f32_prefix`].
    pub fn write_f32_prefix(&self, data: &[f32]) {
        self.try_write_f32_prefix(data).expect("write_f32_prefix");
    }

    /// [`Self::write_f32_prefix`] without panicking.
    pub fn try_write_f32_prefix(&self, data: &[f32]) -> Result<(), String> {
        let mut dst = self.try_contents_f32()?;
        if data.len() > dst.len() {
            return Err(format!("write_f32_prefix: data {} > buf {}", data.len(), dst.len()));
        }
        dst[..data.len()].copy_from_slice(data);
        Ok(())
    }

    /// Test/bench convenience: panics on a busy or poisoned runtime. Library
    /// code uses [`Self::try_read_f32`].
    pub fn read_f32(&self) -> Vec<f32> {
        self.try_read_f32().expect("exclusive host mapping failed")
    }

    /// [`Self::read_f32`] without panicking: a poisoned or busy runtime is
    /// `Err`.
    pub fn try_read_f32(&self) -> Result<Vec<f32>, String> {
        let m = self.try_contents_f32()?;
        m.copy_out(0..m.len())
    }

    /// Write raw 16-bit elements. Named for bf16 because that was the only
    /// two-byte dtype when it was added; [`GpuBuffer::write_f16_bits`] is the
    /// same call under the name an f16 caller expects.
    ///
    /// Test/bench convenience: panics on a busy or poisoned runtime and on a
    /// length mismatch. Library code uses [`Self::try_write_bf16_bits`].
    pub fn write_bf16_bits(&self, data: &[u16]) {
        self.try_write_bf16_bits(data).expect("write_bf16_bits");
    }

    /// [`Self::write_bf16_bits`] without panicking.
    pub fn try_write_bf16_bits(&self, data: &[u16]) -> Result<(), String> {
        self.write_exact("write_bf16_bits", data)
    }

    /// Write raw IEEE binary16 elements.
    ///
    /// Identical to [`GpuBuffer::write_bf16_bits`] — both move `u16` — but the
    /// name is the point. f16 and bf16 have different bit layouts, so a call
    /// site reading `write_bf16_bits(&f32_slice_to_f16(..))` states two
    /// different formats in one line and invites exactly the mix-up that
    /// produces plausible, wrong numbers.
    pub fn write_f16_bits(&self, data: &[u16]) {
        self.try_write_bf16_bits(data).expect("write_f16_bits");
    }

    pub fn try_contents_u8(&self) -> Result<HostMapping<'_, u8>, String> {
        self.map_host::<u8>()
    }

    /// Test/bench convenience: panics on a busy or poisoned runtime. Library
    /// code uses [`Self::try_contents_u8`].
    pub fn contents_u8(&self) -> HostMapping<'_, u8> {
        self.contents_expect::<u8>()
    }

    /// Test/bench convenience: panics on a busy or poisoned runtime and on
    /// oversized `data`. Library code uses [`Self::try_write_bytes`].
    pub fn write_bytes(&self, data: &[u8]) {
        self.try_write_bytes(data).expect("write_bytes");
    }

    /// [`Self::write_bytes`] without panicking.
    pub fn try_write_bytes(&self, data: &[u8]) -> Result<(), String> {
        let mut dst = self.try_contents_u8()?;
        if data.len() > dst.len() {
            return Err(format!(
                "write_bytes: {} bytes for a buffer of {}",
                data.len(),
                dst.len()
            ));
        }
        dst[..data.len()].copy_from_slice(data);
        Ok(())
    }

    pub fn try_contents_u32(&self) -> Result<HostMapping<'_, u32>, String> {
        self.map_host::<u32>()
    }

    /// Test/bench convenience: panics on a busy or poisoned runtime. Library
    /// code uses [`Self::try_contents_u32`].
    pub fn contents_u32(&self) -> HostMapping<'_, u32> {
        self.contents_expect::<u32>()
    }

    /// Test/bench convenience: panics on a busy or poisoned runtime and on a
    /// length mismatch. Library code uses [`Self::try_write_u32`].
    pub fn write_u32(&self, data: &[u32]) {
        self.try_write_u32(data).expect("write_u32");
    }

    /// [`Self::write_u32`] without panicking.
    ///
    /// A poisoned or busy runtime, and a length that is not the buffer's
    /// logical `u32` count, are `Err`. [`Self::write_u32`] still panics on
    /// those same failures.
    pub fn try_write_u32(&self, data: &[u32]) -> Result<(), String> {
        self.write_exact("write_u32", data)
    }

    /// Test/bench convenience: panics on a busy or poisoned runtime. Library
    /// code uses [`Self::try_read_u32`].
    pub fn read_u32(&self) -> Vec<u32> {
        self.try_read_u32().expect("read_u32")
    }

    /// [`Self::read_u32`] without panicking: a poisoned or busy runtime is
    /// `Err`.
    pub fn try_read_u32(&self) -> Result<Vec<u32>, String> {
        let m = self.try_contents_u32()?;
        m.copy_out(0..m.len())
    }

    pub fn zero(&self) {
        self.try_zero().expect("exclusive host zero failed");
    }

    /// [`Self::zero`] without panicking: a poisoned or busy runtime is `Err`.
    pub fn try_zero(&self) -> Result<(), String> {
        self.map_host::<u8>()?.fill(0);
        Ok(())
    }

    /// # Safety
    /// Storage must be fresh or retired after GPU completion, with no live views.
    pub(crate) unsafe fn zero_unsubmitted(&self) {
        // SAFETY: discharged by this function's own contract, which the caller
        // accepted by calling an `unsafe fn` — the storage is fresh or retired
        // after GPU completion with no live views, so nothing else is reading
        // these bytes. The write is exactly `nbytes()` from the buffer's own
        // base, so it cannot overrun.
        unsafe { self.zero_range_unsubmitted(0, self.nbytes()) };
    }

    /// Zero `nbytes` at byte `off`.
    ///
    /// # Safety
    /// As [`Self::zero_unsubmitted`], and `off + nbytes` must lie in this buffer.
    pub(crate) unsafe fn zero_range_unsubmitted(&self, off: usize, nbytes: usize) {
        debug_assert!(off.checked_add(nbytes).is_some_and(|end| end <= self.nbytes()));
        // SAFETY: the caller bounds the window and guarantees no command is
        // using these bytes. The write stays inside that window.
        unsafe {
            std::ptr::write_bytes(self.metal().contents().as_ptr().cast::<u8>().add(off), 0, nbytes);
        }
    }

    /// Copy `data` to the start of the buffer on the host.
    ///
    /// # Safety
    /// As [`Self::zero_unsubmitted`]; `data` must fit in the buffer.
    pub(crate) unsafe fn write_u32_unsubmitted(&self, data: &[u32]) {
        debug_assert!(std::mem::size_of_val(data) <= self.nbytes());
        // SAFETY: no command uses the storage (the caller's contract) and
        // `data` fits it.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                self.metal().contents().as_ptr().cast::<u32>(),
                data.len(),
            )
        };
    }

    /// [`Self::zero_unsubmitted`] with `byte` in every byte.
    ///
    /// # Safety
    /// As [`Self::zero_unsubmitted`].
    pub(crate) unsafe fn fill_unsubmitted(&self, byte: u8) {
        // SAFETY: as in `zero_unsubmitted`, whose contract this shares.
        unsafe { std::ptr::write_bytes(self.metal().contents().as_ptr().cast::<u8>(), byte, self.nbytes()) };
    }
}

/// Logical tensor: shape + dtype over a GpuBuffer (row-major, contiguous view).
///
/// `Debug` is implemented by hand rather than derived: `GpuRuntime` is not
/// `Debug` and printing it would be noise anyway. Without it,
/// `Result<Tensor, String>::unwrap_err()` does not compile, so every caller
/// testing a rejection from `bump_alloc_f32`, `alloc_tensor_*`, `deep_copy` or
/// `cast_*` had to write `.map(|_| ()).unwrap_err()`.
#[derive(Clone)]
pub struct Tensor {
    pub buffer: GpuBuffer,
    /// Logical shape. Not publicly mutable: construct via [`Self::from_buffer`]
    /// / allocators / [`Self::try_view`]. Read with [`Self::shape`].
    pub(crate) shape: Vec<usize>,
    pub dtype: DType,
    /// Byte offset into `buffer` for bank / slice views. Read with
    /// [`Self::byte_offset`].
    pub(crate) byte_offset: usize,
    pub(crate) runtime: Arc<GpuRuntime>,
}

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tensor")
            .field("shape", &self.shape)
            .field("dtype", &self.dtype)
            .field("byte_offset", &self.byte_offset)
            .field("buffer", &self.buffer)
            .finish()
    }
}

impl Tensor {
    /// Read this view's logical elements from unified memory.
    ///
    /// Honours `byte_offset`: a bump sub-allocation sees only its own window,
    /// not the whole slab its `buffer` names. Fails for a non-f32 view, a
    /// view that does not fit its buffer, or a runtime that is busy or
    /// poisoned.
    pub fn read_f32(&self) -> Result<Vec<f32>, String> {
        let (start, len) = self.f32_window()?;
        let mapping = self.buffer.try_contents_f32()?;
        Ok(mapping[start..start + len].to_vec())
    }

    /// Write this view's logical elements; `data` must be exactly `numel`
    /// long. Honours `byte_offset` the way [`Self::read_f32`] does.
    pub fn write_f32(&self, data: &[f32]) -> Result<(), String> {
        let (start, len) = self.f32_window()?;
        if data.len() != len {
            return Err(format!("write_f32: {} elements for a view of {len}", data.len()));
        }
        let mut mapping = self.buffer.try_contents_f32()?;
        mapping[start..start + len].copy_from_slice(data);
        Ok(())
    }

    /// `(first element, element count)` of this view inside its buffer.
    fn f32_window(&self) -> Result<(usize, usize), String> {
        if self.dtype != DType::F32 {
            return Err(format!("tensor is {:?}, not f32", self.dtype));
        }
        self.validate()?;
        Ok((self.byte_offset / DType::F32.size_of(), self.try_numel()?))
    }

    /// Fallible logical element count for caller-controlled tensor metadata.
    ///
    /// `shape` remains public for compatibility and can therefore be mutated
    /// after construction. Result-returning boundaries should use this method
    /// (or the crate's internal `validate` boundary) rather than allow an overflowing product to
    /// wrap in release builds.
    pub fn try_numel(&self) -> Result<usize, String> {
        checked_numel(&self.shape)
    }

    /// Logical element count.
    ///
    /// This retains the original return type for source compatibility. Invalid
    /// public metadata now fails explicitly instead of wrapping silently; code
    /// that accepts untrusted or mutated shapes should call [`Self::try_numel`].
    pub fn numel(&self) -> usize {
        self.try_numel().expect("Tensor::numel: tensor element count overflow")
    }

    /// Fallible logical byte count, including dtype width and Rust allocation
    /// limits.
    pub fn try_nbytes_logical(&self) -> Result<usize, String> {
        checked_nbytes(&self.shape, self.dtype)
    }

    /// Logical byte count with the original infallible API shape.
    ///
    /// Prefer [`Self::try_nbytes_logical`] when metadata is caller-controlled.
    pub fn nbytes_logical(&self) -> usize {
        self.try_nbytes_logical()
            .expect("Tensor::nbytes_logical: tensor byte size overflow")
    }

    pub fn runtime(&self) -> &Arc<GpuRuntime> {
        &self.runtime
    }

    /// Logical shape of this view.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Byte offset into [`Self::buffer`] for this view.
    pub fn byte_offset(&self) -> usize {
        self.byte_offset
    }

    /// Build a tensor over an existing buffer at `byte_offset`.
    ///
    /// The `runtime` field is private, so this is the only way to construct a
    /// `Tensor` from outside the crate. That is deliberate: the struct-literal
    /// form it replaces performed no checks at all, so a caller could describe a
    /// region larger than its buffer, or pair a buffer with a runtime that did
    /// not allocate it. This runs the same `validate()` every dispatch relies on
    /// before handing one back.
    pub fn from_buffer(
        runtime: &Arc<GpuRuntime>,
        buffer: GpuBuffer,
        shape: &[usize],
        dtype: DType,
        byte_offset: usize,
    ) -> Result<Tensor, String> {
        let t = Tensor {
            buffer,
            shape: shape.to_vec(),
            dtype,
            byte_offset,
            runtime: Arc::clone(runtime),
        };
        t.validate()?;
        Ok(t)
    }

    /// Wrap a caller-owned `MTLBuffer` as a tessl [`Tensor`] without copying.
    ///
    /// Rejects buffers whose `device().registryID()` does not match
    /// `runtime.device`. The buffer is registered for residency and tagged
    /// [`BufferKind::External`] so drop removes residency without freelisting
    /// a foreign allocation.
    ///
    /// # Cross-crate SharedEvent handoff
    ///
    /// Tessl and sparsl use different Metal queues (Metal 4 vs Metal 3). Do not
    /// merge queues. When both crates touch the same `MTLBuffer`, hand it off
    /// explicitly in each direction. [`GpuRuntime::shared_event`] is the
    /// handoff event: tessl signals it after its own work, and it is **not**
    /// the event tessl frees memory on, so signaling it moves no lifetime
    /// decision.
    ///
    /// tessl to foreign:
    /// 1. After tessl commits, read `(runtime.shared_event(), runtime.last_signaled_value())`.
    /// 2. Before sparsl reads that buffer, call sparsl's `wait_shared_event`
    ///    with that pair. Reaching a value at or below `last_signaled_value()`
    ///    means tessl's work through that commit has completed.
    ///
    /// foreign to tessl: tessl never waits on a value it did not submit, and
    /// does not wait on the handoff event at all.
    /// 1. Finish sparsl's work on the buffer, and wait for it on the host (for
    ///    example `waitUntilSignaledValue` on sparsl's own event) before tessl
    ///    encodes against the buffer.
    /// 2. Likewise wait before the last tessl owner of the wrapped buffer lets
    ///    go of it.
    ///
    /// Do not call `setSignaledValue` on the handoff event to announce sparsl
    /// completion or "the next commit": it cannot make tessl wait, and a value
    /// above `last_signaled_value()` makes a tessl-to-foreign waiter wake
    /// before tessl's work is done ([`GpuRuntime::handoff_foreign_signal`]
    /// reports it).
    ///
    /// The wrap retains the buffer, and a GPU-private one is accepted as a
    /// GPU operand (its host mappings are refused).
    ///
    /// # Safety
    ///
    /// tessl orders everything it does to a buffer through its own queue and
    /// its host-access lease, and neither can see work anywhere else. So while
    /// the returned tensor, or any clone or view of it, can still be read or
    /// written by tessl (dispatches encoded before the runtime's next
    /// `synchronize`, and host mappings), nothing outside this runtime may
    /// write the bytes it covers, and nothing outside may read bytes tessl may
    /// be writing: not another command queue (torch's MPS stream, sparsl's
    /// queue), not another runtime, not the CPU through another pointer. Hand
    /// off across queues explicitly: finish the other queue's work before
    /// tessl encodes, and `synchronize` tessl (or wait on
    /// [`GpuRuntime::shared_event`]) before the other side touches the buffer
    /// again. A host mapping during a foreign write is a data race on the
    /// mapped slice.
    ///
    /// Never wrap the `MTLBuffer` of a [`crate::shared_buf::SharedAlloc`] or
    /// [`crate::shared_buf::SharedBuf`] (reachable through
    /// [`GpuBuffer::metal`]): the wrapper is a new, unfenced owner of the same
    /// bytes, so binding or mapping it ignores the host leases that the
    /// `SharedBuf` hands out. That is "the CPU through another pointer" in the
    /// paragraph above.
    ///
    /// ```compile_fail,E0133
    /// # use objc2::rc::Retained;
    /// # use objc2::runtime::ProtocolObject;
    /// # use objc2_metal::MTLBuffer;
    /// fn wrap(rt: &std::sync::Arc<tessl::GpuRuntime>, b: Retained<ProtocolObject<dyn MTLBuffer>>) {
    ///     let _ = tessl::Tensor::from_mtl_buffer(rt, b, &[4], tessl::DType::F32, 0);
    /// }
    /// ```
    pub unsafe fn from_mtl_buffer(
        runtime: &Arc<GpuRuntime>,
        buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
        shape: &[usize],
        dtype: DType,
        byte_offset: usize,
    ) -> Result<Tensor, String> {
        if buffer.device().registryID() != runtime.device.registryID() {
            return Err("MTLBuffer device registryID does not match GpuRuntime device".into());
        }
        let nbytes = buffer.length();
        // Checked before any bookkeeping: a rejected wrap must leave no trace.
        // It used to register residency first and build the wrapper, whose
        // drop then scheduled a residency *removal* of that MTLBuffer, which
        // took residency away from a live, successful wrap of the same buffer
        // at the next drain.
        check_view_bounds(nbytes, shape, dtype, byte_offset)?;
        let weak = runtime.weak_self();
        runtime.retain_external(&buffer);
        let gpu_addr = buffer.gpuAddress();
        #[allow(clippy::arc_with_non_send_sync)]
        let gpu_buf = GpuBuffer {
            inner: Arc::new(PooledBuffer {
                buffer,
                nbytes,
                kind: BufferKind::External,
                runtime: weak,
                gpu_addr,
                ledger: None,
                fence: OnceLock::new(),
            }),
        };
        Self::from_buffer(runtime, gpu_buf, shape, dtype, byte_offset)
    }

    /// View into the same buffer at an element offset (same dtype).
    ///
    /// Panics on overflow or out-of-bounds — the historical contract. Prefer
    /// [`Self::try_view`] at fallible boundaries.
    pub fn view(&self, shape: &[usize], elem_offset: usize) -> Tensor {
        self.try_view(shape, elem_offset)
            .expect("Tensor::view: invalid source, size overflow, or out of bounds")
    }

    /// Fallible view into the same buffer at an element offset (same dtype).
    pub fn try_view(&self, shape: &[usize], elem_offset: usize) -> Result<Tensor, String> {
        self.validate()?;
        let nbytes = checked_nbytes(shape, self.dtype)?;
        let off = elem_offset
            .checked_mul(self.dtype.size_of())
            .and_then(|off| self.byte_offset.checked_add(off))
            .ok_or_else(|| "view offset overflow".to_string())?;
        let end = off
            .checked_add(nbytes)
            .ok_or_else(|| "view size overflow".to_string())?;
        if end > self.buffer.nbytes() {
            return Err("view out of bounds".into());
        }
        Ok(Tensor {
            buffer: self.buffer.clone(),
            shape: shape.to_vec(),
            dtype: self.dtype,
            byte_offset: off,
            runtime: Arc::clone(&self.runtime),
        })
    }

    /// Validate public metadata before passing a view to a GPU kernel.
    pub(crate) fn validate(&self) -> Result<(), String> {
        check_view_bounds(self.buffer.nbytes(), &self.shape, self.dtype, self.byte_offset)?;
        // Pointer comparison rather than `Weak::ptr_eq(&Arc::downgrade(..))`:
        // this runs for every operand of every kernel, and the downgrade is an
        // atomic increment plus a decrement on drop for an identical answer.
        if !std::ptr::eq(Weak::as_ptr(&self.buffer.inner.runtime), Arc::as_ptr(&self.runtime)) {
            return Err("tensor buffer belongs to a different runtime".into());
        }
        Ok(())
    }

    pub(crate) fn overlaps(&self, other: &Tensor) -> bool {
        self.buffer.aliases(&other.buffer)
            && self.byte_offset < other.byte_offset + other.nbytes_logical()
            && other.byte_offset < self.byte_offset + self.nbytes_logical()
    }

    /// Allocate a new buffer and GPU-copy contents (encoded into the active batch).
    pub fn deep_copy(&self) -> Result<Tensor, String> {
        self.validate()?;
        let t = match self.dtype {
            DType::F32 => self.runtime.alloc_tensor_f32(&self.shape)?,
            DType::BF16 => self.runtime.alloc_tensor_bf16(&self.shape)?,
            DType::F16 => self.runtime.alloc_tensor_f16(&self.shape)?,
        };
        gpu_copy(self, &t)?;
        Ok(t)
    }
}

/// Device blit: `dst = src` (same numel/dtype). Encodes into the active batch.
pub fn gpu_copy(src: &Tensor, dst: &Tensor) -> Result<(), String> {
    src.validate()?;
    dst.validate()?;
    if src.numel() != dst.numel() || src.dtype != dst.dtype || !Arc::ptr_eq(src.runtime(), dst.runtime()) {
        return Err("copy requires equal element counts/dtypes and the same runtime".into());
    }
    if src.numel() > u32::MAX as usize {
        return Err("copy exceeds 32-bit kernel indexing".into());
    }
    if src.buffer.aliases(&dst.buffer) && src.byte_offset == dst.byte_offset {
        return Ok(());
    }
    if src.overlaps(dst) {
        return Err("copy source and destination overlap".into());
    }
    let rt = src.runtime();
    let n = src.numel();
    let kernel = match src.dtype {
        DType::F32 => "copy_f32",
        DType::BF16 => "copy_bf16",
        DType::F16 => "copy_f16",
    };
    let p = rt.pipeline(kernel)?;
    crate::dispatch::dispatch_1d(rt, &p, n, |bnd| {
        crate::dispatch::set_tensor(bnd, src, 0);
        crate::dispatch::set_tensor(bnd, dst, 1);
        crate::dispatch::set_u32(bnd, n as u32, 2);
    })
}

/// Host f32 → bf16 bit pattern (round-to-nearest-even truncate).
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    // Preserve NaNs even when all payload bits would be truncated. Quiet them
    // before rounding; negative payloads can otherwise overflow the u32 sum.
    if bits & 0x7fff_ffff > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let round = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16;
    round as u16
}

/// Host f32 → bf16 bits exactly as the GPU's `bfloat(float)` cast stores them
/// (the `qwen35_window_copy_f32_bf16` kernel, measured on the Mac GPU): a NaN
/// of any sign or payload becomes the positive quiet NaN `0x7fc0`; an f32
/// subnormal input flushes to a zero of its own sign before any rounding (so
/// `0x007f_ffff` is `0`, not the smallest normal); everything else rounds to
/// nearest even, overflowing to ±infinity. Differs from [`f32_to_bf16_bits`],
/// which keeps NaN sign and payload and rounds subnormals; use this wherever a
/// host write must store the bits a GPU write of the same value stores.
pub fn f32_to_bf16_bits_gpu(x: f32) -> u16 {
    let bits = x.to_bits();
    match bits & 0x7fff_ffff {
        m if m > 0x7f80_0000 => 0x7fc0,
        m if m < 0x0080_0000 => (bits >> 16) as u16 & 0x8000,
        _ => f32_to_bf16_bits(x),
    }
}

pub fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

pub fn f32_slice_to_bf16(data: &[f32]) -> Vec<u16> {
    data.iter().copied().map(f32_to_bf16_bits).collect()
}

/// f32 -> IEEE binary16 bits, round-to-nearest-even, saturating to infinity.
///
/// Unlike [`f32_to_bf16_bits`] this cannot be a shift: bf16 shares f32's
/// exponent field, so truncating the low 16 bits is already a bf16. Half has 5
/// exponent bits, so the exponent must be re-biased and the value can overflow
/// to infinity — 65504 is the largest finite half, and f32 reaches 3.4e38.
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let mag = bits & 0x7fff_ffff;

    // Inf and NaN. A NaN whose payload lives entirely in the discarded low
    // bits must stay a NaN, so the quiet bit is set rather than the payload
    // copied — the same concern `f32_to_bf16_bits` documents.
    if mag >= 0x7f80_0000 {
        return sign | if mag > 0x7f80_0000 { 0x7e00 } else { 0x7c00 };
    }

    let unbiased = ((mag >> 23) as i32) - 127;

    // Above half's range. 65504 is the largest finite half and f32 reaches
    // 3.4e38, so this is a saturation, not a truncation — the difference from
    // bf16, which shares f32's exponent field and never gets here.
    if unbiased > 15 {
        return sign | 0x7c00;
    }

    if unbiased < -14 {
        // Subnormal half: the value is `m * 2^-24` for integer `m`. Scaling by
        // 2^24 in f64 is exact for any f32 this small, so the rounding is a
        // single round-ties-even with no bit surgery to get wrong. `m` reaching
        // 1024 encodes as 0x0400, the smallest normal, which is the correct
        // carry out of the subnormal range.
        let m = (f64::from(f32::from_bits(mag)) * 16_777_216.0).round_ties_even() as u32;
        return sign | (m as u16);
    }

    // Normal half. Round the 23-bit mantissa to 10, ties to even; a carry out
    // of the mantissa lands in the exponent, and a carry out of the exponent
    // lands on 0x7c00 (infinity), both of which are the right answers.
    let e = ((unbiased + 15) as u32) << 10;
    let m = (mag & 0x007f_ffff) >> 13;
    let rem = mag & 0x1fff;
    let round_up = u32::from(rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1));
    sign | ((e | m) + round_up) as u16
}

/// IEEE binary16 bits -> f32. Exact: every half is representable in f32.
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal half: value is `mant * 2^-24`, which f32 represents as a
        // normal. Renormalise by the position of the leading set bit — write
        // `mant = 1.f * 2^msb`, so the exponent is `msb - 24` and the stored
        // fraction is what remains after shifting that leading one out.
        let msb = 31 - mant.leading_zeros();
        let e = (msb as i32 - 24 + 127) as u32;
        let frac = (mant << (23 - msb)) & 0x007f_ffff;
        return f32::from_bits(sign | (e << 23) | frac);
    }
    if exp == 0x1f {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
}

/// Convert a slice to IEEE binary16 bits.
pub fn f32_slice_to_f16(data: &[f32]) -> Vec<u16> {
    data.iter().copied().map(f32_to_f16_bits).collect()
}

#[cfg(test)]
mod contract_tests {
    use super::*;

    #[test]
    fn bf16_preserves_special_values_and_ties() {
        for bits in [0x7f800001, 0x7fffffff, 0xff800001, 0xffffffff] {
            assert!(
                bf16_bits_to_f32(f32_to_bf16_bits(f32::from_bits(bits))).is_nan(),
                "NaN payload {bits:x} became finite or infinity"
            );
        }
        for bits in [0, 0x80000000, 0x7f800000, 0xff800000] {
            assert_eq!(f32_to_bf16_bits(f32::from_bits(bits)), (bits >> 16) as u16);
        }
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3f808000)), 0x3f80);
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3f818000)), 0x3f82);
        for b in 0..=u16::MAX {
            let x = bf16_bits_to_f32(b);
            if !x.is_nan() {
                assert_eq!(f32_to_bf16_bits(x), b);
            }
        }
    }

    #[test]
    fn gpu_matching_bf16_cast_canonicalises_nan_and_flushes_subnormals() {
        for bits in [0x7f80_0001u32, 0xffff_ffff, 0x7fc0_0001, 0xff80_0001] {
            assert_eq!(f32_to_bf16_bits_gpu(f32::from_bits(bits)), 0x7fc0, "{bits:x}");
        }
        for (bits, want) in [
            (0x0000_0001u32, 0x0000u16),
            (0x007f_ffff, 0x0000),
            (0x8000_0001, 0x8000),
            (0x807f_ffff, 0x8000),
            (0x0000_0000, 0x0000),
            (0x8000_0000, 0x8000),
            (0x0080_0000, 0x0080),
            (0x3f80_8000, 0x3f80),
            (0x3f81_8000, 0x3f82),
            (0x7f7f_8000, 0x7f80),
            (0xff7f_ffff, 0xff80),
            (0x7f80_0000, 0x7f80),
            (0xff80_0000, 0xff80),
        ] {
            assert_eq!(f32_to_bf16_bits_gpu(f32::from_bits(bits)), want, "{bits:x}");
        }
    }

    #[test]
    fn allocation_rejects_overflow() {
        let rt = GpuRuntime::new().unwrap();
        assert!(rt.alloc_tensor_f32(&[usize::MAX, usize::MAX]).is_err());
        assert!(rt.alloc_tensor_bf16(&[usize::MAX, usize::MAX]).is_err());
        assert!(rt.alloc_tensor_f32_hot(&[usize::MAX / 4 + 2]).is_err());
        assert!(rt.alloc_temp_f32(&[usize::MAX, usize::MAX]).is_err());
    }

    #[test]
    fn public_numel_exposes_a_fallible_overflow_boundary() {
        let rt = GpuRuntime::new().unwrap();
        let mut tensor = rt.alloc_tensor_f32(&[1]).unwrap();
        tensor.shape = vec![usize::MAX, 2];

        assert_eq!(tensor.try_numel().unwrap_err(), "tensor element count overflow");

        tensor.shape = vec![usize::MAX];
        assert_eq!(tensor.try_numel().unwrap(), usize::MAX);
        assert_eq!(tensor.try_nbytes_logical().unwrap_err(), "tensor byte size overflow");
    }

    #[test]
    #[should_panic(expected = "Tensor::numel: tensor element count overflow")]
    fn public_numel_compatibility_wrapper_fails_loudly_on_overflow() {
        let rt = GpuRuntime::new().unwrap();
        let mut tensor = rt.alloc_tensor_f32(&[1]).unwrap();
        tensor.shape = vec![usize::MAX, 2];
        let _ = tensor.numel();
    }

    #[test]
    #[should_panic(expected = "view")]
    fn view_rejects_offset_overflow() {
        let rt = GpuRuntime::new().unwrap();
        let t = rt.alloc_tensor_f32(&[4]).unwrap();
        let _ = t.view(&[1], usize::MAX / 4 + 1);
    }

    #[test]
    fn try_view_returns_err_instead_of_panicking() {
        let rt = GpuRuntime::new().unwrap();
        let t = rt.alloc_tensor_f32(&[4]).unwrap();
        let err = t
            .try_view(&[1], usize::MAX / 4 + 1)
            .expect_err("overflowing view must Err");
        assert!(err.contains("overflow") || err.contains("bounds"), "{err}");
        let ok = t.try_view(&[2], 1).expect("in-bounds view");
        assert_eq!(ok.shape, vec![2]);
        assert_eq!(ok.byte_offset, 4);
    }
}
#[cfg(test)]
mod audit_tests {
    use super::*;

    /// The whole-buffer writers share one length check; each keeps its own
    /// name in the error, and a right-sized write round-trips through the
    /// matching `contents_*` view.
    #[test]
    fn exact_writers_check_length_and_round_trip() {
        let rt = GpuRuntime::new().unwrap();
        let b = rt.alloc_buffer(16).unwrap();
        assert_eq!(
            b.try_write_f32(&[1.0]).unwrap_err(),
            "write_f32: 1 elements for a buffer of 4"
        );
        assert_eq!(
            b.try_write_bf16_bits(&[1, 2, 3]).unwrap_err(),
            "write_bf16_bits: 3 elements for a buffer of 8"
        );
        assert_eq!(
            b.try_write_u32(&[]).unwrap_err(),
            "write_u32: 0 elements for a buffer of 4"
        );
        b.try_write_u32(&[1, 2, 3, 4]).unwrap();
        assert_eq!(b.contents_u32().to_vec(), vec![1, 2, 3, 4]);
        b.try_write_bf16_bits(&[9; 8]).unwrap();
        assert_eq!(b.contents_u16().to_vec(), vec![9; 8]);
        b.try_write_f32(&[0.5; 4]).unwrap();
        assert_eq!(b.contents_f32().to_vec(), vec![0.5; 4]);
        assert_eq!(b.contents_u8().len(), 16);
    }

    /// A rejected wrap must not take residency away from a live wrap of the
    /// same MTLBuffer. It used to register residency, build the wrapper, then
    /// fail validation; the wrapper's drop scheduled a residency removal that
    /// the next drain applied to the buffer the successful wrap still used.
    #[test]
    fn a_rejected_wrap_leaves_a_live_wrap_resident() {
        use objc2_metal::{MTLDevice, MTLResidencySet, MTLResourceOptions};
        let rt = GpuRuntime::new().unwrap();
        let raw = rt
            .device
            .newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared)
            .unwrap();
        // SAFETY: a fresh buffer only this test and this runtime touch.
        let err = unsafe { Tensor::from_mtl_buffer(&rt, raw.clone(), &[8], DType::F32, 0) }.unwrap_err();
        assert!(err.contains("out of bounds"), "{err}");
        let live = unsafe { Tensor::from_mtl_buffer(&rt, raw.clone(), &[4], DType::F32, 0) }.unwrap();
        // Drains retired allocations (a waited commit).
        rt.synchronize().unwrap();
        let alloc = ProtocolObject::<dyn objc2_metal::MTLAllocation>::from_ref(&*raw);
        assert!(
            rt.metal4.residency.containsAllocation(alloc),
            "the live wrap's buffer was removed from the residency set"
        );
        drop(live);
    }

    /// Residency is per `MTLBuffer`, wraps are per call: a binding wraps the
    /// same torch storage again on every step. Dropping one wrap must not
    /// evict the buffer from under another that is still live, and dropping
    /// the last one must evict it.
    #[test]
    fn residency_outlives_every_wrap_but_the_last() {
        use objc2_metal::{MTLDevice, MTLResidencySet, MTLResourceOptions};
        let rt = GpuRuntime::new().unwrap();
        let raw = rt
            .device
            .newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let alloc = ProtocolObject::<dyn objc2_metal::MTLAllocation>::from_ref(&*raw);
        // SAFETY: a fresh buffer only this test and this runtime touch.
        let first = unsafe { Tensor::from_mtl_buffer(&rt, raw.clone(), &[4], DType::F32, 0) }.unwrap();
        let second = unsafe { Tensor::from_mtl_buffer(&rt, raw.clone(), &[2], DType::F32, 8) }.unwrap();
        drop(first);
        rt.synchronize().unwrap();
        assert!(
            rt.metal4.residency.containsAllocation(alloc),
            "dropping one wrap evicted the buffer from under a live one"
        );
        drop(second);
        rt.synchronize().unwrap();
        assert!(
            !rt.metal4.residency.containsAllocation(alloc),
            "the last wrap dropped but the buffer stayed resident"
        );
    }

    #[test]
    fn stress_mapping_reentry_and_queued_copies() {
        let rt = GpuRuntime::new().unwrap();
        rt.set_async_encode(true).unwrap();
        let a = rt.alloc_tensor_f32(&[257]).unwrap();
        let b = rt.alloc_tensor_f32(&[257]).unwrap();
        let values: Vec<f32> = (0..257).map(|i| i as f32 / 16.0).collect();
        a.buffer.write_f32(&values);
        for _ in 0..128 {
            gpu_copy(&a, &b).unwrap();
            gpu_copy(&b, &a).unwrap();
        }
        // Mapping itself must complete all queued work, without explicit sync.
        assert_eq!(b.buffer.read_f32(), values);
        let alias = b.buffer.clone();
        {
            let mut map = b.buffer.try_contents_f32().unwrap();
            assert!(alias.try_contents_u8().is_err());
            assert!(rt.commit(false).is_err());
            assert!(rt.synchronize().is_err());
            map[0] = 42.0;
        }
        assert_eq!(alias.contents_f32()[0], 42.0);
        rt.with_binder(|_| {
            assert!(rt.with_binder(|_| Ok(())).is_err());
            Ok(())
        })
        .unwrap();
        rt.synchronize().unwrap();
    }

    #[test]
    fn stress_retained_bump_views_and_pool_pressure() {
        let rt = GpuRuntime::new().unwrap();
        rt.ensure_bump(256).unwrap();
        let mut retained = Vec::new();
        for i in 0..128 {
            let view = rt.bump_alloc_f32(&[64]).unwrap();
            view.buffer.write_f32(&[i as f32; 64]);
            retained.push(view);
            rt.bump_reset().unwrap();
            let pressure = rt.alloc_tensor_f32(&[64]).unwrap();
            pressure.buffer.write_f32(&[-999.0; 64]);
            drop(pressure);
        }
        assert!(rt.ensure_bump(usize::MAX).is_err());
        for (i, view) in retained.iter().enumerate() {
            assert!(view.buffer.read_f32().iter().all(|&x| x == i as f32));
        }
        drop(retained);
        rt.synchronize().unwrap();
        rt.bump_reset().unwrap();
        assert!(rt.bump_alloc_f32(&[64]).is_ok());
    }

    #[test]
    fn bump_allocation_rejects_live_host_mapping() {
        let rt = GpuRuntime::new().unwrap();
        rt.ensure_bump(512).unwrap();
        let first = rt.bump_alloc_f32(&[4]).unwrap();
        let map = first.buffer.contents_f32();
        assert!(
            rt.bump_alloc_f32(&[4]).is_err(),
            "host mapping aliases slab initialization"
        );
        assert_eq!(map[0], 0.0);
    }

    #[test]
    fn host_mapping_excludes_encoding() {
        let rt = GpuRuntime::new().unwrap();
        let t = rt.alloc_tensor_f32(&[4]).unwrap();
        let map = t.buffer.contents_f32();
        assert!(
            rt.with_binder(|_| Ok(())).is_err(),
            "encoding accepted during host mapping"
        );
        assert_eq!(map[0], 0.0);
    }

    #[test]
    fn copy_rejects_overlap_before_encoding() {
        let rt = GpuRuntime::new().unwrap();
        let t = rt.alloc_tensor_f32(&[16]).unwrap();
        assert!(gpu_copy(&t.view(&[8], 0), &t.view(&[8], 4)).is_err());
        assert_eq!(rt.take_dispatch_count(), 0);
    }

    #[test]
    fn copy_rejects_malformed_metadata_without_panicking() {
        let rt = GpuRuntime::new().unwrap();
        let a = rt.alloc_tensor_f32(&[4]).unwrap();
        let b = rt.alloc_tensor_f32(&[3]).unwrap();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| gpu_copy(&a, &b)));
        assert!(result.is_ok(), "Result API panicked");
        assert!(result.unwrap().is_err());
    }

    #[test]
    fn bump_growth_preserves_live_views() {
        let rt = GpuRuntime::new().unwrap();
        rt.ensure_bump(256).unwrap();
        let view = rt.bump_alloc_f32(&[64]).unwrap();
        view.buffer.write_f32(&[7.0; 64]);
        rt.ensure_bump(512).unwrap();
        let new = rt.alloc_tensor_f32(&[64]).unwrap();
        new.buffer.write_f32(&[3.0; 64]);
        assert!(
            view.buffer.read_f32().iter().all(|&x| x == 7.0),
            "live bump allocation recycled"
        );
    }

    #[test]
    fn bump_reset_preserves_live_views() {
        let rt = GpuRuntime::new().unwrap();
        rt.ensure_bump(256).unwrap();
        let a = rt.bump_alloc_f32(&[64]).unwrap();
        a.buffer.write_f32(&[7.0; 64]);
        // Reset must either reject outstanding views, or move to a fresh slab.
        assert!(rt.bump_reset().is_ok());
        let b = rt.bump_alloc_f32(&[64]).unwrap();
        b.buffer.write_f32(&[3.0; 64]);
        assert!(a.buffer.read_f32().iter().all(|&x| x == 7.0));
    }
}
