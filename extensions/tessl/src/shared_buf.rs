//! Zero-copy CPU/GPU sharing of one pooled `StorageModeShared` buffer.
//!
//! Every pooled tessl buffer is `StorageModeShared`: the CPU and the GPU see
//! the same bytes. What was missing is a way for *CPU threads* to use those
//! bytes without copying them (`GpuBuffer::try_contents_f32` takes a
//! runtime-wide exclusive lease on the thread that owns the runtime, and
//! `read_f32`/`write_f32` copy). This module is that way.
//!
//! # Two types, one fence
//!
//! - [`SharedBuf`] is the `Send + Sync` core: the host pointer, the length, a
//!   retained `MTLBuffer` and a handle on the buffer's fence. It carries the
//!   crate's one `unsafe impl Send + Sync` for a Metal buffer wrapper
//!   (audited at the impl). CPU threads use it through [`SharedBuf::read`]
//!   and [`SharedBuf::write`]. It is `Clone` (a clone is another handle on
//!   the same fence, not another buffer), so a caller can keep a handle after
//!   giving one away; nothing about the fence depends on there being one.
//! - [`SharedAlloc`] owns the pooled [`GpuBuffer`] behind it and is what the
//!   encoding thread binds ([`crate::dispatch::Binder::bind_shared_ro`] /
//!   [`bind_shared_rw`](crate::dispatch::Binder::bind_shared_rw)). It is
//!   `!Send` like every `GpuBuffer`, and derefs to the core. A host lease
//!   borrows the core, so a lease cannot outlive the allocation, and the pool
//!   cannot hand the same `MTLBuffer` to another tensor while a lease is live.
//!
//! The fence itself (the two stamps, the lease counter and the `HostFence`)
//! is a `BufferFence` owned by the pooled buffer, not by `SharedBuf`. That is
//! what makes it unskippable: [`SharedBuf::to_gpu_buffer`] returns a plain
//! [`GpuBuffer`] over the same pooled buffer, so the handle it returns
//! reaches the same fence. [`GpuBuffer::try_contents_f32`] and the other host
//! maps take the fence's write lease, and every owned bind
//! ([`crate::dispatch::Binder::bind_gpu_buf`], `bind_tensor`) stamps it and
//! checks it. A buffer that never backed a `SharedBuf` carries no fence and
//! pays one pointer load for the question.
//!
//! # The fence protocol
//!
//! Metal does not synchronise buffer access, and a CPU write racing a GPU
//! write leaves the whole buffer undefined, even where the ranges are
//! disjoint (`MTLBuffer.rs:15-18` in objc2-metal 0.3.2). So fencing is
//! whole-buffer:
//!
//! - Every GPU bind is *role-aware* and stamps the buffer with
//!   [`GpuRuntime::pending_commit_value`](crate::runtime::GpuRuntime): the
//!   timeline value of the commit that will carry the command. A read bind
//!   raises `last_use`; a write bind raises `last_use` and `last_write`.
//! - A host **read** lease waits until the GPU has completed `last_write`. A
//!   host **write** lease waits until it has completed `last_use` and is
//!   exclusive. Readers overlap with each other and with GPU reads.
//! - A stamp above what the runtime has *submitted* is not waited on (no
//!   commit exists that would signal it, so the wait could only spend the
//!   whole budget): the lease returns [`HostAccessError::NotSubmitted`], and
//!   the caller flushes through the thread that owns the runtime
//!   (`commit(false)`) and asks again.
//! - A GPU bind against a live host lease is refused, never blocked: a write
//!   bind against any lease, a read bind against a write lease. The check
//!   comes after the stamp (both sequentially consistent), the mirror of the
//!   lease taking its slot before reading the stamp, so one of the two always
//!   sees the other. A refused bind is a caller bug and, like every binder
//!   error, poisons the runtime; [`SharedBuf::check_gpu_access`] is the
//!   non-poisoning pre-flight.
//! - `bind_shared_ro` and `bind_shared_rw` name the role. `bind_gpu_buf`,
//!   `bind_gpu_buf_offset` and `bind_tensor` carry none, so on a fenced buffer
//!   they are treated as **write** binds: the conservative reading, which
//!   costs a stricter host wait and never a missed one.
//! - A host map of the buffer ([`GpuBuffer::try_contents_f32`] and its
//!   siblings) hands out `&mut [T]`, so it takes the write lease, waits for
//!   `last_use`, and is refused (not blocked) while any other lease is live.
//!   It takes the runtime-wide host-access lease first and the buffer's lease
//!   second, and releases them in the reverse order. No path takes them the
//!   other way round, and neither blocks, so the order cannot deadlock.
//! - Every fence checks poison first, and waits go through the private
//!   lifetime event (see `runtime/host_fence.rs`), never the forgeable
//!   handoff event.
//!
//! # DecodeIcb replay
//!
//! A captured tape records binds and replays them without running the binder,
//! so a replayed command buffer would skip the stamp above. Rather than
//! re-stamp on replay, any bind of a fenced buffer during an ICB capture is
//! refused: the stamp-and-check in `Binder::bind_owned` is the one place every
//! owned bind passes, and it fails the binder before the tape can record the
//! buffer. `DecodeIcb::from_commands` takes public `DecodeIcbBind::Buf` values
//! that did not come from a capture, so it refuses a fenced buffer too. The
//! other routes that freeze a buffer's address (an `MTLTensor` bound by
//! resource id, a `SqNormPlan` window, an ICB smoke command) refuse it by the
//! same check (`GpuBuffer::refuse_fenced`). A tape therefore never contains a
//! buffer that has a fence.
//!
//! ```compile_fail,E0277
//! // A `GpuBuffer` is `!Send`: the handle `to_gpu_buffer` returns cannot be
//! // moved to a worker thread, so the encoding thread stays the only one that
//! // binds. Worker threads lease through `SharedBuf`, which is `Send + Sync`.
//! fn derive(shared: &tessl::shared_buf::SharedBuf) {
//!     let gpu = shared.to_gpu_buffer().unwrap();
//!     std::thread::spawn(move || drop(gpu));
//! }
//! ```
//!
//! ```compile_fail,E0505
//! // A host lease borrows the allocation, so it cannot outlive it: the pool
//! // could otherwise hand the same `MTLBuffer` to another tensor under it.
//! fn escape(rt: &tessl::GpuRuntime) {
//!     let alloc = tessl::shared_buf::SharedAlloc::new(rt, 64).unwrap();
//!     let lease = alloc.read().unwrap();
//!     drop(alloc);
//!     let _ = lease.len();
//! }
//! ```

use std::any::Any;
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLResource, MTLStorageMode};

use ojas_core::{BackendId, DeviceBuffer, FenceError, HostLease, HostLeaseMut, MappedBuffer, OjasError, Timeline};

use crate::runtime::host_fence::HostFence;
use crate::runtime::GpuRuntime;
use crate::tensor::{GpuBuffer, RetireQueue, RetireToken};

/// Why a host lease or a GPU bind on a [`SharedBuf`] was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostAccessError {
    /// The GPU command that must finish first is still in an open command
    /// buffer: `needed` is its timeline value, `submitted` the last value any
    /// commit has been made for. Flush (`GpuRuntime::commit(false)`) on the
    /// thread that owns the runtime, then retry. Nothing waited.
    NotSubmitted { needed: u64, submitted: u64 },
    /// A conflicting lease is live (or, for a GPU bind, a conflicting host
    /// lease). The message says which.
    Busy(String),
    /// The runtime is poisoned, a wait ran out of budget, or the lifetime
    /// event was not honest. The runtime's own message.
    Runtime(String),
}

impl HostAccessError {
    /// Whether the caller should flush and retry.
    pub fn is_not_submitted(&self) -> bool {
        matches!(self, Self::NotSubmitted { .. })
    }
}

impl fmt::Display for HostAccessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotSubmitted { needed, submitted } => write!(
                f,
                "shared buffer: timeline value {needed} is not submitted (last submitted {submitted}); \
                 flush with commit(false) and retry"
            ),
            Self::Busy(why) => write!(f, "shared buffer busy: {why}"),
            Self::Runtime(why) => f.write_str(why),
        }
    }
}

impl std::error::Error for HostAccessError {}

/// How a GPU command uses a [`SharedBuf`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuRole {
    /// The kernel only reads the buffer.
    Read,
    /// The kernel writes (or reads and writes) the buffer.
    Write,
}

/// The `Send + Sync` core of a shared buffer. See the module docs.
///
/// There is no public constructor: a `SharedBuf` comes from a
/// [`SharedAlloc`]. It is `Clone`, and a clone is another handle on the same
/// buffer and the same fence. That is safe because no handle holds any state
/// of its own: the stamps, the lease counter and the bytes' lifetime all live
/// behind the shared `Arc`, a lease is a guard over that fence (so two
/// handles contend for one lease, not two), and each handle retains the pooled
/// buffer, so the pool cannot recycle the memory under any of them.
#[derive(Clone)]
pub struct SharedBuf {
    pub(crate) inner: Arc<SharedBufInner>,
}

/// The fence of one pooled buffer: the two GPU-use stamps, the host lease
/// counter and the thread-safe view of the runtime's lifetime event.
///
/// Owned by the [`PooledBuffer`] (installed once, by [`SharedBuf::new`]), so
/// every route to the buffer reaches it: a [`SharedBuf`] lease, a host map of
/// a derived [`GpuBuffer`], and a bind through the `Binder`. It holds no
/// reference to the buffer, so the two do not form a cycle.
pub(crate) struct BufferFence {
    /// Highest commit value of any GPU command that reads or writes the buffer.
    last_use: AtomicU64,
    /// Highest commit value of any GPU command that writes the buffer.
    last_write: AtomicU64,
    /// `0` free, `n > 0` that many read leases, `-1` one write lease.
    lease: AtomicI32,
    host: HostFence,
}

impl BufferFence {
    pub(crate) fn new(host: HostFence) -> Self {
        Self {
            last_use: AtomicU64::new(0),
            last_write: AtomicU64::new(0),
            lease: AtomicI32::new(0),
            host,
        }
    }

    /// Take one read slot, or refuse without waiting. The slot is taken
    /// before any stamp is read, and the caller releases it on every error.
    fn take_read(&self) -> Result<(), HostAccessError> {
        let mut cur = self.lease.load(Ordering::SeqCst);
        loop {
            if cur < 0 {
                return Err(HostAccessError::Busy("a host write lease is live".into()));
            }
            if cur == i32::MAX {
                return Err(HostAccessError::Busy("too many host read leases".into()));
            }
            match self
                .lease
                .compare_exchange_weak(cur, cur + 1, Ordering::SeqCst, Ordering::SeqCst)
            {
                Ok(_) => return Ok(()),
                Err(now) => cur = now,
            }
        }
    }

    /// Take the one write slot, or refuse without waiting.
    fn take_write(&self) -> Result<(), HostAccessError> {
        self.lease
            .compare_exchange(0, -1, Ordering::SeqCst, Ordering::SeqCst)
            .map(|_| ())
            .map_err(|_| HostAccessError::Busy("a host lease is live".into()))
    }

    fn release_read(&self) {
        self.lease.fetch_sub(1, Ordering::SeqCst);
    }

    fn release_write(&self) {
        self.lease.store(0, Ordering::SeqCst);
    }

    /// The exclusive host lease, and the one place any host route takes it.
    ///
    /// Waits until the GPU has completed every command that read or wrote the
    /// buffer, and refuses (never blocks) while any other lease is live. A
    /// refused call holds no lease. [`SharedBuf::write`] and
    /// [`GpuBuffer::try_contents_f32`] (every host map) both come through here.
    pub(crate) fn write_lease(self: &Arc<Self>) -> Result<FenceWriteLease, HostAccessError> {
        self.host.ensure_not_poisoned().map_err(HostAccessError::Runtime)?;
        self.take_write()?;
        let lease = FenceWriteLease {
            fence: Arc::clone(self),
        };
        self.host.wait_stamp(self.last_use.load(Ordering::SeqCst))?;
        Ok(lease)
    }

    /// Record a GPU use at commit value `commit` and refuse it if a host lease
    /// conflicts. Stamps first, then checks (both sequentially consistent):
    /// the mirror of a lease taking its slot first and reading the stamp
    /// second. A refused bind keeps its stamp; the stamp only ever makes a
    /// later lease wait for a commit that is still to come.
    ///
    /// The one stamp-and-check every owned bind goes through
    /// (`Binder::bind_owned`).
    pub(crate) fn stamp_gpu(&self, commit: u64, role: GpuRole) -> Result<(), HostAccessError> {
        self.last_use.fetch_max(commit, Ordering::SeqCst);
        if role == GpuRole::Write {
            self.last_write.fetch_max(commit, Ordering::SeqCst);
        }
        Self::gpu_access(self.lease.load(Ordering::SeqCst), role)
    }

    fn gpu_access(lease: i32, role: GpuRole) -> Result<(), HostAccessError> {
        match (role, lease) {
            (GpuRole::Read, l) if l >= 0 => Ok(()),
            (GpuRole::Write, 0) => Ok(()),
            (GpuRole::Read, _) => Err(HostAccessError::Busy(
                "a GPU read bind was refused: a host write lease is live".into(),
            )),
            (GpuRole::Write, _) => Err(HostAccessError::Busy(
                "a GPU write bind was refused: a host lease is live".into(),
            )),
        }
    }
}

/// The exclusive host lease on a [`BufferFence`], released on drop.
///
/// It owns a handle on the fence instead of borrowing it. A borrow would give
/// `HostMapping<'a, T>` a destructor that uses `'a`, and a temporary mapping
/// at the end of a block (`Ok(buf.try_contents_f32()?.to_vec())`) would then
/// stop compiling.
pub(crate) struct FenceWriteLease {
    fence: Arc<BufferFence>,
}

impl Drop for FenceWriteLease {
    fn drop(&mut self) {
        self.fence.release_write();
    }
}

pub(crate) struct SharedBufInner {
    /// `MTLBuffer::contents()` read once at construction. The address is fixed
    /// for the buffer's life.
    ptr: NonNull<u8>,
    /// The logical length in bytes (at most the `MTLBuffer`'s length).
    len: usize,
    /// `MTLBuffer::gpuAddress()` read once at construction.
    gpu_addr: u64,
    /// Keeps the memory behind `ptr` mapped. Never messaged after
    /// construction; its release on drop is the only Objective-C message.
    _mtl: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// Retains the underlying pooled buffer so dropping a `SharedAlloc` does
    /// not recycle the memory while a `SharedBuf` or `HostLease` is still live.
    _pooled: RetireToken,
    /// The pooled buffer's fence, the same one every `GpuBuffer` over it sees.
    fence: Arc<BufferFence>,
}

// SAFETY: this is the one place the crate asserts thread-safety for a Metal
// buffer wrapper (decision D6 of the unification plan). objc2-metal marks
// `MTLEvent` `Send + Sync` (`MTLEvent.rs:14`) but declares `MTLBuffer` with no
// such supertrait (`MTLBuffer.rs:23`), because it cannot know per protocol;
// that is the only reason `Retained<ProtocolObject<dyn MTLBuffer>>` is not
// `Send`/`Sync`. `SharedBuf` is `Clone`, so any number of handles share this
// one value through an `Arc`, and the last one to drop runs this struct's
// destructor on whatever thread that is. Four facts discharge it:
//
// 1. No Objective-C message reaches the retained `MTLBuffer` after
//    construction except its release on drop, which is an atomic reference
//    count decrement that Objective-C permits from any thread. `contents()`
//    was read once into `ptr` and `length()` is not read again; the GPU
//    address and every bind go through a `GpuBuffer` on the encoding thread,
//    never through this struct.
// 2. The pooled buffer (`_pooled`) is a `RetireToken`, whose destructor never
//    runs `PooledBuffer::drop` off the runtime's thread while the runtime is
//    alive: it parks the buffer in the runtime's retire queue, and the runtime
//    drops it on its own thread. So the last handle dropping on a worker
//    thread runs no runtime code: no `Weak<GpuRuntime>` is upgraded and no
//    recycle is scheduled from here. Once the runtime is gone the queue is
//    closed and the drop runs in place, where `PooledBuffer::drop` finds no
//    runtime and only releases the `MTLBuffer` (fact 1) and the ledger
//    charge (a `Send + Sync` trait object).
// 3. The pointee is `MTLStorageMode.shared` memory: Apple documents it as
//    visible to CPU and GPU at one fixed address for the buffer's life, and
//    the buffer is kept alive by `_mtl` (and by `_pooled` which keeps the
//    pool from recycling it). Apple states no further thread-safety for `MTLBuffer`;
//    what Metal leaves to the caller is exactly the CPU/GPU ordering that the
//    stamps, the lease counter and the lifetime-event fence enforce
//    (`MTLBuffer.rs:15-18`).
// 4. Rust-side data races on the bytes are excluded by the fence's `lease`:
//    any number of `&[u8]` readers or exactly one `&mut [u8]` writer, and a
//    GPU bind or a host map of a derived `GpuBuffer` is refused while a
//    conflicting lease is live. The fence is on the pooled buffer, not on any
//    handle, so a clone of the `SharedBuf` contends for the same lease. The
//    remaining state is atomics and a `HostFence`, which is `Send + Sync`
//    without `unsafe` (asserted in `runtime/host_fence.rs`).
unsafe impl Send for SharedBufInner {}
// SAFETY: as `Send`; every `&self` method touches only atomics, the fence, or
// bytes guarded by `lease`.
unsafe impl Sync for SharedBufInner {}

impl SharedBuf {
    pub(crate) fn new(gpu: &GpuBuffer, len: usize, fence: HostFence, retire: Arc<RetireQueue>) -> Result<Self, String> {
        let mtl = &gpu.inner.buffer;
        let mode = mtl.storageMode();
        if mode != MTLStorageMode::Shared {
            return Err(format!("shared buffer needs StorageModeShared storage, got {mode:?}"));
        }
        if len == 0 || len > gpu.nbytes() {
            return Err(format!(
                "shared buffer length {len} is outside the allocation ({} bytes)",
                gpu.nbytes()
            ));
        }
        let inner = SharedBufInner {
            ptr: mtl.contents().cast::<u8>(),
            len,
            gpu_addr: gpu.inner.gpu_addr,
            _mtl: mtl.clone(),
            _pooled: RetireToken::new(&gpu.inner, retire),
            fence: Arc::clone(gpu.inner.fence.get_or_init(|| Arc::new(BufferFence::new(fence)))),
        };
        Ok(Self { inner: Arc::new(inner) })
    }

    /// Wrap an existing pooled `StorageModeShared` [`GpuBuffer`] as a [`SharedBuf`].
    ///
    /// If the underlying pooled buffer does not yet carry a `BufferFence`, one is
    /// installed and stamped with the runtime's pending commit value
    /// for both `last_use` and `last_write`, so any subsequent host lease waits for
    /// already-recorded or in-flight GPU work before exposing the bytes.
    pub fn from_gpu_buffer(rt: &Arc<GpuRuntime>, gpu: &GpuBuffer, len: usize) -> Result<Self, String> {
        let mtl = &gpu.inner.buffer;
        let mode = mtl.storageMode();
        if mode != MTLStorageMode::Shared {
            return Err(format!("shared buffer needs StorageModeShared storage, got {mode:?}"));
        }
        if len == 0 || len > gpu.nbytes() {
            return Err(format!(
                "shared buffer length {len} is outside the allocation ({} bytes)",
                gpu.nbytes()
            ));
        }
        let host = rt.host_fence().clone();
        let fence = Arc::clone(gpu.inner.fence.get_or_init(|| {
            let f = BufferFence::new(host.clone());
            let stamp = rt.pending_commit_value();
            f.last_use.store(stamp, Ordering::SeqCst);
            f.last_write.store(stamp, Ordering::SeqCst);
            Arc::new(f)
        }));
        let inner = SharedBufInner {
            ptr: mtl.contents().cast::<u8>(),
            len,
            gpu_addr: gpu.inner.gpu_addr,
            _mtl: mtl.clone(),
            _pooled: RetireToken::new(&gpu.inner, rt.retire_queue()),
            fence,
        };
        Ok(Self { inner: Arc::new(inner) })
    }

    /// Length in bytes.
    pub fn len(&self) -> usize {
        self.inner.len
    }

    /// Always `false`: a shared buffer has at least one byte.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// Highest commit value of any GPU command that read or wrote the buffer
    /// (`0` if none has).
    pub fn last_use(&self) -> u64 {
        self.inner.fence.last_use.load(Ordering::SeqCst)
    }

    /// Highest commit value of any GPU command that wrote the buffer.
    pub fn last_write(&self) -> u64 {
        self.inner.fence.last_write.load(Ordering::SeqCst)
    }

    /// A read lease: any number may be live at once, alongside GPU reads.
    ///
    /// Waits until the GPU has completed every command that wrote the buffer.
    /// Refused with [`HostAccessError::Busy`] while a write lease is live,
    /// with [`HostAccessError::NotSubmitted`] when a writer is still in an
    /// open command buffer, and with [`HostAccessError::Runtime`] when the
    /// runtime is poisoned. A refused call holds no lease.
    pub fn read(&self) -> Result<HostRead<'_>, HostAccessError> {
        let fence = &self.inner.fence;
        fence.host.ensure_not_poisoned().map_err(HostAccessError::Runtime)?;
        fence.take_read()?;
        // The slot is taken before the stamp is read; the guard releases it on
        // every error below.
        let lease = HostRead { buf: self };
        fence.host.wait_stamp(fence.last_write.load(Ordering::SeqCst))?;
        Ok(lease)
    }

    /// The exclusive write lease.
    ///
    /// Waits until the GPU has completed every command that read or wrote the
    /// buffer. Refused with [`HostAccessError::Busy`] while any lease is live,
    /// and with the same `NotSubmitted` / `Runtime` errors as [`Self::read`].
    /// A refused call holds no lease.
    pub fn write(&self) -> Result<HostWrite<'_>, HostAccessError> {
        Ok(HostWrite {
            buf: self,
            _lease: self.inner.fence.write_lease()?,
        })
    }

    /// Acquire a boxed host read lease for `MappedBuffer`.
    fn acquire_read(&self) -> Result<SharedHostReadLease, FenceError> {
        let fence = &self.inner.fence;
        fence.host.ensure_not_poisoned().map_err(|_| FenceError::Poisoned)?;
        fence
            .take_read()
            .map_err(|e| map_host_access_error(e, 0, &fence.host))?;
        let stamp = fence.last_write.load(Ordering::SeqCst);
        if let Err(e) = fence.host.wait_stamp(stamp) {
            fence.release_read();
            return Err(map_host_access_error(e, stamp, &fence.host));
        }
        Ok(SharedHostReadLease {
            inner: Arc::clone(&self.inner),
        })
    }

    /// Acquire a boxed host write lease for `MappedBuffer`.
    fn acquire_write(&self) -> Result<SharedHostWriteLease, FenceError> {
        let fence = &self.inner.fence;
        fence.host.ensure_not_poisoned().map_err(|_| FenceError::Poisoned)?;
        fence
            .take_write()
            .map_err(|e| map_host_access_error(e, 0, &fence.host))?;
        let stamp = fence.last_use.load(Ordering::SeqCst);
        if let Err(e) = fence.host.wait_stamp(stamp) {
            fence.release_write();
            return Err(map_host_access_error(e, stamp, &fence.host));
        }
        Ok(SharedHostWriteLease {
            inner: Arc::clone(&self.inner),
        })
    }

    /// Whether a GPU command may use the buffer in `role` right now, without
    /// stamping or poisoning anything. Advisory: a lease can be taken the
    /// next instant. The bind itself is the authoritative check.
    pub fn check_gpu_access(&self, role: GpuRole) -> Result<(), HostAccessError> {
        BufferFence::gpu_access(self.inner.fence.lease.load(Ordering::SeqCst), role)
    }

    /// The bytes. Callers hold a lease.
    pub(crate) fn bytes(&self) -> &[u8] {
        self.inner.bytes()
    }

    /// The bytes, mutably. Callers hold the write lease.
    pub(crate) fn bytes_mut(&self) -> &mut [u8] {
        self.inner.bytes_mut()
    }

    /// The address of the first byte, for the zero-copy checks.
    #[doc(hidden)]
    pub fn host_addr(&self) -> usize {
        self.inner.ptr.as_ptr() as usize
    }

    /// A [`GpuBuffer`] over the same pooled allocation, for a caller that
    /// adopts the memory as a tensor (ojas-metal's mapped upload does).
    ///
    /// It is the **stamped route**: the fence lives on the pooled buffer, so
    /// the handle this returns reaches the same fence as `self`. Mapping it on
    /// the host (`try_contents_*`) takes the write lease and is refused while
    /// a lease from [`Self::read`] or [`Self::write`] is live; binding it
    /// (`bind_gpu_buf`, `bind_tensor`) stamps `last_use` and `last_write` and is
    /// refused while any lease is live or during a DecodeIcb capture. The
    /// handle is `!Send`, like every `GpuBuffer`; threads that are not the
    /// encoding thread keep leasing through `SharedBuf`.
    ///
    /// `None` for either of two reasons: the buffer is not backed by a pool
    /// allocation (every `SharedBuf` made today is, so this cannot happen now,
    /// and the `Option` is the signature this method has always had), or the
    /// call is made on a thread other than the runtime's own. A `GpuBuffer`
    /// made on a worker thread could be dropped there, and its drop schedules
    /// a recycle on the runtime, which must not happen off the runtime's
    /// thread. (`SharedBuf` is `Send + Sync`, so the call itself can be made
    /// anywhere.)
    pub fn to_gpu_buffer(&self) -> Option<GpuBuffer> {
        self.inner._pooled.gpu_buffer()
    }
}

impl SharedBufInner {
    fn bytes(&self) -> &[u8] {
        // SAFETY: `ptr` is valid for `len` bytes while `_mtl` is retained, and
        // a caller holds a read or write lease, so no `&mut` to these bytes
        // exists and the fence has put every GPU writer behind us.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[allow(clippy::mut_from_ref)]
    fn bytes_mut(&self) -> &mut [u8] {
        // SAFETY: as `bytes`, and the caller holds the one write lease
        // (`lease == -1`), so no other reference to these bytes exists on any
        // thread, and the fence has put every GPU reader and writer behind us.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

mod sealed {
    pub trait Word: Copy {}
    impl Word for f32 {}
    impl Word for u32 {}
}

/// `bytes` viewed as `T`, if aligned and a whole number of elements.
fn words<T: sealed::Word>(bytes: &[u8]) -> Option<&[T]> {
    // SAFETY: `T` is `f32` or `u32` (sealed), for which every bit pattern is a
    // valid value; `align_to` splits off any misaligned head and tail.
    let (head, mid, tail) = unsafe { bytes.align_to::<T>() };
    (head.is_empty() && tail.is_empty()).then_some(mid)
}

/// [`words`], mutably.
fn words_mut<T: sealed::Word>(bytes: &mut [u8]) -> Option<&mut [T]> {
    // SAFETY: as `words`.
    let (head, mid, tail) = unsafe { bytes.align_to_mut::<T>() };
    (head.is_empty() && tail.is_empty()).then_some(mid)
}

/// A shared read lease: a `&[u8]` over the buffer's bytes, with no copy.
pub struct HostRead<'a> {
    buf: &'a SharedBuf,
}

impl HostRead<'_> {
    /// The bytes as `f32`, if aligned and a whole number of words.
    pub fn as_f32(&self) -> Option<&[f32]> {
        words(self.buf.bytes())
    }

    /// The bytes as `u32`, if aligned and a whole number of words.
    pub fn as_u32(&self) -> Option<&[u32]> {
        words(self.buf.bytes())
    }
}

impl Deref for HostRead<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.buf.bytes()
    }
}

impl Drop for HostRead<'_> {
    fn drop(&mut self) {
        self.buf.inner.fence.release_read();
    }
}

/// The exclusive write lease: a `&mut [u8]` over the buffer's bytes, with no
/// copy. Split it with `chunks_mut` to fill it from several threads.
pub struct HostWrite<'a> {
    buf: &'a SharedBuf,
    /// Releases the write lease when the guard drops.
    _lease: FenceWriteLease,
}

impl HostWrite<'_> {
    /// The bytes as `f32`, if aligned and a whole number of words.
    pub fn as_f32(&self) -> Option<&[f32]> {
        words(self.buf.bytes())
    }

    /// The bytes as mutable `f32`, if aligned and a whole number of words.
    pub fn as_f32_mut(&mut self) -> Option<&mut [f32]> {
        words_mut(self.buf.bytes_mut())
    }

    /// The bytes as `u32`, if aligned and a whole number of words.
    pub fn as_u32(&self) -> Option<&[u32]> {
        words(self.buf.bytes())
    }

    /// The bytes as mutable `u32`, if aligned and a whole number of words.
    pub fn as_u32_mut(&mut self) -> Option<&mut [u32]> {
        words_mut(self.buf.bytes_mut())
    }
}

impl Deref for HostWrite<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.buf.bytes()
    }
}

impl DerefMut for HostWrite<'_> {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.buf.bytes_mut()
    }
}

/// The one mapping from a host-fence failure to the HAL's [`FenceError`], for
/// the `SharedBuf` leases and [`HostFence`]'s `Timeline::wait`. A wait-budget
/// timeout ([`GpuRuntime::is_event_wait_timeout`]) is checked first: its
/// text says the runtime is "not poisoned", which the substring test below
/// would otherwise read as [`FenceError::Poisoned`], a permanent device loss,
/// for what is a retryable [`FenceError::TimedOut`].
pub(crate) fn map_host_access_error(e: HostAccessError, stamp: u64, fence: &HostFence) -> FenceError {
    match e {
        HostAccessError::NotSubmitted { needed, submitted } => FenceError::NotSubmitted {
            value: needed,
            submitted,
        },
        HostAccessError::Busy(detail) => FenceError::Busy { detail },
        HostAccessError::Runtime(why) => {
            if GpuRuntime::is_event_wait_timeout(&why) {
                FenceError::TimedOut {
                    value: stamp,
                    completed: fence.checked_value().unwrap_or(0),
                    waited_ms: fence.wait_budget_ms(),
                }
            } else if why.contains("poisoned") || why.contains("DeviceLost") {
                FenceError::Poisoned
            } else if why.contains("timeout") || why.contains("exceeded") {
                FenceError::TimedOut {
                    value: stamp,
                    completed: fence.checked_value().unwrap_or(0),
                    waited_ms: fence.wait_budget_ms(),
                }
            } else {
                FenceError::Refused(OjasError::Backend {
                    id: BackendId::Metal,
                    detail: why,
                })
            }
        }
    }
}

/// A boxed, owning host read lease over a [`SharedBuf`].
pub struct SharedHostReadLease {
    inner: Arc<SharedBufInner>,
}

impl HostLease for SharedHostReadLease {
    fn as_bytes(&self) -> &[u8] {
        self.inner.bytes()
    }

    fn as_f32(&self) -> Result<&[f32], OjasError> {
        words(self.inner.bytes()).ok_or_else(|| OjasError::Shape {
            op: "HostLease::as_f32",
            detail: "buffer length or address is not 4-aligned".to_string(),
        })
    }

    fn as_u32(&self) -> Result<&[u32], OjasError> {
        words(self.inner.bytes()).ok_or_else(|| OjasError::Shape {
            op: "HostLease::as_u32",
            detail: "buffer length or address is not 4-aligned".to_string(),
        })
    }
}

impl Drop for SharedHostReadLease {
    fn drop(&mut self) {
        self.inner.fence.release_read();
    }
}

/// A boxed, owning exclusive host write lease over a [`SharedBuf`].
pub struct SharedHostWriteLease {
    inner: Arc<SharedBufInner>,
}

impl HostLease for SharedHostWriteLease {
    fn as_bytes(&self) -> &[u8] {
        self.inner.bytes()
    }

    fn as_f32(&self) -> Result<&[f32], OjasError> {
        words(self.inner.bytes()).ok_or_else(|| OjasError::Shape {
            op: "HostLease::as_f32",
            detail: "buffer length or address is not 4-aligned".to_string(),
        })
    }

    fn as_u32(&self) -> Result<&[u32], OjasError> {
        words(self.inner.bytes()).ok_or_else(|| OjasError::Shape {
            op: "HostLease::as_u32",
            detail: "buffer length or address is not 4-aligned".to_string(),
        })
    }
}

impl HostLeaseMut for SharedHostWriteLease {
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        self.inner.bytes_mut()
    }

    fn as_f32_mut(&mut self) -> Result<&mut [f32], OjasError> {
        words_mut(self.inner.bytes_mut()).ok_or_else(|| OjasError::Shape {
            op: "HostLeaseMut::as_f32_mut",
            detail: "buffer length or address is not 4-aligned".to_string(),
        })
    }

    fn as_u32_mut(&mut self) -> Result<&mut [u32], OjasError> {
        words_mut(self.inner.bytes_mut()).ok_or_else(|| OjasError::Shape {
            op: "HostLeaseMut::as_u32_mut",
            detail: "buffer length or address is not 4-aligned".to_string(),
        })
    }
}

impl Drop for SharedHostWriteLease {
    fn drop(&mut self) {
        self.inner.fence.release_write();
    }
}

impl fmt::Debug for SharedBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedBuf")
            .field("len", &self.inner.len)
            .field("gpu_addr", &self.inner.gpu_addr)
            .field("last_use", &self.last_use())
            .field("last_write", &self.last_write())
            .field("lease", &self.inner.fence.lease.load(Ordering::SeqCst))
            .finish()
    }
}

impl DeviceBuffer for SharedBuf {
    fn backend(&self) -> BackendId {
        BackendId::Metal
    }

    fn byte_len(&self) -> usize {
        self.inner.len
    }

    fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, OjasError> {
        const OP: &str = "SharedBuf::read_bytes";
        let end = offset.checked_add(len).ok_or_else(|| OjasError::OutOfRange {
            op: OP,
            detail: "offset + len overflows".into(),
        })?;
        if end > self.inner.len {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("range {offset}..{end} exceeds buffer length {}", self.inner.len),
            });
        }
        let lease = self.acquire_read().map_err(|e| e.into_ojas(BackendId::Metal))?;
        Ok(lease.as_bytes()[offset..end].to_vec())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl MappedBuffer for SharedBuf {
    fn host_ptr(&self) -> *mut u8 {
        self.inner.ptr.as_ptr()
    }

    fn gpu_address(&self) -> u64 {
        self.inner.gpu_addr
    }

    fn timeline(&self) -> &dyn Timeline {
        &self.inner.fence.host
    }

    fn host_read(&self) -> Result<Box<dyn HostLease>, FenceError> {
        let lease = self.acquire_read()?;
        Ok(Box::new(lease))
    }

    fn host_write(&self) -> Result<Box<dyn HostLeaseMut>, FenceError> {
        let lease = self.acquire_write()?;
        Ok(Box::new(lease))
    }
}

/// A pooled shared buffer and its [`SharedBuf`] core. See the module docs.
///
/// Field order matters only for tidiness: the core is dropped first, then the
/// pooled buffer, whose drop schedules its recycle after the next commit
/// completes, as for any `GpuBuffer`.
pub struct SharedAlloc {
    core: SharedBuf,
    gpu: GpuBuffer,
}

impl SharedAlloc {
    /// Allocate `nbytes` (at least one) from `rt`'s pool.
    pub fn new(rt: &GpuRuntime, nbytes: usize) -> Result<Self, String> {
        let gpu = rt.alloc_buffer(nbytes.max(1))?;
        let core = SharedBuf::new(&gpu, nbytes.max(1), rt.host_fence().clone(), rt.retire_queue())?;
        Ok(Self { core, gpu })
    }

    /// Convert this allocation into an owning `SharedBuf` (implements `MappedBuffer`),
    /// keeping the pool allocation alive as long as the `SharedBuf` is alive.
    pub fn into_shared_buf(self) -> SharedBuf {
        self.core
    }

    /// Access the underlying `SharedBuf` (implements `MappedBuffer`).
    pub fn shared_buf(&self) -> SharedBuf {
        self.core.clone()
    }

    /// The pooled buffer, for the binders. Crate-private on purpose: any other
    /// route would let the allocation onto a DecodeIcb tape unstamped.
    pub(crate) fn gpu_buffer(&self) -> &GpuBuffer {
        &self.gpu
    }
}

impl Deref for SharedAlloc {
    type Target = SharedBuf;
    fn deref(&self) -> &SharedBuf {
        &self.core
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dispatch::{dispatch_1d, set_gpu_buf, set_u32};
    use objc2_metal::MTLSharedEvent;
    use std::time::{Duration, Instant};

    const N: usize = 1 << 18; // 1 MiB of u32

    /// A wait-budget timeout from the host fence is the HAL's retryable
    /// `TimedOut`, not `Poisoned`: the runtime's own timeout message says the
    /// runtime is "not poisoned", which the substring test used to read as a
    /// device loss. Both lease and `Timeline::wait` go through this mapping;
    /// a genuine poison message still maps to `Poisoned`.
    #[test]
    fn a_wait_budget_timeout_is_timed_out_not_poisoned() {
        let rt = GpuRuntime::new().unwrap();
        rt.set_event_wait_ms(5).unwrap();
        let fence = rt.host_fence();
        let why = crate::runtime::event_wait_timeout_error(5, 7, 3, 7);
        assert!(why.contains("poisoned"), "the trap this guards against: {why}");
        match map_host_access_error(HostAccessError::Runtime(why), 7, fence) {
            FenceError::TimedOut { value, waited_ms, .. } => {
                assert_eq!((value, waited_ms), (7, 5), "the lease reports the budget that ran out")
            }
            other => panic!("a wait timeout mapped to {other:?}"),
        }
        let poisoned = HostAccessError::Runtime("GPU runtime poisoned: command buffer failed".into());
        assert!(matches!(
            map_host_access_error(poisoned, 7, fence),
            FenceError::Poisoned
        ));
    }

    fn bits(i: usize) -> u32 {
        0x3f80_0000 | (((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 41) as u32)
    }

    fn fill_from_threads(words: &mut [u32], salt: u32) {
        let chunk = words.len().div_ceil(4);
        std::thread::scope(|s| {
            for (t, c) in words.chunks_mut(chunk).enumerate() {
                s.spawn(move || {
                    for (j, w) in c.iter_mut().enumerate() {
                        *w = bits(t * chunk + j) ^ salt;
                    }
                });
            }
        });
    }

    /// `dst = src` over `n` words, `src` read-only shared, `dst` plain.
    fn copy_from_shared(rt: &GpuRuntime, src: &SharedAlloc, dst: &GpuBuffer, n: usize) -> Result<(), String> {
        let p = rt.pipeline("copy_u32")?;
        dispatch_1d(rt, &p, n, |bnd| {
            bnd.bind_shared_ro(src, 0);
            set_gpu_buf(bnd, dst, 1);
            set_u32(bnd, n as u32, 2);
        })
    }

    /// `dst = src` over `n` words, `src` plain, `dst` written through the shared buffer.
    fn copy_into_shared(rt: &GpuRuntime, src: &GpuBuffer, dst: &SharedAlloc, n: usize) -> Result<(), String> {
        let p = rt.pipeline("copy_u32")?;
        dispatch_1d(rt, &p, n, |bnd| {
            set_gpu_buf(bnd, src, 0);
            bnd.bind_shared_rw(dst, 1);
            set_u32(bnd, n as u32, 2);
        })
    }

    #[test]
    fn cpu_threads_write_and_a_kernel_reads_the_same_bytes_bit_exact_with_no_copy() {
        let rt = GpuRuntime::new().unwrap();
        let shared = SharedAlloc::new(&rt, N * 4).unwrap();
        {
            let mut w = shared.write().unwrap();
            assert_eq!(
                w.as_ptr() as usize,
                shared.gpu_buffer().metal().contents().as_ptr() as usize
            );
            fill_from_threads(w.as_u32_mut().unwrap(), 0);
        }
        let dst = rt.alloc_buffer(N * 4).unwrap();
        copy_from_shared(&rt, &shared, &dst, N).unwrap();
        rt.synchronize().unwrap();
        let expect: Vec<u32> = (0..N).map(bits).collect();
        assert_eq!(dst.read_u32(), expect, "the kernel read what the CPU threads wrote");

        // And the other way: a kernel writes the shared buffer, CPU threads read it.
        let src = rt
            .alloc_buffer_from_u32(&expect.iter().map(|b| b ^ 0x5a5a_5a5a).collect::<Vec<_>>())
            .unwrap();
        copy_into_shared(&rt, &src, &shared, N).unwrap();
        rt.synchronize().unwrap();
        let r = shared.read().unwrap();
        assert_eq!(
            r.as_ptr() as usize,
            shared.host_addr(),
            "a lease is the buffer itself, not a copy"
        );
        let sum_bad: usize = std::thread::scope(|s| {
            let words = r.as_u32().unwrap();
            let chunk = words.len().div_ceil(4);
            let hs: Vec<_> = words
                .chunks(chunk)
                .enumerate()
                .map(|(t, c)| {
                    s.spawn(move || {
                        c.iter()
                            .enumerate()
                            .filter(|(j, w)| **w != bits(t * chunk + j) ^ 0x5a5a_5a5a)
                            .count()
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).sum()
        });
        assert_eq!(sum_bad, 0);
    }

    #[test]
    fn stamps_are_the_pending_commit_value_by_role() {
        let rt = GpuRuntime::new().unwrap();
        rt.set_async_encode(true).unwrap();
        let shared = SharedAlloc::new(&rt, 64).unwrap();
        let other = rt.alloc_buffer(64).unwrap();
        assert_eq!((shared.last_use(), shared.last_write()), (0, 0));

        // Both dispatches share one command buffer: the mid-commit threshold
        // defaults to off (`TESSL_MID_COMMIT` unset), so no commit falls between them.
        let next = rt.last_signaled_value() + 1;
        copy_from_shared(&rt, &shared, &other, 16).unwrap();
        assert_eq!(
            (shared.last_use(), shared.last_write()),
            (next, 0),
            "a read bind stamps last_use only"
        );

        copy_into_shared(&rt, &other, &shared, 16).unwrap();
        assert_eq!(
            (shared.last_use(), shared.last_write()),
            (next, next),
            "a write bind stamps both"
        );
        rt.synchronize().unwrap();
    }

    #[test]
    fn readers_overlap_each_other_and_gpu_reads() {
        let rt = GpuRuntime::new().unwrap();
        rt.set_async_encode(true).unwrap();
        let shared = SharedAlloc::new(&rt, N * 4).unwrap();
        shared.write().unwrap().as_u32_mut().unwrap().fill(7);
        let dst = rt.alloc_buffer(N * 4).unwrap();

        let a = shared.read().unwrap();
        let b = shared.read().unwrap();
        // A GPU read bind is fine while two readers hold the buffer.
        copy_from_shared(&rt, &shared, &dst, N).unwrap();
        assert!(shared.check_gpu_access(GpuRole::Read).is_ok());
        assert_eq!(a.as_u32().unwrap()[N - 1], 7);
        assert_eq!(b.as_u32().unwrap()[0], 7);
        drop((a, b));
        rt.synchronize().unwrap();
        assert!(dst.read_u32().iter().all(|&w| w == 7));
    }

    #[test]
    fn a_writer_is_exclusive() {
        let rt = GpuRuntime::new().unwrap();
        let shared = SharedAlloc::new(&rt, 256).unwrap();
        let w = shared.write().unwrap();
        assert!(matches!(shared.read(), Err(HostAccessError::Busy(_))));
        assert!(matches!(shared.write(), Err(HostAccessError::Busy(_))));
        drop(w);
        let r = shared.read().unwrap();
        assert!(
            matches!(shared.write(), Err(HostAccessError::Busy(_))),
            "a reader excludes a writer"
        );
        drop(r);
        // Refused calls left no lease behind.
        drop(shared.write().unwrap());
        drop(shared.read().unwrap());
    }

    #[test]
    fn a_stamp_above_submitted_returns_not_submitted_without_waiting() {
        let rt = GpuRuntime::new().unwrap();
        rt.set_async_encode(true).unwrap();
        let shared = SharedAlloc::new(&rt, N * 4).unwrap();
        let src = rt.alloc_buffer(N * 4).unwrap();
        copy_into_shared(&rt, &src, &shared, N).unwrap();
        let needed = shared.last_write();
        assert!(
            needed > rt.last_signaled_value(),
            "the writer is in an open command buffer"
        );

        let t = Instant::now();
        let err = shared.read().err().expect("must refuse");
        assert_eq!(
            err,
            HostAccessError::NotSubmitted {
                needed,
                submitted: rt.last_signaled_value()
            }
        );
        assert!(t.elapsed() < Duration::from_secs(5), "no wait on an uncommitted value");
        assert!(shared.write().err().expect("must refuse").is_not_submitted());

        // The refused calls released their slots; flushing makes the lease available.
        rt.commit(false).unwrap();
        drop(
            shared
                .read()
                .expect("after the flush the read lease waits for the commit and succeeds"),
        );
        drop(shared.write().unwrap());
    }

    #[test]
    fn a_writer_waits_for_gpu_readers_but_a_reader_does_not() {
        let rt = GpuRuntime::new().unwrap();
        rt.set_async_encode(true).unwrap();
        let shared = SharedAlloc::new(&rt, 64).unwrap();
        let other = rt.alloc_buffer(64).unwrap();
        copy_from_shared(&rt, &shared, &other, 16).unwrap();
        // A GPU read in an open command buffer: a host read has nothing to wait for...
        drop(shared.read().expect("readers do not wait for GPU readers"));
        // ...a host write must, and the commit it needs is not submitted yet.
        assert!(shared.write().err().expect("must refuse").is_not_submitted());
        rt.synchronize().unwrap();
        drop(shared.write().unwrap());
    }

    #[test]
    fn a_poisoned_runtime_refuses_every_lease() {
        let rt = GpuRuntime::new().unwrap();
        let shared = SharedAlloc::new(&rt, 64).unwrap();
        drop(shared.read().unwrap());
        rt.poison_as_shared_event_timeout_for_test();
        for err in [shared.read().err(), shared.write().err()] {
            match err.expect("poisoned") {
                HostAccessError::Runtime(m) => assert!(m.contains("poisoned"), "{m}"),
                other => panic!("wanted the runtime's poison, got {other:?}"),
            }
        }
    }

    #[test]
    fn a_dishonest_lifetime_event_poisons_instead_of_releasing_a_lease() {
        let rt = GpuRuntime::new().unwrap();
        let shared = SharedAlloc::new(&rt, N * 4).unwrap();
        let src = rt.alloc_buffer(N * 4).unwrap();
        copy_into_shared(&rt, &src, &shared, N).unwrap();
        rt.synchronize().unwrap();
        assert!(shared.last_write() > 0);
        let submitted = rt.last_signaled_value();
        // Foreign code puts a value above anything submitted on the private event.
        rt.metal4.lifetime_event.setSignaledValue(submitted + 5);
        match shared.read().err().expect("must refuse") {
            HostAccessError::Runtime(m) => assert!(!m.is_empty()),
            other => panic!("{other:?}"),
        }
        assert!(rt.is_poisoned());
    }

    #[test]
    fn a_foreign_signal_on_the_handoff_event_does_not_release_a_lease() {
        let rt = GpuRuntime::new().unwrap();
        rt.set_async_encode(true).unwrap();
        let shared = SharedAlloc::new(&rt, 64).unwrap();
        let src = rt.alloc_buffer(64).unwrap();
        copy_into_shared(&rt, &src, &shared, 16).unwrap();
        rt.shared_event().setSignaledValue(1 << 40);
        // Still an unsubmitted writer: the handoff value proves nothing.
        assert!(shared.read().err().expect("must refuse").is_not_submitted());
        rt.synchronize().unwrap();
    }

    #[test]
    fn a_gpu_write_bind_is_refused_under_a_live_reader() {
        let rt = GpuRuntime::new().unwrap();
        rt.set_async_encode(true).unwrap();
        let shared = SharedAlloc::new(&rt, 64).unwrap();
        let src = rt.alloc_buffer(64).unwrap();

        let reader = shared.read().unwrap();
        // The non-poisoning pre-flight says no to a write and yes to a read.
        assert!(matches!(
            shared.check_gpu_access(GpuRole::Write),
            Err(HostAccessError::Busy(_))
        ));
        assert!(shared.check_gpu_access(GpuRole::Read).is_ok());
        assert!(!rt.is_poisoned());

        let err = copy_into_shared(&rt, &src, &shared, 16).expect_err("the bind itself must refuse");
        assert!(err.contains("GPU write bind was refused"), "{err}");
        drop(reader);
    }

    #[test]
    fn a_gpu_read_bind_is_refused_under_a_live_writer() {
        let rt = GpuRuntime::new().unwrap();
        rt.set_async_encode(true).unwrap();
        let shared = SharedAlloc::new(&rt, 64).unwrap();
        let dst = rt.alloc_buffer(64).unwrap();
        let writer = shared.write().unwrap();
        assert!(matches!(
            shared.check_gpu_access(GpuRole::Read),
            Err(HostAccessError::Busy(_))
        ));
        let err = copy_from_shared(&rt, &shared, &dst, 16).expect_err("must refuse");
        assert!(err.contains("GPU read bind was refused"), "{err}");
        drop(writer);
    }

    #[test]
    fn shared_binds_are_refused_during_an_icb_capture() {
        let rt = GpuRuntime::new().unwrap();
        rt.set_async_encode(true).unwrap();
        let shared = SharedAlloc::new(&rt, 64).unwrap();
        let dst = rt.alloc_buffer(64).unwrap();
        crate::decode_icb::begin_decode_icb_capture();
        let result = copy_from_shared(&rt, &shared, &dst, 16);
        crate::decode_icb::end_decode_icb_capture();
        let err = result.expect_err("a replayed tape would skip the stamp");
        assert!(err.contains("ICB capture"), "{err}");
        assert_eq!(shared.last_use(), 0, "a refused capture bind stamps nothing");
    }

    /// Counts the pool's charges by class, so a double or a missed release shows.
    #[derive(Default)]
    struct CountingLedger {
        live: std::sync::atomic::AtomicI64,
        cached: std::sync::atomic::AtomicI64,
    }

    impl CountingLedger {
        fn slot(&self, class: crate::pool_ledger::LedgerClass) -> &std::sync::atomic::AtomicI64 {
            match class {
                crate::pool_ledger::LedgerClass::Live => &self.live,
                crate::pool_ledger::LedgerClass::Cached => &self.cached,
            }
        }
        fn held(&self) -> (i64, i64) {
            (self.live.load(Ordering::SeqCst), self.cached.load(Ordering::SeqCst))
        }
    }

    impl crate::pool_ledger::PoolLedger for CountingLedger {
        fn try_charge(
            &self,
            class: crate::pool_ledger::LedgerClass,
            bytes: u64,
        ) -> Result<(), crate::pool_ledger::LedgerRefused> {
            self.slot(class).fetch_add(bytes as i64, Ordering::SeqCst);
            Ok(())
        }
        fn release(&self, class: crate::pool_ledger::LedgerClass, bytes: u64) {
            self.slot(class).fetch_sub(bytes as i64, Ordering::SeqCst);
        }
    }

    /// A runtime with the counting ledger installed and one `SharedBuf` over a
    /// fresh pool allocation (the encoding thread's `GpuBuffer` handle is gone).
    fn runtime_with_shared_buf() -> (Arc<GpuRuntime>, Arc<CountingLedger>, SharedBuf) {
        let rt = GpuRuntime::new().unwrap();
        let ledger = Arc::new(CountingLedger::default());
        rt.set_pool_ledger(Some(ledger.clone())).unwrap();
        let shared = SharedAlloc::new(&rt, 4096).unwrap().into_shared_buf();
        assert!(ledger.held().0 > 0, "the allocation is charged live");
        (rt, ledger, shared)
    }

    #[test]
    fn dropping_the_last_handle_on_a_worker_schedules_nothing_on_the_runtime() {
        let (rt, ledger, shared) = runtime_with_shared_buf();
        let charged = ledger.held().0;

        let clone = shared.clone();
        std::thread::spawn(move || drop(clone)).join().unwrap();
        assert!(
            !rt.deferred_pending(),
            "a handle that was not the last released nothing"
        );

        std::thread::spawn(move || drop(shared)).join().unwrap();
        assert!(
            !rt.deferred_pending(),
            "the worker's drop ran no runtime code: nothing was scheduled from it"
        );
        assert_eq!(
            ledger.held(),
            (charged, 0),
            "and the pool charge is untouched until the runtime acts"
        );

        // The runtime thread's next drain takes the release, once.
        rt.synchronize().unwrap();
        assert_eq!(rt.pool_resident().live_bytes, 0);
        assert_eq!(
            ledger.held(),
            (0, charged),
            "recycled exactly once: live moved to cached"
        );
        rt.trim_free_list();
        assert_eq!(ledger.held(), (0, 0), "and the ledger balances");
    }

    #[test]
    fn a_worker_release_is_parked_for_the_runtime_thread_and_drained_there() {
        let (rt, _ledger, shared) = runtime_with_shared_buf();
        assert_eq!(rt.retire_queue().parked_len(), 0);
        std::thread::spawn(move || drop(shared)).join().unwrap();
        assert_eq!(rt.retire_queue().parked_len(), 1, "parked, not released");
        rt.synchronize().unwrap();
        assert_eq!(rt.retire_queue().parked_len(), 0, "the runtime thread dropped it");
    }

    #[test]
    fn a_release_after_the_runtime_is_gone_hands_the_charge_back_once() {
        let (rt, ledger, shared) = runtime_with_shared_buf();
        let held = ledger.held();
        assert!(held.0 > 0);
        drop(rt);
        assert_eq!(ledger.held(), held, "a live buffer keeps its charge past its runtime");
        std::thread::spawn(move || drop(shared)).join().unwrap();
        assert_eq!(
            ledger.held(),
            (0, 0),
            "released exactly once, with no runtime to schedule on"
        );
    }

    #[test]
    fn a_parked_release_is_dropped_with_the_runtime() {
        let (rt, ledger, shared) = runtime_with_shared_buf();
        std::thread::spawn(move || drop(shared)).join().unwrap();
        assert_eq!(rt.retire_queue().parked_len(), 1);
        drop(rt);
        assert_eq!(
            ledger.held(),
            (0, 0),
            "the runtime's drop released what was parked, once"
        );
    }

    #[test]
    fn to_gpu_buffer_is_refused_off_the_runtime_thread() {
        let rt = GpuRuntime::new().unwrap();
        let shared = SharedAlloc::new(&rt, 64).unwrap().into_shared_buf();
        assert!(shared.to_gpu_buffer().is_some());
        let off = std::thread::scope(|s| s.spawn(|| shared.to_gpu_buffer().is_none()).join().unwrap());
        assert!(off, "a `GpuBuffer` made on a worker could be dropped there");
    }

    #[test]
    fn the_core_and_its_errors_are_send_and_sync() {
        fn send_sync<T: Send + Sync>() {}
        send_sync::<SharedBuf>();
        send_sync::<HostAccessError>();
    }

    /// Worker threads lease through `&SharedBuf` while the encoding thread
    /// keeps the `!Send` allocation: several read at once, then one writes.
    #[test]
    fn worker_threads_lease_through_the_core_reference() {
        let rt = GpuRuntime::new().unwrap();
        let shared = SharedAlloc::new(&rt, N * 4).unwrap();
        shared.write().unwrap().as_u32_mut().unwrap().fill(3);
        let core: &SharedBuf = &shared;
        let totals: Vec<u64> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..4)
                .map(|_| {
                    s.spawn(move || {
                        let r = core.read().expect("readers overlap across threads");
                        let total = r.as_u32().unwrap().iter().map(|&w| u64::from(w)).sum::<u64>();
                        drop(r);
                        total
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(totals.iter().all(|&t| t == 3 * N as u64), "{totals:?}");
        std::thread::scope(|s| {
            s.spawn(move || {
                let mut w = core.write().expect("the readers are gone");
                w.as_u32_mut().unwrap().fill(9);
            })
            .join()
            .unwrap();
        });
        assert!(shared.read().unwrap().as_u32().unwrap().iter().all(|&w| w == 9));
    }
}
