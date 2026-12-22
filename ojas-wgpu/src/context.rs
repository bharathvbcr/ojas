//! One adapter, one device, explicit pipeline layouts, a bounded buffer pool,
//! and a command recorder that batches dispatches until the host needs bytes.
//!
//! Nothing here waits on the GPU except [`WgpuContext::read`] and
//! [`WgpuContext::sync`]. A [`Job`] collects the dispatches, clears and copies
//! of one op and records them into the shared encoder only when the whole op
//! validated, so a refused op leaves nothing behind. The encoder is submitted
//! every [`FLUSH_AT`] dispatches, at every read, and once when a scratch
//! reservation cannot fit beside scratch an earlier call still holds.
//!
//! Kernels that produce a non-finite value OR their op's bit into a 64-bit
//! op mask held in two device words ([`FAULT_OPS`] ops) and keep going; the
//! first op to fault also records itself in a third word. Every read owns
//! one of [`HOLD_SLOTS`] hold slots of the device's `held` words ([`HoldSlots`]).
//! It runs `fault_hold`, which moves the live words into its slot in one
//! dispatch, and copies that slot out in the same submission. Nothing else
//! touches the slot, so the pair the host sees is consistent and goes to
//! exactly one read, and no release is needed. A read that fails before the
//! host has seen the copy (a poll timeout, a failed map) leaves its slot
//! holding the fault; the next hold folds such orphan slots into its own,
//! oldest first, instead of losing the fault (ft-84e2b74e).
//!
//! A read hands the mask it observed to its own caller
//! ([`WgpuContext::read_observing`], [`WgpuContext::sync_observed`]), which
//! reports it itself. The two boundaries that cannot return a mask
//! ([`WgpuContext::read`], which backs `DeviceBuffer::read_bytes`, and the
//! public [`WgpuContext::sync`]) defer it to one shared pair that
//! [`WgpuContext::take_faults`] takes, for whichever caller asks next. A mask
//! is delivered by one of the two channels, never both, and a raised fault
//! reaches one reader once: a reader that did not see it is not told, even if
//! its data came from the faulting op after another reader's report. That
//! needs per-buffer attribution, which is a follow-up (ft-31b498ab).
//!
//! A lost device is recorded apart from the capped uncaptured-error queue,
//! every later error check reports it, every error from a device call
//! names it, and every op committed once it is recorded is refused naming
//! it ([`Job::commit`]).
//!
//! Uploads write through a buffer mapped at creation. A pooled buffer is
//! only ever written by commands recorded after the ones that read its
//! previous contents, so reuse needs no fence.
//!
//! A dispatch's sixteen parameter words go to a slot of the context's
//! parameter ring, bound at a dynamic offset. The host fills the slots of
//! the open encoder and writes them with one `Queue::write_buffer` just
//! before that encoder is submitted; the queue orders that write after
//! every earlier submission's reads of the ring and before this one's. A
//! job that would pass the ring's slots ([`PARAM_SLOTS`] at most) submits
//! what is recorded first.
//! Bind groups are cached by kernel and buffer identity
//! ([`BIND_CACHE_CAP`]), and `MAP_READ` staging buffers are kept for the
//! next read ([`STAGING_CACHE_BYTES`]), so a steady-state dispatch creates
//! no wgpu object and pops no error scope. [`CacheStats`] counts what is
//! still created and every blocking error-scope pop.

use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroU64;
#[cfg(test)]
use std::sync::atomic::AtomicU32;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};

use ojas_core::{BackendId, Budget, DeviceBuffer, OjasError, Reservation};
use ojas_device::{Device, DeviceError};
use ojas_kernels::{wgsl_module, WgslModule};

use crate::{gpu_error, hal_backends, info_of};

/// Dispatches recorded before the encoder is submitted without a read.
pub const FLUSH_AT: usize = 64;

/// Default poll slice for abortable GPU waits when a [`CancelPoll`] is armed.
/// Keeps cancellation latency bounded without busy-spinning.
pub const DEFAULT_CHUNK_WAIT: std::time::Duration = std::time::Duration::from_millis(25);

/// Default maximum dispatches per command-buffer batch while a [`CancelPoll`]
/// is armed (outside the trainer commit phase). Submitting bounded chunks lets
/// cancellation land between batches and keeps in-flight GPU work short so
/// context teardown drains promptly.
pub const DEFAULT_CHUNK_DISPATCHES: usize = 16;

/// Cooperative cancellation poll installed on a [`WgpuContext`] for the
/// duration of a cancellable call. Returning `Err(msg)` aborts chunked
/// dispatch recording and abortable GPU wait loops.
pub type CancelPoll = Arc<dyn Fn() -> Result<(), String> + Send + Sync>;

/// Live contexts in this process, weakly held for [`process_memory_stats`].
static LIVE_CONTEXTS: Mutex<Vec<Weak<Inner>>> = Mutex::new(Vec::new());

/// Process-wide wgpu device memory and parked-drop telemetry.
///
/// Uses `try_lock` on the live-context registry so calling this from an
/// allocator or telemetry hook can never deadlock. Reports GPU driver
/// allocations (`AllocatorReport::total_reserved_bytes`, falling back to
/// tracked resident device bytes when the HAL keeps no report) and excludes
/// Rust host staging allocations already counted by `gusset::Counting`.
pub fn process_memory_stats() -> crate::WgpuProcessMemory {
    let parked_drops = drop_stats().parked;
    let contexts: Vec<Arc<Inner>> = match LIVE_CONTEXTS.try_lock() {
        Ok(mut registry) => {
            registry.retain(|w| w.strong_count() > 0);
            registry.iter().filter_map(Weak::upgrade).collect()
        }
        Err(_) => {
            return crate::WgpuProcessMemory {
                device_live_bytes: 0,
                unified_device_bytes: 0,
                parked_drops,
            };
        }
    };
    let mut device_live_bytes = 0u64;
    let mut unified_device_bytes = 0u64;
    for inner in contexts {
        let bytes = match inner.device.generate_allocator_report() {
            Some(r) => r.total_reserved_bytes,
            None => inner
                .counters
                .resident_bytes
                .load(Ordering::Relaxed)
                .saturating_add(inner.pool.try_lock().map_or(0, |p| p.bytes)),
        };
        device_live_bytes = device_live_bytes.saturating_add(bytes);
        if matches!(
            inner.device_type,
            wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::Cpu
        ) {
            unified_device_bytes = unified_device_bytes.saturating_add(bytes);
        }
    }
    crate::WgpuProcessMemory {
        device_live_bytes,
        unified_device_bytes,
        parked_drops,
    }
}

/// Probe native VRAM capacity/budget from the underlying wgpu HAL adapter.
/// Returns `None` on platforms without Vulkan or DXGI budget support.
#[cfg(all(
    not(target_arch = "wasm32"),
    not(any(target_os = "macos", target_os = "ios"))
))]
fn probe_vulkan_capacity(adapter: &wgpu::Adapter) -> Option<u64> {
    use ash::vk;
    // SAFETY: Read-only Vulkan physical-device memory queries performed while
    // holding `as_hal`'s guard; the guard is dropped before returning.
    #[allow(unsafe_code)]
    unsafe {
        let hal_adapter = adapter.as_hal::<wgpu::hal::api::Vulkan>()?;
        let phd = hal_adapter.raw_physical_device();
        let instance = hal_adapter.shared_instance().raw_instance();
        let has_budget = hal_adapter
            .physical_device_capabilities()
            .supports_extension(ash::ext::memory_budget::NAME);

        if has_budget {
            let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut props2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
            instance.get_physical_device_memory_properties2(phd, &mut props2);
            let mem = &props2.memory_properties;
            let count = (mem.memory_heap_count as usize).min(mem.memory_heaps.len());
            let mut device_local_total = 0u64;
            let mut any_total = 0u64;
            for i in 0..count {
                let heap = mem.memory_heaps[i];
                let bytes = if budget.heap_budget[i] > 0 {
                    budget.heap_budget[i]
                } else {
                    heap.size
                };
                any_total = any_total.saturating_add(bytes);
                if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                    device_local_total = device_local_total.saturating_add(bytes);
                }
            }
            let total = if device_local_total > 0 {
                device_local_total
            } else {
                any_total
            };
            return (total > 0).then_some(total);
        }

        let mem = instance.get_physical_device_memory_properties(phd);
        let count = (mem.memory_heap_count as usize).min(mem.memory_heaps.len());
        let mut device_local_total = 0u64;
        for heap in mem.memory_heaps.iter().take(count) {
            if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                device_local_total = device_local_total.saturating_add(heap.size);
            }
        }
        (device_local_total > 0).then_some(device_local_total)
    }
}

#[cfg(target_os = "windows")]
fn probe_dxgi_capacity(adapter: &wgpu::Adapter) -> Option<u64> {
    use windows::Win32::Graphics::Dxgi::{
        DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO,
    };
    // SAFETY: Read-only DXGI adapter queries performed while holding `as_hal`'s guard.
    #[allow(unsafe_code)]
    unsafe {
        let hal_adapter = adapter.as_hal::<wgpu::hal::api::Dx12>()?;
        let dxgi = hal_adapter.raw_adapter();
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        if dxgi
            .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info)
            .is_ok()
            && info.Budget > 0
        {
            return Some(info.Budget);
        }
        if let Ok(desc) = dxgi.GetDesc1() {
            let bytes = desc.DedicatedVideoMemory as u64;
            if bytes > 0 {
                return Some(bytes);
            }
            let shared = desc.SharedSystemMemory as u64;
            if shared > 0 {
                return Some(shared);
            }
        }
        None
    }
}

fn probe_adapter_capacity(adapter: &wgpu::Adapter) -> Option<u64> {
    #[cfg(all(
        not(target_arch = "wasm32"),
        not(any(target_os = "macos", target_os = "ios"))
    ))]
    if let Some(bytes) = probe_vulkan_capacity(adapter) {
        return Some(bytes);
    }
    #[cfg(target_os = "windows")]
    if let Some(bytes) = probe_dxgi_capacity(adapter) {
        return Some(bytes);
    }
    let _ = adapter;
    None
}

/// Pending scratch bytes that submit the recorder beside [`FLUSH_AT`].
/// `u64::MAX` leaves the common path alone: a call the budget cannot carry
/// beside scratch already held still submits and retries once. Lower it
/// through [`WgpuContext::set_scratch_flush_at`] to submit earlier. The
/// [`FLUSH_AT`] sweep itself stays on ft-2c183b71.
pub const SCRATCH_FLUSH_AT: u64 = u64::MAX;

/// Bytes of one dispatch's parameter words: sixteen `u32`.
const PARAM_BYTES: u64 = 64;

/// Dispatches whose parameter words one submission's ring holds, at most:
/// fewer on a device whose `max_buffer_size` cannot hold that many slots. A
/// job that would pass the ring submits what is already recorded and goes on
/// in a new encoder.
pub const PARAM_SLOTS: usize = 1024;

/// Bind groups the cache keeps. At the cap the cache is emptied and refills
/// from the next dispatches.
pub const BIND_CACHE_CAP: usize = 4096;

/// Bytes of idle `MAP_READ` staging buffers kept for later reads. Like the
/// pool, it is not charged to a [`Budget`]; [`WgpuContext::trim_pool`]
/// releases it, and the probe reports it with the pool cap.
pub const STAGING_CACHE_BYTES: u64 = 64 << 20;

/// Largest staging buffer one read uses. A staging buffer is a power of two
/// holding the span and 16 fault bytes, so a longer read (or one past what
/// the device's `max_buffer_size` allows, `read_piece`) is copied out in
/// pieces, one submission and wait each. A read in flight holds one staging
/// buffer of at most this size, uncharged; half of [`STAGING_CACHE_BYTES`],
/// so the cache keeps two.
pub const READ_STAGING_BYTES: u64 = 32 << 20;

/// Smallest staging buffer: reads of up to this many bytes share a size.
const STAGING_MIN_BYTES: u64 = 256;

/// Host bytes an upload encodes at a time into the device mapping.
const UPLOAD_PIECE_BYTES: usize = 64 << 10;

/// How long dropping the last handle on a context waits for its queue to go
/// idle before it lets a background thread finish the drop (see
/// [`WgpuContext::set_drop_wait`]).
pub const DROP_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

/// Bytes of freed buffers the pool keeps for reuse. Larger frees go back to
/// wgpu. Pooled memory is not live tensor memory and is not charged to a
/// [`Budget`]; [`WgpuContext::trim_pool`] releases it, and an allocation the
/// device refuses for want of memory releases it before its one retry. The
/// probe ([`WgpuContext::memory`]) reports this cap to the plan, which sets
/// it aside from the device's room.
pub const POOL_CAP_BYTES: u64 = 512 << 20;

/// Parked context drops allowed at once: drops that returned before the
/// GPU finished, so their thread still holds the queue, the device, that
/// device's memory and itself (`Inner`'s `Drop`). At this many,
/// [`WgpuContext::open`] refuses a new context rather than park another, so
/// what timed-out drops hold is bounded; [`drop_stats`] reports them. A drop
/// that finishes within its wait never parks and never counts.
pub const MAX_PARKED_DROPS: usize = 4;

/// Drops parked now: each is decremented when its thread has released
/// everything.
static DROPS_PARKED: AtomicUsize = AtomicUsize::new(0);
/// Drops that returned before the GPU finished, since the process started.
static DROPS_TIMED_OUT: AtomicU64 = AtomicU64::new(0);

/// A drop's thread is still releasing; its drop still waits.
const DROP_RUNNING: u8 = 0;
/// The drop returned first: the thread is parked and counted.
const DROP_PARKED: u8 = 1;
/// The thread has released everything.
const DROP_DONE: u8 = 2;

/// What context drops hold in this process ([`drop_stats`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DropStats {
    /// Drops parked now, each holding a queue, a device, its memory and a
    /// thread until its GPU work finishes. Opens stop at
    /// [`MAX_PARKED_DROPS`]; contexts already open when that was reached can
    /// still park, so this is at most that plus the contexts alive then.
    pub parked: usize,
    /// Drops that returned before the GPU had finished, ever.
    pub timed_out: u64,
}

/// The process's parked context drops, and how many drops ever timed out.
pub fn drop_stats() -> DropStats {
    DropStats {
        parked: DROPS_PARKED.load(Ordering::Acquire),
        timed_out: DROPS_TIMED_OUT.load(Ordering::Relaxed),
    }
}

/// Whether a new context may open while `parked` drops still hold their
/// devices.
fn admit_open(parked: usize) -> Result<(), DeviceError> {
    if parked >= MAX_PARKED_DROPS {
        return Err(DeviceError::Capacity {
            kind: Device::Vulkan,
            detail: format!(
                "{parked} freed wgpu contexts are still waiting for their GPU work and \
                 each holds its device and memory (at most {MAX_PARKED_DROPS}); retry once \
                 that work finishes"
            ),
        });
    }
    Ok(())
}

/// The drop's side, once its wait ran out: count the drop as parked unless
/// its thread has already finished. The count goes up before the state
/// moves, so the thread's uncount ([`reap`]) can only follow it and the
/// count never wraps below zero; a drop whose thread won the race takes its
/// count back. Between the two steps the count may read one high, never low.
fn park(state: &AtomicU8, parked: &AtomicUsize) -> bool {
    parked.fetch_add(1, Ordering::AcqRel);
    let won = state
        .compare_exchange(
            DROP_RUNNING,
            DROP_PARKED,
            Ordering::AcqRel,
            Ordering::Acquire,
        )
        .is_ok();
    if !won {
        parked.fetch_sub(1, Ordering::AcqRel);
    }
    won
}

/// The thread's side, once it has released everything: done, and uncounted
/// if its drop had parked it.
fn reap(state: &AtomicU8, parked: &AtomicUsize) {
    if state.swap(DROP_DONE, Ordering::AcqRel) == DROP_PARKED {
        parked.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Reaps a drop's thread when it ends, panicking or not.
struct Reaped(Arc<AtomicU8>);

impl Drop for Reaped {
    fn drop(&mut self) {
        reap(&self.0, &DROPS_PARKED);
    }
}

/// Distinct sizes the free list may remember. A byte cap alone still allows
/// one tiny buffer per size until the map holds millions of keys.
pub const POOL_MAX_KEYS: usize = 64;

/// Largest element count one binding may hold. Kernel index arithmetic is
/// `u32`, and the folded grid can overshoot the length by one row of groups.
pub const MAX_ELEMENTS: usize = (1 << 31) - 1;

/// Set to exactly `1` to let [`WgpuContext::open`] take a CPU adapter
/// (lavapipe, SwiftShader). For GPU-less CI only; unset, or any other
/// value, refuses one.
pub const ALLOW_CPU_ADAPTER_ENV: &str = "OJAS_WGPU_ALLOW_CPU_ADAPTER";

/// Storage usage of every tensor and scratch buffer.
pub(crate) fn storage_usage() -> wgpu::BufferUsages {
    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST
}

/// Ops the fault words can name: a 224-bit mask across words 0..=6. A fault
/// id is an op index + 1, so ids run 1..=`FAULT_OPS`; 0 reports nothing.
pub(crate) const FAULT_OPS: u32 = 224;

/// High bit set on `fault[7]` (`first`) when the first faulting op reported a
/// domain / range violation (`OjasError::OutOfRange`) rather than `NonFinite`.
pub(crate) const FAULT_RANGE_BIT: u32 = 0x8000_0000;

/// 224-bit op fault mask stored across words 0..=6 of the 8-word hold slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FaultMask(pub(crate) [u32; 7]);

impl FaultMask {
    pub(crate) const ZERO: Self = Self([0; 7]);
    #[cfg(test)]
    pub(crate) const ALL: Self = Self([u32::MAX; 7]);

    pub(crate) fn from_words(words: [u32; 7]) -> Self {
        Self(words)
    }

    pub(crate) fn bit(id: u32) -> Self {
        debug_assert!((1..=FAULT_OPS).contains(&id));
        let idx = (id - 1) as usize;
        let mut w = [0u32; 7];
        w[idx / 32] = 1u32 << (idx % 32);
        Self(w)
    }

    #[cfg(test)]
    pub(crate) fn from_low_u64(v: u64) -> Self {
        Self([v as u32, (v >> 32) as u32, 0, 0, 0, 0, 0])
    }

    #[cfg(test)]
    pub(crate) fn low_bits(count: u32) -> Self {
        let mut m = Self::ZERO;
        for id in 1..=count {
            m |= Self::bit(id);
        }
        m
    }

    pub(crate) fn is_empty(self) -> bool {
        self.0 == [0; 7]
    }

    #[cfg(test)]
    pub(crate) fn contains_bit(self, id: u32) -> bool {
        if !(1..=FAULT_OPS).contains(&id) {
            return false;
        }
        let idx = (id - 1) as usize;
        (self.0[idx / 32] & (1u32 << (idx % 32))) != 0
    }

    pub(crate) fn trailing_zeros(self) -> u32 {
        for (i, &w) in self.0.iter().enumerate() {
            if w != 0 {
                return (i as u32) * 32 + w.trailing_zeros();
            }
        }
        FAULT_OPS
    }

    #[cfg(test)]
    pub(crate) fn count_ones(self) -> u32 {
        self.0.iter().map(|w| w.count_ones()).sum()
    }
}

impl std::ops::BitOr for FaultMask {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        let mut out = [0u32; 7];
        for i in 0..7 {
            out[i] = self.0[i] | rhs.0[i];
        }
        Self(out)
    }
}

impl std::ops::BitOrAssign for FaultMask {
    fn bitor_assign(&mut self, rhs: Self) {
        for i in 0..7 {
            self.0[i] |= rhs.0[i];
        }
    }
}

impl std::ops::BitAnd for FaultMask {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self {
        let mut out = [0u32; 7];
        for i in 0..7 {
            out[i] = self.0[i] & rhs.0[i];
        }
        Self(out)
    }
}

impl std::ops::Not for FaultMask {
    type Output = Self;
    fn not(self) -> Self {
        let mut out = [0u32; 7];
        for i in 0..7 {
            out[i] = !self.0[i];
        }
        Self(out)
    }
}

impl std::fmt::LowerHex for FaultMask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if f.alternate() {
            f.write_str("0x")?;
        }
        for w in self.0.iter().rev() {
            write!(f, "{w:08x}")?;
        }
        Ok(())
    }
}

const FAULT_HOLD: Kernel = Kernel {
    module: WgslModule::Fault,
    entry: "fault_hold",
    slots: &[Slot::W(2)],
};

/// Hold slots of the device's `held` words: reads in flight at once, plus
/// the orphans a failed read left. A reader that finds none free waits.
pub(crate) const HOLD_SLOTS: u32 = 64;

/// How long a read waits for a hold slot when all [`HOLD_SLOTS`] are leased.
const HOLD_WAIT: std::time::Duration = std::time::Duration::from_secs(120);

/// Bytes of one hold slot: seven mask words (0..=6) and the first-op word (7).
pub(crate) const HOLD_SLOT_BYTES: u64 = 32;

/// Orphan slots one `fault_hold` folds in: the parameter words 2..=14
/// (`HOLD_ORPHANS` in `fault.wgsl`).
const HOLD_ORPHANS: usize = 13;

/// One storage binding of a kernel, numbered from 2. `R` is read-only.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Slot {
    R(u32),
    W(u32),
}

/// A WGSL entry point plus the storage bindings it uses, in bind order.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Kernel {
    pub module: WgslModule,
    pub entry: &'static str,
    pub slots: &'static [Slot],
}

pub(crate) struct Pipe {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

/// Counters since the context opened. `pool_hits` counts allocations served
/// from freed buffers; `alloc_retries` counts allocations the device
/// refused for want of memory and that were tried again after the pool was
/// released; `uploads` are host-to-device copies.
///
/// The fixed cost of a dispatch: `scope_pops` counts every blocking
/// error-scope pop (a buffer creation, a bind group the cache missed, a
/// shader or pipeline compile); `bind_groups` the bind groups created and
/// `bind_hits` the dispatches the cache served; `staging_creates` the
/// `MAP_READ` buffers created for reads; `offset_copies` the operands
/// compacted into scratch because their byte offset cannot be bound in
/// place.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    /// Compiles (`compiles`).
    pub compiles: u64,
    /// Pool hits (`pool_hits`).
    pub pool_hits: u64,
    /// Alloc retries (`alloc_retries`).
    pub alloc_retries: u64,
    /// Submits (`submits`).
    pub submits: u64,
    /// Dispatches (`dispatches`).
    pub dispatches: u64,
    /// Uploads (`uploads`).
    pub uploads: u64,
    /// Upload bytes (`upload_bytes`).
    pub upload_bytes: u64,
    /// Reads (`reads`).
    pub reads: u64,
    /// Read bytes (`read_bytes`).
    pub read_bytes: u64,
    /// Scope pops (`scope_pops`).
    pub scope_pops: u64,
    /// Bind groups (`bind_groups`).
    pub bind_groups: u64,
    /// Bind hits (`bind_hits`).
    pub bind_hits: u64,
    /// Staging creates (`staging_creates`).
    pub staging_creates: u64,
    /// Offset copies (`offset_copies`).
    pub offset_copies: u64,
}

#[derive(Default)]
struct Counters {
    /// Bytes of [`WgpuBuffer`]s handed out and not yet dropped.
    resident_bytes: AtomicU64,
    compiles: AtomicU64,
    pool_hits: AtomicU64,
    alloc_retries: AtomicU64,
    submits: AtomicU64,
    dispatches: AtomicU64,
    uploads: AtomicU64,
    upload_bytes: AtomicU64,
    reads: AtomicU64,
    read_bytes: AtomicU64,
    scope_pops: AtomicU64,
    bind_groups: AtomicU64,
    bind_hits: AtomicU64,
    staging_creates: AtomicU64,
    offset_copies: AtomicU64,
}

#[derive(Default)]
struct Pool {
    free: HashMap<u64, Vec<wgpu::Buffer>>,
    bytes: u64,
}

/// Scratch memory held until its commands are submitted. The reservation
/// charges the budget for that long.
pub(crate) struct Scratch {
    buf: wgpu::Buffer,
    bytes: u64,
    _charge: Reservation,
}

#[derive(Default)]
struct Recorder {
    encoder: Option<wgpu::CommandEncoder>,
    scratch: Vec<Scratch>,
    /// Bytes in `scratch`. One call's figure is what
    /// [`ojas_core::BackendCore::optimizer_scratch_bytes`] bounds; a later call
    /// that cannot reserve beside this submits and retries once.
    scratch_bytes: u64,
    dispatches: usize,
    /// Host copy of the parameter ring's slots for the open encoder, written
    /// to the device just before it is submitted.
    params: Vec<u8>,
    /// Slots of `params` the open encoder's dispatches use.
    slots: usize,
}

impl Recorder {
    /// The next parameter slot, holding `words`: its byte offset in the
    /// ring. The caller has checked that a slot is free.
    fn slot(&mut self, words: &[u32; 16], stride: u64) -> u32 {
        put_slot(&mut self.params, &mut self.slots, words, stride)
    }

    fn note_scratch(&mut self) {
        self.scratch_bytes = self
            .scratch
            .iter()
            .fold(0u64, |n, s| n.saturating_add(s.bytes));
    }
}

/// Write `words` to slot `*slots` of the ring's host copy `params` and take
/// the slot: its byte offset. Free-standing so a caller can hold the
/// recorder's encoder while it fills slots.
fn put_slot(params: &mut Vec<u8>, slots: &mut usize, words: &[u32; 16], stride: u64) -> u32 {
    let at = *slots * stride as usize;
    if params.len() < at + stride as usize {
        params.resize(at + stride as usize, 0);
    }
    let (dst, _) = params[at..at + PARAM_BYTES as usize].as_chunks_mut::<4>();
    for (d, w) in dst.iter_mut().zip(words) {
        *d = w.to_le_bytes();
    }
    *slots += 1;
    at as u32
}

/// A storage binding: a whole buffer, or a range of one.
pub(crate) trait Binding {
    fn buffer(&self) -> &wgpu::Buffer;
    /// Byte offset and length of the bound range.
    fn range(&self) -> (u64, u64);
}

impl Binding for wgpu::Buffer {
    fn buffer(&self) -> &wgpu::Buffer {
        self
    }

    fn range(&self) -> (u64, u64) {
        (0, self.size())
    }
}

/// `size` bytes at byte `offset` of a buffer, bound in place: a tensor view
/// that does not start at byte 0.
#[derive(Clone, Debug)]
pub(crate) struct View {
    buf: wgpu::Buffer,
    offset: u64,
    size: u64,
}

impl View {
    /// `size` bytes at byte `offset` of `buf`; `offset` meets the device's
    /// storage-offset alignment.
    pub(crate) fn at(buf: &wgpu::Buffer, offset: u64, size: u64) -> Self {
        Self {
            buf: buf.clone(),
            offset,
            size,
        }
    }

    pub(crate) fn whole(buf: &wgpu::Buffer) -> Self {
        Self {
            buf: buf.clone(),
            offset: 0,
            size: buf.size(),
        }
    }
}

impl Binding for View {
    fn buffer(&self) -> &wgpu::Buffer {
        &self.buf
    }

    fn range(&self) -> (u64, u64) {
        (self.offset, self.size)
    }
}

/// What a cached bind group binds: the kernel, the fault words at binding
/// 1, and each storage slot's buffer and byte range. The parameter ring is
/// the same for every key and is bound at a dynamic offset.
#[derive(Clone, PartialEq, Eq, Hash)]
struct BindKey {
    kernel: (WgslModule, &'static str),
    fault: wgpu::Buffer,
    bufs: Vec<(wgpu::Buffer, u64, u64)>,
}

impl BindKey {
    fn buffers(&self) -> impl Iterator<Item = &wgpu::Buffer> {
        std::iter::once(&self.fault).chain(self.bufs.iter().map(|(b, _, _)| b))
    }
}

/// Bind groups by [`BindKey`], with every key that binds a buffer indexed by
/// that buffer. A cached group holds its buffers alive, so a buffer that
/// leaves the pool for good is forgotten here at once
/// ([`BindCache::forget`]); otherwise the cache would keep freed device
/// memory. The context's own fault words live as long as the context and
/// are not indexed.
#[derive(Default)]
struct BindCache {
    groups: HashMap<BindKey, wgpu::BindGroup>,
    by_buf: HashMap<wgpu::Buffer, Vec<BindKey>>,
}

impl BindCache {
    fn insert(&mut self, key: BindKey, group: wgpu::BindGroup, permanent: &[&wgpu::Buffer]) {
        if self.groups.len() >= BIND_CACHE_CAP {
            self.clear();
        }
        let mut seen: Vec<&wgpu::Buffer> = Vec::with_capacity(key.bufs.len() + 1);
        for b in key.buffers() {
            if permanent.contains(&b) || seen.contains(&b) {
                continue;
            }
            seen.push(b);
            self.by_buf.entry(b.clone()).or_default().push(key.clone());
        }
        self.groups.insert(key, group);
    }

    /// Drop every cached group that binds `buf`.
    fn forget(&mut self, buf: &wgpu::Buffer) {
        let Some(keys) = self.by_buf.remove(buf) else {
            return;
        };
        for key in keys {
            if self.groups.remove(&key).is_none() {
                continue;
            }
            for other in key.buffers() {
                if other == buf {
                    continue;
                }
                if let Some(list) = self.by_buf.get_mut(other) {
                    list.retain(|k| k != &key);
                    if list.is_empty() {
                        self.by_buf.remove(other);
                    }
                }
            }
        }
    }

    fn clear(&mut self) {
        self.groups.clear();
        self.by_buf.clear();
    }
}

/// Idle `MAP_READ` staging buffers, each a power-of-two size of at least
/// [`STAGING_MIN_BYTES`], at most [`STAGING_CACHE_BYTES`] in all.
#[derive(Default)]
struct StagingCache {
    free: Vec<wgpu::Buffer>,
    bytes: u64,
}

pub(crate) struct Inner {
    device: wgpu::Device,
    /// `Some` for the context's whole life: only [`Inner`]'s `Drop` takes it,
    /// to drop it off the caller's thread.
    queue: Option<wgpu::Queue>,
    /// [`DROP_WAIT`] unless a test changed it, in milliseconds.
    drop_wait_ms: AtomicU64,
    limits: wgpu::Limits,
    device_type: wgpu::DeviceType,
    capacity_bytes: Option<u64>,
    adapter_name: String,
    hal: String,
    vendor: String,
    /// True only when the `coop-matrix` feature is enabled and the adapter
    /// opened with `Features::EXPERIMENTAL_COOPERATIVE_MATRIX` and an 8x8x8 f32
    /// configuration.
    coop_matrix_f32_8x8: bool,
    modules: Mutex<HashMap<WgslModule, wgpu::ShaderModule>>,
    pipelines: Mutex<HashMap<(WgslModule, &'static str), Arc<Pipe>>>,
    pool: Mutex<Pool>,
    rec: Mutex<Recorder>,
    /// The parameter ring: `param_slots` slots of `param_stride` bytes,
    /// bound at binding 0 of every dispatch at its slot's offset.
    params: wgpu::Buffer,
    param_stride: u64,
    /// Slots of the ring ([`ring_slots`]): at most [`PARAM_SLOTS`].
    param_slots: usize,
    binds: Mutex<BindCache>,
    staging: Mutex<StagingCache>,
    /// Dispatches recorded before a submit without a read: [`FLUSH_AT`]
    /// unless a benchmark changed it ([`WgpuContext::set_flush_at`]).
    flush_at: AtomicUsize,
    /// Pending scratch bytes that force a submit beside [`FLUSH_AT`].
    /// [`SCRATCH_FLUSH_AT`] (`u64::MAX`) leaves that to a budget refusal.
    scratch_flush_at: AtomicU64,
    /// Optional cooperative cancel poll armed for the active call.
    cancel_poll: Mutex<Option<CancelPoll>>,
    /// True while inside an atomic trainer commit phase (`adamw_step`,
    /// `muon_ns5_step`, and the trainer's closing `sync`/`download`).
    in_commit_phase: AtomicBool,
    /// Poll slice in milliseconds for abortable GPU waits.
    chunk_wait_ms: AtomicU64,
    /// Maximum dispatches per submitted command batch while cancel is armed.
    chunk_dispatches: AtomicUsize,
    /// Live fault words, written by kernels: 0 and 1 the op mask (ops 0..31,
    /// then 32..63), 2 the first op + 1.
    fault: wgpu::Buffer,
    /// [`HOLD_SLOTS`] hold slots of [`HOLD_SLOT_BYTES`]: the faults a read
    /// moved out of `fault` and the host has not yet observed.
    held: wgpu::Buffer,
    slots: HoldSlots,
    hold: Mutex<Option<(Arc<Pipe>, wgpu::BindGroup)>>,
    faults: Faults,
    errors: Arc<Mutex<ErrorQueue>>,
    /// Set by the device-lost callback and never cleared: loss is permanent.
    lost: Arc<Mutex<Option<String>>>,
    counters: Counters,
    /// Test seam: the next [`WgpuContext::read`] fails after its submission
    /// completes, before the host sees the copied bytes.
    #[cfg(test)]
    fail_next_read: std::sync::atomic::AtomicBool,
    /// Test seam: reads left before the one that fails (see
    /// [`WgpuContext::fail_read_after`]); 0 when none is armed.
    #[cfg(test)]
    fail_countdown: AtomicU32,
    /// Test seam: this many next buffer creations fail as out of memory.
    #[cfg(test)]
    fail_allocs: AtomicU32,
    /// Test seam: raw `(bits, first)` pairs a read copied out of the device
    /// whose mask and first op disagree (ft-84e2b74e), counted before
    /// [`normalize_fault_words`] repairs them.
    #[cfg(test)]
    torn_pairs: AtomicU64,
}

impl Inner {
    fn queue(&self) -> &wgpu::Queue {
        // Taken only in `Drop`, when no `&Inner` can exist any more.
        self.queue
            .as_ref()
            .expect("the queue is present until the context drops")
    }
}

/// wgpu's `Queue` drop waits for the queue to go idle with no timeout
/// (wgpu-core-30.0.1 `device/queue.rs:281`; on Metal a committed empty
/// command buffer and `waitUntilCompleted`, wgpu-hal-30.0.1
/// `src/metal/mod.rs:832-837`). With work in flight, or a GPU shared with
/// a long job of another process, that wait has no bound, and it runs on
/// whichever thread drops the last handle: for the C ABI, the caller of the
/// session free.
///
/// The queue is not the only drop that can wait. On Mesa's llvmpipe
/// (lavapipe), with 64 GEMMs in flight, the queue wait timed out at 300 ms
/// and then dropping the pipeline cache here did not finish within the
/// test's 1 s limit (`tests/drop.rs`): the pipelines those GEMMs use are
/// destroyed only once their work is done, and the driver waits for it.
///
/// So the queue and every other GPU object this context owns (pipelines,
/// shader modules, pooled buffers, the open encoder and its scratch, the
/// held bind group, the bind group and staging caches, and handles to the
/// device, the parameter ring and the fault buffers) move
/// to a thread of their own. That thread drops the queue first, which waits
/// for the GPU, then the rest. This drop waits for it at most
/// [`WgpuContext::set_drop_wait`] (default [`DROP_WAIT`]) and then drops
/// only the context's remaining handles to the device and the fault
/// buffers, which the thread still holds, so nothing is destroyed here. If
/// the GPU has not finished by then, the thread finishes the drop when the
/// GPU does: until then those objects, their GPU memory and one parked
/// thread stay alive, and if the GPU never finishes they are released only
/// at process exit. If the thread cannot be spawned, everything is dropped
/// here, unbounded, as before.
///
/// That hold is bounded, counted and reported: a drop that returns first
/// counts in [`DropStats::timed_out`] and, until its thread has released
/// everything, in [`DropStats::parked`]; [`WgpuContext::open`] refuses
/// while [`MAX_PARKED_DROPS`] are parked. The handoff is one atomic state
/// the drop and its thread race on ([`park`], [`reap`]): whichever moves it
/// off "running" first decides, so a thread that finishes at the deadline
/// stays uncounted and a parked one is uncounted exactly once. The count is
/// raised before the state moves, so while the two race it can read one
/// high (a refusal one drop early), never wrap.
impl Drop for Inner {
    fn drop(&mut self) {
        let Some(queue) = self.queue.take() else {
            return;
        };
        // Discard any unsubmitted command encoder before tearing down the
        // queue so cancelled batches never linger or get submitted at drop.
        let mut rec = std::mem::take(&mut *lock(&self.rec));
        rec.encoder = None;
        let rest = (
            (self.device.clone(), self.params.clone()),
            self.fault.clone(),
            self.held.clone(),
            std::mem::take(&mut *lock(&self.modules)),
            std::mem::take(&mut *lock(&self.pipelines)),
            std::mem::take(&mut *lock(&self.pool)),
            rec,
            lock(&self.hold).take(),
            (
                std::mem::take(&mut *lock(&self.binds)),
                std::mem::take(&mut *lock(&self.staging)),
            ),
        );
        let wait = std::time::Duration::from_millis(self.drop_wait_ms.load(Ordering::Relaxed));
        let (done, finished) = std::sync::mpsc::channel::<()>();
        let state = Arc::new(AtomicU8::new(DROP_RUNNING));
        let reaped = Reaped(Arc::clone(&state));
        let reaper = std::thread::Builder::new()
            .name("ojas-wgpu-queue-drop".to_string())
            .spawn(move || {
                drop(queue);
                drop(rest);
                // Released: done, and uncounted if it had parked.
                drop(reaped);
                // The receiver may have given up waiting; nothing to report.
                let _gone = done.send(());
            });
        // A spawn failure drops the closure and everything it held here,
        // and the state is done before anything could count it.
        if reaper.is_ok() && finished.recv_timeout(wait).is_err() && park(&state, &DROPS_PARKED) {
            // The drop is left to the thread, as documented above.
            DROPS_TIMED_OUT.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Persistent portable GPU context. Clones share the device, caches and pool.
#[derive(Clone)]
pub struct WgpuContext {
    inner: Arc<Inner>,
}

/// Whether `size` bytes of a freed buffer may join the free list.
///
/// A new size is refused once [`POOL_MAX_KEYS`] distinct sizes are stored,
/// even when the byte cap would still allow it.
fn pool_accepts(existing_key: bool, key_count: usize, pooled_bytes: u64, size: u64) -> bool {
    if size == 0 || size > POOL_CAP_BYTES {
        return false;
    }
    if pooled_bytes.saturating_add(size) > POOL_CAP_BYTES {
        return false;
    }
    existing_key || key_count < POOL_MAX_KEYS
}

/// Whether an adapter of `kind` may be opened. A CPU adapter needs the
/// explicit opt-in value `1`; anything else, or no value, refuses it.
fn admits_adapter(kind: wgpu::DeviceType, opt_in: Option<&str>) -> bool {
    kind != wgpu::DeviceType::Cpu || opt_in == Some("1")
}

/// Uncaptured wgpu errors whose text is kept.
const UNCAPTURED_CAP: usize = 16;

/// Bytes kept of one uncaptured-error message before the cut marker; a longer
/// one is cut there and marked, so the record is bounded in bytes as well as
/// in count: a kept message is at most this plus [`UNCAPTURED_MARKER_BYTES`].
const UNCAPTURED_MSG_BYTES: usize = 4096;

/// Upper bound on the cut marker (`... [truncated, N bytes]`, N a `usize`).
#[cfg(test)]
const UNCAPTURED_MARKER_BYTES: usize = 64;

/// The uncaptured-error record of a context. Sticky: an error is never
/// removed, so every later check on every thread and clone reports it until
/// the context is reopened, as for the device-lost record. The cap bounds
/// the record: at most [`UNCAPTURED_CAP`] messages are kept, each at most
/// [`UNCAPTURED_MSG_BYTES`] bytes plus a cut marker of at most
/// [`UNCAPTURED_MARKER_BYTES`], and an error past the count cap is counted
/// and reported as a number, its text discarded.
#[derive(Default)]
struct ErrorQueue {
    msgs: Vec<String>,
    dropped: u64,
}

impl ErrorQueue {
    fn push(&mut self, mut msg: String) {
        if self.msgs.len() >= UNCAPTURED_CAP {
            self.dropped = self.dropped.saturating_add(1);
            return;
        }
        if msg.len() > UNCAPTURED_MSG_BYTES {
            let total = msg.len();
            let mut cut = UNCAPTURED_MSG_BYTES;
            while !msg.is_char_boundary(cut) {
                cut -= 1;
            }
            msg.truncate(cut);
            msg.push_str(&format!("... [truncated, {total} bytes]"));
        }
        self.msgs.push(msg);
    }

    /// Every message kept, then a line naming how many were dropped; empty
    /// when no error was ever recorded. Does not clear anything.
    fn report(&self) -> Vec<String> {
        let mut out = self.msgs.clone();
        if self.dropped > 0 {
            out.push(format!(
                "and {} more uncaptured errors dropped",
                self.dropped
            ));
        }
        out
    }
}

/// A fault pair as the host reports it: the op mask and the first op (+ 1),
/// consistent with each other. The device writes the two in separate words
/// of one copy and a read can catch them torn, so a first op whose bit is
/// absent from the mask (including a mask of 0) gets its bit added, and a
/// mask with no first op names its lowest bit, as `WgpuBackend::faults`
/// does. Fails closed: anything non-zero stays reported. A first op past
/// the mask (a corrupted word) is kept as it is, for the caller to refuse.
/// The words released to the device are the raw ones, not these.
fn normalize_fault_words(bits: FaultMask, first: u32) -> (FaultMask, u32) {
    let op_id = first & !FAULT_RANGE_BIT;
    match op_id {
        0 if first == 0 && bits.is_empty() => (FaultMask::ZERO, 0),
        0 if first == 0 => (bits, bits.trailing_zeros() + 1),
        1..=FAULT_OPS => (bits | FaultMask::bit(op_id), first),
        _ => (bits, first),
    }
}

/// Faults a read saw that its caller could not be handed: the shared pair of
/// the boundaries that return only bytes (`DeviceBuffer::read_bytes`, the
/// public [`WgpuContext::sync`]) and of a read that failed after it observed
/// them. The next `sync`, `download`, `clip_grad_norm` or `adamw_step` on
/// any thread takes it, once. The pair lives under one mutex, so a taker
/// never sees half of a record.
#[derive(Default)]
struct Faults {
    pending: Mutex<(FaultMask, u32)>,
}

impl Faults {
    fn record(&self, bits: FaultMask, first: u32) {
        let mut pending = lock(&self.pending);
        pending.0 |= bits;
        if pending.1 == 0 {
            pending.1 = first;
        }
    }

    fn take(&self) -> (FaultMask, u32) {
        std::mem::take(&mut *lock(&self.pending))
    }
}

/// A raw device pair whose halves disagree: a first op with no bit in the
/// mask, a mask with no first op, or a first op past the mask.
#[cfg(test)]
fn raw_pair_is_torn(bits: FaultMask, first: u32) -> bool {
    let op_id = first & !FAULT_RANGE_BIT;
    match op_id {
        0 => first != 0 || !bits.is_empty(),
        1..=FAULT_OPS => !bits.contains_bit(op_id),
        _ => true,
    }
}

/// Which of the device's hold slots a read may use, and which hold a pair no
/// host has seen. A read leases one slot ([`HoldSlots::lease`]); the lease
/// frees it once the host has seen the copy, and keeps it as an orphan when
/// the read ends any earlier after its hold was recorded, including by a
/// panic, so a fault is never dropped by an unwinding reader.
pub(crate) struct HoldSlots {
    state: Mutex<SlotState>,
    freed: Condvar,
}

struct SlotState {
    /// Slots whose pair the host has seen: nothing in them to report.
    free: Vec<u32>,
    /// Slots that hold a pair no host has seen, keyed by the age of the
    /// oldest pair in the slot ([`HoldLease::record`]'s sequence number), so
    /// the first entry is the slot holding the oldest unseen pair.
    orphans: BTreeMap<u64, u32>,
    /// Sequence number the next recorded hold takes. A hold's number follows
    /// the order its dispatch is queued, which is the order the faults in it
    /// were raised relative to other holds.
    next_seq: u64,
}

impl HoldSlots {
    fn new() -> Self {
        Self {
            state: Mutex::new(SlotState {
                free: (0..HOLD_SLOTS).rev().collect(),
                orphans: BTreeMap::new(),
                next_seq: 0,
            }),
            freed: Condvar::new(),
        }
    }

    /// A slot for one read: a free one, else the oldest orphan (its pair is
    /// folded into the hold that fills it), else wait for a read to finish.
    /// Never shares a slot and never overwrites an unseen pair: the 65th
    /// concurrent read waits. It fails closed with a backend error after
    /// [`HOLD_WAIT`], which only a wedged device reaches: every lease is
    /// held for one submission and one wait.
    fn lease(&self) -> Result<HoldLease<'_>, OjasError> {
        self.lease_within(HOLD_WAIT)
    }

    fn lease_within(&self, wait: std::time::Duration) -> Result<HoldLease<'_>, OjasError> {
        let deadline = std::time::Instant::now() + wait;
        let mut state = lock(&self.state);
        loop {
            if let Some(slot) = state.free.pop() {
                return Ok(HoldLease::new(self, slot, None));
            }
            if let Some((age, slot)) = state.orphans.pop_first() {
                return Ok(HoldLease::new(self, slot, Some(age)));
            }
            let left = deadline
                .checked_duration_since(std::time::Instant::now())
                .ok_or_else(|| {
                    backend_err(format!(
                        "no fault hold slot of {HOLD_SLOTS} came free within {wait:?}"
                    ))
                })?;
            state = self
                .freed
                .wait_timeout(state, left)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }
}

/// How far a read got with its slot.
#[derive(Clone, Copy, PartialEq, Eq)]
enum HoldPhase {
    /// The hold is not submitted: the slot holds only what `carries` says,
    /// and the orphans in `folded` are still the lease's to give back.
    Idle,
    /// The hold is submitted; the pair is in the slot, unseen.
    Recorded,
    /// The host has the pair.
    Seen,
}

/// One read's slot, from lease to observation.
///
/// Invariant of the slot pool. A slot is in exactly one place: `free` (its
/// pair was seen, or it never held one), `orphans` (it holds an unseen pair,
/// keyed by the age of the oldest pair in it), or a lease. Only the lease
/// writes its slot's words, through its own submitted `fault_hold`, which
/// stores the oldest-first fold of the orphans it names and then the live
/// words. A slot's age is the smallest sequence number of any pair folded
/// into it, so folding in age order makes the first op of a pair the oldest.
/// An orphan is folded by one hold only, and a slot is returned to `free`
/// only after the hold that zeroed it was submitted ([`Self::submitted`]).
pub(crate) struct HoldLease<'a> {
    slots: &'a HoldSlots,
    pub(crate) slot: u32,
    /// The slot still holds an orphan's unseen pair of this age (a lease
    /// taken when none was free): the hold folds it in.
    carries: Option<u64>,
    /// Orphans (and the carried pair, own slot included) the hold names, by
    /// age, taken by [`Self::record`] and owned here until the hold is
    /// submitted.
    folded: Vec<(u64, u32)>,
    /// Age of the oldest pair the slot holds once the hold ran.
    age: u64,
    phase: HoldPhase,
}

impl<'a> HoldLease<'a> {
    fn new(slots: &'a HoldSlots, slot: u32, carries: Option<u64>) -> Self {
        Self {
            slots,
            slot,
            carries,
            folded: Vec::new(),
            age: 0,
            phase: HoldPhase::Idle,
        }
    }

    /// Byte offset of the slot in `held`.
    fn offset(&self) -> u64 {
        u64::from(self.slot) * HOLD_SLOT_BYTES
    }

    /// The parameter words of this lease's `fault_hold`, taking the orphans
    /// it folds in (up to [`HOLD_ORPHANS`], oldest first, this slot's own
    /// carried pair among them by its age). They stay owned by the lease
    /// until [`Self::submitted`]: a lease dropped before that gives them
    /// back, since the hold that would have zeroed them never ran. Call it
    /// when the dispatch is about to be recorded.
    fn record(&mut self) -> [u32; 16] {
        let mut folded: Vec<(u64, u32)> = Vec::with_capacity(HOLD_ORPHANS);
        let seq = {
            let mut state = lock(&self.slots.state);
            if let Some(age) = self.carries.take() {
                folded.push((age, self.slot));
            }
            while folded.len() < HOLD_ORPHANS {
                match state.orphans.pop_first() {
                    Some(entry) => folded.push(entry),
                    None => break,
                }
            }
            let seq = state.next_seq;
            state.next_seq += 1;
            seq
        };
        // The kernel folds in list order and the live words last: a pair
        // older than the ones after it leads, so the slot's first op is the
        // oldest. Every folded pair was recorded before `seq`.
        folded.sort_unstable_by_key(|&(age, _)| age);
        self.age = folded.first().map_or(seq, |&(age, _)| age);
        let mut words = [0u32; 16];
        words[0] = self.slot;
        words[1] = folded.len() as u32;
        for (word, &(_, slot)) in words[2..].iter_mut().zip(&folded) {
            *word = slot;
        }
        self.folded = folded;
        words
    }

    /// The hold is submitted: the pair is in the slot, unseen, and each
    /// folded slot but our own is free again.
    ///
    /// Safe to hand out now: the caller holds the recorder lock from before
    /// [`Self::record`] through the submit of this hold, so a later read can
    /// lease a returned slot only after taking that lock itself, its hold is
    /// queued after this one, and its store lands after this hold's exchange
    /// to zero. Were this read to fail later, the folded pairs live on in our
    /// own slot, which then becomes the orphan.
    fn submitted(&mut self) {
        self.phase = HoldPhase::Recorded;
        let folded = std::mem::take(&mut self.folded);
        let mut returned = false;
        let mut state = lock(&self.slots.state);
        for (_, slot) in folded {
            if slot != self.slot {
                state.free.push(slot);
                returned = true;
            }
        }
        drop(state);
        if returned {
            self.slots.freed.notify_all();
        }
    }

    /// The host has read the copy; the slot has nothing left to report.
    fn seen(&mut self) {
        self.phase = HoldPhase::Seen;
    }
}

impl Drop for HoldLease<'_> {
    fn drop(&mut self) {
        let mut state = lock(&self.slots.state);
        match self.phase {
            HoldPhase::Seen => state.free.push(self.slot),
            HoldPhase::Recorded => {
                state.orphans.insert(self.age, self.slot);
            }
            HoldPhase::Idle => {
                // The hold never ran: every pair this lease took goes back
                // under its own age, and the own slot is an orphan only if
                // it holds one of them, else it is free (its words are a
                // delivered pair's leftovers).
                let mut own_unseen = false;
                for (age, slot) in self
                    .carries
                    .take()
                    .map(|a| (a, self.slot))
                    .into_iter()
                    .chain(self.folded.drain(..))
                {
                    own_unseen |= slot == self.slot;
                    state.orphans.insert(age, slot);
                }
                if !own_unseen {
                    state.free.push(self.slot);
                }
            }
        }
        drop(state);
        self.slots.freed.notify_all();
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn backend_err(detail: impl Into<String>) -> OjasError {
    OjasError::Backend {
        id: BackendId::Wgpu,
        detail: detail.into(),
    }
}

fn device_lost(detail: impl Into<String>) -> OjasError {
    OjasError::DeviceLost {
        backend: BackendId::Wgpu,
        detail: detail.into(),
    }
}

/// Whether an adapter's features and cooperative-matrix properties support
/// the 8x8x8 f32 non-saturating configuration used by `gemm_coop.wgsl`.
#[cfg(any(feature = "coop-matrix", test))]
pub(crate) fn has_coop_matrix_f32_8x8(
    features: wgpu::Features,
    props: &[wgpu::CooperativeMatrixProperties],
) -> bool {
    features.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
        && props.iter().any(|p| {
            p.m_size == 8
                && p.n_size == 8
                && p.k_size == 8
                && p.ab_type == wgpu::CooperativeScalarType::F32
                && p.cr_type == wgpu::CooperativeScalarType::F32
                && !p.saturating_accumulation
        })
}

#[cfg(feature = "coop-matrix")]
fn coop_matrix_request(
    adapter: &wgpu::Adapter,
    info: &wgpu::AdapterInfo,
    limits: &wgpu::Limits,
) -> (bool, wgpu::Features, wgpu::ExperimentalFeatures) {
    let supported =
        has_coop_matrix_f32_8x8(adapter.features(), &adapter.cooperative_matrix_properties())
            && limits.max_compute_workgroup_storage_size >= ojas_kernels::GEMM_COOP_SHARED_BYTES
            && limits.max_compute_invocations_per_workgroup >= ojas_kernels::GEMM_COOP_THREADS
            && info.subgroup_min_size <= 32
            && info.subgroup_max_size >= 32;
    if supported {
        // SAFETY: `ExperimentalFeatures::enabled()` opts into wgpu's
        // experimental cooperative-matrix API surface only when the opt-in
        // `coop-matrix` Cargo feature is enabled and the adapter reports an
        // 8x8x8 f32 configuration. No unsafe memory access is performed.
        #[allow(unsafe_code)]
        let exp = unsafe { wgpu::ExperimentalFeatures::enabled() };
        (true, wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX, exp)
    } else {
        (
            false,
            wgpu::Features::empty(),
            wgpu::ExperimentalFeatures::disabled(),
        )
    }
}

#[cfg(not(feature = "coop-matrix"))]
fn coop_matrix_request(
    _adapter: &wgpu::Adapter,
    _info: &wgpu::AdapterInfo,
    _limits: &wgpu::Limits,
) -> (bool, wgpu::Features, wgpu::ExperimentalFeatures) {
    (
        false,
        wgpu::Features::empty(),
        wgpu::ExperimentalFeatures::disabled(),
    )
}

impl WgpuContext {
    /// Open the adapter with every limit it reports.
    pub fn open() -> Result<Self, DeviceError> {
        Self::open_inner(None)
    }

    /// Open with `cap` applied field by field as an upper bound on the
    /// adapter's limits. Used to run the refusal paths of a smaller device.
    pub fn open_capped(cap: &wgpu::Limits) -> Result<Self, DeviceError> {
        Self::open_inner(Some(cap))
    }

    fn open_inner(cap: Option<&wgpu::Limits>) -> Result<Self, DeviceError> {
        admit_open(DROPS_PARKED.load(Ordering::Acquire))?;
        let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
        instance_desc.backends = hal_backends();
        let instance = wgpu::Instance::new(instance_desc);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .map_err(|err| gpu_error(format!("request_adapter: {err}")))?;
        let info = adapter.get_info();
        let capacity_bytes = probe_adapter_capacity(&adapter);
        let opt_in = std::env::var(ALLOW_CPU_ADAPTER_ENV).ok();
        if !admits_adapter(info.device_type, opt_in.as_deref()) {
            return Err(gpu_error(format!(
                "refusing CPU adapter {} ({:?}); set {ALLOW_CPU_ADAPTER_ENV}=1 to allow one \
                 (GPU-less CI only)",
                info.name, info.backend
            )));
        }
        let mut limits = adapter.limits();
        if let Some(cap) = cap {
            limits = cap_limits(&limits, cap);
        }
        let (coop_matrix_f32_8x8, required_features, experimental_features) =
            coop_matrix_request(&adapter, &info, &limits);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("ojas-wgpu"),
            required_features,
            required_limits: limits.clone(),
            experimental_features,
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|err| gpu_error(format!("request_device: {err}")))?;
        let errors: Arc<Mutex<ErrorQueue>> = Arc::new(Mutex::new(ErrorQueue::default()));
        let sink = Arc::clone(&errors);
        device.on_uncaptured_error(Arc::new(move |err: wgpu::Error| {
            lock(&sink).push(err.to_string());
        }));
        // Blocking, and outside the error cap: a lost device must never be
        // dropped because the error queue was busy or full. Nothing holds
        // this lock across a wgpu call, so the callback cannot deadlock.
        let lost: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let lost_sink = Arc::clone(&lost);
        device.set_device_lost_callback(move |reason, message| {
            let mut guard = lock(&lost_sink);
            if guard.is_none() {
                *guard = Some(format!("device lost ({reason:?}): {message}"));
            }
        });
        let fault = zeroed_words(&device, "ojas-fault", HOLD_SLOT_BYTES)?;
        let held = zeroed_words(
            &device,
            "ojas-fault-held",
            u64::from(HOLD_SLOTS) * HOLD_SLOT_BYTES,
        )?;
        let param_stride = PARAM_BYTES
            .next_multiple_of(u64::from(limits.min_uniform_buffer_offset_alignment.max(1)));
        let param_slots = ring_slots(limits.max_buffer_size, param_stride)?;
        let params = param_ring(&device, param_stride, param_slots)?;
        let (adapter_name, hal, vendor) = info_of(&info);
        let inner = Arc::new(Inner {
            device,
            queue: Some(queue),
            drop_wait_ms: AtomicU64::new(DROP_WAIT.as_millis() as u64),
            limits,
            device_type: info.device_type,
            capacity_bytes,
            adapter_name,
            hal,
            vendor,
            coop_matrix_f32_8x8,
            modules: Mutex::new(HashMap::new()),
            pipelines: Mutex::new(HashMap::new()),
            pool: Mutex::new(Pool::default()),
            rec: Mutex::new(Recorder::default()),
            params,
            param_stride,
            param_slots,
            binds: Mutex::new(BindCache::default()),
            staging: Mutex::new(StagingCache::default()),
            flush_at: AtomicUsize::new(FLUSH_AT),
            scratch_flush_at: AtomicU64::new(SCRATCH_FLUSH_AT),
            cancel_poll: Mutex::new(None),
            in_commit_phase: AtomicBool::new(false),
            chunk_wait_ms: AtomicU64::new(DEFAULT_CHUNK_WAIT.as_millis() as u64),
            chunk_dispatches: AtomicUsize::new(DEFAULT_CHUNK_DISPATCHES),
            fault,
            held,
            slots: HoldSlots::new(),
            hold: Mutex::new(None),
            faults: Faults::default(),
            errors,
            lost,
            counters: Counters::default(),
            #[cfg(test)]
            fail_next_read: std::sync::atomic::AtomicBool::new(false),
            #[cfg(test)]
            fail_countdown: AtomicU32::new(0),
            #[cfg(test)]
            fail_allocs: AtomicU32::new(0),
            #[cfg(test)]
            torn_pairs: AtomicU64::new(0),
        });
        {
            let mut registry = lock(&LIVE_CONTEXTS);
            registry.retain(|w| w.strong_count() > 0);
            registry.push(Arc::downgrade(&inner));
        }
        Ok(Self { inner })
    }

    /// Executes or returns adapter name.
    pub fn adapter_name(&self) -> &str {
        &self.inner.adapter_name
    }

    /// Executes or returns hal.
    pub fn hal(&self) -> &str {
        &self.inner.hal
    }

    /// Executes or returns vendor.
    pub fn vendor(&self) -> &str {
        &self.inner.vendor
    }

    /// Executes or returns device.
    pub fn device(&self) -> &wgpu::Device {
        &self.inner.device
    }

    /// Executes or returns queue.
    pub fn queue(&self) -> &wgpu::Queue {
        self.inner.queue()
    }

    /// How long dropping the last handle on this context (the backend and
    /// every tensor) waits for the GPU; [`DROP_WAIT`] by default. Tests set
    /// a short one.
    #[doc(hidden)]
    pub fn set_drop_wait(&self, wait: std::time::Duration) {
        let ms = u64::try_from(wait.as_millis()).unwrap_or(u64::MAX);
        self.inner.drop_wait_ms.store(ms, Ordering::Relaxed);
    }

    /// Executes or returns limits.
    pub fn limits(&self) -> &wgpu::Limits {
        &self.inner.limits
    }

    /// Whether this context opened with `Features::EXPERIMENTAL_COOPERATIVE_MATRIX`
    /// and a matching 8x8x8 f32 configuration (requires the `coop-matrix` feature).
    pub fn has_coop_matrix_f32_8x8(&self) -> bool {
        self.inner.coop_matrix_f32_8x8
    }

    /// Executes or returns stats.
    pub fn stats(&self) -> CacheStats {
        let c = &self.inner.counters;
        let get = |a: &AtomicU64| a.load(Ordering::Relaxed);
        CacheStats {
            compiles: get(&c.compiles),
            pool_hits: get(&c.pool_hits),
            alloc_retries: get(&c.alloc_retries),
            submits: get(&c.submits),
            dispatches: get(&c.dispatches),
            uploads: get(&c.uploads),
            upload_bytes: get(&c.upload_bytes),
            reads: get(&c.reads),
            read_bytes: get(&c.read_bytes),
            scope_pops: get(&c.scope_pops),
            bind_groups: get(&c.bind_groups),
            bind_hits: get(&c.bind_hits),
            staging_creates: get(&c.staging_creates),
            offset_copies: get(&c.offset_copies),
        }
    }

    /// Dispatches recorded before the encoder is submitted without a read
    /// ([`FLUSH_AT`] by default). For the benchmark that chose that value;
    /// 0 is taken as 1.
    #[doc(hidden)]
    pub fn set_flush_at(&self, dispatches: usize) {
        self.inner
            .flush_at
            .store(dispatches.max(1), Ordering::Relaxed);
    }

    /// Pending scratch bytes that submit the recorder beside [`FLUSH_AT`].
    /// [`SCRATCH_FLUSH_AT`] disables the threshold; a budget refusal still
    /// submits. The [`FLUSH_AT`] sweep stays on ft-2c183b71.
    #[doc(hidden)]
    pub fn set_scratch_flush_at(&self, bytes: u64) {
        self.inner.scratch_flush_at.store(bytes, Ordering::Relaxed);
    }

    /// Install or clear the cooperative cancellation poll for this context.
    pub fn set_cancel_poll(&self, poll: Option<CancelPoll>) {
        *lock(&self.inner.cancel_poll) = poll;
    }

    /// Mark whether the current call has entered an atomic optimizer commit
    /// phase. While true, `poll_cancel` does not abort dispatches or waits.
    pub fn set_commit_phase(&self, in_commit: bool) {
        self.inner
            .in_commit_phase
            .store(in_commit, Ordering::Release);
    }

    /// Configure the per-slice wait duration for abortable GPU waits
    /// ([`DEFAULT_CHUNK_WAIT`] by default). Clamped to at least 1 ms.
    pub fn set_chunk_wait(&self, wait: std::time::Duration) {
        let ms = u64::try_from(wait.as_millis()).unwrap_or(u64::MAX).max(1);
        self.inner.chunk_wait_ms.store(ms, Ordering::Relaxed);
    }

    /// Current per-slice wait duration for abortable GPU waits.
    pub fn chunk_wait(&self) -> std::time::Duration {
        std::time::Duration::from_millis(self.inner.chunk_wait_ms.load(Ordering::Relaxed).max(1))
    }

    /// Configure the maximum dispatches per command-buffer batch while a
    /// [`CancelPoll`] is armed ([`DEFAULT_CHUNK_DISPATCHES`] by default).
    pub fn set_chunk_dispatches(&self, dispatches: usize) {
        self.inner
            .chunk_dispatches
            .store(dispatches.max(1), Ordering::Relaxed);
    }

    /// Discard any unsubmitted commands in the open recorder and return their
    /// scratch buffers to the pool without submitting them to the GPU.
    pub fn discard_pending(&self) {
        let mut rec = lock(&self.inner.rec);
        rec.encoder = None;
        rec.slots = 0;
        rec.dispatches = 0;
        if !rec.scratch.is_empty() {
            for s in rec.scratch.drain(..) {
                self.give_back(s.buf, s.bytes);
            }
            rec.scratch_bytes = 0;
        }
    }

    /// Returns whether an abortable cancel poll is currently armed (i.e. a
    /// poll is installed and the context is not in an atomic commit phase).
    fn has_abortable_cancel(&self) -> bool {
        !self.inner.in_commit_phase.load(Ordering::Acquire)
            && lock(&self.inner.cancel_poll).is_some()
    }

    /// Poll the armed cancel check if outside the commit phase.
    fn poll_cancel(&self) -> Result<(), OjasError> {
        if self.inner.in_commit_phase.load(Ordering::Acquire) {
            return Ok(());
        }
        let poll = lock(&self.inner.cancel_poll).clone();
        if let Some(poll) = poll {
            if let Err(msg) = poll() {
                return Err(backend_err(msg));
            }
        }
        Ok(())
    }

    /// One more operand compacted into scratch for want of an aligned
    /// in-place binding.
    pub(crate) fn note_offset_copy(&self) {
        self.inner
            .counters
            .offset_copies
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Byte alignment a storage binding's offset needs on this device.
    pub(crate) fn storage_offset_alignment(&self) -> u64 {
        u64::from(self.inner.limits.min_storage_buffer_offset_alignment.max(4))
    }

    /// One blocking error-scope pop, counted.
    fn pop(&self, scope: wgpu::ErrorScopeGuard) -> Option<wgpu::Error> {
        self.inner
            .counters
            .scope_pops
            .fetch_add(1, Ordering::Relaxed);
        pollster::block_on(scope.pop())
    }

    /// Release every pooled buffer. Live tensors are not touched. An
    /// allocation the device refuses for want of memory does this before
    /// its one retry.
    pub fn trim_pool(&self) {
        let mut pool = lock(&self.inner.pool);
        pool.free.clear();
        pool.bytes = 0;
        drop(pool);
        // A cached group would keep a released buffer alive.
        lock(&self.inner.binds).clear();
        let mut staging = lock(&self.inner.staging);
        staging.free.clear();
        staging.bytes = 0;
    }

    /// Bytes of freed buffers the pool holds now, at most
    /// [`POOL_CAP_BYTES`].
    pub fn pooled_bytes(&self) -> u64 {
        lock(&self.inner.pool).bytes
    }

    /// What the device reports about its memory, as an
    /// [`ojas_device::MemoryProbe`] for [`ojas_device::ResourcePlan`].
    pub fn memory(&self) -> crate::WgpuMemory {
        crate::WgpuMemory {
            device_type: self.inner.device_type,
            capacity_bytes: self.inner.capacity_bytes,
            reserved_bytes: self
                .inner
                .device
                .generate_allocator_report()
                .map(|r| r.total_reserved_bytes),
            pool_cache_cap: POOL_CAP_BYTES + STAGING_CACHE_BYTES,
        }
    }

    /// Make the next `n` device-memory creations (a buffer, or a bind group)
    /// fail as out of memory.
    #[cfg(test)]
    pub(crate) fn fail_next_allocs(&self, n: u32) {
        self.inner.fail_allocs.store(n, Ordering::Relaxed);
    }

    /// Whether this creation is one [`Self::fail_next_allocs`] failed.
    #[cfg(test)]
    fn take_injected_oom(&self) -> bool {
        let left = &self.inner.fail_allocs;
        let mut n = left.load(Ordering::Relaxed);
        while n > 0 {
            match left.compare_exchange_weak(n, n - 1, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return true,
                Err(now) => n = now,
            }
        }
        false
    }

    /// The error for a device-memory creation wgpu refused under an
    /// out-of-memory error scope, which reports nothing else: the typed
    /// [`OjasError::CapacityExceeded`], with the device's binding cap as
    /// `cap` and what the context holds as `live` ([`Self::live_bytes`]). A device that was lost is still [`OjasError::DeviceLost`],
    /// as [`Self::failure`] decides.
    fn out_of_memory(&self, requested: u64, detail: String) -> OjasError {
        match self.failure(detail) {
            lost @ OjasError::DeviceLost { .. } => lost,
            _ => OjasError::capacity_exceeded(requested, self.binding_cap(), self.live_bytes()),
        }
    }

    /// What this context holds on the device now: the allocator's total
    /// where wgpu's backend can report it (it cannot over Metal), else the
    /// buffers handed out and not dropped plus the pool's. Never 0 beside a
    /// resident buffer. The backend replaces it with its budget's figure
    /// where it holds a budget ([`crate::WgpuBackend`]).
    fn live_bytes(&self) -> u64 {
        match self.inner.device.generate_allocator_report() {
            Some(r) => r.total_reserved_bytes,
            None => self
                .inner
                .counters
                .resident_bytes
                .load(Ordering::Relaxed)
                .saturating_add(lock(&self.inner.pool).bytes),
        }
    }

    /// One buffer creation under an out-of-memory error scope: the buffer,
    /// or wgpu's error text.
    fn create_scoped(&self, desc: &wgpu::BufferDescriptor<'_>) -> Result<wgpu::Buffer, String> {
        #[cfg(test)]
        if self.take_injected_oom() {
            return Err("injected out of memory".to_string());
        }
        let scope = self
            .inner
            .device
            .push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let buf = self.inner.device.create_buffer(desc);
        match self.pop(scope) {
            Some(err) => Err(err.to_string()),
            None => Ok(buf),
        }
    }

    /// A buffer of `desc`, as Metal allocates: a creation the device
    /// refuses for want of memory is tried once more after the pool's
    /// buffers are released and the device has had a bounded wait (5 s,
    /// as [`Self::failure`] waits) to retire what finished work freed. A
    /// second refusal is the error, naming both.
    fn new_buffer(
        &self,
        what: &str,
        desc: &wgpu::BufferDescriptor<'_>,
    ) -> Result<wgpu::Buffer, OjasError> {
        let first = match self.create_scoped(desc) {
            Ok(buf) => return Ok(buf),
            Err(first) => first,
        };
        self.inner
            .counters
            .alloc_retries
            .fetch_add(1, Ordering::Relaxed);
        // Scratch stays out of the pool until its commands are submitted, so
        // a trim alone cannot free it. Submit that work first (one shot),
        // then drop the pool, then give the device the same bounded wait.
        let submitted = self.flush_pending_scratch();
        self.trim_pool();
        // Its own result is not this call's: the retry below reports.
        let _settled = self.inner.device.poll(wgpu::PollType::Wait {
            submission_index: submitted,
            timeout: Some(std::time::Duration::from_secs(5)),
        });
        self.create_scoped(desc).map_err(|again| {
            self.out_of_memory(
                desc.size,
                format!(
                    "{what} of {} bytes: {again} (retried after releasing the pool; first: {first})",
                    desc.size
                ),
            )
        })
    }

    pub(crate) fn same(&self, other: &Arc<Inner>) -> bool {
        Arc::ptr_eq(&self.inner, other)
    }

    /// Largest byte length one storage binding may have on this device.
    pub fn binding_cap(&self) -> u64 {
        let l = &self.inner.limits;
        let elems = (MAX_ELEMENTS as u64) * 4;
        l.max_storage_buffer_binding_size
            .min(l.max_buffer_size)
            .min(elems)
    }

    /// Refuse `bytes` past the binding cap before anything is allocated.
    pub(crate) fn check_bytes(&self, bytes: u64, budget: &Budget) -> Result<(), OjasError> {
        let cap = self.binding_cap();
        if bytes > cap {
            return Err(OjasError::capacity_exceeded(
                bytes,
                cap,
                budget.live_bytes()?,
            ));
        }
        Ok(())
    }

    fn alloc(&self, bytes: u64) -> Result<wgpu::Buffer, OjasError> {
        if bytes == 0 || !bytes.is_multiple_of(4) {
            return Err(backend_err(format!(
                "refusing a {bytes}-byte device buffer"
            )));
        }
        // A size past the device's buffer limit is a validation error, which
        // the out-of-memory scope does not catch: wgpu would hand back an
        // invalid buffer and report it at some later, unrelated call.
        let limit = self.inner.limits.max_buffer_size;
        if bytes > limit {
            return Err(OjasError::capacity_exceeded(
                bytes,
                limit,
                self.live_bytes(),
            ));
        }
        {
            let mut pool = lock(&self.inner.pool);
            let taken = pool.free.get_mut(&bytes).and_then(Vec::pop);
            if let Some(buf) = taken {
                pool.bytes = pool.bytes.saturating_sub(bytes);
                if pool.free.get(&bytes).is_some_and(|slot| slot.is_empty()) {
                    pool.free.remove(&bytes);
                }
                drop(pool);
                self.inner
                    .counters
                    .pool_hits
                    .fetch_add(1, Ordering::Relaxed);
                return Ok(buf);
            }
        }
        self.new_buffer(
            "allocating a tensor",
            &wgpu::BufferDescriptor {
                label: Some("ojas-tensor"),
                size: bytes,
                usage: storage_usage(),
                mapped_at_creation: false,
            },
        )
    }

    fn give_back(&self, buf: wgpu::Buffer, bytes: u64) {
        let mut pool = lock(&self.inner.pool);
        let exists = pool.free.contains_key(&bytes);
        if !pool_accepts(exists, pool.free.len(), pool.bytes, bytes) {
            drop(pool);
            // Gone for good: no cached bind group may keep it alive.
            lock(&self.inner.binds).forget(&buf);
            return;
        }
        pool.bytes = pool.bytes.saturating_add(bytes);
        pool.free.entry(bytes).or_default().push(buf);
    }

    /// A device buffer for a new tensor. The caller charges the budget by
    /// wrapping it in [`ojas_core::Tensor::from_device`].
    pub(crate) fn tensor_buffer(&self, bytes: u64) -> Result<WgpuBuffer, OjasError> {
        let buf = self.alloc(bytes)?;
        self.inner
            .counters
            .resident_bytes
            .fetch_add(bytes, Ordering::Relaxed);
        Ok(WgpuBuffer {
            buf: Some(buf),
            bytes,
            ctx: Arc::clone(&self.inner),
            shadow: None,
            below: None,
        })
    }

    /// Copy a host tensor's contiguous window to a new device buffer,
    /// encoded straight into the buffer's mapping a piece at a time
    /// ([`ojas_core::Tensor::for_each_ne_piece`]), so the host never holds a
    /// second full copy. `shadow` keeps the values of a U32 tensor so ids
    /// can be range-checked without reading the device.
    pub(crate) fn upload_tensor(
        &self,
        tensor: &ojas_core::Tensor,
        shadow: Option<Arc<[u32]>>,
    ) -> Result<WgpuBuffer, OjasError> {
        let len = (tensor.num_elements()? * tensor.dtype().size()) as u64;
        let bytes = len.div_ceil(4) * 4;
        let buf = self.mapped_with(bytes, storage_usage(), |view| {
            let mut at = 0usize;
            tensor.for_each_ne_piece(UPLOAD_PIECE_BYTES, |piece| {
                view.slice(at..at + piece.len()).copy_from_slice(piece);
                at += piece.len();
                Ok(())
            })?;
            Ok(at)
        })?;
        let c = &self.inner.counters;
        c.uploads.fetch_add(1, Ordering::Relaxed);
        c.upload_bytes.fetch_add(len, Ordering::Relaxed);
        c.resident_bytes.fetch_add(bytes, Ordering::Relaxed);
        Ok(WgpuBuffer {
            buf: Some(buf),
            bytes,
            ctx: Arc::clone(&self.inner),
            shadow,
            below: None,
        })
    }

    fn mapped(
        &self,
        bytes: u64,
        usage: wgpu::BufferUsages,
        data: &[u8],
    ) -> Result<wgpu::Buffer, OjasError> {
        self.mapped_with(bytes, usage, |view| {
            view.slice(..data.len()).copy_from_slice(data);
            Ok(data.len())
        })
    }

    /// A new buffer of `bytes`, mapped at creation: `fill` writes its
    /// leading bytes and returns how many, the rest is zeroed, and the
    /// buffer is unmapped.
    fn mapped_with(
        &self,
        bytes: u64,
        usage: wgpu::BufferUsages,
        fill: impl FnOnce(&mut wgpu::BufferViewMut) -> Result<usize, OjasError>,
    ) -> Result<wgpu::Buffer, OjasError> {
        if bytes == 0 {
            return Err(backend_err("refusing a zero-length upload"));
        }
        let buf = self.new_buffer(
            "allocating an upload",
            &wgpu::BufferDescriptor {
                label: Some("ojas-upload"),
                size: bytes,
                usage,
                mapped_at_creation: true,
            },
        )?;
        {
            let mut view = buf
                .slice(..)
                .get_mapped_range_mut()
                .map_err(|err| self.failure(format!("upload map: {err}")))?;
            let n = fill(&mut view)?;
            let mut rest = n;
            while rest < view.len() {
                let end = (rest + 64).min(view.len());
                let zeros = [0u8; 64];
                view.slice(rest..end).copy_from_slice(&zeros[..end - rest]);
                rest = end;
            }
        }
        buf.unmap();
        Ok(buf)
    }

    fn pipe(&self, kernel: &Kernel) -> Result<Arc<Pipe>, OjasError> {
        let key = (kernel.module, kernel.entry);
        if let Some(hit) = lock(&self.inner.pipelines).get(&key) {
            return Ok(Arc::clone(hit));
        }
        let storage = 1 + kernel.slots.len() as u32;
        let max = self.inner.limits.max_storage_buffers_per_shader_stage;
        if storage > max {
            return Err(OjasError::Unsupported {
                op: kernel.entry,
                detail: format!("needs {storage} storage bindings; the device allows {max}"),
            });
        }
        let device = &self.inner.device;
        let module = {
            let mut modules = lock(&self.inner.modules);
            match modules.get(&kernel.module) {
                Some(m) => m.clone(),
                None => {
                    let src = wgsl_module(kernel.module)?;
                    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                    let m = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some(kernel.entry),
                        source: wgpu::ShaderSource::Wgsl(src.into()),
                    });
                    if let Some(err) = self.pop(scope) {
                        return Err(self.failure(format!("compiling {:?}: {err}", kernel.module)));
                    }
                    modules.insert(kernel.module, m.clone());
                    m
                }
            }
        };
        let buffer = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        // Binding 0 is one slot of the parameter ring, at a dynamic offset.
        let uniform = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: NonZeroU64::new(PARAM_BYTES),
            },
            count: None,
        };
        let mut entries = vec![
            uniform,
            buffer(1, wgpu::BufferBindingType::Storage { read_only: false }),
        ];
        for slot in kernel.slots {
            entries.push(match *slot {
                Slot::R(b) => buffer(b, wgpu::BufferBindingType::Storage { read_only: true }),
                Slot::W(b) => buffer(b, wgpu::BufferBindingType::Storage { read_only: false }),
            });
        }
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(kernel.entry),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(kernel.entry),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(kernel.entry),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(kernel.entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[],
                zero_initialize_workgroup_memory: false,
            },
            cache: None,
        });
        if let Some(err) = self.pop(scope) {
            return Err(self.failure(format!("pipeline {}: {err}", kernel.entry)));
        }
        self.inner.counters.compiles.fetch_add(1, Ordering::Relaxed);
        let pipe = Arc::new(Pipe { pipeline, layout });
        lock(&self.inner.pipelines).insert(key, Arc::clone(&pipe));
        Ok(pipe)
    }

    /// Compile a dynamically lowered IR WGSL shader into a [`Pipe`] without
    /// inserting it into the unbounded static kernel map (the caller caches
    /// it in a bounded [`ojas_core::IrPipelineCache`]).
    pub(crate) fn compile_ir_pipe(
        &self,
        label: &'static str,
        wgsl: &str,
        entry: &'static str,
        slots: &[Slot],
    ) -> Result<Arc<Pipe>, OjasError> {
        let storage = 1 + slots.len() as u32;
        let max = self.inner.limits.max_storage_buffers_per_shader_stage;
        if storage > max {
            return Err(OjasError::Unsupported {
                op: label,
                detail: format!("needs {storage} storage bindings; the device allows {max}"),
            });
        }
        let device = &self.inner.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        if let Some(err) = self.pop(scope) {
            return Err(self.failure(format!("compiling IR {label}: {err}")));
        }
        let buffer = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let uniform = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: NonZeroU64::new(PARAM_BYTES),
            },
            count: None,
        };
        let mut entries = vec![
            uniform,
            buffer(1, wgpu::BufferBindingType::Storage { read_only: false }),
        ];
        for slot in slots {
            entries.push(match *slot {
                Slot::R(b) => buffer(b, wgpu::BufferBindingType::Storage { read_only: true }),
                Slot::W(b) => buffer(b, wgpu::BufferBindingType::Storage { read_only: false }),
            });
        }
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[],
                zero_initialize_workgroup_memory: false,
            },
            cache: None,
        });
        if let Some(err) = self.pop(scope) {
            return Err(self.failure(format!("IR pipeline {label}: {err}")));
        }
        self.inner.counters.compiles.fetch_add(1, Ordering::Relaxed);
        Ok(Arc::new(Pipe { pipeline, layout }))
    }

    /// A job whose kernels raise fault id `fault_id` (an op index + 1, or 0
    /// for a job that reports nothing).
    pub(crate) fn job<'a>(&'a self, budget: &'a Budget, fault_id: u32) -> Job<'a> {
        Job {
            ctx: self,
            budget,
            fault_id,
            local_fault: None,
            steps: Vec::new(),
            scratch: Vec::new(),
        }
    }

    /// Pipeline and bind group for one dispatch of `kernel`: parameter
    /// words at binding 0 (a ring slot, given at the dynamic offset when the
    /// dispatch is recorded), `fault` at binding 1 and `bufs` at the
    /// kernel's slots. `params` words fill 0..15 and word 15 is `fault_id`.
    /// The group comes from the cache when an identical one was made before.
    fn bind(
        &self,
        kernel: &Kernel,
        params: usize,
        fault_id: u32,
        fault: &wgpu::Buffer,
        bufs: &[&dyn Binding],
    ) -> Result<(Arc<Pipe>, wgpu::BindGroup), OjasError> {
        if fault_id > FAULT_OPS {
            return Err(backend_err(format!(
                "{}: fault id {fault_id} is past the {FAULT_OPS} ops the fault words hold",
                kernel.entry
            )));
        }
        if bufs.len() != kernel.slots.len() {
            return Err(backend_err(format!(
                "{} takes {} buffers, given {}",
                kernel.entry,
                kernel.slots.len(),
                bufs.len()
            )));
        }
        // The Exact shader reads word 14 as a zero the compiler cannot know
        // (`ex_opaque`), so no Exact kernel may pass a parameter there.
        let room = if kernel.module == WgslModule::Exact {
            14
        } else {
            15
        };
        if params > room {
            return Err(backend_err(format!(
                "{}: too many parameters",
                kernel.entry
            )));
        }
        let pipe = self.pipe(kernel)?;
        let key = BindKey {
            kernel: (kernel.module, kernel.entry),
            fault: fault.clone(),
            bufs: bufs
                .iter()
                .map(|b| {
                    let (offset, size) = b.range();
                    (b.buffer().clone(), offset, size)
                })
                .collect(),
        };
        let c = &self.inner.counters;
        if let Some(hit) = lock(&self.inner.binds).groups.get(&key) {
            c.bind_hits.fetch_add(1, Ordering::Relaxed);
            return Ok((pipe, hit.clone()));
        }
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &self.inner.params,
                    offset: 0,
                    size: NonZeroU64::new(PARAM_BYTES),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: fault.as_entire_binding(),
            },
        ];
        for (slot, (buf, offset, size)) in kernel.slots.iter().zip(&key.bufs) {
            let binding = match *slot {
                Slot::R(b) | Slot::W(b) => b,
            };
            entries.push(wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: buf,
                    offset: *offset,
                    size: NonZeroU64::new(*size),
                }),
            });
        }
        #[cfg(test)]
        if self.take_injected_oom() {
            return Err(self.out_of_memory(
                0,
                format!("bind group {}: injected out of memory", kernel.entry),
            ));
        }
        let scope = self
            .device()
            .push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let group = self.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(kernel.entry),
            layout: &pipe.layout,
            entries: &entries,
        });
        if let Some(err) = self.pop(scope) {
            let bound = key.bufs.iter().map(|(_, _, size)| size).sum();
            return Err(self.out_of_memory(bound, format!("bind group {}: {err}", kernel.entry)));
        }
        c.bind_groups.fetch_add(1, Ordering::Relaxed);
        lock(&self.inner.binds).insert(key, group.clone(), &[&self.inner.fault, &self.inner.held]);
        Ok((pipe, group))
    }

    /// The cached `fault_hold` dispatch over this context's words.
    fn hold(&self) -> Result<(Arc<Pipe>, wgpu::BindGroup), OjasError> {
        let mut cached = lock(&self.inner.hold);
        if let Some(hit) = cached.as_ref() {
            // Kept apart from the bind cache so a read never creates a group
            // after `trim_pool` empties that cache; still a served dispatch.
            self.inner
                .counters
                .bind_hits
                .fetch_add(1, Ordering::Relaxed);
            return Ok(hit.clone());
        }
        let made = self.bind(&FAULT_HOLD, 0, 0, &self.inner.fault, &[&self.inner.held])?;
        *cached = Some(made.clone());
        Ok(made)
    }

    fn submit_locked(&self, rec: &mut Recorder) -> Option<wgpu::SubmissionIndex> {
        let encoder = rec.encoder.take();
        let index = if let Some(encoder) = encoder {
            if rec.slots > 0 {
                // Ordered after every earlier submission and before this one.
                let used = rec.slots * self.inner.param_stride as usize;
                self.inner
                    .queue()
                    .write_buffer(&self.inner.params, 0, &rec.params[..used]);
                rec.slots = 0;
            }
            let index = self.inner.queue().submit(std::iter::once(encoder.finish()));
            self.inner.counters.submits.fetch_add(1, Ordering::Relaxed);
            rec.dispatches = 0;
            Some(index)
        } else {
            // No encoder: still release scratch. A ring flush can submit the
            // commands that use a job's buffers before `commit` moves those
            // buffers onto the recorder, and returning here used to leave
            // the charge held until some later submit.
            None
        };
        if !rec.scratch.is_empty() {
            for s in rec.scratch.drain(..) {
                self.give_back(s.buf, s.bytes);
            }
            rec.scratch_bytes = 0;
        }
        index
    }

    /// True when an earlier call's scratch is still charged. The vec is the
    /// source of truth; `scratch_bytes` only feeds the flush threshold.
    fn recorder_holds_scratch(&self) -> bool {
        !lock(&self.inner.rec).scratch.is_empty()
    }

    /// Reserve `bytes` of `budget`. A refusal for want of room, while the
    /// recorder still holds an earlier call's scratch, submits that work (the
    /// scratch returns to the pool and its charge drops) and retries once; a
    /// second refusal is the error. Any other refusal, and a refusal with no
    /// scratch pending, is returned as it is: a submit cannot make room for
    /// it. This is the one reservation path for both scratch
    /// ([`Job::scratch`]) and an op's output (`WgpuBackend::out`), because an
    /// output charged while earlier scratch is pending would otherwise fail
    /// where a scratch of the same size would have submitted and gone on.
    /// Check the binding cap first ([`WgpuContext::check_bytes`]): a request
    /// past it is not pressure and a submit does not help.
    pub(crate) fn reserve(&self, budget: &Budget, bytes: u64) -> Result<Reservation, OjasError> {
        match budget.try_reserve(bytes) {
            Err(OjasError::CapacityExceeded { .. }) if self.recorder_holds_scratch() => {
                self.flush_pending_scratch();
                budget.try_reserve(bytes)
            }
            other => other,
        }
    }

    /// Submit the recorder when it holds scratch, so the charge drops and
    /// the buffers return to the pool. Does not wait: the next submission
    /// is ordered after this one. One call, no retry loop.
    fn flush_pending_scratch(&self) -> Option<wgpu::SubmissionIndex> {
        let mut rec = lock(&self.inner.rec);
        if rec.scratch.is_empty() {
            rec.scratch_bytes = 0;
            return None;
        }
        self.submit_locked(&mut rec)
    }

    fn wait(&self, index: wgpu::SubmissionIndex) -> Result<(), OjasError> {
        let total_budget = std::time::Duration::from_secs(120);
        if !self.has_abortable_cancel() {
            return self
                .inner
                .device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(index),
                    timeout: Some(total_budget),
                })
                .map(|_| ())
                .map_err(|err| self.failure(format!("poll: {err}")));
        }
        let deadline = std::time::Instant::now() + total_budget;
        loop {
            self.poll_cancel()?;
            let now = std::time::Instant::now();
            if now >= deadline {
                return Err(self.failure("poll: wait timed out after 120 s".to_string()));
            }
            let slice = self
                .chunk_wait()
                .min(deadline.saturating_duration_since(now));
            match self.inner.device.poll(wgpu::PollType::Wait {
                submission_index: Some(index.clone()),
                timeout: Some(slice),
            }) {
                Ok(_) => return Ok(()),
                Err(wgpu::PollError::Timeout) => continue,
                Err(err) => return Err(self.failure(format!("poll: {err}"))),
            }
        }
    }

    /// [`Self::read_observing`] for a boundary that can return only bytes
    /// (`DeviceBuffer::read_bytes`): the fault mask the read observed is
    /// deferred to the shared pair, for [`Self::take_faults`].
    pub(crate) fn read(
        &self,
        buf: &wgpu::Buffer,
        offset: u64,
        len: u64,
    ) -> Result<Vec<u8>, OjasError> {
        let (out, bits, first) = self.read_observing(buf, offset, len)?;
        if !bits.is_empty() || first != 0 {
            self.inner.faults.record(bits, first);
        }
        Ok(out)
    }

    /// Copy `len` bytes at `offset` of `buf` to the host after all recorded
    /// work, in pieces of at most [`read_piece`] bytes. The fault words ride
    /// in each piece's copy. Returns the bytes with the fault mask this read
    /// observed and its first op (+ 1), normalized
    /// ([`normalize_fault_words`]): the caller reports them itself, and they
    /// are not recorded anywhere else. A read that fails after it observed
    /// a fault defers it to the shared pair, since no caller gets a mask
    /// from an `Err`.
    pub(crate) fn read_observing(
        &self,
        buf: &wgpu::Buffer,
        offset: u64,
        len: u64,
    ) -> Result<(Vec<u8>, FaultMask, u32), OjasError> {
        let piece = read_piece(self.inner.limits.max_buffer_size);
        let end = offset
            .checked_add(len)
            .ok_or_else(|| backend_err("read window overflows"))?;
        if end.div_ceil(4) * 4 - (offset & !3) <= piece {
            return self.read_once(buf, offset, len);
        }
        let mut out = Vec::new();
        let want =
            usize::try_from(len).map_err(|_| backend_err("read exceeds the address space"))?;
        out.try_reserve_exact(want)
            .map_err(|_| OjasError::capacity_exceeded(len, 0, 0))?;
        let (mut bits, mut first) = (FaultMask::ZERO, 0u32);
        let mut at = offset;
        while at < end {
            self.poll_cancel()?;
            // Each piece starts on a word at or before `at` and spans at most
            // `piece` bytes, so its staging buffer fits.
            let to = ((at & !3) + piece).min(end);
            match self.read_once(buf, at, to - at) {
                Ok((bytes, b, f)) => {
                    out.extend_from_slice(&bytes);
                    bits |= b;
                    if first == 0 {
                        first = f;
                    }
                }
                Err(err) => {
                    if !bits.is_empty() || first != 0 {
                        self.inner.faults.record(bits, first);
                    }
                    return Err(err);
                }
            }
            at = to;
        }
        Ok((out, bits, first))
    }

    /// One piece of [`Self::read`]: its span, rounded out to words, plus the
    /// 32 fault bytes fit one staging buffer. The fault words ride in the
    /// same copy and are cleared. Returns the bytes and the normalized mask
    /// this piece observed; if the error check after it fails, the mask is
    /// deferred to the shared pair and the error returned.
    fn read_once(
        &self,
        buf: &wgpu::Buffer,
        offset: u64,
        len: u64,
    ) -> Result<(Vec<u8>, FaultMask, u32), OjasError> {
        let start = offset & !3;
        let end = (offset + len).div_ceil(4) * 4;
        let span = end - start;
        let stage_bytes = span + HOLD_SLOT_BYTES;
        let staging = self.staging(stage_bytes)?;
        let (hold_pipe, hold_group) = self.hold()?;
        let mut lease = self.inner.slots.lease()?;
        #[cfg(test)]
        self.fire(wgfadv::Stage::AfterLease)?;
        let index = {
            let mut rec = lock(&self.inner.rec);
            if rec.slots >= self.inner.param_slots {
                self.submit_locked(&mut rec);
            }
            // The lease owns the folded orphans until `submitted` below.
            let words = lease.record();
            #[cfg(test)]
            self.fire(wgfadv::Stage::AfterRecord)?;
            let at = rec.slot(&words, self.inner.param_stride);
            let encoder = rec.encoder.get_or_insert_with(|| self.encoder());
            if span > 0 {
                encoder.copy_buffer_to_buffer(buf, start, &staging, 0, span);
            }
            // Move the live fault words (and any orphans) into this read's
            // slot and copy the slot out. The slot is this read's alone until
            // the host has seen the copy, so nothing needs releasing.
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ojas-fault-hold"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&hold_pipe.pipeline);
                pass.set_bind_group(0, &hold_group, &[at]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            encoder.copy_buffer_to_buffer(
                &self.inner.held,
                lease.offset(),
                &staging,
                span,
                HOLD_SLOT_BYTES,
            );
            let index = self.submit_locked(&mut rec);
            if index.is_some() {
                lease.submitted();
            }
            index
        };
        let index = index.ok_or_else(|| backend_err("read recorded no commands"))?;
        let (sender, receiver) = std::sync::mpsc::channel();
        staging
            .slice(..stage_bytes)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        #[cfg(test)]
        self.fire(wgfadv::Stage::BeforeWait)?;
        self.wait(index)?;
        #[cfg(test)]
        self.fire(wgfadv::Stage::AfterWait)?;
        #[cfg(test)]
        if self.inner.fail_next_read.swap(false, Ordering::Relaxed) || self.fail_countdown_expired()
        {
            return Err(self.failure("injected read failure".to_string()));
        }
        // Another thread's poll may be the one that runs this callback, and it
        // can land just after our poll returns.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
        let mapped = loop {
            match receiver.recv_timeout(std::time::Duration::from_millis(1)) {
                Ok(result) => break result,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(
                        self.failure("map callback was dropped without running".to_string())
                    );
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    self.poll_cancel()?;
                    if std::time::Instant::now() >= deadline {
                        return Err(
                            self.failure("map callback did not run within 120 s".to_string())
                        );
                    }
                    self.inner
                        .device
                        .poll(wgpu::PollType::Poll)
                        .map_err(|err| self.failure(format!("poll: {err}")))?;
                }
            }
        };
        mapped.map_err(|err| self.failure(format!("map_async: {err}")))?;
        #[cfg(test)]
        self.fire(wgfadv::Stage::AfterMap)?;
        let (out, bits, first) = {
            let view = staging
                .slice(..stage_bytes)
                .get_mapped_range()
                .map_err(|err| self.failure(format!("get_mapped_range: {err}")))?;
            let s = span as usize;
            let word = |i: usize| {
                let mut w = [0u8; 4];
                w.copy_from_slice(&view[s + 4 * i..s + 4 * i + 4]);
                u32::from_le_bytes(w)
            };
            let lo = (offset - start) as usize;
            let bits = FaultMask::from_words([
                word(0),
                word(1),
                word(2),
                word(3),
                word(4),
                word(5),
                word(6),
            ]);
            (view[lo..lo + len as usize].to_vec(), bits, word(7))
        };
        staging.unmap();
        // The host has the pair: only now is the slot free to hand out again.
        lease.seen();
        // Unmapped and idle again: the next read may take it.
        self.staging_back(staging);
        #[cfg(test)]
        if raw_pair_is_torn(bits, first) {
            self.inner.torn_pairs.fetch_add(1, Ordering::Relaxed);
        }
        let (bits, first) = normalize_fault_words(bits, first);
        let c = &self.inner.counters;
        c.reads.fetch_add(1, Ordering::Relaxed);
        c.read_bytes.fetch_add(len, Ordering::Relaxed);
        if let Err(err) = self.check_errors() {
            if !bits.is_empty() || first != 0 {
                self.inner.faults.record(bits, first);
            }
            return Err(err);
        }
        Ok((out, bits, first))
    }

    /// Submit everything recorded and wait for it. This boundary returns no
    /// mask, so a fault it observes is deferred to the shared pair and the
    /// next `sync`, `download`, `clip_grad_norm` or `adamw_step` of the
    /// backend takes it. `WgpuBackend::sync` uses `Self::sync_observed`
    /// instead and reports its own observation itself.
    pub fn sync(&self) -> Result<(), OjasError> {
        self.read(&self.inner.fault, 0, 0).map(|_| ())
    }

    /// [`Self::sync`] handing the fault mask and first op (+ 1) it observed
    /// to the caller, who reports them; nothing is recorded.
    pub(crate) fn sync_observed(&self) -> Result<(FaultMask, u32), OjasError> {
        let (_, bits, first) = self.read_observing(&self.inner.fault, 0, 0)?;
        Ok((bits, first))
    }

    /// Queue one uncaptured-error message as the device callback would.
    #[cfg(test)]
    pub(crate) fn push_uncaptured(&self, msg: &str) {
        lock(&self.inner.errors).push(msg.to_string());
    }

    /// Record a device-lost message as the lost callback would.
    #[cfg(test)]
    pub(crate) fn record_loss(&self, msg: &str) {
        *lock(&self.inner.lost) = Some(msg.to_string());
    }

    /// Let `n` reads (pieces of one [`WgpuContext::read`], or separate
    /// reads) complete, then fail the next one once its submission is done:
    /// deterministic, for a failure after earlier pieces observed a fault.
    /// `fail_read_after(0)` is [`Self::fail_next_read`].
    #[cfg(test)]
    pub(crate) fn fail_read_after(&self, n: u32) {
        self.inner.fail_countdown.store(n + 1, Ordering::SeqCst);
    }

    /// Counts a read down; true on the one that was armed to fail.
    #[cfg(test)]
    fn fail_countdown_expired(&self) -> bool {
        let countdown = &self.inner.fail_countdown;
        // Armed and read from one thread, as the tests do; 0 means unarmed.
        countdown.load(Ordering::SeqCst) != 0 && countdown.fetch_sub(1, Ordering::SeqCst) == 1
    }

    /// Make the next [`WgpuContext::read`] fail once its submission is done.
    #[cfg(test)]
    pub(crate) fn fail_next_read(&self) {
        self.inner.fail_next_read.store(true, Ordering::Relaxed);
    }

    /// Lease a hold slot as a read does, for the tests that exhaust them.
    #[cfg(test)]
    pub(crate) fn lease_hold_slot(
        &self,
        wait: std::time::Duration,
    ) -> Result<HoldLease<'_>, OjasError> {
        self.inner.slots.lease_within(wait)
    }

    /// Raw torn pairs the reads of this context copied out so far.
    #[cfg(test)]
    pub(crate) fn torn_pairs(&self) -> u64 {
        self.inner.torn_pairs.load(Ordering::Relaxed)
    }

    /// `(bits, first)` deferred to the shared pair since the last call, then
    /// cleared: every faulting op's bit (bit `i` for op index `i`), and the
    /// fault id (index plus one) of the first of them, 0 when none. Only
    /// the boundaries that return no mask (and failed reads) put anything
    /// here; a read that hands its mask to its caller does not.
    pub(crate) fn take_faults(&self) -> (FaultMask, u32) {
        self.inner.faults.take()
    }

    /// Defer a mask a caller observed through [`Self::read_observing`] but
    /// cannot report (its own read failed afterwards) to the shared pair.
    pub(crate) fn defer_faults(&self, bits: FaultMask, first: u32) {
        self.inner.faults.record(bits, first);
    }

    /// The error for a failed device call (a wait, a map, or a buffer,
    /// shader, pipeline or bind group it creates): [`OjasError::DeviceLost`]
    /// when the device-lost callback has fired, naming the loss, otherwise
    /// [`OjasError::Backend`].
    fn failure(&self, detail: String) -> OjasError {
        if lock(&self.inner.lost).is_none() {
            // wgpu runs the lost callback from a poll that finds the queue
            // empty, but a wait on a submission the destroyed device refused
            // fails before that point. Wait (bounded) for the last accepted
            // submission so a pending loss is delivered. Its own result is
            // not the error being reported, so it is deliberately dropped.
            let _delivered = self.inner.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(5)),
            });
        }
        // A device call that fails reports the sticky uncaptured errors
        // with it, so the caller sees what wgpu said about the same device.
        let pending = lock(&self.inner.errors).report();
        let detail = if pending.is_empty() {
            detail
        } else {
            format!("{detail}; wgpu reported: {}", pending.join("; "))
        };
        match lock(&self.inner.lost).as_deref() {
            Some(lost) => device_lost(format!("{detail}; {lost}")),
            None => backend_err(detail),
        }
    }

    /// Every uncaptured wgpu error the context has recorded (with a count of
    /// those past the cap) and a lost device, on every call from the first
    /// error on, from every thread and clone: nothing is cleared, so the
    /// context fails until it is reopened. [`OjasError::DeviceLost`] once the
    /// device is lost, [`OjasError::Backend`] for errors alone.
    pub(crate) fn check_errors(&self) -> Result<(), OjasError> {
        let lost = lock(&self.inner.lost).clone();
        let mut errors = lock(&self.inner.errors).report();
        if errors.is_empty() && lost.is_none() {
            return Ok(());
        }
        let is_lost = lost.is_some();
        let mut parts: Vec<String> = lost.into_iter().collect();
        parts.append(&mut errors);
        let detail = format!("wgpu reported: {}", parts.join("; "));
        Err(if is_lost {
            device_lost(detail)
        } else {
            backend_err(detail)
        })
    }

    fn encoder(&self) -> wgpu::CommandEncoder {
        self.inner
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ojas-batch"),
            })
    }

    /// An idle `MAP_READ` buffer of at least `bytes`: a kept one of the
    /// same power-of-two size, or a new one.
    fn staging(&self, bytes: u64) -> Result<wgpu::Buffer, OjasError> {
        let size = staging_size(bytes);
        {
            let mut cache = lock(&self.inner.staging);
            if let Some(i) = cache.free.iter().position(|b| b.size() == size) {
                let buf = cache.free.swap_remove(i);
                cache.bytes = cache.bytes.saturating_sub(size);
                return Ok(buf);
            }
        }
        self.inner
            .counters
            .staging_creates
            .fetch_add(1, Ordering::Relaxed);
        self.new_buffer(
            "a staging buffer",
            &wgpu::BufferDescriptor {
                label: Some("ojas-staging"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        )
    }

    /// Keep an unmapped staging buffer for a later read, within
    /// [`STAGING_CACHE_BYTES`].
    fn staging_back(&self, buf: wgpu::Buffer) {
        let mut cache = lock(&self.inner.staging);
        let size = buf.size();
        if cache.bytes.saturating_add(size) <= STAGING_CACHE_BYTES {
            cache.bytes += size;
            cache.free.push(buf);
        }
    }
}

/// The staging size a read of `bytes` uses: the next power of two, at least
/// [`STAGING_MIN_BYTES`].
fn staging_size(bytes: u64) -> u64 {
    bytes.max(STAGING_MIN_BYTES).next_power_of_two()
}

/// Span bytes one piece of a read copies on a device whose buffers hold at
/// most `max_buffer_size` bytes: the largest power of two within that and
/// [`READ_STAGING_BYTES`] (at least [`STAGING_MIN_BYTES`]), less the 16
/// fault bytes that ride with it. A multiple of 4.
fn read_piece(max_buffer_size: u64) -> u64 {
    let cap = max_buffer_size.min(READ_STAGING_BYTES);
    let stage = if cap.is_power_of_two() {
        cap
    } else {
        cap.next_power_of_two() / 2
    };
    stage.max(STAGING_MIN_BYTES) - HOLD_SLOT_BYTES
}

/// Slots of `stride` bytes the parameter ring has on a device whose buffers
/// hold at most `max_buffer_size` bytes: [`PARAM_SLOTS`], or as many as fit.
/// A device without room for one slot is refused.
fn ring_slots(max_buffer_size: u64, stride: u64) -> Result<usize, DeviceError> {
    let fit = usize::try_from(max_buffer_size / stride).unwrap_or(usize::MAX);
    match fit.min(PARAM_SLOTS) {
        0 => Err(DeviceError::Capacity {
            kind: Device::Vulkan,
            detail: format!(
                "ojas-params: a {stride}-byte parameter slot is past the device's \
                 {max_buffer_size}-byte buffer limit"
            ),
        }),
        slots => Ok(slots),
    }
}

/// The parameter ring: `slots` slots of `stride` bytes. Validation errors
/// are caught too: a ring the device refused would otherwise fail every
/// later submission without saying why.
fn param_ring(
    device: &wgpu::Device,
    stride: u64,
    slots: usize,
) -> Result<wgpu::Buffer, DeviceError> {
    let invalid = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ojas-params"),
        size: stride * slots as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let oom = pollster::block_on(oom.pop());
    let invalid = pollster::block_on(invalid.pop());
    if let Some(err) = oom.or(invalid) {
        return Err(DeviceError::Capacity {
            kind: Device::Vulkan,
            detail: format!("ojas-params: {err}"),
        });
    }
    Ok(buf)
}

/// A 16-byte storage buffer of four zero words.
fn zeroed_words(
    device: &wgpu::Device,
    label: &str,
    bytes: u64,
) -> Result<wgpu::Buffer, DeviceError> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes,
        usage: storage_usage(),
        mapped_at_creation: true,
    });
    if let Some(err) = pollster::block_on(scope.pop()) {
        return Err(DeviceError::Capacity {
            kind: Device::Vulkan,
            detail: format!("{label}: {err}"),
        });
    }
    {
        let mut view = buf
            .slice(..)
            .get_mapped_range_mut()
            .map_err(|err| gpu_error(format!("{label} map: {err}")))?;
        view.copy_from_slice(&vec![0u8; bytes as usize]);
    }
    buf.unmap();
    Ok(buf)
}

/// Upper bound `want` by `cap`, one field at a time.
fn cap_limits(have: &wgpu::Limits, cap: &wgpu::Limits) -> wgpu::Limits {
    let mut out = have.clone();
    out.max_storage_buffer_binding_size = have
        .max_storage_buffer_binding_size
        .min(cap.max_storage_buffer_binding_size);
    out.max_buffer_size = have.max_buffer_size.min(cap.max_buffer_size);
    out.max_compute_workgroup_storage_size = have
        .max_compute_workgroup_storage_size
        .min(cap.max_compute_workgroup_storage_size);
    out.max_compute_workgroups_per_dimension = have
        .max_compute_workgroups_per_dimension
        .min(cap.max_compute_workgroups_per_dimension);
    out.max_storage_buffers_per_shader_stage = have
        .max_storage_buffers_per_shader_stage
        .min(cap.max_storage_buffers_per_shader_stage);
    out
}

enum Step {
    Dispatch {
        pipe: Arc<Pipe>,
        group: wgpu::BindGroup,
        words: [u32; 16],
        grid: (u32, u32, u32),
    },
    Clear(wgpu::Buffer),
    Copy {
        src: wgpu::Buffer,
        src_offset: u64,
        dst: wgpu::Buffer,
        dst_offset: u64,
        size: u64,
    },
}

/// The commands of one op. Nothing reaches the encoder until [`Job::commit`].
pub(crate) struct Job<'a> {
    ctx: &'a WgpuContext,
    budget: &'a Budget,
    fault_id: u32,
    local_fault: Option<wgpu::Buffer>,
    steps: Vec<Step>,
    scratch: Vec<Scratch>,
}

impl Job<'_> {
    /// `params` fill words 0..15; word 15 is this op's fault id.
    pub fn dispatch(
        &mut self,
        kernel: &Kernel,
        params: &[u32],
        bufs: &[&dyn Binding],
        grid: (u32, u32, u32),
    ) -> Result<(), OjasError> {
        let max = self.ctx.limits().max_compute_workgroups_per_dimension;
        for dim in [grid.0, grid.1, grid.2] {
            if dim == 0 || dim > max {
                return Err(OjasError::OutOfRange {
                    op: kernel.entry,
                    detail: format!("grid {grid:?} is outside 1..={max} per axis"),
                });
            }
        }
        let fault = self.local_fault.as_ref().unwrap_or(&self.ctx.inner.fault);
        let (pipe, group) = self
            .ctx
            .bind(kernel, params.len(), self.fault_id, fault, bufs)?;
        let mut words = [0u32; 16];
        words[..params.len()].copy_from_slice(params);
        words[15] = self.fault_id;
        self.steps.push(Step::Dispatch {
            pipe,
            group,
            words,
            grid,
        });
        Ok(())
    }

    /// Dispatch a dynamically compiled IR pipeline with explicit storage slots.
    pub fn dispatch_ir(
        &mut self,
        pipe: Arc<Pipe>,
        entry: &'static str,
        slots: &[Slot],
        params: &[u32],
        bufs: &[&dyn Binding],
        grid: (u32, u32, u32),
    ) -> Result<(), OjasError> {
        let max = self.ctx.limits().max_compute_workgroups_per_dimension;
        for dim in [grid.0, grid.1, grid.2] {
            if dim == 0 || dim > max {
                return Err(OjasError::OutOfRange {
                    op: entry,
                    detail: format!("grid {grid:?} is outside 1..={max} per axis"),
                });
            }
        }
        if self.fault_id > FAULT_OPS {
            return Err(backend_err(format!(
                "{entry}: fault id {} is past the {FAULT_OPS} ops the fault words hold",
                self.fault_id
            )));
        }
        if bufs.len() != slots.len() {
            return Err(backend_err(format!(
                "{entry} takes {} buffers, given {}",
                slots.len(),
                bufs.len()
            )));
        }
        if params.len() > 15 {
            return Err(backend_err(format!("{entry}: too many parameters")));
        }
        let fault = self.local_fault.as_ref().unwrap_or(&self.ctx.inner.fault);
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &self.ctx.inner.params,
                    offset: 0,
                    size: NonZeroU64::new(PARAM_BYTES),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: fault.as_entire_binding(),
            },
        ];
        let mut bound_bytes = 0u64;
        for (slot, b) in slots.iter().zip(bufs) {
            let binding = match *slot {
                Slot::R(idx) | Slot::W(idx) => idx,
            };
            let (offset, size) = b.range();
            bound_bytes = bound_bytes.saturating_add(size);
            entries.push(wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: b.buffer(),
                    offset,
                    size: NonZeroU64::new(size),
                }),
            });
        }
        let scope = self
            .ctx
            .device()
            .push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let group = self
            .ctx
            .device()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(entry),
                layout: &pipe.layout,
                entries: &entries,
            });
        if let Some(err) = self.ctx.pop(scope) {
            return Err(self
                .ctx
                .out_of_memory(bound_bytes, format!("IR bind group {entry}: {err}")));
        }
        self.ctx
            .inner
            .counters
            .bind_groups
            .fetch_add(1, Ordering::Relaxed);
        let mut words = [0u32; 16];
        words[..params.len()].copy_from_slice(params);
        words[15] = self.fault_id;
        self.steps.push(Step::Dispatch {
            pipe,
            group,
            words,
            grid,
        });
        Ok(())
    }

    /// Bind `word` (16 bytes, cleared here) as binding 1 of every dispatch
    /// recorded after this call, in place of the context's fault word, until
    /// [`Job::global_fault`]. An op that must decide on the device whether
    /// *this* call faulted reads `word` back as an input; the context's word
    /// may still hold an unobserved bit from an earlier call.
    pub fn local_fault(&mut self, word: &wgpu::Buffer) {
        self.clear(word);
        self.local_fault = Some(word.clone());
    }

    /// Bind the context's fault word again.
    pub fn global_fault(&mut self) {
        self.local_fault = None;
    }

    pub fn clear(&mut self, buf: &wgpu::Buffer) {
        self.steps.push(Step::Clear(buf.clone()));
    }

    /// Copy `size` bytes from `src_offset` within `src`'s bound range to the
    /// start of `dst`.
    pub fn copy(&mut self, src: &dyn Binding, src_offset: u64, dst: &wgpu::Buffer, size: u64) {
        self.copy_to(src, src_offset, dst, 0, size);
    }

    /// Copy `size` bytes from `src_offset` within `src`'s bound range to
    /// `dst_offset` in `dst`.
    pub fn copy_to(
        &mut self,
        src: &dyn Binding,
        src_offset: u64,
        dst: &wgpu::Buffer,
        dst_offset: u64,
        size: u64,
    ) {
        self.steps.push(Step::Copy {
            src: src.buffer().clone(),
            src_offset: src.range().0 + src_offset,
            dst: dst.clone(),
            dst_offset,
            size,
        });
    }

    /// Device scratch charged to the budget until its commands are submitted.
    ///
    /// Valid only for the commands this job records: at the next submit, by
    /// any thread, the buffer goes back to the pool and another caller may
    /// take and overwrite it. A value the host reads back in a later
    /// submission must live in a buffer the caller holds (a tensor from the
    /// backend's `out`), not in scratch.
    ///
    /// [`ojas_core::BackendCore::optimizer_scratch_bytes`] is an upper bound on
    /// what one call reserves. Scratch from an earlier call stays charged
    /// until that call is submitted, so a budget sized to the operands plus
    /// one call's figure can refuse a later call. That refusal, and only
    /// that one, submits the recorder and retries the reservation once. A
    /// second refusal is the error. The failing call has not committed, so
    /// its parameter is unchanged.
    pub fn scratch(&mut self, bytes: u64) -> Result<wgpu::Buffer, OjasError> {
        self.ctx.check_bytes(bytes, self.budget)?;
        let charge = self.ctx.reserve(self.budget, bytes)?;
        let buf = self.ctx.alloc(bytes)?;
        self.scratch.push(Scratch {
            buf: buf.clone(),
            bytes,
            _charge: charge,
        });
        Ok(buf)
    }

    /// Byte alignment a storage binding's offset needs on this device.
    pub fn storage_offset_alignment(&self) -> u64 {
        self.ctx.storage_offset_alignment()
    }

    /// Count one operand compacted for want of an aligned binding.
    pub fn note_offset_copy(&self) {
        self.ctx.note_offset_copy();
    }

    /// Small host-built index data, uploaded through a mapped buffer.
    pub fn upload_u32(&mut self, data: &[u32]) -> Result<wgpu::Buffer, OjasError> {
        let bytes = (data.len() as u64) * 4;
        self.ctx.check_bytes(bytes, self.budget)?;
        let charge = self.budget.try_reserve(bytes)?;
        let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let buf = self.ctx.mapped(bytes, storage_usage(), &raw)?;
        let c = &self.ctx.inner.counters;
        c.uploads.fetch_add(1, Ordering::Relaxed);
        c.upload_bytes.fetch_add(bytes, Ordering::Relaxed);
        self.scratch.push(Scratch {
            buf: buf.clone(),
            bytes,
            _charge: charge,
        });
        Ok(buf)
    }

    /// Record every step into the shared encoder. Consecutive dispatches share
    /// one compute pass; wgpu orders dispatches that touch the same buffer.
    /// When the parameter ring is full, what is recorded is submitted and
    /// the job goes on in a new encoder; submissions run in order, so the
    /// split changes nothing the job computes.
    pub fn commit(self) -> Result<(), OjasError> {
        let ctx = self.ctx;
        // Recording an op makes no device call that could fail on a lost
        // device (its parameters go to the ring, its bind group may be
        // cached), so a loss already delivered is refused here, by name,
        // before anything reaches the encoder.
        if let Some(lost) = lock(&ctx.inner.lost).clone() {
            return Err(device_lost(format!("recording an op: {lost}")));
        }
        ctx.poll_cancel()?;
        let (stride, ring) = (ctx.inner.param_stride, ctx.inner.param_slots);
        let abortable = ctx.has_abortable_cancel();
        let chunk_limit = if abortable {
            ctx.inner
                .chunk_dispatches
                .load(Ordering::Relaxed)
                .max(1)
                .min(ring)
        } else {
            ring
        };
        let mut rec = lock(&ctx.inner.rec);
        let mut dispatched = 0usize;
        let mut batch_dispatched = 0usize;
        let mut i = 0;
        while i < self.steps.len() {
            if matches!(self.steps[i], Step::Dispatch { .. })
                && (rec.slots >= ring || (abortable && batch_dispatched >= chunk_limit))
            {
                ctx.submit_locked(&mut rec);
                batch_dispatched = 0;
                if abortable {
                    if let Err(err) = ctx.poll_cancel() {
                        rec.encoder = None;
                        rec.slots = 0;
                        rec.dispatches = 0;
                        return Err(err);
                    }
                }
            }
            let rec = &mut *rec;
            let encoder = rec.encoder.get_or_insert_with(|| ctx.encoder());
            match &self.steps[i] {
                Step::Dispatch { .. } => {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("ojas-op"),
                        timestamp_writes: None,
                    });
                    while let Some(Step::Dispatch {
                        pipe,
                        group,
                        words,
                        grid,
                    }) = self.steps.get(i)
                    {
                        if rec.slots >= ring || (abortable && batch_dispatched >= chunk_limit) {
                            break;
                        }
                        let at = put_slot(&mut rec.params, &mut rec.slots, words, stride);
                        pass.set_pipeline(&pipe.pipeline);
                        pass.set_bind_group(0, group, &[at]);
                        pass.dispatch_workgroups(grid.0, grid.1, grid.2);
                        dispatched += 1;
                        batch_dispatched += 1;
                        i += 1;
                    }
                }
                Step::Clear(buf) => {
                    encoder.clear_buffer(buf, 0, None);
                    i += 1;
                }
                Step::Copy {
                    src,
                    src_offset,
                    dst,
                    dst_offset,
                    size,
                } => {
                    encoder.copy_buffer_to_buffer(src, *src_offset, dst, *dst_offset, *size);
                    i += 1;
                }
            }
        }
        rec.scratch.extend(self.scratch);
        rec.note_scratch();
        rec.dispatches += dispatched;
        ctx.inner
            .counters
            .dispatches
            .fetch_add(dispatched as u64, Ordering::Relaxed);
        let scratch_at = ctx.inner.scratch_flush_at.load(Ordering::Relaxed);
        let scratch_full = rec.scratch_bytes > 0 && rec.scratch_bytes >= scratch_at;
        let flush_limit = if abortable {
            ctx.inner.flush_at.load(Ordering::Relaxed).min(chunk_limit)
        } else {
            ctx.inner.flush_at.load(Ordering::Relaxed)
        };
        if rec.dispatches >= flush_limit || scratch_full {
            ctx.submit_locked(&mut rec);
        }
        Ok(())
    }
}

/// Device memory behind a wgpu tensor. Dropping it returns the buffer to the
/// pool. A U32 upload keeps a host copy of its values (`shadow`) so token ids
/// and targets are validated without a device read. A U32 tensor a kernel
/// produced (`argmax_rows`) has no shadow; `below` bounds its values.
pub struct WgpuBuffer {
    buf: Option<wgpu::Buffer>,
    bytes: u64,
    ctx: Arc<Inner>,
    shadow: Option<Arc<[u32]>>,
    below: Option<u32>,
}

impl WgpuBuffer {
    pub(crate) fn raw(&self) -> Result<&wgpu::Buffer, OjasError> {
        self.buf
            .as_ref()
            .ok_or_else(|| backend_err("device buffer was already released"))
    }

    pub(crate) fn context(&self) -> &Arc<Inner> {
        &self.ctx
    }

    /// The context this buffer was created on, which any read of it must go
    /// through, whichever backend asked.
    pub(crate) fn owner(&self) -> WgpuContext {
        WgpuContext {
            inner: Arc::clone(&self.ctx),
        }
    }

    pub(crate) fn shadow(&self) -> Option<&Arc<[u32]>> {
        self.shadow.as_ref()
    }

    /// Every value of this U32 buffer is below the bound, by construction.
    pub(crate) fn below(&self) -> Option<u32> {
        self.below
    }

    /// The same buffer, marked as holding U32 values below `bound`.
    pub(crate) fn bounded(mut self, bound: u32) -> Self {
        self.below = Some(bound);
        self
    }
}

impl std::fmt::Debug for WgpuBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WgpuBuffer")
            .field("bytes", &self.bytes)
            .field("shadow", &self.shadow.as_ref().map(|s| s.len()))
            .finish()
    }
}

impl Drop for WgpuBuffer {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.ctx
                .counters
                .resident_bytes
                .fetch_sub(self.bytes, Ordering::Relaxed);
            WgpuContext {
                inner: Arc::clone(&self.ctx),
            }
            .give_back(buf, self.bytes);
        }
    }
}

impl DeviceBuffer for WgpuBuffer {
    fn backend(&self) -> BackendId {
        BackendId::Wgpu
    }

    fn byte_len(&self) -> usize {
        self.bytes as usize
    }

    fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, OjasError> {
        let ctx = WgpuContext {
            inner: Arc::clone(&self.ctx),
        };
        ctx.read(self.raw()?, offset as u64, len as u64)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_list_refuses_a_new_size_once_the_key_cap_is_full() {
        // Pre-fix, give_back inserted every distinct size until POOL_CAP_BYTES.
        // Sixteen-byte buffers could add millions of HashMap keys.
        let mut keys = 0usize;
        let mut bytes = 0u64;
        for n in 1..10_000u64 {
            let size = n.saturating_mul(4);
            if pool_accepts(false, keys, bytes, size) {
                keys += 1;
                bytes = bytes.saturating_add(size);
            }
        }
        assert!(keys <= POOL_MAX_KEYS, "free-list grew to {keys} keys");
        assert!(!pool_accepts(false, POOL_MAX_KEYS, 0, 16));
        assert!(pool_accepts(true, POOL_MAX_KEYS, 0, 16));
        assert!(!pool_accepts(true, 1, POOL_CAP_BYTES, 16));
    }

    #[test]
    fn a_cpu_adapter_needs_the_explicit_opt_in() {
        use wgpu::DeviceType::{Cpu, DiscreteGpu, IntegratedGpu, Other, VirtualGpu};
        for opt_in in [
            None,
            Some(""),
            Some("0"),
            Some("true"),
            Some("yes"),
            Some(" 1"),
        ] {
            assert!(
                !admits_adapter(Cpu, opt_in),
                "{opt_in:?} admitted a CPU adapter"
            );
        }
        assert!(admits_adapter(Cpu, Some("1")));
        for kind in [DiscreteGpu, IntegratedGpu, VirtualGpu, Other] {
            assert!(admits_adapter(kind, None), "{kind:?}");
            assert!(admits_adapter(kind, Some("0")), "{kind:?}");
        }
    }

    /// An allocation the device refuses for want of memory is tried once
    /// more after the pool is released, for tensors, uploads and staging
    /// alike, as Metal recycles and retries. Before, the first refusal
    /// failed the call while up to `POOL_CAP_BYTES` of idle buffers stayed
    /// pooled. A second refusal is the error and names the retry.
    #[test]
    fn an_out_of_memory_allocation_is_retried_once_after_releasing_the_pool() {
        let ctx = WgpuContext::open().expect("wgpu adapter");
        drop(ctx.tensor_buffer(1 << 20).expect("alloc"));
        assert_eq!(ctx.pooled_bytes(), 1 << 20, "a freed buffer is pooled");
        ctx.fail_next_allocs(1);
        let b = ctx.tensor_buffer(2 << 20).expect("the retry allocates");
        assert_eq!(ctx.pooled_bytes(), 0, "the retry released the pool first");
        assert_eq!(ctx.stats().alloc_retries, 1);
        drop(b);
        ctx.fail_next_allocs(1);
        let up = ctx
            .upload_tensor(
                &ojas_core::Tensor::from_f32(&[1.0; 16], &[16], &Budget::new(1 << 20)).unwrap(),
                None,
            )
            .expect("an upload retries");
        assert_eq!(ctx.stats().alloc_retries, 2);
        drop(up);
        ctx.fail_next_allocs(1);
        ctx.sync().expect("a read's staging buffer retries");
        assert_eq!(ctx.stats().alloc_retries, 3);
        ctx.fail_next_allocs(2);
        let err = ctx.tensor_buffer(3 << 20).expect_err("two refusals fail");
        // The error scope that caught it filters for out-of-memory alone, so
        // a second refusal is the typed capacity error (as Metal's is), not
        // a `Backend` string a caller must read.
        assert!(
            matches!(&err, OjasError::CapacityExceeded { requested, cap, .. }
                if *requested == 3 << 20 && *cap > 0),
            "{err:?}"
        );
        assert_eq!(ctx.stats().alloc_retries, 4);
        ctx.tensor_buffer(3 << 20)
            .expect("a later allocation is unaffected");
    }

    /// A bind group the device refuses for want of memory is the typed
    /// capacity error too, and the refusal does not poison the cache: the
    /// next attempt builds the group.
    #[test]
    fn a_bind_group_out_of_memory_is_capacity_exceeded() {
        let ctx = WgpuContext::open().expect("wgpu adapter");
        ctx.fail_next_allocs(1);
        let err = ctx.hold().map(drop).expect_err("the group is refused");
        assert!(
            matches!(&err, OjasError::CapacityExceeded { .. }),
            "{err:?}"
        );
        ctx.hold().expect("a later attempt builds the group");
    }

    /// A cached bind group holds its buffers alive, so a buffer the pool
    /// will not keep must leave the cache with every group that binds it,
    /// and only those; trimming the pool empties the cache.
    #[test]
    fn a_buffer_the_pool_refuses_leaves_the_bind_group_cache() {
        let ctx = WgpuContext::open().expect("wgpu adapter");
        let budget = Budget::new(1 << 30);
        let kept = ctx.alloc(1 << 12).expect("alloc");
        let other = ctx.alloc(1 << 12).expect("alloc");
        let gone = ctx.alloc(1 << 12).expect("alloc");
        let kernel = Kernel {
            module: WgslModule::Pointwise,
            entry: "add_inplace",
            slots: &[Slot::R(2), Slot::W(6)],
        };
        for (a, b) in [(&kept, &gone), (&gone, &other), (&kept, &other)] {
            let mut job = ctx.job(&budget, 0);
            job.dispatch(&kernel, &[1], &[a, b], (1, 1, 1)).unwrap();
            job.commit().unwrap();
        }
        ctx.sync().unwrap();
        let groups = |ctx: &WgpuContext| lock(&ctx.inner.binds).groups.len();
        // Three op groups and the read's fault hold.
        assert_eq!(groups(&ctx), 4);
        // Past every cap the pool has: refused, so forgotten.
        lock(&ctx.inner.pool).bytes = POOL_CAP_BYTES;
        ctx.give_back(gone.clone(), 1 << 12);
        assert_eq!(
            groups(&ctx),
            2,
            "only the two groups binding the freed buffer go"
        );
        {
            let binds = lock(&ctx.inner.binds);
            assert!(!binds.by_buf.contains_key(&gone));
            assert!(binds
                .by_buf
                .values()
                .flatten()
                .all(|k| k.buffers().all(|b| b != &gone)));
        }
        lock(&ctx.inner.pool).bytes = 0;
        ctx.trim_pool();
        assert_eq!(groups(&ctx), 0);
    }

    /// The drop and its thread race on one state: whatever the order, the
    /// count is back to 0 once both have run, a parked drop is counted until
    /// its thread reaps it, and the count never reads past the drops that
    /// could be parked (it wrapped to `usize::MAX` when the uncount could
    /// run before the count, which refused every open).
    #[test]
    fn parking_and_reaping_race_without_wrapping_the_count() {
        const ROUNDS: usize = 5_000;
        let parked = Arc::new(AtomicUsize::new(0));
        let seen_max = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let watcher = {
            let (parked, seen_max, stop) = (parked.clone(), seen_max.clone(), stop.clone());
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    seen_max.fetch_max(parked.load(Ordering::Acquire), Ordering::Relaxed);
                }
            })
        };
        let mut parked_rounds = 0usize;
        for _ in 0..ROUNDS {
            let state = Arc::new(AtomicU8::new(DROP_RUNNING));
            let reaper = {
                let (state, parked) = (state.clone(), parked.clone());
                std::thread::spawn(move || reap(&state, &parked))
            };
            if park(&state, &parked) {
                parked_rounds += 1;
            }
            reaper.join().unwrap();
            assert_eq!(parked.load(Ordering::Acquire), 0, "the count leaked");
            assert_eq!(state.load(Ordering::Acquire), DROP_DONE);
        }
        stop.store(true, Ordering::Relaxed);
        watcher.join().unwrap();
        // One round at a time: at most the drop's own count, briefly.
        assert!(seen_max.load(Ordering::Relaxed) <= 1, "{seen_max:?}");
        eprintln!("{parked_rounds} of {ROUNDS} rounds parked before their thread reaped");
        // A thread that finished first is never counted.
        let state = AtomicU8::new(DROP_RUNNING);
        reap(&state, &parked);
        assert!(!park(&state, &parked));
        assert_eq!(parked.load(Ordering::Acquire), 0);
    }

    /// Drops still holding their devices bound how many more contexts may
    /// open: below the cap one opens, at it the open is a capacity error
    /// naming the count.
    #[test]
    fn opens_are_refused_while_too_many_drops_hold_their_devices() {
        for n in 0..MAX_PARKED_DROPS {
            assert!(admit_open(n).is_ok(), "{n}");
        }
        for n in [MAX_PARKED_DROPS, MAX_PARKED_DROPS + 1, usize::MAX] {
            match admit_open(n) {
                Err(DeviceError::Capacity { kind, detail }) => {
                    assert_eq!(kind, Device::Vulkan);
                    assert!(detail.contains(&n.to_string()), "{detail}");
                }
                other => panic!("{n}: {other:?}"),
            }
        }
    }

    /// The parameter ring fits the device's buffer limit: every slot it can
    /// hold up to [`PARAM_SLOTS`], and a device without room for one slot is
    /// a capacity refusal. Pre-fix the ring was always `PARAM_SLOTS` slots,
    /// so a device capped below that failed its first submission.
    #[test]
    fn the_parameter_ring_fits_the_buffer_limit() {
        assert_eq!(ring_slots(u64::MAX, 256).unwrap(), PARAM_SLOTS);
        assert_eq!(
            ring_slots(256 * PARAM_SLOTS as u64, 256).unwrap(),
            PARAM_SLOTS
        );
        assert_eq!(ring_slots(1 << 16, 256).unwrap(), 256);
        assert_eq!(ring_slots(256 + 255, 256).unwrap(), 1);
        match ring_slots(255, 256) {
            Err(DeviceError::Capacity { kind, detail }) => {
                assert_eq!(kind, Device::Vulkan);
                assert!(detail.contains("255"), "{detail}");
            }
            other => panic!("{other:?}"),
        }
    }

    /// A ring smaller than [`PARAM_SLOTS`] still splits a long job and keeps
    /// every dispatch's own words.
    #[test]
    fn a_capped_ring_splits_a_job_and_keeps_its_words() {
        let cap = wgpu::Limits {
            max_buffer_size: 1 << 14,
            ..wgpu::Limits::default()
        };
        let ctx = WgpuContext::open_capped(&cap).expect("wgpu adapter");
        assert!(
            ctx.inner.param_slots < PARAM_SLOTS,
            "{}",
            ctx.inner.param_slots
        );
        let budget = Budget::new(1 << 20);
        let x = ctx.mapped(8, storage_usage(), &[0u8; 8]).expect("upload");
        let kernel = Kernel {
            module: WgslModule::Pointwise,
            entry: "add_inplace",
            slots: &[Slot::R(2), Slot::W(6)],
        };
        let one = ctx
            .mapped(
                8,
                storage_usage(),
                &[1.0f32, 2.0].map(f32::to_le_bytes).concat(),
            )
            .expect("upload");
        let n = 3 * ctx.inner.param_slots + 7;
        let before = ctx.stats().submits;
        let mut job = ctx.job(&budget, 0);
        for _ in 0..n {
            job.dispatch(&kernel, &[2], &[&one, &x], (1, 1, 1)).unwrap();
        }
        job.commit().unwrap();
        let got = ctx.read(&x, 0, 8).unwrap();
        assert!(ctx.stats().submits - before >= 4, "the ring split the job");
        let (words, _) = got.as_chunks::<4>();
        let got: Vec<f32> = words.iter().map(|&b| f32::from_le_bytes(b)).collect();
        assert_eq!(got, [n as f32, 2.0 * n as f32]);
    }

    /// A read's staging buffer is a power of two holding the span and the
    /// 16 fault bytes, so before, a read past half of `max_buffer_size`
    /// asked for a staging buffer past the limit and failed. Reads now go
    /// in pieces whose staging fits both the limit and [`READ_STAGING_BYTES`],
    /// at any offset, and the bytes come back whole.
    #[test]
    fn a_read_past_half_the_buffer_limit_is_copied_out_in_pieces() {
        const MAX: u64 = 1 << 14;
        let cap = wgpu::Limits {
            max_buffer_size: MAX,
            ..wgpu::Limits::default()
        };
        let ctx = WgpuContext::open_capped(&cap).expect("wgpu adapter");
        assert_eq!(read_piece(MAX), MAX - HOLD_SLOT_BYTES);
        let bytes: Vec<u8> = (0..MAX as usize)
            .map(|i| (i * 31 + i / 251) as u8)
            .collect();
        let x = ctx.mapped(MAX, storage_usage(), &bytes).expect("upload");
        for (offset, len) in [
            (0, MAX),
            (0, MAX / 2),
            (3, MAX - 3),
            (5, MAX - 16 - 2),
            (MAX - 17, 17),
            (1, 2),
        ] {
            let got = ctx
                .read(&x, offset, len)
                .unwrap_or_else(|e| panic!("read {len} bytes at {offset}: {e:?}"));
            let (a, b) = (offset as usize, (offset + len) as usize);
            assert!(got == bytes[a..b], "read {len} bytes at {offset}");
        }
        // No staging buffer past the piece, and the cache within its cap.
        let staging = lock(&ctx.inner.staging);
        assert!(
            staging.free.iter().all(|b| b.size() <= MAX),
            "staging past the limit"
        );
        assert!(staging.bytes <= STAGING_CACHE_BYTES);
    }

    /// The largest staging buffer one piece of a read uses: the largest
    /// power of two within the device's buffer limit and
    /// [`READ_STAGING_BYTES`], less the 16 fault bytes.
    #[test]
    fn a_read_piece_fits_the_limit_and_the_staging_cap() {
        assert_eq!(read_piece(u64::MAX), READ_STAGING_BYTES - HOLD_SLOT_BYTES);
        assert_eq!(read_piece(1 << 30), READ_STAGING_BYTES - HOLD_SLOT_BYTES);
        assert_eq!(read_piece((1 << 20) + 5), (1 << 20) - HOLD_SLOT_BYTES);
        assert_eq!(read_piece(3 << 10), (2 << 10) - HOLD_SLOT_BYTES);
        const { assert!(READ_STAGING_BYTES <= STAGING_CACHE_BYTES) };
        for max in [1u64 << 10, 3 << 10, 1 << 20, (1 << 28) + 12, u64::MAX] {
            let piece = read_piece(max);
            assert_eq!(piece % 4, 0, "{max}");
            assert!(
                staging_size(piece + HOLD_SLOT_BYTES) <= max.min(READ_STAGING_BYTES),
                "{max}"
            );
        }
    }

    /// The probe reports the adapter's type, what its caches may keep idle
    /// (the pool and the staging cache), and native VRAM capacity when the
    /// underlying Vulkan/DX12 backend exposes it (falling back to `Unknown`
    /// elsewhere).
    #[test]
    fn the_memory_probe_reports_what_wgpu_knows() {
        use ojas_device::{MemoryProbe, MemoryReport};
        let ctx = WgpuContext::open().expect("wgpu adapter");
        let m = ctx.memory();
        assert_eq!(m.pool_cache_cap, POOL_CAP_BYTES + STAGING_CACHE_BYTES);
        let backend = ctx.inner.device.adapter_info().backend;
        match backend {
            wgpu::Backend::Vulkan | wgpu::Backend::Dx12 => {
                assert!(
                    matches!(m.memory_bytes(), MemoryReport::Known(n) if n > 0),
                    "expected native VRAM capacity on {backend:?}, got {:?}",
                    m.memory_bytes()
                );
            }
            _ => {
                assert_eq!(m.memory_bytes(), MemoryReport::Unknown);
            }
        }
        assert_eq!(m.kind(), Device::Vulkan);
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            // wgpu's Metal HAL keeps no allocator report, and an Apple GPU
            // is integrated.
            assert_eq!(m.reserved_bytes, None, "{m:?}");
            assert_eq!(m.device_type, wgpu::DeviceType::IntegratedGpu, "{m:?}");
        }
    }

    #[test]
    fn chunked_dispatch_and_abortable_wait_respect_cancel_and_commit_phase() {
        use std::time::{Duration, Instant};

        let ctx = WgpuContext::open().expect("wgpu adapter");
        ctx.set_chunk_wait(Duration::from_millis(10));
        ctx.set_chunk_dispatches(2);

        let cancelled = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&cancelled);
        ctx.set_cancel_poll(Some(Arc::new(move || {
            if flag.load(Ordering::Acquire) {
                Err("cancelled: Explicit".to_string())
            } else {
                Ok(())
            }
        })));

        // Non-commit phase: tripping cancel aborts sync and read promptly.
        let raw: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .into_iter()
            .flat_map(f32::to_ne_bytes)
            .collect();
        let buf = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("cancel-test"),
            size: raw.len() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.queue().write_buffer(&buf, 0, &raw);
        cancelled.store(true, Ordering::Release);
        let t0 = Instant::now();
        let err = ctx.sync().expect_err("sync should abort when cancelled");
        assert!(
            matches!(err, OjasError::Backend { ref detail, .. } if detail.contains("cancelled")),
            "unexpected error: {err:?}"
        );
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "cancelled sync took too long: {:?}",
            t0.elapsed()
        );
        let read_err = ctx
            .read(&buf, 0, raw.len() as u64)
            .expect_err("read should abort when cancelled outside commit phase");
        assert!(
            matches!(read_err, OjasError::Backend { ref detail, .. } if detail.contains("cancelled")),
            "unexpected read error: {read_err:?}"
        );

        // Commit phase: sync and read remain uninterruptible even when cancelled.
        ctx.set_commit_phase(true);
        ctx.sync()
            .expect("sync must complete uninterruptibly in commit phase");
        let bytes = ctx
            .read(&buf, 0, raw.len() as u64)
            .expect("read must complete uninterruptibly in commit phase");
        assert_eq!(bytes, raw);

        ctx.set_commit_phase(false);
        ctx.set_cancel_poll(None);
    }

    #[test]
    fn repeated_cancelled_sessions_drain_without_parking_drops() {
        use std::time::Duration;

        let before = drop_stats();
        let raw = vec![0u8; 4096];
        for _ in 0..8 {
            let ctx = WgpuContext::open().expect("wgpu adapter");
            ctx.set_chunk_wait(Duration::from_millis(10));
            ctx.set_chunk_dispatches(2);
            let buf = ctx.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("teardown-test"),
                size: raw.len() as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            ctx.queue().write_buffer(&buf, 0, &raw);
            let stats = process_memory_stats();
            assert!(
                stats.device_live_bytes > 0 || ctx.memory().reserved_bytes.is_none(),
                "process_memory_stats should reflect live wgpu memory: {stats:?}"
            );
            ctx.set_cancel_poll(Some(Arc::new(|| Err("cancelled: Deadline".to_string()))));
            let _ = ctx.sync();
            ctx.discard_pending();
            ctx.set_cancel_poll(None);
            drop(buf);
            drop(ctx);
        }
        let after = drop_stats();
        assert_eq!(
            after.parked, before.parked,
            "cancelled sessions must drain without parking drops: before={before:?}, after={after:?}"
        );
    }

    #[test]
    fn device_lost_is_reported_even_past_the_error_cap() {
        // Pre-fix, the lost callback used try_lock and the same 16-message
        // cap as uncaptured errors, so a full queue dropped "device lost".
        let ctx = WgpuContext::open().expect("wgpu adapter");
        for _ in 0..20 {
            let _ = ctx.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("empty-usage"),
                size: 4,
                usage: wgpu::BufferUsages::empty(),
                mapped_at_creation: false,
            });
        }
        ctx.device().destroy();
        let _ = ctx.device().poll(wgpu::PollType::Poll);
        let first = ctx.check_errors().expect_err("errors were queued");
        assert!(
            matches!(
                &first,
                OjasError::DeviceLost {
                    backend: BackendId::Wgpu,
                    ..
                }
            ),
            "device lost was dropped: {first:?}"
        );
        // Loss is permanent: it is reported again, not consumed.
        let again = ctx.check_errors().expect_err("a lost device stays lost");
        assert!(matches!(again, OjasError::DeviceLost { .. }), "{again:?}");
    }

    #[test]
    fn a_device_call_after_loss_is_the_typed_device_lost_error() {
        // Pre-fix, a lost device surfaced as OjasError::Backend with
        // "device lost" in its text, and callers matched the substring.
        let ctx = WgpuContext::open().expect("wgpu adapter");
        ctx.sync().expect("a live device syncs");
        ctx.device().destroy();
        let lost = ctx.sync().expect_err("a destroyed device cannot sync");
        assert!(
            matches!(
                &lost,
                OjasError::DeviceLost {
                    backend: BackendId::Wgpu,
                    ..
                }
            ),
            "{lost:?}"
        );
        // A plain uncaptured error on a live device stays Backend.
        let live = WgpuContext::open().expect("wgpu adapter");
        let _ = live.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("empty-usage"),
            size: 4,
            usage: wgpu::BufferUsages::empty(),
            mapped_at_creation: false,
        });
        let plain = live
            .check_errors()
            .expect_err("the bad buffer was reported");
        assert!(matches!(plain, OjasError::Backend { .. }), "{plain:?}");
    }

    // ---- ft-757cb6b2 criteria 10, 13 and 14 ----

    #[test]
    fn a_single_thread_reports_a_fault_once_and_edge_ids_survive() {
        let faults = Faults::default();
        assert_eq!(faults.take(), (FaultMask::ZERO, 0));
        faults.record(FaultMask::bit(FAULT_OPS), FAULT_OPS);
        assert_eq!(faults.take(), (FaultMask::bit(FAULT_OPS), FAULT_OPS));
        assert_eq!(faults.take(), (FaultMask::ZERO, 0), "reported once");
        faults.record(FaultMask::from_low_u64(0b101), 3);
        faults.record(FaultMask::from_low_u64(0b010), 2);
        assert_eq!(
            faults.take(),
            (FaultMask::from_low_u64(0b111), 3),
            "the first record names the op"
        );
    }

    #[test]
    fn a_torn_fault_pair_is_normalized_and_still_reported() {
        // The device writes the mask words and the first-op word separately;
        // a read can catch one without the other.
        assert_eq!(
            normalize_fault_words(FaultMask::ZERO, 0),
            (FaultMask::ZERO, 0)
        );
        assert_eq!(
            normalize_fault_words(FaultMask::bit(3), 3),
            (FaultMask::bit(3), 3)
        );
        assert_eq!(
            normalize_fault_words(FaultMask::ZERO, 5),
            (FaultMask::bit(5), 5)
        );
        assert_eq!(
            normalize_fault_words(FaultMask::bit(3), 5),
            (FaultMask::bit(3) | FaultMask::bit(5), 5)
        );
        assert_eq!(
            normalize_fault_words(FaultMask::ZERO, 64),
            (FaultMask::bit(64), 64)
        );
        assert_eq!(
            normalize_fault_words(FaultMask::ZERO, FAULT_OPS),
            (FaultMask::bit(FAULT_OPS), FAULT_OPS)
        );
        assert_eq!(
            normalize_fault_words(FaultMask::from_low_u64(0b1100), 0),
            (FaultMask::from_low_u64(0b1100), 3)
        );
        // A first op past the mask is a corrupted word: kept for the caller.
        assert_eq!(
            normalize_fault_words(FaultMask::ZERO, FAULT_OPS + 1),
            (FaultMask::ZERO, FAULT_OPS + 1)
        );
        assert_eq!(
            normalize_fault_words(FaultMask::bit(1), FAULT_OPS + 1),
            (FaultMask::bit(1), FAULT_OPS + 1)
        );
    }

    #[test]
    fn raisers_and_takers_never_see_a_torn_pair_nor_a_repeat() {
        use std::sync::atomic::AtomicBool;
        for _ in 0..200 {
            let faults = Arc::new(Faults::default());
            let done = Arc::new(AtomicBool::new(false));
            let takers: Vec<_> = (0..3)
                .map(|_| {
                    let (f, d) = (Arc::clone(&faults), Arc::clone(&done));
                    std::thread::spawn(move || {
                        let mut seen = Vec::new();
                        while !d.load(Ordering::Acquire) {
                            seen.push(f.take());
                        }
                        seen
                    })
                })
                .collect();
            let raisers: Vec<_> = (0..8u32)
                .map(|i| {
                    let f = Arc::clone(&faults);
                    let id = i * 28 + 1;
                    std::thread::spawn(move || f.record(FaultMask::bit(id), id))
                })
                .collect();
            for r in raisers {
                r.join().unwrap();
            }
            done.store(true, Ordering::Release);
            let mut reports: Vec<(FaultMask, u32)> =
                takers.into_iter().flat_map(|t| t.join().unwrap()).collect();
            reports.push(faults.take());
            let mut union = FaultMask::ZERO;
            for (bits, first) in reports {
                assert_eq!(
                    bits.is_empty(),
                    first == 0,
                    "torn pair ({bits:#x}, {first})"
                );
                if first != 0 {
                    assert!(bits.contains_bit(first), "{first} not in {bits:#x}");
                }
                assert_eq!(
                    union & bits,
                    FaultMask::ZERO,
                    "bits {bits:#x} reported twice"
                );
                union |= bits;
            }
            let want = (0..8u32).fold(FaultMask::ZERO, |m, i| m | FaultMask::bit(i * 28 + 1));
            assert_eq!(union, want, "a raised fault was never reported");
        }
    }

    #[test]
    fn a_failed_read_carries_the_sticky_uncaptured_error() {
        // Pre-fix, a map failure returned before `check_errors`, so the
        // uncaptured error stayed queued for an unrelated later call.
        let ctx = WgpuContext::open().expect("wgpu adapter");
        ctx.push_uncaptured("queued-uncaptured-error");
        ctx.fail_next_read();
        let err = ctx.sync().expect_err("the injected read failure");
        let text = format!("{err:?}");
        assert!(text.contains("injected read failure"), "{text}");
        assert!(text.contains("queued-uncaptured-error"), "{text}");
        // Sticky per context: the error is carried here and is still
        // reported afterwards.
        let again = ctx.check_errors().expect_err("sticky until reopen");
        assert!(format!("{again:?}").contains("queued-uncaptured-error"));
    }

    #[test]
    fn a_failed_read_names_a_recorded_device_loss() {
        let ctx = WgpuContext::open().expect("wgpu adapter");
        ctx.record_loss("device lost (Unknown): recorded-loss");
        ctx.fail_next_read();
        let err = ctx.sync().expect_err("the injected read failure");
        assert!(
            matches!(&err, OjasError::DeviceLost { detail, .. } if detail.contains("recorded-loss")),
            "{err:?}"
        );
    }

    #[test]
    fn uncaptured_errors_past_the_cap_are_counted_and_named() {
        let ctx = WgpuContext::open().expect("wgpu adapter");
        for i in 0..20 {
            ctx.push_uncaptured(&format!("err-{i:02}"));
        }
        let err = ctx.check_errors().expect_err("twenty were queued");
        let text = format!("{err:?}");
        for i in 0..16 {
            assert!(text.contains(&format!("err-{i:02}")), "{text}");
        }
        assert!(!text.contains("err-16"), "{text}");
        assert!(
            text.contains("and 4 more uncaptured errors dropped"),
            "the drop is silent: {text}"
        );
        let again = ctx.check_errors().expect_err("sticky: reported again");
        let again = format!("{again:?}");
        assert!(
            again.contains("err-15") && again.contains("and 4 more"),
            "{again}"
        );
        // The real device callback shares the cap and the count.
        for _ in 0..20 {
            let _ = ctx.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("empty-usage"),
                size: 4,
                usage: wgpu::BufferUsages::empty(),
                mapped_at_creation: false,
            });
        }
        let err = ctx.check_errors().expect_err("the device reported them");
        assert!(
            format!("{err:?}").contains("more uncaptured errors dropped"),
            "{err:?}"
        );
    }

    fn bad_buffer(ctx: &WgpuContext) {
        let _ = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("empty-usage"),
            size: 4,
            usage: wgpu::BufferUsages::empty(),
            mapped_at_creation: false,
        });
    }

    #[test]
    fn an_uncaptured_error_fails_every_later_sync_on_every_thread() {
        // Pre-fix, the first checker drained the queue: B got Err and the
        // thread that caused the error got Ok.
        let a = WgpuContext::open().expect("wgpu adapter");
        let b = a.clone();
        std::thread::scope(|s| s.spawn(|| bad_buffer(&a)).join().unwrap());
        let on_b = std::thread::scope(|s| s.spawn(|| b.sync()).join().unwrap());
        assert!(matches!(on_b, Err(OjasError::Backend { .. })), "{on_b:?}");
        let on_a = a.sync();
        assert!(
            matches!(on_a, Err(OjasError::Backend { .. })),
            "the thread that caused the error got {on_a:?}"
        );
        assert!(
            b.sync().is_err() && a.sync().is_err(),
            "sticky until reopen"
        );
    }

    #[test]
    fn two_consecutive_syncs_after_an_uncaptured_error_both_fail() {
        let ctx = WgpuContext::open().expect("wgpu adapter");
        bad_buffer(&ctx);
        assert!(ctx.sync().is_err());
        assert!(ctx.sync().is_err(), "the second sync returned Ok");
        // A reopened context is clean.
        WgpuContext::open().expect("wgpu adapter").sync().unwrap();
    }

    #[test]
    fn uncaptured_message_text_is_bounded_per_message() {
        // Pre-fix only the count was capped: 16 messages of 256 KiB were
        // kept and every error that reported them was megabytes long.
        let ctx = WgpuContext::open().expect("wgpu adapter");
        for _ in 0..20 {
            ctx.push_uncaptured(&"L".repeat(256 * 1024));
        }
        let err = ctx.check_errors().expect_err("sticky");
        let text = format!("{err:?}");
        assert!(text.len() <= 128 * 1024, "{} bytes", text.len());
        assert!(text.contains("truncated"), "the cut is marked");
        assert!(text.contains("and 4 more uncaptured errors dropped"));
        let again = format!("{:?}", ctx.check_errors().expect_err("sticky"));
        assert_eq!(again.len(), text.len(), "stable across checks");
    }

    #[test]
    fn the_dropped_count_is_exact_under_concurrent_callbacks_and_text_is_kept_whole() {
        // Ported from the adversary's A4 checks, which held.
        let ctx = WgpuContext::open().expect("wgpu adapter");
        let (threads, per) = (8usize, 50usize);
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    for _ in 0..per {
                        bad_buffer(&ctx);
                    }
                });
            }
        });
        let (kept, dropped) = {
            let q = lock(&ctx.inner.errors);
            (q.msgs.len(), q.dropped)
        };
        assert_eq!(kept as u64 + dropped, (threads * per) as u64);
        let other = WgpuContext::open().expect("wgpu adapter");
        other.push_uncaptured("\u{e9}\u{4e16}\u{754c}\u{1f642}");
        assert!(format!("{:?}", other.check_errors().unwrap_err()).contains("\u{4e16}\u{754c}"));
    }

    #[test]
    fn nothing_clears_the_sticky_record() {
        let ctx = WgpuContext::open().expect("wgpu adapter");
        ctx.push_uncaptured("one");
        let clone = ctx.clone();
        for _ in 0..5 {
            assert!(ctx.check_errors().is_err());
            assert!(clone.sync().is_err());
            let _ = ctx.failure("x".to_string());
        }
        ctx.trim_pool();
        assert!(clone.check_errors().is_err());
    }

    /// Characterization, not a fix: the loss record is permanent, and every
    /// later sync reports it again (it is cloned, never cleared).
    #[test]
    fn a_lost_device_stays_reported_on_consecutive_syncs() {
        let ctx = WgpuContext::open().expect("wgpu adapter");
        ctx.device().destroy();
        for round in 0..2 {
            let err = ctx.sync().expect_err("a destroyed device cannot sync");
            assert!(
                matches!(&err, OjasError::DeviceLost { .. }),
                "round {round}: {err:?}"
            );
        }
    }

    #[test]
    fn coop_matrix_config_selection_requires_feature_and_8x8x8_f32() {
        let f32_8 = wgpu::CooperativeMatrixProperties {
            m_size: 8,
            n_size: 8,
            k_size: 8,
            ab_type: wgpu::CooperativeScalarType::F32,
            cr_type: wgpu::CooperativeScalarType::F32,
            saturating_accumulation: false,
        };
        let f16_8 = wgpu::CooperativeMatrixProperties {
            ab_type: wgpu::CooperativeScalarType::F16,
            cr_type: wgpu::CooperativeScalarType::F32,
            ..f32_8
        };
        let f32_16 = wgpu::CooperativeMatrixProperties {
            m_size: 16,
            n_size: 16,
            k_size: 16,
            ..f32_8
        };
        let f32_sat = wgpu::CooperativeMatrixProperties {
            saturating_accumulation: true,
            ..f32_8
        };
        let feat = wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX;

        assert!(!has_coop_matrix_f32_8x8(wgpu::Features::empty(), &[f32_8]));
        assert!(!has_coop_matrix_f32_8x8(feat, &[]));
        assert!(!has_coop_matrix_f32_8x8(feat, &[f16_8, f32_16, f32_sat]));
        assert!(has_coop_matrix_f32_8x8(feat, &[f16_8, f32_8]));
    }
}

#[cfg(test)]
#[path = "adversarial_oom.rs"]
mod adversarial_oom;

#[cfg(test)]
mod adv757b;

#[cfg(test)]
pub(crate) mod wgfadv;
