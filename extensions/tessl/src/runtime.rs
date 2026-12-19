//! objc2-metal runtime: device, Metal 4 encode path, pipeline cache, buffer pool,
//! persistent argument-table pattern.
//!
//! Encode is **Metal 4 only**: one `MTL4CommandBuffer` per step with
//! argument-table binds, a bump-allocated const arena (16 MiB), residency
//! registry, and SharedEvent sync. Steady-state work never host-waits except
//! at log / loss / eval boundaries via [`GpuRuntime::synchronize`], and once
//! per ~12 MiB of scalar constants when a run encodes that much without one.
//!
//! Four properties this module exists to hold, each of which was a measured
//! regression before it was a rule: cold buffers recycle and call
//! `removeAllocation` only after the command buffer completes, never while the
//! GPU may still read them; one compute encoder is packed across `with_binder`
//! calls rather than opened per dispatch; the working set is probed rather than
//! assumed; and nothing zeroes a buffer from the host mid-command-buffer.

use crate::pool_ledger::{LedgerClass, PoolLedger, PoolResident};
use block2::RcBlock;
use core::ffi::c_void;
use core::ptr::NonNull;
use dispatch2::DispatchData;
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::ProtocolObject;
use objc2::ClassType;
use objc2_foundation::{NSData, NSRange, NSString};
use objc2_metal::{
    MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandAllocator, MTL4CommandBuffer, MTL4CommandEncoder,
    MTL4CommandQueue, MTL4CommitFeedback, MTL4CommitOptions, MTL4Compiler, MTL4CompilerDescriptor,
    MTL4ComputeCommandEncoder, MTL4ComputePipelineDescriptor, MTL4CounterHeap, MTL4CounterHeapDescriptor,
    MTL4CounterHeapType, MTL4IndirectCommandBufferSupportState, MTL4LibraryFunctionDescriptor, MTL4TimestampHeapEntry,
    MTL4VisibilityOptions, MTLAllocation, MTLBuffer, MTLComputePipelineState, MTLCreateSystemDefaultDevice,
    MTLDataType, MTLDevice, MTLEvent, MTLFunctionConstantValues, MTLLibrary, MTLResidencySet,
    MTLResidencySetDescriptor, MTLResourceOptions, MTLSharedEvent, MTLSize, MTLStages,
};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, TryLockError, Weak};

use crate::shared::{RuntimePoison, Shared, Timeline};

pub mod host_fence;
use host_fence::FenceParts;
pub use host_fence::HostFence;

/// Const arena for Metal 4 scalar binds (distinct offsets; reset after sync).
/// Public so a client that budgets against the arena (ojas-metal's inline
/// uploads) derives its share from this number instead of copying it.
// 31B dense decode packs hundreds of binder consts across mid-commits within a
// token before a waiting sync; 1 MiB exhausted mid-token. 16 MiB covers full
// product shapes with headroom (still tiny vs Hot weight residency).
pub const METAL4_CONST_ARENA_BYTES: usize = 16 * 1024 * 1024;

/// Arena headroom a binder scope may still fill after it opens.
///
/// A scope cannot reclaim the arena partway through: the live binder holds
/// the cursor, and the slots behind it may belong to command buffers the GPU
/// is still reading. So the check runs before each scope, and this has to
/// cover the largest single scope -- a whole DecodeIcb tape packed into one,
/// hundreds of immediates and RoPE tables. Below it, the runtime waits for
/// every in-flight command buffer and rewinds the arena.
const METAL4_CONST_ARENA_RESERVE: usize = 4 * 1024 * 1024;

/// Dispatch scopes one command buffer takes before it is committed without a
/// wait, so a client that encodes without `synchronize` does not grow a single
/// command buffer without bound.
const METAL4_MAX_DISPATCHES_PER_CB: usize = 100_000;

/// Default pool freelist cap (~2 GiB of cached slabs).
const DEFAULT_POOL_CACHE_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// The granule Metal allocates a shared buffer in on Apple silicon: a buffer
/// of 16 KiB or more takes its length rounded up to this (`allocatedSize`
/// 32768 for 16385 bytes, 3014656 for 3000000; smaller ones share a slab),
/// so a pool size rounded to it costs no more than the request itself.
const ALLOC_PAGE_BYTES: usize = 16 * 1024;

/// Largest Cold request still bucketed to a power of two.
///
/// A power-of-two bucket lets a freed temporary serve any request up to its
/// size, at a worst case of nearly half the bucket unused. Below this that is
/// under 512 KiB per buffer. Above it, and for every Hot buffer (weights,
/// gradient banks, optimizer moments, which never return to the freelist),
/// the waste was the whole difference: a 2.03 GB embedding took 4.29 GB, and
/// each f32 table of the 2B 10.20 GB for 7.53 GB of values.
const POW2_BUCKET_MAX_BYTES: usize = 1024 * 1024;

/// Buffer slots in the Metal 4 argument table.
///
/// Every argument table this crate builds is created with this bind count, so a
/// buffer index is in range iff it is `< ARGUMENT_TABLE_MAX_BUFFERS`. Public
/// because callers that bind by raw index (e.g. `mtl_tensor::bind_mtl_tensor`,
/// whose `setResource:atBufferIndex:` Metal does not range-check) have to check
/// against the same number the table was built with.
pub const ARGUMENT_TABLE_MAX_BUFFERS: usize = 31;

/// Residency and recycle policy for pooled buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BufferKind {
    /// Mid-step temps — recycle + removeAllocation after CB complete.
    Cold,
    /// Weights / optim / long-lived — stay resident while owned; retire after
    /// their final handle drops (never enter the freelist).
    Hot,
    /// Bump slab — sub-allocated views share it and the cursor resets after
    /// sync. Storage retires exactly like [`Self::Cold`]: `Drop` schedules the
    /// slab for recycle, so it returns to the freelist once its last view has
    /// dropped and the CB that used it has completed.
    Bump,
    /// Caller-owned `MTLBuffer` wrapped via [`crate::Tensor::from_mtl_buffer`].
    /// Stays resident while any wrap of the same `MTLBuffer` lives; after the
    /// last one drops, residency is removed once in-flight work completes
    /// (same schedule as [`Self::Hot`]). Never returned to the Cold freelist.
    External,
}

/// Probed device memory budget.
///
/// `wired_budget` is printed by the arch02 train banner. It is not an
/// admission cap: Qwen `check_working_set` and the train preflight compare
/// `recommended_working_set`.
#[derive(Clone, Copy, Debug)]
pub struct DeviceMemoryInfo {
    pub recommended_working_set: u64,
    pub memory_size: u64,
    /// Fraction of `recommended_working_set` stored by [`GpuRuntime::set_wired_fraction`].
    /// Default 0.9 at assemble. Printed by the arch02 banner. Not an admission cap.
    pub wired_budget: u64,
    pub pool_cache_cap: usize,
    /// `MTLDevice::hasUnifiedMemory`: the GPU has no dedicated local memory and
    /// shares system memory with the CPU (Apple silicon, Intel integrated).
    /// False means a discrete GPU with its own VRAM. A plain `BOOL` property,
    /// so the read has no failure path.
    pub has_unified_memory: bool,
}

/// Precision mode for the training hot path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrecisionMode {
    /// Parity / `--f32`: all storage+compute f32.
    F32,
    /// Phase 4 default: bf16 storage/compute, f32 accum (GEMM/softmax/RMS/loss/optim).
    Bf16,
}

impl PrecisionMode {
    /// Encoding for the runtime's `AtomicU8` precision flag.
    const fn to_u8(self) -> u8 {
        match self {
            Self::F32 => 0,
            Self::Bf16 => 1,
        }
    }

    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Bf16,
            _ => Self::F32,
        }
    }
}

/// Compiled pipelines by kernel name. Plain and ICB-capable pipelines of one
/// kernel are different objects, so each has its own map: a lookup is one
/// `&str` hash in either mode, with no key built per call.
struct PipelineCache {
    plain: HashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    /// Compiled with `supportIndirectCommandBuffers` for DecodeIcb.
    icb: HashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
}

impl PipelineCache {
    fn new() -> Self {
        Self {
            plain: HashMap::new(),
            icb: HashMap::new(),
        }
    }

    fn map(&self, icb: bool) -> &HashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
        if icb {
            &self.icb
        } else {
            &self.plain
        }
    }

    fn get(&self, name: &str, icb: bool) -> Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
        self.map(icb).get(name).cloned()
    }

    fn all(&self) -> impl Iterator<Item = &Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
        self.plain.values().chain(self.icb.values())
    }

    /// The kernel name `pipeline` was built from, found by object identity.
    fn name_of(&self, pipeline: &ProtocolObject<dyn MTLComputePipelineState>) -> Option<&str> {
        let want = pipeline as *const ProtocolObject<dyn MTLComputePipelineState>;
        self.plain
            .iter()
            .chain(self.icb.iter())
            .find(|(_, p)| std::ptr::eq(&***p, want))
            .map(|(name, _)| name.as_str())
    }

    /// Kernel names keyed by pipeline object address, for per-dispatch stamps.
    pub(crate) fn names_by_ptr(&self) -> HashMap<usize, String> {
        self.plain
            .iter()
            .chain(self.icb.iter())
            .map(|(name, p)| (Retained::as_ptr(p) as *const () as usize, name.clone()))
            .collect()
    }

    fn get_or_create(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        library: &ProtocolObject<dyn MTLLibrary>,
        overlays: &[Retained<ProtocolObject<dyn MTLLibrary>>],
        name: &str,
        icb: bool,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String> {
        if let Some(p) = self.get(name, icb) {
            return Ok(p);
        }
        // One `newFunctionWithName` per library searched: the function found
        // is the one the plain pipeline is built from.
        let fname = NSString::from_str(name);
        let (containing, func) = std::iter::once(library)
            .chain(overlays.iter().map(|lib| &**lib))
            .find_map(|lib| lib.newFunctionWithName(&fname).map(|func| (lib, func)))
            .ok_or_else(|| format!("kernel '{name}' not found in metallib"))?;

        let pipeline = if icb {
            let compiler_desc = MTL4CompilerDescriptor::new();
            let compiler = device
                .newCompilerWithDescriptor_error(&compiler_desc)
                .map_err(|e| format!("MTL4Compiler: {e}"))?;
            let func_desc = MTL4LibraryFunctionDescriptor::new();
            func_desc.setName(Some(&fname));
            func_desc.setLibrary(Some(containing));
            let pipe_desc = MTL4ComputePipelineDescriptor::new();
            pipe_desc.setComputeFunctionDescriptor(Some(func_desc.as_super()));
            pipe_desc.setSupportIndirectCommandBuffers(MTL4IndirectCommandBufferSupportState::Enabled);
            let p = compiler
                .newComputePipelineStateWithDescriptor_compilerTaskOptions_error(&pipe_desc, None)
                .map_err(|e| format!("ICB pipeline '{name}': {e}"))?;
            if !p.supportIndirectCommandBuffers() {
                return Err(format!("ICB pipeline '{name}' supportIndirectCommandBuffers=false"));
            }
            p
        } else {
            device
                .newComputePipelineStateWithFunction_error(&func)
                .map_err(|e| format!("pipeline '{name}': {e}"))?
        };
        let map = if icb { &mut self.icb } else { &mut self.plain };
        map.insert(name.to_string(), pipeline.clone());
        Ok(pipeline)
    }

    fn fc_cache_key(name: &str, constants: &[(usize, u32)]) -> String {
        use std::fmt::Write as _;
        let mut sorted = constants.to_vec();
        sorted.sort_unstable_by_key(|&(idx, _)| idx);
        let mut key = String::with_capacity(name.len() + 4 + sorted.len() * 8);
        key.push_str(name);
        key.push_str("#fc:");
        for (i, &(idx, val)) in sorted.iter().enumerate() {
            if i > 0 {
                key.push(',');
            }
            let _ = write!(&mut key, "{idx}={val}");
        }
        key
    }

    fn get_or_create_with_u32_constants(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        library: &ProtocolObject<dyn MTLLibrary>,
        overlays: &[Retained<ProtocolObject<dyn MTLLibrary>>],
        name: &str,
        constants: &[(usize, u32)],
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String> {
        if constants.is_empty() {
            return self.get_or_create(device, library, overlays, name, false);
        }
        let key = Self::fc_cache_key(name, constants);
        if let Some(p) = self.get(&key, false) {
            return Ok(p);
        }
        let fcv = MTLFunctionConstantValues::new();
        for &(idx, val) in constants {
            // SAFETY: `val` is a stack `u32` (4 bytes), matching `MTLDataType::UInt`,
            // and `setConstantValue:type:atIndex:` copies the value immediately.
            unsafe {
                fcv.setConstantValue_type_atIndex(NonNull::from(&val).cast::<c_void>(), MTLDataType::UInt, idx);
            }
        }
        let fname = NSString::from_str(name);
        let func = std::iter::once(library)
            .chain(overlays.iter().map(|lib| &**lib))
            .find_map(|lib| lib.newFunctionWithName_constantValues_error(&fname, &fcv).ok())
            .ok_or_else(|| format!("kernel '{key}' not found or failed constant specialization in metallib"))?;
        let pipeline = device
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|e| format!("pipeline '{key}': {e}"))?;
        self.plain.insert(key, pipeline.clone());
        Ok(pipeline)
    }
}

/// How the buffer allocator refused a request.
///
/// Every allocation entry point (`GpuRuntime::alloc_buffer*`, the tensor
/// allocators built on them) still returns its failures as `String`, so
/// existing callers keep working. This type is the one reader of those
/// strings: `BufferPool::alloc` builds each message with the same
/// constants and helpers [`is_allocation_failure`] reads, in this file, so a
/// caller deciding "out of memory" never matches message fragments of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocFailure {
    /// The request is past what the device can ever hold: more than
    /// `maxBufferLength` or `isize::MAX` bytes, or a size whose rounded
    /// bucket is. Permanent; freeing other buffers does not cure it.
    Limit,
    /// The device refused a buffer of an allowed size (`newBuffer` returned
    /// nil). Buffers dropped but not yet recycled may free room, so a waited
    /// commit or a pool trim can cure it.
    Exhausted,
}

/// The text of a request-size refusal, after `buffer request {nbytes} `.
const REQUEST_LIMIT_TEXT: &str = "exceeds host/device allocation limit";
/// The text of a rounded-bucket refusal.
const ROUNDED_LIMIT_MESSAGE: &str = "rounded buffer size exceeds device limit";
/// The part of [`ROUNDED_LIMIT_MESSAGE`] that marks a permanent refusal.
const DEVICE_LIMIT_TEXT: &str = "exceeds device limit";

fn request_limit_message(nbytes: usize) -> String {
    format!("buffer request {nbytes} {REQUEST_LIMIT_TEXT}")
}

fn new_buffer_failed_message(key: usize) -> String {
    format!("newBuffer({key}) failed")
}

/// Read a failure `String` from the buffer allocator: `Some` when it is one
/// of the allocator's refusals, `None` for any other error (a poisoned
/// runtime, a missing pipeline, a message that merely mentions one).
///
/// `Limit` wins wherever its text sits in the string, so a permanent refusal
/// is never taken for a retryable one. `Exhausted` needs the exact shape the
/// allocator builds, `newBuffer(` + a decimal bucket size + `) failed`.
pub fn is_allocation_failure(error: &str) -> Option<AllocFailure> {
    if error.contains(REQUEST_LIMIT_TEXT) || error.contains(DEVICE_LIMIT_TEXT) {
        return Some(AllocFailure::Limit);
    }
    let key = error.strip_prefix("newBuffer(")?.strip_suffix(") failed")?;
    (!key.is_empty() && key.bytes().all(|b| b.is_ascii_digit())).then_some(AllocFailure::Exhausted)
}

struct BufferPool {
    freelist: HashMap<usize, Vec<Retained<ProtocolObject<dyn MTLBuffer>>>>,
    cached_bytes: usize,
    max_cache_bytes: usize,
    /// `device.maxBufferLength()`, a fixed device property read once rather
    /// than twice per allocation.
    max_buffer_length: usize,
    /// Bucket bytes handed out or waiting for the GPU (see [`crate::pool_ledger`]).
    live_bytes: usize,
    /// The host's byte ledger, if one is installed. `None` charges nothing.
    ledger: Option<Arc<dyn PoolLedger>>,
}

impl BufferPool {
    fn new(max_cache_bytes: usize, max_buffer_length: usize) -> Self {
        Self {
            freelist: HashMap::new(),
            cached_bytes: 0,
            max_cache_bytes,
            max_buffer_length,
            live_bytes: 0,
            ledger: None,
        }
    }

    fn ledger_release(&self, class: LedgerClass, bytes: usize) {
        if let Some(ledger) = &self.ledger {
            ledger.release(class, bytes as u64);
        }
    }

    /// Take a cached buffer of `key` bytes off the free list and move its
    /// charge from the Cached balance to the Live one. `None` when none is
    /// cached, or when the ledger could not carry the move (it has released
    /// the cached charge and the buffer is destroyed).
    ///
    /// The Cached release comes first, with the buffer still listed, as in
    /// [`Self::release_one_cached`]: a panic there leaves it cached and
    /// counted, and a panic in the Live charge after it destroys a buffer
    /// whose Cached charge is already given back.
    fn take_cached_as_live(&mut self, key: usize) -> Option<Retained<ProtocolObject<dyn MTLBuffer>>> {
        if self.freelist.get(&key).is_none_or(Vec::is_empty) {
            return None;
        }
        self.ledger_release(LedgerClass::Cached, key);
        let buffer = self.freelist.get_mut(&key).and_then(Vec::pop);
        self.cached_bytes = self.cached_bytes.saturating_sub(key);
        let moved = self
            .ledger
            .as_ref()
            .is_none_or(|l| l.try_charge(LedgerClass::Live, key as u64).is_ok());
        if !moved {
            return None;
        }
        self.live_bytes = self.live_bytes.saturating_add(key);
        buffer
    }

    /// Charge `key` live bytes for a fresh buffer, running the ladder when the
    /// ledger refuses: trim the free list, retry once, refuse. Never waits on
    /// the GPU. Retrying after a trim that freed nothing would only repeat
    /// the refusal, so it is skipped.
    fn charge_fresh(&mut self, key: usize) -> Result<(), String> {
        let Some(ledger) = &self.ledger else {
            return Ok(());
        };
        let first = match ledger.try_charge(LedgerClass::Live, key as u64) {
            Ok(()) => return Ok(()),
            Err(refused) => refused,
        };
        if self.trim_free_list() == 0 {
            return Err(first.to_string());
        }
        match &self.ledger {
            Some(ledger) => ledger
                .try_charge(LedgerClass::Live, key as u64)
                .map_err(|refused| refused.to_string()),
            None => Ok(()),
        }
    }

    /// Give back one cached buffer of `key` bytes: release its Cached charge,
    /// then take it off the list and destroy it. `false` when none is cached.
    ///
    /// The release comes first, with the buffer still on the list. The ledger
    /// contract (see [`crate::pool_ledger::PoolLedger`]) is that a `release`
    /// returns having given the charge back or unwinds having changed
    /// nothing. So a panic here leaves the buffer listed with its charge
    /// still held and the counters untouched, and a later trim, cap or Drop
    /// releases it once. Popping first would drop the buffer during the
    /// unwind with its charge held for good. Nothing between the release
    /// returning and the pop can unwind, so a released buffer is never left
    /// on the list.
    fn release_one_cached(&mut self, key: usize) -> bool {
        if self.freelist.get(&key).is_none_or(Vec::is_empty) {
            return false;
        }
        self.ledger_release(LedgerClass::Cached, key);
        self.freelist.get_mut(&key).and_then(Vec::pop);
        self.cached_bytes = self.cached_bytes.saturating_sub(key);
        true
    }

    /// Destroy every cached buffer, releasing its ledger charge, one buffer at
    /// a time (see [`Self::release_one_cached`]). Returns the bytes freed.
    /// Free-listed buffers are idle: they were parked after the GPU finished
    /// with them. It also hands back what a runtime that is being dropped
    /// still has cached.
    fn trim_free_list(&mut self) -> usize {
        let keys: Vec<usize> = self.freelist.keys().copied().collect();
        let mut freed = 0;
        for key in keys {
            while self.release_one_cached(key) {
                freed += key;
            }
        }
        self.freelist.clear();
        self.cached_bytes = 0;
        freed
    }

    /// A pool buffer of `key` bytes was destroyed instead of parked (a retired
    /// Hot buffer, or one that does not fit the cache): it leaves the live
    /// balance. The ledger is told first, so a `release` that unwinds leaves
    /// the balance as it was and the caller still owns the buffer.
    fn retire(&mut self, key: usize) {
        self.ledger_release(LedgerClass::Live, key);
        self.live_bytes = self.live_bytes.saturating_sub(key);
    }

    /// The length a request of `nbytes` is allocated at: a power of two for a
    /// small temporary (and for anything under a page, which Metal packs into
    /// a shared slab), otherwise `nbytes` rounded up to [`ALLOC_PAGE_BYTES`].
    /// `None` when the rounding overflows. Every pooled buffer is created at
    /// its bucket, so `bucket(length) == length` and the freelist is keyed
    /// by the buffer's own length.
    fn bucket(nbytes: usize, kind: BufferKind) -> Option<usize> {
        let small_temp = matches!(kind, BufferKind::Cold | BufferKind::Bump) && nbytes <= POW2_BUCKET_MAX_BYTES;
        if small_temp || nbytes < ALLOC_PAGE_BYTES {
            nbytes.checked_next_power_of_two().map(|n| n.max(256))
        } else {
            nbytes.checked_next_multiple_of(ALLOC_PAGE_BYTES)
        }
    }

    fn alloc(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        nbytes: usize,
        kind: BufferKind,
    ) -> Result<(Retained<ProtocolObject<dyn MTLBuffer>>, bool), String> {
        if nbytes > isize::MAX as usize || nbytes > self.max_buffer_length {
            return Err(request_limit_message(nbytes));
        }
        let key = Self::bucket(nbytes, kind)
            .filter(|&key| key <= self.max_buffer_length)
            .ok_or_else(|| ROUNDED_LIMIT_MESSAGE.to_string())?;
        // A hit moves already-resident bytes from the cached balance to the
        // live one and needs no new room. If the ledger cannot carry the
        // move, the buffer is destroyed and this is a fresh buffer.
        if let Some(b) = self.take_cached_as_live(key) {
            // true = came from freelist (already resided previously; re-add)
            return Ok((b, true));
        }
        self.charge_fresh(key)?;
        let Some(b) = device.newBufferWithLength_options(key, MTLResourceOptions::StorageModeShared) else {
            self.ledger_release(LedgerClass::Live, key);
            return Err(new_buffer_failed_message(key));
        };
        self.live_bytes = self.live_bytes.saturating_add(key);
        Ok((b, false))
    }

    /// Park `buffer` for reuse. One that does not fit under the cap evicts a
    /// cached buffer larger than itself (the largest) and takes its place;
    /// with nothing larger cached it is released. A large buffer freed once
    /// and never asked for again (a loader's staging tensor: the 2B's f32
    /// `[vocab, hidden]` is 1.9 GB of the 2 GiB cap) otherwise held the cap
    /// for good, and every smaller buffer freed after it was released and
    /// made again on its next use: 668 fresh buffers (6.8 GB) a Qwen3.5-2B
    /// bf16-bank step's backward. The largest buffer freed is still released
    /// when it does not fit, as before.
    ///
    /// The buffer comes in a slot, and the slot is emptied at exactly the
    /// point the pool stops being able to give it back. Every ledger call
    /// before that point unwinds with the buffer still in the slot and the
    /// books as they were, so the caller can queue it again and retry; the
    /// one after it (the Cached charge) unwinds with the Live charge already
    /// released, where the right end is to destroy the buffer. A buffer the
    /// pool destroys is handed back for the caller to drop, after it has
    /// taken the buffer out of the residency set.
    ///
    /// The Live -> Cached move is a `release` and a `try_charge` made here
    /// rather than one `PoolLedger::transfer` call, because a black box
    /// `transfer` that unwinds cannot say which half ran. This is what the
    /// trait's default `transfer` does, and no implementation overrides it.
    fn recycle(
        &mut self,
        slot: &mut Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    ) -> Option<Retained<ProtocolObject<dyn MTLBuffer>>> {
        // Created at its bucket by `alloc`, so its length is its key.
        let key = slot.as_ref().map(|b| b.length())?;
        if key > self.max_cache_bytes {
            self.retire(key);
            return slot.take();
        }
        if key > self.max_cache_bytes.saturating_sub(self.cached_bytes) {
            let larger = self
                .freelist
                .iter()
                .filter(|(&k, v)| k > key && !v.is_empty())
                .map(|(&k, _)| k)
                .max();
            let Some(evict) = larger else {
                // Drop buffer (let ARC release) — over cache cap.
                self.retire(key);
                return slot.take();
            };
            self.release_one_cached(evict);
            // The evicted buffer was larger, so this one now fits.
        }
        // Live -> cached. If the ledger cannot carry the move it has released
        // the live charge, and the buffer is destroyed as if over the cap.
        if let Some(ledger) = &self.ledger {
            ledger.release(LedgerClass::Live, key as u64);
            self.live_bytes = self.live_bytes.saturating_sub(key);
            let buffer = slot.take();
            if ledger.try_charge(LedgerClass::Cached, key as u64).is_err() {
                return buffer;
            }
            self.cached_bytes += key;
            self.freelist.entry(key).or_default().extend(buffer);
        } else {
            self.live_bytes = self.live_bytes.saturating_sub(key);
            self.cached_bytes += key;
            self.freelist.entry(key).or_default().extend(slot.take());
        }
        None
    }

    fn set_max_cache_bytes(&mut self, max_cache_bytes: usize) {
        self.max_cache_bytes = max_cache_bytes;
        // Trim if over (drop largest buckets first).
        if self.cached_bytes <= max_cache_bytes {
            return;
        }
        let mut keys: Vec<usize> = self.freelist.keys().copied().collect();
        keys.sort_unstable_by(|a, b| b.cmp(a));
        for key in keys {
            while self.cached_bytes > max_cache_bytes && self.release_one_cached(key) {}
        }
    }
}

pub struct PersistentArgumentTable {
    pub table: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
    pub max_buffers: u64,
}

/// One MTL4 allocator slot (ping-pong for mid-token commit without wait).
struct AllocatorSlot {
    allocator: Retained<ProtocolObject<dyn MTL4CommandAllocator>>,
    /// SharedEvent value that must land before reset+reuse; 0 = free.
    in_flight: u64,
    /// Commit-feedback registration for the command buffer this slot last submitted.
    feedback: Option<FeedbackWatch>,
}

/// Metal 4 encode package (queue / dual allocators / argument table / CounterHeap).
pub(crate) struct Metal4EncodePackage {
    pub queue: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
    /// Dual allocators — GPU runs one CB while host encodes the next.
    allocators: Mutex<[AllocatorSlot; 2]>,
    /// Legacy alias: allocator 0 (tests / callers that expected a single handle).
    pub allocator: Retained<ProtocolObject<dyn MTL4CommandAllocator>>,
    pub command_buffer: Retained<ProtocolObject<dyn MTL4CommandBuffer>>,
    pub argument_table: PersistentArgumentTable,
    pub counter_heap: Option<Retained<ProtocolObject<dyn MTL4CounterHeap>>>,
    /// Per-dispatch timestamp heap ([`crate::dispatch_stamps`]); `Some` only when
    /// the runtime was built with `TESSL_DISPATCH_STAMPS` on. Separate from
    /// `counter_heap` so `new_inference()` semantics do not change.
    pub stamp_heap: Option<Retained<ProtocolObject<dyn MTL4CounterHeap>>>,
    pub residency: Retained<ProtocolObject<dyn MTLResidencySet>>,
    /// The private lifetime event. Every decision about when GPU memory is
    /// free (allocator reset, const-arena rewind, pool recycle, the drop
    /// wait) reads this and nothing else. Only the queue signals it, and no
    /// code outside the crate can reach it (see [`GpuRuntime::shared_event`]).
    pub lifetime_event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    /// The public handoff event. The queue signals it at the same value as
    /// `lifetime_event`, after it, so it never runs ahead of tessl's own
    /// completion. Foreign code may wait on it and, being public, signal it:
    /// no lifetime decision reads it.
    pub handoff_event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    /// Longest a runtime wait on `lifetime_event` blocks, in milliseconds.
    ///
    /// An `Arc` so the thread-safe [`HostFence`] reads the very same budget.
    event_wait_ms: Arc<AtomicU64>,
    /// Budget timeouts since the last wait that reached its value. A success
    /// stores 0. The third consecutive timeout poisons the runtime. An `Arc`
    /// for the same reason as `event_wait_ms`.
    consecutive_wait_timeouts: Arc<AtomicU32>,
    /// Scratch for scalar `[[buffer(N)]]` constants (M4 has no setBytes).
    /// 16 MiB bump arena; cursor advances per const pack and resets after a
    /// waiting commit -- `synchronize`, or the reclaim a scope triggers when
    /// less than `METAL4_CONST_ARENA_RESERVE` is left.
    pub const_staging: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// `const_staging`'s contents pointer, GPU address and length, read once.
    pub(crate) const_arena: crate::dispatch::ConstArena,
    pub const_cursor: Mutex<usize>,
    /// Last shared-event value a commit has signaled (or queued to signal).
    /// Atomic so a buffer drop on any thread can read its release point
    /// without a lock-order question against `active_m4`. An `Arc` so the
    /// thread-safe [`HostFence`] reads the same counter.
    event_value: Arc<AtomicU64>,
    /// Allocations registered into `residency` (debug / telemetry).
    pub residency_count: AtomicUsize,
}

/// Outcome of one `MTL4CommitFeedback` callback.
/// Longest a waited commit waits for its commit-feedback callback after the
/// shared event. A callback that has not run by then stays pending (see
/// `observe_finished_feedback`).
const FEEDBACK_WAIT: std::time::Duration = std::time::Duration::from_millis(500);

/// What one commit's feedback callback reported.
///
/// `done` is set under `gate` and the waiters are notified after, so a waiter
/// that checks `done` under `gate` cannot miss the wake. The callback runs on a
/// Metal thread, where a panic cannot be recovered, so every lock here takes a
/// poisoned guard as it is instead of unwrapping.
struct FeedbackState {
    done: AtomicBool,
    error: Mutex<Option<String>>,
    gate: Mutex<()>,
    wake: Condvar,
}

impl FeedbackState {
    fn new() -> Self {
        Self {
            done: AtomicBool::new(false),
            error: Mutex::new(None),
            gate: Mutex::new(()),
            wake: Condvar::new(),
        }
    }

    fn fail(&self, message: String) {
        *self.error.lock().unwrap_or_else(PoisonError::into_inner) = Some(message);
        self.finish();
    }

    fn succeed(&self) {
        self.finish();
    }

    fn finish(&self) {
        {
            let _gate = self.gate.lock().unwrap_or_else(PoisonError::into_inner);
            self.done.store(true, Ordering::Release);
        }
        self.wake.notify_all();
    }

    /// Wait up to `limit` for the callback; true when it has run. The wait
    /// blocks on the callback's notify, so it returns as soon as the callback
    /// runs rather than at a poll tick.
    fn wait_done(&self, limit: std::time::Duration) -> bool {
        if self.done.load(Ordering::Acquire) {
            return true;
        }
        let deadline = std::time::Instant::now() + limit;
        let mut gate = self.gate.lock().unwrap_or_else(PoisonError::into_inner);
        while !self.done.load(Ordering::Acquire) {
            let now = std::time::Instant::now();
            if now >= deadline {
                break;
            }
            gate = match self.wake.wait_timeout(gate, deadline - now) {
                Ok((g, _)) => g,
                Err(poisoned) => poisoned.into_inner().0,
            };
        }
        self.done.load(Ordering::Acquire)
    }

    fn message(&self) -> Option<String> {
        self.error.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }
}

/// The block Metal calls with a commit's feedback.
type FeedbackBlock = RcBlock<dyn Fn(NonNull<ProtocolObject<dyn MTL4CommitFeedback>>)>;

/// What [`GpuRuntime::prepare_commit`] built for the submit: the feedback
/// state, the options that carry the block, the block, and the buffer pointer.
struct PreparedCommit {
    state: Arc<FeedbackState>,
    options: Retained<MTL4CommitOptions>,
    block: FeedbackBlock,
    command_buffer: NonNull<ProtocolObject<dyn MTL4CommandBuffer>>,
}

/// Keeps the commit-options object and the feedback block alive until Metal
/// has called the block, or leaks the block if we have to drop earlier.
struct FeedbackWatch {
    state: Arc<FeedbackState>,
    _options: Retained<MTL4CommitOptions>,
    block: Option<FeedbackBlock>,
}

impl Drop for FeedbackWatch {
    fn drop(&mut self) {
        if !self.state.done.load(Ordering::Acquire) {
            if let Some(block) = self.block.take() {
                std::mem::forget(block);
            }
        }
    }
}

/// Soft mid-token commit threshold (dispatches since last commit).
/// Default off (`0`). Enable with `TESSL_MID_COMMIT=N` (e.g. 128–256);
/// `METAL_RUNTIME_MID_COMMIT` is still read for compatibility.
/// Free-allocator pick avoids the wait-storm when the peer slot is still busy.
fn mid_commit_threshold() -> usize {
    static CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("TESSL_MID_COMMIT")
            .or_else(|_| std::env::var("METAL_RUNTIME_MID_COMMIT"))
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0)
    })
}

/// Open Metal 4 command buffer for the current step (one allocator CB at a time).
///
/// A single compute encoder stays open across `with_binder` calls. Opening one
/// per dispatch costs an encoder setup on every op, which at decode sizes is a
/// large fraction of the step.
struct ActiveMetal4Batch {
    /// Dispatch scopes encoded into this command buffer. Starts at zero with
    /// every command buffer: the mid-commit threshold and the
    /// [`METAL4_MAX_DISPATCHES_PER_CB`] cap are both per command buffer.
    dispatches: usize,
    /// A command buffer is being recorded and has not been submitted.
    /// Invariant: `false` implies `event_value` covers every command buffer
    /// this batch submitted. `commit_m4` clears it after the store, never
    /// before, and `abort_open_batch` clears it for a buffer that was never
    /// submitted. A commit that fails or panics before it ends the buffer leaves
    /// it set (true: the buffer is open and unsubmitted); from the end to the
    /// clear the commit has no fallible Rust step (the two Objective-C sends,
    /// end and submit, stay: an exception from one is not a recoverable panic),
    /// and the slot record after it is infallible too (a recovered guard).
    /// [`GpuRuntime::recycle_if_idle`] frees against the event
    /// value once the flag reads false, even through a poisoned lock.
    cb_open: bool,
    stamped_t0: bool,
    encoder: Option<Retained<ProtocolObject<dyn MTL4ComputeCommandEncoder>>>,
    alloc_idx: usize,
    /// The previous scope on `encoder` ended with an unbarriered dispatch
    /// (hazard mode). The next scope opens with a barrier and clears it.
    hazard_pending: bool,
}

struct BumpState {
    buffer: crate::tensor::GpuBuffer,
    cursor: usize,
    capacity: usize,
}

/// Keeps [`GpuRuntime::async_scope`]'s batching on until it is dropped. It
/// only decrements the runtime's scope counter: waiting is the caller's, with
/// its result, before the drop.
#[must_use = "the scope ends when the guard is dropped"]
pub struct AsyncScope<'a> {
    rt: &'a GpuRuntime,
}

impl Drop for AsyncScope<'_> {
    fn drop(&mut self) {
        self.rt.async_scopes.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Shared GPU runtime (Metal 4 encode required).
/// Exclusive CPU/GPU access lease. Busy/reentrant access fails instead of blocking.
pub(crate) struct RuntimeAccess(Arc<AtomicBool>);
impl Drop for RuntimeAccess {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Metal encoder objects are thread-affine; do not add unsafe Send/Sync.
/// Host mapping also excludes same-thread reentry into encode and submission.
///
/// ```compile_fail,E0277
/// use tessl::runtime::GpuRuntime;
/// fn require_send<T: Send>() {}
/// require_send::<GpuRuntime>();
/// ```
/// A pooled buffer awaiting recycle, with the size it was allocated at.
type PendingRecycle = (Retained<ProtocolObject<dyn MTLBuffer>>, usize);

/// Hot allocations whose last owner dropped while GPU work may still reference them.
type PendingRetirement = Retained<ProtocolObject<dyn MTLBuffer>>;

/// An allocation other than a pooled buffer (a `mtl_tensor::GpuTensor`'s
/// `MTLTensor`) whose owner dropped, held until the GPU has caught up, and
/// whether it is in the residency set and must leave it then.
type PendingRelease = (Retained<ProtocolObject<dyn MTLAllocation>>, bool);

/// A release held until the GPU passes a shared-event value: the value of the
/// commit that closes the command buffer open when the owner dropped. Every
/// command buffer that could have bound the item precedes that commit, and
/// with no owner left no later one can. The value is the next commit's even
/// when no command buffer is open at the drop, so such an item is taken by
/// that commit, or earlier by an allocation that finds the GPU idle
/// ([`GpuRuntime::recycle_if_idle`]).
type Deferred<T> = (u64, T);

/// Take the items of `queue` whose release point the GPU has passed.
///
/// A poisoned lock still holds the queue; skipping it would leave the items
/// waiting forever, and dropping them early could free memory in flight.
fn take_completed<T>(queue: &Mutex<Vec<Deferred<T>>>, completed: u64) -> Vec<T> {
    take_completed_deferred(queue, completed)
        .into_iter()
        .map(|(_, item)| item)
        .collect()
}

/// [`take_completed`] keeping each item's release point, for a caller that may
/// have to queue some of them again ([`Requeue`]).
fn take_completed_deferred<T>(queue: &Mutex<Vec<Deferred<T>>>, completed: u64) -> Vec<Deferred<T>> {
    let mut q = queue.lock().unwrap_or_else(PoisonError::into_inner);
    if q.is_empty() {
        return Vec::new();
    }
    let (done, waiting): (Vec<_>, Vec<_>) = std::mem::take(&mut *q)
        .into_iter()
        .partition(|(after, _)| *after <= completed);
    *q = waiting;
    done
}

/// The releases of a runtime that is being dropped, which must all be tried
/// even when one panics: nothing runs after Drop to release the rest.
///
/// A panicking release is caught and its payload kept (the first one only).
/// [`Self::finish`] then tries each failed release once more (a release that
/// unwinds has changed nothing, so the retry cannot double-release) and
/// resumes the first payload, so the panic still reaches the caller. When the
/// runtime is dropped while the thread is already unwinding, resuming would
/// abort the process: the payload is dropped instead and the charges whose
/// release panicked stay held.
struct DropReleases {
    ledger: Arc<dyn PoolLedger>,
    first: Option<Box<dyn std::any::Any + Send>>,
    failed: Vec<(LedgerClass, u64)>,
}

impl DropReleases {
    fn new(ledger: Arc<dyn PoolLedger>) -> Self {
        Self {
            ledger,
            first: None,
            failed: Vec::new(),
        }
    }

    fn try_release(&self, class: LedgerClass, bytes: u64) -> std::thread::Result<()> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.ledger.release(class, bytes)))
    }

    fn give_back(&mut self, class: LedgerClass, bytes: usize) {
        let bytes = bytes as u64;
        if let Err(payload) = self.try_release(class, bytes) {
            self.first.get_or_insert(payload);
            self.failed.push((class, bytes));
        }
    }

    fn finish(mut self) {
        if std::thread::panicking() {
            return;
        }
        for (class, bytes) in std::mem::take(&mut self.failed) {
            let _ = self.try_release(class, bytes);
        }
        if let Some(payload) = self.first.take() {
            std::panic::resume_unwind(payload);
        }
    }
}

/// Items taken off `queue` whose handling may unwind (it calls the pool's
/// ledger). Whatever is still in `items` when this drops goes back on the
/// queue at its own release point, so a panic partway leaves the unhandled
/// items queued for the next drain instead of destroying them with their
/// charges held. The handler removes an item from `items` only once its
/// ledger calls have returned.
struct Requeue<'a, T> {
    queue: &'a Mutex<Vec<Deferred<T>>>,
    items: Vec<Deferred<T>>,
}

impl<T> Drop for Requeue<'_, T> {
    fn drop(&mut self) {
        if !self.items.is_empty() {
            self.queue
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .append(&mut self.items);
        }
    }
}

/// The cold buffer [`BufferPool::recycle`] is working on. The pool empties
/// `buffer` at the point it can no longer give it back. Dropping this with the
/// buffer still there (a panic before that point) queues it again, still in
/// the residency set. Dropping it with the slot empty (the pool took it,
/// parked or destroyed, normally or by unwinding) removes the buffer from the
/// residency set. A buffer is removed exactly once, and only after its ledger
/// calls returned.
struct InFlightRecycle<'a> {
    rt: &'a GpuRuntime,
    after: u64,
    nbytes: usize,
    /// A second owner of the buffer, kept to remove it from residency after
    /// the pool has moved or destroyed the first.
    handle: Retained<ProtocolObject<dyn MTLBuffer>>,
    buffer: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
}

impl Drop for InFlightRecycle<'_> {
    fn drop(&mut self) {
        match self.buffer.take() {
            Some(buffer) => push_deferred(&self.rt.pending_cold_recycle, self.after, (buffer, self.nbytes)),
            None => self.rt.unregister_residency(&self.handle),
        }
    }
}

/// Queue `item` on `queue` until the GPU passes `after`.
///
/// The one push every deferred-release queue goes through. A poisoned lock
/// still holds the queue; dropping `item` here instead would free it under
/// in-flight work (the rule [`take_completed`] applies on the way out).
fn push_deferred<T>(queue: &Mutex<Vec<Deferred<T>>>, after: u64, item: T) {
    queue.lock().unwrap_or_else(PoisonError::into_inner).push((after, item));
}

/// Persistent Hot scalar workspace (pos-buffer style). Bounded bump arena for
/// stable GPU addresses across encodes — not a full decode ICB scalar graph.
pub struct ParamsBuffer {
    buffer: crate::tensor::GpuBuffer,
    cursor: Mutex<usize>,
    capacity: usize,
}

impl ParamsBuffer {
    /// 4 KiB of Hot u32/f32 slots — enough for per-token dims without migrating
    /// the full decode graph into an ICB scalar pool.
    pub const CAPACITY_BYTES: usize = 4096;

    fn new(rt: &GpuRuntime) -> Result<Self, String> {
        let buffer = rt.alloc_buffer_kind(Self::CAPACITY_BYTES, BufferKind::Hot)?;
        // SAFETY: freshly allocated Hot buffer; no live views or in-flight CB.
        unsafe {
            buffer.zero_unsubmitted();
        }
        Ok(Self {
            buffer,
            cursor: Mutex::new(0),
            capacity: Self::CAPACITY_BYTES,
        })
    }

    /// Reset the bump cursor (call once per step before binding scalars).
    pub fn reset(&self) {
        *self.cursor.lock().unwrap_or_else(|p| p.into_inner()) = 0;
    }

    /// Push a `u32`; returns byte offset into the params buffer.
    ///
    /// The write takes the runtime's host-access lease, as every host write
    /// into a GPU buffer does: pending work is committed and waited for first.
    /// After a [`Self::reset`] the next push reuses slot 0, which a dispatch
    /// encoded in the previous step may still be waiting to read; a raw write
    /// would change the value under it. It fails with "runtime busy" when
    /// called from inside an encoder closure.
    pub fn push_u32(&self, v: u32) -> Result<usize, String> {
        let mut cursor = self.cursor.lock().map_err(|e| e.to_string())?;
        let offset = *cursor;
        let next = offset
            .checked_add(4)
            .ok_or_else(|| "params buffer cursor overflow".to_string())?;
        if next > self.capacity {
            return Err(format!("params buffer exhausted (cap {} bytes)", self.capacity));
        }
        let mut bytes = self.buffer.try_contents_u8()?;
        bytes[offset..next].copy_from_slice(&v.to_ne_bytes());
        *cursor = next;
        Ok(offset)
    }

    /// Push an `f32`; returns byte offset into the params buffer.
    pub fn push_f32(&self, v: f32) -> Result<usize, String> {
        self.push_u32(v.to_bits())
    }

    pub fn buffer(&self) -> &crate::tensor::GpuBuffer {
        &self.buffer
    }
}

/// The refusal text for a poisoned `active_m4` batch lock. Built in one place
/// ([`GpuRuntime::lock_active_m4`]) so the contract is stated once. It keeps the
/// word "poison", which the existing tests and callers' substring checks use.
const ACTIVE_M4_POISONED: &str = "runtime's batch lock was poisoned by a panic: it cannot be \
     recovered, drop it (dropping releases any parked deferred queue and its ledger \
     charges exactly once)";

/// The Metal runtime: one device, queue, pool and command batch.
///
/// # A runtime whose batch lock is poisoned is not recoverable
///
/// A panic while the batch lock (`active_m4`) is held poisons that lock, and
/// nothing clears it. Every encode and commit then refuses with the text of
/// `ACTIVE_M4_POISONED`: the runtime cannot be recovered, so drop it. There is
/// deliberately no recover call.
///
/// Whether the deferred release queue (and its ledger charges) parks depends on
/// whether a command buffer was open when the panic hit:
///
/// - **A batch was open** (a panic inside a commit before it ended the command
///   buffer, or in a closure after it had encoded; a commit past that point has no
///   fallible Rust step until it has cleared the open flag, and the slot record
///   after it cannot fail either: it goes through a recovered guard, and the
///   final drop waits for `event_value`, which covers every submit whatever the
///   slots hold). Nothing can submit that
///   buffer, and the idle recycle skips because it may still bind a dropped
///   buffer, so the queue stays
///   parked for the rest of the runtime's lifetime. Drop ends that buffer, still
///   open and never submitted, without submitting it (once: a commit that fails
///   before the end leaves it open), then releases each parked charge
///   exactly once: the hold is bounded by the lifetime, with no leak past Drop and
///   no use-after-free.
/// - **No batch was open** (for example a panic in a waiting commit's drain). The
///   refusals are the same, but the idle recycle still drains the queue.
///
/// The refusal arrives in two phases. `synchronize` and the encode and commit
/// paths take the lock, so the first one to reach it returns the text and
/// latches the runtime (`is_poisoned` is false until then). `reclaim` and
/// `is_poisoned` do not take the lock: before any refusal has latched,
/// `reclaim` returns `Ok(0)` and releases nothing that is parked; after it,
/// every call answers from the latch, with that text as its cause.
pub struct GpuRuntime {
    access_busy: Arc<AtomicBool>,
    /// What this runtime shares with others made from the same [`Shared`]:
    /// the poison latch (`poison` below is its clone, kept for the feedback
    /// callback) and the commit clock.
    shared: Arc<Shared>,
    poison: Arc<RuntimePoison>,
    /// The thread-safe view of the lifetime event that host threads wait on
    /// ([`crate::shared_buf`]); the runtime's own waits delegate to it.
    fence: HostFence,
    /// Times `MTL4CommitFeedback` has been delivered. The command buffer
    /// protocol has no status; this counts the feedback path that does.
    commit_feedback_reports: Arc<AtomicU64>,
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub library: Retained<ProtocolObject<dyn MTLLibrary>>,
    /// Extra metallibs (e.g. gemma-metal overlay) searched after [`Self::library`].
    overlay_libraries: Mutex<Vec<Retained<ProtocolObject<dyn MTLLibrary>>>>,
    /// Metal 4 encode package (required; init fails if unavailable).
    pub(crate) metal4: Metal4EncodePackage,
    pipelines: Mutex<PipelineCache>,
    pool: Mutex<BufferPool>,
    /// Per-step bump arena (single slab). Reset only after GPU work that used
    /// bump views has completed (or at the start of a step following a sync).
    bump: Mutex<Option<BumpState>>,
    has_tensorops: bool,
    /// When true, kernels accumulate into one CB until [`Self::synchronize`] / [`Self::commit`].
    async_encode: AtomicBool,
    /// Open [`AsyncScope`]s. While nonzero, dispatches batch as if
    /// `async_encode` were on, without touching that flag.
    async_scopes: AtomicUsize,
    /// When true, every dispatch commits and waits, whatever `async_encode`
    /// and the open scopes say ([`Self::set_serialized_dispatch`]).
    serialized: AtomicBool,
    /// The open batch, if any. Poison policy, one rule per kind of caller:
    ///
    /// - Callers that only ask "is a command buffer open?" recover a poisoned
    ///   lock ([`Self::recycle_if_idle`], `abort_open_batch`,
    ///   `pending_commit_value`): the panic is over and releasing deferred
    ///   work is safe, because `cb_open == false` implies `event_value`
    ///   covers every submitted command buffer (the invariant on
    ///   `ActiveMetal4Batch::cb_open`: `commit_m4` clears the flag only after
    ///   the store). A lock held by this thread (`WouldBlock`) still means
    ///   "may be open".
    /// - Callers that would encode or commit new work (`with_binder*`, the
    ///   encode steps, `commit_m4`) keep refusing with the poison error: a new
    ///   encode on a batch whose owner panicked mid-commit is new work on torn
    ///   state. Same split as the pool lock: releases recover, new charges
    ///   refuse.
    /// - [`Self::flush_residency`] skips on poison; nothing will submit that
    ///   command buffer, so the residency request is moot.
    active_m4: Mutex<Option<ActiveMetal4Batch>>,
    /// Last CounterHeap (t0, t1) resolved at synchronize.
    last_m4_stamps: Mutex<Option<(u64, u64)>>,
    /// Per-dispatch stamp metadata for the open command buffer.
    pub(crate) stamp_log: Mutex<crate::dispatch_stamps::StampLog>,
    /// Last resolved per-dispatch stamps ([`Self::take_dispatch_stamps`]).
    last_dispatch_stamps: Mutex<Option<Result<crate::dispatch_stamps::DispatchStampBatch, String>>>,
    /// `with_binder` calls since the last [`Self::take_dispatch_count`]
    /// (fusion/telemetry). Commits do not clear it; only the taker does.
    ///
    /// An atomic rather than a `Mutex`: it is bumped on every dispatch, and
    /// the runtime is single-threaded (`!Send`, `!Sync`), so the lock bought
    /// nothing. The same holds for the other per-dispatch flags below.
    pub dispatch_count: AtomicUsize,
    /// Bytes copied out of host mappings into owned `Vec`s since the last
    /// [`Self::take_host_copy_bytes`] ([`crate::tensor::HostMapping::copy_out`]:
    /// the `GpuBuffer::try_read_*` helpers and the decode sessions' owned
    /// logits rows). A read done in place through a mapping adds nothing.
    host_copy_bytes: AtomicU64,
    /// A [`PrecisionMode`] as [`PrecisionMode::to_u8`].
    precision: AtomicU8,
    /// Phase H bridge: TensorOps f32 GEMM with `relaxed_precision` (tf32-class).
    /// Off by default so f32 goldens stay exact; enable via `--tf32` / `set_relaxed_precision`.
    relaxed_precision: AtomicBool,
    /// Prefer TensorOps multi-block flash probe over simdgroup FA-2 (`--flash-tensorops`).
    flash_tensorops: AtomicBool,
    /// Uncommitted residency adds/removes — committed with the next command
    /// buffer (`commit_m4`) or after a drain (`drain_cold_recycles`).
    residency_dirty: AtomicBool,
    /// Cold buffers whose last Arc dropped mid-step; recycled after CB wait.
    pending_cold_recycle: Mutex<Vec<Deferred<PendingRecycle>>>,
    /// Hot buffers whose last Arc dropped; removed from residency after CB wait.
    pending_retirement: Mutex<Vec<Deferred<PendingRetirement>>>,
    /// Live [`BufferKind::External`] wraps per `MTLBuffer` (keyed by its
    /// address). Residency is per buffer and wraps are per call, so the buffer
    /// joins the set with its first wrap and leaves it after its last.
    external_wraps: Mutex<HashMap<usize, usize>>,
    /// Every external wrap ever counted, for tests that assert a refused call
    /// wrapped nothing (the live count above falls back after a sync).
    external_wrap_total: AtomicU64,
    /// External wraps dropped since the last drain; released after CB wait.
    pending_external_release: Mutex<Vec<Deferred<PendingRetirement>>>,
    /// Non-buffer allocations dropped since the last drain. Metal 4 command
    /// buffers do not retain what they bind, so this queue is what keeps a
    /// bound one alive until the work that reads it has completed.
    pending_release: Mutex<Vec<Deferred<PendingRelease>>>,
    /// Bounded Hot params workspace for stable scalar binds (pos-buffer style).
    params: Mutex<Option<ParamsBuffer>>,
    /// Self weak handle so Drop on pooled buffers can schedule recycle. Set
    /// once at construction ([`Arc::new_cyclic`]), so reading it takes no lock.
    self_weak: Weak<GpuRuntime>,
    /// Pooled buffers released on other threads, parked for this one. Drained
    /// at the head of [`Self::drain_cold_recycles`]; closed when the runtime
    /// goes. See [`crate::tensor::RetireQueue`].
    retire: crate::tensor::RetireGuard,
    /// Probed working-set / wired budget (P0b).
    memory_info: Mutex<DeviceMemoryInfo>,
    /// Highest [`Self::current_allocated_bytes`] seen at a fresh pool
    /// allocation since creation or [`Self::reset_peak_allocated_bytes`].
    peak_allocated: AtomicU64,
    /// Test-only: the pool-rounded bytes of every successful
    /// [`Self::alloc_buffer_kind`] request since creation, whether the pool
    /// served it fresh or from its freelist (so the freelist cannot hide an
    /// allocation). Read with [`Self::requested_alloc_bytes`].
    #[cfg(test)]
    requested_alloc: AtomicU64,
    /// [`Self::set_poison_unzeroed`]: fill [`Self::alloc_tensor_unzeroed`]
    /// allocations with NaN bits instead of leaving what the pool last held.
    poison_unzeroed: AtomicBool,
}

/// Kernel-use trace, gated on `TESSL_KERNEL_TRACE=1`: each kernel's
/// pipeline requests, by name.
///
/// Off by default and read through a `OnceLock`, so the cost on the dispatch
/// path when disabled is one relaxed load.
static KERNEL_TRACE_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static KERNEL_TRACE: std::sync::Mutex<std::collections::BTreeMap<String, u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

fn record_kernel_use(name: &str) {
    if !*KERNEL_TRACE_ON.get_or_init(|| std::env::var_os("TESSL_KERNEL_TRACE").is_some()) {
        return;
    }
    if let Ok(mut counts) = KERNEL_TRACE.lock() {
        match counts.get_mut(name) {
            Some(n) => *n += 1,
            None => {
                counts.insert(name.to_string(), 1);
            }
        }
    }
}

/// Every distinct kernel this process has requested a pipeline for, sorted.
///
/// Empty unless `TESSL_KERNEL_TRACE` is set — a caller that forgets to set it
/// would otherwise read an empty trace as "nothing ran".
pub fn traced_kernels() -> Vec<String> {
    KERNEL_TRACE
        .lock()
        .map(|s| s.keys().cloned().collect())
        .unwrap_or_default()
}

/// How many pipelines this process has requested for `name`, under
/// `TESSL_KERNEL_TRACE` (0 without it). A request is not a dispatch: a
/// caller may request once and dispatch many times. Ops that request their
/// pipeline per call (the elementwise casts, for one) count their
/// dispatches this way; difference two readings around the work.
pub fn traced_kernel_count(name: &str) -> u64 {
    KERNEL_TRACE
        .lock()
        .map(|s| s.get(name).copied().unwrap_or(0))
        .unwrap_or(0)
}

/// Whether the trace is recording. Lets a caller distinguish "nothing
/// dispatched" from "tracing was never switched on".
pub fn kernel_trace_enabled() -> bool {
    *KERNEL_TRACE_ON.get_or_init(|| std::env::var_os("TESSL_KERNEL_TRACE").is_some())
}

/// Metallib bytes baked into this binary by `include_bytes!` of the artifact
/// `build.rs` just wrote. Absent on a docs.rs build, which compiles no shaders.
fn embedded_metallib() -> &'static [u8] {
    #[cfg(tessl_embedded_metallib)]
    {
        include_bytes!(env!("TESSL_METALLIB"))
    }
    #[cfg(not(tessl_embedded_metallib))]
    {
        &[]
    }
}

/// `MTLDevice::newLibraryWithData:error:`, which takes a `dispatch_data_t`.
///
/// Checked against objc2-metal 0.3.2: `newLibraryWithData_error(&DispatchData)`,
/// compiled only with the crate feature `dispatch2`. Apple copies the bytes
/// during the call.
fn library_from_data(
    device: &ProtocolObject<dyn MTLDevice>,
    data: &DispatchData,
    what: &str,
) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, String> {
    device
        .newLibraryWithData_error(data)
        .map_err(|e| format!("{what}: {e}"))
}

/// The entry-point names a library defines.
fn library_function_names(library: &ProtocolObject<dyn MTLLibrary>) -> std::collections::HashSet<String> {
    library.functionNames().iter().map(|n| n.to_string()).collect()
}

/// Largest metallib file [`GpuRuntime::from_metallib_path`] and
/// [`GpuRuntime::add_metallib`] read, in bytes. The shipped library is about
/// 3.4 MB; the cap only stops a wrong path (a device, a runaway file) from being
/// read into memory.
pub(crate) const METALLIB_MAX_BYTES: u64 = 256 << 20;

/// The bytes of the metallib at `path` (`path_str` is the same path as text).
/// The file is opened once as a regular file and read through
/// [`METALLIB_MAX_BYTES`] (see [`crate::bounded_file`]). A missing path (a
/// dangling symlink included) keeps the text `metallib missing at {path}` plus
/// `missing_hint`; `io_prefix` leads any other I/O failure. An empty file returns
/// an empty `Vec` for the caller to judge.
fn read_metallib_bytes(path: &Path, path_str: &str, io_prefix: &str, missing_hint: &str) -> Result<Vec<u8>, String> {
    use crate::bounded_file::{read_capped, OpenFail};
    read_capped(path, METALLIB_MAX_BYTES).map_err(|fail| match fail {
        // ENOTDIR (a path under a regular file) is as missing as ENOENT: both
        // were `exists() == false` before the single-open reader.
        OpenFail::Io(e)
            if matches!(
                e.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
            ) =>
        {
            format!("metallib missing at {path_str}{missing_hint}")
        }
        OpenFail::Io(e) => format!("{io_prefix} {path_str}: {e}"),
        OpenFail::NotRegular => {
            format!("metallib at {path_str} is not a regular file (a directory, FIFO or device is refused)")
        }
        OpenFail::TooLarge { len, at_least } => format!(
            "metallib at {path_str} is {}{len} bytes, over the {METALLIB_MAX_BYTES}-byte cap",
            if at_least { "at least " } else { "" }
        ),
    })
}

impl GpuRuntime {
    pub(crate) fn acquire_access(&self) -> Result<RuntimeAccess, String> {
        if self.poison.is_set() {
            return Err(self.poison.error());
        }
        self.access_busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .map_err(|_| "runtime busy: another host mapping, encoder, or submit is active".to_string())?;
        let access = RuntimeAccess(Arc::clone(&self.access_busy));
        if self.poison.is_set() {
            return Err(self.poison.error());
        }
        Ok(access)
    }

    pub(crate) fn host_access(&self) -> Result<RuntimeAccess, String> {
        let access = self.acquire_access()?;
        if let Err(e) = self.commit_m4(true) {
            self.poison_on_failure(e.as_str());
            return Err(e);
        }
        Ok(access)
    }

    /// Latch a test-only poison. Its cause is not a budget-timeout error:
    /// [`Self::is_event_wait_timeout`] is false for it, and
    /// `poison_on_failure` stores it. A real SharedEvent wait that runs
    /// out of budget does not call this. The first and second consecutive
    /// budget timeouts leave the runtime usable; the third poisons it with a
    /// DeviceLost cause of its own.
    ///
    /// This does not hang the GPU. Dependents use it when a real command-buffer
    /// fault cannot be produced, including ojas-metal's host-weight rebuild.
    pub fn poison_as_shared_event_timeout_for_test(&self) {
        self.poison
            .set("Metal 4 SharedEvent wait timed out (poison_as_shared_event_timeout_for_test)");
    }

    pub fn new() -> Result<Arc<Self>, String> {
        Self::from_embedded_metallib(/*timestamps*/ true, Shared::new())
    }

    /// Inference decode runtime: no CounterHeap timestamps (host encode tax).
    pub fn new_inference() -> Result<Arc<Self>, String> {
        Self::from_embedded_metallib(/*timestamps*/ false, Shared::new())
    }

    /// Like [`Self::new`], under a [`Shared`] other runtimes may also use: one
    /// poison latch and one commit clock across them. Each runtime still owns
    /// its queue, its pool and its buffers, and is `!Send` as before.
    pub fn with_shared(shared: Arc<Shared>) -> Result<Arc<Self>, String> {
        Self::from_embedded_metallib(/*timestamps*/ true, shared)
    }

    /// Like [`Self::new_inference`], under a [`Shared`] (see [`Self::with_shared`]).
    pub fn with_shared_inference(shared: Arc<Shared>) -> Result<Arc<Self>, String> {
        Self::from_embedded_metallib(/*timestamps*/ false, shared)
    }

    /// The [`Shared`] this runtime was made under.
    pub fn shared(&self) -> &Arc<Shared> {
        &self.shared
    }

    /// The timeline view of this runtime's private lifetime event.
    pub fn timeline(&self) -> Timeline<'_> {
        Timeline::new(self)
    }

    /// Shaders compiled by `build.rs`, embedded in this binary.
    ///
    /// `TESSL_METALLIB` is still the on-disk artifact (`metallib_path`, and
    /// `DEP_TESSL_METALLIB` for dependents). Opening a runtime does not read
    /// it. A docs.rs build has no shaders, so the slice is empty and
    /// [`Self::new`] fails instead of looking for a file that was never written.
    fn from_embedded_metallib(timestamps: bool, shared: Arc<Shared>) -> Result<Arc<Self>, String> {
        let bytes = embedded_metallib();
        if bytes.is_empty() {
            return Err(
                "embedded metallib is empty; this binary was built without shaders (DOCS_RS or a skipped AOT)".into(),
            );
        }
        // `from_static_bytes` borrows the embedded slice. `newLibraryWithData`
        // copies it (Apple's `MTLDevice` contract), so the `DispatchData` can
        // drop when this function returns.
        let data = DispatchData::from_static_bytes(bytes);
        let device =
            MTLCreateSystemDefaultDevice().ok_or_else(|| "MTLCreateSystemDefaultDevice returned nil".to_string())?;
        let library = library_from_data(&device, &data, "load embedded metallib")?;
        Self::assemble(device, library, timestamps, shared)
    }

    pub fn from_metallib_path(path: &Path) -> Result<Arc<Self>, String> {
        Self::from_metallib_path_opts(path, /*timestamps*/ true)
    }

    pub fn from_metallib_path_opts(path: &Path, timestamps: bool) -> Result<Arc<Self>, String> {
        let device =
            MTLCreateSystemDefaultDevice().ok_or_else(|| "MTLCreateSystemDefaultDevice returned nil".to_string())?;

        let path_str = path
            .to_str()
            .ok_or_else(|| format!("non-utf8 metallib path: {path:?}"))?;
        let bytes = read_metallib_bytes(path, path_str, "read metallib", " (build.rs AOT failed?)")?;
        if bytes.is_empty() {
            return Err(format!("load metallib: {path_str} is empty"));
        }
        let data = DispatchData::from_bytes(&bytes);
        let library = library_from_data(&device, &data, "load metallib")?;
        Self::assemble(device, library, timestamps, Shared::new())
    }

    fn assemble(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        library: Retained<ProtocolObject<dyn MTLLibrary>>,
        timestamps: bool,
        shared: Arc<Shared>,
    ) -> Result<Arc<Self>, String> {
        let metal4 = try_init_metal4(&device, timestamps)
            .map_err(|err| format!("Metal 4 encode package unavailable ({err}); metal-runtime requires Metal 4"))?;

        let has_tensorops = library
            .newFunctionWithName(&NSString::from_str("matmul2d_tensorops_f32"))
            .is_some();

        let max_buffer_length = device.maxBufferLength();
        let recommended = device.recommendedMaxWorkingSetSize();
        let memory_size = probe_system_memory_size();
        let wired_budget = ((recommended as f64) * 0.9) as u64;
        let mem_info = DeviceMemoryInfo {
            recommended_working_set: recommended,
            memory_size,
            wired_budget,
            pool_cache_cap: DEFAULT_POOL_CACHE_BYTES,
            has_unified_memory: device.hasUnifiedMemory(),
        };

        let poison = Arc::clone(&shared.poison);
        let fence = HostFence::new(FenceParts {
            lifetime_event: &metal4.lifetime_event,
            submitted: &metal4.event_value,
            wait_ms: &metal4.event_wait_ms,
            timeouts: &metal4.consecutive_wait_timeouts,
            poison: &poison,
        });
        // clippy::arc_with_non_send_sync: `Retained<ProtocolObject<..>>` is not
        // marked Send/Sync by objc2, so this Arc trips the lint. `Rc` is not the
        // fix it suggests: `Arc<GpuRuntime>` is the type in every public
        // signature in this crate, and `self_weak` needs `Weak<GpuRuntime>` to
        // schedule buffer recycling from Drop. Marking the type Send/Sync would
        // be an unsafe assertion about Metal's threading that this crate has not
        // established, so the Arc stays and the lint is silenced here.
        #[allow(clippy::arc_with_non_send_sync)]
        let rt = Arc::new_cyclic(|self_weak| Self {
            access_busy: Arc::new(AtomicBool::new(false)),
            poison,
            shared,
            fence,
            commit_feedback_reports: Arc::new(AtomicU64::new(0)),
            device,
            library,
            overlay_libraries: Mutex::new(Vec::new()),
            metal4,
            pipelines: Mutex::new(PipelineCache::new()),
            pool: Mutex::new(BufferPool::new(DEFAULT_POOL_CACHE_BYTES, max_buffer_length)),
            bump: Mutex::new(None),
            has_tensorops,
            async_encode: AtomicBool::new(false),
            async_scopes: AtomicUsize::new(0),
            serialized: AtomicBool::new(false),
            active_m4: Mutex::new(None),
            last_m4_stamps: Mutex::new(None),
            stamp_log: Mutex::new(crate::dispatch_stamps::StampLog::default()),
            last_dispatch_stamps: Mutex::new(None),
            dispatch_count: AtomicUsize::new(0),
            host_copy_bytes: AtomicU64::new(0),
            precision: AtomicU8::new(PrecisionMode::F32.to_u8()),
            relaxed_precision: AtomicBool::new(false),
            flash_tensorops: AtomicBool::new(false),
            residency_dirty: AtomicBool::new(false),
            pending_cold_recycle: Mutex::new(Vec::new()),
            pending_retirement: Mutex::new(Vec::new()),
            external_wraps: Mutex::new(HashMap::new()),
            external_wrap_total: AtomicU64::new(0),
            pending_external_release: Mutex::new(Vec::new()),
            pending_release: Mutex::new(Vec::new()),
            params: Mutex::new(None),
            self_weak: self_weak.clone(),
            retire: crate::tensor::RetireGuard(crate::tensor::RetireQueue::new()),
            memory_info: Mutex::new(mem_info),
            peak_allocated: AtomicU64::new(0),
            #[cfg(test)]
            requested_alloc: AtomicU64::new(0),
            poison_unzeroed: AtomicBool::new(false),
        });
        Ok(rt)
    }

    pub fn has_tensorops(&self) -> bool {
        self.has_tensorops
    }

    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    /// Bytes of threadgroup memory a single dispatch may request.
    ///
    /// Kernels that stage an operand tile in `threadgroup` memory size that
    /// request from a runtime dimension — the Q4 GEMV caches the whole `x`
    /// vector, i.e. `cols * 4` bytes. Exceeding the limit is a dispatch-time
    /// failure whose message names neither the kernel nor the dimension, so
    /// callers check against this first. Apple guarantees at least 32 KiB;
    /// current Apple silicon reports more.
    pub fn max_threadgroup_memory(&self) -> usize {
        self.device.maxThreadgroupMemoryLength()
    }

    pub fn set_precision(&self, mode: PrecisionMode) {
        self.precision.store(mode.to_u8(), Ordering::Release);
    }

    pub fn precision(&self) -> PrecisionMode {
        PrecisionMode::from_u8(self.precision.load(Ordering::Acquire))
    }

    /// Opt into TensorOps f32 `relaxed_precision` (tf32-class) GEMMs. Ignored when
    /// [`PrecisionMode::Bf16`] (bf16 path takes precedence) or TensorOps is absent.
    ///
    /// The cooperative kernels this selects take the same operand views as
    /// exact f32: any view starting on a 16-byte boundary.
    pub fn set_relaxed_precision(&self, on: bool) {
        self.relaxed_precision.store(on, Ordering::Release);
    }

    pub fn relaxed_precision(&self) -> bool {
        self.relaxed_precision.load(Ordering::Acquire)
    }

    pub fn set_flash_tensorops(&self, on: bool) {
        self.flash_tensorops.store(on, Ordering::Release);
    }

    pub fn flash_tensorops(&self) -> bool {
        self.flash_tensorops.load(Ordering::Acquire)
    }

    pub fn memory_info(&self) -> DeviceMemoryInfo {
        *self.memory_info.lock().unwrap()
    }

    /// Whether an encode, submit, GPU fault, or third consecutive wait-budget
    /// timeout has latched this runtime permanently.
    ///
    /// Callers read this instead of matching the poison string. The bit is the
    /// same one [`Self::poison_as_shared_event_timeout_for_test`] sets, and the
    /// same one a `MTL4CommitFeedback` error sets. A budget timeout does not set
    /// it, and does not use that helper's string, until the third consecutive one.
    pub fn is_poisoned(&self) -> bool {
        self.poison.is_set()
    }

    /// Bytes this `MTLDevice` currently has allocated, from
    /// `MTLDevice::currentAllocatedSize` (objc2-metal 0.3.2, a safe method).
    ///
    /// This is the live figure. [`Self::memory_info`] stays the startup snapshot
    /// of the working set, wired budget, and pool-cache cap.
    pub fn current_allocated_bytes(&self) -> u64 {
        self.device.currentAllocatedSize() as u64
    }

    /// The highest [`Self::current_allocated_bytes`] since this runtime was
    /// made or [`Self::reset_peak_allocated_bytes`] last ran.
    ///
    /// Sampled at every buffer the pool creates (a freelist hit allocates
    /// nothing), which is the only point the figure rises for this crate's
    /// allocations, so it is the exact peak of what the pool held. Memory
    /// Metal allocates outside the pool (pipelines, argument tables) is
    /// counted when the next pool buffer is made.
    pub fn peak_allocated_bytes(&self) -> u64 {
        self.peak_allocated
            .load(Ordering::Acquire)
            .max(self.current_allocated_bytes())
    }

    /// Test-only running total of the pool-rounded bytes every pool
    /// allocation request has taken ([`Self::allocated_bytes_for`] at each
    /// [`Self::alloc_buffer_kind`]); difference two readings around the work
    /// to get what it allocated, independent of recycling.
    #[cfg(test)]
    pub(crate) fn requested_alloc_bytes(&self) -> u64 {
        self.requested_alloc.load(Ordering::Acquire)
    }

    /// Restart [`Self::peak_allocated_bytes`] from what is allocated now.
    pub fn reset_peak_allocated_bytes(&self) {
        self.peak_allocated
            .store(self.current_allocated_bytes(), Ordering::Release);
    }

    /// Device bytes a pool allocation of `nbytes` takes: the length the
    /// buffer is made at, which is what `currentAllocatedSize` charges for
    /// it from 16 KiB up. A Cold request of up to 1 MiB, and anything under
    /// 16 KiB, rounds to a power of two (at least 256); everything else to
    /// a multiple of 16 KiB. Saturates at `u64::MAX` where the rounding
    /// overflows (an allocation that would be refused).
    pub fn allocated_bytes_for(nbytes: usize, kind: BufferKind) -> u64 {
        BufferPool::bucket(nbytes, kind).map_or(u64::MAX, |n| n as u64)
    }

    /// Replace the probed `recommendedMaxWorkingSetSize` in
    /// [`Self::memory_info`], which the training step's pre-flight compares
    /// against, so a test can make a step that fits not fit. Like
    /// [`Self::poison_as_shared_event_timeout_for_test`], for tests only.
    pub fn set_recommended_working_set_for_test(&self, bytes: u64) {
        if let Ok(mut info) = self.memory_info.lock() {
            info.recommended_working_set = bytes;
        }
    }

    /// Cap freelist cache bytes (CLI `--pool-cache-mb`).
    pub fn set_pool_cache_cap_bytes(&self, bytes: usize) {
        if let Ok(mut info) = self.memory_info.lock() {
            info.pool_cache_cap = bytes;
        }
        BufferPool::set_max_cache_bytes(&mut self.pool_recovering(), bytes);
    }

    /// Destroy every cached buffer in the pool free list, releasing its ledger
    /// charge. Returns the bytes freed. Free-listed buffers are idle: they
    /// were parked after the GPU finished with them.
    ///
    /// Uses `try_lock` to avoid recursive deadlock if called while the pool
    /// lock is already held on the calling thread.
    pub fn trim_free_list(&self) -> usize {
        match self.pool.try_lock() {
            Ok(mut pool) => pool.trim_free_list(),
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner().trim_free_list(),
            Err(TryLockError::WouldBlock) => 0,
        }
    }

    /// The pool lock, taken through a poisoning panic. Every path that gives
    /// ledger-charged bytes back (the drain, the trims, the cache cap) uses
    /// this rather than skipping on `Err`: a skipped release leaves the Live
    /// or Cached charge on the ledger for good. The pool is a freelist plus
    /// byte counters and its ledger calls are all that can unwind under the
    /// lock, so what a poisoned guard exposes is at worst a counter a step
    /// ahead of the ledger, which the release saturates rather than trusts.
    /// Allocation and `set_pool_ledger` still refuse a poisoned pool: they
    /// would take on a new charge against books that may be torn.
    fn pool_recovering(&self) -> MutexGuard<'_, BufferPool> {
        self.pool.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Store `wired_budget` as `fraction` times `recommendedMaxWorkingSetSize`.
    ///
    /// A finite fraction is clamped to 0.5–0.95. A non-finite fraction is
    /// refused and the stored budget is left unchanged (`f64::clamp` would
    /// keep NaN, and `NaN as u64` is 0). The arch02 train banner prints the
    /// stored field. It is not an admission cap, this function does not log,
    /// and raising `iogpu.wired_limit_mb` still requires sysctl.
    ///
    /// A poisoned `memory_info` lock is an error. [`Self::memory_info`] panics
    /// on that same poison.
    pub fn set_wired_fraction(&self, fraction: f64) -> Result<(), String> {
        if !fraction.is_finite() {
            return Err("set_wired_fraction: fraction must be finite".to_string());
        }
        let frac = fraction.clamp(0.5, 0.95);
        let mut info = self
            .memory_info
            .lock()
            .map_err(|_| "set_wired_fraction: memory_info lock is poisoned".to_string())?;
        info.wired_budget = ((info.recommended_working_set as f64) * frac) as u64;
        Ok(())
    }

    /// Last CounterHeap (t0, t1) from the most recent Metal 4 synchronize, if any.
    pub fn take_metal4_stamps(&self) -> Option<(u64, u64)> {
        self.last_m4_stamps.lock().ok().and_then(|mut g| g.take())
    }

    /// Per-dispatch stamps from the most recent waiting commit, if the command
    /// buffer was armed (see [`crate::dispatch_stamps`]). `Some(Err(_))` means
    /// stamps were pending but could not be read back; it is never a clean batch.
    pub fn take_dispatch_stamps(&self) -> Option<Result<crate::dispatch_stamps::DispatchStampBatch, String>> {
        self.last_dispatch_stamps.lock().ok().and_then(|mut g| g.take())
    }

    /// Kernel names keyed by pipeline address (per-dispatch stamp tagging).
    pub(crate) fn pipeline_names_by_ptr(&self) -> Result<HashMap<usize, String>, String> {
        Ok(self.pipelines.lock().map_err(|e| e.to_string())?.names_by_ptr())
    }

    /// Keep a resolved command buffer's stamps until taken. A token that spans
    /// several waiting commits (host mappings commit and wait) accumulates into
    /// one batch; an error from any of them sticks.
    pub(crate) fn store_dispatch_stamps(&self, result: Result<crate::dispatch_stamps::DispatchStampBatch, String>) {
        let Ok(mut slot) = self.last_dispatch_stamps.lock() else {
            return;
        };
        *slot = Some(match (slot.take(), result) {
            (Some(Err(e)), _) | (_, Err(e)) => Err(e),
            (Some(Ok(mut prev)), Ok(next)) => {
                prev.merge(next);
                Ok(prev)
            }
            (None, Ok(next)) => Ok(next),
        });
    }

    /// True when this runtime owns a per-dispatch stamp heap.
    pub fn dispatch_stamp_heap_available(&self) -> bool {
        self.metal4.stamp_heap.is_some()
    }

    pub(crate) fn weak_self(&self) -> Weak<GpuRuntime> {
        self.self_weak.clone()
    }

    /// The handoff event: a `MTLSharedEvent` tessl signals on every Metal 4
    /// commit, after its own work up to that value has completed. Cross-crate
    /// callers that share an `MTLBuffer` (for example sparsl SpMV reading a
    /// tessl GEMM output) wait on this event after tessl work -- queues are not
    /// merged.
    ///
    /// This is a handoff point and nothing more. It is **not** the event the
    /// runtime frees memory on: the allocator reset, the const-arena rewind,
    /// pool recycling and the drop wait all read a private lifetime event that
    /// only tessl's queue signals and that no code outside the crate can
    /// reach. So a foreign `setSignaledValue` on this event (a safe call in
    /// objc2-metal) cannot make tessl reset or recycle memory the GPU is still
    /// using. What a foreign signal can do is make a waiter on this event
    /// wake before tessl's work is done; that is the signaler's own
    /// contract, and [`Self::handoff_foreign_signal`] reports it.
    ///
    /// Two directions, both explicit:
    /// - tessl to foreign: wait on `(shared_event(), v)` with `v <=`
    ///   [`Self::last_signaled_value`]. Reaching `v` implies tessl's work
    ///   through commit `v` has completed.
    /// - foreign to tessl: tessl has no wait on a value it did not submit.
    ///   Finish the foreign work and wait for it on the host (for example
    ///   `waitUntilSignaledValue` on the foreign queue's own event) before
    ///   tessl encodes against the buffer, or before the last tessl owner of an
    ///   external buffer lets go of it. See `Tensor::from_mtl_buffer`.
    ///
    /// This accessor, [`Self::last_signaled_value`] and
    /// [`Self::last_completed_value`] are the whole public view of the Metal 4
    /// package. Its queue, allocators, argument table, constant arena,
    /// residency set and lifetime event stay inside the crate: a caller
    /// holding them could encode or reset outside the encoder lease, or
    /// advance the arena cursor under a command buffer still reading it.
    ///
    /// ```compile_fail,E0616
    /// fn reach_in(rt: &tessl::GpuRuntime) {
    ///     let _queue = &rt.metal4.queue;
    /// }
    /// ```
    ///
    /// ```compile_fail,E0616
    /// fn reach_the_lifetime_event(rt: &tessl::GpuRuntime) {
    ///     let _event = &rt.metal4.lifetime_event;
    /// }
    /// ```
    pub fn shared_event(&self) -> &ProtocolObject<dyn MTLSharedEvent> {
        &self.metal4.handoff_event
    }

    /// Last timeline value this runtime has submitted a signal for (`0` if no
    /// commit has signaled yet). Pair with [`Self::shared_event`] for handoff.
    pub fn last_signaled_value(&self) -> u64 {
        self.metal4.event_value.load(Ordering::Acquire)
    }

    /// The highest commit whose work tessl itself has seen complete (read from
    /// the private lifetime event, so a foreign signal cannot raise it). It is
    /// at most [`Self::last_signaled_value`].
    pub fn last_completed_value(&self) -> u64 {
        // Signaled first, then submitted: the second read can only be larger,
        // so the minimum is never above a value the runtime had submitted.
        let completed = self.metal4.lifetime_event.signaledValue();
        completed.min(self.metal4.event_value.load(Ordering::Acquire))
    }

    /// `Some(v)` when the handoff event holds a value above anything this
    /// runtime has submitted, which only foreign code can have put there.
    ///
    /// Safe to ignore for memory lifetime (no lifetime decision reads that
    /// event). Pre-signaling `last_signaled_value() + 1` to announce "the next
    /// commit" is such a signal. A waiter on [`Self::shared_event`] that sees
    /// it must not read it as "tessl completed commit `v`".
    pub fn handoff_foreign_signal(&self) -> Option<u64> {
        // Signaled first, then submitted, as in `last_completed_value`.
        let signaled = self.metal4.handoff_event.signaledValue();
        let submitted = self.metal4.event_value.load(Ordering::Acquire);
        (signaled > submitted).then_some(signaled)
    }

    /// Longest, in milliseconds, one runtime wait on the GPU timeline blocks
    /// before it returns the error [`Self::is_event_wait_timeout`] recognises.
    /// Starts at [`DEFAULT_EVENT_WAIT_MS`], or `TESSL_EVENT_WAIT_MS` when that
    /// holds a value in [`EVENT_WAIT_MS_RANGE`].
    pub fn event_wait_ms(&self) -> u64 {
        self.metal4.event_wait_ms.load(Ordering::Acquire)
    }

    /// Set the wait budget of [`Self::event_wait_ms`]. Refuses a value outside
    /// [`EVENT_WAIT_MS_RANGE`], so no wait is unbounded or zero.
    pub fn set_event_wait_ms(&self, ms: u64) -> Result<(), String> {
        if !EVENT_WAIT_MS_RANGE.contains(&ms) {
            return Err(format!(
                "event wait budget {ms} ms is outside {}..={} ms",
                EVENT_WAIT_MS_RANGE.start(),
                EVENT_WAIT_MS_RANGE.end()
            ));
        }
        self.metal4.event_wait_ms.store(ms, Ordering::Release);
        Ok(())
    }

    /// Whether `error` is the budget-exceeded error of a wait on the GPU
    /// timeline.
    ///
    /// One or two consecutive errors of this kind do **not** poison the runtime.
    /// A slow command buffer is not a faulted one: the work is still queued and
    /// every allocator, arena offset and pooled buffer stays exactly as it was,
    /// so nothing was reset or recycled early. Retry [`Self::synchronize`] to
    /// keep waiting, or raise the budget with [`Self::set_event_wait_ms`] or
    /// `TESSL_EVENT_WAIT_MS`. A successful wait clears the streak. The third
    /// consecutive timeout poisons the runtime (DeviceLost) and is not this
    /// error, so a caller that retries on [`Self::is_event_wait_timeout`] stops.
    /// (A GPU fault, and a lifetime event that runs ahead of what was submitted,
    /// still poison on the first failure.)
    pub fn is_event_wait_timeout(error: &str) -> bool {
        error.starts_with(EVENT_WAIT_TIMEOUT_PREFIX)
    }

    /// Register a buffer in the Metal 4 residency set (deferred commit).
    pub(crate) fn register_residency(&self, buf: &ProtocolObject<dyn MTLBuffer>) {
        self.register_allocation(ProtocolObject::<dyn MTLAllocation>::from_ref(buf));
    }

    /// Register any [`MTLAllocation`] (buffers, ICB, …) in the residency set.
    pub(crate) fn register_allocation(&self, alloc: &ProtocolObject<dyn MTLAllocation>) {
        let m4 = &self.metal4;
        m4.residency.addAllocation(alloc);
        m4.residency_count.fetch_add(1, Ordering::Relaxed);
        self.residency_dirty.store(true, Ordering::Release);
    }

    /// Mark allocation for removal on next residency commit (after CB complete).
    pub(crate) fn unregister_residency(&self, buf: &ProtocolObject<dyn MTLBuffer>) {
        self.unregister_allocation(ProtocolObject::<dyn MTLAllocation>::from_ref(buf));
    }

    /// [`Self::unregister_residency`] for any [`MTLAllocation`].
    fn unregister_allocation(&self, alloc: &ProtocolObject<dyn MTLAllocation>) {
        let m4 = &self.metal4;
        m4.residency.removeAllocation(alloc);
        // Saturating, as the old locked `saturating_sub` was. A CAS loop
        // rather than `fetch_update`, which current stable deprecates and the
        // MSRV's `try_update` replacement does not have.
        let count = &m4.residency_count;
        let mut c = count.load(Ordering::Relaxed);
        while let Err(now) = count.compare_exchange_weak(c, c.saturating_sub(1), Ordering::Relaxed, Ordering::Relaxed) {
            c = now;
        }
        self.residency_dirty.store(true, Ordering::Release);
    }

    /// Called from [`crate::tensor::PooledBuffer`] Drop for cold temps.
    pub(crate) fn schedule_cold_recycle(&self, buffer: Retained<ProtocolObject<dyn MTLBuffer>>, nbytes: usize) {
        push_deferred(&self.pending_cold_recycle, self.release_point(), (buffer, nbytes));
    }

    /// Wraps of caller buffers counted since the runtime was made. Test hook.
    #[doc(hidden)]
    pub fn external_wrap_total(&self) -> u64 {
        self.external_wrap_total.load(Ordering::Relaxed)
    }

    /// Count a new wrap of a caller-owned buffer, adding it to the residency
    /// set if it is the first live one.
    pub(crate) fn retain_external(&self, buffer: &ProtocolObject<dyn MTLBuffer>) {
        let key = buffer as *const ProtocolObject<dyn MTLBuffer> as *const () as usize;
        self.external_wrap_total.fetch_add(1, Ordering::Relaxed);
        let mut wraps = self.external_wraps.lock().unwrap_or_else(|p| p.into_inner());
        let n = wraps.entry(key).or_insert(0);
        *n += 1;
        if *n == 1 {
            self.register_residency(buffer);
        }
    }

    /// A wrap of a caller-owned buffer dropped; its count falls after the GPU
    /// has caught up, and the last one removes it from residency.
    pub(crate) fn schedule_external_release(&self, buffer: Retained<ProtocolObject<dyn MTLBuffer>>) {
        push_deferred(&self.pending_external_release, self.release_point(), buffer);
    }

    /// Retire a Hot buffer after all submitted work has completed.
    ///
    /// Hot storage never enters the freelist, but must leave the residency set
    /// when its final handle drops.
    pub(crate) fn schedule_hot_retirement(&self, buffer: Retained<ProtocolObject<dyn MTLBuffer>>) {
        push_deferred(&self.pending_retirement, self.release_point(), buffer);
    }

    /// Hold `alloc` until submitted work has completed, then release it,
    /// removing it from the residency set first when `resident`.
    pub(crate) fn schedule_release(&self, alloc: Retained<ProtocolObject<dyn MTLAllocation>>, resident: bool) {
        push_deferred(&self.pending_release, self.release_point(), (alloc, resident));
    }

    /// The shared-event value after which a release scheduled now is safe:
    /// the next commit's, or a value no later than it. Under a [`Shared`]
    /// several runtimes use, the next commit draws a value above this one, and
    /// this runtime's event reaches that value only at that commit, so the
    /// release still waits for exactly that commit. See [`Deferred`].
    fn release_point(&self) -> u64 {
        self.metal4.event_value.load(Ordering::Acquire) + 1
    }

    /// The lifetime event's value, after checking it against what this runtime
    /// submitted. A value above that was set by something other than the queue
    /// and cannot be evidence of completion, so the runtime poisons and
    /// refuses the lifetime decision that was about to rest on it.
    fn checked_lifetime_value(&self) -> Result<u64, String> {
        self.fence.checked_value()
    }

    /// Block until the lifetime event reaches `value` (a value this runtime
    /// submitted), for at most [`Self::event_wait_ms`]. The one wait every
    /// lifetime decision goes through.
    ///
    /// A budget timeout leaves the runtime usable. The third consecutive one
    /// poisons it (DeviceLost) and later calls return that poison without
    /// waiting out another budget. A wait that reaches `value` clears the streak.
    /// The implementation is [`HostFence::wait`], shared with the host threads
    /// that wait on a [`crate::shared_buf::SharedBuf`] fence.
    pub(crate) fn wait_lifetime_event(&self, value: u64) -> Result<(), String> {
        self.fence.wait(value)
    }

    /// Latch a failure as permanent, except a wait that merely ran out of
    /// budget: that leaves the runtime consistent and retryable.
    fn poison_on_failure(&self, error: &str) {
        if !Self::is_event_wait_timeout(error) {
            self.poison.set(error);
        }
    }

    /// Release what the GPU is done with: every deferred item whose release
    /// point is at or below `completed`. Cold allocs leave residency and
    /// return to the freelist; retired Hot allocs leave residency without
    /// recycling. A waiting commit passes `u64::MAX` (nothing in flight, no
    /// command buffer open); a non-waiting one passes the event value the GPU
    /// has reached, so a run that never waits still recycles. An allocation
    /// passes `u64::MAX` when it finds the same state
    /// ([`Self::recycle_if_idle`]), so what was dropped after a wait is
    /// reusable at once rather than at the next commit.
    fn drain_cold_recycles(&self, completed: u64) {
        // Buffers other threads released are dropped here, on this thread, so
        // their recycles are scheduled below like any other drop's.
        self.retire.0.drain();
        let mut cold = Requeue {
            queue: &self.pending_cold_recycle,
            items: take_completed_deferred(&self.pending_cold_recycle, completed),
        };
        let mut retired = Requeue {
            queue: &self.pending_retirement,
            items: take_completed_deferred(&self.pending_retirement, completed),
        };
        let released = take_completed(&self.pending_external_release, completed);
        let other = take_completed(&self.pending_release, completed);
        if cold.items.is_empty() && retired.items.is_empty() && released.is_empty() && other.is_empty() {
            return;
        }
        for (alloc, _) in other.iter().filter(|(_, resident)| *resident) {
            self.unregister_allocation(alloc);
        }
        {
            let mut wraps = self.external_wraps.lock().unwrap_or_else(|p| p.into_inner());
            for buf in &released {
                let key = &**buf as *const ProtocolObject<dyn MTLBuffer> as *const () as usize;
                match wraps.get_mut(&key) {
                    Some(n) if *n > 1 => *n -= 1,
                    Some(_) => {
                        wraps.remove(&key);
                        self.unregister_residency(buf);
                    }
                    // Counted at every successful wrap, so a release always
                    // has an entry; unregistering is still the safe side.
                    None => self.unregister_residency(buf),
                }
            }
        }
        // One item at a time, each leaving its queue only once the pool has
        // finished with its ledger calls, and leaving the residency set only
        // then too. A ledger that panics partway leaves the rest queued
        // ([`Requeue`]) and still resident, rather than dropped with their
        // charges held or removed from residency twice by the retry. The
        // buffers the pool destroys wait here until the removals are flushed.
        let mut destroyed = Vec::new();
        while let Some((after, (buffer, nbytes))) = cold.items.pop() {
            let mut held = InFlightRecycle {
                rt: self,
                after,
                nbytes,
                handle: buffer.clone(),
                buffer: Some(buffer),
            };
            destroyed.extend(BufferPool::recycle(&mut self.pool_recovering(), &mut held.buffer));
        }
        while let Some((_, buf)) = retired.items.last() {
            let key = buf.length();
            self.pool_recovering().retire(key);
            self.unregister_residency(buf);
            destroyed.extend(retired.items.pop().map(|(_, buf)| buf));
        }
        self.flush_residency();
        drop(destroyed);
        drop(other);
    }

    /// Install (or remove, with `None`) the host's byte ledger for this
    /// runtime's buffer pool. See [`crate::pool_ledger`].
    ///
    /// Refused unless the pool is empty (nothing handed out, nothing cached):
    /// a buffer made before the ledger existed has no charge to give back.
    /// Install it right after the runtime is made.
    pub fn set_pool_ledger(&self, ledger: Option<Arc<dyn PoolLedger>>) -> Result<(), String> {
        let mut pool = self.pool.lock().map_err(|e| e.to_string())?;
        if pool.live_bytes != 0 || pool.cached_bytes != 0 {
            return Err(format!(
                "pool ledger must be set before the first pool allocation ({} live and {} cached bytes held)",
                pool.live_bytes, pool.cached_bytes
            ));
        }
        pool.ledger = ledger;
        Ok(())
    }

    /// What the pool holds now: bucket bytes handed out or waiting for the
    /// GPU, and bucket bytes parked on the free list. Counted with or without
    /// a ledger.
    pub fn pool_resident(&self) -> PoolResident {
        let pool = self.pool_recovering();
        PoolResident {
            live_bytes: pool.live_bytes as u64,
            cached_bytes: pool.cached_bytes as u64,
        }
    }

    /// Release the dropped buffers the GPU has finished with, without waiting
    /// for it, so a caller about to allocate under a ledger cap sees them
    /// counted out. Releases every deferred item whose release point is at or
    /// below `timeline_value`, clamped to what the private lifetime event has
    /// reached (a value above that cannot free memory the GPU may still read).
    /// Returns the bytes that left the live balance.
    ///
    /// Errors on a poisoned runtime, or when the lifetime event reads above
    /// anything this runtime submitted (which poisons it).
    /// `reclaim` does not take the batch lock. On a runtime whose batch lock a
    /// panic poisoned, it returns `Ok(0)` (releasing nothing parked) until a
    /// refusal latches the runtime, and errors from then on. Such a runtime is
    /// not recoverable: drop it, which releases its parked queue (see
    /// [`GpuRuntime`]).
    pub fn reclaim(&self, timeline_value: u64) -> Result<u64, String> {
        if self.poison.is_set() {
            return Err(self.poison.error());
        }
        let completed = self.checked_lifetime_value()?;
        let before = self.pool_resident().live_bytes;
        self.drain_cold_recycles(timeline_value.min(completed));
        Ok(before.saturating_sub(self.pool_resident().live_bytes))
    }

    /// Hand back what the pool's ledger still holds for this runtime: the
    /// free list and the dropped buffers waiting on the GPU. Called only when
    /// the runtime is being dropped with its GPU work finished; a runtime that
    /// leaks its in-flight buffers keeps their charges.
    ///
    /// There is no later pass after Drop, so a release that panics must not
    /// stop the ones after it: each is caught, the first panic is kept, and it
    /// is resumed once everything else is released (see [`DropReleases`]).
    fn release_pool_ledger(&mut self) {
        let pool = mutex_value_mut(&mut self.pool);
        let Some(ledger) = pool.ledger.clone() else {
            return;
        };
        let mut releases = DropReleases::new(ledger);
        for (&key, buffers) in &pool.freelist {
            for _ in buffers {
                releases.give_back(LedgerClass::Cached, key);
            }
        }
        for (_, (buffer, _)) in mutex_value_mut(&mut self.pending_cold_recycle).iter() {
            releases.give_back(LedgerClass::Live, buffer.length());
        }
        for (_, buffer) in mutex_value_mut(&mut self.pending_retirement).iter() {
            releases.give_back(LedgerClass::Live, buffer.length());
        }
        releases.finish();
    }

    /// The queue other threads release pooled buffers into, for the `SharedBuf`s made over this runtime.
    pub(crate) fn retire_queue(&self) -> Arc<crate::tensor::RetireQueue> {
        Arc::clone(&self.retire.0)
    }

    /// Whether any deferred release is waiting on the GPU.
    pub(crate) fn deferred_pending(&self) -> bool {
        fn waiting<T>(queue: &Mutex<Vec<Deferred<T>>>) -> bool {
            !queue.lock().unwrap_or_else(PoisonError::into_inner).is_empty()
        }
        waiting(&self.pending_cold_recycle)
            || waiting(&self.pending_retirement)
            || waiting(&self.pending_external_release)
            || waiting(&self.pending_release)
    }

    /// Recycle at allocation time: release everything deferred when the GPU
    /// has nothing left that could read it, so a buffer dropped after a wait
    /// serves the next allocation instead of waiting for the next commit.
    ///
    /// A release point is the next commit's value ([`Self::release_point`]),
    /// because a drop cannot tell whether a command buffer is open. That is
    /// right while one is: it may bind the dropped buffer. It is needlessly
    /// late once none is open and every submitted command buffer has
    /// completed: the buffer has no owner left, so no later command can bind
    /// it, and none that could have is still running. That is the state a
    /// waiting commit with no batch drains in ([`Self::commit_m4`]), and this
    /// drains under the same two conditions, checked here:
    ///
    /// - no command buffer is open. A held `active_m4` lock (this call is
    ///   inside a commit or an encode step on this thread) is read as "may be
    ///   open" and skips, as [`Self::flush_residency`] skips under it. A
    ///   poisoned lock nobody holds is recovered, not skipped;
    /// - the lifetime event, read through [`Self::checked_lifetime_value`] so
    ///   a signal the queue never made poisons instead of counting, has
    ///   reached everything submitted.
    ///
    /// Otherwise it does nothing and never waits: an allocation while work
    /// is queued or running allocates fresh memory, as before. Errors only
    /// where that check does (a dishonest lifetime event).
    fn recycle_if_idle(&self) -> Result<(), String> {
        if !self.deferred_pending() && self.retire.0.parked_len() == 0 {
            return Ok(());
        }
        {
            // A poisoned lock is not a held one: the panic that poisoned it
            // is over, and what the queues wait for is "no command buffer
            // open", which the recovered guard answers. Skipping on it would
            // park every deferred recycle behind one past panic for good.
            let batch = match self.active_m4.try_lock() {
                Ok(batch) => batch,
                Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
                Err(TryLockError::WouldBlock) => return Ok(()),
            };
            if batch.as_ref().is_some_and(|b| b.cb_open) {
                return Ok(());
            }
        }
        let completed = self.checked_lifetime_value()?;
        if completed < self.metal4.event_value.load(Ordering::Acquire) {
            return Ok(());
        }
        self.drain_cold_recycles(u64::MAX);
        Ok(())
    }

    /// Lazily create and return the persistent params workspace.
    pub fn params_buffer(&self) -> Result<(), String> {
        let mut guard = self.params.lock().map_err(|e| e.to_string())?;
        if guard.is_none() {
            *guard = Some(ParamsBuffer::new(self)?);
        }
        Ok(())
    }

    /// Access the persistent params workspace, creating it on first use.
    pub fn with_params<R>(&self, f: impl FnOnce(&ParamsBuffer) -> R) -> Result<R, String> {
        self.params_buffer()?;
        let guard = self.params.lock().map_err(|e| e.to_string())?;
        let params = guard
            .as_ref()
            .ok_or_else(|| "params buffer missing after init".to_string())?;
        Ok(f(params))
    }

    /// Commit pending residency adds/removes and request residency (batched).
    pub fn flush_residency(&self) {
        // Cleared before the commit, so an add or remove that lands after
        // this point marks the set dirty again rather than being lost.
        if !self.residency_dirty.swap(false, Ordering::AcqRel) {
            return;
        }
        crate::infer_trace::on_residency_flush();
        let m4 = &self.metal4;
        m4.residency.commit();
        m4.residency.requestResidency();
        // try_lock: avoid re-entrancy when called under `active_m4`. A
        // poisoned lock skips on purpose, unlike `recycle_if_idle`: the only
        // way to a poisoned lock with `cb_open` is a panic inside
        // `commit_m4`'s open-batch path, and after it every commit and encode
        // refuses the lock, so nothing ever submits that command buffer
        // (`abort_open_batch` ends it unsubmitted). A residency request for
        // work that will never run is not needed.
        if let Ok(guard) = self.active_m4.try_lock() {
            if guard.as_ref().map(|b| b.cb_open).unwrap_or(false) {
                m4.command_buffer.useResidencySet(&m4.residency);
            }
        }
    }

    /// [`Self::flush_residency`] for `commit_m4`, which holds `active_m4`
    /// with the command buffer still open (so the `try_lock` there would
    /// fail and skip `useResidencySet`).
    ///
    /// Per the Metal 4 contract, an add stays pending until the set is
    /// committed, `useResidencySet` makes the set's contents resident while
    /// the command buffer executes, and a command buffer only executes after
    /// it is committed. Committing the set once here, before the command
    /// buffer, therefore covers every allocation any of its commands binds.
    /// Removals are committed after the GPU wait in `drain_cold_recycles`.
    fn flush_residency_for_open_cb(&self) {
        if !self.residency_dirty.swap(false, Ordering::AcqRel) {
            return;
        }
        crate::infer_trace::on_residency_flush();
        let m4 = &self.metal4;
        m4.residency.commit();
        m4.residency.requestResidency();
        m4.command_buffer.useResidencySet(&m4.residency);
    }

    /// Enable multi-kernel command buffers (training hot path).
    pub fn set_async_encode(&self, on: bool) -> Result<(), String> {
        if !on {
            self.synchronize()?;
        }
        self.async_encode.store(on, Ordering::Release);
        Ok(())
    }

    /// The runtime-wide flag [`Self::set_async_encode`] sets, and nothing
    /// else: a dispatch can still batch because a scope is open
    /// ([`Self::dispatch_batching`] is the effective answer).
    pub fn async_encode_enabled(&self) -> bool {
        self.async_encode.load(Ordering::Acquire)
    }

    /// Queue this runtime's dispatches until the guard's scope ends, then let
    /// the caller wait once ([`Self::synchronize`]), without touching
    /// [`Self::set_async_encode`]'s flag. The way a library call
    /// (`EmbedGemma2Model::encode`) gets the queued path whatever the caller
    /// configured; storing and restoring the flag instead would clobber the
    /// caller's setting if anything else changed it while the call ran.
    ///
    /// While any scope is open every dispatch on this runtime batches, not
    /// only the opener's: the runtime is `!Send` and `!Sync`, so that is
    /// the opener's own thread, and only code the opener runs (or calls back
    /// into) while the guard is alive. Such a dispatch is encoded into the
    /// open command buffer and is *not* waited for. A host mapping
    /// (`try_contents_*`, `try_write_*`) and `synchronize` still commit
    /// and wait for everything queued first, so a readback is correct
    /// inside a scope; each ends that command buffer, not the scope, and the
    /// next dispatch opens another. Scopes nest (a counter, not a flag), the
    /// guard decrements on every exit including an error return or an unwind,
    /// and a poisoned runtime refuses dispatches inside a scope as outside.
    ///
    /// Dropping the guard does not wait: it cannot return an error, and on
    /// an unwind the runtime is already poisoned and its open batch aborted.
    /// The caller waits (and propagates the result) before it drops the guard
    /// or reads anything the queued work writes, and keeps every buffer the
    /// queued work binds alive until then (Metal 4 command buffers do not
    /// retain what they bind). A batch left open by an early return is
    /// committed by the next synchronous dispatch or host access.
    ///
    /// The per-command-buffer dispatch cap (100,000, committed without a
    /// wait) and the const-arena reclaim bound a scope's growth exactly as
    /// they bound `set_async_encode(true)`'s.
    #[must_use = "the scope ends when the guard is dropped"]
    pub fn async_scope(&self) -> AsyncScope<'_> {
        self.async_scopes.fetch_add(1, Ordering::AcqRel);
        AsyncScope { rt: self }
    }

    /// Scopes opened by [`Self::async_scope`] and not yet dropped.
    pub fn async_scope_depth(&self) -> usize {
        self.async_scopes.load(Ordering::Acquire)
    }

    /// Whether a dispatch now is queued rather than committed and waited for:
    /// the `async_encode` flag or an open [`AsyncScope`], unless dispatches
    /// are serialized.
    pub fn dispatch_batching(&self) -> bool {
        !self.serialized.load(Ordering::Acquire) && (self.async_encode_enabled() || self.async_scope_depth() > 0)
    }

    /// Make every dispatch commit and wait, overriding `async_encode` and
    /// any open [`AsyncScope`]: no two dispatches overlap on the GPU. A
    /// reference mode, for checking that a queued run (whose consecutive
    /// dispatches and command buffers rely on the runtime's barriers) gives
    /// the bits of a run where nothing can overlap, and for bisecting a
    /// suspected hazard. Turning it on first waits for queued work.
    pub fn set_serialized_dispatch(&self, on: bool) -> Result<(), String> {
        if on {
            self.synchronize()?;
        }
        self.serialized.store(on, Ordering::Release);
        Ok(())
    }

    pub fn take_dispatch_count(&self) -> usize {
        self.dispatch_count.swap(0, Ordering::AcqRel)
    }

    /// Bytes copied from host mappings into owned `Vec`s since the last call
    /// (telemetry; only the taker clears it). Counts
    /// [`crate::tensor::HostMapping::copy_out`], which the
    /// `GpuBuffer::try_read_*` helpers and the decode sessions' `Vec`-returning
    /// steps use; reads done in place (`Decode::step_with`,
    /// `WhisperModel::decode_step_with`) add nothing.
    pub fn take_host_copy_bytes(&self) -> u64 {
        self.host_copy_bytes.swap(0, Ordering::AcqRel)
    }

    pub(crate) fn note_host_copy(&self, bytes: usize) {
        self.host_copy_bytes.fetch_add(bytes as u64, Ordering::Relaxed);
    }

    /// Register an additional metallib (Gemma kernels, etc.). Pipeline names
    /// must be unique across primary + overlays: a library that defines an
    /// entry point already resolvable is refused (see
    /// [`Self::add_metallib_bytes`]).
    pub fn add_metallib(&self, path: &Path) -> Result<(), String> {
        let path_str = path
            .to_str()
            .ok_or_else(|| format!("non-utf8 metallib path: {path:?}"))?;
        let bytes = read_metallib_bytes(path, path_str, "read overlay metallib", "")?;
        self.add_overlay(&bytes, path_str)
    }

    /// Register an additional metallib from bytes already in memory.
    ///
    /// This is the relocatable form of [`Self::add_metallib`]: an adopter that
    /// embeds its own overlay (`include_bytes!`) passes the slice here and does
    /// not need the build directory to still exist. Pipeline names must be
    /// unique across the primary library and every overlay: `pipeline()`
    /// resolves the primary first and then overlays in registration order, so
    /// a repeated name would be silently unreachable. Such a library is
    /// refused with an error naming the entry points and both libraries, and
    /// nothing is registered.
    pub fn add_metallib_bytes(&self, bytes: &[u8]) -> Result<(), String> {
        self.add_overlay(bytes, "overlay bytes")
    }

    /// `add_metallib_bytes`, with `label` naming the new library in a
    /// duplicate-name error.
    fn add_overlay(&self, bytes: &[u8], label: &str) -> Result<(), String> {
        if bytes.is_empty() {
            return Err("load overlay metallib: metallib is empty".into());
        }
        let data = DispatchData::from_bytes(bytes);
        let library = library_from_data(&self.device, &data, "load overlay metallib")?;
        let mut libs = self.overlay_libraries.lock().map_err(|e| e.to_string())?;
        let new_names = library_function_names(&library);
        let existing = std::iter::once(("the primary metallib".to_string(), &self.library)).chain(
            libs.iter()
                .enumerate()
                .map(|(i, lib)| (format!("overlay #{}", i + 1), lib)),
        );
        for (owner, lib) in existing {
            let have = library_function_names(lib);
            let mut dups: Vec<&String> = new_names.iter().filter(|n| have.contains(*n)).collect();
            if !dups.is_empty() {
                dups.sort();
                let names: Vec<&str> = dups.iter().map(|n| n.as_str()).collect();
                return Err(format!(
                    "overlay metallib {label} defines entry point(s) [{}] already defined by {owner}; \
                     pipeline names must be unique across the primary library and every overlay",
                    names.join(", ")
                ));
            }
        }
        libs.push(library);
        Ok(())
    }

    /// Resolve (and cache) the pipeline state for a kernel name.
    ///
    /// The DecodeIcb binder-nop flag deliberately does *not* short-circuit this.
    /// It suppresses encoding, not name resolution: a typo'd or removed kernel
    /// must fail here on a replay step exactly as it does on a live one, and
    /// callers read `threadExecutionWidth` / `maxTotalThreadsPerThreadgroup`
    /// off the returned handle, which is only meaningful if it is that kernel's
    /// own pipeline. A cache hit costs one uncontended lock and one `&str`
    /// hash, with no allocation in either cache mode — the same lookup live
    /// encode pays per dispatch.
    ///
    /// The pipeline is ICB-capable when [`crate::decode_icb::icb_pipelines_enabled`].
    pub fn pipeline(&self, name: &str) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String> {
        self.pipeline_for_mode(name, crate::decode_icb::icb_pipelines_enabled())
    }

    /// [`Self::pipeline`] in a chosen cache mode: `icb` builds the kernel with
    /// `supportIndirectCommandBuffers`, whatever the process-wide flag says.
    pub(crate) fn pipeline_for_mode(
        &self,
        name: &str,
        icb: bool,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String> {
        record_kernel_use(name);
        // Cache hit without holding the overlay lock.
        if let Some(p) = self.pipelines.lock().map_err(|e| e.to_string())?.get(name, icb) {
            return Ok(p);
        }
        let overlays = self.overlay_libraries.lock().map_err(|e| e.to_string())?;
        let mut cache = self.pipelines.lock().map_err(|e| e.to_string())?;
        cache.get_or_create(&self.device, &self.library, &overlays, name, icb)
    }

    /// Look up or lazily specialize a compute pipeline using Metal `uint`
    /// (`[[function_constant(index)]]`) constants.
    ///
    /// Specialized pipelines are cached by canonical `(name, sorted constants)`
    /// key so only variants actually dispatched are compiled at runtime.
    pub fn pipeline_with_u32_constants(
        &self,
        name: &str,
        constants: &[(usize, u32)],
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String> {
        if constants.is_empty() {
            return self.pipeline(name);
        }
        let key = PipelineCache::fc_cache_key(name, constants);
        record_kernel_use(&key);
        if let Some(p) = self.pipelines.lock().map_err(|e| e.to_string())?.get(&key, false) {
            return Ok(p);
        }
        let overlays = self.overlay_libraries.lock().map_err(|e| e.to_string())?;
        let mut cache = self.pipelines.lock().map_err(|e| e.to_string())?;
        cache.get_or_create_with_u32_constants(&self.device, &self.library, &overlays, name, constants)
    }

    /// The kernel name `pipeline` was built from, for an error message
    /// (`None` for a pipeline this runtime did not build, or a poisoned cache).
    pub(crate) fn pipeline_name(&self, pipeline: &ProtocolObject<dyn MTLComputePipelineState>) -> Option<String> {
        let cache = self.pipelines.lock().ok()?;
        cache.name_of(pipeline).map(str::to_owned)
    }

    /// Snapshot of overlay metallibs (for ICB pipeline construction).
    pub fn overlay_libraries_snapshot(&self) -> Result<Vec<Retained<ProtocolObject<dyn MTLLibrary>>>, String> {
        let overlays = self.overlay_libraries.lock().map_err(|e| e.to_string())?;
        Ok(overlays.clone())
    }

    pub fn alloc_buffer(&self, nbytes: usize) -> Result<crate::tensor::GpuBuffer, String> {
        self.alloc_buffer_kind(nbytes, BufferKind::Cold)
    }

    /// A buffer allocated directly without charging the pool ledger.
    /// Used for internal backend infrastructure (status slab, spare buffer)
    /// that does not count toward user tensor budgets.
    pub fn alloc_internal_buffer(&self, nbytes: usize) -> Result<crate::tensor::GpuBuffer, String> {
        if self.poison.is_set() {
            return Err(self.poison.error());
        }
        let Some(b) = self
            .device
            .newBufferWithLength_options(nbytes, MTLResourceOptions::StorageModeShared)
        else {
            return Err(new_buffer_failed_message(nbytes));
        };
        self.register_residency(&b);
        let weak = self.self_weak.clone();
        let gpu_addr = b.gpuAddress();
        #[allow(clippy::arc_with_non_send_sync)]
        Ok(crate::tensor::GpuBuffer {
            inner: Arc::new(crate::tensor::PooledBuffer {
                buffer: b,
                nbytes,
                kind: BufferKind::External,
                runtime: weak,
                gpu_addr,
                ledger: None,
                fence: std::sync::OnceLock::new(),
            }),
        })
    }

    /// A fresh buffer holding `data`, written on the host without waiting
    /// for the GPU: no command can be using a buffer that has just come
    /// from the pool (fresh, or retired after the GPU finished with it).
    /// [`crate::tensor::GpuBuffer::try_write_u32`] into a buffer that is
    /// already bound waits for every queued command first.
    /// Like a host write, it is refused on a busy or poisoned runtime.
    pub fn alloc_buffer_from_u32(&self, data: &[u32]) -> Result<crate::tensor::GpuBuffer, String> {
        // Exclusive access, as every host write takes it, but no wait.
        let _access = self.acquire_access()?;
        let buf = self.alloc_buffer(std::mem::size_of_val(data).max(4))?;
        // SAFETY: just allocated and not yet bound to any command (the
        // contract of `write_unsubmitted`), and `data` fits it.
        unsafe { buf.write_u32_unsubmitted(data) };
        Ok(buf)
    }

    /// `dst = data` in order with the work queued around it, without waiting
    /// for the GPU: `data` goes into a fresh buffer on the host
    /// ([`Self::alloc_buffer_from_u32`]) and a kernel copies it into `dst`
    /// after every command already encoded. `data` must be `dst`'s whole
    /// `u32` length, as [`crate::tensor::GpuBuffer::try_write_u32`] asks.
    pub fn upload_u32(&self, dst: &crate::tensor::GpuBuffer, data: &[u32]) -> Result<(), String> {
        let n = dst.nbytes() / std::mem::size_of::<u32>();
        if data.len() != n {
            return Err(format!("upload_u32: {} elements for a buffer of {n}", data.len()));
        }
        if n == 0 {
            return Ok(());
        }
        let n32 = u32::try_from(n).map_err(|_| format!("upload_u32: {n} elements exceed u32"))?;
        let staged = self.alloc_buffer_from_u32(data)?;
        let p = self.pipeline("copy_u32")?;
        crate::dispatch::dispatch_1d(self, &p, n, |bnd| {
            crate::dispatch::set_gpu_buf(bnd, &staged, 0);
            crate::dispatch::set_gpu_buf(bnd, dst, 1);
            crate::dispatch::set_u32(bnd, n32, 2);
        })
    }

    pub fn alloc_buffer_hot(&self, nbytes: usize) -> Result<crate::tensor::GpuBuffer, String> {
        self.alloc_buffer_kind(nbytes, BufferKind::Hot)
    }

    pub fn alloc_buffer_kind(&self, nbytes: usize, kind: BufferKind) -> Result<crate::tensor::GpuBuffer, String> {
        if self.poison.is_set() {
            return Err(self.poison.error());
        }
        if kind == BufferKind::Cold {
            crate::infer_trace::on_cold_alloc();
        }
        // Before the pool lock: the drain recycles into the pool.
        self.recycle_if_idle()?;
        let mut pool = self.pool.lock().map_err(|e| e.to_string())?;
        let (buffer, from_pool) = BufferPool::alloc(&mut pool, &self.device, nbytes, kind)?;
        let ledger = pool.ledger.clone();
        #[cfg(test)]
        self.requested_alloc
            .fetch_add(Self::allocated_bytes_for(nbytes, kind), Ordering::AcqRel);
        if !from_pool {
            // The device's figure only rises at a fresh buffer, so sampling
            // here sees every high-water mark.
            self.peak_allocated
                .fetch_max(self.current_allocated_bytes(), Ordering::AcqRel);
        }
        // Always (re)register — freelist buffers were removed on recycle.
        self.register_residency(&buffer);
        let weak = self.self_weak.clone();
        let gpu_addr = buffer.gpuAddress();
        // Same reason as the runtime Arc above: the pooled buffer holds a
        // `Retained<ProtocolObject<dyn MTLBuffer>>`, and `GpuBuffer` is cloned
        // into every `Tensor` view that borrows it.
        #[allow(clippy::arc_with_non_send_sync)]
        Ok(crate::tensor::GpuBuffer {
            inner: Arc::new(crate::tensor::PooledBuffer {
                buffer,
                nbytes,
                kind,
                runtime: weak,
                gpu_addr,
                ledger,
                fence: std::sync::OnceLock::new(),
            }),
        })
    }

    pub fn recycle_buffer(&self, buf: crate::tensor::GpuBuffer) {
        // Last Arc Drop schedules cold recycle after CB complete.
        drop(buf);
    }

    /// Ensure a bump slab of at least `capacity` bytes (power-of-two bucketed).
    pub fn ensure_bump(self: &Arc<Self>, capacity: usize) -> Result<(), String> {
        let cap = capacity
            .checked_next_power_of_two()
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| "bump capacity overflow".to_string())?
            .max(256);
        let mut bump = self.bump.lock().map_err(|e| e.to_string())?;
        if let Some(b) = bump.as_ref() {
            if b.capacity >= cap {
                return Ok(());
            }
        }
        // Allocate first: failure preserves the old arena. Replacing its owner
        // releases the old slab only after every outstanding view has dropped.
        let buffer = self.alloc_buffer_kind(cap, BufferKind::Bump)?;
        *bump = Some(BumpState {
            buffer,
            cursor: 0,
            capacity: cap,
        });
        Ok(())
    }

    /// Sub-allocate a zeroed f32 tensor from the bump slab (view with byte_offset).
    pub fn bump_alloc_f32(self: &Arc<Self>, shape: &[usize]) -> Result<crate::tensor::Tensor, String> {
        let _access = self.acquire_access()?;
        let nbytes = crate::tensor::checked_nbytes(shape, crate::tensor::DType::F32)?;
        let mut bump = self.bump.lock().map_err(|e| e.to_string())?;
        let state = bump
            .as_mut()
            .ok_or_else(|| "bump arena not initialized; call ensure_bump first".to_string())?;
        // Align to 16 bytes for TensorOps.
        let align = 16;
        let cursor = (state.cursor + align - 1) & !(align - 1);
        if cursor.checked_add(nbytes).is_none_or(|end| end > state.capacity) {
            return Err(format!(
                "bump arena exhausted: need {} more bytes (cursor={cursor}, cap={})",
                nbytes, state.capacity
            ));
        }
        let off = cursor;
        state.cursor = cursor + nbytes;
        // Zero the logical window on the host (unified memory).
        // SAFETY: `off + nbytes` was bounds-checked against the arena capacity
        // before the cursor advanced, so the window lies inside `state.buffer`.
        // The arena lock is held, and the window is past the previous cursor —
        // bytes no submitted command has been pointed at.
        unsafe { state.buffer.zero_range_unsubmitted(off, nbytes) };
        Ok(crate::tensor::Tensor {
            buffer: state.buffer.clone(),
            shape: shape.to_vec(),
            dtype: crate::tensor::DType::F32,
            byte_offset: off,
            runtime: Arc::clone(self),
        })
    }

    /// Synchronize and reset the bump cursor. Retained views keep their old slab;
    /// a fresh slab is allocated when resetting would otherwise alias them.
    pub fn bump_reset(&self) -> Result<(), String> {
        let _access = self.host_access()?;
        let mut bump = self.bump.lock().map_err(|_| "bump state poisoned".to_string())?;
        if let Some(b) = bump.as_mut() {
            // Keep the old arena alive until its last outstanding view drops.
            if Arc::strong_count(&b.buffer.inner) == 1 {
                b.cursor = 0;
            } else {
                let buffer = self.alloc_buffer_kind(b.capacity, BufferKind::Bump)?;
                b.buffer = buffer;
                b.cursor = 0;
            }
        }
        Ok(())
    }

    pub fn bump_enabled(&self) -> bool {
        self.bump.lock().ok().map(|b| b.is_some()).unwrap_or(false)
    }

    /// Prefer bump slab when initialized; otherwise pool-alloc a fresh tensor.
    ///
    /// Only an exhausted bump arena falls through to the pool. A busy runtime
    /// (a live host mapping, or a call from inside a binder closure) and a
    /// poisoned one are errors the caller has to see; silently serving them
    /// from the pool used to hand out tensors from a runtime that could no
    /// longer run anything.
    pub fn alloc_temp_f32(self: &Arc<Self>, shape: &[usize]) -> Result<crate::tensor::Tensor, String> {
        if self.bump_enabled() {
            match self.bump_alloc_f32(shape) {
                Ok(t) => return Ok(t),
                Err(e) if e.starts_with("bump arena exhausted:") => {}
                Err(e) => return Err(e),
            }
        }
        self.alloc_tensor_f32(shape)
    }

    pub fn alloc_tensor_f32(self: &Arc<Self>, shape: &[usize]) -> Result<crate::tensor::Tensor, String> {
        self.alloc_tensor_kind(shape, crate::tensor::DType::F32, BufferKind::Cold, true)
    }

    /// Persistent weights / grads / optim / EMA — stay in residency (no cold recycle).
    pub fn alloc_tensor_f32_hot(self: &Arc<Self>, shape: &[usize]) -> Result<crate::tensor::Tensor, String> {
        self.alloc_tensor_kind(shape, crate::tensor::DType::F32, BufferKind::Hot, true)
    }

    /// Allocate an IEEE binary16 tensor.
    ///
    /// Two bytes per element like bf16, but not interchangeable with it: the
    /// bit layouts differ, so a buffer written as one and read as the other is
    /// silently wrong rather than merely imprecise.
    pub fn alloc_tensor_f16(self: &Arc<Self>, shape: &[usize]) -> Result<crate::tensor::Tensor, String> {
        self.alloc_tensor_kind(shape, crate::tensor::DType::F16, BufferKind::Cold, true)
    }

    pub fn alloc_tensor_f16_hot(self: &Arc<Self>, shape: &[usize]) -> Result<crate::tensor::Tensor, String> {
        self.alloc_tensor_kind(shape, crate::tensor::DType::F16, BufferKind::Hot, true)
    }

    pub fn alloc_tensor_bf16(self: &Arc<Self>, shape: &[usize]) -> Result<crate::tensor::Tensor, String> {
        self.alloc_tensor_kind(shape, crate::tensor::DType::BF16, BufferKind::Cold, true)
    }

    pub fn alloc_tensor_bf16_hot(self: &Arc<Self>, shape: &[usize]) -> Result<crate::tensor::Tensor, String> {
        self.alloc_tensor_kind(shape, crate::tensor::DType::BF16, BufferKind::Hot, true)
    }

    /// A tensor whose every element a kernel writes before anything reads
    /// it: not zeroed on the host, so it holds whatever its pooled buffer
    /// last held (NaN under [`Self::set_poison_unzeroed`]). The zeroing
    /// allocators cost a CPU pass over the bytes per allocation, with the
    /// GPU idle meanwhile; a training step's outputs and temporaries are
    /// tens of GB of them.
    pub fn alloc_tensor_unzeroed(
        self: &Arc<Self>,
        shape: &[usize],
        dtype: crate::tensor::DType,
    ) -> Result<crate::tensor::Tensor, String> {
        self.alloc_tensor_kind(shape, dtype, BufferKind::Cold, false)
    }

    /// Fill every later [`Self::alloc_tensor_unzeroed`] allocation with NaN
    /// bits (`0xFF` bytes: NaN in f32, bf16 and f16) instead of leaving it
    /// as the pool returned it. A test aid: an unzeroed allocation that is
    /// read before it is written then shows up as NaN in what reads it,
    /// rather than passing on a pool that happened to hand back zeros.
    pub fn set_poison_unzeroed(&self, on: bool) {
        self.poison_unzeroed.store(on, Ordering::Release);
    }

    fn alloc_tensor_kind(
        self: &Arc<Self>,
        shape: &[usize],
        dtype: crate::tensor::DType,
        kind: BufferKind,
        zeroed: bool,
    ) -> Result<crate::tensor::Tensor, String> {
        let nbytes = crate::tensor::checked_nbytes(shape, dtype)?;
        let buf = self.alloc_buffer_kind(nbytes, kind)?;
        if zeroed {
            crate::infer_trace::on_host_zero(buf.nbytes());
            // SAFETY: `buf` was just allocated (fresh, or retired by the pool
            // after the GPU finished with it) and no view of it exists yet.
            unsafe { buf.zero_unsubmitted() };
        } else if self.poison_unzeroed.load(Ordering::Acquire) {
            // SAFETY: as above.
            unsafe { buf.fill_unsubmitted(0xFF) };
        }
        Ok(crate::tensor::Tensor {
            buffer: buf,
            shape: shape.to_vec(),
            dtype,
            byte_offset: 0,
            runtime: Arc::clone(self),
        })
    }

    /// Encode a compute pass via [`crate::dispatch::Binder`] (Metal 4).
    ///
    /// One compute encoder is kept open across calls within a command buffer,
    /// so dispatches pack rather than each paying encoder setup; the
    /// per-dispatch barrier is still emitted. Call sites use one `with_binder`
    /// per op regardless, because `dispatch_count` is the telemetry every
    /// benchmark and the adversarial suite read.
    pub fn with_binder<F>(&self, f: F) -> Result<(), String>
    where
        F: FnOnce(&mut crate::dispatch::Binder<'_>) -> Result<(), String>,
    {
        self.with_binder_barriers(None, f)
    }

    /// Like [`Self::with_binder`], with the binder's auto-barrier mode forced
    /// for this scope only. `None` latches the process-global flag once at
    /// binder construction; `Some(true)` skips per-dispatch auto barriers (the
    /// caller packs explicit RAW barriers — DecodeIcb tape encode). Scope-local
    /// on purpose: flipping the global instead would drop the trailing barrier
    /// of any op another thread encodes concurrently.
    pub fn with_binder_barriers<F>(&self, skip_auto: Option<bool>, f: F) -> Result<(), String>
    where
        F: FnOnce(&mut crate::dispatch::Binder<'_>) -> Result<(), String>,
    {
        // DecodeIcb replay prep: skip Metal encode; caller still runs push_u32 /
        // KV host bookkeeping outside the binder closure.
        //
        // Nothing is encoded, so a busy runtime (a live host mapping, another
        // encoder) is not contended and is not reported. A poisoned runtime is:
        // a replay prep step must fail the way a live one does, not look like
        // it succeeded. Callers that count work done must read
        // `DecodeIcb::last_execute_was_nop` / `binder_encode_nop`.
        if crate::decode_icb::binder_encode_nop() {
            return self.ensure_not_poisoned();
        }
        let _access = self.acquire_access()?;
        // No residency flush here: `commit_m4` commits every add made since the
        // command buffer began, just before committing it (see
        // `flush_residency_for_open_cb`). Flushing per dispatch committed the
        // set once per allocation-then-dispatch, hundreds of times a step.
        if self.dispatch_batching() {
            if let Err(error) = self.encode_into_batch_m4(skip_auto, false, f) {
                self.poison_on_failure(error.as_str());
                return Err(error);
            }
            self.dispatch_count.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let result = self.with_binder_sync(skip_auto, f);
        if let Err(error) = &result {
            self.poison_on_failure(error.as_str());
        }
        result
    }

    /// The poison error if this runtime is poisoned, else `Ok`.
    pub(crate) fn ensure_not_poisoned(&self) -> Result<(), String> {
        if self.poison.is_set() {
            return Err(self.poison.error());
        }
        Ok(())
    }

    /// The lifetime-event value whose completion proves everything recorded so
    /// far has finished: `event_value + 1` while a command buffer is open (the
    /// next commit carries it, or a later value when runtimes share a
    /// [`Shared`]: this runtime's event cannot pass `event_value` before that
    /// commit, so waiting for `event_value + 1` still waits for it), else
    /// `event_value` (the last commit already did). Read-only.
    ///
    /// Both reads happen under the `active_m4` lock. `commit_m4` clears
    /// `cb_open` and bumps `event_value` while holding that same lock, so the
    /// pair is never observed half-updated by a concurrent commit. Reading
    /// the open flag and [`Self::last_signaled_value`] separately would be.
    pub(crate) fn pending_commit_value(&self) -> u64 {
        let guard = self.active_m4.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let signaled = self.metal4.event_value.load(Ordering::Acquire);
        if guard.as_ref().is_some_and(|b| b.cb_open) {
            signaled + 1
        } else {
            signaled
        }
    }

    /// Pretend a commit was submitted: draw its value from the commit clock
    /// and publish it as `event_value`, without signaling anything. Tests that
    /// stage an unfinished commit go through this, not a bare `fetch_add` on
    /// `event_value`: a real commit afterwards draws from the same clock, so
    /// it must stay ahead of every value staged here.
    #[cfg(test)]
    fn stage_submitted_commit_for_test(&self) -> u64 {
        let value = self.shared.issue();
        self.metal4.event_value.store(value, Ordering::Release);
        value
    }

    fn ensure_m4_cb_open(&self, batch: &mut Option<ActiveMetal4Batch>) -> Result<(), String> {
        // Do not call flush_residency here — caller may already hold `active_m4`.
        let m4 = &self.metal4;
        let need_begin = match batch.as_ref() {
            Some(b) => !b.cb_open,
            None => true,
        };
        if need_begin {
            let mut caught_up = None;
            let alloc_idx = {
                let mut slots = m4.allocators.lock().map_err(|e| e.to_string())?;
                // Prefer a free allocator so mid-commit never blocks host encode
                // while the peer CB is still executing.
                let free = slots.iter().position(|s| s.in_flight == 0).unwrap_or(usize::MAX);
                let i = if free != usize::MAX {
                    free
                } else {
                    // Both in flight — wait for the earlier signal (smaller event).
                    let (i0, v0) = (0usize, slots[0].in_flight);
                    let (i1, v1) = (1usize, slots[1].in_flight);
                    let (i, v) = if v0 <= v1 { (i0, v0) } else { (i1, v1) };
                    let t0 = std::time::Instant::now();
                    self.wait_lifetime_event(v)?;
                    crate::infer_trace::record_sync_wait(t0);
                    caught_up = Some(v);
                    // Reset every slot that has completed (event ≥ in_flight).
                    for s in slots.iter_mut() {
                        if s.in_flight != 0 && s.in_flight <= v {
                            s.allocator.reset();
                            s.in_flight = 0;
                        }
                    }
                    i
                };
                i
            };
            // After the slot lock: the drain takes the pool and residency.
            if let Some(v) = caught_up {
                self.drain_cold_recycles(v);
            }
            let alloc = {
                let slots = m4.allocators.lock().map_err(|e| e.to_string())?;
                slots[alloc_idx].allocator.clone()
            };
            m4.command_buffer.beginCommandBufferWithAllocator(&alloc);
            m4.command_buffer.useResidencySet(&m4.residency);
            let mut stamped = false;
            if let Some(heap) = m4.counter_heap.as_ref() {
                unsafe {
                    m4.command_buffer.writeTimestampIntoHeap_atIndex(heap, 0);
                }
                stamped = true;
            }
            self.arm_dispatch_stamps();
            *batch = Some(ActiveMetal4Batch {
                dispatches: 0,
                cb_open: true,
                stamped_t0: stamped,
                encoder: None,
                alloc_idx,
                hazard_pending: false,
            });
        }
        Ok(())
    }

    /// Encode one binder scope into the open command buffer. `commit_follows`
    /// is true when the caller commits with a wait right after, so a mid-commit
    /// here would only split the buffer -- and leave the waiting commit no
    /// open buffer to stamp its end timestamp on.
    fn encode_into_batch_m4<F>(&self, skip_auto: Option<bool>, commit_follows: bool, f: F) -> Result<(), String>
    where
        F: FnOnce(&mut crate::dispatch::Binder<'_>) -> Result<(), String>,
    {
        autoreleasepool(|_| self.encode_into_batch_m4_inner(skip_auto, commit_follows, f))
    }

    fn encode_into_batch_m4_inner<F>(&self, skip_auto: Option<bool>, commit_follows: bool, f: F) -> Result<(), String>
    where
        F: FnOnce(&mut crate::dispatch::Binder<'_>) -> Result<(), String>,
    {
        let m4 = &self.metal4;
        self.reclaim_const_arena_if_low()?;
        // Clone Retained encoder so we do not hold `active_m4` across `f`
        // (nested with_binder / flush would otherwise deadlock the Mutex).
        let (enc, pending_edge) = {
            let mut guard = self.lock_active_m4()?;
            self.ensure_m4_cb_open(&mut guard)?;
            let batch = guard.as_mut().ok_or_else(|| "M4 batch missing".to_string())?;
            if batch.encoder.is_none() {
                let e = m4
                    .command_buffer
                    .computeCommandEncoder()
                    .ok_or_else(|| "MTL4 computeCommandEncoder failed".to_string())?;
                e.barrierAfterQueueStages_beforeStages_visibilityOptions(
                    MTLStages::Dispatch,
                    MTLStages::Dispatch,
                    MTL4VisibilityOptions::Device,
                );
                self.stamp_origin(&e);
                batch.encoder = Some(e);
            }
            // A capture also carries the state across a command-buffer boundary
            // (sync encode, mid-commit), which the batch does not.
            let pending_edge =
                std::mem::take(&mut batch.hazard_pending) | crate::decode_icb::capture_take_carried_hazard();
            let enc = batch
                .encoder
                .as_ref()
                .ok_or_else(|| "M4 encoder missing".to_string())?
                .clone();
            (enc, pending_edge)
        };
        let hazard_pending = {
            let mut cursor = m4.const_cursor.lock().map_err(|e| e.to_string())?;
            let mut binder = crate::dispatch::Binder::new(
                enc.as_ref(),
                &m4.argument_table.table,
                m4.const_arena,
                &mut cursor,
                skip_auto.unwrap_or_else(crate::ab_flags::hazard_barriers),
                // A previous scope on this encoder ended with an unbarriered
                // dispatch (hazard mode). The binder orders it before this
                // scope's first dispatch — lazily, so a scope whose first act
                // is its own explicit barrier does not pay for two. Going
                // through the binder also lands the barrier in a decode
                // capture as the previous command's `barrier_after`.
                pending_edge,
                m4.argument_table.max_buffers as usize,
                self,
            );
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                f(&mut binder).and_then(|_| binder.finish())
            })) {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    self.poison.set(e.as_str());
                    self.abort_open_batch();
                    return Err(e);
                }
                Err(panic) => {
                    self.poison.set("a with_binder closure panicked");
                    self.abort_open_batch();
                    std::panic::resume_unwind(panic);
                }
            }
            let pending = binder.hazard_pending();
            crate::decode_icb::capture_carry_hazard(pending);
            pending
        };
        let hit_mid = {
            let mut guard = self.lock_active_m4()?;
            let batch = guard.as_mut().ok_or_else(|| "M4 batch missing".to_string())?;
            batch.hazard_pending = hazard_pending;
            batch.dispatches += 1;
            let thresh = mid_commit_threshold();
            // thresh==0 → mid-commit off (single CB / token). Hard cap avoids
            // unbounded CB growth if a client encodes without synchronize.
            !commit_follows
                && ((thresh > 0 && batch.dispatches >= thresh) || batch.dispatches >= METAL4_MAX_DISPATCHES_PER_CB)
        };
        if hit_mid {
            self.commit_m4(/*wait*/ false)?;
        }
        Ok(())
    }

    /// Rewind the const arena before a scope that might not fit in it.
    ///
    /// A non-waiting commit keeps the arena cursor, because the GPU may still
    /// read the slots behind it, so a run that encodes without `synchronize`
    /// would otherwise fill the arena and fail a bind -- poisoning the runtime.
    /// Instead, with less than [`METAL4_CONST_ARENA_RESERVE`] left, commit the
    /// open command buffer and wait for every one in flight; the waiting
    /// commit then rewinds the cursor. One host wait per ~12 MiB of constants.
    fn reclaim_const_arena_if_low(&self) -> Result<(), String> {
        let used = *self.metal4.const_cursor.lock().map_err(|e| e.to_string())?;
        if used.saturating_add(METAL4_CONST_ARENA_RESERVE) <= self.metal4.const_staging.length() {
            return Ok(());
        }
        // Without its own wait, so the open command buffer does not stamp the
        // end timestamp a caller's `synchronize` reads; the waiting commit
        // then takes the closed-batch path: wait all, rewind, drain recycles.
        self.commit_m4(false)?;
        self.commit_m4(true)
    }

    fn with_binder_sync<F>(&self, skip_auto: Option<bool>, f: F) -> Result<(), String>
    where
        F: FnOnce(&mut crate::dispatch::Binder<'_>) -> Result<(), String>,
    {
        // Encode into the async-style batch then wait (keeps timestamps + residency).
        // One autorelease pool per CB commit drains transient ObjC objects from
        // argument-table / encoder traffic that would otherwise accumulate.
        autoreleasepool(|_| {
            let result = (|| {
                self.encode_into_batch_m4(skip_auto, true, f)?;
                self.commit_m4(true)
            })();
            self.dispatch_count.fetch_add(1, Ordering::Relaxed);
            result
        })
    }

    /// End encoding and commit without waiting (multi-step / low-sync path).
    pub fn commit(&self, wait: bool) -> Result<(), String> {
        let _access = self.acquire_access()?;
        let result = self.commit_m4(wait);
        if let Err(error) = &result {
            self.poison_on_failure(error.as_str());
        }
        result
    }

    fn commit_m4(&self, wait: bool) -> Result<(), String> {
        let mut guard = self.lock_active_m4()?;
        let Some(batch) = guard.as_mut() else {
            if wait {
                self.checked_lifetime_value()?;
                self.drain_cold_recycles(u64::MAX);
                // A waiting commit clears the batch after it requeues a feedback
                // watch whose callback has not landed. The next synchronize has
                // no batch, and this is the only path that still sees that watch.
                self.observe_finished_feedback()?;
            }
            return Ok(());
        };
        if !batch.cb_open {
            if wait {
                // Still wait for any in-flight mid-commits.
                self.wait_all_allocators()?;
                self.observe_finished_feedback()?;
                // Reset the const arena, exactly as the cb_open path below does
                // after its own GPU catch-up.
                //
                // This branch used to skip it, and the omission was terminal
                // rather than merely wasteful: with `TESSL_MID_COMMIT` set,
                // `commit_m4(false)` deliberately preserves `const_cursor` and
                // leaves the batch present with `cb_open == false`, so every
                // subsequent `synchronize()` landed here and the cursor only
                // ever grew. Measured: +16 bytes per dispatch, reaching the
                // 16 MiB arena at ~1.05M dispatches, after which `with_binder`
                // fails with "constant arena exhausted" and the runtime is
                // poisoned for the rest of the process.
                //
                // The wait above dominates every in-flight allocator event, so
                // no GPU work can still be reading the arena here.
                if let Ok(mut c) = self.metal4.const_cursor.lock() {
                    *c = 0;
                }
                *guard = None;
                self.checked_lifetime_value()?;
                self.drain_cold_recycles(u64::MAX);
            }
            return Ok(());
        }
        let m4 = &self.metal4;
        crate::infer_trace::on_commit();
        // Every allocation registered while this command buffer was recording
        // is committed into the set before the command buffer is: membership
        // is read at execution, which cannot start before the commit below.
        self.flush_residency_for_open_cb();

        // Every fallible Rust step runs here, while the command buffer
        // is still open and unsubmitted: a failure leaves `cb_open == true`,
        // which is then true, and `abort_open_batch` ends the buffer once. From
        // `end_command_buffer` to the `cb_open` clear below there is no `?` and
        // no Rust panic site (only the end and submit sends), so the flag never
        // claims "unsubmitted" for a buffer that is ended or on the queue.
        let prepared = self.prepare_commit()?;
        // The clock only rises, and only this runtime stores `event_value`
        // (from the clock), so the value drawn below stays above it.
        debug_assert!(
            self.shared.issued() >= m4.event_value.load(Ordering::Acquire),
            "the commit clock fell behind this runtime's event value"
        );

        // Close packed compute encoder before ending the CB.
        if let Some(enc) = batch.encoder.take() {
            enc.endEncoding();
        }

        let write_t1 = wait && batch.stamped_t0;
        if write_t1 {
            if let Some(heap) = m4.counter_heap.as_ref() {
                unsafe {
                    m4.command_buffer.writeTimestampIntoHeap_atIndex(heap, 1);
                }
            }
        }
        self.end_command_buffer();
        let watch = self.submit_prepared(prepared);

        // Drawn from the commit clock of the `Shared` this runtime was made
        // under. A runtime with a `Shared` of its own draws 1, 2, 3, ... as it
        // always did; runtimes sharing one see gaps where the others committed.
        // Either way this runtime's own values only increase, and the store
        // lands before the queue signals, as the `fetch_add` it replaces did.
        let next = self.shared.issue();
        m4.event_value.store(next, Ordering::Release);
        // Only now is the flag cleared: `cb_open == false` must imply that
        // `event_value` covers every command buffer submitted, because
        // `recycle_if_idle` reads the flag under a recovered (possibly
        // poisoned) lock and then frees against the event value. Nothing
        // between the end and this clear has a Rust failure point (the
        // source-order pin lists the statements), so the flag stays set only
        // for a buffer that is still open.
        batch.cb_open = false;
        m4.queue
            .signalEvent_value(ProtocolObject::<dyn MTLEvent>::from_ref(&*m4.lifetime_event), next);
        // Queue order puts this after the lifetime signal, so the handoff
        // event reaches `next` only once tessl's own work up to `next` is done.
        m4.queue
            .signalEvent_value(ProtocolObject::<dyn MTLEvent>::from_ref(&*m4.handoff_event), next);
        // Mark this allocator in-flight; the next begin picks a free slot.
        // The buffer is already on the queue, so the record is made through a
        // recovered guard even when the lock is poisoned (a poisoned lock is
        // never a reason to skip it), and the poison is still returned below
        // once the record exists. Drop also covers this submit through
        // `event_value`, so the slots are not its only record.
        let (mut slots, poisoned) = match m4.allocators.lock() {
            Ok(slots) => (slots, None),
            Err(poison) => {
                let error = poison.to_string();
                (poison.into_inner(), Some(error))
            }
        };
        slots[batch.alloc_idx].in_flight = next;
        slots[batch.alloc_idx].feedback = Some(watch);
        drop(slots);
        if let Some(error) = poisoned {
            return Err(error);
        }

        if wait {
            let t0 = std::time::Instant::now();
            self.wait_lifetime_event(next)?;
            crate::infer_trace::record_sync_wait(t0);
            self.reset_all_allocators()?;
            self.resolve_dispatch_stamps();
            if write_t1 {
                if let Some(heap) = m4.counter_heap.as_ref() {
                    if let Ok(stamps) = resolve_two_timestamps(heap) {
                        if let Ok(mut g) = self.last_m4_stamps.lock() {
                            *g = Some(stamps);
                        }
                    }
                }
            }
            // Reset const arena only after GPU catch-up.
            if let Ok(mut c) = m4.const_cursor.lock() {
                *c = 0;
            }
            *guard = None;
            drop(guard);
            // Safe to removeAllocation + freelist now that CB completed.
            self.drain_cold_recycles(u64::MAX);
            self.observe_finished_feedback()?;
        } else {
            // Keep const_cursor; do not reuse offsets until a waiting commit.
            // Next encode opens on the other allocator.
            // Without waiting, release what earlier command buffers finished.
            let reached = self.checked_lifetime_value()?;
            self.drain_cold_recycles(reached);
        }
        Ok(())
    }

    /// Build everything a commit needs that can fail or panic: the feedback
    /// state and block, the commit options, and the command buffer pointer.
    ///
    /// Runs before `end_command_buffer`. A failure here (an `Err`, or a panic
    /// from `MTL4CommitOptions::new` when Objective-C returns nil) leaves the
    /// command buffer open and unsubmitted, which is what `cb_open == true`
    /// says. [`Self::submit_prepared`] has no Rust failure point of its own:
    /// only the Objective-C submit send remains.
    ///
    /// `MTL4CommandBuffer` (Apple header and objc2-metal 0.3.2) has begin, end,
    /// and encoders, and no `status` or `error`. A GPU fault is reported later
    /// on `MTL4CommitFeedback::error`, which this registers through
    /// `MTL4CommandQueue::commit:count:options:`.
    fn prepare_commit(&self) -> Result<PreparedCommit, String> {
        let state = Arc::new(FeedbackState::new());
        let state_cb = Arc::clone(&state);
        let poison = Arc::clone(&self.poison);
        let reports = Arc::clone(&self.commit_feedback_reports);
        let block = RcBlock::new(move |feedback: NonNull<ProtocolObject<dyn MTL4CommitFeedback>>| {
            reports.fetch_add(1, Ordering::Release);
            // SAFETY: Metal invokes the block with a live feedback object and
            // does not use it after the block returns.
            let message = unsafe { feedback.as_ref() }
                .error()
                .map(|err| err.localizedDescription().to_string());
            if let Some(message) = message {
                poison.set(format!("Metal 4 command buffer fault: {message}"));
                state_cb.fail(message);
            } else {
                state_cb.succeed();
            }
        });
        let options = MTL4CommitOptions::new();
        // `into_raw` keeps the +1 this RcBlock owns. `addFeedbackHandler`
        // copies the block into the options object (Apple: the options instance
        // references the handler). `from_raw` takes the original +1 back so the
        // block stays alive until the watch is dropped after the callback.
        let raw = RcBlock::into_raw(block);
        unsafe {
            options.addFeedbackHandler(raw);
        }
        let block = unsafe { RcBlock::from_raw(raw) }.ok_or_else(|| "commit feedback block was null".to_string())?;
        #[cfg(test)]
        self.inject_commit_fault()?;
        // `Retained` is non-null, so this needs no null check. The pointer is
        // only read by the submit, while this runtime keeps the buffer in
        // `metal4`.
        let command_buffer = NonNull::from(&*self.metal4.command_buffer);
        Ok(PreparedCommit {
            state,
            options,
            block,
            command_buffer,
        })
    }

    /// Submit the prepared command buffer with its feedback options. It has no
    /// Rust failure point (no `?`, no unwrap, no indexing): [`Self::commit_m4`]
    /// relies on that between the end of the buffer and the `cb_open` clear. The
    /// Objective-C submit send itself remains, and an exception from it is not
    /// recoverable.
    fn submit_prepared(&self, prepared: PreparedCommit) -> FeedbackWatch {
        let PreparedCommit {
            state,
            options,
            block,
            mut command_buffer,
        } = prepared;
        // SAFETY: `command_buffer` points at the command buffer this runtime
        // keeps in `metal4` for the duration of the send. The queue does not
        // retain the pointer past the call.
        unsafe {
            self.metal4
                .queue
                .commit_count_options(NonNull::new_unchecked(&mut command_buffer as *mut _), 1, &options);
        }
        FeedbackWatch {
            state,
            _options: options,
            block: Some(block),
        }
    }

    /// After a GPU wait, fold commit-feedback errors into the poison latch.
    ///
    /// Silence is not a fault: the feedback block is documented as "when
    /// available", and a missing callback must not poison a runtime whose
    /// shared event already landed. An error that does arrive poisons it, so a
    /// later `Ok` cannot hide the fault.
    fn observe_finished_feedback(&self) -> Result<(), String> {
        let watches = {
            let mut slots = self.metal4.allocators.lock().map_err(|e| e.to_string())?;
            let mut out = Vec::new();
            for slot in slots.iter_mut() {
                if let Some(watch) = slot.feedback.take() {
                    out.push(watch);
                }
            }
            out
        };
        let mut pending = Vec::new();
        let mut fault = None;
        for watch in watches {
            if !watch.state.wait_done(FEEDBACK_WAIT) {
                pending.push(watch);
                continue;
            }
            if let Some(message) = watch.state.message() {
                self.poison.set(format!("Metal 4 command buffer fault: {message}"));
                fault = Some(message);
            }
        }
        if !pending.is_empty() {
            if let Ok(mut slots) = self.metal4.allocators.lock() {
                for watch in pending {
                    if let Some(slot) = slots.iter_mut().find(|slot| slot.feedback.is_none()) {
                        slot.feedback = Some(watch);
                    }
                }
            }
        }
        if let Some(message) = fault {
            return Err(format!("Metal 4 command buffer fault: {message}"));
        }
        if self.poison.is_set() {
            return Err(self.poison.error());
        }
        Ok(())
    }

    fn wait_all_allocators(&self) -> Result<(), String> {
        let m4 = &self.metal4;
        let slots = m4.allocators.lock().map_err(|e| e.to_string())?;
        let mut max_v = 0u64;
        for s in slots.iter() {
            max_v = max_v.max(s.in_flight);
        }
        drop(slots);
        if max_v == 0 {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        self.wait_lifetime_event(max_v)?;
        crate::infer_trace::record_sync_wait(t0);
        self.reset_all_allocators()
    }

    fn reset_all_allocators(&self) -> Result<(), String> {
        let m4 = &self.metal4;
        let mut slots = m4.allocators.lock().map_err(|e| e.to_string())?;
        for s in slots.iter_mut() {
            if s.in_flight != 0 {
                s.allocator.reset();
                s.in_flight = 0;
            }
        }
        Ok(())
    }

    /// Commit + wait. Required before host readbacks. SharedEvent covers the
    /// training compute CB on the Metal 4 path (not a stamp-only CB).
    ///
    /// Errors on a poisoned runtime. A runtime whose batch lock a panic poisoned
    /// is not recoverable: drop it (see [`GpuRuntime`]).
    pub fn synchronize(&self) -> Result<(), String> {
        self.commit(true)
    }

    /// True when a timestamp `MTL4CounterHeap` was created with the M4 package.
    pub fn metal4_counter_heap_available(&self) -> bool {
        self.metal4.counter_heap.is_some()
    }

    /// Lock the batch, or refuse with the mid-batch-poison contract text
    /// ([`ACTIVE_M4_POISONED`]). The one site that maps a poisoned `active_m4`
    /// to an error; paths that must run through poison (drop, abort, recycle)
    /// take the guard with `PoisonError::into_inner` instead.
    fn lock_active_m4(&self) -> Result<MutexGuard<'_, Option<ActiveMetal4Batch>>, String> {
        self.active_m4.lock().map_err(|_| ACTIVE_M4_POISONED.to_string())
    }

    /// Every end of the command buffer goes through here, so a test can count
    /// them: ending one twice is the defect a failed commit used to cause.
    fn end_command_buffer(&self) {
        #[cfg(test)]
        END_CALLS.with(|c| c.set(c.get() + 1));
        self.metal4.command_buffer.endCommandBuffer();
    }

    /// Test-only: fail or panic where the armed fault says, once.
    #[cfg(test)]
    fn inject_commit_fault(&self) -> Result<(), String> {
        match COMMIT_FAULT.with(Cell::take) {
            None => Ok(()),
            Some(CommitFault::Err) => Err("injected commit fault".to_string()),
            Some(CommitFault::Panic) => panic!("injected panic: commit fault"),
        }
    }

    /// End an open, uncommitted batch without submitting it.
    ///
    /// A closure that fails or panics after it has already encoded commands
    /// leaves the encoder and command buffer open. The runtime is poisoned, so
    /// nothing will ever commit them, and releasing a Metal 4 encoder or
    /// command buffer mid-recording is not a defined operation. Ending both
    /// here closes the allocator lifecycle cleanly. Also run at final drop for
    /// a batch the caller never committed.
    fn abort_open_batch(&self) {
        let mut guard = self.active_m4.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(batch) = guard.as_mut() else {
            return;
        };
        if !batch.cb_open {
            return;
        }
        if let Some(enc) = batch.encoder.take() {
            enc.endEncoding();
        }
        self.end_command_buffer();
        batch.cb_open = false;
        *guard = None;
    }

    /// Leak one strong reference to every object an in-flight unretained MTL4
    /// command can reach.
    ///
    /// Only called after the final runtime owner's bounded completion wait
    /// times out. Apple documents MTL4 command buffers as not retaining their
    /// resource graph, so returning from Drop normally at that point would
    /// permit a GPU use-after-free.
    fn leak_in_flight_anchors(&mut self) {
        let resident_allocations = self.metal4.residency.allAllocations();
        std::mem::forget(resident_allocations);

        std::mem::forget(self.device.clone());
        std::mem::forget(self.library.clone());
        for library in mutex_value_mut(&mut self.overlay_libraries).iter() {
            std::mem::forget(library.clone());
        }
        for pipeline in mutex_value_mut(&mut self.pipelines).all() {
            std::mem::forget(pipeline.clone());
        }

        std::mem::forget(self.metal4.queue.clone());
        for slot in mutex_value_mut(&mut self.metal4.allocators).iter() {
            std::mem::forget(slot.allocator.clone());
        }
        std::mem::forget(self.metal4.allocator.clone());
        std::mem::forget(self.metal4.command_buffer.clone());
        std::mem::forget(self.metal4.argument_table.table.clone());
        if let Some(counter_heap) = &self.metal4.counter_heap {
            std::mem::forget(counter_heap.clone());
        }
        if let Some(stamp_heap) = &self.metal4.stamp_heap {
            std::mem::forget(stamp_heap.clone());
        }
        std::mem::forget(self.metal4.residency.clone());
        std::mem::forget(self.metal4.lifetime_event.clone());
        std::mem::forget(self.metal4.handoff_event.clone());
        std::mem::forget(self.metal4.const_staging.clone());

        if let Some(batch) = mutex_value_mut(&mut self.active_m4).as_ref() {
            if let Some(encoder) = &batch.encoder {
                std::mem::forget(encoder.clone());
            }
        }
        if let Some(bump) = mutex_value_mut(&mut self.bump).as_ref() {
            std::mem::forget(bump.buffer.clone());
        }
        for buffers in mutex_value_mut(&mut self.pool).freelist.values() {
            for buffer in buffers {
                std::mem::forget(buffer.clone());
            }
        }
        for (_, (buffer, _)) in mutex_value_mut(&mut self.pending_cold_recycle).iter() {
            std::mem::forget(buffer.clone());
        }
        for (_, buffer) in mutex_value_mut(&mut self.pending_retirement).iter() {
            std::mem::forget(buffer.clone());
        }
        // A caller-owned buffer whose wraps have all dropped is kept alive only
        // by this queue once the caller releases it too.
        for (_, buffer) in mutex_value_mut(&mut self.pending_external_release).iter() {
            std::mem::forget(buffer.clone());
        }
        for (_, (alloc, _)) in mutex_value_mut(&mut self.pending_release).iter() {
            std::mem::forget(alloc.clone());
        }
    }
}

/// Default longest wait, in milliseconds, on the GPU timeline.
pub const DEFAULT_EVENT_WAIT_MS: u64 = 30_000;

/// Accepted range of the wait budget: at least 1 ms, at most an hour.
pub const EVENT_WAIT_MS_RANGE: std::ops::RangeInclusive<u64> = 1..=3_600_000;

/// Start of the error a wait that ran out of budget returns. See
/// [`GpuRuntime::is_event_wait_timeout`]. The third consecutive error of this
/// kind is a DeviceLost poison instead, and does not start with this prefix.
const EVENT_WAIT_TIMEOUT_PREFIX: &str = "Metal 4 SharedEvent wait budget exceeded";

/// Consecutive budget timeouts that poison the runtime. Fewer than this leave
/// it usable, so one slow wait can be retried.
const CONSECUTIVE_EVENT_WAIT_TIMEOUTS: u32 = 3;

pub(crate) fn event_wait_timeout_error(budget_ms: u64, value: u64, signaled: u64, submitted: u64) -> String {
    format!(
        "{EVENT_WAIT_TIMEOUT_PREFIX} (timed out): waited {budget_ms} ms for lifetime event value {value} \
         (reached {signaled}, submitted {submitted}); the GPU work may only be slow, so the runtime is \
         not poisoned: retry, or raise the budget with set_event_wait_ms or TESSL_EVENT_WAIT_MS. \
         The third consecutive timeout of this kind poisons the runtime"
    )
}

/// The refusal for a lifetime event that holds more than was ever submitted.
fn lifetime_event_violation(signaled: u64, submitted: u64) -> Option<String> {
    (signaled > submitted).then(|| {
        format!(
            "Metal 4 lifetime event is at {signaled} but this runtime only submitted {submitted}: \
             something other than the queue signaled it, so it cannot show the GPU is done with a \
             buffer; refusing to reset allocators or recycle memory"
        )
    })
}

/// `TESSL_EVENT_WAIT_MS` if it is set to a value in range, else the default.
fn event_wait_ms_from_env() -> u64 {
    let Ok(raw) = std::env::var("TESSL_EVENT_WAIT_MS") else {
        return DEFAULT_EVENT_WAIT_MS;
    };
    match raw.trim().parse::<u64>() {
        Ok(ms) if EVENT_WAIT_MS_RANGE.contains(&ms) => ms,
        _ => {
            eprintln!(
                "tessl: ignoring TESSL_EVENT_WAIT_MS={raw:?} (want an integer in {}..={}); using {DEFAULT_EVENT_WAIT_MS} ms",
                EVENT_WAIT_MS_RANGE.start(),
                EVENT_WAIT_MS_RANGE.end()
            );
            DEFAULT_EVENT_WAIT_MS
        }
    }
}

#[inline]
fn max_event_value(events: impl Iterator<Item = u64>) -> u64 {
    events.max().unwrap_or(0)
}

/// Recover the inner value during final destruction even if a prior panic
/// poisoned the mutex. Drop must never panic and abandon GPU lifetime anchors.
#[inline]
fn mutex_value_mut<T>(mutex: &mut Mutex<T>) -> &mut T {
    match mutex.get_mut() {
        Ok(value) => value,
        Err(poisoned) => poisoned.into_inner(),
    }
}

impl Drop for GpuRuntime {
    fn drop(&mut self) {
        // A batch that was never committed must not have its encoder and
        // command buffer released mid-recording.
        self.abort_open_batch();
        // `event_value` is stored before any fallible step after a submit, so
        // the last submit is waited for whatever the slots say: a lost or
        // skipped slot record cannot hide it from this drop.
        let max_event = max_event_value(
            mutex_value_mut(&mut self.metal4.allocators)
                .iter()
                .map(|slot| slot.in_flight)
                .chain(std::iter::once(self.metal4.event_value.load(Ordering::Acquire))),
        );
        #[cfg(test)]
        DROP_WAITED_FOR.with(|c| c.set(Some(max_event)));
        if max_event == 0 {
            self.release_pool_ledger();
            return;
        }

        let budget = self.metal4.event_wait_ms.load(Ordering::Acquire);
        let reached = self
            .metal4
            .lifetime_event
            .waitUntilSignaledValue_timeoutMS(max_event, budget);
        // An event above what was submitted is not evidence the GPU is done.
        let honest = lifetime_event_violation(
            self.metal4.lifetime_event.signaledValue(),
            self.metal4.event_value.load(Ordering::Acquire),
        )
        .is_none();
        if reached && honest {
            for slot in mutex_value_mut(&mut self.metal4.allocators).iter_mut() {
                if slot.in_flight != 0 && slot.in_flight <= max_event {
                    slot.allocator.reset();
                    slot.in_flight = 0;
                }
            }
            self.release_pool_ledger();
            return;
        }

        use std::io::Write as _;
        let _ = writeln!(
            std::io::stderr().lock(),
            "tessl: final GpuRuntime drop gave up (waited up to {budget} ms for Metal event \
             {max_event}, lifetime event honest: {honest}); leaking in-flight MTL4 objects to \
             prevent GPU use-after-free"
        );
        self.leak_in_flight_anchors();
    }
}

fn probe_system_memory_size() -> u64 {
    std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()
        .and_then(|o| {
            if !o.status.success() {
                return None;
            }
            String::from_utf8(o.stdout).ok().and_then(|s| s.trim().parse().ok())
        })
        .unwrap_or(0)
}

fn resolve_two_timestamps(heap: &ProtocolObject<dyn MTL4CounterHeap>) -> Result<(u64, u64), String> {
    let v = resolve_timestamps(heap, 2)?;
    Ok((v[0], v[1]))
}

/// Resolve the first `n` entries of a timestamp heap into raw GPU ticks.
/// The GPU work that wrote them must have completed.
pub(crate) fn resolve_timestamps(heap: &ProtocolObject<dyn MTL4CounterHeap>, n: usize) -> Result<Vec<u64>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if n > heap.count() {
        return Err(format!(
            "timestamp resolve of {n} entries exceeds heap of {}",
            heap.count()
        ));
    }
    let data: Retained<NSData> = unsafe {
        heap.resolveCounterRange(NSRange {
            location: 0,
            length: n as _,
        })
    }
    .ok_or_else(|| "resolveCounterRange returned nil".to_string())?;
    let need = n * std::mem::size_of::<MTL4TimestampHeapEntry>();
    let bytes = data.length();
    if bytes < need {
        return Err(format!("timestamp resolve too small: {bytes} bytes (need {need})"));
    }
    let mut buf = vec![0u8; need];
    // SAFETY: `getBytes:length:` copies `need` bytes into the destination, and
    // `buf` is a live, uniquely borrowed allocation of exactly `need` bytes.
    unsafe {
        data.getBytes_length(NonNull::new(buf.as_mut_ptr().cast()).unwrap(), need);
    }
    decode_timestamps(&buf, n)
}

/// Decode two `MTL4TimestampHeapEntry` values out of resolved counter bytes.
#[cfg(test)]
fn decode_two_timestamps(bytes: &[u8]) -> Result<(u64, u64), String> {
    let v = decode_timestamps(bytes, 2)?;
    Ok((v[0], v[1]))
}

/// Decode `n` `MTL4TimestampHeapEntry` values out of resolved counter bytes.
///
/// Split out from [`resolve_timestamps`] so the byte decode is testable
/// without a device, and so the alignment contract lives in one place: the
/// staging buffer is a `Vec<u8>` (alignment 1), while the entry type is
/// 8-aligned, so every read here goes through `read_unaligned`.
pub(crate) fn decode_timestamps(bytes: &[u8], n: usize) -> Result<Vec<u64>, String> {
    let need = n
        .checked_mul(std::mem::size_of::<MTL4TimestampHeapEntry>())
        .ok_or_else(|| "timestamp decode size overflow".to_string())?;
    if bytes.len() < need {
        return Err(format!(
            "timestamp decode too small: {} bytes (need {need})",
            bytes.len()
        ));
    }
    // SAFETY: the length check above puts all `n` entries fully inside `bytes`.
    // `read_unaligned` imposes no alignment requirement on the source, which is
    // what makes reading out of a `Vec<u8>` sound; `MTL4TimestampHeapEntry` is
    // a `#[repr(C)]` struct of one `u64`, so every bit pattern is a valid value
    // and the copy it makes is well defined.
    let ptr = bytes.as_ptr().cast::<MTL4TimestampHeapEntry>();
    Ok((0..n)
        .map(|i| unsafe { std::ptr::read_unaligned(ptr.add(i)).timestamp })
        .collect())
}

fn try_init_metal4(device: &ProtocolObject<dyn MTLDevice>, timestamps: bool) -> Result<Metal4EncodePackage, String> {
    let queue = device
        .newMTL4CommandQueue()
        .ok_or_else(|| "newMTL4CommandQueue returned nil".to_string())?;
    let allocator_a = device
        .newCommandAllocator()
        .ok_or_else(|| "newCommandAllocator (A) returned nil".to_string())?;
    let allocator_b = device
        .newCommandAllocator()
        .ok_or_else(|| "newCommandAllocator (B) returned nil".to_string())?;
    let cmd = device
        .newCommandBuffer()
        .ok_or_else(|| "newCommandBuffer (MTL4) returned nil".to_string())?;

    let desc = MTL4ArgumentTableDescriptor::new();
    desc.setMaxBufferBindCount(ARGUMENT_TABLE_MAX_BUFFERS as _);
    desc.setMaxTextureBindCount(16);
    desc.setMaxSamplerStateBindCount(8);
    let table = device
        .newArgumentTableWithDescriptor_error(&desc)
        .map_err(|e| format!("newArgumentTable: {e}"))?;

    let counter_heap = if timestamps {
        let heap_desc = MTL4CounterHeapDescriptor::new();
        heap_desc.setType(MTL4CounterHeapType::Timestamp);
        unsafe {
            heap_desc.setCount(64);
        }
        match device.newCounterHeapWithDescriptor_error(&heap_desc) {
            Ok(h) => Some(h),
            Err(e) => {
                eprintln!("[metal-runtime] MTL4CounterHeap unavailable ({e}); timestamps off");
                None
            }
        }
    } else {
        None
    };

    let stamp_heap = if crate::ab_flags::dispatch_stamps() {
        let heap_desc = MTL4CounterHeapDescriptor::new();
        heap_desc.setType(MTL4CounterHeapType::Timestamp);
        unsafe {
            heap_desc.setCount(crate::dispatch_stamps::STAMP_HEAP_SLOTS as _);
        }
        match device.newCounterHeapWithDescriptor_error(&heap_desc) {
            Ok(h) => Some(h),
            Err(e) => {
                eprintln!("[metal-runtime] dispatch-stamp heap unavailable ({e}); per-dispatch stamps off");
                None
            }
        }
    } else {
        None
    };

    let res_desc = MTLResidencySetDescriptor::new();
    let lifetime_event = device
        .newSharedEvent()
        .ok_or_else(|| "newSharedEvent returned nil".to_string())?;
    let handoff_event = device
        .newSharedEvent()
        .ok_or_else(|| "newSharedEvent (handoff) returned nil".to_string())?;

    // Multi-slot const arena for batched argument-table encode (16 MiB).
    let const_staging = device
        .newBufferWithLength_options(METAL4_CONST_ARENA_BYTES, MTLResourceOptions::StorageModeShared)
        .ok_or_else(|| "const_staging buffer alloc failed".to_string())?;

    let residency = device
        .newResidencySetWithDescriptor_error(&res_desc)
        .map_err(|e| format!("newResidencySet: {e}"))?;
    // Const arena is always resident for M4 encode.
    residency.addAllocation(ProtocolObject::<dyn MTLAllocation>::from_ref(&*const_staging));
    residency.commit();
    residency.requestResidency();

    Ok(Metal4EncodePackage {
        queue,
        allocator: allocator_a.clone(),
        allocators: Mutex::new([
            AllocatorSlot {
                allocator: allocator_a,
                in_flight: 0,
                feedback: None,
            },
            AllocatorSlot {
                allocator: allocator_b,
                in_flight: 0,
                feedback: None,
            },
        ]),
        command_buffer: cmd,
        argument_table: PersistentArgumentTable {
            table,
            max_buffers: ARGUMENT_TABLE_MAX_BUFFERS as u64,
        },
        counter_heap,
        stamp_heap,
        residency,
        lifetime_event,
        handoff_event,
        event_wait_ms: Arc::new(AtomicU64::new(event_wait_ms_from_env())),
        consecutive_wait_timeouts: Arc::new(AtomicU32::new(0)),
        const_arena: crate::dispatch::ConstArena::new(&const_staging),
        const_staging,
        const_cursor: Mutex::new(0),
        event_value: Arc::new(AtomicU64::new(0)),
        residency_count: AtomicUsize::new(1),
    })
}

pub fn mtl_size(w: usize, h: usize, d: usize) -> MTLSize {
    MTLSize {
        width: w,
        height: h,
        depth: d,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feedback_wait_returns_at_once_when_the_callback_already_ran() {
        let state = FeedbackState::new();
        state.succeed();
        let t0 = std::time::Instant::now();
        assert!(state.wait_done(std::time::Duration::from_secs(10)));
        assert!(t0.elapsed() < std::time::Duration::from_secs(1));
    }

    #[test]
    fn feedback_wait_without_a_callback_gives_up_at_the_limit() {
        let state = FeedbackState::new();
        let limit = std::time::Duration::from_millis(30);
        let t0 = std::time::Instant::now();
        assert!(!state.wait_done(limit));
        assert!(t0.elapsed() >= limit, "returned before the limit: {:?}", t0.elapsed());
    }

    #[test]
    fn feedback_wait_sees_a_failure_reported_from_another_thread() {
        let state = Arc::new(FeedbackState::new());
        let cb = Arc::clone(&state);
        let t = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(5));
            cb.fail("page fault".to_string());
        });
        assert!(state.wait_done(std::time::Duration::from_secs(10)));
        assert_eq!(state.message().as_deref(), Some("page fault"));
        t.join().unwrap();
    }

    /// The waiter must wake on the callback itself, not on a poll tick. A
    /// 1 ms sleep poll wakes 0–1.4 ms after the callback (median about
    /// 0.6 ms); it put every small op's `synchronize` in a +1.25 ms mode on
    /// about half of all runs. 60 trials with the callback 0–3 ms after the
    /// wait starts, so it cannot line up with a poll boundary. This is a
    /// timing assertion: the median wake must be under 300 µs. Against the
    /// poll it failed with a 762 µs median; with the condvar it passed 6 of 6
    /// runs, at host load averages of 22–45 on an M5 Pro.
    #[test]
    fn feedback_wait_wakes_on_the_callback_not_on_a_poll_tick() {
        let mut lat = Vec::with_capacity(60);
        for i in 0..60u64 {
            let state = Arc::new(FeedbackState::new());
            let cb = Arc::clone(&state);
            let delay = std::time::Duration::from_micros(i * 50);
            let (tx, rx) = std::sync::mpsc::channel();
            let t = std::thread::spawn(move || {
                std::thread::sleep(delay);
                let signalled = std::time::Instant::now();
                cb.succeed();
                tx.send(signalled).unwrap();
            });
            assert!(state.wait_done(std::time::Duration::from_secs(10)));
            let woke = std::time::Instant::now();
            let signalled = rx.recv().unwrap();
            lat.push(woke.saturating_duration_since(signalled));
            t.join().unwrap();
        }
        lat.sort();
        let median = lat[lat.len() / 2];
        assert!(
            median < std::time::Duration::from_micros(300),
            "median wake {median:?} after the callback; sorted {lat:?}"
        );
    }

    #[test]
    fn metal4_encode_smoke_copy() {
        let rt = GpuRuntime::new().expect("runtime");
        let n = 64usize;
        let src = rt.alloc_buffer(n * 4).unwrap();
        let dst = rt.alloc_buffer(n * 4).unwrap();
        unsafe {
            let p = src.metal().contents().as_ptr() as *mut f32;
            for i in 0..n {
                *p.add(i) = (i + 1) as f32;
            }
            let q = dst.metal().contents().as_ptr() as *mut f32;
            std::ptr::write_bytes(q as *mut u8, 0, n * 4);
        }
        let pipe = rt.pipeline("copy_f32").unwrap();
        let width = pipe.threadExecutionWidth();
        let tpt = width.min(n).max(1);
        let groups = n.div_ceil(tpt);
        rt.with_binder(|bnd| {
            bnd.set_pipeline(&pipe);
            bnd.bind_gpu_buf(&src, 0);
            bnd.bind_gpu_buf(&dst, 1);
            bnd.bind_u32(n as u32, 2);
            bnd.dispatch(mtl_size(groups, 1, 1), mtl_size(tpt, 1, 1));
            Ok(())
        })
        .expect("metal4 smoke");
        rt.synchronize().unwrap();
        let out = unsafe { std::slice::from_raw_parts(dst.metal().contents().as_ptr() as *const f32, n) };
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(v, (i + 1) as f32, "smoke mismatch at {i}");
        }
        if rt.metal4_counter_heap_available() {
            let stamps = rt.take_metal4_stamps().expect("expected timestamps");
            assert!(stamps.1 >= stamps.0, "timestamps not monotonic: {stamps:?}");
        }
    }

    #[test]
    fn metal4_batched_multi_dispatch_const_arena() {
        let rt = GpuRuntime::new().expect("runtime");
        rt.set_async_encode(true).unwrap();

        let n1 = 16usize;
        let n2 = 24usize;
        let src1 = rt.alloc_buffer(n1 * 4).unwrap();
        let mid = rt.alloc_buffer(n1.max(n2) * 4).unwrap();
        let dst = rt.alloc_buffer(n2 * 4).unwrap();
        unsafe {
            let p = src1.metal().contents().as_ptr() as *mut f32;
            for i in 0..n1 {
                *p.add(i) = (i + 1) as f32;
            }
            let q = mid.metal().contents().as_ptr() as *mut f32;
            std::ptr::write_bytes(q as *mut u8, 0, n1.max(n2) * 4);
            let r = dst.metal().contents().as_ptr() as *mut f32;
            std::ptr::write_bytes(r as *mut u8, 0, n2 * 4);
        }
        let src2 = rt.alloc_buffer(n2 * 4).unwrap();
        unsafe {
            let p = src2.metal().contents().as_ptr() as *mut f32;
            for i in 0..n2 {
                *p.add(i) = 100.0 + i as f32;
            }
        }
        let pipe = rt.pipeline("copy_f32").unwrap();
        rt.with_binder(|bnd| {
            bnd.set_pipeline(&pipe);
            bnd.bind_gpu_buf(&src1, 0);
            bnd.bind_gpu_buf(&mid, 1);
            bnd.bind_u32(n1 as u32, 2);
            bnd.dispatch(mtl_size(1, 1, 1), mtl_size(n1, 1, 1));
            Ok(())
        })
        .unwrap();
        rt.with_binder(|bnd| {
            bnd.set_pipeline(&pipe);
            bnd.bind_gpu_buf(&src2, 0);
            bnd.bind_gpu_buf(&dst, 1);
            bnd.bind_u32(n2 as u32, 2);
            bnd.dispatch(mtl_size(1, 1, 1), mtl_size(n2, 1, 1));
            Ok(())
        })
        .unwrap();
        rt.synchronize().unwrap();

        let mid_out = unsafe { std::slice::from_raw_parts(mid.metal().contents().as_ptr() as *const f32, n1).to_vec() };
        let dst_out = unsafe { std::slice::from_raw_parts(dst.metal().contents().as_ptr() as *const f32, n2).to_vec() };
        for (i, v) in mid_out.iter().take(n1).enumerate() {
            assert_eq!(*v, (i + 1) as f32, "first copy mismatch at {i}");
        }
        for (i, v) in dst_out.iter().take(n2).enumerate() {
            assert_eq!(*v, 100.0 + i as f32, "second copy mismatch at {i}");
        }
        assert_eq!(*rt.metal4.const_cursor.lock().unwrap(), 0);
        assert!(rt.metal4.const_staging.length() >= METAL4_CONST_ARENA_BYTES);
    }

    #[test]
    fn metal4_arg_table_offset_and_multi_const() {
        let rt = GpuRuntime::new().expect("runtime");
        let n = 32usize;
        let pad = 16usize;
        let src = rt.alloc_buffer((pad + n) * 4).expect("src");
        let dst = rt.alloc_buffer(n * 4).expect("dst");
        unsafe {
            let p = src.metal().contents().as_ptr() as *mut f32;
            for i in 0..(pad + n) {
                *p.add(i) = if i < pad { -1.0 } else { (i - pad + 1) as f32 };
            }
            let q = dst.metal().contents().as_ptr() as *mut f32;
            std::ptr::write_bytes(q as *mut u8, 0, n * 4);
        }
        let pipe = rt.pipeline("copy_f32").expect("pipe");
        let width = pipe.threadExecutionWidth();
        let tpt = width.min(n).max(1);
        let groups = n.div_ceil(tpt);
        rt.with_binder(|bnd| {
            bnd.set_pipeline(&pipe);
            bnd.bind_buf(src.metal(), pad * 4, 0);
            bnd.bind_gpu_buf(&dst, 1);
            bnd.bind_u32(n as u32, 2);
            bnd.dispatch(mtl_size(groups, 1, 1), mtl_size(tpt, 1, 1));
            Ok(())
        })
        .expect("m4 offset dispatch");
        rt.synchronize().unwrap();
        let out = unsafe { std::slice::from_raw_parts(dst.metal().contents().as_ptr() as *const f32, n).to_vec() };
        for (i, &v) in out.iter().enumerate() {
            let expect = (i + 1) as f32;
            assert!(
                (v - expect).abs() == 0.0,
                "offset bind mismatch at {i}: got {v} want {expect}"
            );
        }
        assert!(rt.metal4.const_staging.length() >= METAL4_CONST_ARENA_BYTES);
        // Multi-const staging via Binder const arena.
        rt.set_async_encode(true).unwrap();
        rt.with_binder(|bnd| {
            bnd.set_pipeline(&pipe);
            bnd.bind_gpu_buf(&dst, 0);
            bnd.bind_gpu_buf(&dst, 1);
            bnd.bind_u32(1, 2);
            bnd.bind_u32(2, 3);
            bnd.bind_f32(3.5, 4);
            // No dispatch needed for arena cursor check — but setArgumentTable
            // only happens on dispatch; just advance cursor via binds then barrier.
            bnd.barrier();
            Ok(())
        })
        .unwrap();
        let cursor = *rt.metal4.const_cursor.lock().unwrap();
        assert!(cursor > 0, "const arena cursor should advance");
        rt.synchronize().unwrap();
        assert_eq!(*rt.metal4.const_cursor.lock().unwrap(), 0);
    }
}

/// `read_metallib_bytes`, the file half of both metallib entry points. No device.
#[cfg(test)]
mod metallib_read_tests {
    use super::*;
    use crate::bounded_file::tests::{mkfifo, scratch, within_5s};
    use std::os::unix::fs::symlink;

    fn read(path: &Path, prefix: &'static str, hint: &'static str) -> Result<Vec<u8>, String> {
        let owned = path.to_path_buf();
        within_5s("read_metallib_bytes", move || {
            let shown = owned.to_str().unwrap().to_owned();
            read_metallib_bytes(&owned, &shown, prefix, hint)
        })
    }

    #[test]
    fn missing_and_dangling_paths_keep_the_missing_text_and_each_hint() {
        let dir = scratch("mlib-missing");
        let dangling = dir.join("d");
        symlink(dir.join("nowhere"), &dangling).unwrap();
        for p in [dir.join("absent.metallib"), dangling] {
            let shown = p.display();
            assert_eq!(
                read(&p, "read metallib", " (build.rs AOT failed?)").unwrap_err(),
                format!("metallib missing at {shown} (build.rs AOT failed?)")
            );
            assert_eq!(
                read(&p, "read overlay metallib", "").unwrap_err(),
                format!("metallib missing at {shown}")
            );
        }
    }

    #[test]
    fn a_fifo_a_dev_zero_link_and_a_directory_are_refused_as_not_regular() {
        let dir = scratch("mlib-nonreg");
        let fifo = dir.join("f");
        mkfifo(&fifo);
        let fifo_link = dir.join("fl");
        symlink(&fifo, &fifo_link).unwrap();
        let zero = dir.join("z");
        symlink("/dev/zero", &zero).unwrap();
        for p in [fifo, fifo_link, zero, dir.to_path_buf()] {
            let err = read(&p, "read metallib", "").unwrap_err();
            assert_eq!(
                err,
                format!(
                    "metallib at {} is not a regular file (a directory, FIFO or device is refused)",
                    p.display()
                )
            );
        }
    }

    #[test]
    fn a_file_over_the_cap_is_refused_from_its_length_and_one_at_the_cap_is_not() {
        let dir = scratch("mlib-cap");
        let big = dir.join("big.metallib");
        std::fs::File::create(&big)
            .unwrap()
            .set_len(METALLIB_MAX_BYTES + 1)
            .unwrap();
        assert_eq!(
            read(&big, "read metallib", "").unwrap_err(),
            format!(
                "metallib at {} is {} bytes, over the {METALLIB_MAX_BYTES}-byte cap",
                big.display(),
                METALLIB_MAX_BYTES + 1
            )
        );
        let at = dir.join("at.metallib");
        std::fs::File::create(&at).unwrap().set_len(METALLIB_MAX_BYTES).unwrap();
        assert_eq!(read(&at, "read metallib", "").unwrap().len() as u64, METALLIB_MAX_BYTES);
    }

    #[test]
    fn a_path_under_a_regular_file_is_still_reported_missing() {
        let dir = scratch("mlib-enotdir");
        let file = dir.join("f");
        std::fs::write(&file, b"x").unwrap();
        let under = file.join("child.metallib");
        let err = read(&under, "read metallib", "").unwrap_err();
        assert!(err.starts_with("metallib missing at "), "{err}");
    }

    #[test]
    fn an_unreadable_metallib_names_its_path_once() {
        use std::os::unix::fs::PermissionsExt;
        let dir = scratch("mlib-eacces");
        let file = dir.join("locked.metallib");
        std::fs::write(&file, b"x").unwrap();
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o000)).unwrap();
        if std::fs::File::open(&file).is_ok() {
            return;
        }
        let err = read(&file, "read metallib", "").unwrap_err();
        let shown = file.to_str().unwrap();
        assert_eq!(err.matches(shown).count(), 1, "{err}");
    }

    #[test]
    fn an_empty_file_is_returned_empty_for_the_caller_to_judge() {
        let dir = scratch("mlib-empty");
        let empty = dir.join("e.metallib");
        std::fs::File::create(&empty).unwrap();
        assert!(read(&empty, "read metallib", "").unwrap().is_empty());
    }
}

#[cfg(test)]
mod timestamp_decode_tests {
    use super::*;

    /// Resolved counter bytes are staged in a `Vec<u8>` (alignment 1) while
    /// `MTL4TimestampHeapEntry` is 8-aligned, so the decode must not assume the
    /// staging address happens to be 8-aligned.
    #[test]
    fn decodes_two_entries_from_an_unaligned_buffer() {
        let need = std::mem::size_of::<[MTL4TimestampHeapEntry; 2]>();
        assert_eq!(std::mem::align_of::<MTL4TimestampHeapEntry>(), 8);
        let mut raw = vec![0u8; need + 1];
        // Pick the offset that lands the payload on an odd address whatever the
        // allocator returned.
        let off = usize::from((raw.as_ptr() as usize).is_multiple_of(2));
        raw[off..off + 8].copy_from_slice(&0x0123_4567_89ab_cdefu64.to_ne_bytes());
        raw[off + 8..off + 16].copy_from_slice(&0x0fed_cba9_8765_4321u64.to_ne_bytes());
        let bytes = &raw[off..];
        assert_ne!(
            bytes.as_ptr() as usize % 8,
            0,
            "test did not actually produce a misaligned buffer"
        );
        let (a, b) = decode_two_timestamps(bytes).expect("decode");
        assert_eq!(a, 0x0123_4567_89ab_cdef);
        assert_eq!(b, 0x0fed_cba9_8765_4321);
    }

    /// The N-entry decode keeps the order of the entries and refuses a buffer
    /// one byte short of N, however large N is.
    #[test]
    fn decodes_n_entries_in_order_from_an_unaligned_buffer() {
        const N: usize = 37;
        let mut raw = vec![0u8; N * 8 + 1];
        let off = usize::from((raw.as_ptr() as usize).is_multiple_of(2));
        for i in 0..N {
            raw[off + i * 8..off + i * 8 + 8].copy_from_slice(&(1000 + i as u64).to_ne_bytes());
        }
        let v = decode_timestamps(&raw[off..off + N * 8], N).expect("decode");
        assert_eq!(v, (0..N as u64).map(|i| 1000 + i).collect::<Vec<_>>());
        let err = decode_timestamps(&raw[off..off + N * 8 - 1], N).expect_err("short");
        assert!(err.contains("too small"), "{err}");
        assert!(
            decode_timestamps(&raw, usize::MAX).is_err(),
            "size overflow must refuse"
        );
    }

    #[test]
    fn short_buffer_is_rejected_not_read() {
        let need = std::mem::size_of::<[MTL4TimestampHeapEntry; 2]>();
        let short = vec![0u8; need - 1];
        let err = decode_two_timestamps(&short).expect_err("short buffer must not decode");
        assert!(err.contains("too small"), "{err}");
    }
}

#[cfg(test)]
mod mid_commit_tests {
    /// The Metal 4 encode tests, re-run with a mid-commit after every dispatch.
    ///
    /// `TESSL_MID_COMMIT` is read once per process, so the parent only re-runs
    /// those tests in a child that has it set. Every commit boundary then
    /// lands on a dispatch: the synchronous path, which commits and waits
    /// after each scope, must not also commit without waiting first (that
    /// left nothing to stamp the end timestamp on), and the async path must
    /// keep its constants and results across the boundary.
    #[test]
    fn metal4_encode_survives_a_mid_commit_at_every_dispatch() {
        const TESTS: [&str; 3] = [
            "runtime::tests::metal4_encode_smoke_copy",
            "runtime::tests::metal4_batched_multi_dispatch_const_arena",
            "runtime::tests::metal4_arg_table_offset_and_multi_const",
        ];
        let exe = std::env::current_exe().expect("test binary path");
        let out = std::process::Command::new(exe)
            .args(["--exact", "--test-threads=1"])
            .args(TESTS)
            .env("TESSL_MID_COMMIT", "1")
            .output()
            .expect("spawn mid-commit child tests");
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "mid-commit child failed:\n{stdout}\n{stderr}");
        // A filter that matched nothing also exits 0 — make that loud.
        let ran = format!("{} passed", TESTS.len());
        assert!(stdout.contains(&ran), "child did not run all of {TESTS:?}:\n{stdout}");
    }
}

#[cfg(test)]
mod nop_pipeline_tests {
    use super::*;

    /// Env marker set on the isolated child process (see below).
    const CHILD_ENV: &str = "TESSL_BINDER_NOP_CHILD";
    const SELF_NAME: &str = "runtime::nop_pipeline_tests::pipeline_under_binder_nop_resolves_the_named_kernel";

    /// binder-nop suppresses *encoding*; it must not suppress name resolution.
    ///
    /// The flag is process-global and turns every `with_binder` into a no-op,
    /// so setting it here would make any GEMM test running in parallel encode
    /// nothing and assert against stale memory. Restoring it on drop is not
    /// enough — the damage happens while it is set. So the parent invocation
    /// only re-runs this same test in a child process, filtered to itself and
    /// single-threaded, where nothing else can be encoding; the child (marked
    /// by `CHILD_ENV`) does the real work.
    #[test]
    fn pipeline_under_binder_nop_resolves_the_named_kernel() {
        if std::env::var_os(CHILD_ENV).is_some() {
            binder_nop_assertions();
            return;
        }
        let exe = std::env::current_exe().expect("test binary path");
        let out = std::process::Command::new(exe)
            .args(["--exact", "--test-threads=1", SELF_NAME])
            .env(CHILD_ENV, "1")
            .output()
            .expect("spawn isolated child test");
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(
            out.status.success(),
            "isolated binder-nop child failed:\n{stdout}\n{stderr}"
        );
        // A filter that matched nothing also exits 0 — make that loud.
        assert!(
            stdout.contains("1 passed"),
            "child ran no test (filter out of sync with {SELF_NAME}?):\n{stdout}"
        );
    }

    fn binder_nop_assertions() {
        // Belt and braces inside the child: restore every ICB flag on drop.
        let _flags = crate::decode_icb::IcbFlagsTestGuard::lock();
        let rt = GpuRuntime::new().expect("runtime");
        // Warm the cache the way a replay step is reached: a live encode pass
        // ran first. An empty cache is not what this test is about.
        let live_copy = rt.pipeline("copy_f32").expect("copy_f32 live");
        rt.pipeline("zero_f32").expect("zero_f32 live");
        crate::decode_icb::set_binder_encode_nop(true);

        let err = rt
            .pipeline("this_kernel_does_not_exist_anywhere")
            .expect_err("binder-nop must still reject a kernel that is not in any metallib");
        assert!(err.contains("not found in metallib"), "{err}");

        // Two different kernels must not share one pipeline state: callers read
        // threadExecutionWidth / maxTotalThreadsPerThreadgroup off this handle.
        let copy = rt.pipeline("copy_f32").expect("copy_f32 under binder-nop");
        let zero = rt.pipeline("zero_f32").expect("zero_f32 under binder-nop");
        assert!(
            !std::ptr::eq(Retained::as_ptr(&copy), Retained::as_ptr(&zero)),
            "binder-nop handed two different kernels the same pipeline state"
        );

        // And the handle is the one the live path returns for that name.
        assert!(
            std::ptr::eq(Retained::as_ptr(&copy), Retained::as_ptr(&live_copy)),
            "binder-nop returned a stand-in instead of copy_f32's own pipeline"
        );
    }
}

#[cfg(test)]
mod audit_tests {
    use super::*;
    #[test]
    fn callback_panic_poisoning_rejects_reuse() {
        let rt = GpuRuntime::new().unwrap();
        rt.set_async_encode(true).unwrap();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            rt.with_binder(|_| panic!("injected callback panic"))
        }));
        assert!(result.is_err());
        assert!(rt.commit(true).is_err());
        assert!(rt.with_binder(|_| Ok(())).is_err());
    }

    #[test]
    fn callback_failure_poisoning_prevents_partial_submission() {
        let rt = GpuRuntime::new().unwrap();
        rt.set_async_encode(true).unwrap();
        assert!(rt.with_binder(|_| Err("injected encode failure".into())).is_err());
        assert!(rt.synchronize().is_err(), "failed batch was submitted as success");
    }

    #[test]
    fn shared_event_timeout_poison_rejects_further_encode() {
        let rt = GpuRuntime::new().unwrap();
        rt.poison_as_shared_event_timeout_for_test();
        let err = rt
            .with_binder(|_| Ok(()))
            .expect_err("poisoned runtime must refuse encode");
        assert!(
            err.contains("poison"),
            "expected poison refusal after SharedEvent-timeout latch, got {err}"
        );
        let alloc_err = rt.alloc_tensor_f32(&[4]).map(|_| ()).unwrap_err();
        assert!(
            alloc_err.contains("poison"),
            "expected alloc refusal after SharedEvent-timeout latch, got {alloc_err}"
        );
        assert!(rt.is_poisoned());
    }

    #[test]
    fn try_write_u32_reports_a_length_mismatch_and_write_u32_panics_on_it() {
        let rt = GpuRuntime::new().unwrap();
        let buf = rt.alloc_buffer(4).unwrap();
        let err = buf.try_write_u32(&[1, 2]).unwrap_err();
        assert!(err.contains("write_u32"), "{err}");
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| buf.write_u32(&[1, 2])));
        assert!(panicked.is_err(), "write_u32 swallowed the length mismatch");
        buf.try_write_u32(&[7]).unwrap();
        assert_eq!(buf.read_u32(), vec![7]);
    }

    /// `upload_u32` lands between the commands encoded before and after it,
    /// with neither waited for: a kernel queued before it reads the old
    /// values, one queued after reads the new.
    #[test]
    fn upload_u32_is_ordered_with_queued_work() {
        let rt = GpuRuntime::new().unwrap();
        let src = rt.alloc_buffer_from_u32(&[1, 2, 3]).unwrap();
        let (before, after) = (rt.alloc_buffer(12).unwrap(), rt.alloc_buffer(12).unwrap());
        let copy = |from: &crate::tensor::GpuBuffer, to: &crate::tensor::GpuBuffer| {
            let p = rt.pipeline("copy_u32").unwrap();
            crate::dispatch::dispatch_1d(&rt, &p, 3, |bnd| {
                crate::dispatch::set_gpu_buf(bnd, from, 0);
                crate::dispatch::set_gpu_buf(bnd, to, 1);
                crate::dispatch::set_u32(bnd, 3, 2);
            })
            .unwrap();
        };
        rt.set_async_encode(true).unwrap();
        copy(&src, &before);
        rt.upload_u32(&src, &[7, 0x0000_0001, 0x7fc0_0001]).unwrap();
        copy(&src, &after);
        assert!(rt.upload_u32(&src, &[1]).unwrap_err().contains("upload_u32"));
        rt.set_async_encode(false).unwrap();
        assert_eq!(before.read_u32(), vec![1, 2, 3]);
        // Bitwise: a denormal's and a signalling NaN's bits survive.
        assert_eq!(after.read_u32(), vec![7, 0x0000_0001, 0x7fc0_0001]);
    }

    #[test]
    fn live_allocation_and_commit_feedback_do_not_poison_a_clean_dispatch() {
        let rt = GpuRuntime::new().unwrap();
        assert!(!rt.is_poisoned());
        let before = rt.current_allocated_bytes();
        assert!(before > 0, "currentAllocatedSize was 0");
        let _kept = rt.alloc_buffer(1 << 20).unwrap();
        let after = rt.current_allocated_bytes();
        assert!(
            after > before,
            "currentAllocatedSize did not grow: before {before} after {after}"
        );
        rt.with_binder(|_| Ok(())).unwrap();
        assert!(!rt.is_poisoned(), "a clean commit was treated as a GPU fault");
        assert!(
            rt.commit_feedback_reports.load(Ordering::Acquire) > 0,
            "MTL4CommitFeedback was not delivered; MTL4CommandBuffer has no status of its own"
        );
    }

    fn test_watch(state: &Arc<FeedbackState>) -> FeedbackWatch {
        FeedbackWatch {
            state: Arc::clone(state),
            _options: MTL4CommitOptions::new(),
            block: None,
        }
    }

    /// The commit-feedback error path: a callback that reported a fault turns
    /// into an `Err` and the poison latch; one that has not run yet stays
    /// queued and is not a fault. (The real callback needs a failing GPU
    /// command buffer, so the watches here are filled in by hand.)
    #[test]
    fn observe_finished_feedback_poisons_on_a_reported_fault_and_requeues_a_pending_watch() {
        let rt = GpuRuntime::new().unwrap();
        assert!(!rt.is_poisoned());

        let pending = Arc::new(FeedbackState::new());
        rt.metal4.allocators.lock().unwrap()[1].feedback = Some(test_watch(&pending));
        rt.observe_finished_feedback().unwrap();
        assert!(!rt.is_poisoned(), "a callback that has not run is silence, not a fault");
        {
            let mut slots = rt.metal4.allocators.lock().unwrap();
            assert!(
                slots.iter().any(|s| s.feedback.is_some()),
                "the pending watch was dropped"
            );
            for s in slots.iter_mut() {
                s.feedback = None;
            }
        }

        let failed = Arc::new(FeedbackState::new());
        failed.fail("page fault".to_string());
        rt.metal4.allocators.lock().unwrap()[0].feedback = Some(test_watch(&failed));
        let err = rt.observe_finished_feedback().unwrap_err();
        assert_eq!(err, "Metal 4 command buffer fault: page fault");
        assert!(rt.is_poisoned(), "a reported fault did not set the poison latch");
    }

    /// `synchronize` is `commit(true)`. With no open batch that path used to
    /// return before `observe_finished_feedback`, so a fault requeued after the
    /// batch was cleared stayed on the allocator until some later encode.
    #[test]
    fn synchronize_with_no_open_batch_consumes_a_queued_commit_fault() {
        let rt = GpuRuntime::new().unwrap();
        assert!(rt.active_m4.lock().unwrap().is_none());

        let pending = Arc::new(FeedbackState::new());
        rt.metal4.allocators.lock().unwrap()[1].feedback = Some(test_watch(&pending));
        rt.synchronize().unwrap();
        assert!(!rt.is_poisoned(), "a callback that has not run is silence, not a fault");
        {
            let mut slots = rt.metal4.allocators.lock().unwrap();
            assert!(
                slots.iter().any(|s| s.feedback.is_some()),
                "synchronize dropped the pending watch"
            );
            for s in slots.iter_mut() {
                s.feedback = None;
            }
        }

        let failed = Arc::new(FeedbackState::new());
        failed.fail("page fault".to_string());
        rt.metal4.allocators.lock().unwrap()[0].feedback = Some(test_watch(&failed));
        let err = rt.synchronize().unwrap_err();
        assert!(err.contains("page fault"), "{err}");
        assert!(rt.is_poisoned(), "synchronize left a reported fault unpoisoned");
    }

    /// Hot buffers and large Cold ones are made at their size rounded to a
    /// 16 KiB page, and that is what Metal charges for them; small Cold
    /// temporaries keep power-of-two buckets. Before, every request took its
    /// next power of two: a 2.03 GB embedding 4.29 GB.
    #[test]
    fn persistent_and_large_buffers_are_page_rounded_not_power_of_two() {
        use objc2_metal::MTLResource;
        let rt = GpuRuntime::new().unwrap();
        let cases = [
            (100, BufferKind::Hot, 256),
            (8192, BufferKind::Hot, 8192),
            (16_385, BufferKind::Hot, 32_768),
            (3_000_000, BufferKind::Hot, 3_014_656),
            (100_000, BufferKind::Cold, 131_072),
            (1 << 20, BufferKind::Cold, 1 << 20),
            ((1 << 20) + 1, BufferKind::Cold, (1 << 20) + 16_384),
            (3_000_000, BufferKind::Cold, 3_014_656),
            // The 2B's embedding, [248320, 2048] f32.
            (2_034_237_440, BufferKind::Hot, 2_034_237_440),
        ];
        for (n, kind, want) in cases {
            assert_eq!(GpuRuntime::allocated_bytes_for(n, kind), want as u64, "{n} {kind:?}");
            let b = rt.alloc_buffer_kind(n, kind).unwrap();
            let m = b.metal();
            assert_eq!(m.length(), want, "{n} {kind:?}: made at the wrong length");
            if want >= ALLOC_PAGE_BYTES {
                assert_eq!(
                    MTLResource::allocatedSize(m),
                    want,
                    "{n} {kind:?}: Metal charged another size"
                );
            }
        }
        assert_eq!(GpuRuntime::allocated_bytes_for(usize::MAX, BufferKind::Hot), u64::MAX);
        assert_eq!(GpuRuntime::allocated_bytes_for(usize::MAX, BufferKind::Cold), u64::MAX);
    }

    /// `allocated_bytes_for` is the pool's own bucket, which ojas-metal's
    /// budgets call instead of rounding on their own: across every threshold
    /// (256, a page, 1 MiB, either side of each) it equals the length the pool
    /// makes the buffer at, for every kind that takes a size from the pool.
    #[test]
    fn allocated_bytes_for_matches_the_pool_across_every_threshold() {
        let rt = GpuRuntime::new().unwrap();
        let mut sizes = vec![0, 1, 255, 256, 257];
        for edge in [ALLOC_PAGE_BYTES, POW2_BUCKET_MAX_BYTES, 4 * POW2_BUCKET_MAX_BYTES] {
            sizes.extend([edge - 1, edge, edge + 1, edge + edge / 2 + 1]);
        }
        for kind in [BufferKind::Cold, BufferKind::Hot, BufferKind::Bump] {
            for &n in &sizes {
                let want = GpuRuntime::allocated_bytes_for(n, kind) as usize;
                let b = rt.alloc_buffer_kind(n, kind).unwrap();
                assert_eq!(b.metal().length(), want, "{n} {kind:?}");
            }
        }
    }

    /// A recycled page-rounded Cold buffer serves the next request of the
    /// same size, and only that size.
    #[test]
    fn a_page_rounded_cold_buffer_is_reused_at_its_own_size() {
        let rt = GpuRuntime::new().unwrap();
        let n = 3_000_000;
        let first = rt.alloc_buffer(n).unwrap();
        let addr = first.metal().contents().as_ptr() as usize;
        drop(first);
        rt.synchronize().unwrap();
        let bigger = rt.alloc_buffer(n + ALLOC_PAGE_BYTES).unwrap();
        assert_ne!(
            bigger.metal().contents().as_ptr() as usize,
            addr,
            "a smaller buffer served a larger request"
        );
        let again = rt.alloc_buffer(n - 1).unwrap();
        assert_eq!(
            again.metal().contents().as_ptr() as usize,
            addr,
            "the freed buffer was not reused"
        );
    }

    /// The peak is the highest allocation since the reset, not the current one.
    #[test]
    fn peak_allocated_bytes_keeps_the_high_water_mark() {
        let rt = GpuRuntime::new().unwrap();
        rt.synchronize().unwrap();
        rt.reset_peak_allocated_bytes();
        let base = rt.current_allocated_bytes();
        let big = rt.alloc_buffer_hot(64 << 20).unwrap();
        let held = rt.current_allocated_bytes();
        assert!(held >= base + (64 << 20), "base {base} held {held}");
        drop(big);
        rt.synchronize().unwrap();
        assert!(
            rt.current_allocated_bytes() < held,
            "a dropped Hot buffer was not released"
        );
        assert!(rt.peak_allocated_bytes() >= held, "the peak forgot the 64 MiB buffer");
        rt.reset_peak_allocated_bytes();
        assert!(rt.peak_allocated_bytes() < held, "reset kept the old peak");
    }

    #[test]
    fn oversized_raw_allocations_fail_without_panicking() {
        let rt = GpuRuntime::new().unwrap();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| rt.alloc_buffer(usize::MAX)));
        assert!(outcome.is_ok(), "allocation arithmetic panicked");
        assert!(outcome.unwrap().is_err());
    }

    /// The allocator's real refusals, produced by `BufferPool::alloc` and
    /// `GpuRuntime::alloc_buffer`, read as `Limit`. Each refuses before it
    /// calls the device, so none holds memory.
    #[test]
    fn the_allocators_real_permanent_refusals_are_limit() {
        let rt = GpuRuntime::new().unwrap();
        let by_runtime = rt.alloc_buffer(usize::MAX).map(|_| ()).expect_err("past any device");
        assert_eq!(
            is_allocation_failure(&by_runtime),
            Some(AllocFailure::Limit),
            "{by_runtime}"
        );
        // Over the pool's `maxBufferLength`: the request-size check.
        let over_request = BufferPool::new(0, 1 << 20)
            .alloc(&rt.device, 2 << 20, BufferKind::Cold)
            .map(|_| ())
            .expect_err("over the buffer limit");
        assert_eq!(over_request, request_limit_message(2 << 20));
        assert_eq!(
            is_allocation_failure(&over_request),
            Some(AllocFailure::Limit),
            "{over_request}"
        );
        // Within `maxBufferLength` but its page-rounded bucket is not: the
        // rounded-size check.
        let over_bucket = BufferPool::new(0, isize::MAX as usize)
            .alloc(&rt.device, isize::MAX as usize, BufferKind::Cold)
            .map(|_| ())
            .expect_err("bucket past the limit");
        assert_eq!(over_bucket, ROUNDED_LIMIT_MESSAGE);
        assert_eq!(
            is_allocation_failure(&over_bucket),
            Some(AllocFailure::Limit),
            "{over_bucket}"
        );
    }
}

/// `is_allocation_failure` against the messages the allocator builds, and
/// against strings that are not allocation failures. Needs no device.
#[cfg(test)]
mod alloc_failure_tests {
    use super::*;

    #[test]
    fn the_limit_texts_are_consistent() {
        assert!(ROUNDED_LIMIT_MESSAGE.contains(DEVICE_LIMIT_TEXT));
        assert!(request_limit_message(1).contains(REQUEST_LIMIT_TEXT));
    }

    /// `newBuffer` returning nil is the one refusal a test cannot drive
    /// without asking Metal for an absurd length, so its message is read
    /// from the helper `BufferPool::alloc` builds it with.
    #[test]
    fn every_message_the_allocator_builds_reads_as_its_class() {
        for n in [0usize, 1, 255, 256, 16_384, 1 << 30, isize::MAX as usize, usize::MAX] {
            assert_eq!(
                is_allocation_failure(&request_limit_message(n)),
                Some(AllocFailure::Limit),
                "{n}"
            );
            assert_eq!(
                is_allocation_failure(&new_buffer_failed_message(n)),
                Some(AllocFailure::Exhausted),
                "{n}"
            );
        }
        assert_eq!(is_allocation_failure(ROUNDED_LIMIT_MESSAGE), Some(AllocFailure::Limit));
    }

    /// A permanent refusal wins wherever its text sits; a string that is not
    /// exactly the allocator's `newBuffer(<digits>) failed` is not an allocation
    /// failure, so a poisoned runtime's message that quotes one is not retried.
    #[test]
    fn only_the_allocators_shapes_are_allocation_failures() {
        assert_eq!(
            is_allocation_failure("newBuffer(8) failed exceeds device limit"),
            Some(AllocFailure::Limit)
        );
        assert_eq!(
            is_allocation_failure("x exceeds host/device allocation limit y"),
            Some(AllocFailure::Limit)
        );
        for e in [
            "",
            "newBuffer failed",
            "newBuffer() failed",
            "newBuffer(-1) failed",
            "newBuffer(12) x (34) failed",
            " newBuffer(4096) failed",
            "newBuffer(4096) failed ",
            "newBuffer(\u{663}) failed",
            "pipeline 'x' not found",
            "bump arena exhausted: need 4 more bytes (cursor=0, cap=1)",
            "runtime is poisoned after encode/submit failure (newBuffer(1) failed); recreate it",
        ] {
            assert_eq!(is_allocation_failure(e), None, "{e:?}");
        }
    }
}

#[cfg(test)]
mod drop_wait_tests {
    use super::max_event_value;

    #[test]
    fn max_event_value_picks_the_largest_signal() {
        assert_eq!(max_event_value([].into_iter()), 0);
        assert_eq!(max_event_value([0, 4, 2, 9, 0, 7].into_iter()), 9);
        assert_eq!(max_event_value([u64::MAX, 1].into_iter()), u64::MAX);
    }
}

#[cfg(test)]
mod lifetime_event_tests {
    use super::*;

    #[test]
    fn a_lifetime_event_above_what_was_submitted_is_a_violation() {
        assert!(lifetime_event_violation(0, 0).is_none());
        assert!(lifetime_event_violation(7, 7).is_none());
        assert!(lifetime_event_violation(3, 7).is_none());
        let error = lifetime_event_violation(8, 7).expect("8 > 7 is dishonest");
        assert!(error.contains("lifetime event is at 8"), "{error}");
        assert!(error.contains("only submitted 7"), "{error}");
        assert!(lifetime_event_violation(u64::MAX, 0).is_some());
    }

    #[test]
    fn the_wait_budget_is_bounded() {
        let rt = GpuRuntime::new().unwrap();
        assert!(EVENT_WAIT_MS_RANGE.contains(&rt.event_wait_ms()));
        assert!(rt.set_event_wait_ms(0).is_err());
        assert!(rt.set_event_wait_ms(EVENT_WAIT_MS_RANGE.end() + 1).is_err());
        assert!(rt.set_event_wait_ms(u64::MAX).is_err());
        let before = rt.event_wait_ms();
        assert!(rt.set_event_wait_ms(0).is_err());
        assert_eq!(
            rt.event_wait_ms(),
            before,
            "a refused budget must not change the setting"
        );
        rt.set_event_wait_ms(1).unwrap();
        assert_eq!(rt.event_wait_ms(), 1);
        // Both ends of the range are accepted; one past either is not.
        rt.set_event_wait_ms(*EVENT_WAIT_MS_RANGE.end()).unwrap();
        assert_eq!(rt.event_wait_ms(), *EVENT_WAIT_MS_RANGE.end());
        assert!(rt.set_event_wait_ms(EVENT_WAIT_MS_RANGE.end() + 1).is_err());
        assert_eq!(rt.event_wait_ms(), *EVENT_WAIT_MS_RANGE.end());
        let message = rt.set_event_wait_ms(0).unwrap_err();
        assert!(message.contains('0'), "the refusal does not name the value: {message}");
    }

    #[test]
    fn a_signal_the_queue_never_made_poisons_before_anything_is_recycled() {
        let rt = GpuRuntime::new().unwrap();
        let submitted = rt.last_signaled_value();
        // The private event is out of reach of other crates; this is the
        // defense in depth should something inside the process still set it.
        rt.metal4.lifetime_event.setSignaledValue(submitted + 5);
        let error = rt.synchronize().unwrap_err();
        assert!(error.contains("lifetime event is at"), "unnamed error: {error}");
        assert!(rt.is_poisoned());
        let refused = rt.alloc_tensor_f32(&[4]).map(|_| ()).unwrap_err();
        assert!(
            refused.contains("lifetime event is at"),
            "the refusal lost the cause: {refused}"
        );
    }

    #[test]
    fn a_wait_that_runs_out_of_budget_names_itself_and_leaves_the_runtime_usable() {
        let rt = GpuRuntime::new().unwrap();
        rt.set_event_wait_ms(1).unwrap();
        // A commit that was submitted but whose signal has not landed.
        let value = rt.stage_submitted_commit_for_test();
        rt.metal4.allocators.lock().unwrap()[0].in_flight = value;

        let started = std::time::Instant::now();
        let error = rt.wait_all_allocators().unwrap_err();
        // Deadline: a 1 ms budget must return promptly, never hang the suite.
        assert!(
            started.elapsed() < std::time::Duration::from_secs(10),
            "a 1 ms budget took {:?}",
            started.elapsed()
        );
        assert!(GpuRuntime::is_event_wait_timeout(&error), "{error}");
        assert!(error.contains("waited 1 ms"), "{error}");
        assert!(error.contains(&format!("submitted {value}")), "{error}");
        assert!(error.contains(&format!("value {value}")), "{error}");
        assert!(error.contains("reached 0"), "{error}");
        rt.poison_on_failure(&error);
        assert!(!rt.is_poisoned(), "a slow wait must not brick the runtime");
        assert_eq!(
            rt.metal4.allocators.lock().unwrap()[0].in_flight,
            value,
            "the allocator was reset while its work was still outstanding"
        );

        // The work finishes: the same wait now completes and resets the slot.
        rt.set_event_wait_ms(1_000).unwrap();
        rt.metal4.lifetime_event.setSignaledValue(value);
        rt.wait_all_allocators().unwrap();
        assert_eq!(rt.metal4.allocators.lock().unwrap()[0].in_flight, 0);
        let t = rt.alloc_tensor_f32(&[4]).unwrap();
        drop(t);
        rt.synchronize().unwrap();
        assert!(!rt.is_poisoned());
    }

    /// An allocator slot whose lifetime event has not reached `in_flight`, so
    /// the next wait blocks until the budget.
    fn arm_unsignaled_wait(rt: &GpuRuntime) -> u64 {
        let value = rt.stage_submitted_commit_for_test();
        rt.metal4.allocators.lock().unwrap()[0].in_flight = value;
        value
    }

    #[test]
    fn three_consecutive_wait_timeouts_poison_the_runtime() {
        let rt = GpuRuntime::new().unwrap();
        rt.set_event_wait_ms(1).unwrap();
        let value = arm_unsignaled_wait(&rt);

        for _ in 0..2 {
            let error = rt.wait_all_allocators().unwrap_err();
            assert!(GpuRuntime::is_event_wait_timeout(&error), "{error}");
            assert!(!error.contains("DeviceLost"), "{error}");
            assert!(!rt.is_poisoned(), "a single slow wait must stay usable");
            rt.poison_on_failure(&error);
            assert!(!rt.is_poisoned(), "poison_on_failure still skips a budget error");
        }
        assert_eq!(rt.metal4.allocators.lock().unwrap()[0].in_flight, value);

        let started = std::time::Instant::now();
        let error = rt.wait_all_allocators().unwrap_err();
        assert!(
            started.elapsed() < std::time::Duration::from_secs(10),
            "the third 1 ms budget took {:?}",
            started.elapsed()
        );
        assert!(error.contains("DeviceLost"), "{error}");
        assert!(error.contains("3 consecutive"), "{error}");
        assert!(!GpuRuntime::is_event_wait_timeout(&error), "{error}");
        assert!(rt.is_poisoned());
        assert_eq!(
            rt.metal4.allocators.lock().unwrap()[0].in_flight,
            value,
            "the allocator was reset while its work was still outstanding"
        );

        // Sticky: a later wait does not spend another budget, and the first
        // cause is what later refusals name.
        let again = rt.wait_all_allocators().unwrap_err();
        assert!(again.contains("DeviceLost"), "{again}");
        assert!(rt.is_poisoned());
        assert_eq!(rt.metal4.allocators.lock().unwrap()[0].in_flight, value);
        let refused = rt.alloc_tensor_f32(&[4]).map(|_| ()).unwrap_err();
        assert!(refused.contains("DeviceLost"), "the refusal lost the cause: {refused}");
        // The wait was never a submitted command buffer. Signal the event so
        // drop can release the allocator instead of leaking it.
        rt.set_event_wait_ms(1_000).unwrap();
        rt.metal4.lifetime_event.setSignaledValue(value);
    }

    #[test]
    fn a_completed_wait_clears_the_timeout_streak() {
        let rt = GpuRuntime::new().unwrap();
        rt.set_event_wait_ms(1).unwrap();
        let value = arm_unsignaled_wait(&rt);
        let error = rt.wait_all_allocators().unwrap_err();
        assert!(GpuRuntime::is_event_wait_timeout(&error), "{error}");

        rt.set_event_wait_ms(1_000).unwrap();
        rt.metal4.lifetime_event.setSignaledValue(value);
        rt.wait_all_allocators().unwrap();
        assert!(!rt.is_poisoned());

        rt.set_event_wait_ms(1).unwrap();
        let value = arm_unsignaled_wait(&rt);
        for _ in 0..2 {
            let error = rt.wait_all_allocators().unwrap_err();
            assert!(GpuRuntime::is_event_wait_timeout(&error), "{error}");
            assert!(!rt.is_poisoned(), "the streak restarted after a completed wait");
        }
        rt.set_event_wait_ms(1_000).unwrap();
        rt.metal4.lifetime_event.setSignaledValue(value);
        rt.wait_all_allocators().unwrap();
        assert!(!rt.is_poisoned());
    }

    #[test]
    fn only_a_budget_error_is_recognised_as_one_and_other_failures_still_poison() {
        let rt = GpuRuntime::new().unwrap();
        assert!(!GpuRuntime::is_event_wait_timeout(
            "Metal 4 SharedEvent wait timed out (poison_as_shared_event_timeout_for_test)"
        ));
        rt.poison_on_failure("encode failed");
        assert!(rt.is_poisoned());
    }

    #[test]
    fn a_foreign_signal_on_the_handoff_event_moves_no_lifetime_decision() {
        let rt = GpuRuntime::new().unwrap();
        let submitted = rt.last_signaled_value();
        assert_eq!(rt.handoff_foreign_signal(), None);
        rt.shared_event().setSignaledValue(submitted + 1_000);
        assert_eq!(rt.handoff_foreign_signal(), Some(submitted + 1_000));
        // The lifetime event did not move, and a waiting commit still works.
        assert_eq!(rt.last_completed_value(), submitted);
        rt.synchronize().unwrap();
        assert!(!rt.is_poisoned());
    }
}

/// [`GpuRuntime::recycle_if_idle`]: a dropped buffer is taken by an
/// allocation only when no command buffer is open and the lifetime event has
/// reached everything submitted. The event is set by hand where a test needs
/// work "in flight" that no real command buffer could hold still.
#[cfg(test)]
mod alloc_recycle_tests {
    use super::*;

    const N: usize = 1 << 20;

    fn addr(b: &crate::tensor::GpuBuffer) -> usize {
        b.metal().contents().as_ptr() as usize
    }

    /// A commit is "submitted" (the event counter is past what the lifetime
    /// event has reached) and not finished.
    fn pretend_in_flight(rt: &GpuRuntime) -> u64 {
        rt.stage_submitted_commit_for_test()
    }

    #[test]
    fn a_buffer_dropped_after_a_wait_is_reused_by_the_next_allocation() {
        let rt = GpuRuntime::new().unwrap();
        rt.synchronize().unwrap();
        let first = rt.alloc_buffer(N).unwrap();
        let at = addr(&first);
        drop(first);
        assert_eq!(rt.pending_cold_recycle.lock().unwrap().len(), 1);
        let again = rt.alloc_buffer(N).unwrap();
        assert_eq!(addr(&again), at, "nothing committed, nothing in flight: it is free");
        assert!(rt.pending_cold_recycle.lock().unwrap().is_empty());
    }

    #[test]
    fn a_buffer_dropped_while_a_commit_is_in_flight_waits_for_the_lifetime_event() {
        let rt = GpuRuntime::new().unwrap();
        let submitted = pretend_in_flight(&rt);
        let first = rt.alloc_buffer(N).unwrap();
        let at = addr(&first);
        drop(first);

        let during = rt.alloc_buffer(N).unwrap();
        assert_ne!(addr(&during), at, "reused while the commit it may belong to is running");
        assert_eq!(rt.pending_cold_recycle.lock().unwrap().len(), 1, "released early");
        drop(during);
        let still = rt.alloc_buffer(N).unwrap();
        assert_ne!(addr(&still), at, "reused while the commit it may belong to is running");
        drop(still);

        // The GPU reaches the commit: the next allocation takes a dropped one.
        rt.metal4.lifetime_event.setSignaledValue(submitted);
        let after: Vec<_> = (0..3).map(|_| rt.alloc_buffer(N).unwrap()).collect();
        assert!(rt.pending_cold_recycle.lock().unwrap().is_empty());
        let seen: Vec<usize> = after.iter().map(addr).collect();
        assert!(
            seen.contains(&at),
            "the first buffer never came back: {seen:x?} (want {at:x})"
        );
    }

    /// A drop while the GPU has completed only part of what was submitted
    /// is not released by an allocation: the lifetime event has not caught up.
    #[test]
    fn a_partly_complete_event_releases_nothing_at_allocation() {
        let rt = GpuRuntime::new().unwrap();
        let first_commit = pretend_in_flight(&rt);
        let second_commit = pretend_in_flight(&rt);
        let first = rt.alloc_buffer(N).unwrap();
        drop(first);
        rt.metal4.lifetime_event.setSignaledValue(first_commit);
        let _during = rt.alloc_buffer(N).unwrap();
        assert_eq!(rt.pending_cold_recycle.lock().unwrap().len(), 1);
        rt.metal4.lifetime_event.setSignaledValue(second_commit);
        let _after = rt.alloc_buffer(N).unwrap();
        assert!(rt.pending_cold_recycle.lock().unwrap().is_empty());
    }

    /// Dropping and allocating under `active_m4` (the lock a commit or an
    /// encode step holds on this thread) neither deadlocks nor recycles.
    #[test]
    fn an_allocation_under_the_batch_lock_neither_blocks_nor_recycles() {
        let rt = GpuRuntime::new().unwrap();
        rt.synchronize().unwrap();
        let first = rt.alloc_buffer(N).unwrap();
        let at = addr(&first);
        let held = {
            let _batch = rt.active_m4.lock().unwrap();
            drop(first);
            let held = rt.alloc_buffer(N).unwrap();
            assert_ne!(addr(&held), at, "recycled under the batch lock");
            assert_eq!(rt.pending_cold_recycle.lock().unwrap().len(), 1);
            held
        };
        let free = rt.alloc_buffer(N).unwrap();
        assert_eq!(addr(&free), at, "not recycled once the lock is released");
        drop(held);
    }

    /// An open command buffer may bind the dropped buffer, even when the
    /// lifetime event has reached everything committed so far.
    #[test]
    fn an_open_command_buffer_blocks_the_recycle() {
        let rt = GpuRuntime::new().unwrap();
        rt.set_async_encode(true).unwrap();
        let first = rt.alloc_buffer(N).unwrap();
        let at = addr(&first);
        rt.with_binder(|_| Ok(())).unwrap();
        assert!(rt.active_m4.lock().unwrap().as_ref().is_some_and(|b| b.cb_open));
        drop(first);
        let during = rt.alloc_buffer(N).unwrap();
        assert_ne!(addr(&during), at, "reused while a command buffer is open");
        drop(during);
        rt.synchronize().unwrap();
        assert!(rt.pending_cold_recycle.lock().unwrap().is_empty());
        rt.set_async_encode(false).unwrap();
    }

    /// Hot storage retires at allocation too: its memory goes back to the
    /// device, not only after the next commit.
    #[test]
    fn a_dropped_hot_buffer_is_released_by_the_next_allocation() {
        let rt = GpuRuntime::new().unwrap();
        rt.synchronize().unwrap();
        let hot = rt.alloc_buffer_hot(64 << 20).unwrap();
        let held = rt.current_allocated_bytes();
        drop(hot);
        assert_eq!(rt.pending_retirement.lock().unwrap().len(), 1);
        let _small = rt.alloc_buffer(256).unwrap();
        assert!(rt.pending_retirement.lock().unwrap().is_empty());
        assert!(
            rt.current_allocated_bytes() + (64 << 20) <= held + (1 << 20),
            "the 64 MiB Hot buffer is still allocated"
        );
    }

    /// The recycle reads the lifetime event only through the checked read: a
    /// value the queue never signaled poisons the runtime and fails the
    /// allocation, rather than being taken as completion.
    #[test]
    fn a_dishonest_lifetime_event_fails_the_allocation_instead_of_releasing() {
        let rt = GpuRuntime::new().unwrap();
        let first = rt.alloc_buffer(N).unwrap();
        drop(first);
        let submitted = rt.last_signaled_value();
        rt.metal4.lifetime_event.setSignaledValue(submitted + 5);
        let error = rt.alloc_buffer(N).map(|_| ()).unwrap_err();
        assert!(error.contains("lifetime event is at"), "{error}");
        assert!(rt.is_poisoned());
        assert_eq!(rt.pending_cold_recycle.lock().unwrap().len(), 1);
    }
}

/// Test-only fault for the commit path, armed per thread and consumed once.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CommitFault {
    Err,
    Panic,
}

#[cfg(test)]
thread_local! {
    static COMMIT_FAULT: std::cell::Cell<Option<CommitFault>> = const { std::cell::Cell::new(None) };
    /// `endCommandBuffer` calls this thread's runtimes have made.
    static END_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The event value the last `GpuRuntime` drop on this thread decided to
    /// wait for (0 when it had nothing to wait for). The runtime is `!Send`, so
    /// its drop runs on the thread that reads this.
    static DROP_WAITED_FOR: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
use std::cell::Cell;

#[cfg(test)]
#[path = "pool_ledger_tests.rs"]
mod pool_ledger_tests;

/// A panic while one of the deferred-release queues is locked poisons its
/// mutex. The queue still holds its items, so a later push must still queue
/// the buffer: dropping it at once would free memory under in-flight work.
#[cfg(test)]
mod deferred_release_poison_tests {
    use super::*;

    fn poison<T>(queue: &Mutex<T>) {
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _held = queue.lock().unwrap();
            panic!("poisoning a deferred-release queue on purpose");
        }));
        assert!(unwound.is_err());
        assert!(queue.is_poisoned());
    }

    fn raw(rt: &GpuRuntime) -> Retained<ProtocolObject<dyn MTLBuffer>> {
        rt.device
            .newBufferWithLength_options(4096, MTLResourceOptions::StorageModeShared)
            .expect("buffer")
    }

    fn len<T>(queue: &Mutex<Vec<T>>) -> usize {
        queue.lock().unwrap_or_else(PoisonError::into_inner).len()
    }

    #[test]
    fn cold_recycle_survives_a_poisoned_queue() {
        let rt = GpuRuntime::new().unwrap();
        poison(&rt.pending_cold_recycle);
        rt.schedule_cold_recycle(raw(&rt), 4096);
        assert_eq!(len(&rt.pending_cold_recycle), 1, "buffer dropped instead of queued");
    }

    #[test]
    fn external_release_survives_a_poisoned_queue() {
        let rt = GpuRuntime::new().unwrap();
        poison(&rt.pending_external_release);
        rt.schedule_external_release(raw(&rt));
        assert_eq!(len(&rt.pending_external_release), 1, "buffer dropped instead of queued");
    }

    #[test]
    fn hot_retirement_survives_a_poisoned_queue() {
        let rt = GpuRuntime::new().unwrap();
        poison(&rt.pending_retirement);
        rt.schedule_hot_retirement(raw(&rt));
        assert_eq!(len(&rt.pending_retirement), 1, "buffer dropped instead of queued");
    }

    #[test]
    fn release_survives_a_poisoned_queue() {
        let rt = GpuRuntime::new().unwrap();
        poison(&rt.pending_release);
        let buffer = raw(&rt);
        rt.schedule_release(ProtocolObject::from_retained(buffer), false);
        assert_eq!(len(&rt.pending_release), 1, "allocation dropped instead of queued");
    }
}

#[cfg(test)]
#[test]
fn set_wired_fraction_refuses_a_poisoned_memory_info_lock() {
    let rt = GpuRuntime::new().expect("runtime");
    let before = rt.memory_info().wired_budget;
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _held = rt.memory_info.lock().unwrap();
        panic!("poisoning memory_info on purpose");
    }));
    assert!(unwound.is_err());
    let err = rt.set_wired_fraction(0.7).expect_err("poisoned lock must be an error");
    assert!(err.contains("poisoned"), "{err}");
    let budget = rt
        .memory_info
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .wired_budget;
    assert_eq!(budget, before);
    assert_ne!(budget, 0);
}
