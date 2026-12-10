//! Metal 4 bind + dispatch helpers.
//!
//! [`Binder`] targets the Metal 4 argument table + const arena. Call sites use
//! `set_*` / `bind_*` sugar; [`GpuRuntime::with_binder`] opens the command
//! buffer encoder.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTL4ArgumentTable, MTL4CommandEncoder, MTL4ComputeCommandEncoder, MTL4VisibilityOptions, MTLAllocation, MTLBuffer,
    MTLComputePipelineState, MTLIndirectCommandBuffer, MTLResidencySet, MTLResourceID, MTLSize, MTLStages,
};

use crate::runtime::{mtl_size, GpuRuntime};
use crate::shared_buf::{GpuRole, SharedAlloc};
use crate::tensor::{GpuBuffer, Tensor};

/// The const arena's host pointer, GPU address and length.
///
/// The arena is one `StorageModeShared` buffer created with the runtime and
/// never replaced, so all three are fixed. Reading them once at init saves
/// three Objective-C property sends on every scalar bind.
#[derive(Clone, Copy)]
pub(crate) struct ConstArena {
    base: std::ptr::NonNull<u8>,
    gpu: u64,
    len: usize,
}

impl ConstArena {
    pub(crate) fn new(buffer: &ProtocolObject<dyn MTLBuffer>) -> Self {
        Self {
            base: buffer.contents().cast::<u8>(),
            gpu: buffer.gpuAddress(),
            len: buffer.length(),
        }
    }
}

/// Metal 4 compute binder (argument table + const arena).
///
/// # Raw-kernel escape hatch
/// A `Binder` runs any pipeline over any buffers it is given, and the scalars
/// it binds (`bind_u32`, `bind_f32`, `bind_bytes`) are not checked against the
/// extents of the buffers a kernel indexes with them. So safe code that
/// reaches [`crate::runtime::GpuRuntime::with_binder`] can still make a kernel
/// read or write past a buffer by binding a bad count. This is the deliberate
/// raw-kernel layer; the checked, typed entry points live in [`crate::nn`]
/// (see its `*_with_scalars` notes). What the `Binder` does guarantee: buffer
/// and tensor binds are ownership- and bounds-checked, and the operations that
/// take a raw address ([`Self::bind_addr`], [`Self::bind_resource_id`]) are
/// `unsafe`.
pub struct Binder<'a> {
    runtime: &'a GpuRuntime,
    error: Option<String>,
    max_buffers: usize,
    max_threads: Option<usize>,
    enc: &'a ProtocolObject<dyn MTL4ComputeCommandEncoder>,
    table: &'a ProtocolObject<dyn MTL4ArgumentTable>,
    const_arena: ConstArena,
    const_cursor: &'a mut usize,
    /// Last pipeline set (Retained) for DecodeIcb capture.
    last_pipeline: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    /// A2: latch `setArgumentTable` once per binder scope (table is persistent).
    arg_table_latched: bool,
    /// Pointer identity of the last adopted / latched argument table (skip redundant
    /// `setArgumentTable` when the same table is reused across tape cmds).
    last_arg_table_ptr: Option<usize>,
    /// Auto-barrier mode latched for this binder scope. Reading the global once
    /// at construction keeps every dispatch and explicit-barrier decision in one
    /// scope consistent even if another thread changes the flag mid-encode.
    skip_auto_barriers: bool,
    /// An unbarriered dispatch sits behind the encoder's current point — from
    /// an earlier scope on the same encoder, or from this one in hazard mode.
    /// The next dispatch emits a barrier first and an explicit [`Self::barrier`]
    /// clears it, so cross-scope producer→consumer edges are ordered without
    /// every caller knowing the graph. The runtime carries the flag from one
    /// scope to the next.
    hazard_pending: bool,
    /// Per-dispatch GPU stamps are armed for the open command buffer
    /// ([`crate::dispatch_stamps`]). Latched at construction, like
    /// `skip_auto_barriers`.
    stamps_on: bool,
    /// Address of the pipeline last set, for stamp tagging (only kept when `stamps_on`).
    stamp_pipeline: usize,
}

impl<'a> Binder<'a> {
    pub(crate) fn finish(&self) -> Result<(), String> {
        match &self.error {
            Some(e) => Err(e.clone()),
            None => Ok(()),
        }
    }
    pub(crate) fn fail(&mut self, message: impl Into<String>) {
        if self.error.is_none() {
            self.error = Some(message.into());
        }
    }
    /// The runtime whose argument table and residency set this binds into.
    #[cfg(feature = "quant-prep")]
    pub(crate) fn runtime(&self) -> &GpuRuntime {
        self.runtime
    }
    fn valid_index(&mut self, index: usize) -> bool {
        if index >= self.max_buffers {
            self.fail("argument-table buffer index out of range");
        }
        self.error.is_none()
    }
    fn write_constants(&mut self, bytes: &[u8]) -> u64 {
        if self.error.is_some() {
            return 0;
        }
        let start = self.const_cursor.checked_add(15).map(|n| n & !15);
        let end = start.and_then(|n| n.checked_add(bytes.len().max(4)));
        let (Some(start), Some(end)) = (start, end) else {
            self.fail("constant arena offset overflow");
            return 0;
        };
        if bytes.is_empty() {
            self.fail("constant arena: empty payload");
            return 0;
        }
        if end > self.const_arena.len {
            self.fail(format!(
                "constant arena exhausted: {} bytes at offset {start} overrun its {} bytes",
                bytes.len(),
                self.const_arena.len
            ));
            return 0;
        }
        // SAFETY: checked the entire destination range before writing; the
        // arena buffer lives as long as the runtime that lent this binder.
        unsafe {
            let dst = self.const_arena.base.as_ptr().add(start);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
            // Only a sub-4-byte payload leaves part of its slot uncovered.
            if bytes.len() < 4 {
                std::ptr::write_bytes(dst.add(bytes.len()), 0, 4 - bytes.len());
            }
        }
        *self.const_cursor = end;
        self.const_arena.gpu + start as u64
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        enc: &'a ProtocolObject<dyn MTL4ComputeCommandEncoder>,
        table: &'a ProtocolObject<dyn MTL4ArgumentTable>,
        const_arena: ConstArena,
        const_cursor: &'a mut usize,
        skip_auto_barriers: bool,
        hazard_pending: bool,
        max_buffers: usize,
        runtime: &'a GpuRuntime,
    ) -> Self {
        Self {
            runtime,
            error: None,
            max_buffers,
            max_threads: None,
            enc,
            table,
            const_arena,
            const_cursor,
            last_pipeline: None,
            arg_table_latched: false,
            last_arg_table_ptr: None,
            skip_auto_barriers,
            hazard_pending,
            stamps_on: runtime.dispatch_stamps_armed(),
            stamp_pipeline: 0,
        }
    }

    /// True when this scope skips the per-dispatch auto barrier, so packed
    /// multi-dispatch ops must insert [`Self::barrier`] at their RAW edges.
    /// Call sites must use this rather than re-reading the global flag — the
    /// two can disagree while another thread toggles the flag.
    #[inline]
    pub fn needs_explicit_barriers(&self) -> bool {
        self.skip_auto_barriers
    }

    /// Whether an unbarriered producer still sits on this encoder.
    #[inline]
    pub(crate) fn hazard_pending(&self) -> bool {
        self.hazard_pending
    }

    /// Latch the persistent argument table onto the encoder (idempotent).
    ///
    /// No-op when any table is already latched (including a prebuilt table
    /// adopted via [`Self::adopt_argument_table`]) — do not overwrite.
    #[inline]
    pub fn latch_argument_table(&mut self) {
        if self.arg_table_latched {
            return;
        }
        self.enc.setArgumentTable(Some(self.table));
        self.arg_table_latched = true;
        self.last_arg_table_ptr = Some(self.table as *const _ as usize);
    }

    /// Switch the encoder to a prebuilt argument table (DecodeIcb tape path).
    ///
    /// Marks the binder as latched so [`Self::dispatch`] will not overwrite with
    /// the runtime's persistent table. Returns `true` when a Metal
    /// `setArgumentTable` call was issued; `false` when the encoder already
    /// held this same table (pointer identity — A2 v0.5.7 sticky adopt).
    #[inline]
    pub fn adopt_argument_table(&mut self, table: &ProtocolObject<dyn MTL4ArgumentTable>) -> bool {
        let ptr = table as *const _ as usize;
        if self.arg_table_latched && self.last_arg_table_ptr == Some(ptr) {
            return false;
        }
        self.enc.setArgumentTable(Some(table));
        self.arg_table_latched = true;
        self.last_arg_table_ptr = Some(ptr);
        true
    }

    /// Copy bytes into the const arena; return the GPU address.
    ///
    /// Does **not** call `setAddress` or capture — used when writing into a
    /// prebuilt per-command argument table (Immediate residual only).
    ///
    /// Crate-private: the returned address is only valid until the next
    /// const-arena rewind, so handing it to safe out-of-crate code would let
    /// it bind a dangling address.
    pub(crate) fn materialize_bytes(&mut self, bytes: &[u8]) -> u64 {
        self.write_constants(bytes)
    }

    pub fn set_pipeline(&mut self, pipeline: &ProtocolObject<dyn MTLComputePipelineState>) {
        if self.error.is_some() {
            return;
        }
        self.max_threads = Some(pipeline.maxTotalThreadsPerThreadgroup());
        self.enc.setComputePipelineState(pipeline);
        if self.stamps_on {
            self.stamp_pipeline = pipeline as *const ProtocolObject<dyn MTLComputePipelineState> as *const () as usize;
        }
        if crate::decode_icb::decode_icb_capture_active() {
            // Retain via pipeline cache clone path: callers pass cache Retained refs.
            // We re-lookup is unavailable here — store a raw retain if possible.
            // SAFETY: pipeline is a live Objective-C object retained by the caller
            // for the duration of with_binder; we retain an extra ref for the tape.
            let retained = unsafe { Retained::retain(pipeline as *const _ as *mut _).expect("retain pipeline") };
            self.last_pipeline = Some(retained);
            if let Some(ref p) = self.last_pipeline {
                crate::decode_icb::capture_note_pipeline(p.clone());
            }
        }
    }

    /// Bind a raw `MTLBuffer`. Owned buffers go through [`Self::bind_owned`];
    /// only tests bind a bare buffer, so this is test-only.
    #[cfg(test)]
    pub(crate) fn bind_buf(&mut self, buf: &ProtocolObject<dyn MTLBuffer>, offset: usize, index: usize) {
        if !self.valid_index(index) {
            return;
        }
        if offset >= buf.length() {
            self.fail("buffer binding offset out of bounds");
            return;
        }
        let Some(addr) = buf.gpuAddress().checked_add(offset as u64) else {
            self.fail("GPU address overflow");
            return;
        };
        // A raw `MTLBuffer` carries no owning `GpuBuffer`, so there is nothing
        // for the capture tape to record or to pin. Mark the tape incomplete
        // instead of letting it silently omit the operand.
        crate::decode_icb::capture_note_unrecordable_bind();
        // SAFETY: `addr` is `buf`'s own GPU address plus an offset checked
        // against `buf.length()` above; test-only, and the caller holds `buf`.
        unsafe { self.bind_addr(addr, index) };
    }

    /// Bind a precomputed GPU address (DecodeIcb tape replay bind-tax cut).
    ///
    /// # Safety
    /// `gpu_addr` must be the GPU address of memory that stays live and
    /// resident until the command buffer being encoded completes, and the
    /// kernel must stay inside that allocation for every access it makes
    /// through it. Nothing here checks ownership, bounds or residency, and
    /// MTL4 command buffers do not retain what they bind. Prefer
    /// [`Self::bind_gpu_buf`] / [`Self::bind_tensor`], which check all three.
    ///
    /// Safe code cannot call it:
    ///
    /// ```compile_fail
    /// fn forge(b: &mut tessl::dispatch::Binder<'_>) {
    ///     b.bind_addr(0xdead_beef, 0);
    /// }
    /// ```
    #[inline]
    pub unsafe fn bind_addr(&mut self, gpu_addr: u64, index: usize) {
        if !self.valid_index(index) {
            return;
        }
        if gpu_addr == 0 {
            self.fail("null GPU address");
            return;
        }
        unsafe {
            self.table.setAddress_atIndex(gpu_addr, index);
        }
    }

    pub fn bind_tensor(&mut self, t: &Tensor, index: usize) {
        if let Err(e) = t.validate() {
            self.fail(e);
            return;
        }
        if !std::ptr::eq(t.runtime().as_ref(), self.runtime) {
            self.fail("tensor belongs to another runtime");
            return;
        }
        // `validate` has already held the view inside the buffer's logical
        // window, so `bind_owned`'s offset check cannot fire here.
        self.bind_owned(&t.buffer, t.byte_offset, GpuRole::Write, index);
    }

    pub fn bind_gpu_buf(&mut self, b: &GpuBuffer, index: usize) {
        self.bind_gpu_buf_offset(b, 0, index);
    }

    /// Bind an owned buffer at a byte offset and retain that exact bind in an
    /// active DecodeIcb capture.
    pub fn bind_gpu_buf_offset(&mut self, b: &GpuBuffer, byte_offset: usize, index: usize) {
        if !b.belongs_to(self.runtime) {
            self.fail("buffer belongs to another runtime");
            return;
        }
        self.bind_owned(b, byte_offset, GpuRole::Write, index);
    }

    /// Bind a [`SharedAlloc`] the kernel only reads. Stamps the buffer's
    /// `last_use` with the commit that will carry this command, so a host write
    /// lease waits for it; host read leases are unaffected and may stay live.
    /// Refused (like every binder error, poisoning the runtime) while a host
    /// write lease is live, and during a DecodeIcb capture. See
    /// [`crate::shared_buf`].
    pub fn bind_shared_ro(&mut self, s: &SharedAlloc, index: usize) {
        self.bind_shared(s, GpuRole::Read, index);
    }

    /// Bind a [`SharedAlloc`] the kernel writes. Stamps `last_use` and
    /// `last_write`, so host read and write leases both wait for this command.
    /// Refused while any host lease is live, and during a DecodeIcb capture.
    /// [`crate::shared_buf::SharedBuf::check_gpu_access`] asks first without
    /// poisoning.
    pub fn bind_shared_rw(&mut self, s: &SharedAlloc, index: usize) {
        self.bind_shared(s, GpuRole::Write, index);
    }

    fn bind_shared(&mut self, s: &SharedAlloc, role: GpuRole, index: usize) {
        let gpu = s.gpu_buffer();
        if !gpu.belongs_to(self.runtime) {
            self.fail("buffer belongs to another runtime");
            return;
        }
        self.bind_owned(gpu, 0, role, index);
    }

    /// Bind an owned buffer (runtime identity already checked) and record it
    /// on an active DecodeIcb capture.
    ///
    /// The one place every owned bind passes, so the one place the fence is
    /// stamped and checked. When the buffer carries a fence (it backs a
    /// [`crate::shared_buf::SharedBuf`]) the bind stamps it with the commit
    /// that will carry this command, then checks it against the live host
    /// leases, in that order and both sequentially consistent: a conflicting
    /// lease refuses the bind. `role` says how the command uses the buffer;
    /// `bind_gpu_buf*` and `bind_tensor` carry none and pass
    /// [`GpuRole::Write`], the conservative reading. A fenced buffer is also
    /// refused during a DecodeIcb capture, because a replayed tape runs no
    /// binder and would skip the stamp. A buffer with no fence pays one load.
    ///
    /// Unlike `bind_buf` this sends no Objective-C messages: the GPU
    /// address is cached on the buffer, and the logical `nbytes` bound implies
    /// the physical one (`nbytes <= length()` for every pooled and wrapped
    /// buffer). It also does not mark the capture incomplete. Routing owned
    /// binds through `bind_buf` used to count every one of them as
    /// unrecordable, so every captured tape reported itself incomplete.
    fn bind_owned(&mut self, b: &GpuBuffer, byte_offset: usize, role: GpuRole, index: usize) {
        if !self.valid_index(index) {
            return;
        }
        if byte_offset >= b.nbytes() {
            self.fail("owned buffer binding offset out of logical bounds");
            return;
        }
        let Some(addr) = b.gpu_address().checked_add(byte_offset as u64) else {
            self.fail("GPU address overflow");
            return;
        };
        if let Some(fence) = b.inner.fence() {
            if crate::decode_icb::decode_icb_capture_active() {
                self.fail(
                    "a bind of a SharedBuf-backed buffer is refused during an ICB capture: \
                     a replayed tape would skip its fence stamp",
                );
                return;
            }
            if let Err(e) = fence.stamp_gpu(self.runtime.pending_commit_value(), role) {
                self.fail(e.to_string());
                return;
            }
        }
        // SAFETY: `addr` is `b`'s own GPU address plus an offset checked against
        // `b.nbytes()` above; the caller's `&GpuBuffer` pins the allocation and
        // the runtime's residency set covers it for the command buffer.
        unsafe { self.bind_addr(addr, index) };
        if crate::decode_icb::decode_icb_capture_active() {
            crate::decode_icb::capture_note_bind(index, b, byte_offset);
        }
    }

    /// Bind an `MTLResourceID` (e.g. a `GpuTensor` from the `quant-prep`
    /// feature's `mtl_tensor` module) at a buffer index.
    ///
    /// # Safety
    /// `index` must be within the argument table's buffer bind count.
    /// # Safety
    ///
    /// `resource_id` must name a resource that stays alive and resident for the
    /// duration of the encode. That is the caller's to guarantee and cannot be
    /// checked here, which is why this stays `unsafe`.
    ///
    /// The range of `index` is *not* the caller's problem any more: it is
    /// checked below. It used to be part of this contract while
    /// `Binder::max_buffers` was private, so an out-of-crate caller had no way
    /// to satisfy it — and an out-of-range index reached
    /// `setResource:atBufferIndex:` on a 31-slot table. Probed directly: index
    /// 31 passed through silently, `usize::MAX` took the process down with
    /// SIGSEGV. Checking here fixes the class at the one place every caller
    /// goes through.
    pub unsafe fn bind_resource_id(&mut self, resource_id: MTLResourceID, index: usize) {
        if !self.valid_index(index) {
            return;
        }
        // A bare `MTLResourceID` carries no owning handle, so a
        // capture that contains one cannot be replayed faithfully.
        crate::decode_icb::capture_note_unrecordable_bind();
        unsafe {
            self.table.setResource_atBufferIndex(resource_id, index as _);
        }
    }

    /// Bind raw bytes into the const arena; returns the GPU address written.
    pub fn bind_bytes(&mut self, bytes: &[u8], index: usize) -> u64 {
        if !self.valid_index(index) {
            return 0;
        }
        let addr = self.write_constants(bytes);
        if self.error.is_some() {
            return 0;
        }
        // SAFETY: `addr` was just returned by `write_constants`, which checked
        // the whole payload against the runtime-owned const arena, and the
        // arena is not rewound while this binder is encoding.
        unsafe { self.bind_addr(addr, index) };
        if crate::decode_icb::decode_icb_capture_active() {
            crate::decode_icb::capture_note_immediate(index, bytes);
        }
        addr
    }

    pub fn bind_u32(&mut self, v: u32, index: usize) {
        self.bind_bytes(&v.to_ne_bytes(), index);
    }

    pub fn bind_f32(&mut self, v: f32, index: usize) {
        self.bind_bytes(&v.to_ne_bytes(), index);
    }

    /// Dynamic threadgroup memory (`threadgroup T *ptr [[threadgroup(index)]]`).
    pub fn set_threadgroup_memory(&mut self, index: usize, length: usize) {
        // Same slot space as the buffer binds, and previously unchecked while
        // every `bind_*` validated. An out-of-range index reached Metal
        // directly.
        if !self.valid_index(index) {
            return;
        }
        // SAFETY: `index` is within the argument table's bind count, checked
        // immediately above; `length` is a byte count Metal validates against
        // the device's threadgroup memory limit; and `self.enc` is a live
        // encoder for the duration of the borrow.
        unsafe {
            self.enc.setThreadgroupMemoryLength_atIndex(length as _, index as _);
        }
        if crate::decode_icb::decode_icb_capture_active() {
            crate::decode_icb::capture_note_tg_mem(index, length);
        }
    }

    /// Dispatch threadgroups. Optionally inserts a Dispatch→Dispatch Device
    /// barrier after the dispatch (default on; skip via
    /// `METAL_RUNTIME_HAZARD_BARRIERS=1`). Packed multi-dispatch ops that need
    /// RAW/WAR still call [`Self::barrier`] explicitly.
    pub fn dispatch(&mut self, threadgroups: MTLSize, threads_per_tg: MTLSize) {
        if self.error.is_some() {
            return;
        }
        if let Err(message) = validate_dispatch_geometry(threadgroups, threads_per_tg, self.max_threads) {
            self.fail(message);
            return;
        }

        if self.hazard_pending {
            // A producer with no barrier after it precedes this dispatch on the
            // encoder (hazard mode, possibly from an earlier scope). Order it now.
            self.barrier();
        }
        self.latch_argument_table();
        self.enc
            .dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
        crate::infer_trace::on_dispatch();
        if self.stamps_on {
            self.runtime.stamp_after_dispatch(self.enc, self.stamp_pipeline);
        }
        self.hazard_pending = self.skip_auto_barriers;
        if crate::decode_icb::decode_icb_capture_active() {
            crate::decode_icb::capture_note_dispatch(threadgroups, threads_per_tg);
        }
        if !self.skip_auto_barriers {
            self.enc
                .barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
                    MTLStages::Dispatch,
                    MTLStages::Dispatch,
                    MTL4VisibilityOptions::Device,
                );
            crate::infer_trace::on_barrier();
            if self.stamps_on {
                self.runtime.stamp_note_barrier();
            }
            // Freeze always-on auto-barrier into the DecodeIcb tape.
            if crate::decode_icb::decode_icb_capture_active() {
                crate::decode_icb::capture_note_barrier();
            }
        }
    }

    /// Drop the pending hazard barrier: the dispatch just encoded needs no
    /// barrier before the next one. Only for a caller that already knows the
    /// edge, such as tape replay between two commands whose capture recorded no
    /// barrier; otherwise the next dispatch orders it, as it must.
    pub(crate) fn forgo_pending_barrier(&mut self) {
        self.hazard_pending = false;
    }

    /// Explicit producer→consumer barrier inside a packed encoder
    /// (Dispatch→Dispatch Device).
    pub fn barrier(&mut self) {
        if self.error.is_some() {
            return;
        }
        self.enc
            .barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
                MTLStages::Dispatch,
                MTLStages::Dispatch,
                MTL4VisibilityOptions::Device,
            );
        crate::infer_trace::on_barrier();
        if self.stamps_on {
            self.runtime.stamp_note_barrier();
        }
        self.hazard_pending = false;
        // Shipping hazard skip-auto: RAW edges land here — capture for tape replay.
        if crate::decode_icb::decode_icb_capture_active() {
            crate::decode_icb::capture_note_barrier();
        }
    }

    /// Execute a pre-encoded compute [`MTLIndirectCommandBuffer`] range.
    ///
    /// When `inherit_arg_table` is true, latches the current MTL4 argument table
    /// so `inheritBuffers=true` ICB cmds see host binds. The classic
    /// smoke bridge (`inheritBuffers=false` + `setKernelBuffer`) passes false —
    /// no `setArgumentTable` traffic.
    pub fn execute_icb(&mut self, icb: &ProtocolObject<dyn MTLIndirectCommandBuffer>, start: u64, count: u64) {
        self.execute_icb_ex(icb, start, count, true);
    }

    /// Like [`Self::execute_icb`] with explicit inherit-table control.
    pub fn execute_icb_ex(
        &mut self,
        icb: &ProtocolObject<dyn MTLIndirectCommandBuffer>,
        start: u64,
        count: u64,
        inherit_arg_table: bool,
    ) {
        // Do not encode over a poisoned binder: a prior failure means the
        // argument table is not in the state this range assumes.
        if self.error.is_some() {
            return;
        }
        // A range past the end of the ICB is caller data, not a Metal detail.
        // `executeCommandsInBuffer` with an out-of-range range is undefined,
        // and `start`/`count` reach here straight from the caller.
        // The same validation `optimize_icb` applies, so the two ICB entry
        // points agree on what a range is (an empty one is refused).
        if let Err(error) = validate_icb_range(icb.size(), start, count) {
            self.fail(format!("ICB execute {error}"));
            return;
        }
        // MTL4 command buffers do not retain the ICB, and this borrow ends with
        // the call. Residency is what keeps it valid and alive until the batch
        // completes (the set holds a strong reference), so an unregistered ICB
        // is refused here as `optimize_icb` refuses it.
        let allocation = ProtocolObject::<dyn MTLAllocation>::from_ref(icb);
        if !self.runtime.metal4.residency.containsAllocation(allocation) {
            self.fail("indirect command buffer is not registered with this runtime's residency set");
            return;
        }
        let range = NSRange {
            location: start as _,
            length: count as _,
        };
        if inherit_arg_table {
            // Latch so ICB `inheritBuffers=true` sees MTL4 binds.
            self.latch_argument_table();
        }
        if self.hazard_pending {
            self.barrier();
        }
        // SAFETY: `range` is within `icb`'s command count, checked above; `icb`
        // outlives this call through the borrow; and the argument table has
        // been latched when the commands inherit it.
        unsafe {
            self.enc.executeCommandsInBuffer_withRange(icb, range);
        }
        crate::infer_trace::on_dispatch();
        if self.stamps_on {
            self.runtime.stamp_after_dispatch(self.enc, 0);
        }
        self.hazard_pending = self.skip_auto_barriers;
        if !self.skip_auto_barriers {
            self.enc
                .barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
                    MTLStages::Dispatch,
                    MTLStages::Dispatch,
                    MTL4VisibilityOptions::Device,
                );
            crate::infer_trace::on_barrier();
            if self.stamps_on {
                self.runtime.stamp_note_barrier();
            }
            if crate::decode_icb::decode_icb_capture_active() {
                crate::decode_icb::capture_note_barrier();
            }
        }
    }

    /// Optimize an ICB range after CPU-side encode (recommended once before reuse).
    pub fn optimize_icb(&mut self, icb: &ProtocolObject<dyn MTLIndirectCommandBuffer>, start: u64, count: u64) {
        if self.error.is_some() {
            return;
        }
        if let Err(error) = validate_icb_range(icb.size(), start, count) {
            self.fail(format!("ICB optimize {error}"));
            return;
        }
        let allocation = ProtocolObject::<dyn MTLAllocation>::from_ref(icb);
        if !self.runtime.metal4.residency.containsAllocation(allocation) {
            self.fail("indirect command buffer is not registered with this runtime's residency set");
            return;
        }
        let range = NSRange {
            location: start as _,
            length: count as _,
        };
        unsafe {
            self.enc.optimizeIndirectCommandBuffer_withRange(icb, range);
        }
    }
}

fn validate_icb_range(icb_len: usize, start: u64, count: u64) -> Result<(), String> {
    if count == 0 {
        return Err("range must contain at least one command".into());
    }
    let len = u64::try_from(icb_len).map_err(|_| "command count does not fit u64")?;
    if start.checked_add(count).is_none_or(|end| end > len) {
        return Err("range out of bounds".into());
    }
    Ok(())
}

// --- Free helpers (call-site sugar) -----------------------------------------

pub fn set_tensor(bnd: &mut Binder<'_>, t: &Tensor, index: usize) {
    bnd.bind_tensor(t, index);
}

pub fn set_gpu_buf(bnd: &mut Binder<'_>, buf: &GpuBuffer, index: usize) {
    bnd.bind_gpu_buf(buf, index);
}

/// Bind `buf` at a byte offset (slice / slot views without host round-trip).
pub fn set_gpu_buf_offset(bnd: &mut Binder<'_>, buf: &GpuBuffer, byte_offset: usize, index: usize) {
    bnd.bind_gpu_buf_offset(buf, byte_offset, index);
}

pub fn set_u32(bnd: &mut Binder<'_>, v: u32, index: usize) {
    bnd.bind_u32(v, index);
}

pub fn set_f32(bnd: &mut Binder<'_>, v: f32, index: usize) {
    bnd.bind_f32(v, index);
}

/// Dispatch `n` threads with automatic threadgroup sizing.
///
/// Callers bind `n as u32` for the kernels' `uint` element counts, so a count
/// past `u32::MAX` would silently wrap to a partial pass — reject it here at
/// the one seam every 1D op flows through.
pub fn dispatch_1d(
    rt: &GpuRuntime,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    n: usize,
    encode_bufs: impl FnOnce(&mut Binder<'_>),
) -> Result<(), String> {
    if n == 0 {
        return Ok(());
    }
    if n > u32::MAX as usize {
        return Err("1D dispatch exceeds uint indexing".into());
    }
    let width = pipeline.threadExecutionWidth();
    let tpt = width.min(n).max(1);
    let groups = n.div_ceil(tpt);
    rt.with_binder(|bnd| {
        bnd.set_pipeline(pipeline);
        encode_bufs(bnd);
        bnd.dispatch(mtl_size(groups, 1, 1), mtl_size(tpt, 1, 1));
        Ok(())
    })
}

/// 1D-over-x grid with `ny` rows of threadgroups.
pub fn dispatch_2d(
    rt: &GpuRuntime,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    nx: usize,
    ny: usize,
    encode_bufs: impl FnOnce(&mut Binder<'_>),
) -> Result<(), String> {
    if nx == 0 || ny == 0 {
        return Ok(());
    }
    if [nx, ny].iter().any(|&n| n > u32::MAX as usize) {
        return Err("dispatch extent exceeds uint indexing".into());
    }
    let width = pipeline.threadExecutionWidth();
    let tx = width.min(nx).max(1);
    let groups_x = nx.div_ceil(tx);
    rt.with_binder(|bnd| {
        bnd.set_pipeline(pipeline);
        encode_bufs(bnd);
        bnd.dispatch(mtl_size(groups_x, ny, 1), mtl_size(tx, 1, 1));
        Ok(())
    })
}

/// 1D-over-x grid with `ny` x `nz` planes of threadgroups.
pub fn dispatch_3d(
    rt: &GpuRuntime,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    nx: usize,
    ny: usize,
    nz: usize,
    encode_bufs: impl FnOnce(&mut Binder<'_>),
) -> Result<(), String> {
    if nx == 0 || ny == 0 || nz == 0 {
        return Ok(());
    }
    if [nx, ny, nz].iter().any(|&n| n > u32::MAX as usize) {
        return Err("dispatch extent exceeds uint indexing".into());
    }
    let width = pipeline.threadExecutionWidth();
    let tx = width.min(nx).max(1);
    let groups_x = nx.div_ceil(tx);
    rt.with_binder(|bnd| {
        bnd.set_pipeline(pipeline);
        encode_bufs(bnd);
        bnd.dispatch(mtl_size(groups_x, ny, nz), mtl_size(tx, 1, 1));
        Ok(())
    })
}

/// Validate the geometry common to direct and captured Metal dispatches.
///
/// Tessl's shader-side coordinates and element counts are `uint`, so each grid
/// dimension is intentionally capped at `u32::MAX` even though `MTLSize` uses
/// the wider host `NSUInteger` type.
pub(crate) fn validate_dispatch_geometry(
    threadgroups: MTLSize,
    threads_per_tg: MTLSize,
    max_threads: Option<usize>,
) -> Result<(), String> {
    let grid_ok = [threadgroups.width, threadgroups.height, threadgroups.depth]
        .iter()
        .all(|&n| n > 0 && n <= u32::MAX as usize);
    let lanes = threads_per_tg
        .width
        .checked_mul(threads_per_tg.height)
        .and_then(|n| n.checked_mul(threads_per_tg.depth));
    let threads_ok = lanes.zip(max_threads).is_some_and(|(n, max)| n > 0 && n <= max);
    if !grid_ok || !threads_ok {
        return Err("invalid dispatch geometry or missing pipeline".into());
    }
    Ok(())
}

/// Refuse `threads_per_tg` above what `pipeline` can run, naming the kernel,
/// the request and the limit. A fixed-size dispatch otherwise fails in
/// [`Binder::dispatch`] with text that names none of them.
pub(crate) fn check_threadgroup_limit(
    rt: &GpuRuntime,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    threads_per_tg: usize,
) -> Result<(), String> {
    let limit = pipeline.maxTotalThreadsPerThreadgroup();
    if threads_per_tg > limit {
        let name = rt
            .pipeline_name(pipeline)
            .unwrap_or_else(|| "<unnamed pipeline>".into());
        return Err(format!(
            "dispatch of '{name}': {threads_per_tg} threads per threadgroup exceeds the pipeline's \
             maxTotalThreadsPerThreadgroup {limit}"
        ));
    }
    Ok(())
}

/// 2D grid of threadgroups with fixed threads-per-threadgroup (FA-2 tiles).
pub fn dispatch_2d_tg(
    rt: &GpuRuntime,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    groups_x: usize,
    groups_y: usize,
    threads_per_tg: usize,
    encode_bufs: impl FnOnce(&mut Binder<'_>),
) -> Result<(), String> {
    if groups_x == 0 || groups_y == 0 || threads_per_tg == 0 {
        return Ok(());
    }
    check_threadgroup_limit(rt, pipeline, threads_per_tg)?;
    rt.with_binder(|bnd| {
        bnd.set_pipeline(pipeline);
        encode_bufs(bnd);
        bnd.dispatch(mtl_size(groups_x, groups_y, 1), mtl_size(threads_per_tg, 1, 1));
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binder_path_copy_via_dispatch_1d() {
        let rt = GpuRuntime::new().expect("runtime");
        let n = 32usize;
        let src = rt.alloc_buffer(n * 4).unwrap();
        let dst = rt.alloc_buffer(n * 4).unwrap();
        unsafe {
            let p = src.metal().contents().as_ptr() as *mut f32;
            for i in 0..n {
                *p.add(i) = (i as f32) * 2.0;
            }
        }
        let pipe = rt.pipeline("copy_f32").unwrap();
        dispatch_1d(&rt, &pipe, n, |bnd| {
            set_gpu_buf(bnd, &src, 0);
            set_gpu_buf(bnd, &dst, 1);
            set_u32(bnd, n as u32, 2);
        })
        .unwrap();
        rt.synchronize().unwrap();
        let out = unsafe { std::slice::from_raw_parts(dst.metal().contents().as_ptr() as *const f32, n) };
        for (i, v) in out.iter().take(n).enumerate() {
            assert_eq!(*v, (i as f32) * 2.0);
        }
    }

    #[test]
    fn dispatch_1d_rejects_u32_overflow_before_encoding() {
        let rt = GpuRuntime::new().expect("runtime");
        let pipe = rt.pipeline("copy_f32").unwrap();
        rt.take_dispatch_count();
        let result = dispatch_1d(&rt, &pipe, u32::MAX as usize + 1, |_| {
            panic!("encode closure must not run for an oversized dispatch");
        });
        assert!(result.is_err(), "oversized dispatch_1d accepted");
        assert_eq!(rt.take_dispatch_count(), 0);
    }
}

#[cfg(test)]
mod audit_tests {
    use super::*;

    /// `Binder::dispatch` and `validate_dispatch_geometry` must accept and
    /// reject the same geometries with the same message.
    #[test]
    fn binder_dispatch_and_validator_agree_on_geometry() {
        let big = u32::MAX as usize + 1;
        let one = mtl_size(1, 1, 1);
        let cases = [
            (one, one),
            (mtl_size(0, 1, 1), one),
            (mtl_size(1, 0, 1), one),
            (mtl_size(1, 1, 0), one),
            (mtl_size(big, 1, 1), one),
            (mtl_size(1, big, 1), one),
            (mtl_size(1, 1, big), one),
            (one, mtl_size(0, 1, 1)),
            (one, mtl_size(1, 0, 1)),
            (one, mtl_size(1, 1, 0)),
            (one, mtl_size(usize::MAX, 2, 1)),
            (one, mtl_size(1 << 20, 1 << 20, 1)),
        ];
        for (i, (groups, threads)) in cases.into_iter().enumerate() {
            let rt = GpuRuntime::new().expect("runtime");
            let pipe = rt.pipeline("copy_f32").unwrap();
            let max = pipe.maxTotalThreadsPerThreadgroup();
            let want = validate_dispatch_geometry(groups, threads, Some(max));
            let got = rt.with_binder(|bnd| {
                bnd.set_pipeline(&pipe);
                bnd.dispatch(groups, threads);
                Ok(())
            });
            assert_eq!(got.is_err(), want.is_err(), "case {i}: accept/reject differ");
            if let (Err(g), Err(w)) = (&got, &want) {
                assert!(g.contains(w.as_str()), "case {i}: {g:?} vs {w:?}");
            }
        }
        // No pipeline bound: both refuse with the same text.
        let rt = GpuRuntime::new().expect("runtime");
        let want = validate_dispatch_geometry(one, one, None).unwrap_err();
        let got = rt
            .with_binder(|bnd| {
                bnd.dispatch(one, one);
                Ok(())
            })
            .unwrap_err();
        assert!(got.contains(want.as_str()), "{got:?} vs {want:?}");
    }

    #[test]
    fn binder_rejects_foreign_runtime_storage() {
        let rt = GpuRuntime::new().unwrap();
        let other = GpuRuntime::new().unwrap();
        let t = other.alloc_tensor_f32(&[4]).unwrap();
        let map = t.buffer.contents_f32();
        assert!(rt
            .with_binder(|b| {
                b.bind_tensor(&t, 0);
                Ok(())
            })
            .is_err());
        assert_eq!(map[0], 0.0);
    }

    #[test]
    fn oversized_constants_return_error_instead_of_panicking() {
        let rt = GpuRuntime::new().unwrap();
        let bytes = vec![0u8; rt.metal4.const_staging.length() + 1];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            rt.with_binder(|b| {
                b.bind_bytes(&bytes, 0);
                Ok(())
            })
        }));
        assert!(result.is_ok(), "Result API panicked on full arena");
        let err = result.unwrap().unwrap_err();
        assert!(
            err.contains("constant arena exhausted") && err.contains(&bytes.len().to_string()),
            "{err}"
        );

        // An empty payload is its own error, not reported as an exhausted arena.
        let rt = GpuRuntime::new().unwrap();
        let err = rt
            .with_binder(|b| {
                b.bind_bytes(&[], 0);
                Ok(())
            })
            .unwrap_err();
        assert!(err.contains("empty payload") && !err.contains("exhausted"), "{err}");
    }
    #[test]
    fn binder_rejects_bad_view_without_a_dispatch() {
        let rt = GpuRuntime::new().unwrap();
        let mut t = rt.alloc_tensor_f32(&[4]).unwrap();
        t.byte_offset = usize::MAX;
        assert!(rt
            .with_binder(|b| {
                b.bind_tensor(&t, 0);
                Ok(())
            })
            .is_err());
    }

    fn one_command_icb(rt: &GpuRuntime) -> Retained<ProtocolObject<dyn objc2_metal::MTLIndirectCommandBuffer>> {
        use objc2_metal::{MTLDevice, MTLIndirectCommandBufferDescriptor, MTLIndirectCommandType, MTLResourceOptions};
        let desc = MTLIndirectCommandBufferDescriptor::new();
        desc.setCommandTypes(MTLIndirectCommandType::ConcurrentDispatch);
        desc.setInheritBuffers(true);
        desc.setInheritPipelineState(false);
        desc.setMaxKernelBufferBindCount(0);
        // SAFETY: a valid descriptor and a non-zero command count.
        unsafe {
            rt.device
                .newIndirectCommandBufferWithDescriptor_maxCommandCount_options(
                    &desc,
                    1,
                    MTLResourceOptions::StorageModeShared,
                )
        }
        .expect("newIndirectCommandBuffer")
    }

    /// `execute_icb` is safe and borrows the ICB only for the call, while MTL4
    /// command buffers do not retain what they reference. It now requires the
    /// ICB to be in the runtime's residency set, as `optimize_icb` already did:
    /// a non-resident ICB is not valid to execute on MTL4, and membership is
    /// what keeps it alive until the batch completes (next test). Before, an
    /// unregistered ICB was encoded, and one the caller dropped before
    /// `synchronize` was a GPU use-after-free.
    #[test]
    fn execute_icb_refuses_an_icb_outside_the_residency_set() {
        let rt = GpuRuntime::new().unwrap();
        let icb = one_command_icb(&rt);
        let p = rt.pipeline("copy_f32").unwrap();
        let err = rt
            .with_binder(|b| {
                b.set_pipeline(&p);
                b.execute_icb(&icb, 0, 1);
                Ok(())
            })
            .unwrap_err();
        assert!(err.contains("residency"), "{err}");
    }

    /// `execute_icb_ex` validates its range as `optimize_icb` does, so an empty
    /// range is refused. Against the pre-fix code it was encoded.
    #[test]
    fn execute_icb_refuses_an_empty_range() {
        // A refusal poisons the runtime like any binder error, so one each.
        for (start, count) in [(0u64, 0u64), (1, 0)] {
            let rt = GpuRuntime::new().unwrap();
            let icb = one_command_icb(&rt);
            rt.register_allocation(ProtocolObject::<dyn MTLAllocation>::from_ref(&*icb));
            let p = rt.pipeline("copy_f32").unwrap();
            let err = rt
                .with_binder(|b| {
                    b.set_pipeline(&p);
                    b.execute_icb_ex(&icb, start, count, false);
                    Ok(())
                })
                .unwrap_err();
            assert!(err.contains("at least one command"), "{err}");
        }
    }

    /// Adversarial ranges for `execute_icb_ex` on a one-command ICB: past the
    /// end, overflowing `start + count`, and an in-range one that must work.
    #[test]
    fn execute_icb_refuses_out_of_range_and_overflowing_ranges() {
        for (start, count) in [
            (0u64, 2u64),
            (1, 1),
            (2, 1),
            (u64::MAX, 1),
            (1, u64::MAX),
            (u64::MAX, u64::MAX),
        ] {
            let rt = GpuRuntime::new().unwrap();
            let icb = one_command_icb(&rt);
            rt.register_allocation(ProtocolObject::<dyn MTLAllocation>::from_ref(&*icb));
            let p = rt.pipeline("copy_f32").unwrap();
            let err = rt
                .with_binder(|b| {
                    b.set_pipeline(&p);
                    b.execute_icb_ex(&icb, start, count, false);
                    Ok(())
                })
                .unwrap_err();
            assert!(err.contains("out of bounds"), "({start},{count}): {err}");
        }
        let rt = GpuRuntime::new().unwrap();
        let icb = one_command_icb(&rt);
        rt.register_allocation(ProtocolObject::<dyn MTLAllocation>::from_ref(&*icb));
        let p = rt.pipeline("copy_f32").unwrap();
        rt.with_binder(|b| {
            b.set_pipeline(&p);
            b.execute_icb_ex(&icb, 0, 1, false);
            Ok(())
        })
        .expect("the one in-range range is accepted");
    }

    /// The invariant the check above relies on: the residency set holds a
    /// strong reference, so a registered ICB outlives the caller's handle.
    #[test]
    fn the_residency_set_keeps_a_registered_icb_alive() {
        let rt = GpuRuntime::new().unwrap();
        let icb = one_command_icb(&rt);
        rt.register_allocation(ProtocolObject::<dyn MTLAllocation>::from_ref(&*icb));
        let weak = objc2::rc::Weak::from_retained(&icb);
        drop(icb);
        assert!(weak.load().is_some(), "the residency set did not keep the ICB alive");
    }

    /// Moved here with `dispatch_2d`/`dispatch_3d`. The extent check must reject
    /// before the caller's encode closure runs — a closure that has already bound
    /// resources into a doomed dispatch is the failure this guards.
    #[test]
    fn oversized_extent_rejected_before_callback() {
        let rt = GpuRuntime::new().unwrap();
        let p = rt.pipeline("copy_f32").unwrap();
        let called = std::cell::Cell::new(false);
        assert!(dispatch_2d(&rt, &p, usize::MAX, 1, |_| called.set(true)).is_err());
        assert!(!called.get(), "oversized 2D dispatch reached encoder");
        assert!(dispatch_3d(&rt, &p, 1, 1, usize::MAX, |_| called.set(true)).is_err());
        assert!(!called.get(), "oversized 3D dispatch reached encoder");
    }
}
