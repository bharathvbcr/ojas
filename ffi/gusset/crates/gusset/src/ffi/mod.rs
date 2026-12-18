//! Exported C ABI symbols for Gusset runtime (R1, R12).
#![allow(unsafe_code)]

pub mod alloc;
mod fields;
pub mod guard;
pub mod status;

use crate::header::CallHeader;
use crate::pool::ring::Ring;
use crate::pool::{Handle, JobResult};
use alloc::{get_alloc_stats, AllocStats};
use guard::{
    drop_panic_payload, extract_panic_payload, ffi_guard_code, install_panic_hook, FfiError,
};
use static_assertions::{assert_eq_align, assert_eq_size};
use status::{FfiStatus, FFI_BAD_ARG, FFI_ERR, FFI_OK, FFI_PANIC, FFI_POISONED};
use std::mem::{align_of, size_of};
use std::ptr;
use std::sync::{Arc, Mutex};

/// Number of `#[repr(C)]` types whose layout crosses the boundary and is verified.
///
/// Every type Go reads or writes through the ABI must appear here. `AllocStats` was
/// missing from version 1: `gusset_alloc_stats` writes it straight into Go memory,
/// so a size or alignment disagreement corrupted the Go heap with nothing to catch
/// it, which is exactly the failure R12/I6 exists to prevent.
pub const ABI_TYPE_COUNT: usize = 4;

/// ABI version and type layout definition for cross-boundary integrity check (R12).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AbiLayout {
    /// ABI contract version. Go init() checks for match.
    pub version: u32,
    /// Byte sizes of CallHeader, FfiStatus, AbiLayout, and AllocStats, in that order.
    pub sizes: [u32; ABI_TYPE_COUNT],
    /// Alignments of CallHeader, FfiStatus, AbiLayout, and AllocStats, in that order.
    pub aligns: [u32; ABI_TYPE_COUNT],
}

assert_eq_size!(AbiLayout, [u8; 36]);
assert_eq_align!(AbiLayout, u32);

/// Current Gusset ABI version.
///
/// Bumped to 2 when `AllocStats` joined the verified set and `AbiLayout` itself grew
/// from 28 to 36 bytes. A Go binary built against version 1 refuses to start against
/// this library, which is the intended outcome: its `AbiLayout` is the wrong size.
pub const GUSSET_ABI_VERSION: u32 = 2;

/// Byte budget for the log ring.
const LOG_RING_CAPACITY: usize = 65536;

/// The log ring. Nothing done while holding it blocks, calls out, or logs: an
/// append is one scan and one front shift (see [`evict_cut`]), a drain one copy
/// and one shift. That is what lets every caller but a re-entrant one wait for
/// it (see [`lock_log_ring`]).
static LOG_BUFFER: Mutex<Vec<u8>> = Mutex::new(Vec::new());

/// The thread holding `LOG_BUFFER`, set only through [`lock_log_ring`].
///
/// A panic hook fires before unwinding, so a panic inside the ring's critical
/// section runs any hook that logs on the thread that still holds the ring,
/// and waiting there would deadlock. `thread_local!` is ruled out in `ffi/`
/// (R7), so the holder is recorded here instead.
static LOG_OWNER: Mutex<Option<std::thread::ThreadId>> = Mutex::new(None);

/// Lines dropped since the last note in the ring said so.
///
/// Only a `log_event` re-entered on the thread holding the ring drops its
/// line. The count is reported on the next line that does get in.
static LOG_DROPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Lines dropped since the process started; never reset.
static LOG_DROPPED_TOTAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Number of log lines dropped since the process started. Test and diagnostic use.
pub fn log_dropped_total() -> u64 {
    LOG_DROPPED_TOTAL.load(std::sync::atomic::Ordering::Relaxed)
}

/// The log ring, held by the current thread until dropped.
struct LogRingGuard {
    buf: std::sync::MutexGuard<'static, Vec<u8>>,
}

impl Drop for LogRingGuard {
    fn drop(&mut self) {
        // Runs before `buf` releases the ring, so no other thread ever holds
        // the ring while this one is still recorded as its owner.
        *LOG_OWNER.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

/// Waits for the log ring, recovering from poisoning, or returns `None` when
/// this thread already holds it.
///
/// The wait is unbounded because the hold is bounded (see `LOG_BUFFER`). It
/// used to be 16 `spin_loop` hints and then a dropped line: one eviction from
/// a full ring outlasts that, and the ring is full in normal use, so two
/// threads logging onto it lost most of their lines (about 15,000 of 16,200 in
/// `log_ring_contention`), the ones that matter most among them ("completion
/// write failed", "drain budget expired", "WITHOUT sigaltstack").
fn lock_log_ring() -> Option<LogRingGuard> {
    // Before the ring is taken, so nothing that can panic runs between taking
    // it and recording the owner.
    let me = std::thread::current().id();
    if *LOG_OWNER.lock().unwrap_or_else(|e| e.into_inner()) == Some(me) {
        return None;
    }
    let buf = LOG_BUFFER.lock().unwrap_or_else(|e| e.into_inner());
    *LOG_OWNER.lock().unwrap_or_else(|e| e.into_inner()) = Some(me);
    Some(LogRingGuard { buf })
}

/// Appends a log line to the bounded internal ring buffer.
///
/// Evicts whole lines from the front until the new line fits, rather than clearing
/// the ring: an overflow used to discard every diagnostic collected so far, which is
/// exactly the moment those diagnostics matter. A line longer than the whole budget
/// is truncated instead of being appended wholesale, which previously let one
/// oversized message push the buffer past its cap without limit.
/// Waits for the ring when another thread holds it; a call re-entered on the
/// thread already holding it (a panic hook) drops its line instead of deadlocking.
pub fn log_event(line: &str) {
    let Some(mut ring) = lock_log_ring() else {
        LOG_DROPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        LOG_DROPPED_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return;
    };
    let buf = &mut *ring.buf;

    let dropped = LOG_DROPPED.swap(0, std::sync::atomic::Ordering::Relaxed);
    if dropped > 0 {
        let note = format!(
            "gusset: {} log line(s) dropped while the ring was busy",
            dropped
        );
        append_line(buf, &note);
    }
    append_line(buf, line);
}

/// Appends one line to the ring, evicting whole lines from the front.
fn append_line(buf: &mut Vec<u8>, line: &str) {
    // Reserve one byte for the newline. Truncate on a char boundary so the ring
    // never hands Go a partial UTF-8 sequence.
    let max_payload = LOG_RING_CAPACITY - 1;
    let bytes = if line.len() > max_payload {
        let mut end = max_payload;
        while end > 0 && !line.is_char_boundary(end) {
            end -= 1;
        }
        &line.as_bytes()[..end]
    } else {
        line.as_bytes()
    };
    let cut = evict_cut(buf, bytes.len() + 1);
    buf.drain(..cut);
    buf.extend_from_slice(bytes);
    buf.push(b'\n');
}

/// How many bytes to evict from the front of `ring` so that `needed` more fit
/// in `LOG_RING_CAPACITY`: the fewest whole lines that make room, or all of
/// `ring` when no line boundary does (the rest is one partial line).
///
/// Found in one forward scan and evicted in one shift. Evicting one line per
/// shift moved the rest of the ring once per line under the ring lock: a
/// 60 KiB line onto 8000 eight-byte lines took 2.8 ms in a release build,
/// against 17 µs onto three large lines.
fn evict_cut(ring: &[u8], needed: usize) -> usize {
    let excess = (ring.len() + needed).saturating_sub(LOG_RING_CAPACITY);
    if excess == 0 {
        return 0;
    }
    // The cut lands just past a newline at index excess - 1 or later. A
    // `needed` beyond the capacity (`append_line` never asks) empties the ring.
    match ring
        .get(excess - 1..)
        .and_then(|tail| tail.iter().position(|&b| b == b'\n'))
    {
        Some(at) => excess + at,
        None => ring.len(),
    }
}

/// Passes a handle-bound export's failure code through, poisoning the handle
/// when it is `FFI_PANIC` (I2).
///
/// The engine's own firewall poisons in the worker, but a panic the export's
/// guard catches — anything unwinding out of the handle's own code on the
/// caller's thread — was reported as `FFI_PANIC` with the latch left clear, so
/// the next submit entered Rust again. Only `gusset_take` could already see
/// `FFI_PANIC` for an engine panic, whose handle is poisoned; storing again is
/// idempotent.
fn poison_on_panic(h: &Handle, code: i32) -> i32 {
    if code == FFI_PANIC {
        h.poison();
    }
    code
}

/// A handle-bound export's return code for its guarded body: `FFI_OK`, or the
/// failure code with a caught panic latching poison (see [`poison_on_panic`]).
fn handle_outcome(h: &Handle, res: Result<(), i32>) -> i32 {
    match res {
        Ok(()) => FFI_OK,
        Err(code) => poison_on_panic(h, code),
    }
}

/// [`handle_outcome`] for the exports that refuse a poisoned handle (R10).
///
/// A failure that finds the latch set is `FFI_POISONED`: the handle's own
/// methods return `Err(String)` for it, which the guard maps to `FFI_ERR`, and
/// R10 promises `FFI_POISONED` without a second reading. A caught panic is the
/// exception: its own report comes first, and later calls see `FFI_POISONED`.
///
/// # Safety
///
/// `status` must be null or point to the `FfiStatus` the guard initialised.
unsafe fn poison_checked_outcome(h: &Handle, status: *mut FfiStatus, res: Result<(), i32>) -> i32 {
    match res {
        Ok(()) => FFI_OK,
        Err(FFI_PANIC) => poison_on_panic(h, FFI_PANIC),
        Err(_) if h.is_poisoned() => {
            if !status.is_null() {
                unsafe {
                    FfiStatus::overwrite(status, FfiStatus::poisoned("handle is poisoned"));
                }
            }
            FFI_POISONED
        }
        Err(code) => code,
    }
}

/// Refuses an export's arguments: `FFI_BAD_ARG`, with `msg` in a non-null `status`.
///
/// # Safety
///
/// `status` must be null or valid for a write of an `FfiStatus`.
unsafe fn refuse_arg(status: *mut FfiStatus, msg: &str) -> i32 {
    if !status.is_null() {
        unsafe {
            ptr::write(status, FfiStatus::bad_arg(msg));
        }
    }
    FFI_BAD_ARG
}

/// Refuses a call on a poisoned handle before it enters Rust (R10).
///
/// # Safety
///
/// `status` must be null or valid for a write of an `FfiStatus`.
unsafe fn refuse_poisoned(status: *mut FfiStatus) -> i32 {
    if !status.is_null() {
        unsafe {
            ptr::write(status, FfiStatus::poisoned("handle is poisoned"));
        }
    }
    FFI_POISONED
}

// ----------------------------------------------------------------------------
// The 17 Exported C Functions (R1)
// ----------------------------------------------------------------------------

/// 1. Exports the ABI layout and sizes of all repr(C) types (R12).
///
/// # Safety
///
/// If non-null, `out` must point to valid writable memory for an `AbiLayout` struct.
#[no_mangle]
pub unsafe extern "C" fn gusset_abi_layout(out: *mut AbiLayout) {
    if !out.is_null() {
        if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let layout = AbiLayout {
                version: GUSSET_ABI_VERSION,
                sizes: [
                    size_of::<CallHeader>() as u32,
                    size_of::<FfiStatus>() as u32,
                    size_of::<AbiLayout>() as u32,
                    size_of::<AllocStats>() as u32,
                ],
                aligns: [
                    align_of::<CallHeader>() as u32,
                    align_of::<FfiStatus>() as u32,
                    align_of::<AbiLayout>() as u32,
                    align_of::<AllocStats>() as u32,
                ],
            };
            unsafe {
                ptr::write(out, layout);
            }
        })) {
            drop_panic_payload(payload);
        }
    }
}

/// Reports the offset and size of every named field of the four `#[repr(C)]` types.
///
/// Returns the field count. Writes `min(cap, count)` entries into each non-null
/// out pointer and never writes past `cap`, so a caller that passes a short
/// buffer learns the real count without a smash. A null pointer is not written.
/// A count of zero means this call panicked; Go treats that as a mismatch.
///
/// This is a separate export from [`gusset_abi_layout`] so ABI version 2's
/// 36-byte `AbiLayout` stays the size those callers allocate.
///
/// # Safety
///
/// Each non-null pointer must address `cap` writable `u32`s for the duration
/// of the call. Rust does not retain either pointer.
#[no_mangle]
pub unsafe extern "C" fn gusset_abi_fields(offsets: *mut u32, sizes: *mut u32, cap: u32) -> u32 {
    // A zero count cannot be a successful report: the table is non-empty, and
    // Go's init refuses anything other than ABI_FIELD_COUNT. Default is that zero.
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (off, sz) = fields::layout();
        let take = (cap as usize).min(fields::ABI_FIELD_COUNT);
        unsafe {
            if !offsets.is_null() {
                for (i, value) in off.iter().enumerate().take(take) {
                    ptr::write(offsets.add(i), *value);
                }
            }
            if !sizes.is_null() {
                for (i, value) in sz.iter().enumerate().take(take) {
                    ptr::write(sizes.add(i), *value);
                }
            }
        }
        fields::ABI_FIELD_COUNT as u32
    })) {
        Ok(count) => count,
        Err(payload) => {
            drop_panic_payload(payload);
            0
        }
    }
}

/// 2. Initializes the Gusset runtime and installs panic hook.
///
/// # Safety
///
/// Safe to call across FFI. Modifies global process panic state.
#[no_mangle]
pub unsafe extern "C" fn gusset_init() -> i32 {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        #[cfg(test)]
        fault::trip();
        install_panic_hook();
        crate::pool::rearm();
    })) {
        Ok(()) => FFI_OK,
        // FFI_PANIC, as every other export reports a caught panic. The payload
        // goes through extract_panic_payload: dropping it here as `Err(_)` let a
        // payload whose destructor panics unwind out of `extern "C"`.
        Err(payload) => {
            let msg = extract_panic_payload(payload);
            log_event(&format!("gusset: init panicked: {}", msg));
            FFI_PANIC
        }
    }
}

/// 3. Shuts down the Gusset runtime, draining in-flight work.
///
/// Refuses new submissions, cancels every job on every live handle, then waits up
/// to `drain_ms` for the work already running to finish. Returns `FFI_OK` on a
/// clean drain and `FFI_ERR` when work was still in flight at the deadline —
/// cancellation is cooperative, so a work unit that never calls
/// `JobContext::check` cannot be drained, and the caller is told rather than
/// handed a success it can't rely on. A panic caught inside the shutdown itself
/// returns `FFI_PANIC`: the drain state is then unknown, which is not the same
/// as a budget that expired, and the two used to share `FFI_ERR`.
///
/// # Safety
///
/// Safe to call across FFI.
#[no_mangle]
pub unsafe extern "C" fn gusset_shutdown(drain_ms: u32) -> i32 {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // Before pool::shutdown: a test that arms the fault must not leave the
        // process-wide shutdown latch set for every other test in the binary.
        #[cfg(test)]
        fault::trip();
        let remaining = crate::pool::shutdown(std::time::Duration::from_millis(drain_ms as u64));
        if remaining == 0 {
            FFI_OK
        } else {
            log_event(&format!(
                "gusset: shutdown drain budget of {} ms expired with {} work unit(s) still in flight",
                drain_ms, remaining
            ));
            FFI_ERR
        }
    })) {
        Ok(code) => code,
        Err(payload) => {
            let msg = extract_panic_payload(payload);
            log_event(&format!("gusset: shutdown panicked: {}", msg));
            FFI_PANIC
        }
    }
}

/// 4. Opens a new handle with a worker pool (I4).
///
/// Returns `FFI_BAD_ARG` for a pool size over `MAX_POOL_SIZE`, a negative
/// `pipe_write_fd` and a descriptor that is not the write end of an open pipe
/// (`DECISIONS.md` 2026-10-24). A refusal leaves the descriptor untouched.
///
/// # Safety
///
/// `out_handle` must point to writable memory. `status` if non-null must point to writable `FfiStatus`.
#[no_mangle]
pub unsafe extern "C" fn gusset_handle_open(
    pool_size: u32,
    pipe_write_fd: i32,
    out_handle: *mut *mut Handle,
    status: *mut FfiStatus,
) -> i32 {
    if out_handle.is_null() {
        return unsafe { refuse_arg(status, "out_handle is null") };
    }

    let res = unsafe {
        ffi_guard_code(status, || {
            let handle = Handle::open_classified(pool_size, pipe_write_fd)?;
            let raw = Arc::into_raw(handle) as *mut Handle;
            ptr::write(out_handle, raw);
            Ok(())
        })
    };

    match res {
        Ok(()) => FFI_OK,
        Err(code) => code,
    }
}

/// 5. Closes a handle and terminates worker threads.
///
/// # Safety
///
/// `handle` must be a valid handle pointer previously returned by `gusset_handle_open`.
///
/// Handle pointers are not authenticated. `handle` is an `Arc` turned into a
/// raw pointer and this call turns it back and drops it, so a second
/// `gusset_handle_close` on the same pointer, or any call on a handle after its
/// close, is a use-after-free that no check in this library can detect: there
/// is no registry to look the pointer up in, and none is planned. That is
/// inherent to a C ABI that hands out raw pointers. The Go package protects
/// itself with its own lock (one close, no call after it); a C or Rust host
/// must provide the same exclusion. `gusset_handle_ring` and
/// `gusset_ring_release` have the same contract for their pointers
/// (`DECISIONS.md` 2026-10-12).
#[no_mangle]
pub unsafe extern "C" fn gusset_handle_close(handle: *mut Handle, status: *mut FfiStatus) -> i32 {
    if handle.is_null() {
        return unsafe { refuse_arg(status, "handle is null") };
    }

    let res = unsafe {
        ffi_guard_code(status, || {
            let arc = Arc::from_raw(handle);
            // On a timed-out join, close keeps another Arc on the joiner.
            // Dropping this one then does not free the pool under a worker
            // that is still inside an engine call.
            let joined = arc.close();
            drop(arc);
            joined.map_err(FfiError::from)
        })
    };

    match res {
        Ok(()) => FFI_OK,
        Err(code) => code,
    }
}

/// 6. Submits work to the handle pool (R16).
///
/// Returns `FFI_BAD_ARG` for a null pointer, an inline input over the
/// 4096-byte copy limit, and unknown `CallHeader` flag bits (the last after the
/// handle's state is checked: a poisoned, closed or shutting-down handle
/// reports that instead; `DECISIONS.md` 2026-10-24).
///
/// # Safety
///
/// `handle`, `header`, and `out_ticket` must be valid non-null pointers.
/// `input_ptr` must point to at least `input_len` readable bytes if `input_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn gusset_submit(
    handle: *mut Handle,
    header: *const CallHeader,
    input_ptr: *const u8,
    input_len: usize,
    buffer_id: u64,
    out_ticket: *mut u64,
    status: *mut FfiStatus,
) -> i32 {
    if handle.is_null() || header.is_null() || out_ticket.is_null() {
        return unsafe { refuse_arg(status, "null argument passed to submit") };
    }

    let h = unsafe { &*handle };
    if h.is_poisoned() {
        return unsafe { refuse_poisoned(status) };
    }

    // Validate (ptr, len) before a slice exists. `slice::from_raw_parts` with a
    // length past isize::MAX is undefined behaviour — in a debug build its
    // precondition check aborts rather than unwinds, so no firewall below could
    // catch it — and a null pointer with a length used to be read as empty input,
    // running the engine on bytes the caller never sent. A buffer submission
    // carries its input by id, so any inline bytes alongside it are ignored and
    // never touched.
    let input_slice: &[u8] = if buffer_id != 0 || input_len == 0 {
        &[]
    } else if input_ptr.is_null() {
        return unsafe { refuse_arg(status, "input_ptr is null with a nonzero input_len") };
    } else if input_len > crate::pool::MAX_INLINE_INPUT {
        return unsafe {
            refuse_arg(
                status,
                "inline input exceeds the 4096-byte copy limit; use a Buffer",
            )
        };
    } else {
        unsafe { std::slice::from_raw_parts(input_ptr, input_len) }
    };
    let call_header = unsafe { *header };

    let res = unsafe {
        ffi_guard_code(status, || {
            #[cfg(test)]
            fault::trip();
            let ticket = h.submit_classified(call_header, input_slice, buffer_id)?;
            ptr::write(out_ticket, ticket);
            Ok(())
        })
    };

    unsafe { poison_checked_outcome(h, status, res) }
}

/// 7. Takes a completed job result (moves out exactly once).
///
/// # Safety
///
/// `handle`, `out_buf_id`, `out_ptr`, and `out_len` must be valid writable pointers.
#[no_mangle]
pub unsafe extern "C" fn gusset_take(
    handle: *mut Handle,
    ticket: u64,
    out_buf_id: *mut u64,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
    status: *mut FfiStatus,
) -> i32 {
    if handle.is_null() || out_buf_id.is_null() || out_ptr.is_null() || out_len.is_null() {
        return unsafe { refuse_arg(status, "null argument passed to take") };
    }

    let h = unsafe { &*handle };

    let res = unsafe {
        ffi_guard_code(status, || -> Result<(), FfiError> {
            #[cfg(test)]
            fault::trip();
            let job_result = h.take(ticket).map_err(FfiError::from)?;
            match job_result {
                JobResult::Ok(data) => {
                    if data.is_empty() {
                        ptr::write(out_buf_id, 0);
                        ptr::write(out_ptr, ptr::null_mut());
                        ptr::write(out_len, 0);
                    } else {
                        let len = data.len();
                        // Not buf_alloc: that refuses a poisoned handle, and this
                        // result already exists — a sibling's panic must not
                        // turn it into an error (I2 refuses new work only).
                        let (buf_id, buf_ptr) = h.buf_from_bytes(&data).map_err(FfiError::from)?;
                        ptr::write(out_buf_id, buf_id);
                        ptr::write(out_ptr, buf_ptr);
                        ptr::write(out_len, len);
                    }
                    Ok(())
                }
                JobResult::Buffer(buf_id) => {
                    let (buf_ptr, len) = h.buf_get(buf_id).map_err(FfiError::from)?;
                    // High bit: "this id is the result's own buffer; Go frees it once
                    // the waiter has consumed it" (R16). Ids stay below 1 << 63, so
                    // the flag loses nothing and Go strips it with &^.
                    ptr::write(out_buf_id, buf_id | crate::pool::TAKE_OWNED_FLAG);
                    ptr::write(out_ptr, buf_ptr);
                    ptr::write(out_len, len);
                    Ok(())
                }
                // No location: an engine error has none the runtime knows, and
                // this export's own line is not where it came from.
                JobResult::Err(msg) => Err(FfiError::from(msg)),
                JobResult::Panic { msg, file, line } => Err(FfiError {
                    code: FFI_PANIC,
                    msg: format!("PANIC: {}", msg),
                    file,
                    line,
                }),
                // A cancel flag set by gusset_shutdown reads as Explicit to the
                // engine. Reported that way, Go mapped it to context.Canceled
                // although the caller's context was live; "Shutdown" lets it
                // surface as ErrShutdown instead.
                JobResult::Cancelled(reason) => Err(FfiError::from(
                    if reason == crate::header::CancelReason::Explicit
                        && crate::pool::is_shutting_down()
                    {
                        "cancelled: Shutdown".to_string()
                    } else {
                        String::from(reason)
                    },
                )),
            }
        })
    };

    handle_outcome(h, res)
}

/// 8. Cancels a specific job ticket (I3).
///
/// Returns `FFI_OK` whether or not the ticket still had a live cancel flag: the
/// export does not report what [`Handle::cancel`] found. A ticket that already
/// completed, was never submitted, or belongs to another handle is a no-op, and
/// the caller learns nothing about which. Go cancels on `ctx.Done`, racing the
/// completion it is about to collect anyway, so it has no use for the answer.
///
/// # Safety
///
/// `handle` must be a valid handle pointer.
#[no_mangle]
pub unsafe extern "C" fn gusset_cancel(
    handle: *mut Handle,
    ticket: u64,
    status: *mut FfiStatus,
) -> i32 {
    if handle.is_null() {
        return unsafe { refuse_arg(status, "handle is null") };
    }

    let h = unsafe { &*handle };
    let res = unsafe {
        ffi_guard_code(status, || {
            #[cfg(test)]
            fault::trip();
            h.cancel(ticket);
            Ok(())
        })
    };

    handle_outcome(h, res)
}

/// 9. Cancels all pending jobs on the handle (I3).
///
/// Returns `FFI_OK` without reporting how many flags were set: the count from
/// [`Handle::cancel_all`] is not exposed across the boundary.
///
/// # Safety
///
/// `handle` must be a valid handle pointer.
#[no_mangle]
pub unsafe extern "C" fn gusset_cancel_all(handle: *mut Handle, status: *mut FfiStatus) -> i32 {
    if handle.is_null() {
        return unsafe { refuse_arg(status, "handle is null") };
    }

    let h = unsafe { &*handle };
    let res = unsafe {
        ffi_guard_code(status, || {
            #[cfg(test)]
            fault::trip();
            h.cancel_all();
            Ok(())
        })
    };

    handle_outcome(h, res)
}

/// 9a. Attaches a shared-memory completion ring to the handle.
///
/// From this call on, completions are published into the ring and the pipe
/// carries only wake tokens (8 zero bytes, "ticket 0") and overflow records.
/// The layout and the reader's protocol are in `gusset.h` (`GUSSET_RING_*`).
///
/// On success `*out_ring` is an owning reference: the ring memory stays valid,
/// even after `gusset_handle_close`, until it is passed to
/// `gusset_ring_release`, which the reader calls once it has stopped
/// reading. `*out_shared` and `*out_slots` point at the header and the first
/// slot; `*out_capacity` is the slot count, a power of two at least the pool
/// size. A second attach on the same handle is refused.
///
/// # Safety
///
/// `handle` must be a valid handle pointer, and every out pointer valid for a
/// write.
#[no_mangle]
pub unsafe extern "C" fn gusset_handle_ring(
    handle: *mut Handle,
    out_ring: *mut *const Ring,
    out_shared: *mut *const u8,
    out_slots: *mut *const u8,
    out_capacity: *mut u64,
    status: *mut FfiStatus,
) -> i32 {
    if handle.is_null()
        || out_ring.is_null()
        || out_shared.is_null()
        || out_slots.is_null()
        || out_capacity.is_null()
    {
        return unsafe { refuse_arg(status, "null handle or out pointer") };
    }

    let h = unsafe { &*handle };
    let res = unsafe {
        ffi_guard_code(status, || {
            #[cfg(test)]
            fault::trip();
            let ring = h.attach_ring()?;
            ptr::write(out_shared, ring.shared() as *const _ as *const u8);
            ptr::write(out_slots, ring.slots_ptr() as *const u8);
            ptr::write(out_capacity, ring.shared().capacity);
            ptr::write(out_ring, Arc::into_raw(ring));
            Ok(())
        })
    };

    handle_outcome(h, res)
}

/// 9b. Drops the reference `gusset_handle_ring` returned. NULL is a no-op.
///
/// # Safety
///
/// `ring` must be NULL or a pointer from `gusset_handle_ring` not yet
/// released, and nothing may read the ring afterwards. Ring pointers are not
/// authenticated: releasing one twice is a use-after-free, the same as
/// closing a handle twice (see `gusset_handle_close`).
#[no_mangle]
pub unsafe extern "C" fn gusset_ring_release(ring: *const Ring) {
    if ring.is_null() {
        return;
    }
    if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        drop(unsafe { Arc::from_raw(ring) });
    })) {
        drop_panic_payload(payload);
    }
}

/// 10. Frees a status message allocated by Rust (R4).
///
/// # Safety
///
/// If non-null, `status` must point to a valid `FfiStatus` struct.
#[no_mangle]
pub unsafe extern "C" fn gusset_status_free(status: *mut FfiStatus) {
    if !status.is_null() {
        if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            (*status).free_msg();
        })) {
            drop_panic_payload(payload);
        }
    }
}

/// 11. Exports allocator statistics without allocating memory.
///
/// # Safety
///
/// If non-null, `out` must point to valid writable memory for an `AllocStats` struct.
#[no_mangle]
pub unsafe extern "C" fn gusset_alloc_stats(out: *mut AllocStats) {
    if !out.is_null() {
        let stats = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(get_alloc_stats)) {
            Ok(s) => s,
            Err(payload) => {
                drop_panic_payload(payload);
                AllocStats {
                    live_bytes: 0,
                    peak_bytes: 0,
                    alloc_count: 0,
                }
            }
        };
        unsafe {
            ptr::write(out, stats);
        }
    }
}

/// 12. Drains pending log messages into a provided buffer.
///
/// Hands over whole lines while they fit; a single line longer than `len` is
/// split on a UTF-8 character boundary. A partial fill
/// does not mean the ring is empty; a caller flushing it drains until
/// `*out_written` is 0.
///
/// # Safety
///
/// `buf` must point to at least `len` writable bytes. `out_written` must point to valid writable memory.
#[no_mangle]
pub unsafe extern "C" fn gusset_drain_logs(buf: *mut u8, len: usize, out_written: *mut usize) {
    if buf.is_null() || len == 0 || out_written.is_null() {
        if !out_written.is_null() {
            unsafe {
                ptr::write(out_written, 0);
            }
        }
        return;
    }

    let written = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // `None` only when re-entered from a panic hook on the thread
        // draining: there is nothing to hand over then.
        let Some(mut ring) = lock_log_ring() else {
            return 0;
        };
        let log_buf = &mut *ring.buf;
        let count = drain_cut(log_buf, len);
        unsafe {
            ptr::copy_nonoverlapping(log_buf.as_ptr(), buf, count);
        }
        log_buf.drain(..count);
        count
    })) {
        Ok(count) => count,
        Err(payload) => {
            drop_panic_payload(payload);
            0
        }
    };
    unsafe {
        ptr::write(out_written, written);
    }
}

/// How many bytes of `ring` a drain into `cap` bytes hands over.
///
/// Everything, when it fits. Otherwise up to the last whole line that fits,
/// or, for a single line longer than `cap`, up to the last character boundary.
/// Cutting at `cap` split lines across drains and characters across chunks,
/// breaking `append_line`'s promise that Go never sees a partial UTF-8
/// sequence. A `cap` smaller than the first character still hands over `cap`
/// raw bytes: returning 0 would read as "empty" and strand the ring.
fn drain_cut(ring: &[u8], cap: usize) -> usize {
    let count = ring.len().min(cap);
    if count == ring.len() {
        return count;
    }
    if let Some(nl) = ring[..count].iter().rposition(|&b| b == b'\n') {
        return nl + 1;
    }
    let mut cut = count;
    // `ring[cut]` exists: count < ring.len(). A UTF-8 continuation byte is 10xxxxxx.
    while cut > 0 && ring[cut] & 0xC0 == 0x80 {
        cut -= 1;
    }
    if cut == 0 {
        count
    } else {
        cut
    }
}

/// 13. Allocates 64-byte aligned Rust-owned buffer memory (R16).
///
/// Returns `FFI_BAD_ARG` for a `len` of zero or over `MAX_BUFFER_BYTES`
/// (`DECISIONS.md` 2026-10-24).
///
/// # Safety
///
/// `handle`, `out_id`, and `out_ptr` must be valid non-null writable pointers.
#[no_mangle]
pub unsafe extern "C" fn gusset_buf_alloc(
    handle: *mut Handle,
    len: usize,
    out_id: *mut u64,
    out_ptr: *mut *mut u8,
    status: *mut FfiStatus,
) -> i32 {
    if handle.is_null() || out_id.is_null() || out_ptr.is_null() {
        return unsafe { refuse_arg(status, "null argument passed to buf_alloc") };
    }

    let h = unsafe { &*handle };
    if h.is_poisoned() {
        return unsafe { refuse_poisoned(status) };
    }

    let res = unsafe {
        ffi_guard_code(status, || {
            #[cfg(test)]
            fault::trip();
            let (id, p) = h.buf_alloc_published_classified(len)?;
            ptr::write(out_id, id);
            ptr::write(out_ptr, p);
            Ok(())
        })
    };

    unsafe { poison_checked_outcome(h, status, res) }
}

/// 14. Frees a Rust-owned buffer by id (R4, R16).
///
/// # Safety
///
/// `handle` must be a valid handle pointer.
#[no_mangle]
pub unsafe extern "C" fn gusset_buf_free(
    handle: *mut Handle,
    id: u64,
    status: *mut FfiStatus,
) -> i32 {
    if handle.is_null() {
        return unsafe { refuse_arg(status, "handle is null") };
    }

    let h = unsafe { &*handle };
    let res = unsafe {
        ffi_guard_code(status, || {
            #[cfg(test)]
            fault::trip();
            h.buf_free(id).map_err(FfiError::from)
        })
    };

    handle_outcome(h, res)
}

#[cfg(test)]
mod abi_field_export_tests {
    use super::*;

    #[test]
    fn null_query_returns_the_count_and_writes_nothing() {
        let n = unsafe { gusset_abi_fields(std::ptr::null_mut(), std::ptr::null_mut(), 0) };
        if n != fields::ABI_FIELD_COUNT as u32 {
            panic!("expected {}, got {n}", fields::ABI_FIELD_COUNT);
        }
        let n = unsafe { gusset_abi_fields(std::ptr::null_mut(), std::ptr::null_mut(), u32::MAX) };
        if n != fields::ABI_FIELD_COUNT as u32 {
            panic!("a huge cap with null pointers wrote or returned {n}");
        }
    }

    #[test]
    fn a_short_cap_does_not_write_past_the_caller_buffer() {
        let mut offsets = [0xFFFF_FFFFu32; 4];
        let mut sizes = [0xFFFF_FFFFu32; 4];
        let n = unsafe { gusset_abi_fields(offsets.as_mut_ptr(), sizes.as_mut_ptr(), 1) };
        if n != fields::ABI_FIELD_COUNT as u32 {
            panic!("expected full count, got {n}");
        }
        // trace_id is the first field: offset 0, size 16. The other three
        // slots of this buffer were not part of the caller's cap.
        if offsets[0] != 0 || sizes[0] != 16 {
            panic!("first field: offset {} size {}", offsets[0], sizes[0]);
        }
        for i in 1..4 {
            if offsets[i] != 0xFFFF_FFFF || sizes[i] != 0xFFFF_FFFF {
                panic!("wrote past cap at index {i}");
            }
        }
    }

    #[test]
    fn a_long_cap_does_not_write_past_the_field_count() {
        let extra = 3usize;
        let mut offsets = vec![0xFFFF_FFFFu32; fields::ABI_FIELD_COUNT + extra];
        let mut sizes = vec![0xFFFF_FFFFu32; fields::ABI_FIELD_COUNT + extra];
        let cap = (fields::ABI_FIELD_COUNT + extra) as u32;
        let n = unsafe { gusset_abi_fields(offsets.as_mut_ptr(), sizes.as_mut_ptr(), cap) };
        if n != fields::ABI_FIELD_COUNT as u32 {
            panic!("expected {}, got {n}", fields::ABI_FIELD_COUNT);
        }
        let (want_off, want_sz) = fields::layout();
        if offsets[..fields::ABI_FIELD_COUNT] != want_off {
            panic!("offsets diverged from layout()");
        }
        if sizes[..fields::ABI_FIELD_COUNT] != want_sz {
            panic!("sizes diverged from layout()");
        }
        for i in 0..extra {
            let at = fields::ABI_FIELD_COUNT + i;
            if offsets[at] != 0xFFFF_FFFF || sizes[at] != 0xFFFF_FFFF {
                panic!("wrote past the field count at {at}");
            }
        }
    }
}

#[cfg(test)]
mod drain_cut_tests {
    use super::drain_cut;

    #[test]
    fn a_cut_prefers_lines_then_characters_and_always_progresses() {
        let ring = "ab\n€€\n".as_bytes();
        assert_eq!(drain_cut(ring, 64), ring.len(), "everything that fits");
        assert_eq!(drain_cut(ring, 5), 3, "the last whole line that fits");
        // "€€\n" alone, cap 4: no newline, and byte 4 is mid-character.
        let tail = "€€\n".as_bytes();
        assert_eq!(drain_cut(tail, 4), 3, "back to the character boundary");
        assert_eq!(drain_cut(tail, 1), 1, "smaller than a character: raw bytes");
        assert_eq!(
            drain_cut(&tail[1..], 1),
            1,
            "starting mid-character still progresses"
        );
        assert_eq!(drain_cut(&[], 8), 0);
    }
}

#[cfg(test)]
mod evict_cut_tests {
    use super::{append_line, evict_cut, LOG_RING_CAPACITY};

    /// Eviction as it was specified: drop the oldest line, newline included,
    /// until `needed` fits; a remainder with no newline is one partial line.
    fn evict_line_by_line(ring: &mut Vec<u8>, needed: usize) {
        while ring.len() + needed > LOG_RING_CAPACITY {
            match ring.iter().position(|&b| b == b'\n') {
                Some(nl) => {
                    ring.drain(..=nl);
                }
                None => {
                    ring.clear();
                    break;
                }
            }
        }
    }

    #[test]
    fn one_cut_evicts_what_line_by_line_eviction_does() {
        // xorshift64*: seeded, so a failure reproduces.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move |bound: usize| {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            (state.wrapping_mul(0x2545_F491_4F6C_DD1D) % bound as u64) as usize
        };
        // Each round builds a ring of up to LOG_RING_CAPACITY bytes and evicts
        // a copy line by line. Under Miri the 2000 rounds took 3 h 30 m of the
        // nightly job (117993651499), so Miri runs the first 20.
        let rounds = if cfg!(miri) { 20 } else { 2000 };
        for _ in 0..rounds {
            let mut ring = Vec::new();
            // Sometimes start mid-line, as a drain split on a character
            // boundary leaves it.
            if next(4) == 0 {
                ring.extend(std::iter::repeat_n(b'p', next(300)));
            }
            loop {
                let len = match next(8) {
                    0 => next(30_000),
                    _ => next(40),
                };
                if ring.len() + len + 1 > LOG_RING_CAPACITY {
                    break;
                }
                ring.extend(std::iter::repeat_n(b'x', len));
                ring.push(b'\n');
            }
            let needed = 1 + next(LOG_RING_CAPACITY);
            let mut want = ring.clone();
            evict_line_by_line(&mut want, needed);
            let cut = evict_cut(&ring, needed);
            assert_eq!(
                &ring[cut..],
                &want[..],
                "ring of {} bytes, needed {needed}: cut {cut}",
                ring.len()
            );
        }
        assert_eq!(evict_cut(&[], 1), 0);
        assert_eq!(evict_cut(b"partial", LOG_RING_CAPACITY), 7);
        assert_eq!(evict_cut(b"a\n", LOG_RING_CAPACITY + 9), 2);
    }

    /// 8000 eight-byte lines (64000 bytes) and a 60 KiB line: the ring must
    /// lose bytes 0..59905 at least, and the first line boundary from there is
    /// past byte 59911, so 7489 lines go in one shift. Evicting a line per
    /// shift moved the ring 7489 times under the lock (2.8 ms in release).
    #[test]
    fn a_long_line_onto_many_short_lines_evicts_in_one_cut() {
        let mut ring = Vec::new();
        for _ in 0..8000 {
            append_line(&mut ring, "1234567");
        }
        assert_eq!(ring.len(), 64_000);
        let long = "x".repeat(60 * 1024);
        assert_eq!(evict_cut(&ring, long.len() + 1), 7489 * 8);
        append_line(&mut ring, &long);
        assert_eq!(ring.len(), 511 * 8 + long.len() + 1);
        assert!(ring.starts_with(b"1234567\n"));
        assert!(ring.ends_with(format!("{long}\n").as_bytes()));
    }
}

/// A `log_event` from the thread already holding the ring (a panic hook firing
/// inside the critical section) must drop its line rather than wait for itself.
#[cfg(test)]
mod log_reentry_tests {
    use super::{lock_log_ring, log_dropped_total, log_event};

    #[test]
    fn logging_while_holding_the_ring_drops_instead_of_deadlocking() {
        // The dropped-lines counter is process-wide and the overflow test below
        // moves it too, so the exact `before + 1` needs the same lock.
        let _serial = super::LOG_RING_DRAIN_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let held = match lock_log_ring() {
            Some(g) => g,
            None => panic!("the ring was already held by this thread"),
        };
        assert!(lock_log_ring().is_none(), "re-entry must not wait");
        let before = log_dropped_total();
        log_event("re-entered");
        assert_eq!(log_dropped_total(), before + 1);
        drop(held);
        // Released: the same thread takes it again.
        assert!(lock_log_ring().is_some());
    }

    /// The dropped lines are reported, not just counted: once the ring has
    /// overflowed and a re-entrant call has dropped lines, the next line that
    /// gets in is preceded by the "log line(s) dropped" note, and the ring
    /// stays inside its budget with the note and the line both present.
    #[test]
    fn dropped_lines_are_reported_by_a_note_after_the_ring_overflows() {
        use super::{LOG_BUFFER, LOG_RING_CAPACITY, LOG_RING_DRAIN_LOCK};

        // Writes about twice the ring and then reads it back whole: a drain in
        // another test (they take this lock) would empty it in between, and
        // the filler would overflow the ring under that test's own line.
        let _serial = LOG_RING_DRAIN_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        for i in 0..(2 * LOG_RING_CAPACITY / 32) {
            log_event(&format!("overflow filler line number {i:08}"));
        }
        let before = log_dropped_total();
        {
            let Some(held) = lock_log_ring() else {
                panic!("ring already held by this thread");
            };
            log_event("dropped-one");
            log_event("dropped-two");
            drop(held);
        }
        assert_eq!(log_dropped_total(), before + 2);

        log_event("the line after the drops");

        let ring = LOG_BUFFER.lock().unwrap_or_else(|e| e.into_inner());
        let text = match String::from_utf8(ring.clone()) {
            Ok(t) => t,
            Err(e) => panic!("ring is not UTF-8: {e}"),
        };
        assert!(
            ring.len() <= LOG_RING_CAPACITY,
            "ring grew to {}",
            ring.len()
        );
        let note_at = text
            .find("log line(s) dropped while the ring was busy")
            .unwrap_or_else(|| panic!("no dropped-lines note in the ring"));
        let line_at = text
            .find("the line after the drops")
            .unwrap_or_else(|| panic!("the post-drop line is missing"));
        assert!(
            note_at < line_at,
            "the note must precede the line that got in"
        );
        assert!(
            !text.contains("dropped-one") && !text.contains("dropped-two"),
            "a dropped line must not appear in the ring"
        );
    }
}

/// Test-only fault point inside the guarded body of every handle-bound export.
///
/// Nothing Gusset itself does in those bodies panics on a stable toolchain, but
/// adopter code can run there: a nightly `std::thread::add_spawn_hook` runs in
/// the parent during `Builder::spawn`, which `submit` reaches when it respawns a
/// dead worker. Without injection a regression test could only assert the
/// success path. Armed per thread, so parallel tests cannot consume each
/// other's fault.
#[cfg(test)]
mod fault {
    use std::sync::Mutex;
    use std::thread::{self, ThreadId};

    /// The threads whose next guarded export body panics (R7 keeps this out of
    /// `thread_local!`; the test calls the export on the arming thread).
    ///
    /// A set, not one slot: tests run in parallel, and a second test arming
    /// replaced the first's thread, so the first export ran unfaulted. For
    /// `gusset_shutdown` that meant a real shutdown latching the whole binary.
    static ARMED_BY: Mutex<Vec<ThreadId>> = Mutex::new(Vec::new());

    /// Makes the next guarded export body on this thread panic, once.
    pub(super) fn arm() {
        let id = thread::current().id();
        let mut armed = ARMED_BY.lock().unwrap_or_else(|e| e.into_inner());
        if !armed.contains(&id) {
            armed.push(id);
        }
    }

    pub(super) fn trip() {
        let id = thread::current().id();
        let mut armed = ARMED_BY.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = armed.iter().position(|t| *t == id) {
            armed.swap_remove(pos);
            drop(armed);
            panic!("injected fault inside a guarded export");
        }
    }
}

/// I2: a panic the firewall catches inside a handle-bound export poisons the
/// handle, exactly as a panic inside the engine does. The guard reported
/// `FFI_PANIC` and left the latch clear, so the next `gusset_submit` and
/// `gusset_buf_alloc` entered Rust again. A C host (and Go's `NewBuffer`,
/// `Cancel` and `BufFree`, which do not latch on `ErrPanic`) had nothing
/// else telling it to stop.
#[cfg(test)]
mod export_panic_poisons_tests {
    use super::*;

    fn open() -> (Arc<Handle>, i32) {
        let mut fds = [0i32; 2];
        // SAFETY: `fds` is a valid two-element array for pipe(2) to fill.
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0, "pipe() failed");
        match Handle::open(1, fds[1]) {
            Ok(h) => (h, fds[0]),
            Err(e) => panic!("open failed: {e}"),
        }
    }

    fn submit(raw: *mut Handle, st: &mut FfiStatus) -> i32 {
        let header = CallHeader::default();
        let mut ticket = 0u64;
        let input = [0u8; 1];
        // SAFETY: `raw` is live for the call; every pointer is local.
        unsafe { gusset_submit(raw, &header, input.as_ptr(), 1, 0, &mut ticket, st) }
    }

    type Call = fn(*mut Handle, &mut FfiStatus) -> i32;

    fn take(raw: *mut Handle, st: &mut FfiStatus) -> i32 {
        let (mut id, mut p, mut n) = (0u64, ptr::null_mut(), 0usize);
        // SAFETY: as in `submit`.
        unsafe { gusset_take(raw, 1, &mut id, &mut p, &mut n, st) }
    }

    fn cancel(raw: *mut Handle, st: &mut FfiStatus) -> i32 {
        // SAFETY: as in `submit`.
        unsafe { gusset_cancel(raw, 1, st) }
    }

    fn cancel_all(raw: *mut Handle, st: &mut FfiStatus) -> i32 {
        // SAFETY: as in `submit`.
        unsafe { gusset_cancel_all(raw, st) }
    }

    fn buf_alloc(raw: *mut Handle, st: &mut FfiStatus) -> i32 {
        let (mut id, mut p) = (0u64, ptr::null_mut());
        // SAFETY: as in `submit`.
        unsafe { gusset_buf_alloc(raw, 64, &mut id, &mut p, st) }
    }

    fn buf_free(raw: *mut Handle, st: &mut FfiStatus) -> i32 {
        // SAFETY: as in `submit`.
        unsafe { gusset_buf_free(raw, 1, st) }
    }

    fn handle_ring(raw: *mut Handle, st: &mut FfiStatus) -> i32 {
        let mut ring: *const Ring = ptr::null();
        let (mut sh, mut sl, mut cap) = (ptr::null(), ptr::null(), 0u64);
        // SAFETY: as in `submit`. The ring is released only if handed out.
        unsafe {
            let rc = gusset_handle_ring(raw, &mut ring, &mut sh, &mut sl, &mut cap, st);
            gusset_ring_release(ring);
            rc
        }
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
    )]
    fn a_panic_caught_in_any_handle_export_poisons_the_handle() {
        let calls: [(&str, Call); 7] = [
            ("gusset_submit", submit),
            ("gusset_take", take),
            ("gusset_cancel", cancel),
            ("gusset_cancel_all", cancel_all),
            ("gusset_buf_alloc", buf_alloc),
            ("gusset_buf_free", buf_free),
            ("gusset_handle_ring", handle_ring),
        ];

        for (name, call) in calls {
            let (handle, r) = open();
            let raw = Arc::as_ptr(&handle) as *mut Handle;
            let mut st = FfiStatus::ok();

            fault::arm();
            let rc = call(raw, &mut st);
            let code = st.code;
            // SAFETY: the export initialised `st`; every free below likewise.
            unsafe { gusset_status_free(&mut st) };
            assert_eq!(
                rc, FFI_PANIC,
                "{name}: an injected panic must report FFI_PANIC first"
            );
            assert_eq!(
                code, FFI_PANIC,
                "{name}: the status must carry the returned code"
            );
            assert!(
                handle.is_poisoned(),
                "{name}: a panic caught at the boundary left the handle unpoisoned (I2)"
            );

            let rc = submit(raw, &mut st);
            unsafe { gusset_status_free(&mut st) };
            assert_eq!(rc, FFI_POISONED, "{name}: a later submit must fail fast");
            let rc = buf_alloc(raw, &mut st);
            unsafe { gusset_status_free(&mut st) };
            assert_eq!(rc, FFI_POISONED, "{name}: a later buf_alloc must fail fast");

            assert!(handle.close().is_ok());
            // SAFETY: `r` is the read end this test opened.
            unsafe { libc::close(r) };
        }
    }

    /// The status a poisoned submit carries: code and the exact R10 text, with
    /// no source location (only a caught panic has one).
    fn assert_refused_as_poisoned(raw: *mut Handle, header: &CallHeader, why: &str) {
        let mut st = FfiStatus::ok();
        let mut ticket = 0u64;
        let input = [0u8; 1];
        // SAFETY: `raw` is live for the call; every pointer is local.
        let rc = unsafe { gusset_submit(raw, header, input.as_ptr(), 1, 0, &mut ticket, &mut st) };
        let (code, line) = (st.code, st.line);
        // SAFETY: the export initialised msg/msg_len as a valid (ptr, len) pair.
        let msg = unsafe {
            if st.msg.is_null() {
                String::new()
            } else {
                String::from_utf8_lossy(std::slice::from_raw_parts(st.msg, st.msg_len)).into_owned()
            }
        };
        // SAFETY: the export initialised `st`.
        unsafe { gusset_status_free(&mut st) };
        assert_eq!(
            rc, FFI_POISONED,
            "{why}: submit must be refused as poisoned"
        );
        assert_eq!(code, FFI_POISONED, "{why}: the status must carry the code");
        assert_eq!(msg, "handle is poisoned", "{why}: R10 text");
        assert_eq!(line, 0, "{why}: a poisoned refusal has no source location");
        assert_eq!(ticket, 0, "{why}: a refused submit must not mint a ticket");
    }

    /// R10, both ways a handle gets poisoned: a panic caught at the export
    /// (FFI_PANIC) and a panic inside the engine on a worker. Each must leave
    /// the next `gusset_submit` answering FFI_POISONED with the R10 text, ahead
    /// of every other validation, so a header that would otherwise be refused
    /// as malformed still reads as poisoned.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
    )]
    fn submit_after_a_panic_is_refused_with_handle_is_poisoned() {
        // Poisoned by an FFI_PANIC.
        let (handle, r) = open();
        let raw = Arc::as_ptr(&handle) as *mut Handle;
        let mut st = FfiStatus::ok();
        fault::arm();
        assert_eq!(submit(raw, &mut st), FFI_PANIC);
        // SAFETY: the export initialised `st`.
        unsafe { gusset_status_free(&mut st) };
        let ok_header = CallHeader::default();
        assert_refused_as_poisoned(raw, &ok_header, "after FFI_PANIC");
        let bad_flags = CallHeader {
            flags: !0,
            ..CallHeader::default()
        };
        assert_refused_as_poisoned(raw, &bad_flags, "after FFI_PANIC, unknown flag bits");
        assert!(handle.close().is_ok());
        // SAFETY: `r` is the read end this test opened.
        unsafe { libc::close(r) };

        // Poisoned by the engine panicking on a worker (diagnostic mode 1).
        let (handle, r) = open();
        let raw = Arc::as_ptr(&handle) as *mut Handle;
        let diag = CallHeader {
            flags: crate::header::GUSSET_FLAG_DIAGNOSTIC_ENGINE,
            ..CallHeader::default()
        };
        let mut st = FfiStatus::ok();
        let mut ticket = 0u64;
        let input = [1u8];
        // SAFETY: `raw` is live; every pointer is local.
        let rc = unsafe { gusset_submit(raw, &diag, input.as_ptr(), 1, 0, &mut ticket, &mut st) };
        assert_eq!(rc, FFI_OK);
        // The completion record is written after the worker latched the poison.
        let mut rec = [0u8; 8];
        // SAFETY: reading 8 bytes into a local buffer from the pipe this test owns.
        let n = unsafe { libc::read(r, rec.as_mut_ptr() as *mut libc::c_void, 8) };
        assert_eq!(n, 8, "no completion record for the panicking job");
        assert_refused_as_poisoned(raw, &ok_header, "after an engine panic on a worker");
        assert!(handle.close().is_ok());
        // SAFETY: `r` is the read end this test opened.
        unsafe { libc::close(r) };
    }
}

/// The caller's own bad arguments reach a C host as `FFI_BAD_ARG`, not
/// `FFI_ERR` (`DECISIONS.md` 2026-10-24): the pool size, a negative or non-FIFO
/// completion descriptor, unknown `CallHeader` flag bits, and a buffer length of
/// zero or over the ceiling. Go validates the pool size and the buffer length
/// before it calls in and never builds a bad descriptor or flag word, so none
/// of this is reachable from the public Go API; the exports are driven here
/// directly.
///
/// Every refusal outside that list keeps `FFI_ERR`, and the last test says so.
#[cfg(test)]
mod argument_refusal_tests {
    use super::*;
    use crate::header::GUSSET_FLAG_DIAGNOSTIC_ENGINE;
    use crate::pool::MAX_POOL_SIZE;

    /// The status's message, with the status freed.
    fn take_msg(st: &mut FfiStatus) -> String {
        let msg = if st.msg.is_null() {
            String::new()
        } else {
            // SAFETY: a non-null `msg` is `msg_len` bytes the export allocated.
            let bytes = unsafe { std::slice::from_raw_parts(st.msg, st.msg_len) };
            String::from_utf8_lossy(bytes).into_owned()
        };
        // SAFETY: the export initialised `st`.
        unsafe { gusset_status_free(st) };
        msg
    }

    /// Calls `gusset_handle_open`, returning its code, the status code it wrote
    /// and the message. A handle it opened is closed again.
    fn open_with(pool_size: u32, fd: i32) -> (i32, i32, String) {
        let mut handle: *mut Handle = ptr::null_mut();
        let mut st = FfiStatus::ok();
        // SAFETY: `handle` and `st` are valid locals.
        let rc = unsafe { gusset_handle_open(pool_size, fd, &mut handle, &mut st) };
        let code = st.code;
        let msg = take_msg(&mut st);
        if rc == FFI_OK {
            // SAFETY: the open succeeded, so this is a live handle.
            let mut close_st = FfiStatus::ok();
            assert_eq!(
                unsafe { gusset_handle_close(handle, &mut close_st) },
                FFI_OK
            );
        } else {
            assert!(handle.is_null(), "a refused open wrote a handle");
        }
        (rc, code, msg)
    }

    fn pipe() -> (i32, i32) {
        let mut fds = [0i32; 2];
        // SAFETY: `fds` is a valid two-element array for pipe(2) to fill.
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0, "pipe() failed");
        (fds[0], fds[1])
    }

    fn close_fd(fd: i32) {
        // SAFETY: the test owns `fd`.
        unsafe { libc::close(fd) };
    }

    fn assert_bad_arg(got: (i32, i32, String), what: &str, needle: &str) {
        let (rc, code, msg) = got;
        assert_eq!(rc, FFI_BAD_ARG, "{what}: returned code (message: {msg})");
        assert_eq!(code, FFI_BAD_ARG, "{what}: status code (message: {msg})");
        assert!(msg.contains(needle), "{what}: message was {msg:?}");
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
    )]
    fn open_refuses_its_arguments_as_bad_arg() {
        let (r, w) = pipe();

        assert_bad_arg(
            open_with(MAX_POOL_SIZE as u32 + 1, w),
            "pool size over the ceiling",
            "exceeds maximum",
        );
        assert_bad_arg(
            open_with(u32::MAX, w),
            "pool size u32::MAX",
            "exceeds maximum",
        );
        assert_bad_arg(open_with(1, -1), "negative fd", "non-negative");

        // Open, writable, and not a FIFO.
        // SAFETY: a NUL-terminated path; the descriptor is closed below.
        let file = unsafe { libc::open(c"/dev/null".as_ptr(), libc::O_WRONLY) };
        assert!(file >= 0, "cannot open /dev/null");
        assert_bad_arg(
            open_with(1, file),
            "a non-FIFO descriptor",
            "not the write end",
        );
        close_fd(file);

        // The read end is a FIFO, but not open for writing.
        assert_bad_arg(
            open_with(1, r),
            "the read end of a pipe",
            "not the write end",
        );

        // A descriptor that is not open at all. i32::MAX, not a just-closed
        // pipe end: tests in this binary open pipes concurrently, and a number
        // another test has been handed since would be a valid descriptor here.
        assert_bad_arg(
            open_with(1, i32::MAX),
            "a descriptor that is not open",
            "not the write end",
        );

        // Control: the same pipe opens with valid arguments, so the refusals
        // above were about the arguments.
        let (rc, code, msg) = open_with(1, w);
        assert_eq!((rc, code), (FFI_OK, FFI_OK), "a valid open: {msg}");
        close_fd(r);
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
    )]
    fn submit_refuses_unknown_flag_bits_as_bad_arg() {
        let (r, w) = pipe();
        let handle = match Handle::open(1, w) {
            Ok(h) => h,
            Err(e) => panic!("open failed: {e}"),
        };
        let raw = Arc::as_ptr(&handle) as *mut Handle;
        let input = [0u8; 1];

        let bad = CallHeader {
            flags: GUSSET_FLAG_DIAGNOSTIC_ENGINE | (1 << 31),
            ..CallHeader::default()
        };
        let mut ticket = 0u64;
        let mut st = FfiStatus::ok();
        // SAFETY: `raw` is live; every pointer is local.
        let rc = unsafe { gusset_submit(raw, &bad, input.as_ptr(), 1, 0, &mut ticket, &mut st) };
        let code = st.code;
        let msg = take_msg(&mut st);
        assert_eq!(rc, FFI_BAD_ARG, "unknown flag bits: {msg}");
        assert_eq!(code, FFI_BAD_ARG, "unknown flag bits, status: {msg}");
        assert!(msg.contains("unknown CallHeader flag"), "{msg:?}");
        assert!(
            !handle.is_poisoned(),
            "a refused argument poisoned the handle"
        );

        assert!(handle.close().is_ok());
        close_fd(r);
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
    )]
    fn buf_alloc_refuses_a_bad_length_as_bad_arg() {
        let (r, w) = pipe();
        let handle = match Handle::open(1, w) {
            Ok(h) => h,
            Err(e) => panic!("open failed: {e}"),
        };
        let raw = Arc::as_ptr(&handle) as *mut Handle;

        for (len, needle) in [
            (0usize, "greater than zero"),
            (crate::pool::sys::MAX_BUFFER_BYTES + 1, "exceeds maximum"),
        ] {
            let (mut id, mut p) = (0u64, ptr::null_mut());
            let mut st = FfiStatus::ok();
            // SAFETY: `raw` is live; every pointer is local.
            let rc = unsafe { gusset_buf_alloc(raw, len, &mut id, &mut p, &mut st) };
            let code = st.code;
            let msg = take_msg(&mut st);
            assert_eq!(rc, FFI_BAD_ARG, "length {len}: {msg}");
            assert_eq!(code, FFI_BAD_ARG, "length {len}, status: {msg}");
            assert!(msg.contains(needle), "length {len}: {msg:?}");
            assert_eq!(id, 0, "a refused length registered a buffer");
        }

        // Control: a valid length allocates.
        let (mut id, mut p) = (0u64, ptr::null_mut());
        let mut st = FfiStatus::ok();
        // SAFETY: as above.
        let rc = unsafe { gusset_buf_alloc(raw, 64, &mut id, &mut p, &mut st) };
        assert_eq!(rc, FFI_OK, "a valid length: {}", take_msg(&mut st));
        assert!(handle.buf_free(id).is_ok());

        assert!(handle.close().is_ok());
        close_fd(r);
    }

    /// The change is the enumerated refusals and nothing more: a refusal that
    /// is not the caller's argument stays `FFI_ERR`.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
    )]
    fn refusals_outside_the_argument_list_stay_ffi_err() {
        let (r, w) = pipe();
        let handle = match Handle::open(1, w) {
            Ok(h) => h,
            Err(e) => panic!("open failed: {e}"),
        };
        let raw = Arc::as_ptr(&handle) as *mut Handle;

        // An unknown input buffer id is neither a flag nor a length.
        let header = CallHeader::default();
        let mut ticket = 0u64;
        let mut st = FfiStatus::ok();
        // SAFETY: `raw` is live; every pointer is local.
        let rc =
            unsafe { gusset_submit(raw, &header, ptr::null(), 0, u64::MAX, &mut ticket, &mut st) };
        let msg = take_msg(&mut st);
        assert_eq!(rc, FFI_ERR, "an unknown buffer id: {msg}");
        assert!(msg.contains("not found"), "{msg:?}");

        // A ticket nobody holds.
        let (mut id, mut p, mut n) = (0u64, ptr::null_mut(), 0usize);
        let mut st = FfiStatus::ok();
        // SAFETY: as above.
        let rc = unsafe { gusset_take(raw, u64::MAX, &mut id, &mut p, &mut n, &mut st) };
        let msg = take_msg(&mut st);
        assert_eq!(rc, FFI_ERR, "an unknown ticket: {msg}");

        assert!(handle.close().is_ok());
        close_fd(r);
    }
}

/// Held by every unit test that logs a line and then drains the process-wide
/// log ring to find it, and by every one that reads or overflows the ring or
/// the dropped-lines counter (`log_reentry_tests`). Draining consumes, and
/// tests in this binary run in parallel, so without it one test's drain can
/// take another's line between that test's log and its own drain, and the
/// overflow test's filler can evict it.
#[cfg(test)]
pub(crate) static LOG_RING_DRAIN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A panic caught inside `gusset_shutdown` or `gusset_init` is reported as
/// `FFI_PANIC`. Both returned `FFI_ERR`, and for shutdown that is the
/// drain-budget-expired code, so Go told the caller "work still in flight" when
/// the truth was "shutdown itself failed; drain state unknown".
///
/// The fault trips before `pool::shutdown` runs, so this never sets the
/// process-wide shutdown latch under the other tests in this binary.
#[cfg(test)]
mod lifecycle_panic_tests {
    use super::*;

    #[test]
    fn a_panic_inside_shutdown_is_not_reported_as_budget_expiry() {
        fault::arm();
        // SAFETY: no pointer arguments.
        let rc = unsafe { gusset_shutdown(0) };
        assert_eq!(rc, FFI_PANIC, "a caught shutdown panic must be FFI_PANIC");
        assert_ne!(rc, FFI_ERR, "FFI_ERR means the drain budget expired");
        assert!(
            !crate::pool::is_shutting_down(),
            "the injected fault must stop shutdown before it latches"
        );
    }

    #[test]
    fn a_panic_inside_init_is_reported_as_a_panic() {
        fault::arm();
        // SAFETY: no pointer arguments.
        let rc = unsafe { gusset_init() };
        assert_eq!(rc, FFI_PANIC);
    }

    /// `gusset_init(void)` has no status out-parameter, so the panic text is
    /// reported only through the log ring; `ffi.Init` drains it from there.
    #[test]
    fn an_init_panic_text_lands_in_the_log_ring() {
        let _drain = LOG_RING_DRAIN_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        fault::arm();
        // SAFETY: no pointer arguments.
        assert_eq!(unsafe { gusset_init() }, FFI_PANIC);

        // Other tests in this binary log too, so read the whole ring and look
        // for the line rather than expecting it to be the only one.
        let mut drained = Vec::new();
        loop {
            let mut buf = vec![0u8; LOG_RING_CAPACITY];
            let mut written = 0usize;
            // SAFETY: `buf` is writable for `buf.len()` bytes and `written` is a valid out pointer.
            unsafe { gusset_drain_logs(buf.as_mut_ptr(), buf.len(), &mut written) };
            if written == 0 {
                break;
            }
            drained.extend_from_slice(&buf[..written]);
        }
        let text = String::from_utf8_lossy(&drained);
        assert!(
            text.lines().any(|l| l.contains("gusset: init panicked: ")),
            "the init panic text never reached the log ring: {text:?}"
        );
    }
}
