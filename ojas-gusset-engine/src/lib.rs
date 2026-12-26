//! One static library for the Go process (R14).
//!
//! `ojas-capi` is an rlib. This crate is the only `staticlib`, and its
//! archive is `libgusset.a` because cgo passes `-lgusset`.
#![deny(missing_docs)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

mod plugin_dl;

// Counting is installed so `gusset.Stats` and `AdviseMemoryLimit` can see Rust
// heap bytes. It forwards each allocation to `System` and returns a null
// pointer when that allocation fails. Infallible Rust allocations (`vec!`,
// `format!`, channels) still abort the process when they fail: nothing here
// installs an allocation-error hook. So every allocation on an engine path
// that scales with a model, a batch or a caller's input is made fallibly
// (`try_reserve`), and its failure comes back to Go as `E_CAPACITY`.
//
// `Ceiling` sits in front and enforces `ojas_set_heap_ceiling`, which is how
// a host (and `TestHeapCeilingIsACleanError` in go/) makes an allocation
// fail on purpose and checks that it was a fallible one.
#[global_allocator]
static GLOBAL: Ceiling<gusset::Counting<System>> = Ceiling {
    inner: gusset::Counting::new(System),
};

/// The Rust heap ceiling in bytes, compared with gusset's live byte count.
/// [`NO_HEAP_CEILING`] is none, the default.
static HEAP_CEILING: AtomicU64 = AtomicU64::new(NO_HEAP_CEILING);

/// [`ojas_set_heap_ceiling`]'s "no ceiling".
pub const NO_HEAP_CEILING: u64 = u64::MAX;

/// Requests smaller than this are never refused by the ceiling. The engine's
/// infallible allocations (error text, headers, option records) are all far
/// below it, so a ceiling never turns one of them into an abort. A request at
/// or above it is model-sized and must already be fallible.
pub const HEAP_CEILING_MIN_REQUEST: usize = 1 << 20;

/// A `GlobalAlloc` that returns null for a request of at least
/// [`HEAP_CEILING_MIN_REQUEST`] bytes when the live Rust heap plus the bytes
/// it adds would pass [`HEAP_CEILING`]. Everything else goes to `inner`.
struct Ceiling<A> {
    inner: A,
}

/// `request` bytes asked for, `added` of them new to the heap.
fn over_ceiling(request: usize, added: usize) -> bool {
    if request < HEAP_CEILING_MIN_REQUEST {
        return false;
    }
    let ceiling = HEAP_CEILING.load(Ordering::Relaxed);
    if ceiling == NO_HEAP_CEILING {
        return false;
    }
    // Atomic load only: this allocates nothing and never calls external hooks.
    let live = gusset::host_live_bytes() as u64;
    live.saturating_add(added as u64) > ceiling
}

// SAFETY: every method forwards to `inner` with the caller's arguments, or
// returns null, which `GlobalAlloc` allows for any failed request.
unsafe impl<A: GlobalAlloc> GlobalAlloc for Ceiling<A> {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if over_ceiling(layout.size(), layout.size()) {
            return std::ptr::null_mut();
        }
        // SAFETY: the caller's contract for `alloc`, passed through.
        unsafe { self.inner.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if over_ceiling(layout.size(), layout.size()) {
            return std::ptr::null_mut();
        }
        // SAFETY: the caller's contract for `alloc_zeroed`, passed through.
        unsafe { self.inner.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract for `dealloc`, passed through.
        unsafe { self.inner.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size > layout.size() && over_ceiling(new_size, new_size - layout.size()) {
            // Null leaves the old block valid, as a failed realloc must.
            return std::ptr::null_mut();
        }
        // SAFETY: the caller's contract for `realloc`, passed through.
        unsafe { self.inner.realloc(ptr, layout, new_size) }
    }
}

/// Returns the compiled C-ABI and wire protocol version
/// ([`ojas_capi::OJAS_ABI_VERSION`]).
///
/// Pure, panic-free, allocation-free, and safe to call before
/// [`ojas_engine_init`]. Called by Go during package initialization and engine
/// startup to fail fast when Go and Rust builds disagree on the `ojas_*`
/// exports, opcode table, or TLV layout. Does not touch `LAST_ERROR`.
#[no_mangle]
pub extern "C" fn ojas_abi_version() -> u32 {
    ojas_capi::OJAS_ABI_VERSION
}

/// Sets the Rust heap ceiling and returns the previous one.
/// [`NO_HEAP_CEILING`] (`u64::MAX`) removes it.
///
/// While a ceiling is set, a single allocation of at least
/// [`HEAP_CEILING_MIN_REQUEST`] bytes that would take the live Rust heap
/// (gusset's `Stats` count) past it fails. A fallible allocation reports
/// that as an error; an infallible one would abort the process, which is
/// the bug the ceiling exists to expose. Smaller allocations are never
/// refused. The ceiling is process-wide and takes effect at once. It does
/// not count device memory or gusset buffers, and it is not
/// `SetMemoryCeiling`, which caps what sessions may charge.
#[no_mangle]
pub extern "C" fn ojas_set_heap_ceiling(bytes: u64) -> u64 {
    HEAP_CEILING.swap(bytes, Ordering::Relaxed)
}

/// Maximum byte length accepted by [`ojas_set_model_root`],
/// [`ojas_set_plugin_root`], and [`ojas_set_cuda_plugin`].
///
/// Matches [`ojas_capi::INLINE_PATH_MAX`] (4096 bytes) and is bounded by
/// `isize::MAX as usize` so `std::slice::from_raw_parts` is never called with
/// an out-of-range length.
pub const MAX_MODEL_ROOT_BYTES: usize = ojas_capi::INLINE_PATH_MAX;
const _: () = assert!(MAX_MODEL_ROOT_BYTES <= isize::MAX as usize);

/// Read and validate an FFI UTF-8 path argument bounded by
/// [`MAX_MODEL_ROOT_BYTES`].
///
/// # Safety
/// When `len` is non-zero and at most [`MAX_MODEL_ROOT_BYTES`], `ptr` must be
/// readable for `len` bytes for the lifetime `'a`. `ptr` may be null when
/// `len` is 0.
unsafe fn read_ffi_path_arg<'a>(
    ptr: *const u8,
    len: usize,
    label: &str,
) -> Result<&'a str, String> {
    let bytes = if len == 0 {
        &[][..]
    } else if ptr.is_null() {
        return Err(format!("{label} pointer is null"));
    } else if len > MAX_MODEL_ROOT_BYTES {
        return Err(format!(
            "{label} length {len} exceeds maximum of {MAX_MODEL_ROOT_BYTES} bytes"
        ));
    } else {
        // SAFETY: `len` is non-zero and at most `MAX_MODEL_ROOT_BYTES`
        // (`<= isize::MAX as usize`), `ptr` is non-null, and the caller
        // keeps `ptr` valid for `len` bytes for `'a`.
        unsafe { std::slice::from_raw_parts(ptr, len) }
    };
    std::str::from_utf8(bytes).map_err(|_| format!("{label} is not utf-8"))
}

/// # Safety
/// When `len` is non-zero and at most [`MAX_MODEL_ROOT_BYTES`], `ptr` is
/// readable for `len` bytes for the duration of this call. `ptr` may be null
/// when `len` is 0. The bytes are copied before return.
#[no_mangle]
pub unsafe extern "C" fn ojas_set_model_root(ptr: *const u8, len: usize) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: caller upholds this function's `# Safety` contract for the
        // duration of this call.
        let text = match unsafe { read_ffi_path_arg(ptr, len, "model root") } {
            Ok(text) => text,
            Err(err) => {
                ojas_capi::set_last_error(err);
                return -1;
            }
        };
        match ojas_capi::set_model_root(text) {
            Ok(()) => {
                ojas_capi::clear_last_error();
                0
            }
            Err(err) => {
                ojas_capi::set_last_error(err);
                -1
            }
        }
    }));
    match result {
        Ok(code) => code,
        Err(_) => {
            ojas_capi::set_last_error("Rust panic in ojas_set_model_root");
            -2
        }
    }
}

fn external_memory_stats() -> gusset::ExternalMemoryStats {
    let stats = ojas_capi::device_memory_stats();
    gusset::ExternalMemoryStats {
        device_live_bytes: usize::try_from(stats.device_live_bytes).unwrap_or(usize::MAX),
        unified_device_bytes: usize::try_from(stats.unified_device_bytes).unwrap_or(usize::MAX),
        parked_drops: stats.parked_drops,
    }
}

/// Registers ojas's opcode handlers on the first successful call.
///
/// Registers only ojas's opcodes via `gusset::register_engine`, leaving
/// unrelated handlers already registered in the process intact. If another
/// component already registered one of ojas's opcodes, initialization fails
/// and leaves the existing handler in place. A later call after a successful
/// install is a no-op: it does not clear or reinstall handlers.
#[no_mangle]
pub extern "C" fn ojas_engine_init() -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ojas_capi::register_plugin_loader(Arc::new(plugin_dl::DlPluginLoader));
        match ojas_capi::install_engine() {
            Ok(()) => {
                gusset::set_external_memory_hook(Some(external_memory_stats));
                ojas_capi::clear_last_error();
                0
            }
            Err(err) => {
                ojas_capi::set_last_error(err);
                -1
            }
        }
    }));
    match result {
        Ok(code) => code,
        Err(_) => {
            ojas_capi::set_last_error("Rust panic in ojas_engine_init");
            -2
        }
    }
}

/// Configure the trusted plugin root directory.
///
/// # Safety
/// When `len` is non-zero and at most [`MAX_MODEL_ROOT_BYTES`], `ptr` is
/// readable for `len` bytes for the duration of this call. `ptr` may be null
/// when `len` is 0. The bytes are copied before return.
#[no_mangle]
pub unsafe extern "C" fn ojas_set_plugin_root(ptr: *const u8, len: usize) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: caller upholds this function's `# Safety` contract for the
        // duration of this call.
        let text = match unsafe { read_ffi_path_arg(ptr, len, "plugin root") } {
            Ok(text) => text,
            Err(err) => {
                ojas_capi::set_last_error(err);
                return -1;
            }
        };
        match ojas_capi::set_plugin_root(text) {
            Ok(()) => {
                ojas_capi::clear_last_error();
                0
            }
            Err(err) => {
                ojas_capi::set_last_error(err);
                -1
            }
        }
    }));
    match result {
        Ok(code) => code,
        Err(_) => {
            ojas_capi::set_last_error("Rust panic in ojas_set_plugin_root");
            -2
        }
    }
}

/// Resolve, verify, handshake, and activate a CUDA plugin relative to the
/// configured plugin root.
///
/// # Safety
/// When `len` is non-zero and at most [`MAX_MODEL_ROOT_BYTES`], `ptr` is
/// readable for `len` bytes for the duration of this call. `ptr` may be null
/// when `len` is 0. The bytes are copied before return.
#[no_mangle]
pub unsafe extern "C" fn ojas_set_cuda_plugin(ptr: *const u8, len: usize) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: caller upholds this function's `# Safety` contract for the
        // duration of this call.
        let text = match unsafe { read_ffi_path_arg(ptr, len, "cuda plugin path") } {
            Ok(text) => text,
            Err(err) => {
                ojas_capi::set_last_error(err);
                return -1;
            }
        };
        ojas_capi::register_plugin_loader(Arc::new(plugin_dl::DlPluginLoader));
        match ojas_capi::set_cuda_plugin(text) {
            Ok(_) => {
                ojas_capi::clear_last_error();
                0
            }
            Err(err) => {
                ojas_capi::set_last_error(err);
                -1
            }
        }
    }));
    match result {
        Ok(code) => code,
        Err(_) => {
            ojas_capi::set_last_error("Rust panic in ojas_set_cuda_plugin");
            -2
        }
    }
}

/// Deactivate the active CUDA plugin.
#[no_mangle]
pub extern "C" fn ojas_clear_cuda_plugin() -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ojas_capi::clear_cuda_plugin();
        ojas_capi::clear_last_error();
        0
    }));
    match result {
        Ok(code) => code,
        Err(_) => {
            ojas_capi::set_last_error("Rust panic in ojas_clear_cuda_plugin");
            -2
        }
    }
}

/// Drops every session. Engine hooks stay registered.
#[no_mangle]
pub extern "C" fn ojas_engine_reset() {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ojas_capi::reset_sessions();
    }));
    if result.is_err() {
        ojas_capi::set_last_error("Rust panic in ojas_engine_reset");
    } else {
        ojas_capi::clear_last_error();
    }
}

#[no_mangle]
/// Executes or returns ojas last error len.
pub extern "C" fn ojas_last_error_len() -> usize {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ojas_capi::last_error().len()
    }))
    .unwrap_or(0)
}

/// # Safety
/// `dst` is writable for `cap` bytes when it is non-null. The bytes are
/// copied and the pointer is not stored.
#[no_mangle]
pub unsafe extern "C" fn ojas_copy_last_error(dst: *mut u8, cap: usize) -> usize {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if dst.is_null() || cap == 0 {
            return 0;
        }
        let msg = ojas_capi::last_error();
        let n = msg.len().min(cap);
        // SAFETY: `dst` is writable for `cap` bytes, and `n` is at most `cap`.
        unsafe {
            std::ptr::copy_nonoverlapping(msg.as_ptr(), dst, n);
        }
        n
    }))
    .unwrap_or(0)
}

/// Copies the current error in one call and returns its full length.
///
/// # Safety
/// `dst` is writable for `cap` bytes when it is non-null. The bytes are
/// copied and the pointer is not stored. When `cap` is shorter than the
/// message, the prefix is copied and the return value is the full length.
/// The staging buffer is the message's size, not `cap`'s, and is reserved
/// fallibly; if even that is refused, nothing is copied and 0 is returned.
#[no_mangle]
pub unsafe extern "C" fn ojas_take_last_error(dst: *mut u8, cap: usize) -> usize {
    /// Re-reads allowed when another thread replaces the message with a
    /// longer one between sizing the buffer and taking it.
    const ATTEMPTS: usize = 4;
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if dst.is_null() || cap == 0 {
            return ojas_capi::last_error().len();
        }
        // `cap` is the caller's buffer size, unbounded by anything here; only
        // the message is staged, so a huge `cap` allocates nothing extra.
        for _ in 0..ATTEMPTS {
            let len = cap.min(ojas_capi::last_error().len());
            let mut buf = Vec::new();
            if buf.try_reserve_exact(len).is_err() {
                return 0;
            }
            buf.resize(len, 0u8);
            let full = ojas_capi::take_last_error(&mut buf);
            if full > len && len < cap {
                // The message grew past the buffer it was sized for and was
                // left in place (`take_last_error` clears only on a whole
                // copy); size again.
                continue;
            }
            let n = full.min(len);
            // SAFETY: `dst` is writable for `cap` bytes; `n <= len <= cap`
            // and `buf` holds `len` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(buf.as_ptr(), dst, n);
            }
            return full;
        }
        0
    }))
    .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, MutexGuard};

    /// The heap ceiling, the last-error slot and gusset's handler registry
    /// are process-wide, so the tests here run one at a time.
    static SERIAL: Mutex<()> = Mutex::new(());

    fn serial() -> MutexGuard<'static, ()> {
        SERIAL.lock().unwrap_or_else(|err| err.into_inner())
    }

    /// One test owns the process-wide ceiling, so nothing runs beside it.
    #[test]
    fn the_heap_ceiling_refuses_only_large_requests_and_take_last_error_survives_it() {
        let _serial = serial();
        // A 4 MiB caller buffer, allocated while there is no ceiling.
        let cap = 4 * HEAP_CEILING_MIN_REQUEST;
        let mut dst: Vec<u8> = Vec::with_capacity(cap);

        assert_eq!(ojas_set_heap_ceiling(0), NO_HEAP_CEILING, "default is none");

        // At or above the floor: refused, and a fallible caller sees an error.
        let mut big: Vec<u8> = Vec::new();
        assert!(big.try_reserve_exact(HEAP_CEILING_MIN_REQUEST).is_err());
        // Growth past the floor through realloc is refused too, and the old
        // block survives it.
        let mut grown: Vec<u8> = Vec::with_capacity(1024);
        grown.extend_from_slice(&[7u8; 1024]);
        assert!(grown.try_reserve_exact(HEAP_CEILING_MIN_REQUEST).is_err());
        assert_eq!(grown, vec![7u8; 1024]);
        // Below the floor: never refused, whatever the ceiling.
        let small = vec![1u8; HEAP_CEILING_MIN_REQUEST - 1];
        assert_eq!(small.len(), HEAP_CEILING_MIN_REQUEST - 1);
        drop(small);

        // The caller's `cap` is past the floor: before the fix this staged
        // `vec![0u8; cap]`, which the ceiling refuses, and an infallible
        // `vec!` that cannot allocate aborts the process (this test binary).
        ojas_capi::set_last_error("boom");
        // SAFETY: `dst` has `cap` bytes of capacity; the call writes at most
        // `cap` and the length is set from what it reports.
        let full = unsafe { ojas_take_last_error(dst.as_mut_ptr(), cap) };
        assert_eq!(full, 4);
        // SAFETY: the call wrote `full` bytes at the front of `dst`.
        unsafe { dst.set_len(full) };
        assert_eq!(dst, b"boom");
        assert_eq!(ojas_capi::last_error(), "", "a whole copy clears it");

        // A short buffer gets the prefix, the full length, and keeps the text.
        ojas_capi::set_last_error("hello world");
        let mut short = [0u8; 5];
        // SAFETY: `short` is writable for 5 bytes.
        let full = unsafe { ojas_take_last_error(short.as_mut_ptr(), short.len()) };
        assert_eq!((full, &short), (11, b"hello"));
        assert_eq!(ojas_capi::last_error(), "hello world");

        // A device upload's host staging copy (`Tensor::to_ne_bytes`) that
        // the allocator refuses is the kinded capacity error Go maps to
        // ErrCapacity, not an unkinded range error.
        let tensor = {
            ojas_set_heap_ceiling(NO_HEAP_CEILING);
            let budget = ojas_core::Budget::new(1 << 30);
            let t = ojas_core::Tensor::zeros(
                &[HEAP_CEILING_MIN_REQUEST],
                ojas_core::DType::F32,
                &budget,
            )
            .unwrap();
            ojas_set_heap_ceiling(0);
            (t, budget)
        };
        match tensor.0.to_ne_bytes() {
            Err(ojas_core::OjasError::CapacityExceeded { requested, .. }) => {
                assert_eq!(requested, 4 * HEAP_CEILING_MIN_REQUEST as u64);
            }
            other => panic!("to_ne_bytes under the ceiling: {other:?}"),
        }
        drop(tensor);

        // Lifted: the large request goes through.
        assert_eq!(ojas_set_heap_ceiling(NO_HEAP_CEILING), 0);
        assert!(big.try_reserve_exact(HEAP_CEILING_MIN_REQUEST).is_ok());
        ojas_capi::clear_last_error();
    }

    /// `opcode` is registered with gusset, found by asking to register it: a
    /// duplicate is refused and the first handler stays.
    fn is_registered(opcode: u32) -> bool {
        match gusset::register_engine(opcode, |_ctx, _input| Ok(Vec::<u8>::new())) {
            Ok(()) => false,
            Err(err) => {
                assert!(err.contains("already registered"), "opcode {opcode}: {err}");
                true
            }
        }
    }

    #[test]
    fn abi_version_matches_capi_and_leaves_last_error_untouched() {
        let _serial = serial();
        ojas_capi::set_last_error("keep me");
        assert_eq!(ojas_abi_version(), ojas_capi::OJAS_ABI_VERSION);
        assert!(ojas_abi_version() >= 1);
        assert_eq!(ojas_capi::last_error(), "keep me");
        ojas_capi::clear_last_error();
    }

    /// `ojas_engine_init` may be called again, and from many threads at once.
    /// Every call reports success. The first installs the ojas opcodes without
    /// clearing handlers registered before startup, and a later call neither
    /// clears the registry (which would drop a handler another component
    /// registered before or after the install) nor registers again.
    #[test]
    fn engine_init_installs_once_and_a_second_call_changes_nothing() {
        let _serial = serial();

        // A handler registered before the first init, on an opcode ojas does
        // not use, must survive startup.
        const PRE_EXISTING_COMPONENT: u32 = 9_998;
        assert!(!ojas_capi::engine::OPCODES.contains(&PRE_EXISTING_COMPONENT));
        assert!(
            !is_registered(PRE_EXISTING_COMPONENT),
            "the probe registers it before first init"
        );

        let codes: Vec<i32> = std::thread::scope(|scope| {
            // Clippy 1.101 calls this closure redundant, but on the 1.100 MSRV an
            // `extern "C"` fn item does not implement `FnOnce`.
            #[allow(clippy::redundant_closure)]
            let racers: Vec<_> = (0..8).map(|_| scope.spawn(|| ojas_engine_init())).collect();
            racers.into_iter().map(|r| r.join().unwrap()).collect()
        });
        assert_eq!(codes, [0; 8], "racing first calls");
        assert_eq!(ojas_capi::last_error(), "");
        assert!(
            is_registered(PRE_EXISTING_COMPONENT),
            "first init cleared a handler registered before startup"
        );
        for op in ojas_capi::engine::OPCODES {
            assert!(is_registered(op), "opcode {op} is not installed");
        }

        // A handler registered after the install, on an opcode ojas does not
        // use, must outlive another init: a clear would drop it.
        const OTHER_COMPONENT: u32 = 9_999;
        assert!(!ojas_capi::engine::OPCODES.contains(&OTHER_COMPONENT));
        assert!(!is_registered(OTHER_COMPONENT), "the probe registers it");
        ojas_capi::set_last_error("stale");
        assert_eq!(ojas_engine_init(), 0, "a second call");
        assert_eq!(ojas_capi::last_error(), "", "success clears the error");
        assert!(
            is_registered(PRE_EXISTING_COMPONENT),
            "a second init cleared a pre-existing component's handler"
        );
        assert!(
            is_registered(OTHER_COMPONENT),
            "a second init cleared another component's handler"
        );
        for op in ojas_capi::engine::OPCODES {
            assert!(is_registered(op), "opcode {op} was lost by a second init");
        }
    }

    /// End-to-end POSIX `dlopen` test:
    /// - verifies `ojas_set_plugin_root` / `ojas_set_cuda_plugin` / `ojas_clear_cuda_plugin`;
    /// - refuses a mismatched-ABI shared library cleanly without activating it;
    /// - if sibling `libojas_cuda.so` is built, loads it via `dlopen`, passes the
    ///   ABI v1 handshake, and confirms `ojas_clear_cuda_plugin` restores clean state.
    #[test]
    fn dlopen_cuda_plugin_handshake_and_mismatch_refusal() {
        let _serial = serial();
        assert_eq!(ojas_engine_init(), 0);
        ojas_clear_cuda_plugin();

        let dir =
            std::env::temp_dir().join(format!("ojas-gusset-dlopen-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let root_str = dir.to_str().unwrap();
        assert_eq!(
            unsafe { ojas_set_plugin_root(root_str.as_ptr(), root_str.len()) },
            0
        );

        // Compile a tiny mock shared library with a mismatched ABI version (99)
        // if a C compiler is available, and verify handshake refusal.
        let bad_c = dir.join("bad_abi.c");
        let bad_so = dir.join("libbad_abi.so");
        std::fs::write(
            &bad_c,
            r#"
#include <stdint.h>
#include <stddef.h>
typedef struct {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t struct_align;
    uint32_t device_code;
    uint64_t capabilities;
    uint8_t contract_hash[32];
    uint8_t plugin_name[64];
    uint32_t plugin_name_len;
    uint8_t ojas_pin[64];
    uint32_t ojas_pin_len;
} PluginInfo;
int32_t ojas_plugin_info(PluginInfo* out) {
    if (!out) return -3;
    out->abi_version = 99;
    out->struct_size = (uint32_t)sizeof(PluginInfo);
    out->struct_align = (uint32_t)_Alignof(PluginInfo);
    out->device_code = 5;
    out->capabilities = 0;
    out->plugin_name_len = 0;
    out->ojas_pin_len = 0;
    return 0;
}
uint32_t ojas_plugin_abi_fields(uint32_t* offsets, uint32_t* sizes, uint32_t cap) {
    (void)offsets; (void)sizes; (void)cap;
    return 20;
}
int32_t ojas_plugin_open(uint64_t b, uint64_t* h, uint8_t* e, size_t ec, size_t* el) { return -10; }
int32_t ojas_plugin_rebudget(uint64_t h, uint64_t b, uint64_t* o, uint8_t* e, size_t ec, size_t* el) { return -10; }
int32_t ojas_plugin_close(uint64_t h) { return 0; }
int32_t ojas_plugin_memory_probe(uint64_t h, void* m, uint8_t* e, size_t ec, size_t* el) { return -10; }
int32_t ojas_plugin_tensor_upload(uint64_t h, uint32_t d, const size_t* s, size_t sl, const uint8_t* p, size_t pl, uint64_t* id, uint8_t* e, size_t ec, size_t* el) { return -10; }
int32_t ojas_plugin_tensor_download(uint64_t h, uint64_t id, size_t o, size_t l, uint8_t* d, size_t dc, size_t* ol, uint8_t* e, size_t ec, size_t* el) { return -10; }
int32_t ojas_plugin_tensor_free(uint64_t h, uint64_t id) { return 0; }
int32_t ojas_plugin_dispatch(uint64_t h, uint32_t op, const uint8_t* rq, size_t rql, uint8_t* rs, size_t rsc, size_t* rsl, uint8_t* e, size_t ec, size_t* el) { return -10; }
"#,
        )
        .unwrap();

        let status = std::process::Command::new("cc")
            .args([
                "-shared",
                "-fPIC",
                bad_c.to_str().unwrap(),
                "-o",
                bad_so.to_str().unwrap(),
            ])
            .status();
        if let Ok(st) = status {
            if st.success() {
                let rel = "libbad_abi.so";
                let rc = unsafe { ojas_set_cuda_plugin(rel.as_ptr(), rel.len()) };
                assert_eq!(rc, -1, "mismatched ABI version must be refused");
                let err = ojas_capi::last_error();
                assert!(
                    err.contains("ABI mismatch"),
                    "expected ABI mismatch, got: {err}"
                );
                assert!(ojas_capi::active_cuda_plugin_info().is_none());

                // Also verify that a shared library with matching ABI version
                // (2) and struct sizes/alignments but swapped equal-width
                // fields in PluginMemory is refused by ojas_plugin_abi_fields.
                let swapped_c = dir.join("swapped_fields.c");
                let swapped_so = dir.join("libswapped_fields.so");
                let host_fields = ojas_capi::plugin_abi_field_layout();
                let mut offsets = host_fields.offsets;
                offsets.swap(17, 18); // swap PluginMemory.resident_bytes and pool_cache_bytes
                let offsets_init = offsets
                    .iter()
                    .map(|v| v.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                let sizes_init = host_fields
                    .sizes
                    .iter()
                    .map(|v| v.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                std::fs::write(
                    &swapped_c,
                    format!(
                        r#"
#include <stdint.h>
#include <stddef.h>
#include <string.h>
typedef struct {{
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t struct_align;
    uint32_t device_code;
    uint64_t capabilities;
    uint8_t contract_hash[32];
    uint8_t plugin_name[64];
    uint32_t plugin_name_len;
    uint8_t ojas_pin[64];
    uint32_t ojas_pin_len;
}} PluginInfo;
int32_t ojas_plugin_info(PluginInfo* out) {{
    if (!out) return -3;
    memset(out, 0, sizeof(*out));
    out->abi_version = {abi_ver};
    out->struct_size = (uint32_t)sizeof(PluginInfo);
    out->struct_align = (uint32_t)_Alignof(PluginInfo);
    out->device_code = 5;
    memcpy(out->contract_hash, "ojas-cuda-plugin-abi-v2:20261218", 32);
    memcpy(out->plugin_name, "swapped", 7);
    out->plugin_name_len = 7;
    memcpy(out->ojas_pin, "deadbeef", 8);
    out->ojas_pin_len = 8;
    return 0;
}}
uint32_t ojas_plugin_abi_fields(uint32_t* offsets, uint32_t* sizes, uint32_t cap) {{
    static const uint32_t k_offsets[20] = {{ {offsets_init} }};
    static const uint32_t k_sizes[20] = {{ {sizes_init} }};
    uint32_t n = cap < 20 ? cap : 20;
    for (uint32_t i = 0; i < n; i++) {{
        if (offsets) offsets[i] = k_offsets[i];
        if (sizes) sizes[i] = k_sizes[i];
    }}
    return 20;
}}
int32_t ojas_plugin_open(uint64_t b, uint64_t* h, uint8_t* e, size_t ec, size_t* el) {{ return -10; }}
int32_t ojas_plugin_rebudget(uint64_t h, uint64_t b, uint64_t* o, uint8_t* e, size_t ec, size_t* el) {{ return -10; }}
int32_t ojas_plugin_close(uint64_t h) {{ return 0; }}
int32_t ojas_plugin_memory_probe(uint64_t h, void* m, uint8_t* e, size_t ec, size_t* el) {{ return -10; }}
int32_t ojas_plugin_tensor_upload(uint64_t h, uint32_t d, const size_t* s, size_t sl, const uint8_t* p, size_t pl, uint64_t* id, uint8_t* e, size_t ec, size_t* el) {{ return -10; }}
int32_t ojas_plugin_tensor_download(uint64_t h, uint64_t id, size_t o, size_t l, uint8_t* d, size_t dc, size_t* ol, uint8_t* e, size_t ec, size_t* el) {{ return -10; }}
int32_t ojas_plugin_tensor_free(uint64_t h, uint64_t id) {{ return 0; }}
int32_t ojas_plugin_dispatch(uint64_t h, uint32_t op, const uint8_t* rq, size_t rql, uint8_t* rs, size_t rsc, size_t* rsl, uint8_t* e, size_t ec, size_t* el) {{ return -10; }}
"#,
                        abi_ver = ojas_capi::plugin::PLUGIN_ABI_VERSION,
                    ),
                )
                .unwrap();
                let st2 = std::process::Command::new("cc")
                    .args([
                        "-shared",
                        "-fPIC",
                        swapped_c.to_str().unwrap(),
                        "-o",
                        swapped_so.to_str().unwrap(),
                    ])
                    .status()
                    .unwrap();
                assert!(st2.success(), "cc failed on swapped_fields.c");
                let rel_swapped = "libswapped_fields.so";
                let rc = unsafe { ojas_set_cuda_plugin(rel_swapped.as_ptr(), rel_swapped.len()) };
                assert_eq!(rc, -1, "swapped PluginMemory fields must be refused");
                let err = ojas_capi::last_error();
                assert!(
                    err.contains("PluginMemory.resident_bytes"),
                    "expected PluginMemory.resident_bytes mismatch, got: {err}"
                );
                assert!(ojas_capi::active_cuda_plugin_info().is_none());
            }
        }

        // If sibling libojas_cuda.so exists, copy it into the trusted root and
        // verify full dlopen + ABI v1 handshake + symlink refusal + clear.
        let sibling_so = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../ojas-cuda/target/debug/libojas_cuda.so");
        if sibling_so.is_file() {
            let dst = dir.join("libojas_cuda.so");
            std::fs::copy(&sibling_so, &dst).unwrap();
            let link = dir.join("symlink_cuda.so");
            std::os::unix::fs::symlink(&dst, &link).unwrap();

            let bad_link = "symlink_cuda.so";
            assert_eq!(
                unsafe { ojas_set_cuda_plugin(bad_link.as_ptr(), bad_link.len()) },
                -1
            );
            assert!(ojas_capi::last_error().contains("symbolic link"));

            let good = "libojas_cuda.so";
            assert_eq!(
                unsafe { ojas_set_cuda_plugin(good.as_ptr(), good.len()) },
                0,
                "valid libojas_cuda.so failed handshake: {}",
                ojas_capi::last_error()
            );
            assert!(ojas_capi::active_cuda_plugin_info().is_some());
            let info = ojas_capi::active_cuda_plugin_info().unwrap();
            assert_eq!(info.plugin_name, "ojas-cuda");
            assert_eq!(info.abi_version, ojas_capi::plugin::PLUGIN_ABI_VERSION);
            assert_eq!(info.device_code, 5);
        }

        ojas_clear_cuda_plugin();
        assert!(ojas_capi::active_cuda_plugin_info().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn external_memory_hook_surfaces_device_stats_without_affecting_heap_ceiling() {
        let _serial = serial();
        assert_eq!(ojas_engine_init(), 0);
        // `get_alloc_stats()` invokes the registered external memory hook
        // cleanly without panicking or recursing into the allocator.
        let stats = gusset::get_alloc_stats();
        let dev = ojas_capi::device_memory_stats();
        assert_eq!(
            stats.device_live_bytes,
            usize::try_from(dev.device_live_bytes).unwrap_or(usize::MAX)
        );
        assert_eq!(
            stats.unified_device_bytes,
            usize::try_from(dev.unified_device_bytes).unwrap_or(usize::MAX)
        );
        assert_eq!(stats.parked_drops, dev.parked_drops);
        // `host_live_bytes()` reads only the host heap atomic counter.
        assert!(gusset::host_live_bytes() <= stats.peak_bytes);
    }

    #[test]
    fn set_model_root_rejects_oversized_lengths_before_slice_creation() {
        let _serial = serial();
        let buf = *b"/";

        for len in [
            MAX_MODEL_ROOT_BYTES + 1,
            (isize::MAX as usize) + 1,
            usize::MAX,
        ] {
            ojas_capi::clear_last_error();
            // SAFETY: `len > MAX_MODEL_ROOT_BYTES` is rejected before
            // `std::slice::from_raw_parts` is called, so `buf` is never read
            // past its 1-byte extent.
            let rc = unsafe { ojas_set_model_root(buf.as_ptr(), len) };
            assert_eq!(rc, -1, "len={len} must be rejected");
            let err = ojas_capi::last_error();
            assert!(!err.is_empty(), "len={len} must set a last error");
            assert!(
                err.contains(&MAX_MODEL_ROOT_BYTES.to_string()),
                "len={len} error should mention the limit: {err}"
            );
        }

        // Preserve empty/null handling.
        ojas_capi::clear_last_error();
        // SAFETY: null pointer with zero length is explicitly allowed.
        assert_eq!(unsafe { ojas_set_model_root(std::ptr::null(), 0) }, -1);
        assert_eq!(
            ojas_capi::last_error(),
            "model root is empty or contains NUL"
        );

        ojas_capi::clear_last_error();
        // SAFETY: non-null pointer with zero length returns an empty slice.
        assert_eq!(unsafe { ojas_set_model_root(buf.as_ptr(), 0) }, -1);
        assert_eq!(
            ojas_capi::last_error(),
            "model root is empty or contains NUL"
        );

        ojas_capi::clear_last_error();
        // SAFETY: null pointer with non-zero length is rejected before reading.
        assert_eq!(unsafe { ojas_set_model_root(std::ptr::null(), 1) }, -1);
        assert_eq!(ojas_capi::last_error(), "model root pointer is null");

        // Valid directory path continues to succeed and clear last error.
        let dir = std::env::temp_dir();
        let dir_str = dir.to_str().expect("temp_dir is valid UTF-8");
        assert!(dir_str.len() <= MAX_MODEL_ROOT_BYTES);
        // SAFETY: `dir_str` is readable for `dir_str.len()` bytes.
        let rc = unsafe { ojas_set_model_root(dir_str.as_ptr(), dir_str.len()) };
        assert_eq!(
            rc,
            0,
            "valid directory should succeed: {}",
            ojas_capi::last_error()
        );
        assert_eq!(ojas_capi::last_error(), "");
    }

    #[test]
    fn set_plugin_root_rejects_oversized_lengths_before_slice_creation() {
        let _serial = serial();
        let buf = *b"/";

        for len in [
            MAX_MODEL_ROOT_BYTES + 1,
            (isize::MAX as usize) + 1,
            usize::MAX,
        ] {
            ojas_capi::clear_last_error();
            // SAFETY: `len > MAX_MODEL_ROOT_BYTES` is rejected before
            // `std::slice::from_raw_parts` is called, so `buf` is never read
            // past its 1-byte extent.
            let rc = unsafe { ojas_set_plugin_root(buf.as_ptr(), len) };
            assert_eq!(rc, -1, "len={len} must be rejected");
            let err = ojas_capi::last_error();
            assert!(!err.is_empty(), "len={len} must set a last error");
            assert!(
                err.contains(&MAX_MODEL_ROOT_BYTES.to_string()),
                "len={len} error should mention the limit: {err}"
            );
        }

        // Preserve empty/null/non-UTF-8 handling.
        ojas_capi::clear_last_error();
        // SAFETY: null pointer with zero length is explicitly allowed.
        assert_eq!(unsafe { ojas_set_plugin_root(std::ptr::null(), 0) }, -1);
        assert_eq!(
            ojas_capi::last_error(),
            "plugin root is empty or contains NUL"
        );

        ojas_capi::clear_last_error();
        // SAFETY: non-null pointer with zero length returns an empty slice.
        assert_eq!(unsafe { ojas_set_plugin_root(buf.as_ptr(), 0) }, -1);
        assert_eq!(
            ojas_capi::last_error(),
            "plugin root is empty or contains NUL"
        );

        ojas_capi::clear_last_error();
        // SAFETY: null pointer with non-zero length is rejected before reading.
        assert_eq!(unsafe { ojas_set_plugin_root(std::ptr::null(), 1) }, -1);
        assert_eq!(ojas_capi::last_error(), "plugin root pointer is null");

        let bad_utf8 = [0xffu8];
        ojas_capi::clear_last_error();
        // SAFETY: `bad_utf8` is readable for 1 byte.
        assert_eq!(
            unsafe { ojas_set_plugin_root(bad_utf8.as_ptr(), bad_utf8.len()) },
            -1
        );
        assert_eq!(ojas_capi::last_error(), "plugin root is not utf-8");

        // Valid directory path continues to succeed and clear last error.
        let dir = std::env::temp_dir();
        let dir_str = dir.to_str().expect("temp_dir is valid UTF-8");
        assert!(dir_str.len() <= MAX_MODEL_ROOT_BYTES);
        // SAFETY: `dir_str` is readable for `dir_str.len()` bytes.
        let rc = unsafe { ojas_set_plugin_root(dir_str.as_ptr(), dir_str.len()) };
        assert_eq!(
            rc,
            0,
            "valid directory should succeed: {}",
            ojas_capi::last_error()
        );
        assert_eq!(ojas_capi::last_error(), "");
    }

    #[test]
    fn set_cuda_plugin_rejects_oversized_lengths_before_slice_creation() {
        let _serial = serial();
        let buf = *b"/";

        // Configure a valid plugin root so zero-length and valid-length paths
        // exercise downstream validation rather than stopping at "not configured".
        let dir = std::env::temp_dir();
        let dir_str = dir.to_str().expect("temp_dir is valid UTF-8");
        // SAFETY: `dir_str` is readable for `dir_str.len()` bytes.
        assert_eq!(
            unsafe { ojas_set_plugin_root(dir_str.as_ptr(), dir_str.len()) },
            0
        );

        for len in [
            MAX_MODEL_ROOT_BYTES + 1,
            (isize::MAX as usize) + 1,
            usize::MAX,
        ] {
            ojas_capi::clear_last_error();
            // SAFETY: `len > MAX_MODEL_ROOT_BYTES` is rejected before
            // `std::slice::from_raw_parts` is called, so `buf` is never read
            // past its 1-byte extent.
            let rc = unsafe { ojas_set_cuda_plugin(buf.as_ptr(), len) };
            assert_eq!(rc, -1, "len={len} must be rejected");
            let err = ojas_capi::last_error();
            assert!(!err.is_empty(), "len={len} must set a last error");
            assert!(
                err.contains(&MAX_MODEL_ROOT_BYTES.to_string()),
                "len={len} error should mention the limit: {err}"
            );
        }

        // Preserve empty/null/non-UTF-8 handling.
        ojas_capi::clear_last_error();
        // SAFETY: null pointer with zero length is explicitly allowed.
        assert_eq!(unsafe { ojas_set_cuda_plugin(std::ptr::null(), 0) }, -1);
        assert_eq!(
            ojas_capi::last_error(),
            "cuda plugin: empty or invalid path"
        );

        ojas_capi::clear_last_error();
        // SAFETY: non-null pointer with zero length returns an empty slice.
        assert_eq!(unsafe { ojas_set_cuda_plugin(buf.as_ptr(), 0) }, -1);
        assert_eq!(
            ojas_capi::last_error(),
            "cuda plugin: empty or invalid path"
        );

        ojas_capi::clear_last_error();
        // SAFETY: null pointer with non-zero length is rejected before reading.
        assert_eq!(unsafe { ojas_set_cuda_plugin(std::ptr::null(), 1) }, -1);
        assert_eq!(ojas_capi::last_error(), "cuda plugin path pointer is null");

        let bad_utf8 = [0xffu8];
        ojas_capi::clear_last_error();
        // SAFETY: `bad_utf8` is readable for 1 byte.
        assert_eq!(
            unsafe { ojas_set_cuda_plugin(bad_utf8.as_ptr(), bad_utf8.len()) },
            -1
        );
        assert_eq!(ojas_capi::last_error(), "cuda plugin path is not utf-8");

        // A valid-length relative path proceeds to normal filesystem verification.
        let missing = "definitely_missing_cuda_plugin_test.so";
        ojas_capi::clear_last_error();
        // SAFETY: `missing` is readable for `missing.len()` bytes.
        assert_eq!(
            unsafe { ojas_set_cuda_plugin(missing.as_ptr(), missing.len()) },
            -1
        );
        assert!(
            ojas_capi::last_error().contains("missing file"),
            "expected missing file error, got: {}",
            ojas_capi::last_error()
        );
    }
}
