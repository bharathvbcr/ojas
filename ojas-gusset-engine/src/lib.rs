//! One static library for the Go process (R14).
//!
//! `ojas-capi` is an rlib. This crate is the only `staticlib`, and its
//! archive is `libgusset.a` because cgo passes `-lgusset`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

pub mod plugin_abi;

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
    // Atomic loads only: this allocates nothing.
    let live = gusset::get_alloc_stats().live_bytes as u64;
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

/// # Safety
/// `ptr` is readable for `len` bytes for the duration of this call, or
/// `ptr` is null when `len` is 0. The bytes are copied before return.
#[no_mangle]
pub unsafe extern "C" fn ojas_set_model_root(ptr: *const u8, len: usize) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let bytes = if ptr.is_null() {
            if len == 0 {
                &[][..]
            } else {
                ojas_capi::set_last_error("model root pointer is null");
                return -1;
            }
        } else {
            // SAFETY: the caller keeps `ptr` valid for `len` bytes until return.
            unsafe { std::slice::from_raw_parts(ptr, len) }
        };
        let text = match std::str::from_utf8(bytes) {
            Ok(text) => text,
            Err(_) => {
                ojas_capi::set_last_error("model root is not utf-8");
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

/// Registers opcode handlers on the first successful call.
///
/// A later call is a no-op: it does not clear or reinstall handlers.
/// The first call runs gusset's `clear_engine_handlers` before installing
/// ojas opcodes, which removes handlers already registered in the process.
/// That clear is left as gusset defines it. Later calls do not clear again.
#[no_mangle]
pub extern "C" fn ojas_engine_init() -> i32 {
    let result =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || match ojas_capi::install_engine() {
                Ok(()) => {
                    ojas_capi::clear_last_error();
                    0
                }
                Err(err) => {
                    ojas_capi::set_last_error(err);
                    -1
                }
            },
        ));
    match result {
        Ok(code) => code,
        Err(_) => {
            ojas_capi::set_last_error("Rust panic in ojas_engine_init");
            -2
        }
    }
}

/// Explicitly loads a backend plugin shared library from a caller-supplied
/// path, validates its ABI version and vtable, and registers it with the
/// engine. Implicit library search paths are refused. On any failure, engine
/// state is left unchanged and the error text is stored for
/// [`ojas_take_last_error`].
///
/// # Safety
/// `ptr` is readable for `len` bytes for the duration of this call, or
/// `ptr` is null when `len` is 0. The bytes are copied before return.
#[no_mangle]
pub unsafe extern "C" fn ojas_load_backend_plugin(ptr: *const u8, len: usize) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let bytes = if ptr.is_null() {
            if len == 0 {
                &[][..]
            } else {
                ojas_capi::set_last_error("plugin path pointer is null");
                return -1;
            }
        } else {
            // SAFETY: the caller keeps `ptr` valid for `len` bytes until return.
            unsafe { std::slice::from_raw_parts(ptr, len) }
        };
        let text = match std::str::from_utf8(bytes) {
            Ok(text) => text,
            Err(_) => {
                ojas_capi::set_last_error("plugin path is not utf-8");
                return -1;
            }
        };
        match plugin_abi::load_backend_plugin(text) {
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
            ojas_capi::set_last_error("Rust panic in ojas_load_backend_plugin");
            -2
        }
    }
}

/// Unregisters any loaded backend plugin provider.
#[no_mangle]
pub extern "C" fn ojas_clear_backend_plugin() {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ojas_capi::plugin::clear_cuda_provider();
    }));
    if result.is_err() {
        ojas_capi::set_last_error("Rust panic in ojas_clear_backend_plugin");
    } else {
        ojas_capi::clear_last_error();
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

    /// Every opcode `ojas_engine_init` installs.
    const OPCODES: [u32; 15] = [
        ojas_capi::OP_LOAD,
        ojas_capi::OP_GENERATE,
        ojas_capi::OP_FREE,
        ojas_capi::OP_PANIC,
        ojas_capi::OP_NEW,
        ojas_capi::OP_TRAIN_OPEN,
        ojas_capi::OP_TRAIN_STEP,
        ojas_capi::OP_SAVE,
        ojas_capi::OP_RESUME,
        ojas_capi::OP_TOKENIZER,
        ojas_capi::OP_TOKENIZE,
        ojas_capi::OP_SAMPLE,
        ojas_capi::OP_INSPECT,
        ojas_capi::OP_SET_MEMORY_CEILING,
        ojas_capi::OP_SYSTEM_PROFILE,
    ];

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

    /// `ojas_engine_init` may be called again, and from many threads at once.
    /// Every call reports success. The first installs the ojas opcodes, and a
    /// later call neither clears the registry (which would drop a handler
    /// another component registered after the install) nor registers again.
    #[test]
    fn engine_init_installs_once_and_a_second_call_changes_nothing() {
        let _serial = serial();
        let codes: Vec<i32> = std::thread::scope(|scope| {
            let racers: Vec<_> = (0..8).map(|_| scope.spawn(|| ojas_engine_init())).collect();
            racers.into_iter().map(|r| r.join().unwrap()).collect()
        });
        assert_eq!(codes, [0; 8], "racing first calls");
        assert_eq!(ojas_capi::last_error(), "");
        for op in OPCODES {
            assert!(is_registered(op), "opcode {op} is not installed");
        }

        // A handler registered after the install, on an opcode ojas does not
        // use, must outlive another init: a clear would drop it.
        const OTHER_COMPONENT: u32 = 9_999;
        assert!(!OPCODES.contains(&OTHER_COMPONENT));
        assert!(!is_registered(OTHER_COMPONENT), "the probe registers it");
        ojas_capi::set_last_error("stale");
        assert_eq!(ojas_engine_init(), 0, "a second call");
        assert_eq!(ojas_capi::last_error(), "", "success clears the error");
        assert!(
            is_registered(OTHER_COMPONENT),
            "a second init cleared another component's handler"
        );
        for op in OPCODES {
            assert!(is_registered(op), "opcode {op} was lost by a second init");
        }
    }

    #[cfg(unix)]
    fn build_mock_plugin_so(dir: &std::path::Path, name: &str, c_src: &str) -> std::path::PathBuf {
        let src_path = dir.join(format!("{name}.c"));
        let so_path = dir.join(format!("lib{name}.so"));
        std::fs::write(&src_path, c_src).expect("write mock C source");
        let status = std::process::Command::new("cc")
            .args(["-shared", "-fPIC", "-O2", "-o"])
            .arg(&so_path)
            .arg(&src_path)
            .status()
            .expect("invoke cc to build mock plugin");
        assert!(status.success(), "cc failed for {name}");
        so_path
    }

    #[cfg(unix)]
    fn mock_plugin_c(abi_version: u32, memory_bytes: u64) -> String {
        format!(
            r#"
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

typedef struct {{
    uint8_t *ptr;
    size_t cap;
    size_t len;
}} ErrBuf;

typedef struct {{
    void *ctx;
    int32_t (*try_reserve)(void *ctx, uint64_t bytes, uint64_t *out_token);
    void (*release)(void *ctx, uint64_t token);
    uint64_t (*cap_bytes)(void *ctx);
}} BudgetCb;

typedef struct {{
    uint8_t memory_known;
    uint8_t resident_known;
    uint8_t pool_cache_known;
    uint8_t architecture;
    uint32_t _pad;
    uint64_t memory_bytes;
    uint64_t resident_bytes;
    uint64_t pool_cache_bytes;
}} MemProbe;

typedef struct {{
    uint32_t dtype;
    uint32_t rank;
    size_t shape[8];
    size_t byte_len;
}} TensorDesc;

typedef struct {{
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t backend_kind;
    uint32_t _reserved;
    int32_t (*open)(uint64_t, const BudgetCb *, void **, ErrBuf *);
    int32_t (*rebudget)(void *, uint64_t, const BudgetCb *, void **, ErrBuf *);
    void (*close)(void *);
    int32_t (*probe_memory)(void *, MemProbe *, ErrBuf *);
    int32_t (*sync)(void *, ErrBuf *);
    uint8_t (*bf16_operands)(void *);
    int32_t (*tensor_upload)(void *, const TensorDesc *, const uint8_t *, size_t, void **, ErrBuf *);
    int32_t (*tensor_read_bytes)(void *, void *, size_t, size_t, uint8_t *, ErrBuf *);
    void (*tensor_free)(void *, void *);
}} VtablePrefix;

typedef struct {{
    BudgetCb cb;
    uint64_t ws_token;
}} MockSession;

typedef struct {{
    size_t len;
    uint8_t data[];
}} MockTensor;

static int32_t mock_open(uint64_t cap, const BudgetCb *cb, void **out, ErrBuf *err) {{
    (void)cap;
    (void)err;
    MockSession *s = (MockSession *)calloc(1, sizeof(MockSession));
    if (!s) return -1;
    if (cb) {{
        s->cb = *cb;
        if (cb->try_reserve) {{
            int32_t rc = cb->try_reserve(cb->ctx, 256, &s->ws_token);
            if (rc != 0) {{
                free(s);
                return rc;
            }}
        }}
    }}
    *out = s;
    return 0;
}}

static int32_t mock_rebudget(void *h, uint64_t cap, const BudgetCb *cb, void **out, ErrBuf *err) {{
    (void)h;
    return mock_open(cap, cb, out, err);
}}

static void mock_close(void *h) {{
    MockSession *s = (MockSession *)h;
    if (!s) return;
    if (s->ws_token != 0 && s->cb.release) {{
        s->cb.release(s->cb.ctx, s->ws_token);
    }}
    free(s);
}}

static int32_t mock_probe(void *h, MemProbe *out, ErrBuf *err) {{
    (void)h;
    (void)err;
    out->memory_known = 1;
    out->resident_known = 1;
    out->pool_cache_known = 1;
    out->architecture = 2; /* Discrete */
    out->_pad = 0;
    out->memory_bytes = {memory_bytes}ULL;
    out->resident_bytes = 4096ULL;
    out->pool_cache_bytes = 1024ULL;
    return 0;
}}

static int32_t mock_sync(void *h, ErrBuf *err) {{
    (void)h;
    (void)err;
    return 0;
}}

static uint8_t mock_bf16(void *h) {{
    (void)h;
    return 1;
}}

static int32_t mock_upload(void *h, const TensorDesc *desc, const uint8_t *ptr, size_t len, void **out, ErrBuf *err) {{
    (void)h;
    (void)desc;
    (void)err;
    MockTensor *t = (MockTensor *)malloc(sizeof(MockTensor) + len);
    if (!t) return -1;
    t->len = len;
    if (len > 0 && ptr) memcpy(t->data, ptr, len);
    *out = t;
    return 0;
}}

static int32_t mock_read(void *h, void *tensor, size_t off, size_t len, uint8_t *dst, ErrBuf *err) {{
    (void)h;
    (void)err;
    MockTensor *t = (MockTensor *)tensor;
    if (!t || off + len > t->len) return -8;
    if (len > 0) memcpy(dst, t->data + off, len);
    return 0;
}}

static void mock_free(void *h, void *tensor) {{
    (void)h;
    free(tensor);
}}

int32_t ojas_backend_plugin_v1(VtablePrefix *out) {{
    if (!out) return -13;
    out->abi_version = {abi_version}U;
    out->backend_kind = 5U;
    out->open = mock_open;
    out->rebudget = mock_rebudget;
    out->close = mock_close;
    out->probe_memory = mock_probe;
    out->sync = mock_sync;
    out->bf16_operands = mock_bf16;
    out->tensor_upload = mock_upload;
    out->tensor_read_bytes = mock_read;
    out->tensor_free = mock_free;
    return 0;
}}
"#
        )
    }

    #[cfg(unix)]
    #[test]
    fn plugin_loader_validates_path_abi_and_bridges_budget_and_tensors() {
        let _serial = serial();
        ojas_clear_backend_plugin();

        // 1. Bare library names (implicit search path) are refused.
        let bare = b"libojas_cuda.so";
        let rc = unsafe { ojas_load_backend_plugin(bare.as_ptr(), bare.len()) };
        assert_eq!(rc, -1);
        assert!(
            ojas_capi::last_error().contains("directory separator"),
            "unexpected error: {}",
            ojas_capi::last_error()
        );
        assert!(!ojas_capi::plugin::has_cuda_provider());

        // 2. Non-existent explicit path is refused.
        let missing = b"/tmp/ojas_does_not_exist_plugin.so";
        let rc = unsafe { ojas_load_backend_plugin(missing.as_ptr(), missing.len()) };
        assert_eq!(rc, -1);
        assert!(!ojas_capi::plugin::has_cuda_provider());

        let tmp = std::env::temp_dir().join(format!("ojas_plugin_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // 3. Valid plugin loads and registers CUDA provider.
        let good_so = build_mock_plugin_so(&tmp, "mock_good", &mock_plugin_c(1, 8 << 30));
        let good_str = good_so.to_str().unwrap();
        let rc = unsafe { ojas_load_backend_plugin(good_str.as_ptr(), good_str.len()) };
        assert_eq!(
            rc,
            0,
            "load good plugin failed: {}",
            ojas_capi::last_error()
        );
        assert!(ojas_capi::plugin::has_cuda_provider());

        // 4. ABI version mismatch fails cleanly and leaves existing provider intact.
        let bad_so = build_mock_plugin_so(&tmp, "mock_bad_abi", &mock_plugin_c(99, 1 << 30));
        let bad_str = bad_so.to_str().unwrap();
        let rc = unsafe { ojas_load_backend_plugin(bad_str.as_ptr(), bad_str.len()) };
        assert_eq!(rc, -1);
        assert!(
            ojas_capi::last_error().contains("ABI version mismatch"),
            "unexpected error: {}",
            ojas_capi::last_error()
        );
        assert!(ojas_capi::plugin::has_cuda_provider());

        // 5. Open backend, check probe, upload/download, and host Budget charging.
        let provider = ojas_capi::plugin::cuda_provider().expect("provider registered");
        // Budget too small for the 256-byte workspace reservation in mock_open -> capacity error.
        let tiny = ojas_core::Budget::new(128);
        let err = provider.open(tiny).err().expect("tiny budget must fail");
        assert!(
            err.contains("E_CAPACITY"),
            "expected E_CAPACITY, got: {err}"
        );

        // Sufficient budget succeeds, charges 256 bytes for workspace, and releases on drop.
        let budget = ojas_core::Budget::new(4096);
        {
            let backend = provider.open(budget.clone()).expect("open mock cuda");
            assert_eq!(budget.live_bytes().unwrap(), 256);

            let probe = backend.memory_probe().expect("probe");
            assert_eq!(
                ojas_device::MemoryProbe::memory_bytes(&probe),
                ojas_device::MemoryReport::Known(8 << 30)
            );
            assert_eq!(
                ojas_device::MemoryProbe::resident_bytes(&probe),
                ojas_device::MemoryReport::Known(4096)
            );
            assert_eq!(
                ojas_device::MemoryProbe::pool_cache_bytes(&probe),
                ojas_device::MemoryReport::Known(1024)
            );
            assert_eq!(
                ojas_device::MemoryProbe::architecture(&probe),
                ojas_device::MemoryArchitecture::Discrete
            );

            let host = ojas_core::Tensor::from_f32(&[1.0, 2.5, -3.0, 4.25], &[4], &budget)
                .expect("host tensor");
            let dev = ojas_core::BackendCore::upload(&backend, &host).expect("upload");
            // 256 workspace + 16 host + 16 device
            assert_eq!(budget.live_bytes().unwrap(), 256 + 16 + 16);
            let back = ojas_core::BackendCore::download(&backend, &dev).expect("download");
            assert_eq!(back.f32_slice().unwrap(), &[1.0, 2.5, -3.0, 4.25]);
        }
        assert_eq!(
            budget.live_bytes().unwrap(),
            0,
            "all reservations released on drop"
        );

        ojas_clear_backend_plugin();
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
