//! POSIX `dlopen` / `dlsym` loader for Gusset-governed dynamic backend plugins.
//!
//! Lives in `ojas-gusset-engine` (the C ABI umbrella crate) so `ojas-capi`
//! stays `#![forbid(unsafe_code)]`. Opens plugins with `RTLD_NOW | RTLD_LOCAL`
//! so plugin symbols never collide with `libgusset.a`.
//!
//! # Unwinding isolation
//!
//! The plugin ABI contract forbids plugins from unwinding across `extern "C"`
//! entry points (plugins must catch panics internally and return
//! `PLUGIN_ERR_PANIC`, or abort on foreign unwind). As defense-in-depth,
//! `DlLibrary` declares the resolved function pointers as `extern "C-unwind"`
//! (ABI-identical to `extern "C"` for non-unwinding C libraries) and wraps
//! every dynamic symbol invocation in [`std::panic::catch_unwind`], mapping
//! any trapped unwind to [`PLUGIN_ERR_PANIC`].

use std::ffi::{c_char, c_int, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::sync::Arc;

use ojas_capi::plugin::{
    PluginAbiFields, PluginCallError, PluginInfo, PluginLibrary, PluginLoader, PluginMemory,
    PLUGIN_ABI_FIELD_COUNT, PLUGIN_ERR_BUFFER_TOO_SMALL, PLUGIN_ERR_PANIC, PLUGIN_OK,
    SYM_PLUGIN_ABI_FIELDS, SYM_PLUGIN_CLOSE, SYM_PLUGIN_DISPATCH, SYM_PLUGIN_INFO,
    SYM_PLUGIN_MEMORY_PROBE, SYM_PLUGIN_OPEN, SYM_PLUGIN_REBUDGET, SYM_PLUGIN_TENSOR_DOWNLOAD,
    SYM_PLUGIN_TENSOR_FREE, SYM_PLUGIN_TENSOR_UPLOAD,
};

#[cfg(target_os = "linux")]
const RTLD_NOW: c_int = 0x00002;
#[cfg(target_os = "linux")]
const RTLD_LOCAL: c_int = 0x00000;

#[cfg(target_os = "macos")]
const RTLD_NOW: c_int = 0x2;
#[cfg(target_os = "macos")]
const RTLD_LOCAL: c_int = 0x4;

/// Maximum response buffer size accepted from a single plugin dispatch call.
const MAX_PLUGIN_RESPONSE_BYTES: usize = 256 << 20;
const INITIAL_DISPATCH_BUF_BYTES: usize = 4096;
const ERR_BUF_BYTES: usize = 1024;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
    fn dlclose(handle: *mut c_void) -> c_int;
}

type FnPluginInfo = unsafe extern "C-unwind" fn(out: *mut PluginInfo) -> i32;
type FnPluginAbiFields =
    unsafe extern "C-unwind" fn(offsets: *mut u32, sizes: *mut u32, cap: u32) -> u32;
type FnPluginOpen = unsafe extern "C-unwind" fn(
    budget_bytes: u64,
    out_handle: *mut u64,
    err_ptr: *mut u8,
    err_cap: usize,
    err_len: *mut usize,
) -> i32;
type FnPluginRebudget = unsafe extern "C-unwind" fn(
    handle: u64,
    budget_bytes: u64,
    out_handle: *mut u64,
    err_ptr: *mut u8,
    err_cap: usize,
    err_len: *mut usize,
) -> i32;
type FnPluginClose = unsafe extern "C-unwind" fn(handle: u64) -> i32;
type FnPluginMemoryProbe = unsafe extern "C-unwind" fn(
    handle: u64,
    out_mem: *mut PluginMemory,
    err_ptr: *mut u8,
    err_cap: usize,
    err_len: *mut usize,
) -> i32;
type FnPluginTensorUpload = unsafe extern "C-unwind" fn(
    handle: u64,
    dtype: u32,
    shape_ptr: *const usize,
    shape_len: usize,
    data_ptr: *const u8,
    data_len: usize,
    out_tensor_id: *mut u64,
    err_ptr: *mut u8,
    err_cap: usize,
    err_len: *mut usize,
) -> i32;
type FnPluginTensorDownload = unsafe extern "C-unwind" fn(
    handle: u64,
    tensor_id: u64,
    offset: usize,
    len: usize,
    dst_ptr: *mut u8,
    dst_cap: usize,
    out_len: *mut usize,
    err_ptr: *mut u8,
    err_cap: usize,
    err_len: *mut usize,
) -> i32;
type FnPluginTensorFree = unsafe extern "C-unwind" fn(handle: u64, tensor_id: u64) -> i32;
type FnPluginDispatch = unsafe extern "C-unwind" fn(
    handle: u64,
    op: u32,
    req_ptr: *const u8,
    req_len: usize,
    resp_ptr: *mut u8,
    resp_cap: usize,
    resp_len: *mut usize,
    err_ptr: *mut u8,
    err_cap: usize,
    err_len: *mut usize,
) -> i32;

struct DlLibrary {
    dl_handle: *mut c_void,
    fn_info: FnPluginInfo,
    fn_abi_fields: FnPluginAbiFields,
    fn_open: FnPluginOpen,
    fn_rebudget: FnPluginRebudget,
    fn_close: FnPluginClose,
    fn_memory_probe: FnPluginMemoryProbe,
    fn_tensor_upload: FnPluginTensorUpload,
    fn_tensor_download: FnPluginTensorDownload,
    fn_tensor_free: FnPluginTensorFree,
    fn_dispatch: FnPluginDispatch,
}

// SAFETY: POSIX `dlopen` handles and resolved `extern "C"` function pointers
// are process-wide and safe to share across threads; the plugin itself
// synchronizes per-backend state.
unsafe impl Send for DlLibrary {}
unsafe impl Sync for DlLibrary {}

impl Drop for DlLibrary {
    fn drop(&mut self) {
        if !self.dl_handle.is_null() {
            // SAFETY: `self.dl_handle` was returned by `dlopen` and is closed once.
            unsafe {
                let _ = dlclose(self.dl_handle);
            }
            self.dl_handle = std::ptr::null_mut();
        }
    }
}

fn c_bytes_nul(bytes: &[u8]) -> Result<Vec<u8>, String> {
    if bytes.contains(&0) {
        return Err("path or symbol contains NUL byte".to_string());
    }
    let mut out = Vec::with_capacity(bytes.len() + 1);
    out.extend_from_slice(bytes);
    out.push(0);
    Ok(out)
}

fn last_dlerror() -> String {
    // SAFETY: `dlerror` returns a null pointer or a NUL-terminated C string.
    let ptr = unsafe { dlerror() };
    if ptr.is_null() {
        return "unknown dynamic loader error".to_string();
    }
    // SAFETY: `ptr` is non-null and NUL-terminated until the next dl* call.
    let cstr = unsafe { std::ffi::CStr::from_ptr(ptr) };
    cstr.to_string_lossy().into_owned()
}

unsafe fn resolve_sym(handle: *mut c_void, name: &str) -> Result<*mut c_void, String> {
    let sym = c_bytes_nul(name.as_bytes())?;
    // Clear any stale error.
    // SAFETY: `dlerror` is safe to call to clear thread-local error state.
    let _ = unsafe { dlerror() };
    // SAFETY: `handle` is a live `dlopen` handle and `sym` is NUL-terminated.
    let ptr = unsafe { dlsym(handle, sym.as_ptr().cast::<c_char>()) };
    if ptr.is_null() {
        return Err(format!(
            "cuda plugin missing required symbol `{name}`: {}",
            last_dlerror()
        ));
    }
    Ok(ptr)
}

fn decode_err(code: i32, buf: &[u8], len: usize) -> PluginCallError {
    let n = len.min(buf.len());
    let message = String::from_utf8_lossy(&buf[..n]).into_owned();
    PluginCallError { code, message }
}

fn panic_payload_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

fn catch_plugin_call<T>(
    sym: &str,
    f: impl FnOnce() -> Result<T, PluginCallError>,
) -> Result<T, PluginCallError> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(res) => res,
        Err(payload) => Err(PluginCallError {
            code: PLUGIN_ERR_PANIC,
            message: format!(
                "plugin symbol `{sym}` unwound across FFI: {}",
                panic_payload_message(payload)
            ),
        }),
    }
}

/// POSIX `dlopen` [`PluginLoader`].
pub struct DlPluginLoader;

impl PluginLoader for DlPluginLoader {
    fn load(
        &self,
        fd_path: &Path,
        canonical_path: &Path,
    ) -> Result<Arc<dyn PluginLibrary>, String> {
        let fd_nul = c_bytes_nul(fd_path.as_os_str().as_bytes())?;
        // SAFETY: `fd_nul` is NUL-terminated; `RTLD_NOW | RTLD_LOCAL` avoids
        // global symbol pollution.
        let mut handle = unsafe { dlopen(fd_nul.as_ptr().cast::<c_char>(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            // Some platforms / loaders reject `/dev/fd/<n>` for `dlopen`; fall
            // back to the already-canonicalized & identity-confirmed path.
            let canon_nul = c_bytes_nul(canonical_path.as_os_str().as_bytes())?;
            // SAFETY: `canon_nul` is NUL-terminated.
            handle = unsafe { dlopen(canon_nul.as_ptr().cast::<c_char>(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                return Err(format!(
                    "cuda plugin dlopen failed for {}: {}",
                    canonical_path.display(),
                    last_dlerror()
                ));
            }
        }

        let resolved = (|| -> Result<DlLibrary, String> {
            // SAFETY: every symbol is checked non-null and cast to the exact
            // `extern "C-unwind"` function pointer type defined by ABI v2.
            unsafe {
                Ok(DlLibrary {
                    dl_handle: handle,
                    fn_info: std::mem::transmute::<*mut c_void, FnPluginInfo>(resolve_sym(
                        handle,
                        SYM_PLUGIN_INFO,
                    )?),
                    fn_abi_fields: std::mem::transmute::<*mut c_void, FnPluginAbiFields>(
                        resolve_sym(handle, SYM_PLUGIN_ABI_FIELDS)?,
                    ),
                    fn_open: std::mem::transmute::<*mut c_void, FnPluginOpen>(resolve_sym(
                        handle,
                        SYM_PLUGIN_OPEN,
                    )?),
                    fn_rebudget: std::mem::transmute::<*mut c_void, FnPluginRebudget>(resolve_sym(
                        handle,
                        SYM_PLUGIN_REBUDGET,
                    )?),
                    fn_close: std::mem::transmute::<*mut c_void, FnPluginClose>(resolve_sym(
                        handle,
                        SYM_PLUGIN_CLOSE,
                    )?),
                    fn_memory_probe: std::mem::transmute::<*mut c_void, FnPluginMemoryProbe>(
                        resolve_sym(handle, SYM_PLUGIN_MEMORY_PROBE)?,
                    ),
                    fn_tensor_upload: std::mem::transmute::<*mut c_void, FnPluginTensorUpload>(
                        resolve_sym(handle, SYM_PLUGIN_TENSOR_UPLOAD)?,
                    ),
                    fn_tensor_download: std::mem::transmute::<*mut c_void, FnPluginTensorDownload>(
                        resolve_sym(handle, SYM_PLUGIN_TENSOR_DOWNLOAD)?,
                    ),
                    fn_tensor_free: std::mem::transmute::<*mut c_void, FnPluginTensorFree>(
                        resolve_sym(handle, SYM_PLUGIN_TENSOR_FREE)?,
                    ),
                    fn_dispatch: std::mem::transmute::<*mut c_void, FnPluginDispatch>(resolve_sym(
                        handle,
                        SYM_PLUGIN_DISPATCH,
                    )?),
                })
            }
        })();

        match resolved {
            Ok(lib) => Ok(Arc::new(lib)),
            Err(err) => {
                // SAFETY: `handle` is non-null and not stored anywhere on error.
                unsafe {
                    let _ = dlclose(handle);
                }
                Err(err)
            }
        }
    }
}

impl PluginLibrary for DlLibrary {
    fn info(&self) -> Result<PluginInfo, PluginCallError> {
        catch_plugin_call(SYM_PLUGIN_INFO, || {
            let mut info = PluginInfo::default();
            // SAFETY: `&mut info` is valid for writes of `PluginInfo`.
            let code = unsafe { (self.fn_info)(&mut info) };
            if code == PLUGIN_OK {
                Ok(info)
            } else {
                Err(PluginCallError {
                    code,
                    message: format!("ojas_plugin_info returned error code {code}"),
                })
            }
        })
    }

    fn abi_fields(&self) -> Result<PluginAbiFields, PluginCallError> {
        catch_plugin_call(SYM_PLUGIN_ABI_FIELDS, || {
            let mut offsets = [0u32; PLUGIN_ABI_FIELD_COUNT];
            let mut sizes = [0u32; PLUGIN_ABI_FIELD_COUNT];
            // SAFETY: `offsets` and `sizes` each hold `PLUGIN_ABI_FIELD_COUNT` writable `u32`s.
            let count = unsafe {
                (self.fn_abi_fields)(
                    offsets.as_mut_ptr(),
                    sizes.as_mut_ptr(),
                    PLUGIN_ABI_FIELD_COUNT as u32,
                )
            };
            Ok(PluginAbiFields {
                count,
                offsets,
                sizes,
            })
        })
    }

    fn open(&self, budget_bytes: u64) -> Result<u64, PluginCallError> {
        catch_plugin_call(SYM_PLUGIN_OPEN, || {
            let mut handle: u64 = 0;
            let mut err_buf = [0u8; ERR_BUF_BYTES];
            let mut err_len: usize = 0;
            // SAFETY: all out pointers are valid for the duration of the call.
            let code = unsafe {
                (self.fn_open)(
                    budget_bytes,
                    &mut handle,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                    &mut err_len,
                )
            };
            if code == PLUGIN_OK {
                Ok(handle)
            } else {
                Err(decode_err(code, &err_buf, err_len))
            }
        })
    }

    fn rebudget(&self, handle: u64, budget_bytes: u64) -> Result<u64, PluginCallError> {
        catch_plugin_call(SYM_PLUGIN_REBUDGET, || {
            let mut new_handle: u64 = 0;
            let mut err_buf = [0u8; ERR_BUF_BYTES];
            let mut err_len: usize = 0;
            // SAFETY: all out pointers are valid for the duration of the call.
            let code = unsafe {
                (self.fn_rebudget)(
                    handle,
                    budget_bytes,
                    &mut new_handle,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                    &mut err_len,
                )
            };
            if code == PLUGIN_OK {
                Ok(new_handle)
            } else {
                Err(decode_err(code, &err_buf, err_len))
            }
        })
    }

    fn close(&self, handle: u64) {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: `handle` is an opaque plugin handle owned by this backend.
            let _ = unsafe { (self.fn_close)(handle) };
        }));
    }

    fn memory_probe(&self, handle: u64) -> Result<PluginMemory, PluginCallError> {
        catch_plugin_call(SYM_PLUGIN_MEMORY_PROBE, || {
            let mut mem = PluginMemory::default();
            let mut err_buf = [0u8; ERR_BUF_BYTES];
            let mut err_len: usize = 0;
            // SAFETY: all out pointers are valid for the duration of the call.
            let code = unsafe {
                (self.fn_memory_probe)(
                    handle,
                    &mut mem,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                    &mut err_len,
                )
            };
            if code == PLUGIN_OK {
                Ok(mem)
            } else {
                Err(decode_err(code, &err_buf, err_len))
            }
        })
    }

    fn tensor_upload(
        &self,
        handle: u64,
        dtype: u32,
        shape: &[usize],
        bytes: &[u8],
    ) -> Result<u64, PluginCallError> {
        catch_plugin_call(SYM_PLUGIN_TENSOR_UPLOAD, || {
            let mut tensor_id: u64 = 0;
            let mut err_buf = [0u8; ERR_BUF_BYTES];
            let mut err_len: usize = 0;
            // SAFETY: `shape` and `bytes` slices and out pointers are valid for the call.
            let code = unsafe {
                (self.fn_tensor_upload)(
                    handle,
                    dtype,
                    shape.as_ptr(),
                    shape.len(),
                    bytes.as_ptr(),
                    bytes.len(),
                    &mut tensor_id,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                    &mut err_len,
                )
            };
            if code == PLUGIN_OK {
                Ok(tensor_id)
            } else {
                Err(decode_err(code, &err_buf, err_len))
            }
        })
    }

    fn tensor_download(
        &self,
        handle: u64,
        tensor_id: u64,
        offset: usize,
        len: usize,
    ) -> Result<Vec<u8>, PluginCallError> {
        catch_plugin_call(SYM_PLUGIN_TENSOR_DOWNLOAD, || {
            let mut dst = Vec::new();
            dst.try_reserve_exact(len).map_err(|_| PluginCallError {
                code: ojas_capi::plugin::PLUGIN_ERR_OJAS_CAPACITY,
                message: format!("failed to reserve {len} bytes for tensor download"),
            })?;
            dst.resize(len, 0u8);
            let mut out_len: usize = 0;
            let mut err_buf = [0u8; ERR_BUF_BYTES];
            let mut err_len: usize = 0;
            // SAFETY: `dst` has `len` writable bytes and out pointers are valid.
            let code = unsafe {
                (self.fn_tensor_download)(
                    handle,
                    tensor_id,
                    offset,
                    len,
                    dst.as_mut_ptr(),
                    dst.len(),
                    &mut out_len,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                    &mut err_len,
                )
            };
            if code == PLUGIN_OK {
                dst.truncate(out_len.min(dst.len()));
                Ok(dst)
            } else {
                Err(decode_err(code, &err_buf, err_len))
            }
        })
    }

    fn tensor_free(&self, handle: u64, tensor_id: u64) {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: `handle` and `tensor_id` are opaque ids.
            let _ = unsafe { (self.fn_tensor_free)(handle, tensor_id) };
        }));
    }

    fn dispatch(&self, handle: u64, op: u32, req: &[u8]) -> Result<Vec<u8>, PluginCallError> {
        catch_plugin_call(SYM_PLUGIN_DISPATCH, || {
            let mut resp = vec![0u8; INITIAL_DISPATCH_BUF_BYTES];
            let mut err_buf = [0u8; ERR_BUF_BYTES];
            for _attempt in 0..2 {
                let mut resp_len: usize = 0;
                let mut err_len: usize = 0;
                // SAFETY: all input and output buffers are valid for the duration of the call.
                let code = unsafe {
                    (self.fn_dispatch)(
                        handle,
                        op,
                        req.as_ptr(),
                        req.len(),
                        resp.as_mut_ptr(),
                        resp.len(),
                        &mut resp_len,
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                        &mut err_len,
                    )
                };
                if code == PLUGIN_OK {
                    resp.truncate(resp_len.min(resp.len()));
                    return Ok(resp);
                }
                if code == PLUGIN_ERR_BUFFER_TOO_SMALL && resp_len > resp.len() {
                    if resp_len > MAX_PLUGIN_RESPONSE_BYTES {
                        return Err(PluginCallError {
                            code: ojas_capi::plugin::PLUGIN_ERR_OJAS_CAPACITY,
                            message: format!(
                                "plugin response size {resp_len} exceeds limit {MAX_PLUGIN_RESPONSE_BYTES}"
                            ),
                        });
                    }
                    resp.clear();
                    resp.try_reserve_exact(resp_len)
                        .map_err(|_| PluginCallError {
                            code: ojas_capi::plugin::PLUGIN_ERR_OJAS_CAPACITY,
                            message: format!(
                                "failed to reserve {resp_len} bytes for plugin response"
                            ),
                        })?;
                    resp.resize(resp_len, 0u8);
                    continue;
                }
                return Err(decode_err(code, &err_buf, err_len));
            }
            Err(PluginCallError {
                code: ojas_capi::plugin::PLUGIN_ERR_GENERIC,
                message: "plugin response buffer remained too small after resize".to_string(),
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C-unwind" fn panic_info(_out: *mut PluginInfo) -> i32 {
        panic!("panic in ojas_plugin_info");
    }
    unsafe extern "C-unwind" fn panic_abi_fields(
        _offsets: *mut u32,
        _sizes: *mut u32,
        _cap: u32,
    ) -> u32 {
        panic!("panic in ojas_plugin_abi_fields");
    }
    unsafe extern "C-unwind" fn panic_open(
        _budget_bytes: u64,
        _out_handle: *mut u64,
        _err_ptr: *mut u8,
        _err_cap: usize,
        _err_len: *mut usize,
    ) -> i32 {
        panic!("panic in ojas_plugin_open");
    }
    unsafe extern "C-unwind" fn panic_rebudget(
        _handle: u64,
        _budget_bytes: u64,
        _out_handle: *mut u64,
        _err_ptr: *mut u8,
        _err_cap: usize,
        _err_len: *mut usize,
    ) -> i32 {
        panic!("panic in ojas_plugin_rebudget");
    }
    unsafe extern "C-unwind" fn panic_close(_handle: u64) -> i32 {
        panic!("panic in ojas_plugin_close");
    }
    unsafe extern "C-unwind" fn panic_memory_probe(
        _handle: u64,
        _out_mem: *mut PluginMemory,
        _err_ptr: *mut u8,
        _err_cap: usize,
        _err_len: *mut usize,
    ) -> i32 {
        panic!("panic in ojas_plugin_memory_probe");
    }
    unsafe extern "C-unwind" fn panic_tensor_upload(
        _handle: u64,
        _dtype: u32,
        _shape_ptr: *const usize,
        _shape_len: usize,
        _data_ptr: *const u8,
        _data_len: usize,
        _out_tensor_id: *mut u64,
        _err_ptr: *mut u8,
        _err_cap: usize,
        _err_len: *mut usize,
    ) -> i32 {
        panic!("panic in ojas_plugin_tensor_upload");
    }
    unsafe extern "C-unwind" fn panic_tensor_download(
        _handle: u64,
        _tensor_id: u64,
        _offset: usize,
        _len: usize,
        _dst_ptr: *mut u8,
        _dst_cap: usize,
        _out_len: *mut usize,
        _err_ptr: *mut u8,
        _err_cap: usize,
        _err_len: *mut usize,
    ) -> i32 {
        panic!("panic in ojas_plugin_tensor_download");
    }
    unsafe extern "C-unwind" fn panic_tensor_free(_handle: u64, _tensor_id: u64) -> i32 {
        panic!("panic in ojas_plugin_tensor_free");
    }
    unsafe extern "C-unwind" fn panic_dispatch(
        _handle: u64,
        _op: u32,
        _req_ptr: *const u8,
        _req_len: usize,
        _resp_ptr: *mut u8,
        _resp_cap: usize,
        _resp_len: *mut usize,
        _err_ptr: *mut u8,
        _err_cap: usize,
        _err_len: *mut usize,
    ) -> i32 {
        panic!("panic in ojas_plugin_dispatch");
    }

    #[test]
    fn all_dl_library_symbols_trap_panics_and_map_to_plugin_err_panic() {
        let lib = DlLibrary {
            dl_handle: std::ptr::null_mut(),
            fn_info: panic_info,
            fn_abi_fields: panic_abi_fields,
            fn_open: panic_open,
            fn_rebudget: panic_rebudget,
            fn_close: panic_close,
            fn_memory_probe: panic_memory_probe,
            fn_tensor_upload: panic_tensor_upload,
            fn_tensor_download: panic_tensor_download,
            fn_tensor_free: panic_tensor_free,
            fn_dispatch: panic_dispatch,
        };

        let err = lib.info().unwrap_err();
        assert_eq!(err.code, PLUGIN_ERR_PANIC);
        assert!(err.message.contains("ojas_plugin_info"));

        let err = lib.abi_fields().unwrap_err();
        assert_eq!(err.code, PLUGIN_ERR_PANIC);
        assert!(err.message.contains("ojas_plugin_abi_fields"));

        let err = lib.open(1024).unwrap_err();
        assert_eq!(err.code, PLUGIN_ERR_PANIC);
        assert!(err.message.contains("ojas_plugin_open"));

        let err = lib.rebudget(1, 2048).unwrap_err();
        assert_eq!(err.code, PLUGIN_ERR_PANIC);
        assert!(err.message.contains("ojas_plugin_rebudget"));

        // Void cleanup entry points must swallow panics without unwinding.
        lib.close(1);

        let err = lib.memory_probe(1).unwrap_err();
        assert_eq!(err.code, PLUGIN_ERR_PANIC);
        assert!(err.message.contains("ojas_plugin_memory_probe"));

        let err = lib.tensor_upload(1, 0, &[2], &[0u8; 8]).unwrap_err();
        assert_eq!(err.code, PLUGIN_ERR_PANIC);
        assert!(err.message.contains("ojas_plugin_tensor_upload"));

        let err = lib.tensor_download(1, 1, 0, 8).unwrap_err();
        assert_eq!(err.code, PLUGIN_ERR_PANIC);
        assert!(err.message.contains("ojas_plugin_tensor_download"));

        lib.tensor_free(1, 1);

        let err = lib.dispatch(1, 1, &[]).unwrap_err();
        assert_eq!(err.code, PLUGIN_ERR_PANIC);
        assert!(err.message.contains("ojas_plugin_dispatch"));
    }
}
