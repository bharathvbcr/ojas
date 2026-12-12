//! POSIX `dlopen` / `dlsym` loader for Gusset-governed dynamic backend plugins.
//!
//! Lives in `ojas-gusset-engine` (the C ABI umbrella crate) so `ojas-capi`
//! stays `#![forbid(unsafe_code)]`. Opens plugins with `RTLD_NOW | RTLD_LOCAL`
//! so plugin symbols never collide with `libgusset.a`.

use std::ffi::{c_char, c_int, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::sync::Arc;

use ojas_capi::plugin::{
    PluginCallError, PluginInfo, PluginLibrary, PluginLoader, PluginMemory,
    PLUGIN_ERR_BUFFER_TOO_SMALL, PLUGIN_OK, SYM_PLUGIN_CLOSE, SYM_PLUGIN_DISPATCH, SYM_PLUGIN_INFO,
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

type FnPluginInfo = unsafe extern "C" fn(out: *mut PluginInfo) -> i32;
type FnPluginOpen = unsafe extern "C" fn(
    budget_bytes: u64,
    out_handle: *mut u64,
    err_ptr: *mut u8,
    err_cap: usize,
    err_len: *mut usize,
) -> i32;
type FnPluginRebudget = unsafe extern "C" fn(
    handle: u64,
    budget_bytes: u64,
    out_handle: *mut u64,
    err_ptr: *mut u8,
    err_cap: usize,
    err_len: *mut usize,
) -> i32;
type FnPluginClose = unsafe extern "C" fn(handle: u64) -> i32;
type FnPluginMemoryProbe = unsafe extern "C" fn(
    handle: u64,
    out_mem: *mut PluginMemory,
    err_ptr: *mut u8,
    err_cap: usize,
    err_len: *mut usize,
) -> i32;
type FnPluginTensorUpload = unsafe extern "C" fn(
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
type FnPluginTensorDownload = unsafe extern "C" fn(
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
type FnPluginTensorFree = unsafe extern "C" fn(handle: u64, tensor_id: u64) -> i32;
type FnPluginDispatch = unsafe extern "C" fn(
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
            // `extern "C"` function pointer type defined by ABI v1.
            unsafe {
                Ok(DlLibrary {
                    dl_handle: handle,
                    fn_info: std::mem::transmute::<*mut c_void, FnPluginInfo>(resolve_sym(
                        handle,
                        SYM_PLUGIN_INFO,
                    )?),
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
    }

    fn open(&self, budget_bytes: u64) -> Result<u64, PluginCallError> {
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
    }

    fn rebudget(&self, handle: u64, budget_bytes: u64) -> Result<u64, PluginCallError> {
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
    }

    fn close(&self, handle: u64) {
        // SAFETY: `handle` is an opaque plugin handle owned by this backend.
        let _ = unsafe { (self.fn_close)(handle) };
    }

    fn memory_probe(&self, handle: u64) -> Result<PluginMemory, PluginCallError> {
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
    }

    fn tensor_upload(
        &self,
        handle: u64,
        dtype: u32,
        shape: &[usize],
        bytes: &[u8],
    ) -> Result<u64, PluginCallError> {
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
    }

    fn tensor_download(
        &self,
        handle: u64,
        tensor_id: u64,
        offset: usize,
        len: usize,
    ) -> Result<Vec<u8>, PluginCallError> {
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
    }

    fn tensor_free(&self, handle: u64, tensor_id: u64) {
        // SAFETY: `handle` and `tensor_id` are opaque ids.
        let _ = unsafe { (self.fn_tensor_free)(handle, tensor_id) };
    }

    fn dispatch(&self, handle: u64, op: u32, req: &[u8]) -> Result<Vec<u8>, PluginCallError> {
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
                        message: format!("failed to reserve {resp_len} bytes for plugin response"),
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
    }
}
