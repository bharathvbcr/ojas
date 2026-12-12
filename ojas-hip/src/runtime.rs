//! Dynamic ROCm HIP, hipRTC, and rocBLAS runtime loader (`#[cfg(feature = "hip")]`).
//!
//! Loads `libamdhip64.so`, `libhiprtc.so`, and `librocblas.so` at runtime via
//! `libc::dlopen`/`dlsym`. Builds on any Linux host without ROCm headers and
//! fails closed with [`DeviceError::NoDevice`] when ROCm libraries or an AMD
//! GPU are absent.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr;
use std::sync::{Arc, Mutex};

use ojas_core::{BackendId, OjasError};
use ojas_device::{Device, DeviceError};

use crate::kernels::{FaultOp, HIP_KERNEL_NAMES, HIP_KERNEL_SOURCE};
use crate::memory::HipMemory;
use crate::{
    check_ordinal, copy_bytes, copy_wait, hip_free_covers, hip_status, not_ready, COPY_TIMEOUT,
};

pub type HipStream = *mut c_void;
pub type HipEvent = *mut c_void;
pub type HipModule = *mut c_void;
pub type HipFunction = *mut c_void;
pub type HiprtcProgram = *mut c_void;
pub type RocblasHandle = *mut c_void;

pub const HIP_STREAM_NON_BLOCKING: c_uint = 1;
pub const HIP_EVENT_DISABLE_TIMING: c_uint = 2;
pub const HIP_HOST_MALLOC_DEFAULT: c_uint = 0;
pub const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const HIP_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
pub const HIP_DEVICE_ATTRIBUTE_INTEGRATED: c_int = 18;

pub const ROCBLAS_OPERATION_NONE: c_int = 111;
pub const ROCBLAS_OPERATION_TRANSPOSE: c_int = 112;

/// Owned dynamic library handle closed on drop.
struct DynLib {
    handle: *mut c_void,
}

// SAFETY: dlopen handles are process-global opaque pointers safe to share across threads.
unsafe impl Send for DynLib {}
// SAFETY: dlsym lookups on an immutable handle are thread-safe.
unsafe impl Sync for DynLib {}

impl DynLib {
    fn open_any(candidates: &[&str], label: &str) -> Result<Self, DeviceError> {
        let mut last_err = String::new();
        for &name in candidates {
            let Ok(cname) = CString::new(name) else {
                continue;
            };
            // SAFETY: `cname` is a NUL-terminated C string; RTLD_NOW | RTLD_LOCAL
            // loads the library without polluting the global symbol table.
            let handle = unsafe { libc::dlopen(cname.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if !handle.is_null() {
                return Ok(Self { handle });
            }
            // SAFETY: `dlerror` returns a thread-local C string or null.
            let err_ptr = unsafe { libc::dlerror() };
            if !err_ptr.is_null() {
                // SAFETY: non-null pointer from `dlerror` is a valid C string.
                last_err = unsafe { CStr::from_ptr(err_ptr) }
                    .to_string_lossy()
                    .into_owned();
            }
        }
        Err(DeviceError::NoDevice {
            kind: Device::Hip,
            detail: format!("failed to dynamically load {label}: {last_err}"),
        })
    }

    unsafe fn sym<T>(&self, name: &str) -> Result<T, DeviceError> {
        let cname = CString::new(name).map_err(|_| DeviceError::Init {
            kind: Device::Hip,
            detail: format!("invalid symbol name {name}"),
        })?;
        // SAFETY: `self.handle` is a live dlopen handle and `cname` is NUL-terminated.
        let ptr = unsafe { libc::dlsym(self.handle, cname.as_ptr()) };
        if ptr.is_null() {
            return Err(DeviceError::Init {
                kind: Device::Hip,
                detail: format!("missing ROCm symbol {name}"),
            });
        }
        // SAFETY: caller guarantees `T` matches the C ABI function pointer type for `name`.
        Ok(unsafe { std::mem::transmute_copy(&ptr) })
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` came from a successful `dlopen` and is closed once.
            unsafe {
                let _ = libc::dlclose(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}

/// Function table dynamically loaded from `libamdhip64.so`.
#[allow(non_snake_case)]
pub struct HipApi {
    _lib: DynLib,
    pub hipInit: unsafe extern "C" fn(c_uint) -> c_int,
    pub hipGetDeviceCount: unsafe extern "C" fn(*mut c_int) -> c_int,
    pub hipSetDevice: unsafe extern "C" fn(c_int) -> c_int,
    pub hipDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int,
    pub hipMemGetInfo: unsafe extern "C" fn(*mut usize, *mut usize) -> c_int,
    pub hipMalloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int,
    pub hipFree: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub hipHostMalloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> c_int,
    pub hipHostFree: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub hipMemsetAsync: unsafe extern "C" fn(*mut c_void, c_int, usize, HipStream) -> c_int,
    pub hipMemcpyAsync:
        unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, HipStream) -> c_int,
    pub hipStreamCreateWithFlags: unsafe extern "C" fn(*mut HipStream, c_uint) -> c_int,
    pub hipStreamDestroy: unsafe extern "C" fn(HipStream) -> c_int,
    pub hipStreamSynchronize: unsafe extern "C" fn(HipStream) -> c_int,
    pub hipStreamQuery: unsafe extern "C" fn(HipStream) -> c_int,
    pub hipEventCreateWithFlags: unsafe extern "C" fn(*mut HipEvent, c_uint) -> c_int,
    pub hipEventDestroy: unsafe extern "C" fn(HipEvent) -> c_int,
    pub hipEventRecord: unsafe extern "C" fn(HipEvent, HipStream) -> c_int,
    pub hipEventQuery: unsafe extern "C" fn(HipEvent) -> c_int,
    pub hipModuleLoadData: unsafe extern "C" fn(*mut HipModule, *const c_void) -> c_int,
    pub hipModuleUnload: unsafe extern "C" fn(HipModule) -> c_int,
    pub hipModuleGetFunction:
        unsafe extern "C" fn(*mut HipFunction, HipModule, *const c_char) -> c_int,
    pub hipModuleLaunchKernel: unsafe extern "C" fn(
        HipFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        HipStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> c_int,
}

impl HipApi {
    pub fn load() -> Result<Self, DeviceError> {
        let lib = DynLib::open_any(
            &[
                "libamdhip64.so",
                "libamdhip64.so.6",
                "libamdhip64.so.5",
                "/opt/rocm/lib/libamdhip64.so",
            ],
            "libamdhip64.so",
        )?;
        // SAFETY: symbol names and C ABI signatures match ROCm's hip_runtime_api.h.
        unsafe {
            Ok(Self {
                hipInit: lib.sym("hipInit")?,
                hipGetDeviceCount: lib.sym("hipGetDeviceCount")?,
                hipSetDevice: lib.sym("hipSetDevice")?,
                hipDeviceGetAttribute: lib.sym("hipDeviceGetAttribute")?,
                hipMemGetInfo: lib.sym("hipMemGetInfo")?,
                hipMalloc: lib.sym("hipMalloc")?,
                hipFree: lib.sym("hipFree")?,
                hipHostMalloc: lib.sym("hipHostMalloc")?,
                hipHostFree: lib.sym("hipHostFree")?,
                hipMemsetAsync: lib.sym("hipMemsetAsync")?,
                hipMemcpyAsync: lib.sym("hipMemcpyAsync")?,
                hipStreamCreateWithFlags: lib.sym("hipStreamCreateWithFlags")?,
                hipStreamDestroy: lib.sym("hipStreamDestroy")?,
                hipStreamSynchronize: lib.sym("hipStreamSynchronize")?,
                hipStreamQuery: lib.sym("hipStreamQuery")?,
                hipEventCreateWithFlags: lib.sym("hipEventCreateWithFlags")?,
                hipEventDestroy: lib.sym("hipEventDestroy")?,
                hipEventRecord: lib.sym("hipEventRecord")?,
                hipEventQuery: lib.sym("hipEventQuery")?,
                hipModuleLoadData: lib.sym("hipModuleLoadData")?,
                hipModuleUnload: lib.sym("hipModuleUnload")?,
                hipModuleGetFunction: lib.sym("hipModuleGetFunction")?,
                hipModuleLaunchKernel: lib.sym("hipModuleLaunchKernel")?,
                _lib: lib,
            })
        }
    }
}

/// Function table dynamically loaded from `libhiprtc.so`.
#[allow(non_snake_case)]
struct HiprtcApi {
    _lib: DynLib,
    hiprtcCreateProgram: unsafe extern "C" fn(
        *mut HiprtcProgram,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int,
    hiprtcDestroyProgram: unsafe extern "C" fn(*mut HiprtcProgram) -> c_int,
    hiprtcCompileProgram: unsafe extern "C" fn(HiprtcProgram, c_int, *const *const c_char) -> c_int,
    hiprtcGetCodeSize: unsafe extern "C" fn(HiprtcProgram, *mut usize) -> c_int,
    hiprtcGetCode: unsafe extern "C" fn(HiprtcProgram, *mut c_char) -> c_int,
    hiprtcGetProgramLogSize: unsafe extern "C" fn(HiprtcProgram, *mut usize) -> c_int,
    hiprtcGetProgramLog: unsafe extern "C" fn(HiprtcProgram, *mut c_char) -> c_int,
}

impl HiprtcApi {
    fn load() -> Result<Self, DeviceError> {
        let lib = DynLib::open_any(
            &[
                "libhiprtc.so",
                "libhiprtc.so.6",
                "libhiprtc.so.5",
                "/opt/rocm/lib/libhiprtc.so",
            ],
            "libhiprtc.so",
        )?;
        // SAFETY: symbol names and C ABI signatures match ROCm's hiprtc.h.
        unsafe {
            Ok(Self {
                hiprtcCreateProgram: lib.sym("hiprtcCreateProgram")?,
                hiprtcDestroyProgram: lib.sym("hiprtcDestroyProgram")?,
                hiprtcCompileProgram: lib.sym("hiprtcCompileProgram")?,
                hiprtcGetCodeSize: lib.sym("hiprtcGetCodeSize")?,
                hiprtcGetCode: lib.sym("hiprtcGetCode")?,
                hiprtcGetProgramLogSize: lib.sym("hiprtcGetProgramLogSize")?,
                hiprtcGetProgramLog: lib.sym("hiprtcGetProgramLog")?,
                _lib: lib,
            })
        }
    }

    fn compile_hsaco(&self, src: &str) -> Result<Vec<u8>, DeviceError> {
        let c_src = CString::new(src).map_err(|_| DeviceError::Compile {
            kind: Device::Hip,
            detail: "HIP kernel source contains NUL byte".to_string(),
        })?;
        let c_name = CString::new("ojas_hip_kernels.hip").expect("static name");
        let mut prog: HiprtcProgram = ptr::null_mut();
        // SAFETY: valid C strings and live out-pointer `prog`.
        let st = unsafe {
            (self.hiprtcCreateProgram)(
                &mut prog,
                c_src.as_ptr(),
                c_name.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
            )
        };
        if st != 0 {
            return Err(DeviceError::Compile {
                kind: Device::Hip,
                detail: format!("hiprtcCreateProgram returned status {st}"),
            });
        }
        struct ProgGuard<'a>(&'a HiprtcApi, HiprtcProgram);
        impl Drop for ProgGuard<'_> {
            fn drop(&mut self) {
                if !self.1.is_null() {
                    // SAFETY: `self.1` came from `hiprtcCreateProgram` and is destroyed once.
                    unsafe {
                        let _ = (self.0.hiprtcDestroyProgram)(&mut self.1);
                    }
                    self.1 = ptr::null_mut();
                }
            }
        }
        let guard = ProgGuard(self, prog);
        // SAFETY: `guard.1` is a live hipRTC program; 0 options passed.
        let compile_st = unsafe { (self.hiprtcCompileProgram)(guard.1, 0, ptr::null()) };
        if compile_st != 0 {
            let mut log_size = 0usize;
            // SAFETY: `guard.1` is live; `log_size` is a valid out-pointer.
            let _ = unsafe { (self.hiprtcGetProgramLogSize)(guard.1, &mut log_size) };
            let mut log = vec![0u8; log_size.max(1)];
            if log_size > 0 {
                // SAFETY: `log` has capacity `log_size`.
                let _ = unsafe {
                    (self.hiprtcGetProgramLog)(guard.1, log.as_mut_ptr().cast::<c_char>())
                };
            }
            let text = String::from_utf8_lossy(&log)
                .trim_end_matches('\0')
                .to_string();
            return Err(DeviceError::Compile {
                kind: Device::Hip,
                detail: format!("hiprtcCompileProgram returned {compile_st}: {text}"),
            });
        }
        let mut code_size = 0usize;
        // SAFETY: `guard.1` compiled successfully; `code_size` is a valid out-pointer.
        let sz_st = unsafe { (self.hiprtcGetCodeSize)(guard.1, &mut code_size) };
        if sz_st != 0 || code_size == 0 {
            return Err(DeviceError::Compile {
                kind: Device::Hip,
                detail: format!("hiprtcGetCodeSize returned status {sz_st}, size {code_size}"),
            });
        }
        let mut code = vec![0u8; code_size];
        // SAFETY: `code` has length `code_size`.
        let get_st = unsafe { (self.hiprtcGetCode)(guard.1, code.as_mut_ptr().cast::<c_char>()) };
        if get_st != 0 {
            return Err(DeviceError::Compile {
                kind: Device::Hip,
                detail: format!("hiprtcGetCode returned status {get_st}"),
            });
        }
        Ok(code)
    }
}

/// Function table dynamically loaded from `librocblas.so`.
#[allow(non_snake_case)]
struct RocblasApi {
    _lib: DynLib,
    rocblas_create_handle: unsafe extern "C" fn(*mut RocblasHandle) -> c_int,
    rocblas_destroy_handle: unsafe extern "C" fn(RocblasHandle) -> c_int,
    rocblas_set_stream: unsafe extern "C" fn(RocblasHandle, HipStream) -> c_int,
    rocblas_sgemm: unsafe extern "C" fn(
        RocblasHandle,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *const f32,
        *const f32,
        c_int,
        *const f32,
        c_int,
        *const f32,
        *mut f32,
        c_int,
    ) -> c_int,
}

impl RocblasApi {
    fn load() -> Result<Self, DeviceError> {
        let lib = DynLib::open_any(
            &[
                "librocblas.so",
                "librocblas.so.4",
                "librocblas.so.3",
                "/opt/rocm/lib/librocblas.so",
            ],
            "librocblas.so",
        )?;
        // SAFETY: symbol names and C ABI signatures match rocBLAS headers.
        unsafe {
            Ok(Self {
                rocblas_create_handle: lib.sym("rocblas_create_handle")?,
                rocblas_destroy_handle: lib.sym("rocblas_destroy_handle")?,
                rocblas_set_stream: lib.sym("rocblas_set_stream")?,
                rocblas_sgemm: lib.sym("rocblas_sgemm")?,
                _lib: lib,
            })
        }
    }
}

fn device_err_to_ojas(op: &str, err: DeviceError) -> OjasError {
    match err {
        DeviceError::Capacity { .. } => OjasError::CapacityExceeded {
            requested: 0,
            cap: 0,
            live: 0,
        },
        DeviceError::Launch { detail, .. }
            if detail.contains("status 700")
                || detail.contains("status 719")
                || detail.contains("status 999") =>
        {
            OjasError::DeviceLost {
                backend: BackendId::Hip,
                detail: format!("{op}: {detail}"),
            }
        }
        other => OjasError::Backend {
            id: BackendId::Hip,
            detail: format!("{op}: {other}"),
        },
    }
}

struct HipState {
    stream: HipStream,
    rocblas: RocblasHandle,
    module: HipModule,
    functions: HashMap<&'static str, HipFunction>,
    fault_word: *mut c_void,
    pending_fault: u32,
    device_lost: Option<String>,
}

/// Shared AMD ROCm HIP execution context holding the loaded runtime, stream,
/// rocBLAS handle, compiled HSACO kernel module, and device fault word.
pub struct HipContext {
    api: HipApi,
    rocblas_api: RocblasApi,
    ordinal: i32,
    device_count: i32,
    integrated: Option<bool>,
    state: Mutex<HipState>,
}

// SAFETY: Every GPU operation serializes through `self.state` and calls
// `hipSetDevice(self.ordinal)` before touching device state.
unsafe impl Send for HipContext {}
// SAFETY: Shared access is synchronized via `Mutex<HipState>`.
unsafe impl Sync for HipContext {}

impl HipContext {
    pub fn open(ordinal: i32) -> Result<Arc<Self>, DeviceError> {
        let api = HipApi::load()?;
        let hiprtc = HiprtcApi::load()?;
        let rocblas_api = RocblasApi::load()?;

        // SAFETY: `hipInit(0)` takes flags=0 by value.
        hip_status("hipInit", unsafe { (api.hipInit)(0) })?;
        let mut count: c_int = 0;
        // SAFETY: `count` is a valid out-pointer.
        hip_status("hipGetDeviceCount", unsafe {
            (api.hipGetDeviceCount)(&mut count)
        })?;
        if count <= 0 {
            return Err(DeviceError::NoDevice {
                kind: Device::Hip,
                detail: format!("hipGetDeviceCount returned {count}"),
            });
        }
        check_ordinal(ordinal, count)?;
        // SAFETY: `ordinal` was validated against `count`.
        hip_status("hipSetDevice", unsafe { (api.hipSetDevice)(ordinal) })?;

        let mut integ: c_int = 0;
        // SAFETY: `integ` is a valid out-pointer.
        let integrated = if unsafe {
            (api.hipDeviceGetAttribute)(&mut integ, HIP_DEVICE_ATTRIBUTE_INTEGRATED, ordinal)
        } == 0
        {
            Some(integ != 0)
        } else {
            None
        };

        let mut stream: HipStream = ptr::null_mut();
        // SAFETY: `stream` is a valid out-pointer.
        hip_status("hipStreamCreateWithFlags", unsafe {
            (api.hipStreamCreateWithFlags)(&mut stream, HIP_STREAM_NON_BLOCKING)
        })?;

        let mut rocblas: RocblasHandle = ptr::null_mut();
        // SAFETY: `rocblas` is a valid out-pointer.
        let rb_st = unsafe { (rocblas_api.rocblas_create_handle)(&mut rocblas) };
        if rb_st != 0 {
            // SAFETY: stream created above has no queued work.
            unsafe {
                let _ = (api.hipStreamDestroy)(stream);
            }
            return Err(DeviceError::Init {
                kind: Device::Hip,
                detail: format!("rocblas_create_handle returned status {rb_st}"),
            });
        }
        // SAFETY: `rocblas` and `stream` are live handles.
        let rb_stream_st = unsafe { (rocblas_api.rocblas_set_stream)(rocblas, stream) };
        if rb_stream_st != 0 {
            // SAFETY: handles created above have no queued work.
            unsafe {
                let _ = (rocblas_api.rocblas_destroy_handle)(rocblas);
                let _ = (api.hipStreamDestroy)(stream);
            }
            return Err(DeviceError::Init {
                kind: Device::Hip,
                detail: format!("rocblas_set_stream returned status {rb_stream_st}"),
            });
        }

        let hsaco = hiprtc.compile_hsaco(HIP_KERNEL_SOURCE)?;
        let mut module: HipModule = ptr::null_mut();
        // SAFETY: `hsaco` is a valid compiled code object byte slice.
        let mod_st =
            unsafe { (api.hipModuleLoadData)(&mut module, hsaco.as_ptr().cast::<c_void>()) };
        if mod_st != 0 {
            // SAFETY: handles created above have no queued work.
            unsafe {
                let _ = (rocblas_api.rocblas_destroy_handle)(rocblas);
                let _ = (api.hipStreamDestroy)(stream);
            }
            return Err(DeviceError::Compile {
                kind: Device::Hip,
                detail: format!("hipModuleLoadData returned status {mod_st}"),
            });
        }

        let mut functions = HashMap::with_capacity(HIP_KERNEL_NAMES.len());
        for &name in HIP_KERNEL_NAMES {
            let cname = CString::new(name).expect("kernel name");
            let mut func: HipFunction = ptr::null_mut();
            // SAFETY: `module` is live and `cname` is NUL-terminated.
            let st = unsafe { (api.hipModuleGetFunction)(&mut func, module, cname.as_ptr()) };
            if st != 0 || func.is_null() {
                // SAFETY: handles created above have no queued work.
                unsafe {
                    let _ = (api.hipModuleUnload)(module);
                    let _ = (rocblas_api.rocblas_destroy_handle)(rocblas);
                    let _ = (api.hipStreamDestroy)(stream);
                }
                return Err(DeviceError::Compile {
                    kind: Device::Hip,
                    detail: format!("hipModuleGetFunction({name}) returned status {st}"),
                });
            }
            functions.insert(name, func);
        }

        let mut fault_word: *mut c_void = ptr::null_mut();
        // SAFETY: allocating 4 bytes for the u32 fault word.
        hip_status("hipMalloc(fault_word)", unsafe {
            (api.hipMalloc)(&mut fault_word, std::mem::size_of::<u32>())
        })?;
        // SAFETY: zeroing the 4-byte fault word on `stream`.
        hip_status("hipMemsetAsync(fault_word)", unsafe {
            (api.hipMemsetAsync)(fault_word, 0, std::mem::size_of::<u32>(), stream)
        })?;

        Ok(Arc::new(Self {
            api,
            rocblas_api,
            ordinal,
            device_count: count,
            integrated,
            state: Mutex::new(HipState {
                stream,
                rocblas,
                module,
                functions,
                fault_word,
                pending_fault: 0,
                device_lost: None,
            }),
        }))
    }

    pub fn ordinal(&self) -> i32 {
        self.ordinal
    }

    pub fn device_count(&self) -> i32 {
        self.device_count
    }

    fn set_device(&self) -> Result<(), OjasError> {
        // SAFETY: `self.ordinal` is a validated device ordinal.
        hip_status("hipSetDevice", unsafe {
            (self.api.hipSetDevice)(self.ordinal)
        })
        .map_err(|e| device_err_to_ojas("hipSetDevice", e))
    }

    pub fn memory(&self) -> Result<HipMemory, DeviceError> {
        // SAFETY: `self.ordinal` is validated.
        hip_status("hipSetDevice", unsafe {
            (self.api.hipSetDevice)(self.ordinal)
        })?;
        let mut free = 0usize;
        let mut total = 0usize;
        // SAFETY: `free` and `total` are valid out-pointers.
        hip_status("hipMemGetInfo", unsafe {
            (self.api.hipMemGetInfo)(&mut free, &mut total)
        })?;
        Ok(HipMemory::from_mem_info(free, total, self.integrated))
    }

    pub fn alloc_raw(&self, nbytes: usize) -> Result<*mut c_void, OjasError> {
        self.set_device()?;
        let alloc_bytes = nbytes.max(4);
        let mut ptr_out: *mut c_void = ptr::null_mut();
        // SAFETY: `ptr_out` is a valid out-pointer and `alloc_bytes > 0`.
        hip_status("hipMalloc", unsafe {
            (self.api.hipMalloc)(&mut ptr_out, alloc_bytes)
        })
        .map_err(|e| device_err_to_ojas("hipMalloc", e))?;
        if ptr_out.is_null() {
            return Err(OjasError::Backend {
                id: BackendId::Hip,
                detail: format!("hipMalloc({alloc_bytes}) returned null"),
            });
        }
        Ok(ptr_out)
    }

    pub fn alloc_zeroed(&self, nbytes: usize) -> Result<*mut c_void, OjasError> {
        let ptr_out = self.alloc_raw(nbytes)?;
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `ptr_out` is a fresh allocation of at least `nbytes.max(4)` bytes.
        let res = hip_status("hipMemsetAsync", unsafe {
            (self.api.hipMemsetAsync)(ptr_out, 0, nbytes.max(4), st.stream)
        });
        if let Err(err) = res {
            // SAFETY: freeing freshly allocated pointer on error.
            unsafe {
                let _ = (self.api.hipFree)(ptr_out);
            }
            return Err(device_err_to_ojas("hipMemsetAsync", err));
        }
        Ok(ptr_out)
    }

    pub fn free_raw(&self, ptr: *mut c_void) {
        if ptr.is_null() {
            return;
        }
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.device_lost.is_some() {
            // Do not call hipFree on a lost device where it may block unboundedly.
            return;
        }
        // SAFETY: `ptr` came from `alloc_raw` and is freed once.
        unsafe {
            let _ = (self.api.hipSetDevice)(self.ordinal);
            let _ = (self.api.hipFree)(ptr);
        }
    }

    pub fn upload_bytes(&self, dst: *mut c_void, src: &[u8]) -> Result<(), OjasError> {
        if src.is_empty() {
            return Ok(());
        }
        self.set_device()?;
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref lost) = st.device_lost {
            return Err(OjasError::DeviceLost {
                backend: BackendId::Hip,
                detail: lost.clone(),
            });
        }
        // SAFETY: `dst` has at least `src.len()` bytes; synchronized below before `src` drops.
        hip_status("hipMemcpyAsync H2D", unsafe {
            (self.api.hipMemcpyAsync)(
                dst,
                src.as_ptr().cast::<c_void>(),
                src.len(),
                HIP_MEMCPY_HOST_TO_DEVICE,
                st.stream,
            )
        })
        .map_err(|e| device_err_to_ojas("upload", e))?;
        // SAFETY: `st.stream` is a live stream; sync ensures `src` is read before returning.
        hip_status("hipStreamSynchronize", unsafe {
            (self.api.hipStreamSynchronize)(st.stream)
        })
        .map_err(|e| device_err_to_ojas("upload sync", e))
    }

    pub fn copy_d2d(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        nbytes: usize,
    ) -> Result<(), OjasError> {
        if nbytes == 0 {
            return Ok(());
        }
        self.set_device()?;
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: both `dst` and `src` are valid device allocations of at least `nbytes`.
        hip_status("hipMemcpyAsync D2D", unsafe {
            (self.api.hipMemcpyAsync)(dst, src, nbytes, HIP_MEMCPY_DEVICE_TO_DEVICE, st.stream)
        })
        .map_err(|e| device_err_to_ojas("copy_d2d", e))
    }

    /// Raw device-to-host read (`DeviceBuffer::read_bytes`): synchronizes stream
    /// without clearing deferred faults (so `download`/`sync` reports them).
    pub fn read_bytes_raw(
        &self,
        src: *const c_void,
        offset: usize,
        len: usize,
    ) -> Result<Vec<u8>, OjasError> {
        if len == 0 {
            return Ok(Vec::new());
        }
        self.set_device()?;
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref lost) = st.device_lost {
            return Err(OjasError::DeviceLost {
                backend: BackendId::Hip,
                detail: lost.clone(),
            });
        }
        let mut out = vec![0u8; len];
        // SAFETY: `offset + len` was bounds-checked by caller against `byte_len`.
        let src_off = unsafe { src.cast::<u8>().add(offset).cast::<c_void>() };
        // SAFETY: `out` has `len` bytes and stays live across the synchronous stream wait.
        hip_status("hipMemcpyAsync D2H", unsafe {
            (self.api.hipMemcpyAsync)(
                out.as_mut_ptr().cast::<c_void>(),
                src_off,
                len,
                HIP_MEMCPY_DEVICE_TO_HOST,
                st.stream,
            )
        })
        .map_err(|e| device_err_to_ojas("read_bytes", e))?;
        // SAFETY: `st.stream` is live.
        hip_status("hipStreamSynchronize", unsafe {
            (self.api.hipStreamSynchronize)(st.stream)
        })
        .map_err(|e| device_err_to_ojas("read_bytes sync", e))?;
        Ok(out)
    }

    pub fn fault_word_ptr(&self) -> *mut c_void {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .fault_word
    }

    /// Launch a named kernel from the compiled HSACO module.
    ///
    /// # Safety
    /// `params` must point to valid argument storage matching the kernel's C ABI
    /// parameter list for the duration of `hipModuleLaunchKernel`.
    pub unsafe fn launch(
        &self,
        name: &'static str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &mut [*mut c_void],
    ) -> Result<(), OjasError> {
        self.set_device()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref lost) = st.device_lost {
            return Err(OjasError::DeviceLost {
                backend: BackendId::Hip,
                detail: lost.clone(),
            });
        }
        let Some(&func) = st.functions.get(name) else {
            return Err(OjasError::Backend {
                id: BackendId::Hip,
                detail: format!("missing compiled HIP kernel {name}"),
            });
        };
        // SAFETY: caller guarantees `params` matches `name`'s ABI; `st.stream` is live.
        let code = unsafe {
            (self.api.hipModuleLaunchKernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                0,
                st.stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        if let Err(err) = hip_status(name, code) {
            let oerr = device_err_to_ojas(name, err);
            if matches!(oerr, OjasError::DeviceLost { .. }) {
                st.device_lost = Some(oerr.to_string());
            }
            return Err(oerr);
        }
        Ok(())
    }

    /// Row-major SGEMM via column-major `rocblas_sgemm`:
    /// Computes `C[m, n] = alpha * opA(A) @ opB(B) + beta * C[m, n]`.
    /// Using the identity `(A @ B)^T = B^T @ A^T`, column-major rocBLAS sees
    /// row-major matrices as transposed.
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_row_major(
        &self,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: *const f32,
        lda: usize,
        b: *const f32,
        ldb: usize,
        beta: f32,
        c: *mut f32,
        ldc: usize,
    ) -> Result<(), OjasError> {
        self.set_device()?;
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref lost) = st.device_lost {
            return Err(OjasError::DeviceLost {
                backend: BackendId::Hip,
                detail: lost.clone(),
            });
        }
        let op_a = if trans_a {
            ROCBLAS_OPERATION_TRANSPOSE
        } else {
            ROCBLAS_OPERATION_NONE
        };
        let op_b = if trans_b {
            ROCBLAS_OPERATION_TRANSPOSE
        } else {
            ROCBLAS_OPERATION_NONE
        };
        let m_i = c_int::try_from(m).map_err(|_| OjasError::Backend {
            id: BackendId::Hip,
            detail: format!("sgemm m={m} exceeds c_int"),
        })?;
        let n_i = c_int::try_from(n).map_err(|_| OjasError::Backend {
            id: BackendId::Hip,
            detail: format!("sgemm n={n} exceeds c_int"),
        })?;
        let k_i = c_int::try_from(k).map_err(|_| OjasError::Backend {
            id: BackendId::Hip,
            detail: format!("sgemm k={k} exceeds c_int"),
        })?;
        let lda_i = c_int::try_from(lda).map_err(|_| OjasError::Backend {
            id: BackendId::Hip,
            detail: format!("sgemm lda={lda} exceeds c_int"),
        })?;
        let ldb_i = c_int::try_from(ldb).map_err(|_| OjasError::Backend {
            id: BackendId::Hip,
            detail: format!("sgemm ldb={ldb} exceeds c_int"),
        })?;
        let ldc_i = c_int::try_from(ldc).map_err(|_| OjasError::Backend {
            id: BackendId::Hip,
            detail: format!("sgemm ldc={ldc} exceeds c_int"),
        })?;
        // Column-major C^T[n, m] = B^T @ A^T: swap A/B and m/n.
        // SAFETY: pointers `a`, `b`, `c` are valid device allocations sized for the dimensions.
        let code = unsafe {
            (self.rocblas_api.rocblas_sgemm)(
                st.rocblas, op_b, op_a, n_i, m_i, k_i, &alpha, b, ldb_i, a, lda_i, &beta, c, ldc_i,
            )
        };
        if code != 0 {
            return Err(OjasError::Backend {
                id: BackendId::Hip,
                detail: format!("rocblas_sgemm returned status {code}"),
            });
        }
        Ok(())
    }

    /// Synchronize the stream, read and reset the device fault word, and return
    /// [`OjasError::NonFinite`] if any kernel raised a fault bit.
    pub fn sync_and_check_faults(&self) -> Result<(), OjasError> {
        self.set_device()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref lost) = st.device_lost {
            return Err(OjasError::DeviceLost {
                backend: BackendId::Hip,
                detail: lost.clone(),
            });
        }
        let mut host_fault: u32 = 0;
        // SAFETY: `st.fault_word` is a 4-byte device allocation; `host_fault` is a live u32.
        hip_status("hipMemcpyAsync(fault_word)", unsafe {
            (self.api.hipMemcpyAsync)(
                (&mut host_fault as *mut u32).cast::<c_void>(),
                st.fault_word,
                std::mem::size_of::<u32>(),
                HIP_MEMCPY_DEVICE_TO_HOST,
                st.stream,
            )
        })
        .map_err(|e| device_err_to_ojas("sync", e))?;
        // SAFETY: resetting `st.fault_word` to 0 after copying it out.
        hip_status("hipMemsetAsync(fault_word)", unsafe {
            (self.api.hipMemsetAsync)(st.fault_word, 0, std::mem::size_of::<u32>(), st.stream)
        })
        .map_err(|e| device_err_to_ojas("sync", e))?;
        // SAFETY: `st.stream` is live.
        hip_status("hipStreamSynchronize", unsafe {
            (self.api.hipStreamSynchronize)(st.stream)
        })
        .map_err(|e| device_err_to_ojas("sync", e))?;
        let combined = st.pending_fault | host_fault;
        st.pending_fault = 0;
        if let Some(op) = FaultOp::first_op_name(combined) {
            return Err(OjasError::NonFinite { op });
        }
        Ok(())
    }
}

impl Drop for HipContext {
    fn drop(&mut self) {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.device_lost.is_some() {
            return;
        }
        let drained = copy_wait(COPY_TIMEOUT, || {
            // SAFETY: `st.stream` is a live HIP stream handle.
            not_ready("hipStreamQuery", unsafe {
                (self.api.hipStreamQuery)(st.stream)
            })
        });
        if drained.is_ok() {
            // SAFETY: stream has drained; each handle is destroyed once.
            unsafe {
                let _ = (self.api.hipSetDevice)(self.ordinal);
                let _ = (self.api.hipFree)(st.fault_word);
                let _ = (self.api.hipModuleUnload)(st.module);
                let _ = (self.rocblas_api.rocblas_destroy_handle)(st.rocblas);
                let _ = (self.api.hipStreamDestroy)(st.stream);
            }
        }
    }
}

/// Standalone HIP copy-roundtrip probe used by [`crate::HipDevice`].
pub fn open_probe(ordinal: i32) -> Result<(i32, i32), DeviceError> {
    let api = HipApi::load()?;
    // SAFETY: flags=0.
    hip_status("hipInit", unsafe { (api.hipInit)(0) })?;
    let mut count: c_int = 0;
    // SAFETY: `count` is a valid out-pointer.
    hip_status("hipGetDeviceCount", unsafe {
        (api.hipGetDeviceCount)(&mut count)
    })?;
    if count <= 0 {
        return Err(DeviceError::NoDevice {
            kind: Device::Hip,
            detail: format!("hipGetDeviceCount returned {count}"),
        });
    }
    check_ordinal(ordinal, count)?;
    // SAFETY: `ordinal` is validated.
    hip_status("hipSetDevice", unsafe { (api.hipSetDevice)(ordinal) })?;
    let mut free = 0usize;
    let mut total = 0usize;
    // SAFETY: `free` and `total` are valid out-pointers.
    hip_status("hipMemGetInfo", unsafe {
        (api.hipMemGetInfo)(&mut free, &mut total)
    })?;
    if total == 0 {
        return Err(DeviceError::NoDevice {
            kind: Device::Hip,
            detail: format!("hipMemGetInfo returned total 0, free {free}"),
        });
    }
    let sample = [1.0f32, -2.0, 0.5, 4.0];
    let back = copy_through_hip_dyn(&api, ordinal, &sample)?;
    if back != sample {
        return Err(DeviceError::NoDevice {
            kind: Device::Hip,
            detail: format!("HIP copy returned {back:?}, sent {sample:?}"),
        });
    }
    Ok((count, ordinal))
}

pub fn copy_through_hip(ordinal: i32, input: &[f32]) -> Result<Vec<f32>, DeviceError> {
    let api = HipApi::load()?;
    copy_through_hip_dyn(&api, ordinal, input)
}

fn copy_through_hip_dyn(
    api: &HipApi,
    ordinal: i32,
    input: &[f32],
) -> Result<Vec<f32>, DeviceError> {
    if input.is_empty() {
        return Ok(Vec::new());
    }
    let nbytes = copy_bytes(input.len())?;
    // SAFETY: `ordinal` was checked at open.
    hip_status("hipSetDevice", unsafe { (api.hipSetDevice)(ordinal) })?;
    let mut free = 0usize;
    let mut total = 0usize;
    // SAFETY: valid out-pointers.
    hip_status("hipMemGetInfo", unsafe {
        (api.hipMemGetInfo)(&mut free, &mut total)
    })?;
    let _ = total;
    hip_free_covers(free, nbytes)?;

    struct Dev<'a>(&'a HipApi, *mut c_void);
    impl Drop for Dev<'_> {
        fn drop(&mut self) {
            if !self.1.is_null() {
                // SAFETY: freed once after stream drain (or before queue).
                unsafe {
                    let _ = (self.0.hipFree)(self.1);
                }
                self.1 = ptr::null_mut();
            }
        }
    }
    struct Host<'a>(&'a HipApi, *mut c_void);
    impl Drop for Host<'_> {
        fn drop(&mut self) {
            if !self.1.is_null() {
                // SAFETY: freed once after stream drain (or before queue).
                unsafe {
                    let _ = (self.0.hipHostFree)(self.1);
                }
                self.1 = ptr::null_mut();
            }
        }
    }
    struct Stream<'a>(&'a HipApi, HipStream);
    impl Drop for Stream<'_> {
        fn drop(&mut self) {
            if !self.1.is_null() {
                // SAFETY: destroyed once after drain.
                unsafe {
                    let _ = (self.0.hipStreamDestroy)(self.1);
                }
                self.1 = ptr::null_mut();
            }
        }
    }
    struct Event<'a>(&'a HipApi, HipEvent);
    impl Drop for Event<'_> {
        fn drop(&mut self) {
            if !self.1.is_null() {
                // SAFETY: destroyed once.
                unsafe {
                    let _ = (self.0.hipEventDestroy)(self.1);
                }
                self.1 = ptr::null_mut();
            }
        }
    }

    let mut dev = ptr::null_mut();
    // SAFETY: valid out-pointer; `nbytes` > 0.
    hip_status("hipMalloc", unsafe { (api.hipMalloc)(&mut dev, nbytes) })?;
    if dev.is_null() {
        return Err(DeviceError::Launch {
            kind: Device::Hip,
            detail: format!("hipMalloc({nbytes}) returned null"),
        });
    }
    let dev = Dev(api, dev);

    let mut host = ptr::null_mut();
    // SAFETY: valid out-pointer; `nbytes` > 0.
    hip_status("hipHostMalloc", unsafe {
        (api.hipHostMalloc)(&mut host, nbytes, HIP_HOST_MALLOC_DEFAULT)
    })?;
    if host.is_null() {
        return Err(DeviceError::Capacity {
            kind: Device::Hip,
            detail: format!("hipHostMalloc({nbytes}) returned null"),
        });
    }
    let host = Host(api, host);

    // SAFETY: `host.1` holds `nbytes` aligned bytes, disjoint from `input`.
    unsafe {
        ptr::copy_nonoverlapping(input.as_ptr(), host.1.cast::<f32>(), input.len());
    }

    let mut stream = ptr::null_mut();
    // SAFETY: valid out-pointer.
    hip_status("hipStreamCreateWithFlags", unsafe {
        (api.hipStreamCreateWithFlags)(&mut stream, HIP_STREAM_NON_BLOCKING)
    })?;
    let stream = Stream(api, stream);

    let mut event = ptr::null_mut();
    // SAFETY: valid out-pointer.
    hip_status("hipEventCreateWithFlags", unsafe {
        (api.hipEventCreateWithFlags)(&mut event, HIP_EVENT_DISABLE_TIMING)
    })?;
    let event = Event(api, event);

    let queued = (|| {
        // SAFETY: buffers are live until `leak_unless_idle` confirms stream drain.
        hip_status("hipMemcpyAsync host to device", unsafe {
            (api.hipMemcpyAsync)(dev.1, host.1, nbytes, HIP_MEMCPY_HOST_TO_DEVICE, stream.1)
        })?;
        // SAFETY: same-stream order puts this after upload.
        hip_status("hipMemcpyAsync device to host", unsafe {
            (api.hipMemcpyAsync)(host.1, dev.1, nbytes, HIP_MEMCPY_DEVICE_TO_HOST, stream.1)
        })?;
        // SAFETY: `event.1` and `stream.1` are live.
        hip_status("hipEventRecord", unsafe {
            (api.hipEventRecord)(event.1, stream.1)
        })
    })();

    let drained = match &queued {
        Ok(()) => copy_wait(COPY_TIMEOUT, || {
            // SAFETY: `event.1` is live.
            not_ready("hipEventQuery", unsafe { (api.hipEventQuery)(event.1) })
        }),
        Err(_) => copy_wait(COPY_TIMEOUT, || {
            // SAFETY: `stream.1` is live.
            not_ready("hipStreamQuery", unsafe { (api.hipStreamQuery)(stream.1) })
        }),
    };
    let held = ojas_device::leak_unless_idle((event, stream, host, dev), drained);
    queued?;
    let (_event, _stream, host, _dev) = held?;
    let mut back = vec![0.0f32; input.len()];
    // SAFETY: stream has drained; `host.1` holds `input.len()` f32 values.
    unsafe {
        ptr::copy_nonoverlapping(host.1.cast::<f32>(), back.as_mut_ptr(), input.len());
    }
    Ok(back)
}
