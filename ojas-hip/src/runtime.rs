//! Dynamic AMD ROCm runtime loader (`libamdhip64.so`, `libhiprtc.so`,
//! `librocblas.so`) via `libc::dlopen`/`libc::dlsym`.
//!
//! Only compiled when the `hip` Cargo feature is enabled. Keeps all vendor
//! FFI and `unsafe` calls confined inside `ojas-hip`.

#![cfg(feature = "hip")]

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::ptr;
use std::sync::Mutex;

use ojas_core::{BackendId, OjasError};
use ojas_device::{Device, DeviceError};

use crate::error::{hip_status, hip_status_to_ojas, hiprtc_status, rocblas_status_to_ojas};
use crate::kernels::HIP_KERNELS_SOURCE;
use crate::{check_ordinal, copy_wait, not_ready, COPY_TIMEOUT};

pub type HipStream = *mut c_void;
pub type HipEvent = *mut c_void;
pub type HipModule = *mut c_void;
pub type HipFunction = *mut c_void;
pub type HiprtcProgram = *mut c_void;
pub type RocblasHandle = *mut c_void;

pub const HIP_MEMCPY_H2D: c_int = 1;
pub const HIP_MEMCPY_D2H: c_int = 2;
pub const HIP_MEMCPY_D2D: c_int = 3;
pub const HIP_STREAM_NON_BLOCKING: c_uint = 1;
pub const HIP_EVENT_DISABLE_TIMING: c_uint = 2;
pub const HIP_HOST_MALLOC_DEFAULT: c_uint = 0;
pub const HIP_DEVICE_ATTR_INTEGRATED: c_int = 41;

pub const ROCBLAS_OP_NONE: c_int = 111;
pub const ROCBLAS_OP_TRANS: c_int = 112;

struct DynLib(*mut c_void);

// SAFETY: dlopen handles are process-global opaque pointers safe to share across threads.
unsafe impl Send for DynLib {}
unsafe impl Sync for DynLib {}

impl Drop for DynLib {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: handle came from dlopen and is closed once on drop.
            unsafe {
                let _ = libc::dlclose(self.0);
            }
            self.0 = ptr::null_mut();
        }
    }
}

fn dlopen_any(env_var: &str, candidates: &[&str], label: &str) -> Result<DynLib, DeviceError> {
    let mut names: Vec<String> = Vec::new();
    if let Ok(custom) = std::env::var(env_var) {
        if !custom.is_empty() {
            names.push(custom);
        }
    }
    for c in candidates {
        names.push((*c).to_string());
    }
    for name in &names {
        if let Ok(cstr) = CString::new(name.as_str()) {
            // SAFETY: cstr is a valid NUL-terminated library path.
            let handle = unsafe { libc::dlopen(cstr.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if !handle.is_null() {
                return Ok(DynLib(handle));
            }
        }
    }
    Err(DeviceError::NoDevice {
        kind: Device::Hip,
        detail: format!("could not load {label} (tried {names:?})"),
    })
}

unsafe fn dlsym_raw(lib: &DynLib, sym: &str) -> Result<*mut c_void, DeviceError> {
    let cstr = CString::new(sym).map_err(|_| DeviceError::Init {
        kind: Device::Hip,
        detail: format!("invalid symbol name {sym}"),
    })?;
    let ptr = libc::dlsym(lib.0, cstr.as_ptr());
    if ptr.is_null() {
        return Err(DeviceError::Init {
            kind: Device::Hip,
            detail: format!("missing symbol {sym}"),
        });
    }
    Ok(ptr)
}

macro_rules! load_sym {
    ($lib:expr, $name:literal, $ty:ty) => {{
        // SAFETY: caller ensures the target function signature matches the ROCm C ABI.
        let raw = unsafe { dlsym_raw($lib, $name)? };
        unsafe { std::mem::transmute::<*mut c_void, $ty>(raw) }
    }};
}

#[allow(non_snake_case)]
pub(crate) struct HipApi {
    _lib: DynLib,
    pub hipInit: unsafe extern "C" fn(c_uint) -> c_int,
    pub hipGetDeviceCount: unsafe extern "C" fn(*mut c_int) -> c_int,
    pub hipSetDevice: unsafe extern "C" fn(c_int) -> c_int,
    pub hipDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int,
    pub hipMemGetInfo: unsafe extern "C" fn(*mut usize, *mut usize) -> c_int,
    pub hipMalloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int,
    pub hipFree: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub hipMemsetAsync: unsafe extern "C" fn(*mut c_void, c_int, usize, HipStream) -> c_int,
    pub hipHostMalloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> c_int,
    pub hipHostFree: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub hipStreamCreateWithFlags: unsafe extern "C" fn(*mut HipStream, c_uint) -> c_int,
    pub hipStreamDestroy: unsafe extern "C" fn(HipStream) -> c_int,
    pub hipStreamQuery: unsafe extern "C" fn(HipStream) -> c_int,
    pub hipEventCreateWithFlags: unsafe extern "C" fn(*mut HipEvent, c_uint) -> c_int,
    pub hipEventDestroy: unsafe extern "C" fn(HipEvent) -> c_int,
    pub hipEventRecord: unsafe extern "C" fn(HipEvent, HipStream) -> c_int,
    pub hipEventQuery: unsafe extern "C" fn(HipEvent) -> c_int,
    pub hipMemcpyAsync:
        unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, HipStream) -> c_int,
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
        let lib = dlopen_any(
            "OJAS_HIP_LIB",
            &[
                "libamdhip64.so",
                "libamdhip64.so.6",
                "/opt/rocm/lib/libamdhip64.so",
            ],
            "AMD HIP runtime (libamdhip64.so)",
        )?;
        Ok(Self {
            hipInit: load_sym!(&lib, "hipInit", unsafe extern "C" fn(c_uint) -> c_int),
            hipGetDeviceCount: load_sym!(
                &lib,
                "hipGetDeviceCount",
                unsafe extern "C" fn(*mut c_int) -> c_int
            ),
            hipSetDevice: load_sym!(&lib, "hipSetDevice", unsafe extern "C" fn(c_int) -> c_int),
            hipDeviceGetAttribute: load_sym!(
                &lib,
                "hipDeviceGetAttribute",
                unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int
            ),
            hipMemGetInfo: load_sym!(
                &lib,
                "hipMemGetInfo",
                unsafe extern "C" fn(*mut usize, *mut usize) -> c_int
            ),
            hipMalloc: load_sym!(
                &lib,
                "hipMalloc",
                unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int
            ),
            hipFree: load_sym!(&lib, "hipFree", unsafe extern "C" fn(*mut c_void) -> c_int),
            hipMemsetAsync: load_sym!(
                &lib,
                "hipMemsetAsync",
                unsafe extern "C" fn(*mut c_void, c_int, usize, HipStream) -> c_int
            ),
            hipHostMalloc: load_sym!(
                &lib,
                "hipHostMalloc",
                unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> c_int
            ),
            hipHostFree: load_sym!(
                &lib,
                "hipHostFree",
                unsafe extern "C" fn(*mut c_void) -> c_int
            ),
            hipStreamCreateWithFlags: load_sym!(
                &lib,
                "hipStreamCreateWithFlags",
                unsafe extern "C" fn(*mut HipStream, c_uint) -> c_int
            ),
            hipStreamDestroy: load_sym!(
                &lib,
                "hipStreamDestroy",
                unsafe extern "C" fn(HipStream) -> c_int
            ),
            hipStreamQuery: load_sym!(
                &lib,
                "hipStreamQuery",
                unsafe extern "C" fn(HipStream) -> c_int
            ),
            hipEventCreateWithFlags: load_sym!(
                &lib,
                "hipEventCreateWithFlags",
                unsafe extern "C" fn(*mut HipEvent, c_uint) -> c_int
            ),
            hipEventDestroy: load_sym!(
                &lib,
                "hipEventDestroy",
                unsafe extern "C" fn(HipEvent) -> c_int
            ),
            hipEventRecord: load_sym!(
                &lib,
                "hipEventRecord",
                unsafe extern "C" fn(HipEvent, HipStream) -> c_int
            ),
            hipEventQuery: load_sym!(
                &lib,
                "hipEventQuery",
                unsafe extern "C" fn(HipEvent) -> c_int
            ),
            hipMemcpyAsync: load_sym!(
                &lib,
                "hipMemcpyAsync",
                unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, HipStream) -> c_int
            ),
            hipModuleLoadData: load_sym!(
                &lib,
                "hipModuleLoadData",
                unsafe extern "C" fn(*mut HipModule, *const c_void) -> c_int
            ),
            hipModuleUnload: load_sym!(
                &lib,
                "hipModuleUnload",
                unsafe extern "C" fn(HipModule) -> c_int
            ),
            hipModuleGetFunction: load_sym!(
                &lib,
                "hipModuleGetFunction",
                unsafe extern "C" fn(*mut HipFunction, HipModule, *const c_char) -> c_int
            ),
            hipModuleLaunchKernel: load_sym!(
                &lib,
                "hipModuleLaunchKernel",
                unsafe extern "C" fn(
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
                ) -> c_int
            ),
            _lib: lib,
        })
    }
}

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
    hiprtcCompileProgram: unsafe extern "C" fn(HiprtcProgram, c_int, *const *const c_char) -> c_int,
    hiprtcGetCodeSize: unsafe extern "C" fn(HiprtcProgram, *mut usize) -> c_int,
    hiprtcGetCode: unsafe extern "C" fn(HiprtcProgram, *mut c_char) -> c_int,
    hiprtcDestroyProgram: unsafe extern "C" fn(*mut HiprtcProgram) -> c_int,
}

impl HiprtcApi {
    fn load() -> Result<Self, DeviceError> {
        let lib = dlopen_any(
            "OJAS_HIPRTC_LIB",
            &[
                "libhiprtc.so",
                "libhiprtc.so.6",
                "/opt/rocm/lib/libhiprtc.so",
            ],
            "AMD HIPRTC (libhiprtc.so)",
        )?;
        Ok(Self {
            hiprtcCreateProgram: load_sym!(
                &lib,
                "hiprtcCreateProgram",
                unsafe extern "C" fn(
                    *mut HiprtcProgram,
                    *const c_char,
                    *const c_char,
                    c_int,
                    *const *const c_char,
                    *const *const c_char,
                ) -> c_int
            ),
            hiprtcCompileProgram: load_sym!(
                &lib,
                "hiprtcCompileProgram",
                unsafe extern "C" fn(HiprtcProgram, c_int, *const *const c_char) -> c_int
            ),
            hiprtcGetCodeSize: load_sym!(
                &lib,
                "hiprtcGetCodeSize",
                unsafe extern "C" fn(HiprtcProgram, *mut usize) -> c_int
            ),
            hiprtcGetCode: load_sym!(
                &lib,
                "hiprtcGetCode",
                unsafe extern "C" fn(HiprtcProgram, *mut c_char) -> c_int
            ),
            hiprtcDestroyProgram: load_sym!(
                &lib,
                "hiprtcDestroyProgram",
                unsafe extern "C" fn(*mut HiprtcProgram) -> c_int
            ),
            _lib: lib,
        })
    }

    fn compile_hsaco(&self, source: &str) -> Result<Vec<u8>, DeviceError> {
        let c_src = CString::new(source).map_err(|_| DeviceError::Compile {
            kind: Device::Hip,
            detail: "HIP kernel source contains NUL".to_string(),
        })?;
        let c_name = CString::new("ojas_hip_kernels.hip").expect("static string");
        let mut prog: HiprtcProgram = ptr::null_mut();
        // SAFETY: valid C strings and out-pointer.
        hiprtc_status("hiprtcCreateProgram", unsafe {
            (self.hiprtcCreateProgram)(
                &mut prog,
                c_src.as_ptr(),
                c_name.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
            )
        })?;
        let compile_res = hiprtc_status("hiprtcCompileProgram", unsafe {
            (self.hiprtcCompileProgram)(prog, 0, ptr::null())
        });
        if let Err(err) = compile_res {
            unsafe {
                let _ = (self.hiprtcDestroyProgram)(&mut prog);
            }
            return Err(err);
        }
        let mut size: usize = 0;
        let size_res = hiprtc_status("hiprtcGetCodeSize", unsafe {
            (self.hiprtcGetCodeSize)(prog, &mut size)
        });
        if let Err(err) = size_res {
            unsafe {
                let _ = (self.hiprtcDestroyProgram)(&mut prog);
            }
            return Err(err);
        }
        let mut code = vec![0u8; size];
        let get_res = hiprtc_status("hiprtcGetCode", unsafe {
            (self.hiprtcGetCode)(prog, code.as_mut_ptr().cast::<c_char>())
        });
        unsafe {
            let _ = (self.hiprtcDestroyProgram)(&mut prog);
        }
        get_res?;
        Ok(code)
    }
}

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
        let lib = dlopen_any(
            "OJAS_ROCBLAS_LIB",
            &[
                "librocblas.so",
                "librocblas.so.4",
                "/opt/rocm/lib/librocblas.so",
            ],
            "AMD rocBLAS (librocblas.so)",
        )?;
        Ok(Self {
            rocblas_create_handle: load_sym!(
                &lib,
                "rocblas_create_handle",
                unsafe extern "C" fn(*mut RocblasHandle) -> c_int
            ),
            rocblas_destroy_handle: load_sym!(
                &lib,
                "rocblas_destroy_handle",
                unsafe extern "C" fn(RocblasHandle) -> c_int
            ),
            rocblas_set_stream: load_sym!(
                &lib,
                "rocblas_set_stream",
                unsafe extern "C" fn(RocblasHandle, HipStream) -> c_int
            ),
            rocblas_sgemm: load_sym!(
                &lib,
                "rocblas_sgemm",
                unsafe extern "C" fn(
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
                ) -> c_int
            ),
            _lib: lib,
        })
    }
}

struct StreamState {
    stream: HipStream,
    rocblas: RocblasHandle,
    module: HipModule,
    functions: HashMap<&'static str, HipFunction>,
    fault_word: *mut c_void,
    device_lost: Option<String>,
}

// SAFETY: StreamState is exclusively accessed through `HipRuntime::state` Mutex.
unsafe impl Send for StreamState {}

/// Shared AMD ROCm runtime owning a non-blocking HIP stream, a rocBLAS handle,
/// the compiled HIPRTC kernel module, and a device-resident fault word.
pub(crate) struct HipRuntime {
    pub(crate) ordinal: i32,
    #[allow(dead_code)]
    pub(crate) device_count: i32,
    pub(crate) is_integrated: bool,
    pub(crate) api: HipApi,
    rocblas_api: RocblasApi,
    state: Mutex<StreamState>,
}

// SAFETY: All mutable handles are synchronized inside `state: Mutex<StreamState>`.
unsafe impl Send for HipRuntime {}
unsafe impl Sync for HipRuntime {}

impl Drop for HipRuntime {
    fn drop(&mut self) {
        if let Ok(mut st) = self.state.lock() {
            unsafe {
                let _ = (self.api.hipSetDevice)(self.ordinal);
                if !st.fault_word.is_null() {
                    let _ = (self.api.hipFree)(st.fault_word);
                    st.fault_word = ptr::null_mut();
                }
                if !st.module.is_null() {
                    let _ = (self.api.hipModuleUnload)(st.module);
                    st.module = ptr::null_mut();
                }
                if !st.rocblas.is_null() {
                    let _ = (self.rocblas_api.rocblas_destroy_handle)(st.rocblas);
                    st.rocblas = ptr::null_mut();
                }
                if !st.stream.is_null() {
                    let _ = (self.api.hipStreamDestroy)(st.stream);
                    st.stream = ptr::null_mut();
                }
            }
        }
    }
}

impl HipRuntime {
    pub fn open(ordinal: i32) -> Result<Self, DeviceError> {
        let api = HipApi::load()?;
        let hiprtc = HiprtcApi::load()?;
        let rocblas_api = RocblasApi::load()?;

        // SAFETY: hipInit(0) initializes the ROCm runtime.
        hip_status("hipInit", unsafe { (api.hipInit)(0) })?;
        let mut count: c_int = 0;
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
        hip_status("hipSetDevice", unsafe { (api.hipSetDevice)(ordinal) })?;

        let mut integrated: c_int = 0;
        let _ = unsafe {
            (api.hipDeviceGetAttribute)(&mut integrated, HIP_DEVICE_ATTR_INTEGRATED, ordinal)
        };

        let mut stream: HipStream = ptr::null_mut();
        hip_status("hipStreamCreateWithFlags", unsafe {
            (api.hipStreamCreateWithFlags)(&mut stream, HIP_STREAM_NON_BLOCKING)
        })?;

        let mut rocblas: RocblasHandle = ptr::null_mut();
        let rb_rc = unsafe { (rocblas_api.rocblas_create_handle)(&mut rocblas) };
        if rb_rc != 0 {
            unsafe {
                let _ = (api.hipStreamDestroy)(stream);
            }
            return Err(DeviceError::Init {
                kind: Device::Hip,
                detail: format!("rocblas_create_handle returned {rb_rc}"),
            });
        }
        let rb_st = unsafe { (rocblas_api.rocblas_set_stream)(rocblas, stream) };
        if rb_st != 0 {
            unsafe {
                let _ = (rocblas_api.rocblas_destroy_handle)(rocblas);
                let _ = (api.hipStreamDestroy)(stream);
            }
            return Err(DeviceError::Init {
                kind: Device::Hip,
                detail: format!("rocblas_set_stream returned {rb_st}"),
            });
        }

        let hsaco = hiprtc.compile_hsaco(HIP_KERNELS_SOURCE)?;
        let mut module: HipModule = ptr::null_mut();
        let mod_res = hip_status("hipModuleLoadData", unsafe {
            (api.hipModuleLoadData)(&mut module, hsaco.as_ptr().cast::<c_void>())
        });
        if let Err(err) = mod_res {
            unsafe {
                let _ = (rocblas_api.rocblas_destroy_handle)(rocblas);
                let _ = (api.hipStreamDestroy)(stream);
            }
            return Err(err);
        }

        let mut fault_word: *mut c_void = ptr::null_mut();
        let fw_res = hip_status("hipMalloc(fault_word)", unsafe {
            (api.hipMalloc)(&mut fault_word, std::mem::size_of::<u32>())
        });
        if let Err(err) = fw_res {
            unsafe {
                let _ = (api.hipModuleUnload)(module);
                let _ = (rocblas_api.rocblas_destroy_handle)(rocblas);
                let _ = (api.hipStreamDestroy)(stream);
            }
            return Err(err);
        }
        unsafe {
            let _ = (api.hipMemsetAsync)(fault_word, 0, std::mem::size_of::<u32>(), stream);
        }

        Ok(Self {
            ordinal,
            device_count: count,
            is_integrated: integrated != 0,
            api,
            rocblas_api,
            state: Mutex::new(StreamState {
                stream,
                rocblas,
                module,
                functions: HashMap::new(),
                fault_word,
                device_lost: None,
            }),
        })
    }

    pub fn mem_info(&self) -> Result<(u64, u64), OjasError> {
        unsafe {
            hip_status_to_ojas(
                "hipSetDevice",
                (self.api.hipSetDevice)(self.ordinal),
                0,
                0,
                0,
            )?;
            let mut free: usize = 0;
            let mut total: usize = 0;
            hip_status_to_ojas(
                "hipMemGetInfo",
                (self.api.hipMemGetInfo)(&mut free, &mut total),
                0,
                0,
                0,
            )?;
            Ok((free as u64, total as u64))
        }
    }

    pub fn alloc_device(
        &self,
        nbytes: usize,
        cap: u64,
        live: u64,
    ) -> Result<*mut c_void, OjasError> {
        let size = nbytes.max(4);
        unsafe {
            hip_status_to_ojas(
                "hipSetDevice",
                (self.api.hipSetDevice)(self.ordinal),
                size as u64,
                cap,
                live,
            )?;
            let mut ptr_out: *mut c_void = ptr::null_mut();
            hip_status_to_ojas(
                "hipMalloc",
                (self.api.hipMalloc)(&mut ptr_out, size),
                size as u64,
                cap,
                live,
            )?;
            if ptr_out.is_null() {
                return Err(OjasError::Backend {
                    id: BackendId::Hip,
                    detail: format!("hipMalloc({size}) returned null"),
                });
            }
            Ok(ptr_out)
        }
    }

    pub fn free_device(&self, ptr: *mut c_void) {
        if !ptr.is_null() {
            unsafe {
                let _ = (self.api.hipSetDevice)(self.ordinal);
                let _ = (self.api.hipFree)(ptr);
            }
        }
    }

    pub fn upload_bytes(&self, dst: *mut c_void, src: &[u8]) -> Result<(), OjasError> {
        if src.is_empty() {
            return Ok(());
        }
        let st = self.state.lock().map_err(|_| OjasError::Poisoned)?;
        if let Some(detail) = &st.device_lost {
            return Err(OjasError::DeviceLost {
                backend: BackendId::Hip,
                detail: detail.clone(),
            });
        }
        unsafe {
            hip_status_to_ojas(
                "hipSetDevice",
                (self.api.hipSetDevice)(self.ordinal),
                0,
                0,
                0,
            )?;
            hip_status_to_ojas(
                "hipMemcpyAsync(H2D)",
                (self.api.hipMemcpyAsync)(
                    dst,
                    src.as_ptr().cast::<c_void>(),
                    src.len(),
                    HIP_MEMCPY_H2D,
                    st.stream,
                ),
                src.len() as u64,
                0,
                0,
            )?;
            self.wait_stream_locked(&st)?;
        }
        Ok(())
    }

    pub fn download_bytes(
        &self,
        src: *const c_void,
        offset: usize,
        len: usize,
    ) -> Result<Vec<u8>, OjasError> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let st = self.state.lock().map_err(|_| OjasError::Poisoned)?;
        if let Some(detail) = &st.device_lost {
            return Err(OjasError::DeviceLost {
                backend: BackendId::Hip,
                detail: detail.clone(),
            });
        }
        let mut out = vec![0u8; len];
        unsafe {
            hip_status_to_ojas(
                "hipSetDevice",
                (self.api.hipSetDevice)(self.ordinal),
                0,
                0,
                0,
            )?;
            let src_off = src.cast::<u8>().add(offset).cast::<c_void>();
            hip_status_to_ojas(
                "hipMemcpyAsync(D2H)",
                (self.api.hipMemcpyAsync)(
                    out.as_mut_ptr().cast::<c_void>(),
                    src_off,
                    len,
                    HIP_MEMCPY_D2H,
                    st.stream,
                ),
                len as u64,
                0,
                0,
            )?;
            self.wait_stream_locked(&st)?;
        }
        Ok(out)
    }

    pub fn copy_d2d(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        len: usize,
    ) -> Result<(), OjasError> {
        if len == 0 {
            return Ok(());
        }
        let st = self.state.lock().map_err(|_| OjasError::Poisoned)?;
        unsafe {
            hip_status_to_ojas(
                "hipSetDevice",
                (self.api.hipSetDevice)(self.ordinal),
                0,
                0,
                0,
            )?;
            hip_status_to_ojas(
                "hipMemcpyAsync(D2D)",
                (self.api.hipMemcpyAsync)(dst, src, len, HIP_MEMCPY_D2D, st.stream),
                len as u64,
                0,
                0,
            )?;
        }
        Ok(())
    }

    pub fn sync_and_check_faults(&self) -> Result<(), OjasError> {
        let mut st = self.state.lock().map_err(|_| OjasError::Poisoned)?;
        if let Some(detail) = &st.device_lost {
            return Err(OjasError::DeviceLost {
                backend: BackendId::Hip,
                detail: detail.clone(),
            });
        }
        let mut word: u32 = 0;
        unsafe {
            hip_status_to_ojas(
                "hipSetDevice",
                (self.api.hipSetDevice)(self.ordinal),
                0,
                0,
                0,
            )?;
            hip_status_to_ojas(
                "hipMemcpyAsync(fault_word)",
                (self.api.hipMemcpyAsync)(
                    (&mut word as *mut u32).cast::<c_void>(),
                    st.fault_word,
                    std::mem::size_of::<u32>(),
                    HIP_MEMCPY_D2H,
                    st.stream,
                ),
                4,
                0,
                0,
            )?;
            if let Err(err) = self.wait_stream_locked(&st) {
                if matches!(err, OjasError::DeviceLost { .. }) {
                    st.device_lost = Some(err.to_string());
                }
                return Err(err);
            }
            if word != 0 {
                let _ = (self.api.hipMemsetAsync)(
                    st.fault_word,
                    0,
                    std::mem::size_of::<u32>(),
                    st.stream,
                );
                let _ = self.wait_stream_locked(&st);
            }
        }
        if (word & 2) != 0 {
            return Err(OjasError::OutOfRange {
                op: "hip_kernel",
                detail: "token or target index out of vocabulary bounds".to_string(),
            });
        }
        if (word & 1) != 0 {
            return Err(OjasError::NonFinite { op: "hip_kernel" });
        }
        Ok(())
    }

    pub fn launch(
        &self,
        kernel: &'static str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &mut [*mut c_void],
    ) -> Result<(), OjasError> {
        let mut st = self.state.lock().map_err(|_| OjasError::Poisoned)?;
        if let Some(detail) = &st.device_lost {
            return Err(OjasError::DeviceLost {
                backend: BackendId::Hip,
                detail: detail.clone(),
            });
        }
        let func = if let Some(&f) = st.functions.get(kernel) {
            f
        } else {
            let cname = CString::new(kernel).map_err(|_| OjasError::Backend {
                id: BackendId::Hip,
                detail: format!("invalid kernel name {kernel}"),
            })?;
            let mut f: HipFunction = ptr::null_mut();
            hip_status_to_ojas(
                "hipModuleGetFunction",
                unsafe { (self.api.hipModuleGetFunction)(&mut f, st.module, cname.as_ptr()) },
                0,
                0,
                0,
            )?;
            st.functions.insert(kernel, f);
            f
        };
        let mut full_args: Vec<*mut c_void> = Vec::with_capacity(args.len() + 1);
        full_args.extend_from_slice(args);
        let mut fw_ptr = st.fault_word;
        full_args.push((&mut fw_ptr as *mut *mut c_void).cast::<c_void>());
        unsafe {
            hip_status_to_ojas(
                "hipSetDevice",
                (self.api.hipSetDevice)(self.ordinal),
                0,
                0,
                0,
            )?;
            hip_status_to_ojas(
                kernel,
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
                    full_args.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                0,
                0,
                0,
            )?;
        }
        Ok(())
    }

    pub fn launch_no_fault(
        &self,
        kernel: &'static str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &mut [*mut c_void],
    ) -> Result<(), OjasError> {
        let mut st = self.state.lock().map_err(|_| OjasError::Poisoned)?;
        let func = if let Some(&f) = st.functions.get(kernel) {
            f
        } else {
            let cname = CString::new(kernel).map_err(|_| OjasError::Backend {
                id: BackendId::Hip,
                detail: format!("invalid kernel name {kernel}"),
            })?;
            let mut f: HipFunction = ptr::null_mut();
            hip_status_to_ojas(
                "hipModuleGetFunction",
                unsafe { (self.api.hipModuleGetFunction)(&mut f, st.module, cname.as_ptr()) },
                0,
                0,
                0,
            )?;
            st.functions.insert(kernel, f);
            f
        };
        unsafe {
            hip_status_to_ojas(
                "hipSetDevice",
                (self.api.hipSetDevice)(self.ordinal),
                0,
                0,
                0,
            )?;
            hip_status_to_ojas(
                kernel,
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
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                0,
                0,
                0,
            )?;
        }
        Ok(())
    }

    /// Row-major `C = alpha * op(A) * op(B) + beta * C` via column-major
    /// `rocblas_sgemm` (`C^T = alpha * op(B)^T * op(A)^T + beta * C^T`).
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_row_major(
        &self,
        op: &'static str,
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
        cap: u64,
        live: u64,
    ) -> Result<(), OjasError> {
        let st = self.state.lock().map_err(|_| OjasError::Poisoned)?;
        if let Some(detail) = &st.device_lost {
            return Err(OjasError::DeviceLost {
                backend: BackendId::Hip,
                detail: detail.clone(),
            });
        }
        let op_b = if trans_b {
            ROCBLAS_OP_TRANS
        } else {
            ROCBLAS_OP_NONE
        };
        let op_a = if trans_a {
            ROCBLAS_OP_TRANS
        } else {
            ROCBLAS_OP_NONE
        };
        let rc = unsafe {
            let _ = (self.api.hipSetDevice)(self.ordinal);
            (self.rocblas_api.rocblas_sgemm)(
                st.rocblas,
                op_b,
                op_a,
                n as c_int,
                m as c_int,
                k as c_int,
                &alpha,
                b,
                ldb as c_int,
                a,
                lda as c_int,
                &beta,
                c,
                ldc as c_int,
            )
        };
        rocblas_status_to_ojas(op, rc, cap, live)
    }

    unsafe fn wait_stream_locked(&self, st: &StreamState) -> Result<(), OjasError> {
        let mut event: HipEvent = ptr::null_mut();
        hip_status_to_ojas(
            "hipEventCreateWithFlags",
            (self.api.hipEventCreateWithFlags)(&mut event, HIP_EVENT_DISABLE_TIMING),
            0,
            0,
            0,
        )?;
        let rec = (self.api.hipEventRecord)(event, st.stream);
        if rec != 0 {
            let _ = (self.api.hipEventDestroy)(event);
            return hip_status_to_ojas("hipEventRecord", rec, 0, 0, 0);
        }
        let waited = copy_wait(COPY_TIMEOUT, || {
            not_ready("hipEventQuery", (self.api.hipEventQuery)(event))
        });
        let _ = (self.api.hipEventDestroy)(event);
        waited.map_err(|err| match err {
            DeviceError::Launch { detail, .. } if detail.contains("did not finish within") => {
                OjasError::wait_timeout(BackendId::Hip, COPY_TIMEOUT.as_millis() as u64, detail)
            }
            DeviceError::NoDevice { detail, .. } => OjasError::DeviceLost {
                backend: BackendId::Hip,
                detail,
            },
            other => OjasError::Backend {
                id: BackendId::Hip,
                detail: other.to_string(),
            },
        })
    }
}
