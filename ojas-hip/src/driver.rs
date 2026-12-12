//! HIP runtime, HIPRTC kernel compiler, and rocBLAS dynamic driver.
//!
//! When the `hip` feature is enabled, [`DynHipDriver`] dynamically loads
//! `libamdhip64.so`, `libhiprtc.so`, and `librocblas.so` via `libloading`.
//! No ROCm headers are required at compile time. When the libraries or a HIP
//! device are absent at runtime, opening fails closed with
//! [`DeviceError::NoDevice`] — never falling back to CPU execution.

use std::fmt;

use ojas_core::{BackendId, OjasError};
use ojas_device::{Device, DeviceError};

/// `hipErrorNotReady` status code in ROCm HIP.
#[allow(dead_code)]
pub(crate) const HIP_ERROR_NOT_READY: i32 = 600;

/// Status codes from ROCm HIP `hipError_t`.
///
/// - `0` (`hipSuccess`): `Ok(())`
/// - `2` (`hipErrorOutOfMemory`): [`DeviceError::Capacity`]
/// - `3 | 4 | 35 | 100 | 101` (`NotInitialized`, `Deinitialized`,
///   `InsufficientDriver`, `NoDevice`, `InvalidDevice`): [`DeviceError::NoDevice`]
/// - Everything else: [`DeviceError::Launch`]
pub(crate) fn hip_status(op: &str, code: i32) -> Result<(), DeviceError> {
    match code {
        0 => Ok(()),
        2 => Err(DeviceError::Capacity {
            kind: Device::Hip,
            detail: format!("{op} ran out of memory"),
        }),
        3 | 4 | 35 | 100 | 101 => Err(DeviceError::NoDevice {
            kind: Device::Hip,
            detail: format!("{op} returned status {code}"),
        }),
        _ => Err(DeviceError::Launch {
            kind: Device::Hip,
            detail: format!("{op} returned status {code}"),
        }),
    }
}

/// Map a HIP runtime status code to a typed [`OjasError`].
///
/// - `hipErrorOutOfMemory` (2) -> [`OjasError::CapacityExceeded`]
/// - `hipErrorLaunchTimeOut` (702) -> [`OjasError::WaitTimeout`]
/// - `hipErrorNotInitialized` (3), `hipErrorDeinitialized` (4),
///   `hipErrorNoDevice` (100), `hipErrorInvalidDevice` (101),
///   `hipErrorIllegalAddress` (700), `hipErrorHardwareStackError` (701),
///   `hipErrorAssert` (710), `hipErrorContextIsDestroyed` (709) -> [`OjasError::DeviceLost`]
/// - Any other non-zero status -> [`OjasError::Backend`]
pub fn hip_status_to_ojas(op: &str, code: i32, requested: u64) -> Result<(), OjasError> {
    match code {
        0 => Ok(()),
        2 => Err(OjasError::CapacityExceeded {
            requested,
            cap: 0,
            live: 0,
        }),
        702 => Err(OjasError::wait_timeout(
            BackendId::Hip,
            crate::COPY_TIMEOUT.as_millis() as u64,
            format!("{op} timed out (hipErrorLaunchTimeOut)"),
        )),
        3 | 4 | 35 | 100 | 101 | 700 | 701 | 709 | 710 => Err(OjasError::DeviceLost {
            backend: BackendId::Hip,
            detail: format!("{op} failed with HIP status {code}"),
        }),
        _ => Err(OjasError::Backend {
            id: BackendId::Hip,
            detail: format!("{op} failed with HIP status {code}"),
        }),
    }
}

/// Typed kernel launch arguments dispatched onto a HIP device.
#[cfg_attr(not(feature = "hip"), allow(dead_code))]
#[derive(Clone, Debug)]
pub(crate) enum HipOp {
    SiluFwd {
        x: (u64, usize),
        y: (u64, usize),
        n: usize,
    },
    SiluBwd {
        x: (u64, usize),
        dy: (u64, usize),
        dx: (u64, usize),
        n: usize,
    },
    SigmoidFwd {
        x: (u64, usize),
        y: (u64, usize),
        n: usize,
    },
    SigmoidBwd {
        x: (u64, usize),
        dy: (u64, usize),
        dx: (u64, usize),
        n: usize,
    },
    MulFwd {
        a: (u64, usize),
        b: (u64, usize),
        y: (u64, usize),
        n: usize,
    },
    MulBwd {
        a: (u64, usize),
        b: (u64, usize),
        dy: (u64, usize),
        da: (u64, usize),
        db: (u64, usize),
        n: usize,
    },
    AddFwd {
        a: (u64, usize),
        b: (u64, usize),
        y: (u64, usize),
        n: usize,
    },
    ScaleFwd {
        x: (u64, usize),
        scale: f32,
        y: (u64, usize),
        n: usize,
    },
    AccumulateGrad {
        acc: (u64, usize),
        g: (u64, usize),
        n: usize,
    },
    ScaleGrad {
        g: (u64, usize),
        scale: f32,
        n: usize,
    },
    EmbeddingFwd {
        table: (u64, usize),
        ids: (u64, usize),
        out: (u64, usize),
        num_ids: usize,
        dim: usize,
        vocab: usize,
    },
    EmbeddingBwd {
        ids: (u64, usize),
        dy: (u64, usize),
        dtable: (u64, usize),
        num_ids: usize,
        dim: usize,
        vocab: usize,
    },
    RmsNormFwd {
        x: (u64, usize),
        w: (u64, usize),
        y: (u64, usize),
        rows: usize,
        dim: usize,
        eps: f32,
    },
    RmsNormBwd {
        x: (u64, usize),
        w: (u64, usize),
        dy: (u64, usize),
        dx: (u64, usize),
        dw: (u64, usize),
        rows: usize,
        dim: usize,
        eps: f32,
    },
    RopeHalfSplitFwd {
        x: (u64, usize),
        cos: (u64, usize),
        sin: (u64, usize),
        y: (u64, usize),
        b: usize,
        t: usize,
        h: usize,
        d: usize,
    },
    RopeHalfSplitBwd {
        dy: (u64, usize),
        cos: (u64, usize),
        sin: (u64, usize),
        dx: (u64, usize),
        b: usize,
        t: usize,
        h: usize,
        d: usize,
    },
    CausalSdpaFwd {
        q: (u64, usize),
        k: (u64, usize),
        v: (u64, usize),
        out: (u64, usize),
        lse: (u64, usize),
        b: usize,
        h: usize,
        hkv: usize,
        t: usize,
        d: usize,
        window: usize,
        scale: f32,
    },
    CausalSdpaBwd {
        q: (u64, usize),
        k: (u64, usize),
        v: (u64, usize),
        out: (u64, usize),
        lse: (u64, usize),
        dout: (u64, usize),
        dq: (u64, usize),
        dk: (u64, usize),
        dv: (u64, usize),
        b: usize,
        h: usize,
        hkv: usize,
        t: usize,
        d: usize,
        window: usize,
        scale: f32,
    },
    CachedAttnFwd {
        q: (u64, usize),
        kc: (u64, usize),
        vc: (u64, usize),
        out: (u64, usize),
        b: usize,
        tq: usize,
        tcap: usize,
        h: usize,
        hkv: usize,
        d: usize,
        kv_len: usize,
        window: usize,
        scale: f32,
    },
    KvCacheWrite {
        cache: (u64, usize),
        src: (u64, usize),
        b: usize,
        tcap: usize,
        tsrc: usize,
        hkv: usize,
        d: usize,
        at: usize,
    },
    PerHeadGateFwd {
        x: (u64, usize),
        w: (u64, usize),
        b_vec: (u64, usize),
        attn: (u64, usize),
        out: (u64, usize),
        rows: usize,
        h: usize,
        d_in: usize,
        d_head: usize,
    },
    PerHeadGateBwd {
        x: (u64, usize),
        w: (u64, usize),
        b_vec: (u64, usize),
        attn: (u64, usize),
        dout: (u64, usize),
        dx: (u64, usize),
        dw: (u64, usize),
        db: (u64, usize),
        dattn: (u64, usize),
        rows: usize,
        h: usize,
        d_in: usize,
        d_head: usize,
    },
    VresBlendFwd {
        v: (u64, usize),
        v0: (u64, usize),
        lam: (u64, usize),
        out: (u64, usize),
        n: usize,
    },
    VresBlendBwd {
        v: (u64, usize),
        v0: (u64, usize),
        lam: (u64, usize),
        dout: (u64, usize),
        dv: (u64, usize),
        dv0: (u64, usize),
        dlam: (u64, usize),
        n: usize,
    },
    CeMeanFwd {
        logits: (u64, usize),
        targets: (u64, usize),
        loss_out: (u64, usize),
        rows: usize,
        vocab: usize,
        ignore_index: Option<u32>,
    },
    CeMeanBwd {
        logits: (u64, usize),
        targets: (u64, usize),
        dlogits: (u64, usize),
        rows: usize,
        vocab: usize,
        ignore_index: Option<u32>,
    },
    SumSqNorm {
        x: (u64, usize),
        n: usize,
    },
    AdamwStep {
        p: (u64, usize),
        g: (u64, usize),
        m: (u64, usize),
        v: (u64, usize),
        n: usize,
        lr: f32,
        wd: f32,
        b1: f32,
        b2: f32,
        eps: f32,
        bc1: f32,
        bc2: f32,
    },
    Permute {
        x: (u64, usize),
        y: (u64, usize),
        n: usize,
        out_strides: Vec<usize>,
        in_strides_perm: Vec<usize>,
    },
    ArgmaxRows {
        x: (u64, usize),
        out: (u64, usize),
        rows: usize,
        cols: usize,
    },
    TopkRows {
        x: (u64, usize),
        out_vals: (u64, usize),
        out_ids: (u64, usize),
        rows: usize,
        cols: usize,
        k: usize,
    },
}

/// Abstract HIP runtime + rocBLAS + kernel execution driver.
pub(crate) trait HipDriver: Send + Sync + fmt::Debug {
    fn ordinal(&self) -> i32;
    fn device_count(&self) -> i32;
    fn mem_info(&self) -> (Option<u64>, Option<u64>);
    fn resident_bytes(&self) -> u64;
    fn alloc(&self, bytes: usize) -> Result<u64, OjasError>;
    fn free(&self, ptr: u64, bytes: usize);
    fn copy_h2d(&self, dst_ptr: u64, dst_offset: usize, src: &[u8]) -> Result<(), OjasError>;
    fn copy_d2h(&self, src_ptr: u64, src_offset: usize, dst: &mut [u8]) -> Result<(), OjasError>;
    fn copy_d2d(
        &self,
        dst_ptr: u64,
        dst_offset: usize,
        src_ptr: u64,
        src_offset: usize,
        len: usize,
    ) -> Result<(), OjasError>;
    fn zero_fill(&self, ptr: u64, offset: usize, len: usize) -> Result<(), OjasError>;
    fn sync(&self) -> Result<(), OjasError>;
    fn take_fault(&self) -> Result<(), OjasError>;
    /// Row-major GEMM: `C = alpha * op(A) @ op(B) + beta * C`.
    #[allow(clippy::too_many_arguments)]
    fn sgemm(
        &self,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: (u64, usize),
        lda: usize,
        b: (u64, usize),
        ldb: usize,
        beta: f32,
        c: (u64, usize),
        ldc: usize,
    ) -> Result<(), OjasError>;
    fn dispatch(&self, op: HipOp) -> Result<f64, OjasError>;
}

/// Dynamic ROCm HIP / HIPRTC / rocBLAS driver loaded via `libloading`.
#[cfg(feature = "hip")]
pub(crate) mod dyn_hip {
    use super::*;
    use std::collections::HashMap;
    use std::ffi::{c_char, c_int, c_uint, c_void, CString};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Mutex;

    use crate::kernels::{HIP_KERNEL_SOURCE, KERNEL_NAMES};

    type HipStream = *mut c_void;
    type HipModule = *mut c_void;
    type HipFunction = *mut c_void;
    type HiprtcProgram = *mut c_void;
    type RocblasHandle = *mut c_void;

    const HIP_MEMCPY_H2D: c_int = 1;
    const HIP_MEMCPY_D2H: c_int = 2;
    const HIP_MEMCPY_D2D: c_int = 3;
    const ROCBLAS_OP_NONE: c_int = 111;
    const ROCBLAS_OP_TRANS: c_int = 112;

    type FnHipInit = unsafe extern "C" fn(c_uint) -> c_int;
    type FnHipGetDeviceCount = unsafe extern "C" fn(*mut c_int) -> c_int;
    type FnHipSetDevice = unsafe extern "C" fn(c_int) -> c_int;
    type FnHipMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> c_int;
    type FnHipMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;
    type FnHipFree = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnHipMemset = unsafe extern "C" fn(*mut c_void, c_int, usize) -> c_int;
    type FnHipMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int;
    type FnHipStreamCreate = unsafe extern "C" fn(*mut HipStream) -> c_int;
    type FnHipStreamDestroy = unsafe extern "C" fn(HipStream) -> c_int;
    type FnHipStreamSynchronize = unsafe extern "C" fn(HipStream) -> c_int;
    type FnHipModuleLoadData = unsafe extern "C" fn(*mut HipModule, *const c_void) -> c_int;
    type FnHipModuleUnload = unsafe extern "C" fn(HipModule) -> c_int;
    type FnHipModuleGetFunction =
        unsafe extern "C" fn(*mut HipFunction, HipModule, *const c_char) -> c_int;
    type FnHipModuleLaunchKernel = unsafe extern "C" fn(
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
    ) -> c_int;

    type FnHiprtcCreateProgram = unsafe extern "C" fn(
        *mut HiprtcProgram,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int;
    type FnHiprtcCompileProgram =
        unsafe extern "C" fn(HiprtcProgram, c_int, *const *const c_char) -> c_int;
    type FnHiprtcGetCodeSize = unsafe extern "C" fn(HiprtcProgram, *mut usize) -> c_int;
    type FnHiprtcGetCode = unsafe extern "C" fn(HiprtcProgram, *mut c_char) -> c_int;
    type FnHiprtcDestroyProgram = unsafe extern "C" fn(*mut HiprtcProgram) -> c_int;

    type FnRocblasCreateHandle = unsafe extern "C" fn(*mut RocblasHandle) -> c_int;
    type FnRocblasDestroyHandle = unsafe extern "C" fn(RocblasHandle) -> c_int;
    type FnRocblasSetStream = unsafe extern "C" fn(RocblasHandle, HipStream) -> c_int;
    type FnRocblasSgemm = unsafe extern "C" fn(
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
    ) -> c_int;

    struct HipSymbols {
        _hip_lib: libloading::Library,
        _rocblas_lib: Option<libloading::Library>,
        hip_init: FnHipInit,
        hip_get_device_count: FnHipGetDeviceCount,
        hip_set_device: FnHipSetDevice,
        hip_mem_get_info: FnHipMemGetInfo,
        hip_malloc: FnHipMalloc,
        hip_free: FnHipFree,
        hip_memset: FnHipMemset,
        hip_memcpy: FnHipMemcpy,
        hip_stream_create: FnHipStreamCreate,
        hip_stream_destroy: FnHipStreamDestroy,
        hip_stream_synchronize: FnHipStreamSynchronize,
        hip_module_load_data: FnHipModuleLoadData,
        hip_module_unload: FnHipModuleUnload,
        hip_module_get_function: FnHipModuleGetFunction,
        hip_module_launch_kernel: FnHipModuleLaunchKernel,
        rocblas_create_handle: Option<FnRocblasCreateHandle>,
        rocblas_destroy_handle: Option<FnRocblasDestroyHandle>,
        rocblas_set_stream: Option<FnRocblasSetStream>,
        rocblas_sgemm: Option<FnRocblasSgemm>,
    }

    // SAFETY: Loaded C function pointers and library handles remain valid for
    // the lifetime of HipSymbols and are synchronized via Mutex inside DynHipDriver.
    unsafe impl Send for HipSymbols {}
    unsafe impl Sync for HipSymbols {}

    fn load_lib(candidates: &[&str]) -> Result<libloading::Library, String> {
        let mut last_err = String::new();
        for name in candidates {
            // SAFETY: Loading a shared library by name; symbol signatures are
            // verified against the ROCm HIP / rocBLAS / HIPRTC C ABI.
            match unsafe { libloading::Library::new(name) } {
                Ok(lib) => return Ok(lib),
                Err(e) => last_err = format!("{name}: {e}"),
            }
        }
        Err(last_err)
    }

    unsafe fn sym<T: Copy>(lib: &libloading::Library, name: &[u8]) -> Result<T, DeviceError> {
        // SAFETY: Caller specifies the exact C ABI signature for `name`.
        let s: libloading::Symbol<'_, T> = lib.get(name).map_err(|e| DeviceError::Init {
            kind: Device::Hip,
            detail: format!("missing HIP symbol {}: {e}", String::from_utf8_lossy(name)),
        })?;
        Ok(*s)
    }

    struct RuntimeState {
        stream: HipStream,
        module: HipModule,
        functions: HashMap<&'static str, HipFunction>,
        rocblas: RocblasHandle,
        fault_dev_ptr: *mut c_void,
        pending_fault: Option<OjasError>,
    }

    // SAFETY: Access to stream, module, rocblas handle, and fault buffer is
    // serialized by the enclosing Mutex.
    unsafe impl Send for RuntimeState {}

    pub(crate) struct DynHipDriver {
        syms: HipSymbols,
        ordinal: i32,
        devices: i32,
        resident: AtomicU64,
        state: Mutex<RuntimeState>,
    }

    impl fmt::Debug for DynHipDriver {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("DynHipDriver")
                .field("ordinal", &self.ordinal)
                .field("devices", &self.devices)
                .field("resident", &self.resident.load(Ordering::Relaxed))
                .finish()
        }
    }

    impl Drop for DynHipDriver {
        fn drop(&mut self) {
            if let Ok(state) = self.state.lock() {
                // SAFETY: Each handle was created by this driver and is destroyed once.
                unsafe {
                    if !state.fault_dev_ptr.is_null() {
                        let _ = (self.syms.hip_free)(state.fault_dev_ptr);
                    }
                    if !state.rocblas.is_null() {
                        if let Some(destroy) = self.syms.rocblas_destroy_handle {
                            let _ = destroy(state.rocblas);
                        }
                    }
                    if !state.module.is_null() {
                        let _ = (self.syms.hip_module_unload)(state.module);
                    }
                    if !state.stream.is_null() {
                        let _ = (self.syms.hip_stream_destroy)(state.stream);
                    }
                }
            }
        }
    }

    impl DynHipDriver {
        pub(crate) fn open(ordinal: i32) -> Result<Self, DeviceError> {
            let hip_lib = load_lib(&[
                "libamdhip64.so",
                "libamdhip64.so.6",
                "libamdhip64.so.5",
                "/opt/rocm/lib/libamdhip64.so",
            ])
            .map_err(|detail| DeviceError::NoDevice {
                kind: Device::Hip,
                detail: format!("could not load libamdhip64: {detail}"),
            })?;

            let rocblas_lib = load_lib(&[
                "librocblas.so",
                "librocblas.so.4",
                "/opt/rocm/lib/librocblas.so",
            ])
            .ok();

            // SAFETY: Symbols match the ROCm HIP and rocBLAS C ABI.
            let syms = unsafe {
                let rocblas_create_handle = rocblas_lib
                    .as_ref()
                    .and_then(|l| sym::<FnRocblasCreateHandle>(l, b"rocblas_create_handle\0").ok());
                let rocblas_destroy_handle = rocblas_lib.as_ref().and_then(|l| {
                    sym::<FnRocblasDestroyHandle>(l, b"rocblas_destroy_handle\0").ok()
                });
                let rocblas_set_stream = rocblas_lib
                    .as_ref()
                    .and_then(|l| sym::<FnRocblasSetStream>(l, b"rocblas_set_stream\0").ok());
                let rocblas_sgemm = rocblas_lib
                    .as_ref()
                    .and_then(|l| sym::<FnRocblasSgemm>(l, b"rocblas_sgemm\0").ok());

                HipSymbols {
                    hip_init: sym(&hip_lib, b"hipInit\0")?,
                    hip_get_device_count: sym(&hip_lib, b"hipGetDeviceCount\0")?,
                    hip_set_device: sym(&hip_lib, b"hipSetDevice\0")?,
                    hip_mem_get_info: sym(&hip_lib, b"hipMemGetInfo\0")?,
                    hip_malloc: sym(&hip_lib, b"hipMalloc\0")?,
                    hip_free: sym(&hip_lib, b"hipFree\0")?,
                    hip_memset: sym(&hip_lib, b"hipMemset\0")?,
                    hip_memcpy: sym(&hip_lib, b"hipMemcpy\0")?,
                    hip_stream_create: sym(&hip_lib, b"hipStreamCreate\0")?,
                    hip_stream_destroy: sym(&hip_lib, b"hipStreamDestroy\0")?,
                    hip_stream_synchronize: sym(&hip_lib, b"hipStreamSynchronize\0")?,
                    hip_module_load_data: sym(&hip_lib, b"hipModuleLoadData\0")?,
                    hip_module_unload: sym(&hip_lib, b"hipModuleUnload\0")?,
                    hip_module_get_function: sym(&hip_lib, b"hipModuleGetFunction\0")?,
                    hip_module_launch_kernel: sym(&hip_lib, b"hipModuleLaunchKernel\0")?,
                    rocblas_create_handle,
                    rocblas_destroy_handle,
                    rocblas_set_stream,
                    rocblas_sgemm,
                    _hip_lib: hip_lib,
                    _rocblas_lib: rocblas_lib,
                }
            };

            // SAFETY: hipInit(0) initializes the HIP driver.
            hip_status("hipInit", unsafe { (syms.hip_init)(0) })?;
            let mut count: c_int = 0;
            // SAFETY: `count` is a valid aligned c_int out-pointer.
            hip_status("hipGetDeviceCount", unsafe {
                (syms.hip_get_device_count)(&mut count)
            })?;
            if count <= 0 {
                return Err(DeviceError::NoDevice {
                    kind: Device::Hip,
                    detail: format!("hipGetDeviceCount returned {count}"),
                });
            }
            crate::check_ordinal(ordinal, count)?;
            // SAFETY: `ordinal` is validated in 0..count.
            hip_status("hipSetDevice", unsafe { (syms.hip_set_device)(ordinal) })?;

            let mut stream: HipStream = std::ptr::null_mut();
            // SAFETY: `stream` is a valid out-pointer.
            hip_status("hipStreamCreate", unsafe {
                (syms.hip_stream_create)(&mut stream)
            })?;

            // Compile embedded HIP C++ kernels via hiprtc.
            let code = compile_hiprtc(HIP_KERNEL_SOURCE)?;
            let mut module: HipModule = std::ptr::null_mut();
            // SAFETY: `code` is a valid compiled HSACO image buffer.
            hip_status("hipModuleLoadData", unsafe {
                (syms.hip_module_load_data)(&mut module, code.as_ptr().cast())
            })?;

            let mut functions = HashMap::with_capacity(KERNEL_NAMES.len());
            for &name in KERNEL_NAMES {
                let cname = CString::new(name).map_err(|_| DeviceError::Compile {
                    kind: Device::Hip,
                    detail: format!("kernel name contains NUL: {name}"),
                })?;
                let mut func: HipFunction = std::ptr::null_mut();
                // SAFETY: `module` is live and `cname` is NUL-terminated.
                hip_status("hipModuleGetFunction", unsafe {
                    (syms.hip_module_get_function)(&mut func, module, cname.as_ptr())
                })?;
                functions.insert(name, func);
            }

            let mut rocblas: RocblasHandle = std::ptr::null_mut();
            if let Some(create) = syms.rocblas_create_handle {
                // SAFETY: `rocblas` is a valid out-pointer.
                let st = unsafe { create(&mut rocblas) };
                if st != 0 {
                    return Err(DeviceError::Init {
                        kind: Device::Hip,
                        detail: format!("rocblas_create_handle returned {st}"),
                    });
                }
                if let Some(set_stream) = syms.rocblas_set_stream {
                    // SAFETY: `rocblas` and `stream` are valid handles.
                    let st = unsafe { set_stream(rocblas, stream) };
                    if st != 0 {
                        return Err(DeviceError::Init {
                            kind: Device::Hip,
                            detail: format!("rocblas_set_stream returned {st}"),
                        });
                    }
                }
            }

            let mut fault_dev_ptr: *mut c_void = std::ptr::null_mut();
            // SAFETY: Allocate 4-byte device fault word and zero it.
            hip_status("hipMalloc(fault)", unsafe {
                (syms.hip_malloc)(&mut fault_dev_ptr, std::mem::size_of::<c_int>())
            })?;
            hip_status("hipMemset(fault)", unsafe {
                (syms.hip_memset)(fault_dev_ptr, 0, std::mem::size_of::<c_int>())
            })?;

            Ok(Self {
                syms,
                ordinal,
                devices: count,
                resident: AtomicU64::new(0),
                state: Mutex::new(RuntimeState {
                    stream,
                    module,
                    functions,
                    rocblas,
                    fault_dev_ptr,
                    pending_fault: None,
                }),
            })
        }

        fn ensure_device(&self) -> Result<(), OjasError> {
            // SAFETY: Sets thread-local HIP device ordinal.
            let st = unsafe { (self.syms.hip_set_device)(self.ordinal) };
            hip_status_to_ojas("hipSetDevice", st, 0)
        }
    }

    fn compile_hiprtc(source: &str) -> Result<Vec<u8>, DeviceError> {
        let rtc_lib = load_lib(&[
            "libhiprtc.so",
            "libhiprtc.so.6",
            "/opt/rocm/lib/libhiprtc.so",
        ])
        .map_err(|detail| DeviceError::Compile {
            kind: Device::Hip,
            detail: format!("could not load libhiprtc: {detail}"),
        })?;

        // SAFETY: Symbols match the ROCm HIPRTC C ABI.
        unsafe {
            let create: FnHiprtcCreateProgram = sym(&rtc_lib, b"hiprtcCreateProgram\0")?;
            let compile: FnHiprtcCompileProgram = sym(&rtc_lib, b"hiprtcCompileProgram\0")?;
            let code_size: FnHiprtcGetCodeSize = sym(&rtc_lib, b"hiprtcGetCodeSize\0")?;
            let get_code: FnHiprtcGetCode = sym(&rtc_lib, b"hiprtcGetCode\0")?;
            let destroy: FnHiprtcDestroyProgram = sym(&rtc_lib, b"hiprtcDestroyProgram\0")?;

            let csrc = CString::new(source).map_err(|_| DeviceError::Compile {
                kind: Device::Hip,
                detail: "HIP kernel source contains NUL".to_string(),
            })?;
            let cname = CString::new("ojas_kernels.hip").expect("static name");
            let mut prog: HiprtcProgram = std::ptr::null_mut();
            let st = create(
                &mut prog,
                csrc.as_ptr(),
                cname.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            );
            if st != 0 {
                return Err(DeviceError::Compile {
                    kind: Device::Hip,
                    detail: format!("hiprtcCreateProgram failed with status {st}"),
                });
            }
            let st = compile(prog, 0, std::ptr::null());
            if st != 0 {
                let _ = destroy(&mut prog);
                return Err(DeviceError::Compile {
                    kind: Device::Hip,
                    detail: format!("hiprtcCompileProgram failed with status {st}"),
                });
            }
            let mut size: usize = 0;
            let st = code_size(prog, &mut size);
            if st != 0 {
                let _ = destroy(&mut prog);
                return Err(DeviceError::Compile {
                    kind: Device::Hip,
                    detail: format!("hiprtcGetCodeSize failed with status {st}"),
                });
            }
            let mut buf = vec![0u8; size];
            let st = get_code(prog, buf.as_mut_ptr().cast());
            let _ = destroy(&mut prog);
            if st != 0 {
                return Err(DeviceError::Compile {
                    kind: Device::Hip,
                    detail: format!("hiprtcGetCode failed with status {st}"),
                });
            }
            Ok(buf)
        }
    }

    impl HipDriver for DynHipDriver {
        fn ordinal(&self) -> i32 {
            self.ordinal
        }

        fn device_count(&self) -> i32 {
            self.devices
        }

        fn mem_info(&self) -> (Option<u64>, Option<u64>) {
            if self.ensure_device().is_err() {
                return (None, None);
            }
            let mut free: usize = 0;
            let mut total: usize = 0;
            // SAFETY: Valid aligned out-pointers.
            let st = unsafe { (self.syms.hip_mem_get_info)(&mut free, &mut total) };
            if st == 0 {
                (Some(total as u64), Some(free as u64))
            } else {
                (None, None)
            }
        }

        fn resident_bytes(&self) -> u64 {
            self.resident.load(Ordering::Relaxed)
        }

        fn alloc(&self, bytes: usize) -> Result<u64, OjasError> {
            self.ensure_device()?;
            if bytes == 0 {
                return Ok(0);
            }
            let mut ptr: *mut c_void = std::ptr::null_mut();
            // SAFETY: `ptr` is a valid out-pointer.
            let st = unsafe { (self.syms.hip_malloc)(&mut ptr, bytes) };
            hip_status_to_ojas("hipMalloc", st, bytes as u64)?;
            self.resident.fetch_add(bytes as u64, Ordering::Relaxed);
            Ok(ptr as usize as u64)
        }

        fn free(&self, ptr: u64, bytes: usize) {
            if ptr == 0 {
                return;
            }
            let _ = self.ensure_device();
            // SAFETY: `ptr` came from `hipMalloc` and is freed once.
            unsafe {
                let _ = (self.syms.hip_free)(ptr as usize as *mut c_void);
            }
            self.resident.fetch_sub(bytes as u64, Ordering::Relaxed);
        }

        fn copy_h2d(&self, dst_ptr: u64, dst_offset: usize, src: &[u8]) -> Result<(), OjasError> {
            if src.is_empty() {
                return Ok(());
            }
            self.ensure_device()?;
            let dst = (dst_ptr as usize + dst_offset) as *mut c_void;
            // SAFETY: `dst` is a valid device pointer within allocation bounds and `src` is live.
            let st = unsafe {
                (self.syms.hip_memcpy)(dst, src.as_ptr().cast(), src.len(), HIP_MEMCPY_H2D)
            };
            hip_status_to_ojas("hipMemcpy(H2D)", st, src.len() as u64)
        }

        fn copy_d2h(
            &self,
            src_ptr: u64,
            src_offset: usize,
            dst: &mut [u8],
        ) -> Result<(), OjasError> {
            if dst.is_empty() {
                return Ok(());
            }
            self.ensure_device()?;
            let src = (src_ptr as usize + src_offset) as *const c_void;
            // SAFETY: `src` is a valid device pointer within allocation bounds and `dst` is live.
            let st = unsafe {
                (self.syms.hip_memcpy)(dst.as_mut_ptr().cast(), src, dst.len(), HIP_MEMCPY_D2H)
            };
            hip_status_to_ojas("hipMemcpy(D2H)", st, dst.len() as u64)
        }

        fn copy_d2d(
            &self,
            dst_ptr: u64,
            dst_offset: usize,
            src_ptr: u64,
            src_offset: usize,
            len: usize,
        ) -> Result<(), OjasError> {
            if len == 0 {
                return Ok(());
            }
            self.ensure_device()?;
            let dst = (dst_ptr as usize + dst_offset) as *mut c_void;
            let src = (src_ptr as usize + src_offset) as *const c_void;
            // SAFETY: Both device pointers are valid within their allocations.
            let st = unsafe { (self.syms.hip_memcpy)(dst, src, len, HIP_MEMCPY_D2D) };
            hip_status_to_ojas("hipMemcpy(D2D)", st, len as u64)
        }

        fn zero_fill(&self, ptr: u64, offset: usize, len: usize) -> Result<(), OjasError> {
            if len == 0 {
                return Ok(());
            }
            self.ensure_device()?;
            let dst = (ptr as usize + offset) as *mut c_void;
            // SAFETY: `dst` is a valid device pointer within allocation bounds.
            let st = unsafe { (self.syms.hip_memset)(dst, 0, len) };
            hip_status_to_ojas("hipMemset", st, len as u64)
        }

        fn sync(&self) -> Result<(), OjasError> {
            self.ensure_device()?;
            let mut state = self.state.lock().map_err(|_| OjasError::Poisoned)?;
            // SAFETY: `stream` is valid.
            let st = unsafe { (self.syms.hip_stream_synchronize)(state.stream) };
            hip_status_to_ojas("hipStreamSynchronize", st, 0)?;

            let mut flag: c_int = 0;
            // SAFETY: Read back 4-byte device fault word.
            let st = unsafe {
                (self.syms.hip_memcpy)(
                    (&mut flag as *mut c_int).cast(),
                    state.fault_dev_ptr,
                    std::mem::size_of::<c_int>(),
                    HIP_MEMCPY_D2H,
                )
            };
            hip_status_to_ojas("hipMemcpy(fault)", st, 4)?;
            if flag != 0 {
                // SAFETY: Reset fault word after observing it.
                let _ = unsafe {
                    (self.syms.hip_memset)(state.fault_dev_ptr, 0, std::mem::size_of::<c_int>())
                };
                if flag == 2 {
                    return Err(OjasError::OutOfRange {
                        op: "hip_kernel",
                        detail: "device kernel observed out-of-range token id".to_string(),
                    });
                }
                return Err(OjasError::NonFinite { op: "hip_kernel" });
            }
            if let Some(err) = state.pending_fault.take() {
                return Err(err);
            }
            Ok(())
        }

        fn take_fault(&self) -> Result<(), OjasError> {
            self.sync()
        }

        fn sgemm(
            &self,
            trans_a: bool,
            trans_b: bool,
            m: usize,
            n: usize,
            k: usize,
            alpha: f32,
            a: (u64, usize),
            lda: usize,
            b: (u64, usize),
            ldb: usize,
            beta: f32,
            c: (u64, usize),
            ldc: usize,
        ) -> Result<(), OjasError> {
            self.ensure_device()?;
            let state = self.state.lock().map_err(|_| OjasError::Poisoned)?;
            let Some(sgemm) = self.syms.rocblas_sgemm else {
                return Err(OjasError::Unsupported {
                    op: "rocblas_sgemm",
                    detail: "librocblas.so is not available on this host".to_string(),
                });
            };
            // Row-major C[m, n] = op(A)[m, k] @ op(B)[k, n] is equivalent in
            // column-major rocBLAS to C^T[n, m] = op(B)^T[n, k] @ op(A)^T[k, m].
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
            let a_ptr = (a.0 as usize + a.1) as *const f32;
            let b_ptr = (b.0 as usize + b.1) as *const f32;
            let c_ptr = (c.0 as usize + c.1) as *mut f32;
            // SAFETY: Pointers and dimensions are validated by the caller.
            let st = unsafe {
                sgemm(
                    state.rocblas,
                    op_b,
                    op_a,
                    n as c_int,
                    m as c_int,
                    k as c_int,
                    &alpha,
                    b_ptr,
                    ldb as c_int,
                    a_ptr,
                    lda as c_int,
                    &beta,
                    c_ptr,
                    ldc as c_int,
                )
            };
            if st != 0 {
                return Err(OjasError::Backend {
                    id: BackendId::Hip,
                    detail: format!("rocblas_sgemm failed with status {st}"),
                });
            }
            Ok(())
        }

        fn dispatch(&self, op: HipOp) -> Result<f64, OjasError> {
            self.ensure_device()?;
            let state = self.state.lock().map_err(|_| OjasError::Poisoned)?;
            let fault = state.fault_dev_ptr;
            let stream = state.stream;
            let launch = |name: &'static str,
                          grid_x: u32,
                          block_x: u32,
                          args: &mut [*mut c_void]|
             -> Result<(), OjasError> {
                let func = *state
                    .functions
                    .get(name)
                    .ok_or_else(|| OjasError::Unsupported {
                        op: name,
                        detail: format!("HIP kernel {name} not loaded"),
                    })?;
                // SAFETY: Kernel argument pointers match the compiled HIP C++ signature.
                let st = unsafe {
                    (self.syms.hip_module_launch_kernel)(
                        func,
                        grid_x.max(1),
                        1,
                        1,
                        block_x.max(1),
                        1,
                        1,
                        0,
                        stream,
                        args.as_mut_ptr(),
                        std::ptr::null_mut(),
                    )
                };
                hip_status_to_ojas(name, st, 0)
            };

            let dev_ptr = |(base, off): (u64, usize)| (base as usize + off) as *mut c_void;

            match op {
                HipOp::SiluFwd { x, y, n } => {
                    let mut xp = dev_ptr(x);
                    let mut yp = dev_ptr(y);
                    let mut ni = n as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut xp as *mut *mut c_void).cast(),
                        (&mut yp as *mut *mut c_void).cast(),
                        (&mut ni as *mut c_int).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    launch("ojas_silu_fwd", (n as u32).div_ceil(256), 256, &mut args)?;
                }
                HipOp::SiluBwd { x, dy, dx, n } => {
                    let mut xp = dev_ptr(x);
                    let mut dyp = dev_ptr(dy);
                    let mut dxp = dev_ptr(dx);
                    let mut ni = n as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut xp as *mut *mut c_void).cast(),
                        (&mut dyp as *mut *mut c_void).cast(),
                        (&mut dxp as *mut *mut c_void).cast(),
                        (&mut ni as *mut c_int).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    launch("ojas_silu_bwd", (n as u32).div_ceil(256), 256, &mut args)?;
                }
                HipOp::SigmoidFwd { x, y, n } => {
                    let mut xp = dev_ptr(x);
                    let mut yp = dev_ptr(y);
                    let mut ni = n as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut xp as *mut *mut c_void).cast(),
                        (&mut yp as *mut *mut c_void).cast(),
                        (&mut ni as *mut c_int).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    launch("ojas_sigmoid_fwd", (n as u32).div_ceil(256), 256, &mut args)?;
                }
                HipOp::SigmoidBwd { x, dy, dx, n } => {
                    let mut xp = dev_ptr(x);
                    let mut dyp = dev_ptr(dy);
                    let mut dxp = dev_ptr(dx);
                    let mut ni = n as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut xp as *mut *mut c_void).cast(),
                        (&mut dyp as *mut *mut c_void).cast(),
                        (&mut dxp as *mut *mut c_void).cast(),
                        (&mut ni as *mut c_int).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    launch("ojas_sigmoid_bwd", (n as u32).div_ceil(256), 256, &mut args)?;
                }
                HipOp::MulFwd { a, b, y, n } => {
                    let mut ap = dev_ptr(a);
                    let mut bp = dev_ptr(b);
                    let mut yp = dev_ptr(y);
                    let mut ni = n as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut ap as *mut *mut c_void).cast(),
                        (&mut bp as *mut *mut c_void).cast(),
                        (&mut yp as *mut *mut c_void).cast(),
                        (&mut ni as *mut c_int).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    launch("ojas_mul_fwd", (n as u32).div_ceil(256), 256, &mut args)?;
                }
                HipOp::MulBwd {
                    a,
                    b,
                    dy,
                    da,
                    db,
                    n,
                } => {
                    let mut ap = dev_ptr(a);
                    let mut bp = dev_ptr(b);
                    let mut dyp = dev_ptr(dy);
                    let mut dap = dev_ptr(da);
                    let mut dbp = dev_ptr(db);
                    let mut ni = n as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut ap as *mut *mut c_void).cast(),
                        (&mut bp as *mut *mut c_void).cast(),
                        (&mut dyp as *mut *mut c_void).cast(),
                        (&mut dap as *mut *mut c_void).cast(),
                        (&mut dbp as *mut *mut c_void).cast(),
                        (&mut ni as *mut c_int).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    launch("ojas_mul_bwd", (n as u32).div_ceil(256), 256, &mut args)?;
                }
                HipOp::AddFwd { a, b, y, n } => {
                    let mut ap = dev_ptr(a);
                    let mut bp = dev_ptr(b);
                    let mut yp = dev_ptr(y);
                    let mut ni = n as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut ap as *mut *mut c_void).cast(),
                        (&mut bp as *mut *mut c_void).cast(),
                        (&mut yp as *mut *mut c_void).cast(),
                        (&mut ni as *mut c_int).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    launch("ojas_add_fwd", (n as u32).div_ceil(256), 256, &mut args)?;
                }
                HipOp::ScaleFwd { x, mut scale, y, n } => {
                    let mut xp = dev_ptr(x);
                    let mut yp = dev_ptr(y);
                    let mut ni = n as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut xp as *mut *mut c_void).cast(),
                        (&mut scale as *mut f32).cast(),
                        (&mut yp as *mut *mut c_void).cast(),
                        (&mut ni as *mut c_int).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    launch("ojas_scale_fwd", (n as u32).div_ceil(256), 256, &mut args)?;
                }
                HipOp::AccumulateGrad { acc, g, n } => {
                    let mut ap = dev_ptr(acc);
                    let mut gp = dev_ptr(g);
                    let mut ni = n as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut ap as *mut *mut c_void).cast(),
                        (&mut gp as *mut *mut c_void).cast(),
                        (&mut ni as *mut c_int).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    launch(
                        "ojas_accumulate_grad",
                        (n as u32).div_ceil(256),
                        256,
                        &mut args,
                    )?;
                }
                HipOp::ScaleGrad { g, mut scale, n } => {
                    let mut gp = dev_ptr(g);
                    let mut ni = n as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut gp as *mut *mut c_void).cast(),
                        (&mut scale as *mut f32).cast(),
                        (&mut ni as *mut c_int).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    launch("ojas_scale_grad", (n as u32).div_ceil(256), 256, &mut args)?;
                }
                HipOp::EmbeddingFwd {
                    table,
                    ids,
                    out,
                    num_ids,
                    dim,
                    vocab,
                } => {
                    let mut tp = dev_ptr(table);
                    let mut ip = dev_ptr(ids);
                    let mut op = dev_ptr(out);
                    let mut ni = num_ids as c_int;
                    let mut di = dim as c_int;
                    let mut vi = vocab as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut tp as *mut *mut c_void).cast(),
                        (&mut ip as *mut *mut c_void).cast(),
                        (&mut op as *mut *mut c_void).cast(),
                        (&mut ni as *mut c_int).cast(),
                        (&mut di as *mut c_int).cast(),
                        (&mut vi as *mut c_int).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    let total = (num_ids * dim) as u32;
                    launch("ojas_embedding_fwd", total.div_ceil(256), 256, &mut args)?;
                }
                HipOp::EmbeddingBwd {
                    ids,
                    dy,
                    dtable,
                    num_ids,
                    dim,
                    vocab,
                } => {
                    let mut ip = dev_ptr(ids);
                    let mut dyp = dev_ptr(dy);
                    let mut dtp = dev_ptr(dtable);
                    let mut ni = num_ids as c_int;
                    let mut di = dim as c_int;
                    let mut vi = vocab as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut ip as *mut *mut c_void).cast(),
                        (&mut dyp as *mut *mut c_void).cast(),
                        (&mut dtp as *mut *mut c_void).cast(),
                        (&mut ni as *mut c_int).cast(),
                        (&mut di as *mut c_int).cast(),
                        (&mut vi as *mut c_int).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    let total = (num_ids * dim) as u32;
                    launch("ojas_embedding_bwd", total.div_ceil(256), 256, &mut args)?;
                }
                HipOp::RmsNormFwd {
                    x,
                    w,
                    y,
                    rows,
                    dim,
                    mut eps,
                } => {
                    let mut xp = dev_ptr(x);
                    let mut wp = dev_ptr(w);
                    let mut yp = dev_ptr(y);
                    let mut ri = rows as c_int;
                    let mut di = dim as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut xp as *mut *mut c_void).cast(),
                        (&mut wp as *mut *mut c_void).cast(),
                        (&mut yp as *mut *mut c_void).cast(),
                        (&mut ri as *mut c_int).cast(),
                        (&mut di as *mut c_int).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    launch("ojas_rms_norm_fwd", rows as u32, 64, &mut args)?;
                }
                HipOp::RmsNormBwd {
                    x,
                    w,
                    dy,
                    dx,
                    dw,
                    rows,
                    dim,
                    mut eps,
                } => {
                    let mut xp = dev_ptr(x);
                    let mut wp = dev_ptr(w);
                    let mut dyp = dev_ptr(dy);
                    let mut dxp = dev_ptr(dx);
                    let mut dwp = dev_ptr(dw);
                    let mut ri = rows as c_int;
                    let mut di = dim as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut xp as *mut *mut c_void).cast(),
                        (&mut wp as *mut *mut c_void).cast(),
                        (&mut dyp as *mut *mut c_void).cast(),
                        (&mut dxp as *mut *mut c_void).cast(),
                        (&mut dwp as *mut *mut c_void).cast(),
                        (&mut ri as *mut c_int).cast(),
                        (&mut di as *mut c_int).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    launch("ojas_rms_norm_bwd", rows as u32, 64, &mut args)?;
                }
                HipOp::RopeHalfSplitFwd {
                    x,
                    cos,
                    sin,
                    y,
                    b,
                    t,
                    h,
                    d,
                } => {
                    let mut xp = dev_ptr(x);
                    let mut cp = dev_ptr(cos);
                    let mut sp = dev_ptr(sin);
                    let mut yp = dev_ptr(y);
                    let mut bi = b as c_int;
                    let mut ti = t as c_int;
                    let mut hi = h as c_int;
                    let mut di = d as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut xp as *mut *mut c_void).cast(),
                        (&mut cp as *mut *mut c_void).cast(),
                        (&mut sp as *mut *mut c_void).cast(),
                        (&mut yp as *mut *mut c_void).cast(),
                        (&mut bi as *mut c_int).cast(),
                        (&mut ti as *mut c_int).cast(),
                        (&mut hi as *mut c_int).cast(),
                        (&mut di as *mut c_int).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    let total = (b * t * h * (d / 2)) as u32;
                    launch(
                        "ojas_rope_half_split_fwd",
                        total.div_ceil(256),
                        256,
                        &mut args,
                    )?;
                }
                HipOp::RopeHalfSplitBwd {
                    dy,
                    cos,
                    sin,
                    dx,
                    b,
                    t,
                    h,
                    d,
                } => {
                    let mut dyp = dev_ptr(dy);
                    let mut cp = dev_ptr(cos);
                    let mut sp = dev_ptr(sin);
                    let mut dxp = dev_ptr(dx);
                    let mut bi = b as c_int;
                    let mut ti = t as c_int;
                    let mut hi = h as c_int;
                    let mut di = d as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut dyp as *mut *mut c_void).cast(),
                        (&mut cp as *mut *mut c_void).cast(),
                        (&mut sp as *mut *mut c_void).cast(),
                        (&mut dxp as *mut *mut c_void).cast(),
                        (&mut bi as *mut c_int).cast(),
                        (&mut ti as *mut c_int).cast(),
                        (&mut hi as *mut c_int).cast(),
                        (&mut di as *mut c_int).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    let total = (b * t * h * (d / 2)) as u32;
                    launch(
                        "ojas_rope_half_split_bwd",
                        total.div_ceil(256),
                        256,
                        &mut args,
                    )?;
                }
                HipOp::CausalSdpaFwd {
                    q,
                    k,
                    v,
                    out,
                    lse,
                    b,
                    h,
                    hkv,
                    t,
                    d,
                    window,
                    mut scale,
                } => {
                    let mut qp = dev_ptr(q);
                    let mut kp = dev_ptr(k);
                    let mut vp = dev_ptr(v);
                    let mut op = dev_ptr(out);
                    let mut lp = dev_ptr(lse);
                    let mut bi = b as c_int;
                    let mut hi = h as c_int;
                    let mut hkvi = hkv as c_int;
                    let mut ti = t as c_int;
                    let mut di = d as c_int;
                    let mut wi = window as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut qp as *mut *mut c_void).cast(),
                        (&mut kp as *mut *mut c_void).cast(),
                        (&mut vp as *mut *mut c_void).cast(),
                        (&mut op as *mut *mut c_void).cast(),
                        (&mut lp as *mut *mut c_void).cast(),
                        (&mut bi as *mut c_int).cast(),
                        (&mut hi as *mut c_int).cast(),
                        (&mut hkvi as *mut c_int).cast(),
                        (&mut ti as *mut c_int).cast(),
                        (&mut di as *mut c_int).cast(),
                        (&mut wi as *mut c_int).cast(),
                        (&mut scale as *mut f32).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    launch("ojas_causal_sdpa_fwd", (b * h * t) as u32, 64, &mut args)?;
                }
                HipOp::CausalSdpaBwd {
                    q,
                    k,
                    v,
                    out,
                    lse,
                    dout,
                    dq,
                    dk,
                    dv,
                    b,
                    h,
                    hkv,
                    t,
                    d,
                    window,
                    mut scale,
                } => {
                    let mut qp = dev_ptr(q);
                    let mut kp = dev_ptr(k);
                    let mut vp = dev_ptr(v);
                    let mut op = dev_ptr(out);
                    let mut lp = dev_ptr(lse);
                    let mut dop = dev_ptr(dout);
                    let mut dqp = dev_ptr(dq);
                    let mut dkp = dev_ptr(dk);
                    let mut dvp = dev_ptr(dv);
                    let mut bi = b as c_int;
                    let mut hi = h as c_int;
                    let mut hkvi = hkv as c_int;
                    let mut ti = t as c_int;
                    let mut di = d as c_int;
                    let mut wi = window as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut qp as *mut *mut c_void).cast(),
                        (&mut kp as *mut *mut c_void).cast(),
                        (&mut vp as *mut *mut c_void).cast(),
                        (&mut op as *mut *mut c_void).cast(),
                        (&mut lp as *mut *mut c_void).cast(),
                        (&mut dop as *mut *mut c_void).cast(),
                        (&mut dqp as *mut *mut c_void).cast(),
                        (&mut dkp as *mut *mut c_void).cast(),
                        (&mut dvp as *mut *mut c_void).cast(),
                        (&mut bi as *mut c_int).cast(),
                        (&mut hi as *mut c_int).cast(),
                        (&mut hkvi as *mut c_int).cast(),
                        (&mut ti as *mut c_int).cast(),
                        (&mut di as *mut c_int).cast(),
                        (&mut wi as *mut c_int).cast(),
                        (&mut scale as *mut f32).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    launch("ojas_causal_sdpa_bwd", (b * h * t) as u32, 64, &mut args)?;
                }
                HipOp::CachedAttnFwd {
                    q,
                    kc,
                    vc,
                    out,
                    b,
                    tq,
                    tcap,
                    h,
                    hkv,
                    d,
                    kv_len,
                    window,
                    mut scale,
                } => {
                    let mut qp = dev_ptr(q);
                    let mut kcp = dev_ptr(kc);
                    let mut vcp = dev_ptr(vc);
                    let mut op = dev_ptr(out);
                    let mut bi = b as c_int;
                    let mut tqi = tq as c_int;
                    let mut tcapi = tcap as c_int;
                    let mut hi = h as c_int;
                    let mut hkvi = hkv as c_int;
                    let mut di = d as c_int;
                    let mut kvli = kv_len as c_int;
                    let mut wi = window as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut qp as *mut *mut c_void).cast(),
                        (&mut kcp as *mut *mut c_void).cast(),
                        (&mut vcp as *mut *mut c_void).cast(),
                        (&mut op as *mut *mut c_void).cast(),
                        (&mut bi as *mut c_int).cast(),
                        (&mut tqi as *mut c_int).cast(),
                        (&mut tcapi as *mut c_int).cast(),
                        (&mut hi as *mut c_int).cast(),
                        (&mut hkvi as *mut c_int).cast(),
                        (&mut di as *mut c_int).cast(),
                        (&mut kvli as *mut c_int).cast(),
                        (&mut wi as *mut c_int).cast(),
                        (&mut scale as *mut f32).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    launch("ojas_cached_attn_fwd", (b * tq * h) as u32, 64, &mut args)?;
                }
                HipOp::KvCacheWrite {
                    cache,
                    src,
                    b,
                    tcap,
                    tsrc,
                    hkv,
                    d,
                    at,
                } => {
                    let mut cp = dev_ptr(cache);
                    let mut sp = dev_ptr(src);
                    let mut bi = b as c_int;
                    let mut tcapi = tcap as c_int;
                    let mut tsrci = tsrc as c_int;
                    let mut hkvi = hkv as c_int;
                    let mut di = d as c_int;
                    let mut ati = at as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut cp as *mut *mut c_void).cast(),
                        (&mut sp as *mut *mut c_void).cast(),
                        (&mut bi as *mut c_int).cast(),
                        (&mut tcapi as *mut c_int).cast(),
                        (&mut tsrci as *mut c_int).cast(),
                        (&mut hkvi as *mut c_int).cast(),
                        (&mut di as *mut c_int).cast(),
                        (&mut ati as *mut c_int).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    let total = (b * tsrc * hkv * d) as u32;
                    launch("ojas_kv_cache_write", total.div_ceil(256), 256, &mut args)?;
                }
                HipOp::PerHeadGateFwd {
                    x,
                    w,
                    b_vec,
                    attn,
                    out,
                    rows,
                    h,
                    d_in,
                    d_head,
                } => {
                    let mut xp = dev_ptr(x);
                    let mut wp = dev_ptr(w);
                    let mut bp = dev_ptr(b_vec);
                    let mut ap = dev_ptr(attn);
                    let mut op = dev_ptr(out);
                    let mut ri = rows as c_int;
                    let mut hi = h as c_int;
                    let mut din = d_in as c_int;
                    let mut dh = d_head as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut xp as *mut *mut c_void).cast(),
                        (&mut wp as *mut *mut c_void).cast(),
                        (&mut bp as *mut *mut c_void).cast(),
                        (&mut ap as *mut *mut c_void).cast(),
                        (&mut op as *mut *mut c_void).cast(),
                        (&mut ri as *mut c_int).cast(),
                        (&mut hi as *mut c_int).cast(),
                        (&mut din as *mut c_int).cast(),
                        (&mut dh as *mut c_int).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    let total = (rows * h * d_head) as u32;
                    launch(
                        "ojas_per_head_gate_fwd",
                        total.div_ceil(256),
                        256,
                        &mut args,
                    )?;
                }
                HipOp::PerHeadGateBwd {
                    x,
                    w,
                    b_vec,
                    attn,
                    dout,
                    dx,
                    dw,
                    db,
                    dattn,
                    rows,
                    h,
                    d_in,
                    d_head,
                } => {
                    let mut xp = dev_ptr(x);
                    let mut wp = dev_ptr(w);
                    let mut bp = dev_ptr(b_vec);
                    let mut ap = dev_ptr(attn);
                    let mut dop = dev_ptr(dout);
                    let mut dxp = dev_ptr(dx);
                    let mut dwp = dev_ptr(dw);
                    let mut dbp = dev_ptr(db);
                    let mut dap = dev_ptr(dattn);
                    let mut ri = rows as c_int;
                    let mut hi = h as c_int;
                    let mut din = d_in as c_int;
                    let mut dh = d_head as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut xp as *mut *mut c_void).cast(),
                        (&mut wp as *mut *mut c_void).cast(),
                        (&mut bp as *mut *mut c_void).cast(),
                        (&mut ap as *mut *mut c_void).cast(),
                        (&mut dop as *mut *mut c_void).cast(),
                        (&mut dxp as *mut *mut c_void).cast(),
                        (&mut dwp as *mut *mut c_void).cast(),
                        (&mut dbp as *mut *mut c_void).cast(),
                        (&mut dap as *mut *mut c_void).cast(),
                        (&mut ri as *mut c_int).cast(),
                        (&mut hi as *mut c_int).cast(),
                        (&mut din as *mut c_int).cast(),
                        (&mut dh as *mut c_int).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    launch("ojas_per_head_gate_bwd", (rows * h) as u32, 64, &mut args)?;
                }
                HipOp::VresBlendFwd { v, v0, lam, out, n } => {
                    let mut vp = dev_ptr(v);
                    let mut v0p = dev_ptr(v0);
                    let mut lp = dev_ptr(lam);
                    let mut op = dev_ptr(out);
                    let mut ni = n as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut vp as *mut *mut c_void).cast(),
                        (&mut v0p as *mut *mut c_void).cast(),
                        (&mut lp as *mut *mut c_void).cast(),
                        (&mut op as *mut *mut c_void).cast(),
                        (&mut ni as *mut c_int).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    launch(
                        "ojas_vres_blend_fwd",
                        (n as u32).div_ceil(256),
                        256,
                        &mut args,
                    )?;
                }
                HipOp::VresBlendBwd {
                    v,
                    v0,
                    lam,
                    dout,
                    dv,
                    dv0,
                    dlam,
                    n,
                } => {
                    let mut vp = dev_ptr(v);
                    let mut v0p = dev_ptr(v0);
                    let mut lp = dev_ptr(lam);
                    let mut dop = dev_ptr(dout);
                    let mut dvp = dev_ptr(dv);
                    let mut dv0p = dev_ptr(dv0);
                    let mut dlp = dev_ptr(dlam);
                    let mut ni = n as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut vp as *mut *mut c_void).cast(),
                        (&mut v0p as *mut *mut c_void).cast(),
                        (&mut lp as *mut *mut c_void).cast(),
                        (&mut dop as *mut *mut c_void).cast(),
                        (&mut dvp as *mut *mut c_void).cast(),
                        (&mut dv0p as *mut *mut c_void).cast(),
                        (&mut dlp as *mut *mut c_void).cast(),
                        (&mut ni as *mut c_int).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    launch(
                        "ojas_vres_blend_bwd",
                        (n as u32).div_ceil(256),
                        256,
                        &mut args,
                    )?;
                }
                HipOp::CeMeanFwd {
                    logits,
                    targets,
                    loss_out,
                    rows,
                    vocab,
                    ignore_index,
                } => {
                    let mut lp = dev_ptr(logits);
                    let mut tp = dev_ptr(targets);
                    let mut op = dev_ptr(loss_out);
                    let mut ri = rows as c_int;
                    let mut vi = vocab as c_int;
                    let mut ign: c_uint = ignore_index.unwrap_or(0);
                    let mut has_ign: c_int = i32::from(ignore_index.is_some());
                    let mut fp = fault;
                    let mut args = [
                        (&mut lp as *mut *mut c_void).cast(),
                        (&mut tp as *mut *mut c_void).cast(),
                        (&mut op as *mut *mut c_void).cast(),
                        (&mut ri as *mut c_int).cast(),
                        (&mut vi as *mut c_int).cast(),
                        (&mut ign as *mut c_uint).cast(),
                        (&mut has_ign as *mut c_int).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    launch("ojas_ce_mean_fwd", 1, 1, &mut args)?;
                }
                HipOp::CeMeanBwd {
                    logits,
                    targets,
                    dlogits,
                    rows,
                    vocab,
                    ignore_index,
                } => {
                    let mut lp = dev_ptr(logits);
                    let mut tp = dev_ptr(targets);
                    let mut dlp = dev_ptr(dlogits);
                    let mut ri = rows as c_int;
                    let mut vi = vocab as c_int;
                    let mut ign: c_uint = ignore_index.unwrap_or(0);
                    let mut has_ign: c_int = i32::from(ignore_index.is_some());
                    let mut fp = fault;
                    let mut args = [
                        (&mut lp as *mut *mut c_void).cast(),
                        (&mut tp as *mut *mut c_void).cast(),
                        (&mut dlp as *mut *mut c_void).cast(),
                        (&mut ri as *mut c_int).cast(),
                        (&mut vi as *mut c_int).cast(),
                        (&mut ign as *mut c_uint).cast(),
                        (&mut has_ign as *mut c_int).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    launch("ojas_ce_mean_bwd", rows as u32, 64, &mut args)?;
                }
                HipOp::SumSqNorm { x, n } => {
                    let mut acc_dev: *mut c_void = std::ptr::null_mut();
                    // SAFETY: Allocate temporary 8-byte f64 accumulator on device.
                    let st = unsafe { (self.syms.hip_malloc)(&mut acc_dev, 8) };
                    hip_status_to_ojas("hipMalloc(sum_sq)", st, 8)?;
                    let st = unsafe { (self.syms.hip_memset)(acc_dev, 0, 8) };
                    if st != 0 {
                        let _ = unsafe { (self.syms.hip_free)(acc_dev) };
                        hip_status_to_ojas("hipMemset(sum_sq)", st, 8)?;
                    }
                    let mut xp = dev_ptr(x);
                    let mut ni = n as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut xp as *mut *mut c_void).cast(),
                        (&mut acc_dev as *mut *mut c_void).cast(),
                        (&mut ni as *mut c_int).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    let res = launch("ojas_sum_sq_norm", (n as u32).div_ceil(256), 256, &mut args);
                    let mut host_val: f64 = 0.0;
                    if res.is_ok() {
                        let _ = unsafe { (self.syms.hip_stream_synchronize)(stream) };
                        let _ = unsafe {
                            (self.syms.hip_memcpy)(
                                (&mut host_val as *mut f64).cast(),
                                acc_dev,
                                8,
                                HIP_MEMCPY_D2H,
                            )
                        };
                    }
                    let _ = unsafe { (self.syms.hip_free)(acc_dev) };
                    res?;
                    return Ok(host_val);
                }
                HipOp::AdamwStep {
                    p,
                    g,
                    m,
                    v,
                    n,
                    mut lr,
                    mut wd,
                    mut b1,
                    mut b2,
                    mut eps,
                    mut bc1,
                    mut bc2,
                } => {
                    let mut pp = dev_ptr(p);
                    let mut gp = dev_ptr(g);
                    let mut mp = dev_ptr(m);
                    let mut vp = dev_ptr(v);
                    let mut ni = n as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut pp as *mut *mut c_void).cast(),
                        (&mut gp as *mut *mut c_void).cast(),
                        (&mut mp as *mut *mut c_void).cast(),
                        (&mut vp as *mut *mut c_void).cast(),
                        (&mut ni as *mut c_int).cast(),
                        (&mut lr as *mut f32).cast(),
                        (&mut wd as *mut f32).cast(),
                        (&mut b1 as *mut f32).cast(),
                        (&mut b2 as *mut f32).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut bc1 as *mut f32).cast(),
                        (&mut bc2 as *mut f32).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    launch("ojas_adamw_step", (n as u32).div_ceil(256), 256, &mut args)?;
                }
                HipOp::Permute {
                    x,
                    y,
                    n,
                    out_strides,
                    in_strides_perm,
                } => {
                    let rank = out_strides.len();
                    let os_i32: Vec<c_int> = out_strides.iter().map(|&s| s as c_int).collect();
                    let is_i32: Vec<c_int> = in_strides_perm.iter().map(|&s| s as c_int).collect();
                    let byte_len = rank * std::mem::size_of::<c_int>();
                    let mut os_dev: *mut c_void = std::ptr::null_mut();
                    let mut is_dev: *mut c_void = std::ptr::null_mut();
                    // SAFETY: Allocate small stride arrays on device for the launch.
                    unsafe {
                        hip_status_to_ojas(
                            "hipMalloc(strides)",
                            (self.syms.hip_malloc)(&mut os_dev, byte_len.max(4)),
                            byte_len as u64,
                        )?;
                        let st = (self.syms.hip_malloc)(&mut is_dev, byte_len.max(4));
                        if st != 0 {
                            let _ = (self.syms.hip_free)(os_dev);
                            hip_status_to_ojas("hipMalloc(strides)", st, byte_len as u64)?;
                        }
                        let _ = (self.syms.hip_memcpy)(
                            os_dev,
                            os_i32.as_ptr().cast(),
                            byte_len,
                            HIP_MEMCPY_H2D,
                        );
                        let _ = (self.syms.hip_memcpy)(
                            is_dev,
                            is_i32.as_ptr().cast(),
                            byte_len,
                            HIP_MEMCPY_H2D,
                        );
                    }
                    let mut xp = dev_ptr(x);
                    let mut yp = dev_ptr(y);
                    let mut ni = n as c_int;
                    let mut ri = rank as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut xp as *mut *mut c_void).cast(),
                        (&mut yp as *mut *mut c_void).cast(),
                        (&mut ni as *mut c_int).cast(),
                        (&mut ri as *mut c_int).cast(),
                        (&mut os_dev as *mut *mut c_void).cast(),
                        (&mut is_dev as *mut *mut c_void).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    let res = launch("ojas_permute", (n as u32).div_ceil(256), 256, &mut args);
                    // SAFETY: Synchronize before freeing temporary stride buffers.
                    unsafe {
                        let _ = (self.syms.hip_stream_synchronize)(stream);
                        let _ = (self.syms.hip_free)(os_dev);
                        let _ = (self.syms.hip_free)(is_dev);
                    }
                    res?;
                }
                HipOp::ArgmaxRows { x, out, rows, cols } => {
                    let mut xp = dev_ptr(x);
                    let mut op = dev_ptr(out);
                    let mut ri = rows as c_int;
                    let mut ci = cols as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut xp as *mut *mut c_void).cast(),
                        (&mut op as *mut *mut c_void).cast(),
                        (&mut ri as *mut c_int).cast(),
                        (&mut ci as *mut c_int).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    launch(
                        "ojas_argmax_rows",
                        (rows as u32).div_ceil(256),
                        256,
                        &mut args,
                    )?;
                }
                HipOp::TopkRows {
                    x,
                    out_vals,
                    out_ids,
                    rows,
                    cols,
                    k,
                } => {
                    let mut xp = dev_ptr(x);
                    let mut ovp = dev_ptr(out_vals);
                    let mut oip = dev_ptr(out_ids);
                    let mut ri = rows as c_int;
                    let mut ci = cols as c_int;
                    let mut ki = k as c_int;
                    let mut fp = fault;
                    let mut args = [
                        (&mut xp as *mut *mut c_void).cast(),
                        (&mut ovp as *mut *mut c_void).cast(),
                        (&mut oip as *mut *mut c_void).cast(),
                        (&mut ri as *mut c_int).cast(),
                        (&mut ci as *mut c_int).cast(),
                        (&mut ki as *mut c_int).cast(),
                        (&mut fp as *mut *mut c_void).cast(),
                    ];
                    launch(
                        "ojas_topk_rows",
                        (rows as u32).div_ceil(256),
                        256,
                        &mut args,
                    )?;
                }
            }
            Ok(0.0)
        }
    }
}

/// Test-only in-process mock HIP driver for CI verification without AMD hardware.
#[cfg(test)]
pub(crate) mod mock_driver {
    use super::*;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Mutex;

    #[derive(Debug)]
    struct MockState {
        next_ptr: u64,
        buffers: HashMap<u64, Vec<u8>>,
        pending_fault: Option<OjasError>,
        injected_sync_error: Option<OjasError>,
    }

    #[derive(Debug)]
    pub(crate) struct MockHipDriver {
        total_vram: u64,
        resident: AtomicU64,
        state: Mutex<MockState>,
    }

    impl MockHipDriver {
        pub(crate) fn new(total_vram: u64) -> Self {
            Self {
                total_vram,
                resident: AtomicU64::new(0),
                state: Mutex::new(MockState {
                    next_ptr: 0x1000,
                    buffers: HashMap::new(),
                    pending_fault: None,
                    injected_sync_error: None,
                }),
            }
        }

        pub(crate) fn inject_sync_error(&self, err: OjasError) {
            self.state.lock().unwrap().injected_sync_error = Some(err);
        }

        fn read_f32(state: &MockState, (ptr, off): (u64, usize), len: usize) -> Vec<f32> {
            let buf = &state.buffers[&ptr][off..off + len * 4];
            buf.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        }

        fn read_u32(state: &MockState, (ptr, off): (u64, usize), len: usize) -> Vec<u32> {
            let buf = &state.buffers[&ptr][off..off + len * 4];
            buf.as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect()
        }

        fn write_f32(state: &mut MockState, (ptr, off): (u64, usize), vals: &[f32]) {
            let buf = state.buffers.get_mut(&ptr).unwrap();
            for (i, &v) in vals.iter().enumerate() {
                if !v.is_finite() && state.pending_fault.is_none() {
                    state.pending_fault = Some(OjasError::NonFinite { op: "hip_kernel" });
                }
                let start = off + i * 4;
                buf[start..start + 4].copy_from_slice(&v.to_le_bytes());
            }
        }

        fn write_u32(state: &mut MockState, (ptr, off): (u64, usize), vals: &[u32]) {
            let buf = state.buffers.get_mut(&ptr).unwrap();
            for (i, &v) in vals.iter().enumerate() {
                let start = off + i * 4;
                buf[start..start + 4].copy_from_slice(&v.to_le_bytes());
            }
        }

        fn check_finite(state: &mut MockState, vals: &[f32], op: &'static str) {
            if vals.iter().any(|v| !v.is_finite()) && state.pending_fault.is_none() {
                state.pending_fault = Some(OjasError::NonFinite { op });
            }
        }
    }

    impl HipDriver for MockHipDriver {
        fn ordinal(&self) -> i32 {
            0
        }

        fn device_count(&self) -> i32 {
            1
        }

        fn mem_info(&self) -> (Option<u64>, Option<u64>) {
            let used = self.resident.load(Ordering::Relaxed);
            (
                Some(self.total_vram),
                Some(self.total_vram.saturating_sub(used)),
            )
        }

        fn resident_bytes(&self) -> u64 {
            self.resident.load(Ordering::Relaxed)
        }

        fn alloc(&self, bytes: usize) -> Result<u64, OjasError> {
            let mut st = self.state.lock().unwrap();
            let used = self.resident.load(Ordering::Relaxed);
            if used.saturating_add(bytes as u64) > self.total_vram {
                return Err(OjasError::CapacityExceeded {
                    requested: bytes as u64,
                    cap: self.total_vram,
                    live: used,
                });
            }
            let ptr = st.next_ptr;
            st.next_ptr += 0x1000;
            st.buffers.insert(ptr, vec![0u8; bytes]);
            self.resident.fetch_add(bytes as u64, Ordering::Relaxed);
            Ok(ptr)
        }

        fn free(&self, ptr: u64, bytes: usize) {
            let mut st = self.state.lock().unwrap();
            if st.buffers.remove(&ptr).is_some() {
                self.resident.fetch_sub(bytes as u64, Ordering::Relaxed);
            }
        }

        fn copy_h2d(&self, dst_ptr: u64, dst_offset: usize, src: &[u8]) -> Result<(), OjasError> {
            let mut st = self.state.lock().unwrap();
            let buf = st
                .buffers
                .get_mut(&dst_ptr)
                .ok_or_else(|| OjasError::DeviceLost {
                    backend: BackendId::Hip,
                    detail: "invalid device pointer".to_string(),
                })?;
            buf[dst_offset..dst_offset + src.len()].copy_from_slice(src);
            Ok(())
        }

        fn copy_d2h(
            &self,
            src_ptr: u64,
            src_offset: usize,
            dst: &mut [u8],
        ) -> Result<(), OjasError> {
            let st = self.state.lock().unwrap();
            let buf = st
                .buffers
                .get(&src_ptr)
                .ok_or_else(|| OjasError::DeviceLost {
                    backend: BackendId::Hip,
                    detail: "invalid device pointer".to_string(),
                })?;
            dst.copy_from_slice(&buf[src_offset..src_offset + dst.len()]);
            Ok(())
        }

        fn copy_d2d(
            &self,
            dst_ptr: u64,
            dst_offset: usize,
            src_ptr: u64,
            src_offset: usize,
            len: usize,
        ) -> Result<(), OjasError> {
            let mut st = self.state.lock().unwrap();
            let data = st.buffers[&src_ptr][src_offset..src_offset + len].to_vec();
            st.buffers.get_mut(&dst_ptr).unwrap()[dst_offset..dst_offset + len]
                .copy_from_slice(&data);
            Ok(())
        }

        fn zero_fill(&self, ptr: u64, offset: usize, len: usize) -> Result<(), OjasError> {
            let mut st = self.state.lock().unwrap();
            st.buffers.get_mut(&ptr).unwrap()[offset..offset + len].fill(0);
            Ok(())
        }

        fn sync(&self) -> Result<(), OjasError> {
            let mut st = self.state.lock().unwrap();
            if let Some(err) = st.injected_sync_error.take() {
                return Err(err);
            }
            if let Some(err) = st.pending_fault.take() {
                return Err(err);
            }
            Ok(())
        }

        fn take_fault(&self) -> Result<(), OjasError> {
            self.sync()
        }

        fn sgemm(
            &self,
            trans_a: bool,
            trans_b: bool,
            m: usize,
            n: usize,
            k: usize,
            alpha: f32,
            a: (u64, usize),
            lda: usize,
            b: (u64, usize),
            ldb: usize,
            beta: f32,
            c: (u64, usize),
            ldc: usize,
        ) -> Result<(), OjasError> {
            let mut st = self.state.lock().unwrap();
            let a_len = if trans_a { k * lda } else { m * lda };
            let b_len = if trans_b { n * ldb } else { k * ldb };
            let c_len = m * ldc;
            let av = Self::read_f32(&st, a, a_len);
            let bv = Self::read_f32(&st, b, b_len);
            let mut cv = Self::read_f32(&st, c, c_len);
            Self::check_finite(&mut st, &av, "sgemm");
            Self::check_finite(&mut st, &bv, "sgemm");
            for i in 0..m {
                for j in 0..n {
                    let mut sum = 0.0f32;
                    for p in 0..k {
                        let a_val = if trans_a {
                            av[p * lda + i]
                        } else {
                            av[i * lda + p]
                        };
                        let b_val = if trans_b {
                            bv[j * ldb + p]
                        } else {
                            bv[p * ldb + j]
                        };
                        sum += a_val * b_val;
                    }
                    let prev = if beta == 0.0 {
                        0.0
                    } else {
                        beta * cv[i * ldc + j]
                    };
                    cv[i * ldc + j] = alpha * sum + prev;
                }
            }
            Self::write_f32(&mut st, c, &cv);
            Ok(())
        }

        fn dispatch(&self, op: HipOp) -> Result<f64, OjasError> {
            let mut st = self.state.lock().unwrap();
            match op {
                HipOp::SiluFwd { x, y, n } => {
                    let xv = Self::read_f32(&st, x, n);
                    Self::check_finite(&mut st, &xv, "silu_forward");
                    let out: Vec<f32> = xv.iter().map(|&v| v / (1.0 + (-v).exp())).collect();
                    Self::write_f32(&mut st, y, &out);
                }
                HipOp::SiluBwd { x, dy, dx, n } => {
                    let xv = Self::read_f32(&st, x, n);
                    let dyv = Self::read_f32(&st, dy, n);
                    Self::check_finite(&mut st, &xv, "silu_backward");
                    Self::check_finite(&mut st, &dyv, "silu_backward");
                    let out: Vec<f32> = xv
                        .iter()
                        .zip(&dyv)
                        .map(|(&v, &g)| {
                            let s = 1.0 / (1.0 + (-v).exp());
                            g * s * (1.0 + v * (1.0 - s))
                        })
                        .collect();
                    Self::write_f32(&mut st, dx, &out);
                }
                HipOp::SigmoidFwd { x, y, n } => {
                    let xv = Self::read_f32(&st, x, n);
                    Self::check_finite(&mut st, &xv, "sigmoid_forward");
                    let out: Vec<f32> = xv.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
                    Self::write_f32(&mut st, y, &out);
                }
                HipOp::SigmoidBwd { x, dy, dx, n } => {
                    let xv = Self::read_f32(&st, x, n);
                    let dyv = Self::read_f32(&st, dy, n);
                    let out: Vec<f32> = xv
                        .iter()
                        .zip(&dyv)
                        .map(|(&v, &g)| {
                            let s = 1.0 / (1.0 + (-v).exp());
                            g * s * (1.0 - s)
                        })
                        .collect();
                    Self::write_f32(&mut st, dx, &out);
                }
                HipOp::MulFwd { a, b, y, n } => {
                    let av = Self::read_f32(&st, a, n);
                    let bv = Self::read_f32(&st, b, n);
                    Self::check_finite(&mut st, &av, "mul_forward");
                    Self::check_finite(&mut st, &bv, "mul_forward");
                    let out: Vec<f32> = av.iter().zip(&bv).map(|(&x, &y)| x * y).collect();
                    Self::write_f32(&mut st, y, &out);
                }
                HipOp::MulBwd {
                    a,
                    b,
                    dy,
                    da,
                    db,
                    n,
                } => {
                    let av = Self::read_f32(&st, a, n);
                    let bv = Self::read_f32(&st, b, n);
                    let dyv = Self::read_f32(&st, dy, n);
                    let dav: Vec<f32> = dyv.iter().zip(&bv).map(|(&g, &b)| g * b).collect();
                    let dbv: Vec<f32> = dyv.iter().zip(&av).map(|(&g, &a)| g * a).collect();
                    Self::write_f32(&mut st, da, &dav);
                    Self::write_f32(&mut st, db, &dbv);
                }
                HipOp::AddFwd { a, b, y, n } => {
                    let av = Self::read_f32(&st, a, n);
                    let bv = Self::read_f32(&st, b, n);
                    Self::check_finite(&mut st, &av, "residual_add_forward");
                    Self::check_finite(&mut st, &bv, "residual_add_forward");
                    let out: Vec<f32> = av.iter().zip(&bv).map(|(&x, &y)| x + y).collect();
                    Self::write_f32(&mut st, y, &out);
                }
                HipOp::ScaleFwd { x, scale, y, n } => {
                    let xv = Self::read_f32(&st, x, n);
                    let out: Vec<f32> = xv.iter().map(|&v| v * scale).collect();
                    Self::write_f32(&mut st, y, &out);
                }
                HipOp::AccumulateGrad { acc, g, n } => {
                    let mut av = Self::read_f32(&st, acc, n);
                    let gv = Self::read_f32(&st, g, n);
                    for (a, &b) in av.iter_mut().zip(&gv) {
                        *a += b;
                    }
                    Self::write_f32(&mut st, acc, &av);
                }
                HipOp::ScaleGrad { g, scale, n } => {
                    let mut gv = Self::read_f32(&st, g, n);
                    for v in &mut gv {
                        *v *= scale;
                    }
                    Self::write_f32(&mut st, g, &gv);
                }
                HipOp::EmbeddingFwd {
                    table,
                    ids,
                    out,
                    num_ids,
                    dim,
                    vocab,
                } => {
                    let tv = Self::read_f32(&st, table, vocab * dim);
                    let iv = Self::read_u32(&st, ids, num_ids);
                    let mut ov = vec![0.0f32; num_ids * dim];
                    for (r, &id) in iv.iter().enumerate() {
                        if (id as usize) >= vocab {
                            return Err(OjasError::OutOfRange {
                                op: "embedding_forward",
                                detail: format!("token id {id} >= vocab {vocab}"),
                            });
                        }
                        let src = (id as usize) * dim;
                        ov[r * dim..(r + 1) * dim].copy_from_slice(&tv[src..src + dim]);
                    }
                    Self::write_f32(&mut st, out, &ov);
                }
                HipOp::EmbeddingBwd {
                    ids,
                    dy,
                    dtable,
                    num_ids,
                    dim,
                    vocab,
                } => {
                    let iv = Self::read_u32(&st, ids, num_ids);
                    let dyv = Self::read_f32(&st, dy, num_ids * dim);
                    let mut dt = vec![0.0f32; vocab * dim];
                    for (r, &id) in iv.iter().enumerate() {
                        if (id as usize) >= vocab {
                            return Err(OjasError::OutOfRange {
                                op: "embedding_backward",
                                detail: format!("token id {id} >= vocab {vocab}"),
                            });
                        }
                        let dst = (id as usize) * dim;
                        for c in 0..dim {
                            dt[dst + c] += dyv[r * dim + c];
                        }
                    }
                    Self::write_f32(&mut st, dtable, &dt);
                }
                HipOp::RmsNormFwd {
                    x,
                    w,
                    y,
                    rows,
                    dim,
                    eps,
                } => {
                    let xv = Self::read_f32(&st, x, rows * dim);
                    let wv = Self::read_f32(&st, w, dim);
                    let mut ov = vec![0.0f32; rows * dim];
                    for r in 0..rows {
                        let row = &xv[r * dim..(r + 1) * dim];
                        let ss: f32 = row.iter().map(|&v| v * v).sum();
                        let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
                        for j in 0..dim {
                            ov[r * dim + j] = row[j] * inv * wv[j];
                        }
                    }
                    Self::write_f32(&mut st, y, &ov);
                }
                HipOp::RmsNormBwd {
                    x,
                    w,
                    dy,
                    dx,
                    dw,
                    rows,
                    dim,
                    eps,
                } => {
                    let xv = Self::read_f32(&st, x, rows * dim);
                    let wv = Self::read_f32(&st, w, dim);
                    let dyv = Self::read_f32(&st, dy, rows * dim);
                    let mut dxv = vec![0.0f32; rows * dim];
                    let mut dwv = vec![0.0f32; dim];
                    for r in 0..rows {
                        let xr = &xv[r * dim..(r + 1) * dim];
                        let dyr = &dyv[r * dim..(r + 1) * dim];
                        let ss: f32 = xr.iter().map(|&v| v * v).sum();
                        let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
                        let inv3 = inv * inv * inv / dim as f32;
                        let dot: f32 = (0..dim).map(|j| dyr[j] * wv[j] * xr[j]).sum();
                        for j in 0..dim {
                            dxv[r * dim + j] = dyr[j] * wv[j] * inv - xr[j] * dot * inv3;
                            dwv[j] += dyr[j] * xr[j] * inv;
                        }
                    }
                    Self::write_f32(&mut st, dx, &dxv);
                    Self::write_f32(&mut st, dw, &dwv);
                }
                HipOp::RopeHalfSplitFwd {
                    x,
                    cos,
                    sin,
                    y,
                    b,
                    t,
                    h,
                    d,
                } => {
                    let half = d / 2;
                    let xv = Self::read_f32(&st, x, b * t * h * d);
                    let cv = Self::read_f32(&st, cos, t * half);
                    let sv = Self::read_f32(&st, sin, t * half);
                    let mut yv = vec![0.0f32; b * t * h * d];
                    for bi in 0..b {
                        for ti in 0..t {
                            for hi in 0..h {
                                let base = ((bi * t + ti) * h + hi) * d;
                                for i in 0..half {
                                    let x0 = xv[base + i];
                                    let x1 = xv[base + half + i];
                                    let c = cv[ti * half + i];
                                    let s = sv[ti * half + i];
                                    yv[base + i] = x0 * c - x1 * s;
                                    yv[base + half + i] = x0 * s + x1 * c;
                                }
                            }
                        }
                    }
                    Self::write_f32(&mut st, y, &yv);
                }
                HipOp::RopeHalfSplitBwd {
                    dy,
                    cos,
                    sin,
                    dx,
                    b,
                    t,
                    h,
                    d,
                } => {
                    let half = d / 2;
                    let dyv = Self::read_f32(&st, dy, b * t * h * d);
                    let cv = Self::read_f32(&st, cos, t * half);
                    let sv = Self::read_f32(&st, sin, t * half);
                    let mut dxv = vec![0.0f32; b * t * h * d];
                    for bi in 0..b {
                        for ti in 0..t {
                            for hi in 0..h {
                                let base = ((bi * t + ti) * h + hi) * d;
                                for i in 0..half {
                                    let g0 = dyv[base + i];
                                    let g1 = dyv[base + half + i];
                                    let c = cv[ti * half + i];
                                    let s = sv[ti * half + i];
                                    dxv[base + i] = g0 * c + g1 * s;
                                    dxv[base + half + i] = -g0 * s + g1 * c;
                                }
                            }
                        }
                    }
                    Self::write_f32(&mut st, dx, &dxv);
                }
                HipOp::CausalSdpaFwd {
                    q,
                    k,
                    v,
                    out,
                    lse,
                    b,
                    h,
                    hkv,
                    t,
                    d,
                    window,
                    scale,
                } => {
                    let qv = Self::read_f32(&st, q, b * h * t * d);
                    let kv = Self::read_f32(&st, k, b * hkv * t * d);
                    let vv = Self::read_f32(&st, v, b * hkv * t * d);
                    let mut ov = vec![0.0f32; b * h * t * d];
                    let mut lsev = vec![0.0f32; b * h * t];
                    let group = h / hkv;
                    for bi in 0..b {
                        for hi in 0..h {
                            let kvh = hi / group;
                            for qi in 0..t {
                                let start = if window > 0 && qi + 1 > window {
                                    qi + 1 - window
                                } else {
                                    0
                                };
                                let q_base = ((bi * h + hi) * t + qi) * d;
                                let mut m = f32::NEG_INFINITY;
                                let mut scores = Vec::with_capacity(qi + 1 - start);
                                for kj in start..=qi {
                                    let k_base = ((bi * hkv + kvh) * t + kj) * d;
                                    let s: f32 = (0..d)
                                        .map(|di| qv[q_base + di] * kv[k_base + di])
                                        .sum::<f32>()
                                        * scale;
                                    if s > m {
                                        m = s;
                                    }
                                    scores.push(s);
                                }
                                let mut denom = 0.0f32;
                                let weights: Vec<f32> = scores
                                    .iter()
                                    .map(|&s| {
                                        let e = (s - m).exp();
                                        denom += e;
                                        e
                                    })
                                    .collect();
                                lsev[(bi * h + hi) * t + qi] = m + denom.ln();
                                for (idx, kj) in (start..=qi).enumerate() {
                                    let p = weights[idx] / denom;
                                    let v_base = ((bi * hkv + kvh) * t + kj) * d;
                                    for di in 0..d {
                                        ov[q_base + di] += p * vv[v_base + di];
                                    }
                                }
                            }
                        }
                    }
                    Self::write_f32(&mut st, out, &ov);
                    Self::write_f32(&mut st, lse, &lsev);
                }
                HipOp::CausalSdpaBwd {
                    q,
                    k,
                    v,
                    out,
                    lse,
                    dout,
                    dq,
                    dk,
                    dv,
                    b,
                    h,
                    hkv,
                    t,
                    d,
                    window,
                    scale,
                } => {
                    let qv = Self::read_f32(&st, q, b * h * t * d);
                    let kv = Self::read_f32(&st, k, b * hkv * t * d);
                    let vv = Self::read_f32(&st, v, b * hkv * t * d);
                    let ov = Self::read_f32(&st, out, b * h * t * d);
                    let lsev = Self::read_f32(&st, lse, b * h * t);
                    let dov = Self::read_f32(&st, dout, b * h * t * d);
                    let mut dqv = vec![0.0f32; b * h * t * d];
                    let mut dkv = vec![0.0f32; b * hkv * t * d];
                    let mut dvv = vec![0.0f32; b * hkv * t * d];
                    let group = h / hkv;
                    for bi in 0..b {
                        for hi in 0..h {
                            let kvh = hi / group;
                            for qi in 0..t {
                                let start = if window > 0 && qi + 1 > window {
                                    qi + 1 - window
                                } else {
                                    0
                                };
                                let q_base = ((bi * h + hi) * t + qi) * d;
                                let d_val: f32 =
                                    (0..d).map(|di| ov[q_base + di] * dov[q_base + di]).sum();
                                let l = lsev[(bi * h + hi) * t + qi];
                                for kj in start..=qi {
                                    let kv_base = ((bi * hkv + kvh) * t + kj) * d;
                                    let s: f32 = (0..d)
                                        .map(|di| qv[q_base + di] * kv[kv_base + di])
                                        .sum::<f32>()
                                        * scale;
                                    let p = (s - l).exp();
                                    let dp: f32 =
                                        (0..d).map(|di| dov[q_base + di] * vv[kv_base + di]).sum();
                                    let ds = p * (dp - d_val) * scale;
                                    for di in 0..d {
                                        dqv[q_base + di] += ds * kv[kv_base + di];
                                        dkv[kv_base + di] += ds * qv[q_base + di];
                                        dvv[kv_base + di] += p * dov[q_base + di];
                                    }
                                }
                            }
                        }
                    }
                    Self::write_f32(&mut st, dq, &dqv);
                    Self::write_f32(&mut st, dk, &dkv);
                    Self::write_f32(&mut st, dv, &dvv);
                }
                HipOp::CachedAttnFwd {
                    q,
                    kc,
                    vc,
                    out,
                    b,
                    tq,
                    tcap,
                    h,
                    hkv,
                    d,
                    kv_len,
                    window,
                    scale,
                } => {
                    let qv = Self::read_f32(&st, q, b * tq * h * d);
                    let kcv = Self::read_f32(&st, kc, b * tcap * hkv * d);
                    let vcv = Self::read_f32(&st, vc, b * tcap * hkv * d);
                    let mut ov = vec![0.0f32; b * tq * h * d];
                    let group = h / hkv;
                    for bi in 0..b {
                        for ti in 0..tq {
                            let max_k = kv_len - tq + ti;
                            let start = if window > 0 && max_k + 1 > window {
                                max_k + 1 - window
                            } else {
                                0
                            };
                            for hi in 0..h {
                                let kvh = hi / group;
                                let q_base = ((bi * tq + ti) * h + hi) * d;
                                let mut m = f32::NEG_INFINITY;
                                let mut scores = Vec::with_capacity(max_k + 1 - start);
                                for kj in start..=max_k {
                                    let slot = kj % tcap;
                                    let k_base = ((bi * tcap + slot) * hkv + kvh) * d;
                                    let s: f32 = (0..d)
                                        .map(|di| qv[q_base + di] * kcv[k_base + di])
                                        .sum::<f32>()
                                        * scale;
                                    if s > m {
                                        m = s;
                                    }
                                    scores.push(s);
                                }
                                let mut denom = 0.0f32;
                                let weights: Vec<f32> = scores
                                    .iter()
                                    .map(|&s| {
                                        let e = (s - m).exp();
                                        denom += e;
                                        e
                                    })
                                    .collect();
                                for (idx, kj) in (start..=max_k).enumerate() {
                                    let p = weights[idx] / denom;
                                    let slot = kj % tcap;
                                    let v_base = ((bi * tcap + slot) * hkv + kvh) * d;
                                    for di in 0..d {
                                        ov[q_base + di] += p * vcv[v_base + di];
                                    }
                                }
                            }
                        }
                    }
                    Self::write_f32(&mut st, out, &ov);
                }
                HipOp::KvCacheWrite {
                    cache,
                    src,
                    b,
                    tcap,
                    tsrc,
                    hkv,
                    d,
                    at,
                } => {
                    let mut cv = Self::read_f32(&st, cache, b * tcap * hkv * d);
                    let sv = Self::read_f32(&st, src, b * tsrc * hkv * d);
                    for bi in 0..b {
                        for ti in 0..tsrc {
                            let slot = (at + ti) % tcap;
                            for hi in 0..hkv {
                                let dst = ((bi * tcap + slot) * hkv + hi) * d;
                                let s = ((bi * tsrc + ti) * hkv + hi) * d;
                                cv[dst..dst + d].copy_from_slice(&sv[s..s + d]);
                            }
                        }
                    }
                    Self::write_f32(&mut st, cache, &cv);
                }
                HipOp::PerHeadGateFwd {
                    x,
                    w,
                    b_vec,
                    attn,
                    out,
                    rows,
                    h,
                    d_in,
                    d_head,
                } => {
                    let xv = Self::read_f32(&st, x, rows * d_in);
                    let wv = Self::read_f32(&st, w, h * d_in);
                    let bv = Self::read_f32(&st, b_vec, h);
                    let av = Self::read_f32(&st, attn, rows * h * d_head);
                    let mut ov = vec![0.0f32; rows * h * d_head];
                    for r in 0..rows {
                        for hi in 0..h {
                            let mut z = bv[hi];
                            for j in 0..d_in {
                                z += xv[r * d_in + j] * wv[hi * d_in + j];
                            }
                            let s = 1.0 / (1.0 + (-z).exp());
                            let base = (r * h + hi) * d_head;
                            for di in 0..d_head {
                                ov[base + di] = av[base + di] * s;
                            }
                        }
                    }
                    Self::write_f32(&mut st, out, &ov);
                }
                HipOp::PerHeadGateBwd {
                    x,
                    w,
                    b_vec,
                    attn,
                    dout,
                    dx,
                    dw,
                    db,
                    dattn,
                    rows,
                    h,
                    d_in,
                    d_head,
                } => {
                    let xv = Self::read_f32(&st, x, rows * d_in);
                    let wv = Self::read_f32(&st, w, h * d_in);
                    let bv = Self::read_f32(&st, b_vec, h);
                    let av = Self::read_f32(&st, attn, rows * h * d_head);
                    let dov = Self::read_f32(&st, dout, rows * h * d_head);
                    let mut dxv = vec![0.0f32; rows * d_in];
                    let mut dwv = vec![0.0f32; h * d_in];
                    let mut dbv = vec![0.0f32; h];
                    let mut dav = vec![0.0f32; rows * h * d_head];
                    for r in 0..rows {
                        for hi in 0..h {
                            let mut z = bv[hi];
                            for j in 0..d_in {
                                z += xv[r * d_in + j] * wv[hi * d_in + j];
                            }
                            let s = 1.0 / (1.0 + (-z).exp());
                            let base = (r * h + hi) * d_head;
                            let mut ds = 0.0f32;
                            for di in 0..d_head {
                                dav[base + di] = dov[base + di] * s;
                                ds += dov[base + di] * av[base + di];
                            }
                            let dz = ds * s * (1.0 - s);
                            dbv[hi] += dz;
                            for j in 0..d_in {
                                dxv[r * d_in + j] += dz * wv[hi * d_in + j];
                                dwv[hi * d_in + j] += dz * xv[r * d_in + j];
                            }
                        }
                    }
                    Self::write_f32(&mut st, dx, &dxv);
                    Self::write_f32(&mut st, dw, &dwv);
                    Self::write_f32(&mut st, db, &dbv);
                    Self::write_f32(&mut st, dattn, &dav);
                }
                HipOp::VresBlendFwd { v, v0, lam, out, n } => {
                    let vv = Self::read_f32(&st, v, n);
                    let v0v = Self::read_f32(&st, v0, n);
                    let lv = Self::read_f32(&st, lam, 1)[0];
                    let s = 1.0 / (1.0 + (-lv).exp());
                    let ov: Vec<f32> = vv
                        .iter()
                        .zip(&v0v)
                        .map(|(&a, &b)| (1.0 - s) * a + s * b)
                        .collect();
                    Self::write_f32(&mut st, out, &ov);
                }
                HipOp::VresBlendBwd {
                    v,
                    v0,
                    lam,
                    dout,
                    dv,
                    dv0,
                    dlam,
                    n,
                } => {
                    let vv = Self::read_f32(&st, v, n);
                    let v0v = Self::read_f32(&st, v0, n);
                    let lv = Self::read_f32(&st, lam, 1)[0];
                    let dov = Self::read_f32(&st, dout, n);
                    let s = 1.0 / (1.0 + (-lv).exp());
                    let dvv: Vec<f32> = dov.iter().map(|&g| g * (1.0 - s)).collect();
                    let dv0v: Vec<f32> = dov.iter().map(|&g| g * s).collect();
                    let dl: f64 = (0..n)
                        .map(|i| {
                            f64::from(dov[i])
                                * f64::from(v0v[i] - vv[i])
                                * f64::from(s)
                                * f64::from(1.0 - s)
                        })
                        .sum();
                    Self::write_f32(&mut st, dv, &dvv);
                    Self::write_f32(&mut st, dv0, &dv0v);
                    Self::write_f32(&mut st, dlam, &[dl as f32]);
                }
                HipOp::CeMeanFwd {
                    logits,
                    targets,
                    loss_out,
                    rows,
                    vocab,
                    ignore_index,
                } => {
                    let lv = Self::read_f32(&st, logits, rows * vocab);
                    let tv = Self::read_u32(&st, targets, rows);
                    let mut sum = 0.0f64;
                    let mut count = 0usize;
                    for (r, &t) in tv.iter().enumerate() {
                        if ignore_index == Some(t) {
                            continue;
                        }
                        if (t as usize) >= vocab {
                            return Err(OjasError::OutOfRange {
                                op: "cross_entropy_mean_forward",
                                detail: format!("target {t} >= vocab {vocab}"),
                            });
                        }
                        let row = &lv[r * vocab..(r + 1) * vocab];
                        Self::check_finite(&mut st, row, "cross_entropy_mean_forward");
                        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let denom: f64 = row.iter().map(|&v| f64::from(v - m).exp()).sum();
                        sum += f64::from(m) + denom.ln() - f64::from(row[t as usize]);
                        count += 1;
                    }
                    let mean = if count > 0 {
                        (sum / count as f64) as f32
                    } else {
                        0.0
                    };
                    Self::write_f32(&mut st, loss_out, &[mean]);
                }
                HipOp::CeMeanBwd {
                    logits,
                    targets,
                    dlogits,
                    rows,
                    vocab,
                    ignore_index,
                } => {
                    let lv = Self::read_f32(&st, logits, rows * vocab);
                    let tv = Self::read_u32(&st, targets, rows);
                    let valid = tv.iter().filter(|&&t| ignore_index != Some(t)).count();
                    let mut dl = vec![0.0f32; rows * vocab];
                    if valid > 0 {
                        let inv = 1.0 / valid as f64;
                        for (r, &t) in tv.iter().enumerate() {
                            if ignore_index == Some(t) {
                                continue;
                            }
                            if (t as usize) >= vocab {
                                return Err(OjasError::OutOfRange {
                                    op: "cross_entropy_mean_backward",
                                    detail: format!("target {t} >= vocab {vocab}"),
                                });
                            }
                            let row = &lv[r * vocab..(r + 1) * vocab];
                            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                            let denom: f64 = row.iter().map(|&v| f64::from(v - m).exp()).sum();
                            for j in 0..vocab {
                                let p = f64::from(row[j] - m).exp() / denom;
                                let g = if j == t as usize { p - 1.0 } else { p };
                                dl[r * vocab + j] = (g * inv) as f32;
                            }
                        }
                    }
                    Self::write_f32(&mut st, dlogits, &dl);
                }
                HipOp::SumSqNorm { x, n } => {
                    let xv = Self::read_f32(&st, x, n);
                    Self::check_finite(&mut st, &xv, "clip_grad_norm");
                    let sum: f64 = xv.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                    return Ok(sum);
                }
                HipOp::AdamwStep {
                    p,
                    g,
                    m,
                    v,
                    n,
                    lr,
                    wd,
                    b1,
                    b2,
                    eps,
                    bc1,
                    bc2,
                } => {
                    let mut pv = Self::read_f32(&st, p, n);
                    let gv = Self::read_f32(&st, g, n);
                    let mut mv = Self::read_f32(&st, m, n);
                    let mut vv = Self::read_f32(&st, v, n);
                    for i in 0..n {
                        let p_decayed = pv[i] * (1.0 - lr * wd);
                        let m_new = b1 * mv[i] + (1.0 - b1) * gv[i];
                        let v_new = b2 * vv[i] + (1.0 - b2) * gv[i] * gv[i];
                        let mhat = m_new / bc1;
                        let vhat = v_new / bc2;
                        let up = p_decayed - lr * mhat / (vhat.sqrt() + eps);
                        if !up.is_finite() {
                            return Err(OjasError::NonFinite { op: "adamw_step" });
                        }
                        pv[i] = up;
                        mv[i] = m_new;
                        vv[i] = v_new;
                    }
                    Self::write_f32(&mut st, p, &pv);
                    Self::write_f32(&mut st, m, &mv);
                    Self::write_f32(&mut st, v, &vv);
                }
                HipOp::Permute {
                    x,
                    y,
                    n,
                    out_strides,
                    in_strides_perm,
                } => {
                    let xv = Self::read_f32(&st, x, n);
                    let mut yv = vec![0.0f32; n];
                    for (idx, dst) in yv.iter_mut().enumerate() {
                        let mut rem = idx;
                        let mut src = 0usize;
                        for a in 0..out_strides.len() {
                            let coord = rem / out_strides[a];
                            rem %= out_strides[a];
                            src += coord * in_strides_perm[a];
                        }
                        *dst = xv[src];
                    }
                    Self::write_f32(&mut st, y, &yv);
                }
                HipOp::ArgmaxRows { x, out, rows, cols } => {
                    let xv = Self::read_f32(&st, x, rows * cols);
                    let mut ov = Vec::with_capacity(rows);
                    for row in xv.chunks_exact(cols) {
                        Self::check_finite(&mut st, row, "argmax_rows");
                        let mut best = 0usize;
                        for (c, &v) in row.iter().enumerate() {
                            if v > row[best] {
                                best = c;
                            }
                        }
                        ov.push(best as u32);
                    }
                    Self::write_u32(&mut st, out, &ov);
                }
                HipOp::TopkRows {
                    x,
                    out_vals,
                    out_ids,
                    rows,
                    cols,
                    k,
                } => {
                    let xv = Self::read_f32(&st, x, rows * cols);
                    let mut ov = Vec::with_capacity(rows * k);
                    let mut oi = Vec::with_capacity(rows * k);
                    let mut order: Vec<u32> = Vec::with_capacity(cols);
                    for row in xv.chunks_exact(cols) {
                        if row.iter().any(|v| v.is_nan() || *v == f32::INFINITY)
                            && st.pending_fault.is_none()
                        {
                            st.pending_fault = Some(OjasError::NonFinite { op: "topk_rows" });
                        }
                        order.clear();
                        order.extend(0..cols as u32);
                        let rank = |a: &u32, b: &u32| {
                            ojas_core::rank_logits(row, *a as usize, *b as usize)
                        };
                        if k < cols {
                            order.select_nth_unstable_by(k - 1, rank);
                        }
                        let leaders = &mut order[..k];
                        leaders.sort_unstable_by(rank);
                        ov.extend(leaders.iter().map(|&i| row[i as usize]));
                        oi.extend_from_slice(leaders);
                    }
                    Self::write_f32(&mut st, out_vals, &ov);
                    Self::write_u32(&mut st, out_ids, &oi);
                }
            }
            Ok(0.0)
        }
    }
}
