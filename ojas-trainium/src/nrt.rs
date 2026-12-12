//! Dynamic AWS Neuron Runtime (`libnrt.so`) loader and execution wrapper.
//!
//! Only compiled when the `trainium` feature is enabled. Dynamically loads
//! `libnrt.so` (or `NEURON_RT_LIBRARY_PATH` / `/opt/aws/neuron/lib/libnrt.so`)
//! via `libc::dlopen` and resolves the NRT C API symbols, failing closed with
//! [`DeviceError::NoDevice`] if the runtime or NeuronCore hardware is absent.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use ojas_core::{BackendId, OjasError};
use ojas_device::{Device, DeviceError};

use crate::error::{nrt_device_status, nrt_to_ojas};
use crate::memory::TrainiumMemory;
use crate::nki::NkiKernelSpec;

// --- AWS Neuron Runtime C API opaque types (nrt/nrt.h) ---

#[repr(C)]
pub(crate) struct NrtModel {
    _opaque: [u8; 0],
}

#[repr(C)]
pub(crate) struct NrtTensor {
    _opaque: [u8; 0],
}

#[repr(C)]
struct NrtTensorSet {
    _opaque: [u8; 0],
}

/// `nrt_tensor_placement_t::NRT_TENSOR_PLACEMENT_DEVICE = 0`.
const NRT_TENSOR_PLACEMENT_DEVICE: c_int = 0;

/// `nrt_framework_type_t::NRT_FRAMEWORK_TYPE_NO_FW = 0`.
const NRT_FRAMEWORK_TYPE_NO_FW: c_int = 0;

type FnNrtInit = unsafe extern "C" fn(c_int, *const c_char, *const c_char) -> c_int;
type FnNrtClose = unsafe extern "C" fn() -> c_int;
type FnNrtGetTotalNcCount = unsafe extern "C" fn(*mut c_uint) -> c_int;
type FnNrtTensorAllocate =
    unsafe extern "C" fn(c_int, c_int, usize, *const c_char, *mut *mut NrtTensor) -> c_int;
type FnNrtTensorFree = unsafe extern "C" fn(*mut *mut NrtTensor);
type FnNrtTensorWrite = unsafe extern "C" fn(*mut NrtTensor, *const c_void, usize, usize) -> c_int;
type FnNrtTensorRead = unsafe extern "C" fn(*const NrtTensor, *mut c_void, usize, usize) -> c_int;
type FnNrtAllocateTensorSet = unsafe extern "C" fn(*mut *mut NrtTensorSet) -> c_int;
type FnNrtFreeTensorSet = unsafe extern "C" fn(*mut *mut NrtTensorSet);
type FnNrtAddTensorToTensorSet =
    unsafe extern "C" fn(*mut NrtTensorSet, *const c_char, *mut NrtTensor) -> c_int;
type FnNrtLoad =
    unsafe extern "C" fn(*const c_void, usize, c_int, c_int, *mut *mut NrtModel) -> c_int;
type FnNrtUnload = unsafe extern "C" fn(*mut NrtModel) -> c_int;
type FnNrtExecute =
    unsafe extern "C" fn(*mut NrtModel, *const NrtTensorSet, *mut NrtTensorSet) -> c_int;

struct NrtApi {
    nrt_init: FnNrtInit,
    #[allow(dead_code)]
    nrt_close: FnNrtClose,
    nrt_get_total_nc_count: FnNrtGetTotalNcCount,
    nrt_tensor_allocate: FnNrtTensorAllocate,
    nrt_tensor_free: FnNrtTensorFree,
    nrt_tensor_write: FnNrtTensorWrite,
    nrt_tensor_read: FnNrtTensorRead,
    nrt_allocate_tensor_set: FnNrtAllocateTensorSet,
    nrt_free_tensor_set: FnNrtFreeTensorSet,
    nrt_add_tensor_to_tensor_set: FnNrtAddTensorToTensorSet,
    nrt_load: FnNrtLoad,
    nrt_unload: FnNrtUnload,
    nrt_execute: FnNrtExecute,
}

// SAFETY: Function pointers resolved from `libnrt.so` are immutable `'static` addresses.
unsafe impl Send for NrtApi {}
unsafe impl Sync for NrtApi {}

static NRT_API: OnceLock<Result<NrtApi, String>> = OnceLock::new();

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let c_name = CString::new(name).map_err(|_| format!("invalid symbol name {name}"))?;
    let sym = unsafe { libc::dlsym(handle, c_name.as_ptr()) };
    if sym.is_null() {
        return Err(format!("libnrt.so missing required symbol {name}"));
    }
    Ok(unsafe { std::mem::transmute_copy(&sym) })
}

fn load_nrt_api() -> Result<&'static NrtApi, DeviceError> {
    let loaded = NRT_API.get_or_init(|| {
        let mut candidates: Vec<String> = Vec::new();
        if let Ok(p) = std::env::var("NEURON_RT_LIBRARY_PATH") {
            if !p.is_empty() {
                candidates.push(p);
            }
        }
        candidates.push("libnrt.so".to_string());
        candidates.push("libnrt.so.1".to_string());
        candidates.push("/opt/aws/neuron/lib/libnrt.so".to_string());
        candidates.push("/opt/aws/neuron/lib/libnrt.so.1".to_string());

        let mut last_err = String::from("libnrt.so not found");
        for path in candidates {
            let Ok(c_path) = CString::new(path.as_str()) else {
                continue;
            };
            // SAFETY: `c_path` is a NUL-terminated path string.
            let handle =
                unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if handle.is_null() {
                // SAFETY: `dlerror` returns a thread-local NUL-terminated string or null.
                let err_ptr = unsafe { libc::dlerror() };
                if !err_ptr.is_null() {
                    last_err = unsafe { CStr::from_ptr(err_ptr) }
                        .to_string_lossy()
                        .into_owned();
                }
                continue;
            }
            // SAFETY: All function pointer types match AWS Neuron Runtime `nrt/nrt.h`.
            let res = unsafe {
                Ok(NrtApi {
                    nrt_init: load_sym(handle, "nrt_init")?,
                    nrt_close: load_sym(handle, "nrt_close")?,
                    nrt_get_total_nc_count: load_sym(handle, "nrt_get_total_nc_count")?,
                    nrt_tensor_allocate: load_sym(handle, "nrt_tensor_allocate")?,
                    nrt_tensor_free: load_sym(handle, "nrt_tensor_free")?,
                    nrt_tensor_write: load_sym(handle, "nrt_tensor_write")?,
                    nrt_tensor_read: load_sym(handle, "nrt_tensor_read")?,
                    nrt_allocate_tensor_set: load_sym(handle, "nrt_allocate_tensor_set")?,
                    nrt_free_tensor_set: load_sym(handle, "nrt_free_tensor_set")?,
                    nrt_add_tensor_to_tensor_set: load_sym(handle, "nrt_add_tensor_to_tensor_set")?,
                    nrt_load: load_sym(handle, "nrt_load")?,
                    nrt_unload: load_sym(handle, "nrt_unload")?,
                    nrt_execute: load_sym(handle, "nrt_execute")?,
                })
            };
            match res {
                Ok(api) => return Ok(api),
                Err(e) => {
                    last_err = e;
                    continue;
                }
            }
        }
        Err(last_err)
    });

    match loaded {
        Ok(api) => Ok(api),
        Err(detail) => Err(DeviceError::NoDevice {
            kind: Device::Trainium,
            detail: format!("AWS Neuron Runtime (libnrt.so) unavailable: {detail}"),
        }),
    }
}

/// Owned handle to an `nrt_tensor_t*`, freed via `nrt_tensor_free` on drop.
#[derive(Debug)]
pub(crate) struct NrtTensorHandle {
    pub(crate) ptr: *mut NrtTensor,
    api: *const NrtApi,
}

impl Drop for NrtTensorHandle {
    fn drop(&mut self) {
        if self.ptr.is_null() || self.api.is_null() {
            return;
        }
        // SAFETY: `api` is `'static` and `ptr` is exclusively owned by this handle.
        unsafe {
            let api = &*self.api;
            (api.nrt_tensor_free)(&mut self.ptr);
        }
        self.ptr = std::ptr::null_mut();
    }
}

struct LoadedNeff {
    model: *mut NrtModel,
}

// SAFETY: `nrt_model_t*` is only accessed while holding `TrainiumRuntime::state`.
unsafe impl Send for LoadedNeff {}

struct RuntimeState {
    models: HashMap<String, LoadedNeff>,
}

/// Shared AWS Trainium runtime owning the NeuronCore ordinal and loaded NEFF cache.
pub(crate) struct TrainiumRuntime {
    pub(crate) ordinal: i32,
    pub(crate) nc_count: i32,
    api: &'static NrtApi,
    state: Mutex<RuntimeState>,
}

impl std::fmt::Debug for TrainiumRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrainiumRuntime")
            .field("ordinal", &self.ordinal)
            .field("nc_count", &self.nc_count)
            .finish()
    }
}

// SAFETY: All mutable NRT model/execution state is serialized behind `self.state`.
unsafe impl Send for TrainiumRuntime {}
unsafe impl Sync for TrainiumRuntime {}

impl Drop for TrainiumRuntime {
    fn drop(&mut self) {
        if let Ok(mut st) = self.state.lock() {
            for (_, loaded) in st.models.drain() {
                if !loaded.model.is_null() {
                    // SAFETY: `loaded.model` was returned by `nrt_load`.
                    unsafe {
                        let _ = (self.api.nrt_unload)(loaded.model);
                    }
                }
            }
        }
    }
}

impl TrainiumRuntime {
    pub(crate) fn open(ordinal: i32) -> Result<Arc<Self>, DeviceError> {
        let api = load_nrt_api()?;
        let empty = CString::new("").expect("empty cstr");
        // SAFETY: `nrt_init` takes framework type and two NUL-terminated version strings.
        let init_status =
            unsafe { (api.nrt_init)(NRT_FRAMEWORK_TYPE_NO_FW, empty.as_ptr(), empty.as_ptr()) };
        nrt_device_status("nrt_init", init_status)?;

        let mut total_nc: c_uint = 0;
        // SAFETY: `total_nc` is a live aligned `c_uint` written once.
        let count_status = unsafe { (api.nrt_get_total_nc_count)(&mut total_nc) };
        nrt_device_status("nrt_get_total_nc_count", count_status)?;
        let count = i32::try_from(total_nc).unwrap_or(0);
        if count <= 0 {
            return Err(DeviceError::NoDevice {
                kind: Device::Trainium,
                detail: format!("nrt_get_total_nc_count returned {count} NeuronCores"),
            });
        }
        crate::check_ordinal(ordinal, count)?;

        Ok(Arc::new(Self {
            ordinal,
            nc_count: count,
            api,
            state: Mutex::new(RuntimeState {
                models: HashMap::new(),
            }),
        }))
    }

    pub(crate) fn query_memory_stats(&self, resident_bytes: u64) -> TrainiumMemory {
        // NeuronCore HBM size is 16 GiB on Trn1 / 24 GiB on Trn2; if not
        // overridden via `OJAS_TRAINIUM_HBM_BYTES`, report 0 -> MemoryReport::Unknown.
        let total_bytes = std::env::var("OJAS_TRAINIUM_HBM_BYTES")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0);
        TrainiumMemory {
            total_bytes,
            resident_bytes,
            pool_cache_bytes: 0,
        }
    }

    pub(crate) fn alloc_tensor(
        &self,
        name: &str,
        nbytes: usize,
        cap: u64,
        live: u64,
    ) -> Result<NrtTensorHandle, OjasError> {
        let c_name = CString::new(name).unwrap_or_else(|_| CString::new("tensor").expect("cstr"));
        let mut ptr: *mut NrtTensor = std::ptr::null_mut();
        // SAFETY: `c_name` is NUL-terminated and `ptr` is a valid out-pointer.
        let status = unsafe {
            (self.api.nrt_tensor_allocate)(
                NRT_TENSOR_PLACEMENT_DEVICE,
                self.ordinal,
                nbytes,
                c_name.as_ptr(),
                &mut ptr,
            )
        };
        nrt_to_ojas("nrt_tensor_allocate", status, cap, live, nbytes as u64)?;
        if ptr.is_null() {
            return Err(OjasError::Backend {
                id: BackendId::Trainium,
                detail: "nrt_tensor_allocate returned success and a null tensor".to_string(),
            });
        }
        Ok(NrtTensorHandle {
            ptr,
            api: self.api as *const NrtApi,
        })
    }

    pub(crate) fn write_tensor(
        &self,
        handle: &NrtTensorHandle,
        bytes: &[u8],
        cap: u64,
        live: u64,
    ) -> Result<(), OjasError> {
        if bytes.is_empty() {
            return Ok(());
        }
        // SAFETY: `handle.ptr` is a live NRT tensor and `bytes` has length `bytes.len()`.
        let status = unsafe {
            (self.api.nrt_tensor_write)(handle.ptr, bytes.as_ptr().cast::<c_void>(), 0, bytes.len())
        };
        nrt_to_ojas("nrt_tensor_write", status, cap, live, bytes.len() as u64)
    }

    pub(crate) fn read_tensor(
        &self,
        handle: &NrtTensorHandle,
        offset: usize,
        len: usize,
    ) -> Result<Vec<u8>, OjasError> {
        let mut dst = vec![0u8; len];
        // SAFETY: `handle.ptr` is a live NRT tensor and `dst` has length `len`.
        let status = unsafe {
            (self.api.nrt_tensor_read)(handle.ptr, dst.as_mut_ptr().cast::<c_void>(), offset, len)
        };
        nrt_to_ojas("nrt_tensor_read", status, 0, 0, 0)?;
        Ok(dst)
    }

    fn resolve_neff_bytes(op: &'static str, spec: &NkiKernelSpec) -> Result<Vec<u8>, OjasError> {
        let dir = std::env::var("OJAS_NEFF_DIR")
            .or_else(|_| std::env::var("NEURON_RT_NEFF_CACHE"))
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("/var/cache/ojas-neff"));
        let path = dir.join(format!("{}.neff", spec.cache_key));
        std::fs::read(&path).map_err(|e| OjasError::Backend {
            id: BackendId::Trainium,
            detail: format!(
                "{op}: failed to load compiled NKI NEFF `{}` ({}): {e}",
                spec.kernel_name,
                path.display()
            ),
        })
    }

    /// Load (with caching) and execute an NKI NEFF kernel on the NeuronCore.
    pub(crate) fn execute_nki(
        &self,
        op: &'static str,
        spec: &NkiKernelSpec,
        inputs: &[*mut NrtTensor],
        outputs: &[*mut NrtTensor],
        cap: u64,
        live: u64,
    ) -> Result<(), OjasError> {
        let mut st = self.state.lock().map_err(|_| OjasError::DeviceLost {
            backend: BackendId::Trainium,
            detail: format!("{op}: TrainiumRuntime mutex poisoned"),
        })?;

        let model = if let Some(cached) = st.models.get(&spec.cache_key) {
            cached.model
        } else {
            let neff = Self::resolve_neff_bytes(op, spec)?;
            let mut model_ptr: *mut NrtModel = std::ptr::null_mut();
            // SAFETY: `neff` bytes are valid for the duration of `nrt_load`.
            let status = unsafe {
                (self.api.nrt_load)(
                    neff.as_ptr().cast::<c_void>(),
                    neff.len(),
                    self.ordinal,
                    1,
                    &mut model_ptr,
                )
            };
            nrt_to_ojas(op, status, cap, live, 0)?;
            if model_ptr.is_null() {
                return Err(OjasError::Backend {
                    id: BackendId::Trainium,
                    detail: format!("{op}: nrt_load returned null model handle"),
                });
            }
            st.models
                .insert(spec.cache_key.clone(), LoadedNeff { model: model_ptr });
            model_ptr
        };

        let mut in_set: *mut NrtTensorSet = std::ptr::null_mut();
        let mut out_set: *mut NrtTensorSet = std::ptr::null_mut();
        let s1 = unsafe { (self.api.nrt_allocate_tensor_set)(&mut in_set) };
        nrt_to_ojas(op, s1, cap, live, 0)?;
        let s2 = unsafe { (self.api.nrt_allocate_tensor_set)(&mut out_set) };
        if let Err(e) = nrt_to_ojas(op, s2, cap, live, 0) {
            unsafe { (self.api.nrt_free_tensor_set)(&mut in_set) };
            return Err(e);
        }

        let exec_res = (|| {
            for (name, &ptr) in spec.input_names.iter().zip(inputs.iter()) {
                let c_name =
                    CString::new(name.as_str()).unwrap_or_else(|_| CString::new("in").expect("c"));
                let st_add = unsafe {
                    (self.api.nrt_add_tensor_to_tensor_set)(in_set, c_name.as_ptr(), ptr)
                };
                nrt_to_ojas(op, st_add, cap, live, 0)?;
            }
            for (name, &ptr) in spec.output_names.iter().zip(outputs.iter()) {
                let c_name =
                    CString::new(name.as_str()).unwrap_or_else(|_| CString::new("out").expect("c"));
                let st_add = unsafe {
                    (self.api.nrt_add_tensor_to_tensor_set)(out_set, c_name.as_ptr(), ptr)
                };
                nrt_to_ojas(op, st_add, cap, live, 0)?;
            }
            let st_exec = unsafe { (self.api.nrt_execute)(model, in_set, out_set) };
            nrt_to_ojas(op, st_exec, cap, live, 0)
        })();

        unsafe {
            (self.api.nrt_free_tensor_set)(&mut in_set);
            (self.api.nrt_free_tensor_set)(&mut out_set);
        }
        exec_res
    }
}
