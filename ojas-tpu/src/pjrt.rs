//! Dynamic OpenXLA PJRT (`libtpu.so`) runtime loader and execution wrapper.
//!
//! Only compiled when the `tpu` feature is enabled. Loads `libtpu.so` (or the
//! library path in `TPU_LIBRARY_PATH` / `PJRT_PLUGIN_PATH`) via `libc::dlopen`
//! and resolves `GetPjrtApi`, failing closed with [`DeviceError::NoDevice`] if
//! the library or TPU hardware is absent.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::{Arc, Mutex, OnceLock};

use ojas_core::{BackendId, DType, OjasError};
use ojas_device::{Device, DeviceError};

use crate::error::{pjrt_device_status, pjrt_to_ojas, PJRT_ERROR_OK};
use crate::hlo::HloProgram;
use crate::memory::TpuMemory;

// --- OpenXLA PJRT C API ABI definitions (pjrt_c_api.h) ---

#[repr(C)]
pub(crate) struct PjrtClient {
    _opaque: [u8; 0],
}

#[repr(C)]
pub(crate) struct PjrtDevice {
    _opaque: [u8; 0],
}

#[repr(C)]
pub(crate) struct PjrtBuffer {
    _opaque: [u8; 0],
}

#[repr(C)]
pub(crate) struct PjrtLoadedExecutable {
    _opaque: [u8; 0],
}

#[repr(C)]
pub(crate) struct PjrtEvent {
    _opaque: [u8; 0],
}

#[repr(C)]
pub(crate) struct PjrtError {
    _opaque: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PjrtApiVersion {
    struct_size: usize,
    extension_start: *mut c_void,
    major_version: c_int,
    minor_version: c_int,
}

#[repr(C)]
struct PjrtErrorDestroyArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    error: *mut PjrtError,
}

#[repr(C)]
struct PjrtErrorMessageArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    error: *const PjrtError,
    message: *const c_char,
    message_size: usize,
}

#[repr(C)]
struct PjrtErrorGetCodeArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    error: *const PjrtError,
    code: c_int,
}

#[repr(C)]
struct PjrtClientCreateArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    create_options: *const c_void,
    num_options: usize,
    kv_get_callback: *const c_void,
    kv_get_user_arg: *mut c_void,
    kv_put_callback: *const c_void,
    kv_put_user_arg: *mut c_void,
    client: *mut PjrtClient,
}

#[repr(C)]
struct PjrtClientDestroyArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    client: *mut PjrtClient,
}

#[repr(C)]
struct PjrtClientAddressableDevicesArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    client: *mut PjrtClient,
    addressable_devices: *const *mut PjrtDevice,
    num_addressable_devices: usize,
}

#[repr(C)]
struct PjrtClientBufferFromHostBufferArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    client: *mut PjrtClient,
    data: *const c_void,
    type_: c_int,
    dims: *const i64,
    num_dims: usize,
    byte_strides: *const i64,
    num_byte_strides: usize,
    host_buffer_semantics: c_int,
    device: *mut PjrtDevice,
    done_with_host_buffer: *mut PjrtEvent,
    buffer: *mut PjrtBuffer,
}

#[repr(C)]
struct PjrtProgram {
    struct_size: usize,
    extension_start: *mut c_void,
    code: *const c_char,
    code_size: usize,
    format: *const c_char,
    format_size: usize,
}

#[repr(C)]
struct PjrtClientCompileArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    client: *mut PjrtClient,
    program: *const PjrtProgram,
    compile_options: *const c_char,
    compile_options_size: usize,
    executable: *mut PjrtLoadedExecutable,
}

#[repr(C)]
struct PjrtBufferDestroyArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    buffer: *mut PjrtBuffer,
}

#[repr(C)]
struct PjrtBufferToHostBufferArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    src: *mut PjrtBuffer,
    host_layout: *mut c_void,
    dst: *mut c_void,
    dst_size: usize,
    event: *mut PjrtEvent,
}

#[repr(C)]
struct PjrtEventAwaitArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    event: *mut PjrtEvent,
}

#[repr(C)]
struct PjrtEventDestroyArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    event: *mut PjrtEvent,
}

#[repr(C)]
struct PjrtLoadedExecutableDestroyArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    executable: *mut PjrtLoadedExecutable,
}

#[repr(C)]
struct PjrtExecuteOptions {
    struct_size: usize,
    extension_start: *mut c_void,
    send_callbacks: *mut c_void,
    recv_callbacks: *mut c_void,
    num_send_ops: usize,
    num_recv_ops: usize,
    launch_id: c_int,
    non_donatable_input_indices: *const i64,
    num_non_donatable_input_indices: usize,
}

#[repr(C)]
struct PjrtLoadedExecutableExecuteArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    executable: *mut PjrtLoadedExecutable,
    options: *const PjrtExecuteOptions,
    argument_lists: *const *const *mut PjrtBuffer,
    num_devices: usize,
    num_args: usize,
    output_lists: *const *mut *mut PjrtBuffer,
    device_complete_events: *mut *mut PjrtEvent,
    execute_device: *mut PjrtDevice,
}

#[repr(C)]
struct PjrtDeviceMemoryStatsArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    device: *mut PjrtDevice,
    bytes_in_use: i64,
    peak_bytes_in_use: i64,
    peak_bytes_in_use_is_set: bool,
    num_allocs: i64,
    num_allocs_is_set: bool,
    largest_alloc_size: i64,
    largest_alloc_size_is_set: bool,
    bytes_limit: i64,
    bytes_limit_is_set: bool,
    bytes_reserved: i64,
    bytes_reserved_is_set: bool,
    peak_bytes_reserved: i64,
    peak_bytes_reserved_is_set: bool,
    bytes_reservable_limit: i64,
    bytes_reservable_limit_is_set: bool,
}

type FnErrorDestroy = unsafe extern "C" fn(*mut PjrtErrorDestroyArgs);
type FnErrorMessage = unsafe extern "C" fn(*mut PjrtErrorMessageArgs);
type FnErrorGetCode = unsafe extern "C" fn(*mut PjrtErrorGetCodeArgs) -> *mut PjrtError;
type FnClientCreate = unsafe extern "C" fn(*mut PjrtClientCreateArgs) -> *mut PjrtError;
type FnClientDestroy = unsafe extern "C" fn(*mut PjrtClientDestroyArgs) -> *mut PjrtError;
type FnClientAddressableDevices =
    unsafe extern "C" fn(*mut PjrtClientAddressableDevicesArgs) -> *mut PjrtError;
type FnClientBufferFromHost =
    unsafe extern "C" fn(*mut PjrtClientBufferFromHostBufferArgs) -> *mut PjrtError;
type FnClientCompile = unsafe extern "C" fn(*mut PjrtClientCompileArgs) -> *mut PjrtError;
type FnBufferDestroy = unsafe extern "C" fn(*mut PjrtBufferDestroyArgs) -> *mut PjrtError;
type FnBufferToHost = unsafe extern "C" fn(*mut PjrtBufferToHostBufferArgs) -> *mut PjrtError;
type FnEventAwait = unsafe extern "C" fn(*mut PjrtEventAwaitArgs) -> *mut PjrtError;
type FnEventDestroy = unsafe extern "C" fn(*mut PjrtEventDestroyArgs) -> *mut PjrtError;
type FnExecDestroy = unsafe extern "C" fn(*mut PjrtLoadedExecutableDestroyArgs) -> *mut PjrtError;
type FnExecExecute = unsafe extern "C" fn(*mut PjrtLoadedExecutableExecuteArgs) -> *mut PjrtError;
type FnDeviceMemoryStats = unsafe extern "C" fn(*mut PjrtDeviceMemoryStatsArgs) -> *mut PjrtError;

/// Prefix of OpenXLA `PJRT_Api` (field order matches `pjrt_c_api.h` v0.x).
#[repr(C)]
struct PjrtApiHeader {
    struct_size: usize,
    extension_start: *mut c_void,
    pjrt_api_version: PjrtApiVersion,
    error_destroy: Option<FnErrorDestroy>,
    error_message: Option<FnErrorMessage>,
    error_get_code: Option<FnErrorGetCode>,
    plugin_initialize: Option<unsafe extern "C" fn(*mut c_void) -> *mut PjrtError>,
    plugin_attributes: Option<unsafe extern "C" fn(*mut c_void) -> *mut PjrtError>,
    event_destroy: Option<FnEventDestroy>,
    event_is_ready: Option<unsafe extern "C" fn(*mut c_void) -> *mut PjrtError>,
    event_error: Option<unsafe extern "C" fn(*mut c_void) -> *mut PjrtError>,
    event_await: Option<FnEventAwait>,
    event_on_ready: Option<unsafe extern "C" fn(*mut c_void) -> *mut PjrtError>,
    client_create: Option<FnClientCreate>,
    client_destroy: Option<FnClientDestroy>,
    client_platform_name: Option<unsafe extern "C" fn(*mut c_void) -> *mut PjrtError>,
    client_process_index: Option<unsafe extern "C" fn(*mut c_void) -> *mut PjrtError>,
    client_platform_version: Option<unsafe extern "C" fn(*mut c_void) -> *mut PjrtError>,
    client_devices: Option<unsafe extern "C" fn(*mut c_void) -> *mut PjrtError>,
    client_addressable_devices: Option<FnClientAddressableDevices>,
    client_lookup_device: Option<unsafe extern "C" fn(*mut c_void) -> *mut PjrtError>,
    client_lookup_addressable_device: Option<unsafe extern "C" fn(*mut c_void) -> *mut PjrtError>,
    client_process_index_unused: Option<unsafe extern "C" fn(*mut c_void) -> *mut PjrtError>,
    client_compile: Option<FnClientCompile>,
    client_default_device_assignment: Option<unsafe extern "C" fn(*mut c_void) -> *mut PjrtError>,
    client_buffer_from_host_buffer: Option<FnClientBufferFromHost>,
    buffer_destroy: Option<FnBufferDestroy>,
    buffer_to_host_buffer: Option<FnBufferToHost>,
    executable_destroy: Option<FnExecDestroy>,
    executable_execute: Option<FnExecExecute>,
    device_memory_stats: Option<FnDeviceMemoryStats>,
}

type FnGetPjrtApi = unsafe extern "C" fn() -> *const PjrtApiHeader;

/// `PJRT_Buffer_Type` constants from `pjrt_c_api.h`.
fn pjrt_buffer_type(dtype: DType) -> c_int {
    match dtype {
        DType::F32 => 11,  // PJRT_Buffer_Type_F32
        DType::F16 => 10,  // PJRT_Buffer_Type_F16
        DType::Bf16 => 16, // PJRT_Buffer_Type_BF16
        DType::U32 => 8,   // PJRT_Buffer_Type_U32
    }
}

/// `PJRT_HostBufferSemantics_kImmutableOnlyDuringCall` = 0.
const PJRT_HOST_BUFFER_IMMUTABLE_DURING_CALL: c_int = 0;

struct LoadedPjrt {
    api: *const PjrtApiHeader,
}

// SAFETY: `PJRT_Api` is a static immutable function-pointer table owned by `libtpu.so`.
unsafe impl Send for LoadedPjrt {}
unsafe impl Sync for LoadedPjrt {}

static PJRT_SINGLETON: OnceLock<Result<LoadedPjrt, String>> = OnceLock::new();

fn load_pjrt_api() -> Result<&'static PjrtApiHeader, DeviceError> {
    let loaded = PJRT_SINGLETON.get_or_init(|| {
        let mut candidates: Vec<String> = Vec::new();
        if let Ok(p) = std::env::var("TPU_LIBRARY_PATH") {
            if !p.is_empty() {
                candidates.push(p);
            }
        }
        if let Ok(p) = std::env::var("PJRT_PLUGIN_PATH") {
            if !p.is_empty() {
                candidates.push(p);
            }
        }
        candidates.push("libtpu.so".to_string());
        candidates.push("/lib/libtpu.so".to_string());
        candidates.push("/usr/lib/libtpu.so".to_string());

        let mut last_err = String::from("libtpu.so not found");
        for path in candidates {
            let Ok(c_path) = CString::new(path.as_str()) else {
                continue;
            };
            // SAFETY: `c_path` is a valid NUL-terminated path string.
            let handle =
                unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if handle.is_null() {
                // SAFETY: `dlerror` returns a thread-local NUL-terminated string or null.
                let err_ptr = unsafe { libc::dlerror() };
                if !err_ptr.is_null() {
                    // SAFETY: non-null string returned by `dlerror`.
                    last_err = unsafe { CStr::from_ptr(err_ptr) }
                        .to_string_lossy()
                        .into_owned();
                }
                continue;
            }
            let sym_name = CString::new("GetPjrtApi").expect("static symbol");
            // SAFETY: `handle` is a valid dlopen handle and `sym_name` is NUL-terminated.
            let sym = unsafe { libc::dlsym(handle, sym_name.as_ptr()) };
            if sym.is_null() {
                last_err = format!("{path} loaded but missing GetPjrtApi symbol");
                continue;
            }
            // SAFETY: `GetPjrtApi` has C signature `const PJRT_Api* GetPjrtApi(void)`.
            let get_api: FnGetPjrtApi = unsafe { std::mem::transmute(sym) };
            let api = unsafe { get_api() };
            if api.is_null() {
                last_err = format!("{path} GetPjrtApi() returned null");
                continue;
            }
            return Ok(LoadedPjrt { api });
        }
        Err(last_err)
    });

    match loaded {
        // SAFETY: `api` is a valid `'static` pointer returned by `GetPjrtApi`.
        Ok(p) => Ok(unsafe { &*p.api }),
        Err(detail) => Err(DeviceError::NoDevice {
            kind: Device::Tpu,
            detail: format!("Google TPU PJRT runtime unavailable: {detail}"),
        }),
    }
}

/// Extract `(code, message)` from a non-null `PJRT_Error*` and destroy it.
unsafe fn consume_pjrt_error(api: &PjrtApiHeader, err: *mut PjrtError) -> (i32, String) {
    if err.is_null() {
        return (PJRT_ERROR_OK, String::new());
    }
    let mut code = 2i32; // UNKNOWN
    if let Some(get_code) = api.error_get_code {
        let mut args = PjrtErrorGetCodeArgs {
            struct_size: std::mem::size_of::<PjrtErrorGetCodeArgs>(),
            extension_start: std::ptr::null_mut(),
            error: err,
            code: 0,
        };
        let _ = unsafe { get_code(&mut args) };
        code = args.code;
    }
    let mut message = String::new();
    if let Some(get_msg) = api.error_message {
        let mut args = PjrtErrorMessageArgs {
            struct_size: std::mem::size_of::<PjrtErrorMessageArgs>(),
            extension_start: std::ptr::null_mut(),
            error: err,
            message: std::ptr::null(),
            message_size: 0,
        };
        unsafe { get_msg(&mut args) };
        if !args.message.is_null() && args.message_size > 0 {
            let slice =
                unsafe { std::slice::from_raw_parts(args.message.cast::<u8>(), args.message_size) };
            message = String::from_utf8_lossy(slice).into_owned();
        }
    }
    if let Some(destroy) = api.error_destroy {
        let mut args = PjrtErrorDestroyArgs {
            struct_size: std::mem::size_of::<PjrtErrorDestroyArgs>(),
            extension_start: std::ptr::null_mut(),
            error: err,
        };
        unsafe { destroy(&mut args) };
    }
    (code, message)
}

unsafe fn await_and_destroy_event(
    api: &PjrtApiHeader,
    op: &'static str,
    event: *mut PjrtEvent,
) -> Result<(), OjasError> {
    if event.is_null() {
        return Ok(());
    }
    let mut res = Ok(());
    if let Some(await_fn) = api.event_await {
        let mut args = PjrtEventAwaitArgs {
            struct_size: std::mem::size_of::<PjrtEventAwaitArgs>(),
            extension_start: std::ptr::null_mut(),
            event,
        };
        let err = unsafe { await_fn(&mut args) };
        if !err.is_null() {
            let (code, msg) = unsafe { consume_pjrt_error(api, err) };
            res = pjrt_to_ojas(op, code, &msg, 0, 0, 0);
        }
    }
    if let Some(destroy_fn) = api.event_destroy {
        let mut args = PjrtEventDestroyArgs {
            struct_size: std::mem::size_of::<PjrtEventDestroyArgs>(),
            extension_start: std::ptr::null_mut(),
            event,
        };
        let err = unsafe { destroy_fn(&mut args) };
        if !err.is_null() {
            let _ = unsafe { consume_pjrt_error(api, err) };
        }
    }
    res
}

/// Owned handle to a `PJRT_Buffer*`, freed via `PJRT_Buffer_Destroy` on drop.
#[derive(Debug)]
pub(crate) struct PjrtBufferHandle {
    pub(crate) ptr: *mut PjrtBuffer,
    api: *const PjrtApiHeader,
}

impl Drop for PjrtBufferHandle {
    fn drop(&mut self) {
        if self.ptr.is_null() || self.api.is_null() {
            return;
        }
        // SAFETY: `api` is `'static` and `ptr` is exclusively owned by this handle.
        unsafe {
            let api = &*self.api;
            if let Some(destroy) = api.buffer_destroy {
                let mut args = PjrtBufferDestroyArgs {
                    struct_size: std::mem::size_of::<PjrtBufferDestroyArgs>(),
                    extension_start: std::ptr::null_mut(),
                    buffer: self.ptr,
                };
                let err = destroy(&mut args);
                if !err.is_null() {
                    let _ = consume_pjrt_error(api, err);
                }
            }
        }
        self.ptr = std::ptr::null_mut();
    }
}

struct CompiledExec {
    ptr: *mut PjrtLoadedExecutable,
}

// SAFETY: `PJRT_LoadedExecutable*` is only accessed while holding `TpuRuntime::state`.
unsafe impl Send for CompiledExec {}

struct RuntimeState {
    client: *mut PjrtClient,
    device: *mut PjrtDevice,
    cache: HashMap<String, CompiledExec>,
}

// SAFETY: `RuntimeState` is guarded by `Mutex`.
unsafe impl Send for RuntimeState {}

/// Shared Google TPU runtime wrapping a `PJRT_Client`, target `PJRT_Device`,
/// and compiled StableHLO executable cache.
pub(crate) struct TpuRuntime {
    pub(crate) ordinal: i32,
    pub(crate) device_count: i32,
    api: &'static PjrtApiHeader,
    state: Mutex<RuntimeState>,
}

impl std::fmt::Debug for TpuRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TpuRuntime")
            .field("ordinal", &self.ordinal)
            .field("device_count", &self.device_count)
            .finish()
    }
}

// SAFETY: All PJRT mutable state is serialized behind `self.state`.
unsafe impl Send for TpuRuntime {}
unsafe impl Sync for TpuRuntime {}

impl Drop for TpuRuntime {
    fn drop(&mut self) {
        if let Ok(mut st) = self.state.lock() {
            if let Some(destroy_exec) = self.api.executable_destroy {
                for (_, exec) in st.cache.drain() {
                    if !exec.ptr.is_null() {
                        let mut args = PjrtLoadedExecutableDestroyArgs {
                            struct_size: std::mem::size_of::<PjrtLoadedExecutableDestroyArgs>(),
                            extension_start: std::ptr::null_mut(),
                            executable: exec.ptr,
                        };
                        // SAFETY: `exec.ptr` was returned by `client_compile`.
                        let err = unsafe { destroy_exec(&mut args) };
                        if !err.is_null() {
                            let _ = unsafe { consume_pjrt_error(self.api, err) };
                        }
                    }
                }
            }
            if !st.client.is_null() {
                if let Some(destroy_client) = self.api.client_destroy {
                    let mut args = PjrtClientDestroyArgs {
                        struct_size: std::mem::size_of::<PjrtClientDestroyArgs>(),
                        extension_start: std::ptr::null_mut(),
                        client: st.client,
                    };
                    // SAFETY: `st.client` was created by `client_create`.
                    let err = unsafe { destroy_client(&mut args) };
                    if !err.is_null() {
                        let _ = unsafe { consume_pjrt_error(self.api, err) };
                    }
                }
                st.client = std::ptr::null_mut();
            }
        }
    }
}

impl TpuRuntime {
    pub(crate) fn open(ordinal: i32) -> Result<Arc<Self>, DeviceError> {
        let api = load_pjrt_api()?;
        let create_fn = api.client_create.ok_or_else(|| DeviceError::NoDevice {
            kind: Device::Tpu,
            detail: "PJRT_Api missing PJRT_Client_Create".to_string(),
        })?;
        let mut create_args = PjrtClientCreateArgs {
            struct_size: std::mem::size_of::<PjrtClientCreateArgs>(),
            extension_start: std::ptr::null_mut(),
            create_options: std::ptr::null(),
            num_options: 0,
            kv_get_callback: std::ptr::null(),
            kv_get_user_arg: std::ptr::null_mut(),
            kv_put_callback: std::ptr::null(),
            kv_put_user_arg: std::ptr::null_mut(),
            client: std::ptr::null_mut(),
        };
        // SAFETY: `create_args` is properly initialized with `struct_size`.
        let err = unsafe { create_fn(&mut create_args) };
        if !err.is_null() {
            let (code, msg) = unsafe { consume_pjrt_error(api, err) };
            pjrt_device_status("PJRT_Client_Create", code, &msg)?;
        }
        if create_args.client.is_null() {
            return Err(DeviceError::NoDevice {
                kind: Device::Tpu,
                detail: "PJRT_Client_Create returned a null client".to_string(),
            });
        }

        let devices_fn = api
            .client_addressable_devices
            .ok_or_else(|| DeviceError::NoDevice {
                kind: Device::Tpu,
                detail: "PJRT_Api missing PJRT_Client_AddressableDevices".to_string(),
            })?;
        let mut dev_args = PjrtClientAddressableDevicesArgs {
            struct_size: std::mem::size_of::<PjrtClientAddressableDevicesArgs>(),
            extension_start: std::ptr::null_mut(),
            client: create_args.client,
            addressable_devices: std::ptr::null(),
            num_addressable_devices: 0,
        };
        let err = unsafe { devices_fn(&mut dev_args) };
        if !err.is_null() {
            let (code, msg) = unsafe { consume_pjrt_error(api, err) };
            pjrt_device_status("PJRT_Client_AddressableDevices", code, &msg)?;
        }
        let count = i32::try_from(dev_args.num_addressable_devices).unwrap_or(0);
        if count <= 0 || dev_args.addressable_devices.is_null() {
            return Err(DeviceError::NoDevice {
                kind: Device::Tpu,
                detail: format!("PJRT_Client_AddressableDevices reported {count} TPU devices"),
            });
        }
        crate::check_ordinal(ordinal, count)?;
        // SAFETY: `ordinal` is within `0..count` and `addressable_devices` has `count` entries.
        let device = unsafe { *dev_args.addressable_devices.add(ordinal as usize) };
        if device.is_null() {
            return Err(DeviceError::NoDevice {
                kind: Device::Tpu,
                detail: format!("TPU addressable device {ordinal} pointer is null"),
            });
        }

        Ok(Arc::new(Self {
            ordinal,
            device_count: count,
            api,
            state: Mutex::new(RuntimeState {
                client: create_args.client,
                device,
                cache: HashMap::new(),
            }),
        }))
    }

    pub(crate) fn query_memory_stats(&self) -> Result<TpuMemory, DeviceError> {
        let st = self.state.lock().map_err(|_| DeviceError::Launch {
            kind: Device::Tpu,
            detail: "TpuRuntime mutex poisoned".to_string(),
        })?;
        let mut total_bytes = 0u64;
        let mut live_bytes = 0u64;
        if let Some(stats_fn) = self.api.device_memory_stats {
            let mut args = PjrtDeviceMemoryStatsArgs {
                struct_size: std::mem::size_of::<PjrtDeviceMemoryStatsArgs>(),
                extension_start: std::ptr::null_mut(),
                device: st.device,
                bytes_in_use: 0,
                peak_bytes_in_use: 0,
                peak_bytes_in_use_is_set: false,
                num_allocs: 0,
                num_allocs_is_set: false,
                largest_alloc_size: 0,
                largest_alloc_size_is_set: false,
                bytes_limit: 0,
                bytes_limit_is_set: false,
                bytes_reserved: 0,
                bytes_reserved_is_set: false,
                peak_bytes_reserved: 0,
                peak_bytes_reserved_is_set: false,
                bytes_reservable_limit: 0,
                bytes_reservable_limit_is_set: false,
            };
            let err = unsafe { stats_fn(&mut args) };
            if !err.is_null() {
                let (code, msg) = unsafe { consume_pjrt_error(self.api, err) };
                pjrt_device_status("PJRT_Device_MemoryStats", code, &msg)?;
            }
            if args.bytes_limit_is_set && args.bytes_limit > 0 {
                total_bytes = args.bytes_limit as u64;
            }
            if args.bytes_in_use > 0 {
                live_bytes = args.bytes_in_use as u64;
            }
        }
        Ok(TpuMemory {
            total_bytes,
            resident_bytes: live_bytes,
            pool_cache_bytes: 0,
        })
    }

    pub(crate) fn upload_bytes(
        &self,
        bytes: &[u8],
        shape: &[usize],
        dtype: DType,
        cap: u64,
        live: u64,
    ) -> Result<PjrtBufferHandle, OjasError> {
        let upload_fn =
            self.api
                .client_buffer_from_host_buffer
                .ok_or_else(|| OjasError::Unsupported {
                    op: "TpuRuntime::upload_bytes",
                    detail: "PJRT_Api missing PJRT_Client_BufferFromHostBuffer".to_string(),
                })?;
        let dims: Vec<i64> = shape.iter().map(|&d| d as i64).collect();
        let st = self.state.lock().map_err(|_| OjasError::DeviceLost {
            backend: BackendId::Tpu,
            detail: "TpuRuntime::upload_bytes: mutex poisoned".to_string(),
        })?;
        let mut args = PjrtClientBufferFromHostBufferArgs {
            struct_size: std::mem::size_of::<PjrtClientBufferFromHostBufferArgs>(),
            extension_start: std::ptr::null_mut(),
            client: st.client,
            data: bytes.as_ptr().cast::<c_void>(),
            type_: pjrt_buffer_type(dtype),
            dims: dims.as_ptr(),
            num_dims: dims.len(),
            byte_strides: std::ptr::null(),
            num_byte_strides: 0,
            host_buffer_semantics: PJRT_HOST_BUFFER_IMMUTABLE_DURING_CALL,
            device: st.device,
            done_with_host_buffer: std::ptr::null_mut(),
            buffer: std::ptr::null_mut(),
        };
        let err = unsafe { upload_fn(&mut args) };
        if !err.is_null() {
            let (code, msg) = unsafe { consume_pjrt_error(self.api, err) };
            pjrt_to_ojas(
                "PJRT_Client_BufferFromHostBuffer",
                code,
                &msg,
                cap,
                live,
                bytes.len() as u64,
            )?;
        }
        unsafe {
            await_and_destroy_event(
                self.api,
                "PJRT_Client_BufferFromHostBuffer",
                args.done_with_host_buffer,
            )?;
        }
        if args.buffer.is_null() {
            return Err(OjasError::Backend {
                id: BackendId::Tpu,
                detail: "PJRT_Client_BufferFromHostBuffer returned null buffer".to_string(),
            });
        }
        Ok(PjrtBufferHandle {
            ptr: args.buffer,
            api: self.api as *const PjrtApiHeader,
        })
    }

    pub(crate) fn download_buffer(
        &self,
        handle: &PjrtBufferHandle,
        len_bytes: usize,
    ) -> Result<Vec<u8>, OjasError> {
        let to_host_fn = self
            .api
            .buffer_to_host_buffer
            .ok_or_else(|| OjasError::Unsupported {
                op: "TpuRuntime::download_buffer",
                detail: "PJRT_Api missing PJRT_Buffer_ToHostBuffer".to_string(),
            })?;
        let mut dst = vec![0u8; len_bytes];
        let _guard = self.state.lock().map_err(|_| OjasError::DeviceLost {
            backend: BackendId::Tpu,
            detail: "TpuRuntime::download_buffer: mutex poisoned".to_string(),
        })?;
        let mut args = PjrtBufferToHostBufferArgs {
            struct_size: std::mem::size_of::<PjrtBufferToHostBufferArgs>(),
            extension_start: std::ptr::null_mut(),
            src: handle.ptr,
            host_layout: std::ptr::null_mut(),
            dst: dst.as_mut_ptr().cast::<c_void>(),
            dst_size: len_bytes,
            event: std::ptr::null_mut(),
        };
        let err = unsafe { to_host_fn(&mut args) };
        if !err.is_null() {
            let (code, msg) = unsafe { consume_pjrt_error(self.api, err) };
            pjrt_to_ojas("PJRT_Buffer_ToHostBuffer", code, &msg, 0, 0, 0)?;
        }
        unsafe {
            await_and_destroy_event(self.api, "PJRT_Buffer_ToHostBuffer", args.event)?;
        }
        Ok(dst)
    }

    /// Compile (with caching) and execute a StableHLO program on the TPU device.
    pub(crate) fn execute_hlo(
        &self,
        op: &'static str,
        program: &HloProgram,
        inputs: &[*mut PjrtBuffer],
        num_outputs: usize,
        cap: u64,
        live: u64,
    ) -> Result<Vec<PjrtBufferHandle>, OjasError> {
        let compile_fn = self
            .api
            .client_compile
            .ok_or_else(|| OjasError::Unsupported {
                op,
                detail: "PJRT_Api missing PJRT_Client_Compile".to_string(),
            })?;
        let exec_fn = self
            .api
            .executable_execute
            .ok_or_else(|| OjasError::Unsupported {
                op,
                detail: "PJRT_Api missing PJRT_LoadedExecutable_Execute".to_string(),
            })?;

        let mut st = self.state.lock().map_err(|_| OjasError::DeviceLost {
            backend: BackendId::Tpu,
            detail: format!("{op}: TpuRuntime mutex poisoned"),
        })?;

        let exec_ptr = if let Some(cached) = st.cache.get(&program.cache_key) {
            cached.ptr
        } else {
            let fmt = b"mlir";
            let pjrt_prog = PjrtProgram {
                struct_size: std::mem::size_of::<PjrtProgram>(),
                extension_start: std::ptr::null_mut(),
                code: program.mlir.as_ptr().cast::<c_char>(),
                code_size: program.mlir.len(),
                format: fmt.as_ptr().cast::<c_char>(),
                format_size: fmt.len(),
            };
            let mut c_args = PjrtClientCompileArgs {
                struct_size: std::mem::size_of::<PjrtClientCompileArgs>(),
                extension_start: std::ptr::null_mut(),
                client: st.client,
                program: &pjrt_prog,
                compile_options: std::ptr::null(),
                compile_options_size: 0,
                executable: std::ptr::null_mut(),
            };
            let err = unsafe { compile_fn(&mut c_args) };
            if !err.is_null() {
                let (code, msg) = unsafe { consume_pjrt_error(self.api, err) };
                pjrt_to_ojas(op, code, &msg, cap, live, 0)?;
            }
            if c_args.executable.is_null() {
                return Err(OjasError::Backend {
                    id: BackendId::Tpu,
                    detail: format!("{op}: PJRT_Client_Compile returned null executable"),
                });
            }
            st.cache.insert(
                program.cache_key.clone(),
                CompiledExec {
                    ptr: c_args.executable,
                },
            );
            c_args.executable
        };

        let arg_list_ptr: *const *mut PjrtBuffer = inputs.as_ptr();
        let arg_lists: [*const *mut PjrtBuffer; 1] = [arg_list_ptr];
        let mut out_ptrs = vec![std::ptr::null_mut::<PjrtBuffer>(); num_outputs];
        let out_lists: [*mut *mut PjrtBuffer; 1] = [out_ptrs.as_mut_ptr()];
        let mut complete_event: *mut PjrtEvent = std::ptr::null_mut();

        let opts = PjrtExecuteOptions {
            struct_size: std::mem::size_of::<PjrtExecuteOptions>(),
            extension_start: std::ptr::null_mut(),
            send_callbacks: std::ptr::null_mut(),
            recv_callbacks: std::ptr::null_mut(),
            num_send_ops: 0,
            num_recv_ops: 0,
            launch_id: 0,
            non_donatable_input_indices: std::ptr::null(),
            num_non_donatable_input_indices: 0,
        };
        let mut e_args = PjrtLoadedExecutableExecuteArgs {
            struct_size: std::mem::size_of::<PjrtLoadedExecutableExecuteArgs>(),
            extension_start: std::ptr::null_mut(),
            executable: exec_ptr,
            options: &opts,
            argument_lists: arg_lists.as_ptr(),
            num_devices: 1,
            num_args: inputs.len(),
            output_lists: out_lists.as_ptr(),
            device_complete_events: &mut complete_event,
            execute_device: st.device,
        };
        let err = unsafe { exec_fn(&mut e_args) };
        if !err.is_null() {
            let (code, msg) = unsafe { consume_pjrt_error(self.api, err) };
            pjrt_to_ojas(op, code, &msg, cap, live, 0)?;
        }
        unsafe {
            await_and_destroy_event(self.api, op, complete_event)?;
        }

        let mut handles = Vec::with_capacity(num_outputs);
        for ptr in out_ptrs {
            if ptr.is_null() {
                return Err(OjasError::Backend {
                    id: BackendId::Tpu,
                    detail: format!(
                        "{op}: PJRT_LoadedExecutable_Execute produced null output buffer"
                    ),
                });
            }
            handles.push(PjrtBufferHandle {
                ptr,
                api: self.api as *const PjrtApiHeader,
            });
        }
        Ok(handles)
    }
}
