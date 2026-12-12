//! Minimal OpenXLA PJRT C API (`pjrt_c_api.h`) bindings and dynamic plugin loader.
//!
//! All `unsafe` FFI in `ojas-pjrt` is isolated in this module (and in the
//! test-only mock plugin). Vendor runtime libraries (`libtpu.so` for Google
//! TPU and `libneuronpjrt.so` for AWS Trainium) are loaded dynamically at
//! runtime via `libloading`, so no vendor SDK headers or shared libraries are
//! required at compile time.

#![allow(unsafe_code)]

use std::ffi::{c_char, c_void};
use std::ptr;
use std::slice;
use std::sync::{Arc, Mutex};

use ojas_core::{BackendId, DType, OjasError};
use ojas_device::{Device, DeviceError};

use crate::error::{pjrt_error_to_device, pjrt_error_to_ojas, PjrtErrorCode};

/// Hardware target backed by a PJRT C API plugin.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PjrtTarget {
    /// Google Cloud TPU (`libtpu.so`, override via `OJAS_PJRT_TPU_PLUGIN`).
    Tpu,
    /// AWS Trainium (`libneuronpjrt.so`, override via `OJAS_PJRT_TRAINIUM_PLUGIN`).
    Trainium,
}

impl PjrtTarget {
    pub const fn device(self) -> Device {
        match self {
            Self::Tpu => Device::Tpu,
            Self::Trainium => Device::Trainium,
        }
    }

    pub const fn backend_id(self) -> BackendId {
        match self {
            Self::Tpu => BackendId::Tpu,
            Self::Trainium => BackendId::Trainium,
        }
    }

    pub const fn env_var(self) -> &'static str {
        match self {
            Self::Tpu => "OJAS_PJRT_TPU_PLUGIN",
            Self::Trainium => "OJAS_PJRT_TRAINIUM_PLUGIN",
        }
    }

    pub const fn default_sonames(self) -> &'static [&'static str] {
        match self {
            Self::Tpu => &["libtpu.so", "libtpu.so.1"],
            Self::Trainium => &["libneuronpjrt.so", "libneuronpjrt.so.1"],
        }
    }
}

// ---------------------------------------------------------------------------
// OpenXLA PJRT C API ABI types (pjrt_c_api.h)
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct PjrtClient {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct PjrtDevice {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct PjrtBuffer {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct PjrtLoadedExecutable {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct PjrtEvent {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct PjrtError {
    _opaque: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PjrtApiVersion {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub major_version: i32,
    pub minor_version: i32,
}

/// Subset of `PJRT_Buffer_Type` matching OpenXLA's `pjrt_c_api.h`.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PjrtBufferType {
    Invalid = 0,
    U32 = 8,
    F32 = 11,
    F16 = 10,
    Bf16 = 16,
}

impl PjrtBufferType {
    pub fn from_dtype(dtype: DType) -> Self {
        match dtype {
            DType::F32 => Self::F32,
            DType::Bf16 => Self::Bf16,
            DType::F16 => Self::F16,
            DType::U32 => Self::U32,
        }
    }
}

/// `PJRT_Buffer_HostBufferSemantics`.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PjrtHostBufferSemantics {
    ImmutableOnlyDuringCall = 0,
}

#[repr(C)]
pub struct PjrtErrorDestroyArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub error: *mut PjrtError,
}

#[repr(C)]
pub struct PjrtErrorMessageArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub error: *const PjrtError,
    pub message: *const c_char,
    pub message_size: usize,
}

#[repr(C)]
pub struct PjrtErrorGetCodeArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub error: *const PjrtError,
    pub code: i32,
}

#[repr(C)]
pub struct PjrtClientCreateArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub client: *mut PjrtClient,
}

#[repr(C)]
pub struct PjrtClientDestroyArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub client: *mut PjrtClient,
}

#[repr(C)]
pub struct PjrtClientAddressableDevicesArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub client: *mut PjrtClient,
    pub addressable_devices: *const *mut PjrtDevice,
    pub num_addressable_devices: usize,
}

#[repr(C)]
pub struct PjrtDeviceMemoryStatsArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub device: *mut PjrtDevice,
    pub bytes_in_use: i64,
    pub bytes_limit: i64,
}

#[repr(C)]
pub struct PjrtClientBufferFromHostBufferArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub client: *mut PjrtClient,
    pub data: *const c_void,
    pub buffer_type: PjrtBufferType,
    pub dims: *const i64,
    pub num_dims: usize,
    pub host_buffer_semantics: PjrtHostBufferSemantics,
    pub device: *mut PjrtDevice,
    pub done_with_host_buffer: *mut PjrtEvent,
    pub buffer: *mut PjrtBuffer,
}

#[repr(C)]
pub struct PjrtBufferDestroyArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub buffer: *mut PjrtBuffer,
}

#[repr(C)]
pub struct PjrtBufferToHostBufferArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub src: *mut PjrtBuffer,
    pub dst: *mut c_void,
    pub dst_size: usize,
    pub event: *mut PjrtEvent,
}

#[repr(C)]
pub struct PjrtBufferOnDeviceSizeInBytesArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub buffer: *mut PjrtBuffer,
    pub on_device_size_in_bytes: usize,
}

#[repr(C)]
pub struct PjrtProgram {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub code: *const c_char,
    pub code_size: usize,
    pub format: *const c_char,
    pub format_size: usize,
}

#[repr(C)]
pub struct PjrtClientCompileArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub client: *mut PjrtClient,
    pub program: *const PjrtProgram,
    pub executable: *mut PjrtLoadedExecutable,
}

#[repr(C)]
pub struct PjrtLoadedExecutableDestroyArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub executable: *mut PjrtLoadedExecutable,
}

#[repr(C)]
pub struct PjrtLoadedExecutableExecuteArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub executable: *mut PjrtLoadedExecutable,
    pub argument_lists: *const *const *mut PjrtBuffer,
    pub num_devices: usize,
    pub num_args: usize,
    pub output_lists: *const *mut *mut PjrtBuffer,
    pub num_outputs: usize,
    pub device_complete_events: *mut *mut PjrtEvent,
}

#[repr(C)]
pub struct PjrtEventDestroyArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub event: *mut PjrtEvent,
}

#[repr(C)]
pub struct PjrtEventAwaitArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub event: *mut PjrtEvent,
}

/// PJRT C API function table (`PJRT_Api`).
#[repr(C)]
pub struct PjrtApi {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub pjrt_api_version: PjrtApiVersion,
    pub error_destroy: Option<unsafe extern "C" fn(*mut PjrtErrorDestroyArgs)>,
    pub error_message: Option<unsafe extern "C" fn(*mut PjrtErrorMessageArgs)>,
    pub error_get_code: Option<unsafe extern "C" fn(*mut PjrtErrorGetCodeArgs) -> *mut PjrtError>,
    pub client_create: Option<unsafe extern "C" fn(*mut PjrtClientCreateArgs) -> *mut PjrtError>,
    pub client_destroy: Option<unsafe extern "C" fn(*mut PjrtClientDestroyArgs) -> *mut PjrtError>,
    pub client_addressable_devices:
        Option<unsafe extern "C" fn(*mut PjrtClientAddressableDevicesArgs) -> *mut PjrtError>,
    pub device_memory_stats:
        Option<unsafe extern "C" fn(*mut PjrtDeviceMemoryStatsArgs) -> *mut PjrtError>,
    pub client_buffer_from_host_buffer:
        Option<unsafe extern "C" fn(*mut PjrtClientBufferFromHostBufferArgs) -> *mut PjrtError>,
    pub buffer_destroy: Option<unsafe extern "C" fn(*mut PjrtBufferDestroyArgs) -> *mut PjrtError>,
    pub buffer_to_host_buffer:
        Option<unsafe extern "C" fn(*mut PjrtBufferToHostBufferArgs) -> *mut PjrtError>,
    pub buffer_on_device_size_in_bytes:
        Option<unsafe extern "C" fn(*mut PjrtBufferOnDeviceSizeInBytesArgs) -> *mut PjrtError>,
    pub client_compile: Option<unsafe extern "C" fn(*mut PjrtClientCompileArgs) -> *mut PjrtError>,
    pub loaded_executable_destroy:
        Option<unsafe extern "C" fn(*mut PjrtLoadedExecutableDestroyArgs) -> *mut PjrtError>,
    pub loaded_executable_execute:
        Option<unsafe extern "C" fn(*mut PjrtLoadedExecutableExecuteArgs) -> *mut PjrtError>,
    pub event_destroy: Option<unsafe extern "C" fn(*mut PjrtEventDestroyArgs) -> *mut PjrtError>,
    pub event_await: Option<unsafe extern "C" fn(*mut PjrtEventAwaitArgs) -> *mut PjrtError>,
}

type GetPjrtApiFn = unsafe extern "C" fn() -> *const PjrtApi;

// ---------------------------------------------------------------------------
// Safe RAII wrapper around a PJRT client, device, buffers, and executables
// ---------------------------------------------------------------------------

pub(crate) struct RawPjrtBuffer {
    pub(crate) ptr: *mut PjrtBuffer,
}

// SAFETY: PJRT buffers are thread-safe handles managed by the PJRT client.
unsafe impl Send for RawPjrtBuffer {}
unsafe impl Sync for RawPjrtBuffer {}

pub(crate) struct RawPjrtExecutable {
    pub(crate) ptr: *mut PjrtLoadedExecutable,
    pub(crate) client: Arc<PjrtClientHandle>,
}

// SAFETY: PJRT loaded executables are immutable once compiled and safe to execute across threads.
unsafe impl Send for RawPjrtExecutable {}
unsafe impl Sync for RawPjrtExecutable {}

impl Drop for RawPjrtExecutable {
    fn drop(&mut self) {
        self.client.destroy_executable(self.ptr);
    }
}

/// Owns a PJRT client, selected addressable device, and optional `libloading::Library`.
pub(crate) struct PjrtClientHandle {
    _library: Option<libloading::Library>,
    api: *const PjrtApi,
    client: *mut PjrtClient,
    device: *mut PjrtDevice,
    target: PjrtTarget,
    ordinal: usize,
    pending_events: Mutex<Vec<usize>>,
    pending_fault: Mutex<Option<OjasError>>,
}

// SAFETY: All accesses to PJRT pointers are synchronized or thread-safe per PJRT C API contract.
unsafe impl Send for PjrtClientHandle {}
unsafe impl Sync for PjrtClientHandle {}

impl PjrtClientHandle {
    /// Dynamically load the vendor PJRT plugin (`libtpu.so` or `libneuronpjrt.so`)
    /// and open the requested device ordinal. Fails closed with [`DeviceError::NoDevice`]
    /// if the plugin or device is absent.
    pub(crate) fn open_dynamic(
        target: PjrtTarget,
        ordinal: usize,
    ) -> Result<Arc<Self>, DeviceError> {
        let mut candidates: Vec<String> = Vec::new();
        if let Ok(path) = std::env::var(target.env_var()) {
            if !path.is_empty() {
                candidates.push(path);
            }
        }
        for &name in target.default_sonames() {
            candidates.push(name.to_string());
        }

        let mut last_err = String::new();
        let mut loaded: Option<libloading::Library> = None;
        for cand in &candidates {
            // SAFETY: Loading a shared library by name/path.
            match unsafe { libloading::Library::new(cand) } {
                Ok(lib) => {
                    loaded = Some(lib);
                    break;
                }
                Err(e) => {
                    last_err = format!("{cand}: {e}");
                }
            }
        }
        let lib = loaded.ok_or_else(|| DeviceError::NoDevice {
            kind: target.device(),
            detail: format!(
                "PJRT plugin library not found (tried {:?}; last error: {last_err})",
                candidates
            ),
        })?;

        // SAFETY: `GetPjrtApi` is the standard OpenXLA PJRT C API entry point.
        let get_api: libloading::Symbol<'_, GetPjrtApiFn> = unsafe { lib.get(b"GetPjrtApi\0") }
            .map_err(|e| DeviceError::NoDevice {
                kind: target.device(),
                detail: format!("PJRT plugin missing GetPjrtApi symbol: {e}"),
            })?;
        // SAFETY: Invoking GetPjrtApi returns a static pointer to PJRT_Api.
        let api = unsafe { get_api() };
        if api.is_null() {
            return Err(DeviceError::NoDevice {
                kind: target.device(),
                detail: "GetPjrtApi returned null".to_string(),
            });
        }

        Self::from_api(Some(lib), api, target, ordinal)
    }

    /// Construct a client from an explicit [`PjrtApi`] table (used by mock plugin tests).
    #[cfg(test)]
    pub(crate) fn from_static_api(
        api: *const PjrtApi,
        target: PjrtTarget,
        ordinal: usize,
    ) -> Result<Arc<Self>, DeviceError> {
        Self::from_api(None, api, target, ordinal)
    }

    fn from_api(
        library: Option<libloading::Library>,
        api: *const PjrtApi,
        target: PjrtTarget,
        ordinal: usize,
    ) -> Result<Arc<Self>, DeviceError> {
        let api_ref = unsafe { &*api };
        let create_fn = api_ref.client_create.ok_or_else(|| DeviceError::NoDevice {
            kind: target.device(),
            detail: "PJRT_Api missing client_create".to_string(),
        })?;
        let mut create_args = PjrtClientCreateArgs {
            struct_size: std::mem::size_of::<PjrtClientCreateArgs>(),
            extension_start: ptr::null_mut(),
            client: ptr::null_mut(),
        };
        let err = unsafe { create_fn(&mut create_args) };
        if !err.is_null() {
            let (code, msg) = Self::consume_error(api_ref, err);
            return Err(pjrt_error_to_device(
                target.device(),
                "PJRT_Client_Create",
                code,
                &msg,
            ));
        }
        let client = create_args.client;
        if client.is_null() {
            return Err(DeviceError::NoDevice {
                kind: target.device(),
                detail: "PJRT_Client_Create returned null client".to_string(),
            });
        }

        let devices_fn =
            api_ref
                .client_addressable_devices
                .ok_or_else(|| DeviceError::NoDevice {
                    kind: target.device(),
                    detail: "PJRT_Api missing client_addressable_devices".to_string(),
                })?;
        let mut dev_args = PjrtClientAddressableDevicesArgs {
            struct_size: std::mem::size_of::<PjrtClientAddressableDevicesArgs>(),
            extension_start: ptr::null_mut(),
            client,
            addressable_devices: ptr::null(),
            num_addressable_devices: 0,
        };
        let err = unsafe { devices_fn(&mut dev_args) };
        if !err.is_null() {
            let (code, msg) = Self::consume_error(api_ref, err);
            if let Some(destroy_fn) = api_ref.client_destroy {
                let mut d_args = PjrtClientDestroyArgs {
                    struct_size: std::mem::size_of::<PjrtClientDestroyArgs>(),
                    extension_start: ptr::null_mut(),
                    client,
                };
                let _ = unsafe { destroy_fn(&mut d_args) };
            }
            return Err(pjrt_error_to_device(
                target.device(),
                "PJRT_Client_AddressableDevices",
                code,
                &msg,
            ));
        }

        if dev_args.num_addressable_devices == 0 || ordinal >= dev_args.num_addressable_devices {
            if let Some(destroy_fn) = api_ref.client_destroy {
                let mut d_args = PjrtClientDestroyArgs {
                    struct_size: std::mem::size_of::<PjrtClientDestroyArgs>(),
                    extension_start: ptr::null_mut(),
                    client,
                };
                let _ = unsafe { destroy_fn(&mut d_args) };
            }
            return Err(DeviceError::NoDevice {
                kind: target.device(),
                detail: format!(
                    "ordinal {ordinal} is outside the {} addressable PJRT devices",
                    dev_args.num_addressable_devices
                ),
            });
        }

        let devices = unsafe {
            slice::from_raw_parts(
                dev_args.addressable_devices,
                dev_args.num_addressable_devices,
            )
        };
        let device = devices[ordinal];

        Ok(Arc::new(Self {
            _library: library,
            api,
            client,
            device,
            target,
            ordinal,
            pending_events: Mutex::new(Vec::new()),
            pending_fault: Mutex::new(None),
        }))
    }

    pub(crate) fn target(&self) -> PjrtTarget {
        self.target
    }

    pub(crate) fn ordinal(&self) -> usize {
        self.ordinal
    }

    fn consume_error(api: &PjrtApi, err: *mut PjrtError) -> (PjrtErrorCode, String) {
        let mut code = PjrtErrorCode::Unknown;
        if let Some(get_code) = api.error_get_code {
            let mut args = PjrtErrorGetCodeArgs {
                struct_size: std::mem::size_of::<PjrtErrorGetCodeArgs>(),
                extension_start: ptr::null_mut(),
                error: err,
                code: 0,
            };
            let _ = unsafe { get_code(&mut args) };
            code = PjrtErrorCode::from_raw(args.code);
        }
        let mut msg = String::new();
        if let Some(get_msg) = api.error_message {
            let mut args = PjrtErrorMessageArgs {
                struct_size: std::mem::size_of::<PjrtErrorMessageArgs>(),
                extension_start: ptr::null_mut(),
                error: err,
                message: ptr::null(),
                message_size: 0,
            };
            unsafe { get_msg(&mut args) };
            if !args.message.is_null() && args.message_size > 0 {
                let bytes =
                    unsafe { slice::from_raw_parts(args.message as *const u8, args.message_size) };
                msg = String::from_utf8_lossy(bytes).into_owned();
            }
        }
        if let Some(destroy) = api.error_destroy {
            let mut args = PjrtErrorDestroyArgs {
                struct_size: std::mem::size_of::<PjrtErrorDestroyArgs>(),
                extension_start: ptr::null_mut(),
                error: err,
            };
            unsafe { destroy(&mut args) };
        }
        (code, msg)
    }

    fn check_err(
        &self,
        op: &'static str,
        err: *mut PjrtError,
        requested: u64,
    ) -> Result<(), OjasError> {
        if err.is_null() {
            return Ok(());
        }
        let api = unsafe { &*self.api };
        let (code, msg) = Self::consume_error(api, err);
        pjrt_error_to_ojas(self.target.backend_id(), op, code, &msg, requested)
    }

    pub(crate) fn memory_stats(&self) -> Result<(u64, u64), DeviceError> {
        let api = unsafe { &*self.api };
        let Some(stats_fn) = api.device_memory_stats else {
            return Err(DeviceError::Launch {
                kind: self.target.device(),
                detail: "PJRT_Api missing device_memory_stats".to_string(),
            });
        };
        let mut args = PjrtDeviceMemoryStatsArgs {
            struct_size: std::mem::size_of::<PjrtDeviceMemoryStatsArgs>(),
            extension_start: ptr::null_mut(),
            device: self.device,
            bytes_in_use: 0,
            bytes_limit: 0,
        };
        let err = unsafe { stats_fn(&mut args) };
        if !err.is_null() {
            let (code, msg) = Self::consume_error(api, err);
            return Err(pjrt_error_to_device(
                self.target.device(),
                "PJRT_Device_GetMemoryStats",
                code,
                &msg,
            ));
        }
        let total = u64::try_from(args.bytes_limit.max(0)).unwrap_or(0);
        let in_use = u64::try_from(args.bytes_in_use.max(0)).unwrap_or(0);
        let free = total.saturating_sub(in_use);
        Ok((free, total))
    }

    pub(crate) fn buffer_from_host(
        &self,
        bytes: &[u8],
        shape: &[usize],
        dtype: DType,
    ) -> Result<RawPjrtBuffer, OjasError> {
        let api = unsafe { &*self.api };
        let f = api
            .client_buffer_from_host_buffer
            .ok_or_else(|| OjasError::Backend {
                id: self.target.backend_id(),
                detail: "PJRT_Api missing client_buffer_from_host_buffer".to_string(),
            })?;
        let dims: Vec<i64> = shape.iter().map(|&d| d as i64).collect();
        let mut args = PjrtClientBufferFromHostBufferArgs {
            struct_size: std::mem::size_of::<PjrtClientBufferFromHostBufferArgs>(),
            extension_start: ptr::null_mut(),
            client: self.client,
            data: if bytes.is_empty() {
                ptr::null()
            } else {
                bytes.as_ptr() as *const c_void
            },
            buffer_type: PjrtBufferType::from_dtype(dtype),
            dims: if dims.is_empty() {
                ptr::null()
            } else {
                dims.as_ptr()
            },
            num_dims: dims.len(),
            host_buffer_semantics: PjrtHostBufferSemantics::ImmutableOnlyDuringCall,
            device: self.device,
            done_with_host_buffer: ptr::null_mut(),
            buffer: ptr::null_mut(),
        };
        let err = unsafe { f(&mut args) };
        self.check_err("PJRT_Client_BufferFromHostBuffer", err, bytes.len() as u64)?;
        if !args.done_with_host_buffer.is_null() {
            self.await_and_destroy_event(args.done_with_host_buffer)?;
        }
        Ok(RawPjrtBuffer { ptr: args.buffer })
    }

    pub(crate) fn buffer_to_host(
        &self,
        buf: *mut PjrtBuffer,
        dst: &mut [u8],
    ) -> Result<(), OjasError> {
        if dst.is_empty() {
            return Ok(());
        }
        let api = unsafe { &*self.api };
        let f = api
            .buffer_to_host_buffer
            .ok_or_else(|| OjasError::Backend {
                id: self.target.backend_id(),
                detail: "PJRT_Api missing buffer_to_host_buffer".to_string(),
            })?;
        let mut args = PjrtBufferToHostBufferArgs {
            struct_size: std::mem::size_of::<PjrtBufferToHostBufferArgs>(),
            extension_start: ptr::null_mut(),
            src: buf,
            dst: dst.as_mut_ptr() as *mut c_void,
            dst_size: dst.len(),
            event: ptr::null_mut(),
        };
        let err = unsafe { f(&mut args) };
        self.check_err("PJRT_Buffer_ToHostBuffer", err, dst.len() as u64)?;
        if !args.event.is_null() {
            self.await_and_destroy_event(args.event)?;
        }
        Ok(())
    }

    pub(crate) fn destroy_buffer(&self, buf: *mut PjrtBuffer) {
        if buf.is_null() {
            return;
        }
        let api = unsafe { &*self.api };
        if let Some(f) = api.buffer_destroy {
            let mut args = PjrtBufferDestroyArgs {
                struct_size: std::mem::size_of::<PjrtBufferDestroyArgs>(),
                extension_start: ptr::null_mut(),
                buffer: buf,
            };
            let err = unsafe { f(&mut args) };
            if !err.is_null() {
                let _ = Self::consume_error(api, err);
            }
        }
    }

    pub(crate) fn compile_stablehlo(
        self: &Arc<Self>,
        mlir: &str,
    ) -> Result<Arc<RawPjrtExecutable>, OjasError> {
        let api = unsafe { &*self.api };
        let f = api.client_compile.ok_or_else(|| OjasError::Backend {
            id: self.target.backend_id(),
            detail: "PJRT_Api missing client_compile".to_string(),
        })?;
        let format = b"mlir";
        let program = PjrtProgram {
            struct_size: std::mem::size_of::<PjrtProgram>(),
            extension_start: ptr::null_mut(),
            code: mlir.as_ptr() as *const c_char,
            code_size: mlir.len(),
            format: format.as_ptr() as *const c_char,
            format_size: format.len(),
        };
        let mut args = PjrtClientCompileArgs {
            struct_size: std::mem::size_of::<PjrtClientCompileArgs>(),
            extension_start: ptr::null_mut(),
            client: self.client,
            program: &program,
            executable: ptr::null_mut(),
        };
        let err = unsafe { f(&mut args) };
        self.check_err("PJRT_Client_Compile", err, 0)?;
        Ok(Arc::new(RawPjrtExecutable {
            ptr: args.executable,
            client: Arc::clone(self),
        }))
    }

    pub(crate) fn execute_loaded(
        &self,
        exec: &RawPjrtExecutable,
        inputs: &[*mut PjrtBuffer],
        num_outputs: usize,
    ) -> Result<Vec<RawPjrtBuffer>, OjasError> {
        let api = unsafe { &*self.api };
        let f = api
            .loaded_executable_execute
            .ok_or_else(|| OjasError::Backend {
                id: self.target.backend_id(),
                detail: "PJRT_Api missing loaded_executable_execute".to_string(),
            })?;
        let arg_list_ptr: *const *mut PjrtBuffer = if inputs.is_empty() {
            ptr::null()
        } else {
            inputs.as_ptr()
        };
        let arg_lists = [arg_list_ptr];
        let mut outputs: Vec<*mut PjrtBuffer> = vec![ptr::null_mut(); num_outputs];
        let out_list_ptr: *mut *mut PjrtBuffer = if outputs.is_empty() {
            ptr::null_mut()
        } else {
            outputs.as_mut_ptr()
        };
        let out_lists = [out_list_ptr];
        let mut complete_event: *mut PjrtEvent = ptr::null_mut();
        let mut args = PjrtLoadedExecutableExecuteArgs {
            struct_size: std::mem::size_of::<PjrtLoadedExecutableExecuteArgs>(),
            extension_start: ptr::null_mut(),
            executable: exec.ptr,
            argument_lists: arg_lists.as_ptr(),
            num_devices: 1,
            num_args: inputs.len(),
            output_lists: out_lists.as_ptr(),
            num_outputs,
            device_complete_events: &mut complete_event,
        };
        let err = unsafe { f(&mut args) };
        self.check_err("PJRT_LoadedExecutable_Execute", err, 0)?;
        if !complete_event.is_null() {
            self.pending_events
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(complete_event as usize);
        }
        Ok(outputs
            .into_iter()
            .map(|ptr| RawPjrtBuffer { ptr })
            .collect())
    }

    pub(crate) fn destroy_executable(&self, exec: *mut PjrtLoadedExecutable) {
        if exec.is_null() {
            return;
        }
        let api = unsafe { &*self.api };
        if let Some(f) = api.loaded_executable_destroy {
            let mut args = PjrtLoadedExecutableDestroyArgs {
                struct_size: std::mem::size_of::<PjrtLoadedExecutableDestroyArgs>(),
                extension_start: ptr::null_mut(),
                executable: exec,
            };
            let err = unsafe { f(&mut args) };
            if !err.is_null() {
                let _ = Self::consume_error(api, err);
            }
        }
    }

    fn await_and_destroy_event(&self, event: *mut PjrtEvent) -> Result<(), OjasError> {
        let api = unsafe { &*self.api };
        let mut res = Ok(());
        if let Some(await_fn) = api.event_await {
            let mut args = PjrtEventAwaitArgs {
                struct_size: std::mem::size_of::<PjrtEventAwaitArgs>(),
                extension_start: ptr::null_mut(),
                event,
            };
            let err = unsafe { await_fn(&mut args) };
            res = self.check_err("PJRT_Event_Await", err, 0);
        }
        if let Some(destroy_fn) = api.event_destroy {
            let mut args = PjrtEventDestroyArgs {
                struct_size: std::mem::size_of::<PjrtEventDestroyArgs>(),
                extension_start: ptr::null_mut(),
                event,
            };
            let err = unsafe { destroy_fn(&mut args) };
            if !err.is_null() {
                let _ = Self::consume_error(api, err);
            }
        }
        res
    }

    /// Await all pending asynchronous PJRT device events and surface any
    /// deferred device fault at this `sync` boundary.
    pub(crate) fn sync(&self) -> Result<(), OjasError> {
        let events: Vec<usize> = {
            let mut guard = self
                .pending_events
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        let mut first_err: Option<OjasError> = None;
        for raw in events {
            let ev = raw as *mut PjrtEvent;
            if let Err(e) = self.await_and_destroy_event(ev) {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
        let fault = self
            .pending_fault
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(e) = first_err.or(fault) {
            return Err(e);
        }
        Ok(())
    }

    /// Record a deferred fault to be surfaced at the next `sync` boundary.
    pub(crate) fn record_fault(&self, err: OjasError) {
        let mut guard = self.pending_fault.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(err);
        }
    }
}

impl Drop for PjrtClientHandle {
    fn drop(&mut self) {
        let _ = self.sync();
        let api = unsafe { &*self.api };
        if let Some(destroy_fn) = api.client_destroy {
            let mut args = PjrtClientDestroyArgs {
                struct_size: std::mem::size_of::<PjrtClientDestroyArgs>(),
                extension_start: ptr::null_mut(),
                client: self.client,
            };
            let err = unsafe { destroy_fn(&mut args) };
            if !err.is_null() {
                let _ = Self::consume_error(api, err);
            }
        }
    }
}
