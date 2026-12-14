//! Versioned C-ABI dynamic plugin contract and isolated `dlopen` loader for
//! external device providers (such as `libojas_cuda_provider.so`).
//!
//! This module is the ONLY module in `ojas-capi` permitted to use `unsafe`
//! code. Every other module remains under `#![deny(unsafe_code)]`.
//!
//! # Fail-closed contract
//!
//! - When no provider library is installed on the host and
//!   [`CUDA_PROVIDER_PATH_ENV`] is unset, discovery returns `Ok(false)` and
//!   [`DEVICE_CUDA`] remains unregistered (returning [`crate::CUDA_REFUSED`]).
//! - When a library IS present (or explicitly named via
//!   [`CUDA_PROVIDER_PATH_ENV`]), the loader verifies:
//!   1. the entry symbol [`OJAS_EXTERNAL_PLUGIN_ENTRY_SYMBOL`] exists;
//!   2. the returned [`ExternalPluginDescriptor`] pointer is non-null;
//!   3. `abi_version == OJAS_EXTERNAL_PLUGIN_ABI_VERSION`;
//!   4. `struct_size == size_of::<ExternalPluginDescriptor>()`;
//!   5. `device_code == DEVICE_CUDA`;
//!   6. `symbol_checksum == external_plugin_symbol_checksum()`;
//!   7. `create_provider` and `free_error` callbacks are non-null.
//! - Any mismatch fails closed with a typed [`PluginLoadError`], closes the
//!   dynamic library handle, and leaves [`DEVICE_CUDA`] unregistered so it
//!   continues to return [`crate::CUDA_REFUSED`].

use std::ffi::{c_char, c_void, CStr, CString};
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use crate::external::{register_external_device_provider, ExternalDeviceProvider};
use crate::load::DEVICE_CUDA;

/// Current version of the external device provider C-ABI plugin descriptor.
pub const OJAS_EXTERNAL_PLUGIN_ABI_VERSION: u32 = 1;

/// Symbol exported by every external device provider `cdylib`.
///
/// Signature: `extern "C" fn() -> *const ExternalPluginDescriptor`.
pub const OJAS_EXTERNAL_PLUGIN_ENTRY_SYMBOL: &str = "ojas_external_device_plugin_v1";

/// Environment variable overriding the path to the CUDA provider shared library.
///
/// When set and non-empty, the loader attempts to load from this exact path and
/// treats a missing file as a hard error.
pub const CUDA_PROVIDER_PATH_ENV: &str = "OJAS_CUDA_PROVIDER_PATH";

/// Default shared library filename searched on the platform dynamic linker path.
#[cfg(target_os = "macos")]
pub const CUDA_PROVIDER_LIB_NAME: &str = "libojas_cuda_provider.dylib";

/// Default shared library filename searched on the platform dynamic linker path.
#[cfg(not(target_os = "macos"))]
pub const CUDA_PROVIDER_LIB_NAME: &str = "libojas_cuda_provider.so";

/// Factory callback exported in [`ExternalPluginDescriptor::create_provider`].
///
/// On success returns `0` and writes a heap-allocated
/// `Box<Arc<dyn ExternalDeviceProvider>>` (cast to `*mut c_void`) into
/// `*out_provider`. On failure returns a non-zero status code and optionally
/// writes a NUL-terminated UTF-8 error string into `*out_err` (freed via
/// [`ExternalPluginDescriptor::free_error`]).
///
/// Implementations MUST catch all Rust panics before returning across
/// `extern "C"`.
pub type CreateProviderFn =
    unsafe extern "C" fn(out_provider: *mut *mut c_void, out_err: *mut *mut c_char) -> i32;

/// Destructor callback for error strings returned by [`CreateProviderFn`].
pub type FreeErrorFn = unsafe extern "C" fn(err: *mut c_char);

/// Versioned C-ABI descriptor returned by [`OJAS_EXTERNAL_PLUGIN_ENTRY_SYMBOL`].
#[repr(C)]
pub struct ExternalPluginDescriptor {
    /// Must equal [`OJAS_EXTERNAL_PLUGIN_ABI_VERSION`].
    pub abi_version: u32,
    /// Must equal [`DEVICE_CUDA`].
    pub device_code: u32,
    /// Must equal `std::mem::size_of::<ExternalPluginDescriptor>()`.
    pub struct_size: usize,
    /// Must equal [`external_plugin_symbol_checksum()`].
    pub symbol_checksum: u64,
    /// Factory creating the [`ExternalDeviceProvider`] instance.
    pub create_provider: Option<CreateProviderFn>,
    /// Frees error strings allocated by `create_provider`.
    pub free_error: Option<FreeErrorFn>,
}

const fn fnv1a64_update(mut hash: u64, bytes: &[u8]) -> u64 {
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(0x100000001b3);
        i += 1;
    }
    hash
}

/// Deterministic ABI & symbol checksum verified by both the host loader and
/// every external device provider `cdylib`.
pub const fn external_plugin_symbol_checksum() -> u64 {
    let h = 0xcbf29ce484222325u64;
    let h = fnv1a64_update(h, &OJAS_EXTERNAL_PLUGIN_ABI_VERSION.to_le_bytes());
    let h = fnv1a64_update(h, OJAS_EXTERNAL_PLUGIN_ENTRY_SYMBOL.as_bytes());
    let h = fnv1a64_update(h, b"|create_provider|free_error|");
    let h = fnv1a64_update(h, &DEVICE_CUDA.to_le_bytes());
    let h = fnv1a64_update(
        h,
        &std::mem::size_of::<ExternalPluginDescriptor>().to_le_bytes(),
    );
    fnv1a64_update(
        h,
        &std::mem::size_of::<Box<Arc<dyn ExternalDeviceProvider>>>().to_le_bytes(),
    )
}

/// Typed failure returned when loading or validating an external device plugin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PluginLoadError {
    /// Dynamic library loading is not supported on this platform.
    UnsupportedPlatform,
    /// The path contains an interior NUL byte.
    InvalidPath(String),
    /// `dlopen` failed to open the shared library.
    OpenFailed {
        /// Shared library path or name passed to `dlopen`.
        path: String,
        /// Dynamic linker error message.
        detail: String,
    },
    /// `dlsym` could not find [`OJAS_EXTERNAL_PLUGIN_ENTRY_SYMBOL`].
    MissingSymbol {
        /// Shared library path or name.
        path: String,
        /// Missing exported symbol name.
        symbol: &'static str,
    },
    /// Entry symbol returned a null [`ExternalPluginDescriptor`] pointer.
    NullDescriptor {
        /// Shared library path or name.
        path: String,
    },
    /// Descriptor `abi_version` does not match [`OJAS_EXTERNAL_PLUGIN_ABI_VERSION`].
    AbiVersionMismatch {
        /// Shared library path or name.
        path: String,
        /// Expected ABI version.
        expected: u32,
        /// ABI version reported by the plugin.
        found: u32,
    },
    /// Descriptor `struct_size` does not match `size_of::<ExternalPluginDescriptor>()`.
    StructSizeMismatch {
        /// Shared library path or name.
        path: String,
        /// Expected descriptor byte size.
        expected: usize,
        /// Descriptor byte size reported by the plugin.
        found: usize,
    },
    /// Descriptor `device_code` does not match [`DEVICE_CUDA`].
    DeviceCodeMismatch {
        /// Shared library path or name.
        path: String,
        /// Expected device code.
        expected: u32,
        /// Device code reported by the plugin.
        found: u32,
    },
    /// Descriptor `symbol_checksum` does not match [`external_plugin_symbol_checksum()`].
    ChecksumMismatch {
        /// Shared library path or name.
        path: String,
        /// Expected ABI/symbol checksum.
        expected: u64,
        /// Checksum reported by the plugin.
        found: u64,
    },
    /// A required callback pointer in the descriptor is null.
    MissingCallback {
        /// Shared library path or name.
        path: String,
        /// Name of the null callback field.
        callback: &'static str,
    },
    /// The plugin's `create_provider` factory returned a non-zero code or null pointer.
    ProviderInitFailed {
        /// Shared library path or name.
        path: String,
        /// Non-zero status code returned by `create_provider`.
        code: i32,
        /// Error diagnostic returned by the plugin.
        detail: String,
    },
    /// Registering the created provider in `ojas-capi` failed.
    RegistrationFailed {
        /// Shared library path or name.
        path: String,
        /// Registration error diagnostic.
        detail: String,
    },
}

impl fmt::Display for PluginLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PluginLoadError::UnsupportedPlatform => {
                write!(f, "cuda plugin: dynamic loading is unsupported on this OS")
            }
            PluginLoadError::InvalidPath(p) => {
                write!(f, "cuda plugin: invalid path {p:?}")
            }
            PluginLoadError::OpenFailed { path, detail } => {
                write!(f, "cuda plugin: failed to load {path}: {detail}")
            }
            PluginLoadError::MissingSymbol { path, symbol } => {
                write!(f, "cuda plugin: {path} does not export {symbol}")
            }
            PluginLoadError::NullDescriptor { path } => {
                write!(f, "cuda plugin: {path} returned a null plugin descriptor")
            }
            PluginLoadError::AbiVersionMismatch {
                path,
                expected,
                found,
            } => write!(
                f,
                "cuda plugin: {path} ABI version mismatch (expected {expected}, found {found})"
            ),
            PluginLoadError::StructSizeMismatch {
                path,
                expected,
                found,
            } => write!(
                f,
                "cuda plugin: {path} descriptor size mismatch (expected {expected}, found {found})"
            ),
            PluginLoadError::DeviceCodeMismatch {
                path,
                expected,
                found,
            } => write!(
                f,
                "cuda plugin: {path} device code mismatch (expected {expected}, found {found})"
            ),
            PluginLoadError::ChecksumMismatch {
                path,
                expected,
                found,
            } => write!(
                f,
                "cuda plugin: {path} symbol checksum mismatch (expected {expected:#018x}, found {found:#018x})"
            ),
            PluginLoadError::MissingCallback { path, callback } => {
                write!(f, "cuda plugin: {path} descriptor missing {callback}")
            }
            PluginLoadError::ProviderInitFailed { path, code, detail } => write!(
                f,
                "cuda plugin: {path} provider init failed (code {code}): {detail}"
            ),
            PluginLoadError::RegistrationFailed { path, detail } => {
                write!(f, "cuda plugin: {path} registration failed: {detail}")
            }
        }
    }
}

impl std::error::Error for PluginLoadError {}

/// Validate a descriptor's ABI fields before invoking any plugin callback.
pub fn validate_descriptor(
    path: &str,
    desc: &ExternalPluginDescriptor,
) -> Result<(CreateProviderFn, FreeErrorFn), PluginLoadError> {
    if desc.abi_version != OJAS_EXTERNAL_PLUGIN_ABI_VERSION {
        return Err(PluginLoadError::AbiVersionMismatch {
            path: path.to_string(),
            expected: OJAS_EXTERNAL_PLUGIN_ABI_VERSION,
            found: desc.abi_version,
        });
    }
    let expected_size = std::mem::size_of::<ExternalPluginDescriptor>();
    if desc.struct_size != expected_size {
        return Err(PluginLoadError::StructSizeMismatch {
            path: path.to_string(),
            expected: expected_size,
            found: desc.struct_size,
        });
    }
    if desc.device_code != DEVICE_CUDA {
        return Err(PluginLoadError::DeviceCodeMismatch {
            path: path.to_string(),
            expected: DEVICE_CUDA,
            found: desc.device_code,
        });
    }
    let expected_checksum = external_plugin_symbol_checksum();
    if desc.symbol_checksum != expected_checksum {
        return Err(PluginLoadError::ChecksumMismatch {
            path: path.to_string(),
            expected: expected_checksum,
            found: desc.symbol_checksum,
        });
    }
    let create_provider = desc
        .create_provider
        .ok_or_else(|| PluginLoadError::MissingCallback {
            path: path.to_string(),
            callback: "create_provider",
        })?;
    let free_error = desc
        .free_error
        .ok_or_else(|| PluginLoadError::MissingCallback {
            path: path.to_string(),
            callback: "free_error",
        })?;
    Ok((create_provider, free_error))
}

#[cfg(unix)]
#[allow(unsafe_code)]
mod dl {
    use super::*;
    use std::ffi::c_int;

    const RTLD_NOW: c_int = 0x2;
    #[cfg(target_os = "macos")]
    const RTLD_LOCAL: c_int = 0x4;
    #[cfg(not(target_os = "macos"))]
    const RTLD_LOCAL: c_int = 0x0;

    extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlerror() -> *const c_char;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    pub(super) struct LibraryHandle {
        raw: *mut c_void,
    }

    impl LibraryHandle {
        pub(super) fn open(c_path: &CStr) -> Result<Self, String> {
            // SAFETY: `c_path` is a valid NUL-terminated C string; `RTLD_NOW | RTLD_LOCAL`
            // resolves symbols eagerly without polluting the global symbol table.
            let raw = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if raw.is_null() {
                // SAFETY: `dlerror()` returns either null or a valid NUL-terminated string
                // describing the last dynamic linker error on this thread.
                let err_ptr = unsafe { dlerror() };
                let detail = if err_ptr.is_null() {
                    "dlopen returned null without error detail".to_string()
                } else {
                    // SAFETY: `err_ptr` is non-null and NUL-terminated per POSIX `dlerror`.
                    unsafe { CStr::from_ptr(err_ptr) }
                        .to_string_lossy()
                        .into_owned()
                };
                return Err(detail);
            }
            Ok(Self { raw })
        }

        pub(super) fn symbol(&self, c_sym: &CStr) -> Option<*mut c_void> {
            // SAFETY: `self.raw` is a live `dlopen` handle and `c_sym` is NUL-terminated.
            let sym = unsafe { dlsym(self.raw, c_sym.as_ptr()) };
            if sym.is_null() {
                None
            } else {
                Some(sym)
            }
        }

        /// Intentionally keep the shared library mapped for the lifetime of the
        /// process once a provider is registered, so vtables and code pages
        /// referenced by active `Arc<dyn ExternalDeviceProvider>` or `Backend`
        /// instances can never be unmapped.
        pub(super) fn leak(mut self) {
            self.raw = std::ptr::null_mut();
        }
    }

    impl Drop for LibraryHandle {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                // SAFETY: `self.raw` is a live handle that was never leaked (validation
                // or registration failed, so no live provider references it).
                unsafe {
                    let _ = dlclose(self.raw);
                }
            }
        }
    }

    pub(super) fn load_and_register(path_str: &str) -> Result<(), PluginLoadError> {
        let c_path = CString::new(path_str)
            .map_err(|_| PluginLoadError::InvalidPath(path_str.to_string()))?;
        let handle =
            LibraryHandle::open(&c_path).map_err(|detail| PluginLoadError::OpenFailed {
                path: path_str.to_string(),
                detail,
            })?;
        let c_sym = CString::new(OJAS_EXTERNAL_PLUGIN_ENTRY_SYMBOL)
            .expect("entry symbol constant contains no interior NUL");
        let sym_ptr = handle
            .symbol(&c_sym)
            .ok_or_else(|| PluginLoadError::MissingSymbol {
                path: path_str.to_string(),
                symbol: OJAS_EXTERNAL_PLUGIN_ENTRY_SYMBOL,
            })?;

        type EntryFn = unsafe extern "C" fn() -> *const ExternalPluginDescriptor;
        // SAFETY: `sym_ptr` was resolved for `OJAS_EXTERNAL_PLUGIN_ENTRY_SYMBOL`, whose
        // documented C-ABI signature is `extern "C" fn() -> *const ExternalPluginDescriptor`.
        let entry: EntryFn = unsafe { std::mem::transmute(sym_ptr) };
        // SAFETY: Calling the versioned descriptor getter exported by the plugin.
        let desc_ptr = unsafe { entry() };
        if desc_ptr.is_null() {
            return Err(PluginLoadError::NullDescriptor {
                path: path_str.to_string(),
            });
        }
        // SAFETY: Plugin guarantees the returned descriptor pointer is valid and static
        // for the lifetime of the loaded library.
        let desc = unsafe { &*desc_ptr };
        let (create_provider, free_error) = validate_descriptor(path_str, desc)?;

        let mut out_provider: *mut c_void = std::ptr::null_mut();
        let mut out_err: *mut c_char = std::ptr::null_mut();
        // SAFETY: Both out-pointers are valid writable stack locations; `create_provider`
        // was validated against ABI version, struct size, device code, and checksum.
        let rc = unsafe { create_provider(&mut out_provider, &mut out_err) };
        if rc != 0 || out_provider.is_null() {
            let detail = if out_err.is_null() {
                if rc == 0 {
                    "create_provider returned null provider pointer".to_string()
                } else {
                    "create_provider returned error without message".to_string()
                }
            } else {
                // SAFETY: Plugin allocated a NUL-terminated error string and provided
                // `free_error` to release it.
                let msg = unsafe { CStr::from_ptr(out_err) }
                    .to_string_lossy()
                    .into_owned();
                // SAFETY: `out_err` was allocated by `create_provider` in the same plugin.
                unsafe { free_error(out_err) };
                msg
            };
            return Err(PluginLoadError::ProviderInitFailed {
                path: path_str.to_string(),
                code: rc,
                detail,
            });
        }

        // SAFETY: `create_provider` succeeded under matching ABI version and checksum and
        // transferred ownership of `Box<Arc<dyn ExternalDeviceProvider>>` cast to `*mut c_void`.
        let boxed_provider: Box<Arc<dyn ExternalDeviceProvider>> =
            unsafe { Box::from_raw(out_provider.cast::<Arc<dyn ExternalDeviceProvider>>()) };
        let provider = *boxed_provider;

        if let Err(detail) = register_external_device_provider(DEVICE_CUDA, provider) {
            return Err(PluginLoadError::RegistrationFailed {
                path: path_str.to_string(),
                detail,
            });
        }

        // Keep the library mapped for the process lifetime so vtables stay valid.
        handle.leak();
        Ok(())
    }
}

/// Load, validate, and register a CUDA provider plugin from an explicit path or
/// dynamic linker soname.
///
/// Fails closed on any ABI, checksum, symbol, or initialization error and
/// leaves [`DEVICE_CUDA`] unregistered.
pub fn load_cuda_plugin_from_path(path: &Path) -> Result<(), PluginLoadError> {
    let path_str = path.to_string_lossy();
    load_cuda_plugin_by_name(&path_str)
}

fn load_cuda_plugin_by_name(name: &str) -> Result<(), PluginLoadError> {
    #[cfg(unix)]
    {
        dl::load_and_register(name)
    }
    #[cfg(not(unix))]
    {
        let _ = name;
        Err(PluginLoadError::UnsupportedPlatform)
    }
}

/// Attempt dynamic CUDA provider discovery at engine initialization time.
///
/// - If [`CUDA_PROVIDER_PATH_ENV`] is set and non-empty, loads that exact path
///   and propagates any error (including missing file) so misconfigured hosts
///   fail closed.
/// - Otherwise probes [`CUDA_PROVIDER_LIB_NAME`] via the platform dynamic
///   linker:
///   - If the library is not present on the host (`OpenFailed`), returns
///     `Ok(false)` so CPU-only nodes initialize cleanly and continue returning
///     [`crate::CUDA_REFUSED`] for [`DEVICE_CUDA`].
///   - If the library IS present and passes ABI verification, registers it and
///     returns `Ok(true)`.
///   - If the library IS present but fails ABI verification or initialization,
///     leaves [`DEVICE_CUDA`] unregistered and returns `Err(...)`.
pub fn try_load_default_cuda_plugin() -> Result<bool, PluginLoadError> {
    if crate::external::has_external_provider(DEVICE_CUDA) {
        return Ok(true);
    }
    if let Ok(explicit) = std::env::var(CUDA_PROVIDER_PATH_ENV) {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            load_cuda_plugin_by_name(trimmed)?;
            return Ok(true);
        }
    }
    match load_cuda_plugin_by_name(CUDA_PROVIDER_LIB_NAME) {
        Ok(()) => Ok(true),
        Err(PluginLoadError::OpenFailed { .. } | PluginLoadError::UnsupportedPlatform) => Ok(false),
        Err(other) => Err(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::external::{has_external_provider, unregister_external_device_provider};
    use std::path::PathBuf;
    use std::process::Command;

    #[allow(unsafe_code)]
    unsafe extern "C" fn dummy_create(_out: *mut *mut c_void, _err: *mut *mut c_char) -> i32 {
        -1
    }

    #[allow(unsafe_code)]
    unsafe extern "C" fn dummy_free(_err: *mut c_char) {}

    fn valid_descriptor() -> ExternalPluginDescriptor {
        ExternalPluginDescriptor {
            abi_version: OJAS_EXTERNAL_PLUGIN_ABI_VERSION,
            device_code: DEVICE_CUDA,
            struct_size: std::mem::size_of::<ExternalPluginDescriptor>(),
            symbol_checksum: external_plugin_symbol_checksum(),
            create_provider: Some(dummy_create),
            free_error: Some(dummy_free),
        }
    }

    #[test]
    fn descriptor_validation_rejects_abi_size_device_checksum_and_null_callbacks() {
        assert!(validate_descriptor("ok.so", &valid_descriptor()).is_ok());

        let mut bad_abi = valid_descriptor();
        bad_abi.abi_version = OJAS_EXTERNAL_PLUGIN_ABI_VERSION + 1;
        assert!(matches!(
            validate_descriptor("bad_abi.so", &bad_abi),
            Err(PluginLoadError::AbiVersionMismatch { .. })
        ));

        let mut bad_size = valid_descriptor();
        bad_size.struct_size = 8;
        assert!(matches!(
            validate_descriptor("bad_size.so", &bad_size),
            Err(PluginLoadError::StructSizeMismatch { .. })
        ));

        let mut bad_dev = valid_descriptor();
        bad_dev.device_code = 0;
        assert!(matches!(
            validate_descriptor("bad_dev.so", &bad_dev),
            Err(PluginLoadError::DeviceCodeMismatch { .. })
        ));

        let mut bad_sum = valid_descriptor();
        bad_sum.symbol_checksum ^= 1;
        assert!(matches!(
            validate_descriptor("bad_sum.so", &bad_sum),
            Err(PluginLoadError::ChecksumMismatch { .. })
        ));

        let mut no_create = valid_descriptor();
        no_create.create_provider = None;
        assert!(matches!(
            validate_descriptor("no_create.so", &no_create),
            Err(PluginLoadError::MissingCallback {
                callback: "create_provider",
                ..
            })
        ));

        let mut no_free = valid_descriptor();
        no_free.free_error = None;
        assert!(matches!(
            validate_descriptor("no_free.so", &no_free),
            Err(PluginLoadError::MissingCallback {
                callback: "free_error",
                ..
            })
        ));
    }

    #[test]
    fn missing_plugin_path_fails_closed_with_open_failed() {
        let _ = unregister_external_device_provider(DEVICE_CUDA);
        let err = load_cuda_plugin_from_path(Path::new("/nonexistent/libojas_cuda_provider.so"))
            .unwrap_err();
        assert!(matches!(err, PluginLoadError::OpenFailed { .. }), "{err}");
        assert!(!has_external_provider(DEVICE_CUDA));
    }

    #[cfg(unix)]
    fn build_temp_cdylib(name: &str, src: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ojas_capi_plugin_test_{}_{}",
            std::process::id(),
            name
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let rs_path = dir.join(format!("{name}.rs"));
        let ext = if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        };
        let so_path = dir.join(format!("lib{name}.{ext}"));
        std::fs::write(&rs_path, src).unwrap();
        let out = Command::new("rustc")
            .args(["--crate-type=cdylib", "--edition=2021", "-o"])
            .arg(&so_path)
            .arg(&rs_path)
            .output()
            .expect("invoke rustc to build test cdylib");
        assert!(
            out.status.success(),
            "rustc failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        so_path
    }

    #[cfg(unix)]
    #[test]
    fn dlopen_rejects_incompatible_abi_version_and_leaves_cuda_refused() {
        let _ = unregister_external_device_provider(DEVICE_CUDA);
        let src = format!(
            r#"
            use std::ffi::{{c_char, c_void}};
            #[repr(C)]
            pub struct Desc {{
                pub abi_version: u32,
                pub device_code: u32,
                pub struct_size: usize,
                pub symbol_checksum: u64,
                pub create_provider: Option<unsafe extern "C" fn(*mut *mut c_void, *mut *mut c_char) -> i32>,
                pub free_error: Option<unsafe extern "C" fn(*mut c_char)>,
            }}
            unsafe extern "C" fn create(_: *mut *mut c_void, _: *mut *mut c_char) -> i32 {{ -1 }}
            unsafe extern "C" fn free_err(_: *mut c_char) {{}}
            static DESC: Desc = Desc {{
                abi_version: 999,
                device_code: {DEVICE_CUDA},
                struct_size: std::mem::size_of::<Desc>(),
                symbol_checksum: {checksum:#x},
                create_provider: Some(create),
                free_error: Some(free_err),
            }};
            #[no_mangle]
            pub extern "C" fn ojas_external_device_plugin_v1() -> *const Desc {{
                &DESC
            }}
            "#,
            checksum = external_plugin_symbol_checksum(),
        );
        let so = build_temp_cdylib("bad_abi_plugin", &src);
        let err = load_cuda_plugin_from_path(&so).unwrap_err();
        assert!(
            matches!(
                err,
                PluginLoadError::AbiVersionMismatch {
                    expected: OJAS_EXTERNAL_PLUGIN_ABI_VERSION,
                    found: 999,
                    ..
                }
            ),
            "{err}"
        );
        assert!(
            !has_external_provider(DEVICE_CUDA),
            "incompatible plugin must not register DEVICE_CUDA"
        );
        let _ = std::fs::remove_dir_all(so.parent().unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn dlopen_catches_plugin_factory_panic_and_leaves_cuda_refused() {
        let _ = unregister_external_device_provider(DEVICE_CUDA);
        let src = format!(
            r#"
            use std::ffi::{{c_char, c_void, CString}};
            #[repr(C)]
            pub struct Desc {{
                pub abi_version: u32,
                pub device_code: u32,
                pub struct_size: usize,
                pub symbol_checksum: u64,
                pub create_provider: Option<unsafe extern "C" fn(*mut *mut c_void, *mut *mut c_char) -> i32>,
                pub free_error: Option<unsafe extern "C" fn(*mut c_char)>,
            }}
            unsafe extern "C" fn create(_out: *mut *mut c_void, out_err: *mut *mut c_char) -> i32 {{
                let res = std::panic::catch_unwind(|| {{
                    panic!("simulated plugin factory panic");
                }});
                if res.is_err() {{
                    if !out_err.is_null() {{
                        if let Ok(msg) = CString::new("plugin panicked during init") {{
                            *out_err = msg.into_raw();
                        }}
                    }}
                    return -2;
                }}
                0
            }}
            unsafe extern "C" fn free_err(err: *mut c_char) {{
                if !err.is_null() {{
                    let _ = CString::from_raw(err);
                }}
            }}
            static DESC: Desc = Desc {{
                abi_version: {abi},
                device_code: {DEVICE_CUDA},
                struct_size: std::mem::size_of::<Desc>(),
                symbol_checksum: {checksum:#x},
                create_provider: Some(create),
                free_error: Some(free_err),
            }};
            #[no_mangle]
            pub extern "C" fn ojas_external_device_plugin_v1() -> *const Desc {{
                &DESC
            }}
            "#,
            abi = OJAS_EXTERNAL_PLUGIN_ABI_VERSION,
            checksum = external_plugin_symbol_checksum(),
        );
        let so = build_temp_cdylib("panic_plugin", &src);
        let err = load_cuda_plugin_from_path(&so).unwrap_err();
        assert!(
            matches!(
                err,
                PluginLoadError::ProviderInitFailed {
                    code: -2,
                    ref detail,
                    ..
                } if detail.contains("panicked")
            ),
            "{err}"
        );
        assert!(!has_external_provider(DEVICE_CUDA));
        let _ = std::fs::remove_dir_all(so.parent().unwrap());
    }
}
