//! Dynamic CUDA plugin contract, verified loader, and `Backend` proxy.
//!
//! This module defines the narrow, versioned C ABI contract between `ojas-capi`
//! (linked into `libgusset.a`) and an out-of-tree backend plugin shared library
//! (such as `libojas_cuda.so` / `libojas_cuda.dylib`), keeping `ojas` free of
//! any compile-time dependency on `ojas-cuda` and keeping this crate
//! `#![forbid(unsafe_code)]`.
//!
//! # Security & Gusset ABI rules
//!
//! - Every plugin path is resolved relative to the configured plugin root
//!   ([`set_plugin_root`]) using [`crate::load::resolve_under_root`], opened
//!   once with `O_NOFOLLOW` ([`ojas_io::open_nofollow`]), and checked with
//!   `crate::load::confirm_open_identity` before the dynamic loader opens the
//!   verified descriptor path.
//! - Only `#[repr(C)]` structs, fixed-width integers, and explicit `(ptr, len)`
//!   byte buffers cross the `dlopen` boundary — never Rust-layout types.
//! - The handshake verifies [`PLUGIN_ABI_VERSION`], `size_of` / `align_of` of
//!   [`PluginInfo`] and [`PluginMemory`], named field offsets and sizes for
//!   every field of both [`PluginInfo`] and [`PluginMemory`] via
//!   [`SYM_PLUGIN_ABI_FIELDS`], `device_code == DEVICE_CUDA`,
//!   [`PLUGIN_CONTRACT_HASH`], and valid UTF-8 plugin metadata (`plugin_name`
//!   and `ojas_pin`).
//! - **Non-unwinding C ABI contract**: every exported plugin entry point MUST
//!   catch panics internally and return [`PLUGIN_ERR_PANIC`] (or abort on
//!   foreign unwind) and MUST NEVER unwind across `extern "C"`. As
//!   defense-in-depth, the host loader in `ojas-gusset-engine` wraps all
//!   dynamic symbol invocations with `std::panic::catch_unwind`, mapping any
//!   trapped panic to [`PLUGIN_ERR_PANIC`].
//! - Validated plugin handles are cached by file identity `(dev, ino)` so
//!   repeated loads reuse the handle without re-running `dlopen`.
//! - Memory accounting charges `ojas-capi`'s [`Budget`] once per live device
//!   tensor (via `PluginDeviceBuffer`'s reservation) and feeds
//!   [`PluginMemory`] into [`ojas_device::ResourcePlan::derive`] without
//!   double-counting.

use std::any::Any;
use std::collections::HashMap;
use std::fs::File;
use std::mem::{align_of, size_of};
use std::os::fd::AsRawFd;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, RwLock, Weak};

use ojas_core::{
    AdamWConfig, AffineSpec, BackendCapabilities, BackendCore, BackendFloat, BackendId, BackendInt,
    BackendModule, BackendOptim, Budget, CeChunk, CeGrads, DType, DeviceBuffer, LinearCe,
    MuonNs5Config, Ns5Precision, Numerics, OjasError, PerHeadGateGrad, Tensor, ValueResidualGrad,
};
use ojas_device::{Device, DeviceError, MemoryArchitecture, MemoryReport};

use crate::external::ExternalMemory;
use crate::load::{confirm_open_identity, resolve_under_root, DEVICE_CUDA};

// ---------------------------------------------------------------------------
// Versioned C ABI contract (shared identically by ojas-capi and ojas-cuda)
// ---------------------------------------------------------------------------

/// Current version of the Gusset-governed dynamic plugin C ABI.
pub const PLUGIN_ABI_VERSION: u32 = 2;

/// Fixed 32-byte contract digest covering ABI version, `#[repr(C)]` struct
/// layouts, named field offsets, error codes, and the backend op dispatch wire
/// format.
///
/// Both `ojas-capi` and `ojas-cuda` compile in this exact digest; any mismatch
/// is refused at handshake before any session is created.
pub const PLUGIN_CONTRACT_HASH: [u8; 32] = *b"ojas-cuda-plugin-abi-v2:20261218";

/// Capability bit: plugin supports bf16 operands (`BackendCore::bf16_operands`).
pub const PLUGIN_CAP_BF16_OPERANDS: u64 = 1 << 0;
/// Capability bit: plugin supports training ops (forward, backward, optimizers).
pub const PLUGIN_CAP_TRAINING: u64 = 1 << 1;
/// Capability bit: plugin supports cached inference (`kv_cache_write`,
/// `cached_attention_forward`, `argmax_rows`, `topk_rows`).
pub const PLUGIN_CAP_CACHED_INFERENCE: u64 = 1 << 2;

/// Exported C ABI symbol name for querying plugin metadata.
pub const SYM_PLUGIN_INFO: &str = "ojas_plugin_info";
/// Exported C ABI symbol name for querying named field offsets and sizes of
/// [`PluginInfo`] and [`PluginMemory`].
pub const SYM_PLUGIN_ABI_FIELDS: &str = "ojas_plugin_abi_fields";
/// Exported C ABI symbol name for opening a plugin backend session.
pub const SYM_PLUGIN_OPEN: &str = "ojas_plugin_open";
/// Exported C ABI symbol name for updating a session's memory budget.
pub const SYM_PLUGIN_REBUDGET: &str = "ojas_plugin_rebudget";
/// Exported C ABI symbol name for closing a plugin backend session.
pub const SYM_PLUGIN_CLOSE: &str = "ojas_plugin_close";
/// Exported C ABI symbol name for probing device memory.
pub const SYM_PLUGIN_MEMORY_PROBE: &str = "ojas_plugin_memory_probe";
/// Exported C ABI symbol name for uploading a host tensor to the device.
pub const SYM_PLUGIN_TENSOR_UPLOAD: &str = "ojas_plugin_tensor_upload";
/// Exported C ABI symbol name for downloading a device tensor to the host.
pub const SYM_PLUGIN_TENSOR_DOWNLOAD: &str = "ojas_plugin_tensor_download";
/// Exported C ABI symbol name for freeing a device tensor handle.
pub const SYM_PLUGIN_TENSOR_FREE: &str = "ojas_plugin_tensor_free";
/// Exported C ABI symbol name for dispatching a backend operation.
pub const SYM_PLUGIN_DISPATCH: &str = "ojas_plugin_dispatch";

/// Status code indicating success.
pub const PLUGIN_OK: i32 = 0;
/// Generic unclassified plugin error.
pub const PLUGIN_ERR_GENERIC: i32 = -1;
/// Plugin panicked across the FFI boundary.
pub const PLUGIN_ERR_PANIC: i32 = -2;
/// Invalid argument passed to a plugin entry point.
pub const PLUGIN_ERR_BAD_ARG: i32 = -3;
/// Caller-provided output buffer was too small.
pub const PLUGIN_ERR_BUFFER_TOO_SMALL: i32 = -4;

/// No compatible CUDA device is available.
pub const PLUGIN_ERR_NO_DEVICE: i32 = -10;
/// Plugin was built without CUDA runtime support.
pub const PLUGIN_ERR_NOT_COMPILED: i32 = -11;
/// Device or driver configuration is unsupported.
pub const PLUGIN_ERR_DEVICE_UNSUPPORTED: i32 = -12;
/// Device memory capacity was exceeded while opening or allocating.
pub const PLUGIN_ERR_DEVICE_CAPACITY: i32 = -13;

/// Session memory budget was exceeded (`OjasError::CapacityExceeded`).
pub const PLUGIN_ERR_OJAS_CAPACITY: i32 = -20;
/// Non-finite value detected during execution (`OjasError::NonFinite`).
pub const PLUGIN_ERR_OJAS_NONFINITE: i32 = -21;
/// Operation is unsupported by the plugin (`OjasError::Unsupported`).
pub const PLUGIN_ERR_OJAS_UNSUPPORTED: i32 = -22;
/// Tensor shape mismatch (`OjasError::Shape`).
pub const PLUGIN_ERR_OJAS_SHAPE: i32 = -23;
/// Tensor dtype mismatch (`OjasError::Dtype`).
pub const PLUGIN_ERR_OJAS_DTYPE: i32 = -24;
/// Index or parameter out of range (`OjasError::OutOfRange`).
pub const PLUGIN_ERR_OJAS_OUT_OF_RANGE: i32 = -25;
/// Device was lost during execution (`OjasError::DeviceLost`).
pub const PLUGIN_ERR_OJAS_DEVICE_LOST: i32 = -26;
/// Synchronization timed out (`OjasError::WaitTimeout`).
pub const PLUGIN_ERR_OJAS_WAIT_TIMEOUT: i32 = -27;
/// Backend session is poisoned (`OjasError::Poisoned`).
pub const PLUGIN_ERR_OJAS_POISONED: i32 = -28;
/// Backend-specific runtime error (`OjasError::Backend`).
pub const PLUGIN_ERR_OJAS_BACKEND: i32 = -29;
/// Tensor placement mismatch (`OjasError::Placement`).
pub const PLUGIN_ERR_OJAS_PLACEMENT: i32 = -30;
/// Attention head dimension is unsupported (`OjasError::Unsupported`).
pub const PLUGIN_ERR_OJAS_UNSUPPORTED_HEAD_DIM: i32 = -31;

/// `PluginMemory::known_mask` bit indicating `memory_bytes` is populated.
pub const MEM_KNOWN_TOTAL: u32 = 1 << 0;
/// `PluginMemory::known_mask` bit indicating `resident_bytes` is populated.
pub const MEM_KNOWN_RESIDENT: u32 = 1 << 1;
/// `PluginMemory::known_mask` bit indicating `pool_cache_bytes` is populated.
pub const MEM_KNOWN_POOL_CACHE: u32 = 1 << 2;

/// `PluginMemory::device_kind` value for CPU.
pub const PLUGIN_DEVICE_CPU: u32 = 0;
/// `PluginMemory::device_kind` value for Metal.
pub const PLUGIN_DEVICE_METAL: u32 = 1;
/// `PluginMemory::device_kind` value for Vulkan.
pub const PLUGIN_DEVICE_VULKAN: u32 = 2;
/// `PluginMemory::device_kind` value for CUDA.
pub const PLUGIN_DEVICE_CUDA: u32 = 3;
/// `PluginMemory::device_kind` value for HIP.
pub const PLUGIN_DEVICE_HIP: u32 = 4;

/// `PluginMemory::architecture` value for discrete GPU memory.
pub const PLUGIN_ARCH_DISCRETE: u32 = 0;
/// `PluginMemory::architecture` value for unified host/device memory.
pub const PLUGIN_ARCH_UNIFIED: u32 = 1;
/// `PluginMemory::architecture` value for unknown memory architecture.
pub const PLUGIN_ARCH_UNKNOWN: u32 = 2;

/// Metadata returned by `ojas_plugin_info`. Fixed-size `#[repr(C)]` layout
/// with no raw pointers so it can be copied safely across `dlopen`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PluginInfo {
    /// Plugin C ABI version (must equal [`PLUGIN_ABI_VERSION`]).
    pub abi_version: u32,
    /// `size_of::<PluginInfo>()` as compiled by the plugin.
    pub struct_size: u32,
    /// `align_of::<PluginInfo>()` as compiled by the plugin.
    pub struct_align: u32,
    /// Target `ojas-capi` device code (e.g. `DEVICE_CUDA = 5`).
    pub device_code: u32,
    /// Bitmask of `PLUGIN_CAP_*` capabilities advertised by the plugin.
    pub capabilities: u64,
    /// 32-byte contract digest (must equal [`PLUGIN_CONTRACT_HASH`]).
    pub contract_hash: [u8; 32],
    /// UTF-8 plugin name buffer (valid up to `plugin_name_len`).
    pub plugin_name: [u8; 64],
    /// Byte length of the UTF-8 plugin name in `plugin_name`.
    pub plugin_name_len: u32,
    /// UTF-8 `OJAS_PIN` commit/version string buffer (valid up to `ojas_pin_len`).
    pub ojas_pin: [u8; 64],
    /// Byte length of the UTF-8 pin string in `ojas_pin`.
    pub ojas_pin_len: u32,
}

impl Default for PluginInfo {
    fn default() -> Self {
        Self {
            abi_version: 0,
            struct_size: 0,
            struct_align: 0,
            device_code: 0,
            capabilities: 0,
            contract_hash: [0u8; 32],
            plugin_name: [0u8; 64],
            plugin_name_len: 0,
            ojas_pin: [0u8; 64],
            ojas_pin_len: 0,
        }
    }
}

/// Memory reading returned by `ojas_plugin_memory_probe`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PluginMemory {
    /// `size_of::<PluginMemory>()` as compiled by the plugin.
    pub struct_size: u32,
    /// `align_of::<PluginMemory>()` as compiled by the plugin.
    pub struct_align: u32,
    /// Device kind constant (`PLUGIN_DEVICE_*`).
    pub device_kind: u32,
    /// Memory architecture constant (`PLUGIN_ARCH_*`).
    pub architecture: u32,
    /// Bitmask of `MEM_KNOWN_*` indicating which byte fields are known.
    pub known_mask: u32,
    /// Reserved padding; must be zero.
    pub reserved: u32,
    /// Total device memory capacity in bytes.
    pub memory_bytes: u64,
    /// Currently resident bytes on the device.
    pub resident_bytes: u64,
    /// Bytes held in the plugin's allocator pool cache.
    pub pool_cache_bytes: u64,
    /// Host-side live bytes tracked by the plugin.
    pub host_live_bytes: u64,
}

impl PluginMemory {
    /// Validates layout and converts this C ABI snapshot into [`ExternalMemory`].
    pub fn to_external_memory(&self) -> Result<ExternalMemory, String> {
        if self.struct_size as usize != size_of::<PluginMemory>()
            || self.struct_align as usize != align_of::<PluginMemory>()
        {
            return Err(format!(
                "plugin memory layout mismatch: got ({}, {}), expected ({}, {})",
                self.struct_size,
                self.struct_align,
                size_of::<PluginMemory>(),
                align_of::<PluginMemory>()
            ));
        }
        let kind = match self.device_kind {
            PLUGIN_DEVICE_CPU => Device::Cpu,
            PLUGIN_DEVICE_METAL => Device::Metal,
            PLUGIN_DEVICE_VULKAN => Device::Vulkan,
            PLUGIN_DEVICE_CUDA => Device::Cuda,
            PLUGIN_DEVICE_HIP => Device::Hip,
            other => return Err(format!("plugin memory: unknown device kind {other}")),
        };
        let architecture = match self.architecture {
            PLUGIN_ARCH_DISCRETE => MemoryArchitecture::Discrete,
            PLUGIN_ARCH_UNIFIED => MemoryArchitecture::Unified,
            PLUGIN_ARCH_UNKNOWN => MemoryArchitecture::Unknown,
            other => return Err(format!("plugin memory: unknown architecture {other}")),
        };
        Ok(ExternalMemory {
            kind,
            memory_bytes: if self.known_mask & MEM_KNOWN_TOTAL != 0 {
                MemoryReport::Known(self.memory_bytes)
            } else {
                MemoryReport::Unknown
            },
            resident_bytes: if self.known_mask & MEM_KNOWN_RESIDENT != 0 {
                MemoryReport::Known(self.resident_bytes)
            } else {
                MemoryReport::Unknown
            },
            pool_cache_bytes: if self.known_mask & MEM_KNOWN_POOL_CACHE != 0 {
                MemoryReport::Known(self.pool_cache_bytes)
            } else {
                MemoryReport::Unknown
            },
            architecture,
        })
    }
}

/// Number of `#[repr(C)]` struct fields checked by [`SYM_PLUGIN_ABI_FIELDS`]:
/// 10 fields of [`PluginInfo`] followed by 10 fields of [`PluginMemory`].
pub const PLUGIN_ABI_FIELD_COUNT: usize = 20;

/// Ordered field names reported by [`SYM_PLUGIN_ABI_FIELDS`].
///
/// The first 10 entries describe [`PluginInfo`]; the last 10 describe
/// [`PluginMemory`]. Both host and plugin must agree on every byte offset and
/// byte size in this exact order before a plugin handle is cached or
/// activated.
pub const PLUGIN_ABI_FIELD_NAMES: [&str; PLUGIN_ABI_FIELD_COUNT] = [
    "PluginInfo.abi_version",
    "PluginInfo.struct_size",
    "PluginInfo.struct_align",
    "PluginInfo.device_code",
    "PluginInfo.capabilities",
    "PluginInfo.contract_hash",
    "PluginInfo.plugin_name",
    "PluginInfo.plugin_name_len",
    "PluginInfo.ojas_pin",
    "PluginInfo.ojas_pin_len",
    "PluginMemory.struct_size",
    "PluginMemory.struct_align",
    "PluginMemory.device_kind",
    "PluginMemory.architecture",
    "PluginMemory.known_mask",
    "PluginMemory.reserved",
    "PluginMemory.memory_bytes",
    "PluginMemory.resident_bytes",
    "PluginMemory.pool_cache_bytes",
    "PluginMemory.host_live_bytes",
];

/// Field offsets and byte sizes reported by a plugin's `ojas_plugin_abi_fields`
/// symbol for [`PluginInfo`] and [`PluginMemory`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PluginAbiFields {
    /// Total number of fields reported by the plugin.
    pub count: u32,
    /// Byte offset of each field in [`PLUGIN_ABI_FIELD_NAMES`] order.
    pub offsets: [u32; PLUGIN_ABI_FIELD_COUNT],
    /// Byte size of each field in [`PLUGIN_ABI_FIELD_NAMES`] order.
    pub sizes: [u32; PLUGIN_ABI_FIELD_COUNT],
}

/// Computes this host build's authoritative [`PluginAbiFields`] layout for
/// [`PluginInfo`] and [`PluginMemory`].
pub fn plugin_abi_field_layout() -> PluginAbiFields {
    macro_rules! field_entry {
        ($ty:ty, $field:ident, $fty:ty) => {{
            // Compile-time type pin so a silent type change fails to build.
            let _: fn(&$ty) -> &$fty = |s: &$ty| &s.$field;
            (
                std::mem::offset_of!($ty, $field) as u32,
                size_of::<$fty>() as u32,
            )
        }};
    }

    let entries: [(u32, u32); PLUGIN_ABI_FIELD_COUNT] = [
        field_entry!(PluginInfo, abi_version, u32),
        field_entry!(PluginInfo, struct_size, u32),
        field_entry!(PluginInfo, struct_align, u32),
        field_entry!(PluginInfo, device_code, u32),
        field_entry!(PluginInfo, capabilities, u64),
        field_entry!(PluginInfo, contract_hash, [u8; 32]),
        field_entry!(PluginInfo, plugin_name, [u8; 64]),
        field_entry!(PluginInfo, plugin_name_len, u32),
        field_entry!(PluginInfo, ojas_pin, [u8; 64]),
        field_entry!(PluginInfo, ojas_pin_len, u32),
        field_entry!(PluginMemory, struct_size, u32),
        field_entry!(PluginMemory, struct_align, u32),
        field_entry!(PluginMemory, device_kind, u32),
        field_entry!(PluginMemory, architecture, u32),
        field_entry!(PluginMemory, known_mask, u32),
        field_entry!(PluginMemory, reserved, u32),
        field_entry!(PluginMemory, memory_bytes, u64),
        field_entry!(PluginMemory, resident_bytes, u64),
        field_entry!(PluginMemory, pool_cache_bytes, u64),
        field_entry!(PluginMemory, host_live_bytes, u64),
    ];

    let mut offsets = [0u32; PLUGIN_ABI_FIELD_COUNT];
    let mut sizes = [0u32; PLUGIN_ABI_FIELD_COUNT];
    let mut i = 0;
    while i < PLUGIN_ABI_FIELD_COUNT {
        offsets[i] = entries[i].0;
        sizes[i] = entries[i].1;
        i += 1;
    }

    PluginAbiFields {
        count: PLUGIN_ABI_FIELD_COUNT as u32,
        offsets,
        sizes,
    }
}

/// Validates a plugin's reported [`PluginAbiFields`] against this build's
/// [`plugin_abi_field_layout`], catching swapped equal-width fields, padding
/// drift, and `PluginMemory` layout mismatches before any handle is cached or
/// activated.
pub fn validate_plugin_abi_fields(fields: &PluginAbiFields) -> Result<(), String> {
    if fields.count as usize != PLUGIN_ABI_FIELD_COUNT {
        return Err(format!(
            "cuda plugin ABI field count mismatch: plugin reports {}, expected {PLUGIN_ABI_FIELD_COUNT}",
            fields.count
        ));
    }
    let expected = plugin_abi_field_layout();
    for i in 0..PLUGIN_ABI_FIELD_COUNT {
        if fields.offsets[i] != expected.offsets[i] || fields.sizes[i] != expected.sizes[i] {
            return Err(format!(
                "cuda plugin ABI field mismatch for {}: plugin reports (offset {}, size {}), \
                 expected (offset {}, size {})",
                PLUGIN_ABI_FIELD_NAMES[i],
                fields.offsets[i],
                fields.sizes[i],
                expected.offsets[i],
                expected.sizes[i]
            ));
        }
    }
    Ok(())
}

/// Validated metadata extracted from [`PluginInfo`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidatedPluginInfo {
    /// Verified ABI version.
    pub abi_version: u32,
    /// Verified target device code.
    pub device_code: u32,
    /// Advertised `PLUGIN_CAP_*` bitmask.
    pub capabilities: u64,
    /// Verified 32-byte contract hash.
    pub contract_hash: [u8; 32],
    /// Decoded UTF-8 plugin name.
    pub plugin_name: String,
    /// Decoded UTF-8 `OJAS_PIN` identifier.
    pub ojas_pin: String,
}

/// Validate a plugin's handshake [`PluginInfo`] against this build's contract.
pub fn validate_plugin_info(
    info: &PluginInfo,
    expected_device_code: u32,
    expected_pin: Option<&str>,
) -> Result<ValidatedPluginInfo, String> {
    if info.abi_version != PLUGIN_ABI_VERSION {
        return Err(format!(
            "cuda plugin ABI mismatch: plugin reports ABI version {}, expected {PLUGIN_ABI_VERSION}",
            info.abi_version
        ));
    }
    if info.struct_size as usize != size_of::<PluginInfo>()
        || info.struct_align as usize != align_of::<PluginInfo>()
    {
        return Err(format!(
            "cuda plugin ABI layout mismatch: PluginInfo is ({}, {}), expected ({}, {})",
            info.struct_size,
            info.struct_align,
            size_of::<PluginInfo>(),
            align_of::<PluginInfo>()
        ));
    }
    if info.device_code != expected_device_code {
        return Err(format!(
            "cuda plugin device mismatch: plugin reports device {}, expected {expected_device_code}",
            info.device_code
        ));
    }
    if info.contract_hash != PLUGIN_CONTRACT_HASH {
        return Err(
            "cuda plugin contract hash mismatch: rebuild the ojas-cuda plugin against this ojas \
             version"
                .to_string(),
        );
    }
    let name_len = usize::try_from(info.plugin_name_len).unwrap_or(usize::MAX);
    if name_len == 0 || name_len > info.plugin_name.len() {
        return Err("cuda plugin metadata error: invalid plugin_name_len".to_string());
    }
    let plugin_name = std::str::from_utf8(&info.plugin_name[..name_len])
        .map_err(|_| "cuda plugin metadata error: plugin_name is not valid UTF-8".to_string())?
        .to_string();

    let pin_len = usize::try_from(info.ojas_pin_len).unwrap_or(usize::MAX);
    if pin_len == 0 || pin_len > info.ojas_pin.len() {
        return Err("cuda plugin metadata error: invalid ojas_pin_len".to_string());
    }
    let ojas_pin = std::str::from_utf8(&info.ojas_pin[..pin_len])
        .map_err(|_| "cuda plugin metadata error: ojas_pin is not valid UTF-8".to_string())?
        .to_string();

    if let Some(want_pin) = expected_pin {
        if ojas_pin != want_pin {
            return Err(format!(
                "cuda plugin OJAS_PIN mismatch: plugin was built for {ojas_pin}, expected \
                 {want_pin}"
            ));
        }
    }

    Ok(ValidatedPluginInfo {
        abi_version: info.abi_version,
        device_code: info.device_code,
        capabilities: info.capabilities,
        contract_hash: info.contract_hash,
        plugin_name,
        ojas_pin,
    })
}

// ---------------------------------------------------------------------------
// Backend opcodes for `ojas_plugin_dispatch`
// ---------------------------------------------------------------------------

/// Dispatch opcode for `BackendCore::sync`.
pub const PLUGIN_OP_SYNC: u32 = 1;
/// Dispatch opcode for `BackendCore::cast_bf16`.
pub const PLUGIN_OP_CAST_BF16: u32 = 2;
/// Dispatch opcode for `BackendCore::to_bf16`.
pub const PLUGIN_OP_TO_BF16: u32 = 3;
/// Dispatch opcode for `BackendCore::to_f32`.
pub const PLUGIN_OP_TO_F32: u32 = 4;

/// Dispatch opcode for `BackendFloat::permute`.
pub const PLUGIN_OP_PERMUTE: u32 = 10;
/// Dispatch opcode for `BackendFloat::sigmoid_forward`.
pub const PLUGIN_OP_SIGMOID_FWD: u32 = 11;
/// Dispatch opcode for `BackendFloat::sigmoid_backward`.
pub const PLUGIN_OP_SIGMOID_BWD: u32 = 12;
/// Dispatch opcode for `BackendFloat::silu_forward`.
pub const PLUGIN_OP_SILU_FWD: u32 = 13;
/// Dispatch opcode for `BackendFloat::silu_backward`.
pub const PLUGIN_OP_SILU_BWD: u32 = 14;
/// Dispatch opcode for `BackendFloat::mul_forward`.
pub const PLUGIN_OP_MUL_FWD: u32 = 15;
/// Dispatch opcode for `BackendFloat::mul_backward`.
pub const PLUGIN_OP_MUL_BWD: u32 = 16;
/// Dispatch opcode for `BackendFloat::residual_add_forward`.
pub const PLUGIN_OP_RESIDUAL_ADD_FWD: u32 = 17;
/// Dispatch opcode for `BackendFloat::residual_add_backward`.
pub const PLUGIN_OP_RESIDUAL_ADD_BWD: u32 = 18;
/// Dispatch opcode for `BackendFloat::concat`.
pub const PLUGIN_OP_CONCAT: u32 = 19;
/// Dispatch opcode for `BackendFloat::slice`.
pub const PLUGIN_OP_SLICE: u32 = 20;
/// Dispatch opcode for `BackendFloat::slice_backward`.
pub const PLUGIN_OP_SLICE_BWD: u32 = 21;
/// Dispatch opcode for `BackendFloat::fill`.
pub const PLUGIN_OP_FILL: u32 = 22;
/// Dispatch opcode for `BackendFloat::scale_forward`.
pub const PLUGIN_OP_SCALE_FWD: u32 = 23;
/// Dispatch opcode for `BackendFloat::clip_grad_norm`.
pub const PLUGIN_OP_CLIP_GRAD_NORM: u32 = 24;
/// Dispatch opcode for `BackendFloat::accumulate_grad`.
pub const PLUGIN_OP_ACCUMULATE_GRAD: u32 = 25;
/// Dispatch opcode for `BackendFloat::linear_accumulate`.
pub const PLUGIN_OP_LINEAR_ACCUMULATE: u32 = 26;
/// Dispatch opcode for `BackendFloat::scale_grad`.
pub const PLUGIN_OP_SCALE_GRAD: u32 = 27;

/// Dispatch opcode for `BackendInt::argmax_rows`.
pub const PLUGIN_OP_ARGMAX_ROWS: u32 = 30;
/// Dispatch opcode for `BackendInt::topk_rows`.
pub const PLUGIN_OP_TOPK_ROWS: u32 = 31;

/// Dispatch opcode for `BackendModule::embedding_forward`.
pub const PLUGIN_OP_EMBEDDING_FWD: u32 = 40;
/// Dispatch opcode for `BackendModule::embedding_backward`.
pub const PLUGIN_OP_EMBEDDING_BWD: u32 = 41;
/// Dispatch opcode for `BackendModule::linear_forward`.
pub const PLUGIN_OP_LINEAR_FWD: u32 = 42;
/// Dispatch opcode for `BackendModule::linear_backward`.
pub const PLUGIN_OP_LINEAR_BWD: u32 = 43;
/// Dispatch opcode for `BackendModule::linear_backward_input`.
pub const PLUGIN_OP_LINEAR_BWD_INPUT: u32 = 44;
/// Dispatch opcode for `BackendModule::rms_norm_forward`.
pub const PLUGIN_OP_RMS_NORM_FWD: u32 = 45;
/// Dispatch opcode for `BackendModule::rms_norm_backward`.
pub const PLUGIN_OP_RMS_NORM_BWD: u32 = 46;
/// Dispatch opcode for `BackendModule::rope_half_split_forward`.
pub const PLUGIN_OP_ROPE_HALF_SPLIT_FWD: u32 = 47;
/// Dispatch opcode for `BackendModule::rope_half_split_backward`.
pub const PLUGIN_OP_ROPE_HALF_SPLIT_BWD: u32 = 48;
/// Dispatch opcode for `BackendModule::rms_qk_norm_forward`.
pub const PLUGIN_OP_RMS_QK_NORM_FWD: u32 = 49;
/// Dispatch opcode for `BackendModule::rms_qk_norm_backward`.
pub const PLUGIN_OP_RMS_QK_NORM_BWD: u32 = 50;
/// Dispatch opcode for `BackendModule::causal_sdpa_forward`.
pub const PLUGIN_OP_CAUSAL_SDPA_FWD: u32 = 51;
/// Dispatch opcode for `BackendModule::causal_sdpa_backward`.
pub const PLUGIN_OP_CAUSAL_SDPA_BWD: u32 = 52;
/// Dispatch opcode for `BackendModule::per_head_sigmoid_gate_forward`.
pub const PLUGIN_OP_PER_HEAD_SIGMOID_GATE_FWD: u32 = 56;
/// Dispatch opcode for `BackendModule::per_head_sigmoid_gate_backward`.
pub const PLUGIN_OP_PER_HEAD_SIGMOID_GATE_BWD: u32 = 57;
/// Dispatch opcode for `BackendModule::value_residual_blend_forward`.
pub const PLUGIN_OP_VALUE_RESIDUAL_BLEND_FWD: u32 = 58;
/// Dispatch opcode for `BackendModule::value_residual_blend_backward`.
pub const PLUGIN_OP_VALUE_RESIDUAL_BLEND_BWD: u32 = 59;
/// Dispatch opcode for `BackendModule::cross_entropy_mean_forward`.
pub const PLUGIN_OP_CROSS_ENTROPY_MEAN_FWD: u32 = 60;
/// Dispatch opcode for `BackendModule::cross_entropy_mean_backward`.
pub const PLUGIN_OP_CROSS_ENTROPY_MEAN_BWD: u32 = 61;
/// Dispatch opcode for `BackendModule::adamw_step`.
pub const PLUGIN_OP_ADAMW_STEP: u32 = 62;
/// Dispatch opcode for `BackendModule::muon_ns5_step`.
pub const PLUGIN_OP_MUON_NS5_STEP: u32 = 63;
/// Dispatch opcode for `BackendModule::linear_cross_entropy_mean`.
pub const PLUGIN_OP_LINEAR_CROSS_ENTROPY_MEAN: u32 = 64;
/// Dispatch opcode for `BackendModule::cached_attention_forward`.
pub const PLUGIN_OP_CACHED_ATTENTION_FWD: u32 = 65;
/// Dispatch opcode for `BackendModule::kv_cache_write`.
pub const PLUGIN_OP_KV_CACHE_WRITE: u32 = 66;
/// Dispatch opcode for `BackendModule::dequant_affine_bf16`.
pub const PLUGIN_OP_DEQUANT_AFFINE_BF16: u32 = 67;

/// Wire tag for an inline host tensor operand.
pub const TENSOR_KIND_HOST: u8 = 1;
/// Wire tag for a device-resident tensor handle operand.
pub const TENSOR_KIND_DEVICE: u8 = 2;

/// Wire dtype tag for `DType::F32`.
pub const WIRE_DTYPE_F32: u32 = 0;
/// Wire dtype tag for `DType::F16`.
pub const WIRE_DTYPE_F16: u32 = 1;
/// Wire dtype tag for `DType::BF16`.
pub const WIRE_DTYPE_BF16: u32 = 2;
/// Wire dtype tag for `DType::U32`.
pub const WIRE_DTYPE_U32: u32 = 3;

// ---------------------------------------------------------------------------
// Safe traits implemented by `ojas-gusset-engine` (dlopen) or unit-test mocks
// ---------------------------------------------------------------------------

/// Structured error returned by a [`PluginLibrary`] call.
#[derive(Clone, Debug)]
pub struct PluginCallError {
    /// Plugin status code (`PLUGIN_ERR_*`).
    pub code: i32,
    /// Human-readable diagnostic message from the plugin.
    pub message: String,
}

impl PluginCallError {
    /// Converts this plugin call error into a [`DeviceError`].
    pub fn into_device_error(self) -> DeviceError {
        match self.code {
            PLUGIN_ERR_NO_DEVICE => DeviceError::NoDevice {
                kind: Device::Cuda,
                detail: self.message,
            },
            PLUGIN_ERR_NOT_COMPILED => DeviceError::NotCompiled { kind: Device::Cuda },
            PLUGIN_ERR_DEVICE_UNSUPPORTED => DeviceError::Unsupported {
                kind: Device::Cuda,
                detail: self.message,
            },
            PLUGIN_ERR_DEVICE_CAPACITY => DeviceError::Capacity {
                kind: Device::Cuda,
                detail: self.message,
            },
            PLUGIN_ERR_PANIC => DeviceError::Launch {
                kind: Device::Cuda,
                detail: format!("plugin panicked across FFI: {}", self.message),
            },
            _ => DeviceError::NoDevice {
                kind: Device::Cuda,
                detail: self.message,
            },
        }
    }

    /// Converts this plugin call error into an [`OjasError`] tagged with `op`.
    pub fn into_ojas_error(self, op: &'static str) -> OjasError {
        match self.code {
            PLUGIN_ERR_OJAS_CAPACITY => OjasError::capacity_exceeded(0, 0, 0),
            PLUGIN_ERR_OJAS_NONFINITE => OjasError::NonFinite { op },
            PLUGIN_ERR_OJAS_UNSUPPORTED => OjasError::Unsupported {
                op,
                detail: self.message,
            },
            PLUGIN_ERR_OJAS_SHAPE => OjasError::Shape {
                op,
                detail: self.message,
            },
            PLUGIN_ERR_OJAS_DTYPE => OjasError::Dtype {
                op,
                expected: DType::F32,
                got: DType::F32,
            },
            PLUGIN_ERR_OJAS_OUT_OF_RANGE => OjasError::OutOfRange {
                op,
                detail: self.message,
            },
            PLUGIN_ERR_OJAS_DEVICE_LOST => OjasError::DeviceLost {
                backend: BackendId::Cuda,
                detail: self.message,
            },
            PLUGIN_ERR_OJAS_WAIT_TIMEOUT => OjasError::WaitTimeout {
                backend: BackendId::Cuda,
                waited_ms: 0,
                detail: self.message,
            },
            PLUGIN_ERR_OJAS_POISONED => OjasError::Poisoned,
            PLUGIN_ERR_OJAS_PLACEMENT => OjasError::Placement {
                op,
                expected: Some(BackendId::Cuda),
                found: None,
            },
            PLUGIN_ERR_OJAS_UNSUPPORTED_HEAD_DIM => OjasError::Unsupported {
                op,
                detail: self.message,
            },
            PLUGIN_ERR_PANIC => OjasError::Backend {
                id: BackendId::Cuda,
                detail: format!("{op}: cuda plugin panicked across FFI: {}", self.message),
            },
            _ => OjasError::Backend {
                id: BackendId::Cuda,
                detail: format!("{op}: {}", self.message),
            },
        }
    }
}

/// A loaded dynamic plugin library.
///
/// The concrete implementation in `ojas-gusset-engine` wraps a POSIX `dlopen`
/// handle and invokes the 10 `extern "C"` symbols. Unit tests in `ojas-capi`
/// can provide an in-process implementation without `unsafe`.
pub trait PluginLibrary: Send + Sync {
    /// Queries static ABI and metadata information from the plugin.
    fn info(&self) -> Result<PluginInfo, PluginCallError>;
    /// Queries named field offsets and byte sizes of [`PluginInfo`] and
    /// [`PluginMemory`] from the plugin (`ojas_plugin_abi_fields`).
    fn abi_fields(&self) -> Result<PluginAbiFields, PluginCallError>;
    /// Opens a new backend session with `budget_bytes` and returns its handle.
    fn open(&self, budget_bytes: u64) -> Result<u64, PluginCallError>;
    /// Updates the memory budget of session `handle` and returns the effective budget.
    fn rebudget(&self, handle: u64, budget_bytes: u64) -> Result<u64, PluginCallError>;
    /// Closes session `handle` and releases its backend resources.
    fn close(&self, handle: u64);
    /// Probes current device memory metrics for session `handle`.
    fn memory_probe(&self, handle: u64) -> Result<PluginMemory, PluginCallError>;
    /// Uploads raw tensor bytes of `dtype` and `shape` into session `handle`, returning a tensor ID.
    fn tensor_upload(
        &self,
        handle: u64,
        dtype: u32,
        shape: &[usize],
        bytes: &[u8],
    ) -> Result<u64, PluginCallError>;
    /// Downloads `len` bytes starting at `offset` from `tensor_id` in session `handle`.
    fn tensor_download(
        &self,
        handle: u64,
        tensor_id: u64,
        offset: usize,
        len: usize,
    ) -> Result<Vec<u8>, PluginCallError>;
    /// Frees `tensor_id` in session `handle`.
    fn tensor_free(&self, handle: u64, tensor_id: u64);
    /// Dispatches opcode `op` with encoded request bytes `req` on session `handle`.
    fn dispatch(&self, handle: u64, op: u32, req: &[u8]) -> Result<Vec<u8>, PluginCallError>;
}

/// Loader that opens a verified plugin file on disk (e.g., via `dlopen`).
pub trait PluginLoader: Send + Sync {
    /// Open the plugin library using the already-verified file descriptor path
    /// (`fd_path`, e.g. `/dev/fd/<n>`) and its canonical path for diagnostics.
    /// The caller keeps the backing `File` open for the duration of this call.
    fn load(&self, fd_path: &Path, canonical_path: &Path)
        -> Result<Arc<dyn PluginLibrary>, String>;
}

// ---------------------------------------------------------------------------
// Global plugin root, loader, handle cache, and active CUDA plugin state
// ---------------------------------------------------------------------------

struct VerifiedPluginFile {
    canonical_path: PathBuf,
    file: File,
    dev: u64,
    ino: u64,
}

impl VerifiedPluginFile {
    fn fd_path(&self) -> PathBuf {
        PathBuf::from(format!("/dev/fd/{}", self.file.as_raw_fd()))
    }
}

struct LoadedPlugin {
    lib: Arc<dyn PluginLibrary>,
    info: ValidatedPluginInfo,
}

#[derive(Default)]
struct PluginRegistry {
    root: Option<PathBuf>,
    expected_pin: Option<String>,
    loader: Option<Arc<dyn PluginLoader>>,
    cache: HashMap<(u64, u64), Arc<LoadedPlugin>>,
    active_cuda: Option<Arc<LoadedPlugin>>,
}

static REGISTRY: LazyLock<RwLock<PluginRegistry>> =
    LazyLock::new(|| RwLock::new(PluginRegistry::default()));

/// Register the process-wide dynamic library loader (`ojas-gusset-engine` calls
/// this during `ojas_engine_init`).
pub fn register_plugin_loader(loader: Arc<dyn PluginLoader>) {
    let mut reg = REGISTRY.write().unwrap_or_else(|e| e.into_inner());
    reg.loader = Some(loader);
}

/// Configure the trusted root directory from which dynamic plugins may be
/// loaded. Relative plugin paths are resolved under this directory only.
pub fn set_plugin_root(path: &str) -> Result<(), String> {
    if path.len() > crate::INLINE_PATH_MAX {
        return Err(format!(
            "plugin root exceeds {} bytes",
            crate::INLINE_PATH_MAX
        ));
    }
    if path.is_empty() || path.contains('\0') {
        return Err("plugin root is empty or contains NUL".to_string());
    }
    let canon = Path::new(path)
        .canonicalize()
        .map_err(|err| format!("plugin root: {err}"))?;
    if !canon.is_dir() {
        return Err(format!(
            "plugin root is not a directory: {}",
            canon.display()
        ));
    }
    let mut reg = REGISTRY.write().unwrap_or_else(|e| e.into_inner());
    reg.root = Some(canon);
    Ok(())
}

/// Current configured plugin root, if any.
pub fn plugin_root() -> Result<PathBuf, String> {
    let reg = REGISTRY.read().unwrap_or_else(|e| e.into_inner());
    reg.root
        .clone()
        .ok_or_else(|| "plugin root is not configured".to_string())
}

/// Optionally require a specific `OJAS_PIN` commit hash during plugin
/// handshake (pass `None` to clear).
pub fn set_expected_ojas_pin(pin: Option<&str>) {
    let mut reg = REGISTRY.write().unwrap_or_else(|e| e.into_inner());
    reg.expected_pin = pin.map(|s| s.trim().to_string());
}

/// Verify `raw` is a regular file under `root` without following symlinks or
/// escaping `root` (mirrors `load::Verified::open`, plus strict no-symlink
/// enforcement on every path component).
fn verify_plugin_file(root: &Path, raw: &str) -> Result<VerifiedPluginFile, String> {
    use std::path::Component;

    if raw.len() > crate::INLINE_PATH_MAX {
        return Err(format!(
            "cuda plugin: path exceeds {} bytes",
            crate::INLINE_PATH_MAX
        ));
    }
    if raw.is_empty() || raw.contains('\0') {
        return Err("cuda plugin: empty or invalid path".to_string());
    }
    let rel = Path::new(raw);
    if rel.is_absolute() {
        return Err("cuda plugin: path must be relative to plugin root".to_string());
    }
    let mut candidate = root.to_path_buf();
    for comp in rel.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => {
                candidate.push(seg);
                let lmeta = candidate.symlink_metadata().map_err(|err| {
                    format!("cuda plugin: missing file {}: {err}", candidate.display())
                })?;
                if lmeta.file_type().is_symlink() {
                    return Err(format!(
                        "cuda plugin: symbolic link refused: {}",
                        candidate.display()
                    ));
                }
            }
            Component::ParentDir => {
                return Err("cuda plugin: path must not contain '..'".to_string());
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err("cuda plugin: path must be relative to plugin root".to_string());
            }
        }
    }

    let path = resolve_under_root(root, raw).map_err(|e| format!("cuda plugin: {e}"))?;
    if path != candidate {
        return Err(format!(
            "cuda plugin: symbolic link or path mismatch refused: {}",
            candidate.display()
        ));
    }
    let file = ojas_io::open_nofollow(&candidate)
        .map_err(|err| format!("cuda plugin: missing or symlink file: {}", err.detail()))?;
    confirm_open_identity(&file, &candidate, root).map_err(|e| format!("cuda plugin: {e}"))?;
    let meta = file
        .metadata()
        .map_err(|err| format!("cuda plugin: stat: {err}"))?;
    if !meta.is_file() {
        return Err(format!(
            "cuda plugin: not a regular file: {}",
            candidate.display()
        ));
    }
    Ok(VerifiedPluginFile {
        canonical_path: candidate,
        file,
        dev: meta.dev(),
        ino: meta.ino(),
    })
}

/// Resolve, verify (`O_NOFOLLOW` + identity check), handshake, cache, and
/// activate the CUDA plugin at `rel_path` under the configured plugin root.
///
/// On any validation or handshake failure, nothing is activated and any
/// previously active state is left untouched.
pub fn set_cuda_plugin(rel_path: &str) -> Result<ValidatedPluginInfo, String> {
    let (root, loader, expected_pin) = {
        let reg = REGISTRY.read().unwrap_or_else(|e| e.into_inner());
        let root = reg
            .root
            .clone()
            .ok_or_else(|| "cuda plugin: plugin root is not configured".to_string())?;
        let loader = reg
            .loader
            .clone()
            .ok_or_else(|| "cuda plugin: dynamic plugin loader is not initialized".to_string())?;
        let expected_pin = reg.expected_pin.clone();
        (root, loader, expected_pin)
    };

    let verified = verify_plugin_file(&root, rel_path)?;
    let key = (verified.dev, verified.ino);

    // Reuse cached validated handle if the exact same (dev, ino) was already loaded.
    let cached = {
        let reg = REGISTRY.read().unwrap_or_else(|e| e.into_inner());
        reg.cache.get(&key).cloned()
    };

    let loaded = if let Some(existing) = cached {
        // Re-check expected_pin in case it changed after caching.
        if let Some(ref want_pin) = expected_pin {
            if existing.info.ojas_pin != *want_pin {
                return Err(format!(
                    "cuda plugin OJAS_PIN mismatch: plugin was built for {}, expected {want_pin}",
                    existing.info.ojas_pin
                ));
            }
        }
        existing
    } else {
        let lib = loader.load(&verified.fd_path(), &verified.canonical_path)?;
        let raw_info = lib
            .info()
            .map_err(|e| format!("cuda plugin handshake failed ({}): {}", e.code, e.message))?;
        if raw_info.abi_version != PLUGIN_ABI_VERSION {
            return Err(format!(
                "cuda plugin ABI mismatch: plugin reports ABI version {}, expected {PLUGIN_ABI_VERSION}",
                raw_info.abi_version
            ));
        }
        let abi_fields = lib.abi_fields().map_err(|e| {
            format!(
                "cuda plugin ABI fields handshake failed ({}): {}",
                e.code, e.message
            )
        })?;
        validate_plugin_abi_fields(&abi_fields)?;
        let info = validate_plugin_info(&raw_info, DEVICE_CUDA, expected_pin.as_deref())?;
        let loaded = Arc::new(LoadedPlugin { lib, info });
        let mut reg = REGISTRY.write().unwrap_or_else(|e| e.into_inner());
        reg.cache.insert(key, Arc::clone(&loaded));
        loaded
    };

    let info = loaded.info.clone();
    let mut reg = REGISTRY.write().unwrap_or_else(|e| e.into_inner());
    reg.active_cuda = Some(loaded);
    Ok(info)
}

/// Deactivate the active CUDA plugin (does not unload cached handles that
/// existing sessions might still reference).
pub fn clear_cuda_plugin() {
    let mut reg = REGISTRY.write().unwrap_or_else(|e| e.into_inner());
    reg.active_cuda = None;
}

/// Clear the entire plugin registry (tests only).
#[cfg(test)]
pub(crate) fn reset_plugin_registry_for_tests() {
    let mut reg = REGISTRY.write().unwrap_or_else(|e| e.into_inner());
    reg.root = None;
    reg.expected_pin = None;
    reg.cache.clear();
    reg.active_cuda = None;
}

/// Metadata of the currently active CUDA plugin, if any.
pub fn active_cuda_plugin_info() -> Option<ValidatedPluginInfo> {
    let reg = REGISTRY.read().unwrap_or_else(|e| e.into_inner());
    reg.active_cuda.as_ref().map(|p| p.info.clone())
}

/// Whether a dynamic CUDA plugin is currently active.
pub(crate) fn has_cuda_plugin() -> bool {
    let reg = REGISTRY.read().unwrap_or_else(|e| e.into_inner());
    reg.active_cuda.is_some()
}

// ---------------------------------------------------------------------------
// PluginBackend bridge
// ---------------------------------------------------------------------------

/// Query memory probe directly for an opened CUDA plugin backend.
pub(crate) fn probe_cuda_plugin_memory(backend: &PluginBackend) -> Option<ExternalMemory> {
    let handle = *backend
        .inner
        .handle
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mem = backend.inner.lib.memory_probe(handle).ok()?;
    mem.to_external_memory().ok()
}

/// Rebind a [`PluginBackend`] to a smaller planned [`Budget`].
pub(crate) fn rebudget_cuda_plugin(backend: &PluginBackend, budget: Budget) -> PluginBackend {
    let mut guard = backend
        .inner
        .handle
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Ok(new_handle) = backend.inner.lib.rebudget(*guard, budget.cap_bytes()) {
        *guard = new_handle;
    }
    drop(guard);
    PluginBackend {
        inner: Arc::clone(&backend.inner),
        budget,
    }
}

static LIVE_PLUGIN_BACKENDS: LazyLock<Mutex<Vec<Weak<PluginBackendInner>>>> =
    LazyLock::new(|| Mutex::new(Vec::new()));

/// Non-blocking snapshot of active CUDA plugin resident VRAM and unified
/// device bytes for [`crate::device_memory_stats`].
pub(crate) fn cuda_plugin_memory_stats() -> (u64, u64) {
    let live_backends: Vec<Arc<PluginBackendInner>> = match LIVE_PLUGIN_BACKENDS.try_lock() {
        Ok(mut guard) => {
            guard.retain(|w| w.strong_count() > 0);
            guard.iter().filter_map(Weak::upgrade).collect()
        }
        Err(_) => return (0, 0),
    };

    if !live_backends.is_empty() {
        let mut per_lib: Vec<(*const (), u64, u64)> = Vec::new();
        for inner in live_backends {
            let Ok(handle_guard) = inner.handle.try_lock() else {
                continue;
            };
            let handle = *handle_guard;
            drop(handle_guard);
            if handle == 0 {
                continue;
            }
            let Ok(mem) = inner.lib.memory_probe(handle) else {
                continue;
            };
            if mem.to_external_memory().is_err() || (mem.known_mask & MEM_KNOWN_RESIDENT) == 0 {
                continue;
            }
            let live = mem.resident_bytes;
            let unified = if mem.architecture == PLUGIN_ARCH_UNIFIED {
                live
            } else {
                0
            };
            let lib_key = Arc::as_ptr(&inner.lib) as *const ();
            if let Some(entry) = per_lib.iter_mut().find(|(k, _, _)| *k == lib_key) {
                entry.1 = entry.1.max(live);
                entry.2 = entry.2.max(unified);
            } else {
                per_lib.push((lib_key, live, unified));
            }
        }
        let mut total_live = 0u64;
        let mut total_unified = 0u64;
        for (_, live, unified) in per_lib {
            total_live = total_live.saturating_add(live);
            total_unified = total_unified.saturating_add(unified);
        }
        return (total_live, total_unified);
    }

    // No live plugin session handle yet: try a non-blocking handle-0 probe on
    // the active CUDA plugin if one is configured and supports device-level
    // queries without an open session.
    let active = match REGISTRY.try_read() {
        Ok(reg) => reg.active_cuda.clone(),
        Err(_) => return (0, 0),
    };
    if let Some(loaded) = active {
        if let Ok(mem) = loaded.lib.memory_probe(0) {
            if mem.to_external_memory().is_ok() && (mem.known_mask & MEM_KNOWN_RESIDENT) != 0 {
                let live = mem.resident_bytes;
                let unified = if mem.architecture == PLUGIN_ARCH_UNIFIED {
                    live
                } else {
                    0
                };
                return (live, unified);
            }
        }
    }
    (0, 0)
}

/// Open a [`PluginBackend`] directly from the active CUDA plugin.
pub(crate) fn open_cuda_plugin_backend(budget: Budget) -> Result<PluginBackend, DeviceError> {
    let loaded = {
        let reg = REGISTRY.read().unwrap_or_else(|e| e.into_inner());
        reg.active_cuda.clone()
    }
    .ok_or(DeviceError::NotCompiled { kind: Device::Cuda })?;
    let handle = loaded
        .lib
        .open(budget.cap_bytes())
        .map_err(PluginCallError::into_device_error)?;
    let inner = Arc::new(PluginBackendInner {
        lib: Arc::clone(&loaded.lib),
        info: loaded.info.clone(),
        handle: Mutex::new(handle),
    });
    {
        let mut live = LIVE_PLUGIN_BACKENDS
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        live.retain(|w| w.strong_count() > 0);
        live.push(Arc::downgrade(&inner));
    }
    Ok(PluginBackend { inner, budget })
}

struct PluginBackendInner {
    lib: Arc<dyn PluginLibrary>,
    info: ValidatedPluginInfo,
    handle: Mutex<u64>,
}

impl Drop for PluginBackendInner {
    fn drop(&mut self) {
        let handle = *self.handle.lock().unwrap_or_else(|e| e.into_inner());
        if handle != 0 {
            self.lib.close(handle);
        }
    }
}

/// `ojas_core::Backend` proxy over a dynamically loaded CUDA plugin.
#[derive(Clone)]
pub(crate) struct PluginBackend {
    inner: Arc<PluginBackendInner>,
    budget: Budget,
}

struct PluginDeviceBuffer {
    inner: Arc<PluginBackendInner>,
    tensor_id: u64,
    byte_len: usize,
}

impl std::fmt::Debug for PluginDeviceBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PluginDeviceBuffer")
            .field("tensor_id", &self.tensor_id)
            .field("byte_len", &self.byte_len)
            .finish()
    }
}

impl Drop for PluginDeviceBuffer {
    fn drop(&mut self) {
        let handle = *self.inner.handle.lock().unwrap_or_else(|e| e.into_inner());
        if handle != 0 {
            self.inner.lib.tensor_free(handle, self.tensor_id);
        }
    }
}

impl DeviceBuffer for PluginDeviceBuffer {
    fn backend(&self) -> BackendId {
        BackendId::Cuda
    }

    fn byte_len(&self) -> usize {
        self.byte_len
    }

    fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, OjasError> {
        let handle = *self.inner.handle.lock().unwrap_or_else(|e| e.into_inner());
        self.inner
            .lib
            .tensor_download(handle, self.tensor_id, offset, len)
            .map_err(|e| e.into_ojas_error("DeviceBuffer::read_bytes"))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

// ---------------------------------------------------------------------------
// Wire encoding / decoding helpers
// ---------------------------------------------------------------------------

/// The plugin ABI's code for `dt`. The ABI carries only F32, F16, BF16 and
/// U32; any other dtype is refused before anything crosses the boundary.
fn dtype_to_wire(dt: DType, op: &'static str) -> Result<u32, OjasError> {
    match dt {
        DType::F32 => Ok(WIRE_DTYPE_F32),
        DType::F16 => Ok(WIRE_DTYPE_F16),
        DType::Bf16 => Ok(WIRE_DTYPE_BF16),
        DType::U32 => Ok(WIRE_DTYPE_U32),
        other => Err(OjasError::Unsupported {
            op,
            detail: format!("dtype {other:?} has no encoding in the CUDA plugin ABI"),
        }),
    }
}

fn wire_to_dtype(v: u32, op: &'static str) -> Result<DType, OjasError> {
    match v {
        WIRE_DTYPE_F32 => Ok(DType::F32),
        WIRE_DTYPE_F16 => Ok(DType::F16),
        WIRE_DTYPE_BF16 => Ok(DType::Bf16),
        WIRE_DTYPE_U32 => Ok(DType::U32),
        other => Err(OjasError::Backend {
            id: BackendId::Cuda,
            detail: format!("{op}: plugin returned unknown dtype {other}"),
        }),
    }
}

struct WireWriter {
    buf: Vec<u8>,
}

impl WireWriter {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(128),
        }
    }

    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn usize(&mut self, v: usize) {
        self.u64(v as u64);
    }

    fn opt_u32(&mut self, v: Option<u32>) {
        match v {
            Some(x) => {
                self.u8(1);
                self.u32(x);
            }
            None => self.u8(0),
        }
    }

    fn opt_usize(&mut self, v: Option<usize>) {
        match v {
            Some(x) => {
                self.u8(1);
                self.usize(x);
            }
            None => self.u8(0),
        }
    }

    fn usize_slice(&mut self, xs: &[usize]) {
        self.u32(xs.len() as u32);
        for &x in xs {
            self.usize(x);
        }
    }

    fn tensor(
        &mut self,
        backend: &PluginBackend,
        t: &Tensor,
        op: &'static str,
    ) -> Result<(), OjasError> {
        if let Some(dev_buf) = t.device_buffer() {
            let pb = dev_buf
                .as_any()
                .downcast_ref::<PluginDeviceBuffer>()
                .ok_or_else(|| OjasError::Placement {
                    op,
                    expected: Some(BackendId::Cuda),
                    found: Some(dev_buf.backend()),
                })?;
            if !Arc::ptr_eq(&pb.inner, &backend.inner) {
                return Err(OjasError::Placement {
                    op,
                    expected: Some(BackendId::Cuda),
                    found: Some(BackendId::Cuda),
                });
            }
            self.u8(TENSOR_KIND_DEVICE);
            self.u64(pb.tensor_id);
            self.u32(dtype_to_wire(t.dtype(), op)?);
            self.u64(t.byte_offset() as u64);
            self.usize_slice(t.shape());
            self.usize_slice(t.strides());
            Ok(())
        } else {
            self.u8(TENSOR_KIND_HOST);
            self.u32(dtype_to_wire(t.dtype(), op)?);
            self.usize_slice(t.shape());
            let bytes = t.to_ne_bytes()?;
            self.u64(bytes.len() as u64);
            self.buf.extend_from_slice(&bytes);
            Ok(())
        }
    }
}

struct WireReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize, op: &'static str) -> Result<&'a [u8], OjasError> {
        let end = self.pos.checked_add(n).ok_or_else(|| OjasError::Backend {
            id: BackendId::Cuda,
            detail: format!("{op}: plugin response truncated"),
        })?;
        if end > self.buf.len() {
            return Err(OjasError::Backend {
                id: BackendId::Cuda,
                detail: format!("{op}: plugin response truncated"),
            });
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self, op: &'static str) -> Result<u8, OjasError> {
        Ok(self.take(1, op)?[0])
    }

    fn u32(&mut self, op: &'static str) -> Result<u32, OjasError> {
        let b: [u8; 4] = self
            .take(4, op)?
            .try_into()
            .map_err(|_| OjasError::Backend {
                id: BackendId::Cuda,
                detail: format!("{op}: plugin response u32"),
            })?;
        Ok(u32::from_le_bytes(b))
    }

    fn u64(&mut self, op: &'static str) -> Result<u64, OjasError> {
        let b: [u8; 8] = self
            .take(8, op)?
            .try_into()
            .map_err(|_| OjasError::Backend {
                id: BackendId::Cuda,
                detail: format!("{op}: plugin response u64"),
            })?;
        Ok(u64::from_le_bytes(b))
    }

    fn f32(&mut self, op: &'static str) -> Result<f32, OjasError> {
        let b: [u8; 4] = self
            .take(4, op)?
            .try_into()
            .map_err(|_| OjasError::Backend {
                id: BackendId::Cuda,
                detail: format!("{op}: plugin response f32"),
            })?;
        Ok(f32::from_le_bytes(b))
    }

    fn usize_vec(&mut self, op: &'static str) -> Result<Vec<usize>, OjasError> {
        let n = self.u32(op)? as usize;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let v = usize::try_from(self.u64(op)?).map_err(|_| OjasError::Backend {
                id: BackendId::Cuda,
                detail: format!("{op}: plugin response usize overflow"),
            })?;
            out.push(v);
        }
        Ok(out)
    }

    fn tensor(&mut self, backend: &PluginBackend, op: &'static str) -> Result<Tensor, OjasError> {
        let kind = self.u8(op)?;
        match kind {
            TENSOR_KIND_DEVICE => {
                let tensor_id = self.u64(op)?;
                let dtype = wire_to_dtype(self.u32(op)?, op)?;
                let byte_len = usize::try_from(self.u64(op)?).map_err(|_| OjasError::Backend {
                    id: BackendId::Cuda,
                    detail: format!("{op}: plugin response byte_len overflow"),
                })?;
                let shape = self.usize_vec(op)?;
                backend.wrap_device_tensor(tensor_id, dtype, &shape, byte_len)
            }
            TENSOR_KIND_HOST => {
                let dtype = wire_to_dtype(self.u32(op)?, op)?;
                let shape = self.usize_vec(op)?;
                let len = usize::try_from(self.u64(op)?).map_err(|_| OjasError::Backend {
                    id: BackendId::Cuda,
                    detail: format!("{op}: plugin response host len overflow"),
                })?;
                let bytes = self.take(len, op)?;
                host_tensor_from_ne_bytes(dtype, &shape, bytes, backend.budget(), op)
            }
            other => Err(OjasError::Backend {
                id: BackendId::Cuda,
                detail: format!("{op}: plugin response unknown tensor kind {other}"),
            }),
        }
    }

    fn opt_tensor(
        &mut self,
        backend: &PluginBackend,
        op: &'static str,
    ) -> Result<Option<Tensor>, OjasError> {
        match self.u8(op)? {
            0 => Ok(None),
            1 => Ok(Some(self.tensor(backend, op)?)),
            other => Err(OjasError::Backend {
                id: BackendId::Cuda,
                detail: format!("{op}: plugin response invalid option tag {other}"),
            }),
        }
    }
}

fn host_tensor_from_ne_bytes(
    dtype: DType,
    shape: &[usize],
    bytes: &[u8],
    budget: &Budget,
    op: &'static str,
) -> Result<Tensor, OjasError> {
    match dtype {
        DType::F32 => {
            if !bytes.len().is_multiple_of(4) {
                return Err(OjasError::Backend {
                    id: BackendId::Cuda,
                    detail: format!("{op}: plugin f32 byte length not a multiple of 4"),
                });
            }
            let vals: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_ne_bytes(*c))
                .collect();
            Tensor::from_f32(&vals, shape, budget)
        }
        DType::U32 => {
            if !bytes.len().is_multiple_of(4) {
                return Err(OjasError::Backend {
                    id: BackendId::Cuda,
                    detail: format!("{op}: plugin u32 byte length not a multiple of 4"),
                });
            }
            let vals: Vec<u32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_ne_bytes(*c))
                .collect();
            Tensor::from_u32(&vals, shape, budget)
        }
        DType::Bf16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(OjasError::Backend {
                    id: BackendId::Cuda,
                    detail: format!("{op}: plugin bf16 byte length not a multiple of 2"),
                });
            }
            let vals: Vec<u16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_ne_bytes(*c))
                .collect();
            Tensor::from_bf16_bits(&vals, shape, budget)
        }
        DType::F16 => Err(OjasError::Unsupported {
            op,
            detail: "f16 host tensor transfer across plugin ABI is unsupported".to_string(),
        }),
        other => Err(OjasError::Unsupported {
            op,
            detail: format!("{other:?} host tensor transfer across plugin ABI is unsupported"),
        }),
    }
}

impl PluginBackend {
    fn handle(&self) -> u64 {
        *self.inner.handle.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn wrap_device_tensor(
        &self,
        tensor_id: u64,
        dtype: DType,
        shape: &[usize],
        byte_len: usize,
    ) -> Result<Tensor, OjasError> {
        let reservation = match self.budget.try_reserve(byte_len as u64) {
            Ok(res) => res,
            Err(err) => {
                self.inner.lib.tensor_free(self.handle(), tensor_id);
                return Err(err);
            }
        };
        let dev = Arc::new(PluginDeviceBuffer {
            inner: Arc::clone(&self.inner),
            tensor_id,
            byte_len,
        });
        Tensor::from_device_reserved(dev, shape, dtype, reservation)
    }

    fn call_op(&self, op_id: u32, op_name: &'static str, req: &[u8]) -> Result<Vec<u8>, OjasError> {
        self.inner
            .lib
            .dispatch(self.handle(), op_id, req)
            .map_err(|e| e.into_ojas_error(op_name))
    }

    fn call_one_tensor(
        &self,
        op_id: u32,
        op_name: &'static str,
        req: &[u8],
    ) -> Result<Tensor, OjasError> {
        let resp = self.call_op(op_id, op_name, req)?;
        let mut r = WireReader::new(&resp);
        r.tensor(self, op_name)
    }

    fn call_two_tensors(
        &self,
        op_id: u32,
        op_name: &'static str,
        req: &[u8],
    ) -> Result<(Tensor, Tensor), OjasError> {
        let resp = self.call_op(op_id, op_name, req)?;
        let mut r = WireReader::new(&resp);
        let a = r.tensor(self, op_name)?;
        let b = r.tensor(self, op_name)?;
        Ok((a, b))
    }
}

// ---------------------------------------------------------------------------
// BackendCore, BackendFloat, BackendInt, BackendModule implementations
// ---------------------------------------------------------------------------

impl BackendCore for PluginBackend {
    fn id(&self) -> BackendId {
        BackendId::Cuda
    }

    fn budget(&self) -> &Budget {
        &self.budget
    }

    fn numerics(&self) -> Numerics {
        Numerics::Fast
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities::empty()
    }

    fn bf16_operands(&self) -> bool {
        self.inner.info.capabilities & PLUGIN_CAP_BF16_OPERANDS != 0
    }

    fn sync(&self) -> Result<(), OjasError> {
        let _ = self.call_op(PLUGIN_OP_SYNC, "sync", &[])?;
        Ok(())
    }

    fn upload(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "Backend::upload";
        if let Some(dev_buf) = tensor.device_buffer() {
            if let Some(pb) = dev_buf.as_any().downcast_ref::<PluginDeviceBuffer>() {
                if Arc::ptr_eq(&pb.inner, &self.inner) {
                    return Ok(tensor.clone());
                }
            }
            return Err(OjasError::Placement {
                op: OP,
                expected: Some(BackendId::Cuda),
                found: Some(dev_buf.backend()),
            });
        }
        let wire_dtype = dtype_to_wire(tensor.dtype(), OP)?;
        let bytes = tensor.to_ne_bytes()?;
        let byte_len = bytes.len();
        let reservation = self.budget.try_reserve(byte_len as u64)?;
        let tensor_id = self
            .inner
            .lib
            .tensor_upload(self.handle(), wire_dtype, tensor.shape(), &bytes)
            .map_err(|e| e.into_ojas_error(OP))?;
        let dev = Arc::new(PluginDeviceBuffer {
            inner: Arc::clone(&self.inner),
            tensor_id,
            byte_len,
        });
        Tensor::from_device_reserved(dev, tensor.shape(), tensor.dtype(), reservation)
    }

    fn download(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        let host = tensor.to_host(self.budget())?;
        self.sync()?;
        Ok(host)
    }

    fn cast_bf16(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, tensor, "cast_bf16")?;
        self.call_one_tensor(PLUGIN_OP_CAST_BF16, "cast_bf16", &w.buf)
    }

    fn to_bf16(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, tensor, "to_bf16")?;
        self.call_one_tensor(PLUGIN_OP_TO_BF16, "to_bf16", &w.buf)
    }

    fn to_f32(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, tensor, "to_f32")?;
        self.call_one_tensor(PLUGIN_OP_TO_F32, "to_f32", &w.buf)
    }
}

impl BackendFloat for PluginBackend {
    fn permute(&self, input: &Tensor, dims: &[usize]) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, input, "permute")?;
        w.usize_slice(dims);
        self.call_one_tensor(PLUGIN_OP_PERMUTE, "permute", &w.buf)
    }

    fn sigmoid_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, input, "sigmoid_forward")?;
        self.call_one_tensor(PLUGIN_OP_SIGMOID_FWD, "sigmoid_forward", &w.buf)
    }

    fn sigmoid_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, input, "sigmoid_backward")?;
        w.tensor(self, grad_output, "sigmoid_backward")?;
        self.call_one_tensor(PLUGIN_OP_SIGMOID_BWD, "sigmoid_backward", &w.buf)
    }

    fn silu_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, input, "silu_forward")?;
        self.call_one_tensor(PLUGIN_OP_SILU_FWD, "silu_forward", &w.buf)
    }

    fn silu_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, input, "silu_backward")?;
        w.tensor(self, grad_output, "silu_backward")?;
        self.call_one_tensor(PLUGIN_OP_SILU_BWD, "silu_backward", &w.buf)
    }

    fn mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, a, "mul_forward")?;
        w.tensor(self, b, "mul_forward")?;
        self.call_one_tensor(PLUGIN_OP_MUL_FWD, "mul_forward", &w.buf)
    }

    fn mul_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, a, "mul_backward")?;
        w.tensor(self, b, "mul_backward")?;
        w.tensor(self, grad_output, "mul_backward")?;
        self.call_two_tensors(PLUGIN_OP_MUL_BWD, "mul_backward", &w.buf)
    }

    fn residual_add_forward(&self, x: &Tensor, y: &Tensor) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, x, "residual_add_forward")?;
        w.tensor(self, y, "residual_add_forward")?;
        self.call_one_tensor(PLUGIN_OP_RESIDUAL_ADD_FWD, "residual_add_forward", &w.buf)
    }

    fn residual_add_backward(
        &self,
        x: &Tensor,
        y: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, x, "residual_add_backward")?;
        w.tensor(self, y, "residual_add_backward")?;
        w.tensor(self, grad_output, "residual_add_backward")?;
        self.call_two_tensors(PLUGIN_OP_RESIDUAL_ADD_BWD, "residual_add_backward", &w.buf)
    }

    fn concat(&self, inputs: &[&Tensor], axis: usize) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.u32(inputs.len() as u32);
        for t in inputs {
            w.tensor(self, t, "concat")?;
        }
        w.usize(axis);
        self.call_one_tensor(PLUGIN_OP_CONCAT, "concat", &w.buf)
    }

    fn slice(
        &self,
        input: &Tensor,
        axis: usize,
        start: usize,
        len: usize,
    ) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, input, "slice")?;
        w.usize(axis);
        w.usize(start);
        w.usize(len);
        self.call_one_tensor(PLUGIN_OP_SLICE, "slice", &w.buf)
    }

    fn slice_backward(
        &self,
        grad_output: &Tensor,
        in_shape: &[usize],
        axis: usize,
        start: usize,
    ) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, grad_output, "slice_backward")?;
        w.usize_slice(in_shape);
        w.usize(axis);
        w.usize(start);
        self.call_one_tensor(PLUGIN_OP_SLICE_BWD, "slice_backward", &w.buf)
    }

    fn fill(&self, shape: &[usize], dtype: DType, value: f32) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.usize_slice(shape);
        w.u32(dtype_to_wire(dtype, "fill")?);
        w.f32(value);
        self.call_one_tensor(PLUGIN_OP_FILL, "fill", &w.buf)
    }

    fn scale_forward(&self, input: &Tensor, scale: f32) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, input, "scale_forward")?;
        w.f32(scale);
        self.call_one_tensor(PLUGIN_OP_SCALE_FWD, "scale_forward", &w.buf)
    }

    fn linear_accumulate(
        &self,
        acc: &mut Tensor,
        input: &Tensor,
        weight: &Tensor,
    ) -> Result<(), OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, acc, "linear_accumulate")?;
        w.tensor(self, input, "linear_accumulate")?;
        w.tensor(self, weight, "linear_accumulate")?;
        *acc = self.call_one_tensor(PLUGIN_OP_LINEAR_ACCUMULATE, "linear_accumulate", &w.buf)?;
        Ok(())
    }
}

impl BackendInt for PluginBackend {
    fn argmax_rows(&self, x: &Tensor) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, x, "argmax_rows")?;
        self.call_one_tensor(PLUGIN_OP_ARGMAX_ROWS, "argmax_rows", &w.buf)
    }

    fn topk_rows(&self, x: &Tensor, k: usize) -> Result<(Tensor, Tensor), OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, x, "topk_rows")?;
        w.usize(k);
        self.call_two_tensors(PLUGIN_OP_TOPK_ROWS, "topk_rows", &w.buf)
    }
}

impl BackendModule for PluginBackend {
    fn embedding_forward(&self, table: &Tensor, token_ids: &Tensor) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, table, "embedding_forward")?;
        w.tensor(self, token_ids, "embedding_forward")?;
        self.call_one_tensor(PLUGIN_OP_EMBEDDING_FWD, "embedding_forward", &w.buf)
    }

    fn embedding_backward(
        &self,
        table: &Tensor,
        token_ids: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, table, "embedding_backward")?;
        w.tensor(self, token_ids, "embedding_backward")?;
        w.tensor(self, grad_output, "embedding_backward")?;
        self.call_one_tensor(PLUGIN_OP_EMBEDDING_BWD, "embedding_backward", &w.buf)
    }

    fn linear_forward(&self, input: &Tensor, weight: &Tensor) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, input, "linear_forward")?;
        w.tensor(self, weight, "linear_forward")?;
        self.call_one_tensor(PLUGIN_OP_LINEAR_FWD, "linear_forward", &w.buf)
    }

    fn linear_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, input, "linear_backward")?;
        w.tensor(self, weight, "linear_backward")?;
        w.tensor(self, grad_output, "linear_backward")?;
        self.call_two_tensors(PLUGIN_OP_LINEAR_BWD, "linear_backward", &w.buf)
    }

    fn linear_backward_input(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, input, "linear_backward_input")?;
        w.tensor(self, weight, "linear_backward_input")?;
        w.tensor(self, grad_output, "linear_backward_input")?;
        self.call_one_tensor(PLUGIN_OP_LINEAR_BWD_INPUT, "linear_backward_input", &w.buf)
    }

    fn rms_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, input, "rms_norm_forward")?;
        w.tensor(self, weight, "rms_norm_forward")?;
        w.f32(eps);
        self.call_one_tensor(PLUGIN_OP_RMS_NORM_FWD, "rms_norm_forward", &w.buf)
    }

    fn rms_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, input, "rms_norm_backward")?;
        w.tensor(self, weight, "rms_norm_backward")?;
        w.tensor(self, grad_output, "rms_norm_backward")?;
        w.f32(eps);
        self.call_two_tensors(PLUGIN_OP_RMS_NORM_BWD, "rms_norm_backward", &w.buf)
    }

    fn rope_half_split_forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, x, "rope_half_split_forward")?;
        w.tensor(self, cos, "rope_half_split_forward")?;
        w.tensor(self, sin, "rope_half_split_forward")?;
        self.call_one_tensor(
            PLUGIN_OP_ROPE_HALF_SPLIT_FWD,
            "rope_half_split_forward",
            &w.buf,
        )
    }

    fn rope_half_split_backward(
        &self,
        grad_output: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, grad_output, "rope_half_split_backward")?;
        w.tensor(self, cos, "rope_half_split_backward")?;
        w.tensor(self, sin, "rope_half_split_backward")?;
        self.call_one_tensor(
            PLUGIN_OP_ROPE_HALF_SPLIT_BWD,
            "rope_half_split_backward",
            &w.buf,
        )
    }

    fn rms_qk_norm_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, q, "rms_qk_norm_forward")?;
        w.tensor(self, k, "rms_qk_norm_forward")?;
        w.tensor(self, q_weight, "rms_qk_norm_forward")?;
        w.tensor(self, k_weight, "rms_qk_norm_forward")?;
        w.f32(eps);
        self.call_two_tensors(PLUGIN_OP_RMS_QK_NORM_FWD, "rms_qk_norm_forward", &w.buf)
    }

    fn rms_qk_norm_backward(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        grad_q: &Tensor,
        grad_k: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor), OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, q, "rms_qk_norm_backward")?;
        w.tensor(self, k, "rms_qk_norm_backward")?;
        w.tensor(self, q_weight, "rms_qk_norm_backward")?;
        w.tensor(self, k_weight, "rms_qk_norm_backward")?;
        w.tensor(self, grad_q, "rms_qk_norm_backward")?;
        w.tensor(self, grad_k, "rms_qk_norm_backward")?;
        w.f32(eps);
        let resp = self.call_op(PLUGIN_OP_RMS_QK_NORM_BWD, "rms_qk_norm_backward", &w.buf)?;
        let mut r = WireReader::new(&resp);
        Ok((
            r.tensor(self, "rms_qk_norm_backward")?,
            r.tensor(self, "rms_qk_norm_backward")?,
            r.tensor(self, "rms_qk_norm_backward")?,
            r.tensor(self, "rms_qk_norm_backward")?,
        ))
    }

    fn causal_sdpa_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        window: Option<usize>,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, q, "causal_sdpa_forward")?;
        w.tensor(self, k, "causal_sdpa_forward")?;
        w.tensor(self, v, "causal_sdpa_forward")?;
        w.opt_usize(window);
        self.call_two_tensors(PLUGIN_OP_CAUSAL_SDPA_FWD, "causal_sdpa_forward", &w.buf)
    }

    fn causal_sdpa_backward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        output: &Tensor,
        lse: &Tensor,
        grad_output: &Tensor,
        window: Option<usize>,
    ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, q, "causal_sdpa_backward")?;
        w.tensor(self, k, "causal_sdpa_backward")?;
        w.tensor(self, v, "causal_sdpa_backward")?;
        w.tensor(self, output, "causal_sdpa_backward")?;
        w.tensor(self, lse, "causal_sdpa_backward")?;
        w.tensor(self, grad_output, "causal_sdpa_backward")?;
        w.opt_usize(window);
        let resp = self.call_op(PLUGIN_OP_CAUSAL_SDPA_BWD, "causal_sdpa_backward", &w.buf)?;
        let mut r = WireReader::new(&resp);
        Ok((
            r.tensor(self, "causal_sdpa_backward")?,
            r.tensor(self, "causal_sdpa_backward")?,
            r.tensor(self, "causal_sdpa_backward")?,
        ))
    }

    fn per_head_sigmoid_gate_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, input, "per_head_sigmoid_gate_forward")?;
        w.tensor(self, weight, "per_head_sigmoid_gate_forward")?;
        w.tensor(self, bias, "per_head_sigmoid_gate_forward")?;
        w.tensor(self, attn_out, "per_head_sigmoid_gate_forward")?;
        self.call_one_tensor(
            PLUGIN_OP_PER_HEAD_SIGMOID_GATE_FWD,
            "per_head_sigmoid_gate_forward",
            &w.buf,
        )
    }

    fn per_head_sigmoid_gate_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
        grad_output: &Tensor,
    ) -> Result<PerHeadGateGrad, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, input, "per_head_sigmoid_gate_backward")?;
        w.tensor(self, weight, "per_head_sigmoid_gate_backward")?;
        w.tensor(self, bias, "per_head_sigmoid_gate_backward")?;
        w.tensor(self, attn_out, "per_head_sigmoid_gate_backward")?;
        w.tensor(self, grad_output, "per_head_sigmoid_gate_backward")?;
        let resp = self.call_op(
            PLUGIN_OP_PER_HEAD_SIGMOID_GATE_BWD,
            "per_head_sigmoid_gate_backward",
            &w.buf,
        )?;
        let mut r = WireReader::new(&resp);
        Ok(PerHeadGateGrad {
            input: r.tensor(self, "per_head_sigmoid_gate_backward")?,
            weight: r.tensor(self, "per_head_sigmoid_gate_backward")?,
            bias: r.tensor(self, "per_head_sigmoid_gate_backward")?,
            attn_out: r.tensor(self, "per_head_sigmoid_gate_backward")?,
        })
    }

    fn value_residual_blend_forward(
        &self,
        value: &Tensor,
        value0: &Tensor,
        lambda: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, value, "value_residual_blend_forward")?;
        w.tensor(self, value0, "value_residual_blend_forward")?;
        w.tensor(self, lambda, "value_residual_blend_forward")?;
        self.call_one_tensor(
            PLUGIN_OP_VALUE_RESIDUAL_BLEND_FWD,
            "value_residual_blend_forward",
            &w.buf,
        )
    }

    fn value_residual_blend_backward(
        &self,
        value: &Tensor,
        value0: &Tensor,
        lambda: &Tensor,
        grad_output: &Tensor,
    ) -> Result<ValueResidualGrad, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, value, "value_residual_blend_backward")?;
        w.tensor(self, value0, "value_residual_blend_backward")?;
        w.tensor(self, lambda, "value_residual_blend_backward")?;
        w.tensor(self, grad_output, "value_residual_blend_backward")?;
        let resp = self.call_op(
            PLUGIN_OP_VALUE_RESIDUAL_BLEND_BWD,
            "value_residual_blend_backward",
            &w.buf,
        )?;
        let mut r = WireReader::new(&resp);
        Ok(ValueResidualGrad {
            value: r.tensor(self, "value_residual_blend_backward")?,
            value0: r.tensor(self, "value_residual_blend_backward")?,
            lambda: r.tensor(self, "value_residual_blend_backward")?,
        })
    }

    fn cross_entropy_mean_forward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, logits, "cross_entropy_mean_forward")?;
        w.tensor(self, targets, "cross_entropy_mean_forward")?;
        w.opt_u32(ignore_index);
        self.call_one_tensor(
            PLUGIN_OP_CROSS_ENTROPY_MEAN_FWD,
            "cross_entropy_mean_forward",
            &w.buf,
        )
    }

    fn cross_entropy_mean_backward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, logits, "cross_entropy_mean_backward")?;
        w.tensor(self, targets, "cross_entropy_mean_backward")?;
        w.opt_u32(ignore_index);
        self.call_one_tensor(
            PLUGIN_OP_CROSS_ENTROPY_MEAN_BWD,
            "cross_entropy_mean_backward",
            &w.buf,
        )
    }

    fn linear_cross_entropy_mean(
        &self,
        input: &Tensor,
        weight: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
        chunk: CeChunk,
        grads: CeGrads,
    ) -> Result<LinearCe, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, input, "linear_cross_entropy_mean")?;
        w.tensor(self, weight, "linear_cross_entropy_mean")?;
        w.tensor(self, targets, "linear_cross_entropy_mean")?;
        w.opt_u32(ignore_index);
        w.usize(chunk.rows);
        w.usize(chunk.cols);
        w.bool(grads.input);
        w.bool(grads.weight);
        let resp = self.call_op(
            PLUGIN_OP_LINEAR_CROSS_ENTROPY_MEAN,
            "linear_cross_entropy_mean",
            &w.buf,
        )?;
        let mut r = WireReader::new(&resp);
        Ok(LinearCe {
            loss: r.tensor(self, "linear_cross_entropy_mean")?,
            grad_input: r.opt_tensor(self, "linear_cross_entropy_mean")?,
            grad_weight: r.opt_tensor(self, "linear_cross_entropy_mean")?,
        })
    }

    fn cached_attention_forward(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        kv_len: usize,
        window: Option<usize>,
    ) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, q, "cached_attention_forward")?;
        w.tensor(self, k_cache, "cached_attention_forward")?;
        w.tensor(self, v_cache, "cached_attention_forward")?;
        w.usize(kv_len);
        w.opt_usize(window);
        self.call_one_tensor(
            PLUGIN_OP_CACHED_ATTENTION_FWD,
            "cached_attention_forward",
            &w.buf,
        )
    }

    fn kv_cache_write(&self, cache: &mut Tensor, src: &Tensor, at: usize) -> Result<(), OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, cache, "kv_cache_write")?;
        w.tensor(self, src, "kv_cache_write")?;
        w.usize(at);
        *cache = self.call_one_tensor(PLUGIN_OP_KV_CACHE_WRITE, "kv_cache_write", &w.buf)?;
        Ok(())
    }

    fn dequant_affine_bf16(
        &self,
        packed: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        spec: AffineSpec,
    ) -> Result<Tensor, OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, packed, "dequant_affine_bf16")?;
        w.tensor(self, scales, "dequant_affine_bf16")?;
        w.tensor(self, biases, "dequant_affine_bf16")?;
        w.u32(match spec.bits() {
            ojas_core::AffineBits::Q4 => 4,
            ojas_core::AffineBits::Q8 => 8,
        });
        w.usize(spec.group_size());
        self.call_one_tensor(PLUGIN_OP_DEQUANT_AFFINE_BF16, "dequant_affine_bf16", &w.buf)
    }
}

impl BackendOptim for PluginBackend {
    fn clip_grad_norm(&self, grads: &mut [Tensor], max_norm: f32) -> Result<f32, OjasError> {
        let mut w = WireWriter::new();
        w.u32(grads.len() as u32);
        for g in grads.iter() {
            w.tensor(self, g, "clip_grad_norm")?;
        }
        w.f32(max_norm);
        let resp = self.call_op(PLUGIN_OP_CLIP_GRAD_NORM, "clip_grad_norm", &w.buf)?;
        let mut r = WireReader::new(&resp);
        let norm = r.f32("clip_grad_norm")?;
        for g in grads.iter_mut() {
            *g = r.tensor(self, "clip_grad_norm")?;
        }
        Ok(norm)
    }

    fn accumulate_grad(&self, acc: &mut Tensor, grad: &Tensor) -> Result<(), OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, acc, "accumulate_grad")?;
        w.tensor(self, grad, "accumulate_grad")?;
        *acc = self.call_one_tensor(PLUGIN_OP_ACCUMULATE_GRAD, "accumulate_grad", &w.buf)?;
        Ok(())
    }

    fn scale_grad(&self, grad: &mut Tensor, scale: f32) -> Result<(), OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, grad, "scale_grad")?;
        w.f32(scale);
        *grad = self.call_one_tensor(PLUGIN_OP_SCALE_GRAD, "scale_grad", &w.buf)?;
        Ok(())
    }

    fn adamw_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        moment1: &mut Tensor,
        moment2: &mut Tensor,
        step: u64,
        config: AdamWConfig,
    ) -> Result<(), OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, param, "adamw_step")?;
        w.tensor(self, grad, "adamw_step")?;
        w.tensor(self, moment1, "adamw_step")?;
        w.tensor(self, moment2, "adamw_step")?;
        w.u64(step);
        w.f64(config.lr);
        w.f64(config.beta1);
        w.f64(config.beta2);
        w.f64(config.eps);
        w.f64(config.weight_decay);
        let resp = self.call_op(PLUGIN_OP_ADAMW_STEP, "adamw_step", &w.buf)?;
        let mut r = WireReader::new(&resp);
        *param = r.tensor(self, "adamw_step")?;
        *moment1 = r.tensor(self, "adamw_step")?;
        *moment2 = r.tensor(self, "adamw_step")?;
        Ok(())
    }

    fn muon_ns5_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        momentum: &mut Tensor,
        config: MuonNs5Config,
    ) -> Result<(), OjasError> {
        let mut w = WireWriter::new();
        w.tensor(self, param, "muon_ns5_step")?;
        w.tensor(self, grad, "muon_ns5_step")?;
        w.tensor(self, momentum, "muon_ns5_step")?;
        w.f64(config.lr);
        w.f64(config.momentum);
        w.f64(config.weight_decay);
        w.bool(config.nesterov);
        w.u8(match config.ns5 {
            Ns5Precision::F32 => 0,
            Ns5Precision::Bf16 => 1,
        });
        let resp = self.call_op(PLUGIN_OP_MUON_NS5_STEP, "muon_ns5_step", &w.buf)?;
        let mut r = WireReader::new(&resp);
        *param = r.tensor(self, "muon_ns5_step")?;
        *momentum = r.tensor(self, "muon_ns5_step")?;
        Ok(())
    }
}

/// Build a valid [`PluginInfo`] for tests or plugins.
pub fn make_plugin_info(
    device_code: u32,
    capabilities: u64,
    plugin_name: &str,
    ojas_pin: &str,
) -> PluginInfo {
    let mut info = PluginInfo {
        abi_version: PLUGIN_ABI_VERSION,
        struct_size: size_of::<PluginInfo>() as u32,
        struct_align: align_of::<PluginInfo>() as u32,
        device_code,
        capabilities,
        contract_hash: PLUGIN_CONTRACT_HASH,
        plugin_name: [0u8; 64],
        plugin_name_len: 0,
        ojas_pin: [0u8; 64],
        ojas_pin_len: 0,
    };
    let name_bytes = plugin_name.as_bytes();
    let n = name_bytes.len().min(info.plugin_name.len());
    info.plugin_name[..n].copy_from_slice(&name_bytes[..n]);
    info.plugin_name_len = n as u32;
    let pin_bytes = ojas_pin.as_bytes();
    let p = pin_bytes.len().min(info.ojas_pin.len());
    info.ojas_pin[..p].copy_from_slice(&pin_bytes[..p]);
    info.ojas_pin_len = p as u32;
    info
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct MockLib {
        info: PluginInfo,
        fields: PluginAbiFields,
        mem: PluginMemory,
    }

    impl PluginLibrary for MockLib {
        fn info(&self) -> Result<PluginInfo, PluginCallError> {
            Ok(self.info)
        }
        fn abi_fields(&self) -> Result<PluginAbiFields, PluginCallError> {
            Ok(self.fields.clone())
        }
        fn open(&self, _budget_bytes: u64) -> Result<u64, PluginCallError> {
            Ok(1)
        }
        fn rebudget(&self, handle: u64, _budget_bytes: u64) -> Result<u64, PluginCallError> {
            Ok(handle)
        }
        fn close(&self, _handle: u64) {}
        fn memory_probe(&self, _handle: u64) -> Result<PluginMemory, PluginCallError> {
            Ok(self.mem)
        }
        fn tensor_upload(
            &self,
            _handle: u64,
            _dtype: u32,
            _shape: &[usize],
            _bytes: &[u8],
        ) -> Result<u64, PluginCallError> {
            Ok(1)
        }
        fn tensor_download(
            &self,
            _handle: u64,
            _tensor_id: u64,
            _offset: usize,
            _len: usize,
        ) -> Result<Vec<u8>, PluginCallError> {
            Ok(Vec::new())
        }
        fn tensor_free(&self, _handle: u64, _tensor_id: u64) {}
        fn dispatch(
            &self,
            _handle: u64,
            _op: u32,
            _req: &[u8],
        ) -> Result<Vec<u8>, PluginCallError> {
            Ok(Vec::new())
        }
    }

    struct CountingLoader {
        loads: AtomicUsize,
        info: PluginInfo,
        fields: PluginAbiFields,
    }

    impl CountingLoader {
        fn new(info: PluginInfo) -> Self {
            Self {
                loads: AtomicUsize::new(0),
                info,
                fields: plugin_abi_field_layout(),
            }
        }
    }

    impl PluginLoader for CountingLoader {
        fn load(
            &self,
            _fd_path: &Path,
            _canonical_path: &Path,
        ) -> Result<Arc<dyn PluginLibrary>, String> {
            self.loads.fetch_add(1, Ordering::SeqCst);
            Ok(Arc::new(MockLib {
                info: self.info,
                fields: self.fields.clone(),
                mem: PluginMemory {
                    struct_size: size_of::<PluginMemory>() as u32,
                    struct_align: align_of::<PluginMemory>() as u32,
                    device_kind: PLUGIN_DEVICE_CUDA,
                    architecture: PLUGIN_ARCH_DISCRETE,
                    known_mask: MEM_KNOWN_TOTAL | MEM_KNOWN_RESIDENT | MEM_KNOWN_POOL_CACHE,
                    reserved: 0,
                    memory_bytes: 24 << 30,
                    resident_bytes: 0,
                    pool_cache_bytes: 0,
                    host_live_bytes: 0,
                },
            }))
        }
    }

    #[test]
    fn handshake_rejects_abi_version_contract_hash_and_pin_mismatches() {
        let good = make_plugin_info(
            DEVICE_CUDA,
            PLUGIN_CAP_TRAINING | PLUGIN_CAP_CACHED_INFERENCE,
            "ojas-cuda",
            "ddae951df767f3042e4b093fde552b9309fb3bd5",
        );
        let v = validate_plugin_info(
            &good,
            DEVICE_CUDA,
            Some("ddae951df767f3042e4b093fde552b9309fb3bd5"),
        )
        .unwrap();
        assert_eq!(v.plugin_name, "ojas-cuda");

        let mut bad_abi = good;
        bad_abi.abi_version = 99;
        assert!(validate_plugin_info(&bad_abi, DEVICE_CUDA, None)
            .unwrap_err()
            .contains("ABI mismatch"));

        let mut bad_hash = good;
        bad_hash.contract_hash[0] ^= 0xff;
        assert!(validate_plugin_info(&bad_hash, DEVICE_CUDA, None)
            .unwrap_err()
            .contains("contract hash mismatch"));

        let mut bad_dev = good;
        bad_dev.device_code = 2;
        assert!(validate_plugin_info(&bad_dev, DEVICE_CUDA, None)
            .unwrap_err()
            .contains("device mismatch"));

        assert!(validate_plugin_info(&good, DEVICE_CUDA, Some("00000000"))
            .unwrap_err()
            .contains("OJAS_PIN mismatch"));
    }

    #[test]
    fn plugin_loader_verifies_path_rejects_symlinks_and_caches_by_inode() {
        let _guard = crate::tests::guard();
        reset_plugin_registry_for_tests();

        let dir = std::env::temp_dir().join(format!("ojas-plugin-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let plugin_file = dir.join("libojas_cuda.so");
        std::fs::write(&plugin_file, b"mock-elf").unwrap();
        let link = dir.join("link.so");
        std::os::unix::fs::symlink(&plugin_file, &link).unwrap();

        let loader = Arc::new(CountingLoader::new(make_plugin_info(
            DEVICE_CUDA,
            PLUGIN_CAP_TRAINING,
            "ojas-cuda",
            "ddae951",
        )));
        register_plugin_loader(loader.clone());
        set_plugin_root(dir.to_str().unwrap()).unwrap();

        // Escape paths and symlinks are refused.
        assert!(set_cuda_plugin("../libojas_cuda.so")
            .unwrap_err()
            .contains(".."));
        assert!(set_cuda_plugin("/tmp/libojas_cuda.so")
            .unwrap_err()
            .contains("relative"));
        assert!(set_cuda_plugin("link.so")
            .unwrap_err()
            .contains("symbolic link"));
        assert!(!has_cuda_plugin());

        // Valid relative path loads once and is cached on second call.
        let info1 = set_cuda_plugin("libojas_cuda.so").unwrap();
        assert_eq!(info1.plugin_name, "ojas-cuda");
        assert!(has_cuda_plugin());
        assert_eq!(loader.loads.load(Ordering::SeqCst), 1);

        let info2 = set_cuda_plugin("libojas_cuda.so").unwrap();
        assert_eq!(info2, info1);
        assert_eq!(loader.loads.load(Ordering::SeqCst), 1);

        clear_cuda_plugin();
        assert!(!has_cuda_plugin());
        reset_plugin_registry_for_tests();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn plugin_paths_reject_lengths_exceeding_inline_path_max() {
        let _guard = crate::tests::guard();
        reset_plugin_registry_for_tests();

        let oversized_root = "/".to_string() + &"a".repeat(crate::INLINE_PATH_MAX);
        assert!(oversized_root.len() > crate::INLINE_PATH_MAX);
        let err = set_plugin_root(&oversized_root).unwrap_err();
        assert!(
            err.contains(&crate::INLINE_PATH_MAX.to_string()),
            "unexpected set_plugin_root error: {err}"
        );

        let dir = std::env::temp_dir();
        let oversized_rel = "a".repeat(crate::INLINE_PATH_MAX + 1);
        let err = verify_plugin_file(&dir, &oversized_rel)
            .err()
            .expect("oversized relative path must be rejected");
        assert!(
            err.contains(&crate::INLINE_PATH_MAX.to_string()),
            "unexpected verify_plugin_file error: {err}"
        );

        reset_plugin_registry_for_tests();
    }

    #[test]
    fn abi_fields_handshake_detects_every_equal_width_field_swap_and_size_mismatch() {
        let base = plugin_abi_field_layout();
        assert_eq!(base.count as usize, PLUGIN_ABI_FIELD_COUNT);
        validate_plugin_abi_fields(&base).expect("host layout must validate against itself");

        // Swapping any two equal-width fields within PluginInfo (0..10) or
        // within PluginMemory (10..20) must be rejected with the field name.
        for range in [0..10usize, 10..PLUGIN_ABI_FIELD_COUNT] {
            for i in range.clone() {
                for j in (i + 1)..range.end {
                    if base.sizes[i] == base.sizes[j] {
                        let mut swapped = base.clone();
                        swapped.offsets.swap(i, j);
                        let err = validate_plugin_abi_fields(&swapped).expect_err(&format!(
                            "swap of {} and {} must be rejected",
                            PLUGIN_ABI_FIELD_NAMES[i], PLUGIN_ABI_FIELD_NAMES[j]
                        ));
                        assert!(
                            err.contains(PLUGIN_ABI_FIELD_NAMES[i]),
                            "error should name {}: {err}",
                            PLUGIN_ABI_FIELD_NAMES[i]
                        );
                    }
                }
            }
        }

        // Field count mismatch must be rejected.
        let mut bad_count = base.clone();
        bad_count.count -= 1;
        assert!(validate_plugin_abi_fields(&bad_count)
            .unwrap_err()
            .contains("field count mismatch"));

        // Field size mismatch must be rejected and name the field.
        let mut bad_size = base;
        bad_size.sizes[16] = 4; // PluginMemory.memory_bytes (u64 -> u32)
        let err = validate_plugin_abi_fields(&bad_size).unwrap_err();
        assert!(
            err.contains("PluginMemory.memory_bytes"),
            "unexpected size mismatch error: {err}"
        );
    }

    #[test]
    fn set_cuda_plugin_rejects_abi_field_mismatch_without_caching_or_activating() {
        let _guard = crate::tests::guard();
        reset_plugin_registry_for_tests();

        let dir = std::env::temp_dir().join(format!(
            "ojas-plugin-field-mismatch-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let plugin_file = dir.join("libbad_fields.so");
        std::fs::write(&plugin_file, b"mock-elf").unwrap();

        let mut swapped = plugin_abi_field_layout();
        // Swap PluginMemory.resident_bytes (17) and PluginMemory.pool_cache_bytes (18).
        swapped.offsets.swap(17, 18);

        let loader = Arc::new(CountingLoader {
            loads: AtomicUsize::new(0),
            info: make_plugin_info(DEVICE_CUDA, PLUGIN_CAP_TRAINING, "ojas-cuda", "ddae951"),
            fields: swapped,
        });
        register_plugin_loader(loader.clone());
        set_plugin_root(dir.to_str().unwrap()).unwrap();

        let err = set_cuda_plugin("libbad_fields.so").unwrap_err();
        assert!(
            err.contains("PluginMemory.resident_bytes"),
            "expected PluginMemory.resident_bytes mismatch, got: {err}"
        );
        assert!(active_cuda_plugin_info().is_none());
        assert_eq!(loader.loads.load(Ordering::SeqCst), 1);

        // Failed handshake must not cache the handle: a second attempt invokes load again.
        assert!(set_cuda_plugin("libbad_fields.so").is_err());
        assert_eq!(loader.loads.load(Ordering::SeqCst), 2);
        assert!(active_cuda_plugin_info().is_none());

        reset_plugin_registry_for_tests();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cuda_plugin_vram_reports_in_device_memory_stats_and_cuda_profile() {
        let _guard = crate::tests::guard();
        reset_plugin_registry_for_tests();

        let dir = std::env::temp_dir().join(format!(
            "ojas-plugin-vram-stats-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("libojas_cuda.so"), b"mock-elf").unwrap();

        struct MemLoader {
            info: PluginInfo,
            mem: PluginMemory,
        }
        impl PluginLoader for MemLoader {
            fn load(
                &self,
                _fd_path: &Path,
                _canonical_path: &Path,
            ) -> Result<Arc<dyn PluginLibrary>, String> {
                Ok(Arc::new(MockLib {
                    info: self.info,
                    fields: plugin_abi_field_layout(),
                    mem: self.mem,
                }))
            }
        }

        let mem = PluginMemory {
            struct_size: size_of::<PluginMemory>() as u32,
            struct_align: align_of::<PluginMemory>() as u32,
            device_kind: PLUGIN_DEVICE_CUDA,
            architecture: PLUGIN_ARCH_DISCRETE,
            known_mask: MEM_KNOWN_TOTAL | MEM_KNOWN_RESIDENT | MEM_KNOWN_POOL_CACHE,
            reserved: 0,
            memory_bytes: 8u64 << 30,
            resident_bytes: 512u64 << 20,
            pool_cache_bytes: 128u64 << 20,
            host_live_bytes: 0,
        };
        let loader = Arc::new(MemLoader {
            info: make_plugin_info(DEVICE_CUDA, PLUGIN_CAP_TRAINING, "ojas-cuda", "ddae951"),
            mem,
        });
        register_plugin_loader(loader);
        set_plugin_root(dir.to_str().unwrap()).unwrap();
        set_cuda_plugin("libojas_cuda.so").unwrap();

        // Before opening a session, handle-0 probe already reports active plugin resident VRAM.
        assert_eq!(cuda_plugin_memory_stats(), (512u64 << 20, 0));

        // Open a CUDA plugin backend and verify device_memory_stats includes its VRAM.
        let budget = ojas_core::Budget::new(1 << 30);
        let backend = open_cuda_plugin_backend(budget).unwrap();
        let (plugin_live, plugin_unified) = cuda_plugin_memory_stats();
        assert_eq!(plugin_live, 512u64 << 20);
        assert_eq!(plugin_unified, 0);
        let stats = crate::device_memory_stats();
        assert!(stats.device_live_bytes >= 512u64 << 20);

        // Also verify OP_SYSTEM_PROFILE with FLAG_DEVICE_CUDA probes the active plugin.
        let mut req = (1u64 << 30).to_le_bytes().to_vec();
        req.extend_from_slice(&crate::profile::FLAG_DEVICE_CUDA.to_le_bytes());
        let resp = crate::profile::profile_request(&req, Box::new(|| Ok(()))).unwrap();
        let version = u32::from_le_bytes(resp[0..4].try_into().unwrap());
        assert_eq!(version, crate::profile::PROFILE_VERSION);
        let count = u32::from_le_bytes(resp[4..8].try_into().unwrap()) as usize;
        let mut vals = Vec::with_capacity(count);
        for i in 0..count {
            let off = 8 + i * 9;
            let known = resp[off] != 0;
            let val = u64::from_le_bytes(resp[off + 1..off + 9].try_into().unwrap());
            vals.push(known.then_some(val));
        }
        assert_eq!(
            vals[crate::profile::Field::DeviceMemoryBytes as usize],
            Some(8u64 << 30)
        );
        assert_eq!(
            vals[crate::profile::Field::DevicePoolCacheBytes as usize],
            Some(128u64 << 20)
        );
        assert_eq!(
            vals[crate::profile::Field::DeviceSharesHost as usize],
            Some(0)
        );

        // Drop the backend and clear the CUDA plugin; VRAM stats return to 0.
        drop(backend);
        clear_cuda_plugin();
        assert_eq!(cuda_plugin_memory_stats(), (0, 0));

        reset_plugin_registry_for_tests();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
