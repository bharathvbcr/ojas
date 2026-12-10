//! Versioned C plugin ABI (`OJAS_PLUGIN_ABI_VERSION = 1`) and explicit dynamic
//! library loader for external backend plugins (CUDA).
//!
//! All `unsafe` `dlopen`/`dlsym` and C ABI marshaling live in this module
//! inside `ojas-gusset-engine`, keeping `ojas-capi` free of `unsafe`.
//!
//! Security and isolation invariants:
//! - Explicit caller-supplied path only: bare library names without a path
//!   separator are refused so `dlopen` never searches `LD_LIBRARY_PATH` or
//!   system directories implicitly.
//! - ABI version, struct size, backend kind, and required function pointers
//!   are validated before installing the plugin. On any failure, the library
//!   is closed and engine state is left unchanged.
//! - Every device allocation charges the caller's host [`Budget`] (child of
//!   the process ceiling) via [`OjasPluginBudgetCallbacks`] and host-side
//!   [`Tensor::from_device_reserved`] reservations.

use std::any::Any;
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ojas_capi::plugin::{CudaProvider, ExternalBackend, PluginBackend, PluginMemory};
use ojas_core::{
    AdamWConfig, BackendCore, BackendFloat, BackendId, BackendInt, BackendModule, Budget, CeChunk,
    CeGrads, DType, DeviceBuffer, GatedRmsGrad, GdnDecayGrad, LinearCe, MuonNs5Config, Numerics,
    OjasError, PerHeadGateGrad, Reservation, Tensor, ValueResidualGrad,
};
use ojas_device::{MemoryArchitecture, MemoryReport};

/// Current C plugin ABI version.
pub const OJAS_PLUGIN_ABI_VERSION: u32 = 1;

/// Symbol name looked up in the loaded shared library.
pub const OJAS_PLUGIN_ENTRY_SYMBOL: &[u8] = b"ojas_backend_plugin_v1\0";

/// Backend kind selector matching `ojas_capi::load::DEVICE_CUDA`.
pub const OJAS_PLUGIN_BACKEND_CUDA: u32 = 5;

/// Structured status codes returned across the C plugin ABI.
pub const OJAS_PLUGIN_OK: i32 = 0;
pub const OJAS_PLUGIN_ERR_BACKEND: i32 = -1;
pub const OJAS_PLUGIN_ERR_CAPACITY: i32 = -2;
pub const OJAS_PLUGIN_ERR_NONFINITE: i32 = -3;
pub const OJAS_PLUGIN_ERR_DEVICE_LOST: i32 = -4;
pub const OJAS_PLUGIN_ERR_TIMEOUT: i32 = -5;
pub const OJAS_PLUGIN_ERR_SHAPE: i32 = -6;
pub const OJAS_PLUGIN_ERR_DTYPE: i32 = -7;
pub const OJAS_PLUGIN_ERR_OUT_OF_RANGE: i32 = -8;
pub const OJAS_PLUGIN_ERR_UNSUPPORTED: i32 = -9;
pub const OJAS_PLUGIN_ERR_PLACEMENT: i32 = -10;
pub const OJAS_PLUGIN_ERR_POISONED: i32 = -11;
pub const OJAS_PLUGIN_ERR_PANIC: i32 = -12;
pub const OJAS_PLUGIN_ERR_ABI: i32 = -13;

/// DType discriminant across the C plugin ABI.
pub const OJAS_DTYPE_F32: u32 = 0;
pub const OJAS_DTYPE_U32: u32 = 1;
pub const OJAS_DTYPE_BF16: u32 = 2;
pub const OJAS_DTYPE_F16: u32 = 3;

/// Maximum tensor rank carried in [`OjasPluginTensorDesc`].
pub const OJAS_PLUGIN_MAX_RANK: usize = 8;

/// Caller-supplied buffer for UTF-8 error details written by a plugin call.
#[repr(C)]
pub struct OjasPluginErrorBuf {
    pub ptr: *mut u8,
    pub cap: usize,
    pub len: usize,
}

/// Host budget accounting callbacks passed to a plugin on `open` / `rebudget`.
///
/// The plugin charges fixed workspaces and transient device scratch through
/// `try_reserve` / `release`, which forward directly to the session's host
/// [`Budget`] (and its process ceiling root).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct OjasPluginBudgetCallbacks {
    pub ctx: *mut c_void,
    pub try_reserve:
        Option<unsafe extern "C" fn(ctx: *mut c_void, bytes: u64, out_token: *mut u64) -> i32>,
    pub release: Option<unsafe extern "C" fn(ctx: *mut c_void, token: u64)>,
    pub cap_bytes: Option<unsafe extern "C" fn(ctx: *mut c_void) -> u64>,
}

/// Device memory probe returned by `probe_memory`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct OjasPluginMemoryProbe {
    pub memory_known: u8,
    pub resident_known: u8,
    pub pool_cache_known: u8,
    /// 0 = Unknown, 1 = Unified, 2 = Discrete.
    pub architecture: u8,
    pub _pad: u32,
    pub memory_bytes: u64,
    pub resident_bytes: u64,
    pub pool_cache_bytes: u64,
}

/// Tensor metadata exchanged across the C plugin ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct OjasPluginTensorDesc {
    pub dtype: u32,
    pub rank: u32,
    pub shape: [usize; OJAS_PLUGIN_MAX_RANK],
    pub byte_len: usize,
}

/// AdamW scalar parameters across the C plugin ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct OjasPluginAdamWConfig {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub step: u64,
}

/// Muon NS5 parameters across the C plugin ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct OjasPluginMuonConfig {
    pub lr: f64,
    pub momentum: f64,
    pub nesterov: u8,
    pub ns5_precision: u32,
    pub weight_decay: f64,
}

/// Optional `usize` / `u32` passed across the C ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct OjasPluginOptUsize {
    pub has_value: u8,
    pub value: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct OjasPluginOptU32 {
    pub has_value: u8,
    pub value: u32,
}

/// Versioned C ABI vtable populated by `ojas_backend_plugin_v1`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(clippy::type_complexity)]
pub struct OjasPluginVtable {
    pub abi_version: u32,
    pub struct_size: u32,
    pub backend_kind: u32,
    pub _reserved: u32,

    // --- Required lifecycle, probe, and tensor transfer ---
    pub open: Option<
        unsafe extern "C" fn(
            budget_cap: u64,
            budget_cb: *const OjasPluginBudgetCallbacks,
            out_handle: *mut *mut c_void,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub rebudget: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            budget_cap: u64,
            budget_cb: *const OjasPluginBudgetCallbacks,
            out_handle: *mut *mut c_void,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub close: Option<unsafe extern "C" fn(handle: *mut c_void)>,
    pub probe_memory: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            out_probe: *mut OjasPluginMemoryProbe,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub sync:
        Option<unsafe extern "C" fn(handle: *mut c_void, err: *mut OjasPluginErrorBuf) -> i32>,
    pub bf16_operands: Option<unsafe extern "C" fn(handle: *mut c_void) -> u8>,
    pub tensor_upload: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            desc: *const OjasPluginTensorDesc,
            data_ptr: *const u8,
            data_len: usize,
            out_tensor: *mut *mut c_void,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub tensor_read_bytes: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            tensor: *mut c_void,
            offset: usize,
            len: usize,
            dst_ptr: *mut u8,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub tensor_free: Option<unsafe extern "C" fn(handle: *mut c_void, tensor: *mut c_void)>,

    // --- Optional tensor ops (null => OjasError::Unsupported) ---
    pub to_bf16: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            input: *mut c_void,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub to_f32: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            input: *mut c_void,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub embedding_forward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            table: *mut c_void,
            token_ids: *mut c_void,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub embedding_backward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            table: *mut c_void,
            token_ids: *mut c_void,
            grad_output: *mut c_void,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub linear_forward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            input: *mut c_void,
            weight: *mut c_void,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub linear_backward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            input: *mut c_void,
            weight: *mut c_void,
            grad_output: *mut c_void,
            out_gx: *mut *mut c_void,
            out_gx_desc: *mut OjasPluginTensorDesc,
            out_gw: *mut *mut c_void,
            out_gw_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub linear_backward_input: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            input: *mut c_void,
            weight: *mut c_void,
            grad_output: *mut c_void,
            out_gx: *mut *mut c_void,
            out_gx_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub rms_norm_forward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            input: *mut c_void,
            weight: *mut c_void,
            eps: f32,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub rms_norm_backward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            input: *mut c_void,
            weight: *mut c_void,
            grad_output: *mut c_void,
            eps: f32,
            out_gx: *mut *mut c_void,
            out_gx_desc: *mut OjasPluginTensorDesc,
            out_gw: *mut *mut c_void,
            out_gw_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub rms_qk_norm_forward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            q: *mut c_void,
            k: *mut c_void,
            qw: *mut c_void,
            kw: *mut c_void,
            eps: f32,
            out_q: *mut *mut c_void,
            out_q_desc: *mut OjasPluginTensorDesc,
            out_k: *mut *mut c_void,
            out_k_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub rms_qk_norm_backward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            q: *mut c_void,
            k: *mut c_void,
            qw: *mut c_void,
            kw: *mut c_void,
            gq: *mut c_void,
            gk: *mut c_void,
            eps: f32,
            out_dq: *mut *mut c_void,
            out_dq_desc: *mut OjasPluginTensorDesc,
            out_dk: *mut *mut c_void,
            out_dk_desc: *mut OjasPluginTensorDesc,
            out_dqw: *mut *mut c_void,
            out_dqw_desc: *mut OjasPluginTensorDesc,
            out_dkw: *mut *mut c_void,
            out_dkw_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub rope_half_split_forward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            x: *mut c_void,
            cos: *mut c_void,
            sin: *mut c_void,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub rope_half_split_backward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            grad_output: *mut c_void,
            cos: *mut c_void,
            sin: *mut c_void,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub causal_sdpa_forward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            q: *mut c_void,
            k: *mut c_void,
            v: *mut c_void,
            window: OjasPluginOptUsize,
            out_y: *mut *mut c_void,
            out_y_desc: *mut OjasPluginTensorDesc,
            out_lse: *mut *mut c_void,
            out_lse_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub causal_sdpa_backward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            q: *mut c_void,
            k: *mut c_void,
            v: *mut c_void,
            output: *mut c_void,
            lse: *mut c_void,
            grad_output: *mut c_void,
            window: OjasPluginOptUsize,
            out_dq: *mut *mut c_void,
            out_dq_desc: *mut OjasPluginTensorDesc,
            out_dk: *mut *mut c_void,
            out_dk_desc: *mut OjasPluginTensorDesc,
            out_dv: *mut *mut c_void,
            out_dv_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub per_head_sigmoid_gate_forward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            input: *mut c_void,
            weight: *mut c_void,
            bias: *mut c_void,
            attn_out: *mut c_void,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub per_head_sigmoid_gate_backward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            input: *mut c_void,
            weight: *mut c_void,
            bias: *mut c_void,
            attn_out: *mut c_void,
            grad_output: *mut c_void,
            out_dx: *mut *mut c_void,
            out_dx_desc: *mut OjasPluginTensorDesc,
            out_dw: *mut *mut c_void,
            out_dw_desc: *mut OjasPluginTensorDesc,
            out_db: *mut *mut c_void,
            out_db_desc: *mut OjasPluginTensorDesc,
            out_da: *mut *mut c_void,
            out_da_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub value_residual_blend_forward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            value: *mut c_void,
            value0: *mut c_void,
            lambda: *mut c_void,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub value_residual_blend_backward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            value: *mut c_void,
            value0: *mut c_void,
            lambda: *mut c_void,
            grad_output: *mut c_void,
            out_dv: *mut *mut c_void,
            out_dv_desc: *mut OjasPluginTensorDesc,
            out_dv0: *mut *mut c_void,
            out_dv0_desc: *mut OjasPluginTensorDesc,
            out_dl: *mut *mut c_void,
            out_dl_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub silu_forward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            input: *mut c_void,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub silu_backward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            input: *mut c_void,
            grad_output: *mut c_void,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub sigmoid_forward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            input: *mut c_void,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub sigmoid_backward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            input: *mut c_void,
            grad_output: *mut c_void,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub mul_forward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            a: *mut c_void,
            b: *mut c_void,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub mul_backward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            a: *mut c_void,
            b: *mut c_void,
            grad_output: *mut c_void,
            out_da: *mut *mut c_void,
            out_da_desc: *mut OjasPluginTensorDesc,
            out_db: *mut *mut c_void,
            out_db_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub residual_add_forward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            x: *mut c_void,
            y: *mut c_void,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub residual_add_backward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            x: *mut c_void,
            y: *mut c_void,
            grad_output: *mut c_void,
            out_dx: *mut *mut c_void,
            out_dx_desc: *mut OjasPluginTensorDesc,
            out_dy: *mut *mut c_void,
            out_dy_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub scale_forward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            input: *mut c_void,
            scale: f32,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub fill: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            shape_ptr: *const usize,
            rank: usize,
            dtype: u32,
            value: f32,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub permute: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            input: *mut c_void,
            dims_ptr: *const usize,
            rank: usize,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub concat: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            inputs_ptr: *const *mut c_void,
            count: usize,
            axis: usize,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub slice: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            input: *mut c_void,
            axis: usize,
            start: usize,
            len: usize,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub slice_backward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            grad_output: *mut c_void,
            in_shape_ptr: *const usize,
            rank: usize,
            axis: usize,
            start: usize,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub cross_entropy_mean_forward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            logits: *mut c_void,
            targets: *mut c_void,
            ignore_index: OjasPluginOptU32,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub cross_entropy_mean_backward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            logits: *mut c_void,
            targets: *mut c_void,
            ignore_index: OjasPluginOptU32,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub linear_cross_entropy_mean: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            input: *mut c_void,
            weight: *mut c_void,
            targets: *mut c_void,
            ignore_index: OjasPluginOptU32,
            chunk_rows: usize,
            chunk_cols: usize,
            want_grad_input: u8,
            want_grad_weight: u8,
            out_loss: *mut *mut c_void,
            out_loss_desc: *mut OjasPluginTensorDesc,
            out_dx: *mut *mut c_void,
            out_dx_desc: *mut OjasPluginTensorDesc,
            out_dw: *mut *mut c_void,
            out_dw_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub clip_grad_norm: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            grads_inout: *mut *mut c_void,
            out_descs: *mut OjasPluginTensorDesc,
            count: usize,
            max_norm: f32,
            out_norm: *mut f32,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub accumulate_grad: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            acc_inout: *mut *mut c_void,
            grad: *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub scale_grad: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            grad_inout: *mut *mut c_void,
            scale: f32,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub adamw_step: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            param_inout: *mut *mut c_void,
            grad: *mut c_void,
            m1_inout: *mut *mut c_void,
            m2_inout: *mut *mut c_void,
            cfg: *const OjasPluginAdamWConfig,
            out_param_desc: *mut OjasPluginTensorDesc,
            out_m1_desc: *mut OjasPluginTensorDesc,
            out_m2_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub muon_ns5_step: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            param_inout: *mut *mut c_void,
            grad: *mut c_void,
            mom_inout: *mut *mut c_void,
            cfg: *const OjasPluginMuonConfig,
            out_param_desc: *mut OjasPluginTensorDesc,
            out_mom_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub causal_conv1d_silu_forward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            input: *mut c_void,
            weight: *mut c_void,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub causal_conv1d_silu_backward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            input: *mut c_void,
            weight: *mut c_void,
            grad_output: *mut c_void,
            out_dx: *mut *mut c_void,
            out_dx_desc: *mut OjasPluginTensorDesc,
            out_dw: *mut *mut c_void,
            out_dw_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub gated_rms_norm_forward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            input: *mut c_void,
            gate: *mut c_void,
            weight: *mut c_void,
            eps: f32,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub gated_rms_norm_backward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            input: *mut c_void,
            gate: *mut c_void,
            weight: *mut c_void,
            grad_output: *mut c_void,
            eps: f32,
            out_dx: *mut *mut c_void,
            out_dx_desc: *mut OjasPluginTensorDesc,
            out_dg: *mut *mut c_void,
            out_dg_desc: *mut OjasPluginTensorDesc,
            out_dw: *mut *mut c_void,
            out_dw_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub gdn_log_decay_forward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            a: *mut c_void,
            a_log: *mut c_void,
            dt_bias: *mut c_void,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub gdn_log_decay_backward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            a: *mut c_void,
            a_log: *mut c_void,
            dt_bias: *mut c_void,
            grad_output: *mut c_void,
            out_da: *mut *mut c_void,
            out_da_desc: *mut OjasPluginTensorDesc,
            out_dalog: *mut *mut c_void,
            out_dalog_desc: *mut OjasPluginTensorDesc,
            out_dbias: *mut *mut c_void,
            out_dbias_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub rope_partial_forward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            x: *mut c_void,
            cos: *mut c_void,
            sin: *mut c_void,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
    pub rope_partial_backward: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            grad_output: *mut c_void,
            cos: *mut c_void,
            sin: *mut c_void,
            out_tensor: *mut *mut c_void,
            out_desc: *mut OjasPluginTensorDesc,
            err: *mut OjasPluginErrorBuf,
        ) -> i32,
    >,
}

type PluginEntryFn = unsafe extern "C" fn(out_vtable: *mut OjasPluginVtable) -> i32;

// ------------------------------------------------------------- POSIX dlopen --

#[cfg(unix)]
mod dl {
    use super::*;

    const RTLD_NOW: c_int = 2;
    #[cfg(target_os = "linux")]
    const RTLD_LOCAL: c_int = 0;
    #[cfg(target_os = "macos")]
    const RTLD_LOCAL: c_int = 4;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn dlerror() -> *const c_char;
    }

    pub struct Library {
        raw: *mut c_void,
    }

    // SAFETY: A `dlopen` handle is an opaque process-wide dynamic loader token
    // safe to retain and drop across threads once loaded.
    unsafe impl Send for Library {}
    unsafe impl Sync for Library {}

    impl Library {
        pub fn open(path: &CString) -> Result<Self, String> {
            // SAFETY: `path` is a valid NUL-terminated C string.
            let raw = unsafe { dlopen(path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if raw.is_null() {
                return Err(last_dlerror("dlopen failed"));
            }
            Ok(Self { raw })
        }

        pub fn symbol(&self, name: &[u8]) -> Result<*mut c_void, String> {
            let cname = CStr::from_bytes_with_nul(name)
                .map_err(|_| "invalid plugin symbol name".to_string())?;
            // Clear any prior dlerror.
            // SAFETY: POSIX dlerror with no arguments.
            let _ = unsafe { dlerror() };
            // SAFETY: `self.raw` is a live dlopen handle and `cname` is NUL-terminated.
            let sym = unsafe { dlsym(self.raw, cname.as_ptr()) };
            if sym.is_null() {
                return Err(last_dlerror("dlsym failed"));
            }
            Ok(sym)
        }
    }

    impl Drop for Library {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                // SAFETY: `self.raw` was opened by `dlopen` and is closed once here.
                let _ = unsafe { dlclose(self.raw) };
            }
        }
    }

    fn last_dlerror(fallback: &str) -> String {
        // SAFETY: `dlerror` returns either null or a valid NUL-terminated C string.
        let err = unsafe { dlerror() };
        if err.is_null() {
            fallback.to_string()
        } else {
            // SAFETY: non-null pointer from `dlerror`.
            unsafe { CStr::from_ptr(err) }
                .to_string_lossy()
                .into_owned()
        }
    }
}

#[cfg(not(unix))]
mod dl {
    use super::*;
    pub struct Library;
    impl Library {
        pub fn open(_path: &CString) -> Result<Self, String> {
            Err("backend plugin loading is supported only on Unix hosts".to_string())
        }
        pub fn symbol(&self, _name: &[u8]) -> Result<*mut c_void, String> {
            Err("backend plugin loading is supported only on Unix hosts".to_string())
        }
    }
}

// ------------------------------------------------------ Host budget bridge ---

/// Holds live [`Reservation`]s charged to the session's host [`Budget`] on
/// behalf of a plugin instance.
struct HostBudgetBridge {
    budget: Budget,
    next_token: AtomicU64,
    reservations: Mutex<HashMap<u64, Reservation>>,
}

impl HostBudgetBridge {
    fn new(budget: Budget) -> Arc<Self> {
        Arc::new(Self {
            budget,
            next_token: AtomicU64::new(1),
            reservations: Mutex::new(HashMap::new()),
        })
    }

    fn callbacks(self: &Arc<Self>) -> OjasPluginBudgetCallbacks {
        OjasPluginBudgetCallbacks {
            ctx: Arc::as_ptr(self) as *mut c_void,
            try_reserve: Some(host_budget_try_reserve),
            release: Some(host_budget_release),
            cap_bytes: Some(host_budget_cap_bytes),
        }
    }
}

unsafe extern "C" fn host_budget_try_reserve(
    ctx: *mut c_void,
    bytes: u64,
    out_token: *mut u64,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if ctx.is_null() || out_token.is_null() {
            return OJAS_PLUGIN_ERR_BACKEND;
        }
        // SAFETY: `ctx` points to a live `HostBudgetBridge` owned by the backend handle.
        let bridge = unsafe { &*(ctx as *const HostBudgetBridge) };
        match bridge.budget.try_reserve(bytes) {
            Ok(res) => {
                let token = bridge.next_token.fetch_add(1, Ordering::Relaxed);
                bridge
                    .reservations
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(token, res);
                // SAFETY: `out_token` was checked non-null.
                unsafe { *out_token = token };
                OJAS_PLUGIN_OK
            }
            Err(OjasError::CapacityExceeded { .. }) => OJAS_PLUGIN_ERR_CAPACITY,
            Err(OjasError::OutOfRange { .. }) => OJAS_PLUGIN_ERR_OUT_OF_RANGE,
            Err(_) => OJAS_PLUGIN_ERR_BACKEND,
        }
    }))
    .unwrap_or(OJAS_PLUGIN_ERR_PANIC)
}

unsafe extern "C" fn host_budget_release(ctx: *mut c_void, token: u64) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if ctx.is_null() || token == 0 {
            return;
        }
        // SAFETY: `ctx` points to a live `HostBudgetBridge` owned by the backend handle.
        let bridge = unsafe { &*(ctx as *const HostBudgetBridge) };
        bridge
            .reservations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&token);
    }));
}

unsafe extern "C" fn host_budget_cap_bytes(ctx: *mut c_void) -> u64 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if ctx.is_null() {
            return 0;
        }
        // SAFETY: `ctx` points to a live `HostBudgetBridge` owned by the backend handle.
        let bridge = unsafe { &*(ctx as *const HostBudgetBridge) };
        bridge.budget.cap_bytes()
    }))
    .unwrap_or(0)
}

// ------------------------------------------------------ Error & dtype maps ---

struct ErrScratch {
    buf: Vec<u8>,
}

impl ErrScratch {
    fn new() -> Self {
        Self {
            buf: vec![0u8; 512],
        }
    }

    fn as_abi(&mut self) -> OjasPluginErrorBuf {
        OjasPluginErrorBuf {
            ptr: self.buf.as_mut_ptr(),
            cap: self.buf.len(),
            len: 0,
        }
    }

    fn message(&self, abi: &OjasPluginErrorBuf) -> String {
        let n = abi.len.min(self.buf.len());
        String::from_utf8_lossy(&self.buf[..n]).into_owned()
    }
}

fn dtype_to_abi(dtype: DType) -> u32 {
    match dtype {
        DType::F32 => OJAS_DTYPE_F32,
        DType::U32 => OJAS_DTYPE_U32,
        DType::Bf16 => OJAS_DTYPE_BF16,
        DType::F16 => OJAS_DTYPE_F16,
    }
}

fn abi_to_dtype(op: &'static str, code: u32) -> Result<DType, OjasError> {
    match code {
        OJAS_DTYPE_F32 => Ok(DType::F32),
        OJAS_DTYPE_U32 => Ok(DType::U32),
        OJAS_DTYPE_BF16 => Ok(DType::Bf16),
        OJAS_DTYPE_F16 => Ok(DType::F16),
        other => Err(OjasError::Backend {
            id: BackendId::Cuda,
            detail: format!("{op}: plugin returned unknown dtype {other}"),
        }),
    }
}

fn abi_error(op: &'static str, code: i32, msg: String, budget: &Budget) -> OjasError {
    let detail = if msg.is_empty() {
        format!("{op}: plugin error {code}")
    } else {
        msg
    };
    match code {
        OJAS_PLUGIN_ERR_CAPACITY => OjasError::CapacityExceeded {
            requested: 0,
            cap: budget.cap_bytes(),
            live: budget.live_bytes().unwrap_or(0),
        },
        OJAS_PLUGIN_ERR_NONFINITE => OjasError::NonFinite { op },
        OJAS_PLUGIN_ERR_DEVICE_LOST => OjasError::DeviceLost {
            backend: BackendId::Cuda,
            detail,
        },
        OJAS_PLUGIN_ERR_TIMEOUT => OjasError::wait_timeout(BackendId::Cuda, 0, detail),
        OJAS_PLUGIN_ERR_SHAPE => OjasError::Shape { op, detail },
        OJAS_PLUGIN_ERR_DTYPE => OjasError::Dtype {
            op,
            expected: DType::F32,
            got: DType::F16,
        },
        OJAS_PLUGIN_ERR_OUT_OF_RANGE => OjasError::OutOfRange { op, detail },
        OJAS_PLUGIN_ERR_UNSUPPORTED => OjasError::Unsupported { op, detail },
        OJAS_PLUGIN_ERR_PLACEMENT => OjasError::Placement {
            op,
            expected: Some(BackendId::Cuda),
            found: None,
        },
        OJAS_PLUGIN_ERR_POISONED => OjasError::Poisoned,
        _ => OjasError::Backend {
            id: BackendId::Cuda,
            detail,
        },
    }
}

fn unsupported(op: &'static str) -> OjasError {
    OjasError::Unsupported {
        op,
        detail: "loaded CUDA plugin does not implement this op".to_string(),
    }
}

// ------------------------------------------------------ Loaded plugin state --

struct LoadedPlugin {
    _lib: dl::Library,
    vtable: OjasPluginVtable,
}

/// Process-wide serialization for plugin loading so validation and swap are atomic.
static LOAD_LOCK: Mutex<()> = Mutex::new(());

/// Validate `path`, `dlopen` the shared library, verify the ABI version and
/// required vtable pointers, and register the plugin as the active CUDA
/// provider. On any failure, engine state is left unchanged.
pub fn load_backend_plugin(path: &str) -> Result<(), String> {
    if path.is_empty() || path.contains('\0') {
        return Err("plugin: path is empty or contains NUL".to_string());
    }
    // Security guardrail: require an explicit path separator so POSIX `dlopen`
    // never falls back to LD_LIBRARY_PATH or implicit system library search.
    if !path.contains('/') {
        return Err(
            "plugin: path must be explicit (include a directory separator); implicit library \
             search paths are forbidden"
                .to_string(),
        );
    }
    let canon = Path::new(path)
        .canonicalize()
        .map_err(|err| format!("plugin: {path}: {err}"))?;
    if !canon.is_file() {
        return Err(format!("plugin: {} is not a regular file", canon.display()));
    }
    let cpath = CString::new(canon.to_string_lossy().as_bytes())
        .map_err(|_| "plugin: canonical path contains NUL".to_string())?;

    let _guard = LOAD_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let lib = dl::Library::open(&cpath).map_err(|e| format!("plugin: {e}"))?;
    let sym = lib
        .symbol(OJAS_PLUGIN_ENTRY_SYMBOL)
        .map_err(|e| format!("plugin: missing entrypoint ojas_backend_plugin_v1: {e}"))?;

    // SAFETY: The symbol name `ojas_backend_plugin_v1` defines the C entrypoint
    // `extern "C" fn(*mut OjasPluginVtable) -> i32`.
    let entry: PluginEntryFn = unsafe { std::mem::transmute(sym) };
    // SAFETY: `OjasPluginVtable` is `#[repr(C)]` with integer and Option<fn> fields,
    // where all-zero is a valid initial state (`None` for every function pointer).
    let mut vtable: OjasPluginVtable = unsafe { std::mem::zeroed() };
    vtable.abi_version = OJAS_PLUGIN_ABI_VERSION;
    vtable.struct_size = std::mem::size_of::<OjasPluginVtable>() as u32;

    // SAFETY: `vtable` is a valid writable `OjasPluginVtable`.
    let code = unsafe { entry(&mut vtable) };
    if code != OJAS_PLUGIN_OK {
        return Err(format!(
            "plugin: entrypoint returned error code {code} (ABI version expected {OJAS_PLUGIN_ABI_VERSION})"
        ));
    }
    validate_vtable(&vtable)?;

    let loaded = Arc::new(LoadedPlugin { _lib: lib, vtable });
    ojas_capi::plugin::register_cuda_provider(Arc::new(VtableProvider { loaded }));
    Ok(())
}

fn validate_vtable(v: &OjasPluginVtable) -> Result<(), String> {
    if v.abi_version != OJAS_PLUGIN_ABI_VERSION {
        return Err(format!(
            "plugin: ABI version mismatch: plugin reported {}, engine requires {}",
            v.abi_version, OJAS_PLUGIN_ABI_VERSION
        ));
    }
    let needed = std::mem::size_of::<OjasPluginVtable>() as u32;
    if v.struct_size < needed {
        return Err(format!(
            "plugin: vtable struct_size {} is smaller than required {}",
            v.struct_size, needed
        ));
    }
    if v.backend_kind != OJAS_PLUGIN_BACKEND_CUDA {
        return Err(format!(
            "plugin: unsupported backend_kind {} (expected {} for CUDA)",
            v.backend_kind, OJAS_PLUGIN_BACKEND_CUDA
        ));
    }
    let required: [(&str, bool); 9] = [
        ("open", v.open.is_some()),
        ("rebudget", v.rebudget.is_some()),
        ("close", v.close.is_some()),
        ("probe_memory", v.probe_memory.is_some()),
        ("sync", v.sync.is_some()),
        ("bf16_operands", v.bf16_operands.is_some()),
        ("tensor_upload", v.tensor_upload.is_some()),
        ("tensor_read_bytes", v.tensor_read_bytes.is_some()),
        ("tensor_free", v.tensor_free.is_some()),
    ];
    for (name, ok) in required {
        if !ok {
            return Err(format!("plugin: required vtable function `{name}` is null"));
        }
    }
    Ok(())
}

// -------------------------------------------------- CudaProvider & Backend ---

struct VtableProvider {
    loaded: Arc<LoadedPlugin>,
}

impl CudaProvider for VtableProvider {
    fn open(&self, budget: Budget) -> Result<PluginBackend, String> {
        let bridge = HostBudgetBridge::new(budget.clone());
        let cb = bridge.callbacks();
        let mut raw_handle: *mut c_void = std::ptr::null_mut();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let open_fn = self.loaded.vtable.open.expect("validated non-null");
        // SAFETY: `cb`, `raw_handle`, and `err` are valid for the duration of the call.
        let code = unsafe { open_fn(budget.cap_bytes(), &cb, &mut raw_handle, &mut err) };
        if code != OJAS_PLUGIN_OK || raw_handle.is_null() {
            let msg = scratch.message(&err);
            let detail = if msg.is_empty() {
                format!("cuda: plugin open failed with code {code}")
            } else {
                format!("cuda: {msg}")
            };
            if code == OJAS_PLUGIN_ERR_CAPACITY {
                return Err(format!("ojas:E_CAPACITY: {detail}"));
            }
            return Err(detail);
        }
        let session = Arc::new(PluginSessionHandle {
            loaded: Arc::clone(&self.loaded),
            raw: raw_handle,
            _bridge: bridge,
        });
        Ok(PluginBackend::new(Arc::new(VtableBackend {
            session,
            budget,
        })))
    }
}

/// Owns the plugin's backend handle and its host budget bridge, closing the
/// plugin handle BEFORE dropping the bridge so any `budget_release` callbacks
/// during `close` see a live bridge.
struct PluginSessionHandle {
    loaded: Arc<LoadedPlugin>,
    raw: *mut c_void,
    _bridge: Arc<HostBudgetBridge>,
}

// SAFETY: The plugin contract requires its backend handle (backed by
// `CudaBackend`'s owner thread) to be thread-safe (`Send + Sync`).
unsafe impl Send for PluginSessionHandle {}
unsafe impl Sync for PluginSessionHandle {}

impl Drop for PluginSessionHandle {
    fn drop(&mut self) {
        if let Some(close_fn) = self.loaded.vtable.close {
            if !self.raw.is_null() {
                // SAFETY: `self.raw` was returned by `open`/`rebudget` and is closed once here.
                unsafe { close_fn(self.raw) };
            }
        }
    }
}

/// Device buffer backed by an opaque tensor pointer inside the loaded plugin.
struct VtableDeviceBuffer {
    session: Arc<PluginSessionHandle>,
    raw: *mut c_void,
    byte_len: usize,
}

// SAFETY: Plugin tensor handles are managed by the plugin's thread-safe backend.
unsafe impl Send for VtableDeviceBuffer {}
unsafe impl Sync for VtableDeviceBuffer {}

impl std::fmt::Debug for VtableDeviceBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PluginCudaBuffer({} bytes)", self.byte_len)
    }
}

impl Drop for VtableDeviceBuffer {
    fn drop(&mut self) {
        if let Some(free_fn) = self.session.loaded.vtable.tensor_free {
            if !self.raw.is_null() {
                // SAFETY: `self.raw` was created by this session and is freed once here.
                unsafe { free_fn(self.session.raw, self.raw) };
            }
        }
    }
}

impl DeviceBuffer for VtableDeviceBuffer {
    fn backend(&self) -> BackendId {
        BackendId::Cuda
    }

    fn byte_len(&self) -> usize {
        self.byte_len
    }

    fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, OjasError> {
        if offset
            .checked_add(len)
            .is_none_or(|end| end > self.byte_len)
        {
            return Err(OjasError::OutOfRange {
                op: "PluginDeviceBuffer::read_bytes",
                detail: format!("offset {offset} + len {len} > byte_len {}", self.byte_len),
            });
        }
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|_| OjasError::CapacityExceeded {
                requested: len as u64,
                cap: 0,
                live: 0,
            })?;
        out.resize(len, 0u8);
        let read_fn = self
            .session
            .loaded
            .vtable
            .tensor_read_bytes
            .expect("validated non-null");
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        // SAFETY: `out` is writable for `len` bytes; handles are live.
        let code = unsafe {
            read_fn(
                self.session.raw,
                self.raw,
                offset,
                len,
                out.as_mut_ptr(),
                &mut err,
            )
        };
        if code != OJAS_PLUGIN_OK {
            return Err(abi_error(
                "PluginDeviceBuffer::read_bytes",
                code,
                scratch.message(&err),
                &self.session._bridge.budget,
            ));
        }
        Ok(out)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

struct VtableBackend {
    session: Arc<PluginSessionHandle>,
    budget: Budget,
}

impl VtableBackend {
    fn raw_tensor(&self, op: &'static str, t: &Tensor) -> Result<*mut c_void, OjasError> {
        let Some(buf) = t.device_buffer() else {
            return Err(OjasError::Placement {
                op,
                expected: Some(BackendId::Cuda),
                found: t.device(),
            });
        };
        let Some(dev) = buf.as_any().downcast_ref::<VtableDeviceBuffer>() else {
            return Err(OjasError::Placement {
                op,
                expected: Some(BackendId::Cuda),
                found: Some(buf.backend()),
            });
        };
        if !Arc::ptr_eq(&dev.session.loaded, &self.session.loaded) {
            return Err(OjasError::Unsupported {
                op,
                detail: "tensor belongs to a different CUDA plugin instance".to_string(),
            });
        }
        Ok(dev.raw)
    }

    fn wrap_output(
        &self,
        op: &'static str,
        raw: *mut c_void,
        desc: &OjasPluginTensorDesc,
    ) -> Result<Tensor, OjasError> {
        if raw.is_null() {
            return Err(OjasError::Backend {
                id: BackendId::Cuda,
                detail: format!("{op}: plugin returned null tensor handle"),
            });
        }
        let rank = desc.rank as usize;
        if rank > OJAS_PLUGIN_MAX_RANK {
            if let Some(free_fn) = self.session.loaded.vtable.tensor_free {
                // SAFETY: freeing the returned handle on error.
                unsafe { free_fn(self.session.raw, raw) };
            }
            return Err(OjasError::Backend {
                id: BackendId::Cuda,
                detail: format!("{op}: plugin returned invalid rank {rank}"),
            });
        }
        let dtype = match abi_to_dtype(op, desc.dtype) {
            Ok(d) => d,
            Err(e) => {
                if let Some(free_fn) = self.session.loaded.vtable.tensor_free {
                    // SAFETY: freeing the returned handle on error.
                    unsafe { free_fn(self.session.raw, raw) };
                }
                return Err(e);
            }
        };
        let shape = &desc.shape[..rank];
        let buf = Arc::new(VtableDeviceBuffer {
            session: Arc::clone(&self.session),
            raw,
            byte_len: desc.byte_len,
        });
        let reservation = self.budget.try_reserve(desc.byte_len as u64)?;
        Tensor::from_device_reserved(buf, shape, dtype, reservation)
    }

    fn check_code(
        &self,
        op: &'static str,
        code: i32,
        scratch: &ErrScratch,
        err: &OjasPluginErrorBuf,
    ) -> Result<(), OjasError> {
        if code == OJAS_PLUGIN_OK {
            Ok(())
        } else {
            Err(abi_error(op, code, scratch.message(err), &self.budget))
        }
    }
}

impl ExternalBackend for VtableBackend {
    fn rebudget(&self, budget: Budget) -> Result<Arc<dyn ExternalBackend>, String> {
        let bridge = HostBudgetBridge::new(budget.clone());
        let cb = bridge.callbacks();
        let mut raw_handle: *mut c_void = std::ptr::null_mut();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let rebudget_fn = self
            .session
            .loaded
            .vtable
            .rebudget
            .expect("validated non-null");
        // SAFETY: `self.session.raw`, `cb`, `raw_handle`, and `err` are valid.
        let code = unsafe {
            rebudget_fn(
                self.session.raw,
                budget.cap_bytes(),
                &cb,
                &mut raw_handle,
                &mut err,
            )
        };
        if code != OJAS_PLUGIN_OK || raw_handle.is_null() {
            let msg = scratch.message(&err);
            let detail = if msg.is_empty() {
                format!("cuda: plugin rebudget failed with code {code}")
            } else {
                format!("cuda: {msg}")
            };
            if code == OJAS_PLUGIN_ERR_CAPACITY {
                return Err(format!("ojas:E_CAPACITY: {detail}"));
            }
            return Err(detail);
        }
        let session = Arc::new(PluginSessionHandle {
            loaded: Arc::clone(&self.session.loaded),
            raw: raw_handle,
            _bridge: bridge,
        });
        Ok(Arc::new(VtableBackend { session, budget }))
    }

    fn memory_probe(&self) -> Result<PluginMemory, String> {
        let probe_fn = self
            .session
            .loaded
            .vtable
            .probe_memory
            .expect("validated non-null");
        let mut probe = OjasPluginMemoryProbe::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        // SAFETY: `self.session.raw`, `probe`, and `err` are valid.
        let code = unsafe { probe_fn(self.session.raw, &mut probe, &mut err) };
        if code != OJAS_PLUGIN_OK {
            let msg = scratch.message(&err);
            return Err(if msg.is_empty() {
                format!("cuda: memory probe failed with code {code}")
            } else {
                format!("cuda: {msg}")
            });
        }
        let rep = |known: u8, val: u64| {
            if known != 0 {
                MemoryReport::Known(val)
            } else {
                MemoryReport::Unknown
            }
        };
        let architecture = match probe.architecture {
            1 => MemoryArchitecture::Unified,
            2 => MemoryArchitecture::Discrete,
            _ => MemoryArchitecture::Unknown,
        };
        Ok(PluginMemory {
            memory_bytes: rep(probe.memory_known, probe.memory_bytes),
            resident_bytes: rep(probe.resident_known, probe.resident_bytes),
            pool_cache_bytes: rep(probe.pool_cache_known, probe.pool_cache_bytes),
            architecture,
        })
    }
}

impl BackendCore for VtableBackend {
    fn id(&self) -> BackendId {
        BackendId::Cuda
    }

    fn budget(&self) -> &Budget {
        &self.budget
    }

    fn numerics(&self) -> Numerics {
        Numerics::Fast
    }

    fn bf16_operands(&self) -> bool {
        let f = self
            .session
            .loaded
            .vtable
            .bf16_operands
            .expect("validated non-null");
        // SAFETY: `self.session.raw` is a live handle.
        unsafe { f(self.session.raw) != 0 }
    }

    fn sync(&self) -> Result<(), OjasError> {
        const OP: &str = "sync";
        let f = self.session.loaded.vtable.sync.expect("validated non-null");
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        // SAFETY: `self.session.raw` and `err` are valid.
        let code = unsafe { f(self.session.raw, &mut err) };
        self.check_code(OP, code, &scratch, &err)
    }

    fn upload(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "Backend::upload";
        if let Some(buf) = tensor.device_buffer() {
            if buf.backend() == BackendId::Cuda {
                if let Some(dev) = buf.as_any().downcast_ref::<VtableDeviceBuffer>() {
                    if Arc::ptr_eq(&dev.session.loaded, &self.session.loaded) {
                        return Ok(tensor.clone());
                    }
                }
            }
            return Err(OjasError::Placement {
                op: OP,
                expected: Some(BackendId::Cuda),
                found: Some(buf.backend()),
            });
        }
        let shape = tensor.shape();
        if shape.len() > OJAS_PLUGIN_MAX_RANK {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "rank {} exceeds plugin max {}",
                    shape.len(),
                    OJAS_PLUGIN_MAX_RANK
                ),
            });
        }
        let bytes = tensor.to_ne_bytes()?;
        let mut desc = OjasPluginTensorDesc {
            dtype: dtype_to_abi(tensor.dtype()),
            rank: shape.len() as u32,
            shape: [0; OJAS_PLUGIN_MAX_RANK],
            byte_len: bytes.len(),
        };
        desc.shape[..shape.len()].copy_from_slice(shape);
        let reservation = self.budget.try_reserve(bytes.len() as u64)?;
        let f = self
            .session
            .loaded
            .vtable
            .tensor_upload
            .expect("validated non-null");
        let mut raw: *mut c_void = std::ptr::null_mut();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        // SAFETY: `desc`, `bytes`, `raw`, and `err` are valid for the call.
        let code = unsafe {
            f(
                self.session.raw,
                &desc,
                bytes.as_ptr(),
                bytes.len(),
                &mut raw,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        if raw.is_null() {
            return Err(OjasError::Backend {
                id: BackendId::Cuda,
                detail: "upload: plugin returned null tensor handle".to_string(),
            });
        }
        let buf = Arc::new(VtableDeviceBuffer {
            session: Arc::clone(&self.session),
            raw,
            byte_len: bytes.len(),
        });
        Tensor::from_device_reserved(buf, shape, tensor.dtype(), reservation)
    }

    fn download(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.sync()?;
        tensor.to_host(&self.budget)
    }

    fn to_bf16(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "to_bf16";
        let f = self
            .session
            .loaded
            .vtable
            .to_bf16
            .ok_or_else(|| unsupported(OP))?;
        let x = self.raw_tensor(OP, tensor)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        // SAFETY: handles and out-pointers are valid.
        let code = unsafe { f(self.session.raw, x, &mut out, &mut desc, &mut err) };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn to_f32(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "to_f32";
        let f = self
            .session
            .loaded
            .vtable
            .to_f32
            .ok_or_else(|| unsupported(OP))?;
        let x = self.raw_tensor(OP, tensor)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        // SAFETY: handles and out-pointers are valid.
        let code = unsafe { f(self.session.raw, x, &mut out, &mut desc, &mut err) };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }
}

impl BackendInt for VtableBackend {}

impl BackendFloat for VtableBackend {
    fn permute(&self, input: &Tensor, dims: &[usize]) -> Result<Tensor, OjasError> {
        const OP: &str = "permute";
        let f = self
            .session
            .loaded
            .vtable
            .permute
            .ok_or_else(|| unsupported(OP))?;
        let x = self.raw_tensor(OP, input)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe {
            f(
                self.session.raw,
                x,
                dims.as_ptr(),
                dims.len(),
                &mut out,
                &mut desc,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn silu_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "silu_forward";
        let f = self
            .session
            .loaded
            .vtable
            .silu_forward
            .ok_or_else(|| unsupported(OP))?;
        let x = self.raw_tensor(OP, input)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe { f(self.session.raw, x, &mut out, &mut desc, &mut err) };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn silu_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "silu_backward";
        let f = self
            .session
            .loaded
            .vtable
            .silu_backward
            .ok_or_else(|| unsupported(OP))?;
        let x = self.raw_tensor(OP, input)?;
        let g = self.raw_tensor(OP, grad_output)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe { f(self.session.raw, x, g, &mut out, &mut desc, &mut err) };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn sigmoid_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "sigmoid_forward";
        let f = self
            .session
            .loaded
            .vtable
            .sigmoid_forward
            .ok_or_else(|| unsupported(OP))?;
        let x = self.raw_tensor(OP, input)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe { f(self.session.raw, x, &mut out, &mut desc, &mut err) };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn sigmoid_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "sigmoid_backward";
        let f = self
            .session
            .loaded
            .vtable
            .sigmoid_backward
            .ok_or_else(|| unsupported(OP))?;
        let x = self.raw_tensor(OP, input)?;
        let g = self.raw_tensor(OP, grad_output)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe { f(self.session.raw, x, g, &mut out, &mut desc, &mut err) };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "mul_forward";
        let f = self
            .session
            .loaded
            .vtable
            .mul_forward
            .ok_or_else(|| unsupported(OP))?;
        let ra = self.raw_tensor(OP, a)?;
        let rb = self.raw_tensor(OP, b)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe { f(self.session.raw, ra, rb, &mut out, &mut desc, &mut err) };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn mul_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "mul_backward";
        let f = self
            .session
            .loaded
            .vtable
            .mul_backward
            .ok_or_else(|| unsupported(OP))?;
        let ra = self.raw_tensor(OP, a)?;
        let rb = self.raw_tensor(OP, b)?;
        let rg = self.raw_tensor(OP, grad_output)?;
        let (mut da, mut db) = (std::ptr::null_mut(), std::ptr::null_mut());
        let (mut da_d, mut db_d) = (
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
        );
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe {
            f(
                self.session.raw,
                ra,
                rb,
                rg,
                &mut da,
                &mut da_d,
                &mut db,
                &mut db_d,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        Ok((
            self.wrap_output(OP, da, &da_d)?,
            self.wrap_output(OP, db, &db_d)?,
        ))
    }

    fn residual_add_forward(&self, x: &Tensor, y: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "residual_add_forward";
        let f = self
            .session
            .loaded
            .vtable
            .residual_add_forward
            .ok_or_else(|| unsupported(OP))?;
        let rx = self.raw_tensor(OP, x)?;
        let ry = self.raw_tensor(OP, y)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe { f(self.session.raw, rx, ry, &mut out, &mut desc, &mut err) };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn residual_add_backward(
        &self,
        x: &Tensor,
        y: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "residual_add_backward";
        let f = self
            .session
            .loaded
            .vtable
            .residual_add_backward
            .ok_or_else(|| unsupported(OP))?;
        let rx = self.raw_tensor(OP, x)?;
        let ry = self.raw_tensor(OP, y)?;
        let rg = self.raw_tensor(OP, grad_output)?;
        let (mut dx, mut dy) = (std::ptr::null_mut(), std::ptr::null_mut());
        let (mut dx_d, mut dy_d) = (
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
        );
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe {
            f(
                self.session.raw,
                rx,
                ry,
                rg,
                &mut dx,
                &mut dx_d,
                &mut dy,
                &mut dy_d,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        Ok((
            self.wrap_output(OP, dx, &dx_d)?,
            self.wrap_output(OP, dy, &dy_d)?,
        ))
    }

    fn concat(&self, inputs: &[&Tensor], axis: usize) -> Result<Tensor, OjasError> {
        const OP: &str = "concat";
        let f = self
            .session
            .loaded
            .vtable
            .concat
            .ok_or_else(|| unsupported(OP))?;
        let mut raws = Vec::with_capacity(inputs.len());
        for t in inputs {
            raws.push(self.raw_tensor(OP, t)?);
        }
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe {
            f(
                self.session.raw,
                raws.as_ptr(),
                raws.len(),
                axis,
                &mut out,
                &mut desc,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn slice(
        &self,
        input: &Tensor,
        axis: usize,
        start: usize,
        len: usize,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "slice";
        let f = self
            .session
            .loaded
            .vtable
            .slice
            .ok_or_else(|| unsupported(OP))?;
        let x = self.raw_tensor(OP, input)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe {
            f(
                self.session.raw,
                x,
                axis,
                start,
                len,
                &mut out,
                &mut desc,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn slice_backward(
        &self,
        grad_output: &Tensor,
        in_shape: &[usize],
        axis: usize,
        start: usize,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "slice_backward";
        let f = self
            .session
            .loaded
            .vtable
            .slice_backward
            .ok_or_else(|| unsupported(OP))?;
        let g = self.raw_tensor(OP, grad_output)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe {
            f(
                self.session.raw,
                g,
                in_shape.as_ptr(),
                in_shape.len(),
                axis,
                start,
                &mut out,
                &mut desc,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn fill(&self, shape: &[usize], dtype: DType, value: f32) -> Result<Tensor, OjasError> {
        const OP: &str = "fill";
        let f = self
            .session
            .loaded
            .vtable
            .fill
            .ok_or_else(|| unsupported(OP))?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe {
            f(
                self.session.raw,
                shape.as_ptr(),
                shape.len(),
                dtype_to_abi(dtype),
                value,
                &mut out,
                &mut desc,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn scale_forward(&self, input: &Tensor, scale: f32) -> Result<Tensor, OjasError> {
        const OP: &str = "scale_forward";
        let f = self
            .session
            .loaded
            .vtable
            .scale_forward
            .ok_or_else(|| unsupported(OP))?;
        let x = self.raw_tensor(OP, input)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe { f(self.session.raw, x, scale, &mut out, &mut desc, &mut err) };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn clip_grad_norm(&self, grads: &mut [Tensor], max_norm: f32) -> Result<f32, OjasError> {
        const OP: &str = "clip_grad_norm";
        let f = self
            .session
            .loaded
            .vtable
            .clip_grad_norm
            .ok_or_else(|| unsupported(OP))?;
        let mut raws = Vec::with_capacity(grads.len());
        for g in grads.iter() {
            raws.push(self.raw_tensor(OP, g)?);
        }
        let mut descs = vec![OjasPluginTensorDesc::default(); grads.len()];
        let mut norm = 0.0f32;
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let orig = raws.clone();
        let code = unsafe {
            f(
                self.session.raw,
                raws.as_mut_ptr(),
                descs.as_mut_ptr(),
                raws.len(),
                max_norm,
                &mut norm,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        for (i, slot) in grads.iter_mut().enumerate() {
            if raws[i] != orig[i] {
                *slot = self.wrap_output(OP, raws[i], &descs[i])?;
            }
        }
        Ok(norm)
    }

    fn accumulate_grad(&self, acc: &mut Tensor, grad: &Tensor) -> Result<(), OjasError> {
        const OP: &str = "accumulate_grad";
        let f = self
            .session
            .loaded
            .vtable
            .accumulate_grad
            .ok_or_else(|| unsupported(OP))?;
        let orig = self.raw_tensor(OP, acc)?;
        let mut raw_acc = orig;
        let raw_grad = self.raw_tensor(OP, grad)?;
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe {
            f(
                self.session.raw,
                &mut raw_acc,
                raw_grad,
                &mut desc,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        if raw_acc != orig {
            *acc = self.wrap_output(OP, raw_acc, &desc)?;
        }
        Ok(())
    }

    fn scale_grad(&self, grad: &mut Tensor, scale: f32) -> Result<(), OjasError> {
        const OP: &str = "scale_grad";
        let f = self
            .session
            .loaded
            .vtable
            .scale_grad
            .ok_or_else(|| unsupported(OP))?;
        let orig = self.raw_tensor(OP, grad)?;
        let mut raw_grad = orig;
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe { f(self.session.raw, &mut raw_grad, scale, &mut desc, &mut err) };
        self.check_code(OP, code, &scratch, &err)?;
        if raw_grad != orig {
            *grad = self.wrap_output(OP, raw_grad, &desc)?;
        }
        Ok(())
    }
}

impl BackendModule for VtableBackend {
    fn embedding_forward(&self, table: &Tensor, token_ids: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "embedding_forward";
        let f = self
            .session
            .loaded
            .vtable
            .embedding_forward
            .ok_or_else(|| unsupported(OP))?;
        let rt = self.raw_tensor(OP, table)?;
        let ri = self.raw_tensor(OP, token_ids)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe { f(self.session.raw, rt, ri, &mut out, &mut desc, &mut err) };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn embedding_backward(
        &self,
        table: &Tensor,
        token_ids: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "embedding_backward";
        let f = self
            .session
            .loaded
            .vtable
            .embedding_backward
            .ok_or_else(|| unsupported(OP))?;
        let rt = self.raw_tensor(OP, table)?;
        let ri = self.raw_tensor(OP, token_ids)?;
        let rg = self.raw_tensor(OP, grad_output)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe { f(self.session.raw, rt, ri, rg, &mut out, &mut desc, &mut err) };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn linear_forward(&self, input: &Tensor, weight: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_forward";
        let f = self
            .session
            .loaded
            .vtable
            .linear_forward
            .ok_or_else(|| unsupported(OP))?;
        let rx = self.raw_tensor(OP, input)?;
        let rw = self.raw_tensor(OP, weight)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe { f(self.session.raw, rx, rw, &mut out, &mut desc, &mut err) };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn linear_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "linear_backward";
        let f = self
            .session
            .loaded
            .vtable
            .linear_backward
            .ok_or_else(|| unsupported(OP))?;
        let rx = self.raw_tensor(OP, input)?;
        let rw = self.raw_tensor(OP, weight)?;
        let rg = self.raw_tensor(OP, grad_output)?;
        let (mut gx, mut gw) = (std::ptr::null_mut(), std::ptr::null_mut());
        let (mut gx_d, mut gw_d) = (
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
        );
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe {
            f(
                self.session.raw,
                rx,
                rw,
                rg,
                &mut gx,
                &mut gx_d,
                &mut gw,
                &mut gw_d,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        Ok((
            self.wrap_output(OP, gx, &gx_d)?,
            self.wrap_output(OP, gw, &gw_d)?,
        ))
    }

    fn linear_backward_input(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_backward_input";
        let f = self
            .session
            .loaded
            .vtable
            .linear_backward_input
            .ok_or_else(|| unsupported(OP))?;
        let rx = self.raw_tensor(OP, input)?;
        let rw = self.raw_tensor(OP, weight)?;
        let rg = self.raw_tensor(OP, grad_output)?;
        let mut gx = std::ptr::null_mut();
        let mut gx_d = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe { f(self.session.raw, rx, rw, rg, &mut gx, &mut gx_d, &mut err) };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, gx, &gx_d)
    }

    fn rms_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "rms_norm_forward";
        let f = self
            .session
            .loaded
            .vtable
            .rms_norm_forward
            .ok_or_else(|| unsupported(OP))?;
        let rx = self.raw_tensor(OP, input)?;
        let rw = self.raw_tensor(OP, weight)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe { f(self.session.raw, rx, rw, eps, &mut out, &mut desc, &mut err) };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn rms_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "rms_norm_backward";
        let f = self
            .session
            .loaded
            .vtable
            .rms_norm_backward
            .ok_or_else(|| unsupported(OP))?;
        let rx = self.raw_tensor(OP, input)?;
        let rw = self.raw_tensor(OP, weight)?;
        let rg = self.raw_tensor(OP, grad_output)?;
        let (mut gx, mut gw) = (std::ptr::null_mut(), std::ptr::null_mut());
        let (mut gx_d, mut gw_d) = (
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
        );
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe {
            f(
                self.session.raw,
                rx,
                rw,
                rg,
                eps,
                &mut gx,
                &mut gx_d,
                &mut gw,
                &mut gw_d,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        Ok((
            self.wrap_output(OP, gx, &gx_d)?,
            self.wrap_output(OP, gw, &gw_d)?,
        ))
    }

    fn rms_qk_norm_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "rms_qk_norm_forward";
        let f = self
            .session
            .loaded
            .vtable
            .rms_qk_norm_forward
            .ok_or_else(|| unsupported(OP))?;
        let rq = self.raw_tensor(OP, q)?;
        let rk = self.raw_tensor(OP, k)?;
        let rqw = self.raw_tensor(OP, q_weight)?;
        let rkw = self.raw_tensor(OP, k_weight)?;
        let (mut oq, mut ok) = (std::ptr::null_mut(), std::ptr::null_mut());
        let (mut oq_d, mut ok_d) = (
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
        );
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe {
            f(
                self.session.raw,
                rq,
                rk,
                rqw,
                rkw,
                eps,
                &mut oq,
                &mut oq_d,
                &mut ok,
                &mut ok_d,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        Ok((
            self.wrap_output(OP, oq, &oq_d)?,
            self.wrap_output(OP, ok, &ok_d)?,
        ))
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
        const OP: &str = "rms_qk_norm_backward";
        let f = self
            .session
            .loaded
            .vtable
            .rms_qk_norm_backward
            .ok_or_else(|| unsupported(OP))?;
        let rq = self.raw_tensor(OP, q)?;
        let rk = self.raw_tensor(OP, k)?;
        let rqw = self.raw_tensor(OP, q_weight)?;
        let rkw = self.raw_tensor(OP, k_weight)?;
        let rgq = self.raw_tensor(OP, grad_q)?;
        let rgk = self.raw_tensor(OP, grad_k)?;
        let (mut dq, mut dk, mut dqw, mut dkw) = (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        let (mut dq_d, mut dk_d, mut dqw_d, mut dkw_d) = (
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
        );
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe {
            f(
                self.session.raw,
                rq,
                rk,
                rqw,
                rkw,
                rgq,
                rgk,
                eps,
                &mut dq,
                &mut dq_d,
                &mut dk,
                &mut dk_d,
                &mut dqw,
                &mut dqw_d,
                &mut dkw,
                &mut dkw_d,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        Ok((
            self.wrap_output(OP, dq, &dq_d)?,
            self.wrap_output(OP, dk, &dk_d)?,
            self.wrap_output(OP, dqw, &dqw_d)?,
            self.wrap_output(OP, dkw, &dkw_d)?,
        ))
    }

    fn rope_half_split_forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "rope_half_split_forward";
        let f = self
            .session
            .loaded
            .vtable
            .rope_half_split_forward
            .ok_or_else(|| unsupported(OP))?;
        let rx = self.raw_tensor(OP, x)?;
        let rc = self.raw_tensor(OP, cos)?;
        let rs = self.raw_tensor(OP, sin)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe { f(self.session.raw, rx, rc, rs, &mut out, &mut desc, &mut err) };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn rope_half_split_backward(
        &self,
        grad_output: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "rope_half_split_backward";
        let f = self
            .session
            .loaded
            .vtable
            .rope_half_split_backward
            .ok_or_else(|| unsupported(OP))?;
        let rg = self.raw_tensor(OP, grad_output)?;
        let rc = self.raw_tensor(OP, cos)?;
        let rs = self.raw_tensor(OP, sin)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe { f(self.session.raw, rg, rc, rs, &mut out, &mut desc, &mut err) };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn causal_sdpa_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        window: Option<usize>,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "causal_sdpa_forward";
        let f = self
            .session
            .loaded
            .vtable
            .causal_sdpa_forward
            .ok_or_else(|| unsupported(OP))?;
        let rq = self.raw_tensor(OP, q)?;
        let rk = self.raw_tensor(OP, k)?;
        let rv = self.raw_tensor(OP, v)?;
        let w = OjasPluginOptUsize {
            has_value: u8::from(window.is_some()),
            value: window.unwrap_or(0),
        };
        let (mut y, mut lse) = (std::ptr::null_mut(), std::ptr::null_mut());
        let (mut y_d, mut lse_d) = (
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
        );
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe {
            f(
                self.session.raw,
                rq,
                rk,
                rv,
                w,
                &mut y,
                &mut y_d,
                &mut lse,
                &mut lse_d,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        Ok((
            self.wrap_output(OP, y, &y_d)?,
            self.wrap_output(OP, lse, &lse_d)?,
        ))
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
        const OP: &str = "causal_sdpa_backward";
        let f = self
            .session
            .loaded
            .vtable
            .causal_sdpa_backward
            .ok_or_else(|| unsupported(OP))?;
        let rq = self.raw_tensor(OP, q)?;
        let rk = self.raw_tensor(OP, k)?;
        let rv = self.raw_tensor(OP, v)?;
        let ro = self.raw_tensor(OP, output)?;
        let rl = self.raw_tensor(OP, lse)?;
        let rg = self.raw_tensor(OP, grad_output)?;
        let w = OjasPluginOptUsize {
            has_value: u8::from(window.is_some()),
            value: window.unwrap_or(0),
        };
        let (mut dq, mut dk, mut dv) = (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        let (mut dq_d, mut dk_d, mut dv_d) = (
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
        );
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe {
            f(
                self.session.raw,
                rq,
                rk,
                rv,
                ro,
                rl,
                rg,
                w,
                &mut dq,
                &mut dq_d,
                &mut dk,
                &mut dk_d,
                &mut dv,
                &mut dv_d,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        Ok((
            self.wrap_output(OP, dq, &dq_d)?,
            self.wrap_output(OP, dk, &dk_d)?,
            self.wrap_output(OP, dv, &dv_d)?,
        ))
    }

    fn per_head_sigmoid_gate_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "per_head_sigmoid_gate_forward";
        let f = self
            .session
            .loaded
            .vtable
            .per_head_sigmoid_gate_forward
            .ok_or_else(|| unsupported(OP))?;
        let rx = self.raw_tensor(OP, input)?;
        let rw = self.raw_tensor(OP, weight)?;
        let rb = self.raw_tensor(OP, bias)?;
        let ra = self.raw_tensor(OP, attn_out)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe {
            f(
                self.session.raw,
                rx,
                rw,
                rb,
                ra,
                &mut out,
                &mut desc,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn per_head_sigmoid_gate_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
        grad_output: &Tensor,
    ) -> Result<PerHeadGateGrad, OjasError> {
        const OP: &str = "per_head_sigmoid_gate_backward";
        let f = self
            .session
            .loaded
            .vtable
            .per_head_sigmoid_gate_backward
            .ok_or_else(|| unsupported(OP))?;
        let rx = self.raw_tensor(OP, input)?;
        let rw = self.raw_tensor(OP, weight)?;
        let rb = self.raw_tensor(OP, bias)?;
        let ra = self.raw_tensor(OP, attn_out)?;
        let rg = self.raw_tensor(OP, grad_output)?;
        let (mut dx, mut dw, mut db, mut da) = (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        let (mut dx_d, mut dw_d, mut db_d, mut da_d) = (
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
        );
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe {
            f(
                self.session.raw,
                rx,
                rw,
                rb,
                ra,
                rg,
                &mut dx,
                &mut dx_d,
                &mut dw,
                &mut dw_d,
                &mut db,
                &mut db_d,
                &mut da,
                &mut da_d,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        Ok(PerHeadGateGrad {
            input: self.wrap_output(OP, dx, &dx_d)?,
            weight: self.wrap_output(OP, dw, &dw_d)?,
            bias: self.wrap_output(OP, db, &db_d)?,
            attn_out: self.wrap_output(OP, da, &da_d)?,
        })
    }

    fn value_residual_blend_forward(
        &self,
        value: &Tensor,
        value0: &Tensor,
        lambda: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "value_residual_blend_forward";
        let f = self
            .session
            .loaded
            .vtable
            .value_residual_blend_forward
            .ok_or_else(|| unsupported(OP))?;
        let rv = self.raw_tensor(OP, value)?;
        let rv0 = self.raw_tensor(OP, value0)?;
        let rl = self.raw_tensor(OP, lambda)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe { f(self.session.raw, rv, rv0, rl, &mut out, &mut desc, &mut err) };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn value_residual_blend_backward(
        &self,
        value: &Tensor,
        value0: &Tensor,
        lambda: &Tensor,
        grad_output: &Tensor,
    ) -> Result<ValueResidualGrad, OjasError> {
        const OP: &str = "value_residual_blend_backward";
        let f = self
            .session
            .loaded
            .vtable
            .value_residual_blend_backward
            .ok_or_else(|| unsupported(OP))?;
        let rv = self.raw_tensor(OP, value)?;
        let rv0 = self.raw_tensor(OP, value0)?;
        let rl = self.raw_tensor(OP, lambda)?;
        let rg = self.raw_tensor(OP, grad_output)?;
        let (mut dv, mut dv0, mut dl) = (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        let (mut dv_d, mut dv0_d, mut dl_d) = (
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
        );
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe {
            f(
                self.session.raw,
                rv,
                rv0,
                rl,
                rg,
                &mut dv,
                &mut dv_d,
                &mut dv0,
                &mut dv0_d,
                &mut dl,
                &mut dl_d,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        Ok(ValueResidualGrad {
            value: self.wrap_output(OP, dv, &dv_d)?,
            value0: self.wrap_output(OP, dv0, &dv0_d)?,
            lambda: self.wrap_output(OP, dl, &dl_d)?,
        })
    }

    fn cross_entropy_mean_forward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "cross_entropy_mean_forward";
        let f = self
            .session
            .loaded
            .vtable
            .cross_entropy_mean_forward
            .ok_or_else(|| unsupported(OP))?;
        let rl = self.raw_tensor(OP, logits)?;
        let rt = self.raw_tensor(OP, targets)?;
        let ign = OjasPluginOptU32 {
            has_value: u8::from(ignore_index.is_some()),
            value: ignore_index.unwrap_or(0),
        };
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe { f(self.session.raw, rl, rt, ign, &mut out, &mut desc, &mut err) };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn cross_entropy_mean_backward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "cross_entropy_mean_backward";
        let f = self
            .session
            .loaded
            .vtable
            .cross_entropy_mean_backward
            .ok_or_else(|| unsupported(OP))?;
        let rl = self.raw_tensor(OP, logits)?;
        let rt = self.raw_tensor(OP, targets)?;
        let ign = OjasPluginOptU32 {
            has_value: u8::from(ignore_index.is_some()),
            value: ignore_index.unwrap_or(0),
        };
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe { f(self.session.raw, rl, rt, ign, &mut out, &mut desc, &mut err) };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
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
        const OP: &str = "linear_cross_entropy_mean";
        let f = self
            .session
            .loaded
            .vtable
            .linear_cross_entropy_mean
            .ok_or_else(|| unsupported(OP))?;
        let rx = self.raw_tensor(OP, input)?;
        let rw = self.raw_tensor(OP, weight)?;
        let rt = self.raw_tensor(OP, targets)?;
        let ign = OjasPluginOptU32 {
            has_value: u8::from(ignore_index.is_some()),
            value: ignore_index.unwrap_or(0),
        };
        let (mut loss, mut dx, mut dw) = (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        let (mut loss_d, mut dx_d, mut dw_d) = (
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
        );
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe {
            f(
                self.session.raw,
                rx,
                rw,
                rt,
                ign,
                chunk.rows,
                chunk.cols,
                u8::from(grads.input),
                u8::from(grads.weight),
                &mut loss,
                &mut loss_d,
                &mut dx,
                &mut dx_d,
                &mut dw,
                &mut dw_d,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        Ok(LinearCe {
            loss: self.wrap_output(OP, loss, &loss_d)?,
            grad_input: if dx.is_null() {
                None
            } else {
                Some(self.wrap_output(OP, dx, &dx_d)?)
            },
            grad_weight: if dw.is_null() {
                None
            } else {
                Some(self.wrap_output(OP, dw, &dw_d)?)
            },
        })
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
        const OP: &str = "adamw_step";
        let f = self
            .session
            .loaded
            .vtable
            .adamw_step
            .ok_or_else(|| unsupported(OP))?;
        let orig_p = self.raw_tensor(OP, param)?;
        let orig_m1 = self.raw_tensor(OP, moment1)?;
        let orig_m2 = self.raw_tensor(OP, moment2)?;
        let rg = self.raw_tensor(OP, grad)?;
        let (mut rp, mut rm1, mut rm2) = (orig_p, orig_m1, orig_m2);
        let (mut p_d, mut m1_d, mut m2_d) = (
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
        );
        let cfg = OjasPluginAdamWConfig {
            lr: config.lr,
            beta1: config.beta1,
            beta2: config.beta2,
            eps: config.eps,
            weight_decay: config.weight_decay,
            step,
        };
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe {
            f(
                self.session.raw,
                &mut rp,
                rg,
                &mut rm1,
                &mut rm2,
                &cfg,
                &mut p_d,
                &mut m1_d,
                &mut m2_d,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        if rp != orig_p {
            *param = self.wrap_output(OP, rp, &p_d)?;
        }
        if rm1 != orig_m1 {
            *moment1 = self.wrap_output(OP, rm1, &m1_d)?;
        }
        if rm2 != orig_m2 {
            *moment2 = self.wrap_output(OP, rm2, &m2_d)?;
        }
        Ok(())
    }

    fn muon_ns5_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        momentum: &mut Tensor,
        config: MuonNs5Config,
    ) -> Result<(), OjasError> {
        const OP: &str = "muon_ns5_step";
        let f = self
            .session
            .loaded
            .vtable
            .muon_ns5_step
            .ok_or_else(|| unsupported(OP))?;
        let orig_p = self.raw_tensor(OP, param)?;
        let orig_m = self.raw_tensor(OP, momentum)?;
        let rg = self.raw_tensor(OP, grad)?;
        let (mut rp, mut rm) = (orig_p, orig_m);
        let (mut p_d, mut m_d) = (
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
        );
        let cfg = OjasPluginMuonConfig {
            lr: config.lr,
            momentum: config.momentum,
            nesterov: u8::from(config.nesterov),
            ns5_precision: match config.ns5 {
                ojas_core::Ns5Precision::F32 => 0,
                ojas_core::Ns5Precision::Bf16 => 1,
            },
            weight_decay: config.weight_decay,
        };
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe {
            f(
                self.session.raw,
                &mut rp,
                rg,
                &mut rm,
                &cfg,
                &mut p_d,
                &mut m_d,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        if rp != orig_p {
            *param = self.wrap_output(OP, rp, &p_d)?;
        }
        if rm != orig_m {
            *momentum = self.wrap_output(OP, rm, &m_d)?;
        }
        Ok(())
    }

    fn causal_conv1d_silu_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "causal_conv1d_silu_forward";
        let f = self
            .session
            .loaded
            .vtable
            .causal_conv1d_silu_forward
            .ok_or_else(|| unsupported(OP))?;
        let rx = self.raw_tensor(OP, input)?;
        let rw = self.raw_tensor(OP, weight)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe { f(self.session.raw, rx, rw, &mut out, &mut desc, &mut err) };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn causal_conv1d_silu_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "causal_conv1d_silu_backward";
        let f = self
            .session
            .loaded
            .vtable
            .causal_conv1d_silu_backward
            .ok_or_else(|| unsupported(OP))?;
        let rx = self.raw_tensor(OP, input)?;
        let rw = self.raw_tensor(OP, weight)?;
        let rg = self.raw_tensor(OP, grad_output)?;
        let (mut dx, mut dw) = (std::ptr::null_mut(), std::ptr::null_mut());
        let (mut dx_d, mut dw_d) = (
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
        );
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe {
            f(
                self.session.raw,
                rx,
                rw,
                rg,
                &mut dx,
                &mut dx_d,
                &mut dw,
                &mut dw_d,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        Ok((
            self.wrap_output(OP, dx, &dx_d)?,
            self.wrap_output(OP, dw, &dw_d)?,
        ))
    }

    fn gated_rms_norm_forward(
        &self,
        input: &Tensor,
        gate: &Tensor,
        weight: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "gated_rms_norm_forward";
        let f = self
            .session
            .loaded
            .vtable
            .gated_rms_norm_forward
            .ok_or_else(|| unsupported(OP))?;
        let rx = self.raw_tensor(OP, input)?;
        let rg = self.raw_tensor(OP, gate)?;
        let rw = self.raw_tensor(OP, weight)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe {
            f(
                self.session.raw,
                rx,
                rg,
                rw,
                eps,
                &mut out,
                &mut desc,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn gated_rms_norm_backward(
        &self,
        input: &Tensor,
        gate: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<GatedRmsGrad, OjasError> {
        const OP: &str = "gated_rms_norm_backward";
        let f = self
            .session
            .loaded
            .vtable
            .gated_rms_norm_backward
            .ok_or_else(|| unsupported(OP))?;
        let rx = self.raw_tensor(OP, input)?;
        let rga = self.raw_tensor(OP, gate)?;
        let rw = self.raw_tensor(OP, weight)?;
        let rgo = self.raw_tensor(OP, grad_output)?;
        let (mut dx, mut dg, mut dw) = (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        let (mut dx_d, mut dg_d, mut dw_d) = (
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
        );
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe {
            f(
                self.session.raw,
                rx,
                rga,
                rw,
                rgo,
                eps,
                &mut dx,
                &mut dx_d,
                &mut dg,
                &mut dg_d,
                &mut dw,
                &mut dw_d,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        Ok(GatedRmsGrad {
            input: self.wrap_output(OP, dx, &dx_d)?,
            gate: self.wrap_output(OP, dg, &dg_d)?,
            weight: self.wrap_output(OP, dw, &dw_d)?,
        })
    }

    fn gdn_log_decay_forward(
        &self,
        a: &Tensor,
        a_log: &Tensor,
        dt_bias: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "gdn_log_decay_forward";
        let f = self
            .session
            .loaded
            .vtable
            .gdn_log_decay_forward
            .ok_or_else(|| unsupported(OP))?;
        let ra = self.raw_tensor(OP, a)?;
        let ral = self.raw_tensor(OP, a_log)?;
        let rb = self.raw_tensor(OP, dt_bias)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe { f(self.session.raw, ra, ral, rb, &mut out, &mut desc, &mut err) };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn gdn_log_decay_backward(
        &self,
        a: &Tensor,
        a_log: &Tensor,
        dt_bias: &Tensor,
        grad_output: &Tensor,
    ) -> Result<GdnDecayGrad, OjasError> {
        const OP: &str = "gdn_log_decay_backward";
        let f = self
            .session
            .loaded
            .vtable
            .gdn_log_decay_backward
            .ok_or_else(|| unsupported(OP))?;
        let ra = self.raw_tensor(OP, a)?;
        let ral = self.raw_tensor(OP, a_log)?;
        let rb = self.raw_tensor(OP, dt_bias)?;
        let rg = self.raw_tensor(OP, grad_output)?;
        let (mut da, mut dal, mut db) = (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        let (mut da_d, mut dal_d, mut db_d) = (
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
            OjasPluginTensorDesc::default(),
        );
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe {
            f(
                self.session.raw,
                ra,
                ral,
                rb,
                rg,
                &mut da,
                &mut da_d,
                &mut dal,
                &mut dal_d,
                &mut db,
                &mut db_d,
                &mut err,
            )
        };
        self.check_code(OP, code, &scratch, &err)?;
        Ok(GdnDecayGrad {
            input: self.wrap_output(OP, da, &da_d)?,
            a_log: self.wrap_output(OP, dal, &dal_d)?,
            dt_bias: self.wrap_output(OP, db, &db_d)?,
        })
    }

    fn rope_partial_forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "rope_partial_forward";
        let f = self
            .session
            .loaded
            .vtable
            .rope_partial_forward
            .ok_or_else(|| unsupported(OP))?;
        let rx = self.raw_tensor(OP, x)?;
        let rc = self.raw_tensor(OP, cos)?;
        let rs = self.raw_tensor(OP, sin)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe { f(self.session.raw, rx, rc, rs, &mut out, &mut desc, &mut err) };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }

    fn rope_partial_backward(
        &self,
        grad_output: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "rope_partial_backward";
        let f = self
            .session
            .loaded
            .vtable
            .rope_partial_backward
            .ok_or_else(|| unsupported(OP))?;
        let rg = self.raw_tensor(OP, grad_output)?;
        let rc = self.raw_tensor(OP, cos)?;
        let rs = self.raw_tensor(OP, sin)?;
        let mut out = std::ptr::null_mut();
        let mut desc = OjasPluginTensorDesc::default();
        let mut scratch = ErrScratch::new();
        let mut err = scratch.as_abi();
        let code = unsafe { f(self.session.raw, rg, rc, rs, &mut out, &mut desc, &mut err) };
        self.check_code(OP, code, &scratch, &err)?;
        self.wrap_output(OP, out, &desc)
    }
}
