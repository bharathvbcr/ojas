//! Safe-math, fixed-order, contraction-disabled `Numerics::Exact` kernel launchers.
//!
//! Every kernel in this module lives in `kernels/exact_ops.metal`, which
//! `build.rs` compiles with `-fmetal-math-mode=safe -ffp-contract=off` and
//! keeps outside `FAST_MATH_ALLOWLIST`. Callers can dispatch these kernels
//! under `Numerics::Exact` without ever touching a fast-math shader.
//!
//! # Subnormals
//! Apple GPU hardware flushes f32 subnormals to zero regardless of compiler
//! flags. Bit-identity against `ojas-cpu` `Numerics::Exact` therefore holds on
//! all non-subnormal values; see `ojas_core::SubnormalMode::FlushToZero`.

use std::mem::size_of;

use crate::dispatch::{dispatch_1d, set_f32, set_gpu_buf_offset, set_u32};
use crate::runtime::GpuRuntime;
use crate::tensor::GpuBuffer;

/// Documented safe-math unary elementwise kernels in `kernels/exact_ops.metal`.
const UNARY_KERNELS: [&str; 3] = ["exact_silu_fwd_f32", "exact_sigmoid_fwd_f32", "exact_relu_fwd_f32"];

/// Documented safe-math binary elementwise kernels in `kernels/exact_ops.metal`.
const BINARY_KERNELS: [&str; 5] = [
    "exact_silu_bwd_f32",
    "exact_sigmoid_bwd_f32",
    "exact_relu_bwd_f32",
    "exact_mul_fwd_f32",
    "exact_residual_add_fwd_f32",
];

fn validate_unary_kernel(kernel_name: &str) -> Result<(), String> {
    if UNARY_KERNELS.contains(&kernel_name) {
        Ok(())
    } else {
        Err(format!(
            "exact_ops::unary_f32: unsupported kernel '{kernel_name}' (allowed: {:?})",
            UNARY_KERNELS
        ))
    }
}

fn validate_binary_kernel(kernel_name: &str) -> Result<(), String> {
    if BINARY_KERNELS.contains(&kernel_name) {
        Ok(())
    } else {
        Err(format!(
            "exact_ops::binary_f32: unsupported kernel '{kernel_name}' (allowed: {:?})",
            BINARY_KERNELS
        ))
    }
}

/// Supported modes for `exact_strided_unary`: 0=relu, 1=silu, 2=sigmoid, 6=scale.
const STRIDED_UNARY_MODES: [u32; 4] = [0, 1, 2, 6];

/// Supported modes for `exact_strided_binary`: 0=add, 1=mul.
const STRIDED_BINARY_MODES: [u32; 2] = [0, 1];

fn validate_strided_unary_mode(mode: u32) -> Result<(), String> {
    if STRIDED_UNARY_MODES.contains(&mode) {
        Ok(())
    } else {
        Err(format!(
            "exact_ops::strided_unary_f32: unsupported mode {mode} (allowed: {:?})",
            STRIDED_UNARY_MODES
        ))
    }
}

fn validate_strided_binary_mode(mode: u32) -> Result<(), String> {
    if STRIDED_BINARY_MODES.contains(&mode) {
        Ok(())
    } else {
        Err(format!(
            "exact_ops::strided_binary_f32: unsupported mode {mode} (allowed: {:?})",
            STRIDED_BINARY_MODES
        ))
    }
}

fn checked_byte_len<T>(count: usize, what: &str) -> Result<usize, String> {
    count
        .checked_mul(size_of::<T>())
        .ok_or_else(|| format!("{what}: byte length overflow for {count} elements"))
}

fn checked_elems_2d(rows: u32, cols: u32, what: &str) -> Result<usize, String> {
    (rows as usize)
        .checked_mul(cols as usize)
        .ok_or_else(|| format!("{what}: element count overflow ({rows} * {cols})"))
}

fn checked_elems_3d(a: u32, b: u32, c: u32, what: &str) -> Result<usize, String> {
    (a as usize)
        .checked_mul(b as usize)
        .and_then(|ab| ab.checked_mul(c as usize))
        .ok_or_else(|| format!("{what}: element count overflow ({a} * {b} * {c})"))
}

fn check_byte_range(nbytes: usize, off: usize, len: usize, what: &str) -> Result<(), String> {
    let end = off
        .checked_add(len)
        .ok_or_else(|| format!("{what}: byte range overflow (off={off}, len={len})"))?;
    if end > nbytes {
        return Err(format!(
            "{what}: byte range [{off}, {end}) exceeds buffer length {nbytes}"
        ));
    }
    Ok(())
}

fn require_buf_range(rt: &GpuRuntime, buf: &GpuBuffer, off: usize, len: usize, what: &str) -> Result<(), String> {
    if !buf.belongs_to(rt) {
        return Err(format!("{what}: buffer belongs to another runtime"));
    }
    check_byte_range(buf.nbytes(), off, len, what)
}

fn ranges_overlap(a_off: usize, a_len: usize, b_off: usize, b_len: usize) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let a_end = a_off.saturating_add(a_len);
    let b_end = b_off.saturating_add(b_len);
    a_off < b_end && b_off < a_end
}

fn check_no_overlap_ranges(a_off: usize, a_len: usize, b_off: usize, b_len: usize, what: &str) -> Result<(), String> {
    if ranges_overlap(a_off, a_len, b_off, b_len) {
        return Err(format!("{what}: overlapping buffer byte ranges"));
    }
    Ok(())
}

fn check_partial_overlap_ranges(
    a_off: usize,
    a_len: usize,
    b_off: usize,
    b_len: usize,
    what: &str,
) -> Result<(), String> {
    if ranges_overlap(a_off, a_len, b_off, b_len) && !(a_off == b_off && a_len == b_len) {
        return Err(format!("{what}: shifted or partial buffer overlap is not supported"));
    }
    Ok(())
}

fn reject_overlap(
    a: &GpuBuffer,
    a_off: usize,
    a_len: usize,
    b: &GpuBuffer,
    b_off: usize,
    b_len: usize,
    what: &str,
) -> Result<(), String> {
    if a.aliases(b) {
        check_no_overlap_ranges(a_off, a_len, b_off, b_len, what)?;
    }
    Ok(())
}

fn reject_partial_overlap(
    a: &GpuBuffer,
    a_off: usize,
    a_len: usize,
    b: &GpuBuffer,
    b_off: usize,
    b_len: usize,
    what: &str,
) -> Result<(), String> {
    if a.aliases(b) {
        check_partial_overlap_ranges(a_off, a_len, b_off, b_len, what)?;
    }
    Ok(())
}

/// Fixed-order RMSNorm forward: one thread per row.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_fwd_f32(
    rt: &GpuRuntime,
    x: &GpuBuffer,
    x_off: usize,
    w: &GpuBuffer,
    w_off: usize,
    y: &GpuBuffer,
    y_off: usize,
    rows: u32,
    dim: u32,
    eps: f32,
    status: &GpuBuffer,
    status_off: usize,
) -> Result<(), String> {
    const WHAT: &str = "exact_rms_norm_fwd_f32";
    let status_bytes = size_of::<u32>();
    require_buf_range(rt, status, status_off, status_bytes, "exact_rms_norm_fwd_f32 status")?;
    if rows == 0 || dim == 0 {
        return Ok(());
    }
    let xy_bytes = checked_byte_len::<f32>(checked_elems_2d(rows, dim, WHAT)?, WHAT)?;
    let w_bytes = checked_byte_len::<f32>(dim as usize, WHAT)?;
    require_buf_range(rt, x, x_off, xy_bytes, "exact_rms_norm_fwd_f32 x")?;
    require_buf_range(rt, w, w_off, w_bytes, "exact_rms_norm_fwd_f32 w")?;
    require_buf_range(rt, y, y_off, xy_bytes, "exact_rms_norm_fwd_f32 y")?;
    reject_overlap(y, y_off, xy_bytes, w, w_off, w_bytes, "exact_rms_norm_fwd_f32 y/w")?;
    reject_partial_overlap(y, y_off, xy_bytes, x, x_off, xy_bytes, "exact_rms_norm_fwd_f32 y/x")?;
    reject_overlap(
        y,
        y_off,
        xy_bytes,
        status,
        status_off,
        status_bytes,
        "exact_rms_norm_fwd_f32 y/status",
    )?;

    let pipe = rt.pipeline("exact_rms_norm_fwd_f32")?;
    dispatch_1d(rt, &pipe, rows as usize, |bnd| {
        set_gpu_buf_offset(bnd, x, x_off, 0);
        set_gpu_buf_offset(bnd, w, w_off, 1);
        set_gpu_buf_offset(bnd, y, y_off, 2);
        set_u32(bnd, rows, 3);
        set_u32(bnd, dim, 4);
        set_f32(bnd, eps, 5);
        set_gpu_buf_offset(bnd, status, status_off, 6);
    })
}

/// Fixed-order RMSNorm backward (dx + rstd): one thread per row.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_bwd_dx_f32(
    rt: &GpuRuntime,
    x: &GpuBuffer,
    x_off: usize,
    w: &GpuBuffer,
    w_off: usize,
    gy: &GpuBuffer,
    gy_off: usize,
    gx: &GpuBuffer,
    gx_off: usize,
    rstd_out: &GpuBuffer,
    rows: u32,
    dim: u32,
    eps: f32,
    status: &GpuBuffer,
    status_off: usize,
) -> Result<(), String> {
    const WHAT: &str = "exact_rms_norm_bwd_dx_f32";
    let status_bytes = size_of::<u32>();
    require_buf_range(rt, status, status_off, status_bytes, "exact_rms_norm_bwd_dx_f32 status")?;
    if rows == 0 || dim == 0 {
        return Ok(());
    }
    let data_bytes = checked_byte_len::<f32>(checked_elems_2d(rows, dim, WHAT)?, WHAT)?;
    let w_bytes = checked_byte_len::<f32>(dim as usize, WHAT)?;
    let rstd_bytes = checked_byte_len::<f32>(rows as usize, WHAT)?;
    require_buf_range(rt, x, x_off, data_bytes, "exact_rms_norm_bwd_dx_f32 x")?;
    require_buf_range(rt, w, w_off, w_bytes, "exact_rms_norm_bwd_dx_f32 w")?;
    require_buf_range(rt, gy, gy_off, data_bytes, "exact_rms_norm_bwd_dx_f32 gy")?;
    require_buf_range(rt, gx, gx_off, data_bytes, "exact_rms_norm_bwd_dx_f32 gx")?;
    require_buf_range(rt, rstd_out, 0, rstd_bytes, "exact_rms_norm_bwd_dx_f32 rstd_out")?;
    reject_overlap(
        gx,
        gx_off,
        data_bytes,
        w,
        w_off,
        w_bytes,
        "exact_rms_norm_bwd_dx_f32 gx/w",
    )?;
    reject_partial_overlap(
        gx,
        gx_off,
        data_bytes,
        x,
        x_off,
        data_bytes,
        "exact_rms_norm_bwd_dx_f32 gx/x",
    )?;
    reject_partial_overlap(
        gx,
        gx_off,
        data_bytes,
        gy,
        gy_off,
        data_bytes,
        "exact_rms_norm_bwd_dx_f32 gx/gy",
    )?;
    reject_overlap(
        rstd_out,
        0,
        rstd_bytes,
        x,
        x_off,
        data_bytes,
        "exact_rms_norm_bwd_dx_f32 rstd/x",
    )?;
    reject_overlap(
        rstd_out,
        0,
        rstd_bytes,
        w,
        w_off,
        w_bytes,
        "exact_rms_norm_bwd_dx_f32 rstd/w",
    )?;
    reject_overlap(
        rstd_out,
        0,
        rstd_bytes,
        gy,
        gy_off,
        data_bytes,
        "exact_rms_norm_bwd_dx_f32 rstd/gy",
    )?;
    reject_overlap(
        rstd_out,
        0,
        rstd_bytes,
        gx,
        gx_off,
        data_bytes,
        "exact_rms_norm_bwd_dx_f32 rstd/gx",
    )?;
    reject_overlap(
        gx,
        gx_off,
        data_bytes,
        status,
        status_off,
        status_bytes,
        "exact_rms_norm_bwd_dx_f32 gx/status",
    )?;
    reject_overlap(
        rstd_out,
        0,
        rstd_bytes,
        status,
        status_off,
        status_bytes,
        "exact_rms_norm_bwd_dx_f32 rstd/status",
    )?;

    let pipe = rt.pipeline("exact_rms_norm_bwd_dx_f32")?;
    dispatch_1d(rt, &pipe, rows as usize, |bnd| {
        set_gpu_buf_offset(bnd, x, x_off, 0);
        set_gpu_buf_offset(bnd, w, w_off, 1);
        set_gpu_buf_offset(bnd, gy, gy_off, 2);
        set_gpu_buf_offset(bnd, gx, gx_off, 3);
        set_gpu_buf_offset(bnd, rstd_out, 0, 4);
        set_u32(bnd, rows, 5);
        set_u32(bnd, dim, 6);
        set_f32(bnd, eps, 7);
        set_gpu_buf_offset(bnd, status, status_off, 8);
    })
}

/// Fixed-order RMSNorm backward (dw): one thread per column.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_bwd_dw_f32(
    rt: &GpuRuntime,
    x: &GpuBuffer,
    x_off: usize,
    rstd: &GpuBuffer,
    gy: &GpuBuffer,
    gy_off: usize,
    gw: &GpuBuffer,
    gw_off: usize,
    rows: u32,
    dim: u32,
    status: &GpuBuffer,
    status_off: usize,
) -> Result<(), String> {
    const WHAT: &str = "exact_rms_norm_bwd_dw_f32";
    let status_bytes = size_of::<u32>();
    require_buf_range(rt, status, status_off, status_bytes, "exact_rms_norm_bwd_dw_f32 status")?;
    if dim == 0 {
        return Ok(());
    }
    let data_bytes = checked_byte_len::<f32>(checked_elems_2d(rows, dim, WHAT)?, WHAT)?;
    let rstd_bytes = checked_byte_len::<f32>(rows as usize, WHAT)?;
    let gw_bytes = checked_byte_len::<f32>(dim as usize, WHAT)?;
    require_buf_range(rt, x, x_off, data_bytes, "exact_rms_norm_bwd_dw_f32 x")?;
    require_buf_range(rt, rstd, 0, rstd_bytes, "exact_rms_norm_bwd_dw_f32 rstd")?;
    require_buf_range(rt, gy, gy_off, data_bytes, "exact_rms_norm_bwd_dw_f32 gy")?;
    require_buf_range(rt, gw, gw_off, gw_bytes, "exact_rms_norm_bwd_dw_f32 gw")?;
    reject_overlap(
        gw,
        gw_off,
        gw_bytes,
        x,
        x_off,
        data_bytes,
        "exact_rms_norm_bwd_dw_f32 gw/x",
    )?;
    reject_overlap(
        gw,
        gw_off,
        gw_bytes,
        rstd,
        0,
        rstd_bytes,
        "exact_rms_norm_bwd_dw_f32 gw/rstd",
    )?;
    reject_overlap(
        gw,
        gw_off,
        gw_bytes,
        gy,
        gy_off,
        data_bytes,
        "exact_rms_norm_bwd_dw_f32 gw/gy",
    )?;
    reject_overlap(
        gw,
        gw_off,
        gw_bytes,
        status,
        status_off,
        status_bytes,
        "exact_rms_norm_bwd_dw_f32 gw/status",
    )?;

    let pipe = rt.pipeline("exact_rms_norm_bwd_dw_f32")?;
    dispatch_1d(rt, &pipe, dim as usize, |bnd| {
        set_gpu_buf_offset(bnd, x, x_off, 0);
        set_gpu_buf_offset(bnd, rstd, 0, 1);
        set_gpu_buf_offset(bnd, gy, gy_off, 2);
        set_gpu_buf_offset(bnd, gw, gw_off, 3);
        set_u32(bnd, rows, 4);
        set_u32(bnd, dim, 5);
        set_gpu_buf_offset(bnd, status, status_off, 6);
    })
}

/// Fixed-order Softmax forward: one thread per row.
#[allow(clippy::too_many_arguments)]
pub fn softmax_fwd_f32(
    rt: &GpuRuntime,
    x: &GpuBuffer,
    x_off: usize,
    y: &GpuBuffer,
    y_off: usize,
    rows: u32,
    dim: u32,
    status: &GpuBuffer,
    status_off: usize,
) -> Result<(), String> {
    const WHAT: &str = "exact_softmax_fwd_f32";
    let status_bytes = size_of::<u32>();
    require_buf_range(rt, status, status_off, status_bytes, "exact_softmax_fwd_f32 status")?;
    if rows == 0 || dim == 0 {
        return Ok(());
    }
    let bytes = checked_byte_len::<f32>(checked_elems_2d(rows, dim, WHAT)?, WHAT)?;
    require_buf_range(rt, x, x_off, bytes, "exact_softmax_fwd_f32 x")?;
    require_buf_range(rt, y, y_off, bytes, "exact_softmax_fwd_f32 y")?;
    reject_partial_overlap(y, y_off, bytes, x, x_off, bytes, "exact_softmax_fwd_f32 y/x")?;
    reject_overlap(
        y,
        y_off,
        bytes,
        status,
        status_off,
        status_bytes,
        "exact_softmax_fwd_f32 y/status",
    )?;

    let pipe = rt.pipeline("exact_softmax_fwd_f32")?;
    dispatch_1d(rt, &pipe, rows as usize, |bnd| {
        set_gpu_buf_offset(bnd, x, x_off, 0);
        set_gpu_buf_offset(bnd, y, y_off, 1);
        set_u32(bnd, rows, 2);
        set_u32(bnd, dim, 3);
        set_gpu_buf_offset(bnd, status, status_off, 4);
    })
}

/// Fixed-order Softmax backward (f64 dot): one thread per row.
#[allow(clippy::too_many_arguments)]
pub fn softmax_bwd_f32(
    rt: &GpuRuntime,
    y: &GpuBuffer,
    y_off: usize,
    gy: &GpuBuffer,
    gy_off: usize,
    gx: &GpuBuffer,
    gx_off: usize,
    rows: u32,
    dim: u32,
    status: &GpuBuffer,
    status_off: usize,
) -> Result<(), String> {
    const WHAT: &str = "exact_softmax_bwd_f32";
    let status_bytes = size_of::<u32>();
    require_buf_range(rt, status, status_off, status_bytes, "exact_softmax_bwd_f32 status")?;
    if rows == 0 || dim == 0 {
        return Ok(());
    }
    let bytes = checked_byte_len::<f32>(checked_elems_2d(rows, dim, WHAT)?, WHAT)?;
    require_buf_range(rt, y, y_off, bytes, "exact_softmax_bwd_f32 y")?;
    require_buf_range(rt, gy, gy_off, bytes, "exact_softmax_bwd_f32 gy")?;
    require_buf_range(rt, gx, gx_off, bytes, "exact_softmax_bwd_f32 gx")?;
    reject_partial_overlap(gx, gx_off, bytes, y, y_off, bytes, "exact_softmax_bwd_f32 gx/y")?;
    reject_partial_overlap(gx, gx_off, bytes, gy, gy_off, bytes, "exact_softmax_bwd_f32 gx/gy")?;
    reject_overlap(
        gx,
        gx_off,
        bytes,
        status,
        status_off,
        status_bytes,
        "exact_softmax_bwd_f32 gx/status",
    )?;

    let pipe = rt.pipeline("exact_softmax_bwd_f32")?;
    dispatch_1d(rt, &pipe, rows as usize, |bnd| {
        set_gpu_buf_offset(bnd, y, y_off, 0);
        set_gpu_buf_offset(bnd, gy, gy_off, 1);
        set_gpu_buf_offset(bnd, gx, gx_off, 2);
        set_u32(bnd, rows, 3);
        set_u32(bnd, dim, 4);
        set_gpu_buf_offset(bnd, status, status_off, 5);
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ExactSdpaParams {
    pub total_heads: u32,
    pub time: u32,
    pub dim: u32,
    pub scale: f32,
    pub kv_heads: u32,
    pub heads: u32,
    pub window: u32,
}

fn validate_sdpa_params(params: ExactSdpaParams) -> Result<(usize, usize), String> {
    const WHAT: &str = "exact_causal_sdpa_fwd_f32";
    if params.heads == 0 || params.kv_heads == 0 {
        return Err(format!("{WHAT}: heads and kv_heads must be non-zero"));
    }
    if !params.heads.is_multiple_of(params.kv_heads) {
        return Err(format!(
            "{WHAT}: heads ({}) must be divisible by kv_heads ({})",
            params.heads, params.kv_heads
        ));
    }
    if !params.total_heads.is_multiple_of(params.heads) {
        return Err(format!(
            "{WHAT}: total_heads ({}) must be divisible by heads ({})",
            params.total_heads, params.heads
        ));
    }
    let total_rows = (params.total_heads as usize)
        .checked_mul(params.time as usize)
        .ok_or_else(|| format!("{WHAT}: row count overflow"))?;
    let batch = params.total_heads / params.heads;
    let total_kv_heads = batch
        .checked_mul(params.kv_heads)
        .ok_or_else(|| format!("{WHAT}: kv head count overflow"))?;
    Ok((total_rows, total_kv_heads as usize))
}

fn sdpa_param_bytes(params: ExactSdpaParams) -> [u8; 28] {
    let mut bytes = [0u8; 28];
    bytes[0..4].copy_from_slice(&params.total_heads.to_ne_bytes());
    bytes[4..8].copy_from_slice(&params.time.to_ne_bytes());
    bytes[8..12].copy_from_slice(&params.dim.to_ne_bytes());
    bytes[12..16].copy_from_slice(&params.scale.to_ne_bytes());
    bytes[16..20].copy_from_slice(&params.kv_heads.to_ne_bytes());
    bytes[20..24].copy_from_slice(&params.heads.to_ne_bytes());
    bytes[24..28].copy_from_slice(&params.window.to_ne_bytes());
    bytes
}

/// Fixed-order Causal SDPA forward: one thread per `(bh, t)` query row.
#[allow(clippy::too_many_arguments)]
pub fn causal_sdpa_fwd_f32(
    rt: &GpuRuntime,
    q: &GpuBuffer,
    q_off: usize,
    k: &GpuBuffer,
    k_off: usize,
    v: &GpuBuffer,
    v_off: usize,
    out: &GpuBuffer,
    out_off: usize,
    lse: &GpuBuffer,
    lse_off: usize,
    params: ExactSdpaParams,
    status: &GpuBuffer,
    status_off: usize,
) -> Result<(), String> {
    const WHAT: &str = "exact_causal_sdpa_fwd_f32";
    let status_bytes = size_of::<u32>();
    require_buf_range(rt, status, status_off, status_bytes, "exact_causal_sdpa_fwd_f32 status")?;
    if params.total_heads == 0 || params.time == 0 {
        return Ok(());
    }
    let (total_rows, total_kv_heads) = validate_sdpa_params(params)?;
    let q_bytes = checked_byte_len::<f32>(
        checked_elems_3d(params.total_heads, params.time, params.dim, WHAT)?,
        WHAT,
    )?;
    let kv_elems = total_kv_heads
        .checked_mul(params.time as usize)
        .and_then(|n| n.checked_mul(params.dim as usize))
        .ok_or_else(|| format!("{WHAT}: kv element count overflow"))?;
    let kv_bytes = checked_byte_len::<f32>(kv_elems, WHAT)?;
    let lse_bytes = checked_byte_len::<f32>(total_rows, WHAT)?;

    require_buf_range(rt, q, q_off, q_bytes, "exact_causal_sdpa_fwd_f32 q")?;
    require_buf_range(rt, k, k_off, kv_bytes, "exact_causal_sdpa_fwd_f32 k")?;
    require_buf_range(rt, v, v_off, kv_bytes, "exact_causal_sdpa_fwd_f32 v")?;
    require_buf_range(rt, out, out_off, q_bytes, "exact_causal_sdpa_fwd_f32 out")?;
    require_buf_range(rt, lse, lse_off, lse_bytes, "exact_causal_sdpa_fwd_f32 lse")?;
    reject_overlap(
        out,
        out_off,
        q_bytes,
        q,
        q_off,
        q_bytes,
        "exact_causal_sdpa_fwd_f32 out/q",
    )?;
    reject_overlap(
        out,
        out_off,
        q_bytes,
        k,
        k_off,
        kv_bytes,
        "exact_causal_sdpa_fwd_f32 out/k",
    )?;
    reject_overlap(
        out,
        out_off,
        q_bytes,
        v,
        v_off,
        kv_bytes,
        "exact_causal_sdpa_fwd_f32 out/v",
    )?;
    reject_overlap(
        out,
        out_off,
        q_bytes,
        lse,
        lse_off,
        lse_bytes,
        "exact_causal_sdpa_fwd_f32 out/lse",
    )?;
    reject_overlap(
        lse,
        lse_off,
        lse_bytes,
        q,
        q_off,
        q_bytes,
        "exact_causal_sdpa_fwd_f32 lse/q",
    )?;
    reject_overlap(
        lse,
        lse_off,
        lse_bytes,
        k,
        k_off,
        kv_bytes,
        "exact_causal_sdpa_fwd_f32 lse/k",
    )?;
    reject_overlap(
        lse,
        lse_off,
        lse_bytes,
        v,
        v_off,
        kv_bytes,
        "exact_causal_sdpa_fwd_f32 lse/v",
    )?;
    reject_overlap(
        out,
        out_off,
        q_bytes,
        status,
        status_off,
        status_bytes,
        "exact_causal_sdpa_fwd_f32 out/status",
    )?;
    reject_overlap(
        lse,
        lse_off,
        lse_bytes,
        status,
        status_off,
        status_bytes,
        "exact_causal_sdpa_fwd_f32 lse/status",
    )?;

    let pipe = rt.pipeline("exact_causal_sdpa_fwd_f32")?;
    let bytes = sdpa_param_bytes(params);
    dispatch_1d(rt, &pipe, total_rows, |bnd| {
        set_gpu_buf_offset(bnd, q, q_off, 0);
        set_gpu_buf_offset(bnd, k, k_off, 1);
        set_gpu_buf_offset(bnd, v, v_off, 2);
        set_gpu_buf_offset(bnd, out, out_off, 3);
        set_gpu_buf_offset(bnd, lse, lse_off, 4);
        bnd.bind_bytes(&bytes, 5);
        set_gpu_buf_offset(bnd, status, status_off, 6);
    })
}

/// Fixed-order Causal SDPA backward: 4-pass (`delta`, `dq`, `dk`, `dv`) with no atomics.
#[allow(clippy::too_many_arguments)]
pub fn causal_sdpa_bwd_f32(
    rt: &GpuRuntime,
    q: &GpuBuffer,
    q_off: usize,
    k: &GpuBuffer,
    k_off: usize,
    v: &GpuBuffer,
    v_off: usize,
    out: &GpuBuffer,
    out_off: usize,
    lse: &GpuBuffer,
    lse_off: usize,
    gy: &GpuBuffer,
    gy_off: usize,
    delta: &GpuBuffer,
    gq: &GpuBuffer,
    gq_off: usize,
    gk: &GpuBuffer,
    gk_off: usize,
    gv: &GpuBuffer,
    gv_off: usize,
    params: ExactSdpaParams,
    status: &GpuBuffer,
    status_off: usize,
) -> Result<(), String> {
    const WHAT: &str = "exact_causal_sdpa_bwd_f32";
    let status_bytes = size_of::<u32>();
    require_buf_range(rt, status, status_off, status_bytes, "exact_causal_sdpa_bwd_f32 status")?;
    if params.total_heads == 0 || params.time == 0 || params.dim == 0 {
        return Ok(());
    }
    let (total_rows, total_kv_heads) = validate_sdpa_params(params)?;
    let total_kv_rows = total_kv_heads
        .checked_mul(params.time as usize)
        .ok_or_else(|| format!("{WHAT}: total kv rows overflow"))?;
    let q_bytes = checked_byte_len::<f32>(
        checked_elems_3d(params.total_heads, params.time, params.dim, WHAT)?,
        WHAT,
    )?;
    let kv_elems = total_kv_rows
        .checked_mul(params.dim as usize)
        .ok_or_else(|| format!("{WHAT}: kv element count overflow"))?;
    let kv_bytes = checked_byte_len::<f32>(kv_elems, WHAT)?;
    let lse_bytes = checked_byte_len::<f32>(total_rows, WHAT)?;

    require_buf_range(rt, q, q_off, q_bytes, "exact_causal_sdpa_bwd_f32 q")?;
    require_buf_range(rt, k, k_off, kv_bytes, "exact_causal_sdpa_bwd_f32 k")?;
    require_buf_range(rt, v, v_off, kv_bytes, "exact_causal_sdpa_bwd_f32 v")?;
    require_buf_range(rt, out, out_off, q_bytes, "exact_causal_sdpa_bwd_f32 out")?;
    require_buf_range(rt, lse, lse_off, lse_bytes, "exact_causal_sdpa_bwd_f32 lse")?;
    require_buf_range(rt, gy, gy_off, q_bytes, "exact_causal_sdpa_bwd_f32 gy")?;
    require_buf_range(rt, delta, 0, lse_bytes, "exact_causal_sdpa_bwd_f32 delta")?;
    require_buf_range(rt, gq, gq_off, q_bytes, "exact_causal_sdpa_bwd_f32 gq")?;
    require_buf_range(rt, gk, gk_off, kv_bytes, "exact_causal_sdpa_bwd_f32 gk")?;
    require_buf_range(rt, gv, gv_off, kv_bytes, "exact_causal_sdpa_bwd_f32 gv")?;
    reject_overlap(
        delta,
        0,
        lse_bytes,
        status,
        status_off,
        status_bytes,
        "exact_causal_sdpa_bwd_f32 delta/status",
    )?;
    reject_overlap(
        gq,
        gq_off,
        q_bytes,
        status,
        status_off,
        status_bytes,
        "exact_causal_sdpa_bwd_f32 gq/status",
    )?;
    reject_overlap(
        gk,
        gk_off,
        kv_bytes,
        status,
        status_off,
        status_bytes,
        "exact_causal_sdpa_bwd_f32 gk/status",
    )?;
    reject_overlap(
        gv,
        gv_off,
        kv_bytes,
        status,
        status_off,
        status_bytes,
        "exact_causal_sdpa_bwd_f32 gv/status",
    )?;

    let pipe_delta = rt.pipeline("exact_causal_sdpa_bwd_delta_f32")?;
    let pipe_dq = rt.pipeline("exact_causal_sdpa_bwd_dq_f32")?;
    let pipe_dk = rt.pipeline("exact_causal_sdpa_bwd_dk_f32")?;
    let pipe_dv = rt.pipeline("exact_causal_sdpa_bwd_dv_f32")?;

    let total_rows_u32 =
        u32::try_from(total_rows).map_err(|_| format!("{WHAT}: total_rows {total_rows} exceeds u32::MAX"))?;
    let bytes = sdpa_param_bytes(params);

    dispatch_1d(rt, &pipe_delta, total_rows, |bnd| {
        set_gpu_buf_offset(bnd, gy, gy_off, 0);
        set_gpu_buf_offset(bnd, out, out_off, 1);
        set_gpu_buf_offset(bnd, delta, 0, 2);
        bnd.bind_bytes(&total_rows_u32.to_ne_bytes(), 3);
        bnd.bind_bytes(&params.dim.to_ne_bytes(), 4);
        set_gpu_buf_offset(bnd, status, status_off, 5);
    })?;
    dispatch_1d(rt, &pipe_dq, total_rows, |bnd| {
        set_gpu_buf_offset(bnd, q, q_off, 0);
        set_gpu_buf_offset(bnd, k, k_off, 1);
        set_gpu_buf_offset(bnd, v, v_off, 2);
        set_gpu_buf_offset(bnd, gy, gy_off, 3);
        set_gpu_buf_offset(bnd, lse, lse_off, 4);
        set_gpu_buf_offset(bnd, delta, 0, 5);
        set_gpu_buf_offset(bnd, gq, gq_off, 6);
        bnd.bind_bytes(&bytes, 7);
        set_gpu_buf_offset(bnd, status, status_off, 8);
    })?;
    dispatch_1d(rt, &pipe_dk, total_kv_rows, |bnd| {
        set_gpu_buf_offset(bnd, q, q_off, 0);
        set_gpu_buf_offset(bnd, k, k_off, 1);
        set_gpu_buf_offset(bnd, v, v_off, 2);
        set_gpu_buf_offset(bnd, gy, gy_off, 3);
        set_gpu_buf_offset(bnd, lse, lse_off, 4);
        set_gpu_buf_offset(bnd, delta, 0, 5);
        set_gpu_buf_offset(bnd, gk, gk_off, 6);
        bnd.bind_bytes(&bytes, 7);
        set_gpu_buf_offset(bnd, status, status_off, 8);
    })?;
    dispatch_1d(rt, &pipe_dv, total_kv_rows, |bnd| {
        set_gpu_buf_offset(bnd, q, q_off, 0);
        set_gpu_buf_offset(bnd, k, k_off, 1);
        set_gpu_buf_offset(bnd, gy, gy_off, 2);
        set_gpu_buf_offset(bnd, lse, lse_off, 3);
        set_gpu_buf_offset(bnd, gv, gv_off, 4);
        bnd.bind_bytes(&bytes, 5);
        set_gpu_buf_offset(bnd, status, status_off, 6);
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ExactCeParams {
    pub rows: u32,
    pub vocab: u32,
    pub has_ignore: u32,
    pub ignore_index: u32,
    pub denom: f32,
}

fn ce_param_bytes(p: ExactCeParams) -> [u8; 20] {
    let mut bytes = [0u8; 20];
    bytes[0..4].copy_from_slice(&p.rows.to_ne_bytes());
    bytes[4..8].copy_from_slice(&p.vocab.to_ne_bytes());
    bytes[8..12].copy_from_slice(&p.has_ignore.to_ne_bytes());
    bytes[12..16].copy_from_slice(&p.ignore_index.to_ne_bytes());
    bytes[16..20].copy_from_slice(&p.denom.to_ne_bytes());
    bytes
}

/// Fixed-order Cross-Entropy forward (per-row loss).
#[allow(clippy::too_many_arguments)]
pub fn ce_fwd_rows_f32(
    rt: &GpuRuntime,
    logits: &GpuBuffer,
    logits_off: usize,
    targets: &GpuBuffer,
    targets_off: usize,
    row_loss: &GpuBuffer,
    params: ExactCeParams,
    status: &GpuBuffer,
    status_off: usize,
) -> Result<(), String> {
    const WHAT: &str = "exact_ce_fwd_rows_f32";
    let status_bytes = size_of::<u32>();
    require_buf_range(rt, status, status_off, status_bytes, "exact_ce_fwd_rows_f32 status")?;
    if params.rows == 0 {
        return Ok(());
    }
    if params.vocab == 0 {
        return Err(format!("{WHAT}: vocab must be > 0 when rows > 0"));
    }
    let logits_bytes = checked_byte_len::<f32>(checked_elems_2d(params.rows, params.vocab, WHAT)?, WHAT)?;
    let targets_bytes = checked_byte_len::<u32>(params.rows as usize, WHAT)?;
    let loss_bytes = checked_byte_len::<f32>(params.rows as usize, WHAT)?;
    require_buf_range(rt, logits, logits_off, logits_bytes, "exact_ce_fwd_rows_f32 logits")?;
    require_buf_range(rt, targets, targets_off, targets_bytes, "exact_ce_fwd_rows_f32 targets")?;
    require_buf_range(rt, row_loss, 0, loss_bytes, "exact_ce_fwd_rows_f32 row_loss")?;
    reject_overlap(
        row_loss,
        0,
        loss_bytes,
        logits,
        logits_off,
        logits_bytes,
        "exact_ce_fwd_rows_f32 row_loss/logits",
    )?;
    reject_overlap(
        row_loss,
        0,
        loss_bytes,
        targets,
        targets_off,
        targets_bytes,
        "exact_ce_fwd_rows_f32 row_loss/targets",
    )?;
    reject_overlap(
        row_loss,
        0,
        loss_bytes,
        status,
        status_off,
        status_bytes,
        "exact_ce_fwd_rows_f32 row_loss/status",
    )?;

    let pipe = rt.pipeline("exact_ce_fwd_rows_f32")?;
    let bytes = ce_param_bytes(params);
    dispatch_1d(rt, &pipe, params.rows as usize, |bnd| {
        set_gpu_buf_offset(bnd, logits, logits_off, 0);
        set_gpu_buf_offset(bnd, targets, targets_off, 1);
        set_gpu_buf_offset(bnd, row_loss, 0, 2);
        bnd.bind_bytes(&bytes, 3);
        set_gpu_buf_offset(bnd, status, status_off, 4);
    })
}

/// Fixed-order Cross-Entropy ascending mean reduction.
#[allow(clippy::too_many_arguments)]
pub fn ce_fwd_mean_f32(
    rt: &GpuRuntime,
    row_loss: &GpuBuffer,
    out_mean: &GpuBuffer,
    out_off: usize,
    rows: u32,
    denom: f32,
    status: &GpuBuffer,
    status_off: usize,
) -> Result<(), String> {
    const WHAT: &str = "exact_ce_fwd_mean_f32";
    let loss_bytes = checked_byte_len::<f32>(rows as usize, WHAT)?;
    let out_bytes = size_of::<f32>();
    let status_bytes = size_of::<u32>();
    require_buf_range(rt, row_loss, 0, loss_bytes, "exact_ce_fwd_mean_f32 row_loss")?;
    require_buf_range(rt, out_mean, out_off, out_bytes, "exact_ce_fwd_mean_f32 out_mean")?;
    require_buf_range(rt, status, status_off, status_bytes, "exact_ce_fwd_mean_f32 status")?;
    reject_overlap(
        out_mean,
        out_off,
        out_bytes,
        row_loss,
        0,
        loss_bytes,
        "exact_ce_fwd_mean_f32 out/row_loss",
    )?;
    reject_overlap(
        out_mean,
        out_off,
        out_bytes,
        status,
        status_off,
        status_bytes,
        "exact_ce_fwd_mean_f32 out/status",
    )?;

    let pipe = rt.pipeline("exact_ce_fwd_mean_f32")?;
    dispatch_1d(rt, &pipe, 1, |bnd| {
        set_gpu_buf_offset(bnd, row_loss, 0, 0);
        set_gpu_buf_offset(bnd, out_mean, out_off, 1);
        set_u32(bnd, rows, 2);
        set_f32(bnd, denom, 3);
        set_gpu_buf_offset(bnd, status, status_off, 4);
    })
}

/// Fixed-order Cross-Entropy backward.
#[allow(clippy::too_many_arguments)]
pub fn ce_bwd_f32(
    rt: &GpuRuntime,
    logits: &GpuBuffer,
    logits_off: usize,
    targets: &GpuBuffer,
    targets_off: usize,
    grad: &GpuBuffer,
    grad_off: usize,
    params: ExactCeParams,
    status: &GpuBuffer,
    status_off: usize,
) -> Result<(), String> {
    const WHAT: &str = "exact_ce_bwd_f32";
    let status_bytes = size_of::<u32>();
    require_buf_range(rt, status, status_off, status_bytes, "exact_ce_bwd_f32 status")?;
    if params.rows == 0 || params.vocab == 0 {
        return Ok(());
    }
    let logits_bytes = checked_byte_len::<f32>(checked_elems_2d(params.rows, params.vocab, WHAT)?, WHAT)?;
    let targets_bytes = checked_byte_len::<u32>(params.rows as usize, WHAT)?;
    require_buf_range(rt, logits, logits_off, logits_bytes, "exact_ce_bwd_f32 logits")?;
    require_buf_range(rt, targets, targets_off, targets_bytes, "exact_ce_bwd_f32 targets")?;
    require_buf_range(rt, grad, grad_off, logits_bytes, "exact_ce_bwd_f32 grad")?;
    reject_overlap(
        grad,
        grad_off,
        logits_bytes,
        targets,
        targets_off,
        targets_bytes,
        "exact_ce_bwd_f32 grad/targets",
    )?;
    reject_partial_overlap(
        grad,
        grad_off,
        logits_bytes,
        logits,
        logits_off,
        logits_bytes,
        "exact_ce_bwd_f32 grad/logits",
    )?;
    reject_overlap(
        grad,
        grad_off,
        logits_bytes,
        status,
        status_off,
        status_bytes,
        "exact_ce_bwd_f32 grad/status",
    )?;

    let pipe = rt.pipeline("exact_ce_bwd_f32")?;
    let bytes = ce_param_bytes(params);
    dispatch_1d(rt, &pipe, params.rows as usize, |bnd| {
        set_gpu_buf_offset(bnd, logits, logits_off, 0);
        set_gpu_buf_offset(bnd, targets, targets_off, 1);
        set_gpu_buf_offset(bnd, grad, grad_off, 2);
        bnd.bind_bytes(&bytes, 3);
        set_gpu_buf_offset(bnd, status, status_off, 4);
    })
}

/// Fixed-order unary elementwise exact dispatch (`exact_silu_fwd_f32`,
/// `exact_sigmoid_fwd_f32`, `exact_relu_fwd_f32`).
#[allow(clippy::too_many_arguments)]
pub fn unary_f32(
    rt: &GpuRuntime,
    kernel_name: &str,
    x: &GpuBuffer,
    x_off: usize,
    y: &GpuBuffer,
    y_off: usize,
    n: u32,
    status: &GpuBuffer,
    status_off: usize,
) -> Result<(), String> {
    validate_unary_kernel(kernel_name)?;
    let status_bytes = size_of::<u32>();
    require_buf_range(rt, status, status_off, status_bytes, "exact_ops::unary_f32 status")?;
    if n == 0 {
        return Ok(());
    }
    let bytes = checked_byte_len::<f32>(n as usize, kernel_name)?;
    require_buf_range(rt, x, x_off, bytes, "exact_ops::unary_f32 x")?;
    require_buf_range(rt, y, y_off, bytes, "exact_ops::unary_f32 y")?;
    reject_partial_overlap(y, y_off, bytes, x, x_off, bytes, "exact_ops::unary_f32 y/x")?;
    reject_overlap(
        y,
        y_off,
        bytes,
        status,
        status_off,
        status_bytes,
        "exact_ops::unary_f32 y/status",
    )?;

    let pipe = rt.pipeline(kernel_name)?;
    dispatch_1d(rt, &pipe, n as usize, |bnd| {
        set_gpu_buf_offset(bnd, x, x_off, 0);
        set_gpu_buf_offset(bnd, y, y_off, 1);
        set_u32(bnd, n, 2);
        set_gpu_buf_offset(bnd, status, status_off, 3);
    })
}

/// Fixed-order binary elementwise exact dispatch (`exact_silu_bwd_f32`,
/// `exact_sigmoid_bwd_f32`, `exact_relu_bwd_f32`, `exact_mul_fwd_f32`,
/// `exact_residual_add_fwd_f32`).
#[allow(clippy::too_many_arguments)]
pub fn binary_f32(
    rt: &GpuRuntime,
    kernel_name: &str,
    a: &GpuBuffer,
    a_off: usize,
    b: &GpuBuffer,
    b_off: usize,
    y: &GpuBuffer,
    y_off: usize,
    n: u32,
    status: &GpuBuffer,
    status_off: usize,
) -> Result<(), String> {
    validate_binary_kernel(kernel_name)?;
    let status_bytes = size_of::<u32>();
    require_buf_range(rt, status, status_off, status_bytes, "exact_ops::binary_f32 status")?;
    if n == 0 {
        return Ok(());
    }
    let bytes = checked_byte_len::<f32>(n as usize, kernel_name)?;
    require_buf_range(rt, a, a_off, bytes, "exact_ops::binary_f32 a")?;
    require_buf_range(rt, b, b_off, bytes, "exact_ops::binary_f32 b")?;
    require_buf_range(rt, y, y_off, bytes, "exact_ops::binary_f32 y")?;
    reject_partial_overlap(y, y_off, bytes, a, a_off, bytes, "exact_ops::binary_f32 y/a")?;
    reject_partial_overlap(y, y_off, bytes, b, b_off, bytes, "exact_ops::binary_f32 y/b")?;
    reject_overlap(
        y,
        y_off,
        bytes,
        status,
        status_off,
        status_bytes,
        "exact_ops::binary_f32 y/status",
    )?;

    let pipe = rt.pipeline(kernel_name)?;
    dispatch_1d(rt, &pipe, n as usize, |bnd| {
        set_gpu_buf_offset(bnd, a, a_off, 0);
        set_gpu_buf_offset(bnd, b, b_off, 1);
        set_gpu_buf_offset(bnd, y, y_off, 2);
        set_u32(bnd, n, 3);
        set_gpu_buf_offset(bnd, status, status_off, 4);
    })
}

/// Fixed-order scale forward (`exact_scale_fwd_f32`).
#[allow(clippy::too_many_arguments)]
pub fn scale_fwd_f32(
    rt: &GpuRuntime,
    x: &GpuBuffer,
    x_off: usize,
    y: &GpuBuffer,
    y_off: usize,
    n: u32,
    scale: f32,
    status: &GpuBuffer,
    status_off: usize,
) -> Result<(), String> {
    const WHAT: &str = "exact_scale_fwd_f32";
    let status_bytes = size_of::<u32>();
    require_buf_range(rt, status, status_off, status_bytes, "exact_scale_fwd_f32 status")?;
    if n == 0 {
        return Ok(());
    }
    let bytes = checked_byte_len::<f32>(n as usize, WHAT)?;
    require_buf_range(rt, x, x_off, bytes, "exact_scale_fwd_f32 x")?;
    require_buf_range(rt, y, y_off, bytes, "exact_scale_fwd_f32 y")?;
    reject_partial_overlap(y, y_off, bytes, x, x_off, bytes, "exact_scale_fwd_f32 y/x")?;
    reject_overlap(
        y,
        y_off,
        bytes,
        status,
        status_off,
        status_bytes,
        "exact_scale_fwd_f32 y/status",
    )?;

    let pipe = rt.pipeline("exact_scale_fwd_f32")?;
    dispatch_1d(rt, &pipe, n as usize, |bnd| {
        set_gpu_buf_offset(bnd, x, x_off, 0);
        set_gpu_buf_offset(bnd, y, y_off, 1);
        set_u32(bnd, n, 2);
        set_f32(bnd, scale, 3);
        set_gpu_buf_offset(bnd, status, status_off, 4);
    })
}

/// Zero-copy strided F32/F16 exact unary forward (`exact_strided_unary`).
///
/// Supported modes: `0=relu`, `1=silu`, `2=sigmoid`, `6=scale`.
/// Apple GPU flushes f32 subnormals to zero, so bit-identity with `ojas-cpu`
/// holds on normal values.
#[allow(clippy::too_many_arguments)]
pub fn strided_unary_f32(
    rt: &GpuRuntime,
    x: &GpuBuffer,
    x_off: usize,
    geom: &[u32],
    y: &GpuBuffer,
    y_off: usize,
    n: u32,
    rank: u32,
    mode: u32,
    is_f16: u32,
    scalar: f32,
    status: &GpuBuffer,
    status_off: usize,
) -> Result<(), String> {
    const WHAT: &str = "exact_strided_unary";
    validate_strided_unary_mode(mode)?;
    if is_f16 > 1 {
        return Err(format!("{WHAT}: is_f16 must be 0 or 1, got {is_f16}"));
    }
    let min_geom = (rank as usize)
        .checked_mul(2)
        .ok_or_else(|| format!("{WHAT}: rank {rank} overflows geometry length"))?;
    if geom.len() < min_geom || geom.is_empty() {
        return Err(format!(
            "{WHAT}: geom length {} is smaller than required {}",
            geom.len(),
            min_geom.max(1)
        ));
    }
    let elem_align = if is_f16 != 0 { 2usize } else { 4usize };
    if !x_off.is_multiple_of(elem_align) {
        return Err(format!("{WHAT}: x_off {x_off} is not {elem_align}-byte aligned"));
    }
    if !x.belongs_to(rt) {
        return Err(format!("{WHAT}: x buffer belongs to another runtime"));
    }
    if x_off > x.nbytes() {
        return Err(format!("{WHAT}: x_off {x_off} exceeds buffer length {}", x.nbytes()));
    }
    let status_bytes = size_of::<u32>();
    require_buf_range(rt, status, status_off, status_bytes, "exact_strided_unary status")?;
    if n == 0 {
        return Ok(());
    }
    let y_bytes = checked_byte_len::<f32>(n as usize, WHAT)?;
    require_buf_range(rt, y, y_off, y_bytes, "exact_strided_unary y")?;
    reject_overlap(
        y,
        y_off,
        y_bytes,
        status,
        status_off,
        status_bytes,
        "exact_strided_unary y/status",
    )?;

    let geom_bytes: Vec<u8> = geom.iter().flat_map(|w| w.to_ne_bytes()).collect();
    let x_off_u64 = x_off as u64;
    let pipe = rt.pipeline("exact_strided_unary")?;
    dispatch_1d(rt, &pipe, n as usize, |bnd| {
        set_gpu_buf_offset(bnd, x, 0, 0);
        bnd.bind_bytes(&geom_bytes, 1);
        set_gpu_buf_offset(bnd, y, y_off, 2);
        set_u32(bnd, n, 3);
        set_u32(bnd, rank, 4);
        set_u32(bnd, mode, 5);
        set_u32(bnd, is_f16, 6);
        bnd.bind_bytes(&x_off_u64.to_ne_bytes(), 7);
        set_f32(bnd, scalar, 8);
        set_gpu_buf_offset(bnd, status, status_off, 9);
    })
}

/// Zero-copy strided + broadcasted F32/F16 exact binary forward (`exact_strided_binary`).
///
/// Supported modes: `0=add`, `1=mul`.
/// Apple GPU flushes f32 subnormals to zero, so bit-identity with `ojas-cpu`
/// holds on normal values.
#[allow(clippy::too_many_arguments)]
pub fn strided_binary_f32(
    rt: &GpuRuntime,
    a: &GpuBuffer,
    a_off: usize,
    b: &GpuBuffer,
    b_off: usize,
    geom: &[u32],
    y: &GpuBuffer,
    y_off: usize,
    n: u32,
    rank: u32,
    mode: u32,
    flags: u32,
    status: &GpuBuffer,
    status_off: usize,
) -> Result<(), String> {
    const WHAT: &str = "exact_strided_binary";
    validate_strided_binary_mode(mode)?;
    if flags > 3 {
        return Err(format!("{WHAT}: flags must be in 0..=3, got {flags}"));
    }
    let min_geom = (rank as usize)
        .checked_mul(3)
        .ok_or_else(|| format!("{WHAT}: rank {rank} overflows geometry length"))?;
    if geom.len() < min_geom || geom.is_empty() {
        return Err(format!(
            "{WHAT}: geom length {} is smaller than required {}",
            geom.len(),
            min_geom.max(1)
        ));
    }
    let a_align = if (flags & 1) != 0 { 2usize } else { 4usize };
    let b_align = if (flags & 2) != 0 { 2usize } else { 4usize };
    if !a_off.is_multiple_of(a_align) {
        return Err(format!("{WHAT}: a_off {a_off} is not {a_align}-byte aligned"));
    }
    if !b_off.is_multiple_of(b_align) {
        return Err(format!("{WHAT}: b_off {b_off} is not {b_align}-byte aligned"));
    }
    if !a.belongs_to(rt) {
        return Err(format!("{WHAT}: a buffer belongs to another runtime"));
    }
    if !b.belongs_to(rt) {
        return Err(format!("{WHAT}: b buffer belongs to another runtime"));
    }
    if a_off > a.nbytes() {
        return Err(format!("{WHAT}: a_off {a_off} exceeds buffer length {}", a.nbytes()));
    }
    if b_off > b.nbytes() {
        return Err(format!("{WHAT}: b_off {b_off} exceeds buffer length {}", b.nbytes()));
    }
    let status_bytes = size_of::<u32>();
    require_buf_range(rt, status, status_off, status_bytes, "exact_strided_binary status")?;
    if n == 0 {
        return Ok(());
    }
    let y_bytes = checked_byte_len::<f32>(n as usize, WHAT)?;
    require_buf_range(rt, y, y_off, y_bytes, "exact_strided_binary y")?;
    reject_overlap(
        y,
        y_off,
        y_bytes,
        status,
        status_off,
        status_bytes,
        "exact_strided_binary y/status",
    )?;

    let geom_bytes: Vec<u8> = geom.iter().flat_map(|w| w.to_ne_bytes()).collect();
    let a_off_u64 = a_off as u64;
    let b_off_u64 = b_off as u64;
    let pipe = rt.pipeline("exact_strided_binary")?;
    dispatch_1d(rt, &pipe, n as usize, |bnd| {
        set_gpu_buf_offset(bnd, a, 0, 0);
        set_gpu_buf_offset(bnd, b, 0, 1);
        bnd.bind_bytes(&geom_bytes, 2);
        set_gpu_buf_offset(bnd, y, y_off, 3);
        set_u32(bnd, n, 4);
        set_u32(bnd, rank, 5);
        set_u32(bnd, mode, 6);
        set_u32(bnd, flags, 7);
        bnd.bind_bytes(&a_off_u64.to_ne_bytes(), 8);
        bnd.bind_bytes(&b_off_u64.to_ne_bytes(), 9);
        set_gpu_buf_offset(bnd, status, status_off, 10);
    })
}

fn adamw_param_bytes(n: u32, flags: u32, f64_scalars: [f64; 8]) -> [u8; 72] {
    let mut bytes = [0u8; 72];
    bytes[0..4].copy_from_slice(&n.to_ne_bytes());
    bytes[4..8].copy_from_slice(&flags.to_ne_bytes());
    for (idx, val) in f64_scalars.iter().enumerate() {
        let bits = val.to_bits();
        let hi = (bits >> 32) as u32;
        let lo = bits as u32;
        bytes[8 + idx * 8..8 + idx * 8 + 4].copy_from_slice(&hi.to_ne_bytes());
        bytes[8 + idx * 8 + 4..8 + idx * 8 + 8].copy_from_slice(&lo.to_ne_bytes());
    }
    bytes
}

/// Fixed-order transactional f64 AdamW check + apply.
///
/// The caller must initialize `bad_flag` (4 bytes at `bad_flag_off`) to `0u32` before calling,
/// keep all operand ranges exclusive through completion, and check `bad_flag` after
/// synchronizing if it needs to distinguish an applied step from a skipped non-finite step.
#[allow(clippy::too_many_arguments)]
pub fn adamw_step_f32(
    rt: &GpuRuntime,
    param: &GpuBuffer,
    param_off: usize,
    grad: &GpuBuffer,
    grad_off: usize,
    m1: &GpuBuffer,
    m1_off: usize,
    m2: &GpuBuffer,
    m2_off: usize,
    bad_flag: &GpuBuffer,
    bad_flag_off: usize,
    n: u32,
    flags: u32,
    f64_scalars: [f64; 8],
) -> Result<(), String> {
    const WHAT: &str = "exact_adamw_step_f32";
    let flag_bytes = size_of::<u32>();
    require_buf_range(rt, bad_flag, bad_flag_off, flag_bytes, "exact_adamw_step_f32 bad_flag")?;
    if n == 0 {
        return Ok(());
    }
    let bytes_n = checked_byte_len::<f32>(n as usize, WHAT)?;
    require_buf_range(rt, param, param_off, bytes_n, "exact_adamw_step_f32 param")?;
    require_buf_range(rt, grad, grad_off, bytes_n, "exact_adamw_step_f32 grad")?;
    require_buf_range(rt, m1, m1_off, bytes_n, "exact_adamw_step_f32 m1")?;
    require_buf_range(rt, m2, m2_off, bytes_n, "exact_adamw_step_f32 m2")?;

    // Mutable outputs (param, m1, m2, bad_flag) must be mutually disjoint and disjoint from grad.
    reject_overlap(
        param,
        param_off,
        bytes_n,
        m1,
        m1_off,
        bytes_n,
        "exact_adamw_step_f32 param/m1",
    )?;
    reject_overlap(
        param,
        param_off,
        bytes_n,
        m2,
        m2_off,
        bytes_n,
        "exact_adamw_step_f32 param/m2",
    )?;
    reject_overlap(
        param,
        param_off,
        bytes_n,
        grad,
        grad_off,
        bytes_n,
        "exact_adamw_step_f32 param/grad",
    )?;
    reject_overlap(
        param,
        param_off,
        bytes_n,
        bad_flag,
        bad_flag_off,
        flag_bytes,
        "exact_adamw_step_f32 param/bad_flag",
    )?;
    reject_overlap(m1, m1_off, bytes_n, m2, m2_off, bytes_n, "exact_adamw_step_f32 m1/m2")?;
    reject_overlap(
        m1,
        m1_off,
        bytes_n,
        grad,
        grad_off,
        bytes_n,
        "exact_adamw_step_f32 m1/grad",
    )?;
    reject_overlap(
        m1,
        m1_off,
        bytes_n,
        bad_flag,
        bad_flag_off,
        flag_bytes,
        "exact_adamw_step_f32 m1/bad_flag",
    )?;
    reject_overlap(
        m2,
        m2_off,
        bytes_n,
        grad,
        grad_off,
        bytes_n,
        "exact_adamw_step_f32 m2/grad",
    )?;
    reject_overlap(
        m2,
        m2_off,
        bytes_n,
        bad_flag,
        bad_flag_off,
        flag_bytes,
        "exact_adamw_step_f32 m2/bad_flag",
    )?;
    reject_overlap(
        bad_flag,
        bad_flag_off,
        flag_bytes,
        grad,
        grad_off,
        bytes_n,
        "exact_adamw_step_f32 bad_flag/grad",
    )?;

    let bytes = adamw_param_bytes(n, flags, f64_scalars);
    let check_pipe = rt.pipeline("exact_adamw_check_f32")?;
    let apply_pipe = rt.pipeline("exact_adamw_apply_f32")?;
    dispatch_1d(rt, &check_pipe, n as usize, |bnd| {
        set_gpu_buf_offset(bnd, param, param_off, 0);
        set_gpu_buf_offset(bnd, grad, grad_off, 1);
        set_gpu_buf_offset(bnd, m1, m1_off, 2);
        set_gpu_buf_offset(bnd, m2, m2_off, 3);
        set_gpu_buf_offset(bnd, bad_flag, bad_flag_off, 4);
        bnd.bind_bytes(&bytes, 5);
    })?;
    dispatch_1d(rt, &apply_pipe, n as usize, |bnd| {
        set_gpu_buf_offset(bnd, param, param_off, 0);
        set_gpu_buf_offset(bnd, grad, grad_off, 1);
        set_gpu_buf_offset(bnd, m1, m1_off, 2);
        set_gpu_buf_offset(bnd, m2, m2_off, 3);
        set_gpu_buf_offset(bnd, bad_flag, bad_flag_off, 4);
        bnd.bind_bytes(&bytes, 5);
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strided_mode_allowlists_accept_exact_and_reject_non_exact() {
        for mode in STRIDED_UNARY_MODES {
            assert!(validate_strided_unary_mode(mode).is_ok());
        }
        for mode in [3u32, 4, 5, 7, 8, 9, 10, 99] {
            assert!(validate_strided_unary_mode(mode).is_err());
        }
        for mode in STRIDED_BINARY_MODES {
            assert!(validate_strided_binary_mode(mode).is_ok());
        }
        for mode in [2u32, 3, 99] {
            assert!(validate_strided_binary_mode(mode).is_err());
        }
    }

    #[test]
    fn unary_and_binary_allowlists_accept_exact_and_reject_fast_math() {
        for name in UNARY_KERNELS {
            assert!(validate_unary_kernel(name).is_ok(), "{name} should be allowed");
            assert!(
                validate_binary_kernel(name).is_err(),
                "unary kernel {name} must not pass binary allowlist"
            );
        }
        for name in BINARY_KERNELS {
            assert!(validate_binary_kernel(name).is_ok(), "{name} should be allowed");
            assert!(
                validate_unary_kernel(name).is_err(),
                "binary kernel {name} must not pass unary allowlist"
            );
        }
        assert!(validate_unary_kernel("mlp_silu").is_err());
        assert!(validate_binary_kernel("mlp_silu").is_err());
        assert!(validate_unary_kernel("exact_adamw_apply_f32").is_err());
        assert!(validate_binary_kernel("exact_rms_norm_fwd_f32").is_err());
    }

    #[test]
    fn param_serialization_matches_metal_struct_layouts() {
        let sdpa = ExactSdpaParams {
            total_heads: 4,
            time: 8,
            dim: 16,
            scale: 0.25,
            kv_heads: 2,
            heads: 4,
            window: 0,
        };
        let sb = sdpa_param_bytes(sdpa);
        assert_eq!(u32::from_ne_bytes(sb[0..4].try_into().unwrap()), 4);
        assert_eq!(u32::from_ne_bytes(sb[4..8].try_into().unwrap()), 8);
        assert_eq!(u32::from_ne_bytes(sb[8..12].try_into().unwrap()), 16);
        assert_eq!(f32::from_ne_bytes(sb[12..16].try_into().unwrap()), 0.25);
        assert_eq!(u32::from_ne_bytes(sb[16..20].try_into().unwrap()), 2);
        assert_eq!(u32::from_ne_bytes(sb[20..24].try_into().unwrap()), 4);
        assert_eq!(u32::from_ne_bytes(sb[24..28].try_into().unwrap()), 0);

        let ce = ExactCeParams {
            rows: 3,
            vocab: 11,
            has_ignore: 1,
            ignore_index: 99,
            denom: 2.0,
        };
        let cb = ce_param_bytes(ce);
        assert_eq!(u32::from_ne_bytes(cb[0..4].try_into().unwrap()), 3);
        assert_eq!(u32::from_ne_bytes(cb[4..8].try_into().unwrap()), 11);
        assert_eq!(u32::from_ne_bytes(cb[8..12].try_into().unwrap()), 1);
        assert_eq!(u32::from_ne_bytes(cb[12..16].try_into().unwrap()), 99);
        assert_eq!(f32::from_ne_bytes(cb[16..20].try_into().unwrap()), 2.0);

        let scalars = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.999_999_999_999_999_9];
        let ab = adamw_param_bytes(32, 3, scalars);
        assert_eq!(u32::from_ne_bytes(ab[0..4].try_into().unwrap()), 32);
        assert_eq!(u32::from_ne_bytes(ab[4..8].try_into().unwrap()), 3);
        for (i, &v) in scalars.iter().enumerate() {
            let hi = u32::from_ne_bytes(ab[8 + i * 8..12 + i * 8].try_into().unwrap());
            let lo = u32::from_ne_bytes(ab[12 + i * 8..16 + i * 8].try_into().unwrap());
            let reconstructed = ((hi as u64) << 32) | (lo as u64);
            assert_eq!(reconstructed, v.to_bits());
        }
    }

    #[test]
    fn byte_range_and_overlap_checks_reject_out_of_bounds_and_shifted_aliases() {
        assert!(check_byte_range(16, 0, 16, "ok").is_ok());
        assert!(check_byte_range(16, 12, 4, "ok").is_ok());
        assert!(check_byte_range(16, 12, 8, "oob").is_err());
        assert!(check_byte_range(16, usize::MAX, 4, "overflow").is_err());

        // Disjoint slices of the same buffer are allowed.
        assert!(check_no_overlap_ranges(0, 16, 16, 16, "disjoint").is_ok());
        assert!(check_partial_overlap_ranges(0, 16, 16, 16, "disjoint").is_ok());

        // Exact same-range in-place is allowed by partial-overlap check, rejected by no-overlap.
        assert!(check_partial_overlap_ranges(8, 16, 8, 16, "inplace").is_ok());
        assert!(check_no_overlap_ranges(8, 16, 8, 16, "alias").is_err());

        // Shifted overlap is rejected by both.
        assert!(check_partial_overlap_ranges(0, 16, 4, 16, "shifted").is_err());
        assert!(check_no_overlap_ranges(0, 16, 4, 16, "shifted").is_err());
    }

    #[test]
    fn sdpa_param_validation_checks_head_divisibility() {
        let ok = ExactSdpaParams {
            total_heads: 8,
            time: 4,
            dim: 8,
            scale: 0.5,
            kv_heads: 2,
            heads: 4,
            window: 0,
        };
        assert_eq!(validate_sdpa_params(ok).unwrap(), (32, 4));

        let bad_zero = ExactSdpaParams { kv_heads: 0, ..ok };
        assert!(validate_sdpa_params(bad_zero).is_err());

        let bad_div = ExactSdpaParams { kv_heads: 3, ..ok };
        assert!(validate_sdpa_params(bad_div).is_err());

        let bad_batch = ExactSdpaParams { total_heads: 6, ..ok };
        assert!(validate_sdpa_params(bad_batch).is_err());
    }
}
