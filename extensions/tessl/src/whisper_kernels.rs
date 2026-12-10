//! Safe, shape-validated Metal 4 GPU launchers for `kernels/whisper.metal`.
//!
//! Every entry point validates dimensions, scalar finiteness, buffer runtimes,
//! element capacities, disjoint write aliases, and pipeline threadgroup limits
//! before allocating any scratch buffer or encoding any dispatch. Malformed
//! inputs fail closed with `Err` and zero dispatches.

use std::sync::Arc;

use objc2_metal::MTLComputePipelineState;

use crate::dispatch::{check_threadgroup_limit, dispatch_2d, dispatch_2d_tg, set_f32, set_gpu_buf, set_u32};
use crate::nn::{dispatch_tg_1d, reduce_tptg, require, require_disjoint_writes, require_disjoint_writes_opt};
use crate::runtime::GpuRuntime;
use crate::tensor::GpuBuffer;

/// Standard Whisper attention head dimension across tiny..large-v3-turbo.
pub const WHISPER_HEAD_DIM: u32 = 64;
/// Standard Whisper STFT window length (25 ms at 16 kHz).
pub const WHISPER_N_FFT: u32 = 400;
/// Number of one-sided frequency bins (`WHISPER_N_FFT / 2 + 1`).
pub const WHISPER_N_FREQ_BINS: u32 = 201;
/// Sentinel entry in `CrossAttnAlign::head_slots` meaning "do not capture this head".
pub const WHISPER_ALIGN_SKIP_HEAD: u32 = u32::MAX;
/// Maximum supported odd median filter width in `align_zscore_median_mean_f32`.
pub const WHISPER_MAX_MEDFILT_WIDTH: u32 = 15;

const CROSS_ATTN_TG: usize = 256;
const STFT_TG: usize = 256;
const MEL_BLOCK_TG: usize = 256;

/// Input memory layout for [`conv1d_im2col_k3_f32`], [`conv1d_im2col_k3_bf16`],
/// and [`conv1d_im2col_k3_f16`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Conv1dInputLayout {
    /// `[C_in, T_in]` row-major (e.g. Whisper log-mel `[n_mels, 3000]` feeding `conv1`).
    ChannelsFirst,
    /// `[T_in, C_in]` row-major (e.g. `conv1` GEMM output `[3000, d_model]` feeding `conv2`).
    TimeFirst,
}

/// Optional alignment weight capture configuration for [`cross_attn_h64_f32`],
/// [`cross_attn_h64_bf16`], and [`cross_attn_h64_f16`].
#[derive(Clone, Copy)]
pub struct CrossAttnAlign<'a> {
    /// `[heads]` u32 buffer: `WHISPER_ALIGN_SKIP_HEAD` skips the head; any value
    /// `slot < n_align` writes post-softmax weights into `out[slot, t_q, t_k]`.
    pub head_slots: &'a GpuBuffer,
    /// `[n_align, T_q, T_enc]` f32 buffer receiving post-softmax probabilities.
    pub out: &'a GpuBuffer,
    /// Number of alignment slots allocated in `out`.
    pub n_align: u32,
}

fn elems(dims: &[u32], what: &str) -> Result<usize, String> {
    dims.iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
        .ok_or_else(|| format!("{what}: element count {dims:?} overflows usize"))
}

fn check_eps(eps: f32, what: &str) -> Result<(), String> {
    if eps.is_finite() && eps > 0.0 {
        Ok(())
    } else {
        Err(format!("{what}: eps must be finite and positive, got {eps}"))
    }
}

/// Output time steps of a `kernel_size = 3, padding = 1` 1D convolution with
/// `stride` in `{1, 2}`: `(t_in - 1) / stride + 1`.
pub fn conv1d_k3_out_len(t_in: u32, stride: u32) -> Result<u32, String> {
    if t_in == 0 {
        return Err("whisper::conv1d_k3_out_len: t_in must be non-zero".into());
    }
    if stride != 1 && stride != 2 {
        return Err(format!(
            "whisper::conv1d_k3_out_len: stride must be 1 or 2, got {stride}"
        ));
    }
    Ok((t_in - 1) / stride + 1)
}

#[allow(clippy::too_many_arguments)]
fn conv1d_im2col_k3_dispatch<OutT>(
    rt: &Arc<GpuRuntime>,
    entry: &str,
    what: &str,
    x: &GpuBuffer,
    out: &GpuBuffer,
    c_in: u32,
    t_in: u32,
    stride: u32,
    layout: Conv1dInputLayout,
) -> Result<u32, String> {
    if c_in == 0 || t_in == 0 {
        return Err(format!("{what}: c_in ({c_in}) and t_in ({t_in}) must be non-zero"));
    }
    let t_out = conv1d_k3_out_len(t_in, stride)?;
    let col_width = c_in
        .checked_mul(3)
        .ok_or_else(|| format!("{what}: 3 * c_in ({c_in}) overflows u32"))?;
    let x_elems = elems(&[c_in, t_in], what)?;
    let out_elems = elems(&[t_out, col_width], what)?;
    require::<f32>(rt, x, x_elems, format_args!("{what} x"))?;
    require::<OutT>(rt, out, out_elems, format_args!("{what} out"))?;
    require_disjoint_writes(what, &[("out", out)], &[("x", x)])?;

    let p = rt.pipeline(entry)?;
    let time_first = u32::from(layout == Conv1dInputLayout::TimeFirst);
    dispatch_2d(rt, &p, col_width as usize, t_out as usize, |bnd| {
        set_gpu_buf(bnd, x, 0);
        set_gpu_buf(bnd, out, 1);
        set_u32(bnd, c_in, 2);
        set_u32(bnd, t_in, 3);
        set_u32(bnd, t_out, 4);
        set_u32(bnd, stride, 5);
        set_u32(bnd, time_first, 6);
    })?;
    Ok(t_out)
}

/// Convert `x` (`[C_in, T_in]` or `[T_in, C_in]`, f32) into `[T_out, 3 * C_in]` f32
/// with `padding = 1` and `stride` in `{1, 2}`, ready for NT GEMM against PyTorch
/// `[C_out, C_in, 3]` weights. Returns `T_out`.
pub fn conv1d_im2col_k3_f32(
    rt: &Arc<GpuRuntime>,
    x: &GpuBuffer,
    out: &GpuBuffer,
    c_in: u32,
    t_in: u32,
    stride: u32,
    layout: Conv1dInputLayout,
) -> Result<u32, String> {
    conv1d_im2col_k3_dispatch::<f32>(
        rt,
        "whisper_conv1d_im2col_k3_f32",
        "whisper::conv1d_im2col_k3_f32",
        x,
        out,
        c_in,
        t_in,
        stride,
        layout,
    )
}

/// [`conv1d_im2col_k3_f32`] storing narrowed bf16 (`u16` elements) into `out`.
pub fn conv1d_im2col_k3_bf16(
    rt: &Arc<GpuRuntime>,
    x: &GpuBuffer,
    out: &GpuBuffer,
    c_in: u32,
    t_in: u32,
    stride: u32,
    layout: Conv1dInputLayout,
) -> Result<u32, String> {
    conv1d_im2col_k3_dispatch::<u16>(
        rt,
        "whisper_conv1d_im2col_k3_bf16",
        "whisper::conv1d_im2col_k3_bf16",
        x,
        out,
        c_in,
        t_in,
        stride,
        layout,
    )
}

/// [`conv1d_im2col_k3_f32`] storing narrowed IEEE f16 (`u16` elements) into `out`.
pub fn conv1d_im2col_k3_f16(
    rt: &Arc<GpuRuntime>,
    x: &GpuBuffer,
    out: &GpuBuffer,
    c_in: u32,
    t_in: u32,
    stride: u32,
    layout: Conv1dInputLayout,
) -> Result<u32, String> {
    conv1d_im2col_k3_dispatch::<u16>(
        rt,
        "whisper_conv1d_im2col_k3_f16",
        "whisper::conv1d_im2col_k3_f16",
        x,
        out,
        c_in,
        t_in,
        stride,
        layout,
    )
}

/// In place: `x[r, c] = gelu_erf(x[r, c] + bias[c])` (or `gelu_erf(x[r, c])` when `bias` is `None`).
pub fn bias_gelu_erf_f32(
    rt: &Arc<GpuRuntime>,
    x: &GpuBuffer,
    bias: Option<&GpuBuffer>,
    rows: u32,
    cols: u32,
) -> Result<(), String> {
    const WHAT: &str = "whisper::bias_gelu_erf_f32";
    if rows == 0 || cols == 0 {
        return Err(format!("{WHAT}: rows ({rows}) and cols ({cols}) must be non-zero"));
    }
    let n = elems(&[rows, cols], WHAT)?;
    require::<f32>(rt, x, n, "bias_gelu_erf_f32 x")?;
    if let Some(b) = bias {
        require::<f32>(rt, b, cols as usize, "bias_gelu_erf_f32 bias")?;
        require_disjoint_writes(WHAT, &[("x", x)], &[("bias", b)])?;
    }
    let p = rt.pipeline("whisper_bias_gelu_erf_f32")?;
    let has_bias = u32::from(bias.is_some());
    let bias_buf = bias.unwrap_or(x);
    dispatch_2d(rt, &p, cols as usize, rows as usize, |bnd| {
        set_gpu_buf(bnd, x, 0);
        set_gpu_buf(bnd, bias_buf, 1);
        set_u32(bnd, rows, 2);
        set_u32(bnd, cols, 3);
        set_u32(bnd, has_bias, 4);
    })
}

#[allow(clippy::too_many_arguments)]
fn bias_gelu_erf_cast_dispatch(
    rt: &Arc<GpuRuntime>,
    entry: &str,
    what: &str,
    x: &GpuBuffer,
    bias: Option<&GpuBuffer>,
    out: &GpuBuffer,
    rows: u32,
    cols: u32,
) -> Result<(), String> {
    if rows == 0 || cols == 0 {
        return Err(format!("{what}: rows ({rows}) and cols ({cols}) must be non-zero"));
    }
    let n = elems(&[rows, cols], what)?;
    require::<f32>(rt, x, n, format_args!("{what} x"))?;
    require::<u16>(rt, out, n, format_args!("{what} out"))?;
    if let Some(b) = bias {
        require::<f32>(rt, b, cols as usize, format_args!("{what} bias"))?;
    }
    require_disjoint_writes_opt(
        what,
        &[Some(("out", out))],
        &[Some(("x", x)), bias.map(|b| ("bias", b))],
    )?;
    let p = rt.pipeline(entry)?;
    let has_bias = u32::from(bias.is_some());
    let bias_buf = bias.unwrap_or(x);
    dispatch_2d(rt, &p, cols as usize, rows as usize, |bnd| {
        set_gpu_buf(bnd, x, 0);
        set_gpu_buf(bnd, bias_buf, 1);
        set_gpu_buf(bnd, out, 2);
        set_u32(bnd, rows, 3);
        set_u32(bnd, cols, 4);
        set_u32(bnd, has_bias, 5);
    })
}

/// `out[r, c] = bf16(gelu_erf(x[r, c] + bias[c]))` (f32 input -> bf16 output).
pub fn bias_gelu_erf_cast_bf16(
    rt: &Arc<GpuRuntime>,
    x: &GpuBuffer,
    bias: Option<&GpuBuffer>,
    out: &GpuBuffer,
    rows: u32,
    cols: u32,
) -> Result<(), String> {
    bias_gelu_erf_cast_dispatch(
        rt,
        "whisper_bias_gelu_erf_cast_bf16",
        "whisper::bias_gelu_erf_cast_bf16",
        x,
        bias,
        out,
        rows,
        cols,
    )
}

/// `out[r, c] = f16(gelu_erf(x[r, c] + bias[c]))` (f32 input -> IEEE f16 output).
pub fn bias_gelu_erf_cast_f16(
    rt: &Arc<GpuRuntime>,
    x: &GpuBuffer,
    bias: Option<&GpuBuffer>,
    out: &GpuBuffer,
    rows: u32,
    cols: u32,
) -> Result<(), String> {
    bias_gelu_erf_cast_dispatch(
        rt,
        "whisper_bias_gelu_erf_cast_f16",
        "whisper::bias_gelu_erf_cast_f16",
        x,
        bias,
        out,
        rows,
        cols,
    )
}

/// In place: `x[r, d] += pos[pos_offset + r, d]` for `x: [rows, dim]` and `pos: [max_pos, dim]`.
pub fn add_pos_f32(
    rt: &Arc<GpuRuntime>,
    x: &GpuBuffer,
    pos: &GpuBuffer,
    rows: u32,
    dim: u32,
    pos_offset: u32,
    max_pos: u32,
) -> Result<(), String> {
    const WHAT: &str = "whisper::add_pos_f32";
    if rows == 0 || dim == 0 || max_pos == 0 {
        return Err(format!(
            "{WHAT}: rows ({rows}), dim ({dim}), and max_pos ({max_pos}) must be non-zero"
        ));
    }
    let end_pos = pos_offset
        .checked_add(rows)
        .ok_or_else(|| format!("{WHAT}: pos_offset ({pos_offset}) + rows ({rows}) overflows u32"))?;
    if end_pos > max_pos {
        return Err(format!(
            "{WHAT}: position range {pos_offset}..{end_pos} exceeds max_pos {max_pos}"
        ));
    }
    require::<f32>(rt, x, elems(&[rows, dim], WHAT)?, "add_pos_f32 x")?;
    require::<f32>(rt, pos, elems(&[max_pos, dim], WHAT)?, "add_pos_f32 pos")?;
    require_disjoint_writes(WHAT, &[("x", x)], &[("pos", pos)])?;

    let p = rt.pipeline("whisper_add_pos_f32")?;
    dispatch_2d(rt, &p, dim as usize, rows as usize, |bnd| {
        set_gpu_buf(bnd, x, 0);
        set_gpu_buf(bnd, pos, 1);
        set_u32(bnd, rows, 2);
        set_u32(bnd, dim, 3);
        set_u32(bnd, pos_offset, 4);
    })
}

/// Decoder embedding lookup: `out[r, d] = tok[ids[r], d] + pos[pos_offset + r, d]`.
///
/// An out-of-range device token ID `ids[r] >= vocab` is clamped before reading
/// `tok` and writes quiet-NaN (`0x7fc00000u`) across row `r`.
#[allow(clippy::too_many_arguments)]
pub fn embed_token_pos_f32(
    rt: &Arc<GpuRuntime>,
    ids: &GpuBuffer,
    tok: &GpuBuffer,
    pos: &GpuBuffer,
    out: &GpuBuffer,
    rows: u32,
    dim: u32,
    vocab: u32,
    pos_offset: u32,
    max_pos: u32,
) -> Result<(), String> {
    const WHAT: &str = "whisper::embed_token_pos_f32";
    if rows == 0 || dim == 0 || vocab == 0 || max_pos == 0 {
        return Err(format!(
            "{WHAT}: rows ({rows}), dim ({dim}), vocab ({vocab}), and max_pos ({max_pos}) must be non-zero"
        ));
    }
    let end_pos = pos_offset
        .checked_add(rows)
        .ok_or_else(|| format!("{WHAT}: pos_offset ({pos_offset}) + rows ({rows}) overflows u32"))?;
    if end_pos > max_pos {
        return Err(format!(
            "{WHAT}: position range {pos_offset}..{end_pos} exceeds max_pos {max_pos}"
        ));
    }
    require::<u32>(rt, ids, rows as usize, "embed_token_pos_f32 ids")?;
    require::<f32>(rt, tok, elems(&[vocab, dim], WHAT)?, "embed_token_pos_f32 tok")?;
    require::<f32>(rt, pos, elems(&[max_pos, dim], WHAT)?, "embed_token_pos_f32 pos")?;
    require::<f32>(rt, out, elems(&[rows, dim], WHAT)?, "embed_token_pos_f32 out")?;
    require_disjoint_writes(WHAT, &[("out", out)], &[("ids", ids), ("tok", tok), ("pos", pos)])?;

    let p = rt.pipeline("whisper_embed_token_pos_f32")?;
    dispatch_2d(rt, &p, dim as usize, rows as usize, |bnd| {
        set_gpu_buf(bnd, ids, 0);
        set_gpu_buf(bnd, tok, 1);
        set_gpu_buf(bnd, pos, 2);
        set_gpu_buf(bnd, out, 3);
        set_u32(bnd, rows, 4);
        set_u32(bnd, dim, 5);
        set_u32(bnd, vocab, 6);
        set_u32(bnd, pos_offset, 7);
    })
}

/// In place: `resid[r, d] += y[r, d] + bias[d]` (or `resid[r, d] += y[r, d]` when `bias` is `None`).
pub fn residual_add_f32(
    rt: &Arc<GpuRuntime>,
    resid: &GpuBuffer,
    y: &GpuBuffer,
    bias: Option<&GpuBuffer>,
    rows: u32,
    dim: u32,
) -> Result<(), String> {
    const WHAT: &str = "whisper::residual_add_f32";
    if rows == 0 || dim == 0 {
        return Err(format!("{WHAT}: rows ({rows}) and dim ({dim}) must be non-zero"));
    }
    let n = elems(&[rows, dim], WHAT)?;
    require::<f32>(rt, resid, n, "residual_add_f32 resid")?;
    require::<f32>(rt, y, n, "residual_add_f32 y")?;
    if let Some(b) = bias {
        require::<f32>(rt, b, dim as usize, "residual_add_f32 bias")?;
    }
    require_disjoint_writes_opt(
        WHAT,
        &[Some(("resid", resid))],
        &[Some(("y", y)), bias.map(|b| ("bias", b))],
    )?;

    let p = rt.pipeline("whisper_residual_add_f32")?;
    let has_bias = u32::from(bias.is_some());
    let bias_buf = bias.unwrap_or(y);
    dispatch_2d(rt, &p, dim as usize, rows as usize, |bnd| {
        set_gpu_buf(bnd, resid, 0);
        set_gpu_buf(bnd, y, 1);
        set_gpu_buf(bnd, bias_buf, 2);
        set_u32(bnd, rows, 3);
        set_u32(bnd, dim, 4);
        set_u32(bnd, has_bias, 5);
    })
}

/// Two-pass f32 LayerNorm delegating to [`crate::bert::layer_norm`] (refuses `rows == 0`).
#[allow(clippy::too_many_arguments)]
pub fn layer_norm_f32(
    rt: &Arc<GpuRuntime>,
    x: &GpuBuffer,
    w: &GpuBuffer,
    b: &GpuBuffer,
    out: &GpuBuffer,
    rows: u32,
    dim: u32,
    eps: f32,
) -> Result<(), String> {
    if rows == 0 {
        return Err("whisper::layer_norm_f32: rows must be non-zero".into());
    }
    crate::bert::layer_norm(rt, x, w, b, out, rows, dim, eps)
}

#[allow(clippy::too_many_arguments)]
fn layer_norm_cast_dispatch(
    rt: &Arc<GpuRuntime>,
    entry: &str,
    what: &str,
    x: &GpuBuffer,
    w: &GpuBuffer,
    b: &GpuBuffer,
    out: &GpuBuffer,
    rows: u32,
    dim: u32,
    eps: f32,
) -> Result<(), String> {
    check_eps(eps, what)?;
    if rows == 0 || dim == 0 {
        return Err(format!("{what}: rows ({rows}) and dim ({dim}) must be non-zero"));
    }
    let n = elems(&[rows, dim], what)?;
    require::<f32>(rt, x, n, format_args!("{what} x"))?;
    require::<f32>(rt, w, dim as usize, format_args!("{what} w"))?;
    require::<f32>(rt, b, dim as usize, format_args!("{what} b"))?;
    require::<u16>(rt, out, n, format_args!("{what} out"))?;
    require_disjoint_writes(what, &[("out", out)], &[("x", x), ("w", w), ("b", b)])?;

    let p = rt.pipeline(entry)?;
    let tptg = reduce_tptg(p.maxTotalThreadsPerThreadgroup(), dim as usize);
    dispatch_tg_1d(rt, &p, rows as usize, tptg, None, |bnd| {
        set_gpu_buf(bnd, x, 0);
        set_gpu_buf(bnd, w, 1);
        set_gpu_buf(bnd, b, 2);
        set_gpu_buf(bnd, out, 3);
        set_u32(bnd, rows, 4);
        set_u32(bnd, dim, 5);
        set_f32(bnd, eps, 6);
    })
}

/// Two-pass f32 LayerNorm storing narrowed bf16 (`u16` elements) into `out`.
#[allow(clippy::too_many_arguments)]
pub fn layer_norm_cast_bf16(
    rt: &Arc<GpuRuntime>,
    x: &GpuBuffer,
    w: &GpuBuffer,
    b: &GpuBuffer,
    out: &GpuBuffer,
    rows: u32,
    dim: u32,
    eps: f32,
) -> Result<(), String> {
    layer_norm_cast_dispatch(
        rt,
        "whisper_layer_norm_cast_bf16",
        "whisper::layer_norm_cast_bf16",
        x,
        w,
        b,
        out,
        rows,
        dim,
        eps,
    )
}

/// Two-pass f32 LayerNorm storing narrowed IEEE f16 (`u16` elements) into `out`.
#[allow(clippy::too_many_arguments)]
pub fn layer_norm_cast_f16(
    rt: &Arc<GpuRuntime>,
    x: &GpuBuffer,
    w: &GpuBuffer,
    b: &GpuBuffer,
    out: &GpuBuffer,
    rows: u32,
    dim: u32,
    eps: f32,
) -> Result<(), String> {
    layer_norm_cast_dispatch(
        rt,
        "whisper_layer_norm_cast_f16",
        "whisper::layer_norm_cast_f16",
        x,
        w,
        b,
        out,
        rows,
        dim,
        eps,
    )
}

#[allow(clippy::too_many_arguments)]
fn cross_attn_h64_dispatch<ElemT>(
    rt: &Arc<GpuRuntime>,
    entry: &str,
    what: &str,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    o: &GpuBuffer,
    t_q: u32,
    t_enc: u32,
    heads: u32,
    scale: f32,
    align: Option<CrossAttnAlign<'_>>,
) -> Result<(), String> {
    if t_q == 0 || t_enc == 0 || heads == 0 {
        return Err(format!(
            "{what}: t_q ({t_q}), t_enc ({t_enc}), and heads ({heads}) must be non-zero"
        ));
    }
    if !scale.is_finite() {
        return Err(format!("{what}: scale must be finite, got {scale}"));
    }
    let q_elems = elems(&[t_q, heads, WHISPER_HEAD_DIM], what)?;
    let kv_elems = elems(&[t_enc, heads, WHISPER_HEAD_DIM], what)?;
    require::<ElemT>(rt, q, q_elems, format_args!("{what} q"))?;
    require::<ElemT>(rt, k, kv_elems, format_args!("{what} k"))?;
    require::<ElemT>(rt, v, kv_elems, format_args!("{what} v"))?;
    require::<f32>(rt, o, q_elems, format_args!("{what} o"))?;

    let (align_slots, align_out, n_align, write_align) = if let Some(a) = align {
        if a.n_align == 0 {
            return Err(format!("{what}: align.n_align must be non-zero when align is Some"));
        }
        let align_elems = elems(&[a.n_align, t_q, t_enc], what)?;
        require::<u32>(
            rt,
            a.head_slots,
            heads as usize,
            format_args!("{what} align_head_slots"),
        )?;
        require::<f32>(rt, a.out, align_elems, format_args!("{what} align_out"))?;
        require_disjoint_writes(
            what,
            &[("o", o), ("align_out", a.out)],
            &[("q", q), ("k", k), ("v", v), ("align_head_slots", a.head_slots)],
        )?;
        (a.head_slots, a.out, a.n_align, 1u32)
    } else {
        require_disjoint_writes(what, &[("o", o)], &[("q", q), ("k", k), ("v", v)])?;
        (q, o, 0u32, 0u32)
    };

    let p = rt.pipeline(entry)?;
    dispatch_2d_tg(rt, &p, t_q as usize, heads as usize, CROSS_ATTN_TG, |bnd| {
        set_gpu_buf(bnd, q, 0);
        set_gpu_buf(bnd, k, 1);
        set_gpu_buf(bnd, v, 2);
        set_gpu_buf(bnd, o, 3);
        set_gpu_buf(bnd, align_slots, 4);
        set_gpu_buf(bnd, align_out, 5);
        set_u32(bnd, t_q, 6);
        set_u32(bnd, t_enc, 7);
        set_u32(bnd, heads, 8);
        set_u32(bnd, n_align, 9);
        set_f32(bnd, scale, 10);
        set_u32(bnd, write_align, 11);
    })
}

/// Non-causal cross-attention (`D = 64`) with optional alignment-head softmax extraction.
///
/// `q`, `k`, `v` are f32 (`[T_q, H, 64]`, `[T_enc, H, 64]`, `[T_enc, H, 64]`), `o` is f32 (`[T_q, H, 64]`).
#[allow(clippy::too_many_arguments)]
pub fn cross_attn_h64_f32(
    rt: &Arc<GpuRuntime>,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    o: &GpuBuffer,
    t_q: u32,
    t_enc: u32,
    heads: u32,
    scale: f32,
    align: Option<CrossAttnAlign<'_>>,
) -> Result<(), String> {
    cross_attn_h64_dispatch::<f32>(
        rt,
        "whisper_cross_attn_h64_f32",
        "whisper::cross_attn_h64_f32",
        q,
        k,
        v,
        o,
        t_q,
        t_enc,
        heads,
        scale,
        align,
    )
}

/// [`cross_attn_h64_f32`] with bf16 (`u16`) `q`, `k`, `v` operands and f32 output `o` (and f32 `align.out`).
#[allow(clippy::too_many_arguments)]
pub fn cross_attn_h64_bf16(
    rt: &Arc<GpuRuntime>,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    o: &GpuBuffer,
    t_q: u32,
    t_enc: u32,
    heads: u32,
    scale: f32,
    align: Option<CrossAttnAlign<'_>>,
) -> Result<(), String> {
    cross_attn_h64_dispatch::<u16>(
        rt,
        "whisper_cross_attn_h64_bf16",
        "whisper::cross_attn_h64_bf16",
        q,
        k,
        v,
        o,
        t_q,
        t_enc,
        heads,
        scale,
        align,
    )
}

/// [`cross_attn_h64_f32`] with IEEE f16 (`u16`) `q`, `k`, `v` operands and f32 output `o` (and f32 `align.out`).
#[allow(clippy::too_many_arguments)]
pub fn cross_attn_h64_f16(
    rt: &Arc<GpuRuntime>,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    o: &GpuBuffer,
    t_q: u32,
    t_enc: u32,
    heads: u32,
    scale: f32,
    align: Option<CrossAttnAlign<'_>>,
) -> Result<(), String> {
    cross_attn_h64_dispatch::<u16>(
        rt,
        "whisper_cross_attn_h64_f16",
        "whisper::cross_attn_h64_f16",
        q,
        k,
        v,
        o,
        t_q,
        t_enc,
        heads,
        scale,
        align,
    )
}

/// 400-pt STFT power spectrum on GPU: `power[t, k] = |DFT(padded_pcm[t*hop..t*hop+400] * window)[k]|^2`
/// for `t in 0..n_frames`, `k in 0..201`.
pub fn stft_power_f32(
    rt: &Arc<GpuRuntime>,
    padded_pcm: &GpuBuffer,
    window: &GpuBuffer,
    power: &GpuBuffer,
    padded_len: u32,
    n_frames: u32,
    hop: u32,
) -> Result<(), String> {
    const WHAT: &str = "whisper::stft_power_f32";
    if n_frames == 0 || hop == 0 {
        return Err(format!(
            "{WHAT}: n_frames ({n_frames}) and hop ({hop}) must be non-zero"
        ));
    }
    let min_padded = (n_frames as usize - 1)
        .checked_mul(hop as usize)
        .and_then(|v| v.checked_add(WHISPER_N_FFT as usize))
        .ok_or_else(|| format!("{WHAT}: padded PCM length overflows usize"))?;
    if (padded_len as usize) < min_padded {
        return Err(format!(
            "{WHAT}: padded_len ({padded_len}) is smaller than required {min_padded} for {n_frames} frames at hop {hop}"
        ));
    }
    require::<f32>(rt, padded_pcm, padded_len as usize, "stft_power_f32 padded_pcm")?;
    require::<f32>(rt, window, WHISPER_N_FFT as usize, "stft_power_f32 window")?;
    require::<f32>(
        rt,
        power,
        elems(&[n_frames, WHISPER_N_FREQ_BINS], WHAT)?,
        "stft_power_f32 power",
    )?;
    require_disjoint_writes(
        WHAT,
        &[("power", power)],
        &[("padded_pcm", padded_pcm), ("window", window)],
    )?;

    let p = rt.pipeline("whisper_stft_power_f32")?;
    dispatch_tg_1d(rt, &p, n_frames as usize, STFT_TG, None, |bnd| {
        set_gpu_buf(bnd, padded_pcm, 0);
        set_gpu_buf(bnd, window, 1);
        set_gpu_buf(bnd, power, 2);
        set_u32(bnd, n_frames, 3);
        set_u32(bnd, hop, 4);
    })
}

/// Project STFT power `[n_frames, 201]` through Slaney `mel_filters [n_mels, 201]`,
/// apply `log10(max(val, 1e-10))`, clamp to `global_max - 8.0`, and normalize `(x + 4.0) / 4.0`
/// into `out_mel [n_mels, n_frames]` (f32).
pub fn mel_log_norm_f32(
    rt: &Arc<GpuRuntime>,
    power: &GpuBuffer,
    mel_filters: &GpuBuffer,
    out_mel: &GpuBuffer,
    n_frames: u32,
    n_mels: u32,
) -> Result<(), String> {
    const WHAT: &str = "whisper::mel_log_norm_f32";
    if n_frames == 0 || n_mels == 0 {
        return Err(format!(
            "{WHAT}: n_frames ({n_frames}) and n_mels ({n_mels}) must be non-zero"
        ));
    }
    let power_elems = elems(&[n_frames, WHISPER_N_FREQ_BINS], WHAT)?;
    let filter_elems = elems(&[n_mels, WHISPER_N_FREQ_BINS], WHAT)?;
    let mel_elems = elems(&[n_mels, n_frames], WHAT)?;
    require::<f32>(rt, power, power_elems, "mel_log_norm_f32 power")?;
    require::<f32>(rt, mel_filters, filter_elems, "mel_log_norm_f32 mel_filters")?;
    require::<f32>(rt, out_mel, mel_elems, "mel_log_norm_f32 out_mel")?;
    require_disjoint_writes(
        WHAT,
        &[("out_mel", out_mel)],
        &[("power", power), ("mel_filters", mel_filters)],
    )?;

    let frame_blocks = (n_frames as usize).div_ceil(MEL_BLOCK_TG);
    let n_blocks = (n_mels as usize)
        .checked_mul(frame_blocks)
        .ok_or_else(|| format!("{WHAT}: block count overflows usize"))?;
    let frame_blocks_u32 = u32::try_from(frame_blocks).map_err(|_| format!("{WHAT}: frame_blocks overflows u32"))?;
    let n_blocks_u32 = u32::try_from(n_blocks).map_err(|_| format!("{WHAT}: n_blocks overflows u32"))?;

    let proj_p = rt.pipeline("whisper_mel_proj_log10_f32")?;
    let max_p = rt.pipeline("whisper_mel_global_max_f32")?;
    let norm_p = rt.pipeline("whisper_mel_clamp_norm_f32")?;
    check_threadgroup_limit(rt, &proj_p, MEL_BLOCK_TG)?;
    let max_tptg = reduce_tptg(max_p.maxTotalThreadsPerThreadgroup(), n_blocks);
    check_threadgroup_limit(rt, &max_p, max_tptg)?;

    let partial_bytes = n_blocks
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| format!("{WHAT}: partial_max byte size overflows usize"))?;
    let partial_max = rt.alloc_buffer(partial_bytes)?;
    let global_max = rt.alloc_buffer(std::mem::size_of::<f32>())?;

    dispatch_2d_tg(rt, &proj_p, frame_blocks, n_mels as usize, MEL_BLOCK_TG, |bnd| {
        set_gpu_buf(bnd, power, 0);
        set_gpu_buf(bnd, mel_filters, 1);
        set_gpu_buf(bnd, out_mel, 2);
        set_gpu_buf(bnd, &partial_max, 3);
        set_u32(bnd, n_frames, 4);
        set_u32(bnd, n_mels, 5);
        set_u32(bnd, frame_blocks_u32, 6);
    })?;

    dispatch_tg_1d(rt, &max_p, 1, max_tptg, None, |bnd| {
        set_gpu_buf(bnd, &partial_max, 0);
        set_gpu_buf(bnd, &global_max, 1);
        set_u32(bnd, n_blocks_u32, 2);
    })?;

    dispatch_2d(rt, &norm_p, n_frames as usize, n_mels as usize, |bnd| {
        set_gpu_buf(bnd, out_mel, 0);
        set_gpu_buf(bnd, &global_max, 1);
        set_u32(bnd, n_frames, 2);
        set_u32(bnd, n_mels, 3);
    })
}

/// End-to-end GPU Whisper log-mel spectrogram: reflect-padded 16 kHz PCM (`[padded_len]`)
/// + periodic Hann window (`[400]`) + Slaney mel filterbank (`[n_mels, 201]`) -> `out_mel [n_mels, n_frames]`.
#[allow(clippy::too_many_arguments)]
pub fn log_mel_spectrogram_f32(
    rt: &Arc<GpuRuntime>,
    padded_pcm: &GpuBuffer,
    window: &GpuBuffer,
    mel_filters: &GpuBuffer,
    out_mel: &GpuBuffer,
    padded_len: u32,
    n_frames: u32,
    n_mels: u32,
    hop: u32,
) -> Result<(), String> {
    const WHAT: &str = "whisper::log_mel_spectrogram_f32";
    if n_frames == 0 || n_mels == 0 || hop == 0 {
        return Err(format!(
            "{WHAT}: n_frames ({n_frames}), n_mels ({n_mels}), and hop ({hop}) must be non-zero"
        ));
    }
    let min_padded = (n_frames as usize - 1)
        .checked_mul(hop as usize)
        .and_then(|v| v.checked_add(WHISPER_N_FFT as usize))
        .ok_or_else(|| format!("{WHAT}: padded PCM length overflows usize"))?;
    if (padded_len as usize) < min_padded {
        return Err(format!(
            "{WHAT}: padded_len ({padded_len}) is smaller than required {min_padded} for {n_frames} frames at hop {hop}"
        ));
    }
    let power_elems = elems(&[n_frames, WHISPER_N_FREQ_BINS], WHAT)?;
    let filter_elems = elems(&[n_mels, WHISPER_N_FREQ_BINS], WHAT)?;
    let mel_elems = elems(&[n_mels, n_frames], WHAT)?;
    require::<f32>(
        rt,
        padded_pcm,
        padded_len as usize,
        "log_mel_spectrogram_f32 padded_pcm",
    )?;
    require::<f32>(rt, window, WHISPER_N_FFT as usize, "log_mel_spectrogram_f32 window")?;
    require::<f32>(rt, mel_filters, filter_elems, "log_mel_spectrogram_f32 mel_filters")?;
    require::<f32>(rt, out_mel, mel_elems, "log_mel_spectrogram_f32 out_mel")?;
    require_disjoint_writes(
        WHAT,
        &[("out_mel", out_mel)],
        &[
            ("padded_pcm", padded_pcm),
            ("window", window),
            ("mel_filters", mel_filters),
        ],
    )?;

    // Pre-check all pipelines before allocating scratch so an error never allocates or dispatches.
    let stft_p = rt.pipeline("whisper_stft_power_f32")?;
    check_threadgroup_limit(rt, &stft_p, STFT_TG)?;
    let _ = rt.pipeline("whisper_mel_proj_log10_f32")?;
    let _ = rt.pipeline("whisper_mel_global_max_f32")?;
    let _ = rt.pipeline("whisper_mel_clamp_norm_f32")?;

    let power_bytes = power_elems
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| format!("{WHAT}: power scratch byte size overflows usize"))?;
    let power = rt.alloc_buffer(power_bytes)?;
    stft_power_f32(rt, padded_pcm, window, &power, padded_len, n_frames, hop)?;
    mel_log_norm_f32(rt, &power, mel_filters, out_mel, n_frames, n_mels)
}

/// GPU alignment post-processing: per-`(head, tok)` biased z-score across `0..n_frames`
/// (with `var > 1e-12` guard), 1D odd-width edge-replicated median filter (`1..=15`, default `7`),
/// and mean across `n_align` heads: `weights [n_align, n_tok, n_frames]` -> `out [n_tok, n_frames]`.
pub fn align_zscore_median_mean_f32(
    rt: &Arc<GpuRuntime>,
    weights: &GpuBuffer,
    out: &GpuBuffer,
    n_align: u32,
    n_tok: u32,
    n_frames: u32,
    medfilt_width: u32,
) -> Result<(), String> {
    const WHAT: &str = "whisper::align_zscore_median_mean_f32";
    if n_align == 0 || n_tok == 0 || n_frames == 0 {
        return Err(format!(
            "{WHAT}: n_align ({n_align}), n_tok ({n_tok}), and n_frames ({n_frames}) must be non-zero"
        ));
    }
    if medfilt_width == 0 || medfilt_width > WHISPER_MAX_MEDFILT_WIDTH || medfilt_width.is_multiple_of(2) {
        return Err(format!(
            "{WHAT}: medfilt_width must be odd in 1..={WHISPER_MAX_MEDFILT_WIDTH}, got {medfilt_width}"
        ));
    }
    require::<f32>(
        rt,
        weights,
        elems(&[n_align, n_tok, n_frames], WHAT)?,
        "align_zscore_median_mean_f32 weights",
    )?;
    require::<f32>(
        rt,
        out,
        elems(&[n_tok, n_frames], WHAT)?,
        "align_zscore_median_mean_f32 out",
    )?;
    require_disjoint_writes(WHAT, &[("out", out)], &[("weights", weights)])?;

    let p = rt.pipeline("whisper_align_zscore_median_mean_f32")?;
    let tptg = reduce_tptg(p.maxTotalThreadsPerThreadgroup(), n_frames as usize);
    dispatch_tg_1d(rt, &p, n_tok as usize, tptg, None, |bnd| {
        set_gpu_buf(bnd, weights, 0);
        set_gpu_buf(bnd, out, 1);
        set_u32(bnd, n_align, 2);
        set_u32(bnd, n_tok, 3);
        set_u32(bnd, n_frames, 4);
        set_u32(bnd, medfilt_width, 5);
    })
}
