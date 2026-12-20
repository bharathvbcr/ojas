//! The device thread: macOS with the `metal` feature.
//!
//! It creates the tessl runtime, owns every buffer by id, and runs one
//! [`Cmd`] at a time. An op records its dispatches into tessl's open command
//! buffer and returns without waiting (`docs/metal-deferred-faults.md`). Its
//! finite checks write a slot of the status slab, which the worker reads,
//! in recording order, after each waited commit; the first faulting op
//! becomes the pending fault, which a sync point reports once.
//!
//! Commits: a sync point or read waits; every [`OVERLAP_DISPATCHES`] the
//! command buffer is committed without a wait so the GPU runs while the host
//! records; and a waited commit that only holds faults keeps memory bounded
//! (bytes allocated since the last wait, device working-set growth, a full
//! slab, an allocation that failed while dropped buffers awaited recycling).

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{mpsc, Arc};
use std::thread;

use ojas_core::backend_contract::{
    cached_attention_partial_elems, sdpa_scale, MUON_NS5_A, MUON_NS5_B, MUON_NS5_C, MUON_NS_EPS,
};
use ojas_core::{Budget, OjasError};
use tessl::dispatch::{self, set_f32, set_gpu_buf_offset, set_u32, Binder};
use tessl::gdn_train::{
    gdn_train_backward, gdn_train_forward, gdn_train_forward_transient_bytes, GdnTrainDims,
    GdnTrainGrads, GdnTrainInputs, GdnTrainWorkspace, GDN_TRAIN_DK,
};
use tessl::gemm::{transpose_f32_into, GemmOperands};
use tessl::qwen35::{conv1d_silu, gated_rms_norm, Cols, OutCols, StateIn};
use tessl::qwen35_bwd::{
    conv1d_silu_bwd, conv1d_silu_bwd_part_len, gated_rms_norm_bwd, gated_rms_norm_bwd_part_len,
};
use tessl::runtime::GpuRuntime;
use tessl::sq_norm::{decode_sq_norm, SqNormPlan, SqWindow};
use tessl::tensor::{gpu_copy, GpuBuffer, Tensor as TT};
use tessl::{DType, OjasBudgetLedger};

use crate::layout::{BF16_GEMM_TILE, CONV1D_BWD_ROWS, GATED_RMS_BWD_ROWS};
use crate::link::Conv2dTensorOps;
#[cfg(test)]
use crate::link::DequantFail;
use crate::link::{
    cached_attn_origin, cached_attn_part, cached_attn_splits, copied_at, device_lost, metal_err,
    norm_chunks, record_process_memory, reduce_groups, rms_w_chunks, Arg, AttnExtra, AttnGeom,
    BilinearGeom, CancelState, Cmd, Conv1dGeom, ConvGeom, DeviceInfo, EmbedRows, FoldBox, GdnArgs,
    GroupNormGeom, KvDtype, Lane, LceGeom, LendArg, LendOutcome, MetalDeviceLease, Msg, NewBuf,
    ReadAs, Reply, Res, RmsSide, RopeMode, RunBox, SdpaGeom, SourceBox, SourceOutcome, UploadRoute,
    Wait, Waits, SQ_OUT_WORDS,
};
use crate::permute::{self, Plan};

/// The precision of tessl's matrix-unit convolution for `g` under `mode`, or
/// `None` where the mode is `Off` or the op does not cover `g`: it pads both
/// spatial sides by one amount, and covers what
/// `tessl::conv::conv2d_tensorops_supports` says (the Metal backend runs no
/// dilated convolution, and depthwise ones never reach this route).
fn tops_precision(mode: Conv2dTensorOps, g: &ConvGeom) -> Option<tessl::conv::ConvPrecision> {
    let precision = match mode {
        Conv2dTensorOps::Off => return None,
        Conv2dTensorOps::F32 => tessl::conv::ConvPrecision::F32,
        Conv2dTensorOps::F16 => tessl::conv::ConvPrecision::F16,
    };
    let [kh, kw] = g.kernel.map(|k| k as usize);
    let stride = (g.stride[0] as usize, g.stride[1] as usize);
    let covered = g.padding[0] == g.padding[1]
        && tessl::conv::conv2d_tensorops_supports(
            g.c as usize,
            g.o as usize,
            kh,
            kw,
            stride,
            (1, 1),
            1,
        );
    covered.then_some(precision)
}

/// The scratch elements tessl's matrix-unit convolution allocates for `g`, or
/// `None` where [`tops_precision`] keeps `g` off it. tessl owns the sizes; the
/// backend charges them in place of the im2col route's when it is `Some`.
pub(crate) fn conv2d_tops_scratch_elems(mode: Conv2dTensorOps, g: &ConvGeom) -> Res<Option<usize>> {
    if tops_precision(mode, g).is_none() {
        return Ok(None);
    }
    let us = |d: u32| d as usize;
    tessl::conv::conv2d_nchw_scratch_elems(us(g.batch), us(g.c), us(g.o), us(g.oh), us(g.ow))
        .map(Some)
        .ok_or_else(|| metal_err("conv2d_forward: the convolution's scratch overflows"))
}

mod attn_bwd;
mod pool;
mod spatial_bwd;

/// Threads of an `ojas_permute_tile` threadgroup (`PERMUTE_TILE_THREADS`).
const PERMUTE_TILE_THREADS: usize = 256;
/// The status word that tells `ojas_permute_runs` and `ojas_permute_tile` not
/// to test what they read (`PERMUTE_NO_CHECK`): the caller has scanned it.
const PERMUTE_NO_CHECK: u32 = u32::MAX;
const ST_IN: u32 = 0;
const ST_OUT: u32 = 1;
const ST_RANGE: u32 = 2;
const ST_WORDS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FaultKind {
    NonFinite,
    OutOfRange,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Fault {
    op: &'static str,
    kind: FaultKind,
}
/// Floats each `ojas_check_finite` thread checks. Measured with
/// `metal_bench kernels` over `[4096, 2048]`: 225 µs at 1, 136–147 µs at 2–32,
/// 152 µs at 64. 4 had the best minimum and keeps the most threads in flight
/// for mid-size tensors.
const CHECK_PER_THREAD: usize = 4;
const ST_BYTES: usize = ST_WORDS * 4;
/// Gradients one `ojas_scale_multi` dispatch binds (`NORM_SLOTS` in the
/// Metal source).
const NORM_SLOTS: usize = 24;

/// Status slots in the slab. A full slab forces a waited commit.
const SLAB_SLOTS: usize = 4096;
/// Fault words in the dequant ring: one 4-byte internal buffer each, because tessl binds its fault
/// operand at offset 0 and so cannot be handed a slot of the slab. A pending dequant holds its
/// word until a scan reads it, so the 513th dequant between two waited commits forces one
/// ([`Wait::FaultRing`]). The ring is 512 against `SLAB_SLOTS` 4096 (2 KiB of internal buffers):
/// typical multi-layer dequantisation steps complete between syncs without a mid-step
/// [`Wait::FaultRing`]. The ring retires when tessl takes an offset-taking fault binding, which
/// would let a slab slot be passed.
const DEQUANT_FAULT_WORDS: usize = 512;
const _: () = assert!(DEQUANT_FAULT_WORDS <= SLAB_SLOTS);
/// Dispatches between unwaited commits.
const OVERLAP_DISPATCHES: usize = 256;
/// Largest upload carried inline (in tessl's constant arena) while work is
/// recorded. Larger uploads wait and map.
const INLINE_UPLOAD_BYTES: usize = 64 << 10;
/// Inline upload bytes allowed between waited commits. tessl resets its
/// constant arena (`METAL4_CONST_ARENA_BYTES`, 16 MiB) only at a waited
/// commit, and an exhausted arena poisons the runtime, so inline uploads keep
/// to a sixteenth of it and the rest stays for the dispatches' own constants.
const INLINE_ARENA_BYTES: usize = tessl::runtime::METAL4_CONST_ARENA_BYTES / 16;
// One inline upload must always fit the share, or `inline_upload_fits` would
// refuse every inline upload.
const _: () = assert!(INLINE_UPLOAD_BYTES <= INLINE_ARENA_BYTES);

/// Whether `len` upload bytes may ride inline after `used` inline bytes
/// since the last wait: non-empty, whole words, and inside both caps.
fn inline_upload_fits(len: usize, used: usize) -> bool {
    len > 0
        && len.is_multiple_of(4)
        && len <= INLINE_UPLOAD_BYTES
        && used.saturating_add(len) <= INLINE_ARENA_BYTES
}

/// Ceiling of the bytes allocated between waited commits; the default cap is
/// the smaller of this and a quarter of the backend's budget. Two caps (of
/// frees and of temporaries) are uncharged, so [`crate::MetalMemory`]
/// reports them and the plan sets them aside from the device's room.
const MEM_CAP_CEILING: u64 = 1 << 30;
/// Ceiling of the freed buffers tessl's pool keeps for reuse. tessl's own
/// default is 2 GiB whatever the backend's budget, outside it.
const POOL_CACHE_CEILING: u64 = 1 << 30;

/// The pool cache cap of a backend opened with `budget_cap`: a quarter of
/// the budget, at most [`POOL_CACHE_CEILING`]. The cached buffers are not
/// charged to the budget, so the cap bounds what this backend can hold on
/// the device past it, and [`crate::MetalMemory::pool_cache_cap`] reports
/// it to the plan, which sets it aside from the device's room.
pub(crate) fn pool_cache_cap(budget_cap: u64) -> u64 {
    POOL_CACHE_CEILING.min(budget_cap / 4)
}

/// Threads per head of `ojas_per_head_gate_dbias`: one SIMD-group, the
/// width `dispatch_1d` gives each threadgroup on Apple GPUs.
const GATE_DBIAS_LANES: usize = 32;

/// The `ojas_per_head_gate_dbias` grid for `n_head` heads.
fn gate_dbias_threads(n_head: usize) -> Res<usize> {
    n_head
        .checked_mul(GATE_DBIAS_LANES)
        .ok_or_else(|| OjasError::OutOfRange {
            op: "gate_dbias_threads",
            detail: "thread count overflows usize".into(),
        })
}

/// Device memory above this share of the recommended working set forces a
/// waited commit once this backend has allocated more than [`WS_GROWTH`]
/// since its last one. The device figure is every allocation on the device,
/// other backends' included; the backend's own count keeps a steady state
/// (or another backend's growth) from making every op wait.
const WS_NUM: u64 = 3;
const WS_DEN: u64 = 4;
const WS_GROWTH: u64 = 64 << 20;

/// The device bytes past which commands settle for the working set, from
/// the reported `recommended_working_set`; `None` for `0`, which tessl
/// reports when it has no figure.
///
/// A reported figure of 1 to 3 bytes gives `Some(0)`, a limit every
/// allocation is over: a real device never reports one that small, and
/// reading it as "unreported" would hide a figure the device did give.
fn ws_limit_of(ws: u64) -> Option<u64> {
    (ws != 0).then(|| ws / WS_DEN * WS_NUM)
}

/// Tiled attention geometry, as `ATT_THREADS` (four simdgroups) and
/// `ATT_BQ` / `ATT_BK` (rows per threadgroup) in the Metal source.
/// The forward kernel's key tile is wider (`ATT_FWD_BK`); its grid is
/// still one threadgroup per query block.
const ATTN_THREADS: usize = 128;
/// Threads of one GroupNorm threadgroup (`GN_THREADS` in the kernel).
const GN_THREADS: usize = 256;
const ATTN_ROWS: usize = 32;
/// Largest head dim the tiled attention *forward* is compiled for
/// (`ojas_attn_fwd_d512`). Equal to `ojas_core::backend_contract::METAL_MAX_HEAD_DIM`
/// (a test holds them together).
const ATTN_MAX_HEAD_DIM: u32 = 512;
/// Largest head dim of every other attention kernel: the tiled backward
/// (`ojas_attn_bwd_*`, `ojas_attn_gen_bwd_*`), the scalar general forward
/// (`AG_PER_LANE` 8 over 32 lanes), the split-K kernels and cached attention.
/// Equal to `ojas_core::backend_contract::METAL_MAX_GENERAL_HEAD_DIM`.
const ATTN_MAX_GENERAL_HEAD_DIM: u32 = 256;
/// Threads of the 512-wide forward: 8 simdgroups, so a thread holds the same
/// 64 floats of the output accumulator the 256 entry does on 4 (see
/// `attn_fwd_tiled_body` in the kernel source).
const ATTN_WIDE_THREADS: usize = 256;
/// The compiled width that takes [`ATTN_WIDE_THREADS`].
const ATTN_WIDE_WIDTH: u32 = 512;
/// Threads per `ojas_cached_attn` threadgroup (`CA_THREADS`: 32
/// simdgroups, so a decode step's few threadgroups each walk 32 keys per
/// simdgroup at 1024 positions). tessl's dispatch refuses a threadgroup
/// larger than the pipeline allows, so a device that cannot run that many
/// fails the call rather than running it short.
const CA_THREADS: usize = 1024;
/// Every kernel `MetalBackend` dispatches from the crate's metallib. Start-up
/// fails if one is missing, not the first op that needs it.
const KERNELS: &[&str] = &[
    "ojas_check_finite",
    "ojas_check_bias_neg_inf",
    "ojas_check_finite_bound",
    "ojas_upload_words",
    "ojas_adamw_check",
    "ojas_adamw_apply",
    "ojas_copy_if_clean",
    "ojas_acc_check",
    "ojas_acc_apply",
    "ojas_kv_write",
    "tessl_kv_write_typed",
    "ojas_lce_stats",
    "ojas_lce_loss",
    "ojas_lce_grad",
    "ojas_add_into",
    "ojas_cached_attn",
    "tessl_cached_attn_typed",
    "ojas_cached_attn_merge",
    "tessl_kv_attn_merge",
    "tessl_paged_kv_check",
    "tessl_paged_kv_write",
    "tessl_paged_attn",
    "ojas_permute",
    "ojas_permute_runs",
    "ojas_permute_tile",
    "ojas_bcast_binary",
    "ojas_scale_fwd",
    "ojas_softmax_rows",
    "ojas_round_bf16",
    "ojas_bf16_to_f32",
    "ojas_f16_to_f32",
    "ojas_strided_binary",
    "ojas_strided_unary",
    "ojas_sub_bwd",
    "ojas_div_bwd",
    "ojas_pow_bwd",
    "ojas_sqrt_bwd",
    "ojas_exp_bwd",
    "ojas_log_bwd",
    "ojas_dropout_fwd",
    "ojas_dropout_bwd",
    "ojas_loss_partial",
    "ojas_loss_finish",
    "ojas_loss_bwd",
    "ojas_check_finite_bf16",
    "tessl_check_finite_fp8",
    "ojas_f32_to_bf16",
    "ojas_silu_fwd",
    "ojas_silu_bwd",
    "ojas_swiglu_fwd",
    "ojas_swiglu_bwd",
    "ojas_sigmoid_fwd",
    "ojas_relu_fwd",
    "ojas_tanh_fwd",
    "ojas_tanh_bwd",
    "ojas_reduce_axis",
    "ojas_reduce_axis_bwd",
    "ojas_sigmoid_bwd",
    "ojas_gdn_decay_fwd",
    "ojas_gdn_decay_bwd",
    "ojas_gdn_decay_bwd_sum",
    "ojas_mul_fwd",
    "ojas_mul_bwd",
    "ojas_add_fwd",
    "ojas_add_bwd",
    "ojas_axpby",
    "ojas_axpby_bf16",
    "ojas_axpby_fma",
    "ojas_div_scalar",
    "ojas_ns_denom",
    "ojas_ns_denom_bf16",
    "ojas_vres_fwd",
    "ojas_vres_bwd",
    "ojas_vres_lambda",
    "ojas_rope",
    "ojas_embed_fwd",
    "ojas_embed_fwd_bf16",
    "ojas_argmax_rows",
    "ojas_topk_rows",
    "ojas_embed_gather",
    "ojas_reduce_partial",
    "ojas_reduce_final",
    "ojas_scale_multi",
    "ojas_ce_fused",
    "ojas_ce_mean",
    "ojas_seq_log_probs_fused",
    "ojas_rms_fwd",
    "ojas_rms_bwd_rows",
    "ojas_rms_bwd_w_part",
    "ojas_rms_bwd_w_sum",
    "ojas_attn_fwd_bf16",
    "ojas_attn_splitk_combine",
    "ojas_bias_rows",
    "ojas_attn_gen_fwd",
    "ojas_im2col",
    "ojas_conv_nchw",
    "ojas_bilinear",
    "ojas_max_pool2d_fwd",
    "ojas_max_pool2d_bwd",
    "ojas_avg_pool2d_fwd",
    "ojas_avg_pool2d_bwd",
    "ojas_bn_stats",
    "ojas_bn_apply",
    "ojas_bn_bwd_sums",
    "ojas_bn_bwd_dx",
    "ojas_relu_bwd",
    "ojas_slice_bwd",
    "ojas_bilinear_bwd",
    "ojas_concat_part",
    "ojas_slice",
    "ojas_fill_words",
    "ojas_gn_sum",
    "ojas_gn_sq",
    "ojas_gn_apply",
    "ojas_gn_bwd_stats",
    "ojas_gn_bwd_dx",
    "ojas_gn_bwd_param",
    "ojas_gen_sub_fwd",
    "ojas_gen_sub_bwd",
    "ojas_gen_div_fwd",
    "ojas_gen_div_bwd",
    "ojas_gen_pow_fwd",
    "ojas_gen_pow_bwd",
    "ojas_gen_sqrt_fwd",
    "ojas_gen_sqrt_bwd",
    "ojas_gen_exp_fwd",
    "ojas_gen_exp_bwd",
    "ojas_gen_log_fwd",
    "ojas_gen_log_bwd",
    "ojas_gen_dropout_fwd",
    "ojas_gen_dropout_bwd",
    "ojas_gen_mse_loss_fwd_partial",
    "ojas_gen_mse_loss_bwd",
    "ojas_gen_l1_loss_fwd_partial",
    "ojas_gen_l1_loss_bwd",
    "ojas_gen_huber_loss_fwd_partial",
    "ojas_gen_huber_loss_bwd",
    "ojas_gen_softplus_fwd",
    "ojas_gen_softplus_bwd",
    "ojas_gen_diff_max_partial",
    "ojas_gen_diff_max_finish",
    "ojas_gen_reduce_max_scaled_finish",
    "ojas_gen_reduce_mean_finish",
    "ojas_gen_reduce_masked_finish",
    "ojas_gen_mask_count_partial",
    "ojas_gen_mask_scale_finish",
    "ojas_gen_bce_loss_fwd_partial",
    "ojas_gen_bce_loss_bwd",
    "ojas_gen_bce_loss_opts_fwd_elem",
    "ojas_gen_bce_loss_opts_fwd_partial",
    "ojas_gen_bce_loss_opts_bwd",
    "ojas_gen_bce_with_logits_fwd_partial",
    "ojas_gen_bce_with_logits_bwd",
    "ojas_gen_bce_with_logits_opts_fwd_elem",
    "ojas_gen_bce_with_logits_opts_fwd_partial",
    "ojas_gen_bce_with_logits_opts_bwd",
    "ojas_gen_kl_div_fwd_partial",
    "ojas_gen_kl_div_bwd",
    "ojas_gen_log_softmax_fwd",
    "ojas_gen_log_softmax_bwd",
    "ojas_gen_nll_loss_fwd_partial",
    "ojas_gen_nll_loss_bwd",
    "ojas_dwconv",
    "ojas_convt_nchw",
    "ojas_per_head_gate_fwd",
    "ojas_per_head_gate_bwd",
    "ojas_per_head_gate_scale",
    "ojas_per_head_gate_bwd_saved",
    "ojas_per_head_gate_dbias",
    "ojas_gemm_bf16_accum",
    "ojas_ln_fwd",
    "ojas_gated_rms_fwd",
    "ojas_gated_rms_bwd_part",
    "ojas_conv1d_silu_fwd",
    "ojas_conv1d_silu_bwd_dx",
    "ojas_conv1d_silu_bwd_dw",
    "ojas_linear_q_fwd_exact",
    "ojas_linear_q_fwd_gemv",
    "ojas_linear_q_fwd_tiled",
    "ojas_linear_q_bwd_exact",
    "ojas_linear_q_bwd_tiled",
    "ojas_silu_fwd_bf16",
    "ojas_silu_bwd_bf16",
    "ojas_swiglu_fwd_bf16",
    "ojas_swiglu_bwd_bf16",
    "ojas_rope_bf16",
    "ojas_permute_bf16",
    "ojas_rms_fwd_bf16",
    "ojas_rms_bwd_rows_bf16",
    "ojas_rms_bwd_w_part_bf16",
    "ojas_rms_bwd_w_sum_bf16",
    "ojas_gated_rms_fwd_bf16",
    "ojas_gated_rms_bwd_rows_bf16",
    "ojas_gated_rms_bwd_w_part_bf16",
    "ojas_ln_fwd_bf16",
    "ojas_ln_bwd_rows_bf16",
    "ojas_ln_bwd_w_part_bf16",
];

/// Unified TensorOps attention forward kernels specialized via function constants
/// `(ATTN_FC_SPLITK=0, ATTN_FC_MASK_MODE=1, ATTN_FC_INPUT_DTYPE=2, ATTN_FC_HAS_BIAS=3)`.
/// Default causal f32 specialization is verified at startup; all other
/// combinations compile lazily on first dispatch.
const ATTN_FWD_FC_KERNELS: &[&str] = &[
    "ojas_attn_fwd_d16",
    "ojas_attn_fwd_d32",
    "ojas_attn_fwd_d64",
    "ojas_attn_fwd_d128",
    "ojas_attn_fwd_d256",
    "ojas_attn_fwd_d512",
];

/// Attention backward kernels specialized via function constant
/// `ATTN_BWD_FC_INPUT_DTYPE=4` (`0 = float`, `1 = bfloat`).
const ATTN_BWD_FC_KERNELS: &[&str] = &[
    "ojas_attn_bwd_dr",
    "ojas_attn_bwd_dq_d16",
    "ojas_attn_bwd_dq_d32",
    "ojas_attn_bwd_dq_d64",
    "ojas_attn_bwd_dq_d128",
    "ojas_attn_bwd_dq_d256",
    "ojas_attn_bwd_dq_d512",
    "ojas_attn_bwd_dkv_d16",
    "ojas_attn_bwd_dkv_d32",
    "ojas_attn_bwd_dkv_d64",
    "ojas_attn_bwd_dkv_d128",
    "ojas_attn_bwd_dkv_d256",
    "ojas_attn_bwd_dk_d512",
    "ojas_attn_bwd_dv_d512",
    "ojas_attn_gen_bwd_dq_d16",
    "ojas_attn_gen_bwd_dq_d32",
    "ojas_attn_gen_bwd_dq_d64",
    "ojas_attn_gen_bwd_dq_d128",
    "ojas_attn_gen_bwd_dq_d256",
    "ojas_attn_gen_bwd_dq_d512",
    "ojas_attn_gen_bwd_dkv_d16",
    "ojas_attn_gen_bwd_dkv_d32",
    "ojas_attn_gen_bwd_dkv_d64",
    "ojas_attn_gen_bwd_dkv_d128",
    "ojas_attn_gen_bwd_dkv_d256",
    "ojas_attn_gen_bwd_dk_d512",
    "ojas_attn_gen_bwd_dv_d512",
    "ojas_attn_gen_bwd_dbias_d16",
    "ojas_attn_gen_bwd_dbias_d32",
    "ojas_attn_gen_bwd_dbias_d64",
    "ojas_attn_gen_bwd_dbias_d128",
    "ojas_attn_gen_bwd_dbias_d256",
    "ojas_attn_gen_bwd_dbias_d512",
];

/// tessl's dims for a dense GDN call (one key head per value head).
fn gdn_dims(batch: u32, seq: u32, heads: u32, v_dim: u32) -> GdnTrainDims {
    GdnTrainDims {
        batch,
        seq,
        heads,
        v_dim,
    }
}

/// f32 values of tessl's backward workspace for these dims, from tessl's own
/// `GdnTrainWorkspace::bytes_for`, so the backend's charge follows whichever
/// kernel tessl routes production through.
pub(crate) fn gdn_backward_workspace_elems(
    batch: u32,
    seq: u32,
    heads: u32,
    v_dim: u32,
) -> Res<usize> {
    Ok(GdnTrainWorkspace::bytes_for(gdn_dims(batch, seq, heads, v_dim)) / 4)
}

/// f32 values the forward allocates and frees inside one call, from tessl's
/// `gdn_train_forward_transient_bytes`. That figure is pool-rounded, so the
/// charge is at least the logical bytes.
pub(crate) fn gdn_forward_transient_elems(
    batch: u32,
    seq: u32,
    heads: u32,
    v_dim: u32,
) -> Res<usize> {
    let bytes = gdn_train_forward_transient_bytes(gdn_dims(batch, seq, heads, v_dim), heads);
    usize::try_from(bytes.div_ceil(4)).map_err(|_| {
        metal_err(format!(
            "chunked_gdn_forward: {bytes} transient bytes overflow usize"
        ))
    })
}

/// Start the device thread and wait until its runtime is up.
pub(crate) fn spawn(
    waits: Arc<Waits>,
    budget: Budget,
    cancel: Arc<CancelState>,
) -> Res<(mpsc::Sender<Msg>, DeviceInfo)> {
    spawn_with(move || Worker::open(waits, budget, cancel))
}

/// As [`spawn`], with the opener the tests can fail. A failed or panicked
/// opener is joined before this returns, so the owner thread does not stay
/// in the process. A successful opener is detached: it runs until its channel
/// closes.
fn spawn_with(
    open: impl FnOnce() -> Res<Worker> + Send + 'static,
) -> Res<(mpsc::Sender<Msg>, DeviceInfo)> {
    let (tx, rx) = mpsc::channel::<Msg>();
    let (ready_tx, ready_rx) = mpsc::sync_channel::<Res<DeviceInfo>>(1);
    #[cfg(test)]
    let acting = crate::gauge::inherit();
    let handle = thread::Builder::new()
        .name("ojas-metal-device".to_string())
        .spawn(move || {
            crate::link::mark_device_thread();
            #[cfg(test)]
            acting.enter();
            let opened = catch_unwind(AssertUnwindSafe(open))
                .unwrap_or_else(|_| Err(metal_err("Metal runtime start-up panicked")));
            let mut worker = match opened {
                Ok(worker) => worker,
                Err(err) => {
                    let _ = ready_tx.send(Err(err));
                    return;
                }
            };
            let _ = ready_tx.send(Ok(DeviceInfo {
                name: worker.rt.device_name(),
                tensorops: worker.rt.has_tensorops(),
            }));
            drop(ready_tx);
            worker.serve(rx);
        })
        .map_err(|e| metal_err(format!("could not spawn the Metal device thread: {e}")))?;
    match ready_rx.recv() {
        Ok(Ok(device)) => {
            drop(handle);
            Ok((tx, device))
        }
        Ok(Err(err)) => {
            let _ = handle.join();
            Err(err)
        }
        Err(_) => {
            let _ = handle.join();
            Err(metal_err("Metal device thread exited during start-up"))
        }
    }
}

/// A contiguous f32 or u32 window of a buffer.
#[derive(Clone)]
struct V {
    buf: GpuBuffer,
    off: usize,
    n: usize,
}

/// The weight of a linear cross-entropy: an `F32` view, or a bf16 window
/// widened one tile at a time.
enum LceWeight {
    F32(V),
    Half(Half),
}

impl LceWeight {
    fn n(&self) -> usize {
        match self {
            LceWeight::F32(v) => v.n,
            LceWeight::Half(h) => h.n,
        }
    }
}

/// A contiguous bf16 window: `n` 2-byte elements from element `first` of a
/// binding at byte `base`, the 4-byte boundary at or below the window's
/// start (the kernels' bind alignment).
#[derive(Clone)]
struct Half {
    buf: GpuBuffer,
    base: usize,
    first: usize,
    n: usize,
}

/// A contiguous typed KV window (`F32`, `Bf16`, or `Fp8E4M3`): `n` elements of
/// `dtype` from element `first` of a 4-byte-aligned binding at byte `base`.
#[derive(Clone)]
struct TypedView {
    buf: GpuBuffer,
    base: usize,
    first: usize,
    n: usize,
    dtype: KvDtype,
}

fn bind(b: &mut Binder<'_>, v: &V, index: usize) {
    set_gpu_buf_offset(b, &v.buf, v.off, index);
}

fn bind_half(b: &mut Binder<'_>, h: &Half, index: usize) {
    set_gpu_buf_offset(b, &h.buf, h.base, index);
}

/// The attention kernels' matrix-unit tensors index one `[T, D]` plane with
/// i32 extents.
fn attn_plane_fits(op: &'static str, t: u32, d: u32) -> Res<()> {
    crate::backend::require_i32_elems(
        op,
        &format!("a [T, D] = [{t}, {d}] plane"),
        u128::from(t) * u128::from(d),
    )
}

/// RMSNorm geometry, as `RMS_ROWS_PER_TG` (one simdgroup per row) and
/// `RMS_W_CHUNK` in the Metal source.
const RMS_THREADS: usize = 256;
const RMS_ROWS_PER_TG: usize = 8;

fn rms_groups(rows: u32) -> usize {
    (rows as usize).div_ceil(RMS_ROWS_PER_TG)
}

/// The slot table of one `ojas_scale_multi` dispatch over `group` (at most
/// [`NORM_SLOTS`] views): per slot its element count and the index of its
/// first chunk in the dispatch, as native-endian bytes; and the dispatch's
/// chunk count, its threadgroups.
fn norm_table(group: &[V]) -> Res<(Vec<u8>, usize)> {
    let mut tbl = Vec::with_capacity(group.len() * 8);
    let mut at = 0usize;
    for v in group {
        tbl.extend_from_slice(&u32_of(v.n)?.to_ne_bytes());
        tbl.extend_from_slice(&u32_of(at)?.to_ne_bytes());
        at += norm_chunks(v.n);
    }
    u32_of(at)?;
    Ok((tbl, at))
}

/// Elements `start..start + n` of a view.
fn sub(v: &V, start: usize, n: usize) -> V {
    V {
        buf: v.buf.clone(),
        off: v.off + start * 4,
        n,
    }
}

fn u32_of(n: usize) -> Res<u32> {
    u32::try_from(n).map_err(|_| OjasError::Unsupported {
        op: "MetalBackend",
        detail: format!("{n} exceeds the kernels' 32-bit indexing"),
    })
}

/// One op's status slot, in recording order.
struct Entry {
    slot: usize,
    op: &'static str,
    /// The command that took it.
    cmd: u64,
    /// Kept if its command later fails (`rms_sides`: q's side is the
    /// composition's first op, which would have returned `Ok`).
    sealed: bool,
    /// The buffer whose [`Book::clean`] mark this entry earned: a `Worker::freeze` scan's, or
    /// `dequant_affine`'s output, finite once its ring word is read. A fault in the entry
    /// withdraws the mark (and, for a derived one, its direct copies').
    clean_of: Option<u64>,
    /// The dequant ring word (`Worker::fault_words`) this entry's kernel raises, held until a scan
    /// of the entry reads and zeroes it, or until the command that took it fails.
    fault_word: Option<usize>,
}

/// A buffer known finite and never written: a frozen parameter after
/// [`Worker::freeze`], or an exact widening of one; or the output of
/// `dequant_affine`, finite once its ring word is read. Ops skip their finite
/// scan of an operand window inside `windows`, and every in-place op refuses
/// a frozen buffer (and withdraws a derived one's mark), so the mark cannot go
/// stale.
struct Clean {
    /// Byte ranges `[start, end)` the check covered.
    windows: Vec<(usize, usize)>,
    /// The buffer this one was derived from: the frozen buffer it was widened
    /// from, or the packed part of the dequant it came out of. Withdrawing that
    /// mark withdraws this one too.
    from: Option<u64>,
}

/// Recording state between waited commits.
struct Book {
    /// Slots taken since the slab was last cleared.
    used: usize,
    pending: Vec<Entry>,
    /// Ring words no pending entry holds, all zero. A word leaves this list when a dequant takes it
    /// and returns to it only after its entry is scanned (read, then zeroed) or dropped before its
    /// kernel was encoded.
    free_words: Vec<usize>,
    /// Drained ring words that could not be zeroed yet: held out of `free_words` and retried.
    quarantine: Vec<usize>,
    /// The command being run.
    cmd: u64,
    /// The first fault found and not yet reported.
    fault: Option<Fault>,
    /// Work has been encoded since the last waited commit.
    dirty: bool,
    since_overlap: usize,
    alloc_since_wait: u64,
    /// Bytes of buffers freed ([`Cmd::Free`]) since the last waited
    /// commit. tessl returns a dropped buffer to its pool only once a
    /// commit after the drop completes, so these are still on the device
    /// though their charges are off the budget.
    freed_since_wait: u64,
    /// Upload bytes carried in tessl's constant arena since the last
    /// waited commit, which is the only point tessl resets the arena.
    inline_since_wait: usize,
    /// Small uploads behind recorded work ride inline; off, they wait.
    inline_uploads: bool,
    /// Buffers whose finite scan an op may skip, by buffer id. Ids are never
    /// reused, and [`Worker::free`] drops the entry with the buffer.
    clean: HashMap<u64, Clean>,
    overlap: usize,
    mem_cap: u64,
    /// Device bytes past which a command settles for the working set; `None`
    /// when the device reports no working set (tessl's `0`), where there is
    /// no threshold to be over.
    ws_limit: Option<u64>,
    bf16_accum: bool,
    #[cfg(test)]
    /// Allocations to let through, then allocations to fail.
    fail_allocs: (u32, u32),
    #[cfg(test)]
    fail_next_read: bool,
    /// Where the next dequant fails (`Cmd::FailNextDequant`).
    #[cfg(test)]
    fail_dequant: Option<DequantFail>,
    /// The wait reason whose next settle times out (`Cmd::FailNextSettle`).
    #[cfg(test)]
    fail_settle: Option<Wait>,
    /// The budget the next trigger check waits under, whatever the triggers
    /// say (`Cmd::ForceWaitNext`).
    #[cfg(test)]
    force_wait: Option<u64>,
    /// `Cmd::ForceWaitAt`: the wait reason to lower the budget at, and to what.
    #[cfg(test)]
    force_at: Option<(Wait, u64)>,
}

/// What one per-head gate command runs.
#[derive(Clone, Copy)]
enum GateMode {
    Forward,
    /// The forward, and the per-head sigmoid `[rows, heads]` after it.
    ForwardSaving,
    /// Gradient `gy`, recomputing the logits.
    Backward(Arg),
    /// Gradient `gy` with a saving forward's sigmoid.
    BackwardSaved(Arg, Arg),
}

/// Which pending slots a waited commit may scan.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Scan {
    All,
    /// Not the current command's: its kernels may still be unencoded.
    BeforeCurrent,
}

/// A status slot to bind.
struct St {
    buf: GpuBuffer,
    off: usize,
}

fn bind_st(b: &mut Binder<'_>, st: &St, index: usize) {
    set_gpu_buf_offset(b, &st.buf, st.off, index);
}

/// How tessl reported a failed device allocation, with `Other` for an error
/// that is not one.
///
/// tessl owns the reading of its allocator's failures
/// (`tessl::is_allocation_failure`), built from the same constants its
/// allocator builds them with; this crate decides nothing from a message
/// fragment.
#[derive(Debug, PartialEq, Eq)]
enum AllocFailure {
    /// The request is past what the device can ever hold. Permanent: a
    /// waited commit does not cure it.
    Limit,
    /// The device refused the buffer. Buffers dropped since the last waited
    /// commit return to the pool only at the next one, so a waited commit
    /// might cure it.
    Exhausted,
    /// Not an allocation failure.
    Other,
}

fn classify_alloc(e: &str) -> AllocFailure {
    match tessl::is_allocation_failure(e) {
        Some(tessl::AllocFailure::Limit) => AllocFailure::Limit,
        Some(tessl::AllocFailure::Exhausted) => AllocFailure::Exhausted,
        None => AllocFailure::Other,
    }
}

struct Worker {
    rt: Arc<GpuRuntime>,
    #[allow(dead_code)]
    ledger: Arc<OjasBudgetLedger>,
    bufs: HashMap<u64, GpuBuffer>,
    next_id: u64,
    poisoned: bool,
    /// Waited commits, shared with every handle (`MetalBackend::waits`).
    waits: Arc<Waits>,
    cancel: Arc<CancelState>,
    has_unified_memory: bool,
    _device_lease: MetalDeviceLease,
    slab: GpuBuffer,
    /// The dequant ring, `DEQUANT_FAULT_WORDS` one-word buffers.
    fault_words: Vec<GpuBuffer>,
    /// One word per `ojas_scale_multi` slot, at offset `4 * slot`, bound in
    /// the slots a short last group leaves unused. The kernel never touches
    /// them; binding these, not a repeat of a gradient, keeps every
    /// read-write binding of a dispatch on memory of its own.
    spare: GpuBuffer,
    book: RefCell<Book>,
    /// Held until the runtime above is gone (last field, so dropped last).
    #[cfg(test)]
    _lease: crate::gauge::Lease,
}

/// The cap of the device-wide pool ledger from the reported
/// `recommended_working_set`: the figure itself, or no cap for `0`, which
/// tessl reports when it has no figure. A zero cap would refuse every pool
/// allocation, so an unreported working set must not become one; the
/// backend's own [`Budget`] still bounds what it holds.
fn device_ledger_cap(ws: u64) -> u64 {
    if ws == 0 {
        u64::MAX
    } else {
        ws
    }
}

impl Worker {
    fn open(waits: Arc<Waits>, budget: Budget, cancel: Arc<CancelState>) -> Res<Self> {
        Self::open_reporting(waits, budget, cancel, |ws| ws)
    }

    /// [`Self::open`], reading the device's `recommended_working_set`
    /// through `report`: a test hook for a device that reports none (`0`).
    fn open_reporting(
        waits: Arc<Waits>,
        budget: Budget,
        cancel: Arc<CancelState>,
        report: impl Fn(u64) -> u64,
    ) -> Res<Self> {
        #[cfg(test)]
        let lease = crate::gauge::lease();
        let rt = GpuRuntime::new().map_err(metal_err)?;
        let pool_cap = pool_cache_cap(budget.cap_bytes());
        let pool_cap_usize = usize::try_from(pool_cap).unwrap_or(usize::MAX);
        rt.set_pool_cache_cap_bytes(pool_cap_usize);

        let ws = report(rt.memory_info().recommended_working_set);
        let device_budget = Budget::new(device_ledger_cap(ws));
        let ledger = OjasBudgetLedger::new(&device_budget, pool_cap);
        rt.set_pool_ledger(Some(ledger.as_pool_ledger()))
            .map_err(metal_err)?;

        rt.set_async_encode(true).map_err(metal_err)?;
        let lib = include_bytes!(concat!(env!("OUT_DIR"), "/ojas_per_head_gate.metallib"));
        if lib.is_empty() {
            return Err(metal_err("embedded ojas-metal metallib is empty"));
        }
        rt.add_metallib_bytes(lib).map_err(metal_err)?;
        for name in KERNELS
            .iter()
            .chain(crate::encoder_bwd::KERNELS)
            .chain(crate::gemma_ops::KERNELS)
        {
            rt.pipeline(name).map_err(metal_err)?;
        }
        for name in spatial_bwd::KERNELS {
            rt.pipeline(name).map_err(metal_err)?;
        }
        for name in ATTN_FWD_FC_KERNELS {
            rt.pipeline_with_u32_constants(name, &[(0, 0), (1, 1), (2, 0), (3, 0)])
                .map_err(metal_err)?;
        }
        for name in ATTN_BWD_FC_KERNELS {
            rt.pipeline_with_u32_constants(name, &[(4, 0)])
                .map_err(metal_err)?;
        }
        let slab = rt
            .alloc_internal_buffer(SLAB_SLOTS * ST_BYTES)
            .map_err(metal_err)?;
        slab.try_contents_u32().map_err(metal_err)?.fill(0);
        let mut fault_words = Vec::with_capacity(DEQUANT_FAULT_WORDS);
        for _ in 0..DEQUANT_FAULT_WORDS {
            let word = rt.alloc_internal_buffer(4).map_err(metal_err)?;
            word.try_contents_u32().map_err(metal_err)?.fill(0);
            fault_words.push(word);
        }
        let spare = rt
            .alloc_internal_buffer(NORM_SLOTS * 4)
            .map_err(metal_err)?;
        let ws = report(rt.memory_info().recommended_working_set);
        let book = Book {
            used: 0,
            pending: Vec::new(),
            free_words: (0..DEQUANT_FAULT_WORDS).rev().collect(),
            quarantine: Vec::new(),
            cmd: 0,
            fault: None,
            dirty: false,
            since_overlap: 0,
            alloc_since_wait: 0,
            freed_since_wait: 0,
            inline_since_wait: 0,
            inline_uploads: true,
            clean: HashMap::new(),
            overlap: OVERLAP_DISPATCHES,
            mem_cap: MEM_CAP_CEILING.min(budget.cap_bytes() / 4),
            ws_limit: ws_limit_of(ws),
            bf16_accum: false,
            #[cfg(test)]
            fail_allocs: (0, 0),
            #[cfg(test)]
            fail_next_read: false,
            #[cfg(test)]
            fail_dequant: None,
            #[cfg(test)]
            fail_settle: None,
            #[cfg(test)]
            force_wait: None,
            #[cfg(test)]
            force_at: None,
        };
        let has_unified_memory = rt.memory_info().has_unified_memory;
        let device_lease = MetalDeviceLease::acquire();
        record_process_memory(rt.current_allocated_bytes(), has_unified_memory);
        Ok(Self {
            rt,
            ledger,
            bufs: HashMap::new(),
            next_id: 1,
            poisoned: false,
            waits,
            cancel,
            has_unified_memory,
            _device_lease: device_lease,
            slab,
            fault_words,
            spare,
            book: RefCell::new(book),
            #[cfg(test)]
            _lease: lease,
        })
    }

    fn serve(&mut self, rx: mpsc::Receiver<Msg>) {
        for msg in rx {
            if let Cmd::Free { id } = msg.cmd {
                self.free(id);
                continue;
            }
            if let Cmd::Memory { reset_peak } = msg.cmd {
                // A read of device properties: not a command, so it neither
                // counts toward nor fires the commit triggers, and a
                // poisoned backend still reports what it holds.
                let out = match catch_unwind(AssertUnwindSafe(|| {
                    let m = self.memory();
                    if reset_peak {
                        self.rt.reset_peak_allocated_bytes();
                    }
                    m
                })) {
                    Ok(m) => Ok(Reply::Memory(m)),
                    Err(_) => {
                        self.poisoned = true;
                        Err(metal_err(
                            "the Metal memory query panicked; this backend is poisoned",
                        ))
                    }
                };
                if let Some(reply) = msg.reply {
                    let _ = reply.send(out);
                }
                continue;
            }
            #[cfg(test)]
            if self.serve_wait_hook(&msg) {
                continue;
            }
            let out = if self.poisoned {
                Err(OjasError::Poisoned)
            } else if self.rt.is_poisoned() {
                Err(device_lost(
                    "the tessl runtime is poisoned by an earlier faulted command buffer or by its third consecutive event-wait timeout",
                ))
            } else {
                self.book.borrow_mut().bf16_accum = msg.bf16_accum;
                match catch_unwind(AssertUnwindSafe(|| self.command(msg.cmd))) {
                    Ok(out) => out.map_err(|err| self.lost_if_poisoned(err)),
                    Err(_) => {
                        self.poisoned = true;
                        Err(metal_err(
                            "the Metal device thread panicked; this backend is poisoned",
                        ))
                    }
                }
            };
            if let Some(reply) = msg.reply {
                let _ = reply.send(out);
            }
        }
    }

    /// The test hooks that set up or read the event-wait state. They run
    /// outside `command`, so a hook neither waits nor spends one of tessl's
    /// consecutive timeouts, and they still answer on a poisoned runtime
    /// (a test must raise the budget before the runtime drops, or tessl's
    /// final wait gives up and leaks). `true` when `msg` was one of them.
    #[cfg(test)]
    fn serve_wait_hook(&self, msg: &Msg) -> bool {
        let out = match &msg.cmd {
            Cmd::SetEventWaitMs { ms } => self
                .rt
                .set_event_wait_ms(*ms)
                .map(|()| Reply::Done)
                .map_err(metal_err),
            Cmd::ForceWaitNext { budget_ms } => {
                self.book.borrow_mut().force_wait = Some(*budget_ms);
                Ok(Reply::Done)
            }
            Cmd::RuntimePoisoned => Ok(Reply::Flag(self.rt.is_poisoned())),
            Cmd::ForceWaitAt { why, budget_ms } => {
                self.book.borrow_mut().force_at = Some((*why, *budget_ms));
                Ok(Reply::Done)
            }
            Cmd::FillSlab => {
                self.book.borrow_mut().used = SLAB_SLOTS;
                Ok(Reply::Done)
            }
            Cmd::SetFreed { bytes } => {
                self.book.borrow_mut().freed_since_wait = *bytes;
                Ok(Reply::Done)
            }
            Cmd::GpuOutstanding => Ok(Reply::Flag(
                self.rt.last_completed_value() < self.rt.last_signaled_value(),
            )),
            _ => return false,
        };
        if let Some(reply) = &msg.reply {
            let _ = reply.send(out);
        }
        true
    }

    /// Run a provider closure (`MetalBackend::with_runtime`) on this thread
    /// with this worker's runtime: the pool, queue, pipeline cache and
    /// residency set every ojas op uses, not a second `GpuRuntime::new`.
    ///
    /// The closure starts from a settled device (everything recorded is
    /// committed, waited and scanned, and a pending fault is reported
    /// first, as `Cmd::Sync` does) and with the runtime's own default of
    /// one command buffer per dispatch (`async_encode` off), the state a
    /// provider that opened its own runtime ran in. It ends on a waited
    /// commit, so every buffer the closure dropped is back in the pool
    /// and the worker's next op sees an idle device. The runtime's async
    /// flag is restored whatever the closure returned. The closure's
    /// dispatches are not folded into the worker's `Book` (they are the
    /// provider's own), and its allocations are not counted toward the
    /// worker's memory cap: the provider charges its own bytes to the
    /// `Budget` it is given.
    ///
    /// If that final wait runs out of budget the closure has run and its
    /// work is committed but not complete: the call returns
    /// [`OjasError::WaitTimeout`] and leaves `dirty` set, so the next sync
    /// point waits again. The closure is never run again by the backend.
    fn run_provider(&self, job: RunBox) -> Res<Reply> {
        self.settle(Scan::All, Wait::Sync)?;
        self.report()?;
        let async_encode = self.rt.async_encode_enabled();
        self.rt.set_async_encode(false).map_err(metal_err)?;
        let ran = (job.0)(&self.rt);
        let _ = self.rt.take_dispatch_count();
        let idle = self.rt.synchronize().map_err(|e| self.rt_err(e));
        if matches!(idle, Err(OjasError::WaitTimeout { .. })) {
            // The closure ran and its work is committed, only not complete.
            // Hold the timeout as for any committed op: `dirty` makes the
            // next sync point wait again. It is still returned, not `Ok`: a
            // caller may read the closure's tessl buffers once this returns,
            // and `Ok` would hand it unfinished data.
            self.book.borrow_mut().dirty = true;
        }
        let restored = self.rt.set_async_encode(async_encode).map_err(metal_err);
        ran?;
        idle?;
        restored?;
        Ok(Reply::Done)
    }

    /// A tessl error from a wait or commit, typed. A wait that ran out of its
    /// budget (tessl's own predicate, [`GpuRuntime::is_event_wait_timeout`],
    /// never a text match here) did not poison the runtime: the work is
    /// queued, only slow. It is the retryable [`OjasError::WaitTimeout`],
    /// carrying the budget it ran out of. Anything else is a plain
    /// [`OjasError::Backend`] (a command buffer that faulted, or tessl's
    /// third consecutive timeout, which `is_event_wait_timeout` does not
    /// match and which [`Self::lost_if_poisoned`] turns into `DeviceLost`).
    fn rt_err(&self, detail: String) -> OjasError {
        if !GpuRuntime::is_event_wait_timeout(&detail) {
            return metal_err(detail);
        }
        self.waits.note_timeout();
        OjasError::wait_timeout(ojas_core::BackendId::Metal, self.rt.event_wait_ms(), detail)
    }

    /// The serve seam: a command that failed on a runtime tessl has poisoned
    /// (a command buffer that faulted, or the third consecutive event-wait
    /// timeout) failed because the device is gone, so its tessl error becomes
    /// [`OjasError::DeviceLost`]. Poison is checked first: a leftover timeout
    /// string on a poisoned runtime is a loss, not a retry. On a runtime that
    /// is not poisoned, a leftover timeout string from a path that did not
    /// classify it at the wait is retyped as [`OjasError::WaitTimeout`] here.
    /// Typed errors (a fault, a capacity refusal) keep their kind.
    fn lost_if_poisoned(&self, err: OjasError) -> OjasError {
        match err {
            OjasError::Backend { detail, .. } if self.rt.is_poisoned() => {
                device_lost(format!("tessl runtime poisoned: {detail}"))
            }
            OjasError::Backend { detail, .. } => self.rt_err(detail),
            other => other,
        }
    }

    fn memory(&self) -> crate::MetalMemory {
        let info = self.rt.memory_info();
        let allocated = self.rt.current_allocated_bytes();
        record_process_memory(allocated, info.has_unified_memory);
        crate::MetalMemory {
            recommended_working_set: info.recommended_working_set,
            allocated,
            peak_allocated: self.rt.peak_allocated_bytes(),
            has_unified_memory: info.has_unified_memory,
            pool_cache_cap: info.pool_cache_cap as u64,
            mem_cap: self.book.borrow().mem_cap,
        }
    }

    /// Run one command, then commit if a trigger says so. A command that
    /// fails drops the status slots it took (its outputs never get ids),
    /// except sealed ones. A trigger that fails fails the command, and its
    /// outputs are released.
    fn command(&mut self, cmd: Cmd) -> Res<Reply> {
        self.recycle_freed()?;
        let id = {
            let mut book = self.book.borrow_mut();
            book.cmd += 1;
            book.cmd
        };
        let out = self.run(cmd);
        self.note_dispatches();
        if out.is_err() {
            let mut book = self.book.borrow_mut();
            let mut dropped = Vec::new();
            book.pending.retain(|e| {
                let keep = e.cmd != id || e.sealed;
                if !keep {
                    dropped.extend(e.fault_word);
                }
                keep
            });
            // A dequant that failed never encoded its kernel (tessl validates before it encodes,
            // and the dispatch is the last step), so its word is still zero and free again.
            book.free_words.extend(dropped);
            return out;
        }
        if let Err(err) = self.after_command() {
            // The op committed before its trigger wait ran out of budget
            // (owner decision E7 (a)): its effect lands exactly once when the
            // device finishes, so it returns its result. The timeout is held,
            // not dropped: `settle` left `dirty` set on the failed wait, so
            // the next sync point, or the next trigger check, waits again,
            // and a wait that completes clears it. A timeout that repeats
            // three times is tessl's poison, which is not this variant.
            if matches!(err, OjasError::WaitTimeout { .. }) {
                return out;
            }
            if let Ok(Reply::Bufs(bufs)) = &out {
                for b in bufs {
                    self.bufs.remove(&b.id);
                }
            }
            return Err(err);
        }
        out
    }

    /// Fold tessl's dispatch count into the book.
    fn note_dispatches(&self) {
        let n = self.rt.take_dispatch_count();
        if n > 0 {
            self.waits.add_dispatches(n);
            let mut book = self.book.borrow_mut();
            book.dirty = true;
            book.since_overlap += n;
        }
    }

    /// Drop the buffer `id` names. Its bytes count toward [`Wait::Freed`]
    /// until the next waited commit.
    fn free(&mut self, id: u64) {
        self.book.borrow_mut().clean.remove(&id);
        if let Some(buf) = self.bufs.remove(&id) {
            self.book.borrow_mut().freed_since_wait += buf.nbytes() as u64;
        }
    }

    /// The trigger checked before each command: buffers freed since the
    /// last waited commit past the memory cap are recycled by one, so a
    /// command never allocates while more than the cap of dropped buffers
    /// still sits on the device. It waits even with nothing recorded:
    /// what was freed waits for a commit too.
    fn recycle_freed(&self) -> Res<()> {
        let (freed, cap) = {
            let b = self.book.borrow();
            (b.freed_since_wait, b.mem_cap)
        };
        if freed <= cap {
            return Ok(());
        }
        self.note_dispatches();
        self.book.borrow_mut().dirty = true;
        self.settle(Scan::All, Wait::Freed)
    }

    /// What a host lease on a buffer this device bound needs first: a stamp
    /// the device has not submitted answers `NotSubmitted`, never a wait
    /// (`ojas_core::hal`, "Never wait on an uncommitted value"). This waits
    /// for everything recorded and scans, exactly as a raw read does
    /// ([`Wait::Read`]): a fault found is held for the next sync point, not
    /// reported. Waiting here rather than leaving the wait to the lease keeps
    /// a slow GPU a retryable [`OjasError::WaitTimeout`] that this thread
    /// holds and counts like its other waits (a lease that times out on the
    /// caller's thread is a `WaitTimeout` too, but no device wait counts it),
    /// and the lease then finds its stamp complete.
    fn flush(&self) -> Res<Reply> {
        self.settle(Scan::All, Wait::Read)?;
        Ok(Reply::Done)
    }

    /// The commit triggers checked between commands: memory (bytes since
    /// the last wait, then the device's working set), then overlap.
    fn after_command(&self) -> Res<()> {
        let (dirty, alloc, cap, limit, since, overlap) = {
            let b = self.book.borrow();
            (
                b.dirty,
                b.alloc_since_wait,
                b.mem_cap,
                b.ws_limit,
                b.since_overlap,
                b.overlap,
            )
        };
        if !dirty {
            return Ok(());
        }
        #[cfg(test)]
        let forced = self.book.borrow_mut().force_wait.take();
        #[cfg(test)]
        if let Some(budget_ms) = forced {
            self.rt.set_event_wait_ms(budget_ms).map_err(metal_err)?;
            return self.settle(Scan::All, Wait::MemCap);
        }
        if alloc > cap {
            return self.settle(Scan::All, Wait::MemCap);
        }
        let allocated = self.rt.current_allocated_bytes();
        record_process_memory(allocated, self.has_unified_memory);
        if alloc > WS_GROWTH && limit.is_some_and(|l| allocated > l) {
            return self.settle(Scan::All, Wait::WorkingSet);
        }
        let effective_overlap = if self.cancel.is_armed() && !self.cancel.in_commit_phase() {
            overlap.min(self.cancel.chunk_dispatches())
        } else {
            overlap
        };
        if since >= effective_overlap {
            self.rt.commit(false).map_err(|e| self.rt_err(e))?;
            self.book.borrow_mut().since_overlap = 0;
        }
        Ok(())
    }

    /// Wait for everything recorded, then read the status slots `scan`
    /// allows, in recording order. A fault found is held for the next sync
    /// point; a fault already held stays first. On a failed wait or mapping
    /// nothing is scanned and the pending list is kept. A wait is counted
    /// under `why`; with nothing recorded nothing waits and nothing counts.
    fn settle(&self, scan: Scan, why: Wait) -> Res<()> {
        #[cfg(test)]
        {
            let hit = self
                .book
                .borrow_mut()
                .fail_settle
                .take_if(|w| *w == why)
                .is_some();
            if hit {
                return Err(OjasError::wait_timeout(
                    ojas_core::BackendId::Metal,
                    1,
                    format!("injected settle timeout for {why:?}"),
                ));
            }
        }
        self.note_dispatches();
        if self.book.borrow().dirty {
            self.waits.count(why);
            #[cfg(test)]
            {
                let hit = {
                    let mut book = self.book.borrow_mut();
                    match book.force_at {
                        Some((at, ms)) if at == why => {
                            book.force_at = None;
                            Some(ms)
                        }
                        _ => None,
                    }
                };
                if let Some(ms) = hit {
                    self.rt.set_event_wait_ms(ms).map_err(metal_err)?;
                }
            }
            self.rt.synchronize().map_err(|e| self.rt_err(e))?;
            let mut book = self.book.borrow_mut();
            book.dirty = false;
            book.since_overlap = 0;
            book.alloc_since_wait = 0;
            book.freed_since_wait = 0;
            book.inline_since_wait = 0;
        }
        self.scan(scan)
    }

    fn scan(&self, scan: Scan) -> Res<()> {
        let mut book = self.book.borrow_mut();
        self.retry_quarantine(&mut book);
        if book.used == 0 {
            return Ok(());
        }
        let current = book.cmd;
        #[cfg(test)]
        let inject_unzero = book
            .fail_dequant
            .take_if(|at| *at == DequantFail::Unzero)
            .is_some();
        #[cfg(not(test))]
        let inject_unzero = false;
        // Ring words of the entries this scan drains. A mapping is an exclusive host lease on the
        // runtime, so each word is mapped alone, and before the slab is: a mapping that fails
        // here leaves the pending list and every word as they were. With no dequant among the
        // drained entries nothing in the ring is touched.
        let drained_words: Vec<usize> = book
            .pending
            .iter()
            .filter(|e| scan == Scan::All || e.cmd != current)
            .filter_map(|e| e.fault_word)
            .collect();
        let mut raised = HashSet::new();
        for &w in &drained_words {
            if self.fault_words[w].try_contents_u32().map_err(metal_err)?[0] != 0 {
                raised.insert(w);
            }
        }
        let mut words = self.slab.try_contents_u32().map_err(metal_err)?;
        let mut kept = Vec::new();
        let mut fault = book.fault;
        let mut withdrawn = Vec::new();
        for e in book.pending.drain(..) {
            if scan == Scan::BeforeCurrent && e.cmd == current {
                kept.push(e);
                continue;
            }
            let w = &words[e.slot * ST_WORDS..(e.slot + 1) * ST_WORDS];
            let is_nf = w[ST_IN as usize] != 0
                || w[ST_OUT as usize] != 0
                || e.fault_word.is_some_and(|w| raised.contains(&w));
            let is_range = w[ST_RANGE as usize] != 0;
            if is_nf || is_range {
                withdrawn.extend(e.clean_of);
                if fault.is_none() {
                    fault = Some(Fault {
                        op: e.op,
                        kind: if is_nf {
                            FaultKind::NonFinite
                        } else {
                            FaultKind::OutOfRange
                        },
                    });
                }
            }
        }
        // Every slot not still pending is cleared, including those of
        // commands that failed after taking one.
        let live: HashSet<usize> = kept.iter().map(|e| e.slot).collect();
        for slot in (0..book.used).filter(|s| !live.contains(s)) {
            words[slot * ST_WORDS..(slot + 1) * ST_WORDS].fill(0);
        }
        drop(words);
        book.fault = fault;
        if kept.is_empty() {
            book.used = 0;
        }
        book.pending = kept;
        // A frozen buffer whose check faulted is not known finite: its mark,
        // and its widened copies', go, so every later op scans it again.
        if !withdrawn.is_empty() {
            book.clean.retain(|id, c| {
                !withdrawn.contains(id) && !c.from.is_some_and(|from| withdrawn.contains(&from))
            });
        }
        // The drained words are zeroed, then free for the next dequant. A word that cannot be
        // zeroed (a stale flag would be a false fault) goes to `quarantine`, and every scan and
        // `take_fault_word` retries it, so it is never lost and no error is returned after the
        // bookkeeping above has landed.
        for (i, w) in drained_words.into_iter().enumerate() {
            if self.zero_word(w, inject_unzero && i == 0).is_ok() {
                book.free_words.push(w);
            } else {
                book.quarantine.push(w);
            }
        }
        Ok(())
    }

    /// Zero ring word `w`. `inject` fails it, for `DequantFail::Unzero`.
    fn zero_word(&self, w: usize, inject: bool) -> Res<()> {
        if inject {
            return Err(metal_err("injected dequant failure at Unzero"));
        }
        let mut word = self.fault_words[w].try_contents_u32().map_err(metal_err)?;
        word[0] = 0;
        Ok(())
    }

    /// Retry the zeroing of every quarantined word; the ones that now zero return to the ring.
    fn retry_quarantine(&self, book: &mut Book) {
        let words = std::mem::take(&mut book.quarantine);
        for w in words {
            if self.zero_word(w, false).is_ok() {
                book.free_words.push(w);
            } else {
                book.quarantine.push(w);
            }
        }
    }

    /// Hand the pending fault to the caller, once.
    fn report(&self) -> Res<()> {
        match self.book.borrow_mut().fault.take() {
            Some(Fault {
                op,
                kind: FaultKind::NonFinite,
            }) => Err(OjasError::NonFinite { op }),
            Some(Fault {
                op,
                kind: FaultKind::OutOfRange,
            }) => Err(OjasError::OutOfRange {
                op,
                detail: format!("{op}: out-of-range input value"),
            }),
            None => Ok(()),
        }
    }

    // ------------------------------------------------------------ buffers --

    fn view(&self, a: Arg) -> Res<V> {
        let buf = self
            .bufs
            .get(&a.id)
            .ok_or_else(|| metal_err(format!("unknown device buffer {}", a.id)))?;
        let end =
            a.n.checked_mul(4)
                .and_then(|b| b.checked_add(a.off))
                .ok_or_else(|| metal_err("device window overflows"))?;
        if !a.off.is_multiple_of(4) || end > buf.nbytes() {
            return Err(metal_err(format!(
                "window [{}, {end}) does not fit device buffer {} of {} bytes",
                a.off,
                a.id,
                buf.nbytes()
            )));
        }
        Ok(V {
            buf: buf.clone(),
            off: a.off,
            n: a.n,
        })
    }

    /// The whole device buffer `id` names, for the strided kernels that index
    /// it through their own geometry (bounds were checked by the
    /// `ojas_core::shapes::strided_*_dims` validators against the tensor's
    /// storage before dispatch).
    fn buf_of(&self, id: u64) -> Res<GpuBuffer> {
        self.bufs
            .get(&id)
            .cloned()
            .ok_or_else(|| metal_err(format!("unknown device buffer {id}")))
    }

    /// A bf16 window of `a` (`a.n` 2-byte elements from byte `a.off`).
    fn half_view(&self, a: Arg) -> Res<Half> {
        let buf = self
            .bufs
            .get(&a.id)
            .cloned()
            .ok_or_else(|| metal_err(format!("unknown device buffer {}", a.id)))?;
        let end =
            a.n.checked_mul(2)
                .and_then(|b| b.checked_add(a.off))
                .ok_or_else(|| metal_err("device window overflows"))?;
        if !a.off.is_multiple_of(2) || end > buf.nbytes() {
            return Err(metal_err(format!(
                "bf16 window [{}, {end}) does not fit device buffer {} of {} bytes",
                a.off,
                a.id,
                buf.nbytes()
            )));
        }
        // Bound at the 4-byte boundary below the window, with the odd
        // element, if any, as the kernels' first index.
        let base = a.off & !3;
        Ok(Half {
            buf,
            base,
            first: (a.off - base) / 2,
            n: a.n,
        })
    }

    /// View an attention input operand (`q`, `k`, `v`, or `gy`): when `bf16`
    /// is true, validates 2-byte sizing and 4-byte base alignment via
    /// [`Self::half_view`] and returns a `V` with element count `n` and byte
    /// offset `off`.
    pub(super) fn attn_in_view(&self, a: Arg, bf16: bool) -> Res<V> {
        if bf16 {
            let h = self.half_view(a)?;
            if h.first != 0 {
                return Err(metal_err(format!(
                    "bf16 attention input at byte offset {} is not 4-byte aligned",
                    a.off
                )));
            }
            Ok(V {
                buf: h.buf,
                off: h.base,
                n: h.n,
            })
        } else {
            self.view(a)
        }
    }

    /// A typed KV window of `a` (`a.n` elements of `dtype` from byte `a.off`).
    fn typed_view(&self, a: Arg, dtype: KvDtype) -> Res<TypedView> {
        let elem = dtype.elem_bytes();
        let buf = self
            .bufs
            .get(&a.id)
            .cloned()
            .ok_or_else(|| metal_err(format!("unknown device buffer {}", a.id)))?;
        let end =
            a.n.checked_mul(elem)
                .and_then(|b| b.checked_add(a.off))
                .ok_or_else(|| metal_err("device window overflows"))?;
        if !a.off.is_multiple_of(elem) || end > buf.nbytes() {
            return Err(metal_err(format!(
                "{dtype:?} window [{}, {end}) does not fit device buffer {} of {} bytes",
                a.off,
                a.id,
                buf.nbytes()
            )));
        }
        let base = a.off & !3;
        Ok(TypedView {
            buf,
            base,
            first: (a.off - base) / elem,
            n: a.n,
            dtype,
        })
    }

    /// A byte window of `a` (`a.n` 1-byte elements from byte `a.off`).
    fn byte_view(&self, a: Arg) -> Res<V> {
        let buf = self
            .bufs
            .get(&a.id)
            .ok_or_else(|| metal_err(format!("unknown device buffer {}", a.id)))?;
        let end =
            a.n.checked_add(a.off)
                .ok_or_else(|| metal_err("device window overflows"))?;
        if end > buf.nbytes() {
            return Err(metal_err(format!(
                "byte window [{}, {end}) does not fit device buffer {} of {} bytes",
                a.off,
                a.id,
                buf.nbytes()
            )));
        }
        Ok(V {
            buf: buf.clone(),
            off: a.off,
            n: a.n,
        })
    }

    /// A device allocation. See [`Self::retrying`].
    fn alloc(&self, bytes: usize) -> Res<GpuBuffer> {
        let buf = self.retrying(bytes, || self.try_alloc(bytes))?;
        self.book.borrow_mut().alloc_since_wait += bytes as u64;
        Ok(buf)
    }

    /// Run a device allocation of `bytes`. Buffers dropped since the last
    /// waited commit return to tessl's pool only at the next one, so one
    /// the device refused ([`AllocFailure::Exhausted`]) is retried after a
    /// waited commit that leaves the current command's status slots alone,
    /// and once more after the pool's cached buffers are released (a cached
    /// buffer of another size cannot serve the request, but its memory
    /// can). A request past the device's limit ([`AllocFailure::Limit`]) is
    /// refused at once. Either failing past that is `CapacityExceeded`
    /// against the device's working set, with what the device holds now as
    /// `live`; a failure that is not an allocation's stays `Backend`.
    fn retrying<T>(&self, bytes: usize, mut attempt: impl FnMut() -> Result<T, String>) -> Res<T> {
        // An attempt that makes several buffers and then fails drops the ones
        // it made. They return to the pool only at the next waited commit, so
        // they count as freed bytes toward the wait trigger, like any other
        // dropped buffer. The device-allocated figure is process-wide, so
        // another thread's allocations can only inflate the count, which
        // brings a wait forward and never delays one.
        let mut run = || {
            let before = self.rt.current_allocated_bytes();
            let r = attempt();
            if r.is_err() {
                let left = self.rt.current_allocated_bytes().saturating_sub(before);
                self.book.borrow_mut().freed_since_wait += left;
            }
            r
        };
        let mut failed = match run() {
            Ok(v) => return Ok(v),
            Err(e) => e,
        };
        for step in 0..2 {
            if let Some(err) = OjasBudgetLedger::capacity_error(&failed) {
                if step == 0 {
                    self.recycle()?;
                    failed = match run() {
                        Ok(v) => return Ok(v),
                        Err(e) => e,
                    };
                    continue;
                } else {
                    return Err(err);
                }
            }
            match classify_alloc(&failed) {
                AllocFailure::Other => return Err(metal_err(failed)),
                AllocFailure::Limit => break,
                AllocFailure::Exhausted => {}
            }
            if step == 0 {
                self.recycle()?;
            } else {
                self.drop_pool();
            }
            failed = match run() {
                Ok(v) => return Ok(v),
                Err(e) => e,
            };
        }
        if let Some(err) = OjasBudgetLedger::capacity_error(&failed) {
            return Err(err);
        }
        if classify_alloc(&failed) == AllocFailure::Other {
            return Err(metal_err(failed));
        }
        Err(OjasError::capacity_exceeded(
            bytes as u64,
            self.rt.memory_info().recommended_working_set,
            self.rt.current_allocated_bytes(),
        ))
    }

    /// gdn backward's scratch, retried like any device allocation.
    fn gdn_workspace(&self, dims: GdnTrainDims) -> Res<GdnTrainWorkspace> {
        let bytes = GdnTrainWorkspace::bytes_for(dims);
        let ws = self.retrying(bytes, || GdnTrainWorkspace::new(&self.rt, dims))?;
        self.book.borrow_mut().alloc_since_wait += bytes as u64;
        Ok(ws)
    }

    fn try_alloc(&self, bytes: usize) -> Result<GpuBuffer, String> {
        #[cfg(test)]
        self.injected_failure(bytes)?;
        self.rt.alloc_buffer(bytes)
    }

    /// [`Cmd::Tune`]'s `fail_allocs`, consulted by every device allocation
    /// attempt ([`Self::try_alloc`], [`Self::fresh_from`]).
    #[cfg(test)]
    fn injected_failure(&self, bytes: usize) -> Result<(), String> {
        let mut book = self.book.borrow_mut();
        let (skip, fail) = book.fail_allocs;
        if skip > 0 {
            book.fail_allocs.0 -= 1;
        } else if fail > 0 {
            book.fail_allocs.1 -= 1;
            return Err(format!("newBuffer({bytes}) failed"));
        }
        Ok(())
    }

    /// A waited commit for its recycling. It runs even with nothing
    /// recorded, because buffers freed since the last one wait for it too.
    fn recycle(&self) -> Res<()> {
        self.note_dispatches();
        self.book.borrow_mut().dirty = true;
        self.settle(Scan::BeforeCurrent, Wait::Recycle)
    }

    /// Release every buffer tessl's pool has cached: lowering the cap to 0
    /// drops them (tessl `set_max_cache_bytes` trims to the new cap), and
    /// the cap is then restored, so later frees cache as before. Returns
    /// the number of bytes freed from the cache.
    fn drop_pool(&self) -> u64 {
        let before = self.rt.pool_resident().cached_bytes;
        let cap = self.rt.memory_info().pool_cache_cap;
        self.rt.set_pool_cache_cap_bytes(0);
        self.rt.set_pool_cache_cap_bytes(cap);
        let after = self.rt.pool_resident().cached_bytes;
        before.saturating_sub(after)
    }

    /// [`Cmd::TrimPool`]: recycle what was freed since the last waited
    /// commit, then release the whole cache and report bytes freed.
    fn trim_pool(&self) -> Res<Reply> {
        self.recycle()?;
        let freed = self.drop_pool();
        Ok(Reply::Trimmed(freed))
    }

    /// `n` four-byte elements, offset 0.
    fn fresh(&self, n: usize) -> Res<V> {
        let bytes = n
            .checked_mul(4)
            .ok_or_else(|| metal_err("allocation size overflows"))?;
        Ok(V {
            buf: self.alloc(bytes.max(4))?,
            off: 0,
            n,
        })
    }

    /// `n` two-byte (BF16) elements, offset 0, backed by a 4-byte-aligned buffer.
    fn fresh_bf16(&self, n: usize) -> Res<V> {
        let bytes = n
            .checked_mul(2)
            .ok_or_else(|| metal_err("allocation size overflows"))?;
        let alloc_bytes = bytes.max(4).next_multiple_of(4);
        Ok(V {
            buf: self.alloc(alloc_bytes)?,
            off: 0,
            n,
        })
    }

    /// A new buffer holding `data`, written on the host without a wait: no
    /// recorded command can be using a buffer fresh from the pool (tessl
    /// `alloc_buffer_from_u32`). For host-built index data and `U32`
    /// uploads behind recorded work.
    fn fresh_from(&self, data: &[u32]) -> Res<V> {
        let bytes = data.len().max(1) * 4;
        let buf = self.retrying(bytes, || {
            #[cfg(test)]
            self.injected_failure(bytes)?;
            self.rt.alloc_buffer_from_u32(data)
        })?;
        self.book.borrow_mut().alloc_since_wait += bytes as u64;
        Ok(V {
            buf,
            off: 0,
            n: data.len(),
        })
    }

    /// Give `outs` ids. Called only after the op's checks passed.
    fn keep(&mut self, outs: Vec<V>) -> Reply {
        let mut ids = Vec::with_capacity(outs.len());
        for v in outs {
            let id = self.next_id;
            self.next_id += 1;
            ids.push(NewBuf { id, bytes: v.n * 4 });
            self.bufs.insert(id, v.buf);
        }
        Reply::Bufs(ids)
    }

    /// Give BF16 `outs` ids (`2` bytes per element).
    fn keep_bf16(&mut self, outs: Vec<V>) -> Reply {
        let mut ids = Vec::with_capacity(outs.len());
        for v in outs {
            let id = self.next_id;
            self.next_id += 1;
            ids.push(NewBuf { id, bytes: v.n * 2 });
            self.bufs.insert(id, v.buf);
        }
        Reply::Bufs(ids)
    }

    fn tt(&self, v: &V, shape: &[usize]) -> Res<TT> {
        TT::from_buffer(&self.rt, v.buf.clone(), shape, DType::F32, v.off).map_err(metal_err)
    }

    /// A GEMM operand: tessl needs a 16-byte aligned offset, so a view that is
    /// not aligned is copied first.
    /// `v` as an `[r, c]` matrix for tessl's GEMMs, copied first when its
    /// offset is off their alignment ([`ReadAs::Matrix`]), into memory the
    /// backend charged as scratch.
    fn mat(&self, v: &V, r: usize, c: usize) -> Res<TT> {
        if !copied_at(v.off, ReadAs::Matrix) {
            return self.tt(v, &[r, c]);
        }
        let dst = self.fresh(v.n)?;
        self.copy(v, &dst)?;
        self.tt(&dst, &[r, c])
    }

    /// `v` as a 1D `[len]` vector for tessl's fused-bias GEMMs, copied first
    /// when its offset is not 16-byte aligned ([`ReadAs::Matrix`]), into
    /// memory the backend charged as scratch.
    fn aligned_vec(&self, v: &V, len: usize) -> Res<TT> {
        if !copied_at(v.off, ReadAs::Matrix) {
            return self.tt(v, &[len]);
        }
        let dst = self.fresh(v.n)?;
        self.copy(v, &dst)?;
        self.tt(&dst, &[len])
    }

    fn copy(&self, src: &V, dst: &V) -> Res<()> {
        gpu_copy(&self.tt(src, &[src.n])?, &self.tt(dst, &[dst.n])?).map_err(metal_err)
    }

    // ----------------------------------------------------------- dispatch --

    fn k1(&self, name: &str, n: usize, f: impl FnOnce(&mut Binder<'_>)) -> Res<()> {
        let p = self.rt.pipeline(name).map_err(metal_err)?;
        self.waits.note_kernel(name);
        dispatch::dispatch_1d(&self.rt, &p, n, f).map_err(metal_err)
    }

    fn k2(&self, name: &str, nx: usize, ny: usize, f: impl FnOnce(&mut Binder<'_>)) -> Res<()> {
        let p = self.rt.pipeline(name).map_err(metal_err)?;
        self.waits.note_kernel(name);
        dispatch::dispatch_2d(&self.rt, &p, nx, ny, f).map_err(metal_err)
    }

    fn ktg(
        &self,
        name: &str,
        gx: usize,
        gy: usize,
        threads: usize,
        f: impl FnOnce(&mut Binder<'_>),
    ) -> Res<()> {
        let p = self.rt.pipeline(name).map_err(metal_err)?;
        self.waits.note_kernel(name);
        dispatch::dispatch_2d_tg(&self.rt, &p, gx, gy, threads, f).map_err(metal_err)
    }

    fn ktg_fc(
        &self,
        name: &str,
        constants: &[(usize, u32)],
        gx: usize,
        gy: usize,
        threads: usize,
        f: impl FnOnce(&mut Binder<'_>),
    ) -> Res<()> {
        let p = self
            .rt
            .pipeline_with_u32_constants(name, constants)
            .map_err(metal_err)?;
        self.waits.note_kernel(name);
        dispatch::dispatch_2d_tg(&self.rt, &p, gx, gy, threads, f).map_err(metal_err)
    }

    /// The next status slot, recorded for `op` in recording order. Its
    /// words are zero (the host clears slots after each scan). A full slab
    /// forces a waited commit first; at this point every slot already taken
    /// belongs to fully encoded work.
    fn status(&self, op: &'static str) -> Res<St> {
        self.status_entry(op, None)
    }

    /// [`Self::status`] for an entry that also holds ring word `fault_word`: the scan that drains
    /// the entry reads and frees the word. The word is held by the caller across this call, which
    /// may settle, and so is in neither the free list nor a pending entry while it does.
    fn status_entry(&self, op: &'static str, fault_word: Option<usize>) -> Res<St> {
        #[cfg(test)]
        {
            if fault_word.is_some() {
                self.injected_dequant_failure(DequantFail::Status)?;
            }
        }
        if self.book.borrow().used == SLAB_SLOTS {
            self.note_dispatches();
            self.settle(Scan::All, Wait::SlabFull)?;
        }
        let mut book = self.book.borrow_mut();
        if book.used == SLAB_SLOTS {
            return Err(metal_err("status slab still full after a waited commit"));
        }
        let slot = book.used;
        book.used += 1;
        let cmd = book.cmd;
        book.pending.push(Entry {
            slot,
            op,
            cmd,
            sealed: false,
            clean_of: None,
            fault_word,
        });
        Ok(St {
            buf: self.slab.clone(),
            off: slot * ST_BYTES,
        })
    }

    /// Keep the current command's slots taken so far even if it fails later.
    fn seal(&self) {
        let mut book = self.book.borrow_mut();
        let cmd = book.cmd;
        for e in book.pending.iter_mut().filter(|e| e.cmd == cmd) {
            e.sealed = true;
        }
    }

    /// Flag word `word` if any element of `v` is NaN or infinite.
    fn check(&self, st: &St, v: &V, word: u32) -> Res<()> {
        let n = u32_of(v.n)?;
        self.k1("ojas_check_finite", v.n.div_ceil(CHECK_PER_THREAD), |b| {
            bind(b, v, 0);
            bind_st(b, st, 1);
            set_u32(b, n, 2);
            set_u32(b, word, 3);
        })
    }

    /// Flag word `word` if any element of `v` is NaN or `+inf` (`-inf` is allowed).
    fn check_bias_neg_inf(&self, st: &St, v: &V, word: u32) -> Res<()> {
        let n = u32_of(v.n)?;
        self.k1(
            "ojas_check_bias_neg_inf",
            v.n.div_ceil(CHECK_PER_THREAD),
            |b| {
                bind(b, v, 0);
                bind_st(b, st, 1);
                set_u32(b, n, 2);
                set_u32(b, word, 3);
            },
        )
    }

    /// [`Self::check`] of a bf16 window, on its bits.
    fn check_half(&self, st: &St, h: &Half, word: u32) -> Res<()> {
        let (n, first) = (u32_of(h.n)?, u32_of(h.first)?);
        self.k1(
            "ojas_check_finite_bf16",
            h.n.div_ceil(CHECK_PER_THREAD),
            |b| {
                set_gpu_buf_offset(b, &h.buf, h.base, 0);
                bind_st(b, st, 1);
                set_u32(b, n, 2);
                set_u32(b, word, 3);
                set_u32(b, first, 4);
            },
        )
    }

    /// [`Self::check`] of a typed KV window (`F32`, `Bf16`, or `Fp8E4M3`).
    fn check_typed(&self, st: &St, v: &TypedView, word: u32) -> Res<()> {
        let (n, first) = (u32_of(v.n)?, u32_of(v.first)?);
        let kernel = match v.dtype {
            KvDtype::F32 => {
                return self.k1("ojas_check_finite", v.n.div_ceil(CHECK_PER_THREAD), |b| {
                    set_gpu_buf_offset(b, &v.buf, v.base, 0);
                    bind_st(b, st, 1);
                    set_u32(b, n, 2);
                    set_u32(b, word, 3);
                });
            }
            KvDtype::Bf16 => "ojas_check_finite_bf16",
            KvDtype::Fp8E4M3 => "tessl_check_finite_fp8",
        };
        self.k1(kernel, v.n.div_ceil(CHECK_PER_THREAD), |b| {
            set_gpu_buf_offset(b, &v.buf, v.base, 0);
            bind_st(b, st, 1);
            set_u32(b, n, 2);
            set_u32(b, word, 3);
            set_u32(b, first, 4);
        })
    }

    /// Whether window `a` of `elem`-byte elements lies inside a range of its
    /// buffer already known finite and not written since: scanned by a
    /// [`Self::freeze`], or derived from such a buffer or from a dequant's output.
    fn known_clean(&self, a: Arg, elem: usize) -> bool {
        let Some(end) = a.n.checked_mul(elem).and_then(|b| b.checked_add(a.off)) else {
            return false;
        };
        self.book.borrow().clean.get(&a.id).is_some_and(|c| {
            c.windows
                .iter()
                .any(|&(start, stop)| start <= a.off && end <= stop)
        })
    }

    /// [`Self::check`] of `v`, the window `a` names, unless a clean mark
    /// (frozen or derived) already answers for it. An operand with no mark is
    /// scanned as ever.
    fn check_operand(&self, st: &St, a: Arg, v: &V, word: u32) -> Res<()> {
        if self.known_clean(a, 4) {
            return Ok(());
        }
        self.check(st, v, word)
    }

    /// [`Self::check_operand`] of a bf16 window.
    fn check_half_operand(&self, st: &St, a: Arg, h: &Half, word: u32) -> Res<()> {
        if self.known_clean(a, 2) {
            return Ok(());
        }
        self.check_half(st, h, word)
    }

    /// [`Self::check_operand`] for an attention operand that may be f32 or
    /// 4-byte-aligned native bf16.
    pub(super) fn check_attn_operand(
        &self,
        st: &St,
        a: Arg,
        v: &V,
        bf16: bool,
        word: u32,
    ) -> Res<()> {
        if bf16 {
            let h = Half {
                buf: v.buf.clone(),
                base: v.off,
                first: 0,
                n: v.n,
            };
            self.check_half_operand(st, a, &h, word)
        } else {
            self.check_operand(st, a, v, word)
        }
    }

    /// Refuse a write into a frozen parameter: the mark says the buffer is
    /// finite because it never changes, so no op may change it.
    ///
    /// A widened copy is the exception: it is a new buffer the caller owns
    /// (`to_f32` of a frozen bf16 weight is public), so a write to it is
    /// legitimate and withdraws its mark instead, and every later op scans it
    /// again. The withdrawal precedes the write in the command order, so the
    /// mark is never live over changed bytes.
    fn writable(&self, op: &'static str, a: Arg) -> Res<()> {
        let mut book = self.book.borrow_mut();
        let derived = match book.clean.get(&a.id) {
            None => return Ok(()),
            Some(c) => c.from.is_some(),
        };
        if derived {
            book.clean.remove(&a.id);
            return Ok(());
        }
        Err(metal_err(format!(
            "{op}: device buffer {} is a frozen, checked parameter and is not written",
            a.id
        )))
    }

    /// Whether window `a` of `elem`-byte elements is already inside a window
    /// a [`Self::freeze`] scanned (not a widened copy's inherited one).
    fn frozen_root(&self, a: Arg, elem: usize) -> bool {
        let Some(end) = a.n.checked_mul(elem).and_then(|b| b.checked_add(a.off)) else {
            return false;
        };
        self.book.borrow().clean.get(&a.id).is_some_and(|c| {
            c.from.is_none()
                && c.windows
                    .iter()
                    .any(|&(start, stop)| start <= a.off && end <= stop)
        })
    }

    /// Check window `x` (bf16 when `half`) for NaN and infinity once, and
    /// mark its buffer so later ops skip that scan ([`Self::check_operand`])
    /// and refuse to write it ([`Self::writable`]). The check is recorded
    /// like any other: a fault is reported at the next sync, and a faulted
    /// check withdraws the mark in [`Self::scan`], so a buffer that is not
    /// finite is never skipped.
    fn freeze(&mut self, x: Arg, half: bool) -> Res<Reply> {
        const OP: &str = "freeze_checked";
        // Freezing a window again scans nothing and records nothing: the
        // bytes cannot have changed, and a repeat must not grow the list
        // every op's lookup walks.
        if self.frozen_root(x, if half { 2 } else { 4 }) {
            return Ok(Reply::Done);
        }
        // The views validate the window (its end cannot overflow below).
        if half {
            let h = self.half_view(x)?;
            let st = self.status(OP)?;
            self.check_half(&st, &h, ST_IN)?;
        } else {
            let v = self.view(x)?;
            let st = self.status(OP)?;
            self.check(&st, &v, ST_IN)?;
        }
        let end = x.off + x.n * if half { 2 } else { 4 };
        let mut book = self.book.borrow_mut();
        if let Some(e) = book.pending.last_mut() {
            e.clean_of = Some(x.id);
        }
        let mark = book.clean.entry(x.id).or_insert_with(|| Clean {
            windows: Vec::new(),
            from: None,
        });
        // A derived mark frozen on purpose is a frozen root from now on, and what it vouches for
        // is what this scan covered: the windows it inherited from its source say nothing about
        // bytes this scan did not read (the source may have faulted), so they go.
        if mark.from.take().is_some() {
            mark.windows.clear();
        }
        mark.windows.push((x.off, end));
        Ok(Reply::Done)
    }

    /// Elements `start..start + dst.n` of `h` widened exactly into `dst`.
    fn widen_into(&self, h: &Half, start: usize, dst: &V) -> Res<()> {
        if start.checked_add(dst.n).is_none_or(|end| end > h.n) {
            return Err(metal_err(format!(
                "bf16 rows {start}..+{} are outside a window of {}",
                dst.n, h.n
            )));
        }
        let (n, first) = (u32_of(dst.n)?, u32_of(h.first + start)?);
        self.k1("ojas_bf16_to_f32", dst.n, |b| {
            set_gpu_buf_offset(b, &h.buf, h.base, 0);
            bind(b, dst, 1);
            set_u32(b, n, 2);
            set_u32(b, first, 3);
        })
    }

    fn copy_if_clean(&self, st: &St, src: &V, dst: &V) -> Res<()> {
        let n = u32_of(dst.n)?;
        self.k1(
            "ojas_copy_if_clean",
            dst.n.div_ceil(CHECK_PER_THREAD),
            |b| {
                bind(b, src, 0);
                bind(b, dst, 1);
                bind_st(b, st, 2);
                set_u32(b, n, 3);
            },
        )
    }

    /// `out = alpha x + beta y` through one of the three Muon combination
    /// kernels: `ojas_axpby` (two products and a sum), `ojas_axpby_fma`
    /// (`fma(beta, y, alpha x)`, torch's fused `add(.., alpha=beta)`) or
    /// `ojas_axpby_bf16` (every op rounded to bf16).
    #[allow(clippy::too_many_arguments)]
    fn axpby(&self, kernel: &str, x: &V, y: &V, out: &V, alpha: f32, beta: f32) -> Res<()> {
        let n = u32_of(out.n)?;
        self.k1(kernel, out.n, |b| {
            bind(b, x, 0);
            bind(b, y, 1);
            bind(b, out, 2);
            set_u32(b, n, 3);
            set_f32(b, alpha, 4);
            set_f32(b, beta, 5);
        })
    }

    /// `dst = r(src)`, `r` rounding to bf16; `src` and `dst` may be one view.
    fn round_bf16_into(&self, src: &V, dst: &V) -> Res<()> {
        let n = u32_of(dst.n)?;
        self.k1("ojas_round_bf16", dst.n, |b| {
            bind(b, src, 0);
            bind(b, dst, 1);
            set_u32(b, n, 2);
        })
    }

    /// Reduce `src` into `out[slot]`. mode 0 sum, 1 max |x|, 2 sum of
    /// (x / scale)^2 with the scale read at `scale` (buffer, byte offset).
    fn reduce(
        &self,
        src: &V,
        mode: u32,
        scale: Option<(&GpuBuffer, usize)>,
        out: &GpuBuffer,
        slot: u32,
    ) -> Res<()> {
        let groups = reduce_groups(src.n);
        let chunk = src.n.div_ceil(groups);
        let part = self.fresh(groups)?;
        let n = u32_of(src.n)?;
        let chunk_u = u32_of(chunk)?;
        let groups_u = u32_of(groups)?;
        let mode_raw = mode | if self.bf16_accum() { 0x8000_0000 } else { 0 };
        self.ktg("ojas_reduce_partial", groups, 1, 256, |b| {
            bind(b, src, 0);
            bind(b, &part, 1);
            set_u32(b, n, 2);
            set_u32(b, chunk_u, 3);
            set_u32(b, mode_raw, 4);
            match scale {
                Some((buf, off)) => set_gpu_buf_offset(b, buf, off, 5),
                None => set_gpu_buf_offset(b, out, 0, 5),
            }
        })?;
        self.ktg("ojas_reduce_final", 1, 1, 256, |b| {
            bind(b, &part, 0);
            set_gpu_buf_offset(b, out, 0, 1);
            set_u32(b, groups_u, 2);
            set_u32(b, mode_raw, 3);
            set_u32(b, slot, 4);
        })
    }

    fn run(&mut self, cmd: Cmd) -> Res<Reply> {
        match cmd {
            Cmd::Free { id } => {
                self.free(id);
                Ok(Reply::Done)
            }
            // `serve` answers it first; kept here so the match stays total.
            Cmd::Memory { .. } => Ok(Reply::Memory(self.memory())),
            Cmd::TrimPool => self.trim_pool(),
            Cmd::InlineUploads { on } => {
                self.book.borrow_mut().inline_uploads = on;
                Ok(Reply::Done)
            }
            // Validated on the host (`check_mem_cap`) before it is sent.
            Cmd::SetMemCap { bytes } => {
                self.book.borrow_mut().mem_cap = bytes;
                Ok(Reply::Done)
            }
            // Validated on the host (`check_overlap_dispatches`) before it is sent.
            Cmd::SetOverlap { dispatches } => {
                self.book.borrow_mut().overlap = dispatches;
                Ok(Reply::Done)
            }
            Cmd::Upload { src } => self.upload(&src),
            Cmd::UploadFrom { n, dtype, source } => self.upload_from(n, dtype, source),
            Cmd::Run(job) => self.run_provider(job),
            #[cfg(test)]
            Cmd::InjectPanic => {
                let st = self.status("inject_panic")?;
                let open_work = self.fresh(1)?;
                self.check(&st, &open_work, ST_IN)?;
                panic!("injected device-thread panic");
            }
            #[cfg(test)]
            Cmd::FailNextRead => {
                self.book.borrow_mut().fail_next_read = true;
                Ok(Reply::Done)
            }
            #[cfg(test)]
            #[cfg(test)]
            Cmd::FailNextSettle { why } => {
                self.book.borrow_mut().fail_settle = Some(why);
                Ok(Reply::Done)
            }
            #[cfg(test)]
            Cmd::FailNextDequant { at } => {
                self.book.borrow_mut().fail_dequant = Some(at);
                Ok(Reply::Done)
            }
            #[cfg(test)]
            Cmd::SetPoolCap { bytes } => {
                self.rt.set_pool_cache_cap_bytes(bytes);
                Ok(Reply::Done)
            }
            #[cfg(test)]
            Cmd::PoisonRuntime => {
                self.rt.poison_as_shared_event_timeout_for_test();
                Ok(Reply::Done)
            }
            #[cfg(test)]
            Cmd::SetEventWaitMs { .. }
            | Cmd::ForceWaitNext { .. }
            | Cmd::RuntimePoisoned
            | Cmd::ForceWaitAt { .. }
            | Cmd::FillSlab
            | Cmd::SetFreed { .. }
            | Cmd::GpuOutstanding => Err(metal_err(
                "a wait test hook is served outside command, never run",
            )),
            #[cfg(test)]
            Cmd::Tune {
                overlap,
                ws_limit,
                fail_allocs,
            } => {
                let mut book = self.book.borrow_mut();
                book.overlap = overlap.unwrap_or(book.overlap);
                // `Some(0)` is tessl's "no figure": the unreported state.
                book.ws_limit = ws_limit.map_or(book.ws_limit, ws_limit_of);
                book.fail_allocs = fail_allocs;
                Ok(Reply::Done)
            }
            Cmd::Sync => {
                self.settle(Scan::All, Wait::Sync)?;
                self.report()?;
                Ok(Reply::Done)
            }
            Cmd::Flush => self.flush(),
            Cmd::Read { id, off, len } => self.read(id, off, len),
            Cmd::Lend { args, fold } => self.lend(args, fold),
            Cmd::Permute {
                x,
                rank,
                oshape,
                istride,
                generic,
                bf16,
            } => self.permute(x, rank, &oshape, &istride, generic, bf16),
            Cmd::LayerNorm {
                x,
                w,
                b,
                rows,
                dim,
                eps,
                bf16,
            } => self.layer_norm([x, w, b], [rows, dim], eps, bf16),
            Cmd::GeluErf { x } => self.gelu_erf(x),
            Cmd::Bcast {
                x,
                y,
                mul,
                rank,
                oshape,
                xstride,
                ystride,
            } => self.bcast([x, y], mul, rank, &oshape, &xstride, &ystride),
            Cmd::ScaleFwd { x, scale } => self.scale_fwd(x, scale),
            Cmd::Softmax { x, rows, dim } => self.softmax(x, rows, dim),
            Cmd::Embed {
                table,
                half,
                ids,
                vocab,
                dim,
            } => self.embed(table, half, ids, vocab, dim),
            Cmd::Argmax { x, rows, cols } => self.argmax(x, rows, cols),
            Cmd::Topk { x, rows, cols, k } => self.topk(x, rows, cols, k),
            Cmd::EmbedBwd {
                table,
                half,
                grad,
                rows,
                dim,
            } => self.embed_bwd(table, half, grad, &rows, dim),
            Cmd::Linear {
                x,
                w,
                rows,
                kin,
                nout,
                lane,
            } => self.linear(x, w, rows, kin, nout, lane),
            Cmd::LinearBias {
                x,
                w,
                bias,
                rows,
                kin,
                nout,
                lane,
            } => self.linear_bias(x, w, bias, rows, kin, nout, lane),
            Cmd::LinearBwd {
                x,
                w,
                gy,
                rows,
                kin,
                nout,
                gx_lane,
                gw_lane,
            } => self.linear_bwd(x, w, gy, rows, kin, nout, [gx_lane, gw_lane]),
            Cmd::LinearBwdInput {
                x,
                w,
                gy,
                rows,
                kin,
                nout,
                lane,
            } => self.linear_bwd_input(x, w, gy, rows, kin, nout, lane),
            Cmd::Rms { sides, eps } => self.rms_sides(&sides, eps),
            Cmd::Rope {
                op,
                x,
                cos,
                sin,
                rows,
                dim,
                rotary,
                mode,
                backward,
                bf16,
            } => self.rope(op, [x, cos, sin], [rows, dim, rotary], mode, backward, bf16),
            Cmd::Sdpa { q, k, v, geom } => self.sdpa(q, k, v, geom),
            Cmd::Attn {
                op,
                q,
                k,
                v,
                bias,
                lens,
                mask,
                geom,
                extra,
            } => self.attn_gen(op, [q, k, v], bias, lens, mask, geom, extra),
            Cmd::Conv2d {
                op,
                x,
                w,
                bias,
                geom,
                lane,
                pointwise,
                tops,
            } => {
                if pointwise {
                    self.conv2d_pointwise(op, [x, w], bias, geom, lane)
                } else if let Some(precision) = (lane != Lane::FixedOrder)
                    .then(|| tops_precision(tops, &geom))
                    .flatten()
                {
                    self.conv2d_tops(op, [x, w], bias, geom, precision)
                } else {
                    self.conv2d(op, [x, w], bias, geom, lane)
                }
            }
            Cmd::ConvTranspose2d {
                op,
                x,
                w,
                bias,
                geom,
            } => self.conv_transpose2d(op, [x, w], bias, geom),
            Cmd::DepthwiseConv2d {
                op,
                x,
                w,
                bias,
                geom,
            } => self.depthwise_conv2d(op, [x, w], bias, geom),
            Cmd::Bilinear { x, geom } => self.bilinear(x, geom),
            Cmd::MaxPool2d { x, geom } => self.max_pool2d(x, geom),
            Cmd::MaxPool2dBwd { x, dy, geom } => self.max_pool2d_bwd(x, dy, geom),
            Cmd::AvgPool2d { x, geom } => self.avg_pool2d(x, geom),
            Cmd::ReluBwd { x, gy } => self.relu_bwd(x, gy),
            Cmd::SliceBwd {
                g,
                dims: [outer, inner, axis_len, start, len],
            } => self.slice_bwd(g, [outer, inner, axis_len, start, len]),
            Cmd::BilinearBwd {
                x,
                dy,
                geom,
                ys,
                xs,
            } => self.bilinear_bwd(x, dy, geom, ys, xs),
            Cmd::AvgPool2dBwd { dy, geom } => self.avg_pool2d_bwd(dy, geom),
            Cmd::BatchNorm {
                args,
                geom,
                training,
                momentum,
                eps,
            } => self.batch_norm(args, geom, training, momentum, eps),
            Cmd::BatchNormBwd {
                args,
                geom,
                training,
            } => self.batch_norm_bwd(args, geom, training),
            Cmd::Concat {
                xs,
                outer,
                inner,
                axis_lens,
            } => self.concat(&xs, outer, inner, &axis_lens),
            Cmd::Slice {
                x,
                outer,
                inner,
                axis_len,
                start,
                len,
            } => self.slice([x], [outer, inner, axis_len, start, len]),
            Cmd::Fill { bytes, word } => self.fill(bytes, word),
            Cmd::GroupNorm { x, w, b, geom, eps } => self.group_norm([x, w, b], geom, eps),
            Cmd::GroupNormBwd {
                x,
                w,
                b,
                gy,
                geom,
                batch,
                eps,
            } => self.group_norm_bwd([x, w, b, gy], geom, batch, eps),
            Cmd::GenPointwise {
                op,
                kernel,
                inputs,
                n_outputs,
                scalars,
            } => self.gen_pointwise(op, kernel, &inputs, n_outputs, &scalars),
            Cmd::GenLossReduce {
                op,
                partial_kernel,
                pred,
                target,
                extra,
            } => self.gen_loss_reduce(op, partial_kernel, pred, target, extra),
            Cmd::GenMaxScaledLossReduce {
                op,
                partial_kernel,
                loss_kind,
                pred,
                target,
                extra,
            } => {
                self.gen_max_scaled_loss_reduce(op, partial_kernel, loss_kind, pred, target, extra)
            }
            Cmd::LogSigmoidFwd { input } => self.log_sigmoid_fwd(input),
            Cmd::LogSigmoidBwd { input, grad_output } => self.log_sigmoid_bwd(input, grad_output),
            Cmd::GenLogSoftmax {
                op,
                kernel,
                x,
                g,
                rows,
                cols,
            } => self.gen_log_softmax(op, kernel, x, g, rows, cols),
            Cmd::GenNllFwd {
                op,
                log_probs,
                targets,
                rows,
                cols,
                ignore,
                valid,
            } => self.gen_nll_fwd(op, log_probs, targets, rows, cols, ignore, valid),
            Cmd::GenNllBwd {
                op,
                log_probs,
                targets,
                rows,
                cols,
                ignore,
                scale,
            } => self.gen_nll_bwd(op, log_probs, targets, rows, cols, ignore, scale),
            Cmd::GenBceOptsFwd {
                op,
                from_logits,
                x,
                target,
                pos_weight,
                weight,
                mask,
                mode,
            } => self.gen_bce_opts_fwd(op, from_logits, x, target, pos_weight, weight, mask, mode),
            Cmd::GenBceOptsBwd {
                op,
                from_logits,
                x,
                target,
                pos_weight,
                weight,
                mask,
                grad_output,
                mode,
            } => self.gen_bce_opts_bwd(
                op,
                from_logits,
                x,
                target,
                pos_weight,
                weight,
                mask,
                grad_output,
                mode,
            ),
            Cmd::SdpaBwd { args, geom } => self.sdpa_bwd(args, geom),
            Cmd::AttnBwd {
                op,
                args,
                bias,
                lens,
                mask,
                geom,
            } => self.attn_gen_bwd(op, args, bias, lens, mask, geom),
            Cmd::Gate {
                x,
                w,
                b,
                attn,
                rows,
                din,
                heads,
                dh,
                save,
            } => {
                let mode = if save {
                    GateMode::ForwardSaving
                } else {
                    GateMode::Forward
                };
                self.gate(x, w, b, attn, mode, [rows, din, heads, dh])
            }
            Cmd::GateBwd {
                x,
                w,
                b,
                attn,
                gy,
                scales,
                rows,
                din,
                heads,
                dh,
            } => {
                let mode = match scales {
                    Some(s) => GateMode::BackwardSaved(gy, s),
                    None => GateMode::Backward(gy),
                };
                self.gate(x, w, b, attn, mode, [rows, din, heads, dh])
            }
            Cmd::Vres { v, v0, lam } => self.vres(v, v0, lam, None),
            Cmd::VresBwd { v, v0, lam, gy } => self.vres(v, v0, lam, Some(gy)),
            Cmd::Gdn { x } => self.gdn(x),
            Cmd::GdnBwd {
                x,
                ckpt,
                d_o,
                d_fin,
            } => self.gdn_bwd(x, ckpt, d_o, d_fin),
            Cmd::Conv1d { x, w, geom } => self.conv1d(x, w, geom),
            Cmd::Conv1dBwd {
                x,
                w,
                gy,
                geom,
                part,
            } => self.conv1d_bwd([x, w, gy], geom, part),
            Cmd::GatedRms {
                x,
                z,
                w,
                rows,
                dim,
                eps,
                bf16,
            } => self.gated_rms([x, z, w], [rows, dim], eps, bf16),
            Cmd::GatedRmsBwd {
                x,
                z,
                w,
                gy,
                rows,
                dim,
                eps,
                part,
                bf16,
            } => self.gated_rms_bwd([x, z, w, gy], [rows, dim], eps, part, bf16),
            Cmd::RoundBf16 { x } => self.round_bf16(x),
            Cmd::ToF32 { x } => self.widen_bf16(x),
            Cmd::ToF32F16 { x } => self.widen_f16(x),
            Cmd::StridedBinary {
                a,
                b,
                geom,
                out_elems,
                rank,
                mode,
                flags,
            } => self.strided_binary(a, b, &geom, out_elems, rank, mode, flags),
            Cmd::StridedUnary {
                x,
                geom,
                out_elems,
                rank,
                mode,
                is_f16,
                scalar,
            } => self.strided_unary(x, &geom, out_elems, rank, mode, is_f16, scalar),
            Cmd::Freeze { x, half } => self.freeze(x, half),
            Cmd::ToBf16 { x } => self.narrow_bf16(x),
            Cmd::DequantAffine {
                packed,
                scales,
                biases,
                bits,
                group_size,
                rows,
                cols,
            } => self.dequant_affine([packed, scales, biases], bits, group_size, [rows, cols]),
            Cmd::DequantFp8 {
                data,
                scales,
                group_size,
                rows,
                cols,
            } => self.dequant_fp8(data, scales, group_size, [rows, cols]),
            Cmd::LinearQForward {
                x,
                packed,
                scales,
                biases,
                bits,
                rows,
                kin,
                nout,
                exact,
            } => self.linear_q_forward(x, [packed, scales, biases], bits, [rows, kin, nout], exact),
            Cmd::LinearQBackwardInput {
                x,
                packed,
                scales,
                biases,
                gy,
                bits,
                rows,
                kin,
                nout,
                exact,
            } => self.linear_q_backward_input(
                x,
                [packed, scales, biases],
                gy,
                bits,
                [rows, kin, nout],
                exact,
            ),
            Cmd::Silu { x, bf16 } => self.silu(x, None, bf16),
            Cmd::SiluBwd { x, gy, bf16 } => self.silu(x, Some(gy), bf16),
            Cmd::Swiglu { gate, up, bf16 } => self.swiglu(gate, up, None, bf16),
            Cmd::SwigluBwd { gate, up, gy, bf16 } => self.swiglu(gate, up, Some(gy), bf16),
            Cmd::Sigmoid { x } => self.sigmoid(x, None),
            Cmd::Relu { x } => self.relu(x),
            Cmd::SigmoidBwd { x, gy } => self.sigmoid(x, Some(gy)),
            Cmd::GdnDecay {
                a,
                a_log,
                dt_bias,
                heads,
            } => self.gdn_decay([a, a_log, dt_bias], heads),
            Cmd::GdnDecayBwd {
                a,
                a_log,
                dt_bias,
                gy,
                heads,
            } => self.gdn_decay_bwd([a, a_log, dt_bias, gy], heads),
            Cmd::Mul { a, b } => self.mul(a, b, None),
            Cmd::MulBwd { a, b, gy } => self.mul(a, b, Some(gy)),
            Cmd::Add { x, y } => self.add(x, y),
            Cmd::AddBwd { x, y, gy } => self.add_bwd(x, y, gy),
            Cmd::Ce {
                logits,
                targets,
                rows,
                vocab,
                ignore,
                valid,
                grad,
            } => self.ce(logits, targets, rows, vocab, ignore, valid, grad),
            Cmd::SeqLogProbs {
                logits,
                targets,
                grad_output,
                rows,
                vocab,
                ignore,
            } => self.seq_log_probs(logits, targets, grad_output, rows, vocab, ignore),
            Cmd::ClipNorm { grads } => self.clip_norm(&grads),
            Cmd::Scale { op, grads, scale } => self.scale(op, &grads, scale),
            Cmd::Accumulate { acc, g, in_place } => self.accumulate(acc, g, in_place),
            Cmd::LinearCe {
                x,
                w,
                t,
                geom,
                ignore,
                valid,
            } => self.linear_ce(x, w, t, geom, ignore, valid),
            Cmd::CachedAttn {
                q,
                k,
                v,
                kv_dtype,
                batch,
                tq,
                heads,
                kv_heads,
                d,
                cap,
                kv_len,
                window,
            } => self.cached_attn(
                q,
                k,
                v,
                kv_dtype,
                [batch, tq, heads, kv_heads, d, cap, kv_len, window],
            ),
            Cmd::KvWrite {
                cache,
                src,
                cache_dtype,
                src_dtype,
                batch,
                tn,
                cap,
                row,
                at,
            } => self.kv_write(cache, src, cache_dtype, src_dtype, batch, tn, cap, row, at),
            Cmd::PagedKvWrite {
                pool,
                src,
                slot_mapping,
                pool_dtype,
                src_dtype,
                num_tokens,
                row,
                total_slots,
                check_slots,
            } => self.paged_kv_write(
                pool,
                src,
                slot_mapping,
                pool_dtype,
                src_dtype,
                num_tokens,
                row,
                total_slots,
                check_slots,
            ),
            Cmd::PagedAttn {
                q,
                k_pool,
                v_pool,
                block_tables,
                context_lens,
                query_offsets,
                kv_dtype,
                total_q,
                num_seqs,
                max_blocks_per_seq,
                num_blocks,
                block_size,
                heads,
                kv_heads,
                d,
                window,
                splits,
            } => self.paged_attn(
                q,
                k_pool,
                v_pool,
                block_tables,
                context_lens,
                query_offsets,
                kv_dtype,
                [
                    total_q,
                    num_seqs,
                    max_blocks_per_seq,
                    num_blocks,
                    block_size,
                    heads,
                    kv_heads,
                    d,
                    window,
                    splits,
                ],
            ),
            Cmd::AdamW {
                p,
                g,
                m,
                v,
                scalars,
            } => self.adamw(p, g, m, v, &scalars),
            Cmd::AdamWBatch { entries } => self.adamw_batch(&entries),
            Cmd::CheckGradsFinite { grads, max_abs } => self.check_grads_finite(&grads, max_abs),
            Cmd::Muon {
                p,
                g,
                m,
                rows,
                cols,
                momentum,
                nesterov,
                decay,
                alpha,
                bf16,
            } => self.muon(p, g, m, rows, cols, momentum, nesterov, decay, alpha, bf16),
            Cmd::Conv2dBwd {
                op,
                x,
                w,
                bias,
                gy,
                geom,
            } => self.conv2d_bwd(op, [x, w, gy], bias, geom),
            Cmd::DepthwiseConv2dBwd {
                op,
                x,
                w,
                bias,
                gy,
                geom,
            } => self.depthwise_conv2d_bwd(op, [x, w, gy], bias, geom),
            Cmd::ConvTranspose2dBwd {
                op,
                x,
                w,
                bias,
                gy,
                geom,
            } => self.conv_transpose2d_bwd(op, [x, w, gy], bias, geom),
            Cmd::LnBwd {
                x,
                w,
                b,
                gy,
                geom,
                eps,
                bf16,
            } => self.ln_bwd([x, w, b, gy], geom, eps, bf16),
            Cmd::ClnBwd {
                x,
                w,
                b,
                gy,
                geom,
                eps,
            } => self.cln_bwd([x, w, b, gy], geom, eps),
            Cmd::GeluErfBwd { x, gy } => self.gelu_erf_bwd(x, gy),
            Cmd::SoftmaxBwd { y, gy, rows, dim } => self.softmax_bwd(y, gy, rows, dim),
            Cmd::ExactRmsNormFwd {
                x,
                w,
                rows,
                dim,
                eps,
            } => self.exact_rms_norm_fwd(x, w, rows, dim, eps),
            Cmd::ExactRmsNormBwd {
                x,
                w,
                gy,
                rows,
                dim,
                eps,
            } => self.exact_rms_norm_bwd(x, w, gy, rows, dim, eps),
            Cmd::ExactSoftmaxFwd { x, rows, dim } => self.exact_softmax_fwd(x, rows, dim),
            Cmd::ExactSoftmaxBwd { y, gy, rows, dim } => self.exact_softmax_bwd(y, gy, rows, dim),
            Cmd::ExactCausalSdpaFwd {
                q,
                k,
                v,
                total_heads,
                time,
                dim,
                scale,
                kv_heads,
                heads,
                window,
            } => self.exact_causal_sdpa_fwd(
                q,
                k,
                v,
                total_heads,
                time,
                dim,
                scale,
                kv_heads,
                heads,
                window,
            ),
            Cmd::ExactCausalSdpaBwd {
                q,
                k,
                v,
                out,
                lse,
                gy,
                total_heads,
                time,
                dim,
                scale,
                kv_heads,
                heads,
                window,
            } => self.exact_causal_sdpa_bwd(
                q,
                k,
                v,
                out,
                lse,
                gy,
                total_heads,
                time,
                dim,
                scale,
                kv_heads,
                heads,
                window,
            ),
            Cmd::ExactCeFwd {
                logits,
                targets,
                rows,
                vocab,
                has_ignore,
                ignore_index,
                denom,
            } => self.exact_ce_fwd(
                logits,
                targets,
                rows,
                vocab,
                has_ignore,
                ignore_index,
                denom,
            ),
            Cmd::ExactCeBwd {
                logits,
                targets,
                rows,
                vocab,
                has_ignore,
                ignore_index,
                denom,
            } => self.exact_ce_bwd(
                logits,
                targets,
                rows,
                vocab,
                has_ignore,
                ignore_index,
                denom,
            ),
            Cmd::ExactUnary { kernel, x } => self.exact_unary(kernel, x),
            Cmd::ExactBinary { kernel, a, b } => self.exact_binary(kernel, a, b),
            Cmd::ExactScaleFwd { x, scale } => self.exact_scale_fwd(x, scale),
            Cmd::ExactStridedUnary {
                x,
                geom,
                out_elems,
                rank,
                mode,
                is_f16,
                scalar,
            } => self.exact_strided_unary(x, &geom, out_elems, rank, mode, is_f16, scalar),
            Cmd::ExactStridedBinary {
                a,
                b,
                geom,
                out_elems,
                rank,
                mode,
                flags,
            } => self.exact_strided_binary(a, b, &geom, out_elems, rank, mode, flags),
            Cmd::ExactAdamW {
                p,
                g,
                m,
                v,
                flags,
                f64_scalars,
            } => self.exact_adamw(p, g, m, v, flags, f64_scalars),
            Cmd::BcastGrad {
                op,
                g,
                other,
                scan,
                geom,
            } => self.bcast_grad(op, g, other, &scan, &geom),
            Cmd::GeluTanh { x } => self.gelu_tanh(x, None),
            Cmd::GeluTanhBwd { x, gy } => self.gelu_tanh(x, Some(gy)),
            Cmd::Tanh { x, gy } => self.tanh(x, gy),
            Cmd::ReduceAxis { x, dims, mean } => self.reduce_axis(x, dims, mean),
            Cmd::ReduceAxisBwd { g, dims, mean } => self.reduce_axis_bwd(g, dims, mean),
            Cmd::LinearBwdWeight {
                x,
                w,
                w_half,
                gy,
                rows,
                kin,
                nout,
                lane,
            } => self.linear_bwd_weight(x, w, w_half, gy, rows, kin, nout, lane),
            Cmd::SeqMean { x, lens, geom } => self.seq_mean(x, lens, geom),
            Cmd::SeqMeanBwd { grad, lens, geom } => self.seq_mean_bwd(grad, lens, geom),
            Cmd::L2Normalize { x, rows, dim } => self.l2_normalize(x, rows, dim),
            Cmd::L2NormalizeBwd {
                x,
                grad,
                rows,
                dim,
                eps,
            } => self.l2_normalize_bwd(x, grad, rows, dim, eps),
        }
    }

    /// tessl maps a buffer for the host only after a waited commit. With
    /// nothing recorded that costs no wait, so the bytes are mapped in. With
    /// work recorded, a small upload rides in the command itself: its words
    /// go into tessl's constant arena and `ojas_upload_words` copies them,
    /// in order with the recorded work, so nothing waits. A `U32` upload
    /// (token ids, targets) behind recorded work, at any size, is written
    /// on the host into a buffer fresh from the pool ([`Self::fresh_from`]),
    /// which no recorded command can be using: no upload wait, no room in
    /// the constant arena, and no copy but the one into the buffer. Its
    /// bytes count toward the memory-cap trigger like any allocation's, so
    /// a large one can still bring a [`Wait::MemCap`] forward. Any other
    /// upload waits ([`Wait::Upload`]) and maps.
    /// A new buffer holding `src`'s contiguous window. Small uploads behind
    /// recorded work ride inline (encoded into at most
    /// [`INLINE_UPLOAD_BYTES`] of host memory); the rest wait and are
    /// encoded straight into the buffer's mapping, so the host never holds a
    /// second copy of the window.
    fn upload(&mut self, src: &ojas_core::Tensor) -> Res<Reply> {
        let len = src
            .num_elements()?
            .checked_mul(src.dtype().size())
            .ok_or_else(|| metal_err("upload size overflows"))?;
        if let Some(mbuf) = src.mapped_buffer() {
            if mbuf.backend() != ojas_core::BackendId::Metal {
                return Err(ojas_core::OjasError::Placement {
                    op: "Worker::upload",
                    expected: Some(ojas_core::BackendId::Metal),
                    found: Some(mbuf.backend()),
                });
            }
            #[cfg(feature = "metal")]
            if let Some(shared) = mbuf.as_any().downcast_ref::<tessl::shared_buf::SharedBuf>() {
                let gpu = shared.to_gpu_buffer().ok_or_else(|| {
                    metal_err("Worker::upload: SharedBuf is not backed by a pooled buffer")
                })?;
                self.waits.note_upload(UploadRoute::Adopted, len);
                return Ok(self.adopt(gpu, len));
            }
            return Err(metal_err(
                "Worker::upload: mapped buffer is not a tessl SharedBuf",
            ));
        }
        self.note_dispatches();
        let behind = {
            let book = self.book.borrow();
            book.dirty && book.inline_uploads
        };
        if behind && src.dtype() == ojas_core::DType::U32 {
            let ids = self.fresh_from(src.u32_slice()?)?;
            self.waits.note_upload(UploadRoute::FreshIds, len);
            return Ok(self.adopt(ids.buf, len));
        }
        let buf = self.alloc(len)?;
        self.note_dispatches();
        let inline = {
            let book = self.book.borrow();
            book.dirty && book.inline_uploads && inline_upload_fits(len, book.inline_since_wait)
        };
        if inline {
            let bytes = src.to_ne_bytes()?;
            let n = len / 4;
            let dst = V {
                buf: buf.clone(),
                off: 0,
                n,
            };
            self.k1("ojas_upload_words", n, |b| {
                bind(b, &dst, 0);
                set_u32(b, n as u32, 1);
                b.bind_bytes(&bytes, 2);
            })?;
            self.book.borrow_mut().inline_since_wait += len;
            self.waits.note_upload(UploadRoute::Inline, len);
        } else {
            self.settle(Scan::All, Wait::Upload)?;
            let mut map = buf.try_contents_u8().map_err(metal_err)?;
            src.write_ne_bytes(&mut map[..len])?;
            self.waits.note_upload(UploadRoute::MappedWrite, len);
        }
        Ok(self.adopt(buf, len))
    }

    /// Give a new upload of `len` bytes its id.
    fn adopt(&mut self, buf: GpuBuffer, len: usize) -> Reply {
        let id = self.next_id;
        self.next_id += 1;
        self.bufs.insert(id, buf);
        Reply::Bufs(vec![NewBuf { id, bytes: len }])
    }

    /// An upload from a source (`ojas_core::upload_from`): a new buffer of
    /// `n` elements of `dtype` from the device's own allocator, a wait for
    /// recorded work exactly as a mapped-write upload waits
    /// ([`Wait::Upload`]), then the buffer's mapping handed to the source as
    /// a write-only sink of exactly `n` values. The buffer is adopted only
    /// when the source filled it: pool buffers are recycled, not zeroed, so
    /// a short write would expose stale bytes. Counted as
    /// [`UploadRoute::Sourced`].
    ///
    /// As for a lend's fold, the source's own error and its panic go back in
    /// the reply ([`SourceOutcome`]) and do not poison the backend, and the
    /// source is dropped here under `catch_unwind` too. A failed allocation
    /// or map is this command's error. Either way an unfilled buffer is
    /// dropped on this thread.
    fn upload_from(
        &mut self,
        n: usize,
        dtype: ojas_core::DType,
        mut source: SourceBox,
    ) -> Res<Reply> {
        let mut source = source
            .take()
            .ok_or_else(|| metal_err("upload_from: the source is missing"))?;
        let filled = self.source_into(n, dtype, &mut *source);
        // The source is spent: drop it before anything is adopted, so a
        // panic in its `Drop` leaves no buffer behind (the filled buffer, if
        // any, is dropped here, on this thread) and no count.
        if let Err(payload) = catch_unwind(AssertUnwindSafe(move || drop(source))) {
            drop(filled);
            return Ok(Reply::Sourced(SourceOutcome::Panicked(payload)));
        }
        match filled? {
            Ok((buf, len)) => {
                self.waits.note_upload(UploadRoute::Sourced, len);
                let id = self.next_id;
                self.next_id += 1;
                self.bufs.insert(id, buf);
                Ok(Reply::Sourced(SourceOutcome::Done(NewBuf {
                    id,
                    bytes: len,
                })))
            }
            Err(outcome) => Ok(Reply::Sourced(outcome)),
        }
    }

    /// [`Self::upload_from`]'s work: the buffer and its byte length once the
    /// source has filled it, or how the source failed. Nothing is adopted
    /// or counted here.
    fn source_into(
        &mut self,
        n: usize,
        dtype: ojas_core::DType,
        source: &mut dyn ojas_core::HostSource,
    ) -> Res<Result<(GpuBuffer, usize), SourceOutcome>> {
        use ojas_core::DType as D;
        let len = n
            .checked_mul(dtype.size())
            .ok_or_else(|| metal_err("upload_from size overflows"))?;
        if n == 0 || !matches!(dtype, D::F32 | D::Bf16 | D::F16) {
            return Err(metal_err(format!(
                "upload_from: {n} elements of {dtype:?} is not a source upload"
            )));
        }
        self.note_dispatches();
        let buf = self.alloc(len)?;
        self.note_dispatches();
        self.settle(Scan::All, Wait::Upload)?;
        let written = match dtype {
            D::F32 => {
                let mut map = buf.try_contents_f32().map_err(metal_err)?;
                let window = map
                    .get_mut(..n)
                    .ok_or_else(|| metal_err("upload_from: the mapping is short"))?;
                catch_unwind(AssertUnwindSafe(|| ojas_core::fill_f32(source, window)))
            }
            _ => {
                let mut map = buf.try_contents_u16().map_err(metal_err)?;
                let window = map
                    .get_mut(..n)
                    .ok_or_else(|| metal_err("upload_from: the mapping is short"))?;
                catch_unwind(AssertUnwindSafe(|| {
                    ojas_core::fill_half(source, dtype, window)
                }))
            }
        };
        Ok(match written {
            Ok(Ok(())) => Ok((buf, len)),
            Ok(Err(e)) => Err(SourceOutcome::Failed(e)),
            Err(payload) => Err(SourceOutcome::Panicked(payload)),
        })
    }

    /// A raw read waits and scans, holding any fault for the next sync point.
    fn read(&mut self, id: u64, off: usize, len: usize) -> Res<Reply> {
        let buf = self
            .bufs
            .get(&id)
            .cloned()
            .ok_or_else(|| metal_err(format!("unknown device buffer {id}")))?;
        let end = off
            .checked_add(len)
            .filter(|end| *end <= buf.nbytes())
            .ok_or_else(|| metal_err("read past the end of a device buffer"))?;
        self.settle(Scan::All, Wait::Read)?;
        #[cfg(test)]
        if std::mem::take(&mut self.book.borrow_mut().fail_next_read) {
            return Err(metal_err("injected read failure"));
        }
        let map = buf.try_contents_u8().map_err(metal_err)?;
        Ok(Reply::Bytes(map[off..end].to_vec()))
    }

    /// A lend (`ojas_core::lend`): every window checked as `view` and
    /// `half_view` check theirs, one wait for everything recorded, the
    /// pending fault reported exactly as `Cmd::Sync` reports it, and only
    /// then each buffer mapped in turn and its window lent, read-only and in
    /// order, to the fold. Nothing is copied.
    ///
    /// The mapping is tessl's host mapping: it commits and waits for the
    /// buffer's work itself and holds the runtime's access lease while it
    /// lives, so nothing can be encoded while a window is lent, and it is
    /// released on drop, a panic included. One mapping is live at a time.
    ///
    /// The fold's own error and its panic go back to the caller in the reply
    /// ([`LendOutcome`]), not as this command's error: the fold is the
    /// caller's code, so its panic does not poison the backend. A panic
    /// while mapping is this thread's own and poisons, as any other. A failed
    /// map is this command's error, as for a read.
    ///
    /// A fold not handed back (any path but success) is dropped here under
    /// `catch_unwind` as well: its `Drop` is the caller's code too, so a panic
    /// there is sent back as the lend's panic instead of poisoning.
    fn lend(&mut self, args: Vec<LendArg>, mut fold: FoldBox) -> Res<Reply> {
        let mut slot = fold.take();
        let out = self.lend_windows(args, &mut slot);
        if let Some(fold) = slot.take() {
            if let Err(payload) = catch_unwind(AssertUnwindSafe(move || drop(fold))) {
                return Ok(Reply::Lent(LendOutcome::Panicked(payload)));
            }
        }
        out
    }

    /// [`Self::lend`]'s work. The fold stays in `slot` until it is handed back
    /// in [`LendOutcome::Done`], so every other path leaves it for `lend` to
    /// drop.
    fn lend_windows(
        &mut self,
        args: Vec<LendArg>,
        slot: &mut Option<Box<dyn ojas_core::HostFold>>,
    ) -> Res<Reply> {
        let mut windows = Vec::new();
        windows
            .try_reserve_exact(args.len())
            .map_err(|_| metal_err("lend: refused allocation for the window list"))?;
        for a in &args {
            let size = a.dtype.size();
            let buf = self
                .bufs
                .get(&a.id)
                .cloned()
                .ok_or_else(|| metal_err(format!("unknown device buffer {}", a.id)))?;
            let end =
                a.n.checked_mul(size)
                    .and_then(|b| b.checked_add(a.off))
                    .ok_or_else(|| metal_err("device window overflows"))?;
            if !a.off.is_multiple_of(size) || end > buf.nbytes() {
                return Err(metal_err(format!(
                    "lend window [{}, {end}) does not fit device buffer {} of {} bytes",
                    a.off,
                    a.id,
                    buf.nbytes()
                )));
            }
            windows.push((buf, a.off / size..a.off / size + a.n, a.dtype));
        }
        self.settle(Scan::All, Wait::Lend)?;
        self.report()?;
        let fold = slot
            .as_mut()
            .ok_or_else(|| metal_err("lend: the fold is missing"))?;
        for (index, (buf, range, dtype)) in windows.into_iter().enumerate() {
            use ojas_core::{DType as D, HostSlice as S};
            let folded = match dtype {
                D::F32 => {
                    let map = buf.try_contents_f32().map_err(metal_err)?;
                    let window = S::F32(&map[range]);
                    catch_unwind(AssertUnwindSafe(|| fold.fold(index, window)))
                }
                D::U32 => {
                    let map = buf.try_contents_u32().map_err(metal_err)?;
                    let window = S::U32(&map[range]);
                    catch_unwind(AssertUnwindSafe(|| fold.fold(index, window)))
                }
                D::Bf16 | D::F16 => {
                    let map = buf.try_contents_u16().map_err(metal_err)?;
                    let bits = &map[range];
                    let window = match dtype {
                        D::Bf16 => S::Bf16(bits),
                        _ => S::F16(bits),
                    };
                    catch_unwind(AssertUnwindSafe(|| fold.fold(index, window)))
                }
                other => Ok(Err(OjasError::Unsupported {
                    op: "lend_host",
                    detail: format!("Metal lend_host does not support dtype {other:?}"),
                })),
            };
            match folded {
                Ok(Ok(())) => {}
                Ok(Err(e)) => return Ok(Reply::Lent(LendOutcome::Failed(e))),
                Err(payload) => return Ok(Reply::Lent(LendOutcome::Panicked(payload))),
            }
        }
        let fold = slot
            .take()
            .ok_or_else(|| metal_err("lend: the fold is missing"))?;
        Ok(Reply::Lent(LendOutcome::Done(FoldBox::new(fold))))
    }

    /// A bit copy. A NaN or infinity in the input is refused, as the CPU
    /// reference refuses one; the output holds only copied bits of the input,
    /// so it needs no check of its own. The row-copy and transpose kernels
    /// test each word they read for the finite check; the generic kernel has
    /// a scan dispatch before it, as it always had.
    fn permute(
        &mut self,
        x: Arg,
        rank: u32,
        oshape: &[u32],
        istride: &[u32],
        generic: bool,
        bf16: bool,
    ) -> Res<Reply> {
        const OP: &str = "permute";
        if bf16 {
            let xv = self.half_view(x)?;
            let y = self.fresh_bf16(xv.n)?;
            let st = self.status(OP)?;
            let (n, xf) = (u32_of(y.n)?, u32_of(xv.first)?);
            let words = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|w| w.to_ne_bytes()).collect() };
            let (shape_bytes, stride_bytes) = (words(oshape), words(istride));
            self.k1("ojas_permute_bf16", y.n, |b| {
                bind_half(b, &xv, 0);
                set_u32(b, xf, 1);
                bind(b, &y, 2);
                set_u32(b, n, 3);
                set_u32(b, rank, 4);
                b.bind_bytes(&shape_bytes, 5);
                b.bind_bytes(&stride_bytes, 6);
                bind_st(b, &st, 7);
            })?;
            return Ok(self.keep_bf16(vec![y]));
        }
        let xv = self.view(x)?;
        let y = self.fresh(xv.n)?;
        let st = self.status(OP)?;
        let plan = if generic {
            Plan::Generic
        } else {
            permute::plan(rank as usize, oshape, istride, xv.off, y.off)
        };
        let word = if plan == Plan::Generic {
            self.check(&st, &xv, ST_IN)?;
            PERMUTE_NO_CHECK
        } else {
            ST_IN
        };
        self.permute_planned(&xv, &y, rank, oshape, istride, plan, (&st, word))?;
        Ok(self.keep(vec![y]))
    }

    /// A permute into `y` for a caller that has scanned `xv` itself: the
    /// kernel [`permute::plan`] picks, flagging nothing.
    fn permute_into(
        &self,
        xv: &V,
        y: &V,
        rank: u32,
        oshape: &[u32],
        istride: &[u32],
        st: &St,
    ) -> Res<()> {
        let plan = permute::plan(rank as usize, oshape, istride, xv.off, y.off);
        self.permute_planned(xv, y, rank, oshape, istride, plan, (st, PERMUTE_NO_CHECK))
    }

    /// One dispatch of `plan`'s kernel: output axis `a` has extent
    /// `oshape[a]` and reads `xv` at `istride[a]`. `y` may be smaller than
    /// `xv` (a slice of it). `check` is a status slot and the word the
    /// row-copy and transpose kernels flag in it when a word they read is a
    /// NaN or infinity, or [`PERMUTE_NO_CHECK`]; `ojas_permute` never checks.
    #[allow(clippy::too_many_arguments)]
    fn permute_planned(
        &self,
        xv: &V,
        y: &V,
        rank: u32,
        oshape: &[u32],
        istride: &[u32],
        plan: Plan,
        (st, word): (&St, u32),
    ) -> Res<()> {
        let n = u32_of(y.n)?;
        // The kernels cover whole rows and tiles and have no tail: refuse a
        // plan that does not tile the output exactly, rather than leave
        // elements unwritten.
        permute::check_covers(&plan, y.n).map_err(|why| metal_err(format!("permute: {why}")))?;
        let words = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|w| w.to_ne_bytes()).collect() };
        match plan {
            Plan::Generic => {
                let (shape_bytes, stride_bytes) = (words(oshape), words(istride));
                self.k1("ojas_permute", y.n, |b| {
                    bind(b, xv, 0);
                    bind(b, y, 1);
                    set_u32(b, n, 2);
                    set_u32(b, rank, 3);
                    b.bind_bytes(&shape_bytes, 4);
                    b.bind_bytes(&stride_bytes, 5);
                })
            }
            Plan::Runs { run, outer } => {
                let stride4: Vec<u32> = outer.stride.iter().map(|s| s / permute::VECTOR).collect();
                let (shape_bytes, stride_bytes) = (words(&outer.extent), words(&stride4));
                let total4 = n / permute::VECTOR;
                let threads = (total4 / permute::WORDS_PER_THREAD) as usize;
                self.k1("ojas_permute_runs", threads, |b| {
                    bind(b, xv, 0);
                    bind(b, y, 1);
                    set_u32(b, total4, 2);
                    set_u32(b, run / permute::VECTOR, 3);
                    set_u32(b, outer.len as u32, 4);
                    b.bind_bytes(&shape_bytes, 5);
                    b.bind_bytes(&stride_bytes, 6);
                    bind_st(b, st, 7);
                    set_u32(b, word, 8);
                })
            }
            Plan::Transpose {
                rows,
                cols,
                col_stride,
                outer,
            } => {
                let (row_tiles, col_tiles) =
                    (rows.div_ceil(permute::TILE), cols.div_ceil(permute::TILE));
                let groups = permute::transpose_groups(rows, cols, outer.count());
                let groups = u32::try_from(groups)
                    .map_err(|_| metal_err("permute: transpose grid overflows"))?;
                let (shape_bytes, stride_bytes) = (words(&outer.extent), words(&outer.stride));
                self.ktg(
                    "ojas_permute_tile",
                    groups as usize,
                    1,
                    PERMUTE_TILE_THREADS,
                    |b| {
                        bind(b, xv, 0);
                        bind(b, y, 1);
                        set_u32(b, rows, 2);
                        set_u32(b, cols, 3);
                        set_u32(b, col_stride, 4);
                        set_u32(b, col_tiles, 5);
                        set_u32(b, outer.len as u32, 6);
                        b.bind_bytes(&shape_bytes, 7);
                        b.bind_bytes(&stride_bytes, 8);
                        bind_st(b, st, 9);
                        set_u32(b, word, 10);
                        set_u32(b, row_tiles, 11);
                    },
                )
            }
        }
    }

    /// The gather; a `half` (bf16) table is scanned on its bits and each
    /// picked value widened in the gather (`ojas_embed_fwd_bf16`).
    fn embed(&mut self, table: Arg, half: bool, ids: Arg, vocab: u32, dim: u32) -> Res<Reply> {
        const OP: &str = "embedding_forward";
        let ids = self.view(ids)?;
        let n = u32_of(ids.n)?;
        let out = self.fresh(ids.n * dim as usize)?;
        let st = self.status(OP)?;
        if half {
            let t = self.half_view(table)?;
            let first = u32_of(t.first)?;
            self.check_half_operand(&st, table, &t, ST_IN)?;
            self.k2("ojas_embed_fwd_bf16", dim as usize, ids.n, |b| {
                set_gpu_buf_offset(b, &t.buf, t.base, 0);
                bind(b, &ids, 1);
                bind(b, &out, 2);
                set_u32(b, n, 3);
                set_u32(b, dim, 4);
                set_u32(b, vocab, 5);
                set_u32(b, first, 6);
            })?;
            self.check(&st, &out, ST_OUT)?;
            return Ok(self.keep(vec![out]));
        }
        let t = self.view(table)?;
        self.check_operand(&st, table, &t, ST_IN)?;
        self.k2("ojas_embed_fwd", dim as usize, ids.n, |b| {
            bind(b, &t, 0);
            bind(b, &ids, 1);
            bind(b, &out, 2);
            set_u32(b, n, 3);
            set_u32(b, dim, 4);
            set_u32(b, vocab, 5);
        })?;
        self.check(&st, &out, ST_OUT)?;
        Ok(self.keep(vec![out]))
    }

    /// Each row's argmax column through `ojas_argmax_rows`, one threadgroup
    /// per row. The kernel flags a non-finite input in word 0 itself, so no
    /// separate finite pass runs.
    fn argmax(&mut self, x: Arg, rows: u32, cols: u32) -> Res<Reply> {
        const OP: &str = "argmax_rows";
        let xv = self.view(x)?;
        let out = self.fresh(rows as usize)?;
        let st = self.status(OP)?;
        self.ktg("ojas_argmax_rows", rows as usize, 1, 256, |b| {
            bind(b, &xv, 0);
            bind(b, &out, 1);
            bind_st(b, &st, 2);
            set_u32(b, rows, 3);
            set_u32(b, cols, 4);
        })?;
        Ok(self.keep(vec![out]))
    }

    /// Each row's `k` leaders through `ojas_topk_rows`, one threadgroup per
    /// row and `k` rounds. The kernel flags a NaN or `+inf` input in word 0
    /// itself (`-inf` is a value), so no separate finite pass runs.
    fn topk(&mut self, x: Arg, rows: u32, cols: u32, k: u32) -> Res<Reply> {
        const OP: &str = "topk_rows";
        let xv = self.view(x)?;
        let n = (rows as usize)
            .checked_mul(k as usize)
            .ok_or_else(|| metal_err(format!("{OP}: [{rows}, {k}] overflows")))?;
        let values = self.fresh(n)?;
        let ids = self.fresh(n)?;
        let st = self.status(OP)?;
        self.ktg("ojas_topk_rows", rows as usize, 1, 256, |b| {
            bind(b, &xv, 0);
            bind(b, &values, 1);
            bind(b, &ids, 2);
            bind_st(b, &st, 3);
            set_u32(b, rows, 4);
            set_u32(b, cols, 5);
            set_u32(b, k, 6);
        })?;
        Ok(self.keep(vec![values, ids]))
    }

    /// Deterministic scatter-add: count rows per id, prefix-sum the counts,
    /// place each token in ascending order within its id, then gather. Each
    /// table row is a left-to-right f32 sum from 0, as on the CPU.
    /// Every vocabulary row's gradient in one gather, from the host's
    /// grouping of the token ids (`rows`, in fresh buffers written without a
    /// wait): row `v` sums its tokens' gradient rows in ascending token
    /// order, as the CPU reference adds them; a row with no token is 0.
    /// The table is only scanned (a `half` one on its bits).
    fn embed_bwd(
        &mut self,
        table: Arg,
        half: bool,
        grad: Arg,
        rows: &EmbedRows,
        dim: u32,
    ) -> Res<Reply> {
        const OP: &str = "embedding_backward";
        let g = self.view(grad)?;
        let v = rows.counts.len();
        let vocab = u32_of(v)?;
        let counts = self.fresh_from(&rows.counts)?;
        let starts = self.fresh_from(&rows.starts)?;
        let pos = self.fresh_from(&rows.pos)?;
        let out = self.fresh(v * dim as usize)?;
        let st = self.status(OP)?;
        if half {
            self.check_half(&st, &self.half_view(table)?, ST_IN)?;
        } else {
            self.check(&st, &self.view(table)?, ST_IN)?;
        }
        self.check(&st, &g, ST_IN)?;
        let vocab_flag = vocab | if self.bf16_accum() { 0x8000_0000 } else { 0 };
        self.k2("ojas_embed_gather", dim as usize, v, |b| {
            bind(b, &g, 0);
            bind(b, &starts, 1);
            bind(b, &counts, 2);
            bind(b, &pos, 3);
            bind(b, &out, 4);
            set_u32(b, vocab_flag, 5);
            set_u32(b, dim, 6);
        })?;
        self.check(&st, &out, ST_OUT)?;
        Ok(self.keep(vec![out]))
    }

    pub(super) fn bf16_accum(&self) -> bool {
        self.book.borrow().bf16_accum
    }

    /// tessl's operands for `lane` on this device: [`Lane::Bf16`] needs
    /// TensorOps, and a device without them takes the exact products. The
    /// backend already picks linear lanes by the same test (`Link::lane`);
    /// this one also covers Muon's bf16 Newton-Schulz.
    fn gemm_lane(&self, lane: Lane) -> GemmOperands {
        match lane {
            Lane::Bf16 if self.rt.has_tensorops() => GemmOperands::Bf16,
            // FixedOrder is dispatched by `fixed_order` before this match.
            // A caller that still asks maps to the f32 operand lane only so
            // the match stays total; `gemm_nn` / `gemm_nt` / `gemm_tn` do
            // not reach here for it.
            Lane::Bf16 | Lane::ExactF32 | Lane::Bf16Accum | Lane::FixedOrder => {
                GemmOperands::ExactF32
            }
        }
    }

    /// One fixed-order GEMM. `note` is the kernel the closure encodes.
    fn fixed_order(&self, note: &str, encode: impl FnOnce() -> Res<()>) -> Res<()> {
        encode()?;
        self.waits.note_kernel(note);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_bf16_accum(
        &self,
        a: &V,
        b: &V,
        bias: Option<&V>,
        c: &V,
        m: usize,
        n: usize,
        k: usize,
        mode: u32,
    ) -> Res<()> {
        // The refusals of the other two lanes, before anything is encoded.
        // tessl's `validate_gemm` is private, so its rules are restated here
        // and held to it by the lane-parity test: no empty dimension (so no
        // early `Ok` and no k = 0 launch), and each operand's view inside its
        // buffer (`tt` checks bounds without the copy `mat` would make: this
        // kernel takes any element offset).
        if m == 0 || n == 0 || k == 0 {
            return Err(metal_err(format!(
                "ojas_gemm_bf16_accum: GEMM requires nonempty rank-2 tensors (m {m}, n {n}, k {k})"
            )));
        }
        let (a_shape, b_shape) = match mode {
            0 => ([m, k], [k, n]),
            1 => ([k, m], [k, n]),
            _ => ([m, k], [n, k]),
        };
        self.tt(a, &a_shape)?;
        self.tt(b, &b_shape)?;
        self.tt(c, &[m, n])?;
        if let Some(bias) = bias {
            self.tt(bias, &[n])?;
        }
        let (m_u, n_u, k_u) = (u32_of(m)?, u32_of(n)?, u32_of(k)?);
        let mode_flags = mode | if bias.is_some() { 4 } else { 0 };
        let bias_buf = bias.unwrap_or(c);
        self.ktg(
            "ojas_gemm_bf16_accum",
            n.div_ceil(BF16_GEMM_TILE),
            m.div_ceil(BF16_GEMM_TILE),
            BF16_GEMM_TILE * BF16_GEMM_TILE,
            |bd| {
                bind(bd, a, 0);
                bind(bd, b, 1);
                bind(bd, bias_buf, 2);
                bind(bd, c, 3);
                set_u32(bd, m_u, 4);
                set_u32(bd, n_u, 5);
                set_u32(bd, k_u, 6);
                set_u32(bd, mode_flags, 7);
            },
        )
    }

    /// `C [m, n] = A [m, k] @ B [n, k]^T`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_nt(
        &self,
        lane: Lane,
        a: &V,
        b: &V,
        c: &V,
        m: usize,
        k: usize,
        n: usize,
    ) -> Res<()> {
        if lane == Lane::FixedOrder {
            // No empty-shape early return: tessl's fixed-order entry runs the
            // same `validate_gemm` as the exact-f32 lane, so both lanes refuse
            // the same calls (an empty dimension, a buffer smaller than its
            // shape).
            return self.fixed_order("matmul_fixed_order_nt_f32", || {
                tessl::gemm::gemm_fixed_order_nt(
                    &self.mat(a, m, k)?,
                    &self.mat(b, n, k)?,
                    &self.tt(c, &[m, n])?,
                )
                .map_err(metal_err)
            });
        }
        if lane == Lane::Bf16Accum || self.bf16_accum() {
            return self.gemm_bf16_accum(a, b, None, c, m, n, k, 2);
        }
        self.gemm_lane(lane)
            .nt(
                &self.mat(a, m, k)?,
                &self.mat(b, n, k)?,
                &self.tt(c, &[m, n])?,
            )
            .map_err(metal_err)
    }

    /// `C [m, n] = A [m, k] @ B [k, n]`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_nn(
        &self,
        lane: Lane,
        a: &V,
        b: &V,
        c: &V,
        m: usize,
        k: usize,
        n: usize,
    ) -> Res<()> {
        if lane == Lane::FixedOrder {
            // No empty-shape early return: tessl's fixed-order entry runs the
            // same `validate_gemm` as the exact-f32 lane, so both lanes refuse
            // the same calls (an empty dimension, a buffer smaller than its
            // shape).
            return self.fixed_order("matmul_fixed_order_nn_f32", || {
                tessl::gemm::gemm_fixed_order_nn(
                    &self.mat(a, m, k)?,
                    &self.mat(b, k, n)?,
                    &self.tt(c, &[m, n])?,
                )
                .map_err(metal_err)
            });
        }
        if lane == Lane::Bf16Accum || self.bf16_accum() {
            return self.gemm_bf16_accum(a, b, None, c, m, n, k, 0);
        }
        self.gemm_lane(lane)
            .nn(
                &self.mat(a, m, k)?,
                &self.mat(b, k, n)?,
                &self.tt(c, &[m, n])?,
            )
            .map_err(metal_err)
    }

    /// `C [m, n] = A [k, m]^T @ B [k, n]`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_tn(
        &self,
        lane: Lane,
        a: &V,
        b: &V,
        c: &V,
        m: usize,
        k: usize,
        n: usize,
    ) -> Res<()> {
        if lane == Lane::FixedOrder {
            // No empty-shape early return: tessl's fixed-order entry runs the
            // same `validate_gemm` as the exact-f32 lane, so both lanes refuse
            // the same calls (an empty dimension, a buffer smaller than its
            // shape).
            return self.fixed_order("matmul_fixed_order_tn_f32", || {
                tessl::gemm::gemm_fixed_order_tn(
                    &self.mat(a, k, m)?,
                    &self.mat(b, k, n)?,
                    &self.tt(c, &[m, n])?,
                )
                .map_err(metal_err)
            });
        }
        if lane == Lane::Bf16Accum || self.bf16_accum() {
            return self.gemm_bf16_accum(a, b, None, c, m, n, k, 1);
        }
        self.gemm_lane(lane)
            .tn(
                &self.mat(a, k, m)?,
                &self.mat(b, k, n)?,
                &self.tt(c, &[m, n])?,
            )
            .map_err(metal_err)
    }

    fn linear(
        &mut self,
        x: Arg,
        w: Arg,
        rows: usize,
        kin: usize,
        nout: usize,
        lane: Lane,
    ) -> Res<Reply> {
        const OP: &str = "linear_forward";
        let xv = self.view(x)?;
        let wv = self.view(w)?;
        let y = self.fresh(rows * nout)?;
        let st = self.status(OP)?;
        self.check(&st, &xv, ST_IN)?;
        self.check_operand(&st, w, &wv, ST_IN)?;
        self.gemm_nt(lane, &xv, &wv, &y, rows, kin, nout)?;
        self.check(&st, &y, ST_OUT)?;
        Ok(self.keep(vec![y]))
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_bias(
        &mut self,
        x: Arg,
        w: Arg,
        bias: Arg,
        rows: usize,
        kin: usize,
        nout: usize,
        lane: Lane,
    ) -> Res<Reply> {
        const OP: &str = "linear_bias_forward";
        let xv = self.view(x)?;
        let wv = self.view(w)?;
        let bv = self.view(bias)?;
        let y = self.fresh(rows * nout)?;
        let st = self.status(OP)?;
        self.check(&st, &xv, ST_IN)?;
        self.check_operand(&st, w, &wv, ST_IN)?;
        self.check_operand(&st, bias, &bv, ST_IN)?;
        if lane != Lane::FixedOrder && (lane == Lane::Bf16Accum || self.bf16_accum()) {
            self.gemm_bf16_accum(&xv, &wv, Some(&bv), &y, rows, nout, kin, 2)?;
        } else if lane == Lane::Bf16 && self.rt.has_tensorops() {
            let a = self.mat(&xv, rows, kin)?;
            let b = self.mat(&wv, nout, kin)?;
            let c = self.tt(&y, &[rows, nout])?;
            let bias_t = self.aligned_vec(&bv, nout)?;
            tessl::gemm::gemm_nt_bf16_bias(&a, &b, &c, &bias_t, false).map_err(metal_err)?;
        } else {
            // f32: the exact-f32 GEMM, then the bias added in place by a pass
            // that checks each sum (`ojas_bias_rows`), so no output scan and
            // no second buffer. Bit for bit `linear_forward` followed by
            // `broadcast_add_forward`.
            self.gemm_nt(lane, &xv, &wv, &y, rows, kin, nout)?;
            let (r, c) = (u32_of(rows)?, u32_of(nout)?);
            self.k2("ojas_bias_rows", nout, rows, |b| {
                bind(b, &y, 0);
                bind(b, &bv, 1);
                set_u32(b, r, 2);
                set_u32(b, c, 3);
                bind_st(b, &st, 4);
            })?;
            return Ok(self.keep(vec![y]));
        }
        self.check(&st, &y, ST_OUT)?;
        Ok(self.keep(vec![y]))
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_bwd(
        &mut self,
        x: Arg,
        w: Arg,
        gy: Arg,
        rows: usize,
        kin: usize,
        nout: usize,
        [gx_lane, gw_lane]: [Lane; 2],
    ) -> Res<Reply> {
        const OP: &str = "linear_backward";
        let xv = self.view(x)?;
        let wv = self.view(w)?;
        let gv = self.view(gy)?;
        let gx = self.fresh(rows * kin)?;
        let gw = self.fresh(nout * kin)?;
        let st = self.status(OP)?;
        self.check(&st, &xv, ST_IN)?;
        self.check_operand(&st, w, &wv, ST_IN)?;
        self.check(&st, &gv, ST_IN)?;
        // FixedOrder is checked inside gemm_nn / gemm_tn, ahead of the
        // bf16-accumulation flag, so an Exact handle does not take TensorOps.
        if gx_lane == Lane::FixedOrder
            || gw_lane == Lane::FixedOrder
            || gx_lane == Lane::Bf16Accum
            || gw_lane == Lane::Bf16Accum
            || self.bf16_accum()
        {
            self.gemm_nn(gx_lane, &gv, &wv, &gx, rows, nout, kin)?;
            self.gemm_tn(gw_lane, &gv, &xv, &gw, nout, rows, kin)?;
        } else {
            let x_t = self.mat(&xv, rows, kin)?;
            let w_t = self.mat(&wv, nout, kin)?;
            let g_t = self.mat(&gv, rows, nout)?;
            self.gemm_lane(gx_lane)
                .nn(&g_t, &w_t, &self.tt(&gx, &[rows, kin])?)
                .map_err(metal_err)?;
            self.gemm_lane(gw_lane)
                .tn(&g_t, &x_t, &self.tt(&gw, &[nout, kin])?)
                .map_err(metal_err)?;
        }
        self.check(&st, &gx, ST_OUT)?;
        self.check(&st, &gw, ST_OUT)?;
        Ok(self.keep(vec![gx, gw]))
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_bwd_input(
        &mut self,
        x: Arg,
        w: Arg,
        gy: Arg,
        rows: usize,
        kin: usize,
        nout: usize,
        lane: Lane,
    ) -> Res<Reply> {
        const OP: &str = "linear_backward_input";
        let xv = self.view(x)?;
        let wv = self.view(w)?;
        let gv = self.view(gy)?;
        let gx = self.fresh(rows * kin)?;
        let st = self.status(OP)?;
        // `x` is not an operand of the product; it is checked as the full
        // path checks it, so a poisoned activation is refused here too. The
        // weight is the one operand a frozen mark answers for.
        self.check(&st, &xv, ST_IN)?;
        self.check_operand(&st, w, &wv, ST_IN)?;
        self.check(&st, &gv, ST_IN)?;
        self.gemm_nn(lane, &gv, &wv, &gx, rows, nout, kin)?;
        self.check(&st, &gx, ST_OUT)?;
        Ok(self.keep(vec![gx]))
    }

    /// RMSNorm forward of one side into `st`.
    fn rms_encode(&self, st: &St, side: &RmsSide, eps: f32) -> Res<V> {
        let (rows, dim) = (side.rows, side.dim);
        if side.bf16 {
            let xv = self.half_view(side.x)?;
            let wv = self.half_view(side.w)?;
            let y = self.fresh_bf16(xv.n)?;
            if rows == 0 || dim == 0 {
                self.check_half(st, &xv, ST_IN)?;
                self.check_half(st, &wv, ST_IN)?;
            }
            let (xf, wf) = (u32_of(xv.first)?, u32_of(wv.first)?);
            self.ktg("ojas_rms_fwd_bf16", rms_groups(rows), 1, RMS_THREADS, |b| {
                bind_half(b, &xv, 0);
                set_u32(b, xf, 1);
                bind_half(b, &wv, 2);
                set_u32(b, wf, 3);
                bind(b, &y, 4);
                bind_st(b, st, 5);
                set_u32(b, rows, 6);
                set_u32(b, dim, 7);
                set_f32(b, eps, 8);
            })?;
            return Ok(y);
        }
        let xv = self.view(side.x)?;
        let wv = self.view(side.w)?;
        let y = self.fresh(xv.n)?;
        if rows == 0 || dim == 0 {
            self.check(st, &xv, ST_IN)?;
            self.check(st, &wv, ST_IN)?;
        }
        let bf16 = u32::from(self.bf16_accum());
        self.ktg("ojas_rms_fwd", rms_groups(rows), 1, RMS_THREADS, |b| {
            bind(b, &xv, 0);
            bind(b, &wv, 1);
            bind(b, &y, 2);
            bind_st(b, st, 3);
            set_u32(b, rows, 4);
            set_u32(b, dim, 5);
            set_f32(b, eps, 6);
            set_u32(b, bf16, 7);
        })?;
        Ok(y)
    }

    /// RMSNorm backward of one side into `st`. Returns
    /// (gx, gw).
    fn rms_bwd_encode(&self, st: &St, side: &RmsSide, eps: f32) -> Res<(V, V)> {
        let (rows, dim) = (side.rows, side.dim);
        let gy_arg = side
            .gy
            .ok_or_else(|| metal_err("rms_norm_backward without a gradient"))?;
        if side.bf16 {
            let xv = self.half_view(side.x)?;
            let wv = self.half_view(side.w)?;
            let gv = self.half_view(gy_arg)?;
            let gx = self.fresh_bf16(xv.n)?;
            let gw = self.fresh_bf16(dim as usize)?;
            let rstd = self.fresh(rows as usize)?;
            let chunks = rms_w_chunks(rows);
            let part = self.fresh(chunks as usize * dim as usize)?;
            if rows == 0 || dim == 0 {
                for v in [&xv, &wv, &gv] {
                    self.check_half(st, v, ST_IN)?;
                }
            }
            let (xf, wf, gf) = (u32_of(xv.first)?, u32_of(wv.first)?, u32_of(gv.first)?);
            self.ktg(
                "ojas_rms_bwd_rows_bf16",
                rms_groups(rows),
                1,
                RMS_THREADS,
                |b| {
                    bind_half(b, &xv, 0);
                    set_u32(b, xf, 1);
                    bind_half(b, &wv, 2);
                    set_u32(b, wf, 3);
                    bind_half(b, &gv, 4);
                    set_u32(b, gf, 5);
                    bind(b, &rstd, 6);
                    bind(b, &gx, 7);
                    bind_st(b, st, 8);
                    set_u32(b, rows, 9);
                    set_u32(b, dim, 10);
                    set_f32(b, eps, 11);
                },
            )?;
            self.k2(
                "ojas_rms_bwd_w_part_bf16",
                dim as usize,
                chunks as usize,
                |b| {
                    bind_half(b, &xv, 0);
                    set_u32(b, xf, 1);
                    bind_half(b, &gv, 2);
                    set_u32(b, gf, 3);
                    bind(b, &rstd, 4);
                    bind(b, &part, 5);
                    set_u32(b, rows, 6);
                    set_u32(b, dim, 7);
                },
            )?;
            self.k1("ojas_rms_bwd_w_sum_bf16", dim as usize, |b| {
                bind(b, &part, 0);
                bind(b, &gw, 1);
                set_u32(b, chunks, 2);
                set_u32(b, dim, 3);
                bind_st(b, st, 4);
            })?;
            return Ok((gx, gw));
        }
        let xv = self.view(side.x)?;
        let wv = self.view(side.w)?;
        let gv = self.view(gy_arg)?;
        let gx = self.fresh(xv.n)?;
        let gw = self.fresh(dim as usize)?;
        let rstd = self.fresh(rows as usize)?;
        let chunks = rms_w_chunks(rows);
        let part = self.fresh(chunks as usize * dim as usize)?;
        if rows == 0 || dim == 0 {
            for v in [&xv, &wv, &gv] {
                self.check(st, v, ST_IN)?;
            }
        }
        let bf16 = u32::from(self.bf16_accum());
        self.ktg("ojas_rms_bwd_rows", rms_groups(rows), 1, RMS_THREADS, |b| {
            bind(b, &xv, 0);
            bind(b, &wv, 1);
            bind(b, &gv, 2);
            bind(b, &rstd, 3);
            bind(b, &gx, 4);
            bind_st(b, st, 5);
            set_u32(b, rows, 6);
            set_u32(b, dim, 7);
            set_f32(b, eps, 8);
            set_u32(b, bf16, 9);
        })?;
        self.k2("ojas_rms_bwd_w_part", dim as usize, chunks as usize, |b| {
            bind(b, &xv, 0);
            bind(b, &gv, 1);
            bind(b, &rstd, 2);
            bind(b, &part, 3);
            set_u32(b, rows, 4);
            set_u32(b, dim, 5);
            set_u32(b, bf16, 6);
        })?;
        self.k1("ojas_rms_bwd_w_sum", dim as usize, |b| {
            bind(b, &part, 0);
            bind(b, &gw, 1);
            set_u32(b, chunks, 2);
            set_u32(b, dim, 3);
            bind_st(b, st, 4);
            set_u32(b, bf16, 5);
        })?;
        Ok((gx, gw))
    }

    /// RMSNorm forward (`gy` unset) or backward of each side, each with its
    /// own status slot, q's recorded first. Once a side is encoded its slot
    /// is sealed: if k's work then fails to encode, q's fault still reaches
    /// the next sync point, as when q runs as an op of its own before k.
    fn rms_sides(&mut self, sides: &[RmsSide], eps: f32) -> Res<Reply> {
        let backward = sides.first().is_some_and(|s| s.gy.is_some());
        let bf16 = sides.first().is_some_and(|s| s.bf16);
        let op = if backward {
            "rms_norm_backward"
        } else {
            "rms_norm_forward"
        };
        let mut outs: Vec<V> = Vec::with_capacity(2 * sides.len());
        for side in sides {
            let st = self.status(op)?;
            if backward {
                let (gx, gw) = self.rms_bwd_encode(&st, side, eps)?;
                outs.push(gx);
                outs.push(gw);
            } else {
                outs.push(self.rms_encode(&st, side, eps)?);
            }
            self.seal();
        }
        Ok(if bf16 {
            self.keep_bf16(outs)
        } else {
            self.keep(outs)
        })
    }

    fn rope(
        &mut self,
        op: &'static str,
        [x, cos, sin]: [Arg; 3],
        [rows, dim, rotary]: [u32; 3],
        mode: RopeMode,
        backward: bool,
        bf16: bool,
    ) -> Res<Reply> {
        if rotary > dim || !rotary.is_multiple_of(2) {
            return Err(metal_err(format!("{op}: rotary {rotary} of dim {dim}")));
        }
        let (mode_u, time, heads) = match mode {
            RopeMode::Same => (0u32, 1u32, 1u32),
            RopeMode::TimeDim { time, heads } => (1, time, heads),
            RopeMode::Interleaved { time, heads } => (2, time, heads),
            RopeMode::BatchTimeDim { time, heads } => (3, time, heads),
        };
        let covers_all = rows > 0
            && dim > 0
            && heads > 0
            && time > 0
            && (mode_u == 0 || (rows / heads) >= time)
            && (mode_u == 1 || mode_u == 3 || rotary == dim);
        let units = (rotary / 2 + (dim - rotary)) as usize;
        if bf16 {
            let xv = self.half_view(x)?;
            let cv = self.half_view(cos)?;
            let sv = self.half_view(sin)?;
            let y = self.fresh_bf16(xv.n)?;
            let st = self.status(op)?;
            if !covers_all {
                for v in [&xv, &cv, &sv] {
                    self.check_half(&st, v, ST_IN)?;
                }
            }
            let (xf, cf, sf) = (u32_of(xv.first)?, u32_of(cv.first)?, u32_of(sv.first)?);
            self.k2("ojas_rope_bf16", units, rows as usize, |b| {
                bind_half(b, &xv, 0);
                set_u32(b, xf, 1);
                bind_half(b, &cv, 2);
                set_u32(b, cf, 3);
                bind_half(b, &sv, 4);
                set_u32(b, sf, 5);
                bind(b, &y, 6);
                set_u32(b, rows, 7);
                set_u32(b, dim, 8);
                set_u32(b, mode_u, 9);
                set_u32(b, time, 10);
                set_u32(b, heads, 11);
                set_u32(b, u32::from(backward), 12);
                set_u32(b, rotary, 13);
                bind_st(b, &st, 14);
            })?;
            return Ok(self.keep_bf16(vec![y]));
        }
        let xv = self.view(x)?;
        let cv = self.view(cos)?;
        let sv = self.view(sin)?;
        let y = self.fresh(xv.n)?;
        let st = self.status(op)?;
        if !covers_all {
            for v in [&xv, &cv, &sv] {
                self.check(&st, v, ST_IN)?;
            }
        }
        // Units: one per rotated pair, then one per copied column.
        self.k2("ojas_rope", units, rows as usize, |b| {
            bind(b, &xv, 0);
            bind(b, &cv, 1);
            bind(b, &sv, 2);
            bind(b, &y, 3);
            set_u32(b, rows, 4);
            set_u32(b, dim, 5);
            set_u32(b, mode_u, 6);
            set_u32(b, time, 7);
            set_u32(b, heads, 8);
            set_u32(b, u32::from(backward), 9);
            set_u32(b, rotary, 10);
            bind_st(b, &st, 11);
        })?;
        Ok(self.keep(vec![y]))
    }

    /// The tiled forward's entry point for a call at head dim `d` and the
    /// threads of its threadgroup: the f32 matrix-unit kernel of its compiled
    /// width (`ATTN_THREADS`, or `ATTN_WIDE_THREADS` at 512), or
    /// `ojas_attn_fwd_bf16` (one entry for every width, always
    /// `ATTN_THREADS`) under bf16 accumulation, which is refused above
    /// [`ATTN_MAX_GENERAL_HEAD_DIM`]. Two entries, so the f32 kernel carries
    /// no runtime branch to the scalar bf16 loops.
    fn attn_fwd_kernel(&self, d: u32) -> Res<(String, usize)> {
        let width = Self::attn_width(d)?;
        // The bf16 entry runs every width, but nothing checks it above 256:
        // refuse rather than run it unverified.
        if self.bf16_accum() && d > ATTN_MAX_GENERAL_HEAD_DIM {
            return Err(OjasError::UnsupportedHeadDim {
                head_dim: d,
                limit: ATTN_MAX_GENERAL_HEAD_DIM,
            });
        }
        Ok(if self.bf16_accum() {
            ("ojas_attn_fwd_bf16".to_string(), ATTN_THREADS)
        } else if width == ATTN_WIDE_WIDTH {
            (format!("ojas_attn_fwd_d{width}"), ATTN_WIDE_THREADS)
        } else {
            (format!("ojas_attn_fwd_d{width}"), ATTN_THREADS)
        })
    }

    /// Compiled width of the tiled attention *forward* (`ojas_attn_fwd_d*`).
    /// Their threadgroup memory does not grow with the head dim, so they are
    /// built up to 512; `ojas_core::backend_contract::METAL_MAX_HEAD_DIM` may refuse less
    /// before a call gets here. The backward has no 512 entry:
    /// [`Self::attn_bwd_width`].
    fn attn_width(d: u32) -> Res<u32> {
        match d {
            1..=16 => Ok(16),
            17..=32 => Ok(32),
            33..=64 => Ok(64),
            65..=128 => Ok(128),
            129..=256 => Ok(256),
            257..=ATTN_MAX_HEAD_DIM => Ok(512),
            _ => Err(OjasError::UnsupportedHeadDim {
                head_dim: d,
                limit: ATTN_MAX_HEAD_DIM,
            }),
        }
    }

    /// Compiled width of the tiled attention backward (`ojas_attn_bwd_*_d*`,
    /// `ojas_attn_gen_bwd_*_d*`): supports the full forward width range up to
    /// [`ATTN_MAX_HEAD_DIM`] (512), using split dK/dV 8-simdgroup passes at 512.
    fn attn_bwd_width(d: u32) -> Res<u32> {
        Self::attn_width(d)
    }

    /// The views of one attention launch hold exactly the planes `g`
    /// names: `bh` query planes and `bh / rep` KV planes of `t * d` each.
    /// The kernels read KV plane `bh / rep`, so a short K or V would be read
    /// past its end.
    fn sdpa_views(op: &'static str, g: &SdpaGeom, q: &[&V], kv: &[&V], rows: &[&V]) -> Res<()> {
        if g.rep == 0 || !g.bh.is_multiple_of(g.rep) {
            return Err(metal_err(format!(
                "{op}: {} query planes do not group by {}",
                g.bh, g.rep
            )));
        }
        let plane = g.t as usize * g.d as usize;
        let q_n = g.bh as usize * plane;
        let kv_n = (g.bh / g.rep) as usize * plane;
        let rows_n = g.bh as usize * g.t as usize;
        let fits = q.iter().all(|v| v.n == q_n)
            && kv.iter().all(|v| v.n == kv_n)
            && rows.iter().all(|v| v.n == rows_n);
        if !fits {
            return Err(metal_err(format!(
                "{op}: buffers do not hold {} query and {} kv planes of [{}, {}]",
                g.bh,
                g.bh / g.rep,
                g.t,
                g.d
            )));
        }
        Ok(())
    }

    /// The tiled forward in `ojas_backend.metal`: the output and each query
    /// row's log-sum-exp. Grouped-query heads read their KV plane in place.
    fn sdpa(&mut self, q: Arg, k: Arg, v: Arg, g: SdpaGeom) -> Res<Reply> {
        const OP: &str = "causal_sdpa_forward";
        let (name, threads) = self.attn_fwd_kernel(g.d)?;
        let scale = sdpa_scale(g.d)?;
        attn_plane_fits(OP, g.t, g.d)?;
        let (qv, kv, vv) = (
            self.attn_in_view(q, g.bf16_native)?,
            self.attn_in_view(k, g.bf16_native)?,
            self.attn_in_view(v, g.bf16_native)?,
        );
        Self::sdpa_views(OP, &g, &[&qv], &[&kv, &vv], &[])?;
        let o = self.fresh(qv.n)?;
        let lse = self.fresh(g.bh as usize * g.t as usize)?;
        let st = self.status(OP)?;
        // No separate pass over Q, K, V, O or LSE: `ojas_attn_fwd_d*` checks
        // live scores, O and LSE in-kernel and sets ST_OUT when any is
        // non-finite.
        if qv.n > 0 {
            let groups = (g.t as usize).div_ceil(ATTN_ROWS);
            if self.bf16_accum() {
                self.ktg(&name, groups, g.bh as usize, threads, |b| {
                    bind(b, &qv, 0);
                    bind(b, &kv, 1);
                    bind(b, &vv, 2);
                    bind(b, &o, 3);
                    bind(b, &lse, 4);
                    bind_st(b, &st, 5);
                    set_u32(b, g.t, 6);
                    set_u32(b, g.d, 7);
                    set_u32(b, g.rep, 8);
                    set_u32(b, g.window, 9);
                    set_f32(b, scale, 10);
                    set_u32(b, g.t, 11);
                    set_u32(b, 0, 12);
                    bind(b, &qv, 13);
                    set_u32(b, 32, 14);
                    set_u32(b, 1, 15);
                    set_u32(b, 1, 16);
                    set_u32(b, 1, 17);
                    set_u32(b, 1, 18);
                })?;
            } else {
                let mask_mode = if g.window > 0 { 2u32 } else { 1u32 };
                let fc = [
                    (0, 0),
                    (1, mask_mode),
                    (2, u32::from(g.bf16_native)),
                    (3, 0),
                ];
                self.ktg_fc(&name, &fc, groups, g.bh as usize, threads, |b| {
                    bind(b, &qv, 0);
                    bind(b, &kv, 1);
                    bind(b, &vv, 2);
                    bind(b, &o, 3);
                    bind(b, &lse, 4);
                    bind_st(b, &st, 5);
                    set_u32(b, g.t, 6);
                    set_u32(b, g.d, 7);
                    set_u32(b, g.rep, 8);
                    set_u32(b, g.window, 9);
                    set_f32(b, scale, 10);
                    set_u32(b, g.t, 11);
                    set_u32(b, 1, 12);
                    bind(b, &qv, 13);
                    bind(b, &qv, 14);
                    set_u32(b, 1, 15);
                    set_u32(b, 1, 16);
                    set_u32(b, 1, 17);
                    set_u32(b, 1, 18);
                    set_u32(b, 0, 19);
                    set_u32(b, 1, 20);
                    set_u32(b, g.t, 21);
                    set_u32(b, g.bh, 22);
                    bind(b, &qv, 23);
                    set_u32(b, 1, 24);
                    set_u32(b, 1, 25);
                    set_u32(b, 1, 26);
                })?;
            }
        }
        Ok(self.keep(vec![o, lse]))
    }

    /// General attention forward: dispatches the unified TensorOps template
    /// (`ojas_attn_fwd_d*`, with optional generic split-K reduction via
    /// `ojas_attn_splitk_combine`) when `g.tensorops` is set and bf16
    /// accumulation is off; falls back to `ojas_attn_gen_fwd` strictly for
    /// non-TensorOps devices, oracle testing, or bf16 accumulation.
    #[allow(clippy::too_many_arguments)]
    fn attn_gen(
        &mut self,
        op: &'static str,
        [q, k, v]: [Arg; 3],
        bias: Option<Arg>,
        lens: Option<Arg>,
        mask: Option<Arg>,
        g: AttnGeom,
        extra: AttnExtra,
    ) -> Res<Reply> {
        // One simdgroup per query row, four to a threadgroup.
        const ROWS_PER_TG: usize = ATTN_THREADS / 32;
        let scale = extra.scale;
        if !scale.is_finite() {
            return Err(OjasError::NonFinite { op });
        }
        let banded = extra.radius != 0;
        if (banded && (g.causal || g.window != 0 || g.q_len != g.kv_len))
            || (extra.dead_rows && (!g.has_lens || g.q_len != g.kv_len))
        {
            return Err(metal_err(format!(
                "{op}: a radius needs a bidirectional Tq == Tk call and dead rows need key lengths with Tq == Tk, not radius {} causal {} window {} lens {} Tq {} Tk {}",
                extra.radius, g.causal, g.window, g.has_lens, g.q_len, g.kv_len
            )));
        }
        let use_tensorops = g.tensorops && !self.bf16_accum();
        let max_d = if use_tensorops {
            ATTN_MAX_HEAD_DIM
        } else {
            ATTN_MAX_GENERAL_HEAD_DIM
        };
        if g.d > max_d {
            return Err(OjasError::UnsupportedHeadDim {
                head_dim: g.d,
                limit: max_d,
            });
        }
        if g.rep == 0 || !g.bh.is_multiple_of(g.rep) {
            return Err(metal_err(format!(
                "{op}: head dim {} over {} planes of {} per KV plane",
                g.d, g.bh, g.rep
            )));
        }
        if !use_tensorops && g.bf16_native {
            return Err(metal_err(format!(
                "{op}: native bf16 attention requires the TensorOps forward kernel"
            )));
        }
        let (qv, kv, vv) = (
            self.attn_in_view(q, g.bf16_native)?,
            self.attn_in_view(k, g.bf16_native)?,
            self.attn_in_view(v, g.bf16_native)?,
        );
        let bv = bias.map(|a| self.view(a)).transpose()?;
        let lv = lens.map(|a| self.view(a)).transpose()?;
        let mv = mask.map(|a| self.byte_view(a)).transpose()?;
        let (q_len, kv_len, d) = (g.q_len as usize, g.kv_len as usize, g.d as usize);
        let planes = g.bh as usize;
        let q_n = planes * q_len * d;
        let kv_n = (planes / g.rep as usize) * kv_len * d;
        let bias_n = g
            .bias
            .map(|[b, h, t]| b as usize * h as usize * t as usize * kv_len);
        let mask_n = g
            .mask
            .map(|[b, h, t]| b as usize * h as usize * t as usize * kv_len);
        let batches = planes / g.heads as usize;
        let fits = qv.n == q_n
            && kv.n == kv_n
            && vv.n == kv_n
            && bv.as_ref().map(|b| b.n) == bias_n
            && lv.as_ref().map(|l| l.n) == g.has_lens.then_some(batches)
            && mv.as_ref().map(|m| m.n) == mask_n
            && planes.is_multiple_of(g.heads as usize);
        if !fits {
            return Err(metal_err(format!(
                "{op}: buffers do not hold {planes} query planes of [{q_len}, {d}], \
                 {} kv planes of [{kv_len}, {d}] and the bias and key lengths asked for",
                planes / g.rep as usize
            )));
        }
        let splitk = use_tensorops && g.splits > 0;
        if splitk {
            let covers = u64::from(g.splits) * u64::from(g.per_split) >= u64::from(g.kv_len);
            if g.per_split == 0 || !covers {
                return Err(metal_err(format!(
                    "{op}: split-K ranges {} x {} do not cover {} keys",
                    g.splits, g.per_split, g.kv_len
                )));
            }
        }
        if use_tensorops {
            attn_plane_fits(op, g.q_len, g.d)?;
            attn_plane_fits(op, g.kv_len, g.d)?;
        }
        let o = self.fresh(qv.n)?;
        let lse = self.fresh(planes * q_len)?;
        // One (m, l, acc[D]) per split and row for TensorOps split-K.
        let part = if splitk {
            let rows = planes * q_len;
            let words = (g.splits as usize)
                .checked_mul(rows)
                .and_then(|n| n.checked_mul(d + 2))
                .ok_or_else(|| metal_err(format!("{op}: split scratch overflows")))?;
            Some(self.fresh(words)?)
        } else {
            None
        };
        let st = self.status(op)?;
        self.check_attn_operand(&st, q, &qv, g.bf16_native, ST_IN)?;
        self.check_attn_operand(&st, k, &kv, g.bf16_native, ST_IN)?;
        self.check_attn_operand(&st, v, &vv, g.bf16_native, ST_IN)?;
        if let (Some(a), Some(b)) = (bias, bv.as_ref()) {
            if extra.allow_neg_inf_bias {
                self.check_bias_neg_inf(&st, b, ST_IN)?;
            } else {
                self.check_operand(&st, a, b, ST_IN)?;
            }
        }
        if use_tensorops {
            if qv.n > 0 {
                let width = Self::attn_width(g.d)?;
                let threads = if width == ATTN_WIDE_WIDTH {
                    ATTN_WIDE_THREADS
                } else {
                    ATTN_THREADS
                };
                let mask_mode = if g.has_lens || extra.dead_rows {
                    4u32
                } else if banded {
                    3u32
                } else if g.causal && g.window != 0 {
                    2u32
                } else if g.causal {
                    1u32
                } else {
                    0u32
                };
                let flags = u32::from(g.causal)
                    | (u32::from(g.bias.is_some()) << 1)
                    | (u32::from(g.has_lens) << 2)
                    | (u32::from(banded) << 3)
                    | (u32::from(extra.dead_rows) << 4)
                    | (u32::from(extra.allow_neg_inf_bias) << 6)
                    | (u32::from(g.mask.is_some()) << 7);
                let fc = [
                    (0, u32::from(splitk)),
                    (1, mask_mode),
                    (2, u32::from(g.bf16_native)),
                    (3, u32::from(g.bias.is_some())),
                ];
                let [bias_b, bias_h, bias_q] = g.bias.unwrap_or([1, 1, 1]);
                let [mask_b, mask_h, mask_q] = g.mask.unwrap_or([1, 1, 1]);
                let (bias_buf, lens_buf, mask_buf) = (
                    bv.as_ref().unwrap_or(&qv),
                    lv.as_ref().unwrap_or(&qv),
                    mv.as_ref().unwrap_or(&qv),
                );
                let out_or_part = part.as_ref().unwrap_or(&o);
                let splits_u32 = if splitk { g.splits } else { 1 };
                let per_split_u32 = if splitk { g.per_split } else { g.kv_len };
                let gy = if splitk {
                    planes * g.splits as usize
                } else {
                    planes
                };
                self.ktg_fc(
                    &format!("ojas_attn_fwd_d{width}"),
                    &fc,
                    q_len.div_ceil(ATTN_ROWS),
                    gy,
                    threads,
                    |b| {
                        bind(b, &qv, 0);
                        bind(b, &kv, 1);
                        bind(b, &vv, 2);
                        bind(b, out_or_part, 3);
                        bind(b, &lse, 4);
                        bind_st(b, &st, 5);
                        set_u32(b, g.q_len, 6);
                        set_u32(b, g.d, 7);
                        set_u32(b, g.rep, 8);
                        set_u32(b, g.window, 9);
                        set_f32(b, scale, 10);
                        set_u32(b, g.kv_len, 11);
                        set_u32(b, flags, 12);
                        bind(b, bias_buf, 13);
                        bind(b, lens_buf, 14);
                        set_u32(b, bias_b, 15);
                        set_u32(b, bias_h, 16);
                        set_u32(b, bias_q, 17);
                        set_u32(b, g.heads, 18);
                        set_u32(b, extra.radius, 19);
                        set_u32(b, splits_u32, 20);
                        set_u32(b, per_split_u32, 21);
                        set_u32(b, g.bh, 22);
                        bind(b, mask_buf, 23);
                        set_u32(b, mask_b, 24);
                        set_u32(b, mask_h, 25);
                        set_u32(b, mask_q, 26);
                    },
                )?;
                if let Some(part) = part.as_ref() {
                    let rows = u32_of(planes * q_len)?;
                    self.ktg(
                        "ojas_attn_splitk_combine",
                        (rows as usize).div_ceil(ROWS_PER_TG),
                        1,
                        ATTN_THREADS,
                        |b| {
                            bind(b, part, 0);
                            bind(b, &o, 1);
                            bind(b, &lse, 2);
                            bind_st(b, &st, 3);
                            set_u32(b, rows, 4);
                            set_u32(b, g.d, 5);
                            set_u32(b, g.splits, 6);
                        },
                    )?;
                }
            }
        } else if qv.n > 0 {
            let bf16_flag = if self.bf16_accum() { 32u32 } else { 0u32 };
            let flags = u32::from(g.causal)
                | (u32::from(g.bias.is_some()) << 1)
                | (u32::from(g.has_lens) << 2)
                | (u32::from(banded) << 3)
                | (u32::from(extra.dead_rows) << 4)
                | bf16_flag
                | (u32::from(extra.allow_neg_inf_bias) << 6)
                | (u32::from(g.mask.is_some()) << 7);
            // `W` is the causal window, or the radius of the symmetric band
            // (the two never meet: the validator refuses a radius with a window).
            let window = if banded { extra.radius } else { g.window };
            let [bias_b, bias_h, bias_q] = g.bias.unwrap_or([1, 1, 1]);
            let [mask_b, mask_h, mask_q] = g.mask.unwrap_or([1, 1, 1]);
            // A buffer the kernel does not read this call is still bound:
            // Metal's validation wants every declared argument set.
            let (bias_buf, lens_buf, mask_buf) = (
                bv.as_ref().unwrap_or(&qv),
                lv.as_ref().unwrap_or(&qv),
                mv.as_ref().unwrap_or(&qv),
            );
            self.ktg(
                "ojas_attn_gen_fwd",
                q_len.div_ceil(ROWS_PER_TG),
                planes,
                ATTN_THREADS,
                |b| {
                    bind(b, &qv, 0);
                    bind(b, &kv, 1);
                    bind(b, &vv, 2);
                    bind(b, &o, 3);
                    bind(b, &lse, 4);
                    bind(b, bias_buf, 5);
                    bind(b, lens_buf, 6);
                    bind_st(b, &st, 7);
                    set_u32(b, g.q_len, 8);
                    set_u32(b, g.kv_len, 9);
                    set_u32(b, g.d, 10);
                    set_u32(b, g.heads, 11);
                    set_u32(b, g.rep, 12);
                    set_u32(b, flags, 13);
                    set_u32(b, window, 14);
                    set_u32(b, bias_b, 15);
                    set_u32(b, bias_h, 16);
                    set_u32(b, bias_q, 17);
                    set_f32(b, scale, 18);
                    bind(b, mask_buf, 19);
                    set_u32(b, mask_b, 20);
                    set_u32(b, mask_h, 21);
                    set_u32(b, mask_q, 22);
                },
            )?;
        }
        self.check(&st, &o, ST_OUT)?;
        self.check(&st, &lse, ST_OUT)?;
        Ok(self.keep(vec![o, lse]))
    }

    /// A convolution as GEMM: `ojas_im2col` into `[pixels, c kh kw]`, tessl's
    /// NT GEMM on `lane` against the `[o, c kh kw]` weight, then
    /// `ojas_conv_nchw` (layout, bias last). The operands are scanned here
    /// and the output after, all under `op`; the im2col matrix and the
    /// product hold only scanned finite values or their finite sums, and the
    /// output scan catches an overflow.
    fn conv2d(
        &mut self,
        op: &'static str,
        [x, w]: [Arg; 2],
        bias: Option<Arg>,
        g: ConvGeom,
        lane: Lane,
    ) -> Res<Reply> {
        let xv = self.view(x)?;
        let wv = self.view(w)?;
        let bv = bias.map(|a| self.view(a)).transpose()?;
        let big = |dims: &[u32]| -> Res<usize> {
            dims.iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
                .ok_or_else(|| metal_err(format!("{op}: convolution extent overflows")))
        };
        let [kh, kw] = g.kernel;
        let pixels = big(&[g.oh, g.ow])?;
        let rows = big(&[g.batch, g.oh, g.ow])?;
        let width = big(&[g.c, kh, kw])?;
        let out_n = big(&[g.batch, g.o, g.oh, g.ow])?;
        let cols_n = rows
            .checked_mul(width)
            .ok_or_else(|| metal_err(format!("{op}: im2col extent overflows")))?;
        let out_c = g.o as usize;
        if xv.n != big(&[g.batch, g.c, g.h, g.w])?
            || wv.n != out_c * width
            || bv.as_ref().is_some_and(|b| b.n != out_c)
        {
            return Err(metal_err(format!(
                "{op}: buffers do not hold a [{}, {}, {}, {}] input, a [{}, {}, {kh}, {kw}] weight and the bias asked for",
                g.batch, g.c, g.h, g.w, g.o, g.c
            )));
        }
        let (cols_u, out_u, pixels_u) = (u32_of(cols_n)?, u32_of(out_n)?, u32_of(pixels)?);
        let cols = self.fresh(cols_n)?;
        let prod = self.fresh(rows * out_c)?;
        let y = self.fresh(out_n)?;
        let st = self.status(op)?;
        self.check(&st, &xv, ST_IN)?;
        self.check_operand(&st, w, &wv, ST_IN)?;
        if let (Some(a), Some(b)) = (bias, bv.as_ref()) {
            self.check_operand(&st, a, b, ST_IN)?;
        }
        self.k1("ojas_im2col", cols.n, |b| {
            bind(b, &xv, 0);
            bind(b, &cols, 1);
            set_u32(b, cols_u, 2);
            for (i, v) in [
                g.c,
                g.h,
                g.w,
                kh,
                kw,
                g.stride[0],
                g.stride[1],
                g.padding[0],
                g.padding[1],
                g.oh,
                g.ow,
            ]
            .into_iter()
            .enumerate()
            {
                set_u32(b, v, 3 + i);
            }
        })?;
        self.gemm_nt(lane, &cols, &wv, &prod, rows, width, out_c)?;
        // Bound even when the kernel does not read it: every declared
        // argument is set.
        let bias_buf = bv.as_ref().unwrap_or(&xv);
        let has_bias = u32::from(bv.is_some()) | if self.bf16_accum() { 2 } else { 0 };
        self.k1("ojas_conv_nchw", out_n, |b| {
            bind(b, &prod, 0);
            bind(b, bias_buf, 1);
            bind(b, &y, 2);
            set_u32(b, out_u, 3);
            set_u32(b, g.o, 4);
            set_u32(b, pixels_u, 5);
            set_u32(b, has_bias, 6);
        })?;
        self.check(&st, &y, ST_OUT)?;
        Ok(self.keep(vec![y]))
    }

    /// [`Self::conv2d`] on tessl's matrix-unit op (`tessl::conv`), which packs
    /// the input to padded NHWC, convolves into an NHWC scratch and writes
    /// the NCHW output with the bias added; only for a `g` that
    /// [`tops_precision`] accepted. Operands and output are scanned as the
    /// im2col route scans them.
    fn conv2d_tops(
        &mut self,
        op: &'static str,
        [x, w]: [Arg; 2],
        bias: Option<Arg>,
        g: ConvGeom,
        precision: tessl::conv::ConvPrecision,
    ) -> Res<Reply> {
        let xv = self.view(x)?;
        let wv = self.view(w)?;
        let bv = bias.map(|a| self.view(a)).transpose()?;
        let [kh, kw] = g.kernel;
        let us = |d: u32| d as usize;
        let (b, c, o) = (us(g.batch), us(g.c), us(g.o));
        let x_shape = [b, c, us(g.h), us(g.w)];
        let w_shape = [o, c, us(kh), us(kw)];
        let y_shape = [b, o, us(g.oh), us(g.ow)];
        let numel = |s: &[usize]| s.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d));
        let out_n = numel(&y_shape)
            .ok_or_else(|| metal_err(format!("{op}: convolution extent overflows")))?;
        if Some(xv.n) != numel(&x_shape)
            || Some(wv.n) != numel(&w_shape)
            || bv.as_ref().is_some_and(|b| b.n != o)
        {
            return Err(metal_err(format!(
                "{op}: buffers do not hold a {x_shape:?} input, a {w_shape:?} weight and the bias asked for"
            )));
        }
        let y = self.fresh(out_n)?;
        let st = self.status(op)?;
        self.check(&st, &xv, ST_IN)?;
        self.check_operand(&st, w, &wv, ST_IN)?;
        if let (Some(a), Some(b)) = (bias, bv.as_ref()) {
            self.check_operand(&st, a, b, ST_IN)?;
        }
        let bias_t = bv.as_ref().map(|b| self.tt(b, &[o])).transpose()?;
        tessl::conv::conv2d_nchw(
            &self.tt(&xv, &x_shape)?,
            &self.tt(&wv, &w_shape)?,
            bias_t.as_ref(),
            &self.tt(&y, &y_shape)?,
            us(g.padding[0]),
            precision,
        )
        .map_err(metal_err)?;
        self.check(&st, &y, ST_OUT)?;
        Ok(self.keep(vec![y]))
    }

    /// [`Self::conv2d`]'s pointwise route: per image `n`, tessl's NN GEMM
    /// `Y_n [o, pixels] = W [o, c] @ X_n [c, pixels]`, which is the NCHW
    /// output block, then `y += bias[o]` in place on `ojas_bcast_binary`
    /// (the layout pass's one IEEE add per element). The backend chose this
    /// route only for views the GEMM reads in place, so no image is copied.
    /// Operands and output are scanned as the im2col route scans them; the
    /// product is the output itself, so the output scan covers it.
    fn conv2d_pointwise(
        &mut self,
        op: &'static str,
        [x, w]: [Arg; 2],
        bias: Option<Arg>,
        g: ConvGeom,
        lane: Lane,
    ) -> Res<Reply> {
        let xv = self.view(x)?;
        let wv = self.view(w)?;
        let bv = bias.map(|a| self.view(a)).transpose()?;
        let big = |dims: &[u32]| -> Res<usize> {
            dims.iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
                .ok_or_else(|| metal_err(format!("{op}: convolution extent overflows")))
        };
        let (batch, c, o) = (g.batch as usize, g.c as usize, g.o as usize);
        let pixels = big(&[g.oh, g.ow])?;
        let out_n = big(&[g.batch, g.o, g.oh, g.ow])?;
        if xv.n != big(&[g.batch, g.c, g.h, g.w])?
            || wv.n != o * c
            || bv.as_ref().is_some_and(|b| b.n != o)
        {
            return Err(metal_err(format!(
                "{op}: buffers do not hold a [{}, {}, {}, {}] input, a [{}, {}, 1, 1] weight and the bias asked for",
                g.batch, g.c, g.h, g.w, g.o, g.c
            )));
        }
        let out_u = u32_of(out_n)?;
        let y = self.fresh(out_n)?;
        let st = self.status(op)?;
        self.check(&st, &xv, ST_IN)?;
        self.check_operand(&st, w, &wv, ST_IN)?;
        if let (Some(a), Some(b)) = (bias, bv.as_ref()) {
            self.check_operand(&st, a, b, ST_IN)?;
        }
        if lane == Lane::FixedOrder || lane == Lane::Bf16Accum || self.bf16_accum() {
            for image in 0..batch {
                let input = V {
                    buf: xv.buf.clone(),
                    off: xv.off + image * c * pixels * 4,
                    n: c * pixels,
                };
                let output = V {
                    buf: y.buf.clone(),
                    off: image * o * pixels * 4,
                    n: o * pixels,
                };
                self.gemm_nn(lane, &wv, &input, &output, o, c, pixels)?;
            }
        } else {
            let gemm = self.gemm_lane(lane);
            let weight = self.mat(&wv, o, c)?;
            for image in 0..batch {
                let input = V {
                    buf: xv.buf.clone(),
                    off: xv.off + image * c * pixels * 4,
                    n: c * pixels,
                };
                let output = V {
                    buf: y.buf.clone(),
                    off: image * o * pixels * 4,
                    n: o * pixels,
                };
                gemm.nn(
                    &weight,
                    &self.tt(&input, &[c, pixels])?,
                    &self.tt(&output, &[o, pixels])?,
                )
                .map_err(metal_err)?;
            }
        }
        if let Some(b) = bv.as_ref() {
            // y [batch, o, pixels] + bias [1, o, 1]; each thread reads and
            // writes its own element, so the add is safe in place.
            let words =
                |v: [u32; 3]| -> Vec<u8> { v.iter().flat_map(|w| w.to_ne_bytes()).collect() };
            let image = u32_of(o * pixels)?;
            let (shape, y_stride, bias_stride) = (
                words([g.batch, g.o, u32_of(pixels)?]),
                words([image, u32_of(pixels)?, 1]),
                words([0, 1, 0]),
            );
            let is_mul = if self.bf16_accum() { 2u32 } else { 0u32 };
            self.k1("ojas_bcast_binary", out_n, |k| {
                bind(k, &y, 0);
                bind(k, b, 1);
                bind(k, &y, 2);
                set_u32(k, out_u, 3);
                set_u32(k, 3, 4);
                set_u32(k, is_mul, 5);
                k.bind_bytes(&shape, 6);
                k.bind_bytes(&y_stride, 7);
                k.bind_bytes(&bias_stride, 8);
                bind_st(k, &st, 9);
            })?;
        }
        self.check(&st, &y, ST_OUT)?;
        Ok(self.keep(vec![y]))
    }

    /// A depthwise convolution on `ojas_dwconv`, one thread per output
    /// element. The operands are scanned here and the output after, all
    /// under `op`.
    fn depthwise_conv2d(
        &mut self,
        op: &'static str,
        [x, w]: [Arg; 2],
        bias: Option<Arg>,
        g: ConvGeom,
    ) -> Res<Reply> {
        let xv = self.view(x)?;
        let wv = self.view(w)?;
        let bv = bias.map(|a| self.view(a)).transpose()?;
        let big = |dims: &[u32]| -> Res<usize> {
            dims.iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
                .ok_or_else(|| metal_err(format!("{op}: convolution extent overflows")))
        };
        let [kh, kw] = g.kernel;
        let out_n = big(&[g.batch, g.o, g.oh, g.ow])?;
        if g.c != g.o
            || xv.n != big(&[g.batch, g.c, g.h, g.w])?
            || wv.n != big(&[g.c, kh, kw])?
            || bv.as_ref().is_some_and(|b| b.n != g.o as usize)
        {
            return Err(metal_err(format!(
                "{op}: buffers do not hold a [{}, {}, {}, {}] input, a [{}, 1, {kh}, {kw}] weight and the bias asked for",
                g.batch, g.c, g.h, g.w, g.c
            )));
        }
        let out_u = u32_of(out_n)?;
        let y = self.fresh(out_n)?;
        let st = self.status(op)?;
        self.check(&st, &xv, ST_IN)?;
        self.check_operand(&st, w, &wv, ST_IN)?;
        if let (Some(a), Some(b)) = (bias, bv.as_ref()) {
            self.check_operand(&st, a, b, ST_IN)?;
        }
        // Bound even when the kernel does not read it: every declared
        // argument is set.
        let bias_buf = bv.as_ref().unwrap_or(&xv);
        let has_bias = u32::from(bv.is_some()) | if self.bf16_accum() { 2 } else { 0 };
        self.k1("ojas_dwconv", out_n, |b| {
            bind(b, &xv, 0);
            bind(b, &wv, 1);
            bind(b, bias_buf, 2);
            bind(b, &y, 3);
            set_u32(b, out_u, 4);
            for (i, v) in [
                g.c,
                g.h,
                g.w,
                kh,
                kw,
                g.stride[0],
                g.stride[1],
                g.padding[0],
                g.padding[1],
                g.oh,
                g.ow,
                has_bias,
            ]
            .into_iter()
            .enumerate()
            {
                set_u32(b, v, 5 + i);
            }
        })?;
        self.check(&st, &y, ST_OUT)?;
        Ok(self.keep(vec![y]))
    }

    /// GroupNorm in three passes over `geom.chunks` threadgroups per row
    /// (`ojas_gn_sum`, `ojas_gn_sq`, `ojas_gn_apply`), with the partial sums
    /// as scratch. The operands are scanned here (`ojas_check_finite`) and
    /// `ojas_gn_apply` checks the output and the statistics.
    fn group_norm(&mut self, args: [Arg; 3], g: GroupNormGeom, eps: f32) -> Res<Reply> {
        const OP: &str = "group_norm_forward";
        let [x, w, b] = args;
        let (xv, wv, bv) = (self.view(x)?, self.view(w)?, self.view(b)?);
        let channels = g.groups as usize * g.per_group as usize;
        let n = (g.rows as usize)
            .checked_mul(g.width as usize)
            .ok_or_else(|| metal_err(format!("{OP}: extent overflows")))?;
        if g.chunks == 0
            || g.chunk_len == 0
            || u64::from(g.chunks) * u64::from(g.chunk_len) < u64::from(g.width)
            || g.spatial == 0
            || u64::from(g.per_group) * u64::from(g.spatial) != u64::from(g.width)
            || g.groups == 0
            || xv.n != n
            || wv.n != channels
            || bv.n != channels
        {
            return Err(metal_err(format!(
                "{OP}: buffers do not hold {} rows of {} over {channels} channels",
                g.rows, g.width
            )));
        }
        let parts = (g.rows as usize)
            .checked_mul(g.chunks as usize)
            .ok_or_else(|| metal_err(format!("{OP}: partials overflow")))?;
        let y = self.fresh(n)?;
        let (sums, devs, squares) = (self.fresh(parts)?, self.fresh(parts)?, self.fresh(parts)?);
        let st = self.status(OP)?;
        self.check(&st, &xv, ST_IN)?;
        self.check_operand(&st, w, &wv, ST_IN)?;
        self.check_operand(&st, b, &bv, ST_IN)?;
        let (width, chunks, chunk_len) = (g.width, g.chunks, g.chunk_len);
        let bf16 = u32::from(self.bf16_accum());
        self.ktg(
            "ojas_gn_sum",
            chunks as usize,
            g.rows as usize,
            GN_THREADS,
            |bd| {
                bind(bd, &xv, 0);
                bind(bd, &sums, 1);
                set_u32(bd, width, 2);
                set_u32(bd, chunks, 3);
                set_u32(bd, chunk_len, 4);
                set_u32(bd, bf16, 5);
            },
        )?;
        self.ktg(
            "ojas_gn_sq",
            chunks as usize,
            g.rows as usize,
            GN_THREADS,
            |bd| {
                bind(bd, &xv, 0);
                bind(bd, &sums, 1);
                bind(bd, &devs, 2);
                bind(bd, &squares, 3);
                set_u32(bd, width, 4);
                set_u32(bd, chunks, 5);
                set_u32(bd, chunk_len, 6);
                set_u32(bd, bf16, 7);
            },
        )?;
        self.ktg(
            "ojas_gn_apply",
            chunks as usize,
            g.rows as usize,
            GN_THREADS,
            |bd| {
                bind(bd, &xv, 0);
                bind(bd, &wv, 1);
                bind(bd, &bv, 2);
                bind(bd, &sums, 3);
                bind(bd, &devs, 4);
                bind(bd, &squares, 5);
                bind(bd, &y, 6);
                bind_st(bd, &st, 7);
                set_u32(bd, width, 8);
                set_u32(bd, chunks, 9);
                set_u32(bd, chunk_len, 10);
                set_u32(bd, g.spatial, 11);
                set_u32(bd, g.per_group, 12);
                set_u32(bd, g.groups, 13);
                set_f32(bd, eps, 14);
                set_u32(bd, bf16, 15);
            },
        )?;
        // `ojas_gn_apply` flags a non-finite output and a non-finite mean or
        // variance itself: no scan of `y` follows.
        Ok(self.keep(vec![y]))
    }

    /// Multi-pass `group_norm_backward`: reuses `ojas_gn_sum` and `ojas_gn_sq`
    /// for group statistics, then runs `ojas_gn_bwd_stats`, `ojas_gn_bwd_dx`,
    /// and `ojas_gn_bwd_param`.
    fn group_norm_bwd(
        &mut self,
        args: [Arg; 4],
        g: GroupNormGeom,
        batch: u32,
        eps: f32,
    ) -> Res<Reply> {
        const OP: &str = "group_norm_backward";
        let [x, w, b, gy] = args;
        let (xv, wv, bv, gyv) = (self.view(x)?, self.view(w)?, self.view(b)?, self.view(gy)?);
        let channels = g.groups as usize * g.per_group as usize;
        let n = (g.rows as usize)
            .checked_mul(g.width as usize)
            .ok_or_else(|| metal_err(format!("{OP}: extent overflows")))?;
        if g.chunks == 0
            || g.chunk_len == 0
            || u64::from(g.chunks) * u64::from(g.chunk_len) < u64::from(g.width)
            || g.spatial == 0
            || u64::from(g.per_group) * u64::from(g.spatial) != u64::from(g.width)
            || g.groups == 0
            || batch == 0
            || xv.n != n
            || gyv.n != n
            || wv.n != channels
            || bv.n != channels
        {
            return Err(metal_err(format!(
                "{OP}: buffers do not hold {} rows of {} over {channels} channels",
                g.rows, g.width
            )));
        }
        let parts = (g.rows as usize)
            .checked_mul(g.chunks as usize)
            .ok_or_else(|| metal_err(format!("{OP}: partials overflow")))?;
        let dx = self.fresh(n)?;
        let dw = self.fresh(channels)?;
        let db = self.fresh(channels)?;
        let sums = self.fresh(parts)?;
        let devs = self.fresh(parts)?;
        let squares = self.fresh(parts)?;
        let part_gw = self.fresh(parts)?;
        let part_gwx = self.fresh(parts)?;
        let st = self.status(OP)?;
        self.check(&st, &xv, ST_IN)?;
        self.check_operand(&st, w, &wv, ST_IN)?;
        self.check_operand(&st, b, &bv, ST_IN)?;
        self.check(&st, &gyv, ST_IN)?;
        let (width, chunks, chunk_len) = (g.width, g.chunks, g.chunk_len);
        self.ktg(
            "ojas_gn_sum",
            chunks as usize,
            g.rows as usize,
            GN_THREADS,
            |bd| {
                bind(bd, &xv, 0);
                bind(bd, &sums, 1);
                set_u32(bd, width, 2);
                set_u32(bd, chunks, 3);
                set_u32(bd, chunk_len, 4);
                set_u32(bd, 0, 5);
            },
        )?;
        self.ktg(
            "ojas_gn_sq",
            chunks as usize,
            g.rows as usize,
            GN_THREADS,
            |bd| {
                bind(bd, &xv, 0);
                bind(bd, &sums, 1);
                bind(bd, &devs, 2);
                bind(bd, &squares, 3);
                set_u32(bd, width, 4);
                set_u32(bd, chunks, 5);
                set_u32(bd, chunk_len, 6);
                set_u32(bd, 0, 7);
            },
        )?;
        self.ktg(
            "ojas_gn_bwd_stats",
            chunks as usize,
            g.rows as usize,
            GN_THREADS,
            |bd| {
                bind(bd, &xv, 0);
                bind(bd, &wv, 1);
                bind(bd, &gyv, 2);
                bind(bd, &sums, 3);
                bind(bd, &devs, 4);
                bind(bd, &squares, 5);
                bind(bd, &part_gw, 6);
                bind(bd, &part_gwx, 7);
                bind_st(bd, &st, 8);
                set_u32(bd, width, 9);
                set_u32(bd, chunks, 10);
                set_u32(bd, chunk_len, 11);
                set_u32(bd, g.spatial, 12);
                set_u32(bd, g.per_group, 13);
                set_u32(bd, g.groups, 14);
                set_f32(bd, eps, 15);
            },
        )?;
        self.ktg(
            "ojas_gn_bwd_dx",
            chunks as usize,
            g.rows as usize,
            GN_THREADS,
            |bd| {
                bind(bd, &xv, 0);
                bind(bd, &wv, 1);
                bind(bd, &gyv, 2);
                bind(bd, &sums, 3);
                bind(bd, &devs, 4);
                bind(bd, &squares, 5);
                bind(bd, &part_gw, 6);
                bind(bd, &part_gwx, 7);
                bind(bd, &dx, 8);
                bind_st(bd, &st, 9);
                set_u32(bd, width, 10);
                set_u32(bd, chunks, 11);
                set_u32(bd, chunk_len, 12);
                set_u32(bd, g.spatial, 13);
                set_u32(bd, g.per_group, 14);
                set_u32(bd, g.groups, 15);
                set_f32(bd, eps, 16);
            },
        )?;
        self.ktg("ojas_gn_bwd_param", channels, 1, GN_THREADS, |bd| {
            bind(bd, &xv, 0);
            bind(bd, &gyv, 1);
            bind(bd, &sums, 2);
            bind(bd, &devs, 3);
            bind(bd, &squares, 4);
            bind(bd, &dw, 5);
            bind(bd, &db, 6);
            bind_st(bd, &st, 7);
            set_u32(bd, batch, 8);
            set_u32(bd, channels as u32, 9);
            set_u32(bd, g.spatial, 10);
            set_u32(bd, g.per_group, 11);
            set_u32(bd, g.groups, 12);
            set_u32(bd, width, 13);
            set_u32(bd, chunks, 14);
            set_f32(bd, eps, 15);
        })?;
        Ok(self.keep(vec![dx, dw, db]))
    }

    /// Dispatch a generated elementwise kernel from `kernels/generated_math.metal`.
    fn gen_pointwise(
        &mut self,
        op: &'static str,
        kernel: &'static str,
        inputs: &[Arg],
        n_outputs: usize,
        scalars: &[u32],
    ) -> Res<Reply> {
        if inputs.is_empty() || n_outputs == 0 {
            return Err(metal_err(format!("{op}: empty inputs or outputs")));
        }
        let mut views = Vec::with_capacity(inputs.len());
        for &a in inputs {
            views.push(self.view(a)?);
        }
        let n = views[0].n;
        if views.iter().any(|v| v.n != n) {
            return Err(metal_err(format!("{op}: mismatched element counts")));
        }
        let n_u32 = u32::try_from(n).map_err(|_| metal_err(format!("{op}: extent exceeds u32")))?;
        let mut outs = Vec::with_capacity(n_outputs);
        for _ in 0..n_outputs {
            outs.push(self.fresh(n)?);
        }
        let st = self.status(op)?;
        self.k1(kernel, n, |bd| {
            let mut idx = 0usize;
            for v in &views {
                bind(bd, v, idx);
                idx += 1;
            }
            for o in &outs {
                bind(bd, o, idx);
                idx += 1;
            }
            bind_st(bd, &st, idx);
            idx += 1;
            set_u32(bd, n_u32, idx);
            idx += 1;
            for &word in scalars {
                set_u32(bd, word, idx);
                idx += 1;
            }
        })?;
        Ok(self.keep(outs))
    }

    /// Dispatch a generated two-stage deterministic scalar reduction from
    /// `kernels/generated_math.metal`.
    fn gen_loss_reduce(
        &mut self,
        op: &'static str,
        partial_kernel: &'static str,
        pred: Arg,
        target: Arg,
        extra: Option<f32>,
    ) -> Res<Reply> {
        const GEN_CHUNK: usize = 4096;
        const GEN_THREADS: usize = 256;
        let (pv, tv) = (self.view(pred)?, self.view(target)?);
        if pv.n != tv.n || pv.n == 0 {
            return Err(metal_err(format!("{op}: invalid tensor length")));
        }
        let n = pv.n;
        let n_u32 = u32::try_from(n).map_err(|_| metal_err(format!("{op}: extent exceeds u32")))?;
        let chunks = n.div_ceil(GEN_CHUNK);
        let chunks_u32 =
            u32::try_from(chunks).map_err(|_| metal_err(format!("{op}: chunks exceed u32")))?;
        let part = self.fresh(chunks * 2)?;
        let out = self.fresh(1)?;
        let st = self.status(op)?;
        self.ktg(partial_kernel, chunks, 1, GEN_THREADS, |bd| {
            bind(bd, &pv, 0);
            bind(bd, &tv, 1);
            bind(bd, &part, 2);
            bind_st(bd, &st, 3);
            set_u32(bd, n_u32, 4);
            if let Some(d) = extra {
                set_f32(bd, d, 5);
            }
        })?;
        self.ktg("ojas_gen_reduce_mean_finish", 1, 1, GEN_THREADS, |bd| {
            bind(bd, &part, 0);
            bind(bd, &out, 1);
            bind_st(bd, &st, 2);
            set_u32(bd, chunks_u32, 3);
            set_u32(bd, n_u32, 4);
        })?;
        Ok(self.keep(vec![out]))
    }

    /// Dispatch a generated two-pass max-rescaled deterministic scalar reduction
    /// from `kernels/generated_math.metal`.
    fn gen_max_scaled_loss_reduce(
        &mut self,
        op: &'static str,
        partial_kernel: &'static str,
        loss_kind: u32,
        pred: Arg,
        target: Arg,
        extra: Option<f32>,
    ) -> Res<Reply> {
        const GEN_CHUNK: usize = 4096;
        const GEN_THREADS: usize = 256;
        let (pv, tv) = (self.view(pred)?, self.view(target)?);
        if pv.n != tv.n || pv.n == 0 {
            return Err(metal_err(format!("{op}: invalid tensor length")));
        }
        let n = pv.n;
        let n_u32 = u32::try_from(n).map_err(|_| metal_err(format!("{op}: extent exceeds u32")))?;
        let chunks = n.div_ceil(GEN_CHUNK);
        let chunks_u32 =
            u32::try_from(chunks).map_err(|_| metal_err(format!("{op}: chunks exceed u32")))?;
        let part = self.fresh(chunks)?;
        let max_buf = self.fresh(1)?;
        let out = self.fresh(1)?;
        let st = self.status(op)?;
        self.ktg("ojas_gen_diff_max_partial", chunks, 1, GEN_THREADS, |bd| {
            bind(bd, &pv, 0);
            bind(bd, &tv, 1);
            bind(bd, &part, 2);
            bind_st(bd, &st, 3);
            set_u32(bd, n_u32, 4);
        })?;
        self.ktg("ojas_gen_diff_max_finish", 1, 1, GEN_THREADS, |bd| {
            bind(bd, &part, 0);
            bind(bd, &max_buf, 1);
            set_u32(bd, chunks_u32, 2);
        })?;
        self.ktg(partial_kernel, chunks, 1, GEN_THREADS, |bd| {
            bind(bd, &pv, 0);
            bind(bd, &tv, 1);
            bind(bd, &max_buf, 2);
            bind(bd, &part, 3);
            bind_st(bd, &st, 4);
            set_u32(bd, n_u32, 5);
            if let Some(d) = extra {
                set_f32(bd, d, 6);
            }
        })?;
        self.ktg(
            "ojas_gen_reduce_max_scaled_finish",
            1,
            1,
            GEN_THREADS,
            |bd| {
                bind(bd, &part, 0);
                bind(bd, &max_buf, 1);
                bind(bd, &out, 2);
                bind_st(bd, &st, 3);
                set_u32(bd, chunks_u32, 4);
                set_f32(bd, n as f32, 5);
                set_u32(bd, loss_kind, 6);
                set_f32(bd, extra.unwrap_or(0.0), 7);
            },
        )?;
        Ok(self.keep(vec![out]))
    }

    fn log_sigmoid_fwd(&mut self, input: Arg) -> Res<Reply> {
        const OP: &str = "log_sigmoid_forward";
        let xv = self.view(input)?;
        if xv.n == 0 {
            return Err(metal_err(format!("{OP}: invalid tensor length")));
        }
        let n = xv.n;
        let n_u32 = u32::try_from(n).map_err(|_| metal_err(format!("{OP}: extent exceeds u32")))?;
        let out = self.fresh(n)?;
        let st = self.status(OP)?;
        self.k1("tessl_log_sigmoid_fwd", n, |bd| {
            bind(bd, &xv, 0);
            bind(bd, &out, 1);
            bind_st(bd, &st, 2);
            set_u32(bd, n_u32, 3);
        })?;
        Ok(self.keep(vec![out]))
    }

    fn gen_log_softmax(
        &mut self,
        op: &'static str,
        kernel: &'static str,
        x: Arg,
        g: Option<Arg>,
        rows: u32,
        cols: u32,
    ) -> Res<Reply> {
        const GEN_THREADS: usize = 256;
        let xv = self.view(x)?;
        let gv = g.map(|a| self.view(a)).transpose()?;
        let out = self.fresh(xv.n)?;
        let st = self.status(op)?;
        self.ktg(kernel, rows as usize, 1, GEN_THREADS, |bd| {
            bind(bd, &xv, 0);
            let mut idx = 1usize;
            if let Some(ref gview) = gv {
                bind(bd, gview, idx);
                idx += 1;
            }
            bind(bd, &out, idx);
            bind_st(bd, &st, idx + 1);
            set_u32(bd, rows, idx + 2);
            set_u32(bd, cols, idx + 3);
        })?;
        Ok(self.keep(vec![out]))
    }

    #[allow(clippy::too_many_arguments)]
    fn gen_nll_fwd(
        &mut self,
        op: &'static str,
        log_probs: Arg,
        targets: Arg,
        rows: u32,
        cols: u32,
        ignore: Option<u32>,
        valid: u32,
    ) -> Res<Reply> {
        const GEN_CHUNK: usize = 4096;
        const GEN_THREADS: usize = 256;
        let lpv = self.view(log_probs)?;
        let tv = self.view(targets)?;
        let chunks = (rows as usize).div_ceil(GEN_CHUNK);
        let chunks_u32 =
            u32::try_from(chunks).map_err(|_| metal_err(format!("{op}: chunks exceed u32")))?;
        let part = self.fresh(chunks * 2)?;
        let out = self.fresh(1)?;
        let st = self.status(op)?;
        self.ktg(
            "ojas_gen_nll_loss_fwd_partial",
            chunks,
            1,
            GEN_THREADS,
            |bd| {
                bind(bd, &lpv, 0);
                bind(bd, &tv, 1);
                bind(bd, &part, 2);
                bind_st(bd, &st, 3);
                set_u32(bd, rows, 4);
                set_u32(bd, cols, 5);
                set_u32(bd, u32::from(ignore.is_some()), 6);
                set_u32(bd, ignore.unwrap_or(0), 7);
            },
        )?;
        self.ktg("ojas_gen_reduce_mean_finish", 1, 1, GEN_THREADS, |bd| {
            bind(bd, &part, 0);
            bind(bd, &out, 1);
            bind_st(bd, &st, 2);
            set_u32(bd, chunks_u32, 3);
            set_u32(bd, valid, 4);
        })?;
        Ok(self.keep(vec![out]))
    }

    fn log_sigmoid_bwd(&mut self, input: Arg, grad_output: Arg) -> Res<Reply> {
        const OP: &str = "log_sigmoid_backward";
        let (xv, gv) = (self.view(input)?, self.view(grad_output)?);
        if xv.n != gv.n || xv.n == 0 {
            return Err(metal_err(format!("{OP}: invalid tensor length")));
        }
        let n = xv.n;
        let n_u32 = u32::try_from(n).map_err(|_| metal_err(format!("{OP}: extent exceeds u32")))?;
        let out = self.fresh(n)?;
        let st = self.status(OP)?;
        self.k1("tessl_log_sigmoid_bwd", n, |bd| {
            bind(bd, &xv, 0);
            bind(bd, &gv, 1);
            bind(bd, &out, 2);
            bind_st(bd, &st, 3);
            set_u32(bd, n_u32, 4);
        })?;
        Ok(self.keep(vec![out]))
    }

    #[allow(clippy::too_many_arguments)]
    fn gen_nll_bwd(
        &mut self,
        op: &'static str,
        log_probs: Arg,
        targets: Arg,
        rows: u32,
        cols: u32,
        ignore: Option<u32>,
        scale: f32,
    ) -> Res<Reply> {
        let lpv = self.view(log_probs)?;
        let tv = self.view(targets)?;
        let total = (rows as usize)
            .checked_mul(cols as usize)
            .ok_or_else(|| metal_err(format!("{op}: total elements overflow")))?;
        let total_u32 =
            u32::try_from(total).map_err(|_| metal_err(format!("{op}: extent exceeds u32")))?;
        let out = self.fresh(total)?;
        let st = self.status(op)?;
        self.k1("ojas_gen_nll_loss_bwd", total, |bd| {
            bind(bd, &lpv, 0);
            bind(bd, &tv, 1);
            bind(bd, &out, 2);
            bind_st(bd, &st, 3);
            set_u32(bd, total_u32, 4);
            set_u32(bd, cols, 5);
            set_u32(bd, u32::from(ignore.is_some()), 6);
            set_u32(bd, ignore.unwrap_or(0), 7);
            set_f32(bd, scale, 8);
        })?;
        Ok(self.keep(vec![out]))
    }

    #[allow(clippy::too_many_arguments)]
    fn gen_bce_opts_fwd(
        &mut self,
        op: &'static str,
        from_logits: bool,
        x: Arg,
        target: Arg,
        pos_weight: Option<Arg>,
        weight: Option<Arg>,
        mask: Option<Arg>,
        mode: u32,
    ) -> Res<Reply> {
        const GEN_CHUNK: usize = 4096;
        const GEN_THREADS: usize = 256;
        let xv = self.view(x)?;
        let tv = self.view(target)?;
        let pwv = pos_weight.map(|a| self.view(a)).transpose()?;
        let wv = weight.map(|a| self.view(a)).transpose()?;
        let mv = mask.map(|a| self.view(a)).transpose()?;
        let n = xv.n;
        let n_u32 = u32::try_from(n).map_err(|_| metal_err(format!("{op}: extent exceeds u32")))?;
        let pw_len = pwv.as_ref().map_or(0u32, |v| v.n as u32);
        let has_w = u32::from(wv.is_some());
        let has_m = u32::from(mv.is_some());
        let st = self.status(op)?;
        if mode == 2 {
            let kernel = if from_logits {
                "ojas_gen_bce_with_logits_opts_fwd_elem"
            } else {
                "ojas_gen_bce_loss_opts_fwd_elem"
            };
            let out = self.fresh(n)?;
            self.k1(kernel, n, |bd| {
                bind(bd, &xv, 0);
                bind(bd, &tv, 1);
                bind(bd, pwv.as_ref().unwrap_or(&xv), 2);
                bind(bd, wv.as_ref().unwrap_or(&xv), 3);
                bind(bd, mv.as_ref().unwrap_or(&xv), 4);
                bind(bd, &out, 5);
                bind_st(bd, &st, 6);
                set_u32(bd, n_u32, 7);
                set_u32(bd, pw_len, 8);
                set_u32(bd, has_w, 9);
                set_u32(bd, has_m, 10);
            })?;
            Ok(self.keep(vec![out]))
        } else {
            let kernel = if from_logits {
                "ojas_gen_bce_with_logits_opts_fwd_partial"
            } else {
                "ojas_gen_bce_loss_opts_fwd_partial"
            };
            let chunks = n.div_ceil(GEN_CHUNK);
            let chunks_u32 =
                u32::try_from(chunks).map_err(|_| metal_err(format!("{op}: chunks exceed u32")))?;
            let part_s = self.fresh(chunks * 2)?;
            let part_c = self.fresh(chunks)?;
            let out = self.fresh(1)?;
            self.ktg(kernel, chunks, 1, GEN_THREADS, |bd| {
                bind(bd, &xv, 0);
                bind(bd, &tv, 1);
                bind(bd, pwv.as_ref().unwrap_or(&xv), 2);
                bind(bd, wv.as_ref().unwrap_or(&xv), 3);
                bind(bd, mv.as_ref().unwrap_or(&xv), 4);
                bind(bd, &part_s, 5);
                bind(bd, &part_c, 6);
                bind_st(bd, &st, 7);
                set_u32(bd, n_u32, 8);
                set_u32(bd, pw_len, 9);
                set_u32(bd, has_w, 10);
                set_u32(bd, has_m, 11);
            })?;
            self.ktg("ojas_gen_reduce_masked_finish", 1, 1, GEN_THREADS, |bd| {
                bind(bd, &part_s, 0);
                bind(bd, &part_c, 1);
                bind(bd, &out, 2);
                bind_st(bd, &st, 3);
                set_u32(bd, chunks_u32, 4);
                set_u32(bd, mode, 5);
            })?;
            Ok(self.keep(vec![out]))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn gen_bce_opts_bwd(
        &mut self,
        op: &'static str,
        from_logits: bool,
        x: Arg,
        target: Arg,
        pos_weight: Option<Arg>,
        weight: Option<Arg>,
        mask: Option<Arg>,
        grad_output: Option<Arg>,
        mode: u32,
    ) -> Res<Reply> {
        const GEN_CHUNK: usize = 4096;
        const GEN_THREADS: usize = 256;
        let xv = self.view(x)?;
        let tv = self.view(target)?;
        let pwv = pos_weight.map(|a| self.view(a)).transpose()?;
        let wv = weight.map(|a| self.view(a)).transpose()?;
        let mv = mask.map(|a| self.view(a)).transpose()?;
        let gv = grad_output.map(|a| self.view(a)).transpose()?;
        let n = xv.n;
        let n_u32 = u32::try_from(n).map_err(|_| metal_err(format!("{op}: extent exceeds u32")))?;
        let pw_len = pwv.as_ref().map_or(0u32, |v| v.n as u32);
        let has_w = u32::from(wv.is_some());
        let has_m = u32::from(mv.is_some());
        let out = self.fresh(n)?;
        let st = self.status(op)?;
        let kernel = if from_logits {
            "ojas_gen_bce_with_logits_opts_bwd"
        } else {
            "ojas_gen_bce_loss_opts_bwd"
        };
        if mode == 0 && mv.is_some() {
            let chunks = n.div_ceil(GEN_CHUNK);
            let chunks_u32 =
                u32::try_from(chunks).map_err(|_| metal_err(format!("{op}: chunks exceed u32")))?;
            let part_c = self.fresh(chunks)?;
            let scale_buf = self.fresh(1)?;
            self.ktg(
                "ojas_gen_mask_count_partial",
                chunks,
                1,
                GEN_THREADS,
                |bd| {
                    bind(bd, mv.as_ref().unwrap_or(&xv), 0);
                    bind(bd, &part_c, 1);
                    bind_st(bd, &st, 2);
                    set_u32(bd, n_u32, 3);
                },
            )?;
            self.ktg("ojas_gen_mask_scale_finish", 1, 1, GEN_THREADS, |bd| {
                bind(bd, &part_c, 0);
                bind(bd, gv.as_ref().unwrap_or(&xv), 1);
                bind(bd, &scale_buf, 2);
                bind_st(bd, &st, 3);
                set_u32(bd, chunks_u32, 4);
                set_u32(bd, u32::from(gv.is_some()), 5);
            })?;
            self.k1(kernel, n, |bd| {
                bind(bd, &xv, 0);
                bind(bd, &tv, 1);
                bind(bd, pwv.as_ref().unwrap_or(&xv), 2);
                bind(bd, wv.as_ref().unwrap_or(&xv), 3);
                bind(bd, mv.as_ref().unwrap_or(&xv), 4);
                bind(bd, &scale_buf, 5);
                bind(bd, &out, 6);
                bind_st(bd, &st, 7);
                set_u32(bd, n_u32, 8);
                set_u32(bd, pw_len, 9);
                set_u32(bd, has_w, 10);
                set_u32(bd, has_m, 11);
                set_u32(bd, 1u32, 12);
                set_f32(bd, 1.0f32, 13);
            })?;
        } else {
            let scale = if mode == 0 {
                (1.0f64 / n as f64) as f32
            } else {
                1.0f32
            };
            let grad_mode = match (mode, gv.is_some()) {
                (_, false) => 0u32,
                (2, true) => 2u32,
                (_, true) => 1u32,
            };
            self.k1(kernel, n, |bd| {
                bind(bd, &xv, 0);
                bind(bd, &tv, 1);
                bind(bd, pwv.as_ref().unwrap_or(&xv), 2);
                bind(bd, wv.as_ref().unwrap_or(&xv), 3);
                bind(bd, mv.as_ref().unwrap_or(&xv), 4);
                bind(bd, gv.as_ref().unwrap_or(&xv), 5);
                bind(bd, &out, 6);
                bind_st(bd, &st, 7);
                set_u32(bd, n_u32, 8);
                set_u32(bd, pw_len, 9);
                set_u32(bd, has_w, 10);
                set_u32(bd, has_m, 11);
                set_u32(bd, grad_mode, 12);
                set_f32(bd, scale, 13);
            })?;
        }
        Ok(self.keep(vec![out]))
    }

    /// `concat`: one `ojas_concat_part` per input, each writing its rows
    /// into the output at its offset along the axis. Each input is scanned
    /// by its kernel.
    fn concat(&mut self, xs: &[Arg], outer: u32, inner: u32, axis_lens: &[u32]) -> Res<Reply> {
        const OP: &str = "concat";
        if xs.is_empty() || xs.len() != axis_lens.len() || outer == 0 || inner == 0 {
            return Err(metal_err(format!("{OP}: no inputs or a zero extent")));
        }
        let axis_total = axis_lens
            .iter()
            .try_fold(0u32, |acc, &l| acc.checked_add(l))
            .ok_or_else(|| metal_err(format!("{OP}: summed axis overflows")))?;
        let row_out = axis_total
            .checked_mul(inner)
            .ok_or_else(|| metal_err(format!("{OP}: output row overflows")))?;
        let total = (outer as usize)
            .checked_mul(row_out as usize)
            .ok_or_else(|| metal_err(format!("{OP}: output extent overflows")))?;
        let views = xs.iter().map(|a| self.view(*a)).collect::<Res<Vec<V>>>()?;
        let mut offset = 0u32;
        for (v, &len) in views.iter().zip(axis_lens) {
            let row_in = len
                .checked_mul(inner)
                .ok_or_else(|| metal_err(format!("{OP}: input row overflows")))?;
            if len == 0 || v.n != outer as usize * row_in as usize {
                return Err(metal_err(format!(
                    "{OP}: an input of {} values is not {outer} rows of {row_in}",
                    v.n
                )));
            }
        }
        let y = self.fresh(total)?;
        let st = self.status(OP)?;
        for (v, &len) in views.iter().zip(axis_lens) {
            let row_in = len * inner;
            let n = u32_of(v.n)?;
            self.k1("ojas_concat_part", v.n, |b| {
                bind(b, v, 0);
                bind(b, &y, 1);
                set_u32(b, n, 2);
                set_u32(b, row_in, 3);
                set_u32(b, row_out, 4);
                set_u32(b, offset, 5);
                bind_st(b, &st, 6);
            })?;
            offset += row_in;
        }
        Ok(self.keep(vec![y]))
    }

    /// `slice`: the whole input is scanned (the CPU refuses a non-finite value
    /// wherever it sits), then `ojas_slice` copies the rows.
    fn slice(
        &mut self,
        [x]: [Arg; 1],
        [outer, inner, axis_len, start, len]: [u32; 5],
    ) -> Res<Reply> {
        const OP: &str = "slice";
        let xv = self.view(x)?;
        let row_out = len
            .checked_mul(inner)
            .ok_or_else(|| metal_err(format!("{OP}: output row overflows")))?;
        let row_in = axis_len
            .checked_mul(inner)
            .ok_or_else(|| metal_err(format!("{OP}: input row overflows")))?;
        let offset = start
            .checked_mul(inner)
            .ok_or_else(|| metal_err(format!("{OP}: offset overflows")))?;
        let total = (outer as usize)
            .checked_mul(row_out as usize)
            .ok_or_else(|| metal_err(format!("{OP}: output extent overflows")))?;
        if len == 0
            || u64::from(start) + u64::from(len) > u64::from(axis_len)
            || xv.n != outer as usize * row_in as usize
        {
            return Err(metal_err(format!(
                "{OP}: rows {start}..+{len} of {axis_len} do not fit {} values",
                xv.n
            )));
        }
        let n = u32_of(total)?;
        let y = self.fresh(total)?;
        let st = self.status(OP)?;
        self.check(&st, &xv, ST_IN)?;
        self.k1("ojas_slice", total, |b| {
            bind(b, &xv, 0);
            bind(b, &y, 1);
            set_u32(b, n, 2);
            set_u32(b, row_out, 3);
            set_u32(b, row_in, 4);
            set_u32(b, offset, 5);
        })?;
        Ok(self.keep(vec![y]))
    }

    /// `fill`: every word of a fresh `bytes`-byte buffer is `word`. The
    /// buffer is a whole number of words; a bf16 tensor of odd length ends in
    /// a half that is padding.
    fn fill(&mut self, bytes: usize, word: u32) -> Res<Reply> {
        let words = bytes.div_ceil(4);
        let n = u32_of(words)?;
        let buf = self.alloc(
            words
                .checked_mul(4)
                .ok_or_else(|| metal_err("fill size overflows"))?
                .max(4),
        )?;
        let y = V {
            buf,
            off: 0,
            n: words,
        };
        self.k1("ojas_fill_words", words, |b| {
            bind(b, &y, 0);
            set_u32(b, n, 1);
            set_u32(b, word, 2);
        })?;
        Ok(self.adopt(y.buf, bytes))
    }

    /// Bilinear resample on `ojas_bilinear`. The whole input is scanned
    /// (as the CPU refuses a non-finite value wherever it sits, including a
    /// pixel no output samples), the kernel checks the output.
    fn bilinear(&mut self, x: Arg, g: BilinearGeom) -> Res<Reply> {
        const OP: &str = "interpolate_bilinear_forward";
        let xv = self.view(x)?;
        let in_n = (g.planes as usize)
            .checked_mul(g.h as usize)
            .and_then(|n| n.checked_mul(g.w as usize));
        let out_n = (g.planes as usize)
            .checked_mul(g.oh as usize)
            .and_then(|n| n.checked_mul(g.ow as usize))
            .ok_or_else(|| metal_err(format!("{OP}: output extent overflows")))?;
        if in_n != Some(xv.n) || g.h == 0 || g.w == 0 || g.oh == 0 || g.ow == 0 {
            return Err(metal_err(format!(
                "{OP}: the buffer does not hold {} planes of [{}, {}]",
                g.planes, g.h, g.w
            )));
        }
        let out_u = u32_of(out_n)?;
        let y = self.fresh(out_n)?;
        let st = self.status(OP)?;
        self.check(&st, &xv, ST_IN)?;
        let align_flags = u32::from(g.align_corners) | if self.bf16_accum() { 2 } else { 0 };
        self.k1("ojas_bilinear", out_n, |b| {
            bind(b, &xv, 0);
            bind(b, &y, 1);
            set_u32(b, out_u, 2);
            set_u32(b, g.h, 3);
            set_u32(b, g.w, 4);
            set_u32(b, g.oh, 5);
            set_u32(b, g.ow, 6);
            set_f32(b, g.scale_y, 7);
            set_f32(b, g.scale_x, 8);
            set_u32(b, align_flags, 9);
            bind_st(b, &st, 10);
        })?;
        Ok(self.keep(vec![y]))
    }

    /// A transposed convolution whose kernel equals its stride, as GEMM: the
    /// input is permuted to `[n h w, c]`, tessl's exact-f32 NN GEMM takes it
    /// by the `[c, o kh kw]` weight, and `ojas_convt_nchw` places each
    /// product value at its output pixel and adds the bias last. Scans and
    /// faults as [`Self::conv2d`].
    fn conv_transpose2d(
        &mut self,
        op: &'static str,
        [x, w]: [Arg; 2],
        bias: Option<Arg>,
        g: ConvGeom,
    ) -> Res<Reply> {
        let xv = self.view(x)?;
        let wv = self.view(w)?;
        let bv = bias.map(|a| self.view(a)).transpose()?;
        let big = |dims: &[u32]| -> Res<usize> {
            dims.iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
                .ok_or_else(|| metal_err(format!("{op}: convolution extent overflows")))
        };
        let [kh, kw] = g.kernel;
        let rows = big(&[g.batch, g.h, g.w])?;
        let okk = big(&[g.o, kh, kw])?;
        let out_n = big(&[g.batch, g.o, g.oh, g.ow])?;
        let out_c = g.o as usize;
        if g.oh != g.h * kh
            || g.ow != g.w * kw
            || xv.n != big(&[g.batch, g.c, g.h, g.w])?
            || wv.n != big(&[g.c])? * okk
            || bv.as_ref().is_some_and(|b| b.n != out_c)
        {
            return Err(metal_err(format!(
                "{op}: buffers do not hold a [{}, {}, {}, {}] input, a [{}, {}, {kh}, {kw}] weight and the bias asked for",
                g.batch, g.c, g.h, g.w, g.c, g.o
            )));
        }
        let out_u = u32_of(out_n)?;
        let (xp_n, prod_n) = (big(&[g.batch, g.h, g.w, g.c])?, rows * okk);
        let xp = self.fresh(xp_n)?;
        let prod = self.fresh(prod_n)?;
        let y = self.fresh(out_n)?;
        let st = self.status(op)?;
        self.check(&st, &xv, ST_IN)?;
        self.check_operand(&st, w, &wv, ST_IN)?;
        if let (Some(a), Some(b)) = (bias, bv.as_ref()) {
            self.check_operand(&st, a, b, ST_IN)?;
        }
        // NCHW -> [n, h, w, c] reads the input at (c h w, w, 1, h w).
        let (c, h, wd) = (g.c, g.h, g.w);
        self.permute_into(
            &xv,
            &xp,
            4,
            &[g.batch, h, wd, c],
            &[c * h * wd, wd, 1, h * wd],
            &st,
        )?;
        self.gemm_nn(Lane::ExactF32, &xp, &wv, &prod, rows, g.c as usize, okk)?;
        // Bound even when the kernel does not read it: every declared
        // argument is set.
        let bias_buf = bv.as_ref().unwrap_or(&xv);
        let has_bias = u32::from(bv.is_some()) | if self.bf16_accum() { 2 } else { 0 };
        self.k1("ojas_convt_nchw", out_n, |b| {
            bind(b, &prod, 0);
            bind(b, bias_buf, 1);
            bind(b, &y, 2);
            set_u32(b, out_u, 3);
            for (i, v) in [g.o, g.h, g.w, kh, kw, has_bias].into_iter().enumerate() {
                set_u32(b, v, 4 + i);
            }
        })?;
        self.check(&st, &y, ST_OUT)?;
        Ok(self.keep(vec![y]))
    }

    /// The tiled backward in `ojas_backend.metal`, from the forward's output
    /// and log-sum-exp: `dr` forms each query row's `Dr = dO · O`, `dq`
    /// walks key blocks per query block, and `dkv` walks query blocks (of
    /// every query plane sharing the KV plane) per key block. Three
    /// dispatches, no T x T buffer, no expanded K or V, no wait.
    fn sdpa_bwd(&mut self, args: [Arg; 6], g: SdpaGeom) -> Res<Reply> {
        const OP: &str = "causal_sdpa_backward";
        let width = Self::attn_bwd_width(g.d)?;
        let scale = sdpa_scale(g.d)?;
        attn_plane_fits(OP, g.t, g.d)?;
        let [q, k, v, o, lse, gy] = args;
        let (qv, kv, vv) = (
            self.attn_in_view(q, g.bf16_native)?,
            self.attn_in_view(k, g.bf16_native)?,
            self.attn_in_view(v, g.bf16_native)?,
        );
        let (ov, lv, gv) = (
            self.view(o)?,
            self.view(lse)?,
            self.attn_in_view(gy, g.bf16_native)?,
        );
        Self::sdpa_views(OP, &g, &[&qv, &ov, &gv], &[&kv, &vv], &[&lv])?;
        let rows = g.bh as usize * g.t as usize;
        let dvec = self.fresh(rows)?;
        let dq = self.fresh(qv.n)?;
        let dk = self.fresh(kv.n)?;
        let dv = self.fresh(vv.n)?;
        let st = self.status(OP)?;
        for (a, x) in [(q, &qv), (k, &kv), (v, &vv)] {
            self.check_attn_operand(&st, a, x, g.bf16_native, ST_IN)?;
        }
        if qv.n == 0 {
            self.check_operand(&st, o, &ov, ST_IN)?;
            self.check_operand(&st, lse, &lv, ST_IN)?;
            self.check_attn_operand(&st, gy, &gv, g.bf16_native, ST_IN)?;
        }
        if qv.n > 0 {
            let rows_u32 = u32_of(rows)?;
            let d_flag = g.d | if self.bf16_accum() { 0x8000_0000 } else { 0 };
            let bwd_fc = [(4, u32::from(g.bf16_native))];
            self.ktg_fc(
                "ojas_attn_bwd_dr",
                &bwd_fc,
                rows.div_ceil(ATTN_THREADS / 32),
                1,
                ATTN_THREADS,
                |b| {
                    bind(b, &gv, 0);
                    bind(b, &ov, 1);
                    bind(b, &dvec, 2);
                    set_u32(b, rows_u32, 3);
                    set_u32(b, d_flag, 4);
                    bind(b, &lv, 5);
                    bind_st(b, &st, 6);
                },
            )?;
            let groups = (g.t as usize).div_ceil(ATTN_ROWS);
            let inputs = |b: &mut Binder<'_>| {
                bind(b, &qv, 0);
                bind(b, &kv, 1);
                bind(b, &vv, 2);
                bind(b, &gv, 3);
                bind(b, &lv, 4);
                bind(b, &dvec, 5);
            };
            let threads = if width == ATTN_WIDE_WIDTH {
                ATTN_WIDE_THREADS
            } else {
                ATTN_THREADS
            };
            self.ktg_fc(
                &format!("ojas_attn_bwd_dq_d{width}"),
                &bwd_fc,
                groups,
                g.bh as usize,
                threads,
                |b| {
                    inputs(b);
                    bind(b, &dq, 6);
                    set_u32(b, g.t, 7);
                    set_u32(b, d_flag, 8);
                    set_u32(b, g.rep, 9);
                    set_u32(b, g.window, 10);
                    set_f32(b, scale, 11);
                },
            )?;
            if width == ATTN_WIDE_WIDTH {
                self.ktg_fc(
                    &format!("ojas_attn_bwd_dk_d{width}"),
                    &bwd_fc,
                    groups,
                    (g.bh / g.rep) as usize,
                    threads,
                    |b| {
                        inputs(b);
                        bind(b, &dk, 6);
                        set_u32(b, g.t, 7);
                        set_u32(b, d_flag, 8);
                        set_u32(b, g.rep, 9);
                        set_u32(b, g.window, 10);
                        set_f32(b, scale, 11);
                    },
                )?;
                self.ktg_fc(
                    &format!("ojas_attn_bwd_dv_d{width}"),
                    &bwd_fc,
                    groups,
                    (g.bh / g.rep) as usize,
                    threads,
                    |b| {
                        inputs(b);
                        bind(b, &dv, 6);
                        set_u32(b, g.t, 7);
                        set_u32(b, d_flag, 8);
                        set_u32(b, g.rep, 9);
                        set_u32(b, g.window, 10);
                        set_f32(b, scale, 11);
                    },
                )?;
            } else {
                self.ktg_fc(
                    &format!("ojas_attn_bwd_dkv_d{width}"),
                    &bwd_fc,
                    groups,
                    (g.bh / g.rep) as usize,
                    threads,
                    |b| {
                        inputs(b);
                        bind(b, &dk, 6);
                        bind(b, &dv, 7);
                        set_u32(b, g.t, 8);
                        set_u32(b, d_flag, 9);
                        set_u32(b, g.rep, 10);
                        set_u32(b, g.window, 11);
                        set_f32(b, scale, 12);
                    },
                )?;
            }
        }
        for x in [&dq, &dk, &dv] {
            self.check(&st, x, ST_OUT)?;
        }
        Ok(self.keep(vec![dq, dk, dv]))
    }

    /// `pre = x @ W^T` is a tessl GEMM; the sigmoid, its backward and the
    /// bias sum are this crate's gate kernels. A saving forward also writes
    /// the sigmoid `[rows, heads]`; a saved backward reads it in place of
    /// forming `pre` and reading `bias`. `dims` is rows, d_model, heads,
    /// head_dim.
    fn gate(
        &mut self,
        x: Arg,
        w: Arg,
        bias: Arg,
        attn: Arg,
        mode: GateMode,
        dims: [u32; 4],
    ) -> Res<Reply> {
        let [rows, din, heads, dh] = dims;
        let (gy, saved) = match mode {
            GateMode::Forward | GateMode::ForwardSaving => (None, None),
            GateMode::Backward(gy) => (Some(gy), None),
            GateMode::BackwardSaved(gy, scales) => (Some(gy), Some(scales)),
        };
        let op = if gy.is_some() {
            "per_head_sigmoid_gate_backward"
        } else {
            "per_head_sigmoid_gate_forward"
        };
        let (xv, wv, bv, av) = (
            self.view(x)?,
            self.view(w)?,
            self.view(bias)?,
            self.view(attn)?,
        );
        let gv = gy.map(|g| self.view(g)).transpose()?;
        let sv = saved.map(|s| self.view(s)).transpose()?;
        let (r, di, h) = (rows as usize, din as usize, heads as usize);
        if sv.as_ref().is_some_and(|s| s.n != r * h) {
            return Err(metal_err(format!(
                "{op}: saved scales hold a different count than rows * heads"
            )));
        }
        let units = u32_of(r * h)?;
        let plane = u32_of(av.n)?;
        let st = self.status(op)?;
        // `x` and `w` are read only by tessl GEMMs, so they keep standalone
        // checks in both directions. The forward and backward kernels check
        // `bias`, `attn`, `gy`, `pre` (or the saved scale), `out`, `d_attn`
        // and `d_bias` themselves (every row reads every head's bias, and an
        // empty operand was refused).
        self.check(&st, &xv, ST_IN)?;
        self.check(&st, &wv, ST_IN)?;
        // The saved backward never reads `bias`, but a non-finite bias is
        // the same refusal it is for the recomputing one and the CPU.
        if sv.is_some() {
            self.check(&st, &bv, ST_IN)?;
        }
        let x_w_t = if self.bf16_accum() {
            None
        } else {
            Some((self.mat(&xv, r, di)?, self.mat(&wv, h, di)?))
        };
        let pre = if sv.is_some() {
            None
        } else {
            let pre = self.fresh(r * h)?;
            if let Some((x_t, w_t)) = &x_w_t {
                self.gemm_lane(Lane::ExactF32)
                    .nt(x_t, w_t, &self.tt(&pre, &[r, h])?)
                    .map_err(metal_err)?;
            } else {
                self.gemm_nt(Lane::Bf16Accum, &xv, &wv, &pre, r, di, h)?;
            }
            Some(pre)
        };
        let Some(g) = gv else {
            let pre = pre.ok_or_else(|| metal_err(format!("{op}: forward without logits")))?;
            let out = self.fresh(av.n)?;
            self.k2("ojas_per_head_gate_fwd", dh as usize, r * h, |b| {
                bind(b, &av, 0);
                bind(b, &pre, 1);
                bind(b, &bv, 2);
                bind(b, &out, 3);
                set_u32(b, rows, 4);
                set_u32(b, heads, 5);
                set_u32(b, dh, 6);
                set_u32(b, plane, 7);
                set_u32(b, units, 8);
                set_u32(b, heads, 9);
                set_u32(b, plane, 10);
                bind_st(b, &st, 11);
            })?;
            if !matches!(mode, GateMode::ForwardSaving) {
                return Ok(self.keep(vec![out]));
            }
            let scale = self.fresh(r * h)?;
            self.k1("ojas_per_head_gate_scale", r * h, |b| {
                bind(b, &pre, 0);
                bind(b, &bv, 1);
                bind(b, &scale, 2);
                set_u32(b, rows, 3);
                set_u32(b, heads, 4);
                set_u32(b, units, 5);
                set_u32(b, heads, 6);
            })?;
            return Ok(self.keep(vec![out, scale]));
        };
        let d_attn = self.fresh(av.n)?;
        let d_pre = self.fresh(r * h)?;
        let d_bias = self.fresh(h)?;
        let gx = self.fresh(r * di)?;
        let gw = self.fresh(h * di)?;
        let heads_flag = heads | if self.bf16_accum() { 0x8000_0000 } else { 0 };
        match (&pre, &sv) {
            (_, Some(scale)) => self.k1("ojas_per_head_gate_bwd_saved", r * h, |b| {
                bind(b, &av, 0);
                bind(b, scale, 1);
                bind(b, &g, 2);
                bind(b, &d_attn, 3);
                bind(b, &d_pre, 4);
                set_u32(b, rows, 5);
                set_u32(b, heads_flag, 6);
                set_u32(b, dh, 7);
                set_u32(b, plane, 8);
                set_u32(b, units, 9);
                bind_st(b, &st, 10);
            })?,
            (Some(pre), None) => self.k1("ojas_per_head_gate_bwd", r * h, |b| {
                bind(b, &av, 0);
                bind(b, pre, 1);
                bind(b, &bv, 2);
                bind(b, &g, 3);
                bind(b, &d_attn, 4);
                bind(b, &d_pre, 5);
                set_u32(b, rows, 6);
                set_u32(b, heads_flag, 7);
                set_u32(b, dh, 8);
                set_u32(b, plane, 9);
                set_u32(b, units, 10);
                set_u32(b, heads, 11);
                bind_st(b, &st, 12);
            })?,
            (None, None) => return Err(metal_err(format!("{op}: backward without logits"))),
        }
        self.k1("ojas_per_head_gate_dbias", gate_dbias_threads(h)?, |b| {
            bind(b, &d_pre, 0);
            bind(b, &d_bias, 1);
            set_u32(b, rows, 2);
            set_u32(b, heads_flag, 3);
            set_u32(b, units, 4);
            set_u32(b, heads, 5);
            bind_st(b, &st, 6);
        })?;
        if let Some((x_t, w_t)) = &x_w_t {
            let dp_t = self.tt(&d_pre, &[r, h])?;
            GemmOperands::ExactF32
                .nn(&dp_t, w_t, &self.tt(&gx, &[r, di])?)
                .map_err(metal_err)?;
            GemmOperands::ExactF32
                .tn(&dp_t, x_t, &self.tt(&gw, &[h, di])?)
                .map_err(metal_err)?;
        } else {
            self.gemm_nn(Lane::Bf16Accum, &d_pre, &wv, &gx, r, h, di)?;
            self.gemm_tn(Lane::Bf16Accum, &d_pre, &xv, &gw, h, r, di)?;
        }
        self.check(&st, &gx, ST_OUT)?;
        self.check(&st, &gw, ST_OUT)?;
        Ok(self.keep(vec![gx, gw, d_bias, d_attn]))
    }

    fn vres(&mut self, v: Arg, v0: Arg, lam: Arg, gy: Option<Arg>) -> Res<Reply> {
        let op = if gy.is_some() {
            "value_residual_blend_backward"
        } else {
            "value_residual_blend_forward"
        };
        let (vv, v0v, lv) = (self.view(v)?, self.view(v0)?, self.view(lam)?);
        let gv = gy.map(|g| self.view(g)).transpose()?;
        let n = u32_of(vv.n)?;
        let st = self.status(op)?;
        // The kernels check `v`, `v0`, `gy` and their full-size outputs
        // themselves; `lambda` (one value) and its gradient keep their passes.
        self.check(&st, &lv, ST_IN)?;
        let Some(g) = gv else {
            let y = self.fresh(vv.n)?;
            self.k1("ojas_vres_fwd", vv.n, |b| {
                bind(b, &vv, 0);
                bind(b, &v0v, 1);
                bind(b, &lv, 2);
                bind(b, &y, 3);
                set_u32(b, n, 4);
                bind_st(b, &st, 5);
            })?;
            return Ok(self.keep(vec![y]));
        };
        let gvv = self.fresh(vv.n)?;
        let gv0 = self.fresh(vv.n)?;
        let terms = self.fresh(vv.n)?;
        let sum = self.fresh(1)?;
        let glam = self.fresh(1)?;
        self.k1("ojas_vres_bwd", vv.n, |b| {
            bind(b, &vv, 0);
            bind(b, &v0v, 1);
            bind(b, &lv, 2);
            bind(b, &g, 3);
            bind(b, &gvv, 4);
            bind(b, &gv0, 5);
            bind(b, &terms, 6);
            set_u32(b, n, 7);
            bind_st(b, &st, 8);
        })?;
        self.reduce(&terms, 0, None, &sum.buf, 0)?;
        self.k1("ojas_vres_lambda", 1, |b| {
            bind(b, &sum, 0);
            bind(b, &lv, 1);
            bind(b, &glam, 2);
        })?;
        self.check(&st, &glam, ST_OUT)?;
        Ok(self.keep(vec![gvv, gv0, glam]))
    }

    /// The gated delta rule's operand views and tessl dims. tessl's kernels
    /// scan nothing, so every operand is checked into `ST_IN` and every
    /// output into `ST_OUT`, as the GEMM ops are.
    fn gdn_views(&self, x: &GdnArgs) -> Res<(GdnTrainDims, [V; 5], Option<V>)> {
        let dims = GdnTrainDims {
            batch: x.batch,
            seq: x.seq,
            heads: x.heads,
            v_dim: x.v_dim,
        };
        let views = [
            self.view(x.q)?,
            self.view(x.k)?,
            self.view(x.v)?,
            self.view(x.g)?,
            self.view(x.beta)?,
        ];
        let s0 = x.s0.map(|a| self.view(a)).transpose()?;
        Ok((dims, views, s0))
    }

    /// `[B, T, H]`, `[B, T, H, 128]`, `[B, T, H, Dv]`, `[B, H, 128, Dv]`.
    fn gdn_shapes(d: &GdnTrainDims) -> ([usize; 3], [usize; 4], [usize; 4], [usize; 4]) {
        let (b, t, h, dv) = (
            d.batch as usize,
            d.seq as usize,
            d.heads as usize,
            d.v_dim as usize,
        );
        let dk = GDN_TRAIN_DK as usize;
        ([b, t, h], [b, t, h, dk], [b, t, h, dv], [b, h, dk, dv])
    }

    fn gdn(&mut self, x: GdnArgs) -> Res<Reply> {
        const OP: &str = "chunked_gdn_forward";
        let (dims, [q, k, v, g, beta], s0) = self.gdn_views(&x)?;
        let (tok, key, val, state) = Self::gdn_shapes(&dims);
        let o = self.fresh(val.iter().product())?;
        let fin = self.fresh(state.iter().product())?;
        let ckpt = self.fresh(dims.checkpoint_shape().iter().product())?;
        let st = self.status(OP)?;
        for input in [&q, &k, &v, &g, &beta].into_iter().chain(s0.as_ref()) {
            self.check(&st, input, ST_IN)?;
        }
        let s0_t = s0.as_ref().map(|s| self.tt(s, &state)).transpose()?;
        gdn_train_forward(
            &self.rt,
            dims,
            GdnTrainInputs {
                q: &self.tt(&q, &key)?,
                k: &self.tt(&k, &key)?,
                v: &self.tt(&v, &val)?,
                g: &self.tt(&g, &tok)?,
                beta: &self.tt(&beta, &tok)?,
                s0: s0_t.as_ref(),
            },
            &self.tt(&o, &val)?,
            Some(&self.tt(&fin, &state)?),
            &self.tt(&ckpt, &dims.checkpoint_shape())?,
        )
        .map_err(metal_err)?;
        for out in [&o, &fin, &ckpt] {
            self.check(&st, out, ST_OUT)?;
        }
        Ok(self.keep(vec![o, fin, ckpt]))
    }

    fn gdn_bwd(&mut self, x: GdnArgs, ckpt: Arg, d_o: Arg, d_fin: Option<Arg>) -> Res<Reply> {
        const OP: &str = "chunked_gdn_backward";
        let (dims, [q, k, v, g, beta], s0) = self.gdn_views(&x)?;
        let (ckv, dov) = (self.view(ckpt)?, self.view(d_o)?);
        let dfv = d_fin.map(|a| self.view(a)).transpose()?;
        let ws_bytes = GdnTrainWorkspace::bytes_for(dims);
        if x.ws_elems.checked_mul(4) != Some(ws_bytes) {
            return Err(metal_err(format!(
                "{OP}: the backend charged {} workspace values; tessl needs {ws_bytes} bytes",
                x.ws_elems
            )));
        }
        let (tok, key, val, state) = Self::gdn_shapes(&dims);
        let n = |s: &[usize]| s.iter().product::<usize>();
        let (dq, dk, dv) = (
            self.fresh(n(&key))?,
            self.fresh(n(&key))?,
            self.fresh(n(&val))?,
        );
        let (dg, dbeta) = (self.fresh(n(&tok))?, self.fresh(n(&tok))?);
        let ds0 = s0.as_ref().map(|_| self.fresh(n(&state))).transpose()?;
        let ws = self.gdn_workspace(dims)?;
        let st = self.status(OP)?;
        let inputs = [&q, &k, &v, &g, &beta, &ckv, &dov];
        for input in inputs.into_iter().chain(s0.as_ref()).chain(dfv.as_ref()) {
            self.check(&st, input, ST_IN)?;
        }
        let s0_t = s0.as_ref().map(|s| self.tt(s, &state)).transpose()?;
        let df_t = dfv.as_ref().map(|s| self.tt(s, &state)).transpose()?;
        let ds0_t = ds0.as_ref().map(|s| self.tt(s, &state)).transpose()?;
        gdn_train_backward(
            &self.rt,
            dims,
            GdnTrainInputs {
                q: &self.tt(&q, &key)?,
                k: &self.tt(&k, &key)?,
                v: &self.tt(&v, &val)?,
                g: &self.tt(&g, &tok)?,
                beta: &self.tt(&beta, &tok)?,
                s0: s0_t.as_ref(),
            },
            &self.tt(&ckv, &dims.checkpoint_shape())?,
            &self.tt(&dov, &val)?,
            df_t.as_ref(),
            &ws,
            GdnTrainGrads {
                dq: &self.tt(&dq, &key)?,
                dk: &self.tt(&dk, &key)?,
                dv: &self.tt(&dv, &val)?,
                dg: &self.tt(&dg, &tok)?,
                dbeta: &self.tt(&dbeta, &tok)?,
                ds0: ds0_t.as_ref(),
            },
        )
        .map_err(metal_err)?;
        let mut outs = vec![dq, dk, dv, dg, dbeta];
        outs.extend(ds0);
        for out in &outs {
            self.check(&st, out, ST_OUT)?;
        }
        Ok(self.keep(outs))
    }

    /// The views of `args`, each at offset 0 of its own buffer: tessl's
    /// row-local kernels take a buffer and a column window, not a byte
    /// offset, so a view that does not start its buffer ([`ReadAs::Whole`])
    /// is copied first, into memory the backend charged as scratch.
    fn wholes<const N: usize>(&self, args: [Arg; N]) -> Res<[V; N]> {
        let mut out = Vec::with_capacity(N);
        for a in args {
            let v = self.view(a)?;
            if a.copied(ReadAs::Whole) {
                let dst = self.fresh(v.n)?;
                self.copy(&v, &dst)?;
                out.push(dst);
            } else {
                out.push(v);
            }
        }
        out.try_into()
            .map_err(|_| metal_err("operand count changed"))
    }

    /// Weight-gradient scratch of `need` values, refused unless the backend
    /// charged exactly that many.
    fn part(&self, op: &'static str, charged: usize, need: usize) -> Res<V> {
        if charged != need {
            return Err(metal_err(format!(
                "{op}: the backend charged {charged} scratch values; tessl needs {need}"
            )));
        }
        self.fresh(need)
    }

    /// tessl's `qwen35::conv1d_silu` from a zero state. It scans nothing,
    /// so the operands and the output are checked here.
    fn conv1d(&mut self, x: Arg, w: Arg, g: Conv1dGeom) -> Res<Reply> {
        const OP: &str = "causal_conv1d_silu_forward";
        let [xv, wv] = self.wholes([x, w])?;
        let y = self.fresh(xv.n)?;
        let st = self.status(OP)?;
        for v in [&xv, &wv] {
            self.check(&st, v, ST_IN)?;
        }
        if self.bf16_accum() {
            self.k1("ojas_conv1d_silu_fwd", xv.n, |b| {
                bind(b, &xv, 0);
                bind(b, &wv, 1);
                bind(b, &y, 2);
                set_u32(b, g.batch, 3);
                set_u32(b, g.seq, 4);
                set_u32(b, g.channels, 5);
                set_u32(b, g.width, 6);
            })?;
        } else {
            conv1d_silu(
                &self.rt,
                Cols::dense(&xv.buf, g.channels),
                &wv.buf,
                g.width,
                StateIn::Zero,
                &y.buf,
                None,
                g.batch,
                g.seq,
                g.channels,
            )
            .map_err(metal_err)?;
        }
        self.check(&st, &y, ST_OUT)?;
        Ok(self.keep(vec![y]))
    }

    fn conv1d_bwd(&mut self, args: [Arg; 3], g: Conv1dGeom, part: usize) -> Res<Reply> {
        const OP: &str = "causal_conv1d_silu_backward";
        let [xv, wv, gv] = self.wholes(args)?;
        let need = conv1d_silu_bwd_part_len(g.batch, g.seq, g.channels, g.width);
        let scratch = self.part(OP, part, need)?;
        let (dx, dw) = (self.fresh(xv.n)?, self.fresh(wv.n)?);
        let st = self.status(OP)?;
        for v in [&xv, &wv, &gv] {
            self.check(&st, v, ST_IN)?;
        }
        if self.bf16_accum() {
            let chunks = (g.batch * g.seq).div_ceil(CONV1D_BWD_ROWS as u32);
            let dk = g.channels * g.width;
            self.k1("ojas_conv1d_silu_bwd_dx", xv.n, |b| {
                bind(b, &xv, 0);
                bind(b, &wv, 1);
                bind(b, &gv, 2);
                bind(b, &dx, 3);
                set_u32(b, g.batch, 4);
                set_u32(b, g.seq, 5);
                set_u32(b, g.channels, 6);
                set_u32(b, g.width, 7);
            })?;
            self.k2(
                "ojas_conv1d_silu_bwd_dw",
                dk as usize,
                chunks as usize,
                |b| {
                    bind(b, &xv, 0);
                    bind(b, &wv, 1);
                    bind(b, &gv, 2);
                    bind(b, &scratch, 3);
                    set_u32(b, g.batch, 4);
                    set_u32(b, g.seq, 5);
                    set_u32(b, g.channels, 6);
                    set_u32(b, g.width, 7);
                },
            )?;
            self.k1("ojas_rms_bwd_w_sum", dk as usize, |b| {
                bind(b, &scratch, 0);
                bind(b, &dw, 1);
                set_u32(b, chunks, 2);
                set_u32(b, dk, 3);
                bind_st(b, &st, 4);
                set_u32(b, 1, 5);
            })?;
        } else {
            conv1d_silu_bwd(
                &self.rt,
                Cols::dense(&xv.buf, g.channels),
                &wv.buf,
                g.width,
                Cols::dense(&gv.buf, g.channels),
                Cols::dense(&dx.buf, g.channels),
                &dw.buf,
                &scratch.buf,
                g.batch,
                g.seq,
                g.channels,
            )
            .map_err(metal_err)?;
        }
        for v in [&dx, &dw] {
            self.check(&st, v, ST_OUT)?;
        }
        Ok(self.keep(vec![dx, dw]))
    }

    /// tessl's `qwen35::gated_rms_norm` with one head per row: its `heads`
    /// is 1 and its `dim` the row.
    fn gated_rms(
        &mut self,
        args: [Arg; 3],
        [rows, dim]: [u32; 2],
        eps: f32,
        bf16: bool,
    ) -> Res<Reply> {
        const OP: &str = "gated_rms_norm_forward";
        if bf16 {
            let [x, z, w] = args;
            let (xv, zv, wv) = (self.half_view(x)?, self.half_view(z)?, self.half_view(w)?);
            let y = self.fresh_bf16(xv.n)?;
            let st = self.status(OP)?;
            if rows == 0 || dim == 0 {
                for v in [&xv, &zv, &wv] {
                    self.check_half(&st, v, ST_IN)?;
                }
            }
            let (xf, zf, wf) = (u32_of(xv.first)?, u32_of(zv.first)?, u32_of(wv.first)?);
            self.ktg(
                "ojas_gated_rms_fwd_bf16",
                rms_groups(rows),
                1,
                RMS_THREADS,
                |b| {
                    bind_half(b, &xv, 0);
                    set_u32(b, xf, 1);
                    bind_half(b, &zv, 2);
                    set_u32(b, zf, 3);
                    bind_half(b, &wv, 4);
                    set_u32(b, wf, 5);
                    bind(b, &y, 6);
                    bind_st(b, &st, 7);
                    set_u32(b, rows, 8);
                    set_u32(b, dim, 9);
                    set_f32(b, eps, 10);
                },
            )?;
            return Ok(self.keep_bf16(vec![y]));
        }
        let [xv, zv, wv] = self.wholes(args)?;
        let y = self.fresh(xv.n)?;
        let st = self.status(OP)?;
        for v in [&xv, &zv, &wv] {
            self.check(&st, v, ST_IN)?;
        }
        if self.bf16_accum() {
            self.k1("ojas_gated_rms_fwd", rows as usize, |b| {
                bind(b, &xv, 0);
                bind(b, &zv, 1);
                bind(b, &wv, 2);
                bind(b, &y, 3);
                set_u32(b, rows, 4);
                set_u32(b, dim, 5);
                set_f32(b, eps, 6);
            })?;
        } else {
            let out = OutCols {
                cols: Cols::dense(&y.buf, dim),
                dtype: DType::F32,
            };
            gated_rms_norm(
                &self.rt,
                Cols::dense(&xv.buf, dim),
                Cols::dense(&zv.buf, dim),
                &wv.buf,
                out,
                rows,
                1,
                dim,
                eps,
            )
            .map_err(metal_err)?;
        }
        self.check(&st, &y, ST_OUT)?;
        Ok(self.keep(vec![y]))
    }

    fn gated_rms_bwd(
        &mut self,
        args: [Arg; 4],
        [rows, dim]: [u32; 2],
        eps: f32,
        part: usize,
        bf16: bool,
    ) -> Res<Reply> {
        const OP: &str = "gated_rms_norm_backward";
        if bf16 {
            let [x, z, w, gy] = args;
            let (xv, zv, wv, gv) = (
                self.half_view(x)?,
                self.half_view(z)?,
                self.half_view(w)?,
                self.half_view(gy)?,
            );
            let dx = self.fresh_bf16(xv.n)?;
            let dz = self.fresh_bf16(zv.n)?;
            let dw = self.fresh_bf16(wv.n)?;
            let rstd = self.fresh(rows as usize)?;
            let chunks = rms_w_chunks(rows);
            let scratch = self.fresh(chunks as usize * dim as usize)?;
            let st = self.status(OP)?;
            if rows == 0 || dim == 0 {
                for v in [&xv, &zv, &wv, &gv] {
                    self.check_half(&st, v, ST_IN)?;
                }
            }
            let (xf, zf, wf, gf) = (
                u32_of(xv.first)?,
                u32_of(zv.first)?,
                u32_of(wv.first)?,
                u32_of(gv.first)?,
            );
            self.ktg(
                "ojas_gated_rms_bwd_rows_bf16",
                rms_groups(rows),
                1,
                RMS_THREADS,
                |b| {
                    bind_half(b, &xv, 0);
                    set_u32(b, xf, 1);
                    bind_half(b, &zv, 2);
                    set_u32(b, zf, 3);
                    bind_half(b, &wv, 4);
                    set_u32(b, wf, 5);
                    bind_half(b, &gv, 6);
                    set_u32(b, gf, 7);
                    bind(b, &rstd, 8);
                    bind(b, &dx, 9);
                    bind(b, &dz, 10);
                    bind_st(b, &st, 11);
                    set_u32(b, rows, 12);
                    set_u32(b, dim, 13);
                    set_f32(b, eps, 14);
                },
            )?;
            self.k2(
                "ojas_gated_rms_bwd_w_part_bf16",
                dim as usize,
                chunks as usize,
                |b| {
                    bind_half(b, &xv, 0);
                    set_u32(b, xf, 1);
                    bind_half(b, &zv, 2);
                    set_u32(b, zf, 3);
                    bind_half(b, &gv, 4);
                    set_u32(b, gf, 5);
                    bind(b, &rstd, 6);
                    bind(b, &scratch, 7);
                    set_u32(b, rows, 8);
                    set_u32(b, dim, 9);
                },
            )?;
            self.k1("ojas_rms_bwd_w_sum_bf16", dim as usize, |b| {
                bind(b, &scratch, 0);
                bind(b, &dw, 1);
                set_u32(b, chunks, 2);
                set_u32(b, dim, 3);
                bind_st(b, &st, 4);
            })?;
            return Ok(self.keep_bf16(vec![dx, dz, dw]));
        }
        let [xv, zv, wv, gv] = self.wholes(args)?;
        let scratch = self.part(OP, part, gated_rms_norm_bwd_part_len(rows, 1, dim))?;
        let (dx, dz, dw) = (self.fresh(xv.n)?, self.fresh(zv.n)?, self.fresh(wv.n)?);
        let st = self.status(OP)?;
        for v in [&xv, &zv, &wv, &gv] {
            self.check(&st, v, ST_IN)?;
        }
        if self.bf16_accum() {
            let chunks = rows.div_ceil(GATED_RMS_BWD_ROWS as u32);
            self.ktg("ojas_gated_rms_bwd_part", chunks as usize, 1, 256, |b| {
                bind(b, &xv, 0);
                bind(b, &zv, 1);
                bind(b, &wv, 2);
                bind(b, &gv, 3);
                bind(b, &dx, 4);
                bind(b, &dz, 5);
                bind(b, &scratch, 6);
                set_u32(b, rows, 7);
                set_u32(b, dim, 8);
                set_f32(b, eps, 9);
            })?;
            self.k1("ojas_rms_bwd_w_sum", dim as usize, |b| {
                bind(b, &scratch, 0);
                bind(b, &dw, 1);
                set_u32(b, chunks, 2);
                set_u32(b, dim, 3);
                bind_st(b, &st, 4);
                set_u32(b, 1, 5);
            })?;
        } else {
            gated_rms_norm_bwd(
                &self.rt,
                Cols::dense(&xv.buf, dim),
                Cols::dense(&zv.buf, dim),
                &wv.buf,
                Cols::dense(&gv.buf, dim),
                Cols::dense(&dx.buf, dim),
                Cols::dense(&dz.buf, dim),
                &dw.buf,
                &scratch.buf,
                rows,
                1,
                dim,
                eps,
            )
            .map_err(metal_err)?;
        }
        for v in [&dx, &dz, &dw] {
            self.check(&st, v, ST_OUT)?;
        }
        Ok(self.keep(vec![dx, dz, dw]))
    }

    /// No status slot and no finite scan: NaN rounds to a quiet NaN.
    fn round_bf16(&mut self, x: Arg) -> Res<Reply> {
        let xv = self.view(x)?;
        let y = self.fresh(xv.n)?;
        self.round_bf16_into(&xv, &y)?;
        Ok(self.keep(vec![y]))
    }

    /// `x` (a bf16 window: `n` 2-byte elements from byte offset `off`)
    /// widened exactly into a new f32 buffer. No status slot and no finite
    /// scan: a NaN or infinity is carried to the op that reads the copy.
    fn widen_bf16(&mut self, x: Arg) -> Res<Reply> {
        let h = self.half_view(x)?;
        let y = self.fresh(h.n)?;
        self.widen_into(&h, 0, &y)?;
        let reply = self.keep(vec![y]);
        // Decided only now: `fresh` may retry through `recycle`, whose scan can drain a faulted
        // dequant and withdraw the source's mark. A mark read before it would be inherited by a
        // copy nothing could withdraw it from.
        let from_frozen = self.known_clean(x, 2);
        // Widening is exact, so the copy of a window known finite is known
        // finite, and nothing writes it: a matmul over a frozen bf16 weight
        // skips its scan of the copy as it does of the weight. A dequant's output
        // is marked the same way (`dequant_affine`), so the copy of a resident q8
        // weight skips it too.
        if let (true, Reply::Bufs(bufs)) = (from_frozen, &reply) {
            let mut book = self.book.borrow_mut();
            for b in bufs {
                book.clean.insert(
                    b.id,
                    Clean {
                        windows: vec![(0, b.bytes)],
                        from: Some(x.id),
                    },
                );
            }
        }
        Ok(reply)
    }

    fn widen_f16(&mut self, x: Arg) -> Res<Reply> {
        let h = self.half_view(x)?;
        let y = self.fresh(h.n)?;
        let (n, first) = (u32_of(y.n)?, u32_of(h.first)?);
        self.k1("ojas_f16_to_f32", y.n, |b| {
            set_gpu_buf_offset(b, &h.buf, h.base, 0);
            bind(b, &y, 1);
            set_u32(b, n, 2);
            set_u32(b, first, 3);
        })?;
        Ok(self.keep(vec![y]))
    }

    #[allow(clippy::too_many_arguments)]
    fn strided_binary(
        &mut self,
        a: Arg,
        b: Arg,
        geom: &[u32],
        out_elems: usize,
        rank: u32,
        mode: u32,
        flags: u32,
    ) -> Res<Reply> {
        let op = match mode {
            0 => "residual_add_forward",
            1 => "mul_forward",
            2 => "sub_forward",
            _ => "div_forward",
        };
        let abuf = self.buf_of(a.id)?;
        let bbuf = self.buf_of(b.id)?;
        let out = self.fresh(out_elems)?;
        let st = self.status(op)?;
        let n = u32_of(out_elems)?;
        let geom_bytes: Vec<u8> = geom.iter().flat_map(|w| w.to_ne_bytes()).collect();
        let a_off = a.off as u64;
        let b_off = b.off as u64;
        self.k1("ojas_strided_binary", out_elems, |k| {
            set_gpu_buf_offset(k, &abuf, 0, 0);
            set_gpu_buf_offset(k, &bbuf, 0, 1);
            k.bind_bytes(&geom_bytes, 2);
            bind(k, &out, 3);
            set_u32(k, n, 4);
            set_u32(k, rank, 5);
            set_u32(k, mode, 6);
            set_u32(k, flags, 7);
            k.bind_bytes(&a_off.to_ne_bytes(), 8);
            k.bind_bytes(&b_off.to_ne_bytes(), 9);
            bind_st(k, &st, 10);
        })?;
        Ok(self.keep(vec![out]))
    }

    #[allow(clippy::too_many_arguments)]
    fn strided_unary(
        &mut self,
        x: Arg,
        geom: &[u32],
        out_elems: usize,
        rank: u32,
        mode: u32,
        is_f16: u32,
        scalar: f32,
    ) -> Res<Reply> {
        let op = match mode {
            0 => "relu_forward",
            1 => "silu_forward",
            2 => "sigmoid_forward",
            3 => "gelu_erf_forward",
            4 => "gelu_tanh_forward",
            5 => "tanh_forward",
            6 => "scale_forward",
            7 => "pow_forward",
            8 => "sqrt_forward",
            9 => "exp_forward",
            _ => "log_forward",
        };
        let xbuf = self.buf_of(x.id)?;
        let out = self.fresh(out_elems)?;
        let st = self.status(op)?;
        let n = u32_of(out_elems)?;
        let geom_bytes: Vec<u8> = geom.iter().flat_map(|w| w.to_ne_bytes()).collect();
        let x_off = x.off as u64;
        self.k1("ojas_strided_unary", out_elems, |k| {
            set_gpu_buf_offset(k, &xbuf, 0, 0);
            k.bind_bytes(&geom_bytes, 1);
            bind(k, &out, 2);
            set_u32(k, n, 3);
            set_u32(k, rank, 4);
            set_u32(k, mode, 5);
            set_u32(k, is_f16, 6);
            k.bind_bytes(&x_off.to_ne_bytes(), 7);
            set_f32(k, scalar, 8);
            bind_st(k, &st, 9);
        })?;
        Ok(self.keep(vec![out]))
    }

    /// `x` (f32) rounded to bf16 into a new buffer of `n` 2-byte elements,
    /// its size rounded up to whole words. No status slot and no finite
    /// scan, as [`Self::round_bf16`].
    fn narrow_bf16(&mut self, x: Arg) -> Res<Reply> {
        let xv = self.view(x)?;
        let n = u32_of(xv.n)?;
        let bytes =
            xv.n.checked_mul(2)
                .ok_or_else(|| metal_err("allocation size overflows"))?;
        let buf = self.alloc(bytes.next_multiple_of(4))?;
        let y = V {
            buf,
            off: 0,
            n: xv.n,
        };
        self.k1("ojas_f32_to_bf16", xv.n, |b| {
            bind(b, &xv, 0);
            bind(b, &y, 1);
            set_u32(b, n, 2);
        })?;
        let id = self.next_id;
        self.next_id += 1;
        self.bufs.insert(id, y.buf);
        Ok(Reply::Bufs(vec![NewBuf { id, bytes }]))
    }

    /// [`Cmd::FailNextDequant`]'s failure, once, at the step it named.
    #[cfg(test)]
    fn injected_dequant_failure(&self, at: DequantFail) -> Res<()> {
        let mut book = self.book.borrow_mut();
        if book.fail_dequant == Some(at) {
            book.fail_dequant = None;
            return Err(metal_err(format!("injected dequant failure at {at:?}")));
        }
        Ok(())
    }

    /// A free ring word, for a dequant about to take its status slot. With none free, the pending
    /// dequants are settled first (`Scan::All` reads and frees every word whose entry it drains,
    /// the current command's included, which has taken no entry yet), counted as
    /// [`Wait::FaultRing`]. A failed settle leaves the ring as it was.
    fn take_fault_word(&self) -> Res<usize> {
        if self.book.borrow().free_words.is_empty() {
            #[cfg(test)]
            {
                self.injected_dequant_failure(DequantFail::RingSettle)?;
            }
            self.note_dispatches();
            self.settle(Scan::All, Wait::FaultRing)?;
        }
        self.book
            .borrow_mut()
            .free_words
            .pop()
            .ok_or_else(|| metal_err("the dequant fault ring is still full after a waited commit"))
    }

    /// `dequant_affine_bf16`: tessl's kernel over whole buffers at offset 0 for all supported
    /// group sizes (32, 64, 128, 256), into a new bf16 buffer.
    ///
    /// Order, which matters: the output is allocated (its retries settle only before the current
    /// command), then a ring word is taken, then the one dispatch.
    fn dequant_affine(
        &mut self,
        [packed, scales, biases]: [Arg; 3],
        bits: ojas_core::AffineBits,
        group_size: u32,
        [rows, cols]: [u32; 2],
    ) -> Res<Reply> {
        const OP: &str = "dequant_affine_bf16";
        let (rows_n, cols_n) = (rows as usize, cols as usize);
        // The size arithmetic has one owner: the host's `AffineSpec::geometry`.
        let ojas_core::AffineGeometry {
            groups: groups_per_row,
            words: words_per_row,
        } = ojas_core::AffineSpec::new(bits.bits(), group_size as usize)?
            .geometry(OP, rows_n, cols_n)?;
        let sizes = [
            (packed, 4, rows_n.checked_mul(words_per_row)),
            (scales, 2, rows_n.checked_mul(groups_per_row)),
            (biases, 2, rows_n.checked_mul(groups_per_row)),
        ];
        let mut bufs = Vec::with_capacity(3);
        for (a, elem, want) in sizes {
            let want = want.ok_or_else(|| metal_err(format!("{OP}: size overflows")))?;
            if a.off != 0 || a.n != want {
                return Err(metal_err(format!(
                    "{OP}: operand window ({} elements at byte {}) is not the whole \
                     {want}-element matrix part at offset 0",
                    a.n, a.off
                )));
            }
            let buf = self
                .bufs
                .get(&a.id)
                .ok_or_else(|| metal_err(format!("unknown device buffer {}", a.id)))?;
            if want
                .checked_mul(elem)
                .is_none_or(|bytes| bytes > buf.nbytes())
            {
                return Err(metal_err(format!(
                    "{OP}: device buffer {} of {} bytes is shorter than its {want} elements",
                    a.id,
                    buf.nbytes()
                )));
            }
            bufs.push(buf.clone());
        }
        let elems = rows_n
            .checked_mul(cols_n)
            .ok_or_else(|| metal_err(format!("{OP}: size overflows")))?;
        let out_bytes = elems
            .checked_mul(2)
            .ok_or_else(|| metal_err(format!("{OP}: size overflows")))?;
        let out = self.alloc(out_bytes.next_multiple_of(4))?;
        let tessl_bits = crate::affine::checked_tessl_bits(bits, group_size).map_err(metal_err)?;
        let word = self.take_fault_word()?;
        if let Err(e) = self.status_entry(OP, Some(word)) {
            self.book.borrow_mut().free_words.push(word);
            return Err(e);
        }
        let id = self.next_id;
        self.next_id += 1;
        self.book
            .borrow_mut()
            .pending
            .last_mut()
            .expect("status_entry just pushed this dequant's entry")
            .clean_of = Some(id);
        #[cfg(test)]
        {
            self.injected_dequant_failure(DequantFail::Dispatch)?;
        }
        tessl::dequant::dequant_affine_bf16(
            &self.rt,
            tessl_bits,
            tessl::dequant::DequantAffineBank {
                packed: &bufs[0],
                scales: &bufs[1],
                biases: &bufs[2],
            },
            &out,
            &self.fault_words[word],
            tessl::nn::QuantShape {
                rows,
                cols,
                group_size,
            },
        )
        .map_err(metal_err)?;
        self.bufs.insert(id, out);
        self.book.borrow_mut().clean.insert(
            id,
            Clean {
                windows: vec![(0, out_bytes)],
                from: Some(packed.id),
            },
        );
        Ok(Reply::Bufs(vec![NewBuf {
            id,
            bytes: out_bytes,
        }]))
    }

    /// `dequant_fp8_bf16`: tessl's OCP FP8 E4M3FN block-scaled dequantization into a new bf16
    /// buffer. Non-finite codes, scales, or overflowing products raise the op's fault word,
    /// reported at the next sync point as `NonFinite { op: "dequant_fp8_bf16" }`.
    fn dequant_fp8(
        &mut self,
        data: Arg,
        scales: Arg,
        group_size: u32,
        [rows, cols]: [u32; 2],
    ) -> Res<Reply> {
        const OP: &str = "dequant_fp8_bf16";
        let (rows_n, cols_n) = (rows as usize, cols as usize);
        let ojas_core::Fp8Geometry {
            groups: groups_per_row,
        } = ojas_core::Fp8Spec::new(group_size as usize)?.geometry(OP, rows_n, cols_n)?;
        let elems = rows_n
            .checked_mul(cols_n)
            .ok_or_else(|| metal_err(format!("{OP}: size overflows")))?;
        let groups = rows_n
            .checked_mul(groups_per_row)
            .ok_or_else(|| metal_err(format!("{OP}: size overflows")))?;
        if data.n != elems {
            return Err(metal_err(format!(
                "{OP}: data window has {} elements, expected {elems}",
                data.n
            )));
        }
        if scales.n != groups {
            return Err(metal_err(format!(
                "{OP}: scales window has {} elements, expected {groups}",
                scales.n
            )));
        }
        if !scales.off.is_multiple_of(2) {
            return Err(metal_err(format!(
                "{OP}: scales offset {} is not 2-byte aligned",
                scales.off
            )));
        }
        let data_buf = self
            .bufs
            .get(&data.id)
            .ok_or_else(|| metal_err(format!("unknown device buffer {}", data.id)))?
            .clone();
        if data
            .off
            .checked_add(elems)
            .is_none_or(|end| end > data_buf.nbytes())
        {
            return Err(metal_err(format!(
                "{OP}: data buffer {} of {} bytes is shorter than offset {} + {elems} bytes",
                data.id,
                data_buf.nbytes(),
                data.off
            )));
        }
        let scales_buf = self
            .bufs
            .get(&scales.id)
            .ok_or_else(|| metal_err(format!("unknown device buffer {}", scales.id)))?
            .clone();
        let scales_bytes = groups
            .checked_mul(2)
            .ok_or_else(|| metal_err(format!("{OP}: size overflows")))?;
        if scales
            .off
            .checked_add(scales_bytes)
            .is_none_or(|end| end > scales_buf.nbytes())
        {
            return Err(metal_err(format!(
                "{OP}: scales buffer {} of {} bytes is shorter than offset {} + {scales_bytes} bytes",
                scales.id,
                scales_buf.nbytes(),
                scales.off
            )));
        }
        let out_bytes = elems
            .checked_mul(2)
            .ok_or_else(|| metal_err(format!("{OP}: size overflows")))?;
        let out = self.alloc(out_bytes.next_multiple_of(4))?;
        let word = self.take_fault_word()?;
        if let Err(e) = self.status_entry(OP, Some(word)) {
            self.book.borrow_mut().free_words.push(word);
            return Err(e);
        }
        let id = self.next_id;
        self.next_id += 1;
        self.book
            .borrow_mut()
            .pending
            .last_mut()
            .expect("status_entry just pushed this dequant's entry")
            .clean_of = Some(id);
        tessl::dequant::dequant_fp8_bf16(
            &self.rt,
            tessl::dequant::DequantFp8Bank {
                data: &data_buf,
                data_byte_offset: data.off,
                scales: &scales_buf,
                scales_byte_offset: scales.off,
            },
            &out,
            &self.fault_words[word],
            tessl::nn::QuantShape {
                rows,
                cols,
                group_size,
            },
        )
        .map_err(metal_err)?;
        self.bufs.insert(id, out);
        self.book.borrow_mut().clean.insert(
            id,
            Clean {
                windows: vec![(0, out_bytes)],
                from: Some(data.id),
            },
        );
        Ok(Reply::Bufs(vec![NewBuf {
            id,
            bytes: out_bytes,
        }]))
    }

    fn linear_q_quant_bufs(
        &self,
        op: &'static str,
        [packed, scales, biases]: [Arg; 3],
        bits: ojas_core::AffineBits,
        nout: usize,
        kin: usize,
    ) -> Res<[GpuBuffer; 3]> {
        let per_word = bits.codes_per_word();
        let groups = kin / ojas_core::AFFINE_GROUP_SIZE;
        let words = kin / per_word;
        let expected = [
            ("packed", packed, nout.checked_mul(words), 4usize),
            ("scales", scales, nout.checked_mul(groups), 2usize),
            ("biases", biases, nout.checked_mul(groups), 2usize),
        ];
        let mut out = Vec::with_capacity(3);
        for (name, a, elems, elem_bytes) in expected {
            if a.off != 0 {
                return Err(OjasError::Unsupported {
                    op,
                    detail: format!(
                        "{op} binds quantised operands at offset 0; {name} window at byte {}",
                        a.off
                    ),
                });
            }
            let want = elems.ok_or_else(|| metal_err(format!("{op}: {name} size overflows")))?;
            let buf = self
                .bufs
                .get(&a.id)
                .ok_or_else(|| metal_err(format!("unknown device buffer {}", a.id)))?;
            if want
                .checked_mul(elem_bytes)
                .is_none_or(|bytes| bytes > buf.nbytes())
            {
                return Err(metal_err(format!(
                    "{op}: device buffer {} of {} bytes is shorter than its {want} elements",
                    a.id,
                    buf.nbytes()
                )));
            }
            out.push(buf.clone());
        }
        Ok([out.remove(0), out.remove(0), out.remove(0)])
    }

    fn linear_q_forward(
        &mut self,
        x: Arg,
        quant: [Arg; 3],
        bits: ojas_core::AffineBits,
        [rows, kin, nout]: [u32; 3],
        exact: bool,
    ) -> Res<Reply> {
        const OP: &str = "linear_q_forward";
        let (rows_n, kin_n, nout_n) = (rows as usize, kin as usize, nout as usize);
        let xv = self.view(x)?;
        let [packed_b, scales_b, biases_b] =
            self.linear_q_quant_bufs(OP, quant, bits, nout_n, kin_n)?;
        let y_elems = rows_n
            .checked_mul(nout_n)
            .ok_or_else(|| metal_err(format!("{OP}: output size overflows")))?;
        let y = self.fresh(y_elems)?;
        let st = self.status(OP)?;
        self.check(&st, &xv, ST_IN)?;
        let bit_width = bits.bits();
        let bind_args = |b: &mut Binder<'_>| {
            bind(b, &xv, 0);
            set_gpu_buf_offset(b, &packed_b, 0, 1);
            set_gpu_buf_offset(b, &scales_b, 0, 2);
            set_gpu_buf_offset(b, &biases_b, 0, 3);
            bind(b, &y, 4);
            set_u32(b, rows, 5);
            set_u32(b, kin, 6);
            set_u32(b, nout, 7);
            set_u32(b, bit_width, 8);
            bind_st(b, &st, 9);
        };
        if exact {
            self.k2("ojas_linear_q_fwd_exact", nout_n, rows_n, bind_args)?;
        } else if rows_n <= 4 {
            self.ktg("ojas_linear_q_fwd_gemv", nout_n, rows_n, 32, bind_args)?;
        } else {
            self.ktg(
                "ojas_linear_q_fwd_tiled",
                nout_n.div_ceil(32),
                rows_n.div_ceil(32),
                256,
                bind_args,
            )?;
        }
        Ok(self.keep(vec![y]))
    }

    fn linear_q_backward_input(
        &mut self,
        x: Arg,
        quant: [Arg; 3],
        gy: Arg,
        bits: ojas_core::AffineBits,
        [rows, kin, nout]: [u32; 3],
        exact: bool,
    ) -> Res<Reply> {
        const OP: &str = "linear_q_backward_input";
        let (rows_n, kin_n, nout_n) = (rows as usize, kin as usize, nout as usize);
        let xv = self.view(x)?;
        let gv = self.view(gy)?;
        let [packed_b, scales_b, biases_b] =
            self.linear_q_quant_bufs(OP, quant, bits, nout_n, kin_n)?;
        let dx_elems = rows_n
            .checked_mul(kin_n)
            .ok_or_else(|| metal_err(format!("{OP}: output size overflows")))?;
        let dx = self.fresh(dx_elems)?;
        let st = self.status(OP)?;
        self.check(&st, &xv, ST_IN)?;
        self.check(&st, &gv, ST_IN)?;
        let bit_width = bits.bits();
        let bind_args = |b: &mut Binder<'_>| {
            bind(b, &gv, 0);
            set_gpu_buf_offset(b, &packed_b, 0, 1);
            set_gpu_buf_offset(b, &scales_b, 0, 2);
            set_gpu_buf_offset(b, &biases_b, 0, 3);
            bind(b, &dx, 4);
            set_u32(b, rows, 5);
            set_u32(b, kin, 6);
            set_u32(b, nout, 7);
            set_u32(b, bit_width, 8);
            bind_st(b, &st, 9);
        };
        if exact {
            self.k2("ojas_linear_q_bwd_exact", kin_n, rows_n, bind_args)?;
        } else {
            let groups = kin_n / ojas_core::AFFINE_GROUP_SIZE;
            self.ktg(
                "ojas_linear_q_bwd_tiled",
                groups,
                rows_n.div_ceil(32),
                256,
                bind_args,
            )?;
        }
        Ok(self.keep(vec![dx]))
    }

    fn silu(&mut self, x: Arg, gy: Option<Arg>, bf16: bool) -> Res<Reply> {
        let op = if gy.is_some() {
            "silu_backward"
        } else {
            "silu_forward"
        };
        if bf16 {
            let xv = self.half_view(x)?;
            let gv = gy.map(|g| self.half_view(g)).transpose()?;
            let n = u32_of(xv.n)?;
            let xf = u32_of(xv.first)?;
            let y = self.fresh_bf16(xv.n)?;
            let st = self.status(op)?;
            match &gv {
                None => self.k1("ojas_silu_fwd_bf16", xv.n, |b| {
                    bind_half(b, &xv, 0);
                    set_u32(b, xf, 1);
                    bind(b, &y, 2);
                    set_u32(b, n, 3);
                    bind_st(b, &st, 4);
                })?,
                Some(g) => {
                    let gf = u32_of(g.first)?;
                    self.k1("ojas_silu_bwd_bf16", xv.n, |b| {
                        bind_half(b, &xv, 0);
                        set_u32(b, xf, 1);
                        bind_half(b, g, 2);
                        set_u32(b, gf, 3);
                        bind(b, &y, 4);
                        set_u32(b, n, 5);
                        bind_st(b, &st, 6);
                    })?;
                }
            }
            return Ok(self.keep_bf16(vec![y]));
        }
        let xv = self.view(x)?;
        let gv = gy.map(|g| self.view(g)).transpose()?;
        let n = u32_of(xv.n)?;
        let y = self.fresh(xv.n)?;
        let st = self.status(op)?;
        // The kernels check their inputs and output themselves.
        match &gv {
            None => self.k1("ojas_silu_fwd", xv.n, |b| {
                bind(b, &xv, 0);
                bind(b, &y, 1);
                set_u32(b, n, 2);
                bind_st(b, &st, 3);
            })?,
            Some(g) => self.k1("ojas_silu_bwd", xv.n, |b| {
                bind(b, &xv, 0);
                bind(b, g, 1);
                bind(b, &y, 2);
                set_u32(b, n, 3);
                bind_st(b, &st, 4);
            })?,
        }
        Ok(self.keep(vec![y]))
    }

    fn swiglu(&mut self, gate: Arg, up: Arg, gy: Option<Arg>, bf16: bool) -> Res<Reply> {
        let op = if gy.is_some() {
            "swiglu_backward"
        } else {
            "swiglu_forward"
        };
        if bf16 {
            let gv = self.half_view(gate)?;
            let uv = self.half_view(up)?;
            let gov = gy.map(|g| self.half_view(g)).transpose()?;
            let n = u32_of(gv.n)?;
            let (gf, uf) = (u32_of(gv.first)?, u32_of(uv.first)?);
            let st = self.status(op)?;
            return match &gov {
                None => {
                    let y = self.fresh_bf16(gv.n)?;
                    self.k1("ojas_swiglu_fwd_bf16", gv.n, |b| {
                        bind_half(b, &gv, 0);
                        set_u32(b, gf, 1);
                        bind_half(b, &uv, 2);
                        set_u32(b, uf, 3);
                        bind(b, &y, 4);
                        set_u32(b, n, 5);
                        bind_st(b, &st, 6);
                    })?;
                    Ok(self.keep_bf16(vec![y]))
                }
                Some(go) => {
                    let gof = u32_of(go.first)?;
                    let gg = self.fresh_bf16(gv.n)?;
                    let gu = self.fresh_bf16(gv.n)?;
                    self.k1("ojas_swiglu_bwd_bf16", gv.n, |b| {
                        bind_half(b, &gv, 0);
                        set_u32(b, gf, 1);
                        bind_half(b, &uv, 2);
                        set_u32(b, uf, 3);
                        bind_half(b, go, 4);
                        set_u32(b, gof, 5);
                        bind(b, &gg, 6);
                        bind(b, &gu, 7);
                        set_u32(b, n, 8);
                        bind_st(b, &st, 9);
                    })?;
                    Ok(self.keep_bf16(vec![gg, gu]))
                }
            };
        }
        let gv = self.view(gate)?;
        let uv = self.view(up)?;
        let gov = gy.map(|g| self.view(g)).transpose()?;
        let n = u32_of(gv.n)?;
        let st = self.status(op)?;
        match &gov {
            None => {
                let y = self.fresh(gv.n)?;
                self.k1("ojas_swiglu_fwd", gv.n, |b| {
                    bind(b, &gv, 0);
                    bind(b, &uv, 1);
                    bind(b, &y, 2);
                    set_u32(b, n, 3);
                    bind_st(b, &st, 4);
                })?;
                Ok(self.keep(vec![y]))
            }
            Some(go) => {
                let gg = self.fresh(gv.n)?;
                let gu = self.fresh(gv.n)?;
                self.k1("ojas_swiglu_bwd", gv.n, |b| {
                    bind(b, &gv, 0);
                    bind(b, &uv, 1);
                    bind(b, go, 2);
                    bind(b, &gg, 3);
                    bind(b, &gu, 4);
                    set_u32(b, n, 5);
                    bind_st(b, &st, 6);
                })?;
                Ok(self.keep(vec![gg, gu]))
            }
        }
    }

    fn sigmoid(&mut self, x: Arg, gy: Option<Arg>) -> Res<Reply> {
        let op = if gy.is_some() {
            "sigmoid_backward"
        } else {
            "sigmoid_forward"
        };
        let xv = self.view(x)?;
        let gv = gy.map(|g| self.view(g)).transpose()?;
        let n = u32_of(xv.n)?;
        let y = self.fresh(xv.n)?;
        let st = self.status(op)?;
        // The kernels check their inputs and output themselves.
        match &gv {
            None => self.k1("ojas_sigmoid_fwd", xv.n, |b| {
                bind(b, &xv, 0);
                bind(b, &y, 1);
                set_u32(b, n, 2);
                bind_st(b, &st, 3);
            })?,
            Some(g) => self.k1("ojas_sigmoid_bwd", xv.n, |b| {
                bind(b, &xv, 0);
                bind(b, g, 1);
                bind(b, &y, 2);
                set_u32(b, n, 3);
                bind_st(b, &st, 4);
            })?,
        }
        Ok(self.keep(vec![y]))
    }

    /// `max(x, 0)`. The kernel checks its input itself; the output holds only
    /// input values and zero.
    fn relu(&mut self, x: Arg) -> Res<Reply> {
        const OP: &str = "relu_forward";
        let xv = self.view(x)?;
        let n = u32_of(xv.n)?;
        let y = self.fresh(xv.n)?;
        let st = self.status(OP)?;
        self.k1("ojas_relu_fwd", xv.n, |b| {
            bind(b, &xv, 0);
            bind(b, &y, 1);
            set_u32(b, n, 2);
            bind_st(b, &st, 3);
        })?;
        Ok(self.keep(vec![y]))
    }

    /// The gated delta rule's log decay over `a` `[rows, heads]`. The kernel
    /// checks its inputs and output itself.
    fn gdn_decay(&mut self, [a, a_log, dt_bias]: [Arg; 3], heads: u32) -> Res<Reply> {
        const OP: &str = "gdn_log_decay_forward";
        let (av, lv, dv) = (self.view(a)?, self.view(a_log)?, self.view(dt_bias)?);
        let n = u32_of(av.n)?;
        let g = self.fresh(av.n)?;
        let st = self.status(OP)?;
        self.k1("ojas_gdn_decay_fwd", av.n, |b| {
            bind(b, &av, 0);
            bind(b, &lv, 1);
            bind(b, &dv, 2);
            bind(b, &g, 3);
            set_u32(b, n, 4);
            set_u32(b, heads, 5);
            bind_st(b, &st, 6);
        })?;
        Ok(self.keep(vec![g]))
    }

    /// `da` per element, then `da_log` and `ddt_bias`, one thread per head
    /// summing the rows in ascending order. The kernels check their inputs
    /// and outputs themselves.
    fn gdn_decay_bwd(&mut self, [a, a_log, dt_bias, gy]: [Arg; 4], heads: u32) -> Res<Reply> {
        const OP: &str = "gdn_log_decay_backward";
        let (av, lv, dv) = (self.view(a)?, self.view(a_log)?, self.view(dt_bias)?);
        let gv = self.view(gy)?;
        let n = u32_of(av.n)?;
        let rows = n / heads.max(1);
        let (da, dlog, ddt) = (self.fresh(av.n)?, self.fresh(lv.n)?, self.fresh(dv.n)?);
        let st = self.status(OP)?;
        self.k1("ojas_gdn_decay_bwd", av.n, |b| {
            bind(b, &av, 0);
            bind(b, &lv, 1);
            bind(b, &dv, 2);
            bind(b, &gv, 3);
            bind(b, &da, 4);
            set_u32(b, n, 5);
            set_u32(b, heads, 6);
            bind_st(b, &st, 7);
        })?;
        let bf16 = u32::from(self.bf16_accum());
        self.k1("ojas_gdn_decay_bwd_sum", heads as usize, |b| {
            bind(b, &av, 0);
            bind(b, &lv, 1);
            bind(b, &dv, 2);
            bind(b, &gv, 3);
            bind(b, &da, 4);
            bind(b, &dlog, 5);
            bind(b, &ddt, 6);
            set_u32(b, rows, 7);
            set_u32(b, heads, 8);
            bind_st(b, &st, 9);
            set_u32(b, bf16, 10);
        })?;
        Ok(self.keep(vec![da, dlog, ddt]))
    }

    fn mul(&mut self, a: Arg, b_arg: Arg, gy: Option<Arg>) -> Res<Reply> {
        let op = if gy.is_some() {
            "mul_backward"
        } else {
            "mul_forward"
        };
        let (av, bv) = (self.view(a)?, self.view(b_arg)?);
        let gv = gy.map(|g| self.view(g)).transpose()?;
        let n = u32_of(av.n)?;
        let st = self.status(op)?;
        // The kernels check their inputs and outputs themselves.
        let Some(g) = gv else {
            let y = self.fresh(av.n)?;
            self.k1("ojas_mul_fwd", av.n, |b| {
                bind(b, &av, 0);
                bind(b, &bv, 1);
                bind(b, &y, 2);
                set_u32(b, n, 3);
                bind_st(b, &st, 4);
            })?;
            return Ok(self.keep(vec![y]));
        };
        let ga = self.fresh(av.n)?;
        let gb = self.fresh(av.n)?;
        self.k1("ojas_mul_bwd", av.n, |b| {
            bind(b, &av, 0);
            bind(b, &bv, 1);
            bind(b, &g, 2);
            bind(b, &ga, 3);
            bind(b, &gb, 4);
            set_u32(b, n, 5);
            bind_st(b, &st, 6);
        })?;
        Ok(self.keep(vec![ga, gb]))
    }

    /// `out = x + y` in one pass that also checks `x`, `y` and `out`.
    fn add(&mut self, x: Arg, y: Arg) -> Res<Reply> {
        const OP: &str = "residual_add_forward";
        let (xv, yv) = (self.view(x)?, self.view(y)?);
        let n = u32_of(xv.n)?;
        let out = self.fresh(xv.n)?;
        let st = self.status(OP)?;
        let bf16 = u32::from(self.bf16_accum());
        self.k1("ojas_add_fwd", xv.n, |b| {
            bind(b, &xv, 0);
            bind(b, &yv, 1);
            bind(b, &out, 2);
            set_u32(b, n, 3);
            bind_st(b, &st, 4);
            set_u32(b, bf16, 5);
        })?;
        Ok(self.keep(vec![out]))
    }

    /// tessl's `bert::layer_norm`, which scans nothing: the operands and the
    /// output are checked here.
    fn layer_norm(
        &mut self,
        args: [Arg; 3],
        [rows, dim]: [u32; 2],
        eps: f32,
        bf16: bool,
    ) -> Res<Reply> {
        const OP: &str = "layer_norm_forward";
        if bf16 {
            let [x, w, b] = args;
            let (xv, wv, bv) = (self.half_view(x)?, self.half_view(w)?, self.half_view(b)?);
            let y = self.fresh_bf16(xv.n)?;
            let st = self.status(OP)?;
            if rows == 0 || dim == 0 {
                for v in [&xv, &wv, &bv] {
                    self.check_half(&st, v, ST_IN)?;
                }
            }
            let (xf, wf, bf) = (u32_of(xv.first)?, u32_of(wv.first)?, u32_of(bv.first)?);
            self.ktg("ojas_ln_fwd_bf16", rms_groups(rows), 1, RMS_THREADS, |bd| {
                bind_half(bd, &xv, 0);
                set_u32(bd, xf, 1);
                bind_half(bd, &wv, 2);
                set_u32(bd, wf, 3);
                bind_half(bd, &bv, 4);
                set_u32(bd, bf, 5);
                bind(bd, &y, 6);
                bind_st(bd, &st, 7);
                set_u32(bd, rows, 8);
                set_u32(bd, dim, 9);
                set_f32(bd, eps, 10);
            })?;
            return Ok(self.keep_bf16(vec![y]));
        }
        let [xv, wv, bv] = self.wholes(args)?;
        let y = self.fresh(xv.n)?;
        let st = self.status(OP)?;
        for v in [&xv, &wv, &bv] {
            self.check(&st, v, ST_IN)?;
        }
        if self.bf16_accum() {
            self.k1("ojas_ln_fwd", rows as usize, |b| {
                bind(b, &xv, 0);
                bind(b, &wv, 1);
                bind(b, &bv, 2);
                bind(b, &y, 3);
                set_u32(b, rows, 4);
                set_u32(b, dim, 5);
                set_f32(b, eps, 6);
            })?;
        } else {
            tessl::bert::layer_norm(&self.rt, &xv.buf, &wv.buf, &bv.buf, &y.buf, rows, dim, eps)
                .map_err(metal_err)?;
        }
        self.check(&st, &y, ST_OUT)?;
        Ok(self.keep(vec![y]))
    }

    /// tessl's in-place `bert::bias_gelu_erf` over a copy of the operand, one
    /// column of zero bias (`x + 0.0` is `x`). It scans nothing, so the
    /// operand and the output are checked here.
    fn gelu_erf(&mut self, x: Arg) -> Res<Reply> {
        const OP: &str = "gelu_erf_forward";
        let xv = self.view(x)?;
        let n = u32_of(xv.n)?;
        let y = self.fresh(xv.n)?;
        let zero = self.fresh_from(&[0u32])?;
        let st = self.status(OP)?;
        self.check(&st, &xv, ST_IN)?;
        self.copy(&xv, &y)?;
        tessl::bert::bias_gelu_erf(&self.rt, &y.buf, &zero.buf, n, 1).map_err(metal_err)?;
        self.check(&st, &y, ST_OUT)?;
        Ok(self.keep(vec![y]))
    }

    /// `x + y` or `x * y` over a numpy broadcast, one thread per output
    /// element; the kernel also checks both operands and the output.
    fn bcast(
        &mut self,
        [x, y]: [Arg; 2],
        mul: bool,
        rank: u32,
        oshape: &[u32],
        xstride: &[u32],
        ystride: &[u32],
    ) -> Res<Reply> {
        let op = if mul {
            "broadcast_mul_forward"
        } else {
            "broadcast_add_forward"
        };
        let (xv, yv) = (self.view(x)?, self.view(y)?);
        let out_n = oshape
            .iter()
            .take(rank as usize)
            .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
            .ok_or_else(|| metal_err(format!("{op}: output size overflows")))?;
        let n = u32_of(out_n)?;
        let out = self.fresh(out_n)?;
        let words = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|w| w.to_ne_bytes()).collect() };
        let (shape_bytes, x_bytes, y_bytes) = (words(oshape), words(xstride), words(ystride));
        let st = self.status(op)?;
        let mode = u32::from(mul) | if self.bf16_accum() { 2 } else { 0 };
        self.k1("ojas_bcast_binary", out_n, |b| {
            bind(b, &xv, 0);
            bind(b, &yv, 1);
            bind(b, &out, 2);
            set_u32(b, n, 3);
            set_u32(b, rank, 4);
            set_u32(b, mode, 5);
            b.bind_bytes(&shape_bytes, 6);
            b.bind_bytes(&x_bytes, 7);
            b.bind_bytes(&y_bytes, 8);
            bind_st(b, &st, 9);
        })?;
        Ok(self.keep(vec![out]))
    }

    /// `x * scale` in one pass that also checks `x` and the output.
    fn scale_fwd(&mut self, x: Arg, scale: f32) -> Res<Reply> {
        const OP: &str = "scale_forward";
        let xv = self.view(x)?;
        let n = u32_of(xv.n)?;
        let y = self.fresh(xv.n)?;
        let st = self.status(OP)?;
        self.k1("ojas_scale_fwd", xv.n, |b| {
            bind(b, &xv, 0);
            bind(b, &y, 1);
            set_u32(b, n, 2);
            set_f32(b, scale, 3);
            bind_st(b, &st, 4);
        })?;
        Ok(self.keep(vec![y]))
    }

    /// Softmax of each row, one thread per row summing in ascending order;
    /// the kernel also checks the operand and the output.
    fn softmax(&mut self, x: Arg, rows: u32, dim: u32) -> Res<Reply> {
        const OP: &str = "softmax_forward";
        let xv = self.view(x)?;
        let y = self.fresh(xv.n)?;
        let st = self.status(OP)?;
        let bf16 = u32::from(self.bf16_accum());
        self.k1("ojas_softmax_rows", rows as usize, |b| {
            bind(b, &xv, 0);
            bind(b, &y, 1);
            set_u32(b, rows, 2);
            set_u32(b, dim, 3);
            bind_st(b, &st, 4);
            set_u32(b, bf16, 5);
        })?;
        Ok(self.keep(vec![y]))
    }

    // --- Safe-math, fixed-order Numerics::Exact dispatches (`tessl::exact_ops`) ---

    fn exact_rms_norm_fwd(&mut self, x: Arg, w: Arg, rows: u32, dim: u32, eps: f32) -> Res<Reply> {
        const OP: &str = "rms_norm_forward";
        let (xv, wv) = (self.view(x)?, self.view(w)?);
        let y = self.fresh(xv.n)?;
        let st = self.status(OP)?;
        tessl::exact_ops::rms_norm_fwd_f32(
            &self.rt, &xv.buf, xv.off, &wv.buf, wv.off, &y.buf, y.off, rows, dim, eps, &st.buf,
            st.off,
        )
        .map_err(metal_err)?;
        Ok(self.keep(vec![y]))
    }

    fn exact_rms_norm_bwd(
        &mut self,
        x: Arg,
        w: Arg,
        gy: Arg,
        rows: u32,
        dim: u32,
        eps: f32,
    ) -> Res<Reply> {
        const OP: &str = "rms_norm_backward";
        let (xv, wv, gv) = (self.view(x)?, self.view(w)?, self.view(gy)?);
        let gx = self.fresh(xv.n)?;
        let gw = self.fresh(wv.n)?;
        let rstd = self.fresh(rows as usize)?;
        let st = self.status(OP)?;
        tessl::exact_ops::rms_norm_bwd_dx_f32(
            &self.rt, &xv.buf, xv.off, &wv.buf, wv.off, &gv.buf, gv.off, &gx.buf, gx.off,
            &rstd.buf, rows, dim, eps, &st.buf, st.off,
        )
        .map_err(metal_err)?;
        tessl::exact_ops::rms_norm_bwd_dw_f32(
            &self.rt, &xv.buf, xv.off, &rstd.buf, &gv.buf, gv.off, &gw.buf, gw.off, rows, dim,
            &st.buf, st.off,
        )
        .map_err(metal_err)?;
        Ok(self.keep(vec![gx, gw]))
    }

    fn exact_softmax_fwd(&mut self, x: Arg, rows: u32, dim: u32) -> Res<Reply> {
        const OP: &str = "softmax_forward";
        let xv = self.view(x)?;
        let y = self.fresh(xv.n)?;
        let st = self.status(OP)?;
        tessl::exact_ops::softmax_fwd_f32(
            &self.rt, &xv.buf, xv.off, &y.buf, y.off, rows, dim, &st.buf, st.off,
        )
        .map_err(metal_err)?;
        Ok(self.keep(vec![y]))
    }

    fn exact_softmax_bwd(&mut self, y: Arg, gy: Arg, rows: u32, dim: u32) -> Res<Reply> {
        const OP: &str = "softmax_backward";
        let (yv, gv) = (self.view(y)?, self.view(gy)?);
        let gx = self.fresh(yv.n)?;
        let st = self.status(OP)?;
        tessl::exact_ops::softmax_bwd_f32(
            &self.rt, &yv.buf, yv.off, &gv.buf, gv.off, &gx.buf, gx.off, rows, dim, &st.buf, st.off,
        )
        .map_err(metal_err)?;
        Ok(self.keep(vec![gx]))
    }

    #[allow(clippy::too_many_arguments)]
    fn exact_causal_sdpa_fwd(
        &mut self,
        q: Arg,
        k: Arg,
        v: Arg,
        total_heads: u32,
        time: u32,
        dim: u32,
        scale: f32,
        kv_heads: u32,
        heads: u32,
        window: u32,
    ) -> Res<Reply> {
        const OP: &str = "causal_sdpa_forward";
        let (qv, kv, vv) = (self.view(q)?, self.view(k)?, self.view(v)?);
        let out = self.fresh(qv.n)?;
        let lse = self.fresh((total_heads as usize) * (time as usize))?;
        let st = self.status(OP)?;
        let params = tessl::exact_ops::ExactSdpaParams {
            total_heads,
            time,
            dim,
            scale,
            kv_heads,
            heads,
            window,
        };
        tessl::exact_ops::causal_sdpa_fwd_f32(
            &self.rt, &qv.buf, qv.off, &kv.buf, kv.off, &vv.buf, vv.off, &out.buf, out.off,
            &lse.buf, lse.off, params, &st.buf, st.off,
        )
        .map_err(metal_err)?;
        Ok(self.keep(vec![out, lse]))
    }

    #[allow(clippy::too_many_arguments)]
    fn exact_causal_sdpa_bwd(
        &mut self,
        q: Arg,
        k: Arg,
        v: Arg,
        out: Arg,
        lse: Arg,
        gy: Arg,
        total_heads: u32,
        time: u32,
        dim: u32,
        scale: f32,
        kv_heads: u32,
        heads: u32,
        window: u32,
    ) -> Res<Reply> {
        const OP: &str = "causal_sdpa_backward";
        let (qv, kv, vv) = (self.view(q)?, self.view(k)?, self.view(v)?);
        let (ov, lv, gyv) = (self.view(out)?, self.view(lse)?, self.view(gy)?);
        let delta = self.fresh((total_heads as usize) * (time as usize))?;
        let gq = self.fresh(qv.n)?;
        let gk = self.fresh(kv.n)?;
        let gv = self.fresh(vv.n)?;
        let st = self.status(OP)?;
        let params = tessl::exact_ops::ExactSdpaParams {
            total_heads,
            time,
            dim,
            scale,
            kv_heads,
            heads,
            window,
        };
        tessl::exact_ops::causal_sdpa_bwd_f32(
            &self.rt, &qv.buf, qv.off, &kv.buf, kv.off, &vv.buf, vv.off, &ov.buf, ov.off, &lv.buf,
            lv.off, &gyv.buf, gyv.off, &delta.buf, &gq.buf, gq.off, &gk.buf, gk.off, &gv.buf,
            gv.off, params, &st.buf, st.off,
        )
        .map_err(metal_err)?;
        Ok(self.keep(vec![gq, gk, gv]))
    }

    #[allow(clippy::too_many_arguments)]
    fn exact_ce_fwd(
        &mut self,
        logits: Arg,
        targets: Arg,
        rows: u32,
        vocab: u32,
        has_ignore: bool,
        ignore_index: u32,
        denom: f32,
    ) -> Res<Reply> {
        const OP: &str = "cross_entropy_mean_forward";
        let (lv, tv) = (self.view(logits)?, self.view(targets)?);
        let row_loss = self.fresh(rows as usize)?;
        let out = self.fresh(1)?;
        let st = self.status(OP)?;
        let params = tessl::exact_ops::ExactCeParams {
            rows,
            vocab,
            has_ignore: u32::from(has_ignore),
            ignore_index,
            denom,
        };
        tessl::exact_ops::ce_fwd_rows_f32(
            &self.rt,
            &lv.buf,
            lv.off,
            &tv.buf,
            tv.off,
            &row_loss.buf,
            params,
            &st.buf,
            st.off,
        )
        .map_err(metal_err)?;
        tessl::exact_ops::ce_fwd_mean_f32(
            &self.rt,
            &row_loss.buf,
            &out.buf,
            out.off,
            rows,
            denom,
            &st.buf,
            st.off,
        )
        .map_err(metal_err)?;
        Ok(self.keep(vec![out]))
    }

    #[allow(clippy::too_many_arguments)]
    fn exact_ce_bwd(
        &mut self,
        logits: Arg,
        targets: Arg,
        rows: u32,
        vocab: u32,
        has_ignore: bool,
        ignore_index: u32,
        denom: f32,
    ) -> Res<Reply> {
        const OP: &str = "cross_entropy_mean_backward";
        let (lv, tv) = (self.view(logits)?, self.view(targets)?);
        let grad = self.fresh(lv.n)?;
        let st = self.status(OP)?;
        let params = tessl::exact_ops::ExactCeParams {
            rows,
            vocab,
            has_ignore: u32::from(has_ignore),
            ignore_index,
            denom,
        };
        tessl::exact_ops::ce_bwd_f32(
            &self.rt, &lv.buf, lv.off, &tv.buf, tv.off, &grad.buf, grad.off, params, &st.buf,
            st.off,
        )
        .map_err(metal_err)?;
        Ok(self.keep(vec![grad]))
    }

    fn exact_unary(&mut self, kernel: &'static str, x: Arg) -> Res<Reply> {
        let op = match kernel {
            "exact_silu_fwd_f32" => "silu_forward",
            "exact_sigmoid_fwd_f32" => "sigmoid_forward",
            "exact_relu_fwd_f32" => "relu_forward",
            other => other,
        };
        let xv = self.view(x)?;
        let y = self.fresh(xv.n)?;
        let st = self.status(op)?;
        let n = u32_of(xv.n)?;
        tessl::exact_ops::unary_f32(
            &self.rt, kernel, &xv.buf, xv.off, &y.buf, y.off, n, &st.buf, st.off,
        )
        .map_err(metal_err)?;
        Ok(self.keep(vec![y]))
    }

    fn exact_binary(&mut self, kernel: &'static str, a: Arg, b: Arg) -> Res<Reply> {
        let op = match kernel {
            "exact_silu_bwd_f32" => "silu_backward",
            "exact_sigmoid_bwd_f32" => "sigmoid_backward",
            "exact_relu_bwd_f32" => "relu_backward",
            "exact_mul_fwd_f32" => "mul_forward",
            "exact_residual_add_fwd_f32" => "residual_add_forward",
            other => other,
        };
        let (av, bv) = (self.view(a)?, self.view(b)?);
        let y = self.fresh(av.n)?;
        let st = self.status(op)?;
        let n = u32_of(av.n)?;
        tessl::exact_ops::binary_f32(
            &self.rt, kernel, &av.buf, av.off, &bv.buf, bv.off, &y.buf, y.off, n, &st.buf, st.off,
        )
        .map_err(metal_err)?;
        Ok(self.keep(vec![y]))
    }

    fn exact_scale_fwd(&mut self, x: Arg, scale: f32) -> Res<Reply> {
        const OP: &str = "scale_forward";
        let xv = self.view(x)?;
        let y = self.fresh(xv.n)?;
        let st = self.status(OP)?;
        let n = u32_of(xv.n)?;
        tessl::exact_ops::scale_fwd_f32(
            &self.rt, &xv.buf, xv.off, &y.buf, y.off, n, scale, &st.buf, st.off,
        )
        .map_err(metal_err)?;
        Ok(self.keep(vec![y]))
    }

    #[allow(clippy::too_many_arguments)]
    fn exact_strided_unary(
        &mut self,
        x: Arg,
        geom: &[u32],
        out_elems: usize,
        rank: u32,
        mode: u32,
        is_f16: u32,
        scalar: f32,
    ) -> Res<Reply> {
        let op = match mode {
            0 => "relu_forward",
            1 => "silu_forward",
            2 => "sigmoid_forward",
            6 => "scale_forward",
            _ => {
                return Err(metal_err(format!(
                    "exact_strided_unary: unsupported mode {mode}"
                )));
            }
        };
        let xbuf = self.buf_of(x.id)?;
        let out = self.fresh(out_elems)?;
        let st = self.status(op)?;
        let n = u32_of(out_elems)?;
        tessl::exact_ops::strided_unary_f32(
            &self.rt, &xbuf, x.off, geom, &out.buf, out.off, n, rank, mode, is_f16, scalar,
            &st.buf, st.off,
        )
        .map_err(metal_err)?;
        Ok(self.keep(vec![out]))
    }

    #[allow(clippy::too_many_arguments)]
    fn exact_strided_binary(
        &mut self,
        a: Arg,
        b: Arg,
        geom: &[u32],
        out_elems: usize,
        rank: u32,
        mode: u32,
        flags: u32,
    ) -> Res<Reply> {
        let op = match mode {
            0 => "residual_add_forward",
            1 => "mul_forward",
            _ => {
                return Err(metal_err(format!(
                    "exact_strided_binary: unsupported mode {mode}"
                )));
            }
        };
        let abuf = self.buf_of(a.id)?;
        let bbuf = self.buf_of(b.id)?;
        let out = self.fresh(out_elems)?;
        let st = self.status(op)?;
        let n = u32_of(out_elems)?;
        tessl::exact_ops::strided_binary_f32(
            &self.rt, &abuf, a.off, &bbuf, b.off, geom, &out.buf, out.off, n, rank, mode, flags,
            &st.buf, st.off,
        )
        .map_err(metal_err)?;
        Ok(self.keep(vec![out]))
    }

    fn exact_adamw(
        &mut self,
        p: Arg,
        g: Arg,
        m: Arg,
        v: Arg,
        flags: u32,
        f64_scalars: [f64; 8],
    ) -> Res<Reply> {
        const OP: &str = "adamw_step";
        let (pv, gv, mv, vv) = (self.view(p)?, self.view(g)?, self.view(m)?, self.view(v)?);
        let n = u32_of(pv.n)?;
        let st = self.status(OP)?;
        tessl::exact_ops::adamw_step_f32(
            &self.rt,
            &pv.buf,
            pv.off,
            &gv.buf,
            gv.off,
            &mv.buf,
            mv.off,
            &vv.buf,
            vv.off,
            &st.buf,
            st.off,
            n,
            flags,
            f64_scalars,
        )
        .map_err(metal_err)?;
        Ok(Reply::Done)
    }

    /// Both gradients are copies of `gy`, written in one pass that also
    /// checks `x`, `y` and `gy`.
    fn add_bwd(&mut self, x: Arg, y: Arg, gy: Arg) -> Res<Reply> {
        const OP: &str = "residual_add_backward";
        let (xv, yv, gv) = (self.view(x)?, self.view(y)?, self.view(gy)?);
        let n = u32_of(gv.n)?;
        let gx = self.fresh(gv.n)?;
        let gyy = self.fresh(gv.n)?;
        let st = self.status(OP)?;
        self.k1("ojas_add_bwd", gv.n, |b| {
            bind(b, &xv, 0);
            bind(b, &yv, 1);
            bind(b, &gv, 2);
            bind(b, &gx, 3);
            bind(b, &gyy, 4);
            set_u32(b, n, 5);
            bind_st(b, &st, 6);
        })?;
        Ok(self.keep(vec![gx, gyy]))
    }

    #[allow(clippy::too_many_arguments)]
    fn ce(
        &mut self,
        logits: Arg,
        targets: Arg,
        rows: u32,
        vocab: u32,
        ignore: Option<u32>,
        valid: u32,
        grad: bool,
    ) -> Res<Reply> {
        let op = if grad {
            "cross_entropy_mean_backward"
        } else {
            "cross_entropy_mean_forward"
        };
        let lv = self.view(logits)?;
        let tv = self.view(targets)?;
        let loss_rows = self.fresh(rows as usize)?;
        let gout = if grad { Some(self.fresh(lv.n)?) } else { None };
        let st = self.status(op)?;
        let bf16 = u32::from(self.bf16_accum());
        // The logits' finite check and the gradient's are inside
        // `ojas_ce_fused` (every element of both is still checked). The
        // targets were range-checked and counted on the host.
        self.ktg("ojas_ce_fused", rows as usize, 1, 256, |b| {
            bind(b, &lv, 0);
            bind(b, &tv, 1);
            bind_st(b, &st, 2);
            bind(b, &loss_rows, 3);
            bind(b, gout.as_ref().unwrap_or(&loss_rows), 4);
            set_u32(b, rows, 5);
            set_u32(b, vocab, 6);
            set_u32(b, u32::from(ignore.is_some()), 7);
            set_u32(b, ignore.unwrap_or(0), 8);
            set_u32(b, u32::from(grad), 9);
            set_u32(b, valid, 10);
            set_u32(b, bf16, 11);
        })?;
        if let Some(g) = gout {
            return Ok(self.keep(vec![g]));
        }
        let sum = self.fresh(1)?;
        let loss = self.fresh(1)?;
        self.reduce(&loss_rows, 0, None, &sum.buf, 0)?;
        self.k1("ojas_ce_mean", 1, |b| {
            bind(b, &sum, 0);
            set_u32(b, valid, 1);
            bind(b, &loss, 2);
        })?;
        self.check(&st, &loss, ST_OUT)?;
        Ok(self.keep(vec![loss]))
    }

    fn seq_log_probs(
        &mut self,
        logits: Arg,
        targets: Arg,
        grad_output: Option<Arg>,
        rows: u32,
        vocab: u32,
        ignore: Option<u32>,
    ) -> Res<Reply> {
        let is_grad = grad_output.is_some();
        let op = if is_grad {
            "sequence_log_probs_backward"
        } else {
            "sequence_log_probs_forward"
        };
        let lv = self.view(logits)?;
        let tv = self.view(targets)?;
        let gv = match grad_output {
            Some(g) => Some(self.view(g)?),
            None => None,
        };
        let out_rows = self.fresh(rows as usize)?;
        let grad_logits = if is_grad {
            Some(self.fresh(lv.n)?)
        } else {
            None
        };
        let st = self.status(op)?;
        self.ktg("ojas_seq_log_probs_fused", rows as usize, 1, 256, |b| {
            bind(b, &lv, 0);
            bind(b, &tv, 1);
            bind_st(b, &st, 2);
            bind(b, &out_rows, 3);
            bind(b, gv.as_ref().unwrap_or(&out_rows), 4);
            bind(b, grad_logits.as_ref().unwrap_or(&out_rows), 5);
            set_u32(b, rows, 6);
            set_u32(b, vocab, 7);
            set_u32(b, u32::from(ignore.is_some()), 8);
            set_u32(b, ignore.unwrap_or(0), 9);
            set_u32(b, u32::from(is_grad), 10);
        })?;
        if let Some(g) = grad_logits {
            Ok(self.keep(vec![g]))
        } else {
            Ok(self.keep(vec![out_rows]))
        }
    }

    /// The global L2 norm of `grads`: tessl's [`SqNormPlan`] over every
    /// non-empty gradient, two dispatches whatever their count (the squares
    /// in pieces through a table of GPU addresses, then an exact integer
    /// sum), so the norm is deterministic, finite for any finite gradients
    /// and rounded once to f64 before its square root. A sync point: it
    /// waits, then reports the first pending fault (an earlier op's) before
    /// the norm; a non-finite gradient makes the sum non-finite, reported as
    /// [`OjasError::NonFinite`] for this op. The table, pieces and result
    /// are this worker's scratch, charged by the caller.
    fn clip_norm(&mut self, grads: &[Arg]) -> Res<Reply> {
        const OP: &str = "clip_grad_norm";
        let views = grads
            .iter()
            .map(|a| self.view(*a))
            .collect::<Res<Vec<_>>>()?;
        // The backend refused empty gradients and an empty list
        // (`clip_grad_norm_dims`), and tessl refuses an empty window, so
        // there is at least one piece: `out` is always written.
        let windows: Vec<SqWindow<'_>> = views
            .iter()
            .map(|v| SqWindow::dense(&v.buf, v.off, DType::F32, v.n))
            .collect();
        let plan = SqNormPlan::new(&self.rt, &windows, OP).map_err(metal_err)?;
        if plan.pieces() == 0 {
            return Err(metal_err(format!("{OP}: no gradient values")));
        }
        let table = self.fresh_from(plan.table_words())?;
        let part = self.fresh(plan.parts_words())?;
        let out = self.fresh(SQ_OUT_WORDS)?;
        plan.encode(
            &self.rt,
            (&table.buf, table.off),
            (&part.buf, part.off),
            (&out.buf, out.off),
            OP,
        )
        .map_err(metal_err)?;
        self.settle(Scan::All, Wait::ClipNorm)?;
        self.report()?;
        let sq = {
            let map = out.buf.try_contents_u32().map_err(metal_err)?;
            let at = out.off / 4;
            decode_sq_norm(&map[at..at + SQ_OUT_WORDS]).map_err(metal_err)?
        };
        if !sq.is_finite() {
            return Err(OjasError::NonFinite { op: OP });
        }
        Ok(Reply::Norm(sq.sqrt() as f32))
    }

    /// Every gradient times `scale` in place, `NORM_SLOTS` gradients per
    /// dispatch; a non-finite product is flagged by the same kernel.
    fn scale(&mut self, op: &'static str, grads: &[Arg], scale: f32) -> Res<Reply> {
        let views = grads
            .iter()
            .map(|a| self.view(*a))
            .collect::<Res<Vec<_>>>()?;
        for a in grads {
            self.writable(op, *a)?;
        }
        let st = self.status(op)?;
        let spare = &self.spare;
        for group in views.chunks(NORM_SLOTS) {
            let (tbl, groups) = norm_table(group)?;
            let used = u32_of(group.len())?;
            self.ktg("ojas_scale_multi", groups, 1, 256, |b| {
                for slot in 0..NORM_SLOTS {
                    match group.get(slot) {
                        Some(v) => bind(b, v, slot),
                        None => set_gpu_buf_offset(b, spare, 4 * slot, slot),
                    }
                }
                bind_st(b, &st, 25);
                b.bind_bytes(&tbl, 26);
                set_u32(b, used, 27);
                set_f32(b, scale, 28);
            })?;
        }
        Ok(Reply::Done)
    }

    /// A GEMM operand for rows `row0..row0 + rows` of a `[_, cols]` matrix:
    /// the view itself when its start is 16-byte aligned, otherwise a copy in
    /// `stage`, which the caller allocated when [`LceGeom`] said some tile
    /// would need it.
    fn rows_operand(
        &self,
        m: &V,
        row0: usize,
        rows: usize,
        cols: usize,
        stage: Option<&V>,
    ) -> Res<TT> {
        let view = sub(m, row0 * cols, rows * cols);
        if view.off.is_multiple_of(16) {
            return self.tt(&view, &[rows, cols]);
        }
        let stage = stage.ok_or_else(|| metal_err("unstaged misaligned GEMM operand"))?;
        let dst = sub(stage, 0, rows * cols);
        self.copy(&view, &dst)?;
        self.tt(&dst, &[rows, cols])
    }

    fn add_into(&self, src: &V, dst: &V, assign: bool) -> Res<()> {
        let n = u32_of(dst.n)?;
        let mode = u32::from(assign) | if self.bf16_accum() { 2 } else { 0 };
        self.k1("ojas_add_into", dst.n, |b| {
            bind(b, src, 0);
            bind(b, dst, 1);
            set_u32(b, n, 2);
            set_u32(b, mode, 3);
        })
    }

    /// Linear cross-entropy, one `[rt, ct]` logits tile at a time. Per row
    /// tile: pass 1 makes every logits tile (tessl GEMM) and merges its
    /// (max, sum of exp) into the rows' running pair; the loss rows follow.
    /// With gradients, pass 2 makes each tile again, turns it into the
    /// gradient of the logits in place (with one vocabulary tile, the tile
    /// pass 1 left is reused rather than remade), and adds `G @ W_tile` into
    /// grad_input's rows and `G^T @ x_tile` into grad_weight's rows, each
    /// only for a gradient `g.grads` asks for (a frozen head gets neither
    /// the `[V, d]` output nor its GEMMs). The
    /// targets were range-checked, and `valid` counted, on the host. A
    /// `geom.w_half` (bf16) weight is scanned on its bits, and each `[ct, d]`
    /// weight tile is widened into the stage buffer when it is used, so no
    /// f32 copy of the whole table exists.
    fn linear_ce(
        &mut self,
        x: Arg,
        w: Arg,
        t: Arg,
        g: LceGeom,
        ignore: Option<u32>,
        valid: u32,
    ) -> Res<Reply> {
        const OP: &str = "linear_cross_entropy_mean";
        let (xv, tv) = (self.view(x)?, self.view(t)?);
        let wv = if g.w_half {
            LceWeight::Half(self.half_view(w)?)
        } else {
            LceWeight::F32(self.view(w)?)
        };
        let (n, d, v) = (g.n, g.d, g.v);
        if xv.n != n * d || wv.n() != v * d || tv.n != n {
            return Err(metal_err(format!(
                "{OP}: windows do not match the dimensions"
            )));
        }
        let vocab = u32_of(v)?;
        let (has_ignore, ignore_id) = (u32::from(ignore.is_some()), ignore.unwrap_or(0));
        let loss = self.fresh(1)?;
        let gx = g.grads.input.then(|| self.fresh(n * d)).transpose()?;
        let gw = g.grads.weight.then(|| self.fresh(v * d)).transpose()?;
        let tile = self.fresh(g.rt * g.ct)?;
        let stats = self.fresh(4 * g.rt)?;
        let loss_rows = self.fresh(n)?;
        let sum = self.fresh(1)?;
        let gx_tmp = g.grads.input.then(|| self.fresh(g.rt * d)).transpose()?;
        let gw_tmp = g.grads.weight.then(|| self.fresh(g.ct * d)).transpose()?;
        let stage_x = if g.stage_x {
            Some(self.fresh(g.rt * d)?)
        } else {
            None
        };
        let stage_w = if g.stage_w {
            Some(self.fresh(g.ct * d)?)
        } else {
            None
        };
        let st = self.status(OP)?;
        self.check(&st, &xv, ST_IN)?;
        match &wv {
            LceWeight::F32(wv) => self.check_operand(&st, w, wv, ST_IN)?,
            LceWeight::Half(wh) => self.check_half_operand(&st, w, wh, ST_IN)?,
        }
        let one_col_tile = g.ct >= v;
        for row0 in (0..n).step_by(g.rt) {
            let rr = g.rt.min(n - row0);
            let rr_u = u32_of(rr)?;
            let x_t = self.rows_operand(&xv, row0, rr, d, stage_x.as_ref())?;
            let x_v = sub(&xv, row0 * d, rr * d);
            let t_rows = sub(&tv, row0, rr);
            for pass in 0..if g.grads.any() { 2 } else { 1 } {
                for (ci, col0) in (0..v).step_by(g.ct).enumerate() {
                    let cc = g.ct.min(v - col0);
                    let (cc_u, col0_u) = (u32_of(cc)?, u32_of(col0)?);
                    let (w_t, w_v) = match &wv {
                        LceWeight::F32(wv) => (
                            self.rows_operand(wv, col0, cc, d, stage_w.as_ref())?,
                            sub(wv, col0 * d, cc * d),
                        ),
                        // Nothing else writes the stage, so with one
                        // vocabulary tile the first widening serves every
                        // row tile and both passes.
                        LceWeight::Half(wh) => {
                            let stage = stage_w
                                .as_ref()
                                .ok_or_else(|| metal_err("unstaged bf16 weight tile"))?;
                            let dst = sub(stage, 0, cc * d);
                            if !one_col_tile || (pass == 0 && row0 == 0) {
                                self.widen_into(wh, col0 * d, &dst)?;
                            }
                            (self.tt(&dst, &[cc, d])?, dst)
                        }
                    };
                    let tile_t = self.tt(&tile, &[rr, cc])?;
                    let tile_v = sub(&tile, 0, rr * cc);
                    // With one vocabulary tile, pass 1 left this row tile's
                    // logits in `tile` (the stats kernel only reads it), so
                    // pass 2 starts from them instead of a second GEMM.
                    if pass == 0 || !one_col_tile {
                        if self.bf16_accum() {
                            self.gemm_nt(Lane::Bf16Accum, &x_v, &w_v, &tile_v, rr, d, cc)?;
                        } else {
                            GemmOperands::ExactF32
                                .nt(&x_t, &w_t, &tile_t)
                                .map_err(metal_err)?;
                        }
                    }
                    if pass == 0 {
                        let bf16 = u32::from(self.bf16_accum());
                        self.ktg("ojas_lce_stats", rr, 1, 256, |b| {
                            bind(b, &tile, 0);
                            bind(b, &t_rows, 1);
                            bind_st(b, &st, 2);
                            bind(b, &stats, 3);
                            set_u32(b, rr_u, 4);
                            set_u32(b, cc_u, 5);
                            set_u32(b, col0_u, 6);
                            set_u32(b, u32::from(ci == 0), 7);
                            set_u32(b, bf16, 8);
                        })?;
                        continue;
                    }
                    self.k2("ojas_lce_grad", cc, rr, |b| {
                        bind(b, &tile, 0);
                        bind(b, &t_rows, 1);
                        bind_st(b, &st, 2);
                        bind(b, &stats, 3);
                        set_u32(b, rr_u, 4);
                        set_u32(b, cc_u, 5);
                        set_u32(b, col0_u, 6);
                        set_u32(b, vocab, 7);
                        set_u32(b, has_ignore, 8);
                        set_u32(b, ignore_id, 9);
                        set_u32(b, valid, 10);
                    })?;
                    if let (Some(gx), Some(gx_tmp)) = (&gx, &gx_tmp) {
                        let gx_rows = sub(gx_tmp, 0, rr * d);
                        if self.bf16_accum() {
                            self.gemm_nn(Lane::Bf16Accum, &tile_v, &w_v, &gx_rows, rr, cc, d)?;
                        } else {
                            GemmOperands::ExactF32
                                .nn(&tile_t, &w_t, &self.tt(&gx_rows, &[rr, d])?)
                                .map_err(metal_err)?;
                        }
                        self.add_into(&gx_rows, &sub(gx, row0 * d, rr * d), ci == 0)?;
                    }
                    if let (Some(gw), Some(gw_tmp)) = (&gw, &gw_tmp) {
                        let gw_rows = sub(gw_tmp, 0, cc * d);
                        if self.bf16_accum() {
                            self.gemm_tn(Lane::Bf16Accum, &tile_v, &x_v, &gw_rows, cc, rr, d)?;
                        } else {
                            GemmOperands::ExactF32
                                .tn(&tile_t, &x_t, &self.tt(&gw_rows, &[cc, d])?)
                                .map_err(metal_err)?;
                        }
                        self.add_into(&gw_rows, &sub(gw, col0 * d, cc * d), row0 == 0)?;
                    }
                }
                if pass == 0 {
                    let loss_out = sub(&loss_rows, row0, rr);
                    self.k1("ojas_lce_loss", rr, |b| {
                        bind(b, &stats, 0);
                        bind(b, &t_rows, 1);
                        bind(b, &loss_out, 2);
                        set_u32(b, rr_u, 3);
                        set_u32(b, vocab, 4);
                        set_u32(b, has_ignore, 5);
                        set_u32(b, ignore_id, 6);
                    })?;
                }
            }
        }
        self.reduce(&loss_rows, 0, None, &sum.buf, 0)?;
        self.k1("ojas_ce_mean", 1, |b| {
            bind(b, &sum, 0);
            set_u32(b, valid, 1);
            bind(b, &loss, 2);
        })?;
        self.check(&st, &loss, ST_OUT)?;
        // The order `MetalBackend::linear_cross_entropy_mean` unpacks: the
        // loss, then each gradient asked for, the input's first.
        let mut outs = vec![loss];
        for grad in [gx, gw].into_iter().flatten() {
            self.check(&st, &grad, ST_OUT)?;
            outs.push(grad);
        }
        Ok(self.keep(outs))
    }

    /// One threadgroup of [`CA_THREADS`] per (query, head) and batch; the
    /// finite checks are inside `ojas_cached_attn` / `tessl_cached_attn_typed`.
    fn cached_attn(
        &mut self,
        q: Arg,
        k: Arg,
        v: Arg,
        kv_dtype: KvDtype,
        dims: [u32; 8],
    ) -> Res<Reply> {
        const OP: &str = "cached_attention_forward";
        let [batch, tq, heads, kv_heads, d, cap, kv_len, window] = dims;
        if tq == 0 || tq > kv_len {
            return Err(metal_err(format!(
                "{OP}: {tq} queries over kv_len {kv_len}"
            )));
        }
        let origin = cached_attn_origin(tq, kv_len, window);
        let span = (kv_len - origin) as usize;
        if d > ATTN_MAX_GENERAL_HEAD_DIM {
            return Err(OjasError::UnsupportedHeadDim {
                head_dim: d,
                limit: ATTN_MAX_GENERAL_HEAD_DIM,
            });
        }
        let scale = sdpa_scale(d)?;
        let qv = self.view(q)?;
        let out = self.fresh(qv.n)?;
        let st = self.status(OP)?;
        let groups = tq as usize * heads as usize;
        let rows = groups * batch as usize;
        let splits = cached_attn_splits(rows, span);
        let chunk = u32_of(span.div_ceil(splits))?;
        // Splits > 1 write (max, sum, output) per split here for the merge.
        let part = if splits > 1 {
            let n = cached_attn_part(rows, span, d as usize)
                .ok_or_else(|| metal_err(format!("{OP}: split scratch overflows")))?;
            self.fresh(n)?
        } else {
            out.clone()
        };
        let splits = u32_of(splits)?;
        let splits_flag = splits | if self.bf16_accum() { 0x8000_0000 } else { 0 };
        if kv_dtype == KvDtype::F32 {
            let (kv, vv) = (self.view(k)?, self.view(v)?);
            self.ktg(
                "ojas_cached_attn",
                groups * splits as usize,
                batch as usize,
                CA_THREADS,
                |b| {
                    bind(b, &qv, 0);
                    bind(b, &kv, 1);
                    bind(b, &vv, 2);
                    bind(b, &out, 3);
                    bind_st(b, &st, 4);
                    set_u32(b, tq, 5);
                    set_u32(b, heads, 6);
                    set_u32(b, kv_heads, 7);
                    set_u32(b, d, 8);
                    set_u32(b, cap, 9);
                    set_u32(b, kv_len, 10);
                    set_f32(b, scale, 11);
                    set_u32(b, splits_flag, 12);
                    set_u32(b, chunk, 13);
                    bind(b, &part, 14);
                    set_u32(b, window, 15);
                    set_u32(b, origin, 16);
                },
            )?;
        } else {
            let (kv, vv) = (self.typed_view(k, kv_dtype)?, self.typed_view(v, kv_dtype)?);
            let (k_first, v_first) = (u32_of(kv.first)?, u32_of(vv.first)?);
            self.ktg(
                "tessl_cached_attn_typed",
                groups * splits as usize,
                batch as usize,
                CA_THREADS,
                |b| {
                    bind(b, &qv, 0);
                    set_gpu_buf_offset(b, &kv.buf, kv.base, 1);
                    set_gpu_buf_offset(b, &vv.buf, vv.base, 2);
                    bind(b, &out, 3);
                    bind_st(b, &st, 4);
                    set_u32(b, tq, 5);
                    set_u32(b, heads, 6);
                    set_u32(b, kv_heads, 7);
                    set_u32(b, d, 8);
                    set_u32(b, cap, 9);
                    set_u32(b, kv_len, 10);
                    set_f32(b, scale, 11);
                    set_u32(b, splits_flag, 12);
                    set_u32(b, chunk, 13);
                    bind(b, &part, 14);
                    set_u32(b, window, 15);
                    set_u32(b, origin, 16);
                    set_u32(b, kv_dtype.tag(), 17);
                    set_u32(b, k_first, 18);
                    set_u32(b, v_first, 19);
                },
            )?;
        }
        if splits > 1 {
            let merge_kernel = if kv_dtype == KvDtype::F32 {
                "ojas_cached_attn_merge"
            } else {
                "tessl_kv_attn_merge"
            };
            self.ktg(merge_kernel, groups, batch as usize, d as usize, |b| {
                bind(b, &part, 0);
                bind(b, &out, 1);
                bind_st(b, &st, 2);
                set_u32(b, d, 3);
                set_u32(b, splits_flag, 4);
            })?;
        }
        Ok(self.keep(vec![out]))
    }

    /// Check `src`, then `ojas_kv_write` / `tessl_kv_write_typed` copies it in
    /// only if it was finite.
    #[allow(clippy::too_many_arguments)]
    fn kv_write(
        &mut self,
        cache: Arg,
        src: Arg,
        cache_dtype: KvDtype,
        src_dtype: KvDtype,
        batch: u32,
        tn: u32,
        cap: u32,
        row: u32,
        at: u32,
    ) -> Res<Reply> {
        const OP: &str = "kv_cache_write";
        self.writable(OP, cache)?;
        let span = u32_of(tn as usize * row as usize)?;
        let cap_span = u32_of(cap as usize * row as usize)?;
        if tn > cap || cap == 0 {
            return Err(metal_err(format!(
                "{OP}: {tn} positions over a {cap}-slot ring"
            )));
        }
        let at_slot = at % cap;
        let expected_src = batch as usize * span as usize;
        let expected_cache = batch as usize * cap_span as usize;
        let st = self.status(OP)?;
        if cache_dtype == KvDtype::F32 && src_dtype == KvDtype::F32 {
            let (cv, sv) = (self.view(cache)?, self.view(src)?);
            if sv.n != expected_src || cv.n != expected_cache {
                return Err(metal_err(format!(
                    "{OP}: windows do not match the dimensions"
                )));
            }
            let n = u32_of(sv.n)?;
            self.check(&st, &sv, ST_IN)?;
            self.k1("ojas_kv_write", sv.n, |b| {
                bind(b, &sv, 0);
                bind(b, &cv, 1);
                bind_st(b, &st, 2);
                set_u32(b, n, 3);
                set_u32(b, span, 4);
                set_u32(b, cap_span, 5);
                set_u32(b, at_slot, 6);
                set_u32(b, row, 7);
                set_u32(b, cap, 8);
            })?;
            return Ok(Reply::Done);
        }
        let cv = self.typed_view(cache, cache_dtype)?;
        let sv = self.typed_view(src, src_dtype)?;
        if sv.n != expected_src || cv.n != expected_cache {
            return Err(metal_err(format!(
                "{OP}: windows do not match the dimensions"
            )));
        }
        let (n, cache_first, src_first) = (u32_of(sv.n)?, u32_of(cv.first)?, u32_of(sv.first)?);
        self.check_typed(&st, &sv, ST_IN)?;
        self.k1("tessl_kv_write_typed", sv.n, |b| {
            set_gpu_buf_offset(b, &sv.buf, sv.base, 0);
            set_gpu_buf_offset(b, &cv.buf, cv.base, 1);
            bind_st(b, &st, 2);
            set_u32(b, n, 3);
            set_u32(b, span, 4);
            set_u32(b, cap_span, 5);
            set_u32(b, at_slot, 6);
            set_u32(b, row, 7);
            set_u32(b, cap, 8);
            set_u32(b, cache_dtype.tag(), 9);
            set_u32(b, src_dtype.tag(), 10);
            set_u32(b, cache_first, 11);
            set_u32(b, src_first, 12);
        })?;
        Ok(Reply::Done)
    }

    /// Check `src` finiteness and `slot_mapping` bounds on device, then write
    /// `src` into `pool` only if neither raised `ST_IN`.
    #[allow(clippy::too_many_arguments)]
    fn paged_kv_write(
        &mut self,
        pool: Arg,
        src: Arg,
        slot_mapping: Arg,
        pool_dtype: KvDtype,
        src_dtype: KvDtype,
        num_tokens: u32,
        row: u32,
        total_slots: u32,
        check_slots: bool,
    ) -> Res<Reply> {
        const OP: &str = "paged_kv_cache_write";
        self.writable(OP, pool)?;
        let pv = self.typed_view(pool, pool_dtype)?;
        let sv = self.typed_view(src, src_dtype)?;
        let smv = self.view(slot_mapping)?;
        let expected_src = num_tokens as usize * row as usize;
        let expected_pool = total_slots as usize * row as usize;
        if sv.n != expected_src || pv.n != expected_pool || smv.n != num_tokens as usize {
            return Err(metal_err(format!(
                "{OP}: windows do not match the dimensions"
            )));
        }
        let (n, pool_first, src_first) = (u32_of(sv.n)?, u32_of(pv.first)?, u32_of(sv.first)?);
        let st = self.status(OP)?;
        self.check_typed(&st, &sv, ST_IN)?;
        if check_slots {
            self.k1(
                "tessl_paged_kv_check",
                smv.n.div_ceil(CHECK_PER_THREAD),
                |b| {
                    bind(b, &smv, 0);
                    bind_st(b, &st, 1);
                    set_u32(b, num_tokens, 2);
                    set_u32(b, total_slots, 3);
                },
            )?;
        }
        self.k1("tessl_paged_kv_write", sv.n, |b| {
            set_gpu_buf_offset(b, &sv.buf, sv.base, 0);
            bind(b, &smv, 1);
            set_gpu_buf_offset(b, &pv.buf, pv.base, 2);
            bind_st(b, &st, 3);
            set_u32(b, n, 4);
            set_u32(b, row, 5);
            set_u32(b, total_slots, 6);
            set_u32(b, pool_dtype.tag(), 7);
            set_u32(b, src_dtype.tag(), 8);
            set_u32(b, pool_first, 9);
            set_u32(b, src_first, 10);
        })?;
        Ok(Reply::Done)
    }

    /// Native paged attention with on-device bounds/finiteness checks and
    /// split-KV merge via `tessl_kv_attn_merge`.
    #[allow(clippy::too_many_arguments)]
    fn paged_attn(
        &mut self,
        q: Arg,
        k_pool: Arg,
        v_pool: Arg,
        block_tables: Arg,
        context_lens: Arg,
        query_offsets: Arg,
        kv_dtype: KvDtype,
        dims: [u32; 10],
    ) -> Res<Reply> {
        const OP: &str = "paged_attention_forward";
        let [total_q, num_seqs, max_blocks_per_seq, num_blocks, block_size, heads, kv_heads, d, window, splits] =
            dims;
        if d > ATTN_MAX_GENERAL_HEAD_DIM {
            return Err(OjasError::UnsupportedHeadDim {
                head_dim: d,
                limit: ATTN_MAX_GENERAL_HEAD_DIM,
            });
        }
        let scale = sdpa_scale(d)?;
        let qv = self.view(q)?;
        let kv = self.typed_view(k_pool, kv_dtype)?;
        let vv = self.typed_view(v_pool, kv_dtype)?;
        let btv = self.view(block_tables)?;
        let clv = self.view(context_lens)?;
        let qov = self.view(query_offsets)?;
        let out = self.fresh(qv.n)?;
        let st = self.status(OP)?;
        let groups = total_q as usize * heads as usize;
        let splits_usize = splits.max(1) as usize;
        let part = if splits_usize > 1 {
            let n = cached_attention_partial_elems(groups, splits_usize, d as usize)
                .ok_or_else(|| metal_err(format!("{OP}: split scratch overflows")))?;
            self.fresh(n)?
        } else {
            out.clone()
        };
        let splits_u32 = u32_of(splits_usize)?;
        let splits_flag = splits_u32 | if self.bf16_accum() { 0x8000_0000 } else { 0 };
        let (k_first, v_first) = (u32_of(kv.first)?, u32_of(vv.first)?);
        self.ktg(
            "tessl_paged_attn",
            groups * splits_usize,
            1,
            CA_THREADS,
            |b| {
                bind(b, &qv, 0);
                set_gpu_buf_offset(b, &kv.buf, kv.base, 1);
                set_gpu_buf_offset(b, &vv.buf, vv.base, 2);
                bind(b, &btv, 3);
                bind(b, &clv, 4);
                bind(b, &qov, 5);
                bind(b, &out, 6);
                bind_st(b, &st, 7);
                set_u32(b, total_q, 8);
                set_u32(b, num_seqs, 9);
                set_u32(b, max_blocks_per_seq, 10);
                set_u32(b, num_blocks, 11);
                set_u32(b, block_size, 12);
                set_u32(b, heads, 13);
                set_u32(b, kv_heads, 14);
                set_u32(b, d, 15);
                set_f32(b, scale, 16);
                set_u32(b, splits_flag, 17);
                bind(b, &part, 18);
                set_u32(b, window, 19);
                set_u32(b, kv_dtype.tag(), 20);
                set_u32(b, k_first, 21);
                set_u32(b, v_first, 22);
            },
        )?;
        if splits_usize > 1 {
            self.ktg("tessl_kv_attn_merge", groups, 1, d as usize, |b| {
                bind(b, &part, 0);
                bind(b, &out, 1);
                bind_st(b, &st, 2);
                set_u32(b, d, 3);
                set_u32(b, splits_flag, 4);
            })?;
        }
        Ok(self.keep(vec![out]))
    }

    /// `ojas_acc_check` decides (inputs and every sum finite), then
    /// `ojas_acc_apply` adds in place only if no status word is set. A shared
    /// accumulator is first copied into a new buffer, which takes the add.
    fn accumulate(&mut self, acc: Arg, g: Arg, in_place: bool) -> Res<Reply> {
        const OP: &str = "accumulate_grad";
        if in_place {
            self.writable(OP, acc)?;
        }
        let (av, gv) = (self.view(acc)?, self.view(g)?);
        let n = u32_of(av.n)?;
        let n_flag = n | if self.bf16_accum() { 0x8000_0000 } else { 0 };
        let target = if in_place {
            av
        } else {
            let out = self.fresh(av.n)?;
            self.copy(&av, &out)?;
            out
        };
        let st = self.status(OP)?;
        for name in ["ojas_acc_check", "ojas_acc_apply"] {
            self.k1(name, target.n.div_ceil(CHECK_PER_THREAD), |b| {
                bind(b, &target, 0);
                bind(b, &gv, 1);
                bind_st(b, &st, 2);
                set_u32(b, n_flag, 3);
            })?;
        }
        Ok(if in_place {
            Reply::Done
        } else {
            self.keep(vec![target])
        })
    }

    /// `ojas_adamw_check` decides the whole step (inputs and every new p, m,
    /// v finite), then `ojas_adamw_apply`, in the same command buffer, writes
    /// in place only if this call's status words are clear. No wait, no copies.
    fn adamw(&mut self, p: Arg, g: Arg, m: Arg, v: Arg, scalars: &[f32; 8]) -> Res<Reply> {
        const OP: &str = "adamw_step";
        for written in [p, m, v] {
            self.writable(OP, written)?;
        }
        let (pv, gv, mv, vv) = (self.view(p)?, self.view(g)?, self.view(m)?, self.view(v)?);
        let n = pv.n;
        let n_u = u32_of(n)?;
        let bytes: Vec<u8> = scalars.iter().flat_map(|x| x.to_ne_bytes()).collect();
        let st = self.status(OP)?;
        for name in ["ojas_adamw_check", "ojas_adamw_apply"] {
            self.k1(name, n, |b| {
                bind(b, &pv, 0);
                bind(b, &gv, 1);
                bind(b, &mv, 2);
                bind(b, &vv, 3);
                bind_st(b, &st, 4);
                set_u32(b, n_u, 5);
                b.bind_bytes(&bytes, 6);
            })?;
        }
        Ok(Reply::Done)
    }

    /// Fused multi-tensor AdamW step: every entry runs `ojas_adamw_check` into
    /// one shared status slot before any entry runs `ojas_adamw_apply`, all in
    /// one command buffer with zero host wait and all-or-nothing rollback.
    fn adamw_batch(&mut self, entries: &[crate::link::AdamWBatchArgs]) -> Res<Reply> {
        const OP: &str = "adamw_step_batch";
        if entries.is_empty() {
            return Ok(Reply::Done);
        }
        let mut prepared = Vec::with_capacity(entries.len());
        for e in entries {
            for written in [e.p, e.m, e.v] {
                self.writable(OP, written)?;
            }
            let (pv, gv, mv, vv) = (
                self.view(e.p)?,
                self.view(e.g)?,
                self.view(e.m)?,
                self.view(e.v)?,
            );
            let n = pv.n;
            let n_u = u32_of(n)?;
            let bytes: Vec<u8> = e.scalars.iter().flat_map(|x| x.to_ne_bytes()).collect();
            prepared.push((pv, gv, mv, vv, n, n_u, bytes));
        }
        let st = self.status(OP)?;
        for (pv, gv, mv, vv, n, n_u, bytes) in &prepared {
            self.k1("ojas_adamw_check", *n, |b| {
                bind(b, pv, 0);
                bind(b, gv, 1);
                bind(b, mv, 2);
                bind(b, vv, 3);
                bind_st(b, &st, 4);
                set_u32(b, *n_u, 5);
                b.bind_bytes(bytes, 6);
            })?;
        }
        for (pv, gv, mv, vv, n, n_u, bytes) in &prepared {
            self.k1("ojas_adamw_apply", *n, |b| {
                bind(b, pv, 0);
                bind(b, gv, 1);
                bind(b, mv, 2);
                bind(b, vv, 3);
                bind_st(b, &st, 4);
                set_u32(b, *n_u, 5);
                b.bind_bytes(bytes, 6);
            })?;
        }
        Ok(Reply::Done)
    }

    /// Check all gradients on device for finiteness and optional `|v| <= max_abs`
    /// using one shared status slot, then settle once.
    fn check_grads_finite(&mut self, grads: &[Arg], max_abs: Option<f32>) -> Res<Reply> {
        const OP: &str = "check_grads_finite";
        if grads.is_empty() {
            return Ok(Reply::Done);
        }
        let mut views = Vec::with_capacity(grads.len());
        for &g in grads {
            let v = self.view(g)?;
            let n_u = u32_of(v.n)?;
            views.push((v, n_u));
        }
        let (has_limit, limit) = match max_abs {
            Some(l) => (1u32, l),
            None => (0u32, 0.0f32),
        };
        let st = self.status(OP)?;
        for (v, n_u) in &views {
            self.k1(
                "ojas_check_finite_bound",
                v.n.div_ceil(CHECK_PER_THREAD),
                |b| {
                    bind(b, v, 0);
                    bind_st(b, &st, 1);
                    set_u32(b, *n_u, 2);
                    set_u32(b, ST_IN, 3);
                    set_u32(b, has_limit, 4);
                    set_f32(b, limit, 5);
                },
            )?;
        }
        self.settle(Scan::All, Wait::Sync)?;
        Ok(Reply::Done)
    }

    /// Momentum, Nesterov, five Newton-Schulz iterations with tessl GEMMs,
    /// then the update. Written back only if every stage is finite.
    ///
    /// With `bf16` (`Ns5Precision::Bf16`) the iterate holds bf16 values in
    /// f32 buffers and every stage rounds its output as the CPU reference
    /// does: the cast, the norm and `norm + eps`, the division, each GEMM
    /// output and each `axpby` (`ojas_axpby_bf16`). The GEMMs take tessl's
    /// bf16 operand lane (f32 accumulation) when the device has TensorOps,
    /// and exact f32 otherwise; on bf16 operands the two compute the same
    /// products.
    #[allow(clippy::too_many_arguments)]
    fn muon(
        &mut self,
        p: Arg,
        g: Arg,
        m: Arg,
        rows: usize,
        cols: usize,
        momentum: f32,
        nesterov: bool,
        decay: f32,
        alpha: f32,
        bf16: bool,
    ) -> Res<Reply> {
        const OP: &str = "muon_ns5_step";
        for written in [p, m] {
            self.writable(OP, written)?;
        }
        let (pv, gv, mv) = (self.view(p)?, self.view(g)?, self.view(m)?);
        let n = pv.n;
        let transposed = rows > cols;
        let (r, c) = if transposed {
            (cols, rows)
        } else {
            (rows, cols)
        };
        let st = self.status(OP)?;
        for x in [&pv, &gv, &mv] {
            self.check(&st, x, ST_IN)?;
        }
        let buf = self.fresh(n)?;
        self.axpby("ojas_axpby", &mv, &gv, &buf, momentum, 1.0)?;
        self.check(&st, &buf, ST_OUT)?;
        let update = if nesterov {
            let u = self.fresh(n)?;
            self.axpby("ojas_axpby_fma", &gv, &buf, &u, 1.0, momentum)?;
            u
        } else {
            buf.clone()
        };
        let x = self.fresh(n)?;
        // Rounds a value to bf16 in place under bf16; nothing otherwise.
        let round = |v: &V| {
            if bf16 {
                self.round_bf16_into(v, v)
            } else {
                Ok(())
            }
        };
        if transposed {
            transpose_f32_into(&self.tt(&update, &[rows, cols])?, &self.tt(&x, &[r, c])?)
                .map_err(metal_err)?;
        } else {
            self.copy(&update, &x)?;
        }
        round(&x)?;
        let stats = self.fresh(3)?;
        self.reduce(&x, 1, None, &stats.buf, 0)?;
        self.reduce(&x, 2, Some((&stats.buf, 0)), &stats.buf, 1)?;
        let denom = if bf16 {
            "ojas_ns_denom_bf16"
        } else {
            "ojas_ns_denom"
        };
        self.k1(denom, 1, |b| {
            bind(b, &stats, 0);
            bind_st(b, &st, 1);
            set_f32(b, MUON_NS_EPS as f32, 2);
        })?;
        let n_u = u32_of(n)?;
        self.k1("ojas_div_scalar", n, |b| {
            bind(b, &x, 0);
            bind(b, &x, 1);
            set_u32(b, n_u, 2);
            bind(b, &stats, 3);
            set_u32(b, 2, 4);
        })?;
        round(&x)?;
        let lane = self.gemm_lane(if bf16 { Lane::Bf16 } else { Lane::ExactF32 });
        let a = self.fresh(r * r)?;
        let a2 = self.fresh(r * r)?;
        let bm = self.fresh(r * r)?;
        let bx = self.fresh(n)?;
        let x_t = self.tt(&x, &[r, c])?;
        let a_t = self.tt(&a, &[r, r])?;
        let a2_t = self.tt(&a2, &[r, r])?;
        let bm_t = self.tt(&bm, &[r, r])?;
        let bx_t = self.tt(&bx, &[r, c])?;
        // Each GEMM output is rounded under bf16 before the combination
        // reads it: B = r(r(b A) + r(c r(A A))), X = r(r(a X) + r(B X)); the
        // 1.0 multiple of a bf16 value is exact.
        let comb = if bf16 {
            "ojas_axpby_bf16"
        } else {
            "ojas_axpby"
        };
        for _ in 0..5 {
            if self.bf16_accum() {
                self.gemm_nt(Lane::Bf16Accum, &x, &x, &a, r, c, r)?;
            } else {
                lane.nt(&x_t, &x_t, &a_t).map_err(metal_err)?;
            }
            round(&a)?;
            if self.bf16_accum() {
                self.gemm_nn(Lane::Bf16Accum, &a, &a, &a2, r, r, r)?;
            } else {
                lane.nn(&a_t, &a_t, &a2_t).map_err(metal_err)?;
            }
            round(&a2)?;
            self.axpby(comb, &a, &a2, &bm, MUON_NS5_B as f32, MUON_NS5_C as f32)?;
            if self.bf16_accum() {
                self.gemm_nn(Lane::Bf16Accum, &bm, &x, &bx, r, r, c)?;
            } else {
                lane.nn(&bm_t, &x_t, &bx_t).map_err(metal_err)?;
            }
            round(&bx)?;
            self.axpby(comb, &x, &bx, &x, MUON_NS5_A as f32, 1.0)?;
            self.check(&st, &x, ST_OUT)?;
        }
        let ortho = if transposed {
            let o = self.fresh(n)?;
            transpose_f32_into(&x_t, &self.tt(&o, &[rows, cols])?).map_err(metal_err)?;
            o
        } else {
            x
        };
        let new_p = self.fresh(n)?;
        self.axpby("ojas_axpby_fma", &pv, &ortho, &new_p, decay, alpha)?;
        self.check(&st, &new_p, ST_OUT)?;
        // Committed on the device only if every check above passed, so the
        // step needs no wait, neither before the write-back nor
        // after it.
        self.copy_if_clean(&st, &new_p, &pv)?;
        self.copy_if_clean(&st, &buf, &mv)?;
        Ok(Reply::Done)
    }
}

mod cnn_dev;
#[cfg(test)]
mod dequant_ring;
mod enc_bwd_dev;
mod gemma_dev;
mod vision_bwd_dev;
mod vision_dev;
#[cfg(test)]
mod wait_timeout_adv;

#[cfg(test)]
mod tests {
    use super::*;

    use ojas_core::{BackendCore, BackendModule, Budget, Tensor};

    /// The bias-gradient grid is one SIMD-group per head, and a head count
    /// whose grid does not fit `usize` is refused, not wrapped.
    #[test]
    fn the_gate_dbias_grid_is_one_simd_group_per_head_and_refuses_overflow() {
        assert_eq!(gate_dbias_threads(0).expect("no heads"), 0);
        assert_eq!(gate_dbias_threads(12).expect("12 heads"), 12 * 32);
        let r = gate_dbias_threads(usize::MAX / GATE_DBIAS_LANES + 1);
        assert!(
            matches!(
                &r,
                Err(OjasError::OutOfRange {
                    op: "gate_dbias_threads",
                    ..
                })
            ),
            "{r:?}"
        );
    }

    /// Every public op indexes elements with 32 bits, so no op on the
    /// backend can ask for more than the device's buffer limit (about
    /// 36 GiB here); the worker's own allocation is the lowest layer that
    /// can, and nothing is resident when tessl refuses it.
    fn oversize_worker() -> (Worker, Arc<Waits>) {
        let waits = Arc::new(Waits::default());
        let w = Worker::open(
            Arc::clone(&waits),
            Budget::new(1 << 44),
            Arc::new(crate::link::CancelState::default()),
        )
        .expect("Metal device");
        (w, waits)
    }

    /// A request past the device's limit, through tessl's real allocator
    /// (nothing injected), is `CapacityExceeded` at once: no waited commit
    /// and no second try, whichever of tessl's permanent refusals it is.
    #[test]
    fn a_real_oversize_allocation_is_capacity_exceeded_without_a_retry() {
        let (w, waits) = oversize_worker();
        let before = waits.snapshot();
        for bytes in [1usize << 50, 1 << 46, isize::MAX as usize, usize::MAX] {
            let r = w.alloc(bytes);
            assert!(
                matches!(&r, Err(OjasError::CapacityExceeded { requested, .. }) if *requested == bytes as u64),
                "{bytes}: {:?}",
                r.map(|_| ())
            );
        }
        assert_eq!(
            waits.snapshot(),
            before,
            "a permanent refusal is not retried behind a commit"
        );
        assert_eq!(
            w.book.borrow().alloc_since_wait,
            0,
            "a refused allocation is not counted"
        );
    }

    /// gdn backward's scratch goes through the same classification: a
    /// workspace past the device limit (tessl sizes it from the dims alone,
    /// so no operand exists) is `CapacityExceeded`, and one that tessl
    /// rejects as malformed stays `Backend`.
    #[test]
    fn a_real_oversize_gdn_workspace_is_capacity_exceeded() {
        let (w, waits) = oversize_worker();
        let before = waits.snapshot();
        // heads 64 at this seq is ~516 GiB, under the 1 TiB bar, so the
        // classification below never ran. heads 256 is ~2 TiB and still
        // inside tessl's shape check.
        let huge = GdnTrainDims {
            batch: 1,
            seq: 1 << 20,
            heads: 256,
            v_dim: 128,
        };
        assert!(GdnTrainWorkspace::bytes_for(huge) > 1 << 40);
        let r = w.gdn_workspace(huge);
        assert!(
            matches!(&r, Err(OjasError::CapacityExceeded { .. })),
            "{:?}",
            r.map(|_| ())
        );
        assert_eq!(waits.snapshot(), before);
        let bad = GdnTrainDims {
            batch: 1,
            seq: 1,
            heads: 1,
            v_dim: 7,
        };
        let r = w.gdn_workspace(bad);
        assert!(
            matches!(&r, Err(OjasError::Backend { .. })),
            "{:?}",
            r.map(|_| ())
        );
    }

    /// The matcher against tessl's three real allocation failures and
    /// against ones that are not allocation failures.
    #[test]
    fn classify_alloc_reads_tessls_failures() {
        let _lease = crate::gauge::lease();
        let rt = GpuRuntime::new().expect("Metal device");
        let real = rt
            .alloc_buffer(usize::MAX)
            .map(|_| ())
            .expect_err("past any device");
        assert_eq!(classify_alloc(&real), AllocFailure::Limit, "{real}");
        for e in [
            "rounded buffer size exceeds device limit",
            "buffer request 9 exceeds host/device allocation limit",
        ] {
            assert_eq!(classify_alloc(e), AllocFailure::Limit, "{e}");
        }
        assert_eq!(
            classify_alloc("newBuffer(4096) failed"),
            AllocFailure::Exhausted
        );
        for e in [
            "",
            "newBuffer failed",
            "pipeline 'x' not found",
            "poisoned: newBuffer(1) failed later",
        ] {
            assert_eq!(classify_alloc(e), AllocFailure::Other, "{e:?}");
        }
    }

    /// tessl's own permanent refusal, not a hand-written string, through
    /// `retrying`: `CapacityExceeded` with the caller's size after one
    /// attempt (a permanent refusal is neither retried nor waited on).
    #[test]
    fn tessls_real_refusal_is_capacity_exceeded_without_a_retry() {
        let (w, waits) = oversize_worker();
        let before = waits.snapshot();
        let mut calls = 0;
        let r: Res<()> = w.retrying(usize::MAX, || {
            calls += 1;
            w.rt.alloc_buffer(usize::MAX).map(|_| ())
        });
        assert!(
            matches!(&r, Err(OjasError::CapacityExceeded { requested, .. }) if *requested == usize::MAX as u64),
            "{r:?}"
        );
        assert_eq!(calls, 1);
        assert_eq!(waits.snapshot(), before);
    }

    /// A device refusal is retried behind a waited commit, then after the
    /// pool is trimmed, and is `CapacityExceeded` only if both fail; one
    /// that is not an allocation failure is neither retried nor capacity.
    #[test]
    fn a_device_refusal_takes_both_retries_and_other_errors_none() {
        let (w, waits) = oversize_worker();
        let mut calls = 0;
        let r: Res<()> = w.retrying(8, || {
            calls += 1;
            Err("newBuffer(8) failed".to_string())
        });
        assert!(
            matches!(r, Err(OjasError::CapacityExceeded { requested: 8, .. })),
            "{r:?}"
        );
        assert_eq!(calls, 3);
        calls = 0;
        let r = w.retrying(8, || {
            calls += 1;
            if calls < 3 {
                Err("newBuffer(8) failed".to_string())
            } else {
                Ok(calls)
            }
        });
        assert!(matches!(r, Ok(3)), "{r:?}");
        calls = 0;
        let r: Res<()> = w.retrying(8, || {
            calls += 1;
            Err("pipeline 'x' not found".to_string())
        });
        assert!(matches!(r, Err(OjasError::Backend { .. })), "{r:?}");
        assert_eq!(calls, 1);
        let _ = waits;
    }

    /// The pool cache is a quarter of the budget, at most 1 GiB, never the
    /// 2 GiB tessl default whatever the budget.
    #[test]
    fn the_pool_cache_cap_follows_the_budget() {
        for (budget, want) in [
            (0u64, 0u64),
            (3, 0),
            (1 << 20, 1 << 18),
            (1 << 30, 1 << 28),
            (4 << 30, 1 << 30),
            (64 << 30, 1 << 30),
            (u64::MAX, 1 << 30),
        ] {
            assert_eq!(pool_cache_cap(budget), want, "budget {budget}");
        }
    }

    /// The bound `backend.rs` documents for what the budget does not
    /// charge: a `Cold` buffer of up to 1 MiB is made at most 512 KiB
    /// larger than asked, and never more than its own size larger past 256
    /// bytes; a larger one at most 16 KiB larger. Read from tessl's own
    /// rounding, so a tessl change that widens it fails here.
    #[test]
    fn cold_rounding_stays_inside_the_documented_bound() {
        use tessl::BufferKind;
        let mut sizes: Vec<usize> = (1..=4096).step_by(3).collect();
        for shift in 8..=34 {
            let p = 1usize << shift;
            sizes.extend([p - 4, p, p + 4, p + p / 2 + 4]);
        }
        for n in sizes {
            let made = GpuRuntime::allocated_bytes_for(n, BufferKind::Cold);
            let extra = made - n as u64;
            if n <= 1 << 20 {
                assert!(extra < 512 << 10, "{n} -> {made}");
                assert!(n <= 256 || extra < n as u64, "{n} -> {made}");
            } else {
                assert!(extra < 16 << 10, "{n} -> {made}");
            }
        }
    }

    /// One decode request (12 heads, 1024 keys) splits; a batch that already
    /// fills the GPU, a short cache, and degenerate inputs do not.
    #[test]
    fn cached_attn_splits_only_where_the_gpu_would_sit_idle() {
        for (rows, kv_len, want) in [
            (12usize, 1024usize, 8usize),
            (24, 1024, 4),
            (1, 4097, 64),
            (12, 129, 2),
            (12, 127, 1),
            (12, 63, 1),
            (96, 1024, 1),
            (192, 1024, 1),
            (0, 1024, 16),
            (12, 0, 1),
        ] {
            assert_eq!(
                cached_attn_splits(rows, kv_len),
                want,
                "rows {rows}, kv_len {kv_len}"
            );
        }
    }

    /// The origin and the split scratch come from `ojas-core`, the rules wgpu
    /// uses; these are the shapes this device is called with (a decode, a
    /// prefill chunk, a window, none), spelled with the values the in-crate
    /// formulas gave before they moved.
    #[test]
    fn cached_attn_origin_and_part_are_the_shared_rules() {
        for (tq, kv_len, window, want) in [
            (1u32, 1024u32, 0u32, 0u32),
            (1, 1024, 128, 896),
            (4, 100, 16, 81),
            (4, 10, 16, 0),
            (1, 5, 1, 4),
            (3, 3, 2, 0),
        ] {
            assert_eq!(
                cached_attn_origin(tq, kv_len, window),
                want,
                "tq {tq}, kv_len {kv_len}, window {window}"
            );
        }
        // 12 heads over 1024 keys split 8 ways: max, sum and 64 outputs each.
        assert_eq!(cached_attn_part(12, 1024, 64), Some(12 * 8 * 66));
        // A batch that fills the GPU runs one pass and writes no partials.
        assert_eq!(cached_attn_part(96, 1024, 64), Some(0));
        assert_eq!(cached_attn_part(12, 1024, usize::MAX), None);
    }

    /// The three GEMM lanes (exact-f32 Fast, FixedOrder, bf16 accumulation)
    /// refuse exactly the same calls. FixedOrder and Bf16Accum used to return
    /// `Ok` for `m == 0 || n == 0` before any shape check (Bf16Accum let
    /// k = 0 reach the kernel too), so a call whose buffers were smaller than
    /// its shape, or an empty one, passed there while the Fast lane's tessl
    /// validation refused it. FixedOrder now goes through tessl's
    /// `validate_gemm`; Bf16Accum restates its rules in one place.
    /// (The backend never sends an empty operand: `MetalBackend::f32` refuses
    /// it first, so this drives the device thread's commands directly.)
    /// Each case is `(rows, kin, nout)` over 64-element buffers, so
    /// `(0, 100, 4)` names a `[4, 100]` weight the buffer cannot hold.
    #[test]
    fn the_fixed_order_gemm_lane_refuses_what_the_fast_lane_refuses() {
        let mut w = Worker::open(
            Arc::new(Waits::default()),
            Budget::new(8 << 30),
            Arc::new(crate::link::CancelState::default()),
        )
        .expect("Metal device");
        let x = upload(&mut w, &pattern(64, 1));
        let wt = upload(&mut w, &pattern(64, 2));
        let gy = upload(&mut w, &pattern(64, 3));
        // (rows, kin, nout, whether the call is valid)
        let cases: [(usize, usize, usize, bool); 8] = [
            (4, 4, 4, true),
            (4, 1, 4, true),
            (3, 5, 4, true),
            (0, 4, 4, false),
            (4, 4, 0, false),
            (4, 0, 4, false),
            (0, 0, 0, false),
            (0, 100, 4, false),
        ];
        for (rows, kin, nout, valid) in cases {
            for op in ["linear", "linear_bwd_input", "linear_bwd"] {
                let mut ran = [false; 3];
                for (i, lane) in [Lane::ExactF32, Lane::FixedOrder, Lane::Bf16Accum]
                    .into_iter()
                    .enumerate()
                {
                    let cmd = match op {
                        "linear" => Cmd::Linear {
                            x,
                            w: wt,
                            rows,
                            kin,
                            nout,
                            lane,
                        },
                        "linear_bwd_input" => Cmd::LinearBwdInput {
                            x,
                            w: wt,
                            gy,
                            rows,
                            kin,
                            nout,
                            lane,
                        },
                        _ => Cmd::LinearBwd {
                            x,
                            w: wt,
                            gy,
                            rows,
                            kin,
                            nout,
                            gx_lane: lane,
                            gw_lane: lane,
                        },
                    };
                    ran[i] = w.run(cmd).is_ok();
                }
                let case = format!("{op} rows {rows} kin {kin} nout {nout}");
                assert!(
                    ran[0] == ran[1] && ran[1] == ran[2],
                    "{case}: Fast {} FixedOrder {} Bf16Accum {}",
                    ran[0],
                    ran[1],
                    ran[2]
                );
                if valid {
                    assert!(ran[0], "{case}: a valid call was refused");
                }
                if (rows, kin, nout) == (0, 100, 4) {
                    assert!(
                        !ran.contains(&true),
                        "{case}: a lane accepted a buffer too small for its shape: {ran:?}"
                    );
                }
            }
        }
    }

    /// One `(m, k, n)` linear problem: `x` `[m, k]`, `w` `[n, k]`, `gy` `[m, n]`.
    struct LinearCase {
        m: usize,
        k: usize,
        n: usize,
        x: Vec<f32>,
        w: Vec<f32>,
        gy: Vec<f32>,
    }

    /// The four products a linear layer computes, in the order
    /// `linear_forward`, `linear_backward_input`, `linear_backward`'s `gx`
    /// and its `gw`.
    const LINEAR_PRODUCTS: [&str; 4] = [
        "linear_forward",
        "linear_backward_input",
        "linear_backward.gx",
        "linear_backward.gw",
    ];

    /// `v` with every subnormal replaced by zero: keeping its sign
    /// (`keep_sign`) or as `+0.0`.
    fn flush_subnormals(v: &[f32], keep_sign: bool) -> Vec<f32> {
        v.iter()
            .map(|&x| match (x.is_subnormal(), keep_sign) {
                (false, _) => x,
                (true, true) => 0.0f32.copysign(x),
                (true, false) => 0.0,
            })
            .collect()
    }

    /// CPU Exact's four products of `c`, each `Err` where the CPU backend
    /// refuses it (it refuses a non-finite input to `linear_backward`).
    fn cpu_exact_linear(c: &LinearCase) -> Result<[Result<Vec<f32>, String>; 4], String> {
        let cpu = ojas_cpu::CpuBackend::new(Budget::new(1 << 30))
            .with_numerics(ojas_core::Numerics::Exact);
        let host = Budget::new(1 << 30);
        let t = |v: &[f32], shape: &[usize]| {
            Tensor::from_f32(v, shape, &host).map_err(|e| format!("{e:?}"))
        };
        let (x, w, gy) = (
            t(&c.x, &[c.m, c.k])?,
            t(&c.w, &[c.n, c.k])?,
            t(&c.gy, &[c.m, c.n])?,
        );
        let values = |r: Result<Tensor, OjasError>| -> Result<Vec<f32>, String> {
            r.and_then(|t| t.to_f32_vec()).map_err(|e| format!("{e:?}"))
        };
        let (gx, gw) = match cpu.linear_backward(&x, &w, &gy) {
            Ok((gx, gw)) => (values(Ok(gx)), values(Ok(gw))),
            Err(e) => (Err(format!("{e:?}")), Err(format!("{e:?}"))),
        };
        Ok([
            values(cpu.linear_forward(&x, &w)),
            values(cpu.linear_backward_input(&x, &w, &gy)),
            gx,
            gw,
        ])
    }

    /// Whether `MetalBackend` under `Numerics::Exact` reports `NonFinite`
    /// (from the op or from the `sync` after it) for product `product` of
    /// `c`: the Metal side of a product the CPU backend refuses.
    fn metal_backend_reports_nonfinite(c: &LinearCase, product: usize) -> bool {
        let host = Budget::new(1 << 30);
        let m = crate::MetalBackend::new(Budget::new(1 << 30))
            .expect("Metal device")
            .with_numerics(ojas_core::Numerics::Exact);
        let run = || -> Result<(), OjasError> {
            let up = |v: &[f32], shape: &[usize]| {
                m.upload(&Tensor::from_f32(v, shape, &host).expect("host"))
            };
            let (x, w, gy) = (
                up(&c.x, &[c.m, c.k])?,
                up(&c.w, &[c.n, c.k])?,
                up(&c.gy, &[c.m, c.n])?,
            );
            match product {
                0 => m.linear_forward(&x, &w).map(drop),
                1 => m.linear_backward_input(&x, &w, &gy).map(drop),
                _ => m.linear_backward(&x, &w, &gy).map(drop),
            }?;
            m.sync()
        };
        matches!(run(), Err(OjasError::NonFinite { .. }))
    }

    fn run_bufs(dev: &mut Worker, cmd: Cmd) -> Result<Vec<NewBuf>, String> {
        match dev.run(cmd) {
            Ok(Reply::Bufs(b)) => Ok(b),
            other => Err(format!("{other:?}")),
        }
    }

    /// The four products of `c` on the device thread's FixedOrder lane, read
    /// raw (a raw read does not turn a non-finite value into a fault, so
    /// this sees the kernel's bits).
    fn metal_fixed_order_linear(dev: &mut Worker, c: &LinearCase) -> Result<[Vec<f32>; 4], String> {
        let (x, wt, gy) = (upload(dev, &c.x), upload(dev, &c.w), upload(dev, &c.gy));
        let (rows, kin, nout, lane) = (c.m, c.k, c.n, Lane::FixedOrder);
        let y = run_bufs(
            dev,
            Cmd::Linear {
                x,
                w: wt,
                rows,
                kin,
                nout,
                lane,
            },
        )?;
        let y = read(dev, y[0].id, c.m * c.n);
        let gxi = run_bufs(
            dev,
            Cmd::LinearBwdInput {
                x,
                w: wt,
                gy,
                rows,
                kin,
                nout,
                lane,
            },
        )?;
        let gxi = read(dev, gxi[0].id, c.m * c.k);
        let bwd = run_bufs(
            dev,
            Cmd::LinearBwd {
                x,
                w: wt,
                gy,
                rows,
                kin,
                nout,
                gx_lane: lane,
                gw_lane: lane,
            },
        )?;
        if bwd.len() != 2 {
            return Err(format!("linear_backward returned {} buffers", bwd.len()));
        }
        let gx = read(dev, bwd[0].id, c.m * c.k);
        let gw = read(dev, bwd[1].id, c.n * c.k);
        Ok([y, gxi, gx, gw])
    }

    /// How one product of the device compares with CPU Exact, element by
    /// element (any NaN matches a NaN).
    #[derive(Default)]
    struct Tally {
        equal: usize,
        /// Differs from CPU Exact, and a subnormal flushed to zero explains
        /// it: the device gave zero where CPU Exact's value is subnormal (a
        /// subnormal result, or a product or partial sum that was), or it
        /// equals CPU Exact on the inputs with their subnormal operands
        /// flushed to zero.
        flushed: usize,
        /// Products the CPU backend refuses as `NonFinite` and
        /// `MetalBackend` refuses the same way.
        both_refused: usize,
        /// Neither: a divergence the flush does not explain.
        unexplained: usize,
        first_unexplained: Option<String>,
    }

    fn classify(metal: &[f32], cpu: &[f32], flushed: &[&[f32]]) -> Tally {
        assert_eq!(metal.len(), cpu.len());
        let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
        let mut t = Tally::default();
        for (i, (&m, &c)) in metal.iter().zip(cpu).enumerate() {
            if same(m, c) {
                t.equal += 1;
            } else if (m == 0.0 && c.is_subnormal()) || flushed.iter().any(|f| same(m, f[i])) {
                t.flushed += 1;
            } else {
                t.unexplained += 1;
                t.first_unexplained.get_or_insert_with(|| {
                    format!(
                        "idx {i}: metal {:#010x} cpu {:#010x}",
                        m.to_bits(),
                        c.to_bits()
                    )
                });
            }
        }
        t
    }

    /// Metal's FixedOrder lane against CPU Exact on inputs sprinkled with
    /// each class of special value (CPU's own list: NaN, infinities, signed
    /// zeros, `f32::MAX`, subnormals), one class per run so a divergence is
    /// attributed to it, plus a mix and four structured flush cases. A
    /// divergence is explained when the device gave zero where CPU Exact's
    /// value is subnormal, or (for a case with subnormal operands) when it
    /// matches CPU Exact on the flushed operands (sign-preserving or `+0.0`).
    /// Returns `(label, tally)` per case, product and shape.
    fn compare_fixed_order_with_cpu_exact() -> Vec<(String, Tally)> {
        let tiny = f32::MIN_POSITIVE;
        let classes: [(&str, bool, &[f32]); 7] = [
            ("normal", false, &[]),
            (
                "subnormal",
                true,
                &[
                    tiny / 8.0,
                    -tiny / 8.0,
                    tiny / 2.0,
                    f32::from_bits(1),
                    -f32::from_bits(0x007f_ffff),
                ],
            ),
            ("signed_zero", false, &[0.0, -0.0]),
            ("inf", false, &[f32::INFINITY, f32::NEG_INFINITY]),
            ("nan", false, &[f32::NAN]),
            ("max", false, &[f32::MAX, -f32::MAX]),
            (
                "mixed",
                true,
                &[
                    f32::NAN,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    0.0,
                    -0.0,
                    f32::MAX,
                    -f32::MAX,
                    tiny / 8.0,
                ],
            ),
        ];
        let sprinkle = |len: usize, seed: u64, every: usize, specials: &[f32]| {
            let mut v = pattern(len, seed);
            if !specials.is_empty() {
                for (j, i) in (0..len).step_by(every).enumerate() {
                    v[i] = specials[j % specials.len()];
                }
            }
            v
        };
        let mut dev = Worker::open(
            Arc::new(Waits::default()),
            Budget::new(8 << 30),
            Arc::new(crate::link::CancelState::default()),
        )
        .expect("Metal device");
        let mut out = Vec::new();
        // `(class, has subnormal operands, case)`. Single-term products
        // (n = 1, m = 1) put a subnormal operand alone in an output; the wider
        // shape sums many terms.
        let mut cases: Vec<(String, bool, LinearCase)> = Vec::new();
        for (name, has_subnormals, specials) in classes {
            for (m, k, n) in [(7usize, 17usize, 9usize), (1, 33, 1), (9, 5, 1)] {
                cases.push((
                    name.to_string(),
                    has_subnormals,
                    LinearCase {
                        m,
                        k,
                        n,
                        x: sprinkle(m * k, 11, 11, specials),
                        w: sprinkle(n * k, 12, 13, specials),
                        gy: sprinkle(m * n, 13, 17, specials),
                    },
                ));
            }
        }
        // Each is `y = x0 * w0 + x1 * w1` with `gy = 1`, so `gx` is `w` and
        // `gw` is `x`. The first three have no subnormal operand: a sum of
        // normal values that is subnormal, a product that is, and a
        // subnormal that cancels to nothing.
        let n = |bits: u32| f32::from_bits(bits);
        for (name, has_subnormals, x, w) in [
            (
                "result_of_normals",
                false,
                [n(0x0080_0001), -f32::MIN_POSITIVE],
                [1.0, 1.0],
            ),
            (
                "product_of_normals",
                false,
                [2f32.powi(-100), 0.0],
                [2f32.powi(-30), 0.0],
            ),
            (
                "subnormal_operand_normal_result",
                true,
                [2f32.powi(-130), 0.0],
                [2f32.powi(10), 0.0],
            ),
            (
                "sum_of_subnormals",
                true,
                [f32::MIN_POSITIVE / 8.0, f32::MIN_POSITIVE / 8.0],
                [1.0, 1.0],
            ),
        ] {
            cases.push((
                name.to_string(),
                has_subnormals,
                LinearCase {
                    m: 1,
                    k: 2,
                    n: 1,
                    x: x.to_vec(),
                    w: w.to_vec(),
                    gy: vec![1.0],
                },
            ));
        }
        for (name, has_subnormals, case) in cases {
            {
                let (m, k, n) = (case.m, case.k, case.n);
                let cpu = cpu_exact_linear(&case)
                    .unwrap_or_else(|e| panic!("{name} {m}x{k}x{n}: CPU tensors: {e}"));
                let metal = metal_fixed_order_linear(&mut dev, &case)
                    .unwrap_or_else(|e| panic!("{name} {m}x{k}x{n}: device refused: {e}"));
                let flushed: Vec<[Result<Vec<f32>, String>; 4]> = if has_subnormals {
                    [true, false]
                        .map(|keep_sign| {
                            let f = LinearCase {
                                m,
                                k,
                                n,
                                x: flush_subnormals(&case.x, keep_sign),
                                w: flush_subnormals(&case.w, keep_sign),
                                gy: flush_subnormals(&case.gy, keep_sign),
                            };
                            cpu_exact_linear(&f).expect("CPU Exact on flushed inputs")
                        })
                        .into()
                } else {
                    Vec::new()
                };
                for (p, product) in LINEAR_PRODUCTS.iter().enumerate() {
                    let label = format!("{name:<11} {product:<22} m{m} k{k} n{n}");
                    let tally = match &cpu[p] {
                        Ok(cpu_values) => {
                            let alts: Vec<&[f32]> = flushed
                                .iter()
                                .filter_map(|f| f[p].as_deref().ok())
                                .collect();
                            classify(&metal[p], cpu_values, &alts)
                        }
                        // The CPU oracle refuses this product, so there are no
                        // bits to compare: both sides must refuse it.
                        Err(e) if e.contains("NonFinite") => {
                            if metal_backend_reports_nonfinite(&case, p) {
                                Tally {
                                    both_refused: 1,
                                    ..Tally::default()
                                }
                            } else {
                                Tally {
                                    unexplained: 1,
                                    first_unexplained: Some(format!(
                                        "CPU refused ({e}) but MetalBackend did not report NonFinite"
                                    )),
                                    ..Tally::default()
                                }
                            }
                        }
                        Err(e) => panic!("{label}: CPU Exact refused: {e}"),
                    };
                    out.push((label, tally));
                }
            }
        }
        out
    }

    fn print_tallies(tallies: &[(String, Tally)]) {
        for (label, t) in tallies {
            println!(
                "SUBNORMAL-PIN {label}: equal {} flushed {} both_refused {} unexplained {} {}",
                t.equal,
                t.flushed,
                t.both_refused,
                t.unexplained,
                t.first_unexplained.as_deref().unwrap_or("")
            );
        }
    }

    /// The documented deviation of Metal Exact from CPU Exact, pinned: on
    /// every class of special value the device's FixedOrder GEMMs give CPU
    /// Exact's bits, except that a subnormal (an operand, a product, a
    /// partial sum or the result) is flushed to zero. Normal-range inputs,
    /// signed zeros, infinities, NaNs and `f32::MAX` must match exactly, and
    /// the structured cases cover a subnormal result of normal operands, a
    /// subnormal product of normal operands, a subnormal operand with a
    /// normal result and a sum of subnormals. A divergence that a flushed
    /// subnormal does not explain (a NaN or infinity handled differently, the
    /// sign of a zero) fails this test.
    #[test]
    fn metal_exact_matches_cpu_exact_except_for_flushed_subnormals() {
        let tallies = compare_fixed_order_with_cpu_exact();
        print_tallies(&tallies);
        let bad: Vec<String> = tallies
            .iter()
            .filter(|(_, t)| t.unexplained > 0)
            .map(|(label, t)| {
                format!(
                    "{label}: {} {}",
                    t.unexplained,
                    t.first_unexplained.as_deref().unwrap_or("")
                )
            })
            .collect();
        assert!(
            bad.is_empty(),
            "divergences the subnormal flush does not explain: {bad:#?}"
        );
    }

    fn pattern(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
            })
            .collect()
    }

    fn upload(w: &mut Worker, v: &[f32]) -> Arg {
        let src =
            ojas_core::Tensor::from_f32(v, &[v.len()], &ojas_core::Budget::new(1 << 30)).unwrap();
        match w.run(Cmd::Upload { src }) {
            Ok(Reply::Bufs(b)) if b.len() == 1 => Arg {
                id: b[0].id,
                off: 0,
                n: v.len(),
            },
            other => panic!("upload: {other:?}"),
        }
    }

    fn read(w: &mut Worker, id: u64, n: usize) -> Vec<f32> {
        match w.run(Cmd::Read {
            id,
            off: 0,
            len: n * 4,
        }) {
            Ok(Reply::Bytes(b)) => b
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_ne_bytes(*c))
                .collect(),
            other => panic!("read: {other:?}"),
        }
    }

    /// Planes past i32 extents are refused before anything is allocated
    /// (too large to build here, so the bound is tested directly).
    #[test]
    fn attention_planes_past_i32_extents_are_unsupported() {
        const OP: &str = "causal_sdpa_forward";
        assert!(attn_plane_fits(OP, 1 << 23, 128).is_ok());
        assert!(attn_plane_fits(OP, (1 << 24) - 1, 128).is_ok());
        assert!(attn_plane_fits(OP, i32::MAX as u32, 1).is_ok());
        for (t, d) in [
            (1u32 << 24, 128u32),
            (u32::MAX, 1),
            (1 << 31, 1),
            (u32::MAX, 128),
        ] {
            assert!(
                matches!(
                    attn_plane_fits(OP, t, d),
                    Err(OjasError::Unsupported { op: OP, .. })
                ),
                "t {t} d {d}"
            );
        }
    }

    /// The tiled backward at head dims through 256. This drives the device
    /// thread's command directly and compares with the CPU reference at the
    /// parity tests' tolerance. One past the compiled width is refused.
    #[test]
    fn tiled_backward_matches_cpu_at_head_dims_up_to_256() {
        let mut w = Worker::open(
            Arc::new(Waits::default()),
            Budget::new(8 << 30),
            Arc::new(crate::link::CancelState::default()),
        )
        .expect("Metal device");
        let cpu = ojas_cpu::CpuBackend::new(Budget::new(8 << 30))
            .with_numerics(ojas_core::Numerics::Exact);
        for (bh, t, d) in [
            (2usize, 67usize, 128usize),
            (1, 300, 128),
            (3, 33, 100),
            (1, 17, 256),
            (2, 9, 200),
        ] {
            let n = bh * t * d;
            let shape = [1, bh, t, d];
            let host: Vec<Vec<f32>> = (0..4).map(|i| pattern(n, (t * d) as u64 + i)).collect();
            let ht: Vec<Tensor> = host
                .iter()
                .map(|v| Tensor::from_f32(v, &shape, &Budget::new(1 << 30)).expect("host"))
                .collect();
            let (wq, wk, wv) = cpu
                .causal_sdpa_backward_recompute(&ht[0], &ht[1], &ht[2], &ht[3], None)
                .expect("cpu");
            let args: Vec<Arg> = host.iter().map(|v| upload(&mut w, v)).collect();
            let geom = SdpaGeom {
                bh: bh as u32,
                t: t as u32,
                d: d as u32,
                rep: 1,
                window: 0,
                bf16_native: false,
            };
            let saved = match w.run(Cmd::Sdpa {
                q: args[0],
                k: args[1],
                v: args[2],
                geom,
            }) {
                Ok(Reply::Bufs(b)) if b.len() == 2 => b,
                other => panic!("sdpa fwd d{d}: {other:?}"),
            };
            let whole = |id: u64, n: usize| Arg { id, off: 0, n };
            let bufs = match w.run(Cmd::SdpaBwd {
                args: [
                    args[0],
                    args[1],
                    args[2],
                    whole(saved[0].id, n),
                    whole(saved[1].id, bh * t),
                    args[3],
                ],
                geom,
            }) {
                Ok(Reply::Bufs(b)) if b.len() == 3 => b,
                other => panic!("sdpa bwd d{d}: {other:?}"),
            };
            let atol = 2e-5 * (t as f32).sqrt();
            for (buf, want, what) in [
                (&bufs[0], &wq, "dq"),
                (&bufs[1], &wk, "dk"),
                (&bufs[2], &wv, "dv"),
            ] {
                let got = read(&mut w, buf.id, n);
                let want = want.to_f32_vec().expect("cpu values");
                for (i, (g, e)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (g - e).abs() <= atol + 1e-3 * e.abs(),
                        "bh{bh} t{t} d{d} {what}[{i}]: got {g} want {e}"
                    );
                }
            }
        }
        // One past the compiled width (512) the backward refuses and names 512.
        let over = ATTN_MAX_HEAD_DIM + 1;
        let x = upload(&mut w, &pattern(4 * over as usize, 1));
        let geom = SdpaGeom {
            bh: 1,
            t: 4,
            d: over,
            rep: 1,
            window: 0,
            bf16_native: false,
        };
        let bwd = w.run(Cmd::SdpaBwd { args: [x; 6], geom });
        assert!(
            matches!(
                bwd,
                Err(OjasError::UnsupportedHeadDim { head_dim, limit })
                    if head_dim == over && limit == ATTN_MAX_HEAD_DIM
            ),
            "{bwd:?}"
        );
    }

    /// The width table: every head dim lands on the next compiled width, 257
    /// through 512 on the 512 forward and split-dK/dV backward.
    /// The two limits are `ojas_core`'s, so the three layers cannot drift.
    #[test]
    fn attention_width_buckets_and_limits_agree_with_core() {
        assert_eq!(
            ATTN_MAX_HEAD_DIM,
            ojas_core::backend_contract::METAL_MAX_HEAD_DIM
        );
        assert_eq!(
            ATTN_MAX_GENERAL_HEAD_DIM,
            ojas_core::backend_contract::METAL_MAX_GENERAL_HEAD_DIM
        );
        for (d, want) in [
            (1u32, 16u32),
            (16, 16),
            (17, 32),
            (32, 32),
            (33, 64),
            (64, 64),
            (65, 128),
            (128, 128),
            (129, 256),
            (256, 256),
            (257, 512),
            (320, 512),
            (512, 512),
        ] {
            assert_eq!(Worker::attn_width(d).expect("width"), want, "d {d}");
            assert_eq!(Worker::attn_bwd_width(d).expect("bwd width"), want, "d {d}");
        }
        for d in [ATTN_MAX_HEAD_DIM + 1, u32::MAX] {
            assert!(
                matches!(
                    Worker::attn_width(d),
                    Err(OjasError::UnsupportedHeadDim { head_dim, limit })
                        if head_dim == d && limit == ATTN_MAX_HEAD_DIM
                ),
                "d {d}"
            );
            assert!(
                matches!(
                    Worker::attn_bwd_width(d),
                    Err(OjasError::UnsupportedHeadDim { head_dim, limit })
                        if head_dim == d && limit == ATTN_MAX_HEAD_DIM
                ),
                "d {d}"
            );
        }
    }

    /// The 8-simdgroup launch is also the check that the 512 pipeline allows 256
    /// threads: tessl's dispatch refuses a threadgroup past the pipeline's
    /// `maxTotalThreadsPerThreadgroup`, naming the kernel, so a pipeline
    /// below 256 fails this test with that error (ojas-metal has no
    /// `objc2-metal` dependency to read the property directly).
    ///
    /// The forward at head dim 513 is refused naming 512, and at 512 and at 257
    /// (which pads to 512) it runs the 512 kernel, once per call, and no
    /// other width's.
    #[test]
    fn forward_past_512_is_refused_and_257_to_512_run_the_512_kernel() {
        let waits = Arc::new(Waits::default());
        let mut w = Worker::open(
            waits.clone(),
            Budget::new(8 << 30),
            Arc::new(crate::link::CancelState::default()),
        )
        .expect("Metal device");
        let over = ATTN_MAX_HEAD_DIM + 1;
        let x = upload(&mut w, &pattern(4 * over as usize, 2));
        let geom = |d: u32| SdpaGeom {
            bh: 1,
            t: 4,
            d,
            rep: 1,
            window: 0,
            bf16_native: false,
        };
        let r = w.run(Cmd::Sdpa {
            q: x,
            k: x,
            v: x,
            geom: geom(over),
        });
        assert!(
            matches!(
                r,
                Err(OjasError::UnsupportedHeadDim { head_dim, limit })
                    if head_dim == over && limit == ATTN_MAX_HEAD_DIM
            ),
            "{r:?}"
        );
        let wide = "ojas_attn_fwd_d512";
        assert_eq!(waits.kernel_count(wide), 0, "a refused call dispatched");
        for (i, d) in [512u32, 257].into_iter().enumerate() {
            let n = 4 * d as usize;
            let x = upload(&mut w, &pattern(n, 3 + u64::from(d)));
            let out = match w.run(Cmd::Sdpa {
                q: x,
                k: x,
                v: x,
                geom: geom(d),
            }) {
                Ok(Reply::Bufs(b)) if b.len() == 2 => b,
                other => panic!("sdpa fwd d{d}: {other:?}"),
            };
            // Reading waits for the command, so the dispatch is counted.
            let o = read(&mut w, out[0].id, n);
            assert!(o.iter().all(|v| v.is_finite()), "d {d}");
            assert_eq!(waits.kernel_count(wide), i as u64 + 1, "d {d}");
            assert_eq!(waits.kernel_count("ojas_attn_fwd_d256"), 0, "d {d}");
            assert_eq!(waits.kernel_count("ojas_attn_fwd_bf16"), 0, "d {d}");
        }
    }

    /// The forward at head dims through 256, against the CPU reference at
    /// the parity tests' tolerance.
    #[test]
    fn forward_matches_cpu_at_head_dims_up_to_256() {
        let mut w = Worker::open(
            Arc::new(Waits::default()),
            Budget::new(8 << 30),
            Arc::new(crate::link::CancelState::default()),
        )
        .expect("Metal device");
        let cpu = ojas_cpu::CpuBackend::new(Budget::new(8 << 30))
            .with_numerics(ojas_core::Numerics::Exact);
        for (bh, t, d) in [
            (2usize, 67usize, 128usize),
            (1, 300, 128),
            (3, 33, 100),
            (1, 17, 256),
            (2, 9, 200),
        ] {
            let n = bh * t * d;
            let shape = [1, bh, t, d];
            let host: Vec<Vec<f32>> = (0..3).map(|i| pattern(n, (t * d) as u64 + 7 + i)).collect();
            let ht: Vec<Tensor> = host
                .iter()
                .map(|v| Tensor::from_f32(v, &shape, &Budget::new(1 << 30)).expect("host"))
                .collect();
            let want = cpu
                .causal_sdpa_forward(&ht[0], &ht[1], &ht[2], None)
                .map(|(y, _)| y)
                .expect("cpu")
                .to_f32_vec()
                .expect("cpu values");
            let args: Vec<Arg> = host.iter().map(|v| upload(&mut w, v)).collect();
            let out = match w.run(Cmd::Sdpa {
                q: args[0],
                k: args[1],
                v: args[2],
                geom: SdpaGeom {
                    bh: bh as u32,
                    t: t as u32,
                    d: d as u32,
                    rep: 1,
                    window: 0,
                    bf16_native: false,
                },
            }) {
                Ok(Reply::Bufs(b)) if b.len() == 2 => b,
                other => panic!("sdpa fwd d{d}: {other:?}"),
            };
            let got = read(&mut w, out[0].id, n);
            let atol = 2e-5 * (t as f32).sqrt();
            for (i, (g, e)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - e).abs() <= atol + 1e-4 * e.abs(),
                    "bh{bh} t{t} d{d} o[{i}]: got {g} want {e}"
                );
            }
        }
    }

    const CHILD_ENV: &str = "OJAS_METAL_REFUSED_OPEN_CHILD";
    const SELF_NAME: &str = "device::tests::refused_opens_do_not_accumulate_owner_threads";

    /// Continuation lines from `ps -M` are threads beyond the process line.
    fn extra_threads() -> usize {
        let out = std::process::Command::new("/bin/ps")
            .args(["-M", "-p", &std::process::id().to_string()])
            .output()
            .expect("ps -M");
        assert!(
            out.status.success(),
            "ps -M failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter(|line| line.starts_with(' ') || line.starts_with('\t'))
            .count()
    }

    /// A Metal load that gets as far as the device thread and then fails must
    /// not leave that thread behind. On this Mac a real load does not refuse
    /// after a probe, so this injects the open failure the owner thread sees.
    #[test]
    fn refused_opens_do_not_accumulate_owner_threads() {
        if std::env::var_os(CHILD_ENV).is_some() {
            let before = extra_threads();
            for i in 0..8 {
                let err = if i == 3 {
                    spawn_with(|| panic!("injected open panic")).expect_err("panic opener")
                } else {
                    spawn_with(|| Err(metal_err("injected open failure")))
                        .expect_err("failed opener")
                };
                let msg = err.to_string();
                assert!(
                    msg.contains("injected") || msg.contains("panicked"),
                    "{msg}"
                );
            }
            let after = extra_threads();
            assert!(
                after <= before,
                "owner threads grew across 8 refused opens: {before} extra -> {after} extra"
            );
            return;
        }
        let exe = std::env::current_exe().expect("test binary");
        let out = std::process::Command::new(exe)
            .args(["--exact", "--test-threads=1", SELF_NAME])
            .env(CHILD_ENV, "1")
            .output()
            .expect("spawn isolated child");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "refused-open child failed:\n{stdout}\n{stderr}"
        );
        assert!(
            stdout.contains("1 passed") || stderr.contains("1 passed"),
            "child ran no test:\n{stdout}\n{stderr}"
        );
    }
}

#[cfg(test)]
#[path = "adversarial_oom.rs"]
mod adversarial_oom;

#[cfg(test)]
mod adv_ws {
    use super::*;
    /// A device that reports no working set must still allocate: its pool
    /// ledger is uncapped, not capped at zero. A reported figure is the cap.
    #[test]
    fn an_unreported_working_set_leaves_the_pool_ledger_uncapped() {
        assert_eq!(device_ledger_cap(0), u64::MAX);
        assert_eq!(device_ledger_cap(48 << 30), 48 << 30);
        assert_eq!(device_ledger_cap(1), 1);
        let w = Worker::open_reporting(
            Arc::new(Waits::default()),
            Budget::new(1 << 30),
            Arc::new(CancelState::default()),
            |_| 0,
        )
        .expect("Metal device");
        assert_eq!(w.book.borrow().ws_limit, None);
        w.alloc(1 << 20)
            .expect("an allocation on a device that reports no working set");
    }

    /// Characterization, not a rule to change: a reported working set of 1
    /// to 3 bytes gives the limit `Some(0)`, not `None`. A real device never
    /// reports a figure that small; `0` alone means unreported.
    #[test]
    fn ws_limit_of_edges() {
        for ws in [0u64, 1, 2, 3, 4, 5, 7, 8, u64::MAX, u64::MAX - 1, 48 << 30] {
            eprintln!("ws_limit_of({ws}) = {:?}", ws_limit_of(ws));
        }
        assert_eq!(ws_limit_of(0), None);
        assert_eq!(ws_limit_of(1), Some(0));
        assert_eq!(ws_limit_of(3), Some(0));
        assert_eq!(ws_limit_of(4), Some(3));
        assert_eq!(ws_limit_of(48 << 30), Some(36 << 30));
        assert!(ws_limit_of(u64::MAX).is_some());
    }
}
