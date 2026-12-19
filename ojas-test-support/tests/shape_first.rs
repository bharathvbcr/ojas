//! Unified shape-first contract suite across workspace backends
//! (`docs/shape-contract.md`).
//!
//! Every backend op must run its `ojas_core::shapes` validator before it
//! checks placement or contiguity, range-checks ids or targets, validates
//! optimizer scalars or device limits (such as the head-dim cap), scans for
//! NaN, or charges the budget.
//!
//! Each malformed call below is tagged with its `BACKEND_OP_METHODS` name,
//! filtered through `backend.capabilities().supports(case.op)`, and checked
//! against the validator's exact `Debug` error with 0 live bytes left charged:
//!
//! - CPU sweeps modes (a) `Budget::new(0)`, (b) a cap holding only the inputs,
//!   and (c) a NaN in a well-formed f32/bf16 operand. The 7 heavy ops are also
//!   verified at both 1 and 7 threads (`CpuBackend::with_threads`).
//! - GPU backends (WGPU, and Metal on macOS) sweep modes (a), (b), (c) on
//!   device operands (skipping upload for zero-axis operands), plus (d) host
//!   operands, and verify that `sync()` stays clean after every refusal.
//! - Shared GPU device checks verify non-contiguous views (D4), empty device
//!   views in `permute` (D17), and `clip_grad_norm` `max_norm` ordering (D13).

use std::sync::OnceLock;

use ojas_core::backend_contract::METAL_MAX_HEAD_DIM;
use ojas_core::shapes::{
    accumulate_grad_dims, adamw_step_dims, attention_backward_dims, attention_forward_dims,
    attention_forward_saving_dims, cached_attention_dims, causal_conv1d_silu_backward_dims,
    causal_conv1d_silu_forward_dims, causal_sdpa_backward_dims, causal_sdpa_forward_dims,
    chunked_gdn_backward_dims, chunked_gdn_forward_dims, clip_grad_norm_dims,
    cross_entropy_mean_backward_dims, cross_entropy_mean_forward_dims, dequant_affine_bf16_dims,
    embedding_backward_dims, embedding_forward_dims, gated_rms_norm_backward_dims,
    gated_rms_norm_forward_dims, gdn_log_decay_backward_dims, gdn_log_decay_forward_dims,
    kv_cache_write_dims, linear_backward_dims, linear_ce_dims, linear_forward_dims,
    mul_backward_dims, mul_forward_dims, muon_ns5_step_dims, per_head_sigmoid_gate_backward_dims,
    per_head_sigmoid_gate_forward_dims, permute_dims, residual_add_backward_dims,
    residual_add_forward_dims, rms_norm_backward_dims, rms_norm_forward_dims,
    rms_qk_norm_backward_dims, rms_qk_norm_forward_dims, rope_half_split_backward_dims,
    rope_half_split_forward_dims, rope_partial_backward_dims, rope_partial_forward_dims,
    sigmoid_backward_dims, sigmoid_forward_dims, silu_backward_dims, silu_forward_dims,
    value_residual_blend_backward_dims, value_residual_blend_forward_dims,
};
use ojas_core::{
    AdamWConfig, AffineSpec, AttentionOpts, Backend, BackendCore, BackendOptim, Budget, CeChunk,
    CeGrads, DType, GdnInputs, MuonNs5Config, OjasError, Tensor, BACKEND_OP_METHODS,
};
use ojas_cpu::CpuBackend;
#[cfg(target_os = "macos")]
use ojas_metal::MetalBackend;
use ojas_test_support::skip::{open_or_skip, Gpu};
use ojas_wgpu::WgpuBackend;

type Check = Box<dyn Fn(&[Tensor]) -> Result<(), OjasError>>;
type Run = Box<dyn Fn(&dyn Backend, &[Tensor]) -> Result<(), OjasError>>;

struct Case {
    op: &'static str,
    name: String,
    operands: Vec<Tensor>,
    /// A well-formed f32 or bf16 operand that mode (c) replaces with NaNs;
    /// `None` when the op has no such operand.
    nan_at: Option<usize>,
    check: Check,
    run: Run,
}

fn host_budget() -> &'static Budget {
    static B: OnceLock<Budget> = OnceLock::new();
    B.get_or_init(|| Budget::new(1 << 26))
}

/// An f32 tensor of `shape` holding small finite values.
fn f(shape: &[usize]) -> Tensor {
    let n: usize = shape.iter().product();
    let data: Vec<f32> = (0..n).map(|i| 0.25 + (i % 7) as f32 * 0.125).collect();
    Tensor::from_f32(&data, shape, host_budget()).unwrap()
}

/// A u32 tensor of `shape` holding `value` (0 is a valid id and target).
fn uv(shape: &[usize], value: u32) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::from_u32(&vec![value; n], shape, host_budget()).unwrap()
}

/// A u32 tensor of `shape` holding zeros.
fn u(shape: &[usize]) -> Tensor {
    uv(shape, 0)
}

/// A bf16 tensor of `shape` holding 1.0.
fn bf(shape: &[usize]) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::from_bf16_bits(&vec![0x3F80; n], shape, host_budget()).unwrap()
}

/// `t`'s shape, every value NaN.
fn nan_like(t: &Tensor) -> Tensor {
    let n: usize = t.shape().iter().product();
    match t.dtype() {
        DType::Bf16 => Tensor::from_bf16_bits(&vec![0x7FC0; n], t.shape(), host_budget()).unwrap(),
        _ => Tensor::from_f32(&vec![f32::NAN; n], t.shape(), host_budget()).unwrap(),
    }
}

/// The bytes of every operand: what the input copies charge.
fn input_bytes(operands: &[Tensor]) -> u64 {
    operands
        .iter()
        .map(|t| (t.shape().iter().product::<usize>() * t.dtype().size()) as u64)
        .sum()
}

/// Attention options from operands `q, k, v` and an optional fourth: the
/// bias when it is `F32`, the key lengths when it is `U32`.
fn attention_opts(o: &[Tensor], causal: bool, window: Option<usize>) -> AttentionOpts<'_> {
    let extra = o.get(3);
    AttentionOpts {
        causal,
        window,
        bias: extra.filter(|t| t.dtype() == DType::F32),
        key_lens: extra.filter(|t| t.dtype() == DType::U32),
        ..Default::default()
    }
}

/// The gated delta rule's operands `q, k, v, g, beta, initial_state` as the
/// backends take them; the backward's `checkpoints`, `grad_output` and
/// optional final-state gradient follow at 6, 7 and 8.
fn gdn_inputs(o: &[Tensor]) -> GdnInputs<'_> {
    GdnInputs {
        q: &o[0],
        k: &o[1],
        v: &o[2],
        g: &o[3],
        beta: &o[4],
        initial_state: o.get(5),
        cu_seqlens: None,
    }
}

/// Well-formed gated-delta-rule operands (B 1, T 3, H 2, Dk 4, Dv 4) with
/// the slot `which` replaced by `bad`.
fn gdn_with(which: usize, bad: Tensor) -> Vec<Tensor> {
    let mut ops = vec![
        f(&[1, 3, 2, 4]),
        f(&[1, 3, 2, 4]),
        f(&[1, 3, 2, 4]),
        f(&[1, 3, 2]),
        f(&[1, 3, 2]),
        f(&[1, 2, 4, 4]),
    ];
    ops[which] = bad;
    ops
}

fn case<C, R>(
    op: &'static str,
    name: &str,
    operands: Vec<Tensor>,
    nan_at: Option<usize>,
    check: C,
    run: R,
) -> Case
where
    C: Fn(&[Tensor]) -> Result<(), OjasError> + 'static,
    R: Fn(&dyn Backend, &[Tensor]) -> Result<(), OjasError> + 'static,
{
    assert!(
        BACKEND_OP_METHODS.contains(&op),
        "{name}: unknown BACKEND_OP_METHODS op '{op}'"
    );
    if let Some(i) = nan_at {
        assert!(
            matches!(operands[i].dtype(), DType::F32 | DType::Bf16),
            "{name}: NaN operand"
        );
    }
    Case {
        op,
        name: name.to_string(),
        operands,
        nan_at,
        check: Box::new(check),
        run: Box::new(run),
    }
}

const EPS: f32 = 1e-6;
const CHUNK: CeChunk = CeChunk { rows: 2, cols: 2 };
/// A head dimension past both WGPU's (128) and Metal's (512) attention caps.
const OVER: usize = METAL_MAX_HEAD_DIM as usize + 2;

const HEAVY_OPS: &[&str] = &[
    "embedding_forward",
    "embedding_backward",
    "cross_entropy_mean_forward",
    "cross_entropy_mean_backward",
    "clip_grad_norm",
    "adamw_step",
    "muon_ns5_step",
];

fn adamw() -> AdamWConfig {
    AdamWConfig::nanolab(1e-3, 0.1)
}

#[allow(clippy::too_many_lines)]
fn cases() -> Vec<Case> {
    let mut v = Vec::new();

    // ---- embedding: table rank before id lookup (D12), table dtype before ids (D5)
    for (name, table, ids, nan) in [
        ("table rank 1", f(&[4]), u(&[2]), Some(0)),
        ("table rank 3", f(&[2, 2, 2]), uv(&[2], 9), Some(0)),
        ("f32 ids", f(&[4, 2]), f(&[2]), Some(0)),
        ("u32 table", u(&[4, 2]), u(&[2]), None),
        // D5: both dtypes wrong; the table is named first.
        ("table and ids both mistyped", u(&[4, 2]), f(&[3]), Some(1)),
    ] {
        v.push(case(
            "embedding_forward",
            &format!("embedding_forward {name}"),
            vec![table, ids],
            nan,
            |o| embedding_forward_dims(&o[0], &o[1]).map(drop),
            |b, o| b.embedding_forward(&o[0], &o[1]).map(drop),
        ));
    }
    for (name, table, ids, g, nan) in [
        ("grad shape", f(&[4, 2]), u(&[3]), f(&[3, 3]), 0),
        ("grad shape, NaN grad", f(&[8, 4]), u(&[3]), f(&[3, 5]), 2),
        // D11: an id outside the vocabulary does not outrank the grad shape.
        (
            "grad shape, id out of range",
            f(&[4, 2]),
            uv(&[3], 99),
            f(&[2, 2]),
            0,
        ),
        ("table rank 1", f(&[4]), u(&[3]), f(&[3, 4]), 2),
        ("u32 grad", f(&[4, 2]), u(&[3]), u(&[3, 2]), 0),
    ] {
        v.push(case(
            "embedding_backward",
            &format!("embedding_backward {name}"),
            vec![table, ids, g],
            Some(nan),
            |o| embedding_backward_dims(&o[0], &o[1], &o[2]).map(drop),
            |b, o| b.embedding_backward(&o[0], &o[1], &o[2]).map(drop),
        ));
    }

    // ---- linear ---------------------------------------------------------
    for (name, x, w, nan) in [
        ("weight rank 1", f(&[3, 4]), f(&[4]), 0),
        ("weight rank 3", f(&[3, 4]), f(&[1, 2, 4]), 0),
        // D16: the rank-0 detail is the validator's.
        ("input rank 0", f(&[]), f(&[2, 4]), 1),
        ("in-features", f(&[3, 4]), f(&[2, 5]), 0),
    ] {
        v.push(case(
            "linear_forward",
            &format!("linear_forward {name}"),
            vec![x, w],
            Some(nan),
            |o| linear_forward_dims(&o[0], &o[1]).map(drop),
            |b, o| b.linear_forward(&o[0], &o[1]).map(drop),
        ));
    }
    v.push(case(
        "linear_forward",
        "linear_forward u32 weight after a NaN input",
        vec![f(&[3, 4]), u(&[2, 4])],
        Some(0),
        |o| linear_forward_dims(&o[0], &o[1]).map(drop),
        |b, o| b.linear_forward(&o[0], &o[1]).map(drop),
    ));
    for (name, x, w, g, nan) in [
        ("in-features", f(&[3, 4]), f(&[2, 5]), f(&[3, 2]), 2),
        ("weight rank 1", f(&[3, 4]), f(&[4]), f(&[3, 2]), 0),
        ("grad out", f(&[3, 4]), f(&[2, 4]), f(&[3, 3]), 0),
        ("grad transposed", f(&[3, 4]), f(&[2, 4]), f(&[2, 3]), 1),
        ("input rank 0", f(&[]), f(&[2, 1]), f(&[2]), 1),
    ] {
        v.push(case(
            "linear_backward",
            &format!("linear_backward {name}"),
            vec![x, w, g],
            Some(nan),
            |o| linear_backward_dims(&o[0], &o[1], &o[2]).map(drop),
            |b, o| b.linear_backward(&o[0], &o[1], &o[2]).map(drop),
        ));
    }

    // ---- rms_norm and rms_qk_norm ---------------------------------------
    for (name, x, w, eps, nan) in [
        ("input rank 0", f(&[]), f(&[1]), EPS, 1),
        ("weight dim", f(&[2, 4]), f(&[3]), EPS, 0),
        ("weight rank 2", f(&[2, 4]), f(&[1, 4]), EPS, 0),
        ("eps before the weight", f(&[2, 4]), f(&[3]), f32::NAN, 0),
    ] {
        v.push(case(
            "rms_norm_forward",
            &format!("rms_norm_forward {name}"),
            vec![x, w],
            Some(nan),
            move |o| rms_norm_forward_dims(&o[0], &o[1], eps).map(drop),
            move |b, o| b.rms_norm_forward(&o[0], &o[1], eps).map(drop),
        ));
    }
    for (name, x, w, g, eps, nan) in [
        ("grad shape", f(&[2, 4]), f(&[4]), f(&[2, 3]), EPS, 0),
        ("weight dim", f(&[2, 4]), f(&[3]), f(&[2, 4]), EPS, 2),
        // D8: the grad check runs before eps and the weight.
        (
            "grad before weight",
            f(&[2, 4]),
            f(&[3]),
            f(&[4, 2]),
            EPS,
            0,
        ),
        (
            "grad before eps",
            f(&[2, 4]),
            f(&[4]),
            f(&[4, 2]),
            f32::NAN,
            1,
        ),
    ] {
        v.push(case(
            "rms_norm_backward",
            &format!("rms_norm_backward {name}"),
            vec![x, w, g],
            Some(nan),
            move |o| rms_norm_backward_dims(&o[0], &o[1], &o[2], eps).map(drop),
            move |b, o| b.rms_norm_backward(&o[0], &o[1], &o[2], eps).map(drop),
        ));
    }
    for (name, q, k, qw, kw, nan) in [
        ("k weight", f(&[2, 4]), f(&[2, 4]), f(&[4]), f(&[3]), 0),
        ("q weight", f(&[2, 4]), f(&[2, 4]), f(&[5]), f(&[4]), 1),
        ("k rank 0", f(&[2, 4]), f(&[]), f(&[4]), f(&[1]), 0),
        ("u32 k", f(&[2, 4]), u(&[2, 4]), f(&[4]), f(&[4]), 0),
    ] {
        v.push(case(
            "rms_qk_norm_forward",
            &format!("rms_qk_norm_forward {name}"),
            vec![q, k, qw, kw],
            Some(nan),
            |o| rms_qk_norm_forward_dims(&o[0], &o[1], &o[2], &o[3], EPS).map(drop),
            |b, o| {
                b.rms_qk_norm_forward(&o[0], &o[1], &o[2], &o[3], EPS)
                    .map(drop)
            },
        ));
    }
    for (name, gk, kw, nan) in [
        ("k grad", f(&[4, 2]), f(&[4]), 0),
        ("k weight", f(&[2, 4]), f(&[3]), 4),
    ] {
        v.push(case(
            "rms_qk_norm_backward",
            &format!("rms_qk_norm_backward {name}"),
            vec![f(&[2, 4]), f(&[2, 4]), f(&[4]), kw, f(&[2, 4]), gk],
            Some(nan),
            |o| rms_qk_norm_backward_dims(&o[0], &o[1], &o[2], &o[3], &o[4], &o[5], EPS).map(drop),
            |b, o| {
                b.rms_qk_norm_backward(&o[0], &o[1], &o[2], &o[3], &o[4], &o[5], EPS)
                    .map(drop)
            },
        ));
    }

    // ---- rope -----------------------------------------------------------
    for (name, x, c, s, nan) in [
        ("cos vs sin", f(&[2, 4]), f(&[2, 4]), f(&[4, 2]), 0),
        ("input rank 0", f(&[]), f(&[2]), f(&[2]), 1),
        ("odd dim", f(&[2, 3]), f(&[2, 3]), f(&[2, 3]), 1),
        ("no broadcast", f(&[2, 4]), f(&[3, 4]), f(&[3, 4]), 0),
        ("time axis", f(&[1, 2, 2, 4]), f(&[3, 4]), f(&[3, 4]), 0),
    ] {
        v.push(case(
            "rope_half_split_forward",
            &format!("rope_half_split_forward {name}"),
            vec![x.clone(), c.clone(), s.clone()],
            Some(nan),
            |o| rope_half_split_forward_dims(&o[0], &o[1], &o[2]).map(drop),
            |b, o| b.rope_half_split_forward(&o[0], &o[1], &o[2]).map(drop),
        ));
        v.push(case(
            "rope_half_split_backward",
            &format!("rope_half_split_backward {name}"),
            vec![x, c, s],
            Some(nan),
            |o| rope_half_split_backward_dims(&o[0], &o[1], &o[2]).map(drop),
            |b, o| b.rope_half_split_backward(&o[0], &o[1], &o[2]).map(drop),
        ));
    }

    // ---- causal sdpa ----------------------------------------------------
    let qkv = [1usize, 2, 3, 4];
    for (name, q, k, vv, nan) in [
        ("rank 3", f(&[2, 3, 4]), f(&[2, 3, 4]), f(&[2, 3, 4]), 0),
        ("k differs", f(&qkv), f(&[1, 2, 4, 4]), f(&qkv), 0),
        ("v differs", f(&qkv), f(&qkv), f(&[1, 1, 3, 4]), 0),
        // The head-dim cap is a device limit, after the validator.
        (
            "shape before the head-dim cap",
            f(&[1, 1, 2, OVER]),
            f(&[1, 1, 3, OVER]),
            f(&[1, 1, 2, OVER]),
            0,
        ),
    ] {
        v.push(case(
            "causal_sdpa_forward",
            &format!("causal_sdpa_forward {name}"),
            vec![q, k, vv],
            Some(nan),
            |o| causal_sdpa_forward_dims(&o[0], &o[1], &o[2], None).map(drop),
            |b, o| b.causal_sdpa_forward(&o[0], &o[1], &o[2], None).map(drop),
        ));
    }
    // Operands: q, k, v, output, lse, grad_output.
    let rows = [1usize, 2, 3];
    let over = [1usize, 1, 2, OVER];
    let over_rows = [1usize, 1, 2];
    for (name, ops, nan) in [
        (
            "grad shape",
            [
                f(&qkv),
                f(&qkv),
                f(&qkv),
                f(&qkv),
                f(&rows),
                f(&[1, 2, 3, 5]),
            ],
            0,
        ),
        (
            "k differs",
            [
                f(&qkv),
                f(&[1, 2, 4, 4]),
                f(&qkv),
                f(&qkv),
                f(&rows),
                f(&qkv),
            ],
            5,
        ),
        (
            "output shape",
            [
                f(&qkv),
                f(&qkv),
                f(&qkv),
                f(&[1, 2, 3, 5]),
                f(&rows),
                f(&qkv),
            ],
            5,
        ),
        (
            "lse shape",
            [f(&qkv), f(&qkv), f(&qkv), f(&qkv), f(&[1, 2, 4]), f(&qkv)],
            3,
        ),
        // D9: the grad check runs before the rank.
        (
            "grad before rank",
            [
                f(&[2, 3, 4]),
                f(&[2, 3, 4]),
                f(&[2, 3, 4]),
                f(&[2, 3, 4]),
                f(&[2, 3]),
                f(&[2, 3, 5]),
            ],
            1,
        ),
        // D9: a misshapen grad is Shape even past the head-dim cap.
        (
            "grad before the head-dim cap",
            [
                f(&over),
                f(&over),
                f(&over),
                f(&over),
                f(&over_rows),
                f(&[1, 1, 3, OVER]),
            ],
            0,
        ),
        (
            "k differs past the head-dim cap",
            [
                f(&over),
                f(&[1, 1, 3, OVER]),
                f(&over),
                f(&over),
                f(&over_rows),
                f(&over),
            ],
            0,
        ),
    ] {
        v.push(case(
            "causal_sdpa_backward",
            &format!("causal_sdpa_backward {name}"),
            ops.to_vec(),
            Some(nan),
            |o| causal_sdpa_backward_dims(&o[0], &o[1], &o[2], &o[3], &o[4], &o[5], None).map(drop),
            |b, o| {
                b.causal_sdpa_backward(&o[0], &o[1], &o[2], &o[3], &o[4], &o[5], None)
                    .map(drop)
            },
        ));
    }

    // ---- general attention: q [1, 2, 3, 4], k and v [1, 2, 5, 4] ----------
    let (aq, akv) = ([1usize, 2, 3, 4], [1usize, 2, 5, 4]);
    for (name, ops, causal, window, nan) in [
        (
            "rank 3",
            vec![f(&[2, 3, 4]), f(&akv), f(&akv)],
            false,
            None,
            1,
        ),
        (
            "k differs",
            vec![f(&aq), f(&akv), f(&[1, 2, 4, 4])],
            false,
            None,
            0,
        ),
        (
            "head dim",
            vec![f(&aq), f(&[1, 2, 5, 3]), f(&[1, 2, 5, 3])],
            false,
            None,
            0,
        ),
        (
            "kv heads",
            vec![f(&aq), f(&[1, 3, 5, 4]), f(&[1, 3, 5, 4])],
            false,
            None,
            0,
        ),
        ("window 0", vec![f(&aq), f(&akv), f(&akv)], true, Some(0), 0),
        (
            "window without causal",
            vec![f(&aq), f(&akv), f(&akv)],
            false,
            Some(2),
            0,
        ),
        (
            "bias last axis",
            vec![f(&aq), f(&akv), f(&akv), f(&[1, 1, 1, 4])],
            false,
            None,
            0,
        ),
        (
            "bias queries",
            vec![f(&aq), f(&akv), f(&akv), f(&[1, 1, 2, 5])],
            false,
            None,
            0,
        ),
        (
            "bias heads",
            vec![f(&aq), f(&akv), f(&akv), f(&[1, 3, 3, 5])],
            false,
            None,
            0,
        ),
        (
            "bias rank",
            vec![f(&aq), f(&akv), f(&akv), f(&[3, 5])],
            false,
            None,
            0,
        ),
        (
            "key_lens shape",
            vec![f(&aq), f(&akv), f(&akv), u(&[2])],
            false,
            None,
            0,
        ),
    ] {
        v.push(case(
            "attention_forward",
            &format!("attention_forward {name}"),
            ops.clone(),
            Some(nan),
            move |o| {
                attention_forward_dims(&o[0], &o[1], &o[2], &attention_opts(o, causal, window))
                    .map(drop)
            },
            move |b, o| {
                b.attention_forward(&o[0], &o[1], &o[2], attention_opts(o, causal, window))
                    .map(drop)
            },
        ));
        v.push(case(
            "attention_forward_saving",
            &format!("attention_forward_saving {name}"),
            ops,
            Some(nan),
            move |o| {
                attention_forward_saving_dims(
                    &o[0],
                    &o[1],
                    &o[2],
                    &attention_opts(o, causal, window),
                )
                .map(drop)
            },
            move |b, o| {
                b.attention_forward_saving(&o[0], &o[1], &o[2], attention_opts(o, causal, window))
                    .map(drop)
            },
        ));
    }
    let arows = [1usize, 2, 3];
    for (name, ops, bias_grad, nan) in [
        (
            "grad shape",
            [
                f(&aq),
                f(&akv),
                f(&akv),
                f(&aq),
                f(&arows),
                f(&[1, 2, 3, 5]),
            ],
            false,
            0,
        ),
        (
            "output shape",
            [f(&aq), f(&akv), f(&akv), f(&akv), f(&arows), f(&aq)],
            false,
            5,
        ),
        (
            "lse shape",
            [f(&aq), f(&akv), f(&akv), f(&aq), f(&[1, 2, 5]), f(&aq)],
            false,
            3,
        ),
        (
            "bias gradient without a bias",
            [f(&aq), f(&akv), f(&akv), f(&aq), f(&arows), f(&aq)],
            true,
            0,
        ),
    ] {
        v.push(case(
            "attention_backward",
            &format!("attention_backward {name}"),
            ops.to_vec(),
            Some(nan),
            move |o| {
                attention_backward_dims(
                    &o[0],
                    &o[1],
                    &o[2],
                    &o[3],
                    &o[4],
                    &o[5],
                    &AttentionOpts::default(),
                    bias_grad,
                )
                .map(drop)
            },
            move |b, o| {
                b.attention_backward(
                    &o[0],
                    &o[1],
                    &o[2],
                    &o[3],
                    &o[4],
                    &o[5],
                    AttentionOpts::default(),
                    bias_grad,
                )
                .map(drop)
            },
        ));
    }

    // ---- per-head sigmoid gate: input [2, 4], weight [2, 4], bias [2],
    // attn [2, 2, 3] is well formed.
    for (name, x, w, bias, attn, nan) in [
        (
            "weight rank 1",
            f(&[2, 4]),
            f(&[8]),
            f(&[2]),
            f(&[2, 2, 3]),
            0,
        ),
        ("input rank 0", f(&[]), f(&[2, 1]), f(&[2]), f(&[2, 3]), 2),
        (
            "weight in",
            f(&[2, 4]),
            f(&[2, 5]),
            f(&[2]),
            f(&[2, 2, 3]),
            0,
        ),
        ("bias", f(&[2, 4]), f(&[2, 4]), f(&[3]), f(&[2, 2, 3]), 0),
        ("attn rank", f(&[2, 4]), f(&[2, 4]), f(&[2]), f(&[2, 6]), 0),
        (
            "attn heads",
            f(&[2, 4]),
            f(&[2, 4]),
            f(&[2]),
            f(&[2, 3, 3]),
            0,
        ),
        (
            "attn prefix",
            f(&[2, 4]),
            f(&[2, 4]),
            f(&[2]),
            f(&[3, 2, 3]),
            0,
        ),
    ] {
        v.push(case(
            "per_head_sigmoid_gate_forward",
            &format!("per_head_sigmoid_gate_forward {name}"),
            vec![x.clone(), w.clone(), bias.clone(), attn.clone()],
            Some(nan),
            |o| per_head_sigmoid_gate_forward_dims(&o[0], &o[1], &o[2], &o[3]).map(drop),
            |b, o| {
                b.per_head_sigmoid_gate_forward(&o[0], &o[1], &o[2], &o[3])
                    .map(drop)
            },
        ));
        let g = f(attn.shape());
        v.push(case(
            "per_head_sigmoid_gate_backward",
            &format!("per_head_sigmoid_gate_backward {name}"),
            vec![x, w, bias, attn, g],
            Some(nan),
            |o| per_head_sigmoid_gate_backward_dims(&o[0], &o[1], &o[2], &o[3], &o[4]).map(drop),
            |b, o| {
                b.per_head_sigmoid_gate_backward(&o[0], &o[1], &o[2], &o[3], &o[4])
                    .map(drop)
            },
        ));
    }
    // D10: the grad check runs before the layout.
    v.push(case(
        "per_head_sigmoid_gate_backward",
        "per_head_sigmoid_gate_backward grad before layout",
        vec![
            f(&[2, 4]),
            f(&[2, 5]),
            f(&[2]),
            f(&[2, 2, 3]),
            f(&[2, 2, 4]),
        ],
        Some(0),
        |o| per_head_sigmoid_gate_backward_dims(&o[0], &o[1], &o[2], &o[3], &o[4]).map(drop),
        |b, o| {
            b.per_head_sigmoid_gate_backward(&o[0], &o[1], &o[2], &o[3], &o[4])
                .map(drop)
        },
    ));

    // ---- value residual blend -------------------------------------------
    for (name, val, v0, lam, nan) in [
        ("lambda", f(&[2, 3]), f(&[2, 3]), f(&[2]), 0),
        ("value0", f(&[2, 3]), f(&[3, 2]), f(&[1]), 0),
    ] {
        v.push(case(
            "value_residual_blend_forward",
            &format!("value_residual_blend_forward {name}"),
            vec![val, v0, lam],
            Some(nan),
            |o| value_residual_blend_forward_dims(&o[0], &o[1], &o[2]).map(drop),
            |b, o| {
                b.value_residual_blend_forward(&o[0], &o[1], &o[2])
                    .map(drop)
            },
        ));
    }
    for (name, val, v0, lam, g, nan) in [
        ("lambda", f(&[2, 3]), f(&[2, 3]), f(&[1, 2]), f(&[2, 3]), 0),
        ("value0", f(&[2, 3]), f(&[6]), f(&[]), f(&[2, 3]), 3),
        ("grad", f(&[2, 3]), f(&[2, 3]), f(&[1, 1]), f(&[3, 2]), 1),
    ] {
        v.push(case(
            "value_residual_blend_backward",
            &format!("value_residual_blend_backward {name}"),
            vec![val, v0, lam, g],
            Some(nan),
            |o| value_residual_blend_backward_dims(&o[0], &o[1], &o[2], &o[3]).map(drop),
            |b, o| {
                b.value_residual_blend_backward(&o[0], &o[1], &o[2], &o[3])
                    .map(drop)
            },
        ));
    }

    // ---- silu, mul, residual add, accumulate_grad -----------------------
    for (name, x) in [("u32 input", u(&[2, 3])), ("empty", f(&[2, 0]))] {
        v.push(case(
            "silu_forward",
            &format!("silu_forward {name}"),
            vec![x],
            None,
            |o| silu_forward_dims(&o[0]).map(drop),
            |b, o| b.silu_forward(&o[0]).map(drop),
        ));
    }
    v.push(case(
        "silu_backward",
        "silu_backward grad",
        vec![f(&[2, 3]), f(&[3, 2])],
        Some(0),
        |o| silu_backward_dims(&o[0], &o[1]).map(drop),
        |b, o| b.silu_backward(&o[0], &o[1]).map(drop),
    ));
    v.push(case(
        "mul_forward",
        "mul_forward b",
        vec![f(&[2, 3]), f(&[6])],
        Some(0),
        |o| mul_forward_dims(&o[0], &o[1]).map(drop),
        |b, o| b.mul_forward(&o[0], &o[1]).map(drop),
    ));
    for (name, a, bb, g, nan) in [
        ("b", f(&[2, 3]), f(&[3, 2]), f(&[2, 3]), 2),
        ("grad", f(&[2, 3]), f(&[2, 3]), f(&[2, 3, 1]), 1),
    ] {
        v.push(case(
            "mul_backward",
            &format!("mul_backward {name}"),
            vec![a, bb, g],
            Some(nan),
            |o| mul_backward_dims(&o[0], &o[1], &o[2]).map(drop),
            |b, o| b.mul_backward(&o[0], &o[1], &o[2]).map(drop),
        ));
    }
    v.push(case(
        "residual_add_forward",
        "residual_add_forward y",
        vec![f(&[2, 3]), f(&[2, 2])],
        Some(1),
        |o| residual_add_forward_dims(&o[0], &o[1]).map(drop),
        |b, o| b.residual_add_forward(&o[0], &o[1]).map(drop),
    ));
    for (name, x, y, g, nan) in [
        ("y", f(&[2, 3]), f(&[3, 2]), f(&[2, 3]), 2),
        ("grad", f(&[2, 3]), f(&[2, 3]), f(&[6]), 0),
    ] {
        v.push(case(
            "residual_add_backward",
            &format!("residual_add_backward {name}"),
            vec![x, y, g],
            Some(nan),
            |o| residual_add_backward_dims(&o[0], &o[1], &o[2]).map(drop),
            |b, o| b.residual_add_backward(&o[0], &o[1], &o[2]).map(drop),
        ));
    }
    for (name, acc, g, nan) in [
        ("shape", f(&[2, 3]), f(&[3, 2]), 1),
        ("u32 grad after a NaN acc", f(&[2, 3]), u(&[2, 3]), 0),
        ("u32 acc", u(&[2, 3]), f(&[2, 3]), 1),
    ] {
        v.push(case(
            "accumulate_grad",
            &format!("accumulate_grad {name}"),
            vec![acc, g],
            Some(nan),
            |o| accumulate_grad_dims(&o[0], &o[1]).map(drop),
            |b, o| {
                let mut acc = o[0].clone();
                b.accumulate_grad(&mut acc, &o[1])
            },
        ));
    }

    // ---- cross-entropy: logits are checked before targets (D6) ----------
    for (name, logits, targets, nan) in [
        ("targets prefix", f(&[2, 5]), u(&[3]), Some(0)),
        (
            "targets prefix, target out of range",
            f(&[2, 5]),
            uv(&[3], 99),
            Some(0),
        ),
        ("logits rank 0", f(&[]), u(&[]), Some(0)),
        ("f32 targets", f(&[2, 5]), f(&[2]), Some(0)),
        (
            "u32 logits before f32 targets",
            u(&[2, 5]),
            f(&[2]),
            Some(1),
        ),
    ] {
        v.push(case(
            "cross_entropy_mean_forward",
            &format!("cross_entropy_mean_forward {name}"),
            vec![logits.clone(), targets.clone()],
            nan,
            |o| cross_entropy_mean_forward_dims(&o[0], &o[1]).map(drop),
            |b, o| b.cross_entropy_mean_forward(&o[0], &o[1], None).map(drop),
        ));
        v.push(case(
            "cross_entropy_mean_backward",
            &format!("cross_entropy_mean_backward {name}"),
            vec![logits, targets],
            nan,
            |o| cross_entropy_mean_backward_dims(&o[0], &o[1]).map(drop),
            |b, o| b.cross_entropy_mean_backward(&o[0], &o[1], None).map(drop),
        ));
    }

    // ---- clip_grad_norm -------------------------------------------------
    v.push(case(
        "clip_grad_norm",
        "clip_grad_norm no gradients",
        vec![],
        None,
        |o| clip_grad_norm_dims(o).map(drop),
        |b, o| {
            let mut grads = o.to_vec();
            b.clip_grad_norm(&mut grads, 1.0).map(drop)
        },
    ));
    v.push(case(
        "clip_grad_norm",
        "clip_grad_norm u32 gradient",
        vec![f(&[2, 3]), u(&[4])],
        Some(0),
        |o| clip_grad_norm_dims(o).map(drop),
        |b, o| {
            let mut grads = o.to_vec();
            b.clip_grad_norm(&mut grads, 1.0).map(drop)
        },
    ));
    v.push(case(
        "clip_grad_norm",
        "clip_grad_norm u32 gradient before a bad max_norm",
        vec![u(&[4])],
        None,
        |o| clip_grad_norm_dims(o).map(drop),
        |b, o| {
            let mut grads = o.to_vec();
            b.clip_grad_norm(&mut grads, f32::NAN).map(drop)
        },
    ));
    v.push(case(
        "clip_grad_norm",
        "clip_grad_norm zero extent",
        vec![f(&[16]), f(&[2, 0])],
        Some(0),
        |o| clip_grad_norm_dims(o).map(drop),
        |b, o| {
            let mut grads = o.to_vec();
            b.clip_grad_norm(&mut grads, 1.0).map(drop)
        },
    ));

    // ---- AdamW and Muon: param first (D7), shapes before the config -----
    for (name, p, g, m1, m2, nan) in [
        (
            "grad shape",
            f(&[2, 3]),
            f(&[3, 2]),
            f(&[2, 3]),
            f(&[2, 3]),
            0,
        ),
        (
            "moment2 shape",
            f(&[2, 3]),
            f(&[2, 3]),
            f(&[2, 3]),
            f(&[6]),
            1,
        ),
        (
            "u32 param",
            u(&[2, 3]),
            f(&[2, 3]),
            f(&[2, 3]),
            f(&[2, 3]),
            1,
        ),
        (
            "u32 moment1",
            f(&[2, 3]),
            f(&[2, 3]),
            u(&[2, 3]),
            f(&[2, 3]),
            1,
        ),
    ] {
        v.push(case(
            "adamw_step",
            &format!("adamw_step {name}"),
            vec![p, g, m1, m2],
            Some(nan),
            |o| adamw_step_dims(&o[0], &o[1], &o[2], &o[3]).map(drop),
            |b, o| {
                let (mut p, mut m1, mut m2) = (o[0].clone(), o[2].clone(), o[3].clone());
                b.adamw_step(&mut p, &o[1], &mut m1, &mut m2, 0, adamw())
            },
        ));
    }
    v.push(case(
        "adamw_step",
        "adamw_step shape before a bad config",
        vec![f(&[2, 3]), f(&[3, 2]), f(&[2, 3]), f(&[2, 3])],
        Some(0),
        |o| adamw_step_dims(&o[0], &o[1], &o[2], &o[3]).map(drop),
        |b, o| {
            let (mut p, mut m1, mut m2) = (o[0].clone(), o[2].clone(), o[3].clone());
            b.adamw_step(
                &mut p,
                &o[1],
                &mut m1,
                &mut m2,
                0,
                AdamWConfig::nanolab(f64::NAN, 0.1),
            )
        },
    ));
    for (name, p, g, m, nan) in [
        ("param rank 1", f(&[4]), f(&[4]), f(&[4]), 1),
        ("grad shape", f(&[2, 3]), f(&[3, 2]), f(&[2, 3]), 0),
        ("momentum shape", f(&[2, 3]), f(&[2, 3]), f(&[2, 2]), 1),
        ("u32 param", u(&[2, 3]), f(&[2, 3]), f(&[2, 3]), 1),
    ] {
        v.push(case(
            "muon_ns5_step",
            &format!("muon_ns5_step {name}"),
            vec![p, g, m],
            Some(nan),
            |o| muon_ns5_step_dims(&o[0], &o[1], &o[2]).map(drop),
            |b, o| {
                let (mut p, mut m) = (o[0].clone(), o[2].clone());
                b.muon_ns5_step(&mut p, &o[1], &mut m, MuonNs5Config::nanolab_default())
            },
        ));
    }

    // ---- permute: its validator is `permute_dims` -----------------------
    for (name, x, dims, nan) in [
        ("axis count", f(&[2, 3]), vec![1usize, 0, 2], Some(0)),
        ("repeated axis", f(&[2, 3]), vec![0, 0], Some(0)),
        ("axis out of range", f(&[2, 3]), vec![0, 2], Some(0)),
        ("u32 input", u(&[2, 3]), vec![1, 0], None),
        ("zero axis", f(&[2, 0, 3]), vec![2, 0, 1], None),
        ("u32 input with a zero axis", u(&[0, 3]), vec![1, 0], None),
    ] {
        let check_dims = dims.clone();
        v.push(case(
            "permute",
            &format!("permute {name}"),
            vec![x],
            nan,
            move |o| permute_dims(&o[0], &check_dims).map(drop),
            move |b, o| b.permute(&o[0], &dims).map(drop),
        ));
    }

    // ---- fused linear cross-entropy -------------------------------------
    for (name, x, w, t, chunk, nan) in [
        ("input rank 3", f(&[1, 3, 4]), f(&[5, 4]), u(&[3]), CHUNK, 1),
        ("model dim", f(&[3, 4]), f(&[5, 3]), u(&[3]), CHUNK, 0),
        ("target rows", f(&[3, 4]), f(&[5, 4]), u(&[2]), CHUNK, 0),
        (
            "zero chunk",
            f(&[3, 4]),
            f(&[5, 4]),
            u(&[3]),
            CeChunk { rows: 0, cols: 2 },
            0,
        ),
    ] {
        v.push(case(
            "linear_cross_entropy_mean",
            &format!("linear_cross_entropy_mean {name}"),
            vec![x, w, t],
            Some(nan),
            move |o| linear_ce_dims(&o[0], &o[1], &o[2], chunk).map(drop),
            move |b, o| {
                b.linear_cross_entropy_mean(&o[0], &o[1], &o[2], None, chunk, CeGrads::BOTH)
                    .map(drop)
            },
        ));
    }

    // ---- KV cache: q [1, 2, 4, 3], caches [1, 5, 2, 3] -------------------
    for (name, q, k, vv, kv_len, nan) in [
        (
            "q rank 3",
            f(&[2, 4, 3]),
            f(&[1, 5, 2, 3]),
            f(&[1, 5, 2, 3]),
            3,
            1,
        ),
        (
            "k vs v",
            f(&[1, 2, 4, 3]),
            f(&[1, 5, 2, 3]),
            f(&[1, 4, 2, 3]),
            3,
            0,
        ),
        (
            "head dim",
            f(&[1, 2, 4, 2]),
            f(&[1, 5, 2, 3]),
            f(&[1, 5, 2, 3]),
            3,
            1,
        ),
        (
            "kv heads",
            f(&[1, 2, 3, 3]),
            f(&[1, 5, 2, 3]),
            f(&[1, 5, 2, 3]),
            3,
            0,
        ),
        (
            "kv heads past the head-dim cap",
            f(&[1, 2, 3, OVER]),
            f(&[1, 5, 2, OVER]),
            f(&[1, 5, 2, OVER]),
            3,
            0,
        ),
        (
            "kv_len",
            f(&[1, 2, 4, 3]),
            f(&[1, 5, 2, 3]),
            f(&[1, 5, 2, 3]),
            6,
            0,
        ),
    ] {
        v.push(case(
            "cached_attention_forward",
            &format!("cached_attention_forward {name}"),
            vec![q, k, vv],
            Some(nan),
            move |o| cached_attention_dims(&o[0], &o[1], &o[2], kv_len, None).map(drop),
            move |b, o| {
                b.cached_attention_forward(&o[0], &o[1], &o[2], kv_len, None)
                    .map(drop)
            },
        ));
    }
    for (name, cache, src, at, nan) in [
        ("src heads", f(&[1, 5, 2, 3]), f(&[1, 2, 3, 3]), 0, 0),
        ("cache rank 3", f(&[5, 2, 3]), f(&[1, 2, 2, 3]), 0, 1),
        (
            "more positions than slots",
            f(&[1, 5, 2, 3]),
            f(&[1, 6, 2, 3]),
            0,
            1,
        ),
    ] {
        v.push(case(
            "kv_cache_write",
            &format!("kv_cache_write {name}"),
            vec![cache, src],
            Some(nan),
            move |o| kv_cache_write_dims(&o[0], &o[1], at).map(drop),
            move |b, o| {
                let mut cache = o[0].clone();
                b.kv_cache_write(&mut cache, &o[1], at)
            },
        ));
    }

    // ---- causal conv1d + SiLU: input [B, T, C], weight [C, K] ------------
    for (name, x, w, nan) in [
        ("input rank 2", f(&[3, 4]), f(&[4, 2]), Some(1)),
        ("weight rank 1", f(&[1, 3, 4]), f(&[4]), Some(0)),
        ("weight rank 3", f(&[1, 3, 4]), f(&[4, 2, 1]), Some(0)),
        ("channels", f(&[1, 3, 4]), f(&[5, 2]), Some(0)),
        (
            "u32 input after a NaN weight",
            u(&[1, 3, 4]),
            f(&[4, 2]),
            Some(1),
        ),
        ("u32 weight", f(&[1, 3, 4]), u(&[4, 2]), Some(0)),
        ("empty time", f(&[1, 0, 4]), f(&[4, 2]), Some(1)),
    ] {
        v.push(case(
            "causal_conv1d_silu_forward",
            &format!("causal_conv1d_silu_forward {name}"),
            vec![x, w],
            nan,
            |o| causal_conv1d_silu_forward_dims(&o[0], &o[1]).map(drop),
            |b, o| b.causal_conv1d_silu_forward(&o[0], &o[1]).map(drop),
        ));
    }
    for (name, x, w, g, nan) in [
        ("grad shape", f(&[1, 3, 4]), f(&[4, 2]), f(&[1, 2, 4]), 0),
        ("grad rank", f(&[1, 3, 4]), f(&[4, 2]), f(&[3, 4]), 1),
        ("channels", f(&[1, 3, 4]), f(&[5, 2]), f(&[1, 3, 4]), 0),
        // The grad-shape check runs before the weight's layout.
        (
            "grad before weight",
            f(&[1, 3, 4]),
            f(&[8]),
            f(&[2, 3, 4]),
            0,
        ),
    ] {
        v.push(case(
            "causal_conv1d_silu_backward",
            &format!("causal_conv1d_silu_backward {name}"),
            vec![x, w, g],
            Some(nan),
            |o| causal_conv1d_silu_backward_dims(&o[0], &o[1], &o[2]).map(drop),
            |b, o| b.causal_conv1d_silu_backward(&o[0], &o[1], &o[2]).map(drop),
        ));
    }

    // ---- gated RMSNorm: input and gate [.., D], weight [D] ---------------
    for (name, x, z, w, eps, nan) in [
        ("gate shape", f(&[2, 4]), f(&[2, 3]), f(&[4]), EPS, 0),
        ("weight dim", f(&[2, 4]), f(&[2, 4]), f(&[3]), EPS, 0),
        ("weight rank 2", f(&[2, 4]), f(&[2, 4]), f(&[1, 4]), EPS, 0),
        ("input rank 0", f(&[]), f(&[]), f(&[1]), EPS, 2),
        ("u32 gate", f(&[2, 4]), u(&[2, 4]), f(&[4]), EPS, 0),
        ("eps NaN", f(&[2, 4]), f(&[2, 4]), f(&[4]), f32::NAN, 0),
    ] {
        v.push(case(
            "gated_rms_norm_forward",
            &format!("gated_rms_norm_forward {name}"),
            vec![x, z, w],
            Some(nan),
            move |o| gated_rms_norm_forward_dims(&o[0], &o[1], &o[2], eps).map(drop),
            move |b, o| b.gated_rms_norm_forward(&o[0], &o[1], &o[2], eps).map(drop),
        ));
    }
    for (name, x, z, w, g, nan) in [
        ("grad shape", f(&[2, 4]), f(&[2, 4]), f(&[4]), f(&[2, 3]), 0),
        ("gate shape", f(&[2, 4]), f(&[3, 4]), f(&[4]), f(&[2, 4]), 3),
        ("weight dim", f(&[2, 4]), f(&[2, 4]), f(&[3]), f(&[2, 4]), 0),
        // The grad-shape check runs before the weight.
        (
            "grad before weight",
            f(&[2, 4]),
            f(&[2, 4]),
            f(&[3]),
            f(&[4, 2]),
            0,
        ),
    ] {
        v.push(case(
            "gated_rms_norm_backward",
            &format!("gated_rms_norm_backward {name}"),
            vec![x, z, w, g],
            Some(nan),
            |o| gated_rms_norm_backward_dims(&o[0], &o[1], &o[2], &o[3], EPS).map(drop),
            |b, o| {
                b.gated_rms_norm_backward(&o[0], &o[1], &o[2], &o[3], EPS)
                    .map(drop)
            },
        ));
    }

    // ---- partial RoPE: x [B, T, H, D], tables [T, rotary] ----------------
    for (name, x, c, s) in [
        ("x rank 3", f(&[1, 2, 8]), f(&[2, 4]), f(&[2, 4])),
        ("cos vs sin", f(&[1, 2, 1, 8]), f(&[2, 4]), f(&[4, 2])),
        ("time axis", f(&[1, 2, 1, 8]), f(&[3, 4]), f(&[3, 4])),
        ("odd rotary dim", f(&[1, 2, 1, 8]), f(&[2, 3]), f(&[2, 3])),
        (
            "rotary above head dim",
            f(&[1, 2, 1, 8]),
            f(&[2, 10]),
            f(&[2, 10]),
        ),
        (
            "table rank 3",
            f(&[1, 2, 1, 8]),
            f(&[1, 2, 4]),
            f(&[1, 2, 4]),
        ),
    ] {
        v.push(case(
            "rope_partial_forward",
            &format!("rope_partial_forward {name}"),
            vec![x.clone(), c.clone(), s.clone()],
            Some(0),
            |o| rope_partial_forward_dims(&o[0], &o[1], &o[2]).map(drop),
            |b, o| b.rope_partial_forward(&o[0], &o[1], &o[2]).map(drop),
        ));
        v.push(case(
            "rope_partial_backward",
            &format!("rope_partial_backward {name}"),
            vec![x, c, s],
            Some(0),
            |o| rope_partial_backward_dims(&o[0], &o[1], &o[2]).map(drop),
            |b, o| b.rope_partial_backward(&o[0], &o[1], &o[2]).map(drop),
        ));
    }

    // ---- sigmoid ---------------------------------------------------------
    for (name, x) in [("u32 input", u(&[2, 3])), ("empty", f(&[2, 0]))] {
        v.push(case(
            "sigmoid_forward",
            &format!("sigmoid_forward {name}"),
            vec![x],
            None,
            |o| sigmoid_forward_dims(&o[0]).map(drop),
            |b, o| b.sigmoid_forward(&o[0]).map(drop),
        ));
    }
    for (name, x, g, nan) in [
        ("grad", f(&[2, 3]), f(&[3, 2]), 0),
        ("u32 grad after a NaN input", f(&[2, 3]), u(&[2, 3]), 0),
    ] {
        v.push(case(
            "sigmoid_backward",
            &format!("sigmoid_backward {name}"),
            vec![x, g],
            Some(nan),
            |o| sigmoid_backward_dims(&o[0], &o[1]).map(drop),
            |b, o| b.sigmoid_backward(&o[0], &o[1]).map(drop),
        ));
    }

    // ---- gdn_log_decay: a [.., H], a_log and dt_bias [H] -----------------
    for (name, a, al, dt, nan) in [
        ("input rank 0", f(&[]), f(&[1]), f(&[1]), 1),
        ("a_log", f(&[2, 3]), f(&[2]), f(&[3]), 0),
        ("dt_bias", f(&[2, 3]), f(&[3]), f(&[4]), 0),
        ("a_log rank 2", f(&[2, 3]), f(&[1, 3]), f(&[3]), 0),
        ("u32 a_log", f(&[2, 3]), u(&[3]), f(&[3]), 0),
    ] {
        v.push(case(
            "gdn_log_decay_forward",
            &format!("gdn_log_decay_forward {name}"),
            vec![a, al, dt],
            Some(nan),
            |o| gdn_log_decay_forward_dims(&o[0], &o[1], &o[2]).map(drop),
            |b, o| b.gdn_log_decay_forward(&o[0], &o[1], &o[2]).map(drop),
        ));
    }
    for (name, a, al, dt, g, nan) in [
        ("grad", f(&[2, 3]), f(&[3]), f(&[3]), f(&[3, 2]), 0),
        ("a_log", f(&[2, 3]), f(&[2]), f(&[3]), f(&[2, 3]), 3),
        ("dt_bias", f(&[2, 3]), f(&[3]), f(&[2]), f(&[2, 3]), 0),
        // The grad's dtype is checked before the layout.
        (
            "u32 grad before layout",
            f(&[2, 3]),
            f(&[2]),
            f(&[3]),
            u(&[2, 3]),
            0,
        ),
    ] {
        v.push(case(
            "gdn_log_decay_backward",
            &format!("gdn_log_decay_backward {name}"),
            vec![a, al, dt, g],
            Some(nan),
            |o| gdn_log_decay_backward_dims(&o[0], &o[1], &o[2], &o[3]).map(drop),
            |b, o| {
                b.gdn_log_decay_backward(&o[0], &o[1], &o[2], &o[3])
                    .map(drop)
            },
        ));
    }

    // ---- chunked gated delta rule ----------------------------------------
    for (name, ops, nan) in [
        ("q rank 3", gdn_with(0, f(&[3, 2, 4])), 1),
        ("k vs q", gdn_with(1, f(&[1, 3, 2, 5])), 0),
        ("v tokens", gdn_with(2, f(&[1, 2, 2, 4])), 0),
        ("g shape", gdn_with(3, f(&[1, 3, 3])), 0),
        ("beta shape", gdn_with(4, f(&[1, 2, 2])), 0),
        ("state shape", gdn_with(5, f(&[1, 2, 4, 5])), 0),
        ("u32 g", gdn_with(3, u(&[1, 3, 2])), 0),
        ("u32 beta after a NaN q", gdn_with(4, u(&[1, 3, 2])), 0),
    ] {
        v.push(case(
            "chunked_gdn_forward",
            &format!("chunked_gdn_forward {name}"),
            ops,
            Some(nan),
            |o| chunked_gdn_forward_dims(gdn_inputs(o)).map(drop),
            |b, o| b.chunked_gdn_forward(gdn_inputs(o)).map(drop),
        ));
    }
    // Backward operands: the six above, then checkpoints [1, 2, 1, 4, 4]
    // (one 64-token chunk), grad_output shaped like v, and optionally the
    // final-state gradient [1, 2, 4, 4].
    let gdn_back = |which: usize, bad: Tensor| -> Vec<Tensor> {
        let mut ops = gdn_with(0, f(&[1, 3, 2, 4]));
        ops.extend([f(&[1, 2, 1, 4, 4]), f(&[1, 3, 2, 4]), f(&[1, 2, 4, 4])]);
        ops[which] = bad;
        ops
    };
    for (name, ops, nan) in [
        ("checkpoints", gdn_back(6, f(&[1, 2, 2, 4, 4])), 0),
        ("grad shape", gdn_back(7, f(&[1, 3, 2, 5])), 0),
        ("final state grad", gdn_back(8, f(&[1, 2, 4, 5])), 0),
        ("state", gdn_back(5, f(&[1, 2, 4, 5])), 7),
        (
            "u32 checkpoints after a NaN q",
            gdn_back(6, u(&[1, 2, 1, 4, 4])),
            0,
        ),
        ("u32 grad_output", gdn_back(7, u(&[1, 3, 2, 4])), 0),
    ] {
        v.push(case(
            "chunked_gdn_backward",
            &format!("chunked_gdn_backward {name}"),
            ops,
            Some(nan),
            |o| chunked_gdn_backward_dims(gdn_inputs(o), &o[6], &o[7], o.get(8)).map(drop),
            |b, o| {
                b.chunked_gdn_backward(gdn_inputs(o), &o[6], &o[7], o.get(8))
                    .map(drop)
            },
        ));
    }

    // ---- dequant_affine_bf16: dtypes, ranks, rows, the pair, packed width -
    for (name, spec, packed, scales, biases, nan) in [
        (
            "f32 codes",
            AffineSpec::q8(),
            f(&[2, 32]),
            bf(&[2, 2]),
            bf(&[2, 2]),
            1,
        ),
        (
            "u32 scales",
            AffineSpec::q8(),
            u(&[2, 32]),
            u(&[2, 2]),
            bf(&[2, 2]),
            2,
        ),
        (
            "f32 biases",
            AffineSpec::q8(),
            u(&[2, 32]),
            bf(&[2, 2]),
            f(&[2, 2]),
            1,
        ),
        (
            "packed rank 1",
            AffineSpec::q8(),
            u(&[64]),
            bf(&[2, 2]),
            bf(&[2, 2]),
            1,
        ),
        (
            "scales rank 3",
            AffineSpec::q8(),
            u(&[2, 32]),
            bf(&[2, 2, 1]),
            bf(&[2, 2]),
            2,
        ),
        (
            "rows disagree",
            AffineSpec::q8(),
            u(&[2, 32]),
            bf(&[3, 2]),
            bf(&[3, 2]),
            1,
        ),
        (
            "scales and biases differ",
            AffineSpec::q8(),
            u(&[2, 32]),
            bf(&[2, 2]),
            bf(&[2, 3]),
            1,
        ),
        (
            "q4 words read as q8",
            AffineSpec::q8(),
            u(&[2, 16]),
            bf(&[2, 2]),
            bf(&[2, 2]),
            1,
        ),
        (
            "q8 words read as q4",
            AffineSpec::q4(),
            u(&[2, 32]),
            bf(&[2, 2]),
            bf(&[2, 2]),
            2,
        ),
        (
            "zero rows",
            AffineSpec::q8(),
            u(&[0, 32]),
            bf(&[2, 2]),
            bf(&[2, 2]),
            1,
        ),
    ] {
        v.push(case(
            "dequant_affine_bf16",
            &format!("dequant_affine_bf16 {name}"),
            vec![packed, scales, biases],
            Some(nan),
            move |o| dequant_affine_bf16_dims(&o[0], &o[1], &o[2], spec).map(drop),
            move |b, o| b.dequant_affine_bf16(&o[0], &o[1], &o[2], spec).map(drop),
        ));
    }

    v
}

/// Sweep the host CPU backend across modes (a) budget 0, (b) inputs fit, and
/// (c) NaN operand, filtering by `capabilities().supports(case.op)` and an
/// optional predicate.
fn sweep_cpu<F, P>(make_backend: F, mut filter: P) -> (usize, Vec<String>)
where
    F: Fn(u64) -> CpuBackend,
    P: FnMut(&Case) -> bool,
{
    let probe = make_backend(0);
    let caps = probe.capabilities();
    let mut runs = 0;
    let mut failures = Vec::new();
    for c in cases() {
        if !caps.supports(c.op) || !filter(&c) {
            continue;
        }
        let want = match (c.check)(&c.operands) {
            Err(err) => format!("{err:?}"),
            Ok(()) => panic!("{}: the validator accepts this call", c.name),
        };
        let mut modes: Vec<(&str, u64, Vec<Tensor>)> = vec![
            ("a budget 0", 0, c.operands.clone()),
            ("b inputs fit", input_bytes(&c.operands), c.operands.clone()),
        ];
        if let Some(i) = c.nan_at {
            let mut poisoned = c.operands.clone();
            poisoned[i] = nan_like(&poisoned[i]);
            modes.push(("c NaN operand", 1 << 26, poisoned));
        }
        for (mode, cap, operands) in modes {
            runs += 1;
            let cpu = make_backend(cap);
            let got = match (c.run)(&cpu, &operands) {
                Err(err) => format!("{err:?}"),
                Ok(()) => "Ok".to_string(),
            };
            let live = cpu.budget().live_bytes().unwrap();
            if got != want || live != 0 {
                failures.push(format!(
                    "{} | {mode} | {got} | {want} | live {live}",
                    c.name
                ));
            }
        }
    }
    assert!(runs > 0, "CPU shape-first sweep executed zero cases");
    (runs, failures)
}

/// Sweep a GPU backend across modes (a) budget 0, (b) inputs fit, (c) NaN
/// operand, and (d) host operands, filtering by `pool.capabilities().supports`.
fn sweep_gpu<B, F>(pool: &B, make_sibling: F) -> (usize, Vec<String>)
where
    B: Backend,
    F: Fn(u64) -> B,
{
    pool.sync().unwrap();
    let caps = pool.capabilities();
    let mut runs = 0;
    let mut failures = Vec::new();
    for c in cases() {
        if !caps.supports(c.op) {
            continue;
        }
        let want = match (c.check)(&c.operands) {
            Err(err) => format!("{err:?}"),
            Ok(()) => panic!("{}: the validator accepts this call", c.name),
        };
        let uploadable = c.operands.iter().all(|t| !t.shape().contains(&0));
        let up = |ops: &[Tensor]| -> Vec<Tensor> {
            ops.iter().map(|t| pool.upload(t).unwrap()).collect()
        };
        let mut modes: Vec<(&str, u64, Vec<Tensor>)> = Vec::new();
        if uploadable {
            modes.push(("a budget 0", 0, up(&c.operands)));
            modes.push(("b inputs fit", input_bytes(&c.operands), up(&c.operands)));
            if let Some(i) = c.nan_at {
                let mut poisoned = c.operands.clone();
                poisoned[i] = nan_like(&poisoned[i]);
                modes.push(("c NaN operand", 1 << 26, up(&poisoned)));
            }
        }
        modes.push(("d host operands", 1 << 26, c.operands.clone()));
        for (mode, cap, operands) in modes {
            runs += 1;
            let g = make_sibling(cap);
            let got = match (c.run)(&g, &operands) {
                Err(err) => format!("{err:?}"),
                Ok(()) => "Ok".to_string(),
            };
            let live = g.budget().live_bytes().unwrap();
            let synced = g.sync();
            if got != want || live != 0 || synced.is_err() {
                failures.push(format!(
                    "{} | {mode} | {got} | {want} | live {live} | sync {synced:?}",
                    c.name
                ));
            }
        }
    }
    assert!(runs > 0, "GPU shape-first sweep executed zero cases");
    (runs, failures)
}

/// Decision 4: contiguity is the backend's and comes after the validator,
/// so a non-contiguous device view in a malformed call reports the shape.
fn assert_non_contiguous_view_reports_validator_error<B: Backend + ?Sized>(g: &B) {
    let x = g.upload(&f(&[2, 3])).unwrap();
    let transposed = x.view(&[3, 2], &[1, 3], 0).unwrap();
    assert!(!transposed.is_contiguous().unwrap());
    let y = g.upload(&f(&[2, 3])).unwrap();
    let want = format!("{:?}", mul_forward_dims(&transposed, &y).unwrap_err());
    let got = format!("{:?}", g.mul_forward(&transposed, &y).unwrap_err());
    assert_eq!(got, want);
    // For a contiguous-only op (linear_forward), a malformed call still reports
    // the validator error first, and a well-formed call is refused for layout.
    let w_bad = g.upload(&f(&[4, 5])).unwrap();
    let want = format!(
        "{:?}",
        linear_forward_dims(&transposed, &w_bad).unwrap_err()
    );
    let got = format!("{:?}", g.linear_forward(&transposed, &w_bad).unwrap_err());
    assert_eq!(got, want);
    let w_ok = g.upload(&f(&[4, 2])).unwrap();
    match g.linear_forward(&transposed, &w_ok) {
        Err(OjasError::Shape { detail, .. }) => {
            assert_eq!(detail, "non-contiguous view is not supported")
        }
        other => panic!("{other:?}"),
    }
    g.sync().unwrap();
}

/// D17: `ojas_core::shapes::permute_dims` refuses a zero axis, so an empty device
/// view gets the validator's error before placement or dispatch.
fn assert_permute_refuses_empty_device_view<B: Backend + ?Sized>(g: &B) {
    let x = g.upload(&f(&[2, 3])).unwrap();
    let empty = x.view(&[0, 3], &[3, 1], 0).unwrap();
    match g.permute(&empty, &[1, 0]) {
        Err(OjasError::Shape {
            op: "permute",
            detail,
        }) => assert!(detail.contains("empty tensor"), "{detail}"),
        other => panic!("expected Shape(empty tensor), got {other:?}"),
    }
    g.sync().unwrap();
}

/// D13: `max_norm` is checked after the norm, as the CPU checks it, so
/// non-finite gradients outrank a negative or NaN `max_norm`. Each case must
/// give the CPU's exact error and scale nothing.
fn assert_clip_checks_max_norm_after_norm<B: Backend + ?Sized>(g: &B) {
    g.sync().unwrap();
    let cpu = CpuBackend::new(Budget::new(1 << 24));
    let clean = f(&[3, 5]);
    let mut nan = (0..15).map(|i| i as f32 * 0.1).collect::<Vec<_>>();
    nan[4] = f32::NAN;
    let nan = Tensor::from_f32(&nan, &[3, 5], host_budget()).unwrap();
    for (name, grad, max_norm) in [
        ("NaN grad, negative max_norm", &nan, -1.0f32),
        ("NaN grad, NaN max_norm", &nan, f32::NAN),
        ("clean grad, NaN max_norm", &clean, f32::NAN),
        ("clean grad, negative max_norm", &clean, -1.0),
    ] {
        let want = format!(
            "{:?}",
            cpu.clip_grad_norm(&mut [grad.clone()], max_norm)
                .unwrap_err()
        );
        let mut grads = [g.upload(grad).unwrap()];
        let got = format!("{:?}", g.clip_grad_norm(&mut grads, max_norm).unwrap_err());
        assert_eq!(got, want, "{name}");
        // Nothing was scaled: the gradient holds its uploaded bits.
        let after = g.download(&grads[0]).unwrap().to_f32_vec().unwrap();
        let before = grad.to_f32_vec().unwrap();
        assert!(
            after
                .iter()
                .zip(&before)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{name}: the gradient changed"
        );
        g.sync().unwrap();
    }
}

#[test]
fn cpu_shape_first() {
    // D5 / D6 argument-order pins: first operand's dtype is named first.
    let emb_err = format!(
        "{:?}",
        embedding_forward_dims(&u(&[4, 2]), &f(&[3])).unwrap_err()
    );
    assert!(emb_err.contains("expected: F32"), "{emb_err}");
    let ce_fwd_err = format!(
        "{:?}",
        cross_entropy_mean_forward_dims(&u(&[2, 5]), &f(&[2])).unwrap_err()
    );
    assert!(ce_fwd_err.contains("expected: F32"), "{ce_fwd_err}");
    let ce_bwd_err = format!(
        "{:?}",
        cross_entropy_mean_backward_dims(&u(&[2, 5]), &f(&[2])).unwrap_err()
    );
    assert!(ce_bwd_err.contains("expected: F32"), "{ce_bwd_err}");

    let (runs, failures) = sweep_cpu(|cap| CpuBackend::new(Budget::new(cap)), |_| true);
    assert!(
        failures.is_empty(),
        "CPU: {} of {runs} malformed calls disagree with their validator \
         (case | mode | got | validator | live):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// The seven heavy ops return their validator's error and leave the budget
/// idle at both one thread and seven threads (`CpuBackend::with_threads`).
#[test]
fn cpu_heavy_ops_shape_first_at_one_and_seven_threads() {
    for threads in [1usize, 7] {
        let (runs, failures) = sweep_cpu(
            |cap| CpuBackend::with_threads(Budget::new(cap), threads).unwrap(),
            |c| HEAVY_OPS.contains(&c.op),
        );
        assert!(
            failures.is_empty(),
            "CPU ({threads} threads): {} of {runs} heavy malformed calls disagree \
             with their validator (case | mode | got | validator | live):\n{}",
            failures.len(),
            failures.join("\n")
        );
    }
}

#[test]
fn wgpu_shape_first() {
    let Some(pool) = open_or_skip(
        Gpu::Wgpu,
        "wgpu_shape_first",
        WgpuBackend::open(Budget::new(1 << 28)),
    ) else {
        return;
    };
    let (runs, failures) = sweep_gpu(&pool, |cap| {
        WgpuBackend::with_context(pool.context().clone(), Budget::new(cap))
    });
    assert!(
        failures.is_empty(),
        "WGPU: {} of {runs} malformed calls disagree with their validator \
         (case | mode | got | validator | live | sync):\n{}",
        failures.len(),
        failures.join("\n")
    );

    let dev = WgpuBackend::with_context(pool.context().clone(), Budget::new(1 << 24));
    assert_non_contiguous_view_reports_validator_error(&dev);
    assert_permute_refuses_empty_device_view(&dev);
    assert_clip_checks_max_norm_after_norm(&dev);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_shape_first() {
    let Some(pool) = open_or_skip(
        Gpu::Metal,
        "metal_shape_first",
        MetalBackend::new(Budget::new(1 << 28)),
    ) else {
        return;
    };
    let (runs, failures) = sweep_gpu(&pool, |cap| pool.with_budget(Budget::new(cap)));
    assert!(
        failures.is_empty(),
        "Metal: {} of {runs} malformed calls disagree with their validator \
         (case | mode | got | validator | live | sync):\n{}",
        failures.len(),
        failures.join("\n")
    );

    let dev = pool.with_budget(Budget::new(1 << 24));
    assert_non_contiguous_view_reports_validator_error(&dev);
    assert_permute_refuses_empty_device_view(&dev);
    assert_clip_checks_max_norm_after_norm(&dev);
}
