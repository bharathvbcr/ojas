//! Backend capability and numerics conformance gate.
//!
//! Queries every workspace backend's [`BackendCapabilities`] descriptor,
//! verifies structural invariants (valid op names, no duplicates, `exact_ops`
//! is a subset of `supported_ops`, `Numerics::Fast` reports empty `exact_ops`),
//! behaviorally checks that every unsupported op returns
//! [`OjasError::Unsupported`] and no claimed-supported op returns
//! `OjasError::Unsupported`, and prints an operator coverage summary matrix.

use std::collections::BTreeSet;

use ojas_core::{
    AdamConfig, AdamWBatchEntry, AdamWConfig, AffineSpec, AttentionOpts, AutocastMode, Backend,
    BackendCapabilities, BackendCore, BackendId, Budget, CeChunk, CeGrads, Conv2dParams,
    ConvTranspose2dParams, DType, GdnInputs, HostFold, HostSink, HostSlice, HostSource,
    MuonNs5Config, Numerics, OjasError, RmspropConfig, SgdConfig, SubnormalMode, Tensor,
    BACKEND_OP_METHODS,
};
use ojas_cpu::CpuBackend;
use ojas_metal::{
    Conv2dTensorOps, MetalBackend, MetalNumerics, METAL_EXACT_OPS,
    METAL_STRICT_EXACT_SUPPORTED_OPS, METAL_SUPPORTED_OPS,
};
use ojas_test_support::skip::{open_or_skip, Gpu};
use ojas_wgpu::{WgpuBackend, WGPU_EXACT_OPS};

struct NoFold;
impl HostFold for NoFold {
    fn fold(&mut self, _: usize, _: HostSlice<'_>) -> Result<(), OjasError> {
        Ok(())
    }
}

struct OneF32Source;
impl HostSource for OneF32Source {
    fn write(&mut self, sink: &mut HostSink<'_>) -> Result<(), OjasError> {
        if let HostSink::F32(s) = sink {
            s.extend([1.0f32]);
        }
        Ok(())
    }
}

/// Minimal backend that overrides only `id` and `budget`, leaving `numerics`
/// and `capabilities` at the trait defaults.
struct DefaultStub {
    id: BackendId,
    budget: Budget,
}

impl BackendCore for DefaultStub {
    fn id(&self) -> BackendId {
        self.id
    }

    fn budget(&self) -> &Budget {
        &self.budget
    }
}

/// Well-formed q8 operands for the quantised linears, resident on `b`: an
/// `[1, 64]` F32 input, `[1, 16]` U32 codes, `[1, 1]` bf16 scales and
/// biases, and (when `grad`) an `[1, 1]` F32 output gradient.
type QuantOperands = (Tensor, Tensor, Tensor, Tensor, Option<Tensor>);

fn quant_operands<B: Backend + ?Sized>(b: &B, grad: bool) -> Result<QuantOperands, OjasError> {
    let budget = b.budget();
    let up = |shape: &[usize], dtype: DType| b.upload(&Tensor::zeros(shape, dtype, budget)?);
    let dy = if grad {
        Some(up(&[1, 1], DType::F32)?)
    } else {
        None
    };
    Ok((
        up(&[1, 64], DType::F32)?,
        up(&[1, 16], DType::U32)?,
        up(&[1, 1], DType::Bf16)?,
        up(&[1, 1], DType::Bf16)?,
        dy,
    ))
}

/// Invoke any trait `op` method by name on `b` using minimal operands.
///
/// `host_t` is a `[1]` F32 host tensor; `dev_t` is a `[1]` F32 tensor resident
/// on `b` (for CPU, `dev_t` is `host_t`). For supported ops, minimal `[1]`
/// operands may return `OjasError::Shape` or `OjasError::Dtype` from the
/// boundary validator, which proves the op is wired rather than returning
/// `OjasError::Unsupported`.
fn invoke_op<B: Backend + ?Sized>(
    b: &B,
    name: &str,
    host_t: &Tensor,
    dev_t: &Tensor,
) -> Option<Result<(), OjasError>> {
    let mut m = dev_t.clone();
    let mut m2 = dev_t.clone();
    let mut m3 = dev_t.clone();
    let mut gs = [dev_t.clone()];
    let gdn = GdnInputs {
        q: dev_t,
        k: dev_t,
        v: dev_t,
        g: dev_t,
        beta: dev_t,
        initial_state: None,
        cu_seqlens: None,
    };
    Some(match name {
        "upload" => b.upload(host_t).map(|_| ()),
        "download" => b.download(dev_t).map(|_| ()),
        "lend_host" => b.lend_host(&[dev_t], Box::new(NoFold)).map(|_| ()),
        "upload_from" => b
            .upload_from(&[1], DType::F32, Box::new(OneF32Source))
            .map(|_| ()),
        "permute" => b.permute(dev_t, &[0usize]).map(|_| ()),
        "embedding_forward" => b.embedding_forward(dev_t, dev_t).map(|_| ()),
        "embedding_backward" => b.embedding_backward(dev_t, dev_t, dev_t).map(|_| ()),
        "linear_forward" => b.linear_forward(dev_t, dev_t).map(|_| ()),
        "linear_backward" => b.linear_backward(dev_t, dev_t, dev_t).map(|_| ()),
        "linear_backward_input" => b.linear_backward_input(dev_t, dev_t, dev_t).map(|_| ()),
        "linear_backward_weight" => b.linear_backward_weight(dev_t, dev_t, dev_t).map(|_| ()),
        "rms_norm_forward" => b.rms_norm_forward(dev_t, dev_t, 1e-6).map(|_| ()),
        "rms_norm_backward" => b.rms_norm_backward(dev_t, dev_t, dev_t, 1e-6).map(|_| ()),
        "rope_half_split_forward" => b.rope_half_split_forward(dev_t, dev_t, dev_t).map(|_| ()),
        "rope_half_split_backward" => b.rope_half_split_backward(dev_t, dev_t, dev_t).map(|_| ()),
        "rms_qk_norm_forward" => b
            .rms_qk_norm_forward(dev_t, dev_t, dev_t, dev_t, 1e-6)
            .map(|_| ()),
        "rms_qk_norm_backward" => b
            .rms_qk_norm_backward(dev_t, dev_t, dev_t, dev_t, dev_t, dev_t, 1e-6)
            .map(|_| ()),
        "rms_qkv_norm_forward" => b
            .rms_qkv_norm_forward(dev_t, dev_t, dev_t, None, None, 1e-6)
            .map(|_| ()),
        "causal_sdpa_forward" => b.causal_sdpa_forward(dev_t, dev_t, dev_t, None).map(|_| ()),
        "causal_sdpa_backward" => b
            .causal_sdpa_backward(dev_t, dev_t, dev_t, dev_t, dev_t, dev_t, None)
            .map(|_| ()),
        "causal_sdpa_backward_recompute" => b
            .causal_sdpa_backward_recompute(dev_t, dev_t, dev_t, dev_t, None)
            .map(|_| ()),
        "attention_forward" => b
            .attention_forward(dev_t, dev_t, dev_t, AttentionOpts::default())
            .map(|_| ()),
        "attention_forward_saving" => b
            .attention_forward_saving(dev_t, dev_t, dev_t, AttentionOpts::default())
            .map(|_| ()),
        "attention_backward" => b
            .attention_backward(
                dev_t,
                dev_t,
                dev_t,
                dev_t,
                dev_t,
                dev_t,
                AttentionOpts::default(),
                false,
            )
            .map(|_| ()),
        "per_head_sigmoid_gate_forward" => b
            .per_head_sigmoid_gate_forward(dev_t, dev_t, dev_t, dev_t)
            .map(|_| ()),
        "per_head_sigmoid_gate_backward" => b
            .per_head_sigmoid_gate_backward(dev_t, dev_t, dev_t, dev_t, dev_t)
            .map(|_| ()),
        "per_head_sigmoid_gate_forward_saving" => b
            .per_head_sigmoid_gate_forward_saving(dev_t, dev_t, dev_t, dev_t)
            .map(|_| ()),
        "per_head_sigmoid_gate_backward_saved" => b
            .per_head_sigmoid_gate_backward_saved(dev_t, dev_t, dev_t, dev_t, dev_t, dev_t)
            .map(|_| ()),
        "value_residual_blend_forward" => b
            .value_residual_blend_forward(dev_t, dev_t, dev_t)
            .map(|_| ()),
        "value_residual_blend_backward" => b
            .value_residual_blend_backward(dev_t, dev_t, dev_t, dev_t)
            .map(|_| ()),
        "chunked_gdn_forward" => b.chunked_gdn_forward(gdn).map(|_| ()),
        "chunked_gdn_backward" => b.chunked_gdn_backward(gdn, dev_t, dev_t, None).map(|_| ()),
        "causal_conv1d_silu_forward" => b.causal_conv1d_silu_forward(dev_t, dev_t).map(|_| ()),
        "causal_conv1d_silu_backward" => b
            .causal_conv1d_silu_backward(dev_t, dev_t, dev_t)
            .map(|_| ()),
        "causal_conv1d_silu_packed_forward" => b
            .causal_conv1d_silu_packed_forward(dev_t, dev_t, &[0, 1])
            .map(|_| ()),
        "causal_conv1d_silu_packed_backward" => b
            .causal_conv1d_silu_packed_backward(dev_t, dev_t, &[0, 1], dev_t)
            .map(|_| ()),
        "gated_rms_norm_forward" => b
            .gated_rms_norm_forward(dev_t, dev_t, dev_t, 1e-6)
            .map(|_| ()),
        "gated_rms_norm_backward" => b
            .gated_rms_norm_backward(dev_t, dev_t, dev_t, dev_t, 1e-6)
            .map(|_| ()),
        "rope_partial_forward" => b.rope_partial_forward(dev_t, dev_t, dev_t).map(|_| ()),
        "rope_partial_backward" => b.rope_partial_backward(dev_t, dev_t, dev_t).map(|_| ()),
        "sigmoid_forward" => b.sigmoid_forward(dev_t).map(|_| ()),
        "sigmoid_backward" => b.sigmoid_backward(dev_t, dev_t).map(|_| ()),
        "gdn_log_decay_forward" => b.gdn_log_decay_forward(dev_t, dev_t, dev_t).map(|_| ()),
        "gdn_log_decay_backward" => b
            .gdn_log_decay_backward(dev_t, dev_t, dev_t, dev_t)
            .map(|_| ()),
        "conv2d_forward" => b
            .conv2d_forward(dev_t, dev_t, None, Conv2dParams::new())
            .map(|_| ()),
        "conv_transpose2d_forward" => b
            .conv_transpose2d_forward(dev_t, dev_t, None, ConvTranspose2dParams::new())
            .map(|_| ()),
        "max_pool2d_forward" => b.max_pool2d_forward(dev_t, [2, 2], [2, 2]).map(|_| ()),
        "conv2d_backward" => b
            .conv2d_backward(dev_t, dev_t, None, dev_t, Conv2dParams::new())
            .map(|_| ()),
        "conv_transpose2d_backward" => b
            .conv_transpose2d_backward(dev_t, dev_t, None, dev_t, ConvTranspose2dParams::new())
            .map(|_| ()),
        "max_pool2d_backward" => b
            .max_pool2d_backward(dev_t, dev_t, [2, 2], [2, 2])
            .map(|_| ()),
        "avg_pool2d_forward" => b.avg_pool2d_forward(dev_t, [2, 2], [2, 2]).map(|_| ()),
        "avg_pool2d_backward" => b
            .avg_pool2d_backward(dev_t, dev_t, [2, 2], [2, 2])
            .map(|_| ()),
        "batch_norm_forward" => b
            .batch_norm_forward(dev_t, dev_t, dev_t, dev_t, dev_t, true, 0.1, 1e-5)
            .map(|_| ()),
        "batch_norm_backward" => b
            .batch_norm_backward(dev_t, dev_t, dev_t, dev_t, dev_t, true)
            .map(|_| ()),
        "interpolate_bilinear_forward" => b
            .interpolate_bilinear_forward(dev_t, [2, 2], false)
            .map(|_| ()),
        "interpolate_bilinear_backward" => b
            .interpolate_bilinear_backward(dev_t, dev_t, false)
            .map(|_| ()),
        "rope_interleaved_forward" => b.rope_interleaved_forward(dev_t, dev_t, dev_t).map(|_| ()),
        "rope_interleaved_backward" => b.rope_interleaved_backward(dev_t, dev_t, dev_t).map(|_| ()),
        "silu_forward" => b.silu_forward(dev_t).map(|_| ()),
        "silu_backward" => b.silu_backward(dev_t, dev_t).map(|_| ()),
        "mul_forward" => b.mul_forward(dev_t, dev_t).map(|_| ()),
        "mul_backward" => b.mul_backward(dev_t, dev_t, dev_t).map(|_| ()),
        "residual_add_forward" => b.residual_add_forward(dev_t, dev_t).map(|_| ()),
        "residual_add_backward" => b.residual_add_backward(dev_t, dev_t, dev_t).map(|_| ()),
        "layer_norm_forward" => b.layer_norm_forward(dev_t, dev_t, dev_t, 1e-6).map(|_| ()),
        "layer_norm_backward" => b
            .layer_norm_backward(dev_t, dev_t, dev_t, dev_t, 1e-6)
            .map(|_| ()),
        "channel_layer_norm_forward" => b
            .channel_layer_norm_forward(dev_t, dev_t, dev_t, 1e-6)
            .map(|_| ()),
        "channel_layer_norm_backward" => b
            .channel_layer_norm_backward(dev_t, dev_t, dev_t, dev_t, 1e-6)
            .map(|_| ()),
        "group_norm_forward" => b
            .group_norm_forward(dev_t, dev_t, dev_t, 1, 1e-5)
            .map(|_| ()),
        "group_norm_backward" => b
            .group_norm_backward(dev_t, dev_t, dev_t, dev_t, 1, 1e-5)
            .map(|_| ()),
        "gelu_erf_forward" => b.gelu_erf_forward(dev_t).map(|_| ()),
        "gelu_erf_backward" => b.gelu_erf_backward(dev_t, dev_t).map(|_| ()),
        "gelu_tanh_forward" => b.gelu_tanh_forward(dev_t).map(|_| ()),
        "gelu_tanh_backward" => b.gelu_tanh_backward(dev_t, dev_t).map(|_| ()),
        "relu_forward" => b.relu_forward(dev_t).map(|_| ()),
        "relu_backward" => b.relu_backward(dev_t, dev_t).map(|_| ()),
        "swiglu_forward" => b.swiglu_forward(dev_t, dev_t).map(|_| ()),
        "swiglu_backward" => b.swiglu_backward(dev_t, dev_t, dev_t).map(|_| ()),
        "tanh_forward" => b.tanh_forward(dev_t).map(|_| ()),
        "tanh_backward" => b.tanh_backward(dev_t, dev_t).map(|_| ()),
        "sub_forward" => b.sub_forward(dev_t, dev_t).map(|_| ()),
        "sub_backward" => b.sub_backward(dev_t, dev_t, dev_t).map(|_| ()),
        "div_forward" => b.div_forward(dev_t, dev_t).map(|_| ()),
        "div_backward" => b.div_backward(dev_t, dev_t, dev_t).map(|_| ()),
        "pow_forward" => b.pow_forward(dev_t, 2.0).map(|_| ()),
        "pow_backward" => b.pow_backward(dev_t, dev_t, 2.0).map(|_| ()),
        "sqrt_forward" => b.sqrt_forward(dev_t).map(|_| ()),
        "sqrt_backward" => b.sqrt_backward(dev_t, dev_t).map(|_| ()),
        "exp_forward" => b.exp_forward(dev_t).map(|_| ()),
        "exp_backward" => b.exp_backward(dev_t, dev_t).map(|_| ()),
        "log_forward" => b.log_forward(dev_t).map(|_| ()),
        "log_backward" => b.log_backward(dev_t, dev_t).map(|_| ()),
        "dropout_forward" => b.dropout_forward(dev_t, 0.5, 7, 11).map(|_| ()),
        "dropout_backward" => b.dropout_backward(dev_t, dev_t).map(|_| ()),
        "mse_loss_forward" => b.mse_loss_forward(dev_t, dev_t).map(|_| ()),
        "mse_loss_backward" => b.mse_loss_backward(dev_t, dev_t).map(|_| ()),
        "l1_loss_forward" => b.l1_loss_forward(dev_t, dev_t).map(|_| ()),
        "l1_loss_backward" => b.l1_loss_backward(dev_t, dev_t).map(|_| ()),
        "huber_loss_forward" => b.huber_loss_forward(dev_t, dev_t, 1.0).map(|_| ()),
        "huber_loss_backward" => b.huber_loss_backward(dev_t, dev_t, 1.0).map(|_| ()),
        "broadcast_sub_forward" => b.broadcast_sub_forward(dev_t, dev_t).map(|_| ()),
        "broadcast_sub_backward" => b.broadcast_sub_backward(dev_t, dev_t, dev_t).map(|_| ()),
        "broadcast_div_forward" => b.broadcast_div_forward(dev_t, dev_t).map(|_| ()),
        "broadcast_div_backward" => b.broadcast_div_backward(dev_t, dev_t, dev_t).map(|_| ()),
        "abs_forward" => b.abs_forward(dev_t).map(|_| ()),
        "abs_backward" => b.abs_backward(dev_t, dev_t).map(|_| ()),
        "neg_forward" => b.neg_forward(dev_t).map(|_| ()),
        "neg_backward" => b.neg_backward(dev_t).map(|_| ()),
        "clamp_forward" => b.clamp_forward(dev_t, -1.0, 1.0).map(|_| ()),
        "clamp_backward" => b.clamp_backward(dev_t, dev_t, -1.0, 1.0).map(|_| ()),
        "reduce_max" => b.reduce_max(dev_t, 0).map(|_| ()),
        "reduce_max_backward" => b.reduce_max_backward(dev_t, dev_t, 0).map(|_| ()),
        "reduce_min" => b.reduce_min(dev_t, 0).map(|_| ()),
        "reduce_min_backward" => b.reduce_min_backward(dev_t, dev_t, 0).map(|_| ()),
        "log_softmax_forward" => b.log_softmax_forward(dev_t).map(|_| ()),
        "log_softmax_backward" => b.log_softmax_backward(dev_t, dev_t).map(|_| ()),
        "softplus_forward" => b.softplus_forward(dev_t).map(|_| ()),
        "softplus_backward" => b.softplus_backward(dev_t, dev_t).map(|_| ()),
        "sequence_log_probs_forward" => {
            b.sequence_log_probs_forward(dev_t, dev_t, None).map(|_| ())
        }
        "sequence_log_probs_backward" => b
            .sequence_log_probs_backward(dev_t, dev_t, dev_t, None)
            .map(|_| ()),
        "matmul_forward" => b.matmul_forward(dev_t, dev_t).map(|_| ()),
        "matmul_backward" => b.matmul_backward(dev_t, dev_t, dev_t).map(|_| ()),
        "bce_loss_forward" => b.bce_loss_forward(dev_t, dev_t).map(|_| ()),
        "bce_loss_backward" => b.bce_loss_backward(dev_t, dev_t).map(|_| ()),
        "bce_with_logits_forward" => b.bce_with_logits_forward(dev_t, dev_t).map(|_| ()),
        "bce_with_logits_backward" => b.bce_with_logits_backward(dev_t, dev_t).map(|_| ()),
        "bce_loss_with_opts_forward" => b
            .bce_loss_with_opts_forward(dev_t, dev_t, ojas_core::BceOpts::default())
            .map(|_| ()),
        "bce_loss_with_opts_backward" => b
            .bce_loss_with_opts_backward(dev_t, dev_t, None, ojas_core::BceOpts::default())
            .map(|_| ()),
        "bce_with_logits_with_opts_forward" => b
            .bce_with_logits_with_opts_forward(dev_t, dev_t, ojas_core::BceOpts::default())
            .map(|_| ()),
        "bce_with_logits_with_opts_backward" => b
            .bce_with_logits_with_opts_backward(dev_t, dev_t, None, ojas_core::BceOpts::default())
            .map(|_| ()),
        "log_sigmoid_forward" => b.log_sigmoid_forward(dev_t).map(|_| ()),
        "log_sigmoid_backward" => b.log_sigmoid_backward(dev_t, dev_t).map(|_| ()),
        "kl_div_forward" => b.kl_div_forward(dev_t, dev_t).map(|_| ()),
        "kl_div_backward" => b.kl_div_backward(dev_t, dev_t).map(|_| ()),
        "nll_loss_forward" => b.nll_loss_forward(dev_t, dev_t, None).map(|_| ()),
        "nll_loss_backward" => b.nll_loss_backward(dev_t, dev_t, None).map(|_| ()),
        "reduce_sum" => b.reduce_sum(dev_t, 0).map(|_| ()),
        "reduce_sum_backward" => b.reduce_sum_backward(dev_t, &[1], 0).map(|_| ()),
        "reduce_mean" => b.reduce_mean(dev_t, 0).map(|_| ()),
        "reduce_mean_backward" => b.reduce_mean_backward(dev_t, &[1], 0).map(|_| ()),
        "concat" => b.concat(&[dev_t, dev_t], 0).map(|_| ()),
        "slice" => b.slice(dev_t, 0, 0, 1).map(|_| ()),
        "slice_backward" => b.slice_backward(dev_t, &[1], 0, 0).map(|_| ()),
        "fill" => b.fill(&[1], DType::F32, 0.0).map(|_| ()),
        "linear_bias_forward" => b.linear_bias_forward(dev_t, dev_t, dev_t).map(|_| ()),
        "linear_bias_backward" => b
            .linear_bias_backward(dev_t, dev_t, dev_t, dev_t)
            .map(|_| ()),
        "broadcast_add_forward" => b.broadcast_add_forward(dev_t, dev_t).map(|_| ()),
        "broadcast_add_backward" => b.broadcast_add_backward(dev_t, dev_t, dev_t).map(|_| ()),
        "broadcast_mul_forward" => b.broadcast_mul_forward(dev_t, dev_t).map(|_| ()),
        "broadcast_mul_backward" => b.broadcast_mul_backward(dev_t, dev_t, dev_t).map(|_| ()),
        "scale_forward" => b.scale_forward(dev_t, 0.5).map(|_| ()),
        "softmax_forward" => b.softmax_forward(dev_t).map(|_| ()),
        "softmax_backward" => b.softmax_backward(dev_t, dev_t).map(|_| ()),
        "seq_mean_forward" => b.seq_mean_forward(dev_t, dev_t).map(|_| ()),
        "seq_mean_backward" => b.seq_mean_backward(dev_t, dev_t, dev_t).map(|_| ()),
        "l2_normalize_forward" => b.l2_normalize_forward(dev_t, 1e-12).map(|_| ()),
        "l2_normalize_backward" => b.l2_normalize_backward(dev_t, dev_t, 1e-12).map(|_| ()),
        "cross_entropy_mean_forward" => {
            b.cross_entropy_mean_forward(dev_t, dev_t, None).map(|_| ())
        }
        "cross_entropy_mean_backward" => b
            .cross_entropy_mean_backward(dev_t, dev_t, None)
            .map(|_| ()),
        "clip_grad_norm" => b.clip_grad_norm(&mut gs[..], 1.0).map(|_| ()),
        "adamw_step" => b
            .adamw_step(
                &mut m,
                dev_t,
                &mut m2,
                &mut m3,
                1,
                AdamWConfig::nanolab(1e-3, 0.0),
            )
            .map(|_| ()),
        "adamw_step_batch" => {
            let mut entries = [AdamWBatchEntry {
                param: &mut m,
                grad: dev_t,
                moment1: &mut m2,
                moment2: &mut m3,
                config: AdamWConfig::nanolab(1e-3, 0.0),
            }];
            b.adamw_step_batch(&mut entries, 1, 0.5)
        }
        "sgd_step" => b
            .sgd_step(&mut m, dev_t, None, 1, SgdConfig::new(1e-3))
            .map(|_| ()),
        "adam_step" => b
            .adam_step(&mut m, dev_t, &mut m2, &mut m3, 1, AdamConfig::new(1e-3))
            .map(|_| ()),
        "rmsprop_step" => b
            .rmsprop_step(&mut m, dev_t, &mut m2, None, None, RmspropConfig::new(1e-3))
            .map(|_| ()),
        "check_grads_finite" => b.check_grads_finite(&[dev_t], Some(1.0e19)),
        "muon_ns5_step" => b
            .muon_ns5_step(&mut m, dev_t, &mut m2, MuonNs5Config::nanolab_default())
            .map(|_| ()),
        "sync" => b.sync(),
        "accumulate_grad" => b.accumulate_grad(&mut m, dev_t),
        "scale_grad" => b.scale_grad(&mut m, 1.0),
        "linear_accumulate" => b.linear_accumulate(&mut m, dev_t, dev_t),
        "adamw_step_scaled" => b.adamw_step_scaled(
            &mut m,
            dev_t,
            &mut m2,
            &mut m3,
            1,
            AdamWConfig::nanolab(1e-3, 0.0),
            0.5,
        ),
        "scan_f32_grads" => b.scan_f32_grads(&[dev_t], true).map(|_| ()),
        "linear_cross_entropy_mean" => b
            .linear_cross_entropy_mean(
                dev_t,
                dev_t,
                dev_t,
                None,
                CeChunk { rows: 1, cols: 1 },
                CeGrads::BOTH,
            )
            .map(|_| ()),
        "cached_attention_forward" => b
            .cached_attention_forward(dev_t, dev_t, dev_t, 1, None)
            .map(|_| ()),
        "cached_attention_masked_forward" => b
            .cached_attention_masked_forward(dev_t, dev_t, dev_t, 1, None, None)
            .map(|_| ()),
        "cached_attention_forward_with_bias" => b
            .cached_attention_forward_with_bias(dev_t, dev_t, dev_t, 1, None, None, false)
            .map(|_| ()),
        "kv_cache_write" => b.kv_cache_write(&mut m, dev_t, 0),
        "paged_kv_write" => b.paged_kv_write(&mut m, dev_t, dev_t, 1, ojas_core::KvPageDType::F32),
        "paged_kv_attention_forward" => b
            .paged_kv_attention_forward(
                dev_t,
                dev_t,
                dev_t,
                dev_t,
                dev_t,
                1,
                ojas_core::KvPageDType::F32,
                None,
            )
            .map(|_| ()),
        "paged_kv_cache_write" => b.paged_kv_cache_write(&mut m, dev_t, dev_t),
        "paged_kv_copy_blocks" => b.paged_kv_copy_blocks(&mut m, dev_t),
        "paged_attention_forward" => b
            .paged_attention_forward(dev_t, dev_t, dev_t, dev_t, dev_t, dev_t, None)
            .map(|_| ()),
        "dequant_affine_bf16" => b
            .dequant_affine_bf16(dev_t, dev_t, dev_t, AffineSpec::q8())
            .map(|_| ()),
        "dequant_fp8_bf16" => b
            .dequant_fp8_bf16(dev_t, dev_t, ojas_core::Fp8Spec::g64())
            .map(|_| ()),
        // The quantised linears' trait defaults validate their operands
        // before they reach `dequant_affine_bf16`, so a `[1]` operand would
        // stop at the validator on every backend. Well-formed q8 operands
        // (`[1, 64]` input, one row of 16 words, one group) reach the
        // backend's own refusal or its kernel.
        "linear_q_forward" => {
            quant_operands(b, false).and_then(|(x, packed, scales, biases, _)| {
                b.linear_q_forward(&x, &packed, &scales, &biases, AffineSpec::q8())
                    .map(|_| ())
            })
        }
        "linear_q_backward_input" => {
            quant_operands(b, true).and_then(|(x, packed, scales, biases, dy)| {
                let dy = dy.expect("quant_operands(.., true) makes a gradient");
                b.linear_q_backward_input(&x, &packed, &scales, &biases, AffineSpec::q8(), &dy)
                    .map(|_| ())
            })
        }
        "linear_quant_forward" => {
            quant_operands(b, false).and_then(|(x, packed, scales, biases, _)| {
                b.linear_quant_forward(
                    &x,
                    &packed,
                    Some(&scales),
                    Some(&biases),
                    ojas_core::QuantScheme::Affine(AffineSpec::q8()),
                    1,
                    64,
                )
                .map(|_| ())
            })
        }
        "argmax_rows" => b.argmax_rows(dev_t).map(|_| ()),
        "topk_rows" => b.topk_rows(dev_t, 1).map(|_| ()),
        "cast_bf16" => b.cast_bf16(dev_t).map(|_| ()),
        "cast_f16" => b.cast_f16(dev_t).map(|_| ()),
        "to_bf16" => b.to_bf16(dev_t).map(|_| ()),
        "to_f16" => b.to_f16(dev_t).map(|_| ()),
        "to_f32" => b.to_f32(dev_t).map(|_| ()),
        "cast_fp8_e4m3" => b.cast_fp8_e4m3(dev_t).map(|_| ()),
        "cast_fp8_e5m2" => b.cast_fp8_e5m2(dev_t).map(|_| ()),
        "to_fp8_e4m3" => b.to_fp8_e4m3(dev_t).map(|_| ()),
        "to_fp8_e5m2" => b.to_fp8_e5m2(dev_t).map(|_| ()),
        "to_fp8_e4m3_scaled" => b.to_fp8_e4m3_scaled("k", dev_t).map(|_| ()),
        "adam_step_batch" => {
            let mut entries = [ojas_core::AdamBatchEntry {
                param: &mut m,
                grad: dev_t,
                moment1: &mut m2,
                moment2: &mut m3,
                config: ojas_core::AdamConfig::new(1e-3),
            }];
            b.adam_step_batch(&mut entries, 0, 1.0)
        }
        "rmsprop_step_batch" => {
            let mut entries = [ojas_core::RMSpropBatchEntry {
                param: &mut m,
                grad: dev_t,
                square_avg: &mut m2,
                momentum_buf: None,
                grad_avg: None,
                config: ojas_core::RMSpropConfig::new(1e-3),
            }];
            b.rmsprop_step_batch(&mut entries, 1.0)
        }
        "adagrad_step" => b
            .adagrad_step(
                &mut m,
                dev_t,
                &mut m2,
                0,
                ojas_core::AdagradConfig::new(1e-2),
            )
            .map(|_| ()),
        "adagrad_step_batch" => {
            let mut entries = [ojas_core::AdagradBatchEntry {
                param: &mut m,
                grad: dev_t,
                state_sum: &mut m2,
                config: ojas_core::AdagradConfig::new(1e-2),
            }];
            b.adagrad_step_batch(&mut entries, 0, 1.0)
        }
        "grad_scaler_unscale_check" => {
            let mut gs = [m];
            b.grad_scaler_unscale_check(&mut gs, 1.0).map(|_| ())
        }
        "autocast_region" => b.autocast_region(AutocastMode::Off).map(|_| ()),
        "execute_ir" => ojas_core::ir::ops::exp_forward(dev_t)
            .and_then(|g| b.execute_ir("execute_ir", &g, &[dev_t]).map(|_| ())),
        _ => return None,
    })
}

fn assert_capabilities_valid(label: &str, numerics: Numerics, caps: BackendCapabilities) {
    let all_ops: BTreeSet<&str> = BACKEND_OP_METHODS.iter().copied().collect();

    let mut seen_supported = BTreeSet::new();
    for &op in caps.supported_ops {
        assert!(
            all_ops.contains(op),
            "{label}: supported_ops names unknown op `{op}`"
        );
        assert!(
            seen_supported.insert(op),
            "{label}: duplicate op `{op}` in supported_ops"
        );
    }

    let mut seen_exact = BTreeSet::new();
    for &op in caps.exact_ops {
        assert!(
            seen_supported.contains(op),
            "{label}: exact_ops names `{op}` which is not in supported_ops"
        );
        assert!(
            seen_exact.insert(op),
            "{label}: duplicate op `{op}` in exact_ops"
        );
    }

    if numerics == Numerics::Fast {
        assert!(
            caps.exact_ops.is_empty(),
            "{label}: Numerics::Fast backend must not claim exact_ops, got {:?}",
            caps.exact_ops
        );
    }
}

fn verify_live_backend<B: Backend + ?Sized>(label: &str, b: &B, host_t: &Tensor, dev_t: &Tensor) {
    let caps = b.capabilities();
    assert_capabilities_valid(label, b.numerics(), caps);

    for &op in BACKEND_OP_METHODS {
        let res = invoke_op(b, op, host_t, dev_t)
            .unwrap_or_else(|| panic!("conformance table is missing op `{op}`"));
        let is_unsupported = matches!(res, Err(OjasError::Unsupported { .. }));
        let expected_callable = if b.numerics() == Numerics::Exact {
            caps.supports_exact(op)
        } else {
            caps.supports(op)
        };
        if expected_callable {
            assert!(
                !is_unsupported,
                "{label}: declared `{op}` callable, but it returned {res:?}"
            );
        } else {
            assert!(
                is_unsupported,
                "{label}: declared `{op}` unsupported/non-exact, but it returned {res:?} instead of OjasError::Unsupported"
            );
        }
    }
}

#[test]
fn default_backend_core_is_fail_closed() {
    let budget = Budget::new(1 << 16);
    let stub = DefaultStub {
        id: BackendId::Hip,
        budget,
    };
    assert_eq!(
        Numerics::default(),
        Numerics::Fast,
        "Numerics::default() must match BackendCore::numerics() (Numerics::Fast)"
    );
    assert_eq!(
        stub.numerics(),
        Numerics::Fast,
        "BackendCore::numerics() must default fail-closed to Numerics::Fast"
    );
    assert_eq!(
        stub.capabilities(),
        BackendCapabilities::empty(),
        "BackendCore::capabilities() must default fail-closed to empty"
    );
    assert_eq!(stub.capabilities().subnormals, SubnormalMode::FlushToZero);
    assert!(!stub.capabilities().preserves_subnormals());
    assert_capabilities_valid("DefaultStub", stub.numerics(), stub.capabilities());
}

#[test]
fn cpu_capabilities_conform_in_fast_and_exact() {
    let budget = Budget::new(1 << 20);
    let host_t = Tensor::from_f32(&[1.0], &[1], &budget).unwrap();

    let cpu_fast = CpuBackend::new(budget.clone());
    assert_eq!(cpu_fast.numerics(), Numerics::Fast);
    assert_eq!(cpu_fast.capabilities().subnormals, SubnormalMode::Preserve);
    assert!(cpu_fast.capabilities().preserves_subnormals());
    verify_live_backend("CpuBackend(Fast)", &cpu_fast, &host_t, &host_t);
    assert_eq!(
        cpu_fast.capabilities().supported_ops.len(),
        BACKEND_OP_METHODS.len()
    );
    assert!(cpu_fast.capabilities().exact_ops.is_empty());

    let cpu_exact = CpuBackend::new(budget).with_numerics(Numerics::Exact);
    assert_eq!(cpu_exact.numerics(), Numerics::Exact);
    verify_live_backend("CpuBackend(Exact)", &cpu_exact, &host_t, &host_t);
    assert_eq!(
        cpu_exact.capabilities().exact_ops.len(),
        BACKEND_OP_METHODS.len()
    );
}

/// Every trait `op` method [`MetalBackend`] leaves at a refusing trait
/// default, in trait order.
const METAL_REFUSED_OPS: &[&str] = &[
    "execute_ir",
    "adam_step_batch",
    "rmsprop_step_batch",
    "adagrad_step",
    "adagrad_step_batch",
    "grad_scaler_unscale_check",
    "sgd_step",
    "adam_step",
    "rmsprop_step",
    "broadcast_sub_forward",
    "broadcast_sub_backward",
    "broadcast_div_forward",
    "broadcast_div_backward",
    "abs_forward",
    "abs_backward",
    "neg_forward",
    "neg_backward",
    "clamp_forward",
    "clamp_backward",
    "reduce_max",
    "reduce_max_backward",
    "reduce_min",
    "reduce_min_backward",
    "matmul_forward",
    "matmul_backward",
    "cached_attention_forward_with_bias",
    "paged_kv_write",
    "paged_kv_attention_forward",
    "paged_kv_copy_blocks",
    "cast_f16",
    "to_f16",
    "cast_fp8_e4m3",
    "cast_fp8_e5m2",
    "to_fp8_e4m3",
    "to_fp8_e5m2",
    "to_fp8_e4m3_scaled",
];

#[test]
fn metal_capabilities_reflect_partial_exact_contract() {
    let fast = MetalBackend::capabilities_for(Numerics::Fast, Conv2dTensorOps::Off);
    assert_capabilities_valid("MetalBackend(Fast)", Numerics::Fast, fast);
    assert!(fast.exact_ops.is_empty());
    // Metal refuses exactly the trait defaults that refuse: `group_norm_backward`
    // and the elementwise math and regression loss ops it has no kernel for.
    let refused: Vec<&str> = BACKEND_OP_METHODS
        .iter()
        .copied()
        .filter(|op| !fast.supports(op))
        .collect();
    assert_eq!(refused, METAL_REFUSED_OPS);
    assert_eq!(
        fast.supported_ops.len(),
        BACKEND_OP_METHODS.len() - METAL_REFUSED_OPS.len()
    );
    assert_eq!(fast.supported_ops, METAL_SUPPORTED_OPS);

    let exact_im2col = MetalBackend::capabilities_for(Numerics::Exact, Conv2dTensorOps::Off);
    assert_capabilities_valid(
        "MetalBackend(Exact, Conv2dTensorOps::Off)",
        Numerics::Exact,
        exact_im2col,
    );
    assert_eq!(exact_im2col.supported_ops, METAL_STRICT_EXACT_SUPPORTED_OPS);
    assert_eq!(exact_im2col.exact_ops, METAL_EXACT_OPS);
    assert_eq!(exact_im2col.subnormals, SubnormalMode::FlushToZero);
    assert!(!exact_im2col.preserves_subnormals());
    assert!(exact_im2col.supports_exact("linear_forward"));
    assert!(exact_im2col.supports_exact("linear_backward"));
    assert!(exact_im2col.supports_exact("linear_backward_input"));
    assert!(exact_im2col.supports_exact("linear_backward_weight"));
    assert!(exact_im2col.supports_exact("linear_bias_forward"));
    assert!(exact_im2col.supports_exact("conv2d_forward"));
    // Metal Exact covers all CORE_EXACT_OPS via tessl::exact_ops + fixed-order GEMM.
    assert!(
        exact_im2col
            .non_exact_ops(ojas_core::CORE_EXACT_OPS)
            .is_empty(),
        "Metal Exact missing CORE_EXACT_OPS: {:?}",
        exact_im2col.non_exact_ops(ojas_core::CORE_EXACT_OPS)
    );
    assert!(exact_im2col.supports("rms_norm_forward"));
    assert!(exact_im2col.supports_exact("rms_norm_forward"));
    assert!(exact_im2col.supports_exact("causal_sdpa_forward"));
    assert!(exact_im2col.supports_exact("causal_sdpa_backward"));
    assert!(exact_im2col.supports_exact("adamw_step"));
    assert!(!exact_im2col.supports("chunked_gdn_forward"));
    assert!(!exact_im2col.supports_exact("chunked_gdn_forward"));
    assert!(!exact_im2col.supports_exact("muon_ns5_step"));

    let exact_tops = MetalBackend::capabilities_for(Numerics::Exact, Conv2dTensorOps::F32);
    assert_capabilities_valid(
        "MetalBackend(Exact, Conv2dTensorOps::F32)",
        Numerics::Exact,
        exact_tops,
    );
    assert_eq!(exact_tops.supported_ops, METAL_STRICT_EXACT_SUPPORTED_OPS);
    assert!(exact_tops.supports_exact("linear_forward"));
    assert!(!exact_tops.supports_exact("conv2d_forward"));

    // Explicit partial fixed-order GEMM mode reports Numerics::Fast and empty exact_ops.
    let partial =
        MetalBackend::capabilities_for_mode(MetalNumerics::FixedOrderGemm, Conv2dTensorOps::Off);
    assert_capabilities_valid("MetalBackend(FixedOrderGemm)", Numerics::Fast, partial);
    assert_eq!(partial.supported_ops, METAL_SUPPORTED_OPS);
    assert!(partial.exact_ops.is_empty());

    // Preflight helper check: in strict Exact mode, non-exact compute ops are unsupported.
    let required = ["linear_forward", "rms_norm_forward", "group_norm_backward"];
    assert_eq!(
        exact_im2col.unsupported_ops(&required),
        vec!["group_norm_backward"]
    );
    assert_eq!(
        exact_im2col.unsupported_ops(&["linear_forward", "hypothetical_op"]),
        vec!["hypothetical_op"]
    );
    assert_eq!(
        exact_im2col.non_exact_ops(&required),
        vec!["group_norm_backward"]
    );
}

#[test]
fn wgpu_capabilities_conform() {
    assert_capabilities_valid(
        "WgpuBackend(static)",
        Numerics::Fast,
        WgpuBackend::CAPABILITIES,
    );
    assert!(WgpuBackend::CAPABILITIES.exact_ops.is_empty());
    assert_eq!(
        WgpuBackend::CAPABILITIES.subnormals,
        SubnormalMode::FlushToZero
    );

    let exact_caps = WgpuBackend::capabilities_for(Numerics::Exact);
    assert_capabilities_valid("WgpuBackend(static Exact)", Numerics::Exact, exact_caps);
    assert_eq!(exact_caps.exact_ops, WGPU_EXACT_OPS);
    assert_eq!(exact_caps.subnormals, SubnormalMode::FlushToZero);

    let budget = Budget::new(1 << 24);
    let Some(gpu) = open_or_skip(
        Gpu::Wgpu,
        "wgpu_capabilities_conform",
        WgpuBackend::open(budget.clone()),
    ) else {
        return;
    };
    let host_t = Tensor::from_f32(&[1.0], &[1], &budget).unwrap();
    let dev_t = gpu.upload(&host_t).unwrap();
    assert_eq!(gpu.numerics(), Numerics::Fast);
    verify_live_backend("WgpuBackend(Fast)", &gpu, &host_t, &dev_t);

    let gpu_exact = gpu.with_numerics(Numerics::Exact);
    assert_eq!(gpu_exact.numerics(), Numerics::Exact);
    verify_live_backend("WgpuBackend(Exact)", &gpu_exact, &host_t, &dev_t);
}

#[test]
fn coverage_summary_matrix() {
    let total = BACKEND_OP_METHODS.len();
    let rows: &[(&str, Numerics, BackendCapabilities)] = &[
        (
            "CpuBackend (Exact)",
            Numerics::Exact,
            CpuBackend::capabilities_for(Numerics::Exact),
        ),
        (
            "CpuBackend (Fast)",
            Numerics::Fast,
            CpuBackend::capabilities_for(Numerics::Fast),
        ),
        (
            "MetalBackend (Exact, Conv2dTensorOps::Off)",
            Numerics::Exact,
            MetalBackend::capabilities_for(Numerics::Exact, Conv2dTensorOps::Off),
        ),
        (
            "MetalBackend (Exact, Conv2dTensorOps::F32)",
            Numerics::Exact,
            MetalBackend::capabilities_for(Numerics::Exact, Conv2dTensorOps::F32),
        ),
        (
            "MetalBackend (Fast)",
            Numerics::Fast,
            MetalBackend::capabilities_for(Numerics::Fast, Conv2dTensorOps::Off),
        ),
        (
            "WgpuBackend (Fast)",
            Numerics::Fast,
            WgpuBackend::CAPABILITIES,
        ),
    ];

    println!("| Backend | Numerics | Supported Ops | Exact Ops |");
    println!("| :--- | :--- | ---: | ---: |");
    for &(name, numerics, caps) in rows {
        assert_capabilities_valid(name, numerics, caps);
        println!(
            "| {name} | {numerics:?} | {}/{total} | {}/{total} |",
            caps.supported_ops.len(),
            caps.exact_ops.len(),
        );
    }
}
