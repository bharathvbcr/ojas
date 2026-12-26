//! Adversarial helper (card ft-fe7dcee6): a backend that answers every `op`
//! with `Err("reached:<name>")` and records the name, plus a call table
//! that invokes any op by name on any backend. Used to ask, behaviourally,
//! whether a wrapper reaches the wrapped backend for every method, instead
//! of reading source text.

#![allow(dead_code)]

use std::sync::Mutex;

use ojas_core::{
    with_backend_methods, AdamConfig, AdamWConfig, AffineSpec, AttentionOpts, AutocastMode,
    Backend, BackendCore, BackendFloat, BackendId, BackendInt, BackendModule, Budget, CeChunk,
    CeGrads, Conv2dParams, ConvTranspose2dParams, DType, GdnInputs, KvPageDType, MuonNs5Config,
    Numerics, OjasError, OptimizerKind, QuantScheme, RmspropConfig, SgdConfig, Tensor,
};

/// A fold that keeps nothing: the call table only asks where `lend_host` went.
struct NoFold;

impl ojas_core::HostFold for NoFold {
    fn fold(&mut self, _: usize, _: ojas_core::HostSlice<'_>) -> Result<(), OjasError> {
        Ok(())
    }
}

/// A source that writes nothing: the call table only asks where `upload_from`
/// went.
struct NoSource;

impl ojas_core::HostSource for NoSource {
    fn write(&mut self, _: &mut ojas_core::HostSink<'_>) -> Result<(), OjasError> {
        Ok(())
    }
}

/// Every `Backend` op, answered with its own name.
pub struct Reach {
    budget: Budget,
    seen: Mutex<Vec<&'static str>>,
}

impl Reach {
    pub fn new() -> Self {
        Self {
            budget: Budget::new(1 << 20),
            seen: Mutex::new(Vec::new()),
        }
    }

    fn reached(&self, name: &'static str) -> OjasError {
        self.seen.lock().unwrap().push(name);
        OjasError::Backend {
            id: BackendId::Cpu,
            detail: format!("reached:{name}"),
        }
    }

    /// How many times `name` reached this backend.
    pub fn count(&self, name: &str) -> usize {
        self.seen
            .lock()
            .unwrap()
            .iter()
            .filter(|n| **n == name)
            .count()
    }

    pub fn total(&self) -> usize {
        self.seen.lock().unwrap().len()
    }
}

macro_rules! reach_method {
    (pure, $s:ident, $name:ident, [$($arg:ident : $ty:ty),*], $ret:ty) => {};
    (op, $s:ident, $name:ident, [$($arg:ident : $ty:ty),*], $ret:ty) => {
        #[allow(unused_variables, clippy::too_many_arguments)]
        fn $name(&$s $(, $arg: $ty)*) -> $ret {
            Err($s.reached(stringify!($name)))
        }
    };
}

macro_rules! reach_methods {
    ({ $s:ident, $group:ident } $($kind:ident fn $name:ident(&self $(, $arg:ident : $ty:ty)*) -> $ret:ty;)*) => {
        $(
            ojas_core::emit_in_group!($group, $name,
                reach_method!($kind, $s, $name, [$($arg : $ty),*], $ret);
            );
        )*
    };
}

impl BackendCore for Reach {
    with_backend_methods!(reach_methods, { self, core});
    fn id(&self) -> BackendId {
        BackendId::Cpu
    }
    fn budget(&self) -> &Budget {
        &self.budget
    }
    fn numerics(&self) -> Numerics {
        Numerics::Exact
    }
    fn optimizer_scratch_bytes(
        &self,
        _: OptimizerKind,
        _: usize,
        _: usize,
    ) -> Result<Option<u64>, OjasError> {
        Ok(None)
    }
    fn bf16_operands(&self) -> bool {
        false
    }
    fn native_bf16_compute(&self) -> bool {
        false
    }
    fn native_f16_compute(&self) -> bool {
        false
    }
    fn native_fp8_compute(&self) -> bool {
        false
    }
}

impl BackendFloat for Reach {
    with_backend_methods!(reach_methods, { self, float});
}

impl BackendInt for Reach {
    with_backend_methods!(reach_methods, { self, int});
}

impl BackendModule for Reach {
    with_backend_methods!(reach_methods, { self, module});
}

impl ojas_core::BackendOptim for Reach {
    with_backend_methods!(reach_methods, { self, optim});
}

/// Call op `name` on `b` with minimal operands. `None` when the table has no
/// such op (the caller asserts the table covers `ojas_core::BACKEND_METHODS`).
pub fn call<B: Backend + ?Sized>(b: &B, name: &str) -> Option<Result<(), OjasError>> {
    let budget = Budget::new(1 << 20);
    let t = Tensor::from_f32(&[1.0], &[1], &budget).unwrap();
    let mut m = t.clone();
    let mut m2 = t.clone();
    let mut m3 = t.clone();
    let mut gs = vec![t.clone()];
    let inputs = GdnInputs {
        q: &t,
        k: &t,
        v: &t,
        g: &t,
        beta: &t,
        initial_state: None,
        cu_seqlens: None,
    };
    let _ = (&mut m2, &mut m3, &mut gs, &inputs);
    Some(match name {
        "upload" => b.upload(&t).map(|_| ()),
        "download" => b.download(&t).map(|_| ()),
        "lend_host" => b.lend_host(&[&t], Box::new(NoFold)).map(|_| ()),
        "scan_f32_grads" => b.scan_f32_grads(&[&t], true).map(|_| ()),
        "upload_from" => b
            .upload_from(&[1], DType::F32, Box::new(NoSource))
            .map(|_| ()),
        "execute_ir" => b
            .execute_ir(
                "execute_ir",
                &ojas_core::ir::ops::sqrt_forward(&t).unwrap(),
                &[&t],
            )
            .map(|_| ()),
        "permute" => b.permute(&t, &[0usize]).map(|_| ()),
        "embedding_forward" => b.embedding_forward(&t, &t).map(|_| ()),
        "embedding_backward" => b.embedding_backward(&t, &t, &t).map(|_| ()),
        "linear_forward" => b.linear_forward(&t, &t).map(|_| ()),
        "linear_accumulate" => b.linear_accumulate(&mut m, &t, &t).map(|_| ()),
        "linear_backward" => b.linear_backward(&t, &t, &t).map(|_| ()),
        "linear_backward_input" => b.linear_backward_input(&t, &t, &t).map(|_| ()),
        "linear_backward_weight" => b.linear_backward_weight(&t, &t, &t).map(|_| ()),
        "rms_norm_forward" => b.rms_norm_forward(&t, &t, 1.0).map(|_| ()),
        "rms_norm_backward" => b.rms_norm_backward(&t, &t, &t, 1.0).map(|_| ()),
        "rope_half_split_forward" => b.rope_half_split_forward(&t, &t, &t).map(|_| ()),
        "rope_half_split_backward" => b.rope_half_split_backward(&t, &t, &t).map(|_| ()),
        "rms_qk_norm_forward" => b.rms_qk_norm_forward(&t, &t, &t, &t, 1.0).map(|_| ()),
        "rms_qk_norm_backward" => b
            .rms_qk_norm_backward(&t, &t, &t, &t, &t, &t, 1.0)
            .map(|_| ()),
        "rms_qkv_norm_forward" => b
            .rms_qkv_norm_forward(&t, &t, &t, None, None, 1.0)
            .map(|_| ()),
        "causal_sdpa_forward" => b.causal_sdpa_forward(&t, &t, &t, None).map(|_| ()),
        "causal_sdpa_backward" => b
            .causal_sdpa_backward(&t, &t, &t, &t, &t, &t, None)
            .map(|_| ()),
        "causal_sdpa_backward_recompute" => b
            .causal_sdpa_backward_recompute(&t, &t, &t, &t, None)
            .map(|_| ()),
        "attention_forward" => b
            .attention_forward(&t, &t, &t, AttentionOpts::default())
            .map(|_| ()),
        "attention_forward_saving" => b
            .attention_forward_saving(&t, &t, &t, AttentionOpts::default())
            .map(|_| ()),
        "attention_backward" => b
            .attention_backward(&t, &t, &t, &t, &t, &t, AttentionOpts::default(), false)
            .map(|_| ()),
        "per_head_sigmoid_gate_forward" => {
            b.per_head_sigmoid_gate_forward(&t, &t, &t, &t).map(|_| ())
        }
        "per_head_sigmoid_gate_backward" => b
            .per_head_sigmoid_gate_backward(&t, &t, &t, &t, &t)
            .map(|_| ()),
        "per_head_sigmoid_gate_forward_saving" => b
            .per_head_sigmoid_gate_forward_saving(&t, &t, &t, &t)
            .map(|_| ()),
        "per_head_sigmoid_gate_backward_saved" => b
            .per_head_sigmoid_gate_backward_saved(&t, &t, &t, &t, &t, &t)
            .map(|_| ()),
        "value_residual_blend_forward" => b.value_residual_blend_forward(&t, &t, &t).map(|_| ()),
        "value_residual_blend_backward" => {
            b.value_residual_blend_backward(&t, &t, &t, &t).map(|_| ())
        }
        "chunked_gdn_forward" => b.chunked_gdn_forward(inputs).map(|_| ()),
        "chunked_gdn_backward" => b.chunked_gdn_backward(inputs, &t, &t, None).map(|_| ()),
        "causal_conv1d_silu_forward" => b.causal_conv1d_silu_forward(&t, &t).map(|_| ()),
        "causal_conv1d_silu_backward" => b.causal_conv1d_silu_backward(&t, &t, &t).map(|_| ()),
        "causal_conv1d_silu_packed_forward" => b
            .causal_conv1d_silu_packed_forward(&t, &t, &[0, 1])
            .map(|_| ()),
        "causal_conv1d_silu_packed_backward" => b
            .causal_conv1d_silu_packed_backward(&t, &t, &[0, 1], &t)
            .map(|_| ()),
        "gated_rms_norm_forward" => b.gated_rms_norm_forward(&t, &t, &t, 1.0).map(|_| ()),
        "gated_rms_norm_backward" => b.gated_rms_norm_backward(&t, &t, &t, &t, 1.0).map(|_| ()),
        "rope_partial_forward" => b.rope_partial_forward(&t, &t, &t).map(|_| ()),
        "rope_partial_backward" => b.rope_partial_backward(&t, &t, &t).map(|_| ()),
        "sigmoid_forward" => b.sigmoid_forward(&t).map(|_| ()),
        "sigmoid_backward" => b.sigmoid_backward(&t, &t).map(|_| ()),
        "gdn_log_decay_forward" => b.gdn_log_decay_forward(&t, &t, &t).map(|_| ()),
        "gdn_log_decay_backward" => b.gdn_log_decay_backward(&t, &t, &t, &t).map(|_| ()),
        "conv2d_forward" => b
            .conv2d_forward(&t, &t, None, Conv2dParams::new())
            .map(|_| ()),
        "conv_transpose2d_forward" => b
            .conv_transpose2d_forward(&t, &t, None, ConvTranspose2dParams::new())
            .map(|_| ()),
        "max_pool2d_forward" => b.max_pool2d_forward(&t, [2, 2], [2, 2]).map(|_| ()),
        "avg_pool2d_forward" => b.avg_pool2d_forward(&t, [2, 2], [2, 2]).map(|_| ()),
        "avg_pool2d_backward" => b.avg_pool2d_backward(&t, &t, [2, 2], [2, 2]).map(|_| ()),
        "batch_norm_forward" => b
            .batch_norm_forward(&t, &t, &t, &t, &t, true, 0.1, 1e-5)
            .map(|_| ()),
        "batch_norm_backward" => b.batch_norm_backward(&t, &t, &t, &t, &t, true).map(|_| ()),
        "conv2d_backward" => b
            .conv2d_backward(&t, &t, None, &t, Conv2dParams::new())
            .map(|_| ()),
        "conv_transpose2d_backward" => b
            .conv_transpose2d_backward(&t, &t, None, &t, ConvTranspose2dParams::new())
            .map(|_| ()),
        "max_pool2d_backward" => b.max_pool2d_backward(&t, &t, [2, 2], [2, 2]).map(|_| ()),
        "interpolate_bilinear_forward" => b
            .interpolate_bilinear_forward(&t, [2, 2], false)
            .map(|_| ()),
        "interpolate_bilinear_backward" => {
            b.interpolate_bilinear_backward(&t, &t, false).map(|_| ())
        }
        "rope_interleaved_forward" => b.rope_interleaved_forward(&t, &t, &t).map(|_| ()),
        "rope_interleaved_backward" => b.rope_interleaved_backward(&t, &t, &t).map(|_| ()),
        "silu_forward" => b.silu_forward(&t).map(|_| ()),
        "silu_backward" => b.silu_backward(&t, &t).map(|_| ()),
        "swiglu_forward" => b.swiglu_forward(&t, &t).map(|_| ()),
        "swiglu_backward" => b.swiglu_backward(&t, &t, &t).map(|_| ()),
        "mul_forward" => b.mul_forward(&t, &t).map(|_| ()),
        "mul_backward" => b.mul_backward(&t, &t, &t).map(|_| ()),
        "residual_add_forward" => b.residual_add_forward(&t, &t).map(|_| ()),
        "residual_add_backward" => b.residual_add_backward(&t, &t, &t).map(|_| ()),
        "layer_norm_forward" => b.layer_norm_forward(&t, &t, &t, 1e-6).map(|_| ()),
        "layer_norm_backward" => b.layer_norm_backward(&t, &t, &t, &t, 1e-6).map(|_| ()),
        "channel_layer_norm_forward" => b.channel_layer_norm_forward(&t, &t, &t, 1e-6).map(|_| ()),
        "channel_layer_norm_backward" => b
            .channel_layer_norm_backward(&t, &t, &t, &t, 1e-6)
            .map(|_| ()),
        "group_norm_forward" => b.group_norm_forward(&t, &t, &t, 1, 1e-5).map(|_| ()),
        "group_norm_backward" => b.group_norm_backward(&t, &t, &t, &t, 1, 1e-5).map(|_| ()),
        "gelu_erf_forward" => b.gelu_erf_forward(&t).map(|_| ()),
        "gelu_erf_backward" => b.gelu_erf_backward(&t, &t).map(|_| ()),
        "gelu_tanh_forward" => b.gelu_tanh_forward(&t).map(|_| ()),
        "gelu_tanh_backward" => b.gelu_tanh_backward(&t, &t).map(|_| ()),
        "relu_forward" => b.relu_forward(&t).map(|_| ()),
        "relu_backward" => b.relu_backward(&t, &t).map(|_| ()),
        "tanh_forward" => b.tanh_forward(&t).map(|_| ()),
        "tanh_backward" => b.tanh_backward(&t, &t).map(|_| ()),
        "reduce_sum" => b.reduce_sum(&t, 0).map(|_| ()),
        "reduce_sum_backward" => b.reduce_sum_backward(&t, &[1], 0).map(|_| ()),
        "reduce_mean" => b.reduce_mean(&t, 0).map(|_| ()),
        "reduce_mean_backward" => b.reduce_mean_backward(&t, &[1], 0).map(|_| ()),
        "concat" => b.concat(&[&t, &t], 0).map(|_| ()),
        "slice" => b.slice(&t, 0, 0, 1).map(|_| ()),
        "slice_backward" => b.slice_backward(&t, &[1], 0, 0).map(|_| ()),
        "fill" => b.fill(&[1], DType::F32, 0.0).map(|_| ()),
        "linear_bias_forward" => b.linear_bias_forward(&t, &t, &t).map(|_| ()),
        "linear_bias_backward" => b.linear_bias_backward(&t, &t, &t, &t).map(|_| ()),
        "broadcast_add_forward" => b.broadcast_add_forward(&t, &t).map(|_| ()),
        "broadcast_add_backward" => b.broadcast_add_backward(&t, &t, &t).map(|_| ()),
        "broadcast_mul_forward" => b.broadcast_mul_forward(&t, &t).map(|_| ()),
        "broadcast_mul_backward" => b.broadcast_mul_backward(&t, &t, &t).map(|_| ()),
        "scale_forward" => b.scale_forward(&t, 0.5).map(|_| ()),
        "softmax_forward" => b.softmax_forward(&t).map(|_| ()),
        "softmax_backward" => b.softmax_backward(&t, &t).map(|_| ()),
        "seq_mean_forward" => b.seq_mean_forward(&t, &t).map(|_| ()),
        "seq_mean_backward" => b.seq_mean_backward(&t, &t, &t).map(|_| ()),
        "l2_normalize_forward" => b.l2_normalize_forward(&t, 1e-12).map(|_| ()),
        "l2_normalize_backward" => b.l2_normalize_backward(&t, &t, 1e-12).map(|_| ()),
        "cross_entropy_mean_forward" => b.cross_entropy_mean_forward(&t, &t, None).map(|_| ()),
        "cross_entropy_mean_backward" => b.cross_entropy_mean_backward(&t, &t, None).map(|_| ()),
        "clip_grad_norm" => b.clip_grad_norm(&mut gs[..], 1.0).map(|_| ()),
        "adamw_step" => b
            .adamw_step(
                &mut m,
                &t,
                &mut m2,
                &mut m3,
                1,
                AdamWConfig::nanolab(1e-3, 0.0),
            )
            .map(|_| ()),
        "adamw_step_batch" => b.adamw_step_batch(&mut [], 1, 1.0).map(|_| ()),
        "sgd_step" => b
            .sgd_step(&mut m, &t, None, 1, SgdConfig::new(1e-3))
            .map(|_| ()),
        "adam_step" => b
            .adam_step(&mut m, &t, &mut m2, &mut m3, 1, AdamConfig::new(1e-3))
            .map(|_| ()),
        "rmsprop_step" => b
            .rmsprop_step(&mut m, &t, &mut m2, None, None, RmspropConfig::new(1e-3))
            .map(|_| ()),
        "check_grads_finite" => b.check_grads_finite(&[&t], None).map(|_| ()),
        "muon_ns5_step" => b
            .muon_ns5_step(&mut m, &t, &mut m2, MuonNs5Config::nanolab_default())
            .map(|_| ()),
        "sync" => b.sync().map(|_| ()),
        "accumulate_grad" => b.accumulate_grad(&mut m, &t).map(|_| ()),
        "scale_grad" => b.scale_grad(&mut m, 1.0).map(|_| ()),
        "adamw_step_scaled" => b
            .adamw_step_scaled(
                &mut m,
                &t,
                &mut m2,
                &mut m3,
                1,
                AdamWConfig::nanolab(1e-3, 0.0),
                0.5,
            )
            .map(|_| ()),
        "sub_forward" => b.sub_forward(&t, &t).map(|_| ()),
        "sub_backward" => b.sub_backward(&t, &t, &t).map(|_| ()),
        "div_forward" => b.div_forward(&t, &t).map(|_| ()),
        "div_backward" => b.div_backward(&t, &t, &t).map(|_| ()),
        "pow_forward" => b.pow_forward(&t, 2.0).map(|_| ()),
        "pow_backward" => b.pow_backward(&t, &t, 2.0).map(|_| ()),
        "sqrt_forward" => b.sqrt_forward(&t).map(|_| ()),
        "sqrt_backward" => b.sqrt_backward(&t, &t).map(|_| ()),
        "exp_forward" => b.exp_forward(&t).map(|_| ()),
        "exp_backward" => b.exp_backward(&t, &t).map(|_| ()),
        "log_forward" => b.log_forward(&t).map(|_| ()),
        "log_backward" => b.log_backward(&t, &t).map(|_| ()),
        "dropout_forward" => b.dropout_forward(&t, 0.1, 1, 2).map(|_| ()),
        "dropout_backward" => b.dropout_backward(&t, &t).map(|_| ()),
        "mse_loss_forward" => b.mse_loss_forward(&t, &t).map(|_| ()),
        "mse_loss_backward" => b.mse_loss_backward(&t, &t).map(|_| ()),
        "l1_loss_forward" => b.l1_loss_forward(&t, &t).map(|_| ()),
        "l1_loss_backward" => b.l1_loss_backward(&t, &t).map(|_| ()),
        "huber_loss_forward" => b.huber_loss_forward(&t, &t, 1.0).map(|_| ()),
        "huber_loss_backward" => b.huber_loss_backward(&t, &t, 1.0).map(|_| ()),
        "broadcast_sub_forward" => b.broadcast_sub_forward(&t, &t).map(|_| ()),
        "broadcast_sub_backward" => b.broadcast_sub_backward(&t, &t, &t).map(|_| ()),
        "broadcast_div_forward" => b.broadcast_div_forward(&t, &t).map(|_| ()),
        "broadcast_div_backward" => b.broadcast_div_backward(&t, &t, &t).map(|_| ()),
        "abs_forward" => b.abs_forward(&t).map(|_| ()),
        "abs_backward" => b.abs_backward(&t, &t).map(|_| ()),
        "neg_forward" => b.neg_forward(&t).map(|_| ()),
        "neg_backward" => b.neg_backward(&t).map(|_| ()),
        "clamp_forward" => b.clamp_forward(&t, -1.0, 1.0).map(|_| ()),
        "clamp_backward" => b.clamp_backward(&t, &t, -1.0, 1.0).map(|_| ()),
        "reduce_max" => b.reduce_max(&t, 0).map(|_| ()),
        "reduce_max_backward" => b.reduce_max_backward(&t, &t, 0).map(|_| ()),
        "reduce_min" => b.reduce_min(&t, 0).map(|_| ()),
        "reduce_min_backward" => b.reduce_min_backward(&t, &t, 0).map(|_| ()),
        "log_softmax_forward" => b.log_softmax_forward(&t).map(|_| ()),
        "log_softmax_backward" => b.log_softmax_backward(&t, &t).map(|_| ()),
        "softplus_forward" => b.softplus_forward(&t).map(|_| ()),
        "softplus_backward" => b.softplus_backward(&t, &t).map(|_| ()),
        "sequence_log_probs_forward" => b.sequence_log_probs_forward(&t, &t, None).map(|_| ()),
        "sequence_log_probs_backward" => {
            b.sequence_log_probs_backward(&t, &t, &t, None).map(|_| ())
        }
        "matmul_forward" => b.matmul_forward(&t, &t).map(|_| ()),
        "matmul_backward" => b.matmul_backward(&t, &t, &t).map(|_| ()),
        "bce_loss_forward" => b.bce_loss_forward(&t, &t).map(|_| ()),
        "bce_loss_backward" => b.bce_loss_backward(&t, &t).map(|_| ()),
        "bce_loss_with_opts_forward" => b
            .bce_loss_with_opts_forward(&t, &t, ojas_core::BceOpts::default())
            .map(|_| ()),
        "bce_loss_with_opts_backward" => b
            .bce_loss_with_opts_backward(&t, &t, None, ojas_core::BceOpts::default())
            .map(|_| ()),
        "bce_with_logits_forward" => b.bce_with_logits_forward(&t, &t).map(|_| ()),
        "bce_with_logits_backward" => b.bce_with_logits_backward(&t, &t).map(|_| ()),
        "bce_with_logits_with_opts_forward" => b
            .bce_with_logits_with_opts_forward(&t, &t, ojas_core::BceOpts::default())
            .map(|_| ()),
        "bce_with_logits_with_opts_backward" => b
            .bce_with_logits_with_opts_backward(&t, &t, None, ojas_core::BceOpts::default())
            .map(|_| ()),
        "log_sigmoid_forward" => b.log_sigmoid_forward(&t).map(|_| ()),
        "log_sigmoid_backward" => b.log_sigmoid_backward(&t, &t).map(|_| ()),
        "kl_div_forward" => b.kl_div_forward(&t, &t).map(|_| ()),
        "kl_div_backward" => b.kl_div_backward(&t, &t).map(|_| ()),
        "nll_loss_forward" => b.nll_loss_forward(&t, &t, None).map(|_| ()),
        "nll_loss_backward" => b.nll_loss_backward(&t, &t, None).map(|_| ()),
        "linear_cross_entropy_mean" => b
            .linear_cross_entropy_mean(
                &t,
                &t,
                &t,
                None,
                CeChunk { rows: 1, cols: 1 },
                CeGrads::BOTH,
            )
            .map(|_| ()),
        "cached_attention_forward" => b.cached_attention_forward(&t, &t, &t, 1, None).map(|_| ()),
        "cached_attention_masked_forward" => b
            .cached_attention_masked_forward(&t, &t, &t, 1, None, None)
            .map(|_| ()),
        "cached_attention_forward_with_bias" => b
            .cached_attention_forward_with_bias(&t, &t, &t, 1, None, None, false)
            .map(|_| ()),
        "kv_cache_write" => b.kv_cache_write(&mut m, &t, 1).map(|_| ()),
        "paged_kv_write" => b
            .paged_kv_write(&mut m, &t, &t, 1, KvPageDType::F32)
            .map(|_| ()),
        "paged_kv_attention_forward" => b
            .paged_kv_attention_forward(&t, &t, &t, &t, &t, 1, KvPageDType::F32, None)
            .map(|_| ()),
        "paged_kv_cache_write" => b.paged_kv_cache_write(&mut m, &t, &t).map(|_| ()),
        "paged_kv_copy_blocks" => b.paged_kv_copy_blocks(&mut m, &t).map(|_| ()),
        "paged_attention_forward" => b
            .paged_attention_forward(&t, &t, &t, &t, &t, &t, None)
            .map(|_| ()),
        "dequant_affine_bf16" => b
            .dequant_affine_bf16(&t, &t, &t, AffineSpec::q8())
            .map(|_| ()),
        "dequant_fp8_bf16" => b
            .dequant_fp8_bf16(&t, &t, ojas_core::Fp8Spec::g64())
            .map(|_| ()),
        "linear_q_forward" => b
            .linear_q_forward(&t, &t, &t, &t, AffineSpec::q8())
            .map(|_| ()),
        "linear_quant_forward" => b
            .linear_quant_forward(&t, &t, Some(&t), None, QuantScheme::Int8PerChannel, 1, 1)
            .map(|_| ()),
        "linear_q_backward_input" => b
            .linear_q_backward_input(&t, &t, &t, &t, AffineSpec::q8(), &t)
            .map(|_| ()),
        "argmax_rows" => b.argmax_rows(&t).map(|_| ()),
        "topk_rows" => b.topk_rows(&t, 1).map(|_| ()),
        "cast_bf16" => b.cast_bf16(&t).map(|_| ()),
        "cast_f16" => b.cast_f16(&t).map(|_| ()),
        "to_bf16" => b.to_bf16(&t).map(|_| ()),
        "to_f16" => b.to_f16(&t).map(|_| ()),
        "to_f32" => b.to_f32(&t).map(|_| ()),
        "cast_fp8_e4m3" => b.cast_fp8_e4m3(&t).map(|_| ()),
        "cast_fp8_e5m2" => b.cast_fp8_e5m2(&t).map(|_| ()),
        "to_fp8_e4m3" => b.to_fp8_e4m3(&t).map(|_| ()),
        "to_fp8_e5m2" => b.to_fp8_e5m2(&t).map(|_| ()),
        "to_fp8_e4m3_scaled" => b.to_fp8_e4m3_scaled("k", &t).map(|_| ()),
        "adam_step_batch" => {
            let mut entries = [ojas_core::AdamBatchEntry {
                param: &mut m,
                grad: &t,
                moment1: &mut m2,
                moment2: &mut m3,
                config: ojas_core::AdamConfig::new(1e-3),
            }];
            b.adam_step_batch(&mut entries, 0, 1.0)
        }
        "rmsprop_step_batch" => {
            let mut entries = [ojas_core::RMSpropBatchEntry {
                param: &mut m,
                grad: &t,
                square_avg: &mut m2,
                momentum_buf: None,
                grad_avg: None,
                config: ojas_core::RMSpropConfig::new(1e-3),
            }];
            b.rmsprop_step_batch(&mut entries, 1.0)
        }
        "adagrad_step" => b
            .adagrad_step(&mut m, &t, &mut m2, 0, ojas_core::AdagradConfig::new(1e-2))
            .map(|_| ()),
        "adagrad_step_batch" => {
            let mut entries = [ojas_core::AdagradBatchEntry {
                param: &mut m,
                grad: &t,
                state_sum: &mut m2,
                config: ojas_core::AdagradConfig::new(1e-2),
            }];
            b.adagrad_step_batch(&mut entries, 0, 1.0)
        }
        "grad_scaler_unscale_check" => {
            let mut gs = [m];
            b.grad_scaler_unscale_check(&mut gs, 1.0).map(|_| ())
        }
        "autocast_region" => b.autocast_region(AutocastMode::Bf16).map(|_| ()),
        _ => return None,
    })
}

/// The `op` names, in trait order.
pub fn op_names() -> Vec<&'static str> {
    macro_rules! ops {
        ({} $($kind:ident fn $name:ident(&self $(, $arg:ident : $ty:ty)*) -> $ret:ty;)*) => {
            vec![$( (stringify!($kind), stringify!($name)) ),*]
        };
    }
    let all: Vec<(&'static str, &'static str)> = with_backend_methods!(ops, {});
    all.into_iter()
        .filter(|(kind, _)| *kind == "op")
        .map(|(_, name)| name)
        .collect()
}
