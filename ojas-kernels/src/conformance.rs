//! Cross-backend capability and parity conformance harness.
//!
//! Verifies that a [`Backend`]'s declared [`OpCapability`] table and
//! [`ojas_core::CapabilityMetadata`] match live dispatch behavior across all
//! [`BACKEND_METHODS`] and checks numerical parity against a reference backend
//! (typically `CpuBackend`).

use ojas_core::{
    AdamWConfig, AffineSpec, AttentionOpts, AutocastMode, Backend, Budget, CeChunk, CeGrads,
    Conv2dParams, ConvTranspose2dParams, DType, GdnInputs, HostFold, HostSink, HostSlice,
    HostSource, MuonNs5Config, OjasError, OpCapability, OptimizerKind, Tensor, BACKEND_METHODS,
    CORE_PORTABLE_TRAINING_OPS,
};

use crate::harness::{max_abs, splitmix_f32};

/// Summary of a capability-table conformance run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConformanceReport {
    pub checked_ops: usize,
    pub supported_ops: usize,
    pub exact_ops: usize,
    pub fast_only_ops: usize,
    pub unsupported_ops: usize,
}

struct NoopFold;
impl HostFold for NoopFold {
    fn fold(&mut self, _index: usize, _window: HostSlice<'_>) -> Result<(), OjasError> {
        Ok(())
    }
}

struct OnesSource;
impl HostSource for OnesSource {
    fn write(&mut self, sink: &mut HostSink<'_>) -> Result<(), OjasError> {
        match sink {
            HostSink::F32(s) => s.extend([1.0f32]),
            HostSink::Bf16(s) | HostSink::F16(s) => s.extend([0u16]),
        }
        Ok(())
    }
}

fn up_f32(b: &dyn Backend, data: &[f32], shape: &[usize]) -> Result<Tensor, OjasError> {
    let host = Tensor::from_f32(data, shape, b.budget())?;
    b.upload(&host)
}

fn up_u32(b: &dyn Backend, data: &[u32], shape: &[usize]) -> Result<Tensor, OjasError> {
    let host = Tensor::from_u32(data, shape, b.budget())?;
    b.upload(&host)
}

/// Dispatch one minimal valid call for `op` on `b`.
fn dispatch_one(b: &dyn Backend, op: &str) -> Result<(), OjasError> {
    // Small well-formed tensors uploaded to `b`.
    let x2x4 = || {
        up_f32(
            b,
            &[0.25, -0.5, 0.75, 0.125, -0.25, 0.5, -0.75, 0.25],
            &[2, 4],
        )
    };
    let w3x4 = || {
        up_f32(
            b,
            &[
                0.2, -0.1, 0.3, 0.4, -0.2, 0.5, 0.1, -0.3, 0.4, 0.2, -0.5, 0.1,
            ],
            &[3, 4],
        )
    };
    let gy2x3 = || up_f32(b, &[0.1, -0.2, 0.3, -0.4, 0.5, -0.1], &[2, 3]);
    let vec4 = || up_f32(b, &[1.0, 0.9, 1.1, 0.8], &[4]);
    let vec3 = || up_f32(b, &[0.1, -0.2, 0.3], &[3]);
    let ids2 = || up_u32(b, &[0, 1], &[2]);
    let q4d = || up_f32(b, &splitmix_f32(1, 2 * 4 * 4, 0.25), &[1, 2, 4, 4]);
    let k4d = || up_f32(b, &splitmix_f32(2, 2 * 4 * 4, 0.25), &[1, 2, 4, 4]);
    let v4d = || up_f32(b, &splitmix_f32(3, 2 * 4 * 4, 0.25), &[1, 2, 4, 4]);
    let cos4 = || up_f32(b, &[1.0, 0.8, 0.6, 0.5, 0.9, 0.7, 0.4, 0.3], &[2, 4]);
    let sin4 = || up_f32(b, &[0.0, 0.6, 0.8, 0.86, 0.43, 0.71, 0.91, 0.95], &[2, 4]);
    let img = || up_f32(b, &splitmix_f32(11, 2 * 4 * 4, 0.3), &[1, 2, 4, 4]);
    let conv_w = || up_f32(b, &splitmix_f32(12, 2 * 2 * 3 * 3, 0.2), &[2, 2, 3, 3]);
    let conv_gy = || up_f32(b, &splitmix_f32(13, 2 * 2 * 2, 0.2), &[1, 2, 2, 2]);
    let vec2 = || up_f32(b, &[1.0, 0.9], &[2]);

    match op {
        "id" => {
            let _ = b.id();
            Ok(())
        }
        "budget" => {
            let _ = b.budget();
            Ok(())
        }
        "numerics" => {
            let _ = b.numerics();
            Ok(())
        }
        "op_capability" => {
            let _ = b.op_capability("linear_forward");
            Ok(())
        }
        "capability_metadata" => {
            let _ = b.capability_metadata();
            Ok(())
        }
        "bf16_operands" => {
            let _ = b.bf16_operands();
            Ok(())
        }
        "optimizer_scratch_bytes" => b
            .optimizer_scratch_bytes(OptimizerKind::AdamW, 2, 2)
            .map(|_| ()),
        "sync" => b.sync(),
        "upload" => x2x4().map(|_| ()),
        "download" => {
            let t = x2x4()?;
            b.download(&t).map(|_| ())
        }
        "lend_host" => {
            let t = x2x4()?;
            b.lend_host(&[&t], Box::new(NoopFold)).map(|_| ())
        }
        "upload_from" => b
            .upload_from(&[1], DType::F32, Box::new(OnesSource))
            .map(|_| ()),
        "to_bf16" => {
            let t = x2x4()?;
            b.to_bf16(&t).map(|_| ())
        }
        "to_f32" => {
            let t = x2x4()?;
            let bf = b.to_bf16(&t)?;
            b.to_f32(&bf).map(|_| ())
        }
        "cast_bf16" => {
            let t = x2x4()?;
            b.cast_bf16(&t).map(|_| ())
        }
        "autocast_region" => b.autocast_region(AutocastMode::Off).map(|_| ()),
        "permute" => {
            let x = x2x4()?;
            b.permute(&x, &[1, 0]).map(|_| ())
        }
        "sigmoid_forward" => {
            let x = x2x4()?;
            b.sigmoid_forward(&x).map(|_| ())
        }
        "sigmoid_backward" => {
            let x = x2x4()?;
            let g = x2x4()?;
            b.sigmoid_backward(&x, &g).map(|_| ())
        }
        "silu_forward" => {
            let x = x2x4()?;
            b.silu_forward(&x).map(|_| ())
        }
        "silu_backward" => {
            let x = x2x4()?;
            let g = x2x4()?;
            b.silu_backward(&x, &g).map(|_| ())
        }
        "mul_forward" => {
            let a = x2x4()?;
            let c = x2x4()?;
            b.mul_forward(&a, &c).map(|_| ())
        }
        "mul_backward" => {
            let a = x2x4()?;
            let c = x2x4()?;
            let g = x2x4()?;
            b.mul_backward(&a, &c, &g).map(|_| ())
        }
        "residual_add_forward" => {
            let a = x2x4()?;
            let c = x2x4()?;
            b.residual_add_forward(&a, &c).map(|_| ())
        }
        "residual_add_backward" => {
            let a = x2x4()?;
            let c = x2x4()?;
            let g = x2x4()?;
            b.residual_add_backward(&a, &c, &g).map(|_| ())
        }
        "gelu_erf_forward" => {
            let x = x2x4()?;
            b.gelu_erf_forward(&x).map(|_| ())
        }
        "gelu_erf_backward" => {
            let x = x2x4()?;
            let g = x2x4()?;
            b.gelu_erf_backward(&x, &g).map(|_| ())
        }
        "gelu_tanh_forward" => {
            let x = x2x4()?;
            b.gelu_tanh_forward(&x).map(|_| ())
        }
        "gelu_tanh_backward" => {
            let x = x2x4()?;
            let g = x2x4()?;
            b.gelu_tanh_backward(&x, &g).map(|_| ())
        }
        "relu_forward" => {
            let x = x2x4()?;
            b.relu_forward(&x).map(|_| ())
        }
        "relu_backward" => {
            let x = x2x4()?;
            let g = x2x4()?;
            b.relu_backward(&x, &g).map(|_| ())
        }
        "tanh_forward" => {
            let x = x2x4()?;
            b.tanh_forward(&x).map(|_| ())
        }
        "tanh_backward" => {
            let x = x2x4()?;
            let g = x2x4()?;
            b.tanh_backward(&x, &g).map(|_| ())
        }
        "reduce_sum" => {
            let x = x2x4()?;
            b.reduce_sum(&x, 1).map(|_| ())
        }
        "reduce_sum_backward" => {
            let g = vec2()?;
            b.reduce_sum_backward(&g, &[2, 4], 1).map(|_| ())
        }
        "reduce_mean" => {
            let x = x2x4()?;
            b.reduce_mean(&x, 1).map(|_| ())
        }
        "reduce_mean_backward" => {
            let g = vec2()?;
            b.reduce_mean_backward(&g, &[2, 4], 1).map(|_| ())
        }
        "concat" => {
            let a = x2x4()?;
            let c = x2x4()?;
            b.concat(&[&a, &c], 1).map(|_| ())
        }
        "slice" => {
            let x = x2x4()?;
            b.slice(&x, 1, 1, 2).map(|_| ())
        }
        "slice_backward" => {
            let g = up_f32(b, &[0.1, 0.2, 0.3, 0.4], &[2, 2])?;
            b.slice_backward(&g, &[2, 4], 1, 1).map(|_| ())
        }
        "fill" => b.fill(&[2, 4], DType::F32, 0.5).map(|_| ()),
        "broadcast_add_forward" => {
            let a = x2x4()?;
            let c = vec4()?;
            b.broadcast_add_forward(&a, &c).map(|_| ())
        }
        "broadcast_add_backward" => {
            let a = x2x4()?;
            let c = vec4()?;
            let g = x2x4()?;
            b.broadcast_add_backward(&a, &c, &g).map(|_| ())
        }
        "broadcast_mul_forward" => {
            let a = x2x4()?;
            let c = vec4()?;
            b.broadcast_mul_forward(&a, &c).map(|_| ())
        }
        "broadcast_mul_backward" => {
            let a = x2x4()?;
            let c = vec4()?;
            let g = x2x4()?;
            b.broadcast_mul_backward(&a, &c, &g).map(|_| ())
        }
        "scale_forward" => {
            let x = x2x4()?;
            b.scale_forward(&x, 2.0).map(|_| ())
        }
        "softmax_forward" => {
            let x = x2x4()?;
            b.softmax_forward(&x).map(|_| ())
        }
        "softmax_backward" => {
            let y = up_f32(b, &[0.25; 8], &[2, 4])?;
            let g = x2x4()?;
            b.softmax_backward(&y, &g).map(|_| ())
        }
        "seq_mean_forward" => {
            let x = up_f32(b, &[0.5; 16], &[2, 2, 4])?;
            let kl = up_u32(b, &[2, 1], &[2])?;
            b.seq_mean_forward(&x, &kl).map(|_| ())
        }
        "seq_mean_backward" => {
            let x = up_f32(b, &[0.5; 16], &[2, 2, 4])?;
            let kl = up_u32(b, &[2, 1], &[2])?;
            let g = x2x4()?;
            b.seq_mean_backward(&x, &kl, &g).map(|_| ())
        }
        "l2_normalize_forward" => {
            let x = x2x4()?;
            b.l2_normalize_forward(&x, 1e-6).map(|_| ())
        }
        "l2_normalize_backward" => {
            let x = x2x4()?;
            let g = x2x4()?;
            b.l2_normalize_backward(&x, &g, 1e-6).map(|_| ())
        }
        "clip_grad_norm" => {
            let mut gs = vec![x2x4()?];
            b.clip_grad_norm(&mut gs, 1.0).map(|_| ())
        }
        "accumulate_grad" => {
            let mut acc = x2x4()?;
            let g = x2x4()?;
            b.accumulate_grad(&mut acc, &g)
        }
        "scale_grad" => {
            let mut g = x2x4()?;
            b.scale_grad(&mut g, 0.5)
        }
        "argmax_rows" => {
            let x = x2x4()?;
            b.argmax_rows(&x).map(|_| ())
        }
        "topk_rows" => {
            let x = x2x4()?;
            b.topk_rows(&x, 2).map(|_| ())
        }
        "embedding_forward" => {
            let table = w3x4()?;
            let ids = ids2()?;
            b.embedding_forward(&table, &ids).map(|_| ())
        }
        "embedding_backward" => {
            let table = w3x4()?;
            let ids = ids2()?;
            let g = x2x4()?;
            b.embedding_backward(&table, &ids, &g).map(|_| ())
        }
        "linear_forward" => {
            let x = x2x4()?;
            let w = w3x4()?;
            b.linear_forward(&x, &w).map(|_| ())
        }
        "linear_backward" => {
            let x = x2x4()?;
            let w = w3x4()?;
            let g = gy2x3()?;
            b.linear_backward(&x, &w, &g).map(|_| ())
        }
        "linear_backward_input" => {
            let x = x2x4()?;
            let w = w3x4()?;
            let g = gy2x3()?;
            b.linear_backward_input(&x, &w, &g).map(|_| ())
        }
        "linear_backward_weight" => {
            let x = x2x4()?;
            let w = w3x4()?;
            let g = gy2x3()?;
            b.linear_backward_weight(&x, &w, &g).map(|_| ())
        }
        "linear_bias_forward" => {
            let x = x2x4()?;
            let w = w3x4()?;
            let bias = vec3()?;
            b.linear_bias_forward(&x, &w, &bias).map(|_| ())
        }
        "linear_bias_backward" => {
            let x = x2x4()?;
            let w = w3x4()?;
            let bias = vec3()?;
            let g = gy2x3()?;
            b.linear_bias_backward(&x, &w, &bias, &g).map(|_| ())
        }
        "rms_norm_forward" => {
            let x = x2x4()?;
            let w = vec4()?;
            b.rms_norm_forward(&x, &w, 1e-6).map(|_| ())
        }
        "rms_norm_backward" => {
            let x = x2x4()?;
            let w = vec4()?;
            let g = x2x4()?;
            b.rms_norm_backward(&x, &w, &g, 1e-6).map(|_| ())
        }
        "rope_half_split_forward" => {
            let q = q4d()?;
            let c = cos4()?;
            let s = sin4()?;
            b.rope_half_split_forward(&q, &c, &s).map(|_| ())
        }
        "rope_half_split_backward" => {
            let g = q4d()?;
            let c = cos4()?;
            let s = sin4()?;
            b.rope_half_split_backward(&g, &c, &s).map(|_| ())
        }
        "rope_partial_forward" => {
            let q = q4d()?;
            let c = up_f32(b, &[1.0, 0.8, 0.6, 0.5], &[2, 2])?;
            let s = up_f32(b, &[0.0, 0.6, 0.8, 0.86], &[2, 2])?;
            b.rope_partial_forward(&q, &c, &s).map(|_| ())
        }
        "rope_partial_backward" => {
            let g = q4d()?;
            let c = up_f32(b, &[1.0, 0.8, 0.6, 0.5], &[2, 2])?;
            let s = up_f32(b, &[0.0, 0.6, 0.8, 0.86], &[2, 2])?;
            b.rope_partial_backward(&g, &c, &s).map(|_| ())
        }
        "rope_interleaved_forward" => {
            let q = q4d()?;
            let c = up_f32(b, &[1.0, 0.8, 0.6, 0.5], &[2, 2])?;
            let s = up_f32(b, &[0.0, 0.6, 0.8, 0.86], &[2, 2])?;
            b.rope_interleaved_forward(&q, &c, &s).map(|_| ())
        }
        "rope_interleaved_backward" => {
            let g = q4d()?;
            let c = up_f32(b, &[1.0, 0.8, 0.6, 0.5], &[2, 2])?;
            let s = up_f32(b, &[0.0, 0.6, 0.8, 0.86], &[2, 2])?;
            b.rope_interleaved_backward(&g, &c, &s).map(|_| ())
        }
        "rms_qk_norm_forward" => {
            let q = q4d()?;
            let k = k4d()?;
            let qw = vec4()?;
            let kw = vec4()?;
            b.rms_qk_norm_forward(&q, &k, &qw, &kw, 1e-6).map(|_| ())
        }
        "rms_qk_norm_backward" => {
            let q = q4d()?;
            let k = k4d()?;
            let qw = vec4()?;
            let kw = vec4()?;
            let gq = q4d()?;
            let gk = k4d()?;
            b.rms_qk_norm_backward(&q, &k, &qw, &kw, &gq, &gk, 1e-6)
                .map(|_| ())
        }
        "rms_qkv_norm_forward" => {
            let q = q4d()?;
            let k = k4d()?;
            let v = v4d()?;
            let qw = vec4()?;
            let kw = vec4()?;
            b.rms_qkv_norm_forward(&q, &k, &v, Some(&qw), Some(&kw), 1e-6)
                .map(|_| ())
        }
        "causal_sdpa_forward" => {
            let q = q4d()?;
            let k = k4d()?;
            let v = v4d()?;
            b.causal_sdpa_forward(&q, &k, &v, None).map(|_| ())
        }
        "causal_sdpa_backward" => {
            let q = q4d()?;
            let k = k4d()?;
            let v = v4d()?;
            let (out, lse) = b.causal_sdpa_forward(&q, &k, &v, None)?;
            let g = q4d()?;
            b.causal_sdpa_backward(&q, &k, &v, &out, &lse, &g, None)
                .map(|_| ())
        }
        "causal_sdpa_backward_recompute" => {
            let q = q4d()?;
            let k = k4d()?;
            let v = v4d()?;
            let g = q4d()?;
            b.causal_sdpa_backward_recompute(&q, &k, &v, &g, None)
                .map(|_| ())
        }
        "attention_forward" => {
            let q = q4d()?;
            let k = k4d()?;
            let v = v4d()?;
            b.attention_forward(&q, &k, &v, AttentionOpts::default())
                .map(|_| ())
        }
        "attention_forward_saving" => {
            let q = q4d()?;
            let k = k4d()?;
            let v = v4d()?;
            b.attention_forward_saving(&q, &k, &v, AttentionOpts::default())
                .map(|_| ())
        }
        "attention_backward" => {
            let q = q4d()?;
            let k = k4d()?;
            let v = v4d()?;
            let out = q4d()?;
            let lse = up_f32(b, &[0.5; 8], &[1, 2, 4])?;
            let g = q4d()?;
            b.attention_backward(&q, &k, &v, &out, &lse, &g, AttentionOpts::default(), false)
                .map(|_| ())
        }
        "per_head_sigmoid_gate_forward" => {
            let x = x2x4()?;
            let w = up_f32(b, &[0.1; 8], &[2, 4])?;
            let bias = vec2()?;
            let a = up_f32(b, &[0.2; 8], &[2, 2, 2])?;
            b.per_head_sigmoid_gate_forward(&x, &w, &bias, &a)
                .map(|_| ())
        }
        "per_head_sigmoid_gate_forward_saving" => {
            let x = x2x4()?;
            let w = up_f32(b, &[0.1; 8], &[2, 4])?;
            let bias = vec2()?;
            let a = up_f32(b, &[0.2; 8], &[2, 2, 2])?;
            b.per_head_sigmoid_gate_forward_saving(&x, &w, &bias, &a)
                .map(|_| ())
        }
        "per_head_sigmoid_gate_backward" => {
            let x = x2x4()?;
            let w = up_f32(b, &[0.1; 8], &[2, 4])?;
            let bias = vec2()?;
            let a = up_f32(b, &[0.2; 8], &[2, 2, 2])?;
            let g = up_f32(b, &[0.3; 8], &[2, 2, 2])?;
            b.per_head_sigmoid_gate_backward(&x, &w, &bias, &a, &g)
                .map(|_| ())
        }
        "per_head_sigmoid_gate_backward_saved" => {
            let x = x2x4()?;
            let w = up_f32(b, &[0.1; 8], &[2, 4])?;
            let bias = vec2()?;
            let a = up_f32(b, &[0.2; 8], &[2, 2, 2])?;
            let g = up_f32(b, &[0.3; 8], &[2, 2, 2])?;
            let scales = up_f32(b, &[0.5; 4], &[2, 2])?;
            b.per_head_sigmoid_gate_backward_saved(&x, &w, &bias, &a, &g, &scales)
                .map(|_| ())
        }
        "value_residual_blend_forward" => {
            let v = x2x4()?;
            let v0 = x2x4()?;
            let lam = up_f32(b, &[0.25], &[1])?;
            b.value_residual_blend_forward(&v, &v0, &lam).map(|_| ())
        }
        "value_residual_blend_backward" => {
            let v = x2x4()?;
            let v0 = x2x4()?;
            let lam = up_f32(b, &[0.25], &[1])?;
            let g = x2x4()?;
            b.value_residual_blend_backward(&v, &v0, &lam, &g)
                .map(|_| ())
        }
        "chunked_gdn_forward" => {
            let q = up_f32(b, &splitmix_f32(21, 2 * 2 * 4, 0.2), &[1, 2, 2, 4])?;
            let k = up_f32(b, &splitmix_f32(22, 2 * 2 * 4, 0.2), &[1, 2, 2, 4])?;
            let v = up_f32(b, &splitmix_f32(23, 2 * 2 * 4, 0.2), &[1, 2, 2, 4])?;
            let g = up_f32(b, &[-0.1; 4], &[1, 2, 2])?;
            let beta = up_f32(b, &[0.2; 4], &[1, 2, 2])?;
            b.chunked_gdn_forward(GdnInputs {
                q: &q,
                k: &k,
                v: &v,
                g: &g,
                beta: &beta,
                initial_state: None,
            })
            .map(|_| ())
        }
        "chunked_gdn_backward" => {
            let q = up_f32(b, &splitmix_f32(21, 2 * 2 * 4, 0.2), &[1, 2, 2, 4])?;
            let k = up_f32(b, &splitmix_f32(22, 2 * 2 * 4, 0.2), &[1, 2, 2, 4])?;
            let v = up_f32(b, &splitmix_f32(23, 2 * 2 * 4, 0.2), &[1, 2, 2, 4])?;
            let g = up_f32(b, &[-0.1; 4], &[1, 2, 2])?;
            let beta = up_f32(b, &[0.2; 4], &[1, 2, 2])?;
            let inp = GdnInputs {
                q: &q,
                k: &k,
                v: &v,
                g: &g,
                beta: &beta,
                initial_state: None,
            };
            let fwd = b.chunked_gdn_forward(inp)?;
            let gy = up_f32(b, &splitmix_f32(24, 2 * 2 * 4, 0.2), &[1, 2, 2, 4])?;
            b.chunked_gdn_backward(inp, &fwd.checkpoints, &gy, None)
                .map(|_| ())
        }
        "causal_conv1d_silu_forward" => {
            let x = up_f32(b, &splitmix_f32(31, 4 * 4, 0.2), &[1, 4, 4])?;
            let w = up_f32(b, &splitmix_f32(32, 4 * 3, 0.2), &[4, 3])?;
            b.causal_conv1d_silu_forward(&x, &w).map(|_| ())
        }
        "causal_conv1d_silu_backward" => {
            let x = up_f32(b, &splitmix_f32(31, 4 * 4, 0.2), &[1, 4, 4])?;
            let w = up_f32(b, &splitmix_f32(32, 4 * 3, 0.2), &[4, 3])?;
            let g = up_f32(b, &splitmix_f32(33, 4 * 4, 0.2), &[1, 4, 4])?;
            b.causal_conv1d_silu_backward(&x, &w, &g).map(|_| ())
        }
        "gated_rms_norm_forward" => {
            let x = x2x4()?;
            let gate = x2x4()?;
            let w = vec4()?;
            b.gated_rms_norm_forward(&x, &gate, &w, 1e-6).map(|_| ())
        }
        "gated_rms_norm_backward" => {
            let x = x2x4()?;
            let gate = x2x4()?;
            let w = vec4()?;
            let g = x2x4()?;
            b.gated_rms_norm_backward(&x, &gate, &w, &g, 1e-6)
                .map(|_| ())
        }
        "gdn_log_decay_forward" => {
            let a = up_f32(b, &[0.1, 0.2, 0.3, 0.4], &[2, 2])?;
            let a_log = vec2()?;
            let dt = vec2()?;
            b.gdn_log_decay_forward(&a, &a_log, &dt).map(|_| ())
        }
        "gdn_log_decay_backward" => {
            let a = up_f32(b, &[0.1, 0.2, 0.3, 0.4], &[2, 2])?;
            let a_log = vec2()?;
            let dt = vec2()?;
            let g = up_f32(b, &[0.1, -0.1, 0.2, -0.2], &[2, 2])?;
            b.gdn_log_decay_backward(&a, &a_log, &dt, &g).map(|_| ())
        }
        "conv2d_forward" => {
            let x = img()?;
            let w = conv_w()?;
            b.conv2d_forward(&x, &w, None, Conv2dParams::new())
                .map(|_| ())
        }
        "conv2d_backward" => {
            let x = img()?;
            let w = conv_w()?;
            let g = conv_gy()?;
            b.conv2d_backward(&x, &w, None, &g, Conv2dParams::new())
                .map(|_| ())
        }
        "conv_transpose2d_forward" => {
            let x = conv_gy()?;
            let w = conv_w()?;
            b.conv_transpose2d_forward(&x, &w, None, ConvTranspose2dParams::new())
                .map(|_| ())
        }
        "conv_transpose2d_backward" => {
            let x = conv_gy()?;
            let w = conv_w()?;
            let g = img()?;
            b.conv_transpose2d_backward(&x, &w, None, &g, ConvTranspose2dParams::new())
                .map(|_| ())
        }
        "max_pool2d_forward" => {
            let x = img()?;
            b.max_pool2d_forward(&x, [2, 2], [2, 2]).map(|_| ())
        }
        "max_pool2d_backward" => {
            let x = img()?;
            let g = conv_gy()?;
            b.max_pool2d_backward(&x, &g, [2, 2], [2, 2]).map(|_| ())
        }
        "avg_pool2d_forward" => {
            let x = img()?;
            b.avg_pool2d_forward(&x, [2, 2], [2, 2]).map(|_| ())
        }
        "avg_pool2d_backward" => {
            let x = img()?;
            let g = conv_gy()?;
            b.avg_pool2d_backward(&x, &g, [2, 2], [2, 2]).map(|_| ())
        }
        "batch_norm_forward" => {
            let x = img()?;
            let w = vec2()?;
            let bias = vec2()?;
            let rm = vec2()?;
            let rv = up_f32(b, &[1.0, 1.0], &[2])?;
            b.batch_norm_forward(&x, &w, &bias, &rm, &rv, true, 0.1, 1e-5)
                .map(|_| ())
        }
        "batch_norm_backward" => {
            let x = img()?;
            let w = vec2()?;
            let sm = vec2()?;
            let si = up_f32(b, &[1.0, 1.0], &[2])?;
            let g = img()?;
            b.batch_norm_backward(&x, &w, &sm, &si, &g, true)
                .map(|_| ())
        }
        "interpolate_bilinear_forward" => {
            let x = img()?;
            b.interpolate_bilinear_forward(&x, [2, 2], false)
                .map(|_| ())
        }
        "interpolate_bilinear_backward" => {
            let x = img()?;
            let g = conv_gy()?;
            b.interpolate_bilinear_backward(&x, &g, false).map(|_| ())
        }
        "layer_norm_forward" => {
            let x = x2x4()?;
            let w = vec4()?;
            let bias = vec4()?;
            b.layer_norm_forward(&x, &w, &bias, 1e-5).map(|_| ())
        }
        "layer_norm_backward" => {
            let x = x2x4()?;
            let w = vec4()?;
            let bias = vec4()?;
            let g = x2x4()?;
            b.layer_norm_backward(&x, &w, &bias, &g, 1e-5).map(|_| ())
        }
        "channel_layer_norm_forward" => {
            let x = img()?;
            let w = vec2()?;
            let bias = vec2()?;
            b.channel_layer_norm_forward(&x, &w, &bias, 1e-5)
                .map(|_| ())
        }
        "channel_layer_norm_backward" => {
            let x = img()?;
            let w = vec2()?;
            let bias = vec2()?;
            let g = img()?;
            b.channel_layer_norm_backward(&x, &w, &bias, &g, 1e-5)
                .map(|_| ())
        }
        "group_norm_forward" => {
            let x = img()?;
            let w = vec2()?;
            let bias = vec2()?;
            b.group_norm_forward(&x, &w, &bias, 1, 1e-5).map(|_| ())
        }
        "group_norm_backward" => {
            let x = img()?;
            let w = vec2()?;
            let bias = vec2()?;
            let g = img()?;
            b.group_norm_backward(&x, &w, &bias, &g, 1, 1e-5)
                .map(|_| ())
        }
        "cross_entropy_mean_forward" => {
            let logits = gy2x3()?;
            let targets = ids2()?;
            b.cross_entropy_mean_forward(&logits, &targets, None)
                .map(|_| ())
        }
        "cross_entropy_mean_backward" => {
            let logits = gy2x3()?;
            let targets = ids2()?;
            b.cross_entropy_mean_backward(&logits, &targets, None)
                .map(|_| ())
        }
        "linear_cross_entropy_mean" => {
            let x = x2x4()?;
            let w = w3x4()?;
            let targets = ids2()?;
            b.linear_cross_entropy_mean(
                &x,
                &w,
                &targets,
                None,
                CeChunk { rows: 2, cols: 3 },
                CeGrads::BOTH,
            )
            .map(|_| ())
        }
        "adamw_step" => {
            let mut p = x2x4()?;
            let g = x2x4()?;
            let mut m1 = up_f32(b, &[0.0; 8], &[2, 4])?;
            let mut m2 = up_f32(b, &[0.0; 8], &[2, 4])?;
            b.adamw_step(
                &mut p,
                &g,
                &mut m1,
                &mut m2,
                0,
                AdamWConfig::nanolab(1e-3, 0.01),
            )
        }
        "muon_ns5_step" => {
            let mut p = x2x4()?;
            let g = x2x4()?;
            let mut mom = up_f32(b, &[0.0; 8], &[2, 4])?;
            b.muon_ns5_step(&mut p, &g, &mut mom, MuonNs5Config::nanolab_default())
        }
        "cached_attention_forward" => {
            let q = up_f32(b, &[0.1; 16], &[1, 1, 4, 4])?;
            let kc = q4d()?;
            let vc = v4d()?;
            b.cached_attention_forward(&q, &kc, &vc, 2, None)
                .map(|_| ())
        }
        "kv_cache_write" => {
            let mut cache = q4d()?;
            let src = up_f32(b, &[0.1; 16], &[1, 1, 4, 4])?;
            b.kv_cache_write(&mut cache, &src, 0)
        }
        "dequant_affine_bf16" => {
            let packed = up_u32(b, &[0u32; 16], &[1, 16])?;
            let scales_host = Tensor::from_bf16_bits(&[0x3f80], &[1, 1], b.budget())?;
            let biases_host = Tensor::from_bf16_bits(&[0x0000], &[1, 1], b.budget())?;
            let scales = b.upload(&scales_host)?;
            let biases = b.upload(&biases_host)?;
            b.dequant_affine_bf16(&packed, &scales, &biases, AffineSpec::q8())
                .map(|_| ())
        }
        other => Err(OjasError::Backend {
            id: b.id(),
            detail: format!("conformance harness has no dispatcher for {other}"),
        }),
    }
}

/// Verify that `backend.op_capability(op)` matches live dispatch for every op
/// in [`BACKEND_METHODS`], and that `capability_metadata()` is consistent.
pub fn verify_capability_table_against_dispatch(
    backend: &dyn Backend,
) -> Result<ConformanceReport, OjasError> {
    let meta = backend.capability_metadata();
    if meta.backend != backend.id() {
        return Err(OjasError::Backend {
            id: backend.id(),
            detail: format!(
                "capability_metadata().backend ({:?}) != id() ({:?})",
                meta.backend,
                backend.id()
            ),
        });
    }
    if meta.numerics != backend.numerics() {
        return Err(OjasError::Backend {
            id: backend.id(),
            detail: format!(
                "capability_metadata().numerics ({:?}) != numerics() ({:?})",
                meta.numerics,
                backend.numerics()
            ),
        });
    }
    if meta.requires_f64_for_exact {
        return Err(OjasError::Backend {
            id: backend.id(),
            detail: "portable Numerics::Exact contract must not require f64".to_string(),
        });
    }

    let mut report = ConformanceReport {
        checked_ops: 0,
        supported_ops: 0,
        exact_ops: 0,
        fast_only_ops: 0,
        unsupported_ops: 0,
    };

    for &op in BACKEND_METHODS {
        let cap = backend.op_capability(op);
        report.checked_ops += 1;
        match cap {
            OpCapability::Unsupported => report.unsupported_ops += 1,
            OpCapability::FastOnly => {
                report.supported_ops += 1;
                report.fast_only_ops += 1;
            }
            OpCapability::ExactF32 => {
                report.supported_ops += 1;
                report.exact_ops += 1;
            }
        }

        let res = dispatch_one(backend, op);
        if cap.supports_numerics(backend.numerics()) {
            res.map_err(|e| OjasError::Backend {
                id: backend.id(),
                detail: format!(
                    "op {op} declared {cap:?} under {:?} but failed live dispatch: {e}",
                    backend.numerics()
                ),
            })?;
            backend.sync()?;
        } else {
            match res {
                Err(OjasError::Unsupported { .. }) => {}
                Ok(()) => {
                    return Err(OjasError::Backend {
                        id: backend.id(),
                        detail: format!(
                            "op {op} declared {cap:?} under {:?} but silently succeeded instead of returning Unsupported",
                            backend.numerics()
                        ),
                    });
                }
                Err(other) => {
                    return Err(OjasError::Backend {
                        id: backend.id(),
                        detail: format!(
                            "op {op} declared {cap:?} under {:?} but returned {other:?} instead of Unsupported",
                            backend.numerics()
                        ),
                    });
                }
            }
        }
    }
    Ok(report)
}

/// Verify that `backend` supports every op in [`CORE_PORTABLE_TRAINING_OPS`].
pub fn verify_core_portable_training_profile(backend: &dyn Backend) -> Result<(), OjasError> {
    let missing: Vec<&str> = CORE_PORTABLE_TRAINING_OPS
        .iter()
        .copied()
        .filter(|&op| !backend.op_capability(op).is_supported())
        .collect();
    if !missing.is_empty() {
        return Err(OjasError::Backend {
            id: backend.id(),
            detail: format!(
                "{:?} is missing core portable training ops: {missing:?}",
                backend.id()
            ),
        });
    }
    Ok(())
}

fn check_vec_parity(
    id: ojas_core::BackendId,
    op: &str,
    got: &[f32],
    want: &[f32],
    tol: f64,
    flushes_subnormals: bool,
) -> Result<(), OjasError> {
    let err = max_abs(got, want)?;
    let ok = match err.partial_cmp(&tol) {
        Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal) => true,
        _ => {
            flushes_subnormals
                && got.iter().zip(want).all(|(&g, &w)| {
                    (f64::from(g) - f64::from(w)).abs() <= tol || (g == 0.0 && w.is_subnormal())
                })
        }
    };
    if !ok {
        return Err(OjasError::Backend {
            id,
            detail: format!("{op} parity error {err} exceeds tolerance {tol}"),
        });
    }
    Ok(())
}

/// Run core portable training op parity checks comparing `target` against `reference`.
pub fn verify_core_training_parity(
    reference: &dyn Backend,
    target: &dyn Backend,
    tol: f64,
) -> Result<(), OjasError> {
    let ftz = target.capability_metadata().flushes_subnormals_to_zero;
    let id = target.id();

    // 1. linear_forward
    let x_vals = splitmix_f32(101, 4 * 8, 0.5);
    let w_vals = splitmix_f32(102, 6 * 8, 0.5);
    let run_linear = |b: &dyn Backend| -> Result<Vec<f32>, OjasError> {
        let x = up_f32(b, &x_vals, &[4, 8])?;
        let w = up_f32(b, &w_vals, &[6, 8])?;
        let y = b.linear_forward(&x, &w)?;
        b.download(&y)?.to_f32_vec()
    };
    check_vec_parity(
        id,
        "linear_forward",
        &run_linear(target)?,
        &run_linear(reference)?,
        tol,
        ftz,
    )?;

    // 2. scale_forward
    let run_scale = |b: &dyn Backend| -> Result<Vec<f32>, OjasError> {
        let x = up_f32(b, &x_vals, &[4, 8])?;
        let y = b.scale_forward(&x, -1.75)?;
        b.download(&y)?.to_f32_vec()
    };
    check_vec_parity(
        id,
        "scale_forward",
        &run_scale(target)?,
        &run_scale(reference)?,
        tol,
        ftz,
    )?;

    // 3. fill
    let run_fill = |b: &dyn Backend| -> Result<Vec<f32>, OjasError> {
        let y = b.fill(&[3, 5], DType::F32, -2.25)?;
        b.download(&y)?.to_f32_vec()
    };
    check_vec_parity(
        id,
        "fill",
        &run_fill(target)?,
        &run_fill(reference)?,
        0.0,
        ftz,
    )?;

    // 4. slice & slice_backward
    let run_slice = |b: &dyn Backend| -> Result<(Vec<f32>, Vec<f32>), OjasError> {
        let x = up_f32(b, &x_vals, &[4, 8])?;
        let s = b.slice(&x, 1, 2, 4)?;
        let sb = b.slice_backward(&s, &[4, 8], 1, 2)?;
        Ok((
            b.download(&s)?.to_f32_vec()?,
            b.download(&sb)?.to_f32_vec()?,
        ))
    };
    let (ts, tsb) = run_slice(target)?;
    let (rs, rsb) = run_slice(reference)?;
    check_vec_parity(id, "slice", &ts, &rs, 0.0, ftz)?;
    check_vec_parity(id, "slice_backward", &tsb, &rsb, 0.0, ftz)?;

    // 5. concat
    let run_concat = |b: &dyn Backend| -> Result<Vec<f32>, OjasError> {
        let a = up_f32(b, &x_vals[..16], &[4, 4])?;
        let c = up_f32(b, &x_vals[16..], &[4, 4])?;
        let y = b.concat(&[&a, &c], 1)?;
        b.download(&y)?.to_f32_vec()
    };
    check_vec_parity(
        id,
        "concat",
        &run_concat(target)?,
        &run_concat(reference)?,
        0.0,
        ftz,
    )?;

    // 6. rms_qk_norm_forward & rope_half_split_forward
    let q_vals = splitmix_f32(103, 2 * 4 * 8, 0.4);
    let k_vals = splitmix_f32(104, 2 * 4 * 8, 0.4);
    let qw_vals = splitmix_f32(105, 8, 0.5);
    let kw_vals = splitmix_f32(106, 8, 0.5);
    let cos_vals = splitmix_f32(107, 2 * 8, 0.5);
    let sin_vals = splitmix_f32(108, 2 * 8, 0.5);
    type VecTriple = (Vec<f32>, Vec<f32>, Vec<f32>);
    let run_qk_rope = |b: &dyn Backend| -> Result<VecTriple, OjasError> {
        let q = up_f32(b, &q_vals, &[1, 2, 4, 8])?;
        let k = up_f32(b, &k_vals, &[1, 2, 4, 8])?;
        let qw = up_f32(b, &qw_vals, &[8])?;
        let kw = up_f32(b, &kw_vals, &[8])?;
        let cos = up_f32(b, &cos_vals, &[2, 8])?;
        let sin = up_f32(b, &sin_vals, &[2, 8])?;
        let (qn, kn) = b.rms_qk_norm_forward(&q, &k, &qw, &kw, 1e-6)?;
        let qr = b.rope_half_split_forward(&qn, &cos, &sin)?;
        Ok((
            b.download(&qn)?.to_f32_vec()?,
            b.download(&kn)?.to_f32_vec()?,
            b.download(&qr)?.to_f32_vec()?,
        ))
    };
    let (tqn, tkn, tqr) = run_qk_rope(target)?;
    let (rqn, rkn, rqr) = run_qk_rope(reference)?;
    check_vec_parity(id, "rms_qk_norm_forward.q", &tqn, &rqn, tol, ftz)?;
    check_vec_parity(id, "rms_qk_norm_forward.k", &tkn, &rkn, tol, ftz)?;
    check_vec_parity(id, "rope_half_split_forward", &tqr, &rqr, tol, ftz)?;

    // 7. cross_entropy_mean_forward & backward
    let logits_vals = splitmix_f32(109, 4 * 7, 1.0);
    let targets_vals = [1u32, 3, 0, 6];
    let run_ce = |b: &dyn Backend| -> Result<(Vec<f32>, Vec<f32>), OjasError> {
        let l = up_f32(b, &logits_vals, &[4, 7])?;
        let t = up_u32(b, &targets_vals, &[4])?;
        let loss = b.cross_entropy_mean_forward(&l, &t, None)?;
        let grad = b.cross_entropy_mean_backward(&l, &t, None)?;
        Ok((
            b.download(&loss)?.to_f32_vec()?,
            b.download(&grad)?.to_f32_vec()?,
        ))
    };
    let (tl, tg) = run_ce(target)?;
    let (rl, rg) = run_ce(reference)?;
    check_vec_parity(id, "cross_entropy_mean_forward", &tl, &rl, tol, ftz)?;
    check_vec_parity(id, "cross_entropy_mean_backward", &tg, &rg, tol, ftz)?;

    // 8. clip_grad_norm
    let run_clip = |b: &dyn Backend| -> Result<(f32, Vec<f32>), OjasError> {
        let mut gs = vec![up_f32(b, &x_vals, &[4, 8])?];
        let norm = b.clip_grad_norm(&mut gs, 0.5)?;
        Ok((norm, b.download(&gs[0])?.to_f32_vec()?))
    };
    let (tn, tcg) = run_clip(target)?;
    let (rn, rcg) = run_clip(reference)?;
    check_vec_parity(id, "clip_grad_norm.norm", &[tn], &[rn], tol, ftz)?;
    check_vec_parity(id, "clip_grad_norm.grad", &tcg, &rcg, tol, ftz)?;

    // 9. muon_ns5_step
    let p_vals = splitmix_f32(110, 4 * 4, 0.3);
    let g_vals = splitmix_f32(111, 4 * 4, 0.2);
    let run_muon = |b: &dyn Backend| -> Result<Vec<f32>, OjasError> {
        let mut p = up_f32(b, &p_vals, &[4, 4])?;
        let g = up_f32(b, &g_vals, &[4, 4])?;
        let mut mom = up_f32(b, &[0.0; 16], &[4, 4])?;
        b.muon_ns5_step(&mut p, &g, &mut mom, MuonNs5Config::nanolab_default())?;
        b.download(&p)?.to_f32_vec()
    };
    check_vec_parity(
        id,
        "muon_ns5_step",
        &run_muon(target)?,
        &run_muon(reference)?,
        tol.max(1e-3),
        ftz,
    )?;

    // Keep Budget referenced cleanly.
    let _ = Budget::new(1024);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn core_portable_training_ops_are_all_in_backend_methods() {
        for &op in CORE_PORTABLE_TRAINING_OPS {
            assert!(
                BACKEND_METHODS.contains(&op),
                "CORE_PORTABLE_TRAINING_OPS contains unknown op {op}"
            );
        }
    }
}
