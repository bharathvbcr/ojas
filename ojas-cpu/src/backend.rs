use std::sync::Arc;

use ojas_core::backend_contract::clip_scale;
use ojas_core::shapes::{
    broadcast_add_backward_dims, broadcast_add_forward_dims, broadcast_mul_backward_dims,
    broadcast_mul_forward_dims, channel_layer_norm_backward_dims, channel_layer_norm_forward_dims,
    concat_dims, fill_dims, gelu_erf_backward_dims, gelu_tanh_backward_dims,
    group_norm_forward_dims, l2_normalize_backward_dims, l2_normalize_forward_dims,
    layer_norm_backward_dims, layer_norm_forward_dims, linear_backward_weight_dims,
    linear_bias_backward_dims, linear_bias_forward_dims, reduce_mean_backward_dims,
    reduce_mean_dims, reduce_sum_backward_dims, reduce_sum_dims, relu_backward_dims,
    scale_forward_dims, seq_mean_backward_dims, seq_mean_forward_dims, slice_backward_dims,
    slice_dims, softmax_backward_dims, softmax_forward_dims, tanh_backward_dims, LinearDims,
};
use ojas_core::shapes::{
    causal_conv1d_silu_backward_dims, causal_conv1d_silu_forward_dims,
    causal_conv1d_silu_packed_backward_dims, causal_conv1d_silu_packed_forward_dims,
    gated_rms_norm_backward_dims, gated_rms_norm_forward_dims, gdn_log_decay_backward_dims,
    gdn_log_decay_forward_dims, rope_partial_backward_dims, rope_partial_forward_dims,
    sigmoid_backward_dims,
};
use ojas_core::{broadcast_shapes, AffineGrad};
use ojas_core::{
    AdamWConfig, BackendCapabilities, BackendCore, BackendFloat, BackendId, BackendInt,
    BackendModule, BackendOptim, Budget, DType, GatedRmsGrad, GdnDecayGrad, GdnForward, GdnGrad,
    GdnInputs, MuonNs5Config, Numerics, OjasError, OptimizerKind, PerHeadGateGrad, Tensor,
    ValueResidualGrad, BACKEND_OP_METHODS,
};
// Every op below runs its `ojas_core::shapes` validator before it checks
// values, copies an input or charges the budget (docs/shape-contract.md).
use ojas_core::shapes::{
    attention_backward_dims, attention_forward_dims, attention_forward_saving_dims,
    causal_sdpa_backward_dims, causal_sdpa_forward_dims, chunked_gdn_backward_dims,
    chunked_gdn_forward_dims, linear_backward_dims, linear_forward_dims, mul_backward_dims,
    mul_forward_dims, per_head_sigmoid_gate_backward_dims, per_head_sigmoid_gate_forward_dims,
    residual_add_backward_dims, residual_add_forward_dims, rms_norm_backward_dims,
    rms_norm_forward_dims, rms_qk_norm_backward_dims, rms_qk_norm_forward_dims,
    rms_qkv_norm_forward_dims, rope_half_split_backward_dims, rope_half_split_forward_dims,
    silu_backward_dims, value_residual_blend_backward_dims, value_residual_blend_forward_dims,
    AttentionDims, RmsDims,
};
use ojas_core::shapes::{batch_norm_backward_dims, batch_norm_forward_dims};
use ojas_core::spatial::{avg_pool2d_backward_dims, avg_pool2d_forward_dims};
use ojas_core::spatial::{
    conv2d_backward_dims, conv2d_forward_dims, conv_transpose2d_backward_dims,
    conv_transpose2d_forward_dims, interpolate_bilinear_forward_dims, max_pool2d_backward_dims,
    max_pool2d_forward_dims, rope_interleaved_backward_dims, rope_interleaved_forward_dims,
};
use ojas_core::BatchNormOut;
use ojas_core::{AttentionGrad, AttentionOpts};
use ojas_core::{Conv2dParams, ConvGrad, ConvTranspose2dParams};

// The cpu-sam lane's ops: GroupNorm and bilinear backward.
use crate::encoder_ops::group_norm_backward;
use crate::spatial::interpolate_bilinear_backward;
use ojas_core::shapes::group_norm_backward_dims;
use ojas_core::spatial::interpolate_bilinear_backward_dims;

use crate::attn::general::{self, Extras, Geom};
use crate::attn::{causal_sdpa_backward, causal_sdpa_forward, Dims as SdpaKernelDims};
use crate::cnn_ops;
use crate::encoder_ops::{
    add_row_bias, broadcast_grad, broadcast_zip, channel_layer_norm_backward,
    channel_layer_norm_forward, gelu_erf_backward, gelu_erf_forward, group_norm_forward,
    layer_norm_backward, layer_norm_forward, relu_backward, relu_forward, scale_forward,
    softmax_backward, softmax_forward, Operand,
};
use crate::gdn::{self, GradsOut, Operands as GdnOperands};
use crate::gemm::whole_call;
use crate::gemma_ops;
use crate::hybrid::{
    conv1d_silu_backward, conv1d_silu_forward, conv1d_silu_packed_backward,
    conv1d_silu_packed_forward, gated_rms_backward, gated_rms_forward, gdn_log_decay_backward,
    gdn_log_decay_forward, rope_partial, sigmoid_backward, sigmoid_forward, Turn,
};
use crate::layout::{concat, fill, permute, slice, slice_backward};
use crate::linalg::{
    linear_backward, linear_backward_input, linear_backward_weight, linear_forward,
};
use crate::norm::{rms_backward, rms_forward, rope_backward, rope_forward};
use crate::optim::{
    adamw_batch_in_place, adamw_in_place, check_grads_finite_host, check_muon, grad_norm, muon_ns5,
    muon_scratch, scale_in_place, AdamCoeffs,
};
use crate::pointwise::{
    add_backward, add_forward, ce_input, cross_entropy_grad, embedding_backward, embedding_forward,
    embedding_forward_bf16, gate_backward, gate_forward, mul_backward, mul_forward, silu_backward,
    silu_forward, swiglu_backward, swiglu_forward, value_residual_backward, value_residual_forward,
};
use crate::pool::{Exec, Pool};
use crate::spatial::{
    conv2d_backward, conv2d_forward, conv_transpose2d_backward, conv_transpose2d_forward,
    interpolate_bilinear_forward, max_pool2d_backward, max_pool2d_forward, operands_with_bias,
    rope_interleaved,
};
use crate::validate::{
    alloc_f32, bool_values, check_f32s, f32_checked, f32_layouts, f32_operands, f32_values,
    fill_out, fill_outs, headroom, matmul_operands, nonfinite_first, payload_bytes, product,
    scan_matmul_operand, scanned_f32, trusted_finite_f32, u32_values, Wide,
};
use crate::vision_ops;
use ojas_core::shapes::{
    adamw_step_batch_dims, adamw_step_dims, check_grads_finite_dims, clip_grad_norm_dims,
    cross_entropy_mean_backward_dims, cross_entropy_mean_forward_dims, embedding_backward_dims,
    embedding_forward_dims, muon_ns5_step_dims, MuonDims,
};
use ojas_core::Scratch;

/// CPU backend. [`CpuBackend::new`] uses one thread.
/// [`CpuBackend::with_threads`] gives the backend a persistent worker pool
/// that its clones share; large ops split independent outputs across it and
/// never split a reduction.
///
/// [`Numerics::Fast`] is the default: `mul_add`, larger GEMM blocks, blocked
/// attention at every length, and on macOS a GEMM of at least
/// [`crate::FAST_WHOLE_CALL_MACS`] multiply-adds (2¹³) is one Accelerate call that ignores the pool and threads on
/// its own, as PyTorch's CPU `linear` does. Those Accelerate bits are whatever
/// Apple's unspecified order gives on this machine and OS build. Every other
/// Fast op keeps bits that do not depend on the thread count.
///
/// `.with_numerics(Numerics::Exact)` selects the reference contract: every
/// reduction ascends from index 0 with separate multiply and add, and the bits
/// do not depend on the thread count, the tiling or the machine. Golden tests,
/// gradient checks and bit-identity checks select it explicitly.
#[derive(Clone, Debug)]
pub struct CpuBackend {
    budget: Budget,
    pool: Arc<Pool>,
    numerics: Numerics,
}

impl CpuBackend {
    /// Capability descriptor for a `CpuBackend` configured with `numerics`.
    ///
    /// All [`BACKEND_OP_METHODS`] are supported. Under [`Numerics::Exact`],
    /// every op honors `Exact`; under [`Numerics::Fast`], `exact_ops` is empty.
    pub const fn capabilities_for(numerics: Numerics) -> BackendCapabilities {
        BackendCapabilities {
            supported_ops: BACKEND_OP_METHODS,
            exact_ops: match numerics {
                Numerics::Exact => BACKEND_OP_METHODS,
                Numerics::Fast => &[],
            },
            supported_dtypes: &[DType::F32, DType::Bf16, DType::F16, DType::U32],
            subnormals: ojas_core::SubnormalMode::Preserve,
        }
    }

    /// Creates a new instance.
    pub fn new(budget: Budget) -> Self {
        Self {
            budget,
            pool: Arc::new(Pool::serial()),
            numerics: Numerics::Fast,
        }
    }

    /// `threads == 0` and `threads > 1024` are refused. Workers are spawned
    /// on the first op large enough to use them; small ops stay on the caller.
    pub fn with_threads(budget: Budget, threads: usize) -> Result<Self, OjasError> {
        Ok(Self {
            budget,
            pool: Arc::new(Pool::new(threads)?),
            numerics: Numerics::Fast,
        })
    }

    /// Same budget and pool, different arithmetic contract.
    pub fn with_numerics(mut self, numerics: Numerics) -> Self {
        self.numerics = numerics;
        self
    }

    /// Executes or returns budget.
    pub fn budget(&self) -> &Budget {
        &self.budget
    }

    /// Executes or returns threads.
    pub fn threads(&self) -> usize {
        self.pool.threads()
    }

    /// Spawn the pool's workers now rather than on the first op large
    /// enough to split. A long run calls this before its first step, so a
    /// failure to spawn (a thread or memory limit) refuses the setup instead
    /// of a step part-way through; the failure is kept, and every later op
    /// that would split returns it too. A serial backend has nothing to
    /// spawn. Idempotent.
    pub fn start_workers(&self) -> Result<(), OjasError> {
        self.pool.start()
    }

    /// Called between whole output rows or attention heads.
    ///
    /// On macOS a Fast product that runs as one Accelerate call (see the
    /// type docs) calls the hook once before that call; the call itself is
    /// not interrupted. `linear_backward` makes two such calls and checks
    /// before each.
    ///
    /// The default hook returns `Ok(())`. Replacing it does not change tile
    /// or reduction order. Clones of this backend share the hook.
    pub fn set_cancel<F>(&self, hook: F)
    where
        F: Fn() -> Result<(), OjasError> + Send + Sync + 'static,
    {
        self.pool.set_cancel(std::sync::Arc::new(hook));
    }

    fn exec(&self) -> Exec<'_> {
        Exec {
            pool: &self.pool,
            numerics: self.numerics,
        }
    }

    /// Bytes `muon_ns5_step` reserves for a `[rows, cols]` matrix: the most
    /// heap scratch its phases hold at once (optim.rs `muon_scratch`). The
    /// step and [`ojas_core::BackendCore::optimizer_scratch_bytes`] both read this.
    fn muon_headroom(&self, op: &'static str, rows: usize, cols: usize) -> Result<u64, OjasError> {
        payload_bytes(op, muon_scratch(op, self.exec(), rows, cols)?)
    }

    /// Causal SDPA forward after its validator: the output and the
    /// `[B, H, T]` row log-sum-exp.
    fn sdpa_forward(
        &self,
        op: &'static str,
        dims: SdpaKernelDims,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let exec = self.exec();
        let wide = matmul_operands(op, exec, &self.budget, [q, k, v])?;
        let qkv = wide.each_ref().map(Wide::values);
        let lse_shape = &q.shape()[..q.shape().len().saturating_sub(1)];
        let [out, lse] = fill_outs(op, &self.budget, exec, [q.shape(), lse_shape], |outs| {
            causal_sdpa_forward(op, &self.budget, exec, qkv, dims, outs)
        })?;
        Ok((out, lse))
    }

    /// Causal SDPA backward after its validator, from the forward's output
    /// and log-sum-exp: `[q, k, v, output, lse, grad_output]`.
    fn sdpa_backward(
        &self,
        op: &'static str,
        dims: SdpaKernelDims,
        operands: [&Tensor; 6],
    ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
        let exec = self.exec();
        let wide = matmul_operands(op, exec, &self.budget, operands)?;
        let ins = wide.each_ref().map(Wide::values);
        let [q, k, v, ..] = operands;
        let shapes = [q.shape(), k.shape(), v.shape()];
        let [grad_q, grad_k, grad_v] = fill_outs(op, &self.budget, exec, shapes, |grads| {
            causal_sdpa_backward(op, &self.budget, exec, ins, dims, grads)
        })?;
        Ok((grad_q, grad_k, grad_v))
    }

    /// General attention forward after its validator: the output and the
    /// `[B, H, Tq]` row log-sum-exp.
    fn attention_fwd(
        &self,
        op: &'static str,
        dims: AttentionDims,
        [q, k, v]: [&Tensor; 3],
        opts: &AttentionOpts<'_>,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let exec = self.exec();
        let geom = Geom::new(op, dims, opts.scale)?;
        let wide = matmul_operands(op, exec, &self.budget, [q, k, v])?;
        let qkv = wide.each_ref().map(Wide::values);
        let bias = opts
            .bias
            .map(|b| {
                crate::validate::bias_operand(op, exec, &self.budget, b, opts.allow_neg_inf_bias)
            })
            .transpose()?;
        let extras = Extras {
            bias: bias.as_ref().map(Wide::values),
            mask: opts.mask.map(|t| bool_values(op, t)).transpose()?,
            key_lens: opts.key_lens.map(|t| u32_values(op, t)).transpose()?,
            cu_seqlens: opts.cu_seqlens,
        };
        let lse_shape = &q.shape()[..q.shape().len().saturating_sub(1)];
        let [out, lse] = fill_outs(op, &self.budget, exec, [q.shape(), lse_shape], |outs| {
            general::attention_forward(op, &self.budget, exec, qkv, extras, geom, outs)
        })?;
        Ok((out, lse))
    }

    /// RMSNorm forward after its validator: the op itself, and each half of
    /// `rms_qk_norm_forward` once both halves are validated.
    fn rms_norm_fwd(
        &self,
        dims: RmsDims,
        input: &Tensor,
        weight: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "rms_norm_forward";
        let exec = self.exec();
        if input.dtype() == DType::Bf16 {
            return crate::bf16_ops::rms_norm_forward_bf16(
                OP,
                &self.budget,
                exec,
                dims,
                input,
                weight,
                eps,
            );
        }
        let [x, w] = f32_operands(OP, exec, [input, weight])?;
        rms_forward(OP, &self.budget, exec, x, w, dims, eps, input.shape())
    }

    /// RMSNorm backward after its validator (see [`Self::rms_norm_fwd`]).
    fn rms_norm_bwd(
        &self,
        dims: RmsDims,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "rms_norm_backward";
        let exec = self.exec();
        if input.dtype() == DType::Bf16 {
            return crate::bf16_ops::rms_norm_backward_bf16(
                OP,
                &self.budget,
                exec,
                dims,
                input,
                weight,
                grad_output,
                eps,
            );
        }
        let ins = f32_operands(OP, exec, [input, weight, grad_output])?;
        let shapes = [input.shape(), weight.shape()];
        let [grad_x, grad_w] = fill_outs(OP, &self.budget, self.exec(), shapes, |grads| {
            rms_backward(OP, &self.budget, exec, ins, dims, eps, grads)
        })?;
        Ok((grad_x, grad_w))
    }

    /// The body of [`ojas_core::BackendModule::linear_backward`] after its validator, and of
    /// [`ojas_core::BackendModule::linear_bias_backward`]: the input and weight gradients,
    /// and, for a `bias`, `sum(grad_output)` over the rows, from the same
    /// widened operands. Refusals name `op`.
    fn linear_bwd(
        &self,
        op: &'static str,
        dims: &LinearDims,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor, Option<Tensor>), OjasError> {
        let exec = self.exec();
        let wide = matmul_operands(op, exec, &self.budget, [input, weight, grad_output])?;
        let ins = wide.each_ref().map(Wide::values);
        if let Some(bias) = bias {
            // Read for its shape only, but scanned as every operand is.
            f32_operands(op, exec, [bias])?;
        }
        // One forward row, Fast whole call: `rank1_weight_grad` checks every
        // weight-gradient element as it stores `fma(g, x, +0.0)`. That buffer
        // is not scanned again. `grad_x` is still the Accelerate product and
        // is scanned.
        let (grad_x, grad_w) = if dims.rows == 1
            && whole_call(
                self.numerics,
                dims.out_features,
                dims.rows,
                dims.in_features,
            ) {
            let gx_len = product(op, &[dims.rows, dims.in_features])?;
            let gw_len = product(op, &[dims.out_features, dims.in_features])?;
            let mut grad_x = Scratch::<f32>::try_alloc(gx_len, &self.budget)?;
            let mut grad_w = Scratch::<f32>::try_alloc(gw_len, &self.budget)?;
            let checked = linear_backward(
                op,
                &self.budget,
                exec,
                ins,
                dims,
                [grad_x.as_mut_slice(), grad_w.as_mut_slice()],
            )?;
            let grad_x = scanned_f32(op, exec, grad_x, input.shape())?;
            let grad_w = if checked {
                trusted_finite_f32(op, grad_w, weight.shape())?
            } else {
                scanned_f32(op, exec, grad_w, weight.shape())?
            };
            (grad_x, grad_w)
        } else {
            let shapes = [input.shape(), weight.shape()];
            let [grad_x, grad_w] = fill_outs(op, &self.budget, exec, shapes, |grads| {
                let _ = linear_backward(op, &self.budget, exec, ins, dims, grads)?;
                Ok(())
            })?;
            (grad_x, grad_w)
        };
        let grad_b = if bias.is_some() {
            // `[rows, out]` summed over the rows is the unbroadcast of a
            // `[out]` bias added to every row.
            let rows = [dims.rows, dims.out_features];
            let stretch = broadcast_shapes(op, &rows, &[dims.out_features])?;
            let grad_b = broadcast_grad(
                op,
                &self.budget,
                exec,
                &stretch,
                Operand::B,
                ins[2],
                None,
                &[dims.out_features],
            )?;
            Some(grad_b)
        } else {
            None
        };
        Ok((grad_x, grad_w, grad_b))
    }

    #[allow(clippy::too_many_arguments)]
    fn gate_forward_parts(
        &self,
        exec: Exec<'_>,
        input: &[f32],
        weight: &[f32],
        bias: &[f32],
        attn: &[f32],
        attn_tensor: &Tensor,
        dims: ojas_core::shapes::GateDims,
        out_shape: &[usize],
        keep_scales: bool,
    ) -> Result<(Tensor, Option<Tensor>), OjasError> {
        gate_forward(
            "per_head_sigmoid_gate_forward",
            &self.budget,
            exec,
            input,
            weight,
            bias,
            attn,
            Some(attn_tensor),
            dims,
            out_shape,
            keep_scales,
        )
    }

    /// Gate backward. On macOS Fast, `grad_y` (`v`) is refused here when it
    /// is not finite and the sigmoid (`g`) is clamped into `[0, 1]`, so
    /// `grad_attn = v * g` is not scanned. `grad_bias` and the two GEMM
    /// gradients are scanned either way. Exact scans every gradient.
    fn finish_gate_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
        grad_output: &Tensor,
        scales: Option<&[f32]>,
    ) -> Result<PerHeadGateGrad, OjasError> {
        const OP: &str = "per_head_sigmoid_gate_backward";
        let dims = per_head_sigmoid_gate_backward_dims(input, weight, bias, attn_out, grad_output)?;
        let exec = self.exec();
        // `grad_output` is `v` in `grad_attn = v * g`. A non-finite value is
        // refused here, before any gradient is charged.
        let ins = f32_operands(OP, exec, [input, weight, bias, attn_out, grad_output])?;
        #[cfg(target_os = "macos")]
        if exec.numerics == Numerics::Fast {
            return self.publish_gate_grads(exec, ins, scales, dims, input, weight, bias, attn_out);
        }
        let shapes = [
            input.shape(),
            weight.shape(),
            bias.shape(),
            attn_out.shape(),
        ];
        let [gx, gw, gb, ga] = fill_outs(OP, &self.budget, self.exec(), shapes, |grads| {
            let proven = gate_backward(OP, &self.budget, exec, ins, dims, scales, grads)?;
            debug_assert!(!proven, "{OP}: exact path skipped the attn scan");
            let _ = proven;
            Ok(())
        })?;
        Ok(PerHeadGateGrad {
            input: gx,
            weight: gw,
            bias: gb,
            attn_out: ga,
        })
    }

    /// Charge the four gradients, run the backward, scan the GEMM outputs
    /// and `grad_bias`, and record `grad_attn` finite without a second pass
    /// when its scales were clamped into `[0, 1]`. A refusal drops every
    /// scratch.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    fn publish_gate_grads(
        &self,
        exec: Exec<'_>,
        ins: [&[f32]; 5],
        scales: Option<&[f32]>,
        dims: ojas_core::shapes::GateDims,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
    ) -> Result<PerHeadGateGrad, OjasError> {
        const OP: &str = "per_head_sigmoid_gate_backward";
        let mut gx = Scratch::<f32>::try_alloc(product(OP, input.shape())?, &self.budget)?;
        let mut gw = Scratch::<f32>::try_alloc(product(OP, weight.shape())?, &self.budget)?;
        let mut gb = Scratch::<f32>::try_alloc(product(OP, bias.shape())?, &self.budget)?;
        let mut ga = Scratch::<f32>::try_alloc(product(OP, attn_out.shape())?, &self.budget)?;
        let proven = gate_backward(
            OP,
            &self.budget,
            exec,
            ins,
            dims,
            scales,
            [
                gx.as_mut_slice(),
                gw.as_mut_slice(),
                gb.as_mut_slice(),
                ga.as_mut_slice(),
            ],
        )?;
        let input_g = scanned_f32(OP, exec, gx, input.shape())?;
        let weight_g = scanned_f32(OP, exec, gw, weight.shape())?;
        let bias_g = scanned_f32(OP, exec, gb, bias.shape())?;
        debug_assert!(
            proven,
            "{OP}: skipped the attn scan without a clamped scale"
        );
        let attn_g = if proven {
            trusted_finite_f32(OP, ga, attn_out.shape())?
        } else {
            scanned_f32(OP, exec, ga, attn_out.shape())?
        };
        Ok(PerHeadGateGrad {
            input: input_g,
            weight: weight_g,
            bias: bias_g,
            attn_out: attn_g,
        })
    }
}

/// The gated delta rule's operands checked and scanned in argument order
/// (`q, k, v, g, beta, initial_state`), read in place.
fn gdn_operands<'t>(
    op: &'static str,
    exec: Exec<'_>,
    inputs: GdnInputs<'t>,
) -> Result<GdnOperands<'t>, OjasError> {
    let mut ts = vec![inputs.q, inputs.k, inputs.v, inputs.g, inputs.beta];
    ts.extend(inputs.initial_state);
    let vals = check_f32s(op, exec, &ts)?;
    Ok(GdnOperands {
        q: vals[0],
        k: vals[1],
        v: vals[2],
        g: vals[3],
        beta: vals[4],
        s0: vals.get(5).copied(),
        cu_seqlens: inputs.cu_seqlens,
    })
}

impl BackendCore for CpuBackend {
    fn id(&self) -> BackendId {
        BackendId::Cpu
    }

    fn budget(&self) -> &Budget {
        &self.budget
    }

    fn numerics(&self) -> Numerics {
        self.numerics
    }

    fn capabilities(&self) -> BackendCapabilities {
        Self::capabilities_for(self.numerics)
    }

    fn execute_ir(
        &self,
        op: &'static str,
        graph: &ojas_core::IrGraph,
        inputs: &[&Tensor],
    ) -> Result<Vec<Tensor>, OjasError> {
        crate::ir_exec::execute_ir_cpu(op, &self.budget, graph, inputs)
    }

    /// A `Bf16` operand is widened into charged `f32` scratch for the
    /// duration of the op (`crate::validate::matmul_operands`); the kernels
    /// and their bits are the `F32` ones. The tied table is read in place:
    /// the gather widens each picked row, and the fused head one vocabulary
    /// block at a time.
    fn bf16_operands(&self) -> bool {
        true
    }

    /// Host tensors are this backend's memory: a call whose tensors are all
    /// on the host lends each window in place, with no copy and no
    /// readback ([`ojas_core::lend_host_in_place`]). A call with any device
    /// or mapped tensor downloads every tensor instead, so the fold sees one
    /// route. Every op reports its own faults here, so there is nothing
    /// deferred to wait for.
    fn lend_host(
        &self,
        tensors: &[&Tensor],
        fold: Box<dyn ojas_core::HostFold>,
    ) -> Result<ojas_core::Lent, OjasError> {
        ojas_core::lend_host_in_place(self, tensors, fold)
    }

    /// Host tensors are this backend's memory: the source writes the new
    /// tensor's own storage, charged to this backend's budget and never
    /// zero-filled first ([`ojas_core::upload_from_in_place`],
    /// [`ojas_core::SourceRoute::Direct`]).
    fn upload_from(
        &self,
        shape: &[usize],
        dtype: ojas_core::DType,
        source: Box<dyn ojas_core::HostSource>,
    ) -> Result<ojas_core::Sourced, OjasError> {
        ojas_core::upload_from_in_place(self, shape, dtype, source)
    }

    /// AdamW updates in place and charges nothing beyond its operands; Muon
    /// charges `CpuBackend::muon_headroom`, the figure its step reserves.
    fn optimizer_scratch_bytes(
        &self,
        kind: OptimizerKind,
        rows: usize,
        cols: usize,
    ) -> Result<Option<u64>, OjasError> {
        match kind {
            OptimizerKind::AdamW
            | OptimizerKind::Adam
            | OptimizerKind::RMSprop
            | OptimizerKind::Adagrad => Ok(Some(0)),
            OptimizerKind::MuonNs5 => self
                .muon_headroom("optimizer_scratch_bytes", rows, cols)
                .map(Some),
        }
    }

    fn cast_fp8_e4m3(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "cast_fp8_e4m3";
        if tensor.dtype() != ojas_core::DType::F32 {
            return Err(OjasError::Dtype {
                op: OP,
                expected: ojas_core::DType::F32,
                got: tensor.dtype(),
            });
        }
        let src = tensor.f32_slice()?;
        let mut out = Tensor::zeros(tensor.shape(), ojas_core::DType::F32, self.budget())?;
        for (dst, &s) in out.f32_slice_mut()?.iter_mut().zip(src) {
            *dst = ojas_core::round_f32_to_fp8_e4m3(s);
        }
        Ok(out)
    }

    fn cast_fp8_e5m2(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "cast_fp8_e5m2";
        if tensor.dtype() != ojas_core::DType::F32 {
            return Err(OjasError::Dtype {
                op: OP,
                expected: ojas_core::DType::F32,
                got: tensor.dtype(),
            });
        }
        let src = tensor.f32_slice()?;
        let mut out = Tensor::zeros(tensor.shape(), ojas_core::DType::F32, self.budget())?;
        for (dst, &s) in out.f32_slice_mut()?.iter_mut().zip(src) {
            *dst = ojas_core::round_f32_to_fp8_e5m2(s);
        }
        Ok(out)
    }

    fn to_fp8_e4m3(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "to_fp8_e4m3";
        match tensor.dtype() {
            ojas_core::DType::Fp8E4M3 => return Ok(tensor.clone()),
            ojas_core::DType::F32 => {}
            got => {
                return Err(OjasError::Dtype {
                    op: OP,
                    expected: ojas_core::DType::F32,
                    got,
                })
            }
        }
        let src = tensor.f32_slice()?;
        let mut out = Tensor::zeros(tensor.shape(), ojas_core::DType::Fp8E4M3, self.budget())?;
        for (dst, &s) in out.fp8_slice_mut()?.iter_mut().zip(src) {
            *dst = ojas_core::f32_to_fp8_e4m3(s);
        }
        Ok(out)
    }

    fn to_fp8_e5m2(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "to_fp8_e5m2";
        match tensor.dtype() {
            ojas_core::DType::Fp8E5M2 => return Ok(tensor.clone()),
            ojas_core::DType::F32 => {}
            got => {
                return Err(OjasError::Dtype {
                    op: OP,
                    expected: ojas_core::DType::F32,
                    got,
                })
            }
        }
        let src = tensor.f32_slice()?;
        let mut out = Tensor::zeros(tensor.shape(), ojas_core::DType::Fp8E5M2, self.budget())?;
        for (dst, &s) in out.fp8_slice_mut()?.iter_mut().zip(src) {
            *dst = ojas_core::f32_to_fp8_e5m2(s);
        }
        Ok(out)
    }

    /// No device scaling state on the host: unit scale, `key` ignored. Autocast
    /// never routes here (`native_fp8_compute()` is `false`).
    fn to_fp8_e4m3_scaled(&self, _key: &str, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.to_fp8_e4m3(tensor)
    }
}

impl BackendFloat for CpuBackend {
    fn permute(&self, input: &Tensor, dims: &[usize]) -> Result<Tensor, OjasError> {
        if matches!(input.dtype(), DType::Bf16 | DType::F16) {
            let out_shape = ojas_core::shapes::permute_dims(input, dims)?;
            return crate::bf16_ops::permute_bf16(
                "permute",
                &self.budget,
                self.exec(),
                input,
                dims,
                &out_shape,
            );
        }
        permute("permute", &self.budget, self.exec(), input, dims)
    }

    fn sigmoid_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "sigmoid_forward";
        let dims = ojas_core::shapes::strided_unary_dims(OP, input)?;
        let exec = self.exec();
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let [x] = f32_operands(OP, exec, [input])?;
            sigmoid_forward(OP, &self.budget, exec, x, input.shape())
        } else {
            crate::math_ops::strided_unary_map(OP, &self.budget, exec, &dims, input, |x| {
                let xd = f64::from(x);
                if xd >= 0.0 {
                    (1.0 / (1.0 + f64::from(ojas_core::exp_exact(-x)))) as f32
                } else {
                    let e = f64::from(ojas_core::exp_exact(x));
                    (e / (1.0 + e)) as f32
                }
            })
        }
    }

    fn sigmoid_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "sigmoid_backward";
        sigmoid_backward_dims(input, grad_output)?;
        let exec = self.exec();
        let [x, gy] = f32_operands(OP, exec, [input, grad_output])?;
        sigmoid_backward(OP, &self.budget, exec, x, gy, input.shape())
    }

    fn silu_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "silu_forward";
        ojas_core::shapes::silu_forward_dims(input)?;
        let exec = self.exec();
        if input.dtype() == DType::Bf16 {
            return crate::bf16_ops::silu_forward_bf16(OP, &self.budget, exec, input);
        }
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let [x] = f32_operands(OP, exec, [input])?;
            silu_forward(OP, &self.budget, exec, x, input.shape())
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(OP, input)?;
            crate::math_ops::strided_unary_map(OP, &self.budget, exec, &dims, input, |x| {
                let xd = f64::from(x);
                let s = if xd >= 0.0 {
                    1.0 / (1.0 + f64::from(ojas_core::exp_exact(-x)))
                } else {
                    let e = f64::from(ojas_core::exp_exact(x));
                    e / (1.0 + e)
                };
                (xd * s) as f32
            })
        }
    }

    fn silu_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "silu_backward";
        silu_backward_dims(input, grad_output)?;
        let exec = self.exec();
        if matches!(input.dtype(), DType::Bf16 | DType::F16) {
            return crate::bf16_ops::silu_backward_bf16(OP, &self.budget, exec, input, grad_output);
        }
        let [x, gy] = f32_operands(OP, exec, [input, grad_output])?;
        silu_backward(OP, &self.budget, exec, x, gy, input.shape())
    }

    fn mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "mul_forward";
        let dims = mul_forward_dims(a, b)?;
        if a.dtype() == DType::Bf16 {
            return crate::bf16_ops::mul_forward_bf16(OP, &self.budget, self.exec(), a, b);
        }
        if a.dtype() == DType::F32
            && b.dtype() == DType::F32
            && dims.is_contiguous_same_shape(a, b)?
        {
            let [av, bv] = f32_operands(OP, self.exec(), [a, b])?;
            mul_forward(OP, &self.budget, self.exec(), av, bv, a.shape())
        } else {
            crate::math_ops::strided_binary_map(
                OP,
                &self.budget,
                self.exec(),
                &dims,
                a,
                b,
                |x, y| x * y,
            )
        }
    }

    fn mul_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "mul_backward";
        let dims = mul_backward_dims(a, b, grad_output)?;
        if a.dtype() == DType::Bf16 {
            return crate::bf16_ops::mul_backward_bf16(
                OP,
                &self.budget,
                self.exec(),
                a,
                b,
                grad_output,
            );
        }
        if a.dtype() == DType::F32
            && b.dtype() == DType::F32
            && grad_output.dtype() == DType::F32
            && dims.is_contiguous_same_shape(a, b)?
            && grad_output.is_contiguous()?
        {
            let [av, bv, gy] = f32_operands(OP, self.exec(), [a, b, grad_output])?;
            mul_backward(
                OP,
                &self.budget,
                self.exec(),
                av,
                bv,
                gy,
                a.shape(),
                b.shape(),
            )
        } else {
            crate::math_ops::strided_binary_backward(
                OP,
                &self.budget,
                &dims,
                a,
                b,
                grad_output,
                |av, bv, gy| (gy * bv, gy * av),
            )
        }
    }

    fn residual_add_forward(&self, x: &Tensor, y: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "residual_add_forward";
        let dims = residual_add_forward_dims(x, y)?;
        if x.dtype() == DType::Bf16 {
            return crate::bf16_ops::add_forward_bf16(OP, &self.budget, self.exec(), x, y);
        }
        if x.dtype() == DType::F32
            && y.dtype() == DType::F32
            && dims.is_contiguous_same_shape(x, y)?
        {
            let [xv, yv] = f32_operands(OP, self.exec(), [x, y])?;
            add_forward(OP, &self.budget, self.exec(), xv, yv, x.shape())
        } else {
            crate::math_ops::strided_binary_map(
                OP,
                &self.budget,
                self.exec(),
                &dims,
                x,
                y,
                |a, b| a + b,
            )
        }
    }

    fn residual_add_backward(
        &self,
        x: &Tensor,
        y: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "residual_add_backward";
        let dims = residual_add_backward_dims(x, y, grad_output)?;
        if x.dtype() == DType::Bf16 {
            return crate::bf16_ops::add_backward_bf16(
                OP,
                &self.budget,
                self.exec(),
                x,
                y,
                grad_output,
            );
        }
        if x.dtype() == DType::F32
            && y.dtype() == DType::F32
            && grad_output.dtype() == DType::F32
            && dims.is_contiguous_same_shape(x, y)?
            && grad_output.is_contiguous()?
        {
            // Checked in place and copied byte for byte into two charged
            // tensors (pointwise.rs `add_backward`); nothing is decoded.
            add_backward(OP, &self.budget, x, y, grad_output)
        } else {
            crate::math_ops::strided_binary_backward(
                OP,
                &self.budget,
                &dims,
                x,
                y,
                grad_output,
                |_, _, gy| (gy, gy),
            )
        }
    }

    fn gelu_erf_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "gelu_erf_forward";
        ojas_core::shapes::gelu_erf_forward_dims(input)?;
        if input.dtype() == DType::Bf16 {
            return crate::bf16_ops::gelu_erf_forward_bf16(OP, &self.budget, self.exec(), input);
        }
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let [x] = f32_operands(OP, self.exec(), [input])?;
            gelu_erf_forward(OP, &self.budget, self.exec(), x, input.shape())
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(OP, input)?;
            crate::math_ops::strided_unary_map(
                OP,
                &self.budget,
                self.exec(),
                &dims,
                input,
                ojas_core::gelu_erf_exact,
            )
        }
    }

    fn gelu_erf_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "gelu_erf_backward";
        gelu_erf_backward_dims(input, grad_output)?;
        if matches!(input.dtype(), DType::Bf16 | DType::F16) {
            return crate::bf16_ops::gelu_erf_backward_bf16(
                OP,
                &self.budget,
                self.exec(),
                input,
                grad_output,
            );
        }
        let [x, gy] = f32_operands(OP, self.exec(), [input, grad_output])?;
        gelu_erf_backward(OP, &self.budget, self.exec(), x, gy, input.shape())
    }

    fn relu_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "relu_forward";
        ojas_core::shapes::relu_forward_dims(input)?;
        if input.dtype() == DType::Bf16 {
            return crate::bf16_ops::relu_forward_bf16(OP, &self.budget, self.exec(), input);
        }
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let [x] = f32_operands(OP, self.exec(), [input])?;
            relu_forward(OP, &self.budget, self.exec(), x, input.shape())
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(OP, input)?;
            crate::math_ops::strided_unary_map(OP, &self.budget, self.exec(), &dims, input, |x| {
                if x > 0.0 {
                    x
                } else {
                    0.0
                }
            })
        }
    }

    fn relu_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "relu_backward";
        relu_backward_dims(input, grad_output)?;
        if matches!(input.dtype(), DType::Bf16 | DType::F16) {
            return crate::bf16_ops::relu_backward_bf16(
                OP,
                &self.budget,
                self.exec(),
                input,
                grad_output,
            );
        }
        let [x, gy] = f32_operands(OP, self.exec(), [input, grad_output])?;
        relu_backward(OP, &self.budget, self.exec(), x, gy, input.shape())
    }

    fn tanh_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "tanh_forward";
        let dims = ojas_core::shapes::strided_unary_dims(OP, input)?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let [x] = f32_operands(OP, self.exec(), [input])?;
            vision_ops::tanh_forward(OP, &self.budget, self.exec(), x, input.shape())
        } else {
            crate::math_ops::strided_unary_map(
                OP,
                &self.budget,
                self.exec(),
                &dims,
                input,
                ojas_core::tanh_exact,
            )
        }
    }

    fn tanh_backward(&self, output: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "tanh_backward";
        tanh_backward_dims(output, grad_output)?;
        let [y, gy] = f32_operands(OP, self.exec(), [output, grad_output])?;
        vision_ops::tanh_backward(OP, &self.budget, self.exec(), y, gy, output.shape())
    }

    fn reduce_sum(&self, input: &Tensor, axis: usize) -> Result<Tensor, OjasError> {
        const OP: &str = "reduce_sum";
        let dims = reduce_sum_dims(input, axis)?;
        let [x] = f32_operands(OP, self.exec(), [input])?;
        vision_ops::reduce_forward(OP, &self.budget, self.exec(), x, &dims, false)
    }

    fn reduce_sum_backward(
        &self,
        grad_output: &Tensor,
        in_shape: &[usize],
        axis: usize,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "reduce_sum_backward";
        let dims = reduce_sum_backward_dims(grad_output, in_shape, axis)?;
        let [g] = f32_operands(OP, self.exec(), [grad_output])?;
        vision_ops::reduce_backward(OP, &self.budget, self.exec(), g, &dims, in_shape, false)
    }

    fn reduce_mean(&self, input: &Tensor, axis: usize) -> Result<Tensor, OjasError> {
        const OP: &str = "reduce_mean";
        let dims = reduce_mean_dims(input, axis)?;
        let [x] = f32_operands(OP, self.exec(), [input])?;
        vision_ops::reduce_forward(OP, &self.budget, self.exec(), x, &dims, true)
    }

    fn reduce_mean_backward(
        &self,
        grad_output: &Tensor,
        in_shape: &[usize],
        axis: usize,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "reduce_mean_backward";
        let dims = reduce_mean_backward_dims(grad_output, in_shape, axis)?;
        let [g] = f32_operands(OP, self.exec(), [grad_output])?;
        vision_ops::reduce_backward(OP, &self.budget, self.exec(), g, &dims, in_shape, true)
    }

    fn concat(&self, inputs: &[&Tensor], axis: usize) -> Result<Tensor, OjasError> {
        let dims = concat_dims(inputs, axis)?;
        if inputs
            .first()
            .is_some_and(|t| matches!(t.dtype(), DType::Bf16 | DType::F16))
        {
            return crate::bf16_ops::concat_bf16("concat", &self.budget, self.exec(), inputs, dims);
        }
        concat("concat", &self.budget, self.exec(), inputs, dims)
    }

    fn slice(
        &self,
        input: &Tensor,
        axis: usize,
        start: usize,
        len: usize,
    ) -> Result<Tensor, OjasError> {
        let dims = slice_dims(input, axis, start, len)?;
        if matches!(input.dtype(), DType::Bf16 | DType::F16) {
            return crate::bf16_ops::slice_bf16("slice", &self.budget, self.exec(), input, dims);
        }
        slice("slice", &self.budget, self.exec(), input, dims)
    }

    fn slice_backward(
        &self,
        grad_output: &Tensor,
        in_shape: &[usize],
        axis: usize,
        start: usize,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "slice_backward";
        let dims = slice_backward_dims(grad_output, in_shape, axis, start)?;
        if matches!(grad_output.dtype(), DType::Bf16 | DType::F16) {
            return crate::bf16_ops::slice_backward_bf16(
                OP,
                &self.budget,
                self.exec(),
                grad_output,
                dims,
            );
        }
        slice_backward(OP, &self.budget, self.exec(), grad_output, dims)
    }

    fn fill(&self, shape: &[usize], dtype: DType, value: f32) -> Result<Tensor, OjasError> {
        fill_dims(shape, dtype, value)?;
        fill("fill", &self.budget, shape, dtype, value)
    }

    fn broadcast_add_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "broadcast_add_backward";
        let dims = broadcast_add_backward_dims(a, b, grad_output)?;
        let exec = self.exec();
        // The operands' values are not read, but they are scanned as every
        // operand is.
        let [_, _, gy] = f32_operands(OP, exec, [a, b, grad_output])?;
        let budget = &self.budget;
        let ga = broadcast_grad(OP, budget, exec, &dims, Operand::A, gy, None, a.shape())?;
        let gb = broadcast_grad(OP, budget, exec, &dims, Operand::B, gy, None, b.shape())?;
        Ok((ga, gb))
    }

    fn broadcast_mul_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "broadcast_mul_backward";
        let dims = broadcast_mul_backward_dims(a, b, grad_output)?;
        let exec = self.exec();
        let [av, bv, gy] = f32_operands(OP, exec, [a, b, grad_output])?;
        let budget = &self.budget;
        let ga = broadcast_grad(OP, budget, exec, &dims, Operand::A, gy, Some(bv), a.shape())?;
        let gb = broadcast_grad(OP, budget, exec, &dims, Operand::B, gy, Some(av), b.shape())?;
        Ok((ga, gb))
    }

    fn broadcast_add_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "broadcast_add_forward";
        let dims = broadcast_add_forward_dims(a, b)?;
        let [av, bv] = f32_operands(OP, self.exec(), [a, b])?;
        broadcast_zip(OP, &self.budget, self.exec(), av, bv, &dims, |x, y| x + y)
    }

    fn broadcast_mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "broadcast_mul_forward";
        let dims = broadcast_mul_forward_dims(a, b)?;
        let [av, bv] = f32_operands(OP, self.exec(), [a, b])?;
        broadcast_zip(OP, &self.budget, self.exec(), av, bv, &dims, |x, y| x * y)
    }

    fn scale_forward(&self, input: &Tensor, scale: f32) -> Result<Tensor, OjasError> {
        const OP: &str = "scale_forward";
        scale_forward_dims(input, scale)?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let [x] = f32_operands(OP, self.exec(), [input])?;
            scale_forward(OP, &self.budget, self.exec(), x, scale, input.shape())
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(OP, input)?;
            crate::math_ops::strided_unary_map(OP, &self.budget, self.exec(), &dims, input, |x| {
                x * scale
            })
        }
    }

    fn softmax_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "softmax_forward";
        let dims = softmax_forward_dims(input)?;
        let [x] = f32_operands(OP, self.exec(), [input])?;
        softmax_forward(OP, &self.budget, self.exec(), x, dims, input.shape())
    }

    fn softmax_backward(&self, output: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "softmax_backward";
        let dims = softmax_backward_dims(output, grad_output)?;
        let [y, gy] = f32_operands(OP, self.exec(), [output, grad_output])?;
        softmax_backward(OP, &self.budget, self.exec(), y, gy, dims, output.shape())
    }

    fn sub_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "sub_forward";
        let dims = ojas_core::shapes::sub_forward_dims(a, b)?;
        if a.dtype() == DType::F32
            && b.dtype() == DType::F32
            && dims.is_contiguous_same_shape(a, b)?
        {
            let [av, bv] = f32_operands(OP, self.exec(), [a, b])?;
            crate::math_ops::sub_forward(OP, &self.budget, self.exec(), a.shape(), av, bv)
        } else {
            crate::math_ops::strided_binary_map(
                OP,
                &self.budget,
                self.exec(),
                &dims,
                a,
                b,
                |x, y| x - y,
            )
        }
    }

    fn sub_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "sub_backward";
        let dims = ojas_core::shapes::sub_backward_dims(a, b, grad_output)?;
        if a.dtype() == DType::F32
            && b.dtype() == DType::F32
            && grad_output.dtype() == DType::F32
            && dims.is_contiguous_same_shape(a, b)?
            && grad_output.is_contiguous()?
        {
            let [_, _, gv] = f32_operands(OP, self.exec(), [a, b, grad_output])?;
            crate::math_ops::sub_backward(OP, &self.budget, self.exec(), a.shape(), gv)
        } else {
            crate::math_ops::strided_binary_backward(
                OP,
                &self.budget,
                &dims,
                a,
                b,
                grad_output,
                |_, _, gv| (gv, -gv),
            )
        }
    }

    fn div_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "div_forward";
        let dims = ojas_core::shapes::div_forward_dims(a, b)?;
        if a.dtype() == DType::F32
            && b.dtype() == DType::F32
            && dims.is_contiguous_same_shape(a, b)?
        {
            let [av, bv] = f32_operands(OP, self.exec(), [a, b])?;
            crate::math_ops::div_forward(OP, &self.budget, self.exec(), a.shape(), av, bv)
        } else {
            crate::math_ops::strided_binary_map(
                OP,
                &self.budget,
                self.exec(),
                &dims,
                a,
                b,
                |x, y| {
                    if y == 0.0 {
                        f32::NAN
                    } else {
                        x / y
                    }
                },
            )
        }
    }

    fn div_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "div_backward";
        let dims = ojas_core::shapes::div_backward_dims(a, b, grad_output)?;
        if a.dtype() == DType::F32
            && b.dtype() == DType::F32
            && grad_output.dtype() == DType::F32
            && dims.is_contiguous_same_shape(a, b)?
            && grad_output.is_contiguous()?
        {
            let [av, bv, gv] = f32_operands(OP, self.exec(), [a, b, grad_output])?;
            crate::math_ops::div_backward(OP, &self.budget, self.exec(), a.shape(), av, bv, gv)
        } else {
            crate::math_ops::strided_binary_backward(
                OP,
                &self.budget,
                &dims,
                a,
                b,
                grad_output,
                |av, bv, gv| {
                    if bv == 0.0 {
                        (f32::NAN, f32::NAN)
                    } else {
                        (gv / bv, -gv * av / (bv * bv))
                    }
                },
            )
        }
    }

    fn pow_forward(&self, input: &Tensor, exponent: f32) -> Result<Tensor, OjasError> {
        const OP: &str = "pow_forward";
        ojas_core::shapes::pow_forward_dims(input, exponent)?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let [x] = f32_operands(OP, self.exec(), [input])?;
            crate::math_ops::pow_forward(OP, &self.budget, self.exec(), input.shape(), x, exponent)
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(OP, input)?;
            crate::math_ops::strided_unary_map(OP, &self.budget, self.exec(), &dims, input, |x| {
                ojas_core::pow_exact(x, exponent)
            })
        }
    }

    fn pow_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        exponent: f32,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "pow_backward";
        ojas_core::shapes::pow_backward_dims(input, grad_output, exponent)?;
        let [x, gy] = f32_operands(OP, self.exec(), [input, grad_output])?;
        crate::math_ops::pow_backward(
            OP,
            &self.budget,
            self.exec(),
            input.shape(),
            x,
            gy,
            exponent,
        )
    }

    fn sqrt_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "sqrt_forward";
        ojas_core::shapes::sqrt_forward_dims(input)?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let [x] = f32_operands(OP, self.exec(), [input])?;
            crate::math_ops::sqrt_forward(OP, &self.budget, self.exec(), input.shape(), x)
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(OP, input)?;
            crate::math_ops::strided_unary_map(OP, &self.budget, self.exec(), &dims, input, |x| {
                if x < 0.0 {
                    f32::NAN
                } else {
                    f64::from(x).sqrt() as f32
                }
            })
        }
    }

    fn sqrt_backward(&self, output: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "sqrt_backward";
        ojas_core::shapes::sqrt_backward_dims(output, grad_output)?;
        let [y, gy] = f32_operands(OP, self.exec(), [output, grad_output])?;
        crate::math_ops::sqrt_backward(OP, &self.budget, self.exec(), output.shape(), y, gy)
    }

    fn exp_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "exp_forward";
        ojas_core::shapes::exp_forward_dims(input)?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let [x] = f32_operands(OP, self.exec(), [input])?;
            crate::math_ops::exp_forward(OP, &self.budget, self.exec(), input.shape(), x)
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(OP, input)?;
            crate::math_ops::strided_unary_map(
                OP,
                &self.budget,
                self.exec(),
                &dims,
                input,
                ojas_core::exp_exact,
            )
        }
    }

    fn exp_backward(&self, output: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "exp_backward";
        ojas_core::shapes::exp_backward_dims(output, grad_output)?;
        let [y, gy] = f32_operands(OP, self.exec(), [output, grad_output])?;
        crate::math_ops::exp_backward(OP, &self.budget, self.exec(), output.shape(), y, gy)
    }

    fn log_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "log_forward";
        ojas_core::shapes::log_forward_dims(input)?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let [x] = f32_operands(OP, self.exec(), [input])?;
            crate::math_ops::log_forward(OP, &self.budget, self.exec(), input.shape(), x)
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(OP, input)?;
            crate::math_ops::strided_unary_map(
                OP,
                &self.budget,
                self.exec(),
                &dims,
                input,
                ojas_core::ln_exact,
            )
        }
    }

    fn log_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "log_backward";
        ojas_core::shapes::log_backward_dims(input, grad_output)?;
        let [x, gy] = f32_operands(OP, self.exec(), [input, grad_output])?;
        crate::math_ops::log_backward(OP, &self.budget, self.exec(), input.shape(), x, gy)
    }

    fn dropout_forward(
        &self,
        input: &Tensor,
        p: f32,
        seed: u64,
        stream: u64,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "dropout_forward";
        ojas_core::shapes::dropout_forward_dims(input, p)?;
        let [x] = f32_operands(OP, self.exec(), [input])?;
        crate::math_ops::dropout_forward(
            OP,
            &self.budget,
            self.exec(),
            input.shape(),
            x,
            p,
            seed,
            stream,
        )
    }

    fn dropout_backward(&self, mask: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "dropout_backward";
        ojas_core::shapes::dropout_backward_dims(mask, grad_output)?;
        let [m, gy] = f32_operands(OP, self.exec(), [mask, grad_output])?;
        crate::math_ops::dropout_backward(OP, &self.budget, self.exec(), mask.shape(), m, gy)
    }
    fn gelu_tanh_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "gelu_tanh_forward";
        ojas_core::shapes::gelu_tanh_forward_dims(input)?;
        if input.dtype() == DType::Bf16 {
            return crate::bf16_ops::gelu_tanh_forward_bf16(OP, &self.budget, self.exec(), input);
        }
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let [x] = f32_operands(OP, self.exec(), [input])?;
            gemma_ops::gelu_tanh_forward(OP, &self.budget, self.exec(), x, input.shape())
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(OP, input)?;
            crate::math_ops::strided_unary_map(
                OP,
                &self.budget,
                self.exec(),
                &dims,
                input,
                ojas_core::gelu_tanh_exact,
            )
        }
    }

    fn gelu_tanh_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "gelu_tanh_backward";
        gelu_tanh_backward_dims(input, grad_output)?;
        if matches!(input.dtype(), DType::Bf16 | DType::F16) {
            return crate::bf16_ops::gelu_tanh_backward_bf16(
                OP,
                &self.budget,
                self.exec(),
                input,
                grad_output,
            );
        }
        let [x, gy] = f32_operands(OP, self.exec(), [input, grad_output])?;
        gemma_ops::gelu_tanh_backward(OP, &self.budget, self.exec(), x, gy, input.shape())
    }

    fn seq_mean_forward(&self, x: &Tensor, key_lens: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "seq_mean_forward";
        let dims = seq_mean_forward_dims(x, key_lens)?;
        let [values] = f32_operands(OP, self.exec(), [x])?;
        let lens = u32_values(OP, key_lens)?;
        gemma_ops::seq_mean_forward(OP, &self.budget, self.exec(), values, lens, dims)
    }

    /// The backward reads the gradient and the lengths, never `x`'s values,
    /// so only the gradient is scanned for a non-finite value.
    fn seq_mean_backward(
        &self,
        x: &Tensor,
        key_lens: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "seq_mean_backward";
        let dims = seq_mean_backward_dims(x, key_lens, grad_output)?;
        let [grad] = f32_operands(OP, self.exec(), [grad_output])?;
        let lens = u32_values(OP, key_lens)?;
        gemma_ops::seq_mean_backward(OP, &self.budget, self.exec(), grad, lens, dims, x.shape())
    }

    fn l2_normalize_forward(&self, x: &Tensor, eps: f32) -> Result<Tensor, OjasError> {
        const OP: &str = "l2_normalize_forward";
        let dims = l2_normalize_forward_dims(x, eps)?;
        let [values] = f32_operands(OP, self.exec(), [x])?;
        gemma_ops::l2_normalize_forward(OP, &self.budget, self.exec(), values, dims, eps, x.shape())
    }

    fn l2_normalize_backward(
        &self,
        x: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "l2_normalize_backward";
        let dims = l2_normalize_backward_dims(x, grad_output, eps)?;
        let [values, grad] = f32_operands(OP, self.exec(), [x, grad_output])?;
        gemma_ops::l2_normalize_backward(
            OP,
            &self.budget,
            self.exec(),
            values,
            grad,
            dims,
            eps,
            x.shape(),
        )
    }

    fn broadcast_sub_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "broadcast_sub_forward";
        let dims = ojas_core::shapes::broadcast_sub_forward_dims(a, b)?;
        let [av, bv] = f32_operands(OP, self.exec(), [a, b])?;
        broadcast_zip(OP, &self.budget, self.exec(), av, bv, &dims, |x, y| x - y)
    }

    fn broadcast_sub_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "broadcast_sub_backward";
        let dims = ojas_core::shapes::broadcast_sub_backward_dims(a, b, grad_output)?;
        let exec = self.exec();
        let [_, _, gy] = f32_operands(OP, exec, [a, b, grad_output])?;
        let budget = &self.budget;
        let ga = broadcast_grad(OP, budget, exec, &dims, Operand::A, gy, None, a.shape())?;
        let gb_pos = broadcast_grad(OP, budget, exec, &dims, Operand::B, gy, None, b.shape())?;
        let gb = crate::math_ops::neg_forward(OP, budget, exec, b.shape(), gb_pos.f32_slice()?)?;
        Ok((ga, gb))
    }

    fn broadcast_div_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "broadcast_div_forward";
        let dims = ojas_core::shapes::broadcast_div_forward_dims(a, b)?;
        let [av, bv] = f32_operands(OP, self.exec(), [a, b])?;
        broadcast_zip(OP, &self.budget, self.exec(), av, bv, &dims, |x, y| {
            if y == 0.0 {
                f32::NAN
            } else {
                x / y
            }
        })
    }

    fn broadcast_div_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "broadcast_div_backward";
        let dims = ojas_core::shapes::broadcast_div_backward_dims(a, b, grad_output)?;
        let exec = self.exec();
        let [av, bv, gy] = f32_operands(OP, exec, [a, b, grad_output])?;
        let budget = &self.budget;
        let ga = crate::math_ops::broadcast_div_grad(
            OP,
            budget,
            exec,
            &dims,
            Operand::A,
            av,
            bv,
            gy,
            a.shape(),
        )?;
        let gb = crate::math_ops::broadcast_div_grad(
            OP,
            budget,
            exec,
            &dims,
            Operand::B,
            av,
            bv,
            gy,
            b.shape(),
        )?;
        Ok((ga, gb))
    }

    fn abs_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "abs_forward";
        ojas_core::shapes::abs_forward_dims(input)?;
        let [x] = f32_operands(OP, self.exec(), [input])?;
        crate::math_ops::abs_forward(OP, &self.budget, self.exec(), input.shape(), x)
    }

    fn abs_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "abs_backward";
        ojas_core::shapes::abs_backward_dims(input, grad_output)?;
        let [x, gy] = f32_operands(OP, self.exec(), [input, grad_output])?;
        crate::math_ops::abs_backward(OP, &self.budget, self.exec(), input.shape(), x, gy)
    }

    fn neg_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "neg_forward";
        ojas_core::shapes::neg_forward_dims(input)?;
        let [x] = f32_operands(OP, self.exec(), [input])?;
        crate::math_ops::neg_forward(OP, &self.budget, self.exec(), input.shape(), x)
    }

    fn neg_backward(&self, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "neg_backward";
        ojas_core::shapes::neg_backward_dims(grad_output)?;
        let [gy] = f32_operands(OP, self.exec(), [grad_output])?;
        crate::math_ops::neg_backward(OP, &self.budget, self.exec(), grad_output.shape(), gy)
    }

    fn clamp_forward(&self, input: &Tensor, min: f32, max: f32) -> Result<Tensor, OjasError> {
        const OP: &str = "clamp_forward";
        ojas_core::shapes::clamp_forward_dims(input, min, max)?;
        let [x] = f32_operands(OP, self.exec(), [input])?;
        crate::math_ops::clamp_forward(OP, &self.budget, self.exec(), input.shape(), x, min, max)
    }

    fn clamp_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        min: f32,
        max: f32,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "clamp_backward";
        ojas_core::shapes::clamp_backward_dims(input, grad_output, min, max)?;
        let [x, gy] = f32_operands(OP, self.exec(), [input, grad_output])?;
        crate::math_ops::clamp_backward(
            OP,
            &self.budget,
            self.exec(),
            input.shape(),
            x,
            gy,
            min,
            max,
        )
    }

    fn reduce_max(&self, input: &Tensor, axis: usize) -> Result<Tensor, OjasError> {
        const OP: &str = "reduce_max";
        let dims = ojas_core::shapes::reduce_max_dims(input, axis)?;
        let [x] = f32_operands(OP, self.exec(), [input])?;
        crate::math_ops::reduce_extrema(OP, &self.budget, self.exec(), x, &dims, true)
    }

    fn reduce_max_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        axis: usize,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "reduce_max_backward";
        let dims = ojas_core::shapes::reduce_max_backward_dims(input, grad_output, axis)?;
        let [x, gy] = f32_operands(OP, self.exec(), [input, grad_output])?;
        crate::math_ops::reduce_extrema_backward(
            OP,
            &self.budget,
            self.exec(),
            input.shape(),
            x,
            gy,
            &dims,
            true,
        )
    }

    fn reduce_min(&self, input: &Tensor, axis: usize) -> Result<Tensor, OjasError> {
        const OP: &str = "reduce_min";
        let dims = ojas_core::shapes::reduce_min_dims(input, axis)?;
        let [x] = f32_operands(OP, self.exec(), [input])?;
        crate::math_ops::reduce_extrema(OP, &self.budget, self.exec(), x, &dims, false)
    }

    fn reduce_min_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        axis: usize,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "reduce_min_backward";
        let dims = ojas_core::shapes::reduce_min_backward_dims(input, grad_output, axis)?;
        let [x, gy] = f32_operands(OP, self.exec(), [input, grad_output])?;
        crate::math_ops::reduce_extrema_backward(
            OP,
            &self.budget,
            self.exec(),
            input.shape(),
            x,
            gy,
            &dims,
            false,
        )
    }

    fn log_softmax_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "log_softmax_forward";
        let dims = ojas_core::shapes::log_softmax_forward_dims(input)?;
        let [x] = f32_operands(OP, self.exec(), [input])?;
        crate::math_ops::log_softmax_forward(OP, &self.budget, self.exec(), x, dims, input.shape())
    }

    fn log_softmax_backward(
        &self,
        output: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "log_softmax_backward";
        let dims = ojas_core::shapes::log_softmax_backward_dims(output, grad_output)?;
        let [y, gy] = f32_operands(OP, self.exec(), [output, grad_output])?;
        crate::math_ops::log_softmax_backward(
            OP,
            &self.budget,
            self.exec(),
            y,
            gy,
            dims,
            output.shape(),
        )
    }

    fn softplus_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "softplus_forward";
        ojas_core::shapes::softplus_forward_dims(input)?;
        let [x] = f32_operands(OP, self.exec(), [input])?;
        crate::math_ops::softplus_forward(OP, &self.budget, self.exec(), x, input.shape())
    }

    fn softplus_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "softplus_backward";
        ojas_core::shapes::softplus_backward_dims(input, grad_output)?;
        let [x, gy] = f32_operands(OP, self.exec(), [input, grad_output])?;
        crate::math_ops::softplus_backward(OP, &self.budget, self.exec(), x, gy, input.shape())
    }

    fn sequence_log_probs_forward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "sequence_log_probs_forward";
        let dims = ojas_core::shapes::sequence_log_probs_forward_dims(logits, targets)?;
        let [x] = f32_operands(OP, self.exec(), [logits])?;
        let t = u32_values(OP, targets)?;
        crate::math_ops::sequence_log_probs_forward(
            OP,
            &self.budget,
            self.exec(),
            x,
            t,
            ignore_index,
            dims,
            targets.shape(),
        )
    }

    fn sequence_log_probs_backward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        grad_output: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "sequence_log_probs_backward";
        let dims =
            ojas_core::shapes::sequence_log_probs_backward_dims(logits, targets, grad_output)?;
        let [x, gy] = f32_operands(OP, self.exec(), [logits, grad_output])?;
        let t = u32_values(OP, targets)?;
        crate::math_ops::sequence_log_probs_backward(
            OP,
            &self.budget,
            self.exec(),
            x,
            t,
            gy,
            ignore_index,
            dims,
            logits.shape(),
        )
    }
}

impl BackendInt for CpuBackend {}

impl BackendModule for CpuBackend {
    fn embedding_forward(&self, table: &Tensor, token_ids: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "embedding_forward";
        let dims = embedding_forward_dims(table, token_ids)?;
        // The whole table is scanned, in place and in parallel, as Metal and
        // wgpu scan it: a NaN in any row is refused, read or not. Nothing is
        // copied; the output is the only charge. A Bf16 table is scanned on
        // its bits and each picked row widened as it is gathered.
        if table.dtype() == DType::Bf16 {
            scan_matmul_operand(OP, self.exec(), table)?;
            let ids = u32_values(OP, token_ids)?;
            return embedding_forward_bf16(OP, &self.budget, table.bf16_slice()?, ids, &dims);
        }
        let table_w = f32_checked(OP, self.exec(), table)?;
        let ids = u32_values(OP, token_ids)?;
        embedding_forward(OP, &self.budget, table_w, ids, &dims)
    }

    fn embedding_backward(
        &self,
        table: &Tensor,
        token_ids: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "embedding_backward";
        let dims = embedding_backward_dims(table, token_ids, grad_output)?;
        // Only the table's shape is used, but its values (a Bf16 table's
        // bits) are scanned as every backend scans them. Operands are
        // checked in argument order; nothing is copied, and the table-shaped
        // gradient is the only charge.
        scan_matmul_operand(OP, self.exec(), table)?;
        let ids = u32_values(OP, token_ids)?;
        let grad = f32_checked(OP, self.exec(), grad_output)?;
        embedding_backward(OP, &self.budget, self.exec(), ids, grad, &dims)
    }

    fn linear_forward(&self, input: &Tensor, weight: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_forward";
        let dims = linear_forward_dims(input, weight)?;
        let exec = self.exec();
        let wide = matmul_operands(OP, exec, &self.budget, [input, weight])?;
        let [x, w] = wide.each_ref().map(Wide::values);
        fill_out(OP, &self.budget, self.exec(), &dims.out_shape, |y| {
            linear_forward(OP, &self.budget, exec, x, w, &dims, y)
        })
    }

    fn linear_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "linear_backward";
        let dims = linear_backward_dims(input, weight, grad_output)?;
        let (grad_x, grad_w, _) = self.linear_bwd(OP, &dims, input, weight, None, grad_output)?;
        Ok((grad_x, grad_w))
    }

    fn linear_backward_input(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_backward_input";
        let dims = linear_backward_dims(input, weight, grad_output)?;
        let exec = self.exec();
        // `input` is not read by the product, but it is scanned as the full
        // path scans it, so a poisoned activation is refused here too.
        scan_matmul_operand(OP, exec, input)?;
        let wide = matmul_operands(OP, exec, &self.budget, [weight, grad_output])?;
        let ins = wide.each_ref().map(Wide::values);
        fill_out(OP, &self.budget, exec, input.shape(), |grad_x| {
            linear_backward_input(OP, &self.budget, exec, ins, &dims, grad_x)
        })
    }

    fn linear_backward_weight(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_backward_weight";
        let dims = linear_backward_weight_dims(input, weight, grad_output)?;
        let exec = self.exec();
        // `weight` is not read by the product, but it is scanned as the full
        // path scans it, so a poisoned weight is refused here too.
        scan_matmul_operand(OP, exec, weight)?;
        let wide = matmul_operands(OP, exec, &self.budget, [input, grad_output])?;
        let ins = wide.each_ref().map(Wide::values);
        fill_out(OP, &self.budget, exec, weight.shape(), |grad_w| {
            linear_backward_weight(OP, &self.budget, exec, ins, &dims, grad_w).map(drop)
        })
    }

    fn rms_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        let dims = rms_norm_forward_dims(input, weight, eps)?;
        self.rms_norm_fwd(dims, input, weight, eps)
    }

    fn rms_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let dims = rms_norm_backward_dims(input, weight, grad_output, eps)?;
        self.rms_norm_bwd(dims, input, weight, grad_output, eps)
    }

    fn rope_half_split_forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "rope_half_split_forward";
        let dims = rope_half_split_forward_dims(x, cos, sin)?;
        let exec = self.exec();
        if matches!(x.dtype(), DType::Bf16 | DType::F16) {
            return crate::bf16_ops::rope_half_split_bf16(
                OP,
                &self.budget,
                exec,
                (x, cos, sin),
                dims,
                false,
            );
        }
        let [xv, cv, sv] = f32_operands(OP, exec, [x, cos, sin])?;
        rope_forward(OP, &self.budget, exec, xv, cv, sv, dims, x.shape())
    }

    fn rope_half_split_backward(
        &self,
        grad_output: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "rope_half_split_backward";
        let dims = rope_half_split_backward_dims(grad_output, cos, sin)?;
        let exec = self.exec();
        if matches!(grad_output.dtype(), DType::Bf16 | DType::F16) {
            return crate::bf16_ops::rope_half_split_bf16(
                OP,
                &self.budget,
                exec,
                (grad_output, cos, sin),
                dims,
                true,
            );
        }
        let [gy, cv, sv] = f32_operands(OP, exec, [grad_output, cos, sin])?;
        rope_backward(
            OP,
            &self.budget,
            exec,
            gy,
            cv,
            sv,
            dims,
            grad_output.shape(),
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
        // Both pairs are validated before either norm charges anything.
        let (qd, kd) = rms_qk_norm_forward_dims(q, k, q_weight, k_weight, eps)?;
        let qn = self.rms_norm_fwd(qd, q, q_weight, eps)?;
        let kn = self.rms_norm_fwd(kd, k, k_weight, eps)?;
        Ok((qn, kn))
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
        let (qd, kd) = rms_qk_norm_backward_dims(q, k, q_weight, k_weight, grad_q, grad_k, eps)?;
        let (gq, gqw) = self.rms_norm_bwd(qd, q, q_weight, grad_q, eps)?;
        let (gk, gkw) = self.rms_norm_bwd(kd, k, k_weight, grad_k, eps)?;
        Ok((gq, gk, gqw, gkw))
    }

    fn rms_qkv_norm_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        q_weight: Option<&Tensor>,
        k_weight: Option<&Tensor>,
        eps: f32,
    ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
        let (qd, kd, vd) = rms_qkv_norm_forward_dims(q, k, v, q_weight, k_weight, eps)?;
        let make_ones = |dim: usize, dtype: DType| -> Result<Tensor, OjasError> {
            if dtype == DType::Bf16 {
                let mut s = Scratch::<u16>::try_alloc(dim, &self.budget)?;
                s.as_mut_slice().fill(ojas_core::f32_to_bf16(1.0));
                Tensor::from_half_scratch(s, DType::Bf16, &[dim])
            } else {
                Tensor::from_f32(&vec![1.0; dim], &[dim], &self.budget)
            }
        };
        let qn = match q_weight {
            Some(w) => self.rms_norm_fwd(qd, q, w, eps)?,
            None => {
                let ones = make_ones(qd.dim, q.dtype())?;
                self.rms_norm_fwd(qd, q, &ones, eps)?
            }
        };
        let kn = match k_weight {
            Some(w) => self.rms_norm_fwd(kd, k, w, eps)?,
            None => {
                let ones = make_ones(kd.dim, k.dtype())?;
                self.rms_norm_fwd(kd, k, &ones, eps)?
            }
        };
        let v_ones = make_ones(vd.dim, v.dtype())?;
        let vn = self.rms_norm_fwd(vd, v, &v_ones, eps)?;
        Ok((qn, kn, vn))
    }

    fn causal_sdpa_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        window: Option<usize>,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "causal_sdpa_forward";
        let dims = causal_sdpa_forward_dims(q, k, v, window)?;
        let dims = SdpaKernelDims::new(OP, dims, window)?;
        self.sdpa_forward(OP, dims, q, k, v)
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
        let dims = causal_sdpa_backward_dims(q, k, v, output, lse, grad_output, window)?;
        let dims = SdpaKernelDims::new(OP, dims, window)?;
        self.sdpa_backward(OP, dims, [q, k, v, output, lse, grad_output])
    }

    fn attention_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        opts: AttentionOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "attention_forward";
        let dims = attention_forward_dims(q, k, v, &opts)?;
        self.attention_fwd(OP, dims, [q, k, v], &opts)
            .map(|(output, _)| output)
    }

    fn attention_forward_saving(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        opts: AttentionOpts<'_>,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "attention_forward_saving";
        let dims = attention_forward_saving_dims(q, k, v, &opts)?;
        self.attention_fwd(OP, dims, [q, k, v], &opts)
    }

    fn attention_backward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        output: &Tensor,
        lse: &Tensor,
        grad_output: &Tensor,
        opts: AttentionOpts<'_>,
        bias_grad: bool,
    ) -> Result<AttentionGrad, OjasError> {
        const OP: &str = "attention_backward";
        let dims = attention_backward_dims(q, k, v, output, lse, grad_output, &opts, bias_grad)?;
        let geom = Geom::new(OP, dims, opts.scale)?;
        let exec = self.exec();
        let operands = [q, k, v, output, lse, grad_output];
        let wide = matmul_operands(OP, exec, &self.budget, operands)?;
        let ins = wide.each_ref().map(Wide::values);
        let bias = opts
            .bias
            .map(|b| {
                crate::validate::bias_operand(OP, exec, &self.budget, b, opts.allow_neg_inf_bias)
            })
            .transpose()?;
        let extras = Extras {
            bias: bias.as_ref().map(Wide::values),
            mask: opts.mask.map(|t| bool_values(OP, t)).transpose()?,
            key_lens: opts.key_lens.map(|t| u32_values(OP, t)).transpose()?,
            cu_seqlens: opts.cu_seqlens,
        };
        let shapes = [q.shape(), k.shape(), v.shape()];
        let [grad_q, grad_k, grad_v] = fill_outs(OP, &self.budget, exec, shapes, |grads| {
            general::attention_backward(OP, &self.budget, exec, ins, extras, geom, grads)
        })?;
        let grad_bias = match (bias_grad, opts.bias) {
            (true, Some(b)) => {
                let [grad] = fill_outs(OP, &self.budget, exec, [b.shape()], |[grad]| {
                    general::bias_backward(OP, &self.budget, exec, ins, extras, geom, grad)
                })?;
                Some(grad)
            }
            _ => None,
        };
        Ok(AttentionGrad {
            q: grad_q,
            k: grad_k,
            v: grad_v,
            bias: grad_bias,
        })
    }

    fn per_head_sigmoid_gate_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "per_head_sigmoid_gate_forward";
        let dims = per_head_sigmoid_gate_forward_dims(input, weight, bias, attn_out)?;
        let exec = self.exec();
        let [x, w, b, attn] = f32_operands(OP, exec, [input, weight, bias, attn_out])?;
        self.gate_forward_parts(exec, x, w, b, attn, attn_out, dims, attn_out.shape(), false)
            .map(|(y, _)| y)
    }

    fn per_head_sigmoid_gate_forward_saving(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
    ) -> Result<(Tensor, Option<Tensor>), OjasError> {
        const OP: &str = "per_head_sigmoid_gate_forward";
        let dims = per_head_sigmoid_gate_forward_dims(input, weight, bias, attn_out)?;
        let exec = self.exec();
        let [x, w, b, attn] = f32_operands(OP, exec, [input, weight, bias, attn_out])?;
        // Exact does not keep the scale. Its backward recomputes the logits.
        self.gate_forward_parts(
            exec,
            x,
            w,
            b,
            attn,
            attn_out,
            dims,
            attn_out.shape(),
            exec.numerics == Numerics::Fast,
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
        self.finish_gate_backward(input, weight, bias, attn_out, grad_output, None)
    }

    fn per_head_sigmoid_gate_backward_saved(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
        grad_output: &Tensor,
        scales: &Tensor,
    ) -> Result<PerHeadGateGrad, OjasError> {
        // Exact recomputes. The saved scale is not read.
        if self.numerics() == Numerics::Exact {
            return self.per_head_sigmoid_gate_backward(input, weight, bias, attn_out, grad_output);
        }
        const OP: &str = "per_head_sigmoid_gate_backward";
        let saved = f32_checked(OP, self.exec(), scales)?;
        self.finish_gate_backward(input, weight, bias, attn_out, grad_output, Some(saved))
    }

    fn value_residual_blend_forward(
        &self,
        value: &Tensor,
        value0: &Tensor,
        lambda: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "value_residual_blend_forward";
        value_residual_blend_forward_dims(value, value0, lambda)?;
        let [v, v0, lam] = f32_operands(OP, self.exec(), [value, value0, lambda])?;
        value_residual_forward(OP, &self.budget, self.exec(), v, v0, lam[0], value.shape())
    }

    fn value_residual_blend_backward(
        &self,
        value: &Tensor,
        value0: &Tensor,
        lambda: &Tensor,
        grad_output: &Tensor,
    ) -> Result<ValueResidualGrad, OjasError> {
        const OP: &str = "value_residual_blend_backward";
        value_residual_blend_backward_dims(value, value0, lambda, grad_output)?;
        let exec = self.exec();
        let [v, v0, lam, gy] = f32_operands(OP, exec, [value, value0, lambda, grad_output])?;
        let shapes = [value.shape(), value0.shape(), lambda.shape()];
        let [gv, gv0, gl] = fill_outs(OP, &self.budget, self.exec(), shapes, |[gv, gv0, gl]| {
            gl.fill(value_residual_backward(
                OP,
                &self.budget,
                exec,
                [v, v0, gy],
                lam[0],
                [gv, gv0],
            )?);
            Ok(())
        })?;
        Ok(ValueResidualGrad {
            value: gv,
            value0: gv0,
            lambda: gl,
        })
    }

    fn chunked_gdn_forward(&self, inputs: GdnInputs<'_>) -> Result<GdnForward, OjasError> {
        const OP: &str = "chunked_gdn_forward";
        let dims = chunked_gdn_forward_dims(inputs)?;
        let exec = self.exec();
        let x = gdn_operands(OP, exec, inputs)?;
        let out_shape = inputs.v.shape();
        let [output, final_state, checkpoints] = fill_outs(
            OP,
            &self.budget,
            exec,
            [out_shape, &dims.state_shape(), &dims.checkpoint_shape()],
            |outs| gdn::forward(OP, &self.budget, exec, dims, x, outs),
        )?;
        Ok(GdnForward {
            output,
            final_state,
            checkpoints,
        })
    }

    fn chunked_gdn_backward(
        &self,
        inputs: GdnInputs<'_>,
        checkpoints: &Tensor,
        grad_output: &Tensor,
        grad_final_state: Option<&Tensor>,
    ) -> Result<GdnGrad, OjasError> {
        const OP: &str = "chunked_gdn_backward";
        let dims = chunked_gdn_backward_dims(inputs, checkpoints, grad_output, grad_final_state)?;
        let exec = self.exec();
        let x = gdn_operands(OP, exec, inputs)?;
        let mut rest = vec![checkpoints, grad_output];
        rest.extend(grad_final_state);
        let rest = check_f32s(OP, exec, &rest)?;
        let (ckpt, d_o, dfin) = (rest[0], rest[1], rest.get(2).copied());
        let (qs, vs, gs) = (inputs.q.shape(), inputs.v.shape(), inputs.g.shape());
        let run = |grads: GradsOut<'_>| {
            gdn::backward(OP, &self.budget, exec, dims, x, ckpt, d_o, dfin, grads)
        };
        match inputs.initial_state {
            Some(s0) => {
                let [q, k, v, g, beta, ds0] = fill_outs(
                    OP,
                    &self.budget,
                    exec,
                    [qs, qs, vs, gs, gs, s0.shape()],
                    |[dq, dk, dv, dg, dbeta, ds0]| {
                        run(GradsOut {
                            dq,
                            dk,
                            dv,
                            dg,
                            dbeta,
                            ds0: Some(ds0),
                        })
                    },
                )?;
                Ok(GdnGrad {
                    q,
                    k,
                    v,
                    g,
                    beta,
                    initial_state: Some(ds0),
                })
            }
            None => {
                let [q, k, v, g, beta] = fill_outs(
                    OP,
                    &self.budget,
                    exec,
                    [qs, qs, vs, gs, gs],
                    |[dq, dk, dv, dg, dbeta]| {
                        run(GradsOut {
                            dq,
                            dk,
                            dv,
                            dg,
                            dbeta,
                            ds0: None,
                        })
                    },
                )?;
                Ok(GdnGrad {
                    q,
                    k,
                    v,
                    g,
                    beta,
                    initial_state: None,
                })
            }
        }
    }

    fn swiglu_forward(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "swiglu_forward";
        ojas_core::shapes::swiglu_forward_dims(gate, up)?;
        let exec = self.exec();
        if matches!(gate.dtype(), DType::Bf16 | DType::F16) {
            return crate::bf16_ops::swiglu_forward_bf16(OP, &self.budget, exec, gate, up);
        }
        let [g, u] = f32_operands(OP, exec, [gate, up])?;
        swiglu_forward(OP, &self.budget, exec, g, u, gate.shape())
    }

    fn swiglu_backward(
        &self,
        gate: &Tensor,
        up: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "swiglu_backward";
        ojas_core::shapes::swiglu_backward_dims(gate, up, grad_output)?;
        let exec = self.exec();
        if matches!(gate.dtype(), DType::Bf16 | DType::F16) {
            return crate::bf16_ops::swiglu_backward_bf16(
                OP,
                &self.budget,
                exec,
                gate,
                up,
                grad_output,
            );
        }
        let [g, u, dy] = f32_operands(OP, exec, [gate, up, grad_output])?;
        swiglu_backward(OP, &self.budget, exec, g, u, dy, gate.shape())
    }

    fn causal_conv1d_silu_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "causal_conv1d_silu_forward";
        let dims = causal_conv1d_silu_forward_dims(input, weight)?;
        let exec = self.exec();
        let [x, w] = f32_operands(OP, exec, [input, weight])?;
        conv1d_silu_forward(OP, &self.budget, exec, dims, x, w, input.shape())
    }

    fn causal_conv1d_silu_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "causal_conv1d_silu_backward";
        let dims = causal_conv1d_silu_backward_dims(input, weight, grad_output)?;
        let exec = self.exec();
        let [x, w, gy] = f32_operands(OP, exec, [input, weight, grad_output])?;
        let shapes = [input.shape(), weight.shape()];
        conv1d_silu_backward(OP, &self.budget, exec, dims, x, w, gy, shapes)
    }

    fn causal_conv1d_silu_packed_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        cu_seqlens: &[u32],
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "causal_conv1d_silu_packed_forward";
        let dims = causal_conv1d_silu_packed_forward_dims(input, weight, cu_seqlens)?;
        let exec = self.exec();
        let [x, w] = f32_operands(OP, exec, [input, weight])?;
        conv1d_silu_packed_forward(
            OP,
            &self.budget,
            exec,
            dims,
            x,
            w,
            cu_seqlens,
            input.shape(),
        )
    }

    fn causal_conv1d_silu_packed_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        cu_seqlens: &[u32],
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "causal_conv1d_silu_packed_backward";
        let dims = causal_conv1d_silu_packed_backward_dims(input, weight, cu_seqlens, grad_output)?;
        let exec = self.exec();
        let [x, w, gy] = f32_operands(OP, exec, [input, weight, grad_output])?;
        let shapes = [input.shape(), weight.shape()];
        conv1d_silu_packed_backward(OP, &self.budget, exec, dims, x, w, gy, cu_seqlens, shapes)
    }

    fn gated_rms_norm_forward(
        &self,
        input: &Tensor,
        gate: &Tensor,
        weight: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "gated_rms_norm_forward";
        let dims = gated_rms_norm_forward_dims(input, gate, weight, eps)?;
        let exec = self.exec();
        if input.dtype() == DType::Bf16 {
            return crate::bf16_ops::gated_rms_norm_forward_bf16(
                OP,
                &self.budget,
                exec,
                dims,
                input,
                gate,
                weight,
                eps,
            );
        }
        let ins = f32_operands(OP, exec, [input, gate, weight])?;
        gated_rms_forward(OP, &self.budget, exec, dims, ins, eps, input.shape())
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
        let dims = gated_rms_norm_backward_dims(input, gate, weight, grad_output, eps)?;
        let exec = self.exec();
        if input.dtype() == DType::Bf16 {
            return crate::bf16_ops::gated_rms_norm_backward_bf16(
                OP,
                &self.budget,
                exec,
                dims,
                input,
                gate,
                weight,
                grad_output,
                eps,
            );
        }
        let ins = f32_operands(OP, exec, [input, gate, weight, grad_output])?;
        let shapes = [input.shape(), gate.shape(), weight.shape()];
        let (input, gate, weight) =
            gated_rms_backward(OP, &self.budget, exec, dims, ins, eps, shapes)?;
        Ok(GatedRmsGrad {
            input,
            gate,
            weight,
        })
    }

    fn rope_partial_forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "rope_partial_forward";
        let dims = rope_partial_forward_dims(x, cos, sin)?;
        let exec = self.exec();
        if matches!(x.dtype(), DType::Bf16 | DType::F16) {
            return crate::bf16_ops::rope_partial_bf16(
                OP,
                &self.budget,
                exec,
                (x, cos, sin),
                dims,
                false,
            );
        }
        let ins = f32_operands(OP, exec, [x, cos, sin])?;
        rope_partial(OP, &self.budget, exec, dims, ins, Turn::Forward, x.shape())
    }

    fn rope_partial_backward(
        &self,
        grad_output: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "rope_partial_backward";
        let dims = rope_partial_backward_dims(grad_output, cos, sin)?;
        let exec = self.exec();
        if matches!(grad_output.dtype(), DType::Bf16 | DType::F16) {
            return crate::bf16_ops::rope_partial_bf16(
                OP,
                &self.budget,
                exec,
                (grad_output, cos, sin),
                dims,
                true,
            );
        }
        let ins = f32_operands(OP, exec, [grad_output, cos, sin])?;
        let shape = grad_output.shape();
        rope_partial(OP, &self.budget, exec, dims, ins, Turn::Backward, shape)
    }

    fn gdn_log_decay_forward(
        &self,
        a: &Tensor,
        a_log: &Tensor,
        dt_bias: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "gdn_log_decay_forward";
        let dims = gdn_log_decay_forward_dims(a, a_log, dt_bias)?;
        let exec = self.exec();
        let ins = f32_operands(OP, exec, [a, a_log, dt_bias])?;
        gdn_log_decay_forward(OP, &self.budget, exec, dims, ins, a.shape())
    }

    fn gdn_log_decay_backward(
        &self,
        a: &Tensor,
        a_log: &Tensor,
        dt_bias: &Tensor,
        grad_output: &Tensor,
    ) -> Result<GdnDecayGrad, OjasError> {
        const OP: &str = "gdn_log_decay_backward";
        let dims = gdn_log_decay_backward_dims(a, a_log, dt_bias, grad_output)?;
        let exec = self.exec();
        let ins = f32_operands(OP, exec, [a, a_log, dt_bias, grad_output])?;
        let shapes = [a.shape(), a_log.shape(), dt_bias.shape()];
        let (input, a_log, dt_bias) =
            gdn_log_decay_backward(OP, &self.budget, exec, dims, ins, shapes)?;
        Ok(GdnDecayGrad {
            input,
            a_log,
            dt_bias,
        })
    }

    fn conv2d_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        params: Conv2dParams,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "conv2d_forward";
        let dims = conv2d_forward_dims(input, weight, bias, params)?;
        let exec = self.exec();
        let (x, w, bias) = operands_with_bias(OP, exec, input, weight, bias)?;
        conv2d_forward(OP, &self.budget, exec, dims, x, w, bias)
    }

    fn conv_transpose2d_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        params: ConvTranspose2dParams,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "conv_transpose2d_forward";
        let dims = conv_transpose2d_forward_dims(input, weight, bias, params)?;
        let exec = self.exec();
        let (x, w, bias) = operands_with_bias(OP, exec, input, weight, bias)?;
        conv_transpose2d_forward(OP, &self.budget, exec, dims, x, w, bias)
    }

    fn max_pool2d_forward(
        &self,
        input: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "max_pool2d_forward";
        let dims = max_pool2d_forward_dims(input, kernel, stride)?;
        let exec = self.exec();
        let [x] = f32_operands(OP, exec, [input])?;
        max_pool2d_forward(OP, &self.budget, exec, dims, x)
    }

    fn conv2d_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        grad_output: &Tensor,
        params: Conv2dParams,
    ) -> Result<ConvGrad, OjasError> {
        const OP: &str = "conv2d_backward";
        let dims = conv2d_backward_dims(input, weight, bias, grad_output, params)?;
        let exec = self.exec();
        let (x, w, _) = operands_with_bias(OP, exec, input, weight, bias)?;
        let [dy] = f32_operands(OP, exec, [grad_output])?;
        conv2d_backward(OP, &self.budget, exec, dims, x, w, dy, bias.is_some())
    }

    fn conv_transpose2d_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        grad_output: &Tensor,
        params: ConvTranspose2dParams,
    ) -> Result<ConvGrad, OjasError> {
        const OP: &str = "conv_transpose2d_backward";
        let dims = conv_transpose2d_backward_dims(input, weight, bias, grad_output, params)?;
        let exec = self.exec();
        let (x, w, _) = operands_with_bias(OP, exec, input, weight, bias)?;
        let [dy] = f32_operands(OP, exec, [grad_output])?;
        conv_transpose2d_backward(OP, &self.budget, exec, dims, x, w, dy, bias.is_some())
    }

    fn max_pool2d_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "max_pool2d_backward";
        let dims = max_pool2d_backward_dims(input, grad_output, kernel, stride)?;
        let exec = self.exec();
        let [x, dy] = f32_operands(OP, exec, [input, grad_output])?;
        max_pool2d_backward(OP, &self.budget, exec, dims, x, dy)
    }

    fn avg_pool2d_forward(
        &self,
        input: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "avg_pool2d_forward";
        let dims = avg_pool2d_forward_dims(input, kernel, stride)?;
        let exec = self.exec();
        let [x] = f32_operands(OP, exec, [input])?;
        cnn_ops::avg_pool2d_forward(OP, &self.budget, exec, dims, x)
    }

    /// `input` is read for its shape only: only `grad_output` is scanned.
    fn avg_pool2d_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "avg_pool2d_backward";
        let dims = avg_pool2d_backward_dims(input, grad_output, kernel, stride)?;
        let exec = self.exec();
        let [dy] = f32_operands(OP, exec, [grad_output])?;
        cnn_ops::avg_pool2d_backward(OP, &self.budget, exec, dims, dy)
    }

    #[allow(clippy::too_many_arguments)]
    fn batch_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        running_mean: &Tensor,
        running_var: &Tensor,
        training: bool,
        momentum: f32,
        eps: f32,
    ) -> Result<BatchNormOut, OjasError> {
        const OP: &str = "batch_norm_forward";
        let dims = batch_norm_forward_dims(
            input,
            weight,
            bias,
            running_mean,
            running_var,
            training,
            momentum,
            eps,
        )?;
        let exec = self.exec();
        let operands = f32_operands(OP, exec, [input, weight, bias, running_mean, running_var])?;
        cnn_ops::batch_norm_forward(
            OP,
            &self.budget,
            exec,
            input.shape(),
            dims,
            operands,
            training,
            momentum,
            eps,
        )
    }

    fn batch_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        saved_mean: &Tensor,
        saved_invstd: &Tensor,
        grad_output: &Tensor,
        training: bool,
    ) -> Result<AffineGrad, OjasError> {
        const OP: &str = "batch_norm_backward";
        let dims = batch_norm_backward_dims(
            input,
            weight,
            saved_mean,
            saved_invstd,
            grad_output,
            training,
        )?;
        let exec = self.exec();
        let operands = f32_operands(
            OP,
            exec,
            [input, weight, saved_mean, saved_invstd, grad_output],
        )?;
        cnn_ops::batch_norm_backward(
            OP,
            &self.budget,
            exec,
            input.shape(),
            dims,
            operands,
            training,
        )
    }

    fn interpolate_bilinear_forward(
        &self,
        input: &Tensor,
        out_size: [usize; 2],
        align_corners: bool,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "interpolate_bilinear_forward";
        let dims = interpolate_bilinear_forward_dims(input, out_size)?;
        let exec = self.exec();
        let [x] = f32_operands(OP, exec, [input])?;
        interpolate_bilinear_forward(OP, &self.budget, exec, dims, x, align_corners)
    }

    fn interpolate_bilinear_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        align_corners: bool,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "interpolate_bilinear_backward";
        let dims = interpolate_bilinear_backward_dims(input, grad_output)?;
        let exec = self.exec();
        // `input` is read for its shape only, but scanned as every operand is.
        let [_, dy] = f32_operands(OP, exec, [input, grad_output])?;
        interpolate_bilinear_backward(OP, &self.budget, exec, dims, dy, align_corners)
    }

    fn rope_interleaved_forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "rope_interleaved_forward";
        let dims = rope_interleaved_forward_dims(x, cos, sin)?;
        let exec = self.exec();
        if matches!(x.dtype(), DType::Bf16 | DType::F16) {
            return crate::bf16_ops::rope_interleaved_bf16(
                OP,
                &self.budget,
                exec,
                (x, cos, sin),
                dims,
                false,
            );
        }
        let [xs, c, s] = f32_operands(OP, exec, [x, cos, sin])?;
        rope_interleaved(OP, &self.budget, exec, dims, xs, c, s, false, x.shape())
    }

    fn rope_interleaved_backward(
        &self,
        grad_output: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "rope_interleaved_backward";
        let dims = rope_interleaved_backward_dims(grad_output, cos, sin)?;
        let exec = self.exec();
        if matches!(grad_output.dtype(), DType::Bf16 | DType::F16) {
            return crate::bf16_ops::rope_interleaved_bf16(
                OP,
                &self.budget,
                exec,
                (grad_output, cos, sin),
                dims,
                true,
            );
        }
        let [g, c, s] = f32_operands(OP, exec, [grad_output, cos, sin])?;
        rope_interleaved(
            OP,
            &self.budget,
            exec,
            dims,
            g,
            c,
            s,
            true,
            grad_output.shape(),
        )
    }

    fn layer_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "layer_norm_forward";
        let dims = layer_norm_forward_dims(input, weight, bias, eps)?;
        if input.dtype() == DType::Bf16 {
            return crate::bf16_ops::layer_norm_forward_bf16(
                OP,
                &self.budget,
                self.exec(),
                dims,
                input,
                weight,
                bias,
                eps,
            );
        }
        let [x, w, b] = f32_operands(OP, self.exec(), [input, weight, bias])?;
        layer_norm_forward(
            OP,
            &self.budget,
            self.exec(),
            x,
            w,
            b,
            dims,
            eps,
            input.shape(),
        )
    }

    fn layer_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<AffineGrad, OjasError> {
        const OP: &str = "layer_norm_backward";
        let dims = layer_norm_backward_dims(input, weight, bias, grad_output, eps)?;
        let exec = self.exec();
        if input.dtype() == DType::Bf16 {
            return crate::bf16_ops::layer_norm_backward_bf16(
                OP,
                &self.budget,
                exec,
                dims,
                input,
                weight,
                bias,
                grad_output,
                eps,
            );
        }
        // `bias` is read for its shape only, but scanned as every operand is.
        let [x, w, _, gy] = f32_operands(OP, exec, [input, weight, bias, grad_output])?;
        let shapes = [input.shape(), weight.shape(), bias.shape()];
        let [input, weight, bias] = fill_outs(OP, &self.budget, exec, shapes, |grads| {
            layer_norm_backward(OP, &self.budget, exec, [x, w, gy], dims, eps, grads)
        })?;
        Ok(AffineGrad {
            input,
            weight,
            bias,
        })
    }

    fn channel_layer_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<AffineGrad, OjasError> {
        const OP: &str = "channel_layer_norm_backward";
        let dims = channel_layer_norm_backward_dims(input, weight, bias, grad_output, eps)?;
        let exec = self.exec();
        let [x, w, _, gy] = f32_operands(OP, exec, [input, weight, bias, grad_output])?;
        let shapes = [input.shape(), weight.shape(), bias.shape()];
        let [input, weight, bias] = fill_outs(OP, &self.budget, exec, shapes, |grads| {
            channel_layer_norm_backward(OP, &self.budget, exec, [x, w, gy], dims, eps, grads)
        })?;
        Ok(AffineGrad {
            input,
            weight,
            bias,
        })
    }

    fn channel_layer_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "channel_layer_norm_forward";
        let dims = channel_layer_norm_forward_dims(input, weight, bias, eps)?;
        let [x, w, b] = f32_operands(OP, self.exec(), [input, weight, bias])?;
        channel_layer_norm_forward(
            OP,
            &self.budget,
            self.exec(),
            x,
            w,
            b,
            dims,
            eps,
            input.shape(),
        )
    }

    fn group_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        groups: usize,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "group_norm_forward";
        let dims = group_norm_forward_dims(input, weight, bias, groups, eps)?;
        let [x, w, b] = f32_operands(OP, self.exec(), [input, weight, bias])?;
        group_norm_forward(
            OP,
            &self.budget,
            self.exec(),
            x,
            w,
            b,
            dims,
            eps,
            input.shape(),
        )
    }

    fn group_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        grad_output: &Tensor,
        groups: usize,
        eps: f32,
    ) -> Result<AffineGrad, OjasError> {
        const OP: &str = "group_norm_backward";
        let dims = group_norm_backward_dims(input, weight, bias, grad_output, groups, eps)?;
        let exec = self.exec();
        // `bias` is read for its shape only, but scanned as every operand is.
        let [x, w, _, gy] = f32_operands(OP, exec, [input, weight, bias, grad_output])?;
        let shapes = [input.shape(), weight.shape(), bias.shape()];
        let [input, weight, bias] = fill_outs(OP, &self.budget, exec, shapes, |grads| {
            group_norm_backward(OP, &self.budget, exec, [x, w, gy], dims, eps, grads)
        })?;
        Ok(AffineGrad {
            input,
            weight,
            bias,
        })
    }

    fn linear_bias_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_bias_forward";
        let dims = linear_bias_forward_dims(input, weight, bias)?;
        let exec = self.exec();
        let wide = matmul_operands(OP, exec, &self.budget, [input, weight])?;
        let [x, w] = wide.each_ref().map(Wide::values);
        let [b] = f32_operands(OP, exec, [bias])?;
        fill_out(OP, &self.budget, exec, &dims.out_shape, |y| {
            linear_forward(OP, &self.budget, exec, x, w, &dims, y)?;
            add_row_bias(OP, y, b)
        })
    }

    fn linear_bias_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        grad_output: &Tensor,
    ) -> Result<AffineGrad, OjasError> {
        const OP: &str = "linear_bias_backward";
        let dims = linear_bias_backward_dims(input, weight, bias, grad_output)?;
        let (input, weight, bias) =
            self.linear_bwd(OP, &dims, input, weight, Some(bias), grad_output)?;
        let bias = bias.ok_or_else(|| OjasError::Backend {
            id: BackendId::Cpu,
            detail: "linear_bias_backward made no bias gradient".to_string(),
        })?;
        Ok(AffineGrad {
            input,
            weight,
            bias,
        })
    }

    fn cross_entropy_mean_forward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "cross_entropy_mean_forward";
        let dims = cross_entropy_mean_forward_dims(logits, targets)?;
        // Read in place; the gradient is not formed, so the 4-byte loss is
        // the only charge. The loss pass reads every logit and is the NaN
        // scan; a refusal before it scans first (validate.rs
        // `nonfinite_first`), so a NaN still outranks it.
        let exec = self.exec();
        let input = ce_input(OP, exec, logits, targets, dims, ignore_index)?;
        let loss = input.mean(OP, exec, None)?;
        alloc_f32(OP, &self.budget, &[loss], &[])
    }

    fn cross_entropy_mean_backward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "cross_entropy_mean_backward";
        let dims = cross_entropy_mean_backward_dims(logits, targets)?;
        // Read in place; the gradient is written once into its output
        // tensor, which is the only charge. As in the forward, the pass is
        // the NaN scan and an earlier refusal scans first.
        let exec = self.exec();
        let input = ce_input(OP, exec, logits, targets, dims, ignore_index)?;
        let len = product(OP, &[dims.rows, dims.vocab])?;
        let out = Scratch::<f32>::try_alloc(len, &self.budget)
            .map_err(|err| nonfinite_first(OP, exec, &[logits], err))?;
        cross_entropy_grad(OP, exec, input, out, logits.shape())
    }

    fn linear_cross_entropy_mean(
        &self,
        input: &Tensor,
        weight: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
        chunk: ojas_core::CeChunk,
        grads: ojas_core::CeGrads,
    ) -> Result<ojas_core::LinearCe, OjasError> {
        crate::fused_ce::linear_cross_entropy_mean(
            &self.budget,
            self.exec(),
            input,
            weight,
            targets,
            ignore_index,
            chunk,
            grads,
        )
    }

    fn cached_attention_forward(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        kv_len: usize,
        window: Option<usize>,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "cached_attention_forward";
        crate::kv::cached_attention_forward(
            OP,
            &self.budget,
            self.exec(),
            [q, k_cache, v_cache],
            kv_len,
            window,
        )
    }

    fn cached_attention_masked_forward(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        kv_len: usize,
        window: Option<usize>,
        mask: Option<&Tensor>,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "cached_attention_masked_forward";
        crate::kv::cached_attention_masked_forward(
            OP,
            &self.budget,
            self.exec(),
            [q, k_cache, v_cache],
            kv_len,
            window,
            mask,
        )
    }

    fn cached_attention_forward_with_bias(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        kv_len: usize,
        window: Option<usize>,
        bias: Option<&Tensor>,
        allow_neg_inf_bias: bool,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "cached_attention_forward_with_bias";
        crate::kv::cached_attention_forward_with_bias(
            OP,
            &self.budget,
            self.exec(),
            [q, k_cache, v_cache],
            kv_len,
            window,
            bias,
            allow_neg_inf_bias,
        )
    }

    fn kv_cache_write(&self, cache: &mut Tensor, src: &Tensor, at: usize) -> Result<(), OjasError> {
        crate::kv::kv_cache_write("kv_cache_write", cache, src, at)
    }

    fn paged_kv_write(
        &self,
        cache_pool: &mut Tensor,
        src: &Tensor,
        slot_mapping: &Tensor,
        block_size: usize,
        page_dtype: ojas_core::KvPageDType,
    ) -> Result<(), OjasError> {
        crate::kv::paged_kv_write(
            "paged_kv_write",
            cache_pool,
            src,
            slot_mapping,
            block_size,
            page_dtype,
        )
    }

    fn paged_kv_attention_forward(
        &self,
        q: &Tensor,
        k_pool: &Tensor,
        v_pool: &Tensor,
        block_tables: &Tensor,
        seq_lens: &Tensor,
        block_size: usize,
        page_dtype: ojas_core::KvPageDType,
        window: Option<usize>,
    ) -> Result<Tensor, OjasError> {
        crate::kv::paged_kv_attention_forward(
            "paged_kv_attention_forward",
            &self.budget,
            self.exec(),
            [q, k_pool, v_pool, block_tables, seq_lens],
            block_size,
            page_dtype,
            window,
        )
    }

    /// The arithmetic lives in `ojas_core::quant` (one owner, shared with the host oracle). The
    /// loop is elementwise with no reduction, so `Exact` and `Fast` and every thread count give
    /// the same bits.
    fn dequant_affine_bf16(
        &self,
        packed: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        spec: ojas_core::AffineSpec,
    ) -> Result<Tensor, OjasError> {
        ojas_core::dequantize_affine_bf16_tensors(packed, scales, biases, spec, &self.budget)
    }

    fn dequant_fp8_bf16(
        &self,
        data: &Tensor,
        scales: &Tensor,
        spec: ojas_core::Fp8Spec,
    ) -> Result<Tensor, OjasError> {
        ojas_core::dequantize_fp8_bf16_tensors(data, scales, spec, &self.budget)
    }

    fn paged_kv_cache_write(
        &self,
        cache_pool: &mut Tensor,
        src: &Tensor,
        slot_mapping: &Tensor,
    ) -> Result<(), OjasError> {
        crate::kv::paged_kv_cache_write("paged_kv_cache_write", cache_pool, src, slot_mapping)
    }

    fn paged_kv_copy_blocks(
        &self,
        cache_pool: &mut Tensor,
        block_mapping: &Tensor,
    ) -> Result<(), OjasError> {
        crate::kv::paged_kv_copy_blocks("paged_kv_copy_blocks", cache_pool, block_mapping)
    }

    fn paged_attention_forward(
        &self,
        q: &Tensor,
        k_pool: &Tensor,
        v_pool: &Tensor,
        block_tables: &Tensor,
        context_lens: &Tensor,
        query_offsets: &Tensor,
        window: Option<usize>,
    ) -> Result<Tensor, OjasError> {
        crate::kv::paged_attention_forward(
            "paged_attention_forward",
            &self.budget,
            q,
            k_pool,
            v_pool,
            block_tables,
            context_lens,
            query_offsets,
            window,
        )
    }

    fn linear_q_forward(
        &self,
        input: &Tensor,
        packed: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        spec: ojas_core::AffineSpec,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_q_forward";
        let dims = ojas_core::shapes::linear_q_forward_dims(input, packed, scales, biases, spec)?;
        if spec.group_size() != ojas_core::AFFINE_GROUP_SIZE {
            return crate::quant_sparse::linear_quant_forward_cpu(
                OP,
                &self.budget,
                input,
                packed,
                Some(scales),
                Some(biases),
                ojas_core::QuantScheme::Affine(spec),
                dims.affine.rows,
                dims.affine.cols,
            );
        }
        let exec = self.exec();
        let [x] = matmul_operands(OP, exec, &self.budget, [input])?;
        let packed_s = packed.u32_slice()?;
        let scales_s = scales.bf16_slice()?;
        let biases_s = biases.bf16_slice()?;
        fill_out(OP, &self.budget, exec, &dims.linear.out_shape, |y| {
            crate::linear_q::linear_q_forward(
                OP,
                exec,
                x.values(),
                packed_s,
                scales_s,
                biases_s,
                spec,
                &dims,
                y,
            )
        })
    }

    fn linear_quant_forward(
        &self,
        input: &Tensor,
        packed: &Tensor,
        scales: Option<&Tensor>,
        biases: Option<&Tensor>,
        scheme: ojas_core::QuantScheme,
        rows: usize,
        cols: usize,
    ) -> Result<Tensor, OjasError> {
        crate::quant_sparse::linear_quant_forward_cpu(
            "linear_quant_forward",
            &self.budget,
            input,
            packed,
            scales,
            biases,
            scheme,
            rows,
            cols,
        )
    }

    fn linear_q_backward_input(
        &self,
        input: &Tensor,
        packed: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        spec: ojas_core::AffineSpec,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_q_backward_input";
        let dims = ojas_core::shapes::linear_q_backward_input_dims(
            input,
            packed,
            scales,
            biases,
            spec,
            grad_output,
        )?;
        let exec = self.exec();
        scan_matmul_operand(OP, exec, input)?;
        let [gy] = matmul_operands(OP, exec, &self.budget, [grad_output])?;
        let packed_s = packed.u32_slice()?;
        let scales_s = scales.bf16_slice()?;
        let biases_s = biases.bf16_slice()?;
        fill_out(OP, &self.budget, exec, input.shape(), |grad_x| {
            crate::linear_q::linear_q_backward_input(
                OP,
                exec,
                gy.values(),
                packed_s,
                scales_s,
                biases_s,
                spec,
                &dims,
                grad_x,
            )
        })
    }

    fn mse_loss_forward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "mse_loss_forward";
        ojas_core::shapes::mse_loss_forward_dims(pred, target)?;
        let [p, t] = f32_operands(OP, self.exec(), [pred, target])?;
        crate::math_ops::mse_loss_forward(OP, &self.budget, p, t)
    }

    fn mse_loss_backward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "mse_loss_backward";
        ojas_core::shapes::mse_loss_backward_dims(pred, target)?;
        let [p, t] = f32_operands(OP, self.exec(), [pred, target])?;
        crate::math_ops::mse_loss_backward(OP, &self.budget, self.exec(), pred.shape(), p, t)
    }

    fn l1_loss_forward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "l1_loss_forward";
        ojas_core::shapes::l1_loss_forward_dims(pred, target)?;
        let [p, t] = f32_operands(OP, self.exec(), [pred, target])?;
        crate::math_ops::l1_loss_forward(OP, &self.budget, p, t)
    }

    fn l1_loss_backward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "l1_loss_backward";
        ojas_core::shapes::l1_loss_backward_dims(pred, target)?;
        let [p, t] = f32_operands(OP, self.exec(), [pred, target])?;
        crate::math_ops::l1_loss_backward(OP, &self.budget, self.exec(), pred.shape(), p, t)
    }

    fn huber_loss_forward(
        &self,
        pred: &Tensor,
        target: &Tensor,
        delta: f32,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "huber_loss_forward";
        ojas_core::shapes::huber_loss_forward_dims(pred, target, delta)?;
        let [p, t] = f32_operands(OP, self.exec(), [pred, target])?;
        crate::math_ops::huber_loss_forward(OP, &self.budget, p, t, delta)
    }

    fn huber_loss_backward(
        &self,
        pred: &Tensor,
        target: &Tensor,
        delta: f32,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "huber_loss_backward";
        ojas_core::shapes::huber_loss_backward_dims(pred, target, delta)?;
        let [p, t] = f32_operands(OP, self.exec(), [pred, target])?;
        crate::math_ops::huber_loss_backward(
            OP,
            &self.budget,
            self.exec(),
            pred.shape(),
            p,
            t,
            delta,
        )
    }

    fn matmul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "matmul_forward";
        let dims = ojas_core::shapes::matmul_forward_dims(a, b)?;
        let exec = self.exec();
        let wide = matmul_operands(OP, exec, &self.budget, [a, b])?;
        let [av, bv] = wide.each_ref().map(Wide::values);
        fill_out(OP, &self.budget, self.exec(), &dims.out_shape, |y| {
            crate::linalg::matmul_forward(OP, &self.budget, exec, av, bv, &dims, y)
        })
    }

    fn matmul_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "matmul_backward";
        let dims = ojas_core::shapes::matmul_backward_dims(a, b, grad_output)?;
        let exec = self.exec();
        let wide = matmul_operands(OP, exec, &self.budget, [a, b, grad_output])?;
        let ins = wide.each_ref().map(Wide::values);
        let shapes = [a.shape(), b.shape()];
        let [grad_a, grad_b] = fill_outs(OP, &self.budget, exec, shapes, |grads| {
            crate::linalg::matmul_backward(OP, &self.budget, exec, ins, &dims, grads)
        })?;
        Ok((grad_a, grad_b))
    }

    fn bce_loss_forward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "bce_loss_forward";
        ojas_core::shapes::bce_loss_forward_dims(pred, target)?;
        let [p, t] = f32_operands(OP, self.exec(), [pred, target])?;
        crate::math_ops::bce_loss_forward(OP, &self.budget, p, t)
    }

    fn bce_loss_backward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "bce_loss_backward";
        ojas_core::shapes::bce_loss_backward_dims(pred, target)?;
        let [p, t] = f32_operands(OP, self.exec(), [pred, target])?;
        crate::math_ops::bce_loss_backward(OP, &self.budget, self.exec(), pred.shape(), p, t)
    }

    fn bce_loss_with_opts_forward(
        &self,
        pred: &Tensor,
        target: &Tensor,
        opts: ojas_core::BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "bce_loss_with_opts_forward";
        ojas_core::shapes::bce_loss_with_opts_forward_dims(pred, target, opts)?;
        let exec = self.exec();
        let [p, t] = f32_operands(OP, exec, [pred, target])?;
        let pw = opts
            .pos_weight
            .map(|x| f32_operands(OP, exec, [x]).map(|[s]| s))
            .transpose()?;
        let w = opts
            .weight
            .map(|x| f32_operands(OP, exec, [x]).map(|[s]| s))
            .transpose()?;
        let m = opts
            .mask
            .map(|x| f32_operands(OP, exec, [x]).map(|[s]| s))
            .transpose()?;
        crate::math_ops::bce_loss_with_opts_forward(
            OP,
            &self.budget,
            pred.shape(),
            p,
            t,
            crate::math_ops::BceSlices {
                reduction: opts.reduction,
                pos_weight: pw,
                weight: w,
                mask: m,
            },
        )
    }

    fn bce_loss_with_opts_backward(
        &self,
        pred: &Tensor,
        target: &Tensor,
        grad_output: Option<&Tensor>,
        opts: ojas_core::BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "bce_loss_with_opts_backward";
        ojas_core::shapes::bce_loss_with_opts_backward_dims(pred, target, grad_output, opts)?;
        let exec = self.exec();
        let [p, t] = f32_operands(OP, exec, [pred, target])?;
        let go = grad_output
            .map(|x| f32_operands(OP, exec, [x]).map(|[s]| s))
            .transpose()?;
        let pw = opts
            .pos_weight
            .map(|x| f32_operands(OP, exec, [x]).map(|[s]| s))
            .transpose()?;
        let w = opts
            .weight
            .map(|x| f32_operands(OP, exec, [x]).map(|[s]| s))
            .transpose()?;
        let m = opts
            .mask
            .map(|x| f32_operands(OP, exec, [x]).map(|[s]| s))
            .transpose()?;
        crate::math_ops::bce_loss_with_opts_backward(
            OP,
            &self.budget,
            exec,
            pred.shape(),
            p,
            t,
            go,
            crate::math_ops::BceSlices {
                reduction: opts.reduction,
                pos_weight: pw,
                weight: w,
                mask: m,
            },
        )
    }

    fn bce_with_logits_forward(
        &self,
        logits: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "bce_with_logits_forward";
        ojas_core::shapes::bce_with_logits_forward_dims(logits, target)?;
        let [x, t] = f32_operands(OP, self.exec(), [logits, target])?;
        crate::math_ops::bce_with_logits_forward(OP, &self.budget, x, t)
    }

    fn bce_with_logits_backward(
        &self,
        logits: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "bce_with_logits_backward";
        ojas_core::shapes::bce_with_logits_backward_dims(logits, target)?;
        let [x, t] = f32_operands(OP, self.exec(), [logits, target])?;
        crate::math_ops::bce_with_logits_backward(
            OP,
            &self.budget,
            self.exec(),
            logits.shape(),
            x,
            t,
        )
    }

    fn bce_with_logits_with_opts_forward(
        &self,
        logits: &Tensor,
        target: &Tensor,
        opts: ojas_core::BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "bce_with_logits_with_opts_forward";
        ojas_core::shapes::bce_with_logits_with_opts_forward_dims(logits, target, opts)?;
        let exec = self.exec();
        let [x, t] = f32_operands(OP, exec, [logits, target])?;
        let pw = opts
            .pos_weight
            .map(|v| f32_operands(OP, exec, [v]).map(|[s]| s))
            .transpose()?;
        let w = opts
            .weight
            .map(|v| f32_operands(OP, exec, [v]).map(|[s]| s))
            .transpose()?;
        let m = opts
            .mask
            .map(|v| f32_operands(OP, exec, [v]).map(|[s]| s))
            .transpose()?;
        crate::math_ops::bce_with_logits_with_opts_forward(
            OP,
            &self.budget,
            logits.shape(),
            x,
            t,
            crate::math_ops::BceSlices {
                reduction: opts.reduction,
                pos_weight: pw,
                weight: w,
                mask: m,
            },
        )
    }

    fn bce_with_logits_with_opts_backward(
        &self,
        logits: &Tensor,
        target: &Tensor,
        grad_output: Option<&Tensor>,
        opts: ojas_core::BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "bce_with_logits_with_opts_backward";
        ojas_core::shapes::bce_with_logits_with_opts_backward_dims(
            logits,
            target,
            grad_output,
            opts,
        )?;
        let exec = self.exec();
        let [x, t] = f32_operands(OP, exec, [logits, target])?;
        let go = grad_output
            .map(|v| f32_operands(OP, exec, [v]).map(|[s]| s))
            .transpose()?;
        let pw = opts
            .pos_weight
            .map(|v| f32_operands(OP, exec, [v]).map(|[s]| s))
            .transpose()?;
        let w = opts
            .weight
            .map(|v| f32_operands(OP, exec, [v]).map(|[s]| s))
            .transpose()?;
        let m = opts
            .mask
            .map(|v| f32_operands(OP, exec, [v]).map(|[s]| s))
            .transpose()?;
        crate::math_ops::bce_with_logits_with_opts_backward(
            OP,
            &self.budget,
            exec,
            logits.shape(),
            x,
            t,
            go,
            crate::math_ops::BceSlices {
                reduction: opts.reduction,
                pos_weight: pw,
                weight: w,
                mask: m,
            },
        )
    }

    fn log_sigmoid_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "log_sigmoid_forward";
        ojas_core::shapes::log_sigmoid_forward_dims(input)?;
        let [x] = f32_operands(OP, self.exec(), [input])?;
        crate::math_ops::log_sigmoid_forward(OP, &self.budget, self.exec(), input.shape(), x)
    }

    fn log_sigmoid_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "log_sigmoid_backward";
        ojas_core::shapes::log_sigmoid_backward_dims(input, grad_output)?;
        let [x, g] = f32_operands(OP, self.exec(), [input, grad_output])?;
        crate::math_ops::log_sigmoid_backward(OP, &self.budget, self.exec(), input.shape(), x, g)
    }

    fn kl_div_forward(&self, log_probs: &Tensor, targets: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "kl_div_forward";
        ojas_core::shapes::kl_div_forward_dims(log_probs, targets)?;
        let [lp, q] = f32_operands(OP, self.exec(), [log_probs, targets])?;
        crate::math_ops::kl_div_forward(OP, &self.budget, lp, q)
    }

    fn kl_div_backward(&self, log_probs: &Tensor, targets: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "kl_div_backward";
        ojas_core::shapes::kl_div_backward_dims(log_probs, targets)?;
        let [_, q] = f32_operands(OP, self.exec(), [log_probs, targets])?;
        crate::math_ops::kl_div_backward(OP, &self.budget, self.exec(), log_probs.shape(), q)
    }

    fn nll_loss_forward(
        &self,
        log_probs: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "nll_loss_forward";
        let dims = ojas_core::shapes::nll_loss_forward_dims(log_probs, targets)?;
        let [lp] = f32_operands(OP, self.exec(), [log_probs])?;
        let t = u32_values(OP, targets)?;
        crate::math_ops::nll_loss_forward(OP, &self.budget, lp, t, dims, ignore_index)
    }

    fn nll_loss_backward(
        &self,
        log_probs: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "nll_loss_backward";
        let dims = ojas_core::shapes::nll_loss_backward_dims(log_probs, targets)?;
        let [_] = f32_operands(OP, self.exec(), [log_probs])?;
        let t = u32_values(OP, targets)?;
        crate::math_ops::nll_loss_backward(
            OP,
            &self.budget,
            self.exec(),
            log_probs.shape(),
            t,
            dims,
            ignore_index,
        )
    }
}

impl BackendOptim for CpuBackend {
    fn clip_grad_norm(&self, grads: &mut [Tensor], max_norm: f32) -> Result<f32, OjasError> {
        const OP: &str = "clip_grad_norm";
        clip_grad_norm_dims(grads)?;
        // Layouts in argument order, then the norm, read in place. The norm
        // pass is also the NaN scan (optim.rs `grad_norm`); a layout refusal
        // of gradient `i` first scans gradients `0..i`, so an earlier NaN
        // still outranks it, as checking each gradient in turn would.
        let mut parts = Vec::with_capacity(grads.len());
        for (i, grad) in grads.iter().enumerate() {
            match f32_values(OP, grad) {
                Ok(words) => parts.push(words),
                Err(err) => {
                    let refs: Vec<&Tensor> = grads[..i].iter().collect();
                    check_f32s(OP, self.exec(), &refs)?;
                    return Err(err);
                }
            }
        }
        let norm = grad_norm(OP, self.exec(), &parts)?;
        drop(parts);
        let scale = clip_scale(max_norm, norm)?;
        if scale < 1.0 {
            scale_in_place(self.exec(), grads, scale)?;
        }
        Ok(norm)
    }

    fn accumulate_grad(&self, acc: &mut Tensor, grad: &Tensor) -> Result<(), OjasError> {
        crate::accum::accumulate_grad("accumulate_grad", &self.budget, self.exec(), acc, grad)
    }

    fn scale_grad(&self, grad: &mut Tensor, scale: f32) -> Result<(), OjasError> {
        crate::accum::scale_grad("scale_grad", &self.budget, self.exec(), grad, scale)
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
        adamw_step_dims(param, grad, moment1, moment2)?;
        // Layouts in argument order; the update pass is the NaN scan
        // (optim.rs `adamw_in_place`), and every refusal before it scans
        // first. The config comes before any charge (shape contract D14).
        let exec = self.exec();
        let inputs = [&*param, grad, &*moment1, &*moment2];
        f32_layouts(OP, exec, &inputs)?;
        let coeffs =
            AdamCoeffs::new(config, step).map_err(|err| nonfinite_first(OP, exec, &inputs, err))?;
        adamw_in_place(OP, exec, param, grad, moment1, moment2, coeffs, 1.0)
    }

    fn adamw_step_scaled(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        moment1: &mut Tensor,
        moment2: &mut Tensor,
        step: u64,
        config: AdamWConfig,
        grad_scale: f32,
    ) -> Result<(), OjasError> {
        const OP: &str = "adamw_step_scaled";
        adamw_step_dims(param, grad, moment1, moment2)?;
        let exec = self.exec();
        let inputs = [&*param, grad, &*moment1, &*moment2];
        f32_layouts(OP, exec, &inputs)?;
        if !grad_scale.is_finite() {
            return Err(OjasError::NonFinite { op: OP });
        }
        let coeffs =
            AdamCoeffs::new(config, step).map_err(|err| nonfinite_first(OP, exec, &inputs, err))?;
        adamw_in_place(OP, exec, param, grad, moment1, moment2, coeffs, grad_scale)
    }

    fn adamw_step_batch(
        &self,
        entries: &mut [ojas_core::AdamWBatchEntry<'_>],
        step: u64,
        grad_scale: f32,
    ) -> Result<(), OjasError> {
        const OP: &str = "adamw_step_batch";
        adamw_step_batch_dims(entries, grad_scale)?;
        if entries.is_empty() {
            return Ok(());
        }
        let exec = self.exec();
        let mut coeffs = Vec::with_capacity(entries.len());
        for entry in entries.iter() {
            let inputs = [&*entry.param, entry.grad, &*entry.moment1, &*entry.moment2];
            f32_layouts(OP, exec, &inputs)?;
            let c = AdamCoeffs::new(entry.config, step)
                .map_err(|err| nonfinite_first(OP, exec, &inputs, err))?;
            coeffs.push(c);
        }
        adamw_batch_in_place(OP, exec, entries, &coeffs, grad_scale)
    }

    fn check_grads_finite(&self, grads: &[&Tensor], max_abs: Option<f32>) -> Result<(), OjasError> {
        const OP: &str = "check_grads_finite";
        check_grads_finite_dims(grads, max_abs)?;
        if grads.is_empty() {
            return Ok(());
        }
        let exec = self.exec();
        f32_layouts(OP, exec, grads)?;
        check_grads_finite_host(OP, exec, grads, max_abs)
    }

    fn sgd_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        momentum_buf: Option<&mut Tensor>,
        step: u64,
        config: ojas_core::SgdConfig,
    ) -> Result<(), OjasError> {
        const OP: &str = "sgd_step";
        ojas_core::shapes::sgd_step_dims(param, grad, momentum_buf.as_deref())?;
        let exec = self.exec();
        if let Some(buf) = momentum_buf.as_deref() {
            f32_layouts(OP, exec, &[&*param, grad, buf])?;
        } else {
            f32_layouts(OP, exec, &[&*param, grad])?;
        }
        crate::optim::sgd_in_place(OP, exec, param, grad, momentum_buf, step, config)
    }

    fn adam_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        moment1: &mut Tensor,
        moment2: &mut Tensor,
        step: u64,
        config: ojas_core::AdamConfig,
    ) -> Result<(), OjasError> {
        const OP: &str = "adam_step";
        ojas_core::shapes::adam_step_dims(param, grad, moment1, moment2)?;
        let exec = self.exec();
        f32_layouts(OP, exec, &[&*param, grad, &*moment1, &*moment2])?;
        crate::optim::adam_in_place(OP, exec, param, grad, moment1, moment2, step, config, 1.0)
    }

    fn adam_step_batch(
        &self,
        entries: &mut [ojas_core::AdamBatchEntry<'_>],
        step: u64,
        grad_scale: f32,
    ) -> Result<(), OjasError> {
        const OP: &str = "adam_step_batch";
        ojas_core::shapes::adam_step_batch_dims(entries, grad_scale)?;
        let exec = self.exec();
        for e in entries.iter() {
            f32_layouts(OP, exec, &[e.param, e.grad, e.moment1, e.moment2])?;
            ojas_core::backend_contract::check_adam(e.config, step)?;
        }
        for e in entries.iter_mut() {
            crate::optim::adam_in_place(
                OP, exec, e.param, e.grad, e.moment1, e.moment2, step, e.config, grad_scale,
            )?;
        }
        Ok(())
    }

    fn rmsprop_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        square_avg: &mut Tensor,
        momentum_buf: Option<&mut Tensor>,
        grad_avg: Option<&mut Tensor>,
        config: ojas_core::RmspropConfig,
    ) -> Result<(), OjasError> {
        const OP: &str = "rmsprop_step";
        ojas_core::shapes::rmsprop_step_dims(
            param,
            grad,
            square_avg,
            momentum_buf.as_deref(),
            grad_avg.as_deref(),
        )?;
        let exec = self.exec();
        let mut inputs: Vec<&Tensor> = vec![&*param, grad, &*square_avg];
        if let Some(buf) = momentum_buf.as_deref() {
            inputs.push(buf);
        }
        if let Some(ga) = grad_avg.as_deref() {
            inputs.push(ga);
        }
        f32_layouts(OP, exec, &inputs)?;
        crate::optim::rmsprop_in_place(
            OP,
            exec,
            param,
            grad,
            square_avg,
            momentum_buf,
            grad_avg,
            config,
            1.0,
        )
    }

    fn rmsprop_step_batch(
        &self,
        entries: &mut [ojas_core::RMSpropBatchEntry<'_>],
        grad_scale: f32,
    ) -> Result<(), OjasError> {
        const OP: &str = "rmsprop_step_batch";
        ojas_core::shapes::rmsprop_step_batch_dims(entries, grad_scale)?;
        let exec = self.exec();
        for e in entries.iter() {
            ojas_core::backend_contract::check_rmsprop(
                e.config,
                e.momentum_buf.is_some(),
                e.grad_avg.is_some(),
            )?;
        }
        for e in entries.iter_mut() {
            crate::optim::rmsprop_in_place(
                OP,
                exec,
                e.param,
                e.grad,
                e.square_avg,
                e.momentum_buf.as_deref_mut(),
                e.grad_avg.as_deref_mut(),
                e.config,
                grad_scale,
            )?;
        }
        Ok(())
    }

    fn adagrad_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        state_sum: &mut Tensor,
        step: u64,
        config: ojas_core::AdagradConfig,
    ) -> Result<(), OjasError> {
        const OP: &str = "adagrad_step";
        ojas_core::shapes::adagrad_step_dims(param, grad, state_sum)?;
        let exec = self.exec();
        f32_layouts(OP, exec, &[&*param, grad, &*state_sum])?;
        crate::optim::adagrad_in_place(OP, exec, param, grad, state_sum, step, config, 1.0)
    }

    fn adagrad_step_batch(
        &self,
        entries: &mut [ojas_core::AdagradBatchEntry<'_>],
        step: u64,
        grad_scale: f32,
    ) -> Result<(), OjasError> {
        const OP: &str = "adagrad_step_batch";
        ojas_core::shapes::adagrad_step_batch_dims(entries, grad_scale)?;
        let exec = self.exec();
        for e in entries.iter() {
            f32_layouts(OP, exec, &[e.param, e.grad, e.state_sum])?;
            ojas_core::backend_contract::check_adagrad(e.config, step)?;
        }
        for e in entries.iter_mut() {
            crate::optim::adagrad_in_place(
                OP,
                exec,
                e.param,
                e.grad,
                e.state_sum,
                step,
                e.config,
                grad_scale,
            )?;
        }
        Ok(())
    }

    fn grad_scaler_unscale_check(
        &self,
        grads: &mut [Tensor],
        inv_scale: f32,
    ) -> Result<bool, OjasError> {
        const OP: &str = "grad_scaler_unscale_check";
        ojas_core::shapes::grad_scaler_unscale_check_dims(grads, inv_scale)?;
        crate::optim::grad_scaler_unscale_check_in_place(OP, self.exec(), grads, inv_scale)
    }

    fn muon_ns5_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        momentum: &mut Tensor,
        config: MuonNs5Config,
    ) -> Result<(), OjasError> {
        const OP: &str = "muon_ns5_step";
        let MuonDims { rows, cols } = muon_ns5_step_dims(param, grad, momentum)?;
        check_f32s(OP, self.exec(), &[param, grad, momentum])?;
        // The config before any charge (shape contract D14).
        check_muon(config)?;
        let len = product(OP, &[rows, cols])?;
        // The operands are read in place; this covers what `muon_ns5`
        // builds, Newton-Schulz and its GEMMs included (optim.rs
        // `muon_scratch`).
        let _guard = headroom(OP, &self.budget, self.muon_headroom(OP, rows, cols)?)?;
        // Both targets are proven writable before anything is computed, so
        // a refusal leaves them unchanged; `muon_ns5` borrows all three
        // and its new values are written once it returns.
        param.ensure_writable_f32(len)?;
        momentum.ensure_writable_f32(len)?;
        let (new_p, new_m) = muon_ns5(
            self.exec(),
            f32_values(OP, param)?,
            f32_values(OP, grad)?,
            f32_values(OP, momentum)?,
            rows,
            cols,
            config,
        )?;
        if let Some(new_p) = new_p {
            param.write_f32(&new_p)?;
        }
        momentum.write_f32(&new_m)?;
        Ok(())
    }
}

#[cfg(test)]
mod adamw_batch_tests {
    use super::*;
    use ojas_core::{AdamWBatchEntry, BackendOptim};

    fn bits(t: &Tensor) -> Vec<u32> {
        t.to_f32_vec()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect()
    }

    #[test]
    fn adamw_step_batch_matches_single_tensor_bit_for_bit() {
        let budget = Budget::new(1 << 24);
        let cpu = CpuBackend::new(budget.clone());
        let shapes: [&[usize]; 3] = [&[3, 4], &[7], &[2, 2, 3]];
        let configs = [
            AdamWConfig::nanolab(1e-2, 0.01),
            AdamWConfig::nanolab(5e-3, 0.0),
            AdamWConfig {
                lr: 2e-3,
                beta1: 0.85,
                beta2: 0.99,
                eps: 1e-6,
                weight_decay: 0.05,
                grad_scale: 1.0,
            },
        ];
        for grad_scale in [1.0f32, 0.375f32] {
            let mut bp = Vec::new();
            let mut bm1 = Vec::new();
            let mut bm2 = Vec::new();
            let mut sp = Vec::new();
            let mut sm1 = Vec::new();
            let mut sm2 = Vec::new();
            let mut grads = Vec::new();
            for (i, shape) in shapes.iter().enumerate() {
                let n: usize = shape.iter().product();
                let pv: Vec<f32> = (0..n).map(|k| ((k + i * 3) as f32 - 4.0) * 0.1).collect();
                let gv: Vec<f32> = (0..n).map(|k| ((k * 5 + i) as f32 - 3.0) * 0.25).collect();
                let m1v: Vec<f32> = (0..n).map(|k| (k as f32) * 0.01).collect();
                let m2v: Vec<f32> = (0..n).map(|k| ((k + 1) as f32) * 0.001).collect();
                bp.push(Tensor::from_f32(&pv, shape, &budget).unwrap());
                bm1.push(Tensor::from_f32(&m1v, shape, &budget).unwrap());
                bm2.push(Tensor::from_f32(&m2v, shape, &budget).unwrap());
                sp.push(Tensor::from_f32(&pv, shape, &budget).unwrap());
                sm1.push(Tensor::from_f32(&m1v, shape, &budget).unwrap());
                sm2.push(Tensor::from_f32(&m2v, shape, &budget).unwrap());
                grads.push(Tensor::from_f32(&gv, shape, &budget).unwrap());
            }
            let grads_before: Vec<Vec<u32>> = grads.iter().map(bits).collect();

            let mut entries: Vec<AdamWBatchEntry<'_>> = bp
                .iter_mut()
                .zip(bm1.iter_mut())
                .zip(bm2.iter_mut())
                .zip(grads.iter())
                .zip(configs.iter())
                .map(|((((p, m1), m2), g), &cfg)| AdamWBatchEntry {
                    param: p,
                    grad: g,
                    moment1: m1,
                    moment2: m2,
                    config: cfg,
                })
                .collect();
            cpu.adamw_step_batch(&mut entries, 2, grad_scale).unwrap();

            for i in 0..shapes.len() {
                let mut g = grads[i].clone();
                if grad_scale != 1.0 {
                    cpu.scale_grad(&mut g, grad_scale).unwrap();
                }
                cpu.adamw_step(&mut sp[i], &g, &mut sm1[i], &mut sm2[i], 2, configs[i])
                    .unwrap();
                assert_eq!(bits(&bp[i]), bits(&sp[i]), "param {i} scale {grad_scale}");
                assert_eq!(bits(&bm1[i]), bits(&sm1[i]), "m1 {i} scale {grad_scale}");
                assert_eq!(bits(&bm2[i]), bits(&sm2[i]), "m2 {i} scale {grad_scale}");
                assert_eq!(
                    bits(&grads[i]),
                    grads_before[i],
                    "grad {i} must not be mutated"
                );
            }
        }
    }

    #[test]
    fn check_grads_finite_enforces_finiteness_and_max_abs_boundary() {
        let budget = Budget::new(1 << 20);
        let cpu = CpuBackend::with_threads(budget.clone(), 1).unwrap();
        let limit = 1e15f32;

        // Empty slice succeeds.
        cpu.check_grads_finite(&[], Some(limit)).unwrap();

        // Exactly at +limit and -limit passes (|v| <= max_abs).
        let at_limit = Tensor::from_f32(&[0.0, limit, -limit, 1.0], &[4], &budget).unwrap();
        cpu.check_grads_finite(&[&at_limit], Some(limit)).unwrap();
        cpu.check_grads_finite(&[&at_limit], None).unwrap();

        // Strictly above limit (both positive and negative) fails when max_abs is Some, passes when None.
        let over_pos = Tensor::from_f32(&[0.0, limit * 1.001], &[2], &budget).unwrap();
        let over_neg = Tensor::from_f32(&[0.0, -limit * 1.001], &[2], &budget).unwrap();
        assert!(matches!(
            cpu.check_grads_finite(&[&at_limit, &over_pos], Some(limit)),
            Err(OjasError::NonFinite {
                op: "check_grads_finite"
            })
        ));
        assert!(matches!(
            cpu.check_grads_finite(&[&at_limit, &over_neg], Some(limit)),
            Err(OjasError::NonFinite {
                op: "check_grads_finite"
            })
        ));
        cpu.check_grads_finite(&[&over_pos, &over_neg], None)
            .unwrap();

        // Non-finite values always fail regardless of max_abs.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let poisoned = Tensor::from_f32(&[1.0, bad], &[2], &budget).unwrap();
            for bound in [None, Some(limit)] {
                assert!(matches!(
                    cpu.check_grads_finite(&[&at_limit, &poisoned], bound),
                    Err(OjasError::NonFinite {
                        op: "check_grads_finite"
                    })
                ));
            }
        }
    }

    #[test]
    fn adamw_step_batch_rolls_back_all_entries_on_non_finite_later_entry() {
        let budget = Budget::new(1 << 20);
        let cpu = CpuBackend::with_threads(budget.clone(), 1)
            .unwrap()
            .with_numerics(Numerics::Exact);
        let bits = |t: &Tensor| -> Vec<u32> {
            t.to_f32_vec()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect()
        };

        let mut p0 = Tensor::from_f32(&[1.0, -2.0, 0.5, 3.0], &[2, 2], &budget).unwrap();
        let mut m1_0 = Tensor::from_f32(&[0.1, 0.2, 0.3, 0.4], &[2, 2], &budget).unwrap();
        let mut m2_0 = Tensor::from_f32(&[0.01, 0.02, 0.03, 0.04], &[2, 2], &budget).unwrap();
        let g0 = Tensor::from_f32(&[0.25, -0.5, 0.75, -1.0], &[2, 2], &budget).unwrap();

        let mut p1 = Tensor::from_f32(&[-1.0, 2.0, -0.5, 4.0], &[4], &budget).unwrap();
        let mut m1_1 = Tensor::from_f32(&[0.05, 0.1, 0.15, 0.2], &[4], &budget).unwrap();
        let mut m2_1 = Tensor::from_f32(&[0.005, 0.01, 0.015, 0.02], &[4], &budget).unwrap();

        let snap = (
            bits(&p0),
            bits(&m1_0),
            bits(&m2_0),
            bits(&p1),
            bits(&m1_1),
            bits(&m2_1),
        );

        let cfg = AdamWConfig::nanolab(1e-2, 1e-2);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let bad_g1 = Tensor::from_f32(&[0.1, 0.2, bad, 0.4], &[4], &budget).unwrap();
            let mut entries = [
                AdamWBatchEntry {
                    param: &mut p0,
                    grad: &g0,
                    moment1: &mut m1_0,
                    moment2: &mut m2_0,
                    config: cfg,
                },
                AdamWBatchEntry {
                    param: &mut p1,
                    grad: &bad_g1,
                    moment1: &mut m1_1,
                    moment2: &mut m2_1,
                    config: cfg,
                },
            ];
            let err = cpu.adamw_step_batch(&mut entries, 1, 1.0).unwrap_err();
            assert!(
                matches!(err, OjasError::NonFinite { .. }),
                "expected NonFinite for bad={bad}, got {err:?}"
            );
            assert_eq!(bits(&p0), snap.0, "p0 mutated on bad={bad}");
            assert_eq!(bits(&m1_0), snap.1, "m1_0 mutated on bad={bad}");
            assert_eq!(bits(&m2_0), snap.2, "m2_0 mutated on bad={bad}");
            assert_eq!(bits(&p1), snap.3, "p1 mutated on bad={bad}");
            assert_eq!(bits(&m1_1), snap.4, "m1_1 mutated on bad={bad}");
            assert_eq!(bits(&m2_1), snap.5, "m2_1 mutated on bad={bad}");
        }
    }
}
