//! [`ojas_core::BackendModule::attention_backward`] on Metal: the general tiled
//! backward (`attn_gen_bwd.metal`, run by `Worker::attn_gen_bwd`).
//!
//! Bidirectional or causal attention with a window, a query length that
//! differs from the key length, an additive score bias with its gradient,
//! per-batch key lengths and grouped-query heads, at head dims through
//! `METAL_MAX_HEAD_DIM` (512, via two 256-dim head slices in the shader). The only scratch is each query row's
//! `Dr = dO . O`, `B * H * Tq` values; grouped-query gradients are summed in
//! place onto their KV head, in increasing query-head order, and a bias that
//! broadcasts is summed in a fixed order, so a result repeats bit for bit.
//! The operand rules, the dtype rules and the refusals are the validator's
//! ([`attention_backward_dims`]); the device limits are this backend's.

use ojas_core::backend_contract::attention_scale;
use ojas_core::shapes::attention_backward_dims;
use ojas_core::AttentionGrad;

use super::*;
use crate::link::AttnBwdGeom;

/// The launch of a validated call: the forward's geometry `attn` plus the
/// score scale, the symmetric radius band and the dead-row rule.
fn bwd_geom(
    op: &'static str,
    attn: AttnGeom,
    dims: &AttentionDims,
    opts: &AttentionOpts<'_>,
    bias_grad: bool,
) -> Res<AttnBwdGeom> {
    Ok(AttnBwdGeom {
        attn,
        scale: attention_scale(attn.d, opts.scale)?,
        radius: dims.radius.map_or(Ok(0), |r| u32_dim(op, r))?,
        dead_rows: dims.key_lens && dims.q_len == dims.kv_len,
        bias_grad,
        allow_neg_inf_bias: dims.allow_neg_inf_bias,
    })
}

impl MetalBackend {
    /// The gradients of `attention_forward_saving` from its `output` and
    /// `lse`, with the bias gradient when `bias_grad` asks for it.
    ///
    /// A device without TensorOps refuses: the forward has scalar fallbacks,
    /// this backward is matrix-unit code only, and a refusal is the only
    /// honest answer there (never a host computation).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attn_backward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        output: &Tensor,
        lse: &Tensor,
        grad_output: &Tensor,
        opts: AttentionOpts<'_>,
        bias_grad: bool,
    ) -> Res<AttentionGrad> {
        const OP: &str = "attention_backward";
        let dims = attention_backward_dims(q, k, v, output, lse, grad_output, &opts, bias_grad)?;
        self.refuse_bf16_attention_backward(OP)?;
        // The head-dim cap is the same on every device, so it is checked
        // before the device-dependent TensorOps refusal.
        let mut geom = attn_launch(OP, &dims, true)?;
        if !self.link.has_tensorops() {
            return Err(OjasError::Unsupported {
                op: OP,
                detail: "Metal's attention backward runs on the TensorOps matrix units, which \
                         this device lacks"
                    .to_string(),
            });
        }
        let bf16_native = self.attn_bf16_native();
        geom.bf16_native = bf16_native;
        // The log-sum-exp stays F32 (the validator refuses a Bf16 one).
        let (qt, qa) = self.attn_operand(OP, q, bf16_native)?;
        let (kt, ka) = self.attn_operand(OP, k, bf16_native)?;
        let (vt, va) = self.attn_operand(OP, v, bf16_native)?;
        let output = self.widened(output)?;
        let (_gt, ga) = self.attn_operand(OP, grad_output, bf16_native)?;
        let bias = opts.bias.map(|b| self.widened(b)).transpose()?;
        let args = [qa, ka, va, self.f32(OP, &output)?, self.f32(OP, lse)?, ga];
        let bias_arg = bias.as_ref().map(|b| self.f32(OP, b)).transpose()?;
        let lens = opts
            .key_lens
            .map(|l| self.arg(OP, l, DType::U32))
            .transpose()?;
        let mask = opts
            .mask
            .map(|m| self.arg(OP, m, DType::Bool))
            .transpose()?;
        let geom = bwd_geom(OP, geom, &dims, &opts, bias_grad)?;
        let scratch = product(OP, lse_shape(qt.shape()))?;
        let mut shapes: Vec<&[usize]> = vec![qt.shape(), kt.shape(), vt.shape()];
        if let (true, Some(b)) = (bias_grad, bias.as_ref()) {
            shapes.push(b.shape());
        }
        let cmd = Cmd::AttnBwd {
            op: OP,
            args,
            bias: bias_arg,
            lens,
            mask,
            geom,
        };
        // The guard read the flag as off; the command carries that, not a re-read.
        let mut out = self
            .outputs_with(OP, &shapes, scratch, cmd, false)?
            .into_iter();
        match (out.next(), out.next(), out.next()) {
            (Some(q), Some(k), Some(v)) => Ok(AttentionGrad {
                q,
                k,
                v,
                bias: out.next(),
            }),
            _ => Err(metal_err(format!("{OP}: missing outputs"))),
        }
    }
}
