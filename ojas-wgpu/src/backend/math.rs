//! Generated elementwise math, dropout, and regression loss ops on [`WgpuBackend`].
//!
//! All 20 ops dispatch kernels emitted by `ojas-kernelgen` into
//! `ojas-kernels/src/wgsl/generated_math.wgsl` (`WgslModule::GeneratedMath`).

use ojas_core::shapes::{
    bce_loss_backward_dims, bce_loss_forward_dims, bce_loss_with_opts_backward_dims,
    bce_loss_with_opts_forward_dims, bce_with_logits_backward_dims, bce_with_logits_forward_dims,
    bce_with_logits_with_opts_backward_dims, bce_with_logits_with_opts_forward_dims,
    div_backward_dims, div_forward_dims, dropout_backward_dims, dropout_forward_dims,
    exp_backward_dims, exp_forward_dims, huber_loss_backward_dims, huber_loss_forward_dims,
    kl_div_backward_dims, kl_div_forward_dims, l1_loss_backward_dims, l1_loss_forward_dims,
    log_backward_dims, log_forward_dims, log_sigmoid_backward_dims, log_sigmoid_forward_dims,
    log_softmax_backward_dims, log_softmax_forward_dims, mse_loss_backward_dims,
    mse_loss_forward_dims, nll_loss_backward_dims, nll_loss_forward_dims, pow_backward_dims,
    pow_forward_dims, softplus_backward_dims, softplus_forward_dims, sqrt_backward_dims,
    sqrt_forward_dims, strided_unary_dims, sub_backward_dims, sub_forward_dims,
};
use ojas_core::{mix_seed_stream, BceOpts, DType, LossReduction, OjasError, Tensor};
use ojas_kernels::WgslModule;

use super::math_ops::{BIN_DIV, BIN_SUB, UNARY_EXP, UNARY_LOG, UNARY_POW, UNARY_SQRT};

use super::{
    bind, k, shape, u, Kernel, Op, WgpuBackend, BCE_B, BCE_F, BCE_OPTS_B, BCE_OPTS_F, BWL_B, BWL_F,
    BWL_OPTS_B, BWL_OPTS_F, DIV_B, DIV_F, DROPOUT_B, DROPOUT_F, EXP_B, EXP_F, HUBER_B, HUBER_F,
    KL_B, KL_F, L1_B, L1_F, LOG_B, LOG_F, LOG_SIGMOID_B, LOG_SIGMOID_F, LOG_SOFTMAX_B,
    LOG_SOFTMAX_F, MSE_B, MSE_F, NLL_B, NLL_F, POW_B, POW_F, SOFTPLUS_B, SOFTPLUS_F, SQRT_B,
    SQRT_F, SUB_B, SUB_F,
};
use crate::context::{Slot::R, Slot::W};

const GEN_CHUNK: usize = 4096;

const GEN_SUB_FWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_sub_fwd",
    &[R(2), R(3), W(5)],
);
const GEN_SUB_BWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_sub_bwd",
    &[R(2), R(3), R(4), W(5), W(6)],
);
const GEN_DIV_FWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_div_fwd",
    &[R(2), R(3), W(5)],
);
const GEN_DIV_BWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_div_bwd",
    &[R(2), R(3), R(4), W(5), W(6)],
);
const GEN_POW_FWD: Kernel = k(WgslModule::GeneratedMath, "gen_pow_fwd", &[R(2), W(5)]);
const GEN_POW_BWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_pow_bwd",
    &[R(2), R(3), W(5)],
);
const GEN_SQRT_FWD: Kernel = k(WgslModule::GeneratedMath, "gen_sqrt_fwd", &[R(2), W(5)]);
const GEN_SQRT_BWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_sqrt_bwd",
    &[R(2), R(3), W(5)],
);
const GEN_EXP_FWD: Kernel = k(WgslModule::GeneratedMath, "gen_exp_fwd", &[R(2), W(5)]);
const GEN_EXP_BWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_exp_bwd",
    &[R(2), R(3), W(5)],
);
const GEN_LOG_FWD: Kernel = k(WgslModule::GeneratedMath, "gen_log_fwd", &[R(2), W(5)]);
const GEN_LOG_BWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_log_bwd",
    &[R(2), R(3), W(5)],
);
const GEN_SOFTPLUS_FWD: Kernel = k(WgslModule::GeneratedMath, "gen_softplus_fwd", &[R(2), W(5)]);
const GEN_SOFTPLUS_BWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_softplus_bwd",
    &[R(2), R(3), W(5)],
);
const GEN_DROPOUT_FWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_dropout_fwd",
    &[R(2), W(5), W(6)],
);
const GEN_DROPOUT_BWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_dropout_bwd",
    &[R(2), R(3), W(5)],
);
const GEN_MSE_PARTIAL: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_mse_loss_fwd_partial",
    &[R(2), R(3), R(4), W(5)],
);
const GEN_MSE_BWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_mse_loss_bwd",
    &[R(2), R(3), W(5)],
);
const GEN_L1_PARTIAL: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_l1_loss_fwd_partial",
    &[R(2), R(3), R(4), W(5)],
);
const GEN_L1_BWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_l1_loss_bwd",
    &[R(2), R(3), W(5)],
);
const GEN_HUBER_PARTIAL: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_huber_loss_fwd_partial",
    &[R(2), R(3), R(4), W(5)],
);
const GEN_HUBER_BWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_huber_loss_bwd",
    &[R(2), R(3), W(5)],
);
const GEN_DIFF_MAX_PARTIAL: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_diff_max_partial",
    &[R(2), R(3), W(5)],
);
const GEN_DIFF_MAX_FINISH: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_diff_max_finish",
    &[R(2), W(5)],
);
const GEN_REDUCE_MAX_SCALED_FINISH: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_reduce_max_scaled_finish",
    &[R(2), R(3), W(5)],
);
const GEN_REDUCE_MEAN_FINISH: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_reduce_mean_finish",
    &[R(11), W(5)],
);
const GEN_REDUCE_MASKED_FINISH: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_reduce_masked_finish",
    &[R(11), R(7), W(5)],
);
const GEN_MASK_COUNT_PARTIAL: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_mask_count_partial",
    &[R(2), W(13)],
);
const GEN_MASK_SCALE_FINISH: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_mask_scale_finish",
    &[R(7), R(3), W(5)],
);
const GEN_BCE_PARTIAL: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_bce_loss_fwd_partial",
    &[R(2), R(3), W(12)],
);
const GEN_BCE_BWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_bce_loss_bwd",
    &[R(2), R(3), W(5)],
);
const GEN_BCE_OPTS_FWD_PARTIAL: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_bce_loss_opts_fwd_partial",
    &[R(2), R(3), R(4), R(8), R(9), W(12), W(13)],
);
const GEN_BCE_OPTS_FWD_ELEM: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_bce_loss_opts_fwd_elem",
    &[R(2), R(3), R(4), R(8), R(9), W(5)],
);
const GEN_BCE_OPTS_BWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_bce_loss_opts_bwd",
    &[R(2), R(3), R(4), R(8), R(9), R(10), W(5)],
);
const GEN_BWL_PARTIAL: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_bce_with_logits_fwd_partial",
    &[R(2), R(3), W(12)],
);
const GEN_BWL_BWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_bce_with_logits_bwd",
    &[R(2), R(3), W(5)],
);
const GEN_BWL_OPTS_FWD_PARTIAL: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_bce_with_logits_opts_fwd_partial",
    &[R(2), R(3), R(4), R(8), R(9), W(12), W(13)],
);
const GEN_BWL_OPTS_FWD_ELEM: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_bce_with_logits_opts_fwd_elem",
    &[R(2), R(3), R(4), R(8), R(9), W(5)],
);
const GEN_BWL_OPTS_BWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_bce_with_logits_opts_bwd",
    &[R(2), R(3), R(4), R(8), R(9), R(10), W(5)],
);
const GEN_KL_PARTIAL: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_kl_div_fwd_partial",
    &[R(2), R(3), W(12)],
);
const GEN_KL_BWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_kl_div_bwd",
    &[R(2), R(3), W(5)],
);
const GEN_LOG_SOFTMAX_FWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_log_softmax_fwd",
    &[R(2), W(5)],
);
const GEN_LOG_SOFTMAX_BWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_log_softmax_bwd",
    &[R(2), R(3), W(5)],
);
const GEN_NLL_PARTIAL: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_nll_loss_fwd_partial",
    &[R(2), R(7), W(12)],
);
const GEN_NLL_BWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_nll_loss_bwd",
    &[R(2), R(7), W(5)],
);

const LOG_SIGMOID_FWD_K: Kernel = k(WgslModule::Loss, "log_sigmoid_fwd", &[R(2), W(6)]);
const LOG_SIGMOID_BWD_K: Kernel = k(WgslModule::Loss, "log_sigmoid_bwd", &[R(2), R(7), W(6)]);

impl WgpuBackend {
    fn regression_loss_reduce(
        &self,
        op: Op,
        partial_kernel: &Kernel,
        pred: &Tensor,
        target: &Tensor,
        extra: &[u32],
    ) -> Result<Tensor, OjasError> {
        let pv = self.placed(op, pred)?;
        let tv = self.placed(op, target)?;
        let n = pv.elems;
        let chunks = n.div_ceil(GEN_CHUNK);
        let grid = self.groups(chunks)?;
        let (out_t, out_b) = self.out(op, &[1])?;
        let mut job = self.job(op);
        let pb = bind(op, &mut job, &pv)?;
        let tb = bind(op, &mut job, &tv)?;
        let part = job.scratch((chunks as u64) * 8)?;
        let n_u32 = u(op, n)?;
        let mut words = vec![n_u32];
        words.extend_from_slice(extra);
        job.dispatch(partial_kernel, &words, &[&pb, &tb, &part], grid)?;
        job.dispatch(
            &GEN_REDUCE_MEAN_FINISH,
            &[u(op, chunks)?, n_u32],
            &[&part, &out_b],
            (1, 1, 1),
        )?;
        job.commit()?;
        Ok(out_t)
    }

    fn max_scaled_loss_reduce(
        &self,
        op: Op,
        partial_kernel: &Kernel,
        loss_kind: u32,
        pred: &Tensor,
        target: &Tensor,
        delta: Option<f32>,
    ) -> Result<Tensor, OjasError> {
        let pv = self.placed(op, pred)?;
        let tv = self.placed(op, target)?;
        let n = pv.elems;
        let chunks = n.div_ceil(GEN_CHUNK);
        let grid = self.groups(chunks)?;
        let (out_t, out_b) = self.out(op, &[1])?;
        let mut job = self.job(op);
        let pb = bind(op, &mut job, &pv)?;
        let tb = bind(op, &mut job, &tv)?;
        let part = job.scratch((chunks as u64) * 4)?;
        let max_buf = job.scratch(4)?;
        let n_u32 = u(op, n)?;
        let chunks_u32 = u(op, chunks)?;
        job.dispatch(&GEN_DIFF_MAX_PARTIAL, &[n_u32], &[&pb, &tb, &part], grid)?;
        job.dispatch(
            &GEN_DIFF_MAX_FINISH,
            &[chunks_u32],
            &[&part, &max_buf],
            (1, 1, 1),
        )?;
        let mut words = vec![n_u32];
        if let Some(d) = delta {
            words.push(d.to_bits());
        }
        job.dispatch(partial_kernel, &words, &[&pb, &tb, &max_buf, &part], grid)?;
        job.dispatch(
            &GEN_REDUCE_MAX_SCALED_FINISH,
            &[
                chunks_u32,
                (n as f32).to_bits(),
                loss_kind,
                delta.unwrap_or(0.0).to_bits(),
            ],
            &[&part, &max_buf, &out_b],
            (1, 1, 1),
        )?;
        job.commit()?;
        Ok(out_t)
    }

    pub(super) fn sub_forward_impl(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let op = SUB_F;
        let dims = sub_forward_dims(a, b)?;
        if a.dtype() == DType::F32
            && b.dtype() == DType::F32
            && a.shape() == b.shape()
            && a.is_contiguous()?
            && b.is_contiguous()?
        {
            let av = self.placed(op, a)?;
            let bv = self.placed(op, b)?;
            let mut out = self.pointwise(op, &GEN_SUB_FWD, &[&av, &bv], 1, &[])?;
            out.pop().ok_or_else(|| shape(op, "no output"))
        } else {
            self.strided_binary_impl(op, &dims, a, b, BIN_SUB)
        }
    }

    pub(super) fn sub_backward_impl(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let op = SUB_B;
        sub_backward_dims(a, b, grad_output)?;
        if a.shape() == b.shape() {
            let av = self.placed(op, a)?;
            let bv = self.placed(op, b)?;
            let gv = self.placed(op, grad_output)?;
            let mut out = self.pointwise(op, &GEN_SUB_BWD, &[&av, &bv, &gv], 2, &[])?;
            let gb = out.pop().ok_or_else(|| shape(op, "no output"))?;
            let ga = out.pop().ok_or_else(|| shape(op, "no output"))?;
            Ok((ga, gb))
        } else {
            let _ = self.placed(op, a)?;
            let _ = self.placed(op, b)?;
            let _ = self.placed(op, grad_output)?;
            let ga = self.reduce_to_shape(op, grad_output, a.shape())?;
            let neg_g = self.scale_forward_impl(grad_output, -1.0)?;
            let gb = self.reduce_to_shape(op, &neg_g, b.shape())?;
            Ok((ga, gb))
        }
    }

    pub(super) fn div_forward_impl(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let op = DIV_F;
        let dims = div_forward_dims(a, b)?;
        if a.dtype() == DType::F32
            && b.dtype() == DType::F32
            && a.shape() == b.shape()
            && a.is_contiguous()?
            && b.is_contiguous()?
        {
            let av = self.placed(op, a)?;
            let bv = self.placed(op, b)?;
            let mut out = self.pointwise(op, &GEN_DIV_FWD, &[&av, &bv], 1, &[])?;
            out.pop().ok_or_else(|| shape(op, "no output"))
        } else {
            self.strided_binary_impl(op, &dims, a, b, BIN_DIV)
        }
    }

    pub(super) fn div_backward_impl(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let op = DIV_B;
        div_backward_dims(a, b, grad_output)?;
        if a.shape() == b.shape() {
            let av = self.placed(op, a)?;
            let bv = self.placed(op, b)?;
            let gv = self.placed(op, grad_output)?;
            let mut out = self.pointwise(op, &GEN_DIV_BWD, &[&av, &bv, &gv], 2, &[])?;
            let gb = out.pop().ok_or_else(|| shape(op, "no output"))?;
            let ga = out.pop().ok_or_else(|| shape(op, "no output"))?;
            Ok((ga, gb))
        } else {
            let dims_g = div_forward_dims(grad_output, b)?;
            let da_full = self.strided_binary_impl(op, &dims_g, grad_output, b, BIN_DIV)?;
            let b_sq_dims = div_forward_dims(b, b)?;
            let b_sq = self.strided_binary_impl(op, &b_sq_dims, b, b, super::math_ops::BIN_MUL)?;
            let neg_g = self.scale_forward_impl(grad_output, -1.0)?;
            let ga_num_dims = div_forward_dims(&neg_g, a)?;
            let ga_num =
                self.strided_binary_impl(op, &ga_num_dims, &neg_g, a, super::math_ops::BIN_MUL)?;
            let db_dims = div_forward_dims(&ga_num, &b_sq)?;
            let db_full = self.strided_binary_impl(op, &db_dims, &ga_num, &b_sq, BIN_DIV)?;
            let ga = self.reduce_to_shape(op, &da_full, a.shape())?;
            let gb = self.reduce_to_shape(op, &db_full, b.shape())?;
            Ok((ga, gb))
        }
    }

    pub(super) fn pow_forward_impl(
        &self,
        input: &Tensor,
        exponent: f32,
    ) -> Result<Tensor, OjasError> {
        let op = POW_F;
        pow_forward_dims(input, exponent)?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let xv = self.placed(op, input)?;
            let mut out = self.pointwise(op, &GEN_POW_FWD, &[&xv], 1, &[exponent.to_bits()])?;
            out.pop().ok_or_else(|| shape(op, "no output"))
        } else {
            let dims = strided_unary_dims(op.name(), input)?;
            self.strided_unary_impl(op, &dims, input, UNARY_POW, exponent.to_bits())
        }
    }

    pub(super) fn pow_backward_impl(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        exponent: f32,
    ) -> Result<Tensor, OjasError> {
        let op = POW_B;
        pow_backward_dims(input, grad_output, exponent)?;
        let xv = self.placed(op, input)?;
        let gv = self.placed(op, grad_output)?;
        let mut out = self.pointwise(op, &GEN_POW_BWD, &[&xv, &gv], 1, &[exponent.to_bits()])?;
        out.pop().ok_or_else(|| shape(op, "no output"))
    }

    pub(super) fn sqrt_forward_impl(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let op = SQRT_F;
        sqrt_forward_dims(input)?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let xv = self.placed(op, input)?;
            let mut out = self.pointwise(op, &GEN_SQRT_FWD, &[&xv], 1, &[])?;
            out.pop().ok_or_else(|| shape(op, "no output"))
        } else {
            let dims = strided_unary_dims(op.name(), input)?;
            self.strided_unary_impl(op, &dims, input, UNARY_SQRT, 0)
        }
    }

    pub(super) fn sqrt_backward_impl(
        &self,
        output: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = SQRT_B;
        sqrt_backward_dims(output, grad_output)?;
        let yv = self.placed(op, output)?;
        let gv = self.placed(op, grad_output)?;
        let mut out = self.pointwise(op, &GEN_SQRT_BWD, &[&yv, &gv], 1, &[])?;
        out.pop().ok_or_else(|| shape(op, "no output"))
    }

    pub(super) fn exp_forward_impl(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let op = EXP_F;
        exp_forward_dims(input)?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let xv = self.placed(op, input)?;
            let mut out = self.pointwise(op, &GEN_EXP_FWD, &[&xv], 1, &[])?;
            out.pop().ok_or_else(|| shape(op, "no output"))
        } else {
            let dims = strided_unary_dims(op.name(), input)?;
            self.strided_unary_impl(op, &dims, input, UNARY_EXP, 0)
        }
    }

    pub(super) fn exp_backward_impl(
        &self,
        output: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = EXP_B;
        exp_backward_dims(output, grad_output)?;
        let yv = self.placed(op, output)?;
        let gv = self.placed(op, grad_output)?;
        let mut out = self.pointwise(op, &GEN_EXP_BWD, &[&yv, &gv], 1, &[])?;
        out.pop().ok_or_else(|| shape(op, "no output"))
    }

    pub(super) fn log_forward_impl(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let op = LOG_F;
        log_forward_dims(input)?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let xv = self.placed(op, input)?;
            let mut out = self.pointwise(op, &GEN_LOG_FWD, &[&xv], 1, &[])?;
            out.pop().ok_or_else(|| shape(op, "no output"))
        } else {
            let dims = strided_unary_dims(op.name(), input)?;
            self.strided_unary_impl(op, &dims, input, UNARY_LOG, 0)
        }
    }

    pub(super) fn log_backward_impl(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = LOG_B;
        log_backward_dims(input, grad_output)?;
        let xv = self.placed(op, input)?;
        let gv = self.placed(op, grad_output)?;
        let mut out = self.pointwise(op, &GEN_LOG_BWD, &[&xv, &gv], 1, &[])?;
        out.pop().ok_or_else(|| shape(op, "no output"))
    }

    pub(super) fn softplus_forward_impl(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let op = SOFTPLUS_F;
        softplus_forward_dims(input)?;
        let xv = self.placed(op, input)?;
        let mut out = self.pointwise(op, &GEN_SOFTPLUS_FWD, &[&xv], 1, &[])?;
        out.pop().ok_or_else(|| shape(op, "no output"))
    }

    pub(super) fn softplus_backward_impl(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = SOFTPLUS_B;
        softplus_backward_dims(input, grad_output)?;
        let xv = self.placed(op, input)?;
        let gv = self.placed(op, grad_output)?;
        let mut out = self.pointwise(op, &GEN_SOFTPLUS_BWD, &[&xv, &gv], 1, &[])?;
        out.pop().ok_or_else(|| shape(op, "no output"))
    }

    pub(super) fn dropout_forward_impl(
        &self,
        input: &Tensor,
        p: f32,
        seed: u64,
        stream: u64,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let op = DROPOUT_F;
        dropout_forward_dims(input, p)?;
        let scale = if p == 0.0 {
            1.0f32
        } else {
            (1.0f64 / (1.0f64 - f64::from(p))) as f32
        };
        if !scale.is_finite() {
            return Err(OjasError::NonFinite { op: op.name() });
        }
        let base = mix_seed_stream(seed, stream);
        let xv = self.placed(op, input)?;
        let mut out = self.pointwise(
            op,
            &GEN_DROPOUT_FWD,
            &[&xv],
            2,
            &[
                p.to_bits(),
                scale.to_bits(),
                base as u32,
                (base >> 32) as u32,
            ],
        )?;
        let mask = out.pop().ok_or_else(|| shape(op, "no output"))?;
        let y = out.pop().ok_or_else(|| shape(op, "no output"))?;
        Ok((y, mask))
    }

    pub(super) fn dropout_backward_impl(
        &self,
        mask: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = DROPOUT_B;
        dropout_backward_dims(mask, grad_output)?;
        let mv = self.placed(op, mask)?;
        let gv = self.placed(op, grad_output)?;
        let mut out = self.pointwise(op, &GEN_DROPOUT_BWD, &[&mv, &gv], 1, &[])?;
        out.pop().ok_or_else(|| shape(op, "no output"))
    }

    pub(super) fn mse_loss_forward_impl(
        &self,
        pred: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = MSE_F;
        mse_loss_forward_dims(pred, target)?;
        self.max_scaled_loss_reduce(op, &GEN_MSE_PARTIAL, 0, pred, target, None)
    }

    pub(super) fn mse_loss_backward_impl(
        &self,
        pred: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = MSE_B;
        mse_loss_backward_dims(pred, target)?;
        let pv = self.placed(op, pred)?;
        let tv = self.placed(op, target)?;
        let scale = (2.0f64 / pv.elems as f64) as f32;
        let mut out = self.pointwise(op, &GEN_MSE_BWD, &[&pv, &tv], 1, &[scale.to_bits()])?;
        out.pop().ok_or_else(|| shape(op, "no output"))
    }

    pub(super) fn l1_loss_forward_impl(
        &self,
        pred: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = L1_F;
        l1_loss_forward_dims(pred, target)?;
        self.max_scaled_loss_reduce(op, &GEN_L1_PARTIAL, 1, pred, target, None)
    }

    pub(super) fn l1_loss_backward_impl(
        &self,
        pred: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = L1_B;
        l1_loss_backward_dims(pred, target)?;
        let pv = self.placed(op, pred)?;
        let tv = self.placed(op, target)?;
        let inv_n = (1.0f64 / pv.elems as f64) as f32;
        let mut out = self.pointwise(op, &GEN_L1_BWD, &[&pv, &tv], 1, &[inv_n.to_bits()])?;
        out.pop().ok_or_else(|| shape(op, "no output"))
    }

    pub(super) fn huber_loss_forward_impl(
        &self,
        pred: &Tensor,
        target: &Tensor,
        delta: f32,
    ) -> Result<Tensor, OjasError> {
        let op = HUBER_F;
        huber_loss_forward_dims(pred, target, delta)?;
        self.max_scaled_loss_reduce(op, &GEN_HUBER_PARTIAL, 2, pred, target, Some(delta))
    }

    pub(super) fn huber_loss_backward_impl(
        &self,
        pred: &Tensor,
        target: &Tensor,
        delta: f32,
    ) -> Result<Tensor, OjasError> {
        let op = HUBER_B;
        huber_loss_backward_dims(pred, target, delta)?;
        let pv = self.placed(op, pred)?;
        let tv = self.placed(op, target)?;
        let inv_n = (1.0f64 / pv.elems as f64) as f32;
        let mut out = self.pointwise(
            op,
            &GEN_HUBER_BWD,
            &[&pv, &tv],
            1,
            &[delta.to_bits(), inv_n.to_bits()],
        )?;
        out.pop().ok_or_else(|| shape(op, "no output"))
    }

    pub(super) fn log_sigmoid_forward_impl(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let op = LOG_SIGMOID_F;
        log_sigmoid_forward_dims(input)?;
        let xv = self.placed(op, input)?;
        let n = xv.elems;
        let grid = self.groups(n.div_ceil(256))?;
        let (out_t, out_b) = self.out(op, input.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        job.dispatch(&LOG_SIGMOID_FWD_K, &[u(op, n)?], &[&xb, &out_b], grid)?;
        job.commit()?;
        Ok(out_t)
    }

    pub(super) fn log_softmax_forward_impl(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let op = LOG_SOFTMAX_F;
        let d = log_softmax_forward_dims(input)?;
        let xv = self.placed(op, input)?;
        let grid = self.groups(d.rows)?;
        let (out_t, out_b) = self.out(op, xv.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        job.dispatch(
            &GEN_LOG_SOFTMAX_FWD,
            &[u(op, d.rows)?, u(op, d.dim)?],
            &[&xb, &out_b],
            grid,
        )?;
        job.commit()?;
        Ok(out_t)
    }

    pub(super) fn log_sigmoid_backward_impl(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = LOG_SIGMOID_B;
        log_sigmoid_backward_dims(input, grad_output)?;
        let xv = self.placed(op, input)?;
        let gv = self.placed(op, grad_output)?;
        let n = xv.elems;
        let grid = self.groups(n.div_ceil(256))?;
        let (out_t, out_b) = self.out(op, input.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let gb = bind(op, &mut job, &gv)?;
        job.dispatch(&LOG_SIGMOID_BWD_K, &[u(op, n)?], &[&xb, &gb, &out_b], grid)?;
        job.commit()?;
        Ok(out_t)
    }

    pub(super) fn log_softmax_backward_impl(
        &self,
        output: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = LOG_SOFTMAX_B;
        let d = log_softmax_backward_dims(output, grad_output)?;
        let yv = self.placed(op, output)?;
        let gv = self.placed(op, grad_output)?;
        let grid = self.groups(d.rows)?;
        let (out_t, out_b) = self.out(op, yv.shape())?;
        let mut job = self.job(op);
        let yb = bind(op, &mut job, &yv)?;
        let gb = bind(op, &mut job, &gv)?;
        job.dispatch(
            &GEN_LOG_SOFTMAX_BWD,
            &[u(op, d.rows)?, u(op, d.dim)?],
            &[&yb, &gb, &out_b],
            grid,
        )?;
        job.commit()?;
        Ok(out_t)
    }

    pub(super) fn bce_loss_forward_impl(
        &self,
        pred: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = BCE_F;
        bce_loss_forward_dims(pred, target)?;
        self.regression_loss_reduce(op, &GEN_BCE_PARTIAL, pred, target, &[])
    }

    pub(super) fn bce_loss_backward_impl(
        &self,
        pred: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = BCE_B;
        bce_loss_backward_dims(pred, target)?;
        let pv = self.placed(op, pred)?;
        let tv = self.placed(op, target)?;
        let inv_n = (1.0f64 / pv.elems as f64) as f32;
        let mut out = self.pointwise(op, &GEN_BCE_BWD, &[&pv, &tv], 1, &[inv_n.to_bits()])?;
        out.pop().ok_or_else(|| shape(op, "no output"))
    }

    pub(super) fn bce_with_logits_forward_impl(
        &self,
        logits: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = BWL_F;
        bce_with_logits_forward_dims(logits, target)?;
        self.regression_loss_reduce(op, &GEN_BWL_PARTIAL, logits, target, &[])
    }

    pub(super) fn bce_with_logits_backward_impl(
        &self,
        logits: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = BWL_B;
        bce_with_logits_backward_dims(logits, target)?;
        let lv = self.placed(op, logits)?;
        let tv = self.placed(op, target)?;
        let inv_n = (1.0f64 / lv.elems as f64) as f32;
        let mut out = self.pointwise(op, &GEN_BWL_BWD, &[&lv, &tv], 1, &[inv_n.to_bits()])?;
        out.pop().ok_or_else(|| shape(op, "no output"))
    }

    fn bce_opts_forward_common(
        &self,
        op: Op,
        partial_kernel: &Kernel,
        elem_kernel: &Kernel,
        input: &Tensor,
        target: &Tensor,
        opts: BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        let xv = self.placed(op, input)?;
        let tv = self.placed(op, target)?;
        let pwv = opts.pos_weight.map(|t| self.placed(op, t)).transpose()?;
        let wv = opts.weight.map(|t| self.placed(op, t)).transpose()?;
        let mv = opts.mask.map(|t| self.placed(op, t)).transpose()?;
        let n = xv.elems;
        let pw_len = pwv.as_ref().map_or(0usize, |v| v.elems);
        let has_weight = u32::from(wv.is_some());
        let has_mask = u32::from(mv.is_some());
        let words = [u(op, n)?, u(op, pw_len)?, has_weight, has_mask];
        match opts.reduction {
            LossReduction::None => {
                let grid = self.groups(n.div_ceil(256))?;
                let (out_t, out_b) = self.out(op, xv.shape())?;
                let mut job = self.job(op);
                let xb = bind(op, &mut job, &xv)?;
                let tb = bind(op, &mut job, &tv)?;
                let pwb = pwv.as_ref().map(|v| bind(op, &mut job, v)).transpose()?;
                let wb = wv.as_ref().map(|v| bind(op, &mut job, v)).transpose()?;
                let mb = mv.as_ref().map(|v| bind(op, &mut job, v)).transpose()?;
                job.dispatch(
                    elem_kernel,
                    &words,
                    &[
                        &xb,
                        &tb,
                        pwb.as_ref().unwrap_or(&xb),
                        wb.as_ref().unwrap_or(&xb),
                        mb.as_ref().unwrap_or(&xb),
                        &out_b,
                    ],
                    grid,
                )?;
                job.commit()?;
                Ok(out_t)
            }
            LossReduction::Mean | LossReduction::Sum => {
                let mode = u32::from(matches!(opts.reduction, LossReduction::Sum));
                let chunks = n.div_ceil(GEN_CHUNK);
                let grid = self.groups(chunks)?;
                let (out_t, out_b) = self.out(op, &[1])?;
                let mut job = self.job(op);
                let xb = bind(op, &mut job, &xv)?;
                let tb = bind(op, &mut job, &tv)?;
                let pwb = pwv.as_ref().map(|v| bind(op, &mut job, v)).transpose()?;
                let wb = wv.as_ref().map(|v| bind(op, &mut job, v)).transpose()?;
                let mb = mv.as_ref().map(|v| bind(op, &mut job, v)).transpose()?;
                let part_s = job.scratch((chunks as u64) * 8)?;
                let part_c = job.scratch((chunks as u64) * 4)?;
                job.dispatch(
                    partial_kernel,
                    &words,
                    &[
                        &xb,
                        &tb,
                        pwb.as_ref().unwrap_or(&xb),
                        wb.as_ref().unwrap_or(&xb),
                        mb.as_ref().unwrap_or(&xb),
                        &part_s,
                        &part_c,
                    ],
                    grid,
                )?;
                job.dispatch(
                    &GEN_REDUCE_MASKED_FINISH,
                    &[u(op, chunks)?, mode],
                    &[&part_s, &part_c, &out_b],
                    (1, 1, 1),
                )?;
                job.commit()?;
                Ok(out_t)
            }
        }
    }

    fn bce_opts_backward_common(
        &self,
        op: Op,
        bwd_kernel: &Kernel,
        input: &Tensor,
        target: &Tensor,
        grad_output: Option<&Tensor>,
        opts: BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        let xv = self.placed(op, input)?;
        let tv = self.placed(op, target)?;
        let pwv = opts.pos_weight.map(|t| self.placed(op, t)).transpose()?;
        let wv = opts.weight.map(|t| self.placed(op, t)).transpose()?;
        let mv = opts.mask.map(|t| self.placed(op, t)).transpose()?;
        let gv = grad_output.map(|t| self.placed(op, t)).transpose()?;
        let n = xv.elems;
        let pw_len = pwv.as_ref().map_or(0usize, |v| v.elems);
        let has_weight = u32::from(wv.is_some());
        let has_mask = u32::from(mv.is_some());
        let grid = self.groups(n.div_ceil(256))?;
        let (out_t, out_b) = self.out(op, xv.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let tb = bind(op, &mut job, &tv)?;
        let pwb = pwv.as_ref().map(|v| bind(op, &mut job, v)).transpose()?;
        let wb = wv.as_ref().map(|v| bind(op, &mut job, v)).transpose()?;
        let mb = mv.as_ref().map(|v| bind(op, &mut job, v)).transpose()?;
        let gb = gv.as_ref().map(|v| bind(op, &mut job, v)).transpose()?;

        if matches!(opts.reduction, LossReduction::Mean) && mb.is_some() {
            let chunks = n.div_ceil(GEN_CHUNK);
            let cgrid = self.groups(chunks)?;
            let part_c = job.scratch((chunks as u64) * 4)?;
            let scale_buf = job.scratch(4)?;
            job.dispatch(
                &GEN_MASK_COUNT_PARTIAL,
                &[u(op, n)?],
                &[mb.as_ref().unwrap_or(&xb), &part_c],
                cgrid,
            )?;
            job.dispatch(
                &GEN_MASK_SCALE_FINISH,
                &[u(op, chunks)?, u32::from(gb.is_some())],
                &[&part_c, gb.as_ref().unwrap_or(&xb), &scale_buf],
                (1, 1, 1),
            )?;
            job.dispatch(
                bwd_kernel,
                &[
                    u(op, n)?,
                    u(op, pw_len)?,
                    has_weight,
                    has_mask,
                    1u32,
                    1.0f32.to_bits(),
                ],
                &[
                    &xb,
                    &tb,
                    pwb.as_ref().unwrap_or(&xb),
                    wb.as_ref().unwrap_or(&xb),
                    mb.as_ref().unwrap_or(&xb),
                    &scale_buf,
                    &out_b,
                ],
                grid,
            )?;
        } else {
            let scale = match opts.reduction {
                LossReduction::Mean => (1.0f64 / n as f64) as f32,
                LossReduction::Sum | LossReduction::None => 1.0f32,
            };
            let grad_mode = match (opts.reduction, gb.is_some()) {
                (_, false) => 0u32,
                (LossReduction::None, true) => 2u32,
                (LossReduction::Mean | LossReduction::Sum, true) => 1u32,
            };
            job.dispatch(
                bwd_kernel,
                &[
                    u(op, n)?,
                    u(op, pw_len)?,
                    has_weight,
                    has_mask,
                    grad_mode,
                    scale.to_bits(),
                ],
                &[
                    &xb,
                    &tb,
                    pwb.as_ref().unwrap_or(&xb),
                    wb.as_ref().unwrap_or(&xb),
                    mb.as_ref().unwrap_or(&xb),
                    gb.as_ref().unwrap_or(&xb),
                    &out_b,
                ],
                grid,
            )?;
        }
        job.commit()?;
        Ok(out_t)
    }

    pub(super) fn bce_loss_with_opts_forward_impl(
        &self,
        pred: &Tensor,
        target: &Tensor,
        opts: BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        let op = BCE_OPTS_F;
        bce_loss_with_opts_forward_dims(pred, target, opts)?;
        self.bce_opts_forward_common(
            op,
            &GEN_BCE_OPTS_FWD_PARTIAL,
            &GEN_BCE_OPTS_FWD_ELEM,
            pred,
            target,
            opts,
        )
    }

    pub(super) fn bce_loss_with_opts_backward_impl(
        &self,
        pred: &Tensor,
        target: &Tensor,
        grad_output: Option<&Tensor>,
        opts: BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        let op = BCE_OPTS_B;
        bce_loss_with_opts_backward_dims(pred, target, grad_output, opts)?;
        self.bce_opts_backward_common(op, &GEN_BCE_OPTS_BWD, pred, target, grad_output, opts)
    }

    pub(super) fn bce_with_logits_with_opts_forward_impl(
        &self,
        logits: &Tensor,
        target: &Tensor,
        opts: BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        let op = BWL_OPTS_F;
        bce_with_logits_with_opts_forward_dims(logits, target, opts)?;
        self.bce_opts_forward_common(
            op,
            &GEN_BWL_OPTS_FWD_PARTIAL,
            &GEN_BWL_OPTS_FWD_ELEM,
            logits,
            target,
            opts,
        )
    }

    pub(super) fn bce_with_logits_with_opts_backward_impl(
        &self,
        logits: &Tensor,
        target: &Tensor,
        grad_output: Option<&Tensor>,
        opts: BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        let op = BWL_OPTS_B;
        bce_with_logits_with_opts_backward_dims(logits, target, grad_output, opts)?;
        self.bce_opts_backward_common(op, &GEN_BWL_OPTS_BWD, logits, target, grad_output, opts)
    }

    pub(super) fn kl_div_forward_impl(
        &self,
        log_probs: &Tensor,
        targets: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = KL_F;
        kl_div_forward_dims(log_probs, targets)?;
        self.regression_loss_reduce(op, &GEN_KL_PARTIAL, log_probs, targets, &[])
    }

    pub(super) fn kl_div_backward_impl(
        &self,
        log_probs: &Tensor,
        targets: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = KL_B;
        kl_div_backward_dims(log_probs, targets)?;
        let lpv = self.placed(op, log_probs)?;
        let tv = self.placed(op, targets)?;
        let inv_n = (1.0f64 / lpv.elems as f64) as f32;
        let mut out = self.pointwise(op, &GEN_KL_BWD, &[&lpv, &tv], 1, &[inv_n.to_bits()])?;
        out.pop().ok_or_else(|| shape(op, "no output"))
    }

    pub(super) fn nll_loss_forward_impl(
        &self,
        log_probs: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        let op = NLL_F;
        let d = nll_loss_forward_dims(log_probs, targets)?;
        let (rows, vocab) = (d.rows, d.vocab);
        let lpv = self.placed(op, log_probs)?;
        let tv = self.placed(op, targets)?;
        let (ignore, valid) = self.ce_targets(op, &tv, vocab, ignore_index)?;
        let chunks = rows.div_ceil(GEN_CHUNK);
        let grid = self.groups(chunks)?;
        let (out_t, out_b) = self.out(op, &[1])?;
        let mut job = self.job(op);
        let lpb = bind(op, &mut job, &lpv)?;
        let tb = bind(op, &mut job, &tv)?;
        let part = job.scratch((chunks as u64) * 8)?;
        job.dispatch(
            &GEN_NLL_PARTIAL,
            &[
                u(op, rows)?,
                u(op, vocab)?,
                u32::from(ignore_index.is_some()),
                ignore,
            ],
            &[&lpb, &tb, &part],
            grid,
        )?;
        job.dispatch(
            &GEN_REDUCE_MEAN_FINISH,
            &[u(op, chunks)?, valid],
            &[&part, &out_b],
            (1, 1, 1),
        )?;
        job.commit()?;
        Ok(out_t)
    }

    pub(super) fn nll_loss_backward_impl(
        &self,
        log_probs: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        let op = NLL_B;
        let d = nll_loss_backward_dims(log_probs, targets)?;
        let (rows, vocab) = (d.rows, d.vocab);
        let lpv = self.placed(op, log_probs)?;
        let tv = self.placed(op, targets)?;
        let (ignore, valid) = self.ce_targets(op, &tv, vocab, ignore_index)?;
        let total = rows * vocab;
        let grid = self.groups(total.div_ceil(256))?;
        let (out_t, out_b) = self.out(op, lpv.shape())?;
        let mut job = self.job(op);
        let lpb = bind(op, &mut job, &lpv)?;
        let tb = bind(op, &mut job, &tv)?;
        let scale = (-1.0f64 / valid as f64) as f32;
        job.dispatch(
            &GEN_NLL_BWD,
            &[
                u(op, total)?,
                u(op, vocab)?,
                u32::from(ignore_index.is_some()),
                ignore,
                scale.to_bits(),
            ],
            &[&lpb, &tb, &out_b],
            grid,
        )?;
        job.commit()?;
        Ok(out_t)
    }
}
