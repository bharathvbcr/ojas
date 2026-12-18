//! Generated elementwise math, dropout, and regression loss ops on [`WgpuBackend`].
//!
//! All 20 ops dispatch kernels emitted by `ojas-kernelgen` into
//! `ojas-kernels/src/wgsl/generated_math.wgsl` (`WgslModule::GeneratedMath`).

use ojas_core::shapes::{
    bce_loss_backward_dims, bce_loss_forward_dims, bce_with_logits_backward_dims,
    bce_with_logits_backward_opts_dims, bce_with_logits_forward_dims,
    bce_with_logits_forward_opts_dims, div_backward_dims, div_forward_dims, dropout_backward_dims,
    dropout_forward_dims, exp_backward_dims, exp_forward_dims, huber_loss_backward_dims,
    huber_loss_forward_dims, l1_loss_backward_dims, l1_loss_forward_dims, log_backward_dims,
    log_forward_dims, log_sigmoid_backward_dims, log_sigmoid_forward_dims, mse_loss_backward_dims,
    mse_loss_forward_dims, pow_backward_dims, pow_forward_dims, sqrt_backward_dims,
    sqrt_forward_dims, sub_backward_dims, sub_forward_dims, PosWeightMode,
};
use ojas_core::{mix_seed_stream, BceWithLogitsOptions, OjasError, Reduction, Tensor};
use ojas_kernels::WgslModule;

use super::{
    bind, k, shape, u, Kernel, Op, WgpuBackend, BCE_LOGITS_B, BCE_LOGITS_F, BCE_LOGITS_OPTS_B,
    BCE_LOGITS_OPTS_F, BCE_LOSS_B, BCE_LOSS_F, DIV_B, DIV_F, DROPOUT_B, DROPOUT_F, EXP_B, EXP_F,
    HUBER_B, HUBER_F, L1_B, L1_F, LOG_B, LOG_F, LOG_SIGMOID_B, LOG_SIGMOID_F, MSE_B, MSE_F, POW_B,
    POW_F, SQRT_B, SQRT_F, SUB_B, SUB_F,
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
    &[R(2), R(3), W(5)],
);
const GEN_MSE_BWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_mse_loss_bwd",
    &[R(2), R(3), W(5)],
);
const GEN_L1_PARTIAL: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_l1_loss_fwd_partial",
    &[R(2), R(3), W(5)],
);
const GEN_L1_BWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_l1_loss_bwd",
    &[R(2), R(3), W(5)],
);
const GEN_HUBER_PARTIAL: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_huber_loss_fwd_partial",
    &[R(2), R(3), W(5)],
);
const GEN_HUBER_BWD: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_huber_loss_bwd",
    &[R(2), R(3), W(5)],
);
const GEN_REDUCE_MEAN_FINISH: Kernel = k(
    WgslModule::GeneratedMath,
    "gen_reduce_mean_finish",
    &[R(2), W(5)],
);

const BCE_LOSS_FWD_PARTIAL: Kernel = k(
    WgslModule::Loss,
    "bce_loss_fwd_partial",
    &[R(2), R(7), W(6)],
);
const BCE_LOSS_BWD_K: Kernel = k(WgslModule::Loss, "bce_loss_bwd", &[R(2), R(7), W(6)]);
const BCE_LOGITS_FWD_ELEM: Kernel = k(
    WgslModule::Loss,
    "bce_logits_fwd_elem",
    &[R(2), R(7), R(8), R(9), W(6)],
);
const BCE_LOGITS_FWD_PARTIAL: Kernel = k(
    WgslModule::Loss,
    "bce_logits_fwd_partial",
    &[R(2), R(7), R(8), R(9), W(6)],
);
const BCE_REDUCE_FINISH: Kernel = k(WgslModule::Loss, "bce_reduce_finish", &[R(2), W(6)]);
const BCE_LOGITS_BWD_K: Kernel = k(
    WgslModule::Loss,
    "bce_logits_bwd",
    &[R(2), R(7), R(8), R(9), R(10), W(6)],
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
        let part = job.scratch((chunks as u64) * 4)?;
        let mut words = vec![u(op, n)?];
        words.extend_from_slice(extra);
        job.dispatch(partial_kernel, &words, &[&pb, &tb, &part], grid)?;
        job.dispatch(
            &GEN_REDUCE_MEAN_FINISH,
            &[u(op, chunks)?, (n as f32).to_bits()],
            &[&part, &out_b],
            (1, 1, 1),
        )?;
        job.commit()?;
        Ok(out_t)
    }

    pub(super) fn sub_forward_impl(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let op = SUB_F;
        sub_forward_dims(a, b)?;
        let av = self.placed(op, a)?;
        let bv = self.placed(op, b)?;
        let mut out = self.pointwise(op, &GEN_SUB_FWD, &[&av, &bv], 1, &[])?;
        out.pop().ok_or_else(|| shape(op, "no output"))
    }

    pub(super) fn sub_backward_impl(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let op = SUB_B;
        sub_backward_dims(a, b, grad_output)?;
        let av = self.placed(op, a)?;
        let bv = self.placed(op, b)?;
        let gv = self.placed(op, grad_output)?;
        let mut out = self.pointwise(op, &GEN_SUB_BWD, &[&av, &bv, &gv], 2, &[])?;
        let gb = out.pop().ok_or_else(|| shape(op, "no output"))?;
        let ga = out.pop().ok_or_else(|| shape(op, "no output"))?;
        Ok((ga, gb))
    }

    pub(super) fn div_forward_impl(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let op = DIV_F;
        div_forward_dims(a, b)?;
        let av = self.placed(op, a)?;
        let bv = self.placed(op, b)?;
        let mut out = self.pointwise(op, &GEN_DIV_FWD, &[&av, &bv], 1, &[])?;
        out.pop().ok_or_else(|| shape(op, "no output"))
    }

    pub(super) fn div_backward_impl(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let op = DIV_B;
        div_backward_dims(a, b, grad_output)?;
        let av = self.placed(op, a)?;
        let bv = self.placed(op, b)?;
        let gv = self.placed(op, grad_output)?;
        let mut out = self.pointwise(op, &GEN_DIV_BWD, &[&av, &bv, &gv], 2, &[])?;
        let gb = out.pop().ok_or_else(|| shape(op, "no output"))?;
        let ga = out.pop().ok_or_else(|| shape(op, "no output"))?;
        Ok((ga, gb))
    }

    pub(super) fn pow_forward_impl(
        &self,
        input: &Tensor,
        exponent: f32,
    ) -> Result<Tensor, OjasError> {
        let op = POW_F;
        pow_forward_dims(input, exponent)?;
        let xv = self.placed(op, input)?;
        let mut out = self.pointwise(op, &GEN_POW_FWD, &[&xv], 1, &[exponent.to_bits()])?;
        out.pop().ok_or_else(|| shape(op, "no output"))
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
        let xv = self.placed(op, input)?;
        let mut out = self.pointwise(op, &GEN_SQRT_FWD, &[&xv], 1, &[])?;
        out.pop().ok_or_else(|| shape(op, "no output"))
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
        let xv = self.placed(op, input)?;
        let mut out = self.pointwise(op, &GEN_EXP_FWD, &[&xv], 1, &[])?;
        out.pop().ok_or_else(|| shape(op, "no output"))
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
        let xv = self.placed(op, input)?;
        let mut out = self.pointwise(op, &GEN_LOG_FWD, &[&xv], 1, &[])?;
        out.pop().ok_or_else(|| shape(op, "no output"))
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
        self.regression_loss_reduce(op, &GEN_MSE_PARTIAL, pred, target, &[])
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
        self.regression_loss_reduce(op, &GEN_L1_PARTIAL, pred, target, &[])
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
        self.regression_loss_reduce(op, &GEN_HUBER_PARTIAL, pred, target, &[delta.to_bits()])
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

    pub(super) fn bce_loss_forward_impl(
        &self,
        pred: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = BCE_LOSS_F;
        bce_loss_forward_dims(pred, target)?;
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
        job.dispatch(
            &BCE_LOSS_FWD_PARTIAL,
            &[u(op, n)?],
            &[&pb, &tb, &part],
            grid,
        )?;
        job.dispatch(
            &BCE_REDUCE_FINISH,
            &[u(op, chunks)?, (n as f32).to_bits()],
            &[&part, &out_b],
            (1, 1, 1),
        )?;
        job.commit()?;
        Ok(out_t)
    }

    pub(super) fn bce_loss_backward_impl(
        &self,
        pred: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = BCE_LOSS_B;
        bce_loss_backward_dims(pred, target)?;
        let pv = self.placed(op, pred)?;
        let tv = self.placed(op, target)?;
        let n = pv.elems;
        let grid = self.groups(n.div_ceil(256))?;
        let (out_t, out_b) = self.out(op, pred.shape())?;
        let inv_n = (1.0f64 / n as f64) as f32;
        let mut job = self.job(op);
        let pb = bind(op, &mut job, &pv)?;
        let tb = bind(op, &mut job, &tv)?;
        job.dispatch(
            &BCE_LOSS_BWD_K,
            &[u(op, n)?, inv_n.to_bits()],
            &[&pb, &tb, &out_b],
            grid,
        )?;
        job.commit()?;
        Ok(out_t)
    }

    pub(super) fn bce_with_logits_forward_impl(
        &self,
        logits: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = BCE_LOGITS_F;
        bce_with_logits_forward_dims(logits, target)?;
        self.bce_with_logits_forward_dispatch(op, logits, target, BceWithLogitsOptions::default())
    }

    pub(super) fn bce_with_logits_backward_impl(
        &self,
        logits: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = BCE_LOGITS_B;
        bce_with_logits_backward_dims(logits, target)?;
        self.bce_with_logits_backward_dispatch(
            op,
            logits,
            target,
            None,
            BceWithLogitsOptions::default(),
        )
    }

    pub(super) fn bce_with_logits_forward_opts_impl(
        &self,
        logits: &Tensor,
        target: &Tensor,
        opts: BceWithLogitsOptions<'_>,
    ) -> Result<Tensor, OjasError> {
        let op = BCE_LOGITS_OPTS_F;
        bce_with_logits_forward_opts_dims(logits, target, opts)?;
        self.bce_with_logits_forward_dispatch(op, logits, target, opts)
    }

    pub(super) fn bce_with_logits_backward_opts_impl(
        &self,
        logits: &Tensor,
        target: &Tensor,
        grad_output: &Tensor,
        opts: BceWithLogitsOptions<'_>,
    ) -> Result<Tensor, OjasError> {
        let op = BCE_LOGITS_OPTS_B;
        bce_with_logits_backward_opts_dims(logits, target, grad_output, opts)?;
        self.bce_with_logits_backward_dispatch(op, logits, target, Some(grad_output), opts)
    }

    fn bce_with_logits_forward_dispatch(
        &self,
        op: Op,
        logits: &Tensor,
        target: &Tensor,
        opts: BceWithLogitsOptions<'_>,
    ) -> Result<Tensor, OjasError> {
        let dims = bce_with_logits_forward_opts_dims(logits, target, opts)?;
        let xv = self.placed(op, logits)?;
        let tv = self.placed(op, target)?;
        let pwv = opts.pos_weight.map(|t| self.placed(op, t)).transpose()?;
        let wv = opts.weight.map(|t| self.placed(op, t)).transpose()?;
        let (pw_mode, pw_stride) = match dims.pos_weight_mode {
            PosWeightMode::None => (0u32, 1u32),
            PosWeightMode::Scalar => (1u32, 1u32),
            PosWeightMode::Trailing(c) => (2u32, u(op, c)?),
            PosWeightMode::Elementwise => (3u32, 1u32),
        };
        let has_weight = u32::from(dims.has_weight);
        let validate_target = u32::from(dims.validate_target);
        let n = dims.elems;
        let words = [u(op, n)?, pw_mode, pw_stride, has_weight, validate_target];

        match dims.reduction {
            Reduction::None => {
                let grid = self.groups(n.div_ceil(256))?;
                let (out_t, out_b) = self.out(op, logits.shape())?;
                let mut job = self.job(op);
                let xb = bind(op, &mut job, &xv)?;
                let tb = bind(op, &mut job, &tv)?;
                let pwb = match &pwv {
                    Some(v) => bind(op, &mut job, v)?,
                    None => xb.clone(),
                };
                let wb = match &wv {
                    Some(v) => bind(op, &mut job, v)?,
                    None => xb.clone(),
                };
                job.dispatch(
                    &BCE_LOGITS_FWD_ELEM,
                    &words,
                    &[&xb, &tb, &pwb, &wb, &out_b],
                    grid,
                )?;
                job.commit()?;
                Ok(out_t)
            }
            Reduction::Mean | Reduction::Sum => {
                let chunks = n.div_ceil(GEN_CHUNK);
                let grid = self.groups(chunks)?;
                let (out_t, out_b) = self.out(op, &[1])?;
                let mut job = self.job(op);
                let xb = bind(op, &mut job, &xv)?;
                let tb = bind(op, &mut job, &tv)?;
                let pwb = match &pwv {
                    Some(v) => bind(op, &mut job, v)?,
                    None => xb.clone(),
                };
                let wb = match &wv {
                    Some(v) => bind(op, &mut job, v)?,
                    None => xb.clone(),
                };
                let part = job.scratch((chunks as u64) * 4)?;
                job.dispatch(
                    &BCE_LOGITS_FWD_PARTIAL,
                    &words,
                    &[&xb, &tb, &pwb, &wb, &part],
                    grid,
                )?;
                let denom: f32 = match dims.reduction {
                    Reduction::Mean => n as f32,
                    Reduction::Sum => 1.0,
                    Reduction::None => unreachable!(),
                };
                job.dispatch(
                    &BCE_REDUCE_FINISH,
                    &[u(op, chunks)?, denom.to_bits()],
                    &[&part, &out_b],
                    (1, 1, 1),
                )?;
                job.commit()?;
                Ok(out_t)
            }
        }
    }

    fn bce_with_logits_backward_dispatch(
        &self,
        op: Op,
        logits: &Tensor,
        target: &Tensor,
        grad_output: Option<&Tensor>,
        opts: BceWithLogitsOptions<'_>,
    ) -> Result<Tensor, OjasError> {
        let dims = bce_with_logits_forward_opts_dims(logits, target, opts)?;
        let xv = self.placed(op, logits)?;
        let tv = self.placed(op, target)?;
        let pwv = opts.pos_weight.map(|t| self.placed(op, t)).transpose()?;
        let wv = opts.weight.map(|t| self.placed(op, t)).transpose()?;
        let gv = grad_output.map(|t| self.placed(op, t)).transpose()?;
        let (pw_mode, pw_stride) = match dims.pos_weight_mode {
            PosWeightMode::None => (0u32, 1u32),
            PosWeightMode::Scalar => (1u32, 1u32),
            PosWeightMode::Trailing(c) => (2u32, u(op, c)?),
            PosWeightMode::Elementwise => (3u32, 1u32),
        };
        let has_weight = u32::from(dims.has_weight);
        let validate_target = u32::from(dims.validate_target);
        let red_code = match dims.reduction {
            Reduction::None => 0u32,
            Reduction::Mean => 1u32,
            Reduction::Sum => 2u32,
        };
        let n = dims.elems;
        let inv_n = (1.0f64 / n as f64) as f32;
        let has_go = u32::from(gv.is_some());
        let grid = self.groups(n.div_ceil(256))?;
        let (out_t, out_b) = self.out(op, logits.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let tb = bind(op, &mut job, &tv)?;
        let pwb = match &pwv {
            Some(v) => bind(op, &mut job, v)?,
            None => xb.clone(),
        };
        let wb = match &wv {
            Some(v) => bind(op, &mut job, v)?,
            None => xb.clone(),
        };
        let gb = match &gv {
            Some(v) => bind(op, &mut job, v)?,
            None => xb.clone(),
        };
        job.dispatch(
            &BCE_LOGITS_BWD_K,
            &[
                u(op, n)?,
                pw_mode,
                pw_stride,
                has_weight,
                validate_target,
                red_code,
                inv_n.to_bits(),
                has_go,
            ],
            &[&xb, &tb, &pwb, &wb, &gb, &out_b],
            grid,
        )?;
        job.commit()?;
        Ok(out_t)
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
}
