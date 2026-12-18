//! Strided/broadcasted F32/F16 elementwise kernels, math ops (`sub`, `div`,
//! `pow`, `sqrt`, `exp`, `log`), seeded `dropout`, and regression losses
//! (`mse_loss`, `l1_loss`, `huber_loss`) on `WgpuBackend`.

use ojas_core::shapes::{
    div_backward_dims, div_forward_dims, dropout_backward_dims, dropout_forward_dims,
    exp_backward_dims, exp_forward_dims, huber_loss_backward_dims, huber_loss_forward_dims,
    l1_loss_backward_dims, l1_loss_forward_dims, log_backward_dims, log_forward_dims,
    mse_loss_backward_dims, mse_loss_forward_dims, pow_backward_dims, pow_forward_dims,
    sqrt_backward_dims, sqrt_forward_dims, strided_unary_dims, sub_backward_dims, sub_forward_dims,
    StridedBroadcastDims, StridedUnaryDims,
};
use ojas_core::{mix_seed_stream, BackendId, DType, OjasError, Tensor};
use ojas_kernels::WgslModule;

use super::{
    bind, k, shape, u, In, Kernel, Op, View, WgpuBackend, WgpuBuffer, DIV_B, DIV_F, DROPOUT_B,
    DROPOUT_F, EXP_B, EXP_F, HUBER_B, HUBER_F, L1_B, L1_F, LOG_B, LOG_F, MSE_B, MSE_F, POW_B,
    POW_F, SQRT_B, SQRT_F, SUB_B, SUB_F, SUM_FINISH,
};
use crate::context::Slot::{R, W};

const STRIDED_BINARY: Kernel = k(
    WgslModule::MathOps,
    "strided_binary",
    &[R(2), R(3), R(4), W(8)],
);
const STRIDED_UNARY: Kernel = k(WgslModule::MathOps, "strided_unary", &[R(2), R(4), W(8)]);
const SUB_BWD: Kernel = k(
    WgslModule::MathOps,
    "sub_bwd",
    &[R(5), R(6), R(7), W(8), W(9)],
);
const DIV_BWD: Kernel = k(
    WgslModule::MathOps,
    "div_bwd",
    &[R(5), R(6), R(7), W(8), W(9)],
);
const POW_BWD: Kernel = k(WgslModule::MathOps, "pow_bwd", &[R(5), R(6), W(8)]);
const SQRT_BWD: Kernel = k(WgslModule::MathOps, "sqrt_bwd", &[R(5), R(6), W(8)]);
const EXP_BWD: Kernel = k(WgslModule::MathOps, "exp_bwd", &[R(5), R(6), W(8)]);
const LOG_BWD: Kernel = k(WgslModule::MathOps, "log_bwd", &[R(5), R(6), W(8)]);
const DROPOUT_FWD: Kernel = k(WgslModule::MathOps, "dropout_fwd", &[R(5), W(8), W(9)]);
const DROPOUT_BWD: Kernel = k(WgslModule::MathOps, "dropout_bwd", &[R(5), R(6), W(8)]);
const LOSS_PARTIAL: Kernel = k(WgslModule::MathOps, "loss_partial", &[R(5), R(6), W(8)]);
const LOSS_BWD: Kernel = k(WgslModule::MathOps, "loss_bwd", &[R(5), R(6), W(8)]);

const LOSS_CHUNK: usize = 4096;

pub(super) const UNARY_RELU: u32 = 0;
pub(super) const UNARY_SILU: u32 = 1;
pub(super) const UNARY_SIGMOID: u32 = 2;
pub(super) const UNARY_GELU_ERF: u32 = 3;
pub(super) const UNARY_GELU_TANH: u32 = 4;
pub(super) const UNARY_TANH: u32 = 5;
pub(super) const UNARY_SCALE: u32 = 6;
pub(super) const UNARY_POW: u32 = 7;
pub(super) const UNARY_SQRT: u32 = 8;
pub(super) const UNARY_EXP: u32 = 9;
pub(super) const UNARY_LOG: u32 = 10;

pub(super) const BIN_ADD: u32 = 0;
pub(super) const BIN_MUL: u32 = 1;
pub(super) const BIN_SUB: u32 = 2;
pub(super) const BIN_DIV: u32 = 3;

impl WgpuBackend {
    /// Placement check without requiring contiguity (for zero-copy strided ops).
    pub(super) fn placed_strided_in<'t>(&self, op: Op, t: &'t Tensor) -> Result<In<'t>, OjasError> {
        let placement = |found| OjasError::Placement {
            op: op.name(),
            expected: Some(BackendId::Wgpu),
            found,
        };
        let dev = t.device_buffer().ok_or_else(|| placement(None))?;
        let buf = dev
            .as_any()
            .downcast_ref::<WgpuBuffer>()
            .ok_or_else(|| placement(Some(dev.backend())))?;
        if !self.ctx.same(buf.context()) {
            return Err(placement(Some(BackendId::Wgpu)));
        }
        let elems = t.num_elements()?;
        Ok(In { t, buf, elems })
    }

    /// Zero-copy strided + broadcasted binary elementwise dispatch over F32 or F16.
    pub(super) fn strided_binary_impl(
        &self,
        op: Op,
        dims: &StridedBroadcastDims,
        a: &Tensor,
        b: &Tensor,
        mode: u32,
    ) -> Result<Tensor, OjasError> {
        let av = self.placed_strided_in(op, a)?;
        let bv = self.placed_strided_in(op, b)?;
        let n = dims.out_elems;
        let rank = dims.out_shape.len();
        let grid = self.lanes(n)?;

        let a_elem_size = a.dtype().size();
        let b_elem_size = b.dtype().size();
        if !a.byte_offset().is_multiple_of(a_elem_size)
            || !b.byte_offset().is_multiple_of(b_elem_size)
        {
            return Err(shape(op, "misaligned view byte_offset"));
        }
        let a_elem_off = a.byte_offset() / a_elem_size;
        let b_elem_off = b.byte_offset() / b_elem_size;
        let flags = u32::from(a.dtype() == DType::F16) | (u32::from(b.dtype() == DType::F16) << 1);

        let mut meta = Vec::with_capacity(3 * rank.max(1));
        for &e in &dims.out_shape {
            meta.push(u(op, e)?);
        }
        for &s in &dims.a_strides {
            meta.push(u(op, s)?);
        }
        for &s in &dims.b_strides {
            meta.push(u(op, s)?);
        }
        if meta.is_empty() {
            meta.push(0);
        }

        let (y, yb) = self.out(op, &dims.out_shape)?;
        let mut job = self.job(op);
        let ab = View::whole(av.buf.raw()?);
        let bb = View::whole(bv.buf.raw()?);
        let mb = job.upload_u32(&meta)?;
        job.dispatch(
            &STRIDED_BINARY,
            &[
                u(op, n)?,
                u(op, rank)?,
                mode,
                u(op, a_elem_off)?,
                u(op, b_elem_off)?,
                flags,
            ],
            &[&ab, &bb, &mb, &yb],
            grid,
        )?;
        job.commit()?;
        Ok(y)
    }

    /// Zero-copy strided unary elementwise dispatch over F32 or F16.
    pub(super) fn strided_unary_impl(
        &self,
        op: Op,
        dims: &StridedUnaryDims,
        input: &Tensor,
        mode: u32,
        scalar_bits: u32,
    ) -> Result<Tensor, OjasError> {
        let av = self.placed_strided_in(op, input)?;
        let n = dims.elems;
        let rank = dims.shape.len();
        let grid = self.lanes(n)?;

        let elem_size = input.dtype().size();
        if !input.byte_offset().is_multiple_of(elem_size) {
            return Err(shape(op, "misaligned view byte_offset"));
        }
        let elem_off = input.byte_offset() / elem_size;
        let is_f16 = u32::from(input.dtype() == DType::F16);

        let mut meta = Vec::with_capacity(2 * rank.max(1));
        for &e in &dims.shape {
            meta.push(u(op, e)?);
        }
        for &s in &dims.strides {
            meta.push(u(op, s)?);
        }
        if meta.is_empty() {
            meta.push(0);
        }

        let (y, yb) = self.out(op, &dims.shape)?;
        let mut job = self.job(op);
        let ab = View::whole(av.buf.raw()?);
        let mb = job.upload_u32(&meta)?;
        job.dispatch(
            &STRIDED_UNARY,
            &[
                u(op, n)?,
                u(op, rank)?,
                mode,
                u(op, elem_off)?,
                is_f16,
                scalar_bits,
            ],
            &[&ab, &mb, &yb],
            grid,
        )?;
        job.commit()?;
        Ok(y)
    }

    // ---- Math ops ----

    pub(super) fn sub_forward_impl(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let op = SUB_F;
        let dims = sub_forward_dims(a, b)?;
        self.strided_binary_impl(op, &dims, a, b, BIN_SUB)
    }

    pub(super) fn sub_backward_impl(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let op = SUB_B;
        let dims = sub_backward_dims(a, b, grad_output)?;
        if a.dtype() == DType::F32
            && b.dtype() == DType::F32
            && grad_output.dtype() == DType::F32
            && dims.is_contiguous_same_shape(a, b)?
            && grad_output.is_contiguous()?
        {
            let av = self.placed(op, a)?;
            let bv = self.placed(op, b)?;
            let gv = self.placed(op, grad_output)?;
            let grid = self.lanes(av.elems)?;
            let (ga, gab) = self.out(op, a.shape())?;
            let (gb, gbb) = self.out(op, b.shape())?;
            let mut job = self.job(op);
            let ab = bind(op, &mut job, &av)?;
            let bb = bind(op, &mut job, &bv)?;
            let gb_in = bind(op, &mut job, &gv)?;
            job.dispatch(
                &SUB_BWD,
                &[u(op, av.elems)?],
                &[&ab, &bb, &gb_in, &gab, &gbb],
                grid,
            )?;
            job.commit()?;
            Ok((ga, gb))
        } else {
            // Broadcasted or strided: reuse broadcast_add_backward for da, negate for db.
            let (ga, gb_pos) = self.broadcast_add_backward_impl(a, b, grad_output)?;
            let gb = self.scale_forward_impl(&gb_pos, -1.0)?;
            Ok((ga, gb))
        }
    }

    pub(super) fn div_forward_impl(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let op = DIV_F;
        let dims = div_forward_dims(a, b)?;
        self.strided_binary_impl(op, &dims, a, b, BIN_DIV)
    }

    pub(super) fn div_backward_impl(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let op = DIV_B;
        let dims = div_backward_dims(a, b, grad_output)?;
        if a.dtype() == DType::F32
            && b.dtype() == DType::F32
            && grad_output.dtype() == DType::F32
            && dims.is_contiguous_same_shape(a, b)?
            && grad_output.is_contiguous()?
        {
            let av = self.placed(op, a)?;
            let bv = self.placed(op, b)?;
            let gv = self.placed(op, grad_output)?;
            let grid = self.lanes(av.elems)?;
            let (ga, gab) = self.out(op, a.shape())?;
            let (gb, gbb) = self.out(op, b.shape())?;
            let mut job = self.job(op);
            let ab = bind(op, &mut job, &av)?;
            let bb = bind(op, &mut job, &bv)?;
            let gb_in = bind(op, &mut job, &gv)?;
            job.dispatch(
                &DIV_BWD,
                &[u(op, av.elems)?],
                &[&ab, &bb, &gb_in, &gab, &gbb],
                grid,
            )?;
            job.commit()?;
            Ok((ga, gb))
        } else {
            // General strided/broadcasted div_backward via elementwise ops + broadcast reduction.
            let da_full = self.div_forward_impl(grad_output, b)?;
            let ratio = self.div_forward_impl(a, b)?;
            let neg_ratio = self.scale_forward_impl(&ratio, -1.0)?;
            let mul_dims = ojas_core::shapes::mul_forward_dims(&da_full, &neg_ratio)?;
            let db_full = self.strided_binary_impl(op, &mul_dims, &da_full, &neg_ratio, BIN_MUL)?;
            let ga = self.reduce_to_shape(op, &da_full, a.shape())?;
            let gb = self.reduce_to_shape(op, &db_full, b.shape())?;
            Ok((ga, gb))
        }
    }

    /// Reduce a contiguous F32 tensor `src` along axes where `target_shape` was broadcast.
    fn reduce_to_shape(
        &self,
        op: Op,
        src: &Tensor,
        target_shape: &[usize],
    ) -> Result<Tensor, OjasError> {
        if src.shape() == target_shape {
            return Ok(src.clone());
        }
        let mut cur = src.clone();
        let src_rank = cur.shape().len();
        let tgt_rank = target_shape.len();
        if src_rank < tgt_rank {
            return Err(shape(op, "cannot reduce to higher rank"));
        }
        // Reduce leading broadcast dimensions first.
        for _ in 0..(src_rank - tgt_rank) {
            cur = self.reduce_sum_impl(&cur, 0)?;
        }
        // Reduce size-1 broadcast dimensions (in descending axis order so indices stay valid).
        for (axis, &dim) in target_shape.iter().enumerate().rev() {
            if dim == 1 && cur.shape()[axis] != 1 {
                cur = self.reduce_sum_impl(&cur, axis)?;
            }
        }
        if cur.shape() != target_shape {
            cur = cur.reshape(target_shape)?;
        }
        Ok(cur)
    }

    pub(super) fn pow_forward_impl(
        &self,
        input: &Tensor,
        exponent: f32,
    ) -> Result<Tensor, OjasError> {
        let op = POW_F;
        pow_forward_dims(input, exponent)?;
        let dims = strided_unary_dims(op.name(), input)?;
        self.strided_unary_impl(op, &dims, input, UNARY_POW, exponent.to_bits())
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
        let grid = self.lanes(xv.elems)?;
        let (y, yb) = self.out(op, xv.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let gb = bind(op, &mut job, &gv)?;
        job.dispatch(
            &POW_BWD,
            &[u(op, xv.elems)?, exponent.to_bits()],
            &[&xb, &gb, &yb],
            grid,
        )?;
        job.commit()?;
        Ok(y)
    }

    pub(super) fn sqrt_forward_impl(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let op = SQRT_F;
        sqrt_forward_dims(input)?;
        let dims = strided_unary_dims(op.name(), input)?;
        self.strided_unary_impl(op, &dims, input, UNARY_SQRT, 0)
    }

    pub(super) fn sqrt_backward_impl(
        &self,
        output: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = SQRT_B;
        sqrt_backward_dims(output, grad_output)?;
        self.binary_elem(op, &SQRT_BWD, output, grad_output)
    }

    pub(super) fn exp_forward_impl(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let op = EXP_F;
        exp_forward_dims(input)?;
        let dims = strided_unary_dims(op.name(), input)?;
        self.strided_unary_impl(op, &dims, input, UNARY_EXP, 0)
    }

    pub(super) fn exp_backward_impl(
        &self,
        output: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = EXP_B;
        exp_backward_dims(output, grad_output)?;
        self.binary_elem(op, &EXP_BWD, output, grad_output)
    }

    pub(super) fn log_forward_impl(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let op = LOG_F;
        log_forward_dims(input)?;
        let dims = strided_unary_dims(op.name(), input)?;
        self.strided_unary_impl(op, &dims, input, UNARY_LOG, 0)
    }

    pub(super) fn log_backward_impl(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = LOG_B;
        log_backward_dims(input, grad_output)?;
        self.binary_elem(op, &LOG_BWD, input, grad_output)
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
        let xv = self.placed(op, input)?;
        let grid = self.lanes(xv.elems)?;
        let scale = if p == 0.0 {
            1.0f32
        } else {
            let s = (1.0f64 / (1.0f64 - f64::from(p))) as f32;
            if !s.is_finite() {
                return Err(OjasError::NonFinite { op: op.name() });
            }
            s
        };
        let base = mix_seed_stream(seed, stream);
        let base_lo = base as u32;
        let base_hi = (base >> 32) as u32;

        let (out, out_b) = self.out(op, xv.shape())?;
        let (mask, mask_b) = self.out(op, xv.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        job.dispatch(
            &DROPOUT_FWD,
            &[
                u(op, xv.elems)?,
                p.to_bits(),
                scale.to_bits(),
                base_lo,
                base_hi,
            ],
            &[&xb, &out_b, &mask_b],
            grid,
        )?;
        job.commit()?;
        Ok((out, mask))
    }

    pub(super) fn dropout_backward_impl(
        &self,
        mask: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = DROPOUT_B;
        dropout_backward_dims(mask, grad_output)?;
        self.binary_elem(op, &DROPOUT_BWD, mask, grad_output)
    }

    // ---- Regression losses ----

    fn loss_forward_impl(
        &self,
        op: Op,
        pred: &Tensor,
        target: &Tensor,
        mode: u32,
        delta: f32,
    ) -> Result<Tensor, OjasError> {
        let pv = self.placed(op, pred)?;
        let tv = self.placed(op, target)?;
        let n = pv.elems;
        let chunks = n.div_ceil(LOSS_CHUNK);
        let grid = self.groups(chunks)?;
        let (y, yb) = self.out(op, &[1])?;
        let mut job = self.job(op);
        let pb = bind(op, &mut job, &pv)?;
        let tb = bind(op, &mut job, &tv)?;
        let partials = job.scratch((chunks as u64) * 4)?;
        job.dispatch(
            &LOSS_PARTIAL,
            &[u(op, n)?, mode, delta.to_bits()],
            &[&pb, &tb, &partials],
            grid,
        )?;
        // SUM_FINISH binds R(2)=partials, R(3)=dummy, W(5)=y0
        job.dispatch(
            &SUM_FINISH,
            &[u(op, chunks)?, 0, (n as f32).to_bits()],
            &[&partials, &partials, &yb],
            (1, 1, 1),
        )?;
        job.commit()?;
        Ok(y)
    }

    fn loss_backward_impl(
        &self,
        op: Op,
        pred: &Tensor,
        target: &Tensor,
        mode: u32,
        delta: f32,
    ) -> Result<Tensor, OjasError> {
        let pv = self.placed(op, pred)?;
        let tv = self.placed(op, target)?;
        let n = pv.elems;
        let grid = self.lanes(n)?;
        let inv_n = (1.0f64 / n as f64) as f32;
        let (y, yb) = self.out(op, pv.shape())?;
        let mut job = self.job(op);
        let pb = bind(op, &mut job, &pv)?;
        let tb = bind(op, &mut job, &tv)?;
        job.dispatch(
            &LOSS_BWD,
            &[u(op, n)?, mode, delta.to_bits(), inv_n.to_bits()],
            &[&pb, &tb, &yb],
            grid,
        )?;
        job.commit()?;
        Ok(y)
    }

    pub(super) fn mse_loss_forward_impl(
        &self,
        pred: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        mse_loss_forward_dims(pred, target)?;
        self.loss_forward_impl(MSE_F, pred, target, 0, 0.0)
    }

    pub(super) fn mse_loss_backward_impl(
        &self,
        pred: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        mse_loss_backward_dims(pred, target)?;
        self.loss_backward_impl(MSE_B, pred, target, 0, 0.0)
    }

    pub(super) fn l1_loss_forward_impl(
        &self,
        pred: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        l1_loss_forward_dims(pred, target)?;
        self.loss_forward_impl(L1_F, pred, target, 1, 0.0)
    }

    pub(super) fn l1_loss_backward_impl(
        &self,
        pred: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        l1_loss_backward_dims(pred, target)?;
        self.loss_backward_impl(L1_B, pred, target, 1, 0.0)
    }

    pub(super) fn huber_loss_forward_impl(
        &self,
        pred: &Tensor,
        target: &Tensor,
        delta: f32,
    ) -> Result<Tensor, OjasError> {
        huber_loss_forward_dims(pred, target, delta)?;
        self.loss_forward_impl(HUBER_F, pred, target, 2, delta)
    }

    pub(super) fn huber_loss_backward_impl(
        &self,
        pred: &Tensor,
        target: &Tensor,
        delta: f32,
    ) -> Result<Tensor, OjasError> {
        huber_loss_backward_dims(pred, target, delta)?;
        self.loss_backward_impl(HUBER_B, pred, target, 2, delta)
    }
}
